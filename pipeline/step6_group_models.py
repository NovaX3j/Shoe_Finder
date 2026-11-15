import json
import re
import sys
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path

print(">>> step6_group_models.py running <<<")

DATA = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(
    r"C:\Users\ASUS\Desktop\Purdue\LaunchPad")
SHOES = DATA / "cleaned_data" / "step4_shoe_candidates.jsonl"
REVIEWS = DATA / "cleaned_data" / "step5_shoe_reviews.jsonl"
OUT = DATA / "cleaned_data" / "step6_model_groups.jsonl"

FUZZY_THRESHOLD = 0.90   # how similar two keys must be to merge (0..1)

# ---------------------------------------------------------------------------
# Word lists (all lowercase). Tune these after looking at the printed output.
# ---------------------------------------------------------------------------
COLOURS = {
    "black", "white", "red", "blue", "green", "yellow", "orange", "purple",
    "pink", "grey", "gray", "silver", "gold", "navy", "royal", "volt",
    "metallic", "gym", "university", "varsity", "wolf", "cool", "dark",
    "obsidian", "anthracite", "cement", "infrared", "bred", "chrome", "glow",
    "crimson", "maroon", "burgundy", "teal", "aqua", "tan", "brown", "beige",
    "khaki", "cream", "sail", "bone", "multi", "multicolor", "carbon",
    "midnight", "graphite", "charcoal", "platinum", "scarlet", "cardinal",
    "neon", "lime", "olive", "electric", "core", "ftwr", "collegiate",
    "blk", "wht",
}
FILLER = {
    "basketball", "shoe", "shoes", "sneaker", "sneakers", "boot", "boots",
    "performance", "originals", "footwear", "athletic", "the", "for",
    "top", "lace", "up", "round", "toe", "size", "us", "m", "d",
    # variant labels of the same shoe (fix 3): wider fit, Nike Basketball
    # label, Team Bank edition, adidas NEO sub-label
    "wide", "nbk", "tb", "neo",
}
GENDER_AGE = {
    "men", "mens", "women", "womens", "wns", "wn", "unisex",
    "kid", "kids", "boy", "boys", "girl", "girls", "youth", "toddler",
    "infant", "baby", "gs", "bg", "ps", "td", "pre", "school", "preschool",
    "grade", "little", "big", "junior", "jr", "k", "c",
}
BRAND_WORDS = {"nike", "adidas", "reebok", "fila", "converse", "puma",
               "and1", "under", "armour", "ua", "new", "balance", "skechers",
               "mizuno", "asics", "kaepa"}
ROMAN = {"ii": "2", "iii": "3", "iv": "4", "v": "5", "vi": "6", "vii": "7",
         "viii": "8", "ix": "9", "x": "10", "xi": "11", "xii": "12",
         "xiii": "13", "xiv": "14", "xv": "15", "xvi": "16", "xvii": "17",
         "xviii": "18", "xix": "19", "xx": "20"}
CUTS = {"low", "mid", "high"}
DROP_WORDS = COLOURS | FILLER | GENDER_AGE | BRAND_WORDS

KIDS_RE = re.compile(r"\b(kids?|boys?|girls?|youth|toddler|infant|baby|gs|bg|ps|td|"
                     r"pre ?school|grade school|little kid|big kid|junior)\b")
ADULT_RE = re.compile(r"\b(men|mens|women|womens)\b")
STYLE_CODE_RE = re.compile(r"\b(\d{6})[-\s]\d{3}\b")  # Nike: 316383-001 or 844368 100
ADIDAS_CODE_RE = re.compile(r"\b[a-z]\d{5}\b")         # adidas: g99362
TITLE_BRANDS = [("and 1", "AND1"), ("and1", "AND1"), ("skechers", "Skechers"),
                ("under armour", "Under Armour"), ("nike", "Nike"),
                ("adidas", "Adidas"), ("reebok", "Reebok")]


def is_junk(title):
    # scraped JavaScript instead of a title
    return "var " in title or "{" in title or len(title) > 300


def is_not_a_shoe(title):
    return "slipper" in title.lower()


def fix_brand(brand, title):
    t = title.lower()
    if "jordan" in t or brand == "Jordan":    # Jordan is a Nike sub-line
        return "Nike"
    if t.startswith("and 1") or t.startswith("and1"):
        return "AND1"
    if brand == "Unknown":
        for prefix, name in TITLE_BRANDS:
            if t.startswith(prefix):
                return name
    return brand


def audience(title):
    t = title.lower().replace("'", "")
    if ADULT_RE.search(t):      # "Men's" wins, e.g. "JiYe Mens ... for Women"
        return "adult"
    return "kids" if KIDS_RE.search(t) else "adult"


def make_key(title):
    """Title -> sorted set of model words. Returns (key, style_prefix)."""
    t = title.lower()
    m = STYLE_CODE_RE.search(t)
    style_prefix = m.group(1) if m else None
    t = STYLE_CODE_RE.sub(" ", t)
    t = ADIDAS_CODE_RE.sub(" ", t)
    while re.search(r"\([^()]*\)", t):               # drop (...) incl. nested
        t = re.sub(r"\([^()]*\)", " ", t)
    # sizes outside brackets (fix 1)
    t = re.sub(r"\bsize\s*:?\s*\d+(\.\d+)?", " ", t)                       # "size 10.5", "size:10"
    t = re.sub(r"\b\d{1,2}(\.5)?\s*(m|men|mens|women|womens|kids)?\s*us\b", " ", t)  # "10 m us", "8.5 men us"
    t = re.sub(r"\bus\s*\d{1,2}(\.5)?\b", " ", t)                          # "us 10.5"
    t = re.sub(r"-\s*\d+(\.5)?\s*-", " ", t)         # "- 12 -"
    t = re.sub(r"\b[a-z]+(/[a-z]+)+\b", " ", t)      # colour combos "black/white"
    t = re.sub(r"\b(\d+)\.0\b", r"\1", t)            # "4.0" -> "4"
    t = re.sub(r"\b(\d+)-m\b", r"\1", t)             # "4-m" -> "4"
    t = t.replace("and 1", " ").replace("'", "")
    words = []
    for w in re.findall(r"[a-z0-9]+(?:\.\d+)?", t):
        w = ROMAN.get(w, w)
        if w == "hi":
            w = "high"
        if w not in DROP_WORDS:
            words.append(w)
    return " ".join(sorted(set(words))), style_prefix


def numbers_in(key):
    # every word containing a digit (fix 2): "4", "2016", but also "rx2", "z2", "kb82"
    return {w for w in key.split() if re.search(r"\d", w)}


def cuts_in(key):
    return {w for w in key.split() if w in CUTS}


# --- union-find: each listing starts in its own group; union() joins groups --
parent = {}

def find(a):
    while parent[a] != a:
        parent[a] = parent[parent[a]]    # path compression: shortcut next time
        a = parent[a]
    return a

def union(a, b):
    ra, rb = find(a), find(b)
    if ra != rb:
        parent[rb] = ra


# 1) Reviews per listing
n_reviews = Counter()
with open(REVIEWS, encoding="utf-8") as f:
    for line in f:
        n_reviews[json.loads(line)["asin"]] += 1

# 2) Clean every reviewed listing and build its key
listings = {}
dropped = Counter()
with open(SHOES, encoding="utf-8") as f:
    for line in f:
        rec = json.loads(line)
        asin = rec["asin"]
        if asin not in n_reviews:
            continue
        title = rec["title"]
        if is_junk(title):
            dropped["junk title"] += 1
            continue
        if is_not_a_shoe(title):
            dropped["not a shoe"] += 1
            continue
        key, style = make_key(title)
        listings[asin] = {
            "asin": asin, "title": title, "sport": rec["sport"],
            "brand": fix_brand(rec["brand"], title), "audience": audience(title),
            "key": key, "style": style, "n": n_reviews[asin],
        }
        parent[asin] = asin

# 3) Exact grouping: same (sport, brand, audience, key)
by_exact = defaultdict(list)
for a, L in listings.items():
    by_exact[(L["sport"], L["brand"], L["audience"], L["key"])].append(a)
for asins in by_exact.values():
    for a in asins[1:]:
        union(asins[0], a)

# 4) Style-code shortcut: same Nike code prefix = same model
by_style = defaultdict(list)
for a, L in listings.items():
    if L["style"]:
        by_style[(L["sport"], L["audience"], L["style"])].append(a)
style_merges = []
for asins in by_style.values():
    for a in asins[1:]:
        if find(a) != find(asins[0]):
            style_merges.append((listings[asins[0]]["key"], listings[a]["key"]))
        union(asins[0], a)

# 5) Fuzzy pass between distinct keys inside the same (sport, brand, audience)
fuzzy_merges = []
by_bucket = defaultdict(dict)                       # bucket -> {key: one asin}
for a, L in listings.items():
    by_bucket[(L["sport"], L["brand"], L["audience"])].setdefault(L["key"], a)
for bucket, keymap in by_bucket.items():
    keys = sorted(keymap)
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            k1, k2 = keys[i], keys[j]
            if numbers_in(k1) != numbers_in(k2) or cuts_in(k1) != cuts_in(k2):
                continue
            ratio = SequenceMatcher(None, k1, k2).ratio()
            if ratio >= FUZZY_THRESHOLD:
                fuzzy_merges.append((bucket, k1, k2, ratio))
                union(keymap[k1], keymap[k2])

# 6) Collect groups and write them out
groups = defaultdict(list)
for a in listings:
    groups[find(a)].append(listings[a])

models = []
for members in groups.values():
    members.sort(key=lambda L: -L["n"])
    top = members[0]
    models.append({
        "model_id": f'{top["sport"]}|{top["brand"]}|{top["audience"]}|{top["key"]}',
        "sport": top["sport"], "brand": top["brand"], "audience": top["audience"],
        "key": top["key"], "name": top["title"],
        "n_reviews": sum(L["n"] for L in members),
        "n_listings": len(members),
        "asins": [L["asin"] for L in members],
        "titles": [L["title"] for L in members],
    })
models.sort(key=lambda m: (m["sport"], -m["n_reviews"]))

with open(OUT, "w", encoding="utf-8") as out:
    for m in models:
        out.write(json.dumps(m) + "\n")

# 7) Report
print(f"\nReviewed listings: {len(n_reviews):,}  dropped: {dict(dropped)}  kept: {len(listings):,}")
for s in ("basketball", "volleyball"):
    ms = [m for m in models if m["sport"] == s]
    nl = sum(m["n_listings"] for m in ms)
    print(f"  {s}: {nl} listings -> {len(ms)} models "
          f"(adult {sum(m['audience'] == 'adult' for m in ms)}, kids {sum(m['audience'] == 'kids' for m in ms)}); "
          f"models with 10+ reviews: {sum(m['n_reviews'] >= 10 for m in ms)}, 25+: {sum(m['n_reviews'] >= 25 for m in ms)}")

print("\nTop 25 basketball models by reviews:")
for m in [m for m in models if m["sport"] == "basketball"][:25]:
    print(f"  {m['n_reviews']:4d} rev  {m['n_listings']:2d} lst  {m['brand']:12s} {m['audience']:5s}  [{m['key']}]")

print(f"\nStyle-code merges ({len(style_merges)}):")
for k1, k2 in style_merges:
    print(f"  [{k1}]  +  [{k2}]")

print(f"\nFuzzy merges ({len(fuzzy_merges)}), threshold {FUZZY_THRESHOLD}:")
for (s, b, aud), k1, k2, r in sorted(fuzzy_merges):
    print(f"  {r:.2f}  {s[:4]} {b:12s} {aud:5s}  [{k1}]  +  [{k2}]")

print(f"\nSaved to: {OUT}")
