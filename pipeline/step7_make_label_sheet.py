import csv
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

print(">>> step7_make_label_sheet.py running <<<")

DATA = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(
    r"C:\Users\ASUS\Desktop\Purdue\LaunchPad")
MODELS = DATA / "cleaned_data" / "step6_model_groups.jsonl"
REVIEWS = DATA / "cleaned_data" / "step5_shoe_reviews.jsonl"
OUT_REVIEWS = DATA / "scoring_reviews" / "label_reviews.jsonl"        # master list: who labels what, tune/test
OUT_VEDANT = DATA / "scoring_reviews" / "label_sheet_vedant.csv"
OUT_CLAUDE = DATA / "scoring_reviews" / "label_sheet_claude.csv"

# Safety: never overwrite sheets that may already contain hand labels.
for p in (OUT_VEDANT, OUT_CLAUDE):
    if p.exists():
        sys.exit(f"STOP: {p} already exists and may hold your labels. "
                 f"Move or delete it yourself first if you really want new sheets.")

SEED = 42                 # fixed seed -> the same 120 reviews every run
N_RANDOM = 60             # picked at random (true picture; used to measure recall)
N_TARGETED = 60           # picked because they mention an attribute-ish word
N_OVERLAP = 10            # of Vedant's 60, also labelled by Claude (agreement check)
MAX_PER_MODEL = 2         # spread reviews over many models
MAX_SENTENCES = 6         # keep each review short enough to label

ATTRS = ["traction", "cushioning", "support", "durability", "comfort", "fit", "looks"]

# Words that hint a review talks about one of the four website attributes.
TOPIC_RE = re.compile(
    r"\b(grip\w*|traction|slip\w*|slid\w*|squeak\w*|court|floor|dust\w*|"
    r"cushion\w*|bounc\w*|impact|knee\w*|zoom|boost|springy|"
    r"support\w*|ankle\w*|stab\w*|lockdown|rolled|"
    r"durab\w*|wore|worn|wear(ing)? out|fell apart|fall(ing)? apart|tore|torn|rip\w*|glue|"
    r"last(ed|s)?)\b")


def split_sentences(text):
    parts = re.split(r"(?<=[.!?])\s+|\n+", text.strip())
    return [p.strip() for p in parts if p.strip()]


random.seed(SEED)

# 1) asin -> model (basketball only)
model_of = {}
for line in open(MODELS, encoding="utf-8"):
    m = json.loads(line)
    if m["sport"] == "basketball":
        for a in m["asins"]:
            model_of[a] = m

# 2) Candidate reviews: basketball, in a model, not too long
pool = []
for i, line in enumerate(open(REVIEWS, encoding="utf-8")):
    r = json.loads(line)
    if r["asin"] not in model_of:
        continue
    sents = split_sentences(r["text"])
    if not sents or len(sents) > MAX_SENTENCES:
        continue
    pool.append({"line": i, "asin": r["asin"], "model": model_of[r["asin"]],
                 "stars": int(r["rating"]), "text": r["text"], "sentences": sents})
print(f"Candidate basketball reviews (<= {MAX_SENTENCES} sentences): {len(pool):,}")

per_model = Counter()

def take(candidates, n):
    chosen = []
    for r in candidates:
        if len(chosen) == n:
            break
        mid = r["model"]["model_id"]
        if per_model[mid] >= MAX_PER_MODEL:
            continue
        per_model[mid] += 1
        chosen.append(r)
    return chosen

# 3) Random group: plain random order -> real-world mix of stars and topics
shuffled = pool[:]
random.shuffle(shuffled)
random_group = take(shuffled, N_RANDOM)
used = {r["line"] for r in random_group}

# 4) Targeted group: contains a topic word, balanced across 1..5 stars
by_star = defaultdict(list)
for r in shuffled:
    if r["line"] not in used and TOPIC_RE.search(r["text"].lower()):
        by_star[r["stars"]].append(r)
targeted_group = []
for star in (1, 2, 3, 4, 5):
    targeted_group += take(by_star[star], N_TARGETED // 5)

for r in random_group:
    r["group"] = "random"
for r in targeted_group:
    r["group"] = "targeted"

# 5) Who labels what: each half = half random + half targeted
random.shuffle(random_group)
random.shuffle(targeted_group)
hr, ht = len(random_group) // 2, len(targeted_group) // 2
vedant = random_group[:hr] + targeted_group[:ht]
claude = random_group[hr:] + targeted_group[ht:]
random.shuffle(vedant)
random.shuffle(claude)
overlap = vedant[:N_OVERLAP]                  # Claude also labels these, blind

# 6) Tune / test split, per review, 50/50 -- not shown on the sheets
everything = vedant + claude
for k, r in enumerate(everything):
    r["id"] = f"r{k + 1:03d}"
split = ["tune"] * (len(everything) // 2) + ["test"] * (len(everything) - len(everything) // 2)
random.shuffle(split)
for r, s in zip(everything, split):
    r["split"] = s


def write_sheet(path, reviews):
    with open(path, "w", encoding="utf-8-sig", newline="") as f:   # utf-8-sig: Excel-friendly
        w = csv.writer(f)
        w.writerow(["id", "model", "stars", "sentence"] + ATTRS + ["notes"])
        for r in reviews:
            for j, s in enumerate(r["sentences"], 1):
                w.writerow([f'{r["id"]}-{j}', r["model"]["name"][:60], r["stars"], s]
                           + [""] * len(ATTRS) + [""])


write_sheet(OUT_VEDANT, vedant)
write_sheet(OUT_CLAUDE, claude + overlap)       # overlap rows are at the end

overlap_ids = {r["id"] for r in overlap}
with open(OUT_REVIEWS, "w", encoding="utf-8") as f:
    for r in everything:
        labellers = ["vedant"] if r in vedant else ["claude"]
        if r["id"] in overlap_ids:
            labellers.append("claude")
        f.write(json.dumps({
            "id": r["id"], "line": r["line"], "asin": r["asin"],
            "model_id": r["model"]["model_id"], "stars": r["stars"],
            "group": r["group"], "split": r["split"], "labellers": labellers,
            "sentences": r["sentences"],
        }) + "\n")

# 7) Report
def describe(name, rs):
    stars = Counter(r["stars"] for r in rs)
    groups = Counter(r["group"] for r in rs)
    nsent = sum(len(r["sentences"]) for r in rs)
    print(f"  {name}: {len(rs)} reviews, {nsent} sentences, groups {dict(groups)}, "
          f"stars {dict(sorted(stars.items()))}")

print(f"\nPicked {len(random_group)} random + {len(targeted_group)} targeted "
      f"from {len(per_model)} different models")
describe("Vedant", vedant)
describe("Claude", claude)
print(f"  Overlap (Claude also labels, blind): {len(overlap)} of Vedant's reviews")
print(f"  Split: {Counter(r['split'] for r in everything)}")
print(f"\nSaved to: {OUT_VEDANT}")
print(f"Saved to: {OUT_CLAUDE}")
print(f"Saved to: {OUT_REVIEWS}")
