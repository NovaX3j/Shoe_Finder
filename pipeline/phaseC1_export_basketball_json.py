"""Phase C1 - export the website database MVP/basketball.json from the Step 11 scores (2023 data).

Vedant 2026-11-27: basketball only, NO prices, hundreds of shoes -> every clean shoe model with
at least 3 of the 7 attributes scored (~287 shoes). Missing attributes are null ("not enough reviews").

Clean-up (junk that would mislead on a website):
  - generic titles with no model name ("Nike Basketball Shoe")
  - keyword-stuffed listings (running / walking / fashion / training ... shoes that put
    "basketball" in the title for search)
  - kids' shoes the Step 6 audience check missed ("Unisex-Child", "Boys", ...)
Display names: brand prefix, gender words, "Basketball Shoe", sizes, colours and style codes are
removed from the most-reviewed listing's title; broken characters fixed.

Per shoe: 0-10 score per attribute (null if not shown), evidence text (number of reviews, % good,
one quote), description from the product listing, up to 6 image links, link to the Amazon page.

  .venv\\Scripts\\python.exe -u pipeline\\phaseC1_export_basketball_json.py
"""
import json
import re
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent
D23 = DATA / "data2023" / "cleaned_data"
SCORES = DATA / "results" / "step11_shoe_scores_2023.json"
OUT = DATA / "MVP" / "basketball.json"
REPORT = DATA / "results" / "phaseC1_export.txt"

ATTRS = ["traction", "cushioning", "support", "durability", "comfort", "fit", "looks"]
LABELS = {"traction": "Traction", "cushioning": "Cushioning", "support": "Support",
          "durability": "Durability", "comfort": "Comfort", "fit": "Fit", "looks": "Looks"}
MIN_SHOWN = 3
MAX_IMAGES = 6

GENERIC = {"basketball", "shoe", "shoes", "men", "mens", "women", "womens", "sneaker", "sneakers", "high",
           "top", "low", "mid", "unisex", "adult", "athletic", "sports", "sport", "court", "performance",
           "boys", "girls"}
STUFFED = re.compile(r"\b(running|walking|jogging|tennis|casual|fashion|trail|hiking|work|gym|training|"
                     r"cross[- ]?training|skate|slip[- ]on|sandals?|slides?)\b", re.I)
KIDS = re.compile(r"unisex[- ]child|\b(kids?|boys?|girls?|toddler|youth|little kid|big kid|grade school|preschool)\b", re.I)


COLOUR_ADJ = r"(?:bright|cool|light|dark|metallic|mtlc|wolf|university|game|pure|deep|varsity|team|cl)"
COLOUR = (r"(?:black|white|red|blue|grey|gray|green|navy|gold|silver|crimson|orange|purple|pink|yellow|royal|"
          r"onix|carbon|cardinal|maroon|sail|volt|teal|brown|tan|cream|scarlet|anthracite|obsidian|charcoal)")


def clean_name(title, brand):
    t = (title or "").replace("�", "'").replace("’", "'")
    t = re.sub(r"\([^)]*\)|\[[^\]]*\]", " ", t)                                       # (10 M US, Black/White)
    t = re.sub(r"\s[-|]\s.*$|,.*$", " ", t)                                           # " - 14M", ",Black..."
    # sizes only where they are clearly sizes: "10 M US", or a number right AFTER "Basketball Shoe"
    t = re.sub(r"\b\d{1,2}(\.5)?\s*(m|w|d|men|women|mens|womens)?\s*us\b", " ", t, flags=re.I)
    t = re.sub(r"\b((basketball\s+)?(shoes?|sneakers?))\s+\d{1,2}(\.5)?\b.*$", r"\1", t, flags=re.I)
    t = re.sub(r"\b\d{6}-\d{3}\b|\b[A-Z]{1,2}\d{4,5}-\d{3}\b", " ", t)                # style codes 322992-012 only
    # colour combos like "Bright Crimson/White/Black" (each part 3+ letters, so "B/E" survives)
    t = re.sub(rf"\b(?:{COLOUR_ADJ}\s+)?{COLOUR}(?:/[A-Za-z]{{2,}}(?:\s[A-Za-z]{{2,}})?)+\b", " ", t, flags=re.I)
    b = re.escape(brand)
    for _ in range(2):                                                                # "Jordan Nike Mens ..."
        t = re.sub(rf"^\s*({b}|nike|adidas|jordan|under armour|reebok|puma|converse|footwear)\b\.?", " ", t, flags=re.I)
        t = re.sub(r"^\s*(performance|originals|neo|unisex[- ]adult|men'?s|women'?s|mens|womens|unisex|adult)\b",
                   " ", t, flags=re.I)
    t = re.sub(r"\b(performance|originals|unisex[- ]adult|men'?s|women'?s|mens|womens|unisex|adult)\b", " ",
               t, flags=re.I)
    t = re.sub(r"\bbasketball\s+(shoes?|sneakers?)\b|\bshoes?\b|\bsneakers?\b|\bbasketball\b", " ", t, flags=re.I)
    t = re.sub(r"\s+", " ", t).strip(" -,.|")
    return t or title


def main():
    scores = json.load(open(SCORES, encoding="utf-8"))
    models = {}
    for l in open(D23 / "step6_model_groups.jsonl", encoding="utf-8"):
        m = json.loads(l)
        if isinstance(m["asins"], str):
            m["asins"] = json.loads(m["asins"].replace("'", '"'))
        models[m["model_id"]] = m
    per_asin = Counter(json.loads(l)["asin"] for l in open(D23 / "step5_shoe_reviews.jsonl", encoding="utf-8"))
    wanted = {a for mid in scores["shoes"] for a in models[mid]["asins"]}
    listing = {}
    for l in open(D23 / "step3_sport_candidates.jsonl", encoding="utf-8"):
        r = json.loads(l)
        if r["asin"] in wanted:
            listing[r["asin"]] = r

    removed = Counter()
    brands = defaultdict(dict)
    kept = 0
    for mid, s in scores["shoes"].items():
        words = set(s["key"].split()) - GENERIC - {s["brand"].lower()}
        if not words:
            removed["generic title"] += 1; continue
        if KIDS.search(s["name"]):
            removed["kids"] += 1; continue
        if STUFFED.search(s["name"]):
            removed["keyword-stuffed (running/fashion/...)"] += 1; continue
        a = s["attributes"]
        if sum(a[x]["shown"] for x in ATTRS) < MIN_SHOWN:
            removed[f"fewer than {MIN_SHOWN} attributes scored"] += 1; continue
        asins = sorted(models[mid]["asins"], key=lambda x: -per_asin[x])
        main_l = next((listing[x] for x in asins if x in listing), {})
        imgs = []
        for x in asins:
            for u in (listing.get(x, {}).get("imageURL") or []):
                if u not in imgs:
                    imgs.append(u)
            if len(imgs) >= MAX_IMAGES:
                break
        feats = [f for f in (main_l.get("feature") or []) if len(f) > 15 and not re.match(r"^\d+%|imported|rubber sole", f, re.I)]
        desc = " ".join((main_l.get("description") or [])[:1]) or " ".join(feats[:2])
        desc = re.sub(r"\s+", " ", desc).strip()
        if len(desc) > 300:                                     # cut at a word boundary, not mid-word
            desc = desc[:300].rsplit(" ", 1)[0].rstrip(",;:-") + "..."
        evidence = {}
        for x in ATTRS:
            v = a[x]
            if not v["shown"]:
                evidence[x] = (f"Not enough reviews ({v['positive'] + v['negative']} clear mentions; at least 5 "
                               f"from 3 different reviews are needed)")
                continue
            q = (v["quotes"]["praise"] or v["quotes"]["complaints"] or [""])[0]
            pct = v["positive"] / max(1, v["positive"] + v["negative"])
            evidence[x] = (f"{v['positive'] + v['negative']} review sentences ({pct:.0%} positive)"
                           + (f' - "{q}"' if q else "") + (" - limited data" if v["limited_data"] else ""))
        name = clean_name(s["name"], s["brand"])
        if name in brands[s["brand"]]:
            name = f"{name} ({asins[0]})"
        brands[s["brand"]][name] = {
            "attributes": {x: a[x]["score"] for x in ATTRS},
            "evidence": evidence,
            "reviews": s["reviews"],
            "desc": desc,
            "images": imgs,
            "sources": [["Amazon product page", f"https://www.amazon.com/dp/{asins[0]}"]],
            "model_id": mid,
            "full_title": s["name"],
        }
        kept += 1

    db = {"basketball": {
        "label": "Basketball",
        "blurb": "Traction, cushioning, support and more - scored by machine learning from Amazon reviews.",
        "attrs": LABELS,
        "preset": {x: 7 for x in ATTRS},
        "method": ("Scores are computed with machine learning from Amazon customer reviews (Amazon Reviews 2023 "
                   "research dataset, reviews up to Sep 2023). Fine-tuned language models find which attribute each "
                   "review sentence talks about and whether it is positive or negative. Each shoe's share of "
                   "positive mentions is pulled towards the average when there are few reviews, then scaled 0-10 "
                   "separately for each attribute (5 = about average). A score is shown only with at least 5 clear "
                   "mentions from 3 different reviews."),
        "made": f"{datetime.now():%Y-%m-%d}",
        "brands": {b: dict(sorted(v.items())) for b, v in sorted(brands.items(), key=lambda kv: -len(kv[1]))},
    }}
    OUT.write_text(json.dumps(db, indent=1, ensure_ascii=False), encoding="utf-8")
    # same data as a script, so the page also opens by double-click (browsers block fetch() from file://)
    OUT.with_suffix(".js").write_text("window.SHOE_DB = " + json.dumps(db, ensure_ascii=False) + ";\n", encoding="utf-8")

    out = [f"PHASE C1 - basketball.json export ({datetime.now():%Y-%m-%d %H:%M})",
           f"Shoe models scored in Step 11: {len(scores['shoes'])} -> on the website: {kept}",
           "Removed: " + ", ".join(f"{k} {v}" for k, v in removed.most_common()), "",
           f"Brands: " + ", ".join(f"{b} {len(v)}" for b, v in sorted(brands.items(), key=lambda kv: -len(kv[1]))[:15]),
           f"Shoes with images: {sum(bool(s['images']) for v in brands.values() for s in v.values())}",
           f"Attributes scored per shoe: " + ", ".join(
               f"{n}: {sum(sum(x is not None for x in s['attributes'].values()) == n for v in brands.values() for s in v.values())}"
               for n in range(3, 8)), "", "Name clean-up examples (display name <- listing title):"]
    ex = [(b, n, s["full_title"]) for b, v in brands.items() for n, s in v.items()]
    for b, n, t in ex[:: max(1, len(ex) // 40)][:40]:
        out.append(f"  {b:13s} {n[:38]:38s} <- {t[:70]}")
    text = "\n".join(out)
    REPORT.write_text(text, encoding="utf-8")
    print(text)
    print(f"\nSaved: {OUT} ({OUT.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
