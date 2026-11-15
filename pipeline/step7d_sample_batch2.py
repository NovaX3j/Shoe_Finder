import csv
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

print(">>> step7d_sample_batch2.py running <<<")

# Batch 2 of the answer key: 500 more reviews, labelled by Claude (Vedant approved
# Claude's grading after checking batch 1). Built because batch 1 had only 8
# traction mentions -- too few to measure anything.

DATA = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(
    r"C:\Users\ASUS\Desktop\Purdue\LaunchPad")
MODELS = DATA / "cleaned_data" / "step6_model_groups.jsonl"
REVIEWS = DATA / "cleaned_data" / "step5_shoe_reviews.jsonl"
BATCH1 = DATA / "scoring_reviews" / "label_reviews.jsonl"
OUT_REVIEWS = DATA / "scoring_reviews" / "label_reviews_batch2.jsonl"
OUT_SHEET = DATA / "scoring_reviews" / "label_sheet_claude_batch2.csv"

for p in (OUT_REVIEWS, OUT_SHEET):
    if p.exists():
        sys.exit(f"STOP: {p} already exists and may hold labels. Move or delete it yourself first.")

SEED = 7                  # different seed from batch 1
N_RANDOM = 250
N_TARGETED = 250          # half traction words, half cushioning words
MAX_PER_MODEL = 4         # across batch 2 (more than batch 1: we need many more reviews)
MAX_SENTENCES = 6
ATTRS = ["traction", "cushioning", "support", "durability", "comfort", "fit", "looks"]

TRACTION_RE = re.compile(r"\b(traction|grip\w*|slip\w*|slid\w*|squeak\w*|sticky|dusty|"
                         r"outsole|hardwood|non[\s-]?slip|bite)\b")
CUSHION_RE = re.compile(r"\b(cushion\w*|cushy|padd\w*|cloud|bounc\w*|soft\w*|springy|impact|"
                        r"landing|shock|absorb\w*|plush|responsive|insole|foam|zoom|boost)\b")


def split_sentences(text):
    parts = re.split(r"(?<=[.!?])\s+|\n+", text.strip())
    return [p.strip() for p in parts if p.strip()]


random.seed(SEED)

model_of = {}
for line in open(MODELS, encoding="utf-8"):
    m = json.loads(line)
    if m["sport"] == "basketball":
        for a in m["asins"]:
            model_of[a] = m

already = {json.loads(l)["line"] for l in open(BATCH1, encoding="utf-8")}

pool = []
for i, line in enumerate(open(REVIEWS, encoding="utf-8")):
    if i in already:
        continue
    r = json.loads(line)
    if r["asin"] not in model_of:
        continue
    sents = split_sentences(r["text"])
    if not sents or len(sents) > MAX_SENTENCES:
        continue
    pool.append({"line": i, "asin": r["asin"], "model": model_of[r["asin"]],
                 "stars": int(r["rating"]), "text": r["text"], "sentences": sents})
random.shuffle(pool)

per_model = Counter()
used = set()

def take(candidates, n):
    chosen = []
    for r in candidates:
        if len(chosen) == n:
            break
        if r["line"] in used or per_model[r["model"]["model_id"]] >= MAX_PER_MODEL:
            continue
        per_model[r["model"]["model_id"]] += 1
        used.add(r["line"])
        chosen.append(r)
    return chosen

random_group = take(pool, N_RANDOM)
trac_pool = [r for r in pool if TRACTION_RE.search(r["text"].lower())]
cush_pool = [r for r in pool if CUSHION_RE.search(r["text"].lower())]
print(f"Available: traction-word reviews {len(trac_pool)}, cushioning-word reviews {len(cush_pool)}")
targeted = take(trac_pool, N_TARGETED // 2)
targeted += take(cush_pool, N_TARGETED - len(targeted))
# The keyword pools are small; top up with extra random reviews to reach 500 total
random_group += take(pool, N_RANDOM + N_TARGETED - len(random_group) - len(targeted))

for r in random_group:
    r["group"] = "random"
for r in targeted:
    r["group"] = "targeted"

everything = random_group + targeted
random.shuffle(everything)
split = ["tune"] * (len(everything) // 2) + ["test"] * (len(everything) - len(everything) // 2)
random.shuffle(split)
for k, (r, s) in enumerate(zip(everything, split)):
    r["id"] = f"b{k + 1:03d}"            # 'b' = batch 2, so ids never clash with r001..r120
    r["split"] = s

with open(OUT_REVIEWS, "w", encoding="utf-8") as f:
    for r in everything:
        f.write(json.dumps({
            "id": r["id"], "line": r["line"], "asin": r["asin"],
            "model_id": r["model"]["model_id"], "stars": r["stars"],
            "group": r["group"], "split": r["split"], "labellers": ["claude"],
            "sentences": r["sentences"],
        }) + "\n")

with open(OUT_SHEET, "w", encoding="utf-8-sig", newline="") as f:
    w = csv.writer(f)
    w.writerow(["id", "model", "stars", "sentence"] + ATTRS + ["notes"])
    for r in everything:
        for j, s in enumerate(r["sentences"], 1):
            w.writerow([f'{r["id"]}-{j}', r["model"]["name"][:60], r["stars"], s]
                       + [""] * len(ATTRS) + [""])

print(f"\nPicked {len(random_group)} random + {len(targeted)} targeted "
      f"from {len(per_model)} models; {sum(len(r['sentences']) for r in everything)} sentences")
print(f"Stars: {dict(sorted(Counter(r['stars'] for r in everything).items()))}")
print(f"Split: {dict(Counter(r['split'] for r in everything))}")
print(f"\nSaved to: {OUT_REVIEWS}")
print(f"Saved to: {OUT_SHEET}")
