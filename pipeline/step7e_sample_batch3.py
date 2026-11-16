import csv
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from step9b_hybrid_aspects import ATTRS, core_hits

print(">>> step7e_sample_batch3.py running <<<")

# Batch 3 of the answer key (labelled by Claude; Vedant approved Claude's grading).
# Goal: as many examples of the RARE attributes as the data has.
#   long     = every unlabelled review with 7+ sentences (skipped in batches 1-2;
#              long reviews are where people write about performance)
#   targeted = every unlabelled short review containing a core word for
#              traction / cushioning / support / durability
#   random   = 100 random short reviews (keeps the honest "random recall" group large)

DATA = Path(r"C:\Users\ASUS\Desktop\Purdue\LaunchPad")
MODELS = DATA / "cleaned_data" / "step6_model_groups.jsonl"
REVIEWS = DATA / "cleaned_data" / "step5_shoe_reviews.jsonl"
EARLIER = [DATA / "scoring_reviews" / "label_reviews.jsonl",
           DATA / "scoring_reviews" / "label_reviews_batch2.jsonl"]
OUT_REVIEWS = DATA / "scoring_reviews" / "label_reviews_batch3.jsonl"
OUT_SHEET = DATA / "scoring_reviews" / "label_sheet_claude_batch3.csv"

for p in (OUT_REVIEWS, OUT_SHEET):
    if p.exists():
        sys.exit(f"STOP: {p} already exists and may hold labels. Move or delete it yourself first.")

SEED = 11
N_RANDOM = 100
SHORT_MAX = 6                       # batches 1-2 only took reviews of <= 6 sentences
RARE = ["traction", "cushioning", "support", "durability"]
RARE_IDX = [ATTRS.index(a) for a in RARE]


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

# Never pick a review (or an exact copy of one) that is already in the answer key
used_lines, used_texts = set(), set()
for f in EARLIER:
    for line in open(f, encoding="utf-8"):
        r = json.loads(line)
        used_lines.add(r["line"])
        used_texts.add(" ".join(r["sentences"]).strip().lower())

long_, targeted, rest = [], [], []
for i, line in enumerate(open(REVIEWS, encoding="utf-8")):
    r = json.loads(line)
    if r["asin"] not in model_of or i in used_lines:
        continue
    sents = split_sentences(r["text"])
    key = " ".join(sents).strip().lower()
    if not sents or key in used_texts:
        continue
    used_texts.add(key)              # also removes duplicates inside this batch
    item = {"line": i, "asin": r["asin"], "model": model_of[r["asin"]],
            "stars": int(r["rating"]), "sentences": sents}
    if len(sents) > SHORT_MAX:
        item["group"] = "long"
        long_.append(item)
    elif any(core_hits(s)[k] for s in sents for k in RARE_IDX):
        item["group"] = "targeted"
        targeted.append(item)
    else:
        rest.append(item)

random.shuffle(rest)
rand = rest[:N_RANDOM]
for item in rand:
    item["group"] = "random"

everything = long_ + targeted + rand
random.shuffle(everything)
split = ["tune"] * (len(everything) // 2) + ["test"] * (len(everything) - len(everything) // 2)
random.shuffle(split)
for k, (r, s) in enumerate(zip(everything, split), 1):
    r["id"] = f"c{k:03d}"            # 'c' = batch 3, never clashes with r### / b###
    r["split"] = s

ATTR_COLS = ATTRS
with open(OUT_REVIEWS, "w", encoding="utf-8") as f:
    for r in everything:
        f.write(json.dumps({
            "id": r["id"], "line": r["line"], "asin": r["asin"], "model_id": r["model"]["model_id"],
            "stars": r["stars"], "group": r["group"], "split": r["split"], "labellers": ["claude"],
            "sentences": r["sentences"],
        }) + "\n")
with open(OUT_SHEET, "w", encoding="utf-8-sig", newline="") as f:
    w = csv.writer(f)
    w.writerow(["id", "model", "stars", "sentence"] + ATTR_COLS + ["notes"])
    for r in everything:
        for j, s in enumerate(r["sentences"], 1):
            w.writerow([f'{r["id"]}-{j}', r["model"]["name"][:60], r["stars"], s] + [""] * len(ATTR_COLS) + [""])

n_sent = sum(len(r["sentences"]) for r in everything)
print(f"Picked {len(everything)} reviews: long {len(long_)}, targeted {len(targeted)}, random {len(rand)}")
print(f"Sentences to label: {n_sent}  (long reviews: {sum(len(r['sentences']) for r in long_)})")
print(f"Split: {dict(Counter(r['split'] for r in everything))}")
print(f"Stars: {dict(sorted(Counter(r['stars'] for r in everything).items()))}")
print(f"\nSaved to: {OUT_REVIEWS}")
print(f"Saved to: {OUT_SHEET}")
