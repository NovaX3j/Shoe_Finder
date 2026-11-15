import gzip
import json
from collections import Counter
from pathlib import Path

DATA = Path(r"C:\Users\ASUS\Desktop\Purdue\LaunchPad")
SRC = DATA / "raw_data" / "meta_Clothing_Shoes_and_Jewelry.json.gz"
OUT = DATA / "cleaned_data" / "step3_sport_candidates.jsonl"      # the matches get saved here
KEYWORDS = ("volleyball", "basketball")

def flat(value):
    # Some fields are a string, some are a list of strings. Turn either into one string.
    if isinstance(value, list):
        return " ".join(str(v) for v in value)
    return str(value or "")

total = 0
matched = 0
per_keyword = Counter()
paths = Counter()
with_price = 0
with_image = 0

with gzip.open(SRC, "rt", encoding="utf-8") as f, open(OUT, "w", encoding="utf-8") as out:
    for line in f:
        total += 1
        if total % 250000 == 0:
            print(f"  ...read {total:,} products, {matched:,} matches so far")
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue                        # skip a broken line instead of crashing

        text = (flat(rec.get("title")) + " " + flat(rec.get("feature"))
                + " " + flat(rec.get("description"))).lower()
        hits = [k for k in KEYWORDS if k in text]
        if not hits:
            continue                        # not a sport product, move on

        matched += 1
        for k in hits:
            per_keyword[k] += 1
        paths[" > ".join(rec.get("category", [])[:3])] += 1
        if "price" in rec:
            with_price += 1
        if rec.get("imageURL"):
            with_image += 1

        rec["matched_keywords"] = hits
        out.write(json.dumps(rec) + "\n")   # one product per line

print()
print(f"Total products read: {total:,}")
print(f"Products mentioning a keyword: {matched:,}")
print(f"By keyword: {dict(per_keyword)}")
print(f"With a price field: {with_price:,}")
print(f"With an image: {with_image:,}")
print()
print("Top category paths among matches:")
for path, count in paths.most_common(25):
    print(f"  {count:>6}  {path}")
print(f"\nSaved matches to: {OUT}")