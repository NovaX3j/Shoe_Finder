import gzip
import json
import sys
from collections import Counter
from pathlib import Path

print(">>> step5_pull_reviews.py running <<<")

DATA = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(
    r"C:\Users\ASUS\Desktop\Purdue\LaunchPad")
SHOES = DATA / "cleaned_data" / "step4_shoe_candidates.jsonl"
REVIEWS = DATA / "raw_data" / "Clothing_Shoes_and_Jewelry_5.json.gz"
OUT = DATA / "cleaned_data" / "step5_shoe_reviews.jsonl"

# 1) Load our shoes: asin -> sport
sport_of = {}
with open(SHOES, encoding="utf-8") as f:
    for line in f:
        rec = json.loads(line)
        sport_of[rec["asin"]] = rec["sport"]
print(f"Looking for reviews of {len(sport_of):,} shoe listings")

# 2) Stream the huge review file once, keeping only reviews of those shoes
total = 0
kept = 0
per_asin = Counter()
with gzip.open(REVIEWS, "rt", encoding="utf-8") as f, open(OUT, "w", encoding="utf-8") as out:
    for line in f:
        total += 1
        if total % 1000000 == 0:
            print(f"  ...read {total:,} reviews, kept {kept:,}")
        try:
            rev = json.loads(line)
        except json.JSONDecodeError:
            continue
        asin = rev.get("asin")
        if asin not in sport_of:
            continue
        text = rev.get("reviewText")
        if not text:                     # skip star-only reviews with no text
            continue
        out.write(json.dumps({
            "asin": asin, "sport": sport_of[asin],
            "rating": rev.get("overall"), "summary": rev.get("summary"),
            "text": text, "votes": rev.get("vote"),
            "verified": rev.get("verified"), "time": rev.get("unixReviewTime"),
        }) + "\n")
        kept += 1
        per_asin[asin] += 1

print(f"\nTotal reviews read: {total:,}")
print(f"Reviews kept (with text): {kept:,}")
for sport in ("volleyball", "basketball"):
    asins = [a for a in per_asin if sport_of[a] == sport]
    n = sum(per_asin[a] for a in asins)
    print(f"  {sport}: {n:,} reviews across {len(asins):,} listings")
counts = sorted(per_asin.values(), reverse=True)
if counts:
    print(f"\nReviews per listing: max {counts[0]}, median {counts[len(counts)//2]}")
    print(f"Listings with 10+ reviews: {sum(1 for c in counts if c >= 10):,}")
    print(f"Listings with 25+ reviews: {sum(1 for c in counts if c >= 25):,}")
print(f"\nSaved to: {OUT}")
