"""Amazon Reviews 2023 -> the same files Steps 3 and 5 make, in a separate folder (data2023/).

Why (Vedant 2026-11-27): the original data is the 2018 "5-core" cut (only reviewers with 5+
reviews, products up to 2018). The 2023 release (McAuley Lab, same research licence) has EVERY
review up to Sep 2023 -> many more reviews and newer shoe models.

  stage "meta":    raw 2023 product file  -> data2023/cleaned_data/step3_sport_candidates.jsonl
                   (field names converted to the 2018 ones, so Step 4 runs unchanged)
  stage "reviews": raw 2023 review file   -> data2023/cleaned_data/step5_shoe_reviews.jsonl
                   (reads Step 4's output; same fields as Step 5 writes)

Full order (the raw files can be deleted afterwards - re-download takes ~6 min):
  python pipeline\\step3_5_amazon2023.py meta
  python pipeline\\step4_filter_shoes.py data2023
  python pipeline\\step3_5_amazon2023.py reviews
  python pipeline\\step6_group_models.py data2023
  python pipeline\\step11_shoe_scores.py --data 2023

Nothing in the original cleaned_data/ or the answer key is touched.
"""
import json
import sys
from collections import Counter
from pathlib import Path

DATA = Path(r"C:\Users\ASUS\Desktop\Purdue\LaunchPad")
RAW = DATA / "raw_data" / "amazon2023" / "raw"
META = RAW / "meta_categories" / "meta_Clothing_Shoes_and_Jewelry.jsonl"
REVIEWS = RAW / "review_categories" / "Clothing_Shoes_and_Jewelry.jsonl"
OUT_DIR = DATA / "data2023" / "cleaned_data"
KEYWORDS = ("volleyball", "basketball")     # same as Step 3 (Step 4 then keeps one sport per title)


def flat(v):
    return " ".join(str(x) for x in v) if isinstance(v, list) else str(v or "")


def meta():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / "step3_sport_candidates.jsonl"
    total = matched = 0
    with open(META, encoding="utf-8") as f, open(out_path, "w", encoding="utf-8") as out:
        for line in f:
            total += 1
            if total % 1_000_000 == 0:
                print(f"  ...read {total:,} products, {matched:,} matches", flush=True)
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            text = (flat(r.get("title")) + " " + flat(r.get("features")) + " " + flat(r.get("description"))).lower()
            hits = [k for k in KEYWORDS if k in text]
            if not hits:
                continue
            matched += 1
            price = r.get("price")
            out.write(json.dumps({              # 2018 field names, so Step 4 runs unchanged
                "asin": r["parent_asin"], "title": r.get("title"), "brand": r.get("store") or "",
                "feature": r.get("features") or [], "description": r.get("description") or [],
                "category": r.get("categories") or [],
                "price": f"${price}" if isinstance(price, (int, float)) else (price or ""),
                "imageURL": [i.get("large") for i in (r.get("images") or []) if i.get("large")],
                "details": r.get("details") or {}, "average_rating": r.get("average_rating"),
                "rating_number": r.get("rating_number"), "matched_keywords": hits,
            }) + "\n")
    print(f"Products read: {total:,} | mentioning basketball/volleyball: {matched:,} -> {out_path}")


def reviews():
    shoes = OUT_DIR / "step4_shoe_candidates.jsonl"
    sport_of = {}
    for line in open(shoes, encoding="utf-8"):
        rec = json.loads(line)
        sport_of[rec["asin"]] = rec["sport"]
    print(f"Looking for reviews of {len(sport_of):,} shoe products", flush=True)
    out_path = OUT_DIR / "step5_shoe_reviews.jsonl"
    total = kept = 0
    per = Counter()
    with open(REVIEWS, encoding="utf-8") as f, open(out_path, "w", encoding="utf-8") as out:
        for line in f:
            total += 1
            if total % 5_000_000 == 0:
                print(f"  ...read {total:,} reviews, kept {kept:,}", flush=True)
            # fast pre-check: read the product id straight from the text and only decode the
            # JSON of reviews for our shoes (~0.1% of 66M lines). Same result, several x faster.
            k = line.find('"parent_asin": "')
            if k < 0 or line[k + 16:line.find('"', k + 16)] not in sport_of:
                continue
            try:
                rev = json.loads(line)
            except json.JSONDecodeError:
                continue
            asin = rev.get("parent_asin")
            if asin not in sport_of or not rev.get("text"):
                continue
            out.write(json.dumps({                # same fields as Step 5
                "asin": asin, "sport": sport_of[asin], "rating": str(rev.get("rating")),
                "summary": rev.get("title"), "text": rev["text"], "votes": str(rev.get("helpful_vote")),
                "verified": str(rev.get("verified_purchase")), "time": str(int(rev.get("timestamp", 0)) // 1000),
            }) + "\n")
            kept += 1
            per[sport_of[asin]] += 1
    print(f"Reviews read: {total:,} | kept: {kept:,} {dict(per)} -> {out_path}")


if __name__ == "__main__":
    {"meta": meta, "reviews": reviews}[sys.argv[1]]()
