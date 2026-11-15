import json
import re
import sys
from collections import Counter
from pathlib import Path

print(">>> step4_filter_shoes.py running <<<")

# The folder where your files live (change this if you move them)
DATA = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(
    r"C:\Users\ASUS\Desktop\Purdue\LaunchPad")
SRC = DATA / "cleaned_data" / "step3_sport_candidates.jsonl"
OUT = DATA / "cleaned_data" / "step4_shoe_candidates.jsonl"

SPORTS = ("volleyball", "basketball")

# When the title starts with one of these, we know the brand
BRAND_PREFIXES = [
    ("under armour", "Under Armour"), ("ua ", "Under Armour"),
    ("air jordan", "Jordan"), ("jordan", "Jordan"), ("nike", "Nike"),
    ("adidas", "Adidas"), ("reebok", "Reebok"), ("converse", "Converse"),
    ("mizuno", "Mizuno"), ("asics", "Asics"), ("fila", "Fila"),
    ("and1", "AND1"), ("kaepa", "Kaepa"), ("puma", "Puma"),
    ("new balance", "New Balance"), ("peak", "Peak"), ("champion", "Champion"),
    ("patrick ewing", "Ewing Athletics"), ("ewing", "Ewing Athletics"),
]

def is_shoe(rec):
    c = rec.get("category", [])
    return len(c) >= 3 and c[0].startswith("Clothing, Shoes") and c[2] == "Shoes"

def match_known(text):
    text = text.strip().lower()
    for prefix, name in BRAND_PREFIXES:
        if text.startswith(prefix):
            return name
    return None

def get_brand(rec):
    brand = (rec.get("brand") or "").strip()
    if brand:
        known = match_known(brand)          # unify spellings of well-known brands
        if known:
            return known, "field"
        if brand.lower() == "bts":          # same brand, inconsistent capitalization
            return "BTS", "field"
        return brand, "field"
    known = match_known(rec.get("title") or "")
    if known:
        return known, "title"
    return "Unknown", "none"

def parse_price(text):
    # "$91.93" -> (91.93, 91.93);  "$132.31 - $250.00" -> (132.31, 250.0)
    nums = [float(n.replace(",", "")) for n in re.findall(r"\d[\d,]*\.?\d*", text or "")]
    if not nums:
        return None, None
    return min(nums), max(nums)

kept = 0
seen_asins = set()
sport_counts = Counter()
brand_counts = Counter()
brand_source = Counter()
with_price = Counter()
with_image = Counter()

with open(SRC, encoding="utf-8") as f, open(OUT, "w", encoding="utf-8") as out:
    for line in f:
        rec = json.loads(line)
        if not is_shoe(rec):
            continue
        if rec["asin"] in seen_asins:     # the dataset contains a few duplicate records
            continue
        seen_asins.add(rec["asin"])
        title = rec.get("title") or ""
        hits = [s for s in SPORTS if s in title.lower()]
        if len(hits) != 1:        # keyword must be in the title, and only one sport
            continue
        sport = hits[0]
        brand, source = get_brand(rec)
        lo, hi = parse_price(rec.get("price"))
        images = rec.get("imageURLHighRes") or []

        out.write(json.dumps({
            "asin": rec["asin"], "title": title, "brand": brand,
            "sport": sport, "price_low": lo, "price_high": hi,
            "images": images,
            "features": rec.get("feature") or [],
        }) + "\n")

        kept += 1
        sport_counts[sport] += 1
        brand_counts[(sport, brand)] += 1
        brand_source[source] += 1
        if lo is not None: with_price[sport] += 1
        if images: with_image[sport] += 1

print(f"\nShoes kept: {kept:,}")
for s in SPORTS:
    print(f"  {s}: {sport_counts[s]:,}  (with price: {with_price[s]:,}, with images: {with_image[s]:,})")
print(f"Brand found via: {dict(brand_source)}")
for s in SPORTS:
    print(f"\nTop brands for {s}:")
    shown = 0
    for (sp, b), c in brand_counts.most_common():
        if sp == s and shown < 12:
            print(f"  {c:>5}  {b}")
            shown += 1
print(f"\nSaved to: {OUT}")
