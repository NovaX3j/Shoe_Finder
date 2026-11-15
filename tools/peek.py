import gzip
import json
from pathlib import Path

# The folder where your two downloaded files live
DATA = Path(r"C:\Users\ASUS\Desktop\Purdue\LaunchPad")

# Exact sizes (in bytes) of a complete download
EXPECTED = {
    "Clothing_Shoes_and_Jewelry_5.json.gz": 1266575454,
    "meta_Clothing_Shoes_and_Jewelry.json.gz": 1568337475,
}

def peek(filename, how_many=2):
    path = DATA / "raw_data" / filename
    if not path.exists():
        print("NOT FOUND:", path)
        return

    size = path.stat().st_size
    print(filename, "->", size, "bytes")
    if size != EXPECTED[filename]:
        print("WARNING: expected", EXPECTED[filename], "bytes. The download may be incomplete.")

    # "rt" = read the compressed file as text; one line = one record
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= how_many:
                break
            record = json.loads(line)      # turns the line into a Python dictionary
            print("KEYS:", list(record.keys()))
            print(record)
            print("-" * 60)

print("=== REVIEWS ===")
peek("Clothing_Shoes_and_Jewelry_5.json.gz")

print("=== PRODUCT INFO ===")
peek("meta_Clothing_Shoes_and_Jewelry.json.gz")