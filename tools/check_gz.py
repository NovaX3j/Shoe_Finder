import gzip
import sys
import zlib
from pathlib import Path

DATA = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(
    r"C:\Users\ASUS\Desktop\Purdue\LaunchPad")

FILES = [
    "Clothing_Shoes_and_Jewelry_5.json.gz",
    "meta_Clothing_Shoes_and_Jewelry.json.gz",
]

CHUNK = 1024 * 1024          # read 1 MB of decompressed data at a time

def check(name):
    path = DATA / "raw_data" / name
    if not path.exists():
        print(name, "-> NOT FOUND")
        return
    print("Checking", name, "(this takes a few minutes)...")
    done = 0
    try:
        with gzip.open(path, "rb") as f:
            while True:
                block = f.read(CHUNK)
                if not block:
                    break
                done += len(block)
                if done % (500 * CHUNK) < CHUNK:
                    print(f"   ...{done / 1024**3:.1f} GB decompressed so far")
    except (zlib.error, OSError, EOFError) as e:
        print(f"   BAD FILE: {e}")
        print(f"   It failed after {done / 1024**3:.2f} GB of decompressed data. Delete it and download it again.")
        return
    print(f"   OK: the whole file decompressed cleanly ({done / 1024**3:.2f} GB of text).")

for n in FILES:
    check(n)