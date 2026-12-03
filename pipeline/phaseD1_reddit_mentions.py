"""Phase D1 - find every Reddit comment/post that names a basketball shoe model.

Source (Vedant 2026-11-27, advisor permission): Pushshift per-subreddit dumps, top-40k subreddits
2005-06 to 2024-12 (Academic Torrents 1614740ac8c94505e4ecb9d88be8bed7b6afddd4), 13 subreddits in
raw_data/reddit/subreddits24/*.zst (zstandard ndjson; read with Python 3.14's built-in zstd).

Shoe catalogue: performance basketball lines with their real model numbers (KD 1-17, GT Cut 1-3,
Harden Vol. 1-8, ...). Numbers outside a line's real range are ignored ("KD 30 points" is not a shoe).
In the general basketball subreddits (no shoe focus) a text must also contain a shoe word, so
"LeBron 20 points" in r/Basketball does not count.

Output: data_reddit/mentions.jsonl (one line per text: id, subreddit, author, time, shoes, text)
        results/phaseD1_reddit_mentions.txt (per-shoe counts: texts, different authors, subreddits)

  .venv\\Scripts\\python.exe -u pipeline\\phaseD1_reddit_mentions.py
"""
import json
import os
import re
import sys
import time
from collections import Counter, defaultdict
from compression import zstd
from multiprocessing import Pool
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent
RAW = DATA / "raw_data" / "reddit" / "reddit" / "subreddits24"
OUT_DIR = DATA / "data_reddit"
OUT = OUT_DIR / "mentions.jsonl"
REPORT = DATA / "results" / "phaseD1_reddit_mentions.txt"
GENERAL = {"Basketball", "BasketballTips", "Hooping", "superhoops"}       # need a shoe word too
SHOE_WORD = re.compile(r"\b(shoes?|sneakers?|kicks|traction|cushion\w*|grip|hoop(ing)? in|play(ing)? in|wear(ing)?)\b", re.I)
SKIP_AUTHORS = {"AutoModerator", "[deleted]"}

ROMAN = {r: i for i, r in enumerate(
    "i ii iii iv v vi vii viii ix x xi xii xiii xiv xv xvi xvii xviii xix xx xxi xxii xxiii xxiv xxv xxvi xxvii "
    "xxviii xxix xxx xxxi xxxii xxxiii xxxiv xxxv xxxvi xxxvii xxxviii xxxix".split(), 1)}
N = r"(?:\s|-|\.)?\s*(\d{1,2}|" + "|".join(sorted(ROMAN, key=len, reverse=True)) + r")(?:'?s)?\b"   # "KD 15s", "Kobe 6's"
PLURAL = r"(?:'?s)?\b"                                                                     # "Hyperdunks", "AF1s"

# (brand, display line, regex for the line name, lowest number, highest number); None = no number
LINES = [
    ("Nike", "KD", r"\b(?:nike\s+)?(?:zoom\s+)?kd", 1, 17), ("Nike", "KD Trey 5", r"\bkd\s*trey\s*5", 1, 10),
    ("Nike", "LeBron", r"\b(?:nike\s+)?lebron", 1, 22), ("Nike", "LeBron Witness", r"\blebron\s+witness", 1, 8),
    ("Nike", "LeBron NXXT Gen", r"\blebron\s+nxxt\s*gen", None, None),
    ("Nike", "LeBron Soldier", r"\b(?:lebron\s+)?soldier", 1, 14),
    ("Nike", "Kobe", r"\b(?:nike\s+)?(?:zoom\s+)?kobe(?:\s+protro)?", 1, 11),
    ("Nike", "Kobe AD", r"\bkobe\s+a\.?d\.?\b", None, None),
    ("Nike", "Kyrie", r"\bkyrie", 1, 8), ("Nike", "Kyrie Low", r"\bkyrie\s+low", 1, 5),
    ("Nike", "Kyrie Infinity", r"\bkyrie\s+infinity", None, None), ("Nike", "Kyrie Flytrap", r"\bkyrie\s+flytrap", 1, 6),
    ("Nike", "PG", r"\bpg", 1, 6), ("Nike", "Zoom Freak", r"\b(?:zoom\s+)?freak", 1, 6),
    ("Nike", "Giannis Immortality", r"\b(?:giannis\s+)?immortality", 1, 4),
    ("Nike", "Ja", r"\bja\b(?=\s*[123]\b)", 1, 3), ("Nike", "Sabrina", r"\bsabrina", 1, 3),
    ("Nike", "Book", r"\b(?:devin\s+)?book(?=\s*1\b)", 1, 1),
    ("Nike", "G.T. Cut", r"\b(?:air\s+zoom\s+)?g\.?t\.?\s*cut", 1, 3), ("Nike", "G.T. Jump", r"\bg\.?t\.?\s*jump", 1, 2),
    ("Nike", "G.T. Hustle", r"\bg\.?t\.?\s*hustle", 1, 3), ("Nike", "G.T. Run", r"\bg\.?t\.?\s*run", 1, 2),
    ("Nike", "Hyperdunk", r"\bhyperdunk", None, None), ("Nike", "Zoom Rize", r"\bzoom\s+rize", 1, 2),
    ("Nike", "Precision", r"\b(?:nike\s+)?precision", 1, 7), ("Nike", "Renew Elevate", r"\brenew\s+elevate", 1, 3),
    ("Nike", "Cosmic Unity", r"\bcosmic\s+unity", 1, 3), ("Nike", "Air Zoom BB NXT", r"\bbb\s*nxt", None, None),
    ("Nike", "Air Max Impact", r"\bair\s+max\s+impact", 1, 4), ("Nike", "Alphadunk", r"\balpha\s*dunk", None, None),
    ("Nike", "Foamposite", r"\bfoamposite", None, None), ("Nike", "Penny", r"\b(?:air\s+)?penny", 1, 6),
    ("Nike", "Air Force 1", r"\b(?:air\s+force|af)\s*1\b|\baf1s?\b", None, None),
    ("Nike", "Air Max Penny", r"\bair\s+max\s+penny", None, None),
    ("Jordan", "Air Jordan", r"\b(?:air\s+)?jordan|\baj", 1, 39),
    ("Jordan", "Luka", r"\bluka", 1, 3), ("Jordan", "Zion", r"\bzion", 1, 3), ("Jordan", "Tatum", r"\btatum", 1, 3),
    ("Jordan", "Why Not", r"\bwhy\s*not\s*(?:zer0?|0)?\.?", 1, 6), ("Jordan", "Westbrook One Take", r"\bone\s+take", 1, 5),
    ("Jordan", "Max Aura", r"\bmax\s+aura", 1, 5), ("Jordan", "Stay Loyal", r"\bstay\s+loyal", 1, 3),
    ("Jordan", "Jumpman", r"\bjumpman\s+(?:two\s+trey|mvp|pro|hustle|diamond)", None, None),
    ("Adidas", "Harden Vol.", r"\bharden(?:\s+vol\.?(?:ume)?)?", 1, 8), ("Adidas", "Dame", r"\bdame", 1, 9),
    ("Adidas", "D.O.N. Issue", r"\bd\.?o\.?n\.?\s*issue", 1, 6), ("Adidas", "Trae Young", r"\btrae(?:\s+young)?", 1, 4),
    ("Adidas", "Anthony Edwards (AE)", r"\b(?:anthony\s+edwards|ae)", 1, 1), ("Adidas", "Exhibit", r"\bexhibit\s+[abc]\b", None, None),
    ("Adidas", "Adizero Select", r"\badizero\s+select", None, None), ("Adidas", "Crazy", r"\bcrazy\s*(?:byw|explosive|light|x|8|1|97)\b", None, None),
    ("Adidas", "Pro Bounce", r"\bpro\s+bounce", None, None), ("Adidas", "Dame Certified", r"\bdame\s+certified", None, None),
    ("Adidas", "Front Court", r"\bfront\s*court", None, None), ("Adidas", "Rose", r"\b(?:d\s*)?rose", 1, 11),
    ("Adidas", "Ownthegame", r"\bown\s*the\s*game", None, None), ("Adidas", "Marquee Boost", r"\bmarquee\s+boost", None, None),
    ("Adidas", "Pro Model", r"\bpro\s+model", None, None), ("Adidas", "Forum", r"\b(?:adidas\s+)?forum\s+(?:low|mid|hi)", None, None),
    ("Under Armour", "Curry", r"\b(?:ua\s+)?curry(?:\s+flow)?", 1, 12), ("Under Armour", "Curry Fox", r"\bcurry\s+fox", 1, 1),
    ("Under Armour", "Embiid", r"\bembiid\s+(?:one|1|2)\b", None, None), ("Under Armour", "Spawn", r"\b(?:ua\s+)?spawn", 1, 6),
    ("Under Armour", "Lockdown", r"\b(?:ua\s+)?lockdown", 1, 7), ("Under Armour", "Jet", r"\bua\s+jet", None, None),
    ("Under Armour", "HOVR Havoc", r"\bhavoc", 1, 5), ("Under Armour", "Flow FUTR X", r"\bfutr\s*x", 1, 4),
    ("Under Armour", "Flow Breakthru", r"\bbreakthru", 1, 4),
    ("Puma", "MB.0x (LaMelo)", r"\b(?:puma\s+)?mb\.?\s*0", 1, 4), ("Puma", "Clyde All-Pro", r"\bclyde\s+all[- ]?pro", None, None),
    ("Puma", "All-Pro Nitro", r"\ball[- ]?pro\s+nitro", None, None), ("Puma", "Rise Nitro", r"\brise\s+nitro", None, None),
    ("Puma", "Fusion Nitro", r"\bfusion\s+nitro", None, None), ("Puma", "Court Rider", r"\bcourt\s+rider", None, None),
    ("Puma", "Scoot Zeros", r"\bscoot\s+zeros", None, None), ("Puma", "Stewie", r"\bstewie", 1, 3),
    ("Puma", "TRC Blaze", r"\btrc\s+blaze", None, None), ("Puma", "Playmaker Pro", r"\bplaymaker\s+pro", None, None),
    ("New Balance", "TWO WXY", r"\btwo\s*wxy(?:\s*v)?", 1, 5), ("New Balance", "Kawhi", r"\b(?:nb\s+)?kawhi", 1, 4),
    ("New Balance", "Hesi Low", r"\bhesi\s+low", None, None), ("New Balance", "Fresh Foam BB", r"\bfresh\s+foam\s+bb", None, None),
    ("New Balance", "OMN1S", r"\bomn1s", None, None),
    ("Anta", "KT (Klay)", r"\b(?:anta\s+)?kt", 1, 10), ("Anta", "Kai", r"\b(?:anta\s+)?kai(?=\s*1\b)", 1, 1),
    ("Anta", "Shock Wave", r"\bshock\s*wave", 1, 5),
    ("Li-Ning", "Way of Wade", r"\b(?:way\s+of\s+wade|wow)", 1, 11), ("Li-Ning", "Yu Shuai", r"\byu\s*shuai", 1, 17),
    ("Li-Ning", "Speed", r"\bli[- ]?ning\s+speed", 1, 11), ("Li-Ning", "All City", r"\ball\s*city", 1, 12),
    ("Converse", "All Star Pro BB", r"\ball\s*star\s+pro\s+bb", None, None), ("Converse", "Shai 001", r"\bshai\s*001", None, None),
    ("Rigorer", "Austin Reaves AR", r"\brigorer\s+ar", 1, 2), ("361", "Big3", r"\bbig\s*3\s*(?:future|quick|6|5|4|3)\b", None, None),
]
# key word(s) that MUST appear (lower case) before a line's pattern is tried - the speed trick:
# a text only runs the 1-3 patterns whose key word it contains instead of all ~95
ANCHORS = {"Air Zoom BB NXT": ["nxt"], "Alphadunk": ["dunk"], "Air Force 1": ["force", "af"],
           "Air Jordan": ["jordan", "aj"], "Westbrook One Take": ["take"], "Trae Young": ["trae"],
           "Anthony Edwards (AE)": ["edwards", "ae"], "Ownthegame": ["game"], "Flow FUTR X": ["futr"],
           "MB.0x (LaMelo)": ["mb"], "TWO WXY": ["wxy"], "KT (Klay)": ["kt"], "Way of Wade": ["wade", "wow"],
           "Austin Reaves AR": ["rigorer"], "Big3": ["big"], "Zoom Rize": ["rize"], "Kobe AD": ["kobe"],
           "LeBron NXXT Gen": ["nxxt"], "Curry Fox": ["fox"], "Court Rider": ["rider"], "All Star Pro BB": ["star"],
           "Why Not": ["why"], "Speed": ["speed"], "All City": ["city"]}
PATTERNS = []
for brand, line, rx, lo, hi in LINES:
    anchors = ANCHORS.get(line) or [max(re.findall(r"[a-z0-9]+", line.lower()), key=len)]
    PATTERNS.append((brand, line, re.compile("(?:" + rx + ")" + (N if lo else PLURAL), re.I), lo, hi, anchors))


def find_shoes(text):
    low = text.lower()
    found = set()
    for brand, line, p, lo, hi, anchors in PATTERNS:
        if not any(a in low for a in anchors):
            continue
        for m in p.finditer(text):
            if lo is None:
                found.add(f"{brand} {line}")
                continue
            raw = m.group(1).lower()
            if not raw.isdigit() and line != "Air Jordan":
                continue                                   # roman numerals only for Jordans
            n = int(raw) if raw.isdigit() else ROMAN[raw]
            if lo <= n <= hi:
                found.add(f"{brand} {line} {n}")
    return found


def scan_batch(args):
    sub, kind, lines = args
    rows = []
    for line in lines:
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if r.get("author") in SKIP_AUTHORS:
            continue
        text = r.get("body", "") if kind == "comments" else f"{r.get('title', '')}\n{r.get('selftext', '')}"
        if not text or text in ("[deleted]", "[removed]") or len(text) < 15:
            continue
        if sub in GENERAL and not SHOE_WORD.search(text):
            continue
        shoes = find_shoes(text)
        if shoes:
            rows.append({"id": r.get("id"), "sub": sub, "kind": kind, "author": r.get("author"),
                         "time": int(float(r.get("created_utc") or 0)), "score": r.get("score"),
                         "shoes": sorted(shoes), "text": text})
    return len(lines), rows


def batches(files, size=4000):
    """Stream every file in chunks of lines, so all CPU cores share even the one huge r/Sneakers file."""
    for path in files:
        sub, kind = path.stem.rsplit("_", 1)
        buf = []
        with zstd.open(path, "rt", encoding="utf-8", errors="replace") as f:
            for line in f:
                buf.append(line)
                if len(buf) == size:
                    yield sub, kind, buf
                    buf = []
        if buf:
            yield sub, kind, buf


def main():
    files = sorted(RAW.glob("*.zst"), key=lambda p: -p.stat().st_size)
    print(f"{len(files)} files, {sum(p.stat().st_size for p in files) / 1e9:.2f} GB compressed", flush=True)
    OUT_DIR.mkdir(exist_ok=True)
    t0, total, kept, last = time.time(), 0, 0, 0
    per_texts, per_auth, per_sub = Counter(), defaultdict(set), defaultdict(Counter)
    with Pool(max(1, (os.cpu_count() or 4) - 2)) as pool, open(OUT, "w", encoding="utf-8") as out:
        for n, rows in pool.imap(scan_batch, batches(files), chunksize=2):
            total += n
            kept += len(rows)
            for r in rows:
                out.write(json.dumps(r, ensure_ascii=False) + "\n")
                for s in r["shoes"]:
                    per_texts[s] += 1
                    per_auth[s].add(r["author"])
                    per_sub[s][r["sub"]] += 1
            if total - last >= 2_000_000:
                last = total
                print(f"  {total:>12,} texts read, {kept:>9,} name a shoe  ({time.time() - t0:.0f}s)", flush=True)
    auth = {s: len(a) for s, a in per_auth.items()}
    out = [f"PHASE D1 - Reddit texts naming a basketball shoe ({time.strftime('%Y-%m-%d %H:%M')}, {time.time() - t0:.0f}s)",
           f"Texts read: {total:,} | naming at least one shoe: {kept:,} | different shoe models: {len(per_texts)}",
           "Shoe models with at least N different authors: " + ", ".join(
               f">={k}: {sum(v >= k for v in auth.values())}" for k in (3, 10, 25, 50, 100)), "",
           f"{'shoe model':36s} {'texts':>7s} {'authors':>8s}  top subreddits"]
    for s, c in per_texts.most_common():
        out.append(f"{s:36s} {c:7d} {auth[s]:8d}  " + ", ".join(f"{k} {v}" for k, v in per_sub[s].most_common(3)))
    REPORT.write_text("\n".join(out), encoding="utf-8")
    print("\n".join(out[:4] + out[5:45]))
    print(f"\nSaved: {OUT} ({OUT.stat().st_size / 1e6:.0f} MB), report {REPORT}")


if __name__ == "__main__":
    sys.exit(main())
