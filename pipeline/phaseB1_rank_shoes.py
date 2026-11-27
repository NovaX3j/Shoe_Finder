"""Phase B, step 1 - which current basketball shoes have the most YouTube review material?

For each candidate shoe: search YouTube for "<shoe> review" (English, uploaded since 2025-01-01),
keep only videos whose TITLE names the shoe, then add up their comment counts (comments are what
Phase B will collect and score). Ranks shoes by usable comments.

API cost: ~101 units per shoe (search = 100, video stats = 1) of the free 10,000/day.
The API key is read from .env (git-ignored) and never printed.

  .venv\\Scripts\\python.exe -u pipeline\\phaseB1_rank_shoes.py
"""
import json
import re
import sys
from datetime import datetime
from pathlib import Path

import requests

DATA = Path(__file__).resolve().parent.parent
RESULTS = DATA / "results"
OUT = RESULTS / "phaseB1_shoe_ranking.txt"
OUT_JSON = RESULTS / "phaseB1_shoe_ranking.json"
API = "https://www.googleapis.com/youtube/v3"
SINCE = "2025-01-01T00:00:00Z"

# (display name, search query, title must match ALL of these regexes)
CANDIDATES = [
    ("Nike LeBron 23", "Nike LeBron 23", [r"lebron", r"\b(23|xxiii)\b"]),
    ("Nike KD 18", "Nike KD 18", [r"\bkd\b", r"\b18\b"]),
    ("Nike Giannis Freak 7", "Nike Freak 7", [r"freak", r"\b7\b"]),
    ("Nike Giannis Freak 8", "Nike Freak 8", [r"freak", r"\b8\b"]),
    ("Nike Giannis Immortality 4", "Giannis Immortality 4", [r"immortality", r"\b4\b"]),
    ("Nike G.T. Cut 4", "Nike GT Cut 4", [r"g\.?t\.?\s*cut", r"\b4\b"]),
    ("Nike G.T. Hustle 3", "Nike GT Hustle 3", [r"g\.?t\.?\s*hustle", r"\b3\b"]),
    ("Nike G.T. Jump 3", "Nike GT Jump 3", [r"g\.?t\.?\s*jump", r"\b3\b"]),
    ("Nike Ja 3", "Nike Ja 3", [r"\bja\b", r"\b3\b"]),
    ("Nike Ja 4", "Nike Ja 4", [r"\bja\b", r"\b4\b"]),
    ("Nike Sabrina 3", "Nike Sabrina 3", [r"sabrina", r"\b3\b"]),
    ("Nike Sabrina 4", "Nike Sabrina 4", [r"sabrina", r"\b4\b"]),
    ("Nike Book 2", "Nike Book 2", [r"\bbook\b", r"\b2\b"]),
    ("Nike A'Two", "Nike A'Two", [r"a'?\s?two"]),
    ("Nike Caitlin 1", "Nike Caitlin 1", [r"caitlin", r"\b1\b"]),
    ("Nike Kobe 6 Protro", "Kobe 6 Protro", [r"kobe", r"\b6\b"]),
    ("Jordan Luka 4", "Jordan Luka 4", [r"luka", r"\b4\b"]),
    ("Jordan Luka 5", "Jordan Luka 5", [r"luka", r"\b5\b"]),
    ("Jordan Tatum 4", "Jordan Tatum 4", [r"tatum", r"\b4\b"]),
    ("Air Jordan 40", "Air Jordan 40", [r"jordan", r"\b(40|xl)\b"]),
    ("adidas AE 2", "adidas AE 2", [r"\bae\s?2\b|anthony edwards 2"]),
    ("adidas AE 3", "adidas AE 3", [r"\bae\s?3\b|anthony edwards 3"]),
    ("adidas Harden Vol 9", "Harden Vol 9", [r"harden", r"\b9\b"]),
    ("adidas Harden Vol 10", "Harden Vol 10", [r"harden", r"\b10\b"]),
    ("adidas Dame X", "adidas Dame X", [r"\bdame\b", r"\b(x|10)\b"]),
    ("adidas Don Issue 7", "Don Issue 7", [r"\bdon\b", r"\b7\b"]),
    ("adidas Don Issue 8", "Don Issue 8", [r"\bdon\b", r"\b8\b"]),
    ("Puma MB.04", "Puma MB.04", [r"\bmb\.?\s?0?4\b"]),
    ("Puma MB.05", "Puma MB.05", [r"\bmb\.?\s?0?5\b"]),
    ("Puma All-Pro Nitro 2", "Puma All-Pro Nitro 2", [r"all[- ]?pro", r"\b2\b"]),
    ("New Balance TWO WXY v5", "New Balance Two WXY v5", [r"wxy", r"\bv?5\b"]),
    ("New Balance Kawhi V", "New Balance Kawhi 5", [r"kawhi", r"\b(5|v)\b"]),
    ("Under Armour Curry 12", "Curry 12", [r"curry", r"\b12\b"]),
    ("Under Armour Curry 13", "Curry 13", [r"curry", r"\b13\b"]),
    ("Li-Ning Way of Wade 12", "Way of Wade 12", [r"wade", r"\b12\b"]),
    ("Anta Kai 2", "Anta Kai 2", [r"\bkai\b", r"\b2\b"]),
    ("Converse Shai 001", "Converse Shai 001", [r"shai", r"\b0*1\b"]),
]


def key():
    for line in (DATA / ".env").read_text(encoding="utf-8").splitlines():
        if line.startswith("YOUTUBE_API_KEY="):
            return line.split("=", 1)[1].strip()
    sys.exit("No YOUTUBE_API_KEY in .env")


def get(endpoint, **params):
    r = requests.get(f"{API}/{endpoint}", params={**params, "key": KEY}, timeout=30)
    if r.status_code != 200:
        reason = r.json().get("error", {}).get("errors", [{}])[0].get("reason", r.status_code)
        sys.exit(f"YouTube API error on {endpoint}: {reason}")
    return r.json()


def main():
    rows = []
    for name, query, pats in CANDIDATES:
        res = get("search", part="snippet", q=f"{query} review", type="video", maxResults=50,
                  publishedAfter=SINCE, relevanceLanguage="en", order="relevance")
        vids = [(it["id"]["videoId"], it["snippet"]["title"]) for it in res.get("items", [])]
        keep = [(v, t) for v, t in vids
                if "review" in t.lower() and all(re.search(p, t.lower()) for p in pats)]
        comments = views = 0
        if keep:
            stats = get("videos", part="statistics", id=",".join(v for v, _ in keep))
            for it in stats.get("items", []):
                comments += int(it["statistics"].get("commentCount", 0))
                views += int(it["statistics"].get("viewCount", 0))
        rows.append({"shoe": name, "review_videos": len(keep), "comments": comments, "views": views,
                     "examples": [t for _, t in keep[:3]]})
        print(f"  {name:28s} {len(keep):3d} review videos  {comments:7,d} comments", flush=True)

    rows.sort(key=lambda r: -r["comments"])
    out = [f"PHASE B1 - CURRENT BASKETBALL SHOES RANKED BY YOUTUBE REVIEW COMMENTS ({datetime.now():%Y-%m-%d %H:%M})",
           f"Videos: English review videos uploaded since {SINCE[:10]} whose title names the shoe "
           "(top 50 search results per shoe, so counts are a lower bound).", "",
           f"{'rank':>4s}  {'shoe':28s} {'videos':>6s} {'comments':>9s} {'views':>12s}"]
    for i, r in enumerate(rows, 1):
        out.append(f"{i:4d}  {r['shoe']:28s} {r['review_videos']:6d} {r['comments']:9,d} {r['views']:12,d}")
    text = "\n".join(out)
    print("\n" + text)
    OUT.write_text(text, encoding="utf-8")
    OUT_JSON.write_text(json.dumps(rows, indent=1), encoding="utf-8")
    print(f"\nSaved: {OUT}")


KEY = key()
if __name__ == "__main__":
    main()
