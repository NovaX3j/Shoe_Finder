import csv
import json
import sys
from collections import Counter
from pathlib import Path

print(">>> step7c_build_answer_key.py running <<<")

DATA = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(
    r"C:\Users\ASUS\Desktop\Purdue\LaunchPad")
FOLDER = DATA / "scoring_reviews"
MASTER = FOLDER / "label_reviews.jsonl"
OUT = FOLDER / "labels.jsonl"

ATTRS = ["traction", "cushioning", "support", "durability", "comfort", "fit", "looks"]
ALLOWED = {"+", "-", "0", ""}

def read_sheet(path):
    """Same reader as step 7b: works whether Excel saved commas or tabs, UTF-8 or ANSI."""
    raw = path.read_bytes()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("cp1252")
    first_line = text.splitlines()[0]
    delimiter = "\t" if first_line.count("\t") > first_line.count(",") else ","
    return list(csv.DictReader(text.splitlines(), delimiter=delimiter)), delimiter


def load(sheet_name):
    rows, _ = read_sheet(FOLDER / f"label_sheet_{sheet_name}.csv")
    who = sheet_name
    out = {}
    for row in rows:
        vals = {}
        for a in ATTRS:
            v = (row.get(a) or "").strip().replace("–", "-").replace("—", "-")
            assert v in ALLOWED, f"{who} {row['id']} {a}={v!r}: run step7b first"
            if v:
                vals[a] = v
        out[row["id"].strip()] = {"labels": vals, "notes": (row.get("notes") or "").strip()}
    return out


# Batch 1 (r001..r120): Vedant + Claude. Batch 2 (b001..b500): Claude only.
BATCHES = [
    (MASTER, {"vedant": load("vedant"), "claude": load("claude")}),
    (FOLDER / "label_reviews_batch2.jsonl", {"claude": load("claude_batch2")}),
    # Batch 3 (c001..c937): Claude only - long reviews + every review with a rare-attribute word
    (FOLDER / "label_reviews_batch3.jsonl", {"claude": load("claude_batch3")}),
]

n_rows = 0
per_split = Counter()
mentions = Counter()
seen_text = {}            # review text -> id of the copy we kept
dropped = []
with open(OUT, "w", encoding="utf-8") as out:
    for master, sheets in BATCHES:
      for line in open(master, encoding="utf-8"):
        r = json.loads(line)
        # Amazon copies a review onto every colour listing of a model, so the same
        # text can be picked twice. Keep the first copy only; otherwise one copy
        # could sit in 'tune' and another in 'test' (leakage).
        text = " ".join(r["sentences"]).strip().lower()
        if text in seen_text:
            dropped.append((r["id"], seen_text[text]))
            continue
        seen_text[text] = r["id"]
        # Overlap reviews: Vedant decided Claude's calls are final
        source = "claude" if "claude" in r["labellers"] else "vedant"
        for j, sentence in enumerate(r["sentences"], 1):
            sid = f'{r["id"]}-{j}'
            lab = sheets[source][sid]
            out.write(json.dumps({
                "id": sid, "review_id": r["id"], "model_id": r["model_id"],
                "stars": r["stars"], "group": r["group"], "split": r["split"],
                "sentence": sentence, "labels": lab["labels"],
                "labeller": source, "notes": lab["notes"],
            }) + "\n")
            n_rows += 1
            per_split[r["split"]] += 1
            for a, v in lab["labels"].items():
                mentions[(r["split"], a, v)] += 1

print(f"Duplicate reviews dropped: {len(dropped)}  (dropped id -> kept id) {dropped}")
print(f"\nSentences in answer key: {n_rows}  {dict(per_split)}")
print(f"\n{'attribute':11s} {'tune + / - / 0':>16s}   {'test + / - / 0':>16s}")
for a in ATTRS:
    t = "/".join(f"{mentions[('tune', a, v)]:2d}" for v in "+-0")
    s = "/".join(f"{mentions[('test', a, v)]:2d}" for v in "+-0")
    print(f"{a:11s} {t:>16s}   {s:>16s}")
print(f"\nSaved to: {OUT}")
