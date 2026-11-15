import csv
import json
import sys
from collections import Counter
from pathlib import Path

print(">>> step7b_check_labels.py running <<<")

DATA = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(
    r"C:\Users\ASUS\Desktop\Purdue\LaunchPad")
FOLDER = DATA / "scoring_reviews"
MASTER = FOLDER / "label_reviews.jsonl"
SHEETS = {"vedant": FOLDER / "label_sheet_vedant.csv",
          "claude": FOLDER / "label_sheet_claude.csv"}

ATTRS = ["traction", "cushioning", "support", "durability", "comfort", "fit", "looks"]
ALLOWED = {"+", "-", "0", ""}


def read_sheet(path):
    """Read a label sheet whether Excel saved it with commas or tabs, UTF-8 or ANSI."""
    raw = path.read_bytes()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("cp1252")             # Excel's "ANSI" encoding on Windows
    first_line = text.splitlines()[0]
    delimiter = "\t" if first_line.count("\t") > first_line.count(",") else ","
    rows = list(csv.DictReader(text.splitlines(), delimiter=delimiter))
    return rows, delimiter


# 1) Which sentence ids each person should have labelled
expected = {"vedant": set(), "claude": set()}
for line in open(MASTER, encoding="utf-8"):
    r = json.loads(line)
    for who in r["labellers"]:
        for j in range(1, len(r["sentences"]) + 1):
            expected[who].add(f'{r["id"]}-{j}')

# 2) Validate each sheet
labels = {}          # who -> {sentence id: {attr: value}}
problems = 0
for who, path in SHEETS.items():
    rows, delim = read_sheet(path)
    print(f"\n{path.name}: {len(rows)} rows, separator {'TAB' if delim == chr(9) else 'comma'}")
    labels[who] = {}
    for row in rows:
        sid = (row.get("id") or "").strip()
        vals = {}
        for a in ATTRS:
            v = (row.get(a) or "").strip()
            if v in ("–", "—"):                 # en/em dash typed instead of minus
                v = "-"
            if v not in ALLOWED:
                print(f"  TYPO  {sid}  {a} = {v!r}  (allowed: + - 0 or blank)")
                problems += 1
            vals[a] = v
        labels[who][sid] = vals
    missing = expected[who] - set(labels[who])
    extra = set(labels[who]) - expected[who]
    if missing:
        print(f"  MISSING rows: {sorted(missing)}"); problems += len(missing)
    if extra:
        print(f"  UNEXPECTED rows: {sorted(extra)}"); problems += len(extra)
    filled = Counter(v for s in labels[who].values() for v in s.values() if v)
    empty_rows = sum(1 for s in labels[who].values() if not any(s.values()))
    print(f"  labels: {dict(filled)}   rows with no attribute: {empty_rows}")

print(f"\nProblems found: {problems}")

# 3) Agreement on the overlap (sentences both people labelled)
both = sorted(set(labels["vedant"]) & set(labels["claude"]))
pairs = [(labels["vedant"][s][a], labels["claude"][s][a], s, a) for s in both for a in ATTRS]
n = len(pairs)
agree = sum(v == c for v, c, _, _ in pairs)
p_observed = agree / n

# Cohen's kappa: how much better than chance? Chance agreement = sum over each
# category of P(Vedant uses it) * P(Claude uses it).
cats = ["", "+", "-", "0"]
pv = Counter(v for v, _, _, _ in pairs)
pc = Counter(c for _, c, _, _ in pairs)
p_chance = sum((pv[k] / n) * (pc[k] / n) for k in cats)
kappa = (p_observed - p_chance) / (1 - p_chance) if p_chance < 1 else 1.0

# Same idea, but only "is the attribute mentioned at all?" (ignores + / - / 0)
det = [(v != "", c != "") for v, c, _, _ in pairs]
d_obs = sum(x == y for x, y in det) / n
d_v, d_c = sum(x for x, _ in det) / n, sum(y for _, y in det) / n
d_chance = d_v * d_c + (1 - d_v) * (1 - d_c)
d_kappa = (d_obs - d_chance) / (1 - d_chance) if d_chance < 1 else 1.0

print(f"\nOverlap: {len(both)} sentences x {len(ATTRS)} attributes = {n} cells")
print(f"  Raw agreement:            {p_observed:.1%}  (chance alone would give {p_chance:.1%})")
print(f"  Cohen's kappa (full):     {kappa:.2f}")
print(f"  Kappa, mentioned or not:  {d_kappa:.2f}")

dis = [(s, a, v, c) for v, c, s, a in pairs if v != c]
print(f"\nDisagreements ({len(dis)}):")
sentence_of = {}
for line in open(MASTER, encoding="utf-8"):
    r = json.loads(line)
    for j, t in enumerate(r["sentences"], 1):
        sentence_of[f'{r["id"]}-{j}'] = t
for s, a, v, c in dis:
    print(f"  {s}  {a:10s} Vedant {v or 'blank':5s} Claude {c or 'blank':5s} | {sentence_of[s][:90]}")
