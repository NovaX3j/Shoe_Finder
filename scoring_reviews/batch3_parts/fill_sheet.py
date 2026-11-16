"""Write the batch-3 labels from partNN.py files into label_sheet_claude_batch3.csv, with checks."""
import csv, glob, importlib.util
from collections import Counter
L = {}
for f in sorted(glob.glob("scoring_reviews/batch3_parts/part*.py")):
    spec = importlib.util.spec_from_file_location("p", f); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    dup = set(L) & set(m.L)
    assert not dup, f"{f}: ids labelled twice: {dup}"
    L.update(m.L)
p = "scoring_reviews/label_sheet_claude_batch3.csv"
rows = list(csv.reader(open(p, encoding="utf-8-sig")))
hdr = rows[0]; attrs = hdr[4:11]; ids = {r[0] for r in rows[1:]}
unknown = set(L) - ids
assert not unknown, f"ids not in sheet: {sorted(unknown)[:10]}"
for r in rows[1:]:
    for a in attrs: r[hdr.index(a)] = ""
    labs, note = L.get(r[0], ("", ""))
    seen = set()
    for kv in labs.split():
        a, v = kv.split("=")
        assert a in attrs and v in ("+", "-", "0"), (r[0], kv)
        assert a not in seen, f"{r[0]}: {a} given twice"
        seen.add(a); r[hdr.index(a)] = v
    r[hdr.index("notes")] = note
with open(p, "w", encoding="utf-8-sig", newline="") as f:
    csv.writer(f).writerows(rows)
c = Counter((a, r[hdr.index(a)]) for r in rows[1:] for a in attrs if r[hdr.index(a)])
print(f"sentences {len(rows)-1}, labelled {sum(1 for r in rows[1:] if any(r[4:11]))}, label entries in parts {len(L)}")
for a in attrs: print(f"  {a:11s} + {c[(a,'+')]:4d}  - {c[(a,'-')]:4d}  0 {c[(a,'0')]:4d}")
