"""Print batch-3 sentences [start:end) for labelling: id|stars|group|sentence"""
import json, sys
rows = []
for l in open("scoring_reviews/label_reviews_batch3.jsonl", encoding="utf-8"):
    r = json.loads(l)
    for j, s in enumerate(r["sentences"], 1):
        rows.append((f"{r['id']}-{j}", r["stars"], s))
a, b = int(sys.argv[1]), int(sys.argv[2])
for i, st, s in rows[a:b]:
    print(f"{i}|{st}|{s}")
