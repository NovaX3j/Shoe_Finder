"""Step 10b - does DeBERTa judge good/bad better if we word the attribute differently?

Step 10 asked DeBERTa about the bare attribute name ("comfort", "fit", ...). It got many
complaints wrong when the sentence never uses that word (e.g. "my feet hurt" -> comfort
called POSITIVE in 51 of 83 comfort complaints). Here we try 3-4 wordings per attribute
on the PRACTICE stack, keep the best wording per attribute, and save the choice for Step 11.

The exam stack ("test") is never touched.

  .venv\\Scripts\\python.exe -u pipeline\\step10b_aspect_phrasing.py
"""
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from step10_absa_sentiment import LABELS, MODEL_ID, NAMES, AbsaModel, grade

DATA = Path(r"C:\Users\ASUS\Desktop\Purdue\LaunchPad")
REPORT = DATA / "results" / "step10b_aspect_phrasing.txt"
CHOICE = DATA / "results" / "step10b_best_phrasing.json"

# First wording of each list = the bare name used in Step 10 (the baseline)
WORDINGS = {
    "traction":   ["traction", "grip", "traction and grip on the court"],
    "cushioning": ["cushioning", "cushion", "cushioning and impact protection", "softness of the sole"],
    "support":    ["support", "ankle support", "support and stability", "lockdown"],
    "durability": ["durability", "how long the shoe lasts", "durability and wear"],
    "comfort":    ["comfort", "feel", "comfort and pain", "how the shoe feels on the feet"],
    "fit":        ["fit", "size", "fit and sizing", "how the shoe fits"],
    "looks":      ["looks", "appearance", "style", "color and design"],
}


def main():
    print(">>> step10b_aspect_phrasing.py running <<<")
    rows = [json.loads(l) for l in open(LABELS, encoding="utf-8")]
    practice = [r for r in rows if r["split"] == "tune"]
    items = [(r, a, v) for r in practice for a, v in r["labels"].items()]
    print(f"Practice stack: {len({r['review_id'] for r in practice})} reviews, {len(items)} attribute mentions")

    absa = AbsaModel()
    print(f"Running {MODEL_ID} on: {absa.device}")

    out = ["STEP 10b - WHICH WORDING OF EACH ATTRIBUTE WORKS BEST FOR DeBERTa? (practice stack)\n",
           "Chosen by 'balanced' = average of complaints caught and praise caught\n",
           f"{'attribute':11s} {'wording':34s} {'accuracy':>8s}  {'complaints caught':>17s}  {'praise caught':>13s}"]
    best, base_pred, best_pred, truth_all = {}, [], [], []
    for attr, wordings in WORDINGS.items():
        mine = [(r, v) for r, a, v in items if a == attr]
        truth = [v for _, v in mine]
        scores = []
        for w in wordings:
            pred = absa.predict([(r["sentence"], w) for r, _ in mine])
            acc = sum(t == p for t, p in zip(truth, pred)) / len(truth)
            neg = [p == "-" for t, p in zip(truth, pred) if t == "-"]
            pos = [p == "+" for t, p in zip(truth, pred) if t == "+"]
            neg_r = sum(neg) / len(neg) if neg else 0
            pos_r = sum(pos) / len(pos) if pos else 0
            # Judge wordings on complaints AND praise equally: praise outnumbers complaints
            # ~2.3 to 1, so plain accuracy would reward a wording that misses complaints.
            balanced = (neg_r + pos_r) / 2
            scores.append((balanced, w, pred))
            out.append(f"{attr:11s} {w:34s} {acc:8.0%}  {neg_r:9.0%} of {len(neg):3d}  {pos_r:6.0%} of {len(pos):3d}"
                       f"   balanced {balanced:4.0%}")
            print(out[-1], flush=True)
        # keep the bare name unless another wording is clearly better (>= 1 point balanced)
        bal0 = scores[0][0]
        top = max(scores, key=lambda s: s[0])
        pick = top if top[0] >= bal0 + 0.01 else scores[0]
        best[attr] = pick[1]
        out.append(f"{'':11s} -> chosen: '{pick[1]}'\n")
        base_pred += scores[0][2]
        best_pred += pick[2]
        truth_all += truth

    out.append("=== All attributes together ===")
    for name, pred in [("Step 10 (bare names)", base_pred), ("Step 10b (best wording each)", best_pred)]:
        acc, f1, lines = grade(truth_all, pred)
        out += [f"--- {name} ---"] + lines + [""]
    out.append("Note: the wording was chosen on these same practice results, so this is slightly optimistic.")

    text = "\n".join(out)
    REPORT.write_text(text, encoding="utf-8")
    CHOICE.write_text(json.dumps(best, indent=2), encoding="utf-8")
    print("\n" + "\n".join(out[-30:]))
    print(f"\nSaved to: {REPORT}\nChosen wordings: {CHOICE}")


if __name__ == "__main__":
    main()
