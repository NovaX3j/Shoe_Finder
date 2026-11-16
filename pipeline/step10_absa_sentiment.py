import json
import sys
from collections import Counter
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

sys.path.insert(0, str(Path(__file__).parent))
from step8_keyword_aspects import ATTRS, prf
from gpu_power import gpu_mode

# Step 10 = for each attribute a sentence mentions, decide positive / negative /
# neutral. Model: DeBERTa-v3-large fine-tuned for aspect-based sentiment analysis
# (ABSA) on ~180k examples. We give it (sentence, attribute) and it judges THAT
# attribute only. No training here -- we only grade it.
#
# Graded on the PRACTICE stack, using OUR labels for which attributes each
# sentence mentions, so this measures the good/bad step on its own. The exam
# stack ("test") is never touched.

DATA = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(
    r"C:\Users\ASUS\Desktop\Purdue\LaunchPad")
LABELS = DATA / "scoring_reviews" / "labels.jsonl"
REPORT = DATA / "results" / "step10_absa_sentiment.txt"

MODEL_ID = "yangheng/deberta-v3-large-absa-v1.1"
# Batch size and 16-bit maths are chosen by gpu_power.py: max on the charger,
# normal on battery (bf16 = "bfloat16"; fp16 is avoided because DeBERTa-v3 can overflow in it)
CLASSES = ["+", "-", "0"]
NAMES = {"+": "positive", "-": "negative", "0": "neutral"}
MODEL_TO_LABEL = {"Positive": "+", "Negative": "-", "Neutral": "0"}
MAX_EXAMPLES = 10


class AbsaModel:
    """Wraps the DeBERTa ABSA model: predict([(sentence, attribute), ...]) -> ['+', '-', '0', ...]."""

    def __init__(self, model_id=MODEL_ID):
        self.mode = gpu_mode()
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tok = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_id).to(self.device).eval()
        self.id2label = self.model.config.id2label

    @torch.no_grad()
    def predict(self, pairs, bf16=None):
        out = []
        if bf16 is None:
            bf16 = self.mode["mixed_precision"]
        use_bf16 = bf16 and self.device == "cuda"
        batch = self.mode["infer_batch"]
        for i in range(0, len(pairs), batch):
            chunk = pairs[i:i + batch]
            enc = self.tok([s for s, _ in chunk], [a for _, a in chunk], padding=True,
                           truncation=True, max_length=256, return_tensors="pt").to(self.device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                ids = self.model(**enc).logits.argmax(-1).tolist()
            out += [MODEL_TO_LABEL[self.id2label[k]] for k in ids]
        return out


def stars_guess(stars):
    """Reference method: the review's star rating decides (4-5 good, 1-2 bad, 3 neutral)."""
    return "+" if stars >= 4 else "-" if stars <= 2 else "0"


def grade(truth, pred):
    lines = []
    acc = sum(t == p for t, p in zip(truth, pred)) / len(truth)
    lines.append(f"  Accuracy: {acc:.0%}")
    f1s = []
    for c in CLASSES:
        tp = sum(t == c and p == c for t, p in zip(truth, pred))
        fp = sum(t != c and p == c for t, p in zip(truth, pred))
        fn = sum(t == c and p != c for t, p in zip(truth, pred))
        p_, r_, f1 = prf(tp, fp, fn)
        f1s.append(f1)
        lines.append(f"  {NAMES[c]:8s}  precision {p_:4.0%}  recall {r_:4.0%}  F1 {f1:.2f}  "
                     f"(real: {tp + fn})")
    lines.append(f"  Average F1 over the 3 classes: {sum(f1s) / 3:.2f}")
    lines.append("  Confusion (rows = our label, columns = method's answer):")
    lines.append("              " + "".join(f"{NAMES[c]:>10s}" for c in CLASSES))
    for t in CLASSES:
        row = Counter(p for tt, p in zip(truth, pred) if tt == t)
        lines.append(f"    {NAMES[t]:10s}" + "".join(f"{row[p]:10d}" for p in CLASSES))
    return acc, sum(f1s) / 3, lines


def main():
    print(">>> step10_absa_sentiment.py running <<<")
    rows = [json.loads(l) for l in open(LABELS, encoding="utf-8")]
    practice = [r for r in rows if r["split"] == "tune"]
    n_reviews = len({r["review_id"] for r in practice})

    # One item per (sentence, attribute) that our labels say is mentioned
    items = [(r, a, v) for r in practice for a, v in r["labels"].items()]
    truth = [v for _, _, v in items]
    print(f"Practice stack: {n_reviews} reviews -> {len(items)} attribute mentions to judge")

    print(f"Loading {MODEL_ID} (first run downloads ~1.7 GB)...")
    absa = AbsaModel()
    print(f"Running on: {absa.device}")
    deberta = absa.predict([(r["sentence"], a) for r, a, _ in items])
    stars = [stars_guess(r["stars"]) for r, _, _ in items]

    out = [f"STEP 10 - GOOD OR BAD? Practice stack: {n_reviews} reviews, "
           f"{len(items)} attribute mentions (our labels say which attributes are mentioned)\n"]
    results = {}
    for name, pred in [("Star rating (reference)", stars), ("DeBERTa-v3-large ABSA", deberta)]:
        acc, f1, lines = grade(truth, pred)
        results[name] = (acc, f1)
        out += [f"--- {name} ---"] + lines + [""]

    out.append("DeBERTa accuracy per attribute:")
    for a in ATTRS:
        pairs = [(v, p) for (r, aa, v), p in zip(items, deberta) if aa == a]
        if pairs:
            out.append(f"  {a:11s} {sum(v == p for v, p in pairs) / len(pairs):4.0%}  ({len(pairs)} mentions)")

    wrong = [(r, a, v, p) for (r, a, v), p in zip(items, deberta) if v != p]
    out.append(f"\nDeBERTa mistakes ({len(wrong)}), first {MAX_EXAMPLES}:")
    for r, a, v, p in wrong[:MAX_EXAMPLES]:
        out.append(f"  {r['id']} {a:10s} ours {NAMES[v]:8s} DeBERTa {NAMES[p]:8s} | {r['sentence'][:85]}")

    text = "\n".join(out)
    print("\n" + text)
    REPORT.parent.mkdir(exist_ok=True)
    REPORT.write_text(text, encoding="utf-8")
    print(f"\nSaved to: {REPORT}")


if __name__ == "__main__":
    main()
