import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from datasets import Dataset
from setfit import SetFitModel, Trainer, TrainingArguments
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).parent))
from step8_keyword_aspects import ATTRS, tag, prf   # reuse the Step 8 baseline

# Step 9 = find which attribute(s) a sentence is about, with SetFit.
# SetFit = a pretrained sentence-embedding model, fine-tuned on OUR labelled
# practice reviews. Graded with 5-fold cross-validation on the PRACTICE stack;
# the exam stack ("test") is never touched.

DATA = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(
    r"C:\Users\ASUS\Desktop\Purdue\LaunchPad")
LABELS = DATA / "scoring_reviews" / "labels.jsonl"
REPORT = DATA / "results" / "step9_setfit_aspects.txt"
MODEL_DIR = DATA / "models"

CANDIDATES = {
    "MiniLM": "sentence-transformers/all-MiniLM-L6-v2",   # small and fast
    "MPNet": "sentence-transformers/all-mpnet-base-v2",   # bigger, usually more accurate
}
N_FOLDS = 5
SEED = 42
ARGS = dict(
    batch_size=16,
    num_epochs=1,
    num_iterations=20,        # sentence pairs generated per training sentence
    sampling_strategy="oversampling",
    seed=SEED,
    report_to="none",
    save_strategy="no",
    show_progress_bar=False,
)
MAX_EXAMPLES = 6


def train(model_id, texts, y):
    model = SetFitModel.from_pretrained(model_id, multi_target_strategy="one-vs-rest")
    ds = Dataset.from_dict({"text": texts, "label": [list(map(int, row)) for row in y]})
    Trainer(model=model, args=TrainingArguments(**ARGS), train_dataset=ds).train()
    return model


def predict(model, texts):
    p = model.predict(texts)
    return np.array(p.cpu() if hasattr(p, "cpu") else p, dtype=int)


def scores(y_true, y_pred, groups):
    """Per attribute: precision, recall, F1, recall on random reviews, real mentions."""
    rows = {}
    for j, a in enumerate(ATTRS):
        t, p = y_true[:, j] == 1, y_pred[:, j] == 1
        tp, fp, fn = int((t & p).sum()), int((~t & p).sum()), int((t & ~p).sum())
        r = groups == "random"
        _, rr, _ = prf(int((t & p & r).sum()), int((~t & p & r).sum()), int((t & ~p & r).sum()))
        rows[a] = (*prf(tp, fp, fn), rr, int(t.sum()))
    return rows


def main():
    print(">>> step9_setfit_aspects.py running <<<")
    print(f"GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none - running on CPU (slow)'}")

    rows = [json.loads(l) for l in open(LABELS, encoding="utf-8")]
    practice = [r for r in rows if r["split"] == "tune"]
    texts = [r["sentence"] for r in practice]
    y = np.array([[1 if a in r["labels"] else 0 for a in ATTRS] for r in practice])
    review_ids = [r["review_id"] for r in practice]
    groups = np.array([r["group"] for r in practice])
    print(f"Practice stack: {len(set(review_ids))} reviews")

    # Keyword baseline on the same sentences (no training, so no folds needed)
    kw_pred = np.array([[1 if a in tag(t) else 0 for a in ATTRS] for t in texts])
    results = {"Keywords (Step 8)": scores(y, kw_pred, groups)}
    oof_preds = {}

    # Cross-validation: split BY REVIEW so one review never sits on both sides
    folds = list(GroupKFold(n_splits=N_FOLDS).split(texts, y, groups=review_ids))
    for name, model_id in CANDIDATES.items():
        oof = np.zeros_like(y)
        start = time.time()
        for k, (tr, te) in enumerate(folds, 1):
            model = train(model_id, [texts[i] for i in tr], y[tr])
            oof[te] = predict(model, [texts[i] for i in te])
            print(f"  {name}: fold {k}/{N_FOLDS} done ({time.time() - start:.0f}s so far)")
            del model
            torch.cuda.empty_cache()
        results[f"SetFit + {name}"] = scores(y, oof, groups)
        oof_preds[name] = oof

    # Report
    out = [f"STEP 9 - FINDING THE ATTRIBUTE: practice stack, {len(set(review_ids))} reviews, "
           f"{N_FOLDS}-fold cross-validation (split by review)\n"]
    out.append("F1 per attribute (higher is better; 1.00 = perfect):")
    out.append(f"{'attribute':11s} " + " ".join(f"{m:>20s}" for m in results) + f" {'real mentions':>14s}")
    for a in ATTRS:
        out.append(f"{a:11s} " + " ".join(f"{results[m][a][2]:20.2f}" for m in results)
                   + f" {results['Keywords (Step 8)'][a][4]:14d}")
    avg = {m: np.mean([results[m][a][2] for a in ATTRS]) for m in results}
    out.append(f"{'AVERAGE F1':11s} " + " ".join(f"{avg[m]:20.2f}" for m in results))

    for m in results:
        out.append(f"\n{m}: precision / recall / recall on random reviews")
        for a in ATTRS:
            p, r, f1, rr, n = results[m][a]
            out.append(f"  {a:11s} {p:5.0%} / {r:5.0%} / {rr:5.0%}")

    best = max((m for m in results if m.startswith("SetFit")), key=lambda m: avg[m])
    best_name = best.replace("SetFit + ", "")
    out.append(f"\nWINNER: {best} (average F1 {avg[best]:.2f} vs keywords {avg['Keywords (Step 8)']:.2f})")

    # Mistakes the winner still makes (out-of-fold, so on reviews it did not train on)
    oof = oof_preds[best_name]
    for j, a in enumerate(ATTRS):
        fa = [i for i in range(len(texts)) if oof[i, j] and not y[i, j]]
        ms = [i for i in range(len(texts)) if y[i, j] and not oof[i, j]]
        out.append(f"\n=== {a.upper()} ({best}) === false alarms {len(fa)}, misses {len(ms)}")
        for i in fa[:MAX_EXAMPLES]:
            really = ", ".join(practice[i]["labels"]) or "no attribute"
            out.append(f"  FALSE ALARM {practice[i]['id']} really: {really} | {texts[i][:95]}")
        for i in ms[:MAX_EXAMPLES]:
            out.append(f"  MISS        {practice[i]['id']} | {texts[i][:105]}")

    text = "\n".join(out)
    print("\n" + text)
    REPORT.parent.mkdir(exist_ok=True)
    REPORT.write_text(text, encoding="utf-8")
    print(f"\nSaved to: {REPORT}")

    # Train the winner on the WHOLE practice stack and save it for steps 10-11
    final = train(CANDIDATES[best_name], texts, y)
    path = MODEL_DIR / f"step9_aspects_{best_name}"
    final.save_pretrained(str(path))
    (path / "attributes.json").write_text(json.dumps(ATTRS), encoding="utf-8")
    print(f"Saved to: {path}")


if __name__ == "__main__":
    main()
