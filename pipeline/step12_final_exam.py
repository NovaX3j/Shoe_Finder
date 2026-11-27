"""Step 12 - the FINAL EXAM: grade the finished pipeline once on the exam stack ("test").

The exam stack = 767 labelled reviews (3,126 sentences) that no step ever trained or tuned on.
Everything before this (keywords, 9b cut-offs, 10c fine-tuning) used the practice stack only, so
these are the honest numbers to report.

  A. Which attribute does a sentence talk about?   keywords (Step 8)  vs  final 9b hybrid
  B. Good or bad?  (on the real mentions)           star rating  vs  untrained DeBERTa  vs  final 10c
  C. Whole pipeline, as used for the website: a mention counts if 9b finds it AND 10c says good/bad.
     Precision = counted mentions that are real with the right sign; recall = real good/bad
     mentions that got counted with the right sign.
95% ranges: bootstrap over reviews (1,000 resamples) - how much the numbers could move by chance.

  .venv\\Scripts\\python.exe -u pipeline\\step12_final_exam.py
"""
import json
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import numpy as np

import step11_shoe_scores as s11                     # final 9b + 10c inference (same code as the website)
import step8_keyword_aspects as kw
from step10_absa_sentiment import AbsaModel, grade, stars_guess

DATA = s11.DATA
LABELS = DATA / "scoring_reviews" / "labels.jsonl"
OUT = DATA / "results" / "step12_final_exam.txt"
OUT_JSON = DATA / "results" / "step12_final_exam.json"
ATTRS = s11.ATTRS
WORDING = json.loads((DATA / "results" / "step10b_best_phrasing.json").read_text())
B, SEED = 1000, 42


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def macro_f1(t, p):
    return np.mean([prf(np.sum((t == c) & (p == c)), np.sum((t != c) & (p == c)), np.sum((t == c) & (p != c)))[2]
                    for c in ["+", "-", "0"]])


def ci(fn, groups, rng):
    """95% bootstrap range of fn(index array), resampling whole reviews."""
    ids = np.unique(groups)
    where = {g: np.flatnonzero(groups == g) for g in ids}
    vals = []
    for _ in range(B):
        pick = rng.choice(ids, len(ids))
        vals.append(fn(np.concatenate([where[g] for g in pick])))
    return np.percentile(vals, [2.5, 97.5])


def main():
    rows = [json.loads(l) for l in open(LABELS, encoding="utf-8")]
    exam = [r for r in rows if r["split"] == "test"]
    texts = [r["sentence"] for r in exam]
    rev = np.array([r["review_id"] for r in exam])
    grp = np.array([r["group"] for r in exam])
    n, rng = len(exam), np.random.default_rng(SEED)
    truth = np.array([[a in r["labels"] for a in ATTRS] for r in exam])
    print(f"Exam: {n} sentences from {len(set(rev))} reviews")

    # ---------------- A: aspects
    key = np.array([[a in kw.tag(t) for a in ATTRS] for t in texts])
    hyb = s11.aspects_9b(texts)
    out = [f"STEP 12 - FINAL EXAM ({datetime.now():%Y-%m-%d %H:%M})",
           f"Exam stack: {n} sentences, {len(set(rev))} reviews - never used for training or tuning.", "",
           "A. WHICH ATTRIBUTE? (F1 per attribute)",
           f"{'attribute':11s} {'real':>5s} {'keywords':>9s} {'9b final':>9s}  {'9b precision':>12s} {'9b recall':>9s}"]
    res = {"A": {}, "B": {}, "C": {}}

    def f1s(pred, idx):
        return [prf(int((truth[idx, j] & pred[idx, j]).sum()), int((~truth[idx, j] & pred[idx, j]).sum()),
                    int((truth[idx, j] & ~pred[idx, j]).sum()))[2] for j in range(len(ATTRS))]
    allidx = np.arange(n)
    fk, fh = f1s(key, allidx), f1s(hyb, allidx)
    for j, a in enumerate(ATTRS):
        p, r, _ = prf(int((truth[:, j] & hyb[:, j]).sum()), int((~truth[:, j] & hyb[:, j]).sum()),
                      int((truth[:, j] & ~hyb[:, j]).sum()))
        out.append(f"{a:11s} {int(truth[:, j].sum()):5d} {fk[j]:9.2f} {fh[j]:9.2f}  {p:12.0%} {r:9.0%}")
        res["A"][a] = {"real": int(truth[:, j].sum()), "keywords_f1": fk[j], "9b_f1": fh[j], "9b_precision": p,
                       "9b_recall": r}
    lo_k, hi_k = ci(lambda i: np.mean(f1s(key, i)), rev, rng)
    lo_h, hi_h = ci(lambda i: np.mean(f1s(hyb, i)), rev, rng)
    lo_d, hi_d = ci(lambda i: np.mean(f1s(hyb, i)) - np.mean(f1s(key, i)), rev, rng)
    out += [f"{'AVERAGE':11s} {'':5s} {np.mean(fk):9.2f} {np.mean(fh):9.2f}",
            f"  95% range: keywords {lo_k:.2f}-{hi_k:.2f}, 9b {lo_h:.2f}-{hi_h:.2f}; "
            f"9b gain {np.mean(fh) - np.mean(fk):+.2f} ({lo_d:+.2f} to {hi_d:+.2f})",
            f"  Practice stack (Step 9b, for comparison): keywords 0.77, 9b 0.86", ""]
    rnd = grp == "random"
    rk, rh = [], []
    for j in range(len(ATTRS)):
        t = truth[rnd, j]
        rk.append(((key[rnd, j] & t).sum(), t.sum())); rh.append(((hyb[rnd, j] & t).sum(), t.sum()))
    out.append(f"  Recall on the RANDOM reviews only (not picked for keywords): keywords "
               f"{sum(x for x, _ in rk) / max(1, sum(y for _, y in rk)):.0%}, 9b "
               f"{sum(x for x, _ in rh) / max(1, sum(y for _, y in rh)):.0%} "
               f"({sum(y for _, y in rh)} real mentions)")
    res["A"]["average"] = {"keywords": np.mean(fk), "9b": np.mean(fh), "9b_range": [lo_h, hi_h]}

    # ---------------- B: sentiment on the real mentions
    real = [(i, a) for i, r in enumerate(exam) for a in ATTRS if a in r["labels"]]
    t_sent = np.array([exam[i]["labels"][a] for i, a in real])
    p_star = np.array([stars_guess(exam[i]["stars"]) for i, _ in real])
    absa = AbsaModel()
    p_zero = np.array(absa.predict([(texts[i], WORDING[a]) for i, a in real]))
    del absa
    s11.free()
    # 10c on real mentions + everything 9b found (needed for C), one pass
    found = [(i, ATTRS[j]) for i, j in zip(*np.nonzero(hyb))]
    pairs = sorted(set(real) | set(found))
    lab, _ = s11.sentiment([(texts[i], a) for i, a in pairs])
    sign = {p: {1: "+", -1: "-", 0: "0"}[int(l)] for p, l in zip(pairs, lab)}
    p_10c = np.array([sign[p] for p in real])
    out += ["", f"B. GOOD OR BAD? ({len(real)} real mentions; practice-stack cross-validation: untrained 0.64, 10c 0.79)"]
    ridx = np.array([i for i, _ in real])
    for name, p in [("Star rating (4-5 good, 1-2 bad)", p_star), ("Untrained DeBERTa (Step 10b)", p_zero),
                    ("Fine-tuned DeBERTa (Step 10c, final)", p_10c)]:
        acc, f1, lines = grade(list(t_sent), list(p))
        lo, hi = ci(lambda k, p=p: macro_f1(t_sent[k], p[k]), ridx, rng)
        out += [f" {name}: accuracy {acc:.0%}, average F1 {f1:.2f} (95% range {lo:.2f}-{hi:.2f})"] + lines[1:]
        res["B"][name] = {"accuracy": acc, "f1": f1, "range": [lo, hi]}

    # ---------------- C: whole pipeline
    real_sign = {(i, a): exam[i]["labels"][a] for i, a in real}
    counted = {p: s for p, s in sign.items() if p in set(found) and s != "0"}
    want = {p: s for p, s in real_sign.items() if s != "0"}
    right = sum(counted.get(p) == s for p, s in want.items())
    prec, rec, f1 = prf(right, len(counted) - right, len(want) - right)
    flipped = sum(p in want and want[p] != s for p, s in counted.items())
    out += ["", "C. WHOLE PIPELINE (what the website scores are built from)",
            f"  Real good/bad mentions: {len(want)}   counted by the pipeline: {len(counted)}",
            f"  Precision {prec:.0%} (counted AND real with the right sign), recall {rec:.0%}, F1 {f1:.2f}",
            f"  Wrong sign (good counted as bad or the reverse): {flipped} of {len(counted)} counted "
            f"({flipped / max(1, len(counted)):.0%})"]
    for a in ATTRS:
        w = {p: s for p, s in want.items() if p[1] == a}
        c = {p: s for p, s in counted.items() if p[1] == a}
        ok = sum(c.get(p) == s for p, s in w.items())
        pa, ra, fa = prf(ok, len(c) - ok, len(w) - ok)
        out.append(f"  {a:11s} real {len(w):4d}  counted {len(c):4d}  precision {pa:4.0%}  recall {ra:4.0%}  F1 {fa:.2f}")
        res["C"][a] = {"real": len(w), "counted": len(c), "precision": pa, "recall": ra, "f1": fa}
    res["C"]["all"] = {"precision": prec, "recall": rec, "f1": f1, "wrong_sign": flipped}

    text = "\n".join(out)
    OUT.write_text(text, encoding="utf-8")
    OUT_JSON.write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
