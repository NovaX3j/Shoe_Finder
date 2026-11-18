import gc
import json
import os
import re
import sys
import time
from pathlib import Path

# Must be set before torch touches the GPU: lets PyTorch grow memory blocks instead of
# leaving unusable fragments (a fragmented 1 GB caused an out-of-memory crash on 2026-11-15).
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import torch
from datasets import Dataset
from setfit import SetFitModel, Trainer, TrainingArguments
from setfit.trainer import BCSentenceTransformersTrainer
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).parent))
from gpu_power import gpu_mode
from step8_keyword_aspects import ATTRS, prf, tag

# Step 9b = find which attribute(s) a sentence is about, with a HYBRID:
#   Layer 1  core words: unmistakable words force "yes" (e.g. "traction", "grip")
#   Layer 2  a specialist SetFit yes/no model per attribute
#   Layer 3  a tuned confidence cut-off per attribute
#   Rule:    core word found -> yes; otherwise the specialist decides.
# For each attribute two embedding models compete (MPNet, BGE-large) and the
# better one is kept FOR THAT ATTRIBUTE.
#
# Run ONE attribute at a time (each ~1.5-2 hours on the RTX 5070):
#     .venv\Scripts\python.exe -u pipeline\step9b_hybrid_aspects.py traction
# After all 7 are done, combine them (seconds, no training):
#     .venv\Scripts\python.exe -u pipeline\step9b_hybrid_aspects.py summary
#
# Graded with 5-fold cross-validation on the PRACTICE stack (split by review);
# the exam stack ("test") is never touched. Checkpointed: every finished
# training run is saved, so a stopped run continues where it left off.

DATA = Path(r"C:\Users\ASUS\Desktop\Purdue\LaunchPad")
LABELS = DATA / "scoring_reviews" / "labels.jsonl"
RESULTS = DATA / "results"
CHECKPOINT = RESULTS / "step9b_checkpoint.json"      # out-of-fold confidences
MODEL_DIR = DATA / "models" / "step9b_hybrid"         # one sub-folder per attribute

CANDIDATES = {
    "MPNet": "sentence-transformers/all-mpnet-base-v2",
    "BGE-large": "BAAI/bge-large-en-v1.5",
}
# Biggest batch that fits in the RTX 5070's 8 GB on the charger (measured 2026-11-14:
# MPNet 32 -> 4.7 GB, ~3.2 min/specialist; BGE-large 8 -> 6.4 GB, ~15 min/specialist;
# bigger batches overflowed the GPU memory). On battery, never more than 16.
# Update 2026-11-16 (Vedant approved, from step9b_8bit_test.py): BGE-large with the bitsandbytes
# 8-bit AdamW optimizer fits batch 16 (5.46 GB worst case, batch 32 overflows) and trains 1.37x
# faster with the same F1 (99.8% same answers). Used for durability, comfort, fit, looks;
# traction/cushioning/support were trained earlier with batch 8 + normal AdamW. MPNet unchanged.
MAX_BATCH = {"MPNet": 32, "BGE-large": 16}
EIGHT_BIT = {"MPNet": False, "BGE-large": True}
GPU_MEMORY_CAP = 0.9    # error out instead of spilling into system RAM (which crashed the driver once)
# Longest sentence the models read, in word-pieces. Practice stack (763 reviews): median 14,
# 99th percentile 47, max 141. At 64, only 10 of 3,057 sentences lose their ending.
# Chosen by Vedant (2026-11-15, option A): worst-case GPU memory then fits with a margin
# (MPNet batch 32: 4.28 GB, BGE-large batch 8: 6.29 GB of 7.16 GB allowed) at full speed.
# At 128 those batch sizes ran out of memory on batches of long sentences.
MAX_TOKENS = 64
N_FOLDS = 5
SEED = 42
NUM_ITERATIONS = 20
# Cut-offs to try. 1.01 means "never trust the specialist" (core words only), so a weak
# specialist can never make the hybrid worse than the core words on the practice stack.
THRESHOLDS = [round(float(x), 2) for x in np.arange(0.05, 0.96, 0.05)] + [1.01]
MAX_EXAMPLES = 8

# Words that force "yes", chosen with Vedant. Rechecked on the 763-review practice
# stack after batch 3 (2026-11-15): words under 80% precision were removed (comfort,
# glue, torn, fell apart, wore out, stable, bounce, blister, break in, loose, fitting,
# size up, wide, look good); borderline 85-89% words were kept on purpose (fit, fits,
# small, bigger, run small, cushioning, shock, durability, lasted, uncomfortable).
CORE_WORDS = {
    "traction": ["traction", "grip", "grips", "grippy", "slippery", "sticky", "sliding", "non slip"],
    "cushioning": ["cushion", "cushioned", "cushioning", "cushy", "bouncy", "padding",
                   "springy", "shock", "impact"],
    "support": ["support", "supportive", "ankle support", "arch support", "sturdy", "lockdown",
                "lock down", "stability"],
    "durability": ["durable", "durability", "lasted", "ripped", "sole came off", "held up", "hold up",
                   "holds up", "peel", "peeling", "unglued", "came apart", "worn out"],
    "comfort": ["comfortable", "comfortably", "comfy", "blisters", "feel great", "feels great",
                "uncomfortable"],
    "fit": ["fit", "fits", "true to size", "half size", "narrow", "snug", "size down", "runs small",
            "run small", "runs big", "run large", "bigger", "small"],
    "looks": ["look great", "looks great", "looks good", "nice looking", "good looking",
              "beautiful", "stylish", "attractive", "ugly", "colorway", "sexy"],
}
CORE_PATTERNS = {a: [re.compile(r"\b" + re.escape(w).replace(r"\ ", r"[\s-]+") + r"\b") for w in ws]
                 for a, ws in CORE_WORDS.items()}


def core_hits(sentence):
    s = sentence.lower()
    return [int(any(p.search(s) for p in CORE_PATTERNS[a])) for a in ATTRS]


# SetFit has no optimizer setting, so switch it to 8-bit AdamW by patching the point where it
# hands its settings to the underlying trainer (only while EIGHT_BIT says so for that model).
_use_8bit = False
_orig_apply = BCSentenceTransformersTrainer._apply_training_arguments


def _apply_maybe_8bit(self, args):
    _orig_apply(self, args)
    if _use_8bit:
        self.args.optim = "adamw_bnb_8bit"


BCSentenceTransformersTrainer._apply_training_arguments = _apply_maybe_8bit


# Optional stop time (Vedant 2026-11-16: "as much as possible in the next 10 hours"):
# STEP9B_DEADLINE="YYYY-MM-DD HH:MM" -> never START a step that would not finish before it.
# Estimates = measured times + margin (MPNet round ~10 min, BGE-large 8-bit round ~36 min).
ROUND_SECS = {"MPNet": 660, "BGE-large": 2400}
FINAL_SECS = {"MPNet": 1000, "BGE-large": 3600}


def too_late(secs, what):
    # results/step9b_logs/deadline.txt (if present) overrides the env setting, so the stop time
    # can be changed while a run is going (checked before every step).
    f = RESULTS / "step9b_logs" / "deadline.txt"
    dl = f.read_text(encoding="utf-8").strip() if f.exists() else os.environ.get("STEP9B_DEADLINE")
    if not dl:
        return False
    deadline = time.mktime(time.strptime(dl, "%Y-%m-%d %H:%M"))
    if time.time() + secs <= deadline:
        return False
    print(f"DEADLINE STOP: {what} (~{secs // 60} min) would not finish before {dl}. "
          f"Everything finished so far is saved.", flush=True)
    return True


def batch_for(name, mode):
    return MAX_BATCH[name] if mode["max"] else min(16, MAX_BATCH[name])


def train_specialist(name, texts, labels, mode):
    """One yes/no SetFit model for one attribute."""
    if len(set(int(x) for x in labels)) < 2:
        raise ValueError("training data needs both 'yes' and 'no' examples for this attribute")
    model = SetFitModel.from_pretrained(CANDIDATES[name])
    model.model_body.max_seq_length = MAX_TOKENS
    args = TrainingArguments(batch_size=batch_for(name, mode), num_epochs=1,
                             num_iterations=NUM_ITERATIONS, sampling_strategy="oversampling",
                             use_amp=mode["mixed_precision"], seed=SEED, report_to="none",
                             save_strategy="no", show_progress_bar=False)
    ds = Dataset.from_dict({"text": texts, "label": [int(x) for x in labels]})
    global _use_8bit
    _use_8bit = EIGHT_BIT[name]
    Trainer(model=model, args=args, train_dataset=ds).train()
    return model


def free_gpu():
    """Release GPU memory after the caller has done `del model` (SetFit keeps hidden
    references, so a garbage-collection pass is needed before emptying the cache).
    Note: `del` inside this function would only remove the function's own name for the
    model, not the caller's, so the caller must delete its variable first."""
    gc.collect()
    torch.cuda.empty_cache()


def yes_confidence(model, texts):
    p = model.predict_proba(texts)
    p = p.cpu().numpy() if hasattr(p, "cpu") else np.asarray(p)
    return p[:, 1].astype(float)


def score_one(truth, pred, groups):
    """precision, recall, F1, recall on random reviews, real mentions - for one attribute."""
    t, p = truth == 1, pred == 1
    r = groups == "random"
    precision, recall, f1 = prf(int((t & p).sum()), int((~t & p).sum()), int((t & ~p).sum()))
    _, rr, _ = prf(int((t & p & r).sum()), int((~t & p & r).sum()), int((t & ~p & r).sum()))
    return precision, recall, f1, rr, int(t.sum())


def best_cutoff(truth, core_col, conf_col):
    """Cut-off that gives the best hybrid F1 (core word OR confidence >= cut-off)."""
    def f1_at(t):
        pred = (core_col == 1) | (conf_col >= t)
        return prf(int((pred & (truth == 1)).sum()), int((pred & (truth == 0)).sum()),
                   int((~pred & (truth == 1)).sum()))[2]
    return max(THRESHOLDS, key=f1_at)


def load_practice():
    rows = [json.loads(l) for l in open(LABELS, encoding="utf-8")]
    practice = [r for r in rows if r["split"] == "tune"]
    texts = [r["sentence"] for r in practice]
    y = np.array([[1 if a in r["labels"] else 0 for a in ATTRS] for r in practice])
    review_ids = [r["review_id"] for r in practice]
    groups = np.array([r["group"] for r in practice])
    core = np.array([core_hits(t) for t in texts])
    folds = list(GroupKFold(n_splits=N_FOLDS).split(texts, y, groups=review_ids))
    return practice, texts, y, groups, core, folds


def load_checkpoint():
    return json.loads(CHECKPOINT.read_text()) if CHECKPOINT.exists() else {}


def confidences(ckpt, name, attr, n):
    c = np.zeros(n)
    for k in range(1, N_FOLDS + 1):
        e = ckpt[f"{name}|{k}|{attr}"]
        c[e["idx"]] = e["conf"]
    return c


def run_attribute(attr):
    j = ATTRS.index(attr)
    print(f">>> step9b_hybrid_aspects.py - attribute: {attr} <<<", flush=True)
    # Never fall back to the CPU silently (2026-11-17: ASUS "Optimized" mode had switched the
    # NVIDIA GPU off on battery and it stayed off after plugging in -> run started on the CPU).
    if not torch.cuda.is_available():
        sys.exit("STOPPED: no NVIDIA GPU found (ASUS GPU mode Eco/Optimized on battery?). "
                 "Set GPU mode to Standard in Armoury Crate (restart if needed), then re-run.")
    mode = gpu_mode()
    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(GPU_MEMORY_CAP)
    print("Batch sizes this run: " + ", ".join(f"{n} {batch_for(n, mode)}" for n in CANDIDATES), flush=True)

    practice, texts, y, groups, core, folds = load_practice()
    truth = y[:, j]
    print(f"Practice stack: {len({r['review_id'] for r in practice})} reviews; "
          f"{int(truth.sum())} sentences mention {attr}", flush=True)

    # 1) Cross-validation: out-of-fold "yes" confidence from each embedding model
    ckpt = load_checkpoint()
    todo = [(n, k) for n in CANDIDATES for k in range(1, N_FOLDS + 1) if f"{n}|{k}|{attr}" not in ckpt]
    print(f"Training runs left for {attr}: {len(todo)} of {len(CANDIDATES) * N_FOLDS}", flush=True)
    # Optional partial run (Vedant 2026-11-16): STEP9B_ONLY_MODEL=MPNet -> only that model's
    # rounds, then stop. Finished rounds are in the checkpoint, so a normal run continues later.
    only = os.environ.get("STEP9B_ONLY_MODEL")
    if only:
        todo = [t for t in todo if t[0] == only]
        print(f"Partial run: only {only} rounds ({len(todo)}), then stop", flush=True)
    start = time.time()
    for i, (name, k) in enumerate(todo, 1):
        if too_late(ROUND_SECS[name], f"{name} fold {k}"):
            return
        tr, te = folds[k - 1]
        t0 = time.time()
        model = train_specialist(name, [texts[x] for x in tr], truth[tr], mode)
        ckpt[f"{name}|{k}|{attr}"] = {"idx": [int(x) for x in te],
                                      "conf": yes_confidence(model, [texts[x] for x in te]).tolist()}
        CHECKPOINT.parent.mkdir(exist_ok=True)
        CHECKPOINT.write_text(json.dumps(ckpt))
        del model
        free_gpu()
        print(f"  [{i}/{len(todo)}] {name} fold {k} done in {time.time() - t0:.0f}s "
              f"(this session {(time.time() - start) / 60:.0f} min)", flush=True)
    if only:
        print(f"PARTIAL RUN FINISHED: {only} rounds for {attr} saved. Run again without "
              f"STEP9B_ONLY_MODEL to continue with the remaining rounds.", flush=True)
        return

    # 2) Compare: keywords, core words, each model alone, each model as a hybrid
    kw = np.array([1 if attr in tag(t) else 0 for t in texts])
    results = {"Keywords (Step 8)": score_one(truth, kw, groups),
               "Core words only": score_one(truth, core[:, j], groups)}
    cut, hyb = {}, {}
    for name in CANDIDATES:
        c = confidences(ckpt, name, attr, len(texts))
        results[f"{name} alone"] = score_one(truth, (c >= 0.5).astype(int), groups)
        cut[name] = best_cutoff(truth, core[:, j], c)
        hyb[name] = ((core[:, j] == 1) | (c >= cut[name])).astype(int)
        results[f"{name} HYBRID"] = score_one(truth, hyb[name], groups)
    winner = max(CANDIDATES, key=lambda n: results[f"{n} HYBRID"][2])

    out = [f"STEP 9b - {attr.upper()}: core words + specialist SetFit model + tuned cut-off",
           f"Practice stack: {len({r['review_id'] for r in practice})} reviews, {N_FOLDS}-fold "
           f"cross-validation (split by review); {int(truth.sum())} sentences mention {attr}\n",
           f"{'method':22s} {'precision':>9s} {'recall':>7s} {'F1':>6s} {'recall (random)':>16s}"]
    for m, (p, r, f1, rr, _) in results.items():
        out.append(f"{m:22s} {p:9.0%} {r:7.0%} {f1:6.2f} {rr:16.0%}")
    out.append(f"\nTuned cut-offs: " + ", ".join(
        f"{n} {'specialist OFF (core words only)' if cut[n] > 1 else cut[n]}" for n in CANDIDATES))
    out.append(f"WINNER for {attr}: {winner} HYBRID (F1 {results[winner + ' HYBRID'][2]:.2f} "
               f"vs keywords {results['Keywords (Step 8)'][2]:.2f})")
    out.append("Note: the cut-off was chosen on these same practice results, so this is slightly "
               "optimistic. The exam stack (Step 12) gives the honest number.")

    h = hyb[winner]
    fa = [i for i in range(len(texts)) if h[i] and not truth[i]]
    ms = [i for i in range(len(texts)) if truth[i] and not h[i]]
    out.append(f"\nRemaining mistakes ({winner} hybrid): false alarms {len(fa)}, misses {len(ms)}")
    for i in fa[:MAX_EXAMPLES]:
        really = ", ".join(practice[i]["labels"]) or "no attribute"
        out.append(f"  FALSE ALARM {practice[i]['id']} really: {really} | {texts[i][:95]}")
    for i in ms[:MAX_EXAMPLES]:
        out.append(f"  MISS        {practice[i]['id']} | {texts[i][:105]}")

    text = "\n".join(out)
    print("\n" + text, flush=True)
    report = RESULTS / f"step9b_{attr}.txt"
    report.write_text(text, encoding="utf-8")
    print(f"\nSaved to: {report}", flush=True)

    # 3) Train the winner on the WHOLE practice stack and save it with its settings
    path = MODEL_DIR / attr
    if too_late(FINAL_SECS[winner], f"final {winner} model"):
        print("All rounds and the report are saved; a normal re-run only trains the final model.", flush=True)
        return
    t0 = time.time()
    model = train_specialist(winner, texts, truth, mode)
    model.save_pretrained(str(path))
    del model
    free_gpu()
    (path / "hybrid_config.json").write_text(json.dumps({
        "attribute": attr, "embedding_name": winner, "embedding_model": CANDIDATES[winner],
        "cutoff": cut[winner], "core_words": CORE_WORDS[attr],
        "rule": "yes if a core word matches, else specialist yes-confidence >= cutoff",
        "practice_f1": round(results[winner + " HYBRID"][2], 4),
    }, indent=2), encoding="utf-8")
    print(f"Final {attr} specialist trained in {time.time() - t0:.0f}s", flush=True)
    print(f"Saved to: {path}", flush=True)


def summary():
    """Combine the 7 finished attributes into one report (no training)."""
    print(">>> step9b_hybrid_aspects.py - summary <<<", flush=True)
    missing = [a for a in ATTRS if not (MODEL_DIR / a / "hybrid_config.json").exists()]
    if missing:
        sys.exit(f"Not finished yet: {', '.join(missing)}. Run each with: "
                 f"python -u pipeline\\step9b_hybrid_aspects.py <attribute>")
    practice, texts, y, groups, core, _ = load_practice()
    ckpt = load_checkpoint()
    kw = np.array([[1 if a in tag(t) else 0 for a in ATTRS] for t in texts])
    out = ["STEP 9b - SUMMARY: hybrid per attribute vs keywords",
           f"Practice stack: {len({r['review_id'] for r in practice})} reviews, cross-validated\n",
           f"{'attribute':11s} {'keywords F1':>12s} {'core F1':>8s} {'hybrid F1':>10s}  model / cut-off"]
    sums = np.zeros(3)
    for j, a in enumerate(ATTRS):
        cfg = json.loads((MODEL_DIR / a / "hybrid_config.json").read_text())
        c = confidences(ckpt, cfg["embedding_name"], a, len(texts))
        hyb = ((core[:, j] == 1) | (c >= cfg["cutoff"])).astype(int)
        f = [score_one(y[:, j], kw[:, j], groups)[2], score_one(y[:, j], core[:, j], groups)[2],
             score_one(y[:, j], hyb, groups)[2]]
        sums += f
        out.append(f"{a:11s} {f[0]:12.2f} {f[1]:8.2f} {f[2]:10.2f}  {cfg['embedding_name']} / {cfg['cutoff']}")
    avg = sums / len(ATTRS)
    out.append(f"{'AVERAGE':11s} {avg[0]:12.2f} {avg[1]:8.2f} {avg[2]:10.2f}")
    out.append("(Step 9, one combined SetFit + MPNet model, scored 0.71)")
    text = "\n".join(out)
    print("\n" + text, flush=True)
    (RESULTS / "step9b_summary.txt").write_text(text, encoding="utf-8")
    print(f"\nSaved to: {RESULTS / 'step9b_summary.txt'}", flush=True)


if __name__ == "__main__":
    choice = sys.argv[1].lower() if len(sys.argv) > 1 else ""
    if choice in ATTRS:
        run_attribute(choice)
    elif choice == "summary":
        summary()
    else:
        sys.exit("Usage: python -u pipeline\\step9b_hybrid_aspects.py <"
                 + "|".join(ATTRS) + "|summary>")
