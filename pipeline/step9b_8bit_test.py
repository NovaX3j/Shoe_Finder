"""Step 9b speed test - can BGE-large train faster with an 8-bit optimizer + bigger batches?

Why: BGE-large at batch 8 takes ~48 min per training round (4 h per attribute). Most of the
GPU memory goes to the optimizer's bookkeeping (Adam keeps 2 extra numbers per model weight).
An 8-bit optimizer (bitsandbytes AdamW8bit) stores those in 8 bits instead of 32, freeing
~2 GB -> room for bigger batches -> fewer, fuller GPU steps.

What it does (approved by Vedant 2026-11-16; reads/writes nothing used by the real run):
  1. Memory probe: try batch 32, then 16, on the LONGEST practice sentences (worst case)
     with the 8-bit optimizer; keep the biggest that fits.
  2. Re-train SUPPORT fold 1 exactly like the real run, but 8-bit + that batch.
  3. Compare with the real batch-8 result for the same fold (from the checkpoint):
     time taken, and F1 on that fold (specialist alone, and hybrid with core words).
  Vedant decides afterwards whether the last 4 attributes use it.

  .venv\\Scripts\\python.exe -u pipeline\\step9b_8bit_test.py
"""
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import step9b_hybrid_aspects as h          # sets the CUDA memory setting before torch loads
import numpy as np
import torch
from setfit import SetFitModel, Trainer, TrainingArguments
from setfit.trainer import BCSentenceTransformersTrainer
from datasets import Dataset

ATTR, FOLD, NAME = "support", 1, "BGE-large"
TRY_BATCHES = [32, 16]
REPORT = h.RESULTS / "step9b_8bit_test.txt"
QUEUE_FLAG = h.RESULTS / "step9b_logs" / "run_C_after_8bit.flag"   # tonight only: run Step 10c next

# --- switch SetFit's optimizer to bitsandbytes 8-bit AdamW (SetFit has no setting for it) ---
_orig_apply = BCSentenceTransformersTrainer._apply_training_arguments


def _apply_with_8bit(self, args):
    _orig_apply(self, args)
    self.args.optim = "adamw_bnb_8bit"


BCSentenceTransformersTrainer._apply_training_arguments = _apply_with_8bit


def train(texts, labels, batch, max_steps=-1):
    model = SetFitModel.from_pretrained(h.CANDIDATES[NAME])
    model.model_body.max_seq_length = h.MAX_TOKENS
    args = TrainingArguments(batch_size=batch, num_epochs=1, num_iterations=h.NUM_ITERATIONS,
                             sampling_strategy="oversampling", use_amp=True, seed=h.SEED,
                             report_to="none", save_strategy="no", show_progress_bar=False,
                             max_steps=max_steps)
    ds = Dataset.from_dict({"text": texts, "label": [int(x) for x in labels]})
    trainer = Trainer(model=model, args=args, train_dataset=ds)
    trainer.train()
    try:
        o = trainer.st_trainer.optimizer
        opt = type(getattr(o, "optimizer", o)).__name__
    except AttributeError:
        opt = "unknown"
    return model, opt


def fold_f1(truth, core, conf):
    alone = h.prf(int(((conf >= .5) & (truth == 1)).sum()), int(((conf >= .5) & (truth == 0)).sum()),
                  int(((conf < .5) & (truth == 1)).sum()))[2]
    cut = h.best_cutoff(truth, core, conf)
    pred = (core == 1) | (conf >= cut)
    hyb = h.prf(int((pred & (truth == 1)).sum()), int((pred & (truth == 0)).sum()),
                int((~pred & (truth == 1)).sum()))[2]
    return alone, hyb, cut


def main():
    print(f">>> step9b_8bit_test.py running {datetime.now():%H:%M} <<<", flush=True)
    torch.cuda.set_per_process_memory_fraction(h.GPU_MEMORY_CAP)
    cap_gb = torch.cuda.get_device_properties(0).total_memory * h.GPU_MEMORY_CAP / 1e9
    practice, texts, y, groups, core, folds = h.load_practice()
    j = h.ATTRS.index(ATTR)
    truth = y[:, j]
    tr, te = folds[FOLD - 1]
    out = [f"STEP 9b 8-BIT SPEED TEST - {NAME}, attribute {ATTR}, fold {FOLD} "
           f"({datetime.now():%Y-%m-%d %H:%M})", ""]

    # 1) memory probe on the longest sentences (worst case for memory)
    longest = sorted(tr, key=lambda i: -len(texts[i]))[:400]
    chosen = None
    for b in TRY_BATCHES:
        torch.cuda.reset_peak_memory_stats()
        try:
            model, opt = train([texts[i] for i in longest], truth[longest], b, max_steps=15)
            peak = torch.cuda.max_memory_allocated() / 1e9
            out.append(f"Memory probe batch {b:2d}: OK, peak {peak:.2f} GB of {cap_gb:.2f} GB allowed "
                       f"(optimizer: {opt})")
            del model
            h.free_gpu()
            if peak <= cap_gb - 0.4:          # keep a 0.4 GB safety margin
                chosen = b
                break
            out.append(f"  -> too close to the limit, trying smaller")
        except torch.cuda.OutOfMemoryError:
            out.append(f"Memory probe batch {b:2d}: OUT OF MEMORY")
            h.free_gpu()
        print(out[-1], flush=True)
    if chosen is None:
        out.append("\nRESULT: no bigger batch fits even with the 8-bit optimizer -> keep batch 8.")
        finish(out)
        return

    # 2) real fold-1 training, same as the real run except 8-bit + bigger batch
    print(f"Training {NAME} fold {FOLD} with batch {chosen} + 8-bit optimizer...", flush=True)
    t0 = time.time()
    model, opt = train([texts[i] for i in tr], truth[tr], chosen)
    secs = time.time() - t0
    conf_new = h.yes_confidence(model, [texts[i] for i in te])
    del model
    h.free_gpu()

    # 3) compare with the real batch-8 run of the same fold
    ref = h.load_checkpoint()[f"{NAME}|{FOLD}|{ATTR}"]
    assert ref["idx"] == [int(i) for i in te], "fold mismatch with checkpoint"
    conf_old = np.array(ref["conf"])
    old_secs = None
    log = (h.RESULTS / "step9b_logs" / f"{ATTR}.log").read_text(encoding="utf-8", errors="replace")
    for line in log.splitlines():
        if f"{NAME} fold {FOLD} done in" in line:
            old_secs = int(line.split("done in ")[1].split("s")[0])
    t_te, c_te = truth[te], core[te, j]
    a_old, h_old, cut_old = fold_f1(t_te, c_te, conf_old)
    a_new, h_new, cut_new = fold_f1(t_te, c_te, conf_new)
    agree = float(((conf_old >= .5) == (conf_new >= .5)).mean())

    out += ["", f"{'':28s} {'batch 8 (real run)':>20s} {'batch ' + str(chosen) + ' + 8-bit':>18s}",
            f"{'Training time for the round':28s} {(f'{old_secs / 60:.1f} min' if old_secs else '?'):>20s} "
            f"{secs / 60:>14.1f} min",
            f"{'F1 specialist alone':28s} {a_old:>20.3f} {a_new:>18.3f}",
            f"{'F1 hybrid (+ core words)':28s} {h_old:>20.3f} {h_new:>18.3f}",
            f"{'Tuned cut-off':28s} {cut_old:>20} {cut_new:>18}",
            f"Same yes/no answer on {agree:.1%} of the {len(te)} held-out sentences "
            f"({int(t_te.sum())} mention {ATTR})",
            ""]
    if old_secs:
        out.append(f"Speed-up: {old_secs / secs:.2f}x  ->  BGE-large part of an attribute "
                   f"~{5 * old_secs / 3600:.1f} h -> ~{5 * secs / 3600:.1f} h")
    out.append("Note: one fold only (~600 sentences), so F1 differences of ~0.02 are within noise.")
    finish(out)


def finish(out):
    text = "\n".join(out)
    print("\n" + text, flush=True)
    REPORT.write_text(text, encoding="utf-8")
    print(f"\nSaved to: {REPORT}", flush=True)


def run_queued_step10c():
    """Tonight only (Vedant 2026-11-16: 'add deberta then'): if the flag file exists, run
    Step 10c after this test. The flag is deleted first so it never runs twice."""
    if not QUEUE_FLAG.exists():
        return
    QUEUE_FLAG.unlink()
    h.free_gpu()
    print(f"\n[{datetime.now():%H:%M}] Queued next: Step 10c (DeBERTa fine-tune)", flush=True)
    log = h.RESULTS / "step10c_log.txt"
    with open(log, "w", encoding="utf-8") as f:
        p = subprocess.Popen([sys.executable, "-u", str(Path(__file__).parent / "step10c_deberta_finetune.py"),
                              "--deadline", "06:30"],
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                             encoding="utf-8", errors="replace")
        for line in p.stdout:
            f.write(line)
            f.flush()
            if "it/s]" not in line and "s/it]" not in line:
                print(line, end="", flush=True)
        print(f"Step 10c exit code {p.wait()} - log: {log}", flush=True)


if __name__ == "__main__":
    try:
        main()
    finally:
        run_queued_step10c()
