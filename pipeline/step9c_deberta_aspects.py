"""Step 9c - one fine-tuned DeBERTa-v3-large that spots all 7 attributes at once.

Why: Step 9b uses SetFit, which is built for FEW examples. We now have ~3,000 labelled
practice sentences, where normal full fine-tuning of a large model usually catches up or
wins - and fine-tuning DeBERTa already took sentiment from 81% to 90% (Step 10c).
One model answers yes/no for all 7 attributes per sentence ("multi-label").

Fair comparison with 9b (approved by Vedant 2026-11-17):
  - the SAME 5 practice folds as 9b (split by review), exam stack never touched
  - the SAME hybrid rule: yes if a core word matches, else DeBERTa confidence >= cut-off,
    with the cut-off tuned the same way as 9b
  - per attribute, the report says whether 9c or 9b is better; Vedant decides what Step 11 uses.
Then one final model is trained on all practice sentences and saved.

Settings: microsoft/deberta-v3-large, full fine-tune, lr 1e-5, 4 passes, batch 16,
bf16 maths, 8-bit AdamW, warmup 10%, gradient clipping 1.0. Checkpointed per round.

  .venv\\Scripts\\python.exe -u pipeline\\step9c_deberta_aspects.py           (full run, GPU)
  .venv\\Scripts\\python.exe -u pipeline\\step9c_deberta_aspects.py --smoke   (tiny CPU code check)
"""
import gc
import json
import os
import random
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import step9b_hybrid_aspects as h          # same folds, core words, scoring; sets CUDA memory option
import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

ATTRS = h.ATTRS
BASE_MODEL = os.environ.get("STEP9C_BASE", "microsoft/deberta-v3-large")   # env override only for the smoke test
REPORT = h.RESULTS / "step9c_deberta_aspects.txt"
CHECKPOINT = h.RESULTS / "step9c_checkpoint.json"
MODEL_OUT = h.DATA / "models" / "step9c_deberta_aspects"

SMOKE = "--smoke" in sys.argv
SEED = 42
# MAX_LEN 64 = same as 9b (only 10 of 3,057 practice sentences are longer). First run (2026-11-19)
# with 128 ran out of GPU memory, so 64 + gradient checkpointing (same results, ~25% slower, far
# less memory) keep batch 16 safely inside 8 GB.
# Run 2 (Vedant 2026-11-19, "retry 9c with the fixes"): run 1 (4 passes, lr 1e-5, batch 16)
# never learned the rare attributes (traction/cushioning alone F1 0.00: always "no").
# Fixes: (1) each attribute's rare "yes" examples weigh (no/yes) times more, capped at 20;
# (2) the brand-new 7-answer output layer learns 5x faster than the pre-trained body;
# (3) 6 passes; (4) batch 32 (run 1 used only 2.7 of 7.7 GB and ~30% of the GPU).
EPOCHS, LR, LR_HEAD, BATCH, MAX_LEN, WARMUP = 6, 2e-5, 1e-4, 32, 64, 0.1
POS_WEIGHT_CAP = 20
GRAD_CHECKPOINT = True     # set by the memory probe: off if batch 32 fits without it (faster)


def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


class Spotter:
    def __init__(self, device):
        self.device = device
        self.tok = AutoTokenizer.from_pretrained(BASE_MODEL)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            BASE_MODEL, num_labels=len(ATTRS), problem_type="multi_label_classification",
            id2label=dict(enumerate(ATTRS)), label2id={a: i for i, a in enumerate(ATTRS)},
            ignore_mismatched_sizes=True).to(device)    # fresh 7-answer head
        if device == "cuda" and GRAD_CHECKPOINT:
            self.model.gradient_checkpointing_enable()

    def encode(self, texts):
        return self.tok(texts, padding=True, truncation=True, max_length=MAX_LEN,
                        return_tensors="pt").to(self.device)

    def bf16(self):
        return torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.device == "cuda")

    @torch.no_grad()
    def confidences(self, texts, batch=64):
        """yes-confidence (0-1) for each attribute, shape (n_sentences, 7)."""
        self.model.eval()
        out = []
        for i in range(0, len(texts), batch):
            with self.bf16():
                out.append(torch.sigmoid(self.model(**self.encode(texts[i:i + batch])).logits.float()).cpu())
        return torch.cat(out).numpy()

    def fit(self, texts, y, max_steps=None):
        self.model.train()
        if SMOKE:          # CPU code check: train only the last layer with plain AdamW
            for n, p in self.model.named_parameters():
                p.requires_grad = n.startswith("classifier") or n.startswith("pooler")
            opt = torch.optim.AdamW([p for p in self.model.parameters() if p.requires_grad], lr=LR)
        else:
            import bitsandbytes as bnb
            head = [p for n, p in self.model.named_parameters() if n.startswith("classifier")]
            body = [p for n, p in self.model.named_parameters() if not n.startswith("classifier")]
            opt = bnb.optim.AdamW8bit([{"params": body, "lr": LR}, {"params": head, "lr": LR_HEAD}],
                                      weight_decay=0.01)
        yes = np.asarray(y).sum(0)
        pos_weight = torch.tensor(np.minimum((len(y) - yes) / np.maximum(yes, 1), POS_WEIGHT_CAP),
                                  dtype=torch.float32, device=self.device)
        steps = EPOCHS * ((len(texts) + BATCH - 1) // BATCH)
        if max_steps:
            steps = min(steps, max_steps)
        sched = get_linear_schedule_with_warmup(opt, int(WARMUP * steps), steps)
        step = 0
        for _ in range(EPOCHS):
            order = list(range(len(texts)))
            random.shuffle(order)
            for i in range(0, len(order), BATCH):
                idx = order[i:i + BATCH]
                target = torch.tensor(y[idx], dtype=torch.float32, device=self.device)
                with self.bf16():
                    logits = self.model(**self.encode([texts[k] for k in idx])).logits.float()
                loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, target, pos_weight=pos_weight)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
                step += 1
                if step % 100 == 0 or step == steps:
                    print(f"    step {step}/{steps}  loss {loss.item():.4f}", flush=True)
                if step >= steps:
                    return

    def free(self):
        del self.model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def train_with_retry(device, texts, y, seed):
    """Train one model; if the GPU runs out of memory, retry once with half the batch."""
    global BATCH
    for attempt in (1, 2):
        seed_all(seed)
        m = Spotter(device)
        try:
            m.fit(texts, y, max_steps=2 if SMOKE else None)
            return m
        except torch.cuda.OutOfMemoryError:
            m.free()
            if attempt == 2 or BATCH <= 4:
                raise
            BATCH //= 2
            print(f"    GPU out of memory -> retrying with batch {BATCH}", flush=True)


def f1_of(truth, pred):
    return h.prf(int((pred & (truth == 1)).sum()), int((pred & (truth == 0)).sum()),
                 int((~pred & (truth == 1)).sum()))


def main():
    print(f">>> step9c_deberta_aspects.py running {datetime.now():%H:%M}{' (SMOKE TEST)' if SMOKE else ''} <<<",
          flush=True)
    if not SMOKE and not torch.cuda.is_available():
        sys.exit("STOPPED: no NVIDIA GPU found (ASUS GPU mode Eco/Optimized on battery?). "
                 "Set GPU mode to Standard in Armoury Crate (restart if needed), then re-run.")
    device = "cuda" if torch.cuda.is_available() and not SMOKE else "cpu"
    if device == "cuda":
        torch.cuda.set_per_process_memory_fraction(h.GPU_MEMORY_CAP)
    practice, texts, y, groups, core, folds = h.load_practice()     # identical folds to 9b
    if SMOKE:
        texts, y, core, groups = texts[:60], y[:60], core[:60], groups[:60]
        folds = [(np.arange(0, 40), np.arange(40, 60)), (np.arange(20, 60), np.arange(0, 20))]
    print(f"Practice: {len({r['review_id'] for r in practice})} reviews, {len(texts)} sentences | "
          f"device {device}", flush=True)

    ckpt = {} if SMOKE or not CHECKPOINT.exists() else json.loads(CHECKPOINT.read_text())
    conf = np.zeros((len(texts), len(ATTRS)))
    t_start = time.time()
    for k, (tr, te) in enumerate(folds, 1):
        key = f"fold{k}"
        if key not in ckpt:
            t0 = time.time()
            m = train_with_retry(device, [texts[i] for i in tr], y[tr], SEED + k)
            ckpt[key] = {"idx": [int(i) for i in te], "conf": m.confidences([texts[i] for i in te]).tolist()}
            m.free()
            if not SMOKE:
                CHECKPOINT.write_text(json.dumps(ckpt))
            print(f"  round {k}/{len(folds)} done in {time.time() - t0:.0f}s "
                  f"(total {(time.time() - t_start) / 60:.0f} min)", flush=True)
            cf, yt = np.array(ckpt[key]["conf"]), y[te]      # early warning: 0.00 = "always no" again
            print("    this round, F1 alone: " + ", ".join(
                f"{a} {f1_of(yt[:, j], cf[:, j] >= 0.5)[2]:.2f}" for j, a in enumerate(ATTRS)), flush=True)
        conf[ckpt[key]["idx"]] = np.array(ckpt[key]["conf"])

    # --- compare with 9b, attribute by attribute (same sentences, same folds) ---
    ckpt9b = h.load_checkpoint()
    out = [f"STEP 9c - ONE FINE-TUNED DeBERTa-v3-large FOR ALL 7 ATTRIBUTES ({datetime.now():%Y-%m-%d %H:%M})",
           f"Practice stack: {len({r['review_id'] for r in practice})} reviews, {len(texts)} sentences, "
           f"same {len(folds)} folds as Step 9b (split by review). Exam stack untouched.",
           f"Settings (run 2): lr {LR} (output layer {LR_HEAD}), {EPOCHS} passes, batch {BATCH}, "
           f"rare-yes weighting (cap {POS_WEIGHT_CAP}), bf16, 8-bit AdamW. Run 1 (no weighting) is in "
           f"step9c_deberta_aspects_run1.txt\n",
           f"{'attribute':11s} {'mentions':>8s} {'9c alone':>9s} {'9c hybrid':>10s} {'cut-off':>8s} "
           f"{'9b hybrid':>10s}  better"]
    cuts, f1s, winners = {}, {}, {}
    for j, a in enumerate(ATTRS):
        truth, c, cw = y[:, j], conf[:, j], core[:, j]
        alone = f1_of(truth, c >= 0.5)[2]
        cut = h.best_cutoff(truth, cw, c)
        hyb = f1_of(truth, (cw == 1) | (c >= cut))[2]
        cuts[a], f1s[a] = cut, hyb
        b9 = None
        cfg_file = h.MODEL_DIR / a / "hybrid_config.json"
        if cfg_file.exists() and not SMOKE:
            cfg = json.loads(cfg_file.read_text())
            c9 = h.confidences(ckpt9b, cfg["embedding_name"], a, len(texts))
            b9 = f1_of(truth, (cw == 1) | (c9 >= cfg["cutoff"]))[2]
        winners[a] = "9c" if b9 is None or hyb > b9 + 0.005 else ("9b" if b9 > hyb + 0.005 else "tie")
        out.append(f"{a:11s} {int(truth.sum()):8d} {alone:9.2f} {hyb:10.2f} "
                   f"{('OFF' if cut > 1 else cut):>8} {('-' if b9 is None else f'{b9:.2f}'):>10s}  "
                   f"{winners[a] if b9 is not None else '(9b not finished)'}")
    out += ["",
            "'9c hybrid' = core word OR DeBERTa confidence >= cut-off (same rule as 9b).",
            "Cut-offs were tuned on these same practice results (as in 9b), so both are slightly",
            "optimistic in the same way; the exam stack (Step 12) gives the honest numbers.",
            "Differences under ~0.01 F1 are treated as a tie."]

    if not SMOKE:
        t0 = time.time()
        m = train_with_retry(device, texts, y, SEED)
        MODEL_OUT.mkdir(parents=True, exist_ok=True)
        m.model.save_pretrained(MODEL_OUT)
        m.tok.save_pretrained(MODEL_OUT)
        (MODEL_OUT / "step9c_config.json").write_text(json.dumps({
            "base_model": BASE_MODEL, "attributes": ATTRS, "cutoffs": cuts,
            "core_words": {a: h.CORE_WORDS[a] for a in ATTRS},
            "rule": "attribute = yes if a core word matches, else sigmoid confidence >= cutoff",
            "cv_hybrid_f1": {a: round(f, 4) for a, f in f1s.items()},
            "lr": LR, "lr_head": LR_HEAD, "pos_weight_cap": POS_WEIGHT_CAP,
            "epochs": EPOCHS, "batch": BATCH}, indent=2))
        m.free()
        out.append(f"\nFinal model trained on all {len(texts)} practice sentences in {time.time() - t0:.0f}s, "
                   f"saved to {MODEL_OUT}")
    text = "\n".join(out)
    print("\n" + text, flush=True)
    if not SMOKE:
        REPORT.write_text(text, encoding="utf-8")
        print(f"\nSaved to: {REPORT}", flush=True)


if __name__ == "__main__":
    main()
