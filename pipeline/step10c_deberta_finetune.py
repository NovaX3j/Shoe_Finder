"""Step 10c - teach DeBERTa our own good/bad labels (fine-tuning).

Step 10/10b used DeBERTa-v3-large-ABSA as it came (trained on restaurant/laptop reviews):
81% accuracy on the practice stack, still weak on fit complaints and on "neutral".
Here we continue its training on OUR practice-stack labels (2,017 attribute mentions from
763 reviews), so it learns shoe language ("runs small" = bad fit, "squeaky" = good traction...).

Honest grading: 5-fold cross-validation split BY REVIEW - each round trains on 4/5 of the
practice reviews and is graded on the other 1/5 it never saw. Compared with the untrained
model (Step 10b wording) on exactly the same mentions. The exam stack is never touched.
Then one final model is trained on all practice mentions and saved for Step 11.

Settings: full fine-tune, learning rate 1e-5, 3 passes over the data, batch 16, bf16 maths,
8-bit AdamW optimizer (bitsandbytes) so the 435M-parameter model fits in 8 GB.
Checkpointed per round (results/step10c_checkpoint.json).

  .venv\\Scripts\\python.exe -u pipeline\\step10c_deberta_finetune.py            (full run)
  .venv\\Scripts\\python.exe -u pipeline\\step10c_deberta_finetune.py --smoke    (tiny CPU code check)
"""
import gc
import json
import os
import random
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import numpy as np
import torch
from sklearn.model_selection import GroupKFold
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

sys.path.insert(0, str(Path(__file__).parent))
from step10_absa_sentiment import CLASSES, MODEL_ID, NAMES, grade

DATA = Path(r"C:\Users\ASUS\Desktop\Purdue\LaunchPad")
# (not imported from step10: that script treats its first command-line word as a data folder)
LABELS = DATA / "scoring_reviews" / "labels.jsonl"
RESULTS = DATA / "results"
REPORT = RESULTS / "step10c_deberta_finetune.txt"
CHECKPOINT = RESULTS / "step10c_checkpoint.json"
MODEL_OUT = DATA / "models" / "step10c_deberta"
WORDING = json.loads((RESULTS / "step10b_best_phrasing.json").read_text())

SMOKE = "--smoke" in sys.argv
N_FOLDS, SEED = 5, 42
EPOCHS, LR, BATCH, MAX_LEN, WARMUP = 3, 1e-5, 16, 128, 0.1
# Optional "--deadline HH:MM" (tonight's queue passes 06:30, when Vedant needs the laptop):
# don't START unless the whole run can finish before it. Without the flag there is no deadline.
EXPECTED = timedelta(minutes=45)        # measured estimate ~20 min; 45 to be safe
DEADLINE = None
if "--deadline" in sys.argv:
    _hh, _mm = map(int, sys.argv[sys.argv.index("--deadline") + 1].split(":"))
    DEADLINE = datetime.now().replace(hour=_hh, minute=_mm, second=0, microsecond=0)
    if DEADLINE < datetime.now() - timedelta(hours=12):   # e.g. started 23:00 for a 06:30 deadline
        DEADLINE += timedelta(days=1)


def too_late(needed):
    return DEADLINE is not None and datetime.now() + needed > DEADLINE
TO_MODEL = {"+": "Positive", "-": "Negative", "0": "Neutral"}


def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def load_items():
    rows = [json.loads(l) for l in open(LABELS, encoding="utf-8")]
    practice = [r for r in rows if r["split"] == "tune"]
    return [(r, a, v) for r in practice for a, v in r["labels"].items()]


class Absa:
    def __init__(self, device):
        self.device = device
        self.tok = AutoTokenizer.from_pretrained(MODEL_ID)
        self.model = AutoModelForSequenceClassification.from_pretrained(MODEL_ID).to(device)
        cfg = self.model.config
        self.to_id = {c: cfg.label2id[TO_MODEL[c]] for c in CLASSES}
        self.from_id = {i: c for c, i in self.to_id.items()}

    def encode(self, batch):
        return self.tok([s for s, _, _ in batch], [w for _, w, _ in batch], padding=True,
                        truncation=True, max_length=MAX_LEN, return_tensors="pt").to(self.device)

    def bf16(self):
        return torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.device == "cuda")

    @torch.no_grad()
    def predict(self, data, batch=64):
        self.model.eval()
        out = []
        for i in range(0, len(data), batch):
            chunk = data[i:i + batch]
            with self.bf16():
                ids = self.model(**self.encode(chunk)).logits.argmax(-1).tolist()
            out += [self.from_id[k] for k in ids]
        return out

    def fit(self, data, max_steps=None):
        self.model.train()
        if SMOKE:          # CPU code check: train only the last layer with plain AdamW
            for n, p in self.model.named_parameters():
                p.requires_grad = n.startswith("classifier") or n.startswith("pooler")
            opt = torch.optim.AdamW([p for p in self.model.parameters() if p.requires_grad], lr=LR)
        else:
            import bitsandbytes as bnb
            opt = bnb.optim.AdamW8bit(self.model.parameters(), lr=LR, weight_decay=0.01)
        steps = EPOCHS * ((len(data) + BATCH - 1) // BATCH)
        if max_steps:
            steps = min(steps, max_steps)
        sched = get_linear_schedule_with_warmup(opt, int(WARMUP * steps), steps)
        step = 0
        for epoch in range(EPOCHS):
            order = list(range(len(data)))
            random.shuffle(order)
            for i in range(0, len(order), BATCH):
                chunk = [data[k] for k in order[i:i + BATCH]]
                labels = torch.tensor([self.to_id[v] for _, _, v in chunk], device=self.device)
                with self.bf16():
                    loss = torch.nn.functional.cross_entropy(self.model(**self.encode(chunk)).logits.float(), labels)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
                step += 1
                if step % 50 == 0 or step == steps:
                    print(f"    step {step}/{steps}  loss {loss.item():.3f}", flush=True)
                if step >= steps:
                    return

    def free(self):
        del self.model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def train_with_retry(device, data, seed):
    """Train one model; if the GPU runs out of memory, retry once with half the batch."""
    global BATCH
    for attempt in (1, 2):
        seed_all(seed)
        m = Absa(device)
        try:
            m.fit(data, max_steps=2 if SMOKE else None)
            return m
        except torch.cuda.OutOfMemoryError:
            m.free()
            if attempt == 2 or BATCH <= 4:
                raise
            BATCH //= 2
            print(f"    GPU out of memory -> retrying with batch {BATCH}", flush=True)


def main():
    print(f">>> step10c_deberta_finetune.py running {datetime.now():%H:%M}{' (SMOKE TEST)' if SMOKE else ''} <<<",
          flush=True)
    if not SMOKE and too_late(EXPECTED):
        print(f"SKIPPED: it is {datetime.now():%H:%M}; Step 10c needs ~{EXPECTED.seconds // 60} min "
              f"and the laptop is needed at {DEADLINE:%H:%M}. Run it later.", flush=True)
        return
    device = "cuda" if torch.cuda.is_available() and not SMOKE else "cpu"
    if device == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.9)
    items = load_items()
    data = [(r["sentence"], WORDING[a], v) for r, a, v in items]
    review_ids = [r["review_id"] for r, _, _ in items]
    if SMOKE:
        data, review_ids = data[:40], review_ids[:40]
    truth = [v for _, _, v in data]
    folds = list(GroupKFold(n_splits=2 if SMOKE else N_FOLDS).split(data, truth, groups=review_ids))
    print(f"Practice mentions: {len(data)} from {len(set(review_ids))} reviews | device {device}", flush=True)

    ckpt = {} if SMOKE or not CHECKPOINT.exists() else json.loads(CHECKPOINT.read_text())
    # untrained model (Step 10b wording) on the same mentions = the bar to beat
    if "zero_shot" not in ckpt:
        m = Absa(device)
        ckpt["zero_shot"] = m.predict(data)
        m.free()
        if not SMOKE:
            CHECKPOINT.write_text(json.dumps(ckpt))
    pred = [None] * len(data)
    t_start = time.time()
    for k, (tr, te) in enumerate(folds, 1):
        key = f"fold{k}"
        if key not in ckpt:
            t0 = time.time()
            m = train_with_retry(device, [data[i] for i in tr], SEED + k)
            ckpt[key] = {"idx": [int(i) for i in te], "pred": m.predict([data[i] for i in te])}
            m.free()
            if not SMOKE:
                CHECKPOINT.write_text(json.dumps(ckpt))
            print(f"  round {k}/{len(folds)} done in {time.time() - t0:.0f}s "
                  f"(total {(time.time() - t_start) / 60:.0f} min)", flush=True)
        for i, p in zip(ckpt[key]["idx"], ckpt[key]["pred"]):
            pred[i] = p

    out = [f"STEP 10c - DeBERTa FINE-TUNED ON OUR LABELS ({datetime.now():%Y-%m-%d %H:%M})",
           f"Practice stack: {len(data)} attribute mentions from {len(set(review_ids))} reviews, "
           f"{len(folds)}-fold cross-validation split by review (each mention graded by a model that never saw its review)",
           f"Settings: lr {LR}, {EPOCHS} passes, batch {BATCH}, bf16, 8-bit AdamW\n"]
    res = {}
    for name, p in [("Untrained (Step 10b wording)", ckpt["zero_shot"]), ("Fine-tuned (Step 10c)", pred)]:
        acc, f1, lines = grade(truth, p)
        neg = [q == "-" for t, q in zip(truth, p) if t == "-"]
        res[name] = (acc, f1)
        out += [f"--- {name} ---"] + lines + [f"  Complaints caught: {sum(neg) / max(1, len(neg)):.0%}", ""]
    out.append("Accuracy per attribute (untrained -> fine-tuned):")
    attrs = [a for _, a, _ in items][:len(data)]
    for a in WORDING:
        ix = [i for i, aa in enumerate(attrs) if aa == a]
        if ix:
            z = sum(ckpt["zero_shot"][i] == truth[i] for i in ix) / len(ix)
            f = sum(pred[i] == truth[i] for i in ix) / len(ix)
            out.append(f"  {a:11s} {z:4.0%} -> {f:4.0%}  ({len(ix)} mentions)")
    better = res["Fine-tuned (Step 10c)"][1] > res["Untrained (Step 10b wording)"][1]
    out.append(f"\nVERDICT: fine-tuned is {'BETTER' if better else 'NOT better'} on average F1 "
               f"({res['Untrained (Step 10b wording)'][1]:.2f} -> {res['Fine-tuned (Step 10c)'][1]:.2f})")

    # final model on ALL practice mentions (only worth keeping if it helped)
    if better and not SMOKE:
        if too_late(EXPECTED / 5):
            out.append(f"Final model NOT trained: not enough time before {DEADLINE:%H:%M}. Re-run this script later "
                       "(cross-validation is checkpointed, only the final model will be trained).")
        else:
            t0 = time.time()
            m = train_with_retry(device, data, SEED)
            MODEL_OUT.mkdir(parents=True, exist_ok=True)
            m.model.save_pretrained(MODEL_OUT)
            m.tok.save_pretrained(MODEL_OUT)
            (MODEL_OUT / "step10c_config.json").write_text(json.dumps(
                {"base_model": MODEL_ID, "wording": WORDING, "lr": LR, "epochs": EPOCHS, "batch": BATCH,
                 "cv_avg_f1": round(res["Fine-tuned (Step 10c)"][1], 4)}, indent=2))
            m.free()
            out.append(f"Final model trained on all {len(data)} mentions in {time.time() - t0:.0f}s, saved to {MODEL_OUT}")
    text = "\n".join(out)
    print("\n" + text, flush=True)
    if not SMOKE:
        REPORT.write_text(text, encoding="utf-8")
        print(f"\nSaved to: {REPORT}", flush=True)


if __name__ == "__main__":
    main()
