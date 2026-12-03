"""Phase D3 - teach the good/bad model Reddit language (like Step 10c taught it Amazon language).

Why: Phase D2 check - on Reddit the Step 10c model was right only 63% of the time (Amazon exam: 90%);
it called neutral talk ("looks like a Foamposite", sizing reports, tech descriptions) positive.

Training data (practice only, the two exams are never used for training):
  - Amazon practice mentions (same 2,017 as Step 10c)
  - Reddit practice mentions: 800-sentence practice sheet + the first 200-sentence check, counted TWICE
    (decided before training, so the ~750 Reddit mentions are not drowned out by Amazon's 2,017)
Same base model and settings as Step 10c (DeBERTa-v3-large ABSA, lr 1e-5, 3 passes, bf16, 8-bit AdamW).

Graded ONCE on two exams it never saw, against the current Step 10c model:
  - Reddit exam: 200 new hand-labelled Reddit sentences (labelled before any model output)
  - Amazon exam: the Step 12 exam mentions (must not get worse - Amazon scores could then use it too)

  .venv\\Scripts\\python.exe -u pipeline\\phaseD3_finetune_reddit.py
"""
import json
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import torch

import step10c_deberta_finetune as c10
import phaseD2_reddit_check as d2
from step10_absa_sentiment import grade

DATA = c10.DATA
MODEL_OUT = DATA / "models" / "phaseD3_deberta_reddit"
REPORT = DATA / "results" / "phaseD3_reddit_sentiment.txt"
REDDIT_COPIES = 2


def reddit_items(sheet_path, parts):
    sheet = {json.loads(l)["id"]: json.loads(l) for l in open(sheet_path, encoding="utf-8")}
    out = []
    for rid, (labs, _) in d2.load_labels(parts).items():
        for tok in labs.split():
            a, v = tok.split("=")
            out.append((sheet[rid]["sentence"], c10.WORDING[a], v))
    return out


def main():
    print(f">>> phaseD3_finetune_reddit.py {datetime.now():%H:%M} <<<", flush=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device != "cuda":
        sys.exit("STOPPED: no NVIDIA GPU found (check the ASUS GPU mode / charger)")
    torch.cuda.set_per_process_memory_fraction(0.9)
    amazon = [(r["sentence"], c10.WORDING[a], v) for r, a, v in c10.load_items()]
    reddit = reddit_items(d2.TRAIN_SHEET, d2.TRAIN_PARTS) + reddit_items(d2.SHEET, d2.PARTS)
    data = amazon + reddit * REDDIT_COPIES
    print(f"Training mentions: Amazon {len(amazon)} + Reddit {len(reddit)} x{REDDIT_COPIES} = {len(data)}", flush=True)

    rx = reddit_items(d2.TEST_SHEET, d2.TEST_PARTS)
    rows = [json.loads(l) for l in open(c10.LABELS, encoding="utf-8")]
    ax = [(r["sentence"], c10.WORDING[a], v) for r in rows if r["split"] == "test" for a, v in r["labels"].items()]
    print(f"Exams: Reddit {len(rx)} mentions, Amazon {len(ax)} mentions", flush=True)

    # current Step 10c model on both exams = the bar to beat
    old = c10.Absa.__new__(c10.Absa)
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    old.device = device
    old.tok = AutoTokenizer.from_pretrained(c10.MODEL_OUT)
    old.model = AutoModelForSequenceClassification.from_pretrained(c10.MODEL_OUT).to(device)
    old.to_id = {c: old.model.config.label2id[c10.TO_MODEL[c]] for c in c10.CLASSES}
    old.from_id = {i: c for c, i in old.to_id.items()}
    p_old_r, p_old_a = old.predict(rx), old.predict(ax)
    old.free()

    t0 = time.time()
    m = c10.train_with_retry(device, data, c10.SEED)
    train_s = time.time() - t0
    p_new_r, p_new_a = m.predict(rx), m.predict(ax)

    out = [f"PHASE D3 - good/bad model fine-tuned on Amazon + Reddit practice labels ({datetime.now():%Y-%m-%d %H:%M})",
           f"Training: Amazon {len(amazon)} + Reddit {len(reddit)} mentions (Reddit counted x{REDDIT_COPIES}), "
           f"lr {c10.LR}, {c10.EPOCHS} passes, batch {c10.BATCH}, bf16, 8-bit AdamW; trained in {train_s / 60:.1f} min", ""]
    res = {}
    for exam, truth, po, pn in (("REDDIT EXAM", [v for _, _, v in rx], p_old_r, p_new_r),
                                ("AMAZON EXAM (Step 12)", [v for _, _, v in ax], p_old_a, p_new_a)):
        out.append(f"=== {exam}: {len(truth)} mentions ===")
        for name, p in (("Step 10c (Amazon only)", po), ("Phase D3 (Amazon + Reddit)", pn)):
            acc, f1, lines = grade(truth, p)
            res[(exam, name)] = (acc, f1)
            out += [f"--- {name}: accuracy {acc:.0%}, average F1 {f1:.2f}"] + lines[1:]
            counted = [(t, q) for t, q in zip(truth, p) if q != "0"]
            out.append(f"  Counted as good/bad: {len(counted)}, right sign {sum(t == q for t, q in counted) / max(1, len(counted)):.0%}, "
                       f"actually neutral {sum(t == '0' for t, _ in counted) / max(1, len(counted)):.0%}")
        out.append("")
    r_better = res[("REDDIT EXAM", "Phase D3 (Amazon + Reddit)")][1] > res[("REDDIT EXAM", "Step 10c (Amazon only)")][1]
    a_drop = res[("AMAZON EXAM (Step 12)", "Step 10c (Amazon only)")][1] - res[("AMAZON EXAM (Step 12)", "Phase D3 (Amazon + Reddit)")][1]
    out.append(f"VERDICT: Reddit {'BETTER' if r_better else 'NOT better'}; Amazon F1 change {-a_drop:+.2f}")
    MODEL_OUT.mkdir(parents=True, exist_ok=True)
    m.model.save_pretrained(MODEL_OUT)
    m.tok.save_pretrained(MODEL_OUT)
    (MODEL_OUT / "step10c_config.json").write_text(json.dumps(
        {"base_model": c10.MODEL_ID, "wording": c10.WORDING, "lr": c10.LR, "epochs": c10.EPOCHS, "batch": c10.BATCH,
         "reddit_copies": REDDIT_COPIES, "reddit_exam_f1": round(res[("REDDIT EXAM", "Phase D3 (Amazon + Reddit)")][1], 4),
         "amazon_exam_f1": round(res[("AMAZON EXAM (Step 12)", "Phase D3 (Amazon + Reddit)")][1], 4)}, indent=2))
    m.free()
    out.append(f"Model saved to {MODEL_OUT} (used for Reddit scoring only if Vedant approves)")
    REPORT.write_text("\n".join(out), encoding="utf-8")
    print("\n".join(out), flush=True)


if __name__ == "__main__":
    main()
