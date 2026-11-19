"""Step 9b - use a different embedding model for one attribute than the one that won.

Vedant 2026-11-18: use MPNet for cushioning too (BGE-large won it 0.81 vs 0.79), so all 7
attributes use the same, smaller, faster model in Step 11.

  .venv\\Scripts\\python.exe -u pipeline\\step9b_switch_model.py cushioning MPNet

- Uses the cross-validation results already in the 9b checkpoint (no re-running rounds):
  the cut-off is re-tuned for the chosen model exactly like step9b_hybrid_aspects.py does.
- Trains the chosen model on the whole practice stack (~12 min for MPNet) and saves it to
  models/step9b_hybrid/<attribute>, with a matching hybrid_config.json.
- The previous model folder is kept as models/step9b_hybrid/<attribute>_<old model>_backup.
- Then re-writes results/step9b_summary.txt.
"""
import json
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import step9b_hybrid_aspects as h
import torch

attr, name = sys.argv[1].lower(), sys.argv[2]
assert attr in h.ATTRS and name in h.CANDIDATES, f"usage: <{'|'.join(h.ATTRS)}> <{'|'.join(h.CANDIDATES)}>"
if not torch.cuda.is_available():
    sys.exit("STOPPED: no NVIDIA GPU found (set ASUS GPU mode to Standard, restart if needed).")
torch.cuda.set_per_process_memory_fraction(h.GPU_MEMORY_CAP)

path = h.MODEL_DIR / attr
old = json.loads((path / "hybrid_config.json").read_text())
if old["embedding_name"] == name:
    sys.exit(f"{attr} already uses {name} - nothing to do.")

practice, texts, y, groups, core, _ = h.load_practice()
j = h.ATTRS.index(attr)
truth = y[:, j]
conf = h.confidences(h.load_checkpoint(), name, attr, len(texts))
cut = h.best_cutoff(truth, core[:, j], conf)
f1 = h.score_one(truth, ((core[:, j] == 1) | (conf >= cut)).astype(int), groups)[2]
print(f"{attr}: switching {old['embedding_name']} (F1 {old['practice_f1']:.2f}, cut-off {old['cutoff']}) "
      f"-> {name} (F1 {f1:.2f}, cut-off {cut})", flush=True)

backup = h.MODEL_DIR / f"{attr}_{old['embedding_name']}_backup"
if backup.exists():
    shutil.rmtree(backup)
path.rename(backup)
print(f"Old model kept at: {backup}", flush=True)

t0 = time.time()
model = h.train_specialist(name, texts, truth, h.gpu_mode())
model.save_pretrained(str(path))
del model
h.free_gpu()
(path / "hybrid_config.json").write_text(json.dumps({
    "attribute": attr, "embedding_name": name, "embedding_model": h.CANDIDATES[name],
    "cutoff": cut, "core_words": h.CORE_WORDS[attr],
    "rule": "yes if a core word matches, else specialist yes-confidence >= cutoff",
    "practice_f1": round(f1, 4),
    "note": f"chosen by Vedant 2026-11-18 over {old['embedding_name']} (F1 {old['practice_f1']:.4f}) "
            "so all attributes use the same model",
}, indent=2), encoding="utf-8")
print(f"Final {name} {attr} model trained in {time.time() - t0:.0f}s, saved to {path}", flush=True)
h.summary()
