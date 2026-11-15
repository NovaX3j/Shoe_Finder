# Cleat Sheet

A basketball shoe recommendation guide whose attribute scores (traction, cushioning, support, durability) come from **what buyers actually wrote**, read by NLP models trained and tested on hand-labelled reviews.

Built for Purdue's Launchpad club.

## How it works

```
Reviews ──► find what each sentence is about ──► decide good or bad ──► 0–10 score per attribute ──► website
           ("Great grip" → traction)              (traction → positive)    (traction 8.1 / 10)
```

The website (`MVP/shoe-mvp.html`) lets a user pick a sport, browse shoes, open a shoe page, and tune attribute sliders so shoes re-rank by closeness to their targets.

## Pipeline

| Step | Script | What it does | Status |
|---|---|---|---|
| 1–2 | — | Download the Amazon Review Data (2018), Clothing/Shoes/Jewelry metadata + 5-core reviews | done |
| 3 | `pipeline/step3_filter_meta.py` | Keep products mentioning basketball / volleyball | done |
| 4 | `pipeline/step4_filter_shoes.py` | Keep real shoes for exactly one sport; clean brand and price | done |
| 5 | `pipeline/step5_pull_reviews.py` | Pull the text reviews for those shoes (8,164 basketball reviews) | done |
| 6 | `pipeline/step6_group_models.py` | Group colour/size listings into shoe models (410 basketball models) using title normalisation, fuzzy matching and union-find | done |
| 7 | `pipeline/step7*.py` | Build the hand-labelled answer key: 593 reviews, split into a practice stack (295) and a locked exam stack (298); inter-annotator agreement κ = 0.87 | done |
| 8 | `pipeline/step8_keyword_aspects.py` | Keyword baseline for "which attribute is this sentence about?" — average F1 0.80 on the practice stack | done |
| 9 | `pipeline/step9_setfit_aspects.py` | SetFit (fine-tuned sentence embeddings, MiniLM vs MPNet), 5-fold cross-validation grouped by review | written, not yet run |
| 10 | — | Per-attribute sentiment with a DeBERTa ABSA model | planned |
| 11 | — | Aggregate to 0–10 scores with duplicate removal and Bayesian averaging | planned |
| 12 | — | One-time final evaluation on the exam stack | planned |
| 13–15 | — | Score current shoes from YouTube comments (YouTube Data API) | planned |
| 16–18 | — | `basketball.json` database, website update, price sources | planned |

Results of finished steps are in `results/`.

## Folder layout

```
pipeline/          the numbered pipeline steps, run in order
tools/             peek.py (inspect the raw files), check_gz.py (verify downloads)
scoring_reviews/   label sheets and the answer key (labels.jsonl)
results/           reports from each evaluation step
MVP/               the website and the project plan documents
raw_data/          (not in git) the two downloaded Amazon files
cleaned_data/      (not in git) outputs of steps 3–6
models/            (not in git) trained models
```

## Reproduce it

1. **Python environment** (Python 3.14):
   ```
   python -m venv .venv
   .venv\Scripts\python.exe -m pip install --only-binary=:all: -r requirements.txt
   ```
   `requirements.txt` pins the CUDA 13.0 build of PyTorch (`torch==2.14.1+cu130`), which comes from `https://download.pytorch.org/whl/cu130`. Without an NVIDIA GPU, install the regular `torch` instead; everything runs on CPU, just slower.
2. **Data:** download `meta_Clothing_Shoes_and_Jewelry.json.gz` and `Clothing_Shoes_and_Jewelry_5.json.gz` from the [Amazon Review Data (2018)](https://nijianmo.github.io/amazon/index.html) page into `raw_data/`, then verify them with `tools/check_gz.py`.
3. **Run the steps in order** from the project folder, waiting for each to print `Saved to:` before starting the next:
   ```
   .venv\Scripts\python.exe pipeline\step3_filter_meta.py
   .venv\Scripts\python.exe pipeline\step4_filter_shoes.py
   ...
   ```

## Data note

The Amazon review data is published for research use and is not included here. The label sheets in `scoring_reviews/` contain short excerpts from those reviews, used only to evaluate the models.
