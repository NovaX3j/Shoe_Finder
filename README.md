# Shoe Finder

A basketball shoe guide whose attribute scores (traction, cushioning, support, durability, comfort, fit, looks) come from **what buyers actually wrote**. Fine-tuned language models read every review sentence. The models were trained and then tested on reviews we labelled by hand.

Built for Purdue's Launchpad club.

**Open the website:** double-click `MVP/shoe-mvp.html` (keep `basketball.js` in the same folder). It has 296 basketball shoes with photos, search, a brand filter, a 0–10 bar per attribute with a real review quote as evidence, and sliders that re-rank shoes by how close they are to what you want.

## How it works

```
Reviews ──► which attribute is each sentence about? ──► good or bad? ──► 0–10 score per attribute ──► website
           ("Great grip on dusty courts" → traction)   (→ positive)     (traction 8.1 / 10)
```

1. **Attribute detection (Step 9b):** for each attribute, a sentence counts if it contains a hand-checked core word OR a fine-tuned SetFit model (MPNet) is confident enough. The confidence cut-off was tuned on the practice stack.
2. **Good or bad (Step 10c):** DeBERTa-v3-large ABSA, fine-tuned on our own labelled mentions, so it learns shoe language ("runs small" = bad fit, "squeaky" = good traction).
3. **Scores (Step 11):**
   - A shoe is one model, with all its colour listings merged. Duplicate reviews are counted once, and each review counts at most 3 sentences per attribute.
   - The share of positive mentions is pulled toward the average when there are few mentions (k = 5), then stretched to 0–10 separately for each attribute.
   - A score is shown only when it has at least 5 clear mentions from at least 3 different reviews.

## Final exam results (Step 12)

The exam stack has 767 hand-labelled reviews (3,126 sentences). No model ever trained or tuned on them, and they were graded once at the end. The 95% ranges come from a bootstrap over reviews. Full report: `results/step12_final_exam.txt`.

| What is graded | Simple baseline | Our final model |
|---|---|---|
| Which attribute? (average F1, 7 attributes) | keywords 0.79 | **0.85** (0.84–0.87) |
| Good or bad? (average F1, 3 classes, 2,049 mentions) | star rating 0.48 · untrained DeBERTa 0.64 | **0.78** (0.76–0.80) |
| Good or bad? (accuracy) | star rating 71% · untrained DeBERTa 80% | **90%** |
| Whole pipeline: mentions counted with the right sign | — | precision 81%, recall 82%; only 2% counted with the wrong sign |

The exam numbers match the practice-stack cross-validation (attributes 0.86, sentiment 0.79), so the models did not overfit.

## Pipeline

| Step | Script | What it does |
|---|---|---|
| 1–6 | `pipeline/step3_filter_meta.py` … `step6_group_models.py` | Amazon Review Data (2018): keep basketball/volleyball shoes, pull their reviews, and group colour/size listings into shoe models (title normalisation, fuzzy matching, union-find) |
| 3.5 | `pipeline/step3_5_amazon2023.py` | The same filtering for **Amazon Reviews 2023**, which has every review up to Sep 2023: 47,914 basketball reviews (2018: 8,164) in 5,227 listing groups |
| 7 | `pipeline/step7*.py` | Hand-labelled answer key: 1,530 reviews (6,183 sentences), split by review into a practice stack (763) and a locked exam stack (767) |
| 8 | `pipeline/step8_keyword_aspects.py` | Keyword baseline for attribute detection |
| 9 / 9b | `pipeline/step9_setfit_aspects.py`, `step9b_hybrid_aspects.py` | SetFit (MPNet vs BGE-large) with 5-fold cross-validation grouped by review, plus core words and a tuned cut-off. **Used.** |
| 9c | `pipeline/step9c_deberta_aspects.py` | One DeBERTa-v3-large multi-label model as an alternative: average F1 0.83 vs 0.86, so 9b was kept |
| 10 / 10b / 10c | `pipeline/step10*.py` | Sentiment: DeBERTa ABSA as it came, the best wording for each attribute, then fine-tuning on our labels. **10c used.** |
| 11 | `pipeline/step11_shoe_scores.py --data 2023` | Scores per shoe model, also merging split listings of the same shoe (646 merges) |
| 12 | `pipeline/step12_final_exam.py` | The one-time final exam above |
| C1 | `pipeline/phaseC1_export_basketball_json.py` | Website database `MVP/basketball.json` (+ `basketball.js`): shoes with at least 3 of 7 attributes scored. Generic, keyword-stuffed and kids' listings are removed and display names are cleaned |

Dropped on purpose: **prices** (out of scope); **YouTube comments** (the API policy restricts scores derived from comments); **Reddit** (API access needs approval, and scraping is not allowed). Reports from every step are in `results/`.

## Folder layout

```
pipeline/          the numbered pipeline steps
tools/             helpers (inspect raw files, verify downloads, power settings)
scoring_reviews/   label sheets and the answer key (labels.jsonl)
results/           reports from each step (step12_final_exam.txt = final numbers)
MVP/               the website (shoe-mvp.html + basketball.js/.json) and project plan documents
raw_data/          (not in git) downloaded Amazon files
cleaned_data/      (not in git) 2018 outputs of steps 3–6
data2023/          (not in git) 2023 outputs of steps 3–6
models/            (not in git) trained models
```

## Reproduce it

1. **Python environment** (Python 3.14):
   ```
   python -m venv .venv
   .venv\Scripts\python.exe -m pip install --only-binary=:all: -r requirements.txt
   ```
   `requirements.txt` pins the CUDA 13.0 build of PyTorch (`torch==2.14.1+cu130`) from `https://download.pytorch.org/whl/cu130`. Without an NVIDIA GPU, install the regular `torch`: everything runs on the CPU, just slower. Training was done on an 8 GB RTX 5070 Laptop GPU with bf16 and 8-bit AdamW.
2. **Data:** download `meta_Clothing_Shoes_and_Jewelry.jsonl` and `Clothing_Shoes_and_Jewelry.jsonl` from [Amazon Reviews 2023](https://amazon-reviews-2023.github.io/) into `raw_data/amazon2023/raw/` (the files are about 46 GB and can be deleted after filtering).
3. **Run, from the project folder:**
   ```
   .venv\Scripts\python.exe pipeline\step3_5_amazon2023.py meta
   .venv\Scripts\python.exe pipeline\step4_filter_shoes.py data2023
   .venv\Scripts\python.exe pipeline\step3_5_amazon2023.py reviews
   .venv\Scripts\python.exe pipeline\step6_group_models.py data2023
   .venv\Scripts\python.exe pipeline\step11_shoe_scores.py --data 2023
   .venv\Scripts\python.exe pipeline\phaseC1_export_basketball_json.py
   ```
   Steps 9b and 10c train the models used here (each takes hours). Step 12 grades them on the exam stack.

## Data note

The Amazon review data (Amazon Reviews 2023, McAuley Lab, UCSD) is published for research use and is not included here. The label sheets, `basketball.json` and the score files contain short review excerpts, used to evaluate the models and as evidence on the website.
