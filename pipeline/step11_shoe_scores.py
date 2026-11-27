"""Step 11 - turn every basketball review into 0-10 attribute scores per shoe model.

Pipeline (all basketball reviews from Step 5, grouped into models by Step 6):
  1. Shoe = one MODEL (all colour listings merged). Duplicate reviews (same model + same text +
     same date - Amazon copies them across listings) are counted once.
  2. Kids models are merged into the matching adult model (exact name match); kids models
     without an approved adult match are dropped. Possible fuzzy matches are only PROPOSED
     (results/step11_kids_merge_proposals.txt) and used once Vedant approves them in
     scoring_reviews/kids_merges_approved.json.
  3. Reviews are split into sentences exactly like the answer key (Step 7).
  4. WHICH attributes a sentence talks about: Step 9b hybrids (core word OR MPNet confidence
     >= cut-off). "--aspects 9c" uses the Step 9c DeBERTa instead, if Vedant picks it.
  5. GOOD/BAD: the fine-tuned DeBERTa from Step 10c (Step 10b wording), top answer = full vote.
  6. Per shoe and attribute (Vedant's decisions, 2026-11-16):
       - every sentence counts, but at most 3 sentences per review per attribute
       - neutral mentions are evidence only, not in the score
       - score % = (positives + 5 x average) / (positives + negatives + 5),
         average = pooled share of positives for that attribute over all basketball shoes
       - shown only with >= 5 non-neutral mentions from >= 3 different reviews
       - 0-10 = stretched absolute: % mapped linearly so LOW -> 0 and HIGH -> 10 (clipped)
  Not yet decided by Vedant, so set to the recommended defaults and listed in the report:
       quotes (2 praise + 2 complaints, most confident, <= 25 words, one per review),
       "limited data" flag below 15 mentions, LOW/HIGH end points (provisional: 5th/95th
       percentile of shown shoes), no overall score.

Model outputs are cached in results/step11_cache/, so changing the scoring rules re-runs in
seconds. Output: results/step11_shoe_scores.json + results/step11_shoe_scores.txt (report).

  .venv\\Scripts\\python.exe -u pipeline\\step11_shoe_scores.py                 (GPU, ~30-60 min first time)
  .venv\\Scripts\\python.exe -u pipeline\\step11_shoe_scores.py --smoke         (tiny CPU code check)
  .venv\\Scripts\\python.exe -u pipeline\\step11_shoe_scores.py --aspects 9c    (use the 9c detector)
"""
import gc
import hashlib
import json
import re
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import step9b_hybrid_aspects as h          # ATTRS, core words, MODEL_DIR, GPU memory setting
import numpy as np
import torch

DATA = h.DATA
# "--data 2023" = Amazon Reviews 2023 (pipeline/step3_5_amazon2023.py), separate outputs
DATASET = sys.argv[sys.argv.index("--data") + 1] if "--data" in sys.argv else "2018"
SRC = DATA / "data2023" if DATASET == "2023" else DATA
TAG = "_2023" if DATASET == "2023" else ""
REVIEWS = SRC / "cleaned_data" / "step5_shoe_reviews.jsonl"
MODELS = SRC / "cleaned_data" / "step6_model_groups.jsonl"
APPROVED_KIDS = DATA / "scoring_reviews" / f"kids_merges_approved{TAG}.json"
RESULTS = h.RESULTS
CACHE = RESULTS / "step11_cache"
OUT_JSON = RESULTS / f"step11_shoe_scores{TAG}.json"
OUT_TXT = RESULTS / f"step11_shoe_scores{TAG}.txt"
KIDS_PROPOSALS = RESULTS / f"step11_kids_merge_proposals{TAG}.txt"
SENTIMENT_DIR = DATA / "models" / "step10c_deberta"
DEBERTA_9C_DIR = DATA / "models" / "step9c_deberta_aspects"

ATTRS = h.ATTRS
SMOKE = "--smoke" in sys.argv
ASPECTS = sys.argv[sys.argv.index("--aspects") + 1] if "--aspects" in sys.argv else "9b"

# --- scoring rules (Vedant 2026-11-16) ---
K = 5                      # imaginary "average" mentions added to every shoe
MAX_PER_REVIEW = 3         # sentences per review per attribute
MIN_MENTIONS, MIN_REVIEWS = 5, 3
# --- recommended defaults, NOT yet confirmed by Vedant (listed in the report) ---
LIMITED_BELOW = 15         # "limited data" flag
N_QUOTES, QUOTE_MAX_WORDS = 2, 25
LOW, HIGH = None, None     # per-attribute 0-10 end points {attr: value}; None = provisional 5th/95th percentile
YOUTH_WORDS = {"y", "gs", "ps", "td", "bg", "kid", "kids", "boys", "boy", "girls", "girl", "youth", "big",
               "little", "grade", "school", "toddler", "toddlers", "preschool", "junior", "jr", "infant"}


def split_sentences(text):            # identical to pipeline/step7_make_label_sheet.py
    parts = re.split(r"(?<=[.!?])\s+|\n+", text.strip())
    return [p.strip() for p in parts if p.strip()]


def by_length(texts):
    """Order that groups similar-length texts, so batches carry little padding (results identical)."""
    return np.argsort([len(t) for t in texts], kind="stable")


INFER_BATCH = {"mpnet": 1024, "deberta": 192}   # inference only (no training) -> biggest batch that fits


def free():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ---------------------------------------------------------------- 1-2: shoes and reviews
def load_models():
    rows = [json.loads(l) for l in open(MODELS, encoding="utf-8")]
    rows = [r for r in rows if r["sport"] == "basketball"]
    for r in rows:
        if isinstance(r["asins"], str):
            r["asins"] = json.loads(r["asins"].replace("'", '"'))
    return {r["model_id"]: r for r in rows}


def plain_key(key):
    return " ".join(sorted(w for w in key.split() if w not in YOUTH_WORDS))


def merge_kids(models):
    """kids model_id -> adult model_id (exact match + approved fuzzy ones); also writes proposals."""
    adult = {(m["brand"], m["key"]): mid for mid, m in models.items() if m["audience"] == "adult"}
    adult_plain = defaultdict(list)
    for mid, m in models.items():
        if m["audience"] == "adult":
            adult_plain[(m["brand"], plain_key(m["key"]))].append(mid)
    approved = {}
    if APPROVED_KIDS.exists():
        approved = {k: v for k, v in json.loads(APPROVED_KIDS.read_text(encoding="utf-8")).items() if v}
    merge, proposals = {}, []
    for mid, m in models.items():
        if m["audience"] != "kids":
            continue
        if (m["brand"], m["key"]) in adult:
            merge[mid] = adult[(m["brand"], m["key"])]
        elif mid in approved and approved[mid] in models:
            merge[mid] = approved[mid]
        else:
            cands = adult_plain.get((m["brand"], plain_key(m["key"])), [])
            if not cands:          # word-overlap fallback: same brand, same numbers, >= 60% shared words
                kw = set(plain_key(m["key"]).split())
                nums = {w for w in kw if re.search(r"\d", w)}
                for (b, pk), mids in adult_plain.items():
                    aw = set(pk.split())
                    if b == m["brand"] and kw and nums == {w for w in aw if re.search(r"\d", w)} \
                            and len(kw & aw) / len(kw | aw) >= 0.6:
                        cands += mids
            proposals.append((mid, int(m["n_reviews"]), cands))
    lines = ["KIDS -> ADULT MERGE PROPOSALS (nothing here is used until approved)",
             f"To approve, put pairs in {APPROVED_KIDS.name} as {{\"<kids model_id>\": \"<adult model_id>\"}}.",
             f"Kids models merged by exact name: {len(merge)}; not merged: {len(proposals)} "
             f"({sum(n for _, n, _ in proposals)} reviews)\n"]
    for mid, n, cands in sorted(proposals, key=lambda x: -x[1]):
        lines.append(f"{n:4d} reviews  {mid}")
        for c in cands:
            lines.append(f"              -> candidate: {c}  ({models[c]['n_reviews']} reviews)")
        if not cands:
            lines.append("              -> no candidate found (dropped)")
    if not SMOKE:
        KIDS_PROPOSALS.write_text("\n".join(lines), encoding="utf-8")
    return merge, len(proposals)


def merge_same_name(models):
    """Adult models whose cleaned display name and brand are identical are the same shoe split
    over listings Step 6 did not join (e.g. two "adidas Light Em Up 2") -> pool their reviews
    under the most-reviewed one (2026-11-27)."""
    from phaseC1_export_basketball_json import clean_name
    groups = defaultdict(list)
    for mid, m in models.items():
        if m["audience"] == "adult":
            groups[(m["brand"].lower(), clean_name(m["name"], m["brand"]).lower())].append(mid)
    canon = {}
    for mids in groups.values():
        if len(mids) > 1:
            top = max(mids, key=lambda x: int(models[x]["n_reviews"]))
            canon.update({x: top for x in mids if x != top})
    return canon


def load_sentences(models, merge, same_name=None):
    same_name = same_name or {}
    """Deduplicated basketball reviews -> flat sentence list."""
    asin_model = {}
    for mid, m in models.items():
        target = merge.get(mid, mid if m["audience"] == "adult" else None)
        target = same_name.get(target, target)
        if target:
            for a in m["asins"]:
                asin_model[a] = target
    seen, sents, reviews = set(), [], []
    dupes = 0
    for line in open(REVIEWS, encoding="utf-8"):
        r = json.loads(line)
        mid = asin_model.get(r["asin"])
        if mid is None:
            continue
        sig = (mid, " ".join(r["text"].lower().split()), r["time"])
        if sig in seen:
            dupes += 1
            continue
        seen.add(sig)
        rid = len(reviews)
        reviews.append({"model_id": mid, "stars": r["rating"]})
        for k, s in enumerate(split_sentences(r["text"])):
            sents.append({"rid": rid, "k": k, "model_id": mid, "text": s})
        if SMOKE and len(reviews) >= 40:
            break
    return sents, reviews, dupes


# ---------------------------------------------------------------- 4: which attributes
def cached(name, texts, fn):
    """Run fn(texts) once per (name, exact sentence list); reuse the saved result afterwards."""
    if SMOKE:
        return fn(texts)
    CACHE.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha1("\n".join(texts).encode("utf-8")).hexdigest()[:12]
    f = CACHE / f"{name}_{digest}.npy"
    if f.exists():
        print(f"  {name}: using cached result {f.name}", flush=True)
        return np.load(f)
    t0 = time.time()
    out = fn(texts)
    np.save(f, out)
    print(f"  {name}: done in {time.time() - t0:.0f}s (cached as {f.name})", flush=True)
    return out


def aspects_9b(texts):
    from setfit import SetFitModel
    device = "cuda" if torch.cuda.is_available() and not SMOKE else "cpu"
    yes = np.zeros((len(texts), len(ATTRS)), dtype=bool)
    core = np.array([h.core_hits(t) for t in texts], dtype=bool)
    for j, a in enumerate(ATTRS):
        cfg = json.loads((h.MODEL_DIR / a / "hybrid_config.json").read_text())

        def conf_of(tx, a=a):
            m = SetFitModel.from_pretrained(str(h.MODEL_DIR / a), device=device)
            m.model_body.max_seq_length = h.MAX_TOKENS
            order = by_length(tx)
            p = m.predict_proba([tx[i] for i in order], batch_size=INFER_BATCH["mpnet"], show_progress_bar=False)
            p = p.cpu().numpy() if hasattr(p, "cpu") else np.asarray(p)
            p = p[np.argsort(order)]
            del m
            free()
            return p[:, 1].astype(np.float32)
        conf = cached(f"9b_{a}", texts, conf_of)
        yes[:, j] = core[:, j] | (conf >= cfg["cutoff"])
    return yes


def aspects_9c(texts):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    cfg = json.loads((DEBERTA_9C_DIR / "step9c_config.json").read_text())
    core = np.array([h.core_hits(t) for t in texts], dtype=bool)

    def conf_of(tx):
        device = "cuda" if torch.cuda.is_available() and not SMOKE else "cpu"
        tok = AutoTokenizer.from_pretrained(DEBERTA_9C_DIR)
        m = AutoModelForSequenceClassification.from_pretrained(DEBERTA_9C_DIR).to(device).eval()
        out, order, B = [], by_length(tx), INFER_BATCH["deberta"]
        tx = [tx[i] for i in order]
        with torch.no_grad():
            for i in range(0, len(tx), B):
                enc = tok(tx[i:i + B], padding=True, truncation=True, max_length=64, return_tensors="pt").to(device)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
                    out.append(torch.sigmoid(m(**enc).logits.float()).cpu().numpy())
        del m
        free()
        return np.concatenate(out).astype(np.float32)[np.argsort(order)]
    conf = cached("9c_all", texts, conf_of)
    cut = np.array([cfg["cutoffs"][a] for a in ATTRS])
    return core | (conf >= cut)


# ---------------------------------------------------------------- 5: good or bad
def sentiment(pairs):
    """(sentence, attribute) -> (+/-/0 label array, confidence array) with the Step 10c model."""
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    wording = json.loads((SENTIMENT_DIR / "step10c_config.json").read_text())["wording"]
    texts = [f"{s}␟{wording[a]}" for s, a in pairs]          # cache key only

    def run(_):
        device = "cuda" if torch.cuda.is_available() and not SMOKE else "cpu"
        tok = AutoTokenizer.from_pretrained(SENTIMENT_DIR)
        m = AutoModelForSequenceClassification.from_pretrained(SENTIMENT_DIR).to(device).eval()
        names = {i: n.lower() for i, n in m.config.id2label.items()}
        to_lab = {i: {"positive": 1, "negative": -1, "neutral": 0}[names[i]] for i in names}
        out, order, B = [], by_length([s for s, _ in pairs]), INFER_BATCH["deberta"]
        srt = [pairs[i] for i in order]
        with torch.no_grad():
            for i in range(0, len(srt), B):
                chunk = srt[i:i + B]
                enc = tok([s for s, _ in chunk], [wording[a] for _, a in chunk], padding=True,
                          truncation=True, max_length=128, return_tensors="pt").to(device)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
                    p = torch.softmax(m(**enc).logits.float(), -1).cpu().numpy()
                k = p.argmax(1)
                out.append(np.stack([[to_lab[x] for x in k], p.max(1)], 1))
        del m
        free()
        return np.concatenate(out).astype(np.float32)[np.argsort(order)] if out else np.zeros((0, 2), np.float32)
    res = cached("10c_sentiment", texts, run)
    return res[:, 0].astype(int), res[:, 1]


# ---------------------------------------------------------------- 6: scores
def score_shoes(models, sents, reviews, yes, lab, conf, mention_idx):
    per = defaultdict(lambda: {"+": [], "-": [], "0": []})       # (model, attr) -> sentence ids
    used = Counter()                                             # (review, attr) -> counted so far
    for m_i, (i, j) in enumerate(mention_idx):
        s, a = sents[i], ATTRS[j]
        if used[(s["rid"], a)] >= MAX_PER_REVIEW:
            continue
        used[(s["rid"], a)] += 1
        per[(s["model_id"], a)][{1: "+", -1: "-", 0: "0"}[lab[m_i]]].append((i, float(conf[m_i])))
    pooled = {}
    for a in ATTRS:
        p = sum(len(v["+"]) for (m, aa), v in per.items() if aa == a)
        n = sum(len(v["-"]) for (m, aa), v in per.items() if aa == a)
        pooled[a] = p / max(1, p + n)

    n_reviews = Counter(r["model_id"] for r in reviews)
    shoes = {}
    for mid in sorted(n_reviews):
        m = models[mid]
        attrs = {}
        for a in ATTRS:
            v = per.get((mid, a), {"+": [], "-": [], "0": []})
            pos, neg, neu = len(v["+"]), len(v["-"]), len(v["0"])
            revs = {sents[i]["rid"] for i, _ in v["+"] + v["-"]}
            pct = (pos + K * pooled[a]) / (pos + neg + K)
            quotes = {}
            for key, lab_name in (("+", "praise"), ("-", "complaints")):
                picked, seen_r = [], set()
                for i, c in sorted(v[key], key=lambda x: -x[1]):
                    t = sents[i]["text"]
                    if sents[i]["rid"] in seen_r or len(t.split()) > QUOTE_MAX_WORDS:
                        continue
                    picked.append(t)
                    seen_r.add(sents[i]["rid"])
                    if len(picked) == N_QUOTES:
                        break
                quotes[lab_name] = picked
            attrs[a] = {"shown": pos + neg >= MIN_MENTIONS and len(revs) >= MIN_REVIEWS,
                        "pct": round(pct, 4), "positive": pos, "negative": neg, "neutral": neu,
                        "reviews_mentioning": len(revs | {sents[i]["rid"] for i, _ in v["0"]}),
                        "limited_data": pos + neg < LIMITED_BELOW, "quotes": quotes}
        shoes[mid] = {"brand": m["brand"], "name": m["name"], "key": m["key"],
                      "reviews": n_reviews[mid], "attributes": attrs}

    # 0-10 stretch (provisional end points unless LOW/HIGH are set)
    shown_pcts = [s["attributes"][a]["pct"] for s in shoes.values() for a in ATTRS if s["attributes"][a]["shown"]]
    # Vedant 2026-11-27: a SEPARATE 0-10 scale per attribute (reviewers are far harsher on fit and
    # durability than on looks, so one shared scale made every shoe "bad fit" and "great looks").
    ends = {}
    for a in ATTRS:
        p = [s["attributes"][a]["pct"] for s in shoes.values() if s["attributes"][a]["shown"]]
        lo = LOW[a] if LOW else (float(np.percentile(p, 5)) if p else 0.5)
        hi = HIGH[a] if HIGH else (float(np.percentile(p, 95)) if p else 1.0)
        ends[a] = (lo, hi)
        for s in shoes.values():
            d = s["attributes"][a]
            d["score"] = round(float(np.clip((d["pct"] - lo) / max(1e-9, hi - lo), 0, 1) * 10), 1) if d["shown"] else None
    return shoes, pooled, ends


def report(shoes, pooled, ends, stats):
    out = [f"STEP 11 - SHOE SCORES ({datetime.now():%Y-%m-%d %H:%M}){' SMOKE TEST' if SMOKE else ''}",
           f"Data: Amazon reviews {DATASET} | aspect detector: Step {ASPECTS} | sentiment: Step 10c fine-tuned DeBERTa", ""]
    out += [f"  {k}: {v}" for k, v in stats.items()]
    out += ["", "0-10 scale: separate per attribute; % good mapped so the 'to 0' value -> 0 and 'to 10' value -> 10 "
            f"({'set by Vedant' if LOW else 'PROVISIONAL: 5th/95th percentile of that attribute'})", "",
            f"{'attribute':11s} {'avg % good':>10s} {'shoes shown':>11s} {'limited data':>12s} {'to 0':>6s} {'to 10':>6s}"
            f"  score spread (10/50/90th pct)"]
    for a in ATTRS:
        sh = [s["attributes"][a] for s in shoes.values() if s["attributes"][a]["shown"]]
        sc = [d["score"] for d in sh]
        spread = "/".join(f"{np.percentile(sc, q):.1f}" for q in (10, 50, 90)) if sc else "-"
        out.append(f"{a:11s} {pooled[a]:10.0%} {len(sh):11d} {sum(d['limited_data'] for d in sh):12d} "
                   f"{ends[a][0]:6.0%} {ends[a][1]:6.0%}  {spread}")
    out.append("\nTop and bottom shoes per attribute (sanity check; most-reviewed shoes only where possible):")
    for a in ATTRS:
        sh = sorted(((s["attributes"][a]["score"], s["reviews"], s["name"][:70]) for s in shoes.values()
                     if s["attributes"][a]["shown"]), reverse=True)
        if not sh:
            continue
        out.append(f"  {a.upper()}")
        out += [f"    top    {sc:4.1f}  ({n} reviews) {nm}" for sc, n, nm in sh[:3]]
        out += [f"    bottom {sc:4.1f}  ({n} reviews) {nm}" for sc, n, nm in sh[-3:]]
    out += ["", "Not yet confirmed by Vedant (recommended defaults used):",
            f"  - quotes: up to {N_QUOTES} praise + {N_QUOTES} complaints, most confident, <= {QUOTE_MAX_WORDS} words, one per review",
            f"  - 'limited data' flag below {LIMITED_BELOW} non-neutral mentions",
            "  - pooled average per attribute (all mentions of all shoes together)",
            "  - 0-10 end points (see above); no overall score",
            f"  - kids models: only exact-name merges used; fuzzy ones proposed in {KIDS_PROPOSALS.name}"]
    return "\n".join(out)


def main():
    print(f">>> step11_shoe_scores.py running {datetime.now():%H:%M}{' (SMOKE TEST)' if SMOKE else ''} <<<", flush=True)
    if not SMOKE and not torch.cuda.is_available():
        sys.exit("STOPPED: no NVIDIA GPU found (set ASUS GPU mode to Standard, restart if needed).")
    if torch.cuda.is_available() and not SMOKE:
        torch.cuda.set_per_process_memory_fraction(h.GPU_MEMORY_CAP)
    models = load_models()
    merge, unmatched = merge_kids(models)
    same_name = merge_same_name(models)
    sents, reviews, dupes = load_sentences(models, merge, same_name)
    texts = [s["text"] for s in sents]
    print(f"{len(reviews)} reviews ({dupes} duplicates skipped), {len(texts)} sentences, "
          f"{len({r['model_id'] for r in reviews})} shoe models", flush=True)

    print("Finding attributes...", flush=True)
    yes = aspects_9b(texts) if ASPECTS == "9b" else aspects_9c(texts)
    mention_idx = [(i, j) for i, j in zip(*np.nonzero(yes))]
    print(f"{len(mention_idx)} attribute mentions; judging good/bad...", flush=True)
    lab, conf = sentiment([(texts[i], ATTRS[j]) for i, j in mention_idx])

    shoes, pooled, ends = score_shoes(models, sents, reviews, yes, lab, conf, mention_idx)
    stats = {"basketball reviews used": len(reviews), "duplicate reviews skipped": dupes,
             "sentences": len(texts), "attribute mentions": len(mention_idx),
             "shoe models": len(shoes), "kids models merged into adult": len(merge),
             "kids models dropped (no approved match)": unmatched,
             "same-name models merged (split listings)": len(same_name)}
    text = report(shoes, pooled, ends, stats)
    print("\n" + text, flush=True)
    if not SMOKE:
        OUT_JSON.write_text(json.dumps({"made": f"{datetime.now():%Y-%m-%d %H:%M}", "aspects": ASPECTS,
                                        "scale": {a: {"low": lo, "high": hi} for a, (lo, hi) in ends.items()}, "pooled_average": pooled,
                                        "shoes": shoes}, indent=1, ensure_ascii=False), encoding="utf-8")
        OUT_TXT.write_text(text, encoding="utf-8")
        print(f"\nSaved: {OUT_JSON}\n       {OUT_TXT}\n       {KIDS_PROPOSALS}", flush=True)


if __name__ == "__main__":
    main()
