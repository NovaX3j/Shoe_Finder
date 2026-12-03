"""Phase D2 - quality check: do our Amazon-trained models still work on Reddit language?

  sample : 200 Reddit sentences from the pool the scoring will use (sentences that pass the
           one-shoe rule), 100 random + 100 with a performance word, one per comment, one per author
           -> scoring_reviews/reddit_check_sheet.jsonl
  (Claude labels them by hand, same rules as the Amazon answer key ->
   scoring_reviews/reddit_check_parts/partNN.py, dict id -> ("attr=+ attr=-", "note"))
  grade  : run the final 9b + 10c models on them, same grading as Step 12 -> results/phaseD2_reddit_check.txt

  .venv\\Scripts\\python.exe -u pipeline\\phaseD2_reddit_check.py sample
  .venv\\Scripts\\python.exe -u pipeline\\phaseD2_reddit_check.py grade
"""
import json
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from phaseD1_reddit_mentions import find_shoes

DATA = Path(__file__).resolve().parent.parent
MENTIONS = DATA / "data_reddit" / "mentions.jsonl"
SHEET = DATA / "scoring_reviews" / "reddit_check_sheet.jsonl"
PARTS = DATA / "scoring_reviews" / "reddit_check_parts"
REPORT = DATA / "results" / "phaseD2_reddit_check.txt"
ATTRS = ["traction", "cushioning", "support", "durability", "comfort", "fit", "looks"]
SEED, N_RANDOM, N_TARGETED = 42, 100, 100
TOPIC = re.compile(r"\b(grip\w*|traction|slip\w*|squeak\w*|dust\w*|cushion\w*|bounc\w*|impact|court feel|"
                   r"zoom|boost|support\w*|ankle\w*|stab\w*|lockdown|contain\w*|durab\w*|outsole|"
                   r"wore|wear(ing)? out|fell apart|comfort\w*|fit|fits|true to size|tts|narrow|wide|"
                   r"looks?|ugly|clean|colou?rway)\b", re.I)
URL = re.compile(r"https?://\S+|\[([^\]]*)\]\([^)]*\)")
# words for shoes OUTSIDE our catalogue (or bare model numbers): a sentence containing one of these
# does not inherit its comment's shoe - it is probably about that other shoe (Phase D2 check: 10 of 46
# inherited sentences were about another shoe)
OTHER_SHOE = re.compile(r"\b(dunks?|sb|yeezys?|ultra ?boosts?|nmds?|prestos?|vapormax\w*|air ?max(?! (impact|penny))|"
                        r"separates?|birkenstocks?|boots?|slides?|vans|asics|hokas?|crocs|550s?|lillards?|"
                        r"(the|my|those|these|his) \d{1,2}'?s?|\d{1,2}'?s)\b", re.I)


def split_sentences(text):                     # identical to Step 7 / Step 11
    parts = re.split(r"(?<=[.!?])\s+|\n+", text.strip())
    return [p.strip() for p in parts if p.strip()]


def scoring_sentences(row):
    """(sentence, shoe) pairs the scoring would use: the text names one shoe, or the sentence names exactly one."""
    text = URL.sub(lambda m: m.group(1) or " ", row["text"])
    whole = row["shoes"]
    out = []
    for s in split_sentences(text):
        if s.startswith(">"):                  # quoted text from another comment
            continue
        here = find_shoes(s)
        if len(here) == 1:
            out.append((s, next(iter(here))))
        elif not here and len(whole) == 1 and (not STRICT or not OTHER_SHOE.search(s)):
            out.append((s, whole[0]))
    return out


STRICT = True          # False = the rule used for the first 200-sentence check (kept for the record)


def sample():
    if SHEET.exists():
        sys.exit(f"STOP: {SHEET} exists (may already be labelled)")
    random.seed(SEED)
    rows = [json.loads(l) for l in open(MENTIONS, encoding="utf-8")]
    random.shuffle(rows)
    picked, authors, n_rand, n_targ = [], set(), 0, 0
    for r in rows:
        if r["author"] in authors:
            continue
        cands = [(s, shoe) for s, shoe in scoring_sentences(r) if 4 <= len(s.split()) <= 60]
        if not cands:
            continue
        targ = [c for c in cands if TOPIC.search(c[0])]
        if n_targ < N_TARGETED and targ:
            s, shoe = random.choice(targ); group = "targeted"; n_targ += 1
        elif n_rand < N_RANDOM:
            s, shoe = random.choice(cands); group = "random"; n_rand += 1
        else:
            continue
        authors.add(r["author"])
        picked.append({"id": f"rd{len(picked) + 1:03d}", "group": group, "sub": r["sub"], "shoe": shoe,
                       "sentence": s})
        if n_rand >= N_RANDOM and n_targ >= N_TARGETED:
            break
    with open(SHEET, "w", encoding="utf-8") as f:
        for p in picked:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    print(f"Saved {len(picked)} sentences ({n_rand} random, {n_targ} targeted) -> {SHEET}")


TRAIN_SHEET = DATA / "scoring_reviews" / "reddit_train_sheet.jsonl"
TEST_SHEET = DATA / "scoring_reviews" / "reddit_test_sheet.jsonl"
TRAIN_PARTS = DATA / "scoring_reviews" / "reddit_train_parts"
TEST_PARTS = DATA / "scoring_reviews" / "reddit_test_parts"
PERF = re.compile(r"\b(grip\w*|traction|slip\w*|squeak\w*|dust\w*|cushion\w*|bounc\w*|impact|court feel|responsive\w*|"
                  r"firm|soft|plush|zoom|boost|react|support\w*|ankle\w*|stab\w*|lockdown|lock ?down|contain\w*|"
                  r"heel slip|durab\w*|outsole|outdoors?|wore|wear(ing)? out|fell apart|fraying|comfort\w*|"
                  r"true to size|tts|half size|narrow|wide|tight|snug|runs? (big|small|long|short)|play(ed|ing)? in|hoop(ed|ing)? in)\b", re.I)
LOOKS = re.compile(r"\b(looks?|ugly|clean|colou?rway|fire|heat|dope|sick|hideous|design|silhouette)\b", re.I)


def sample2():
    """New sentences, nobody from the first check: 800 PRACTICE (500 performance, 200 looks, 100 random)
    to fine-tune the good/bad model on, and 200 EXAM (100 random + 100 targeted, same design as the first check)."""
    for p in (TRAIN_SHEET, TEST_SHEET):
        if p.exists():
            sys.exit(f"STOP: {p} exists (may already be labelled)")
    random.seed(7)
    used_authors = set()
    first = [json.loads(l) for l in open(SHEET, encoding="utf-8")]
    used_text = {r["sentence"] for r in first}
    rows = [json.loads(l) for l in open(MENTIONS, encoding="utf-8")]
    random.shuffle(rows)
    first_ids = set()
    quota = {"perf": 500, "looks": 200, "random": 100, "test_random": 100, "test_targeted": 100}
    got = {k: [] for k in quota}
    for r in rows:
        if r["author"] in used_authors or r["author"] in first_ids:
            continue
        cands = [(s, shoe) for s, shoe in scoring_sentences(r) if 4 <= len(s.split()) <= 60 and s not in used_text]
        if not cands:
            continue
        perf = [c for c in cands if PERF.search(c[0])]
        looks = [c for c in cands if LOOKS.search(c[0])]
        targ = [c for c in cands if TOPIC.search(c[0])]
        order = ["test_targeted", "test_random", "perf", "looks", "random"]
        random.shuffle(order)                      # no bucket gets the "best" comments first
        for k in order:
            if len(got[k]) >= quota[k]:
                continue
            pool = {"perf": perf, "looks": looks, "random": cands, "test_random": cands, "test_targeted": targ}[k]
            if pool:
                s, shoe = random.choice(pool)
                got[k].append({"group": k, "sub": r["sub"], "shoe": shoe, "sentence": s})
                used_authors.add(r["author"])
                break
        if all(len(got[k]) >= quota[k] for k in quota):
            break
    train = got["perf"] + got["looks"] + got["random"]
    test = got["test_random"] + got["test_targeted"]
    random.shuffle(train)
    for path, rows_, pre in ((TRAIN_SHEET, train, "rt"), (TEST_SHEET, test, "rx")):
        with open(path, "w", encoding="utf-8") as f:
            for i, x in enumerate(rows_, 1):
                x = {"id": f"{pre}{i:03d}", **x}
                if pre == "rx":
                    x["group"] = x["group"].replace("test_", "")
                f.write(json.dumps(x, ensure_ascii=False) + "\n")
        print(f"Saved {len(rows_)} -> {path}")


def load_labels(parts=None):
    labels = {}
    for p in sorted((parts or PARTS).glob("part*.py")):
        ns = {}
        exec(p.read_text(encoding="utf-8"), ns)
        labels.update(ns["L"])
    return labels


def grade():
    which = sys.argv[2] if len(sys.argv) > 2 else "check1"
    sheet_path, parts, report = {"check1": (SHEET, PARTS, REPORT),
                                 "test": (TEST_SHEET, TEST_PARTS, DATA / "results" / "phaseD2_reddit_exam.txt")}[which]
    import numpy as np
    import step11_shoe_scores as s11
    from step10_absa_sentiment import grade as grade_sent
    sheet = [json.loads(l) for l in open(sheet_path, encoding="utf-8")]
    lab = load_labels(parts)
    missing = [r["id"] for r in sheet if r["id"] not in lab]
    if missing:
        sys.exit(f"STOP: {len(missing)} sentences not labelled yet, e.g. {missing[:5]}")
    truth = {}
    for r in sheet:
        d = {}
        for tok in lab[r["id"]][0].split():
            a, v = tok.split("=")
            assert a in ATTRS and v in "+-0", (r["id"], tok)
            d[a] = v
        truth[r["id"]] = d
    texts = [r["sentence"] for r in sheet]
    T = np.array([[a in truth[r["id"]] for a in ATTRS] for r in sheet])
    P = s11.aspects_9b(texts)
    out = [f"PHASE D2 - Reddit quality check: {len(sheet)} hand-labelled Reddit sentences "
           f"({sum(r['group'] == 'random' for r in sheet)} random, {sum(r['group'] == 'targeted' for r in sheet)} "
           f"with a performance word)", "Amazon exam (Step 12) in brackets.", "",
           "A. WHICH ATTRIBUTE?", f"{'attribute':11s} {'real':>5s} {'precision':>10s} {'recall':>7s} {'F1':>5s}"]
    amazon = json.loads((DATA / "results" / "step12_final_exam.json").read_text())
    f1s = []
    for j, a in enumerate(ATTRS):
        tp, fp, fn = int((T[:, j] & P[:, j]).sum()), int((~T[:, j] & P[:, j]).sum()), int((T[:, j] & ~P[:, j]).sum())
        p = tp / (tp + fp) if tp + fp else 0
        r_ = tp / (tp + fn) if tp + fn else 0
        f = 2 * p * r_ / (p + r_) if p + r_ else 0
        f1s.append(f)
        out.append(f"{a:11s} {int(T[:, j].sum()):5d} {p:10.0%} {r_:7.0%} {f:5.2f}  ({amazon['A'][a]['9b_f1']:.2f})"
                   + ("  <- few examples, rough" if T[:, j].sum() < 15 else ""))
    out.append(f"{'AVERAGE':11s} {'':5s} {'':10s} {'':7s} {np.mean(f1s):5.2f}  ({amazon['A']['average']['9b']:.2f})")
    real = [(i, a) for i, r in enumerate(sheet) for a in truth[r["id"]]]
    labs, _ = s11.sentiment([(texts[i], a) for i, a in real])
    pred = [{1: "+", -1: "-", 0: "0"}[int(x)] for x in labs]
    t_s = [truth[sheet[i]["id"]][a] for i, a in real]
    acc, f1, lines = grade_sent(t_s, pred)
    out += ["", f"B. GOOD OR BAD? ({len(real)} real mentions) accuracy {acc:.0%}, average F1 {f1:.2f} "
            f"(Amazon exam: {amazon['B']['Fine-tuned DeBERTa (Step 10c, final)']['accuracy']:.0%}, "
            f"{amazon['B']['Fine-tuned DeBERTa (Step 10c, final)']['f1']:.2f})"] + lines[1:]
    errs = ["", "Examples the models got wrong (attribute):"]
    for k, r in enumerate(sheet):
        miss = [a for j, a in enumerate(ATTRS) if T[k, j] and not P[k, j]]
        extra = [a for j, a in enumerate(ATTRS) if P[k, j] and not T[k, j]]
        if miss or extra:
            errs.append(f"  {r['id']} missed {miss} extra {extra}: {r['sentence'][:110]}")
    report.write_text("\n".join(out + errs[:41]), encoding="utf-8")
    print("\n".join(out + errs[:41]))


if __name__ == "__main__":
    {"sample": sample, "sample2": sample2, "grade": grade}[sys.argv[1]]()
