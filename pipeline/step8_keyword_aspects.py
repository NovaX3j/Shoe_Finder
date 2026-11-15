import json
import re
import sys
from collections import Counter
from pathlib import Path


# Step 8 = the BASELINE: find which attribute a sentence is about by simple
# word matching. Graded on the PRACTICE stack ("tune") only -- the exam stack
# ("test") is never touched here.

DATA = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(
    r"C:\Users\ASUS\Desktop\Purdue\LaunchPad")
LABELS = DATA / "scoring_reviews" / "labels.jsonl"
REPORT = DATA / "results" / "step8_keyword_baseline.txt"

MAX_EXAMPLES = 6     # how many misses / false alarms to print per attribute

# 25+ words per attribute, each checked against the real reviews (Step 8 prep).
# Risky words were removed at Vedant's request: court, spring, boost, stiff,
# flat, heel, rolled, ankle, ankles, solid, last, tear, big, looking, pretty,
# picture, pictures. Generic quality words (quality, well made) are left out
# because our labelling rules say they are NOT durability.
KEYWORDS = {
    "traction": [
        "traction", "grip", "grips", "gripping", "grippy", "slip", "slips", "slipped",
        "slipping", "slippery", "slide", "slides", "sliding", "slid", "squeak", "squeaks",
        "squeaky", "squeaking", "sticky", "dusty", "outsole", "hardwood", "stops", "cuts",
        "non slip", "stick to the floor", "bite",
    ],
    "cushioning": [
        "cushion", "cushioned", "cushioning", "cushy", "padding", "padded", "pad", "cloud",
        "bounce", "bouncy", "soft", "softer", "springy", "impact", "landing", "shock",
        "absorb", "absorption", "plush", "responsive", "insole", "foam", "zoom", "firm",
        "hard sole", "feel the ground",
    ],
    "support": [
        "support", "supports", "supported", "supportive", "stable", "stability", "unstable",
        "sturdy", "lockdown", "locked in", "secure", "roll my ankle", "rolled my ankle",
        "rolling my ankle", "twist", "sprain", "sprained", "high top", "ankle brace",
        "ankle support", "ankle protection", "arch", "arch support", "structure", "protect",
        "lateral",
    ],
    "durability": [
        "durable", "durability", "lasts", "lasted", "lasting", "long lasting", "wore out",
        "worn out", "wear out", "wears out", "wearing out", "fell apart", "falling apart",
        "fall apart", "came apart", "hole", "holes", "tore", "torn", "ripped", "rip",
        "unglued", "glue", "split", "crack", "cracked", "peel", "peeling", "held up",
        "holds up", "hold up", "broke", "broken", "sole came off", "separated",
    ],
    "comfort": [
        "comfortable", "comfortably", "comfort", "comfy", "uncomfortable", "hurt", "hurts",
        "hurting", "pain", "painful", "rub", "rubs", "rubbed", "rubbing", "blister",
        "blisters", "sore", "ache", "aches", "pinch", "pinches", "irritating", "dig into",
        "digs into", "break in", "broke in", "all day", "feel great", "feels great",
        "feel good", "feels good",
    ],
    "fit": [
        "fit", "fits", "fitting", "fitted", "size", "sizes", "sizing", "small", "smaller",
        "bigger", "large", "larger", "tight", "tighter", "loose", "narrow", "wide", "width",
        "snug", "roomy", "room", "true to size", "runs small", "run small", "runs big",
        "run large", "half size", "size up", "size down", "toe box", "length", "slips off",
    ],
    "looks": [
        "look", "looks", "looked", "color", "colors", "colour", "colorway", "style",
        "stylish", "design", "beautiful", "gorgeous", "cute", "attractive", "sharp", "sleek",
        "clean", "fresh", "classic", "retro", "bright", "flashy", "dope", "sick", "sexy",
        "ugly", "compliments", "compliment", "appearance", "nice looking", "good looking",
        "awesome looking",
    ],
}
ATTRS = list(KEYWORDS)


def make_pattern(word):
    # \b = word boundary, so "rip" does not match inside "grip";
    # a space in a phrase also matches a hyphen ("non-slip", "high-top")
    return re.compile(r"\b" + re.escape(word).replace(r"\ ", r"[\s-]+") + r"\b")


PATTERNS = {a: [(w, make_pattern(w)) for w in ws] for a, ws in KEYWORDS.items()}


def tag(sentence):
    """Return {attribute: first keyword that matched} for one sentence."""
    s = sentence.lower()
    found = {}
    for a, pats in PATTERNS.items():
        for w, p in pats:
            if p.search(s):
                found[a] = w
                break
    return found


def prf(tp, fp, fn):
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def main():
    print(">>> step8_keyword_aspects.py running <<<")
    # 1) The practice stack only
    rows = [json.loads(l) for l in open(LABELS, encoding="utf-8")]
    practice = [r for r in rows if r["split"] == "tune"]
    n_reviews = len({r["review_id"] for r in practice})
    n_random = len({r["review_id"] for r in practice if r["group"] == "random"})

    # 2) Tag every sentence and compare with our labels
    count = Counter()            # (attr, "tp"/"fp"/"fn", group)
    false_alarms = {a: [] for a in ATTRS}
    misses = {a: [] for a in ATTRS}
    for r in practice:
        found = tag(r["sentence"])
        truth = set(r["labels"])          # an attribute counts as mentioned if labelled +, - or 0
        for a in ATTRS:
            said, real = a in found, a in truth
            if said and real:
                kind = "tp"
            elif said:
                kind = "fp"
                false_alarms[a].append((r, found[a]))
            elif real:
                kind = "fn"
                misses[a].append(r)
            else:
                continue
            count[(a, kind, "all")] += 1
            count[(a, kind, r["group"])] += 1

    # 3) Report
    out = []
    out.append(f"STEP 8 - KEYWORD BASELINE on the practice stack: {n_reviews} reviews "
               f"({n_random} picked at random)\n")
    out.append("Precision = of the sentences it tagged, % that were right")
    out.append("Recall    = of the real mentions, % it found")
    out.append("F1        = both combined (high only if both are high)")
    out.append("Recall (random) = recall on the randomly picked reviews only (the fair version)\n")
    out.append(f"{'attribute':11s} {'precision':>9s} {'recall':>7s} {'F1':>6s} {'recall (random)':>16s} "
               f"{'real mentions':>14s}")
    f1s = []
    tot = Counter()
    for a in ATTRS:
        tp, fp, fn = (count[(a, k, "all")] for k in ("tp", "fp", "fn"))
        p, rc, f1 = prf(tp, fp, fn)
        _, rr, _ = prf(count[(a, "tp", "random")], count[(a, "fp", "random")], count[(a, "fn", "random")])
        f1s.append(f1)
        tot["tp"] += tp; tot["fp"] += fp; tot["fn"] += fn
        out.append(f"{a:11s} {p:9.0%} {rc:7.0%} {f1:6.2f} {rr:16.0%} {tp + fn:14d}")
    p, rc, f1 = prf(tot["tp"], tot["fp"], tot["fn"])
    out.append(f"{'ALL':11s} {p:9.0%} {rc:7.0%} {f1:6.2f}")
    out.append(f"Average F1 across the 7 attributes: {sum(f1s) / len(f1s):.2f}")
    out.append("(real mentions = labelled sentences that mention the attribute)")

    for a in ATTRS:
        out.append(f"\n=== {a.upper()} ===")
        out.append(f"  FALSE ALARMS ({len(false_alarms[a])}) - tagged {a}, but our label says otherwise:")
        for r, w in false_alarms[a][:MAX_EXAMPLES]:
            really = ", ".join(r["labels"]) or "no attribute"
            out.append(f"    {r['id']}  [matched '{w}'] really: {really}  | {r['sentence'][:95]}")
        out.append(f"  MISSES ({len(misses[a])}) - really {a}, but no keyword matched:")
        for r in misses[a][:MAX_EXAMPLES]:
            out.append(f"    {r['id']}  | {r['sentence'][:110]}")

    text = "\n".join(out)
    print(text)
    REPORT.parent.mkdir(exist_ok=True)
    REPORT.write_text(text, encoding="utf-8")
    print(f"\nSaved to: {REPORT}")


# Only run the report when this file is run directly; step 9 imports tag() from here.
if __name__ == "__main__":
    main()
