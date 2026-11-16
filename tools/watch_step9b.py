"""Live tracker for the Step 9b training run. Only READS the log files - never touches the GPU.

  .venv\\Scripts\\python.exe tools\\watch_step9b.py          (refreshes every 10 s; Ctrl+C to quit)
  .venv\\Scripts\\python.exe tools\\watch_step9b.py --once   (print once and exit)
"""
import os
import re
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

LOGS = Path(r"C:\Users\ASUS\Desktop\Purdue\LaunchPad\results\step9b_logs")
DONE = Path(r"C:\Users\ASUS\Desktop\Purdue\LaunchPad\models\step9b_hybrid")
ORDER = ["traction", "cushioning", "support", "durability", "comfort", "fit", "looks"]
# Rough minutes per round, measured on the 763-review practice stack
ROUND_MIN = {"MPNet": 10, "BGE-large": 65}
FINAL_MIN = 45           # final model: ~12 min if MPNet wins, ~80 if BGE-large wins
ROUND_ORDER = ["MPNet"] * 5 + ["BGE-large"] * 5


def bar(frac, width=30):
    n = int(frac * width)
    return "#" * n + "-" * (width - n)


def status():
    runner = (LOGS / "runner.log").read_text(encoding="utf-8", errors="replace") if (LOGS / "runner.log").exists() else ""
    plan_line = [l for l in runner.splitlines() if "Plan:" in l]
    plan = re.findall(r"Plan: ([a-z, ]+?) \(", plan_line[-1])[0].split(", ") if plan_line else []
    starts = re.findall(r"START (\w+)", runner)
    current = starts[-1] if starts else None
    finished_runner = "Runner finished" in runner.splitlines()[-1] if runner.strip() else False

    out = [f"STEP 9b LIVE TRACKER   {datetime.now():%H:%M:%S}   (refreshes every 10 s, Ctrl+C to quit)", ""]
    remaining_min = 0
    for attr in plan:
        if (DONE / attr / "hybrid_config.json").exists():
            out.append(f"  {attr:11s} DONE")
            continue
        log = LOGS / f"{attr}.log"
        if attr != current or not log.exists():
            out.append(f"  {attr:11s} waiting")
            remaining_min += sum(ROUND_MIN[m] for m in ROUND_ORDER) + FINAL_MIN
            continue
        text = log.read_text(encoding="utf-8", errors="replace")
        session = text.split("===== start")[-1]                      # latest attempt only
        left = re.findall(r"Training runs left for \w+: (\d+) of 10", session)
        already = 10 - int(left[-1]) if left else 0
        done_now = len(re.findall(r"\[\d+/\d+\] .* done in", session))
        rounds_done = already + done_now
        bars = re.findall(r"(\d+)%\|[^|]*\|\s*(\d+)/(\d+) \[([\d:]+)<([\d:]+)", session)
        if "Final " in session and "specialist trained" in session:
            phase = "saving"
        elif rounds_done >= 10:
            phase = "training the FINAL model on all practice reviews"
        else:
            phase = f"round {rounds_done + 1}/10 ({ROUND_ORDER[rounds_done]})"
        pct = int(bars[-1][0]) / 100 if bars else 0
        eta_round = bars[-1][4] if bars else "?"
        out.append(f"  {attr:11s} NOW: {phase}")
        out.append(f"              rounds finished {rounds_done}/10  [{bar(rounds_done / 10)}]")
        out.append(f"              this round       {pct:4.0%}  [{bar(pct)}]  ~{eta_round} left")
        if rounds_done < 10:
            m = ROUND_ORDER[rounds_done]
            remaining_min += ROUND_MIN[m] * (1 - pct) + sum(ROUND_MIN[x] for x in ROUND_ORDER[rounds_done + 1:]) + FINAL_MIN
        else:
            remaining_min += FINAL_MIN * (1 - pct)
    out.append("")
    if finished_runner:
        out.append("Runner finished. See results/step9b_logs/runner.log and results/step9b_<attribute>.txt")
    elif plan:
        eta = datetime.now() + timedelta(minutes=remaining_min)
        out.append(f"Rough time left for this plan: {remaining_min / 60:.1f} h  ->  done around {eta:%a %H:%M}")
        out.append("(rough: assumes ~10 min per MPNet round, ~65 min per BGE-large round)")
    this_run = runner.split("Plan:")[-1]                  # ignore failures from earlier launches
    fails = [l for l in this_run.splitlines() if "FAILED" in l]
    if fails:
        out.append(f"\nFailures so far: {len(fails)}  (last: {fails[-1][-90:]})")
    return "\n".join(out)


if __name__ == "__main__":
    if "--once" in sys.argv:
        print(status())
        sys.exit()
    try:
        while True:
            os.system("cls" if os.name == "nt" else "clear")
            print(status(), flush=True)
            time.sleep(10)
    except KeyboardInterrupt:
        pass