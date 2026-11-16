"""Run Step 9b for all 7 attributes, one after another, then the summary.

  .venv\\Scripts\\python.exe -u pipeline\\step9b_run_all.py            (run everything)
  .venv\\Scripts\\python.exe -u pipeline\\step9b_run_all.py --dry-run  (only show the plan)
  .venv\\Scripts\\python.exe -u pipeline\\step9b_run_all.py traction cushioning   (only these, in this order)

- Each attribute runs in a FRESH Python process, so GPU memory is fully cleared between them.
- 1-minute break between attributes (Vedant's choice, option A).
- If an attribute fails it is retried once (its checkpoint means finished rounds are not
  redone); if it fails again the runner moves on to the next attribute.
- Attributes that are already finished are skipped, so re-running this resumes the plan.
- Runs offline: both embedding models are already downloaded, so no internet is needed.
- Keeps Windows awake (system + screen) for the whole run, so the laptop can't drop into
  Modern Standby and throttle the training; released when the runner ends.
- Every attribute's full output goes to results/step9b_logs/<attribute>.log;
  this runner's own summary goes to results/step9b_logs/runner.log.
"""
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from keep_awake import allow_sleep, keep_awake

DATA = Path(r"C:\Users\ASUS\Desktop\Purdue\LaunchPad")
PYTHON = DATA / ".venv" / "Scripts" / "python.exe"
SCRIPT = DATA / "pipeline" / "step9b_hybrid_aspects.py"
LOG_DIR = DATA / "results" / "step9b_logs"
DONE_MARK = DATA / "models" / "step9b_hybrid"           # <attr>/hybrid_config.json = finished
ORDER = ["traction", "cushioning", "support", "durability", "comfort", "fit", "looks"]
BREAK_SECONDS = 60
TRIES = 2

ENV = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONUNBUFFERED="1")


def say(msg):
    line = f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {msg}"
    print(line, flush=True)
    with open(LOG_DIR / "runner.log", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def run(arg, log_name):
    """Run step9b with one argument, streaming its output to the screen and a log file."""
    with open(LOG_DIR / f"{log_name}.log", "a", encoding="utf-8") as log:
        log.write(f"\n===== start {datetime.now():%Y-%m-%d %H:%M:%S} =====\n")
        p = subprocess.Popen([str(PYTHON), "-u", str(SCRIPT), arg], cwd=DATA, env=ENV,
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             text=True, encoding="utf-8", errors="replace")
        for line in p.stdout:
            # hide the noisy progress bars / library warnings on screen, keep everything in the log
            log.write(line)
            log.flush()
            if not any(k in line for k in ("it/s]", "Warning", "warn(", "embedding_loss")):
                print(f"  {line}", end="", flush=True)
        return p.wait()


def main():
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    chosen = [a for a in sys.argv[1:] if not a.startswith("--")]
    bad = [a for a in chosen if a not in ORDER]
    if bad:
        sys.exit(f"Unknown attribute(s): {', '.join(bad)}. Choose from: {', '.join(ORDER)}")
    plan = chosen or ORDER
    todo = [a for a in plan if not (DONE_MARK / a / "hybrid_config.json").exists()]
    finished = [a for a in ORDER if (DONE_MARK / a / "hybrid_config.json").exists()]
    say(f"Plan: {', '.join(todo) or 'nothing left'} "
        f"(already finished: {', '.join(finished) or 'none'}; "
        f"the summary runs only once all 7 are finished)")
    if "--dry-run" in sys.argv:
        return

    # Stop the screen turning off -> Modern Standby -> throttled training (seen 2026-11-15)
    if keep_awake():
        say("Keeping Windows awake for this run (screen stays on - dim it if you like)")
    else:
        say("WARNING: could not ask Windows to stay awake - set 'turn off screen' to Never")
    try:
        run_plan(todo)
    finally:
        allow_sleep()


def run_plan(todo):
    results = {}
    for i, attr in enumerate(todo):
        if i > 0:
            say(f"1-minute break before {attr} (GPU cool-down)")
            time.sleep(BREAK_SECONDS)
        for attempt in range(1, TRIES + 1):
            say(f"START {attr} (attempt {attempt}/{TRIES})")
            t0 = time.time()
            code = run(attr, attr)
            mins = (time.time() - t0) / 60
            if code == 0:
                say(f"DONE  {attr} in {mins:.0f} min")
                results[attr] = "done"
                break
            say(f"FAILED {attr} (exit code {code}) after {mins:.0f} min - see results/step9b_logs/{attr}.log")
            results[attr] = f"failed (exit {code})"
            if attempt < TRIES:
                time.sleep(BREAK_SECONDS)

    say("Results: " + ", ".join(f"{a} {s}" for a, s in results.items()))
    if all((DONE_MARK / a / "hybrid_config.json").exists() for a in ORDER):
        say("All 7 attributes finished - running the summary")
        run("summary", "summary")
        say("Summary saved to results/step9b_summary.txt")
    else:
        missing = [a for a in ORDER if not (DONE_MARK / a / "hybrid_config.json").exists()]
        say(f"Not all finished ({', '.join(missing)} missing) - summary skipped. "
            f"Re-run this script to retry just those.")
    say("Runner finished.")


if __name__ == "__main__":
    main()
