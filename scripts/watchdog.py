"""Unattended-run watchdog for one ctl job (default: g1). Checks every 2 min and logs every action to
logs/watchdog.log. It never touches other jobs.

  - Job died before its result file exists (crash, CUDA error, killed): restart it (ctl restart).
  - Job alive but its log has not changed for STALL_MIN minutes: stop and restart it.
  - On battery below LOW_PCT: stop the job cleanly (finished trials are kept; only the trial in
    progress is lost) so a battery shutdown cannot interrupt a write. Restart when the charger is back
    or the battery is above RESUME_PCT.
  - At most MAX_RESTARTS restarts per job; after that it only logs.
  - Exits when the job's result file exists and the job has finished.

    python scripts/watchdog.py g1 reports/G1_results.md
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import psutil

ROOT = Path(__file__).resolve().parents[1]
JOB = sys.argv[1] if len(sys.argv) > 1 else "g1"
DONE = ROOT / (sys.argv[2] if len(sys.argv) > 2 else "reports/G1_results.md")
LOG = ROOT / "logs" / f"{JOB}.log"
WLOG = ROOT / "logs" / "watchdog.log"
CHECK_S, STALL_MIN, LOW_PCT, RESUME_PCT, MAX_RESTARTS = 120, 25, 15, 30, 6


def say(msg: str) -> None:
    with open(WLOG, "a", encoding="utf-8") as f:
        f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}\n")


def ctl(*args: str) -> None:
    subprocess.run([sys.executable, "-I", str(ROOT / "ctl.py"), *args], cwd=ROOT,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def alive() -> bool:
    r = json.loads((ROOT / "logs" / "jobs.json").read_text()).get(JOB, {})
    pid = r.get("pid")
    if not pid or not psutil.pid_exists(pid):
        return False
    try:
        return psutil.Process(pid).cmdline() == r.get("cmd")
    except psutil.Error:
        return False


def main() -> None:
    restarts, battery_stop = 0, False
    say(f"watchdog started for {JOB}; done when {DONE.relative_to(ROOT)} exists")
    while True:
        bat = psutil.sensors_battery()
        on_ac = bat is None or bat.power_plugged
        pct = 100 if bat is None else bat.percent
        if DONE.exists() and not alive():
            say(f"{JOB} finished; result file present. Watchdog exits.")
            return
        if not on_ac and pct < LOW_PCT and alive():
            ctl("stop", JOB)
            battery_stop = True
            say(f"battery {pct}% on battery power: stopped {JOB} cleanly; will restart on charger or > {RESUME_PCT}%")
        elif battery_stop and (on_ac or pct > RESUME_PCT):
            ctl("restart", JOB)
            battery_stop = False
            say(f"power back (charger={on_ac}, {pct}%): restarted {JOB}")
        elif not battery_stop and not alive() and not DONE.exists():
            if restarts < MAX_RESTARTS:
                tail = LOG.read_text(encoding="utf-8", errors="replace").splitlines()[-3:] if LOG.exists() else []
                ctl("restart", JOB)
                restarts += 1
                say(f"{JOB} not running and not done: restart {restarts}/{MAX_RESTARTS}. Last log lines: {tail}")
            else:
                say(f"{JOB} down; restart limit reached, waiting for the owner")
        elif alive() and LOG.exists() and time.time() - LOG.stat().st_mtime > STALL_MIN * 60:
            if restarts < MAX_RESTARTS:
                ctl("stop", JOB)
                time.sleep(10)
                ctl("restart", JOB)
                restarts += 1
                say(f"{JOB} log silent for > {STALL_MIN} min: stopped and restarted ({restarts}/{MAX_RESTARTS})")
        time.sleep(CHECK_S)


if __name__ == "__main__":
    main()
