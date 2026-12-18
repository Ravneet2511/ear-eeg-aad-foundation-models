"""Beep when each registered job finishes; a longer melody when all watched jobs are done.

    python scripts/beep_watch.py [prefix ...]     # default prefixes: dl_ env_
Silent per job unless it fails (error alarm); one alarm popup when every watched job is finished.
"""
import json
import subprocess
import sys
import time
from pathlib import Path

import psutil

REG = Path(__file__).resolve().parents[1] / "logs" / "jobs.json"
ALERT = Path(__file__).resolve().parent / "alert.py"
prefixes = tuple(sys.argv[1:]) or ("dl_", "env_")


def alive(pid: int) -> bool:
    try:
        return psutil.Process(pid).status() != psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return False


def failed(job: dict) -> str:
    """Return the last error line if the job's log ends in a traceback or error, else ''."""
    log = Path(job.get("log") or "")
    if not log.is_file():
        return ""
    tail = log.read_text(errors="replace").strip().splitlines()[-15:]
    bad = [l for l in tail if "Traceback" in l or "Error" in l or "MISMATCH" in l]
    return bad[-1][:200] if bad else ""


done: set[str] = set(n for n, j in json.loads(REG.read_text()).items() if n.startswith(prefixes) and not alive(j["pid"]))
while True:
    reg = json.loads(REG.read_text())
    watched = {n: j for n, j in reg.items() if n.startswith(prefixes)}
    for n, j in watched.items():
        if n not in done and not alive(j["pid"]):
            done.add(n)
            print(time.strftime("%H:%M:%S"), "finished:", n, flush=True)
            err = failed(j)
            if err:
                subprocess.Popen([sys.executable, str(ALERT), "ERROR - needs your attention",
                                  f"{n} stopped with an error at {time.strftime('%H:%M')}: {err}", "rising"])
            # successful single completions are silent (user preference): only the final all-done alarm
    if watched and set(watched) <= done:
        print(time.strftime("%H:%M:%S"), "ALL DOWNLOADS FINISHED", flush=True)
        subprocess.Popen([sys.executable, str(ALERT), "ALL DOWNLOADS FINISHED", f"Every download finished at {time.strftime('%H:%M')}", "rising"])
        break
    time.sleep(15)
