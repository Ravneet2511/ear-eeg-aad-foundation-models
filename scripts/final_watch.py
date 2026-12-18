"""One alarm when the DTU 2018 EEG.zip download and the AV-GC-AAD conversion have both finished.
An ERROR alarm instead if either one ends without its success line in the log."""
import json
import subprocess
import sys
import time
from pathlib import Path

import psutil

ROOT = Path(__file__).resolve().parents[1]
JOBS = {"dl_dtu2018_raw": "ok EEG.zip", "canon_avgc": "sub16_preprocessed.mat"}


def alarm(title: str, msg: str, style: str = "") -> None:
    subprocess.Popen([sys.executable, str(ROOT / "scripts" / "alert.py"), title, msg] + ([style] if style else []))


def alive(j: dict) -> bool:
    """pid alive and created when the job started (guards against Windows pid reuse)."""
    try:
        p = psutil.Process(j["pid"])
        t0 = time.mktime(time.strptime(j["started"], "%Y-%m-%d %H:%M:%S"))
        return abs(p.create_time() - t0) < 120
    except (psutil.NoSuchProcess, KeyError):
        return False


while True:
    reg = json.load(open(ROOT / "logs" / "jobs.json"))  # re-read: a restarted job gets a new pid
    if not any(alive(reg[n]) for n in JOBS):
        break
    time.sleep(30)
bad = [n for n, ok in JOBS.items()
       if not any(ok in line for line in Path(reg[n]["log"]).read_text(errors="ignore").splitlines()[-3:])]
if bad:
    print("ERROR in", bad, flush=True)
    alarm("EEG AAD: ERROR", f"Finished with errors: {', '.join(bad)}. Check logs.")
else:
    print("all work finished", flush=True)
    alarm("EEG AAD: ALL DONE", "All downloads and the AV-GC-AAD conversion are finished.", "rising")
