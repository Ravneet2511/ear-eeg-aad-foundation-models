"""Unattended chain for gate G1 on the content-disjoint validation cell (system Python, has psutil).

Waits for the running g1b_dtu job, re-runs the DTU queue (finished runs are skipped, failed ones retried),
then the Ear-SAAD queue on the talker-disjoint split (D-015), then writes the report. Writes
reports/g1_valb/DONE at the end (watchdog done-file). Prints a heartbeat so the watchdog sees progress.
"""
import json
import subprocess
import sys
import time
from pathlib import Path

import psutil

ROOT = Path(__file__).resolve().parents[1]
ENV_PY = r"C:/Users/LENOVO/miniconda3/envs/eegaad/python.exe"


def wait_job(name):
    j = json.loads((ROOT / "logs" / "jobs.json").read_text()).get(name)
    while j and psutil.pid_exists(j["pid"]):
        try:
            if psutil.Process(j["pid"]).cmdline() != j["cmd"]:
                break
        except psutil.Error:
            break
        print(f"{time.strftime('%H:%M')} waiting for {name}", flush=True)
        time.sleep(300)


def step(*args):
    print(f"=== {time.strftime('%H:%M')} run_g1b {' '.join(args)}", flush=True)
    return subprocess.run([ENV_PY, "-X", "utf8", "-u", "scripts/run_g1b.py", *args], cwd=ROOT).returncode


if __name__ == "__main__":
    wait_job("g1b_dtu")
    step("--only", "dtu2020")
    step("--only", "earsaad")
    rc = step("--report-only")
    (ROOT / "reports" / "g1_valb" / "DONE").write_text(f"report rc={rc} {time.strftime('%Y-%m-%d %H:%M')}\n")
    print("chain done", flush=True)
