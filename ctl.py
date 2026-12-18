"""Job controller: start, pause, resume, stop, restart and inspect every long-running job.

    python ctl.py status
    python ctl.py pause  all | <job>      # freeze instantly (process suspended in place)
    python ctl.py resume all | <job>      # continue from the exact point it was frozen
    python ctl.py stop   all | <job>      # terminate; work done so far stays on disk
    python ctl.py restart all | <job>     # re-run the same command; finished work is skipped
                                          # ("all" = every job that "stop all" killed)
    python ctl.py start <job> -- <command ...>
    python ctl.py adopt <job> <pid>       # register a process started elsewhere

Double-click helpers: PAUSE_ALL.bat, RESUME_ALL.bat, STOP_ALL.bat, RESTART_ALL.bat, STATUS.bat.

Every job in this project is written to be idempotent: downloads resume from partial files or
skip verified files, preprocessing skips existing outputs, training resumes from the last
epoch checkpoint. So "stop" followed by "restart" loses at most the unit in progress, and
"pause"/"resume" loses nothing. Long pauses can drop network connections; the downloaders
retry the current byte range automatically.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import psutil

ROOT = Path(__file__).resolve().parent
REG = ROOT / "logs" / "jobs.json"
LOGS = ROOT / "logs"


def load() -> dict:
    return json.loads(REG.read_text()) if REG.exists() else {}


def save(reg: dict) -> None:
    REG.parent.mkdir(parents=True, exist_ok=True)
    tmp = REG.with_suffix(".tmp")
    tmp.write_text(json.dumps(reg, indent=2))
    tmp.replace(REG)


def procs(pid: int) -> list[psutil.Process]:
    try:
        p = psutil.Process(pid)
        return [p] + p.children(recursive=True)
    except psutil.NoSuchProcess:
        return []


def state(job: dict) -> str:
    ps = procs(job["pid"])
    if not ps:
        return "finished/stopped"
    try:
        return "PAUSED" if ps[0].status() == psutil.STATUS_STOPPED or job.get("paused") else "running"
    except psutil.NoSuchProcess:
        return "finished/stopped"


def targets(reg: dict, name: str) -> list[str]:
    if name == "all":
        return [n for n, j in reg.items() if procs(j["pid"])]
    if name not in reg:
        sys.exit(f"unknown job {name}; known: {', '.join(reg)}")
    return [name]


def start(reg: dict, name: str, cmd: list[str]) -> None:
    if name in reg and procs(reg[name]["pid"]):
        sys.exit(f"{name} is already running (pid {reg[name]['pid']})")
    LOGS.mkdir(exist_ok=True)
    old = reg.get(name, {}).get("log")  # keep an adopted job's log: other jobs watch it
    logp = Path(old) if old else LOGS / f"{name}.log"
    log = open(logp, "a", buffering=1)
    log.write(f"\n=== start {time.strftime('%Y-%m-%d %H:%M:%S')}: {' '.join(cmd)}\n")
    flags = 0
    if os.name == "nt":
        flags = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW  # hidden console, inherited by children (no pop-ups)
    env = dict(os.environ, PYTHONUNBUFFERED="1")
    p = subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                         creationflags=flags, env=env)
    reg[name] = {"pid": p.pid, "cmd": cmd, "log": str(logp),
                 "started": time.strftime("%Y-%m-%d %H:%M:%S"), "paused": False}
    save(reg)
    print(f"started {name} pid {p.pid}")


def main(argv: list[str]) -> None:
    reg = load()
    if not argv or argv[0] == "status":
        for n, j in reg.items():
            tail = ""
            lp = Path(j.get("log", ""))
            if j.get("log") and lp.is_file():
                lines = lp.read_text(errors="replace").strip().splitlines()
                tail = lines[-1][:90] if lines else ""
            print(f"{n:22s} pid {j['pid']:>6}  {state(j):16s}  {tail}")
        return
    cmd, name = argv[0], (argv[1] if len(argv) > 1 else "all")
    if cmd == "start":
        sep = argv.index("--")
        start(reg, name, argv[sep + 1:])
    elif cmd == "adopt":
        pid = int(argv[2])
        p = psutil.Process(pid)
        reg[name] = {"pid": pid, "cmd": p.cmdline(), "log": argv[3] if len(argv) > 3 else "",
                     "started": time.strftime("%Y-%m-%d %H:%M:%S"), "paused": False,
                     "cwd": p.cwd()}
        save(reg)
        print(f"adopted {name} pid {pid}")
    elif cmd in ("pause", "resume", "stop"):
        for n in targets(reg, name):
            if cmd == "stop" and procs(reg[n]["pid"]):
                reg[n]["stopped"] = True  # was alive: "restart all" brings it back
            for p in procs(reg[n]["pid"]):
                try:
                    {"pause": p.suspend, "resume": p.resume,
                     "stop": lambda q=p: (q.resume(), q.terminate())}[cmd]()
                except psutil.NoSuchProcess:
                    pass
            reg[n]["paused"] = cmd == "pause"
            print(f"{cmd}d {n}" if cmd != "stop" else f"stopped {n}")
        save(reg)
    elif cmd == "restart" and name == "all":
        for n in [n for n, j in reg.items() if j.get("stopped")]:
            start(reg, n, reg[n]["cmd"])
            print(f"restarted {n}")
    elif cmd == "restart":
        j = reg[name]
        for p in procs(j["pid"]):
            p.resume()
            p.terminate()
        psutil.wait_procs(procs(j["pid"]), timeout=10)
        start(reg, name, j["cmd"])
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
