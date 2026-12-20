"""Run a module after end markers exist (unattended chaining).   python scripts/run_after.py MARKER[,MARKER] -m module"""
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
markers = [ROOT / m for m in sys.argv[1].split(",")]
print("waiting for", ", ".join(m.name for m in markers), flush=True)
while not all(m.exists() for m in markers):
    time.sleep(60)
print("starting", " ".join(sys.argv[2:]), flush=True)
sys.exit(subprocess.run([sys.executable, "-X", "utf8", "-u", *sys.argv[2:]], cwd=ROOT).returncode)
