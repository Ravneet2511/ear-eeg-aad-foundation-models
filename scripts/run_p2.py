"""P2 queue: calibration of B2 and M2-adapt on DTU 2020 E-in and S-full, 5 folds, budgets 0/1/2/5 min,
plus envelope-only twins at 5 min. Resumable (src/calibrate.py skips finished files). End marker reports/runs/P2_DONE.

    python scripts/run_p2.py
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for setup in ("E-in", "S-full"):
    for fold in range(5):
        for m in ("b2", "m2"):
            for null in (False, True):
                cmd = [sys.executable, "-X", "utf8", "-u", "-m", "src.calibrate", "--model", m, "--ds", "dtu2020",
                       "--setup", setup, "--fold", str(fold)] + (["--eeg-null"] if null else [])
                print(f"=== P2 {m} {setup} fold {fold}{' envonly' if null else ''}", flush=True)
                if subprocess.run(cmd, cwd=ROOT).returncode:
                    print("FAILED", flush=True)
(ROOT / "reports" / "runs" / "P2_DONE").write_text("P2 runs finished\n")
print("P2 runs finished", flush=True)
