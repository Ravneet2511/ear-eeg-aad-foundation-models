"""Run the exploratory fusion analysis over setups (python scripts/run_fusion.py [--val-only --folds 0])."""
import subprocess
import sys

PY = r"C:\Users\LENOVO\miniconda3\envs\eegaad\python.exe"
SETUPS = [("dtu2020", "E-in"), ("earsaad", "E-around"), ("earsaad", "E-in"), ("dtu2020", "S-full")]
extra = sys.argv[1:]
if "--val-only" in extra:
    SETUPS = SETUPS[:2]
for ds, s in SETUPS:
    subprocess.run([PY, "-X", "utf8", "-m", "src.fusion", ds, s, *extra], check=True)
