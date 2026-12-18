"""D-016 queue: G1 with shifted same-stream negatives (both P1 setups, 5 models, 5 folds), envelope-only
checks for B2 and M2-adapt ft, and a scalp positive control (B2, DTU 2020 S-full). Resumable."""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = [sys.executable, "-X", "utf8", "-u"]


def train(args, ds, setup, fold, cfg, extra=()):
    c = json.loads((ROOT / "configs" / "tuned" / f"{cfg}.json").read_text())
    cmd = PY + ["src/train.py", *args, "--ds", ds, "--setup", setup, "--fold", str(fold), "--block", "G1B",
                "--score-val-b", "--no-save", "--neg", "shifted", *extra,
                "--lr", str(c["lr"]), "--wd", str(c["wd"]), "--dropout", str(c["dropout"])]
    print(f"=== {' '.join(args)} {ds} {setup} f{fold} {' '.join(extra)}", flush=True)
    if subprocess.run(cmd, cwd=ROOT).returncode:
        print("FAILED", flush=True)


for fold in range(5):  # cheap controls first: they decide whether the rest means anything
    train(["--model", "b2"], "dtu2020", "S-full", fold, "b2_for_dtu2020")
    train(["--model", "b2"], "dtu2020", "E-in", fold, "b2_for_dtu2020", ["--eeg-null"])
    train(["--model", "m2adapt", "--recipe", "ft"], "dtu2020", "E-in", fold, "m2aft_for_dtu2020_p1", ["--eeg-null"])
subprocess.run(PY + ["scripts/run_g1b.py", "--neg", "shifted"], cwd=ROOT)
