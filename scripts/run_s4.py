"""S4 shortcut inflation (PROTOCOL.md section 2, supplementary): how much each removed shortcut inflates accuracy.

(a) Competing negatives (D-016): B2 and M2-adapt trained on attended vs competing, as in the common
    match-mismatch setup, instead of shifted same-stream negatives. Registered split, test cells as MAIN.
(b) Superseded Ear-SAAD split (D-015): talker role leaks between halves. Main recipe (shifted negatives),
    split files from data/splits/_superseded_D015/ via EEG_SPLITS_DIR.
Every run has an envelope-only twin (EEG -> noise), so inflation without any brain signal is visible.
Seed 11, 5 folds. Settings as the main runs (configs/tuned). Resumable: train.py skips finished runs.
Output: reports/runs/S4_* and S4OLD_*; end marker reports/runs/S4_DONE (watchdog).

    python scripts/run_s4.py
"""
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "reports" / "runs"
PY = [sys.executable, "-X", "utf8", "-u", "src/train.py"]
OLD_SPLITS = ROOT / "data" / "splits" / "_superseded_D015"
MODELS = {
    "B2": (["--model", "b2"], "b2_for_{}"),
    "M2": (["--model", "m2adapt", "--recipe", "lpft"], "m2alpft_for_{}_p1"),
}


def cfg(name):
    c = json.loads((ROOT / "configs" / "tuned" / f"{name}.json").read_text())
    return ["--lr", str(c["lr"]), "--wd", str(c["wd"]), "--dropout", str(c["dropout"])]


def run(model, ds, setup, fold, neg, block, null, env=None):
    args, pat = MODELS[model]
    cmd = PY + args + ["--ds", ds, "--setup", setup, "--fold", str(fold), "--seed", "11",
                       "--block", block, "--neg", neg, *cfg(pat.format(ds))]
    if null:
        cmd.append("--eeg-null")
    print(f"=== {block} {model} {ds} {setup} fold {fold} neg {neg}{' envonly' if null else ''}", flush=True)
    if subprocess.run(cmd, cwd=ROOT, env={**os.environ, **(env or {})}).returncode:
        print("FAILED", flush=True)


P1 = [("dtu2020", "E-in"), ("earsaad", "E-around")]
SFULL = [("dtu2020", "S-full"), ("earsaad", "S-full")]
OLD = {"EEG_SPLITS_DIR": str(OLD_SPLITS)}

for fold in range(5):  # (a) on the P1 setups
    for ds, setup in P1:
        for m in MODELS:
            for null in (False, True):
                run(m, ds, setup, fold, "competing", "S4", null)
for fold in range(5):  # (b) superseded Ear-SAAD split
    for setup in ("E-around", "S-full"):
        for m in MODELS:
            for null in (False, True):
                run(m, "earsaad", setup, fold, "shifted", "S4OLD", null, OLD)
for fold in range(5):  # (a) on scalp
    for ds, setup in SFULL:
        for m in MODELS:
            for null in (False, True):
                run(m, ds, setup, fold, "competing", "S4", null)
(RUNS / "S4_DONE").write_text("S4 runs finished\n")
print("S4 runs finished", flush=True)
