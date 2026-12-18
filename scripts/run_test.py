"""Main test runs (PROTOCOL.md sections 5, 6, 8), after registration (G3).

Order: (1) G2 block: B2 on DTU 2020 S-full test, seeds 11 and 22, plus its envelope-only twin.
G2 is evaluated (above chance at 5 s, one-sided Wilcoxon over listeners; within 5 pp of the validation
accuracy 0.72); the main block starts only if G2 passes. (2) P1 setups (DTU 2020 E-in, Ear-SAAD
E-around): B2, M2-adapt (LP-FT) and A1 (LP-FT, random init, 20 epochs), seeds 11, 22, 33, plus an
envelope-only twin per model (seed 11). (3) Remaining setups: B2 everywhere, M2-adapt on its 7 setups,
A1 on DTU 2020 S-full, seeds 11 and 22. All deep models use shifted same-stream negatives (D-016).
Settings: configs/tuned (AV-GC-AAD uses the DTU 2020 settings). Resumable: train.py skips runs whose
summary JSON exists. Output: reports/runs/MAIN_*.json|parquet, reports/G2_result.md.
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "reports" / "runs"
PY = [sys.executable, "-X", "utf8", "-u", "src/train.py"]
VAL_B2_SFULL = 0.72  # B2 DTU 2020 S-full, content-disjoint validation cell (reports/B2_G2_check.md)


def cfg(name):
    c = json.loads((ROOT / "configs" / "tuned" / f"{name}.json").read_text())
    return ["--lr", str(c["lr"]), "--wd", str(c["wd"]), "--dropout", str(c["dropout"])]


def tuned_ds(ds):
    return "dtu2020" if ds == "avgc" else ds


MODELS = {  # model code -> (train.py args, tuned-config name pattern)
    "B2": (["--model", "b2"], "b2_for_{}"),
    "M2": (["--model", "m2adapt", "--recipe", "lpft"], "m2alpft_for_{}_p1"),
    "A1": (["--model", "m2adapt", "--recipe", "lpft", "--init", "random", "--epochs", "20"], "m2alpft_for_{}_p1"),
}


def run(model, ds, setup, fold, seed, null=False):
    args, pat = MODELS[model]
    cmd = PY + args + ["--ds", ds, "--setup", setup, "--fold", str(fold), "--seed", str(seed),
                       "--block", "MAIN", "--neg", "shifted", *cfg(pat.format(tuned_ds(ds)))]
    if null:
        cmd.append("--eeg-null")
    print(f"=== {model} {ds} {setup} fold {fold} seed {seed}{' envonly' if null else ''}", flush=True)
    if subprocess.run(cmd, cwd=ROOT).returncode:
        print("FAILED", flush=True)


def per_listener(pattern, w=5):
    fs = sorted(RUNS.glob(pattern))
    if not fs:
        return pd.Series(dtype=float)
    df = pd.concat([pd.read_parquet(f) for f in fs])
    df = df[df.win_s == w]
    return df.groupby("listener").correct.mean()


# (1) G2
for seed in (11, 22):
    for fold in range(5):
        run("B2", "dtu2020", "S-full", fold, seed)
for fold in range(5):
    run("B2", "dtu2020", "S-full", fold, 11, null=True)
acc = per_listener("MAIN_b2mm_dtu20_sfull_f*_s*.parquet")
twin = per_listener("MAIN_b2mmenvonly_dtu20_sfull_f*_s11.parquet")
p = wilcoxon(acc - 0.5, alternative="greater").pvalue
ok = bool(p < 0.05 and abs(acc.mean() - VAL_B2_SFULL) <= 0.05)
(ROOT / "reports" / "G2_result.md").write_text(
    "# Gate G2: B2 on DTU 2020 S-full test (5 s)\n\n"
    f"Mean per-listener accuracy {acc.mean():.3f} (n = {len(acc)}, seeds 11 and 22 averaged per window set); "
    f"one-sided Wilcoxon vs 0.5: p = {p:.2g}. Validation level {VAL_B2_SFULL}; difference "
    f"{acc.mean() - VAL_B2_SFULL:+.3f}. Envelope-only twin: {twin.mean():.3f}.\n"
    f"CoupleFlow (different split and negatives, context only): 0.796.\n\n**G2: {'PASS' if ok else 'FAIL'}**\n",
    encoding="utf-8")
print(f"G2 {'PASS' if ok else 'FAIL'}: acc {acc.mean():.3f}, p {p:.2g}, twin {twin.mean():.3f}", flush=True)
DONE = RUNS / "MAIN_DONE"  # watchdog end marker
if not ok:
    DONE.write_text("stopped at G2 (FAIL)\n")
    sys.exit("G2 failed: fix the B2 pipeline before any further test scoring (PROTOCOL.md 6).")

# (2) P1 setups
P1 = [("dtu2020", "E-in"), ("earsaad", "E-around")]
for fold in range(5):
    for ds, setup in P1:
        for model in ("B2", "M2", "A1"):
            for seed in (11, 22, 33):
                run(model, ds, setup, fold, seed)
            run(model, ds, setup, fold, 11, null=True)

# (3) remaining setups, seeds 11 and 22
B2_ONLY = [("dtu2020", "S-ear"), ("earsaad", "S-ear"), ("avgc", "S-ear")]
M2_SETUPS = [("dtu2020", "S-full"), ("dtu2020", "S-ear"), ("earsaad", "S-full"), ("earsaad", "E-in"),
             ("avgc", "S-full")]
for fold in range(5):
    for ds, setup in B2_ONLY + [("earsaad", "S-full"), ("earsaad", "E-in"), ("avgc", "S-full")]:
        for seed in (11, 22):
            run("B2", ds, setup, fold, seed)
    for ds, setup in M2_SETUPS:
        for seed in (11, 22):
            run("M2", ds, setup, fold, seed)
        run("M2", ds, setup, fold, 11, null=True)
    for seed in (11, 22):
        run("A1", "dtu2020", "S-full", fold, seed)
DONE.write_text("main test runs finished\n")
print("main test runs finished", flush=True)
