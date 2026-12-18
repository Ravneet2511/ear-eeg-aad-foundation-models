"""Gate G2 pre-check on validation only: B2 capacity and epoch sweep on DTU 2020 S-full.

Shifted same-stream negatives (D-016); every run is scored on the content-disjoint validation cell
(validation listeners x half B). No test data is read. Stage 1 runs each config on folds 0-1; stage 2
runs the best config (mean val_b accuracy at 5 s) on all 5 folds and adds one envelope-only twin.
G2 target: within 5 pp of CoupleFlow's 79.6 % at 5 s, i.e. >= 0.746.
Output: reports/B2_G2_check.md. Resumable (train.py skips finished runs).
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
VALB = ROOT / "reports" / "g1_valb"
C = json.loads((ROOT / "configs" / "tuned" / "b2_for_dtu2020.json").read_text())
# (layers, filters, spatial, epochs); reference model is 3/16/8 with 10 epochs
CONFIGS = [(3, 16, 8, 30), (4, 16, 8, 30), (5, 16, 8, 30), (3, 32, 16, 30),
           (4, 32, 16, 30), (5, 32, 16, 30), (4, 32, 8, 30)]


def block(cfg):
    return "B2T_L{}F{}S{}E{}".format(*cfg)


def run(cfg, fold, null=False):
    L, F, S, E = cfg
    cmd = [sys.executable, "-X", "utf8", "-u", "src/train.py", "--model", "b2", "--ds", "dtu2020",
           "--setup", "S-full", "--fold", str(fold), "--block", block(cfg), "--score-val-b", "--no-save",
           "--neg", "shifted", "--lr", str(C["lr"]), "--wd", str(C["wd"]), "--dropout", str(C["dropout"]),
           "--layers", str(L), "--filters", str(F), "--spatial", str(S), "--epochs", str(E)]
    if null:
        cmd.append("--eeg-null")
    print(f"=== {block(cfg)} fold {fold}{' envonly' if null else ''}", flush=True)
    if subprocess.run(cmd, cwd=ROOT).returncode:
        print("FAILED", flush=True)


def acc(cfg, fold, null=False):
    tag = "b2mm" + ("envonly" if null else "")
    f = VALB / f"{block(cfg)}_{tag}_dtu20_sfull_f{fold}_s11.json"
    if not f.exists():
        return None
    d = json.loads(f.read_text())
    return d["mean_acc"]["5"], d["epochs_run"]


def ref(fold):
    f = VALB / f"G1B_b2mm_dtu20_sfull_f{fold}_s11.json"
    return json.loads(f.read_text())["mean_acc"]["5"] if f.exists() else None


for cfg in CONFIGS:
    for fold in (0, 1):
        run(cfg, fold)
score = {cfg: np.mean([acc(cfg, f)[0] for f in (0, 1) if acc(cfg, f)]) for cfg in CONFIGS}
best = max(score, key=score.get)
for fold in (2, 3, 4):
    run(best, fold)
run(best, 0, null=True)

lines = ["# Gate G2 pre-check: B2 on DTU 2020 S-full (validation only)", "",
         "Shifted same-stream negatives (D-016); accuracy at 5 s on the content-disjoint validation cell",
         "(validation listeners x half B). No test data read. G2 target: >= 0.746 (CoupleFlow 79.6 % - 5 pp).", "",
         "| Config (layers/filters/spatial/max epochs) | fold 0 | fold 1 | mean f0-1 | epochs run |", "|---|---|---|---|---|",
         f"| reference 3/16/8/10 | {ref(0):.3f} | {ref(1):.3f} | {np.mean([ref(0), ref(1)]):.3f} | - |"]
for cfg in CONFIGS:
    a = [acc(cfg, f) for f in (0, 1)]
    lines.append(f"| {'/'.join(map(str, cfg))} | " + " | ".join(f"{x[0]:.3f}" if x else "-" for x in a)
                 + f" | {score[cfg]:.3f} | {', '.join(str(x[1]) for x in a if x)} |")
full = [acc(best, f) for f in range(5)]
refs = [ref(f) for f in range(5)]
m = np.mean([x[0] for x in full if x])
lines += ["", f"Best config {'/'.join(map(str, best))}, 5 folds: " + ", ".join(f"{x[0]:.3f}" for x in full if x)
          + f"; mean **{m:.3f}** (reference 3/16/8/10: {np.mean([r for r in refs if r]):.3f}).",
          f"Envelope-only twin (fold 0): {acc(best, 0, True)[0]:.3f} (must be near 0.5)." if acc(best, 0, True) else "",
          f"G2 pre-check: **{'PASS' if m >= 0.746 else 'FAIL'}** (target 0.746).",
          "Caveat: CoupleFlow's 79.6 % is not on a listener- and content-disjoint split; the comparison is indicative."]
(ROOT / "reports" / "B2_G2_check.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines), flush=True)
