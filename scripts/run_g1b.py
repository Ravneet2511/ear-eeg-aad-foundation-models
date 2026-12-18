"""Gate G1 on the content-disjoint validation cell (validation listeners x half B), all 5 folds.

The half-A validation cell shares stories with training, so every deep model sat at 0.95-0.98 on
Ear-SAAD E-around and the 2 pp rule could not be resolved (DECISIONS.md D-015). This queue retrains
the tuned settings of each candidate per fold (epoch chosen on the half-A cell, as before) and scores
the half-B cell once. No test listener and no test partition is read.

Resumable: each finished run writes reports/g1_valb/<run_id>.json and is skipped on restart.
Run with the env Python (deep models and B1).
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
VALB = ROOT / "reports" / "g1_valb"
SYS_PY = r"C:\Users\LENOVO\AppData\Local\Programs\Python\Python312\python.exe"
SETUPS = [("earsaad", "E-around"), ("dtu2020", "E-in")]
FOLDS = range(5)
WIN = 5
NEG = sys.argv[sys.argv.index("--neg") + 1] if "--neg" in sys.argv else "competing"  # D-016
SUF = "mm" if NEG == "shifted" else ""
# (label, train.py args, tuned config)
MODELS = [
    ("M2-adapt lora", ["--model", "m2adapt", "--recipe", "lora"], "m2alora_for_{ds}_p1"),
    ("M2-adapt lpft", ["--model", "m2adapt", "--recipe", "lpft"], "m2alpft_for_{ds}_p1"),
    ("M2-adapt ft", ["--model", "m2adapt", "--recipe", "ft"], "m2aft_for_{ds}_p1"),
    ("A1 (lora, random init)", ["--model", "m2adapt", "--recipe", "lora", "--init", "random"],
     "a1alora_for_{ds}_p1"),
    ("B2", ["--model", "b2"], "b2_for_{ds}"),
]
M2 = [m[0] for m in MODELS[:3]]


def run_deep() -> None:
    for fold in FOLDS:
        for ds, setup in SETUPS:
            for label, args, cfg in MODELS:
                c = json.loads((ROOT / "configs" / "tuned" / f"{cfg.format(ds=ds)}.json").read_text())
                cmd = [sys.executable, "-X", "utf8", "-u", "src/train.py", *args, "--ds", ds,
                       "--setup", setup, "--fold", str(fold), "--block", "G1B", "--score-val-b",
                       "--no-save", "--neg", NEG, "--lr", str(c["lr"]), "--wd", str(c["wd"]), "--dropout", str(c["dropout"])]
                print(f"=== {label} {ds} {setup} fold {fold}", flush=True)
                r = subprocess.run(cmd, cwd=ROOT)
                if r.returncode:
                    print(f"FAILED rc={r.returncode}: {label} {ds} {setup} fold {fold}", flush=True)


def run_b1() -> None:
    for ds, setup in SETUPS:
        out = VALB / f"G1B_b1_{ds}_{setup.lower().replace('-', '')}.parquet"
        if out.exists():
            continue
        code = (f"import sys;sys.path.insert(0,'.');import pandas as pd;from src.b1_li import val_b_scores;"
                f"pd.concat([val_b_scores('{ds}','{setup}',k) for k in range(5)]).to_parquet(r'{out}')")
        print(f"=== B1 {ds} {setup}", flush=True)
        subprocess.run([sys.executable, "-X", "utf8", "-c", code], cwd=ROOT, check=True)


def per_unit(label: str, ds: str, setup: str) -> pd.Series:
    """Accuracy at WIN s per (fold, listener) unit."""
    tag = setup.lower().replace("-", "")
    if label == "B1":
        df = pd.read_parquet(VALB / f"G1B_b1_{ds}_{tag}.parquet")
    else:
        mtag = {"M2-adapt lora": "m2alora", "M2-adapt lpft": "m2alpft", "M2-adapt ft": "m2aft",
                "A1 (lora, random init)": "a1alora", "B2": "b2"}[label]
        parts = []
        for f in sorted(VALB.glob(f"G1B_{mtag}{SUF}_*_{tag}_f*_s*.parquet")):
            s = json.loads(f.with_suffix(".json").read_text())
            if s["ds"] == ds:
                parts.append(pd.read_parquet(f).assign(fold=s["fold"]))
        if not parts:
            return pd.Series(dtype=float)
        df = pd.concat(parts)
    d = df[df.win_s == WIN]
    return d.groupby(["fold", "listener"]).correct.mean()


def report() -> None:
    from scipy.stats import wilcoxon
    labels = [m[0] for m in MODELS] + ["B1"]
    res = {(ds, s): {l: per_unit(l, ds, s) for l in labels} for ds, s in SETUPS}
    lines = ["# Gate G1: recipe choice on the content-disjoint validation cell", "",
             f"Deep models trained with {'shifted same-stream' if NEG == 'shifted' else 'competing-talker'} "
             "negatives (DECISIONS.md D-016); scored on attended vs competing.", "",
             "Validation listeners x half-B content (never test listeners, never training stories), 5 folds.",
             "Epoch chosen on the half-A validation cell; half B scored once. Values: mean accuracy at 5 s",
             "over (fold, listener) units; n = number of units. Replaces the half-A table, whose deep-model",
             "values sat at a 0.95-0.98 ceiling (DECISIONS.md D-015).", "",
             "| Scored on | n | " + " | ".join(labels) + " | T* |",
             "|---|---|" + "---|" * len(labels) + "---|"]
    tstar, means = {}, {}
    for (ds, s), r in res.items():
        m = {l: float(v.mean()) if len(v) else float("nan") for l, v in r.items()}
        means[(ds, s)] = m
        tstar[f"{ds}_{s}"] = "b2" if m["B2"] >= m["B1"] else "b1"
        n = max(len(v) for v in r.values())
        lines.append(f"| {ds} {s} | {n} | " + " | ".join(f"{m[l]:.3f}" for l in labels)
                     + f" | {tstar[f'{ds}_{s}'].upper()} |")
    mean_rec = {l: float(np.nanmean([means[k][l] for k in means])) for l in M2}
    win = max(mean_rec, key=mean_rec.get)
    recipe = win.split()[-1]
    gap = float(np.nanmean([means[k][win] - means[k]["A1 (lora, random init)"] for k in means]))
    rule_a = gap >= 0.02
    rule_b = any(means[k][win] >= means[k][tstar[f"{k[0]}_{k[1]}"].upper()] - 0.05 for k in means)
    ua = pd.concat([res[k][win] for k in res]); ub = pd.concat([res[k]["A1 (lora, random init)"] for k in res])
    j = ua.index.intersection(ub.index)
    p = float(wilcoxon(ua[j], ub[j], alternative="greater").pvalue) if len(j) > 5 else float("nan")
    lines += ["", "Winning recipe (mean over both setups): **" + recipe + "** ("
              + ", ".join(f"{l.split()[-1]} {v:.3f}" for l, v in mean_rec.items()) + ").",
              f"Rule a, M2-adapt beats A1 by >= 2 pp (mean over P1 setups): {rule_a} "
              f"(gap {gap * 100:+.1f} pp; paired Wilcoxon over {len(j)} units, one-sided p = {p:.3f}, descriptive).",
              f"Rule b, M2-adapt within 5 pp of T* on at least one P1 setup: {rule_b}.",
              f"**G1: {'PASS' if rule_a and rule_b else 'FAIL'}.**"
              + ("" if rule_a and rule_b else " P1 is still tested and reported as a negative result (PROTOCOL.md 6).")]
    (ROOT / "reports" / "G1_results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    old = json.loads((ROOT / "configs" / "m2_recipe.json").read_text())
    hp = {ds: json.loads((ROOT / "configs" / "tuned" / f"m2a{recipe}_for_{ds}_p1.json").read_text())
          for ds in ("dtu2020", "earsaad")}
    (ROOT / "configs" / "m2_recipe.json").write_text(json.dumps(
        {"recipe": recipe, "selected_on": "content-disjoint validation cell, 5 folds",
         "mean_val_b": mean_rec, "half_a_mean_val": old.get("mean_val"), "hyperparameters": hp}, indent=1))
    (ROOT / "configs" / "tstar.json").write_text(json.dumps(tstar, indent=1))
    print("\n".join(lines))


if __name__ == "__main__":
    VALB.mkdir(parents=True, exist_ok=True)
    if "--only" in sys.argv:  # e.g. --only dtu2020 (Ear-SAAD split under review: talker-role confound)
        keep = sys.argv[sys.argv.index("--only") + 1]
        SETUPS[:] = [s for s in SETUPS if s[0] == keep]
    if "--report-only" not in sys.argv:
        run_b1()
        run_deep()
    if len(SETUPS) == 2:
        report()
