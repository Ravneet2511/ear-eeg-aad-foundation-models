"""Gate G1 (PROTOCOL.md 6): compare the three M2-adapt recipes on the P1 ear setups, validation only.

Steps (each resumable; a stopped job continues where it left off):
  1. Optuna studies (8 trials each) for m2adapt recipes lora, lpft, ft; cross-dataset on the P1 setups
     (settings for DTU 2020 tuned on Ear-SAAD E-around fold 0, and vice versa).
  2. Task-model validation on the same setups and fold: B1 (src.b1_li.val_acc) and B2 with its tuned
     settings (--no-test).
  3. A1: the winning recipe from random initialisation, own study.
  4. configs/m2_recipe.json, configs/tstar.json and reports/G1_results.md.
No test partition is read.

    python scripts/run_g1.py
"""
from __future__ import annotations

import json
import os
import sys
import traceback
from pathlib import Path

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import b1_li, train, tune  # noqa: E402

TUNED = ROOT / "configs" / "tuned"
CACHE = ROOT / "reports" / "tuning" / "g1_task_models.json"
RECIPES = ("lora", "lpft", "ft")
TARGETS = ("dtu2020", "earsaad")
# a study "for <target>" is scored on the other dataset's P1 setup:
SCORED_ON = {t: (tune.TUNE_ON[t], tune.P1_SETUP[tune.TUNE_ON[t]]) for t in TARGETS}


def study(recipe: str, target: str, init: str = "pretrained") -> dict:
    tag = ("a1a" if init == "random" else "m2a") + recipe
    f = TUNED / f"{tag}_for_{target}_p1.json"
    if not f.exists():
        print(f"=== study {tag} for {target} (p1)", flush=True)
        tune.main(["--model", "m2adapt", "--recipe", recipe, "--init", init, "--target", target, "--p1"])
    return json.loads(f.read_text())


def task_models() -> dict:
    res = json.loads(CACHE.read_text()) if CACHE.exists() else {}
    for target in TARGETS:
        ds, setup = SCORED_ON[target]
        key = f"{ds}_{setup}"
        res.setdefault(key, {})
        if "b1" not in res[key]:
            res[key]["b1"] = b1_li.val_acc(ds, setup)
        if "b2" not in res[key]:
            hp = json.loads((TUNED / f"b2_for_{ds}.json").read_text())
            a = train.parse(["--model", "b2", "--ds", ds, "--setup", setup, "--fold", "0", "--seed", "11",
                             "--block", "G1", "--lr", str(hp["lr"]), "--wd", str(hp["wd"]),
                             "--dropout", str(hp["dropout"]), "--no-test", "--no-save"])
            res[key]["b2"] = train.run(a)["best_val"]
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        CACHE.write_text(json.dumps(res, indent=1))
        print("task models", key, res[key], flush=True)
    return res


def main() -> None:
    m2 = {}
    for r in RECIPES:
        for t in TARGETS:
            try:
                m2[(r, t)] = study(r, t)["best_val"]
            except Exception:
                traceback.print_exc()
                print(f"Study failed: {r} for {t}", flush=True)
    tm = task_models()
    mean = {r: sum(m2[(r, t)] for t in TARGETS) / len(TARGETS) for r in RECIPES if all((r, t) in m2 for t in TARGETS)}
    win = max(mean, key=mean.get)
    a1 = {t: study(win, t, init="random")["best_val"] for t in TARGETS}
    rows, g1_rule_a, g1_rule_b = [], [], []
    for t in TARGETS:
        ds, setup = SCORED_ON[t]
        k = f"{ds}_{setup}"
        tstar = max(("b1", "b2"), key=lambda m: tm[k][m])
        v = m2[(win, t)]
        g1_rule_a.append(v - a1[t])
        g1_rule_b.append(tm[k][tstar] - v <= 0.05)
        rows.append((ds, setup, {r: m2[(r, t)] for r in RECIPES}, a1[t], tm[k]["b1"], tm[k]["b2"], tstar))
    rule_a = sum(g1_rule_a) / len(g1_rule_a) >= 0.02
    passed = rule_a and any(g1_rule_b)
    (ROOT / "configs" / "m2_recipe.json").write_text(json.dumps(
        dict(recipe=win, mean_val=mean, hyperparameters={t: study(win, t) for t in TARGETS}), indent=1))
    (ROOT / "configs" / "tstar.json").write_text(json.dumps(
        {f"{ds}_{setup}": tstar for ds, setup, *_, tstar in rows}, indent=1))
    lines = ["# Gate G1: M2-adapt recipe comparison (validation listeners, fold 0)", "",
             "Each value is the best validation accuracy at 5 s over 8 Optuna trials. Settings for one dataset",
             "are tuned on the other dataset's P1 ear setup, so each row is scored on the setup named.", "",
             "| Scored on | " + " | ".join(f"M2-adapt {r}" for r in RECIPES) + " | A1 (winning recipe) | B1 | B2 | T* |",
             "|---|" + "---|" * (len(RECIPES) + 4)]
    for ds, setup, rv, a1v, b1v, b2v, ts in rows:
        lines.append(f"| {ds} {setup} | " + " | ".join(f"{rv[r]:.3f}" for r in RECIPES)
                     + f" | {a1v:.3f} | {b1v:.3f} | {b2v:.3f} | {ts.upper()} |")
    lines += ["", f"Winning recipe (mean over both setups): **{win}** ({', '.join(f'{r} {v:.3f}' for r, v in mean.items())}).",
              f"Rule a, M2-adapt beats A1 by >= 2 pp (mean over P1 setups): {rule_a}.",
              f"Rule b, M2-adapt within 5 pp of T* on at least one P1 setup: {any(g1_rule_b)}.",
              f"**G1: {'PASS' if passed else 'FAIL'}.** "
              + ("" if passed else "P1 is still tested and reported as a negative result (PROTOCOL.md 6).")]
    (ROOT / "reports" / "G1_results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
