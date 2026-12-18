"""Cross-dataset Optuna studies (PROTOCOL.md).

8 trials per model, TPE sampler with a fixed seed, objective = best validation accuracy (5-s windows).
Search space: lr 1e-5..1e-3 (log), weight decay 1e-4..1e-1 (log), dropout 0..0.3.
Settings used on DTU 2020 are tuned on Ear-SAAD fold 0 and vice versa; AV-GC-AAD uses the DTU 2020
settings. No test partition is touched. The study is stored in reports/tuning/optuna.db and resumes
after a stop (finished trials are kept). Result: configs/tuned/<model>_for_<target>.json.

    python -m src.tune --model m2ft --target dtu2020
    python -m src.tune --model m2adapt --recipe lpft --target dtu2020 --p1     (gate G1, ear setups)

With --p1 the source setup is the P1 ear setup of the source dataset (Ear-SAAD E-around, DTU 2020 E-in).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import optuna

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import train  # noqa: E402

TUNE_ON = {"dtu2020": "earsaad", "earsaad": "dtu2020"}
P1_SETUP = {"earsaad": "E-around", "dtu2020": "E-in"}
N_TRIALS = 8
SEED = 20261214
OUT = ROOT / "configs" / "tuned"
DB = ROOT / "reports" / "tuning" / "optuna.db"


def main(argv=None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, choices=["b2", "m2ft", "a1", "m2adapt"])
    p.add_argument("--recipe", default="ft")
    p.add_argument("--init", default="pretrained")
    p.add_argument("--p1", action="store_true", help="tune on the P1 ear setup of the source dataset")
    p.add_argument("--target", required=True, choices=list(TUNE_ON))
    p.add_argument("--setup", default="S-full")
    p.add_argument("--fold", type=int, default=0)
    a = p.parse_args(argv)
    src_ds = TUNE_ON[a.target]
    if a.p1:
        a.setup = P1_SETUP[src_ds]
    tag = a.model if a.model != "m2adapt" else ("a1a" if a.init == "random" else "m2a") + a.recipe
    name = f"{tag}_for_{a.target}" + ("_p1" if a.p1 else "")
    DB.parent.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    study = optuna.create_study(study_name=name, direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=SEED),
                                storage=f"sqlite:///{DB.as_posix()}", load_if_exists=True)

    def objective(trial: optuna.Trial) -> float:
        lr = trial.suggest_float("lr", 1e-5, 1e-3, log=True)
        wd = trial.suggest_float("wd", 1e-4, 1e-1, log=True)
        dr = trial.suggest_float("dropout", 0.0, 0.3)
        args = train.parse(["--model", a.model, "--ds", src_ds, "--setup", a.setup, "--fold", str(a.fold),
                            "--seed", "11", "--block", f"T{trial.number}", "--lr", str(lr), "--wd", str(wd),
                            "--dropout", str(dr), "--no-test", "--no-save",
                            "--recipe", a.recipe, "--init", a.init])
        res = train.run(args)
        trial.set_user_attr("gpu_h", res["sec"] / 3600)
        trial.set_user_attr("epochs", len(res["history"]))
        new = not train.LEDGER.exists()
        with open(train.LEDGER, "a", encoding="utf-8") as f:
            if new:
                f.write("run_id,date,gpu_h,peak_gib\n")
            f.write(f"T_{name}_t{trial.number},{time.strftime('%Y-%m-%d %H:%M')},{res['sec'] / 3600:.4f},\n")
        return res["best_val"]

    done = sum(t.state == optuna.trial.TrialState.COMPLETE for t in study.trials)
    if done < N_TRIALS:
        study.optimize(objective, n_trials=N_TRIALS - done)
    best = dict(model=tag, target=a.target, tuned_on=f"{src_ds} fold {a.fold} {a.setup}",
                best_val=study.best_value, **study.best_params,
                gpu_h=sum(t.user_attrs.get("gpu_h", 0) for t in study.trials))
    (OUT / f"{name}.json").write_text(json.dumps(best, indent=1))
    print(json.dumps(best), flush=True)


if __name__ == "__main__":
    main()
