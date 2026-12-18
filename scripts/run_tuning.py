"""Run the block-T tuning studies in order (validation only; no test partition is read).
Each study resumes from reports/tuning/optuna.db, so a stopped queue continues where it left off.

    python scripts/run_tuning.py            # m2ft, b2, a1 for both targets
"""
from __future__ import annotations

import os
import sys
import traceback
from pathlib import Path

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import tune  # noqa: E402

ORDER = [(m, t) for m in ("m2ft", "b2", "a1") for t in ("dtu2020", "earsaad")]

if __name__ == "__main__":
    for model, target in ORDER:
        print(f"=== study {model} for {target}", flush=True)
        try:
            tune.main(["--model", model, "--target", target])
        except Exception:
            traceback.print_exc()
            print(f"Study failed: {model} for {target}", flush=True)
