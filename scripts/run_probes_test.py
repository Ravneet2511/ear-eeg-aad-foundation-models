"""Frozen-probe test scoring (M1-probe LaBraM, M2-probe CBraMod), after registration (G3).
Same ridge recipe and lambda choice (validation listeners) as KC3; test = test listeners x half B.
Output: reports/probes/<model>_<ds>_<setup>.parquet (part = val | test). CPU only.

    python scripts/run_probes_test.py
"""
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from src import probe  # noqa: E402
from run_probes import ORDER  # noqa: E402

for m, ds, setup in ORDER:
    print(f"=== {m} {ds} {setup}", flush=True)
    try:
        probe.fit(m, ds, setup, test=True)
    except Exception:
        traceback.print_exc()
        print(f"Probe failed: {m} {ds} {setup}", flush=True)
print("probe test scoring finished", flush=True)
