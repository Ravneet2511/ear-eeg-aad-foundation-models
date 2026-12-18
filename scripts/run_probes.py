"""Blocks F and P: extract frozen-model features, then fit the ridge probes on validation (KC3 first).
Resumable: extraction skips cached trials; fits are cheap and rerun. No test partition is read.

    python scripts/run_probes.py
"""
from __future__ import annotations

import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import probe  # noqa: E402

ORDER = [("m2", "dtu2020", "S-full"), ("m2", "earsaad", "S-full"),  # KC3
         ("m2", "dtu2020", "S-ear"), ("m2", "dtu2020", "E-in"), ("m2", "earsaad", "S-ear"),
         ("m2", "earsaad", "E-around"), ("m2", "earsaad", "E-in"), ("m2", "avgc", "S-full"), ("m2", "avgc", "S-ear"),
         ("m1", "dtu2020", "S-full"), ("m1", "dtu2020", "S-ear"), ("m1", "earsaad", "S-full"), ("m1", "earsaad", "S-ear"),
         ("m1", "avgc", "S-full"), ("m1", "avgc", "S-ear")]

if __name__ == "__main__":
    for m, ds, setup in ORDER:
        print(f"=== {m} {ds} {setup}", flush=True)
        try:
            probe.extract(m, ds, setup)
            probe.fit(m, ds, setup, test=False)
        except Exception:
            traceback.print_exc()
            print(f"Probe failed: {m} {ds} {setup}", flush=True)
