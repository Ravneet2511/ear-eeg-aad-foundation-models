"""Ear-SAAD frozen-probe test scoring. The earlier extraction stored only trials 1-4 per listener, so the
test trials of the registered split were missing (FileNotFoundError in probes_test). Extract the missing
trials (existing files are kept), then refit with the same recipe and score test. GPU for extraction.

    python scripts/run_probes_earsaad_test.py
"""
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import probe  # noqa: E402

for m, setup in [("m2", "E-around"), ("m2", "E-in"), ("m2", "S-full"), ("m2", "S-ear"), ("m1", "S-full"), ("m1", "S-ear")]:
    print(f"=== {m} earsaad {setup}", flush=True)
    try:
        probe.extract(m, "earsaad", setup)
        probe.fit(m, "earsaad", setup, test=True)
    except Exception:
        traceback.print_exc()
        print(f"Probe failed: {m} earsaad {setup}", flush=True)
print("earsaad probe test scoring finished", flush=True)
