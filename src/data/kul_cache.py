"""Convert KUL v7.3 .mat files to npz (needs h5py) as each md5-verified download lands; also builds
the dry-stimulus envelope cache. Runs in the conda env; the KC1 maths runs elsewhere."""
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.repro_b1 import kul_env, kul_raw  # noqa: E402

LOG = ROOT / "logs" / "fetch_kul.log"
kul_env("part1_track1_dry.wav")
print("envelopes cached", flush=True)
todo = {f"S{i}" for i in range(1, 17)}
while todo:
    ok = set(re.findall(r"ok (S\d+)\.mat", LOG.read_text(errors="ignore")))
    for s in sorted(todo & ok, key=lambda s: int(s[1:])):
        tr = kul_raw(s)
        print(s, len(tr), "trials cached", flush=True)
        todo.discard(s)
    if todo:
        time.sleep(30)
print("all KUL cached", flush=True)
