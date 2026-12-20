"""Test-time controls for the trained deep models (PROTOCOL.md section 7), on the saved MAIN seed-11 checkpoints.

Same definitions as the B1 nulls (src/b1_li.py), applied to the test trials before scoring at 5 s:
  null1  circular shift of both candidate envelopes by the same lag (>= 30 s, or a third of the trial if shorter)
  null2  both candidates replaced by the envelopes of another test trial of the same listener whose audio items
         do not overlap (tiled or cropped to length); candidate 1 counted as "attended"
The label-shuffle control needs retraining and is not run (reported). A control above chance withdraws the
confirmatory claim for that model (PROTOCOL.md 7). Lag and partner trial are seeded per trial (seed 7).

    python -m src.controls
Output: reports/runs/CTRL_<tag>_<ds>_<setup>_f<fold>.parquet (columns null, listener, correct, ...).
"""
from __future__ import annotations

import json
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import train as T  # noqa: E402
from src.data import windows as W  # noqa: E402

T.GRID_S = [5]  # controls are scored at 5 s only
SPEC = {"B2": (["--model", "b2"], "b2_for_{}"),
        "M2": (["--model", "m2adapt", "--recipe", "lpft"], "m2alpft_for_{}_p1"),
        "A1": (["--model", "m2adapt", "--recipe", "lpft", "--init", "random", "--epochs", "20"], "m2alpft_for_{}_p1")}
JOBS = ([(m, "dtu2020", "E-in") for m in ("B2", "M2", "A1")] + [(m, "earsaad", "E-around") for m in ("B2", "M2", "A1")]
        + [(m, ds, s) for ds, s in (("dtu2020", "S-full"), ("dtu2020", "S-ear"), ("earsaad", "S-full"),
                                    ("earsaad", "E-in"), ("avgc", "S-full")) for m in ("B2", "M2")]
        + [("A1", "dtu2020", "S-full")] + [("B2", ds, "S-ear") for ds in ("earsaad", "avgc")])


def units(t):
    return set(str(t.meta.get("segment_id", t.trial)).split(";"))


def fit_len(e, n):
    return np.resize(e, n) if len(e) < n else e[:n]


def null_trials(trials, kind):
    out = []
    for t in trials:
        rng = np.random.default_rng(zlib.crc32(f"{t.listener}/{t.trial}".encode()) + 7)
        n = len(t.ea)
        if kind == "null1":
            lo = min(30 * W.ENV_FS, n // 3)
            lag = int(rng.integers(lo, max(lo + 1, n - lo)))
            ea, ec = np.roll(t.ea, lag), np.roll(t.ec, lag)
        else:
            pool = [u for u in trials if u.listener == t.listener and u.trial != t.trial and not (units(u) & units(t))]
            if not pool:
                continue
            u = pool[int(rng.integers(len(pool)))]
            ea, ec = fit_len(u.ea, n), fit_len(u.ec, n)
        out.append(W.Trial(t.listener, t.trial, t.x, ea, ec, t.nan_t, t.swap_s, t.meta))
    return out


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    for m, ds, setup in JOBS:
        args, pat = SPEC[m]
        tuned_ds = "dtu2020" if ds == "avgc" else ds
        c = json.loads((ROOT / "configs" / "tuned" / f"{pat.format(tuned_ds)}.json").read_text())
        for fold in range(5):
            a = T.parse(args + ["--ds", ds, "--setup", setup, "--fold", str(fold), "--seed", "11", "--block", "MAIN",
                                "--neg", "shifted", "--lr", str(c["lr"]), "--wd", str(c["wd"]),
                                "--dropout", str(c["dropout"])])
            rid = T.run_id(a)
            out = T.RUNS / f"CTRL_{rid[5:]}.parquet"
            ck = T.CKPT / f"{rid}.pt"
            if out.exists() or not ck.exists():
                print(("skip (done): " if out.exists() else "no checkpoint: ") + rid, flush=True)
                continue
            t0 = time.time()
            stream = "base" if a.model == "b2" else "fm"
            te = W.load_partition(ds, fold, "test", setup, stream)
            model = T.build(a, te[0].x.shape[0], device)
            model.load_state_dict(torch.load(ck, map_location=device, weights_only=True))
            rows = []
            for kind in ("null1", "null2"):
                r, _ = T.test_rows(model, a, null_trials(te, kind), stream, device)
                rows += [dict(x, null=kind) for x in r]
            df = pd.DataFrame(rows)
            tmp = out.with_suffix(".tmp.parquet")
            df.to_parquet(tmp, index=False)
            tmp.replace(out)
            print(f"{rid}: null1 {df[df.null == 'null1'].correct.mean():.3f} null2 "
                  f"{df[df.null == 'null2'].correct.mean():.3f} ({time.time() - t0:.0f} s)", flush=True)
            del model
            torch.cuda.empty_cache()
    (T.RUNS / "CTRL_DONE").write_text("controls finished\n")
    print("controls finished", flush=True)


if __name__ == "__main__":
    main()
