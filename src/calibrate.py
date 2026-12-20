"""P2 calibration: adapt a trained fold model to a new listener with 1, 2 or 5 minutes of their data.

Fixed before any calibration result was read (DECISIONS.md D-020):
  start     the MAIN checkpoint of the listener's test fold, seed 11 (data/checkpoints/MAIN_<tag>_..._s11.pt)
  data      the listener's calibration cell (test listener x half A, splits.calib_rows); its non-overlapping
            5-s windows are shuffled with a seed derived from the listener id and the first 12 x minutes are used
  update    STEPS AdamW steps, batch BATCH drawn with replacement from those windows, shifted same-stream
            negatives (D-016), the main run's tuned lr and weight decay; M2-adapt fully trainable with its
            layer-wise decay groups; no early stopping (a new listener has no validation data)
  score     the listener's test trials (half B), the same grid as the main runs
B2 and M2-adapt get the same windows and the same number of steps. Budget 0 rescores the checkpoint.
Envelope-only twins (KC6) are calibrated at 5 min from their own checkpoints with the EEG replaced by noise.

    python -m src.calibrate --model m2 --ds dtu2020 --setup E-in --fold 0
Output: reports/runs/P2_<tag>_<ds>_<setup>_f<fold>.parquet (column budget_min), one file per model, setup, fold.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import train as T  # noqa: E402
from src.data import windows as W  # noqa: E402

BUDGETS = (0, 1, 2, 5)
STEPS, BATCH = 60, 12
WIN_PER_MIN = 60 // W.TRAIN_WIN_S
SPEC = {"b2": (["--model", "b2"], "b2_for_{}", "b2mm"),
        "m2": (["--model", "m2adapt", "--recipe", "lpft"], "m2alpft_for_{}_p1", "m2alpftmm")}


def listener_seed(lid: str) -> int:
    return zlib.crc32(lid.encode()) % 2**31


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=list(SPEC), required=True)
    p.add_argument("--ds", required=True)
    p.add_argument("--setup", required=True)
    p.add_argument("--fold", type=int, required=True)
    p.add_argument("--eeg-null", action="store_true")
    c = p.parse_args(argv)
    args, pat, tag = SPEC[c.model]
    tag += "envonly" if c.eeg_null else ""
    out = T.RUNS / f"P2_{tag}_{T.DS_TAG[c.ds]}_{c.setup.lower().replace('-', '')}_f{c.fold}.parquet"
    if out.exists():
        print("skip (done):", out.name, flush=True)
        return
    tuned = json.loads((ROOT / "configs" / "tuned" / f"{pat.format(c.ds)}.json").read_text())
    a = T.parse(args + ["--ds", c.ds, "--setup", c.setup, "--fold", str(c.fold), "--seed", "11", "--block", "MAIN",
                        "--neg", "shifted", "--lr", str(tuned["lr"]), "--wd", str(tuned["wd"]),
                        "--dropout", str(tuned["dropout"])] + (["--eeg-null"] if c.eeg_null else []))
    ck = T.CKPT / f"{T.run_id(a)}.pt"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    stream = "base" if a.model == "b2" else "fm"
    cal = W.load_partition(c.ds, c.fold, "calib", c.setup, stream)
    te = W.load_partition(c.ds, c.fold, "test", c.setup, stream)
    if not cal or not te:
        raise SystemExit(f"no calibration or test trials for {c.ds} {c.setup} fold {c.fold}")
    base = T.build(a, te[0].x.shape[0], device)
    state = torch.load(ck, map_location=device)
    base.load_state_dict(state)
    budgets = (5,) if c.eeg_null else BUDGETS
    rows, t0 = [], time.time()
    for lid in sorted({t.listener for t in te}):
        lt = [t for t in te if t.listener == lid]
        lc = [t for t in cal if t.listener == lid]
        if not lc:
            print(f"{lid}: no calibration trials, skipped", flush=True)
            continue
        idx, _ = W.window_index(lc, stream, W.TRAIN_WIN_S)
        rng = np.random.default_rng(listener_seed(lid))
        order = [idx[k] for k in rng.permutation(len(idx))]
        for b in budgets:
            T.seed_all(listener_seed(lid) + b)
            model = copy.deepcopy(base)
            avail = len(order)
            if b:
                pool = order[: b * WIN_PER_MIN]
                if a.model == "m2adapt":
                    model.set_backbone_trainable(True)
                    opt = torch.optim.AdamW(model.param_groups(a.lr, stage=2), weight_decay=a.wd)
                else:
                    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
                model.train()
                for _ in range(STEPS):
                    pick = [pool[k] for k in rng.integers(len(pool), size=BATCH)]
                    x, cnd, y = W.batch(lc, pick, stream, W.TRAIN_WIN_S, rng, neg="shifted")
                    x, cnd, y = T.to_dev([x, cnd, y], device)
                    x = T.eeg_in(x, a)
                    logits = T.logits_of(model, a, x, cnd)
                    loss = F.cross_entropy(logits, y)
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
            r, _ = T.test_rows(model, a, lt, stream, device)
            for row in r:
                row.update(budget_min=b, calib_windows_avail=avail,
                           calib_windows_used=min(avail, b * WIN_PER_MIN))
            rows += r
            del model
        acc5 = pd.DataFrame([r for r in rows if r["listener"] == lid and r["win_s"] == 5]) \
            .groupby("budget_min").correct.mean().round(3).to_dict()
        print(f"{T.run_id(a)} {lid}: 5-s acc by budget {acc5} ({time.time() - t0:.0f} s)", flush=True)
    df = pd.DataFrame(rows)
    tmp = out.with_suffix(".tmp.parquet")
    df.to_parquet(tmp, index=False)
    tmp.replace(out)
    print(f"done {out.name}: {len(df)} rows, {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
