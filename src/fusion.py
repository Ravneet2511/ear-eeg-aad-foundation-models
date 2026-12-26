"""Exploratory (post-registration) analysis: late fusion of the Linear decoder (B1) and the frozen-CBraMod
ridge probe (M2-probe).

Both are backward decoders that reconstruct the attended envelope from EEG, so neither sees the stimulus as
input and neither can use the stimulus shortcuts. For every decision window each decoder gives a margin
d = r(recon, attended) - r(recon, competing). Margins are divided by their standard deviation on the
validation windows of the same length, and the fused margin is a * d_linear + (1 - a) * d_probe. The weight
a in {0, 0.1, ..., 1} is chosen per fold on validation listeners (mean per-listener accuracy at 5 s);
a = 1 is the Linear decoder and a = 0 the probe, so both references come from the same run.
Each decoder keeps its own lambda rule (mean attended correlation on validation listeners).

Test-time control: both candidate envelopes circularly shifted by the same lag (>= 30 s, or a third of
the trial), same lag for both decoders.

    python -m src.fusion dtu2020 E-in --val-only --folds 0     # cheap check, no test data read
    python -m src.fusion dtu2020 E-in                          # all folds, writes the test rows once
Output: reports/tables/fusion_<ds>_<setup>.csv (test windows) and fusion_<ds>_<setup>_alpha.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import b1_li as L  # noqa: E402
from src import probe as P  # noqa: E402
from src.data import windows as W  # noqa: E402
from src.evaluate import GRID_S, pearson  # noqa: E402
from src.models.b1_linear import N_LAGS, lag_matrix  # noqa: E402
from src.train import REGISTERED  # noqa: E402

OUT = ROOT / "reports" / "tables"
ALPHAS = np.round(np.arange(0, 1.01, 0.1), 1)
FS = 64


def shift_lag(T: int, rng) -> int:
    lo = 30 * FS if T > 40 * FS else T // 3
    return int(rng.integers(lo, T - lo + 1)) if T - lo > lo else T // 2


def margins(rec, ea, ec, key, swap_s, shift=0):
    """Per-window margins on the grid for one reconstructed trial."""
    if shift:
        ea, ec = np.roll(ea, shift), np.roll(ec, shift)
    n = min(len(rec), len(ea), len(ec))
    rows = []
    for win in GRID_S:
        Lw = win * FS
        for s in range(0, n - Lw + 1, Lw):
            if swap_s and s / FS < swap_s < (s + Lw) / FS:
                continue
            rows.append((*key, win, s, pearson(rec[s:s + Lw], ea[s:s + Lw]) - pearson(rec[s:s + Lw], ec[s:s + Lw])))
    return rows


def linear_margins(ds, setup, fold, parts, lags):
    sp = pd.read_csv(ROOT / "data" / "splits" / f"{ds}_fold{fold}.csv")
    data = {}
    for p in ["train"] + parts:
        sel = sp[sp.partition == p]
        data[p] = [(l, t, L.load_trial(ds, l, t, setup)) for l, t in zip(sel.listener_id, sel.trial_id)]
        data[p] = [x for x in data[p] if x[2] is not None]
    solve = L.fit([tr for _, _, tr in data["train"]])
    best = max(L.LAMBDAS, key=lambda lam: np.mean(
        [pearson(lag_matrix(x, N_LAGS) @ solve(lam), ea) for _, _, (x, ea, _) in data["val"]]))
    w = solve(best)
    rows = []
    for p in parts:
        for l, t, (x, ea, ec) in data[p]:
            rec = lag_matrix(x, N_LAGS) @ w
            for cond in ("real", "shift"):
                if cond == "shift" and p != "test":
                    continue
                k = lags.get((l, t), 0) if cond == "shift" else 0
                rows += [(p, cond, *r) for r in margins(rec, ea, ec, (l, t), L.SWAP_S.get(ds, 0), k)]
    return pd.DataFrame(rows, columns=["part", "cond", "listener", "trial", "win_s", "start", "d"])


def probe_margins(ds, setup, fold, parts, lags):
    """Same fitting as probe.fit_fold (PCA on train, lambda on val), returning margins."""
    tr_parts = {p: W.load_partition(ds, fold, p, setup, "base") for p in ["train"] + parts}
    feats = {p: P.load_feats("m2", ds, setup, tr) for p, tr in tr_parts.items()}
    rng = np.random.default_rng(P.SEED + fold)
    n_tot = sum(len(f) for f in feats["train"])
    frac = min(1.0, P.PCA_FIT_MAX / n_tot)
    sub = np.concatenate([f[rng.random(len(f)) < frac] for f in feats["train"]])
    mu = sub.mean(0)
    torch.manual_seed(P.SEED)
    _, _, v = torch.pca_lowrank(torch.from_numpy(sub - mu), q=P.N_PCA, center=False, niter=6)
    Pm = v.numpy()
    del sub
    for p in feats:
        feats[p] = [(f - mu) @ Pm for f in feats[p]]
    sd = np.concatenate(feats["train"]).std(0) + 1e-8
    X = lambda f: P.context(f / sd)  # noqa: E731
    xs = [X(f) for f in feats["train"]]
    ys = [t.ea[: len(f) * 64].reshape(len(f), 64) for t, f in zip(tr_parts["train"], feats["train"])]
    A = sum(x.T @ x for x in xs)
    B = sum(x.T @ y for x, y in zip(xs, ys))
    ev, V = np.linalg.eigh(A)
    Wl = lambda lam: V @ ((V.T @ B) / (ev + lam * ev.mean())[:, None])  # noqa: E731
    recon = lambda w, p: [(X(f) @ w).reshape(-1) for f in feats[p]]  # noqa: E731
    best = max(P.LAMBDAS, key=lambda lam: np.mean([pearson(r, t.ea[: len(r)]) for r, t in
                                                    zip(recon(Wl(lam), "val"), tr_parts["val"])]))
    w = Wl(best)
    rows = []
    for p in parts:
        for r, t in zip(recon(w, p), tr_parts[p]):
            for cond in ("real", "shift"):
                if cond == "shift" and p != "test":
                    continue
                k = lags.get((t.listener, t.trial), 0) if cond == "shift" else 0
                rows += [(p, cond, *m) for m in margins(r, t.ea, t.ec, (t.listener, t.trial), t.swap_s, k)]
    return pd.DataFrame(rows, columns=["part", "cond", "listener", "trial", "win_s", "start", "d"])


def run(ds, setup, folds, val_only):
    parts = ["val"] if val_only else ["val", "test"]
    if not val_only and not REGISTERED.exists():
        raise SystemExit("test scoring blocked: protocol not frozen")
    rng = np.random.default_rng(20261226)
    out_rows, alphas = [], {}
    for k in folds:
        sp = pd.read_csv(ROOT / "data" / "splits" / f"{ds}_fold{k}.csv")
        te = sp[sp.partition == "test"]
        lags = {}
        if not val_only:  # one shift per test trial, shared by both decoders
            for l, t in zip(te.listener_id, te.trial_id):
                tr = L.load_trial(ds, l, t, setup)
                if tr is not None:
                    lags[(l, t)] = shift_lag(len(tr[1]), rng)
        a = linear_margins(ds, setup, k, parts, lags)
        b = probe_margins(ds, setup, k, parts, lags)
        m = a.merge(b, on=["part", "cond", "listener", "trial", "win_s", "start"], suffixes=("_lin", "_prb"))
        for col in ("d_lin", "d_prb"):
            sd = m[(m.part == "val") & (m.cond == "real")].groupby("win_s")[col].std()
            m[col] = m[col] / m.win_s.map(sd)
        v5 = m[(m.part == "val") & (m.cond == "real") & (m.win_s == 5)]
        acc = {al: (al * v5.d_lin + (1 - al) * v5.d_prb > 0).groupby(v5.listener).mean().mean() for al in ALPHAS}
        best = max(ALPHAS, key=lambda al: (round(acc[al], 6), al))  # ties go to the Linear side
        alphas[k] = dict(alpha=float(best), val_acc5={str(al): round(float(acc[al]), 4) for al in ALPHAS})
        print(f"{ds} {setup} fold {k}: alpha {best}; val acc5 linear {acc[1.0]:.3f} probe {acc[0.0]:.3f} "
              f"fused {acc[best]:.3f}", flush=True)
        if not val_only:
            t = m[m.part == "test"].copy()
            t["fused"] = (best * t.d_lin + (1 - best) * t.d_prb > 0).astype(int)
            t["linear"] = (t.d_lin > 0).astype(int)
            t["probe"] = (t.d_prb > 0).astype(int)
            out_rows.append(t.assign(fold=k, alpha=best))
    tag = f"{ds}_{setup}" + ("_valcheck" if val_only else "")
    (OUT / f"fusion_{tag}_alpha.json").write_text(json.dumps(alphas, indent=1))
    if out_rows:
        pd.concat(out_rows).to_csv(OUT / f"fusion_{tag}.csv", index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("ds")
    ap.add_argument("setup")
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--val-only", action="store_true")
    a = ap.parse_args()
    run(a.ds, a.setup, a.folds, a.val_only)
