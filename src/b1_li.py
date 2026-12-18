"""Listener-independent, content-disjoint B1 on the released splits, with the KC2 null controls.

For each fold: fit the ridge backward decoder on the train partition (1-9 Hz, z-scored per trial,
lags 0-400 ms), pick lambda on the validation listeners (mean attended correlation), then score
test windows on the grid. Nulls (PROTOCOL.md):
  null1  circular shift of both candidates by the same lag (>= 30 s, or a third of the trial if shorter)
  null2  both candidates replaced by envelopes of another test trial of the same listener whose audio
         items do not overlap; label arbitrary (candidate 1 counted as "attended")
  null3  decoder trained on permuted targets: each training EEG trial paired with the attended
         envelope of a training trial that shares no audio item with it (the regression analogue of label shuffling; D-010)
Output: reports/tables/b1_li_<dataset>_<setup>.csv (one row per listener x window x condition).
    python -m src.b1_li <dataset> <setup>        e.g. dtu2020 S-full
"""
from __future__ import annotations

import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy import signal

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.evaluate import mesd, pearson  # noqa: E402
from src.models.b1_linear import LAMBDAS, N_LAGS, lag_matrix, zscore_trial  # noqa: E402

FS = 64
GRID = (1, 2, 5, 10, 20, 30)
NULL_WIN = 5  # window for the per-listener binomial null test
SOS = signal.butter(4, [1, 9], btype="band", fs=FS, output="sos")
SEED = 20261214
SWAP_S = {"avgc": 300.0}  # windows crossing the AV-GC-AAD side swap are excluded


def load_trial(ds: str, lid: str, tid: str, setup: str):
    with h5py.File(ROOT / "data" / "canonical" / ds / lid / f"{tid}.h5", "r") as f:
        key = f"group_{setup}"
        if key not in f.attrs:
            return None
        names = [n.decode() for n in f.attrs["ch_names"]]
        x = f["eeg_base"][()][[names.index(n.decode()) for n in f.attrs[key]]].astype(np.float64)
        ea, ec = f["env_att"][()].astype(np.float64), f["env_comp"][()].astype(np.float64)
    bad = ~np.isfinite(x).all(axis=1)
    x = zscore_trial(signal.sosfiltfilt(SOS, np.nan_to_num(x), axis=-1))
    x[bad] = 0.0

    def env(e):
        e = signal.sosfiltfilt(SOS, e)
        return (e - e.mean()) / (e.std() + 1e-12)
    return x, env(ea), env(ec)


N_NULL3 = 20  # permutation draws per fold for null3


def fit(trials, rng=None, n_draws: int = N_NULL3, items=None):
    """Ridge solution as a function of lambda. With rng (null3), returns a function giving n_draws decoders,
    each trained on permuted targets: every training EEG trial is paired with the attended envelope of
    another training trial (permutation without fixed points; cropped or wrapped to length). A single
    permuted decoder is a fixed random filter whose chance overlap with the neural speech response biases
    all windows the same way, so null3 is tested across draws (D-010). Swapping attended/competing labels
    is not a null for a regression decoder: one trained on either talker still favours the attended one."""
    n = len(trials)
    perms = None
    if rng is not None:
        # Content-aware: the source trial must share no audio item with the EEG trial. Content repeats
        # across listeners (Ear-SAAD: 6 attended recordings; AV-GC-AAD: pairs reused), so a plain
        # permutation often hands a trial the time-aligned envelope of its own audio (D-010).
        allowed = [np.array([j for j in range(n) if j != i and not (items[i] & items[j])]) for i in range(n)]
        assert all(len(a) for a in allowed), "a training trial shares audio with every other trial"
        perms = [np.array([a[rng.integers(len(a))] for a in allowed]) for _ in range(n_draws)]
        # Random circular shift per trial and draw breaks the onset-locked structure shared by all trials
        # (speech starts at trial onset), which otherwise keeps permuted decoders time-locked (D-010 add. 3).
        shifts = rng.random((n_draws, n))
    cxx = cxy = None
    for i, (x, ea, ec) in enumerate(trials):
        X = lag_matrix(x, N_LAGS)
        if perms is None:
            Y = ea[:, None]
        else:
            Y = np.stack([np.roll(np.resize(trials[p[i]][1], len(ea)), int(s[i] * len(ea)))
                          for p, s in zip(perms, shifts)], axis=1)
        a, b = X.T @ X, X.T @ Y
        cxx, cxy = (a, b) if cxx is None else (cxx + a, cxy + b)
    ev, V = np.linalg.eigh(cxx)
    scale = ev.mean()
    if perms is None:
        return lambda lam: (V @ ((V.T @ cxy) / (ev + lam * scale)[:, None]))[:, 0]
    return lambda lam: V @ ((V.T @ cxy) / (ev + lam * scale)[:, None])  # (features, n_draws)


def score(lid, trials, w, ds, cond, rng, items):
    """Window decisions for one listener's test trials under one condition."""
    rows = []
    for i, (x, ea, ec) in enumerate(trials):
        rec = lag_matrix(x, N_LAGS) @ w
        if cond == "null1":
            T = len(ea)
            lo = 30 * FS if T > 40 * FS else T // 3
            k = int(rng.integers(lo, T - lo + 1)) if T - lo > lo else T // 2
            ea, ec = np.roll(ea, k), np.roll(ec, k)
        elif cond == "null2":
            others = [j for j in range(len(trials)) if j != i and not (items[j] & items[i])]
            if not others:
                continue
            j = others[int(rng.integers(len(others)))]
            ea, ec = trials[j][1], trials[j][2]
            n = min(len(rec), len(ea))
            rec, ea, ec = rec[:n], ea[:n], ec[:n]
        swap = SWAP_S.get(ds)
        for win in GRID:
            L = win * FS
            for s in range(0, len(rec) - L + 1, L):
                if swap and s < swap * FS < s + L:
                    continue
                ra, rc = pearson(rec[s:s + L], ea[s:s + L]), pearson(rec[s:s + L], ec[s:s + L])
                rows.append({"listener": lid, "win_s": win, "cond": cond, "correct": int(ra > rc)})
    return rows


def run(ds: str, setup: str, only_null3: bool = False) -> pd.DataFrame:
    """only_null3: keep real/null1/null2 rows of an existing table and recompute null3 only."""
    out = ROOT / "reports" / "tables" / f"b1_li_{ds}_{setup}.csv"
    rng = np.random.default_rng(SEED)
    old = pd.read_csv(out) if only_null3 else None
    rows = [] if old is None else old[old.cond != "null3"].assign(draw=-1).to_dict("records")
    for k in range(5):
        sp = pd.read_csv(ROOT / "data" / "splits" / f"{ds}_fold{k}.csv")
        part = {}
        for p in ("train", "val", "test"):
            sel = sp[sp.partition == p]
            part[p] = [(l, t, s) for l, t, s in zip(sel.listener_id, sel.trial_id, sel.segment_id)]
        data = {p: [(l, s, load_trial(ds, l, t, setup)) for l, t, s in v] for p, v in part.items()}
        data = {p: [(l, s, tr) for l, s, tr in v if tr is not None] for p, v in data.items()}
        if not data["train"] or not data["test"]:
            continue
        if only_null3:
            best, w = float(old[old.fold == k]["lambda"].iloc[0]), None
        else:
            solve = fit([tr for _, _, tr in data["train"]])
            best = max(LAMBDAS, key=lambda lam: np.mean(
                [pearson(lag_matrix(x, N_LAGS) @ solve(lam), ea) for _, _, (x, ea, _) in data["val"]]))
            w = solve(best)
        W3 = fit([tr for _, _, tr in data["train"]], rng=rng,
                 items=[set(s.split(";")) for _, s, _ in data["train"]])(best)
        for lid in sorted({l for l, _, _ in data["test"]}):
            trs = [tr for l, _, tr in data["test"] if l == lid]
            items = [set(s.split(";")) for l, s, _ in data["test"] if l == lid]
            if not only_null3:
                for cond in ("real", "null1", "null2"):
                    for r in score(lid, trs, w, ds, cond, rng, items):
                        rows.append({**r, "fold": k, "lambda": best, "draw": -1})
            for d in range(W3.shape[1]):
                for r in score(lid, trs, W3[:, d], ds, "null3", rng, items):
                    rows.append({**r, "fold": k, "lambda": best, "draw": d})
        print(f"{ds} {setup} fold {k}: lambda {best:g}, train {len(data['train'])} trials, "
              f"test {len({l for l, _, _ in data['test']})} listeners", flush=True)
    df = pd.DataFrame(rows)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    return df


def val_acc(ds: str, setup: str, fold: int = 0, win: int = 5) -> float:
    """B1 accuracy on the validation listeners at `win` s (lambda chosen on the same listeners by
    attended correlation, as in run()). Used for the T* choice and gate G1; reads no test partition."""
    sp = pd.read_csv(ROOT / "data" / "splits" / f"{ds}_fold{fold}.csv")
    data = {}
    for p in ("train", "val"):
        sel = sp[sp.partition == p]
        data[p] = [(l, load_trial(ds, l, t, setup)) for l, t in zip(sel.listener_id, sel.trial_id)]
        data[p] = [(l, tr) for l, tr in data[p] if tr is not None]
    solve = fit([tr for _, tr in data["train"]])
    best = max(LAMBDAS, key=lambda lam: np.mean(
        [pearson(lag_matrix(x, N_LAGS) @ solve(lam), ea) for _, (x, ea, _) in data["val"]]))
    w = solve(best)
    rows = []
    for lid in sorted({l for l, _ in data["val"]}):
        rows += score(lid, [tr for l, tr in data["val"] if l == lid], w, ds, "real", None, None)
    df = pd.DataFrame(rows)
    return float(df[df.win_s == win].correct.mean())


def val_b_scores(ds: str, setup: str, fold: int) -> pd.DataFrame:
    """B1 window rows on the content-disjoint validation cell (gate G1). Lambda is chosen on the
    half-A validation cell, as in val_acc(); the half-B cell is scored once. Reads no test partition."""
    from src.data.splits import val_b_rows
    sp = pd.read_csv(ROOT / "data" / "splits" / f"{ds}_fold{fold}.csv")
    sp = pd.concat([sp, val_b_rows(ds, fold)], ignore_index=True)
    data = {}
    for p in ("train", "val", "val_b"):
        sel = sp[sp.partition == p]
        data[p] = [(l, load_trial(ds, l, t, setup)) for l, t in zip(sel.listener_id, sel.trial_id)]
        data[p] = [(l, tr) for l, tr in data[p] if tr is not None]
    solve = fit([tr for _, tr in data["train"]])
    best = max(LAMBDAS, key=lambda lam: np.mean(
        [pearson(lag_matrix(x, N_LAGS) @ solve(lam), ea) for _, (x, ea, _) in data["val"]]))
    w = solve(best)
    rows = []
    for lid in sorted({l for l, _ in data["val_b"]}):
        rows += score(lid, [tr for l, tr in data["val_b"] if l == lid], w, ds, "real", None, None)
    return pd.DataFrame(rows).assign(fold=fold)


def summarise(df: pd.DataFrame, ds: str, setup: str) -> None:
    from scipy.stats import ttest_1samp

    from src.stats import holm, null_check
    real = df[df.cond == "real"].groupby(["listener", "win_s"]).correct.mean().unstack()
    m = [mesd(list(GRID), [real.loc[l, w] for w in GRID])[0] for l in real.index]
    print(f"{ds} {setup} REAL mean acc:", real.mean().round(3).to_dict(),
          "median MESD", round(float(np.nanmedian(m)), 1), f"(undefined for {int(np.isnan(m).sum())})")
    for cond in ("null1", "null2"):
        d = df[(df.cond == cond) & (df.win_s == NULL_WIN)].groupby("listener").correct.agg(["sum", "count"])
        res = null_check(d["sum"].to_numpy(), d["count"].to_numpy())
        print(f"  {cond} @{NULL_WIN}s: mean acc {d['sum'].sum() / d['count'].sum():.3f}, "
              f"pass={res['pass']}, min Holm p={res['min_p_adj']:.3f}", flush=True)
    d3 = df[(df.cond == "null3") & (df.win_s == NULL_WIN)].groupby(["listener", "draw"]).correct.mean()
    ps = {l: ttest_1samp(d3.loc[l].to_numpy(), 0.5).pvalue for l in d3.index.get_level_values(0).unique()}
    adj = holm(ps)
    print(f"  null3 @{NULL_WIN}s ({d3.index.get_level_values(1).nunique()} draws): mean acc {d3.mean():.3f}, "
          f"pass={all(v >= 0.05 for v in adj.values())}, min Holm p={min(adj.values()):.3f}", flush=True)


if __name__ == "__main__":
    ds, setup = sys.argv[1], sys.argv[2]
    summarise(run(ds, setup, only_null3="--only-null3" in sys.argv), ds, setup)
