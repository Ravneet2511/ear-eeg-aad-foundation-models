"""Frozen foundation-model probes M1 (LaBraM-Base) and M2 (CBraMod) (PROTOCOL.md).

F (GPU, once per dataset x setup x model): every trial is cut into consecutive chunks (CBraMod 5 s, the
fine-tuning window length; LaBraM 16 s, its maximum) and the last-layer tokens (C, P, 200) of the frozen
model are cached as float16 in data/features/<model>/<ds>/<setup>/<listener>/<trial>.npy. Masked
(bad) channels get zero tokens.
P (CPU, per fold): tokens of one second are flattened over channels (C * 200) and reduced by PCA to 32
dimensions fitted on training trials only (seeded subsample of 20,000 seconds). The ridge probe maps
the PCA features of seconds t-1, t and t+1 to the 64 envelope samples of second t. Lambda is chosen
on the validation listeners by the mean attended correlation, as for B1. Decisions use the Pearson
correlation over each grid window (evaluate.decide).
KC3 (validation listeners only): per-listener accuracy at 5-s windows, pooled over folds, one-sided
Wilcoxon against 0.5. Test scoring is blocked until OSF registration, as in src/train.py.

    python -m src.probe extract m2 dtu2020 S-full
    python -m src.probe fit m2 dtu2020 S-full [--test]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data import windows as W  # noqa: E402
from src.evaluate import GRID_S, decide, mesd, pearson  # noqa: E402
from src.train import REGISTERED  # noqa: E402

FEAT = ROOT / "data" / "features"
OUT = ROOT / "reports" / "probes"
CHUNK_S = {"m2": 5, "m1": 16}
N_PCA = 32
PCA_FIT_MAX = 20000
LAMBDAS = np.logspace(-2, 4, 7)
SEED = 20261214


def group_names(ds: str, lid: str, tid: str, setup: str) -> list[str] | None:
    with h5py.File(W.CANON / ds / lid / f"{tid}.h5", "r") as f:
        k = f"group_{setup}"
        return [n.decode() for n in f.attrs[k]] if k in f.attrs else None


def all_trials(ds: str) -> pd.DataFrame:
    """Every (listener, trial) that appears in any fold file."""
    return pd.concat([W.load_split(ds, k) for k in range(5)])[["listener_id", "trial_id"]].drop_duplicates()


@torch.no_grad()
def extract(model_name: str, ds: str, setup: str) -> None:
    from src.models.fm_wrappers import cbramod_tokens, labram_tokens, load_cbramod, load_labram
    dev = "cuda"
    model = load_cbramod(pretrained=True, device=dev).eval() if model_name == "m2" else load_labram(dev)
    cs = CHUNK_S[model_name]
    todo = all_trials(ds)
    for k, r in enumerate(todo.itertuples(), 1):
        out = FEAT / model_name / ds / setup / r.listener_id / f"{r.trial_id}.npy"
        if out.exists():
            continue
        t = W.load_trial(ds, r.listener_id, r.trial_id, setup, "fm")
        if t is None:
            continue
        names = group_names(ds, r.listener_id, r.trial_id, setup)
        toks = []
        for s in range(0, t.n_sec, cs):
            e = min(s + cs, t.n_sec)
            x = torch.from_numpy(np.ascontiguousarray(t.x[None, :, s * 200:e * 200])).to(dev)
            if model_name == "m2":
                tok, mask = cbramod_tokens(model, x)
            else:
                tok, mask = labram_tokens(model, x, names, chunk_s=cs)
            tok = tok * mask[:, :, None, None]
            toks.append(tok[0].float().cpu().numpy().astype(np.float16))
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(".tmp.npy")
        np.save(tmp, np.concatenate(toks, axis=1))  # (C, n_sec, 200)
        tmp.replace(out)
        if k % 50 == 0:
            print(f"{model_name} {ds} {setup}: {k}/{len(todo)}", flush=True)
    print(f"{model_name} {ds} {setup}: features done", flush=True)


def load_feats(model_name, ds, setup, trials):
    out = []
    for t in trials:
        f = np.load(FEAT / model_name / ds / setup / t.listener / f"{t.trial}.npy").astype(np.float32)
        n = min(f.shape[1], t.n_sec)
        out.append(f[:, :n].transpose(1, 0, 2).reshape(n, -1))  # (n_sec, C*200)
    return out


def context(z: np.ndarray) -> np.ndarray:
    zp = np.pad(z, ((1, 1), (0, 0)))
    return np.concatenate([zp[:-2], zp[1:-1], zp[2:]], axis=1)  # (n_sec, 3 * N_PCA)


def fit_fold(model_name, ds, setup, fold, test: bool):
    parts = {p: W.load_partition(ds, fold, p, setup, "base") for p in (["train", "val"] + (["test"] if test else []))}
    feats = {p: load_feats(model_name, ds, setup, tr) for p, tr in parts.items()}
    rng = np.random.default_rng(SEED + fold)
    n_tot = sum(len(f) for f in feats["train"])
    frac = min(1.0, PCA_FIT_MAX / n_tot)
    sub = np.concatenate([f[rng.random(len(f)) < frac] for f in feats["train"]])
    mu = sub.mean(0)
    # torch, not scipy/sklearn: scipy's LAPACK DLL crashes in this env (0xc06d007f; PROJECT_STATUS pitfalls)
    torch.manual_seed(SEED)
    _, _, v = torch.pca_lowrank(torch.from_numpy(sub - mu), q=N_PCA, center=False, niter=6)
    P = v.numpy()
    del sub
    for part in feats:  # project now; the raw tokens are not kept
        feats[part] = [(f - mu) @ P for f in feats[part]]
    sd = np.concatenate(feats["train"]).std(0) + 1e-8

    def X(f):
        return context(f / sd)

    def Y(t, n):
        return t.ea[: n * 64].reshape(n, 64)

    xs = [X(f) for f in feats["train"]]
    ys = [Y(t, len(f)) for t, f in zip(parts["train"], feats["train"])]
    A = sum(x.T @ x for x in xs)
    B = sum(x.T @ y for x, y in zip(xs, ys))
    ev, V = np.linalg.eigh(A)

    def W_(lam):
        return V @ ((V.T @ B) / (ev + lam * ev.mean())[:, None])

    def recon(w, part):
        return [(X(f) @ w).reshape(-1) for f in feats[part]]

    best = max(LAMBDAS, key=lambda lam: np.mean([pearson(r, t.ea[: len(r)]) for r, t in
                                                 zip(recon(W_(lam), "val"), parts["val"])]))
    w = W_(best)
    rows = []
    for part in parts:
        if part == "train":
            continue
        for r, t in zip(recon(w, part), parts[part]):
            for win in GRID_S:
                L = win * 64
                starts = [s for s in range(0, len(r) - L + 1, L)
                          if not (t.swap_s > 0 and s / 64 < t.swap_s < (s + L) / 64)]
                if not starts:
                    continue
                rec = np.stack([r[s:s + L] for s in starts])
                cand = np.stack([np.stack([t.ea[s:s + L], t.ec[s:s + L]]) for s in starts])
                ch, _ = decide(rec, cand)
                rows += [dict(part=part, listener=t.listener, trial=t.trial, fold=fold, win_s=win, start=s,
                              correct=int(c == 0), lam=best) for s, c in zip(starts, ch)]
    return rows


def fit(model_name, ds, setup, test: bool) -> None:
    if test and not REGISTERED.exists():
        raise SystemExit("test scoring is blocked until OSF registration (D-013)")
    from scipy.stats import wilcoxon
    rows = []
    for fold in range(5):
        rows += fit_fold(model_name, ds, setup, fold, test)
        print(f"{model_name} {ds} {setup} fold {fold} done", flush=True)
    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    tag = f"{model_name}_{ds}_{setup}"
    df.to_parquet(OUT / f"{tag}{'' if test else '_val'}.parquet", index=False)
    v = df[(df.part == "val") & (df.win_s == 5)].groupby("listener").correct.mean()
    p = float(wilcoxon(v - 0.5, alternative="greater").pvalue) if len(v) > 5 else float("nan")
    acc = df[df.part == "val"].groupby(["listener", "win_s"]).correct.mean().unstack()
    res = dict(model=model_name, ds=ds, setup=setup, val_listeners=len(v), val_acc_5s=round(float(v.mean()), 4),
               kc3_p=p, kc3_pass=bool(p < 0.05), val_mean_acc={int(k): round(float(x), 4) for k, x in acc.mean().items()},
               val_median_mesd=float(np.median([mesd(list(acc.columns), list(acc.loc[l]))[0] for l in acc.index])))
    (OUT / f"{tag}_kc3.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["extract", "fit"])
    ap.add_argument("model", choices=["m1", "m2"])
    ap.add_argument("ds")
    ap.add_argument("setup")
    ap.add_argument("--test", action="store_true")
    a = ap.parse_args()
    extract(a.model, a.ds, a.setup) if a.step == "extract" else fit(a.model, a.ds, a.setup, a.test)
