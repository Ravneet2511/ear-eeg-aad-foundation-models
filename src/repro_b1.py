"""KC1: reproduce linear (B1) AAD accuracies under each source paper's own protocol
(participant-specific, trial-held-out cross-validation). CPU only.

    python -m src.repro_b1 dtu2018
Writes reports/tables/kc1_b1_<dataset>.csv (accuracy per listener x window length, + MESD).
Per-fold lambda by inner 5-fold CV on training trials (eigendecomposition: one eigh per inner fit).
"""
from __future__ import annotations

import io
import re
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.io as sio
from scipy import signal

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.evaluate import mesd, pearson  # noqa: E402
from src.models.b1_linear import LAMBDAS, N_LAGS, lag_matrix, zscore_trial  # noqa: E402

FS = 64
GRID = (1, 2, 5, 10, 20, 30, 50, 60)  # 60 s: Ear-SAAD published operating point
SOS = signal.butter(4, [1, 9], btype="band", fs=FS, output="sos")


def prep(eeg: np.ndarray) -> np.ndarray:
    """(C, T) -> 1-9 Hz zero-phase, z-scored per trial."""
    return zscore_trial(signal.sosfiltfilt(SOS, eeg, axis=-1))


def prep_env(e: np.ndarray) -> np.ndarray:
    e = signal.sosfiltfilt(SOS, e)
    return (e - e.mean()) / (e.std() + 1e-12)


def trials_dtu2018(sub: str):
    z = zipfile.ZipFile(ROOT / "data" / "raw" / "dtu2018" / "DATA_preproc.zip")
    d = sio.loadmat(io.BytesIO(z.read(f"{sub}_data_preproc.mat")), simplify_cells=True)["data"]
    out = []
    for i in range(len(d["eeg"])):
        x = np.asarray(d["eeg"][i], float).T[:64]  # 64 EEG (EXG1/2 mastoids dropped)
        out.append((prep(x), prep_env(np.asarray(d["wavA"][i], float)),
                    prep_env(np.asarray(d["wavB"][i], float))))
    return out


_KUL_ENV: dict = {}


def kul_env(name: str) -> np.ndarray:
    """Envelope (64 Hz) of a KUL *_dry.wav, cached in data/cache/kul_env.npz."""
    if not _KUL_ENV:
        cache = ROOT / "data" / "cache" / "kul_env.npz"
        if cache.exists():
            _KUL_ENV.update(dict(np.load(cache)))
        else:
            from scipy.io import wavfile

            from src.data.envelopes import envelope
            z = zipfile.ZipFile(ROOT / "data" / "raw" / "kul" / "stimuli.zip")
            for n in z.namelist():
                if n.endswith("_dry.wav"):
                    fs, y = wavfile.read(io.BytesIO(z.read(n)))
                    _KUL_ENV[Path(n).name] = envelope(y.astype(np.float64), fs)
            cache.parent.mkdir(parents=True, exist_ok=True)
            tmp = cache.with_suffix(".tmp.npz")
            np.savez(tmp, **_KUL_ENV)
            tmp.replace(cache)
    return _KUL_ENV[name]


def kul_raw(sub: str):
    """Raw KUL trials, cached as npz so the KC1 run needs no h5py (v7.3 .mat files)."""
    cache = ROOT / "data" / "cache" / "kul" / f"{sub}.npz"
    if cache.exists():
        d = np.load(cache)
        n = int(d["n"])
        return [(d[f"x{i}"], str(d[f"att{i}"]), str(d[f"comp{i}"])) for i in range(n)]
    import h5py

    f = h5py.File(ROOT / "data" / "raw" / "kul" / f"{sub}.mat", "r")
    txt = lambda ds: "".join(map(chr, ds[()].flatten()))  # noqa: E731
    out = []
    for ref in f["trials"][()].flatten():
        r = f[ref]
        x = r["RawData"]["EegData"][()]  # 128 Hz
        x = x if x.shape[0] == 64 else x.T
        stims = [txt(f[s]) for s in r["stimuli"][()].flatten()]
        att_track = int(r["attended_track"][()].item())
        dry = [Path(s.replace("_hrtf", "_dry")).name for s in stims]
        att = [s for s in dry if f"track{att_track}" in s][0]
        comp = [s for s in dry if s != att][0]
        out.append((x.astype(np.float32), att, comp))
    cache.parent.mkdir(parents=True, exist_ok=True)
    kw = {"n": len(out)}
    for i, (x, a, c) in enumerate(out):
        kw.update({f"x{i}": x, f"att{i}": a, f"comp{i}": c})
    tmp = cache.with_suffix(".tmp.npz")
    np.savez(tmp, **kw)
    tmp.replace(cache)  # atomic: a kill mid-write never leaves a truncated cache
    return out


def trials_kul(sub: str):
    out = []
    for x, att, comp in kul_raw(sub):
        x = signal.resample_poly(x.astype(np.float64), 1, 2, axis=-1)  # 128 -> 64 Hz
        ea, ec = kul_env(att), kul_env(comp)
        n = min(x.shape[1], len(ea), len(ec))
        out.append((prep(x[:, :n]), prep_env(ea[:n]), prep_env(ec[:n])))
    return out


EARSAAD_GROUP = {"scalp": "S-full", "around_ear": "E-around", "in_ear": "E-in"}


def trials_earsaad(sub: str, setup: str):
    """Canonical Ear-SAAD (64 Hz baseline stream, CAR per setup, EOG-regressed scalp); bad channels -> 0."""
    import h5py

    out = []
    for p in sorted((ROOT / "data" / "canonical" / "earsaad" / sub).glob("trial*.h5")):
        if p.name.endswith(".tmp.h5"):
            continue
        with h5py.File(p, "r") as f:
            names = [n.decode() for n in f.attrs["ch_names"]]
            grp = [n.decode() for n in f.attrs[f"group_{EARSAAD_GROUP[setup]}"]]
            x = f["eeg_base"][()][[names.index(n) for n in grp]].astype(np.float64)
            ea, ec = f["env_att"][()], f["env_comp"][()]
        bad = ~np.isfinite(x).all(axis=1)
        x = prep(np.nan_to_num(x))
        x[bad] = 0.0
        out.append((x, prep_env(ea), prep_env(ec)))
    return out


def fit_eig(cxx, cxy):
    """cxx, cxy: lists of per-trial covariances (precomputed once)."""
    rxx = np.sum(cxx, axis=0)
    rxy = np.sum(cxy, axis=0)
    w, v = np.linalg.eigh(rxx)
    return w, v, v.T @ rxy, np.trace(rxx) / rxx.shape[0]


def solve(eig, lam):
    w, v, b, s = eig
    return v @ (b / (w + lam * s))


def choose_lambda(idx, xs, ys, cxx, cxy, k=5):
    folds = np.array_split(np.asarray(idx), k)
    score = np.zeros(len(LAMBDAS))
    for f in folds:
        tr = [i for i in idx if i not in set(f)]
        eig = fit_eig([cxx[i] for i in tr], [cxy[i] for i in tr])
        for j, lam in enumerate(LAMBDAS):
            d = solve(eig, lam)
            score[j] += np.mean([pearson(xs[i] @ d, ys[i]) for i in f])
    return LAMBDAS[int(np.argmax(score))]


def cv_subject(trials, n_outer=10):
    xs = [lag_matrix(e, N_LAGS) for e, _, _ in trials]
    att = [a for _, a, _ in trials]
    unatt = [u for _, _, u in trials]
    n = len(trials)
    cxx = np.stack([x.T @ x for x in xs])
    cxy = np.stack([x.T @ a for x, a in zip(xs, att)])
    recs = []
    for f in np.array_split(np.arange(n), n_outer):
        tr = [i for i in range(n) if i not in set(f)]
        lam = choose_lambda(tr, xs, att, cxx, cxy)
        d = solve(fit_eig([cxx[i] for i in tr], [cxy[i] for i in tr]), lam)
        for i in f:
            rec = xs[i] @ d
            T = len(rec)
            for w in GRID:
                L = w * FS
                for s in range(0, T - L + 1, L):
                    ra = pearson(rec[s:s + L], att[i][s:s + L])
                    ru = pearson(rec[s:s + L], unatt[i][s:s + L])
                    recs.append({"trial": i, "win_s": w, "correct": int(ra > ru), "lambda": lam})
    return pd.DataFrame(recs)


def main(dataset: str) -> None:
    out = ROOT / "reports" / "tables" / f"kc1_b1_{dataset}.csv"
    done = pd.read_csv(out) if out.exists() else pd.DataFrame()
    ears = [f"sub-{i:02d}" for i in range(1, 16)]
    subs = {"dtu2018": [f"S{i}" for i in range(1, 19)], "kul": [f"S{i}" for i in range(1, 17)]}.get(dataset, ears)
    loaders = {"dtu2018": trials_dtu2018, "kul": trials_kul}
    for setup in EARSAAD_GROUP:
        loaders[f"earsaad_{setup}"] = lambda s, g=setup: trials_earsaad(s, g)
    loader = loaders[dataset]
    n_outer = 6 if dataset.startswith("earsaad") else 10  # Ear-SAAD: leave-one-trial-out (6 x 600 s)
    rows = [] if done.empty else done.to_dict("records")
    pending = [s for s in subs if done.empty or s not in set(done.listener)]  # resumable
    ears_ready = lambda s: any(re.search(rf"^sub {int(s[4:])} 6 trials", p.read_text(errors="ignore"), re.M)  # noqa: E731
                               for p in (ROOT / "logs").glob("canon_earsaad*.log"))
    ready = {"kul": lambda s: (ROOT / "data" / "cache" / "kul" / f"{s}.npz").exists()}.get(
        dataset, ears_ready if dataset.startswith("earsaad") else (lambda s: True))
    while pending:
        s = next((s for s in pending if ready(s)), None)
        if s is None:  # KUL: wait for the h5py cache job to convert the next download
            time.sleep(30)
            continue
        pending.remove(s)
        r = cv_subject(loader(s), n_outer=n_outer)
        acc = r.groupby("win_s").correct.agg(["mean", "count"])
        m = mesd([w for w in GRID if w <= 50], [acc.loc[w, "mean"] for w in GRID if w <= 50])[0]
        for w, (a, c) in acc.iterrows():
            rows.append({"listener": s, "win_s": w, "acc": a, "n_windows": c, "mesd_s": m})
        pd.DataFrame(rows).to_csv(out, index=False)
        print(s, {int(w): round(a, 3) for w, a in acc["mean"].items()}, "MESD", round(m, 1), flush=True)
    df = pd.DataFrame(rows)
    print("MEAN acc per window:", df.groupby("win_s").acc.mean().round(4).to_dict(), flush=True)
    print("MEDIAN MESD:", round(df.drop_duplicates("listener").mesd_s.median(), 2), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
