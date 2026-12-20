"""Window generation on the canonical store for the trained models (PROTOCOL.md).

Two input streams:
  fm    eeg_fm, 200 Hz, microvolts / 100 (CBraMod, LaBraM); bad channels stay NaN and are masked
  base  eeg_base, 64 Hz, z-scored per trial (B2); bad channels set to 0 after z-scoring
Envelopes (both streams): env_att / env_comp at 64 Hz, z-scored per trial.

Training windows: non-overlapping 5 s. For the fm stream the start offset is redrawn every epoch
to vary the 1-s patch boundaries. Offsets are drawn in steps of 25
samples (0, 25, ..., 175) because only these fall on whole 64-Hz envelope samples (25/200 s = 8/64 s),
so EEG and envelope stay exactly aligned without resampling.
Candidates: [attended, competing] in an order randomised per window; label = index of the attended one.
Test windows: non-overlapping grid windows (evaluate.windows), never longer than the trial.
Excluded: windows crossing the AV-GC-AAD side swap; windows where > 5 % of the samples on the
valid (not all-NaN) channels are NaN. Excluded counts are returned for logging.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
CANON = ROOT / "data" / "canonical"
# EEG_SPLITS_DIR selects another split directory (S4 only: the superseded Ear-SAAD split, D-015)
SPLITS = Path(os.environ.get("EEG_SPLITS_DIR", ROOT / "data" / "splits"))
ENV_FS = 64
STREAMS = {"fm": ("eeg_fm", 200), "base": ("eeg_base", 64)}
TRAIN_WIN_S = 5
MAX_NAN_FRAC = 0.05


def zs(a: np.ndarray, axis: int = -1) -> np.ndarray:
    a = a - a.mean(axis=axis, keepdims=True)
    return a / (a.std(axis=axis, keepdims=True) + 1e-8)


def load_split(ds: str, fold: int) -> pd.DataFrame:
    return pd.read_csv(SPLITS / f"{ds}_fold{fold}.csv", dtype=str)


@dataclass
class Trial:
    listener: str
    trial: str
    x: np.ndarray  # (C, T) float32 at the stream rate
    ea: np.ndarray  # (T64,) float32
    ec: np.ndarray
    nan_t: np.ndarray  # (T,) fraction of NaN over valid channels per sample
    swap_s: float  # AV-GC-AAD side swap time, -1 if none
    meta: dict = field(default_factory=dict)

    @property
    def n_sec(self) -> int:
        return len(self.ea) // ENV_FS


def load_trial(ds: str, lid: str, tid: str, setup: str, stream: str) -> Trial | None:
    key, fs = STREAMS[stream]
    with h5py.File(CANON / ds / lid / f"{tid}.h5", "r") as f:
        g = f"group_{setup}"
        if g not in f.attrs:
            return None
        names = [n.decode() for n in f.attrs["ch_names"]]
        if setup == "EOG":  # EOG is stored apart from the EEG (64-Hz base pipeline only); EOG-only model, P3
            if stream != "base":
                return None
            x = f["eog"][()].astype(np.float32)
        else:
            x = f[key][()][[names.index(n.decode()) for n in f.attrs[g]]].astype(np.float32)
        ea, ec = f["env_att"][()].astype(np.float32), f["env_comp"][()].astype(np.float32)
        meta = {k: f.attrs[k] for k in ("hearing_status", "condition", "segment_id") if k in f.attrs}
        swap = float(f.attrs.get("side_swap_time_s", -1.0))
    n_sec = min(len(ea) // ENV_FS, x.shape[1] // fs)
    x, ea, ec = x[:, : n_sec * fs], ea[: n_sec * ENV_FS], ec[: n_sec * ENV_FS]
    valid = ~np.isnan(x).all(axis=1)
    nan_t = np.isnan(x[valid]).mean(axis=0) if valid.any() else np.ones(x.shape[1], np.float32)
    if stream == "base":
        bad = ~np.isfinite(x).all(axis=1)
        x = zs(np.nan_to_num(x))
        x[bad] = 0.0
    else:
        x[~valid] = np.nan  # whole-channel NaN -> masked in to_patches; partial NaN -> 0 there
        x = np.where(np.isnan(x) & valid[:, None], 0.0, x).astype(np.float32)
    return Trial(lid, tid, x, zs(ea), zs(ec), nan_t.astype(np.float32), swap, meta)


def load_partition(ds: str, fold: int, part: str, setup: str, stream: str) -> list[Trial]:
    if part == "val_b":  # content-disjoint validation cell (gate G1), see splits.val_b_rows
        from src.data.splits import val_b_rows
        sp = val_b_rows(ds, fold)
    elif part == "calib":  # P2 calibration cell: test listeners x half A, see splits.calib_rows
        from src.data.splits import calib_rows
        sp = calib_rows(ds, fold)
    else:
        sp = load_split(ds, fold)
        sp = sp[sp.partition == part]
    out = [load_trial(ds, r.listener_id, r.trial_id, setup, stream) for r in sp.itertuples()]
    return [t for t in out if t is not None]


def _ok(t: Trial, s0: float, s1: float, fs: int) -> tuple[bool, str]:
    if t.swap_s > 0 and s0 < t.swap_s < s1:
        return False, "swap"
    if t.nan_t[int(s0 * fs): int(s1 * fs)].mean() > MAX_NAN_FRAC:
        return False, "nan"
    return True, ""


def window_index(trials: list[Trial], stream: str, win_s: float, offset_env: int = 0):
    """List of (trial_idx, env_start) for non-overlapping windows; plus excluded counts."""
    fs = STREAMS[stream][1]
    L = int(round(win_s * ENV_FS))
    idx, excl = [], {"swap": 0, "nan": 0}
    for i, t in enumerate(trials):
        for s in range(offset_env, len(t.ea) - L + 1, L):
            ok, why = _ok(t, s / ENV_FS, (s + L) / ENV_FS, fs)
            if ok:
                idx.append((i, s))
            else:
                excl[why] += 1
    return idx, excl


def train_epoch_index(trials: list[Trial], stream: str, rng: np.random.Generator):
    """5-s training windows for one epoch: per-trial random offset (fm), shuffled order."""
    idx = []
    for i, t in enumerate(trials):
        off = 8 * int(rng.integers(8)) if stream == "fm" else 0  # steps of 8 env = 25 fm samples
        sub, _ = window_index([t], stream, TRAIN_WIN_S, off)
        idx += [(i, s) for _, s in sub]
    rng.shuffle(idx)
    return idx


def batch(trials: list[Trial], idx: list[tuple[int, int]], stream: str, win_s: float,
          rng: np.random.Generator | None, neg: str = "competing"):
    """Stack windows -> x (B, C, T), cands (B, 2, T64), label (B,). rng None keeps attended first.

    neg="competing": the second candidate is the competing talker (the AAD decision; used for scoring).
    neg="shifted": the second candidate is a non-overlapping segment of the same attended stream
    (match-mismatch training, D-016). Both candidates then share talker and recording, so stream-level
    texture cannot separate them; in DTU 2020 the masker material alone predicts the label (envelope-only
    control 0.65-0.73 at 5 s).
    """
    fs = STREAMS[stream][1]
    L = int(round(win_s * ENV_FS))
    Lx = int(round(win_s * fs))
    xs, cs, ys = [], [], []
    for i, s in idx:
        t = trials[i]
        sx = s * fs // ENV_FS
        xs.append(t.x[:, sx: sx + Lx])
        if neg == "shifted":
            T = len(t.ea)
            far = [v for v in range(0, T - L + 1) if abs(v - s) >= L]
            s2 = far[int(rng.integers(len(far)))] if far else (s + T // 2) % max(T - L, 1)
            c = np.stack([t.ea[s: s + L], t.ea[s2: s2 + L]])
        else:
            c = np.stack([t.ea[s: s + L], t.ec[s: s + L]])
        flip = bool(rng.integers(2)) if rng is not None else False
        cs.append(c[::-1] if flip else c)
        ys.append(1 if flip else 0)
    return np.stack(xs), np.ascontiguousarray(np.stack(cs)), np.array(ys, dtype=np.int64)
