"""Two preprocessing pipelines and the canonical HDF5 writer (PROTOCOL.md).

Input to both pipelines: EEG in microvolts, shape (C, T), already re-referenced by the loader,
bad channels set to NaN. Filters are zero-phase FIR (mne.filter.filter_data), identical per trial.
"""
from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
from mne.filter import filter_data, resample

FM_BAND, FM_FS, FM_SCALE = (0.5, 40.0), 200, 100.0
BASE_BAND, BASE_FS = (0.5, 32.0), 64


def _filt_resample(x: np.ndarray, fs: float, band: tuple[float, float], fs_out: int) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    bad = ~np.isfinite(x).all(axis=1)
    y = np.zeros_like(x)
    if (~bad).any():
        y[~bad] = filter_data(x[~bad], fs, band[0], band[1], method="fir", phase="zero",
                              fir_design="firwin", verbose="error")
    y = resample(y, up=fs_out, down=fs, npad="auto", verbose="error") if fs != fs_out else y
    y[bad] = np.nan
    return y


def fm_pipeline(x_uv: np.ndarray, fs: float) -> np.ndarray:
    """0.5-40 Hz, 200 Hz, divided by 100 (CBraMod/LaBraM convention), float16 on disk."""
    return (_filt_resample(x_uv, fs, FM_BAND, FM_FS) / FM_SCALE).astype(np.float16)


def base_pipeline(x_uv: np.ndarray, fs: float) -> np.ndarray:
    """0.5-32 Hz, 64 Hz, float32, not z-scored (B1 applies 1-9 Hz and z-scoring on the fly)."""
    return _filt_resample(x_uv, fs, BASE_BAND, BASE_FS).astype(np.float32)


def common_average(x: np.ndarray, idx: list[int]) -> np.ndarray:
    """CAR over the given channel rows, ignoring NaN (bad) channels."""
    x = x.copy()
    x[idx] -= np.nanmean(x[idx], axis=0, keepdims=True)
    return x


def regress_out(eeg: np.ndarray, eog: np.ndarray) -> np.ndarray:
    """Least-squares EOG regression (per trial), as in the Ear-SAAD reference script."""
    good = np.isfinite(eeg).all(axis=1)
    out = eeg.copy()
    b = np.linalg.lstsq(eog.T, eeg[good].T, rcond=None)[0]
    out[good] = eeg[good] - (eog.T @ b).T
    return out


def write_canonical(path: Path, *, eeg_fm, eeg_base, eog, fs_native, ch_names, ch_groups,
                    env_att, env_comp, meta: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    n64 = min(eeg_base.shape[1], len(env_att), len(env_comp))
    tmp = path.with_suffix(".tmp.h5")
    with h5py.File(tmp, "w") as f:
        if eeg_fm is not None:
            n200 = n64 * FM_FS // BASE_FS
            f.create_dataset("eeg_fm", data=eeg_fm[:, :n200], compression="gzip", compression_opts=4)
        f.create_dataset("eeg_base", data=eeg_base[:, :n64], compression="gzip", compression_opts=4)
        f.create_dataset("eog", data=(eog[:, :n64] if eog is not None else np.zeros((0, n64), np.float32)))
        f.create_dataset("env_att", data=np.asarray(env_att[:n64], np.float32))
        f.create_dataset("env_comp", data=np.asarray(env_comp[:n64], np.float32))
        f.attrs["fs_native"] = float(fs_native)
        f.attrs["ch_names"] = np.array(ch_names, dtype="S")
        for g, names in ch_groups.items():
            f.attrs[f"group_{g}"] = np.array(names, dtype="S")
        for k, v in meta.items():
            f.attrs[k] = "" if v is None else v
    tmp.replace(path)  # atomic: a stopped job never leaves a half-written trial file
