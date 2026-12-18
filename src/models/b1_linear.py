"""B1: linear backward (stimulus-reconstruction) decoder (PROTOCOL.md).

EEG at t .. t + 400 ms (26 lags at 64 Hz) reconstructs the envelope at t. Ridge solution from
covariances accumulated over training trials (listener-independent: one decoder per fold).
lambda chosen on validation listeners from 7 log-spaced values 1e-2 .. 1e4, scaled by the mean
eigenvalue of the covariance (so the grid is unit-free).
Input per trial: EEG (C, T) at 64 Hz, already 1-9 Hz filtered and z-scored; envelope (T,).
Bad (NaN) channels are zero after z-scoring (masked).
"""
from __future__ import annotations

import numpy as np

FS = 64
N_LAGS = 26  # 0..400 ms at 64 Hz -> 0..25 samples
LAMBDAS = np.logspace(-2, 4, 7)


def lag_matrix(eeg: np.ndarray, n_lags: int = N_LAGS) -> np.ndarray:
    """(C, T) -> (T, C * n_lags); row t holds eeg[:, t + l] for l = 0..n_lags-1 (zero-padded at the end)."""
    c, t = eeg.shape
    x = np.zeros((t, c * n_lags), dtype=np.float64)
    for l in range(n_lags):
        x[: t - l, l * c:(l + 1) * c] = eeg[:, l:].T
    return x


class BackwardDecoder:
    def __init__(self, n_lags: int = N_LAGS):
        self.n_lags = n_lags
        self.rxx = None
        self.rxy = None
        self.w = None

    def accumulate(self, eeg: np.ndarray, env: np.ndarray) -> None:
        x = lag_matrix(np.nan_to_num(eeg), self.n_lags)
        y = env.astype(np.float64)
        if self.rxx is None:
            self.rxx = np.zeros((x.shape[1], x.shape[1]))
            self.rxy = np.zeros(x.shape[1])
        self.rxx += x.T @ x
        self.rxy += x.T @ y

    def solve(self, lam: float) -> np.ndarray:
        d = self.rxx.shape[0]
        scale = np.trace(self.rxx) / d
        return np.linalg.solve(self.rxx + lam * scale * np.eye(d), self.rxy)

    def fit(self, lam: float) -> "BackwardDecoder":
        self.w = self.solve(lam)
        return self

    def reconstruct(self, eeg: np.ndarray, w: np.ndarray | None = None) -> np.ndarray:
        return lag_matrix(np.nan_to_num(eeg), self.n_lags) @ (self.w if w is None else w)

    def forward_pattern(self, cov_x: np.ndarray) -> np.ndarray:
        """Haufe et al. (2014) activation pattern: A = Cov(X) w / var(w^T x) (X4)."""
        a = cov_x @ self.w
        return a / (self.w @ cov_x @ self.w + 1e-12)


def zscore_trial(x: np.ndarray) -> np.ndarray:
    """Per-recording z-score (label-free); NaN (bad) channels become 0."""
    mu = np.nanmean(x, axis=-1, keepdims=True)
    sd = np.nanstd(x, axis=-1, keepdims=True) + 1e-12
    return np.nan_to_num((x - mu) / sd)
