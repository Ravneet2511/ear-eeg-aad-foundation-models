"""Decisions, accuracy grid, MESD and calibration (PROTOCOL.md).

MESD follows Geirnaert, Francart & Bertrand (2020), IEEE TNSRE 28(1):307-317: the performance
curve is linearly interpolated on 1000 points; for each point the optimal number of states N of
the gain-control Markov chain is the smallest N >= N_min whose P0-confidence lower state lies at or
above comfort level c; the expected switch duration is the mean transit time to the target state
k = ceil(c (N - 1) + 1); MESD is its minimum over window lengths. Defaults N_min = 5, P0 = 0.8,
c = 0.65. Implemented from the paper's equations; checked against the values reported in the
authors' toolbox demo (tests/test_mesd.py).
"""
from __future__ import annotations

import numpy as np

GRID_S = (1, 2, 5, 10, 20, 30)
MESD_CAP_S = 600.0  # fixed before OSF registration (D-014); applied identically to every model


# --------------------------------------------------------------------- decisions
def pearson(a: np.ndarray, b: np.ndarray, axis: int = -1) -> np.ndarray:
    a = a - a.mean(axis=axis, keepdims=True)
    b = b - b.mean(axis=axis, keepdims=True)
    den = np.sqrt((a * a).sum(axis=axis) * (b * b).sum(axis=axis)) + 1e-12
    return (a * b).sum(axis=axis) / den


def decide(recon: np.ndarray, cand: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """recon (W, T), cand (W, 2, T) -> (choice (W,), correlations (W, 2))."""
    r = pearson(recon[:, None, :], cand, axis=-1)
    return r.argmax(axis=1), r


def windows(n: int, fs: int, win_s: float) -> list[tuple[int, int]]:
    """Non-overlapping windows of win_s seconds within n samples (no window longer than the trial)."""
    L = int(round(win_s * fs))
    return [(s, s + L) for s in range(0, n - L + 1, L)]


def accuracy_grid(records: list[dict], grid=GRID_S) -> dict:
    """records: per window {listener, win_s, correct}. Returns {listener: {win_s: (acc, n)}}."""
    out: dict = {}
    for r in records:
        d = out.setdefault(r["listener"], {}).setdefault(r["win_s"], [0, 0])
        d[0] += int(r["correct"])
        d[1] += 1
    return {l: {w: (c / n, n) for w, (c, n) in v.items() if w in grid} for l, v in out.items()}


# --------------------------------------------------------------------- MESD
def _n_opt(p: float, n_min: int, p0: float, c: float) -> float:
    if p <= 0.5:
        return np.inf
    r = p / (1 - p)
    n = n_min
    kbar = np.floor(np.log(r ** n * (1 - p0) + p0) / np.log(r) + 1)
    while (kbar - 1) / (n - 1) < c:
        n += 1
        kbar = np.floor(np.log(r ** n * (1 - p0) + p0) / np.log(r) + 1)
    return n


def _esd(tau: float, p: float, n: float, c: float) -> float:
    r = p / (1 - p)
    k = int(np.ceil(c * (n - 1) + 1))
    if k == 1:
        return 0.0
    s = 0.0
    for i in range(1, k):
        h = (k - i) / (2 * p - 1) + p * (r ** (-k) - r ** (-i)) / (2 * p - 1) ** 2  # mean hitting time
        s += r ** (-i) * h
    return tau * (r ** (k + 1) - r ** k) / (r ** k - r) * s


def mesd(tau, p, n_min: int = 5, p0: float = 0.8, c: float = 0.65, cap: float | None = MESD_CAP_S):
    """Return (mesd_s, n_opt, tau_opt, p_opt, capped). Points with p <= 0.5 are dropped.

    Undefined MESD (fewer than two points above chance) returns the cap with capped=True;
    if no cap is configured it returns nan.
    """
    tau, p = np.asarray(tau, float), np.asarray(p, float)
    keep = p > 0.5
    tau, p = tau[keep], np.minimum(p[keep], 1 - 1e-6)  # p = 1 would divide by zero in the chain model
    if len(tau) < 2:
        return (cap if cap is not None else np.nan), np.nan, np.nan, np.nan, True
    order = np.argsort(tau)
    tau, p = tau[order], p[order]
    t_ip = np.linspace(tau[0], tau[-1], 1000)
    p_ip = np.interp(t_ip, tau, p)
    best = (np.inf, None, None, None)
    for t, q in zip(t_ip, p_ip):
        n = _n_opt(q, n_min, p0, c)
        e = _esd(t, q, n, c)
        if e < best[0]:
            best = (e, n, t, q)
    m = best[0]
    capped = False
    if cap is not None and (not np.isfinite(m) or m > cap):
        m, capped = cap, True
    return m, best[1], best[2], best[3], capped


# --------------------------------------------------------------------- calibration
def ece(prob_correct: np.ndarray, correct: np.ndarray, bins: int = 10) -> float:
    """Expected calibration error with equal-width bins on the predicted-class probability."""
    prob_correct, correct = np.asarray(prob_correct, float), np.asarray(correct, float)
    edges = np.linspace(0.5, 1.0, bins + 1)  # two-class: max probability lies in [0.5, 1]
    idx = np.clip(np.digitize(prob_correct, edges) - 1, 0, bins - 1)
    e = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            e += m.mean() * abs(prob_correct[m].mean() - correct[m].mean())
    return float(e)
