"""Statistics (PROTOCOL.md). Listener = unit of analysis;
seeds are averaged per listener before any test."""
from __future__ import annotations

import numpy as np
from scipy import stats

N_BOOT = 10_000
SEED = 20261214


def rank_biserial(d: np.ndarray) -> float:
    """Matched-pairs rank-biserial correlation (Kerby 2014): (R+ - R-) / (R+ + R-), zeros dropped."""
    d = np.asarray(d, float)
    d = d[d != 0]
    if d.size == 0:
        return 0.0
    r = stats.rankdata(np.abs(d))
    rp, rm = r[d > 0].sum(), r[d < 0].sum()
    return float((rp - rm) / (rp + rm))


def bootstrap_ci(x: np.ndarray, stat=np.median, n: int = N_BOOT, level: float = 0.95, seed: int = SEED):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    bs = stat(x[rng.integers(0, len(x), (n, len(x)))], axis=1)
    a = (1 - level) / 2
    return float(np.quantile(bs, a)), float(np.quantile(bs, 1 - a))


def primary(mesd_ft: np.ndarray, mesd_b2: np.ndarray) -> dict:
    """P1: one-sided Wilcoxon signed-rank that the adapted foundation model has lower MESD than the
    strongest task model T* (paired by listener). Arguments: per-listener MESD of the model and of T*."""
    d = np.asarray(mesd_b2, float) - np.asarray(mesd_ft, float)  # > 0 favours the foundation model
    w = stats.wilcoxon(d, alternative="greater", zero_method="wilcox")
    return {"n": int(len(d)), "W": float(w.statistic), "p": float(w.pvalue),
            "median_diff_s": float(np.median(d)), "ci95": bootstrap_ci(d),
            "r_rb": rank_biserial(d)}


def paired(a: np.ndarray, b: np.ndarray, alternative: str = "two-sided") -> dict:
    d = np.asarray(a, float) - np.asarray(b, float)
    w = stats.wilcoxon(d, alternative=alternative, zero_method="wilcox")
    return {"n": int(len(d)), "W": float(w.statistic), "p": float(w.pvalue),
            "median_diff": float(np.median(d)), "ci95": bootstrap_ci(d), "r_rb": rank_biserial(d)}


def holm(pvals: dict[str, float]) -> dict[str, float]:
    """Holm step-down adjusted p-values within one family."""
    keys = sorted(pvals, key=pvals.get)
    m = len(keys)
    out, running = {}, 0.0
    for i, k in enumerate(keys):
        running = max(running, min(1.0, (m - i) * pvals[k]))
        out[k] = running
    return out


def tost(d: np.ndarray, margin: float) -> dict:
    """Wilcoxon-based TOST for equivalence of paired differences d within (-margin, +margin)."""
    d = np.asarray(d, float)
    p_lo = stats.wilcoxon(d + margin, alternative="greater").pvalue
    p_hi = stats.wilcoxon(d - margin, alternative="less").pvalue
    return {"p_lower": float(p_lo), "p_upper": float(p_hi), "p": float(max(p_lo, p_hi)),
            "margin": margin, "median": float(np.median(d))}


def tost_one_sample(x: np.ndarray, center: float, margin: float) -> dict:
    """Equivalence of a one-sample location (e.g. accuracy vs 0.5 within +-0.05)."""
    return tost(np.asarray(x, float) - center, margin)


def null_check(correct: np.ndarray, total: np.ndarray, alpha: float = 0.05) -> dict:
    """Per-listener two-sided binomial test of chance (0.5), Holm-corrected. Pass = no listener significant."""
    ps = {i: stats.binomtest(int(c), int(n), 0.5).pvalue for i, (c, n) in enumerate(zip(correct, total))}
    adj = holm(ps)
    return {"pass": all(v >= alpha for v in adj.values()), "min_p_adj": min(adj.values()), "p_adj": adj}


def mixed_h4(df):
    """P4: MESD ~ model * group + pta, random intercept per listener. df columns: mesd, model, group, pta, listener.
    Returns the model x group interaction estimate with 95% CI."""
    import statsmodels.formula.api as smf

    fit = smf.mixedlm("mesd ~ C(model) * C(group) + pta", df, groups=df["listener"]).fit(reml=True)
    term = [t for t in fit.params.index if ":" in t]
    lo, hi = fit.conf_int().loc[term[0]]
    return {"term": term[0], "estimate": float(fit.params[term[0]]), "ci95": (float(lo), float(hi)),
            "p": float(fit.pvalues[term[0]])}


def min_detectable_dz(n: int, alpha: float = 0.05, power: float = 0.8, sided: int = 2) -> float:
    """Smallest paired dz detectable with the noncentral t (PROTOCOL.md)."""
    from scipy.optimize import brentq

    df = n - 1
    tc = stats.t.ppf(1 - alpha / sided, df)
    f = lambda dz: 1 - stats.nct.cdf(tc, df, dz * np.sqrt(n)) - power  # noqa: E731
    return float(brentq(f, 1e-3, 5))
