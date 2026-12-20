"""P1 sensitivity analysis (post hoc, descriptive; requested by internal mock review, N5).

Recomputes the pooled primary comparison (M2-adapt vs T*, per-listener MESD, ear-EEG setups) under:
  - the registered zero handling (wilcox: tied pairs dropped), reporting the number of ties;
  - Pratt and zsplit zero handling;
  - a two-sided sign test on untied pairs;
  - MESD caps of 300 s and 1200 s instead of 600 s (recomputed from the per-listener accuracy grid).
Reads reports/tables/test_perlistener_*.csv; writes reports/P1_sensitivity.md. No model is run.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.evaluate import GRID_S, mesd  # noqa: E402

SETUPS = [("dtu2020", "E-in"), ("earsaad", "E-around")]
TSTAR = json.loads((ROOT / "configs" / "tstar.json").read_text())


def load(ds, setup, model):
    return pd.read_csv(ROOT / "reports" / "tables" / f"test_perlistener_{ds}_{setup}_{model}.csv").set_index("listener")


def mesd_with_cap(df, cap):
    out = []
    for _, r in df.iterrows():
        tau = [w for w in GRID_S if f"acc_{w}" in df and np.isfinite(r[f"acc_{w}"])]
        out.append(mesd(tau, [r[f"acc_{w}"] for w in tau], cap=cap)[0])
    return np.array(out)


def run(cap=None):
    d_all, capped_both = [], 0
    for ds, setup in SETUPS:
        m2, ts = load(ds, setup, "m2"), load(ds, setup, TSTAR[f"{ds}_{setup}"])
        common = m2.index.intersection(ts.index)
        m2, ts = m2.loc[common], ts.loc[common]
        if cap is None:
            a, b = m2["mesd"].to_numpy(), ts["mesd"].to_numpy()
            capped_both += int((m2["capped"] & ts["capped"]).sum())
        else:
            a, b = mesd_with_cap(m2, cap), mesd_with_cap(ts, cap)
        d_all.append(b - a)  # > 0 favours M2-adapt (registered sign convention)
    return np.concatenate(d_all), capped_both


lines = ["# P1 sensitivity (post hoc, descriptive)", "",
         "d = MESD(T*) - MESD(M2-adapt); positive favours M2-adapt. One-sided alternative: d > 0.", ""]
d, cb = run()
nz = d[d != 0]
lines += [f"Registered cap 600 s: n = {len(d)}, pairs capped under both models = {cb}, zero differences = {int((d == 0).sum())}, "
          f"informative pairs = {len(nz)} (favour M2-adapt {int((nz > 0).sum())}, favour T* {int((nz < 0).sum())}), "
          f"median d = {np.median(d):.1f} s", ""]
lines.append("| Analysis | statistic | p (one-sided, d > 0) |")
lines.append("|---|---|---|")
for zm in ("wilcox", "pratt", "zsplit"):
    w = stats.wilcoxon(d, alternative="greater", zero_method=zm)
    lines.append(f"| Wilcoxon, zero_method={zm} | W = {w.statistic:.1f} | {w.pvalue:.4f} |")
sign = stats.binomtest(int((nz > 0).sum()), len(nz), 0.5, alternative="greater")
lines.append(f"| Sign test on informative pairs | {int((nz > 0).sum())}/{len(nz)} | {sign.pvalue:.4f} |")
for cap in (300.0, 1200.0):
    dc, _ = run(cap)
    w = stats.wilcoxon(dc, alternative="greater", zero_method="wilcox")
    lines.append(f"| Cap {cap:.0f} s, Wilcoxon (wilcox) | W = {w.statistic:.1f}; zeros {int((dc == 0).sum())}; median d {np.median(dc):.1f} s | {w.pvalue:.4f} |")
out = "\n".join(lines) + "\n"
(ROOT / "reports" / "P1_sensitivity.md").write_text(out, encoding="utf-8")
print(out)
