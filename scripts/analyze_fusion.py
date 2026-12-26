"""Summarise the exploratory fusion analysis (src/fusion.py): per-listener test accuracy and MESD for the
Linear decoder, the frozen-CBraMod probe and their fusion, the shift control, and paired comparisons.

    python scripts/analyze_fusion.py
Output: reports/tables/fusion_summary.csv, reports/tables/fusion_perlistener.csv (printed summary).
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.evaluate import mesd  # noqa: E402

TAB = ROOT / "reports" / "tables"
SETUPS = [("dtu2020", "E-in", "b2"), ("earsaad", "E-around", "b1"), ("earsaad", "E-in", None), ("dtu2020", "S-full", None)]
GRID = (1, 2, 5, 10, 20, 30)


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for i, k in enumerate(o):
        run = max(run, (len(p) - i) * p[k])
        adj[k] = min(1.0, run)
    return adj


def per_listener(d, col):
    rows = []
    for lid, g in d.groupby("listener"):
        acc = g.groupby("win_s")[col].mean().reindex(GRID)
        m = mesd(np.array(GRID, float), acc.values)
        rows.append(dict(listener=lid, acc5=acc.loc[5], n5=int((g.win_s == 5).sum()), mesd=m[0], capped=bool(m[4])))
    return pd.DataFrame(rows).set_index("listener")


summ, per = [], []
for ds, setup, tstar in SETUPS:
    f = TAB / f"fusion_{ds}_{setup}.csv"
    if not f.exists():
        continue
    d = pd.read_csv(f)
    real, shift = d[d.cond == "real"], d[d.cond == "shift"]
    pl = {c: per_listener(real, c) for c in ("linear", "probe", "fused")}
    ctrl = per_listener(shift, "fused")
    # shift control: per-listener two-sided binomial at 5 s, Holm
    k5 = shift[shift.win_s == 5].groupby("listener").fused.agg(["sum", "size"])
    pv = [stats.binomtest(int(r["sum"]), int(r["size"]), 0.5).pvalue for _, r in k5.iterrows()]
    row = dict(dataset=ds, setup=setup, n=len(pl["fused"]),
               linear_acc5=pl["linear"].acc5.mean(), probe_acc5=pl["probe"].acc5.mean(), fused_acc5=pl["fused"].acc5.mean(),
               shift_acc5=ctrl.acc5.mean(), shift_min_holm_p=float(holm(pv).min()),
               linear_mesd_med=pl["linear"].mesd.median(), fused_mesd_med=pl["fused"].mesd.median(),
               linear_capped=int(pl["linear"].capped.sum()), fused_capped=int(pl["fused"].capped.sum()))
    a = pl["fused"].acc5 - pl["linear"].acc5
    row["acc_gain_vs_linear"] = a.mean()
    row["p_acc_fused_gt_linear"] = stats.wilcoxon(a, alternative="greater", zero_method="wilcox").pvalue if (a != 0).any() else np.nan
    dm = pl["linear"].mesd - pl["fused"].mesd  # positive favours fusion
    row["mesd_diff_med_vs_linear"] = dm.median()
    row["p_mesd_fused_lt_linear"] = stats.wilcoxon(dm, alternative="greater", zero_method="wilcox").pvalue if (dm != 0).any() else np.nan
    if tstar:
        t = pd.read_csv(TAB / f"test_perlistener_{ds}_{setup}_{tstar}.csv").set_index("listener")
        j = pl["fused"].join(t[["mesd", "acc_5"]], rsuffix="_t", how="inner")
        dt = j.mesd_t - j.mesd
        row.update(tstar=tstar, tstar_acc5=j.acc_5.mean(), tstar_mesd_med=j.mesd_t.median(), n_vs_tstar=len(j),
                   mesd_diff_med_vs_tstar=dt.median(), n_fused_faster=int((dt > 0).sum()), n_tstar_faster=int((dt < 0).sum()),
                   p_mesd_fused_lt_tstar=stats.wilcoxon(dt, alternative="greater", zero_method="wilcox").pvalue if (dt != 0).any() else np.nan)
        per.append(j.assign(dataset=ds, setup=setup))
    summ.append(row)

S = pd.DataFrame(summ)
S.to_csv(TAB / "fusion_summary.csv", index=False)
if per:
    pd.concat(per).to_csv(TAB / "fusion_perlistener.csv")
pd.set_option("display.width", 250)
print(S.T.to_string())
# pooled over the two main ear setups, versus the best task model (as in the main test)
if per:
    P = pd.concat(per)
    dt = P.mesd_t - P.mesd
    print("\nPooled main ear setups: n", len(P), "fused faster", int((dt > 0).sum()), "task faster", int((dt < 0).sum()),
          "ties", int((dt == 0).sum()), "median diff", dt.median(),
          "one-sided p (fused faster)", stats.wilcoxon(dt, alternative="greater", zero_method="wilcox").pvalue)
    al = pd.concat(per)
