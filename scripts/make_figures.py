"""Paper figures from the result tables. Each figure is skipped if its table is missing.

    python scripts/make_figures.py
Output: paper/figures/fig*.pdf
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
TAB = ROOT / "reports" / "tables"
FIG = ROOT / "paper" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 9, "font.family": "serif", "axes.spines.top": False, "axes.spines.right": False})
COL = {"b1": "#4C72B0", "b2": "#55A868", "m2": "#C44E52", "a1": "#8172B2", "m2_envonly": "#C44E52"}
LAB = {"b1": "Linear", "b2": "CNN", "m2": "CBraMod-FT", "a1": "CBraMod-Rand",
       "m2_envonly": "CBraMod-FT, no-EEG control"}
SETUP = {"S-full": "full scalp", "S-ear": "scalp near ear", "E-around": "around ear", "E-in": "in ear"}
SETUP2 = {"S-full": "full scalp", "S-ear": "scalp\nnear ear", "E-around": "around ear", "E-in": "in ear"}
MODEL = {"B2": "CNN", "M2": "CBraMod-FT"}
VARIANT = {"competing negatives": "Shortcut: target vs masker texture",
           "superseded Ear-SAAD split": "Shortcut: fixed talker roles"}


def fig1():
    f = TAB / "test_S2_accuracy.csv"
    if not f.exists():
        return
    d = pd.read_csv(f)
    order = [("dtu2020", "S-full"), ("dtu2020", "S-ear"), ("dtu2020", "E-in"), ("earsaad", "S-full"),
             ("earsaad", "S-ear"), ("earsaad", "E-around"), ("earsaad", "E-in")]
    fig, ax = plt.subplots(figsize=(6.8, 2.8))
    x = np.arange(len(order))
    w = 0.16
    for k, m in enumerate(["b1", "b2", "m2", "a1", "m2_envonly"]):
        ys = [d[(d.dataset == ds) & (d.setup == s) & (d.model == m)].acc_5s.squeeze() if
              len(d[(d.dataset == ds) & (d.setup == s) & (d.model == m)]) else np.nan for ds, s in order]
        ax.bar(x + (k - 2) * w, ys, w, color=COL[m], label=LAB[m], hatch="///" if m == "m2_envonly" else None,
               alpha=0.45 if m == "m2_envonly" else 1.0, edgecolor="white" if m != "m2_envonly" else COL[m], lw=0.3)
    ax.axhline(0.5, color="k", lw=0.8, ls="--")
    ax.set_xticks(x, [("DTU 2020" if ds == "dtu2020" else "Ear-SAAD") + "\n" + SETUP2[s] for ds, s in order], fontsize=8)
    ax.set_ylim(0.4, 0.75)
    ax.set_ylabel("Accuracy at 5 s (test)")
    ax.legend(ncol=5, fontsize=6.5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.15))
    fig.tight_layout()
    fig.savefig(FIG / "fig1_accuracy_by_setup.pdf")
    fig.savefig(FIG / "fig1_accuracy_by_setup.png", dpi=110)


def fig2():
    f = TAB / "extra_S4.csv"
    if not f.exists():
        return
    d = pd.read_csv(f)
    d["label"] = d.ds.map({"dtu2020": "DTU 2020", "earsaad": "Ear-SAAD"}) + "\n" + d.setup.map(SETUP) + "\n" + d.model.map(MODEL)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.3), sharey=True, gridspec_kw=dict(width_ratios=[2, 1]))
    for ax, (name, g) in zip(axes, d.groupby("variant", sort=False)):
        labels = list(dict.fromkeys(g.label))
        x = np.arange(len(labels))
        for k, (eeg, c) in enumerate((("real", "#4C72B0"), ("noise", "#DD8452"))):
            gg = g[g.eeg == eeg].set_index("label").reindex(labels)
            ax.bar(x + (k - 0.5) * 0.38, gg.test_acc, 0.36, color=c, label=f"shortcut kept, {'with EEG' if eeg == 'real' else 'EEG replaced by noise'}")
            ax.scatter(x + (k - 0.5) * 0.38, gg.reg_test_acc, color="k", marker="_", s=120, zorder=3,
                       label="final model (shortcut removed)" if k == 0 else None)
        ax.axhline(0.5, color="k", lw=0.8, ls="--")
        ax.set_xticks(x, labels, fontsize=6)
        ax.set_title(VARIANT[name], fontsize=9)
    axes[0].set_ylabel("Accuracy at 5 s (test)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=7, frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(FIG / "fig2_s4_inflation.pdf")
    fig.savefig(FIG / "fig2_s4_inflation.png", dpi=110)


def fig3():
    f = TAB / "extra_P2.csv"
    if not f.exists():
        return
    d = pd.read_csv(f)
    fig, axes = plt.subplots(1, 2, figsize=(6.0, 2.6), sharey=True)
    for ax, (setup, g) in zip(axes, d.groupby("setup")):
        ax.plot(g.budget, g.b2_acc5, "o-", color=COL["b2"], label=LAB["b2"])
        ax.plot(g.budget, g.m2_acc5, "s-", color=COL["m2"], label=LAB["m2"])
        ax.axhline(0.5, color="k", lw=0.8, ls="--")
        ax.set_title(f"DTU 2020, {SETUP[setup]}", fontsize=9)
        ax.set_xlabel("Data from the new listener (min)")
        ax.set_xticks([0, 1, 2, 5])
    axes[0].set_ylabel("Accuracy at 5 s (test)")
    axes[0].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "fig3_calibration.pdf")
    fig.savefig(FIG / "fig3_calibration.png", dpi=110)


if __name__ == "__main__":
    for fn in (fig1, fig2, fig3):
        fn()
    print(sorted(p.name for p in FIG.glob("*.pdf")))
