"""Analysis of the registered families run after P1 (PROTOCOL.md sections 2 and 7): S4, P2, P3, P4, test-time
controls and frozen probes. Each section runs only if its inputs exist, so the script can be rerun as runs finish.

    python scripts/analyze_extra.py
Output: reports/EXTRA_results.md and reports/tables/extra_*.csv
"""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as ss

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from src import stats as st  # noqa: E402
from analyze_test import DS_TAG, SETUP_TAG, per_listener, b1_windows  # noqa: E402

RUNS = ROOT / "reports" / "runs"
TAB = ROOT / "reports" / "tables"
OUT = []


def say(s=""):
    OUT.append(s)
    print(s, flush=True)


def load(pattern, cols=("listener", "win_s", "correct")):
    fs = sorted(glob.glob(str(RUNS / pattern)))
    return pd.concat([pd.read_parquet(f, columns=list(cols)) for f in fs]) if fs else None


def acc5(df):
    return df[df.win_s == 5].groupby("listener").correct.mean()


def best_val(pattern):
    fs = sorted(glob.glob(str(RUNS / pattern)))
    return float(np.mean([json.loads(Path(f).read_text())["best_val"] for f in fs])) if fs else float("nan")


# ------------------------------------------------------------------ S4
def s4():
    say("## S4 shortcut inflation (supplementary, descriptive)\n")
    say("Validation = half-A cell of the training listeners (shares stories with training; used for early stopping). "
        "Test = test listeners x half B. Mean per-listener accuracy at 5 s; paired Wilcoxon vs the registered model.\n")
    say("| Variant | Setup | Model | EEG | Val acc | Test acc | Registered test acc | Difference | p | Test median MESD (s) |")
    say("|---|---|---|---|---|---|---|---|---|---|")
    rows = []
    variants = [("competing negatives", "S4_{m}{e}", "MAIN_{m}mm{e}",
                 [("dtu2020", "E-in"), ("earsaad", "E-around"), ("dtu2020", "S-full"), ("earsaad", "S-full")]),
                ("superseded Ear-SAAD split", "S4OLD_{m}mm{e}", "MAIN_{m}mm{e}",
                 [("earsaad", "E-around"), ("earsaad", "S-full")])]
    for name, pat, ref, setups in variants:
        for ds, setup in setups:
            for m, mt in (("B2", "b2"), ("M2", "m2alpft")):
                for e, en in (("", "real"), ("envonly", "noise")):
                    tail = f"_{DS_TAG[ds]}_{SETUP_TAG[setup]}_f*_s11"
                    df = load(pat.format(m=mt, e=e) + tail + ".parquet")
                    rf = load(ref.format(m=mt, e=e) + tail.replace("_s11", "_s11") + ".parquet")
                    if df is None:
                        continue
                    a, b = acc5(df), (acc5(rf) if rf is not None else pd.Series(dtype=float))
                    common = a.index.intersection(b.index)
                    p = ss.wilcoxon(a[common] - b[common]).pvalue if len(common) > 5 else np.nan
                    md = np.median(per_listener(df).mesd)
                    v = best_val(pat.format(m=mt, e=e) + tail + ".json")
                    rows.append(dict(variant=name, ds=ds, setup=setup, model=m, eeg=en, val_acc=v, test_acc=a.mean(),
                                     reg_test_acc=b.mean(), diff=a.mean() - b.mean(), p=p, median_mesd=md, n=len(a)))
                    say(f"| {name} | {ds} {setup} | {m} | {en} | {v:.3f} | {a.mean():.3f} | {b.mean():.3f} | "
                        f"{a.mean() - b.mean():+.3f} | {p:.2g} | {md:.0f} |")
    pd.DataFrame(rows).to_csv(TAB / "extra_S4.csv", index=False)
    say()


# ------------------------------------------------------------------ P2
def p2():
    say("## P2 calibration (family 2): M2-adapt vs B2 with 1, 2, 5 min of the new listener's data\n")
    res, tab = {}, []
    for setup in ("E-in", "S-full"):
        tag = SETUP_TAG[setup]
        dm = load(f"P2_m2alpftmm_dtu20_{tag}_f*.parquet", ("listener", "win_s", "correct", "budget_min"))
        db = load(f"P2_b2mm_dtu20_{tag}_f*.parquet", ("listener", "win_s", "correct", "budget_min"))
        if dm is None or db is None:
            continue
        for b in (0, 1, 2, 5):
            pm, pb = per_listener(dm[dm.budget_min == b]), per_listener(db[db.budget_min == b])
            common = pm.index.intersection(pb.index)
            r = dict(setup=setup, budget=b, n=len(common), m2_acc5=pm.acc_5[common].mean(), b2_acc5=pb.acc_5[common].mean(),
                     m2_mesd=float(np.median(pm.mesd[common])), b2_mesd=float(np.median(pb.mesd[common])),
                     m2_capped=int(pm.capped[common].sum()), b2_capped=int(pb.capped[common].sum()))
            if b:
                t = st.primary(pm.mesd[common].to_numpy(), pb.mesd[common].to_numpy())
                res[f"{setup} {b} min"] = t["p"]
                r.update(p=t["p"], r_rb=t["r_rb"], median_diff=t["median_diff_s"])
            tab.append(r)
    if not tab:
        say("No P2 results.\n")
        return
    adj = st.holm(res)
    say("| Setup | Budget (min) | n | M2 acc 5 s | B2 acc 5 s | M2 median MESD | B2 median MESD | capped M2/B2 | p (one-sided) | Holm p | r_rb |")
    say("|---|---|---|---|---|---|---|---|---|---|---|")
    for r in tab:
        k = f"{r['setup']} {r['budget']} min"
        say(f"| {r['setup']} | {r['budget']} | {r['n']} | {r['m2_acc5']:.3f} | {r['b2_acc5']:.3f} | {r['m2_mesd']:.0f} | "
            f"{r['b2_mesd']:.0f} | {r['m2_capped']}/{r['b2_capped']} | {r.get('p', float('nan')):.3g} | "
            f"{adj.get(k, float('nan')):.3g} | {r.get('r_rb', float('nan')):.2f} |")
    pd.DataFrame(tab).assign(holm_p=lambda d: [adj.get(f"{s} {b} min", np.nan) for s, b in zip(d.setup, d.budget)]) \
        .to_csv(TAB / "extra_P2.csv", index=False)
    say("\nCalibration gain over budget 0 (5-s accuracy, paired Wilcoxon over listeners, two-sided):\n")
    for setup in ("E-in", "S-full"):
        tag = SETUP_TAG[setup]
        for m, mt in (("B2", "b2mm"), ("M2", "m2alpftmm")):
            d = load(f"P2_{mt}_dtu20_{tag}_f*.parquet", ("listener", "win_s", "correct", "budget_min"))
            if d is None:
                continue
            a0 = acc5(d[d.budget_min == 0])
            for b in (1, 2, 5):
                ab = acc5(d[d.budget_min == b])
                c = a0.index.intersection(ab.index)
                say(f"- {setup} {m} {b} min: {a0[c].mean():.3f} -> {ab[c].mean():.3f} (p = {ss.wilcoxon(ab[c] - a0[c]).pvalue:.2g}, n = {len(c)})")
        for m, mt in (("B2", "b2mmenvonly"), ("M2", "m2alpftmmenvonly")):
            d = load(f"P2_{mt}_dtu20_{tag}_f*.parquet", ("listener", "win_s", "correct", "budget_min"))
            if d is None:
                continue
            g = d[d.win_s == 5].groupby("listener").correct.agg(["sum", "size"])
            nc = st.null_check(g["sum"].to_numpy(), g["size"].to_numpy())
            say(f"- KC6 {setup} {m} envelope-only twin, 5 min: {(g['sum'] / g['size']).mean():.3f}, min Holm p "
                f"{nc['min_p_adj']:.3g}, "
                f"{'pass' if nc['pass'] else 'FAIL'}")
    say()


# ------------------------------------------------------------------ P3
def p3():
    inv = pd.read_csv(ROOT / "data" / "inventory" / "avgc_trials.csv")[["listener_id", "trial_id", "condition"]]
    inv.columns = ["listener", "trial", "condition"]
    say("## P3 gaze (family 3): AV-GC-AAD per condition, 5-s accuracy\n")
    models = {"B2": "MAIN_b2mm_avgc_sfull_f*_s*.parquet", "M2-adapt": "MAIN_m2alpftmm_avgc_sfull_f*_s*.parquet",
              "EOG-only": "MAIN_b2mm_avgc_eog_f*_s*.parquet"}
    res, rows = {}, []
    say("| Model | Condition | n | Mean acc | p (> 0.5) | TOST p (+/-5 pp) |")
    say("|---|---|---|---|---|---|")
    for m, pat in models.items():
        d = load(pat, ("listener", "trial", "win_s", "correct"))
        if d is None:
            continue
        d = d[d.win_s == 5].merge(inv, on=["listener", "trial"], how="left")
        for cond in ("NoVisuals", "FixedVideo", "MovingVideo", "MovingTargetNoise"):
            a = d[d.condition == cond].groupby("listener").correct.mean()
            if len(a) < 5:
                continue
            p = ss.wilcoxon(a - 0.5, alternative="greater").pvalue
            to = st.tost_one_sample(a.to_numpy(), 0.5, 0.05)["p"]
            if cond == "MovingTargetNoise":
                res[m] = p if m != "EOG-only" else to
            rows.append(dict(model=m, condition=cond, n=len(a), acc=a.mean(), p_gt=p, tost_p=to))
            say(f"| {m} | {cond} | {len(a)} | {a.mean():.3f} | {p:.3g} | {to:.3g} |")
    lrf = ROOT / "reports" / "probes" / "lr_avgc_S-full.parquet"
    if lrf.exists():  # direct left/right probe (src/lr_probe.py): EEG only, no envelopes
        d = pd.read_parquet(lrf)
        d = d[d.part == "test"]
        for cond in ("NoVisuals", "FixedVideo", "MovingVideo", "MovingTargetNoise"):
            a = d[d.condition == cond].groupby("listener").correct.mean()
            p = ss.wilcoxon(a - 0.5, alternative="greater").pvalue
            to = st.tost_one_sample(a.to_numpy(), 0.5, 0.05)["p"]
            if cond == "MovingTargetNoise":
                res["L/R probe"] = to
            rows.append(dict(model="L/R probe", condition=cond, n=len(a), acc=a.mean(), p_gt=p, tost_p=to))
            say(f"| L/R probe | {cond} | {len(a)} | {a.mean():.3f} | {p:.3g} | {to:.3g} |")
    if res:
        adj = st.holm(res)
        say("\nRegistered P3 tests in MovingTargetNoise (Holm): " +
            "; ".join(f"{k} {'above chance' if k not in ('EOG-only', 'L/R probe') else 'equivalent to chance (TOST)'} p = {adj[k]:.3g}"
                      for k in adj))
    pd.DataFrame(rows).to_csv(TAB / "extra_P3.csv", index=False)
    say()


# ------------------------------------------------------------------ P4
def p4():
    say("## P4 hearing status (estimate): M2-adapt vs T* on DTU 2020 S-full, NH vs HI\n")
    tst = json.loads((ROOT / "configs" / "tstar.json").read_text()).get("dtu2020_S-full")
    if tst is None:
        say("T* for DTU 2020 S-full not chosen yet.\n")
        return
    part = pd.read_csv(ROOT / "data" / "raw" / "dtu2020" / "ds-eeg-snhl" / "participants.tsv", sep="\t")
    f = [f"audiogram_{e}_ear_{h}Hz" for e in ("left", "right") for h in (500, 1000, 2000, 4000)]
    part["pta"] = part[f].apply(pd.to_numeric, errors="coerce").mean(axis=1)
    part = part.rename(columns={"participant_id": "listener"})[["listener", "hearing_status", "pta"]]
    m2 = per_listener(load("MAIN_m2alpftmm_dtu20_sfull_f*_s*.parquet"))
    ts = per_listener(b1_windows("test", "dtu2020", "S-full") if tst == "b1" else load("MAIN_b2mm_dtu20_sfull_f*_s*.parquet"))
    rows = []
    for name, pl in (("m2", m2), ("tstar", ts)):
        for lid, r in pl.iterrows():
            rows.append(dict(listener=lid, model=name, mesd=r.mesd))
    df = pd.DataFrame(rows).merge(part, on="listener")
    df["group"] = df.hearing_status.str.upper()
    r = st.mixed_h4(df)
    say(f"T* = {tst.upper()} (chosen on validation listeners, D-021). n = {df.listener.nunique()} "
        f"({(df.drop_duplicates('listener').group == 'NH').sum()} NH, {(df.drop_duplicates('listener').group == 'HI').sum()} HI).")
    say(f"Median MESD (s): " + ", ".join(f"{g} {m}: {df[(df.group == g) & (df.model == m)].mesd.median():.0f}"
                                         for g in ("NH", "HI") for m in ("m2", "tstar")))
    say(f"Model x group interaction: {json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})}\n")
    df.to_csv(TAB / "extra_P4.csv", index=False)


# ------------------------------------------------------------------ controls
def controls():
    fs = sorted(glob.glob(str(RUNS / "CTRL_*.parquet")))
    if not fs:
        return
    say("## Test-time controls on trained deep models (5 s; per-listener binomial, Holm)\n")
    say("| Run family | Control | Mean acc | Min Holm p | Pass |")
    say("|---|---|---|---|---|")
    d = pd.concat([pd.read_parquet(f, columns=["listener", "correct", "null"]).assign(
        fam="_".join(Path(f).stem.split("_")[1:-2])) for f in fs])
    rows = []
    for (fam, nl), g in d.groupby(["fam", "null"]):
        a = g.groupby("listener").correct.agg(["sum", "size"])
        nc = st.null_check(a["sum"].to_numpy(), a["size"].to_numpy())
        mp = nc["min_p_adj"]
        rows.append(dict(family=fam, null=nl, acc=(a["sum"] / a["size"]).mean(), min_holm_p=mp, passed=nc["pass"]))
        say(f"| {fam} | {nl} | {(a['sum'] / a['size']).mean():.3f} | {mp:.3g} | {'pass' if nc['pass'] else 'FAIL'} |")
    pd.DataFrame(rows).to_csv(TAB / "extra_controls.csv", index=False)
    say()


# ------------------------------------------------------------------ probes
def probes():
    fs = sorted(f for f in glob.glob(str(ROOT / "reports" / "probes" / "*.parquet")) if not f.endswith("_val.parquet") and not Path(f).name.startswith("lr_"))
    if not fs:
        return
    say("## Frozen probes on test listeners (M1 = LaBraM, M2 = CBraMod; ridge, lambda on validation listeners)\n")
    say("| Probe | Dataset | Setup | n | Val acc 5 s | Test acc 5 s | p (> 0.5) | Test median MESD (s) |")
    say("|---|---|---|---|---|---|---|---|")
    rows = []
    for f in fs:
        d = pd.read_parquet(f)
        m, ds, setup = Path(f).stem.split("_", 2)
        v = d[(d.part == "val") & (d.win_s == 5)].groupby("listener").correct.mean()
        t = d[d.part == "test"]
        a = t[t.win_s == 5].groupby("listener").correct.mean()
        p = ss.wilcoxon(a - 0.5, alternative="greater").pvalue
        md = np.median(per_listener(t[["listener", "win_s", "correct"]]).mesd)
        rows.append(dict(probe=m, ds=ds, setup=setup, n=len(a), val=v.mean(), test=a.mean(), p=p, median_mesd=md))
        say(f"| {m.upper()} | {ds} | {setup} | {len(a)} | {v.mean():.3f} | {a.mean():.3f} | {p:.3g} | {md:.0f} |")
    pd.DataFrame(rows).to_csv(TAB / "extra_probes.csv", index=False)
    say()


if __name__ == "__main__":
    say("# Results of S4, P2, P3, P4, controls and probes (test)\n")
    for fn in (s4, p2, p3, p4, controls, probes):
        try:
            fn()
        except Exception as e:  # one failing section must not hide the others
            import traceback
            traceback.print_exc()
            say(f"**{fn.__name__} failed: {e!r}**\n")
    (ROOT / "reports" / "EXTRA_results.md").write_text("\n".join(OUT) + "\n", encoding="utf-8")
