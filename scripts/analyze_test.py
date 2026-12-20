"""Registered test analysis (PROTOCOL.md sections 2, 6 and 7): P1, KC6 and the S2 accuracy tables.

Reads the per-window outputs of the main test runs (reports/runs/MAIN_*.parquet) and the B1 tables
(reports/tables/b1_li_*.csv, cond == "real"). Listener is the unit; per-listener accuracy pools the
windows of all seeds (equal window sets, so this equals the seed average). MESD from the accuracy grid
with the 600 s cap (D-014).

Test mode refuses to run until reports/runs/MAIN_DONE exists, so no test number is seen before every
registered run has finished. --val runs the same code on the validation outputs (reports/g1_valb) to
check the pipeline; it reads no test partition.

    python scripts/analyze_test.py            # test, writes reports/P1_result.md + reports/tables/test_*.csv
    python scripts/analyze_test.py --val      # dry run on validation, writes to the scratch dir given
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.evaluate import GRID_S, MESD_CAP_S, mesd  # noqa: E402
from src import stats as st  # noqa: E402

DS_TAG = {"dtu2020": "dtu20", "earsaad": "earsaad", "avgc": "avgc"}
SETUP_TAG = {"S-full": "sfull", "S-ear": "sear", "E-in": "ein", "E-around": "earound"}
P1_SETUPS = [("dtu2020", "E-in"), ("earsaad", "E-around")]
ALL_SETUPS = [("dtu2020", "S-full"), ("dtu2020", "S-ear"), ("dtu2020", "E-in"),
              ("earsaad", "S-full"), ("earsaad", "S-ear"), ("earsaad", "E-around"), ("earsaad", "E-in"),
              ("avgc", "S-full"), ("avgc", "S-ear")]

# model -> run tag, per mode (validation has no LP-FT A1; the LoRA A1 stands in for the dry run only)
TAGS = {
    "test": {"b2": "MAIN_b2mm", "m2": "MAIN_m2alpftmm", "a1": "MAIN_a1alpftmm"},
    "val": {"b2": "G1B_b2mm", "m2": "G1B_m2alpftmm", "a1": "G1B_a1aloramm"},
}


def deep_windows(mode: str, model: str, ds: str, setup: str, twin: bool = False) -> pd.DataFrame | None:
    d = ROOT / "reports" / ("runs" if mode == "test" else "g1_valb")
    tag = TAGS[mode][model] + ("envonly" if twin else "")
    fs = sorted(glob.glob(str(d / f"{tag}_{DS_TAG[ds]}_{SETUP_TAG[setup]}_f*_s*.parquet")))
    if not fs:
        return None
    return pd.concat([pd.read_parquet(f, columns=["listener", "win_s", "correct"]) for f in fs])


def b1_windows(mode: str, ds: str, setup: str) -> pd.DataFrame | None:
    if mode == "test":
        f = ROOT / "reports" / "tables" / f"b1_li_{ds}_{setup}.csv"
        if not f.exists():
            return None
        df = pd.read_csv(f, usecols=["listener", "win_s", "cond", "correct"])
    else:
        f = ROOT / "reports" / "g1_valb" / f"G1B_b1_{ds}_{SETUP_TAG[setup]}.parquet"
        if not f.exists():
            return None
        df = pd.read_parquet(f)
    return df[df.cond == "real"][["listener", "win_s", "correct"]]


def windows(mode, model, ds, setup, twin=False):
    return b1_windows(mode, ds, setup) if model == "b1" else deep_windows(mode, model, ds, setup, twin)


def per_listener(df: pd.DataFrame) -> pd.DataFrame:
    """Rows: listener. Columns: acc_<w>, n_<w> for w in the grid, mesd, capped."""
    g = df[df.win_s.isin(GRID_S)].groupby(["listener", "win_s"]).correct.agg(["mean", "size"]).unstack()
    out = pd.DataFrame(index=g.index)
    for w in GRID_S:
        if w in g["mean"].columns:
            out[f"acc_{w}"] = g["mean"][w]
            out[f"n_{w}"] = g["size"][w]
    m = [mesd([w for w in GRID_S if f"acc_{w}" in out and np.isfinite(r[f"acc_{w}"])],
              [r[f"acc_{w}"] for w in GRID_S if f"acc_{w}" in out and np.isfinite(r[f"acc_{w}"])])
         for _, r in out.iterrows()]
    out["mesd"] = [x[0] for x in m]
    out["capped"] = [x[4] for x in m]
    return out


def fmt_test(r: dict) -> str:
    lo, hi = r["ci95"]
    return (f"n = {r['n']}, W = {r['W']:.0f}, p = {r['p']:.3g}, median difference {r['median_diff' if 'median_diff' in r else 'median_diff_s']:.1f} s "
            f"(95 % CI {lo:.1f} to {hi:.1f}), r_rb = {r['r_rb']:.2f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--val", action="store_true", help="dry run on validation outputs")
    ap.add_argument("--out", default=None, help="output directory (default: reports/)")
    a = ap.parse_args()
    mode = "val" if a.val else "test"
    if mode == "test" and not (ROOT / "reports" / "runs" / "MAIN_DONE").exists():
        sys.exit("main test runs not finished (reports/runs/MAIN_DONE missing); nothing read")
    out = Path(a.out) if a.out else ROOT / "reports"
    (out / "tables").mkdir(parents=True, exist_ok=True)
    tstar = json.loads((ROOT / "configs" / "tstar.json").read_text())

    # ---------------------------------------------------------------- S2: all models x setups
    rows, per = [], {}
    for ds, setup in ALL_SETUPS:
        for model in ("b1", "b2", "m2", "a1"):
            for twin in ((False,) if model == "b1" else (False, True)):
                df = windows(mode, model, ds, setup, twin)
                if df is None:
                    continue
                pl = per_listener(df)
                name = model + ("_envonly" if twin else "")
                per[(ds, setup, name)] = pl
                row = {"dataset": ds, "setup": setup, "model": name, "n_listeners": len(pl),
                       "median_mesd_s": pl.mesd.median(), "n_capped": int(pl.capped.sum())}
                for w in GRID_S:
                    if f"acc_{w}" in pl:
                        row[f"acc_{w}s"] = pl[f"acc_{w}"].mean()
                rows.append(row)
    s2 = pd.DataFrame(rows)
    s2.to_csv(out / "tables" / f"{mode}_S2_accuracy.csv", index=False)
    for (ds, setup, name), pl in per.items():
        pl.assign(dataset=ds, setup=setup, model=name).to_csv(
            out / "tables" / f"{mode}_perlistener_{ds}_{setup}_{name}.csv")

    # ---------------------------------------------------------------- KC6: envelope-only twins at chance (5 s)
    kc6 = []
    for (ds, setup, name), pl in per.items():
        if not name.endswith("_envonly") or "acc_5" not in pl:
            continue
        c = (pl.acc_5 * pl.n_5).round().astype(int).to_numpy()
        r = st.null_check(c, pl.n_5.to_numpy())
        kc6.append(f"| {ds} {setup} | {name} | {pl.acc_5.mean():.3f} | {r['min_p_adj']:.3g} | "
                   f"{'pass' if r['pass'] else 'FAIL'} |")

    # ---------------------------------------------------------------- P1: M2-adapt vs T*, pooled n = 34
    lines = [f"# P1 ({'TEST' if mode == 'test' else 'VALIDATION dry run, not a result'})", ""]
    pooled = {"m2": [], "tstar": [], "a1": []}
    for ds, setup in P1_SETUPS:
        t = tstar[f"{ds}_{setup}"]
        trio = {k: per.get((ds, setup, k)) for k in ("m2", "a1", t)}
        if any(v is None for v in trio.values()):
            lines.append(f"- {ds} {setup}: missing outputs for {[k for k, v in trio.items() if v is None]}")
            continue
        common = trio["m2"].index.intersection(trio[t].index).intersection(trio["a1"].index)
        pooled["m2"].append(trio["m2"].loc[common, "mesd"])
        pooled["tstar"].append(trio[t].loc[common, "mesd"])
        pooled["a1"].append(trio["a1"].loc[common, "mesd"])
        lines.append(f"- {ds} {setup}: T* = {t.upper()}, n = {len(common)}; median MESD M2-adapt "
                     f"{trio['m2'].loc[common, 'mesd'].median():.1f} s ({int(trio['m2'].loc[common, 'capped'].sum())} capped), "
                     f"T* {trio[t].loc[common, 'mesd'].median():.1f} s ({int(trio[t].loc[common, 'capped'].sum())} capped), "
                     f"A1 {trio['a1'].loc[common, 'mesd'].median():.1f} s ({int(trio['a1'].loc[common, 'capped'].sum())} capped)")
    if pooled["m2"]:
        m2, ts, a1 = (pd.concat(pooled[k]).to_numpy() for k in ("m2", "tstar", "a1"))
        lines += ["", f"Mean accuracy is in tables/{mode}_S2_accuracy.csv. MESD capped at {MESD_CAP_S:.0f} s; "
                  "capped listeners are ties at the cap.", ""]
        if np.all(ts - m2 == 0):
            lines.append("**P1:** every paired difference is zero (all listeners tied); the test is undefined. "
                         "P1 not supported.")
        else:
            r = st.primary(m2, ts)
            ok = r["p"] < 0.05 and r["median_diff_s"] > 0
            lines.append(f"**P1 (M2-adapt < T*, one-sided Wilcoxon):** {fmt_test(r)}. "
                         f"Positive difference favours M2-adapt. **{'SUPPORTED' if ok else 'NOT SUPPORTED'}.**")
            if ok:
                ra = st.primary(m2, a1)
                lines.append(f"Pretraining credit (M2-adapt < A1): {fmt_test(ra)}; "
                             f"{'credited' if ra['p'] < 0.05 and ra['median_diff_s'] > 0 else 'not credited'}.")
    lines += ["", "## KC6 envelope-only twins (5 s, per-listener binomial, Holm)", "",
              "| Setup | Twin | Mean acc | Min adj. p | KC6 |", "|---|---|---|---|---|", *kc6]
    (out / f"{'P1_result' if mode == 'test' else 'P1_valdry'}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
