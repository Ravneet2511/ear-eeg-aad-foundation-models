"""Two-dimensional split generation (PROTOCOL.md).

Content units (segments) are split once into halves A and B; listeners into 5 folds.
fold k: train = non-test listeners (minus validation) x trials whose units are all in A;
        val   = one fifth of non-test listeners (seeded) x trials all in A;
        test  = listeners in fold k x trials whose units are all in B.
Trials mixing A and B units, and the cross cells, are discarded.
Datasets with one content group (AV-GC-AAD) are split by listener only.

The A/B choice uses trial metadata only (no EEG, no outcomes): among all unit subsets of the
requested size, maximise the minimum training hours per fold subject to test hours, then
balance attended side and condition.
"""
from __future__ import annotations

import hashlib
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SPLITS = ROOT / "data" / "splits"
SEED = 20261214
K = 5


def listener_folds(listeners, strata: dict | None = None, k: int = K, seed: int = SEED) -> list[list[str]]:
    rng = np.random.default_rng(seed)
    folds: list[list[str]] = [[] for _ in range(k)]
    groups: dict = {}
    for lid in sorted(listeners):
        groups.setdefault((strata or {}).get(lid, "all"), []).append(lid)
    j = 0
    for g in sorted(groups, key=str):
        for lid in rng.permutation(groups[g]):
            folds[j % k].append(str(lid))
            j += 1
    return [sorted(f) for f in folds]


def validation_listeners(train_listeners, fold: int, seed: int = SEED) -> list[str]:
    rng = np.random.default_rng(seed + 1000 + fold)
    n = max(1, round(len(train_listeners) / 5))
    return sorted(rng.choice(sorted(train_listeners), size=n, replace=False).tolist())


def _units(df: pd.DataFrame) -> pd.Series:
    return df.segment_id.str.split(";").apply(frozenset)


def assign(df: pd.DataFrame, half_a: set | None, folds: list[list[str]]) -> pd.DataFrame:
    """Return rows (listener_id, trial_id, segment_id, fold, partition) for every fold."""
    units = _units(df)
    in_a = units.apply(lambda u: half_a is None or u <= half_a).to_numpy()
    in_b = units.apply(lambda u: half_a is None or not (u & half_a)).to_numpy()
    base = df[["listener_id", "trial_id", "segment_id"]].reset_index(drop=True)
    out = []
    for k, test in enumerate(folds):
        train_l = [l for l in sorted(df.listener_id.unique()) if l not in test]
        val_l = set(validation_listeners(train_l, k))
        is_test = base.listener_id.isin(test).to_numpy()
        is_val = base.listener_id.isin(val_l).to_numpy()
        part = np.full(len(base), None, dtype=object)
        part[is_test & in_b] = "test"
        part[~is_test & in_a & is_val] = "val"
        part[~is_test & in_a & ~is_val] = "train"
        f = base.assign(fold=k, partition=part)
        out.append(f[f.partition.notna()])
    return pd.concat(out, ignore_index=True)[["fold", "listener_id", "trial_id", "segment_id", "partition"]]


def score_half(df, half_a, folds, min_test_h: float) -> tuple:
    a = assign(df, half_a, folds)
    h = df.set_index(["listener_id", "trial_id"]).duration_s / 3600
    a["h"] = [h[(l, t)] for l, t in zip(a.listener_id, a.trial_id)]
    per = (a.groupby(["fold", "partition"]).h.sum().unstack(fill_value=0)
           .reindex(index=range(len(folds)), columns=["train", "val", "test"], fill_value=0))
    tr, te = per["train"].min(), per["test"].min()
    sel = df[_units(df).apply(lambda u: u <= half_a or not (u & half_a))]
    half = _units(sel).apply(lambda u: "A" if u <= half_a else "B")
    imb = 0.0
    for col in ("attended_side", "condition"):
        ct = pd.crosstab(half, sel[col], normalize="index")
        imb += float(ct.max(axis=1).sub(1 / ct.shape[1]).sum()) if ct.shape[1] > 1 else 0
    ok = te >= min_test_h
    return (ok, round(tr, 3), -round(imb, 3)), tr, te


def choose_half(df: pd.DataFrame, folds, size: int, min_test_h: float) -> tuple[set, float, float]:
    units = sorted({u for s in df.segment_id for u in s.split(";")})
    best = None
    for comb in itertools.combinations(units, size):
        key, tr, te = score_half(df, set(comb), folds, min_test_h)
        if best is None or key > best[0]:
            best = (key, set(comb), tr, te)
    return best[1], best[2], best[3]


BALANCE_COLS = ("condition", "attended_side")
BAL_TOL = 0.10


def search_half(df: pd.DataFrame, folds, size: int, min_test_h: float, iters: int = 20000,
                restarts: int = 8, seed: int = SEED) -> tuple[set, float, float]:
    """Seeded local search (swap one A unit with one B unit) for unit sets too large to enumerate.

    Same objective as choose_half: test hours >= min_test_h in every fold, then maximise the minimum
    training hours per fold. Uses trial metadata only. Balance terms are applied by score_half on the
    finalists. Deterministic for a given seed.
    """
    units = sorted({u for s in df.segment_id for u in s.split(";")})
    ix = {u: i for i, u in enumerate(units)}
    U = np.zeros((len(df), len(units)), bool)
    for r, s in enumerate(df.segment_id):
        for u in s.split(";"):
            U[r, ix[u]] = True
    nu = U.sum(1)
    h = df.duration_s.to_numpy() / 3600
    lis = df.listener_id.to_numpy()
    tr_w, te_w = np.zeros((len(df), len(folds))), np.zeros((len(df), len(folds)))
    for k, test in enumerate(folds):
        train_l = [l for l in sorted(df.listener_id.unique()) if l not in test]
        val_l = set(validation_listeners(train_l, k))
        is_test = np.isin(lis, test)
        tr_w[:, k] = h * (~is_test & ~np.isin(lis, list(val_l)))
        te_w[:, k] = h * is_test

    # Balance (protocol: halves balanced for attended talker sex and side) is a hard constraint: in each
    # half, the share of every two-valued balance column must lie within BAL_TOL of 0.5. Ranking only
    # on hours grouped DTU 2020 target items by talker sex (train ~92 % attend-male, test ~94 %
    # attend-female), a stimulus shortcut that B2 learned and inverted on test (D-012).
    bal = [(df[c].to_numpy() == sorted(df[c].unique())[0]).astype(float)
           for c in BALANCE_COLS if c in df and df[c].nunique() == 2]

    def key(mask):
        na = U[:, mask].sum(1)
        a, b = na == nu, na == 0
        tr, te = (tr_w * a[:, None]).sum(0).min(), (te_w * b[:, None]).sum(0).min()
        imb = max([abs(v[s].mean() - 0.5) for v in bal for s in (a, b) if s.any()] or [0.0])
        ok = imb <= BAL_TOL
        return (bool(te >= min_test_h), ok, round(tr, 4) if ok else -round(imb, 4), round(te, 4)), tr, te

    rng = np.random.default_rng(seed)
    finalists = []
    for _ in range(restarts):
        mask = np.zeros(len(units), bool)
        mask[rng.choice(len(units), size, replace=False)] = True
        best = key(mask)
        for _ in range(iters):
            i, j = rng.choice(np.flatnonzero(mask)), rng.choice(np.flatnonzero(~mask))
            mask[i], mask[j] = False, True
            k2 = key(mask)
            if k2[0] >= best[0]:
                best = k2
            else:
                mask[i], mask[j] = True, False
        finalists.append((best, {units[i] for i in np.flatnonzero(mask)}))
    (k, tr, te), half = max(finalists, key=lambda x: x[0][0])
    assert k[0] and k[1], f"no balanced half found (key {k})"
    return half, tr, te


def write(dataset: str, assignment: pd.DataFrame, meta: dict) -> Path:
    SPLITS.mkdir(parents=True, exist_ok=True)
    lines = []
    for k, g in assignment.groupby("fold"):
        p = SPLITS / f"{dataset}_fold{k}.csv"
        g.drop(columns=["fold", "h"], errors="ignore").sort_values(
            ["partition", "listener_id", "trial_id"]).to_csv(p, index=False, lineterminator="\n")
        lines.append(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}")
    (SPLITS / f"{dataset}_SHA256SUMS").write_text("\n".join(lines) + "\n")
    (SPLITS / f"{dataset}_split_meta.yaml").write_text(
        "".join(f"{k}: {v}\n" for k, v in meta.items()))
    return SPLITS / f"{dataset}_SHA256SUMS"


def make(dataset: str, size: int | None = None, min_test_h: float = 0.8, strata_col: str | None = None) -> None:
    """strata_col may name several columns joined by '+', e.g. 'hearing_status+has_in_ear'."""
    df = pd.read_csv(ROOT / "data" / "inventory" / f"{dataset}_trials.csv")
    df = df[df.n_talkers == 2]
    strata = None
    if strata_col:
        cols = strata_col.split("+")
        strata = df.groupby("listener_id")[cols].first().astype(str).agg("|".join, axis=1).to_dict()
    folds = listener_folds(df.listener_id.unique(), strata)
    if size is None:  # listener-only split (AV-GC-AAD)
        half_a, tr, te = None, None, None
    else:
        n_units = len({u for s in df.segment_id for u in s.split(";")})
        pick = choose_half if n_units <= 16 else search_half  # exhaustive only while it is tractable
        half_a, tr, te = pick(df, folds, size, min_test_h)
    a = assign(df, half_a, folds)
    meta = {"dataset": dataset, "seed": SEED, "folds": folds,
            "half_A": sorted(half_a) if half_a else "listener-only",
            "min_train_h_per_fold": None if tr is None else round(float(tr), 3),
            "min_test_h_per_fold": None if te is None else round(float(te), 3)}
    print(write(dataset, a, meta).read_text())
    print(meta)


if __name__ == "__main__":
    ds = sys.argv[1]
    make(ds, size=int(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2] != "none" else None,
         min_test_h=float(sys.argv[3]) if len(sys.argv) > 3 else 0.8,
         strata_col=sys.argv[4] if len(sys.argv) > 4 else None)


def val_b_rows(dataset: str, fold: int) -> pd.DataFrame:
    """Content-disjoint validation cell: validation listeners x trials whose units are all in half B.

    Never test listeners (no test data) and never content heard in training, so it removes the
    shared-content ceiling of the half-A validation cell. Used only for recipe choice (gate G1).
    Rebuilt from the stored split metadata and trial inventory; the released split files are unchanged.
    """
    import ast  # meta values are Python literals; avoids a yaml dependency in the system Python
    meta = {}
    for line in (SPLITS / f"{dataset}_split_meta.yaml").read_text().splitlines():
        k, v = line.split(": ", 1)
        try:
            meta[k] = ast.literal_eval(v)
        except (ValueError, SyntaxError):
            meta[k] = v
    if meta["half_A"] == "listener-only":
        raise ValueError(f"{dataset}: listener-only split has no half B")
    half_a = set(meta["half_A"])
    df = pd.read_csv(ROOT / "data" / "inventory" / f"{dataset}_trials.csv")
    df = df[df.n_talkers == 2].reset_index(drop=True)
    test = set(meta["folds"][fold])
    train_l = [l for l in sorted(df.listener_id.unique()) if l not in test]
    val_l = set(validation_listeners(train_l, fold))
    in_b = _units(df).apply(lambda u: not (u & half_a)).to_numpy()
    sel = df[df.listener_id.isin(val_l).to_numpy() & in_b]
    return sel[["listener_id", "trial_id", "segment_id"]].assign(partition="val_b").astype(str)


def calib_rows(dataset: str, fold: int) -> pd.DataFrame:
    """Calibration cell (P2): test listeners x trials whose units are all in half A.

    Never enters training (training uses training listeners x half A). A test listener's calibration
    minutes come from here and the evaluation from half B, so no audio item is shared (PROTOCOL.md 4).
    """
    import ast
    meta = {}
    for line in (SPLITS / f"{dataset}_split_meta.yaml").read_text().splitlines():
        k, v = line.split(": ", 1)
        try:
            meta[k] = ast.literal_eval(v)
        except (ValueError, SyntaxError):
            meta[k] = v
    if meta["half_A"] == "listener-only":
        raise ValueError(f"{dataset}: listener-only split has no half A")
    half_a = set(meta["half_A"])
    df = pd.read_csv(ROOT / "data" / "inventory" / f"{dataset}_trials.csv")
    df = df[df.n_talkers == 2].reset_index(drop=True)
    test = set(meta["folds"][fold])
    in_a = _units(df).apply(lambda u: u <= half_a).to_numpy()
    sel = df[df.listener_id.isin(test).to_numpy() & in_a]
    return sel[["listener_id", "trial_id", "segment_id"]].assign(partition="calib").astype(str)
