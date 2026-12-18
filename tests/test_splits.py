"""Leakage tests on frozen split files (PROTOCOL.md)."""
import hashlib
from pathlib import Path

import pandas as pd
import pytest

SPLITS = Path(__file__).resolve().parents[1] / "data" / "splits"
DATASETS = [d for d in ("earsaad", "dtu2020", "avgc") if (Path(__file__).resolve().parents[1] / "data" / "splits" / f"{d}_split_meta.yaml").exists()]


@pytest.mark.parametrize("ds", DATASETS)
def test_splits_checksum(ds):
    for line in (SPLITS / f"{ds}_SHA256SUMS").read_text().split("\n"):
        if line.strip():
            h, name = line.split()
            assert hashlib.sha256((SPLITS / name).read_bytes()).hexdigest() == h, name


@pytest.mark.parametrize("ds", DATASETS)
def test_splits_disjoint(ds):
    for f in sorted(SPLITS.glob(f"{ds}_fold*.csv")):
        d = pd.read_csv(f)
        parts = {p: g for p, g in d.groupby("partition")}
        # no listener in two partitions
        for a in parts:
            for b in parts:
                if a < b:
                    assert not set(parts[a].listener_id) & set(parts[b].listener_id), (f.name, a, b)
        # no trial (listener, trial) in two partitions
        assert not d.duplicated(["listener_id", "trial_id"]).any(), f.name
        # content-disjoint: no stimulus unit shared between train/val and test (skip listener-only datasets)
        if "listener-only" not in (SPLITS / f"{ds}_split_meta.yaml").read_text():
            units = lambda g: {u for s in g.segment_id for u in s.split(";")}  # noqa: E731
            tr = units(d[d.partition.isin(["train", "val"])])
            te = units(d[d.partition == "test"])
            assert not tr & te, (f.name, tr & te)


@pytest.mark.parametrize("ds", DATASETS)
def test_every_listener_tested_once(ds):
    tested = pd.concat(pd.read_csv(f).query("partition == 'test'") for f in SPLITS.glob(f"{ds}_fold*.csv"))
    per = tested.groupby("listener_id").apply(lambda g: g.trial_id.nunique())
    assert tested.drop_duplicates(["listener_id", "trial_id"]).shape[0] == tested.shape[0]


@pytest.mark.parametrize("ds", [d for d in DATASETS if d == "dtu2020"])
def test_split_balance(ds):
    """Attended talker sex and side within 0.5 +/- 0.15 in every partition (D-012: an hours-only
    search had put ~92 % attend-male trials in train and ~94 % attend-female in test)."""
    inv = pd.read_csv(SPLITS.parent / "inventory" / f"{ds}_trials.csv", dtype=str)
    for f in sorted(SPLITS.glob(f"{ds}_fold*.csv")):
        d = pd.read_csv(f, dtype=str).merge(inv[["listener_id", "trial_id", "condition", "attended_side"]],
                                            on=["listener_id", "trial_id"])
        for p, g in d.groupby("partition"):
            for col in ("condition", "attended_side"):
                share = (g[col] == sorted(inv[col].unique())[0]).mean()
                assert abs(share - 0.5) <= 0.15, (f.name, p, col, round(share, 2))


def test_earsaad_talker_roles_do_not_leak():
    """Ear-SAAD always attends 'Part1', so a split that separates a talker's two parts flips that talker's
    role between halves and talker identity becomes a label (D-015). Halves must be talker-disjoint."""
    import pandas as pd
    root = Path(__file__).resolve().parents[1]
    inv = pd.read_csv(root / "data" / "inventory" / "earsaad_trials.csv")
    talkers = {}
    for k in range(5):
        sp = pd.read_csv(root / "data" / "splits" / f"earsaad_fold{k}.csv")
        for part, g in sp.groupby("partition"):
            half = "B" if part == "test" else "A"
            for seg in g.segment_id:
                for u in seg.split(";"):
                    talkers.setdefault(u.split("Part")[0], set()).add(half)
    assert all(len(h) == 1 for h in talkers.values()), talkers
    from src.data.splits import val_b_rows
    for k in range(5):
        vb = val_b_rows("earsaad", k)
        tr = pd.read_csv(root / "data" / "splits" / f"earsaad_fold{k}.csv")
        tr_t = {u.split("Part")[0] for s in tr[tr.partition == "train"].segment_id for u in s.split(";")}
        vb_t = {u.split("Part")[0] for s in vb.segment_id for u in s.split(";")}
        assert not (tr_t & vb_t)
