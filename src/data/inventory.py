"""Listener x segment inventory and training-hours-per-fold estimate (PROTOCOL.md).

Writes data/inventory/<dataset>_trials.csv with the schema
    listener_id, trial_id, segment_id, condition, duration_s, n_talkers, attended_talker,
    attended_side, hearing_status, has_in_ear, notes
and data/inventory/fold_hours.csv (dataset, fold, train_hours, val_hours, test_hours, discarded_hours).

segment_id lists the content units of a trial, joined by ';' (a trial can hold two units).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
INV = ROOT / "data" / "inventory"
SEED = 20261214
COLS = ["listener_id", "trial_id", "segment_id", "condition", "duration_s", "n_talkers",
        "attended_talker", "attended_side", "hearing_status", "has_in_ear", "notes"]


def earsaad_trials() -> pd.DataFrame:
    ev = pd.read_csv(INV / "earsaad_events_all.csv")
    df = pd.DataFrame({
        "listener_id": ev.listener_id,
        "trial_id": ev.trial_type,
        "segment_id": ev.stim_file.str.replace(".wav", "", regex=False),
        "condition": np.where(ev.video_condition == "yes", "video", "crosshair"),
        "duration_s": ev.duration,
        "n_talkers": 2,
        "attended_talker": ev.attended_speaker,
        "attended_side": ev.attended_ear,
        "hearing_status": "NH",
        "has_in_ear": True,
        "notes": "",
    })
    return df[COLS]


def avgc_trials() -> pd.DataFrame:
    import scipy.io as sio

    rows = []
    for f in sorted((ROOT / "data" / "raw" / "avgc").glob("*_preprocessed.mat")):
        d = sio.loadmat(f, simplify_cells=True, variable_names=["randomization", "subjID", "data", "fs", "conditionID"])
        lid = str(d["subjID"]).replace("2024-AV-GC-AAD-", "")
        rand = {r["conditionID"]: r for r in d["randomization"]}  # D-008: data follow conditionID order
        for i, cid in enumerate(np.atleast_1d(d["conditionID"])):
            r = rand[str(cid)]
            side = {"L": "left", "R": "right"}[r["first_attended_side"]]
            att = r["left"] if side == "left" else r["right"]
            rows.append({
                "listener_id": lid,
                "trial_id": r["conditionID"],
                "segment_id": ";".join(sorted([r["left"], r["right"]])),
                "condition": r["conditionID"].rstrip("12"),
                "duration_s": d["data"][i].shape[0] / d["fs"],
                "n_talkers": 2,
                "attended_talker": att,
                "attended_side": side,  # side before the swap at switch_times
                "hearing_status": "NH",
                "has_in_ear": False,
                "notes": f"side swap at {r['switch_times']} s",
            })
    return pd.DataFrame(rows)[COLS]


def dtu2020_audio_items(thr: float = 0.95) -> pd.DataFrame:
    """Map every derivatives envelope file to an audio item by correlation clustering (first 40 s, 64 Hz).

    Trial numbers do not identify content in DTU 2020: target-masker pairings differ across listeners
    and two target items repeat within each listener. HI files are compared on the unamplified ('woa')
    version. Items are named by their first occurrence in sub-001 (T<trial> / M<trial>).
    """
    import glob
    import os

    import scipy.io as sio
    from scipy import signal

    base = ROOT / "data" / "raw" / "dtu2020" / "ds-eeg-snhl"
    P = pd.read_csv(base / "participants.tsv", sep="\t")
    rows, X = [], []
    for s, hs in zip(P.participant_id.str[4:], P.hearing_status):
        for k in ("target", "masker"):
            for p in sorted(glob.glob(str(base / "derivatives" / "stimuli" / f"sub{s}" / k / "*.mat"))):
                b = os.path.basename(p)[:-4]
                if hs == "hi" and not b.endswith("woa"):
                    continue
                d = sio.loadmat(p, simplify_cells=True)["dat"]
                f = signal.resample_poly(d["feat"], 1, 8)[: 64 * 40]
                f = (f - f.mean()) / f.std()
                X.append(f / np.sqrt(len(f)))
                rows.append(dict(listener_id=f"sub-{s}", kind=k, trial=int(b[1:4]), n=len(d["feat"]),
                                 t0=float(d["t"][0]), fs=float(d["fs"])))
    X = np.stack(X)
    C = X @ X.T
    off = C[np.triu_indices(len(X), 1)]
    assert not ((off > 0.5) & (off <= thr)).any(), "ambiguous audio identity: inspect before splitting"
    lab = -np.ones(len(X), int)
    for i in range(len(X)):
        if lab[i] < 0:
            lab[(C[i] > thr) & (lab < 0)] = i
    R = pd.DataFrame(rows)
    R["item"] = lab
    first = R[R.listener_id == "sub-001"].sort_values("trial").drop_duplicates("item")
    names = {it: f"{kd[0].upper()}{tr:03d}" for it, kd, tr in zip(first.item, first.kind, first.trial)}
    assert R.item.isin(names).all(), "an item is missing from sub-001"
    R["item"] = R.item.map(names)
    return R


def dtu2020_trials() -> pd.DataFrame:
    """Two-talker trials only; duration = target/masker overlap. segment_id = 'T..;M..' audio items."""
    base = ROOT / "data" / "raw" / "dtu2020" / "ds-eeg-snhl"
    P = pd.read_csv(base / "participants.tsv", sep="\t").set_index("participant_id")
    R = dtu2020_audio_items()
    R.to_csv(INV / "dtu2020_audio_items.csv", index=False)
    T = R[R.kind == "target"].set_index(["listener_id", "trial"])
    M = R[R.kind == "masker"].set_index(["listener_id", "trial"])
    rows = []
    for lid in P.index:
        ev = pd.read_csv(base / lid / "eeg" / f"{lid}_task-selectiveattention_events.tsv", sep="\t")
        ev = ev[ev.trigger_type == "targetonset"].reset_index(drop=True)
        for _, e in ev.iterrows():
            tr = int(str(e.stim_file).split("/")[-1][1:4])
            if e.single_talker_two_talker != "twotalker":
                continue
            t, m = T.loc[(lid, tr)], M.loc[(lid, tr)]
            dur = min(t.n / t.fs, m.t0 + m.n / m.fs) - m.t0
            rows.append(dict(listener_id=lid, trial_id=f"t{tr:03d}", segment_id=f"{t['item']};{m['item']}",
                             condition=e.attend_male_female, duration_s=round(dur, 3), n_talkers=2,
                             attended_talker=t["item"],
                             attended_side={"attendleft": "left", "attendright": "right"}[e.attend_left_right],
                             hearing_status=P.loc[lid, "hearing_status"].upper(),
                             has_in_ear=P.loc[lid, "ear_eeg"] == "Yes",
                             notes=f"masker_onset_s={m.t0:.3f}; onset_s={e.onset:.4f}"))
    return pd.DataFrame(rows)[COLS]


def listener_folds(listeners: list[str], k: int = 5, strata: dict | None = None) -> list[list[str]]:
    rng = np.random.default_rng(SEED)
    folds: list[list[str]] = [[] for _ in range(k)]
    groups = {}
    for lid in listeners:
        groups.setdefault((strata or {}).get(lid, "all"), []).append(lid)
    j = 0
    for g in sorted(groups):
        for lid in rng.permutation(sorted(groups[g])):
            folds[j % k].append(str(lid))
            j += 1
    return folds


def fold_hours(df: pd.DataFrame, half_a: set[str], dataset: str, k: int = 5) -> pd.DataFrame:
    """Two-dimensional split: train = train listeners x trials whose units are all in A, test = test listeners x all in B."""
    units = df.segment_id.str.split(";").apply(set)
    in_a = units.apply(lambda u: u <= half_a)
    in_b = units.apply(lambda u: not (u & half_a))
    folds = listener_folds(sorted(df.listener_id.unique()), k)
    rng = np.random.default_rng(SEED)
    out = []
    for i, test in enumerate(folds):
        train_l = [l for l in sorted(df.listener_id.unique()) if l not in test]
        val_l = set(rng.choice(train_l, size=max(1, round(len(train_l) / 5)), replace=False))
        is_test = df.listener_id.isin(test)
        is_val = df.listener_id.isin(val_l)
        h = df.duration_s / 3600
        out.append({
            "dataset": dataset, "fold": i,
            "train_hours": round(h[~is_test & ~is_val & in_a].sum(), 3),
            "val_hours": round(h[~is_test & is_val & in_a].sum(), 3),
            "test_hours": round(h[is_test & in_b].sum(), 3),
            "discarded_hours": round(h[~((~is_test & in_a) | (is_test & in_b))].sum(), 3),
        })
    return pd.DataFrame(out)


if __name__ == "__main__":
    which = sys.argv[1:] or ["earsaad"]
    INV.mkdir(parents=True, exist_ok=True)
    for ds in which:
        df = {"earsaad": earsaad_trials, "avgc": avgc_trials, "dtu2020": dtu2020_trials}[ds]()
        df.to_csv(INV / f"{ds}_trials.csv", index=False)
        print(ds, len(df), "trials,", df.listener_id.nunique(), "listeners,",
              round(df.duration_s.sum() / 3600, 2), "h")
