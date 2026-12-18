"""AV-GC-AAD loader -> canonical HDF5.

Public release is preprocessed (1-40 Hz Chebyshev II, 128 Hz, unreferenced, microvolts). Average
reference over the 64 EEG channels is applied here (README). The FM pipeline therefore upsamples
128 -> 200 Hz; content above 40 Hz is absent (PROTOCOL.md).
Envelopes are the provided attended/unattended envelopes (128 Hz) resampled to 64 Hz.
The 5-min side swap time is stored; windows crossing it are excluded later (windows.py).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import scipy.io as sio

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.data.envelopes import resample_envelope  # noqa: E402
from src.data.preprocess import base_pipeline, fm_pipeline, write_canonical  # noqa: E402
from src.utils.disk_guard import check  # noqa: E402

RAW = ROOT / "data" / "raw" / "avgc"
OUT = ROOT / "data" / "canonical" / "avgc"
BIOSEMI64 = ["Fp1", "AF7", "AF3", "F1", "F3", "F5", "F7", "FT7", "FC5", "FC3", "FC1", "C1", "C3", "C5", "T7", "TP7",
             "CP5", "CP3", "CP1", "P1", "P3", "P5", "P7", "P9", "PO7", "PO3", "O1", "Iz", "Oz", "POz", "Pz", "CPz",
             "Fpz", "Fp2", "AF8", "AF4", "AFz", "Fz", "F2", "F4", "F6", "F8", "FT8", "FC6", "FC4", "FC2", "FCz", "Cz",
             "C2", "C4", "C6", "T8", "TP8", "CP6", "CP4", "CP2", "P2", "P4", "P6", "P8", "P10", "PO8", "PO4", "O2"]
S_EAR = ["FT7", "FT8", "T7", "T8", "TP7", "TP8", "P9", "P10"]  # near-ear BioSemi-64 subset (frozen before runs)


def process(path: Path) -> int:
    d = sio.loadmat(path, simplify_cells=True)
    lid = str(d["subjID"]).replace("2024-AV-GC-AAD-", "")
    fs = float(d["fs"])
    n = 0
    # data/metadata/stimulus follow d["conditionID"]; "randomization" is in a different order for 9 of
    # 13 listeners and lists trials that are missing from the data (sub14 FixedVideo2). Match by name.
    rand = {r["conditionID"]: r for r in d["randomization"]}
    for i, cid in enumerate(np.atleast_1d(d["conditionID"])):
        r = rand[str(cid)]
        assert r["conditionID"] == str(cid)
        p = OUT / lid / f"{r['conditionID']}.h5"
        if p.exists():
            n += 1
            continue
        hdr = d["metadata"][i]["FileHeader"]
        raw_labels = [c["Label"] for c in hdr["Channels"]]
        x = np.asarray(d["data"][i], dtype=np.float64).T  # (channels, T) microvolts
        assert x.shape[0] == len(raw_labels)
        # Select by label, not position: sub16 has 63 scalp channels (no P9), so positions shift (D-011).
        eog_ix = [j for j, ch in enumerate(raw_labels) if ch.startswith("EXG")]
        eog = x[eog_ix]
        eeg = np.full((64, x.shape[1]), np.nan)
        for j, ch in enumerate(BIOSEMI64):
            if ch in raw_labels:
                eeg[j] = x[raw_labels.index(ch)]
        labels = BIOSEMI64 + [raw_labels[j] for j in eog_ix]
        good = np.isfinite(eeg).all(axis=1)
        eeg[good] -= eeg[good].mean(axis=0, keepdims=True)  # average reference over recorded channels
        env_a = resample_envelope(d["stimulus"]["attendedEnvelopes"][i], fs)
        env_u = resample_envelope(d["stimulus"]["unattendedEnvelopes"][i], fs)
        side = {"L": "left", "R": "right"}[r["first_attended_side"]]
        write_canonical(
            p, eeg_fm=fm_pipeline(eeg, fs), eeg_base=base_pipeline(eeg, fs), eog=base_pipeline(eog, fs),
            fs_native=fs, ch_names=labels[:64],
            ch_groups={"S-full": labels[:64], "S-ear": S_EAR, "EOG": labels[64:68]},
            env_att=env_a, env_comp=env_u,
            meta=dict(dataset="avgc", listener_id=lid, trial_id=r["conditionID"],
                      segment_id=";".join(sorted([r["left"], r["right"]])),
                      condition=r["conditionID"].rstrip("12"),
                      attended_talker=r["left"] if side == "left" else r["right"],
                      attended_side=side, side_swap_time_s=float(r["switch_times"]),
                      hearing_status="NH", pta_db=np.nan, licence="CC-BY-SA-4.0",
                      eeg_band_native="1-40 Hz (preprocessed release)"))
        n += 1
    return n


def main() -> None:
    files = sorted(RAW.glob("*_preprocessed.mat"))
    check(0.15 * len(files), "canonical_avgc")
    for f in files:
        print(f.name, process(f), "trials", flush=True)


if __name__ == "__main__":
    main()
