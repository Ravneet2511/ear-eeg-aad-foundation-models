"""DTU 2020 (Fuglsang et al. 2020) loader -> canonical HDF5 (one file per listener x two-talker trial).

- EEG: BioSemi BDF at 512 Hz; 64 scalp channels, EOG EXG1-2, in-ear EXG3-8 (valid only if ear_eeg == Yes).
- Trial window: from masker onset to the end of the shorter stream (both talkers present), relative to the
  'targetonset' event; trials come from data/inventory/dtu2020_trials.csv (two-talker trials only).
- Order as in D-007: band-limit 0.5-40 Hz, then bad-channel detection, EOG regression on scalp only,
  then CAR per setup (scalp; in-ear).
- Envelopes: dataset-provided (512 Hz), CamEQ version for HI (the audio actually presented), resampled to 64 Hz.
"""
from __future__ import annotations

import sys
from pathlib import Path

import mne
import numpy as np
import pandas as pd
import scipy.io as sio

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.data.envelopes import resample_envelope  # noqa: E402
from src.data.load_earsaad import bad_channels  # noqa: E402
from src.data.preprocess import base_pipeline, common_average, fm_pipeline, regress_out, write_canonical  # noqa: E402
from src.utils.disk_guard import check  # noqa: E402

RAW = ROOT / "data" / "raw" / "dtu2020" / "ds-eeg-snhl"
OUT = ROOT / "data" / "canonical" / "dtu2020"
EOG = ["EXG1", "EXG2"]
IN_EAR = ["EXG3", "EXG4", "EXG5", "EXG6", "EXG7", "EXG8"]
S_EAR = ["FT7", "FT8", "T7", "T8", "TP7", "TP8", "P9", "P10"]
PTA_HZ = (500, 1000, 2000, 4000)


def pta(row: pd.Series) -> float:
    return float(np.mean([row[f"audiogram_{e}_ear_{f}Hz"] for e in ("right", "left") for f in PTA_HZ]))


def envelope_file(sub: str, kind: str, trial: str) -> dict:
    return sio.loadmat(RAW / "derivatives" / "stimuli" / f"sub{sub[4:]}" / kind / f"{kind[0]}{trial[1:]}.mat",
                       simplify_cells=True)["dat"]


def process_listener(lid: str, trials: pd.DataFrame, part: pd.Series) -> int:
    out_dir = OUT / lid
    todo = [t for t in trials.itertuples() if not (out_dir / f"{t.trial_id}.h5").exists()]
    if not todo:
        return len(trials)
    raw = mne.io.read_raw_bdf(RAW / lid / "eeg" / f"{lid}_task-selectiveattention_eeg.bdf",
                              preload=True, verbose="error")
    fs = raw.info["sfreq"]
    names = raw.ch_names
    scalp = names[:64]
    has_ear = part["ear_eeg"] == "Yes"
    keep = scalp + (IN_EAR if has_ear else [])
    ix = {n: i for i, n in enumerate(names)}
    data = raw.get_data(picks=[ix[n] for n in keep + EOG]) * 1e6  # volts -> microvolts
    del raw
    n_keep = len(keep)
    loc = {"scalp": list(range(64)), "in_ear": list(range(64, n_keep))}
    for t in todo:
        tgt, msk = envelope_file(lid, "target", t.trial_id), envelope_file(lid, "masker", t.trial_id)
        m0 = float(msk["t"][0])
        onset = float(t.notes.split("; onset_s=")[1])  # event onset of the target, s
        a = int(round((onset + m0) * fs))
        x = data[:, a:a + int(round(t.duration_s * fs))]
        eeg, eog = x[:n_keep].copy(), x[n_keep:]
        eeg = mne.filter.filter_data(eeg, fs, 0.5, 40.0, verbose="error")
        eog = mne.filter.filter_data(eog, fs, 0.5, 40.0, verbose="error")
        for g, idx in loc.items():
            if idx:
                sub_x = eeg[idx]
                sub_x[bad_channels(sub_x)] = np.nan
                eeg[idx] = sub_x
        eeg[loc["scalp"]] = regress_out(eeg[loc["scalp"]], eog)
        for g, idx in loc.items():
            if idx:
                eeg = common_average(eeg, idx)
        ts, ms = int(round(m0 * tgt["fs"])), 0  # align both envelopes to masker onset
        n_env = int(round(t.duration_s * tgt["fs"]))
        env_t = resample_envelope(np.asarray(tgt["feat"])[ts:ts + n_env], tgt["fs"])
        env_m = resample_envelope(np.asarray(msk["feat"])[ms:ms + n_env], msk["fs"])
        groups = {"S-full": scalp, "S-ear": S_EAR}
        if has_ear:
            groups["E-in"] = IN_EAR
        write_canonical(
            out_dir / f"{t.trial_id}.h5", eeg_fm=fm_pipeline(eeg, fs), eeg_base=base_pipeline(eeg, fs),
            eog=base_pipeline(eog, fs), fs_native=fs, ch_names=keep, ch_groups=groups,
            env_att=env_t, env_comp=env_m,
            meta=dict(dataset="dtu2020", listener_id=lid, trial_id=t.trial_id, segment_id=t.segment_id,
                      condition=t.condition, attended_talker=t.attended_talker, attended_side=t.attended_side,
                      side_swap_time_s=-1.0, hearing_status=t.hearing_status, pta_db=pta(part),
                      licence="CC-BY-4.0", window="masker onset to end of shorter stream",
                      envelope_source="dataset-provided 512 Hz (CamEQ for HI)",
                      n_bad=int(np.isnan(eeg).all(axis=1).sum())))
    return len(trials)


def main(lids: list[str]) -> None:
    inv = pd.read_csv(ROOT / "data" / "inventory" / "dtu2020_trials.csv")
    P = pd.read_csv(RAW / "participants.tsv", sep="\t").set_index("participant_id")
    lids = lids or sorted(inv.listener_id.unique())
    check(0.12 * len(lids), "canonical_dtu2020")
    for lid in lids:
        n = process_listener(lid, inv[inv.listener_id == lid], P.loc[lid])
        print("sub", lid, n, "trials", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
