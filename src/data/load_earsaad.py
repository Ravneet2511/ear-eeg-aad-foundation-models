"""Ear-SAAD loader -> canonical HDF5 (one file per listener x trial).

Follows the dataset authors' preprocessFromBIDS.m for alignment and referencing:
- EEG trial = events onset .. onset + 600 s at 1000 Hz;
- stimulus WAVs: stereo -> mono, first 5 s removed, then aligned to the trial start;
- CAR per setup (scalp; around-ear; in-ear), Fp1-cr excluded (D-003);
- EOG regressed from scalp EEG only (per trial).
Bad-channel detection: channels with robust z-scored log-variance > 5 or flat are set to NaN
(ASR from the authors' script is not used; see DECISIONS.md).
"""
from __future__ import annotations

import sys
from pathlib import Path

import mne
import numpy as np
import pandas as pd
from scipy.io import wavfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.data.envelopes import envelope  # noqa: E402
from src.data.preprocess import (base_pipeline, common_average, fm_pipeline,  # noqa: E402
                                 regress_out, write_canonical)
from src.utils.disk_guard import check  # noqa: E402

RAW = ROOT / "data" / "raw" / "earsaad" / "bids_dataset"
OUT = ROOT / "data" / "canonical" / "earsaad"
STIM_SKIP_S = 5.0


def bad_channels(x: np.ndarray) -> np.ndarray:
    lv = np.log(np.var(x, axis=1) + 1e-12)
    med = np.median(lv)
    mad = np.median(np.abs(lv - med)) * 1.4826 + 1e-9
    return (np.abs(lv - med) / mad > 5) | (np.var(x, axis=1) < 1e-6)


_env_cache: dict[str, np.ndarray] = {}


def stim_env(name: str) -> np.ndarray:
    if name not in _env_cache:
        fs, y = wavfile.read(RAW / "stimuli" / name)
        y = y.astype(np.float64)
        y = y[int(STIM_SKIP_S * fs):]
        _env_cache[name] = envelope(y, fs)
    return _env_cache[name]


def process_listener(sub: int, groups: dict) -> list[Path]:
    d = RAW / f"sub-{sub:02d}" / "ses-01" / "eeg"
    stem = f"sub-{sub:02d}_ses-01_task-selectiveAttention_"
    raw = mne.io.read_raw_eeglab(d / f"{stem}eeg.set", preload=True, verbose="error")
    data = raw.get_data() * 1e6  # volts -> microvolts
    fs = raw.info["sfreq"]
    names = raw.ch_names
    ev = pd.read_csv(d / f"{stem}events.tsv", sep="\t")
    ix = {n: i for i, n in enumerate(names)}
    sets = {g: [ix[c] for c in chs] for g, chs in groups.items()}
    eog_ix = [ix[c] for c in ("EOG2", "EOG3", "EOG4")]
    keep = sets["scalp"] + sets["around_ear"] + sets["in_ear"]
    out_names = [names[i] for i in keep]
    paths = []
    for tr in ev.itertuples():
        a = int(round(tr.onset * fs))
        x = data[:, a:a + int(round(tr.duration * fs))]
        eeg, eog = x[keep].copy(), x[eog_ix]
        # Band-limit before bad-channel detection and EOG regression (authors' order: filter, then regress).
        # Regressing on broadband data lets drifts dominate the weights and damages the 1-9 Hz band (D-007).
        eeg = mne.filter.filter_data(eeg, fs, 0.5, 40.0, verbose="error")
        eog = mne.filter.filter_data(eog, fs, 0.5, 40.0, verbose="error")
        loc = {g: [out_names.index(names[i]) for i in sets[g]] for g in ("scalp", "around_ear", "in_ear")}
        for g in loc:  # bad channels per setup
            sub_x = eeg[loc[g]]
            sub_x[bad_channels(sub_x)] = np.nan
            eeg[loc[g]] = sub_x
        eeg[loc["scalp"]] = regress_out(eeg[loc["scalp"]], eog)
        for g in loc:
            eeg = common_average(eeg, loc[g])
        files = tr.stim_file.split(";")
        att = [f for f in files if f.startswith(tr.attended_speaker)][0]
        comp = [f for f in files if f != att][0]
        eeg_fm, eeg_base = fm_pipeline(eeg, fs), base_pipeline(eeg, fs)
        eog64 = base_pipeline(eog, fs)
        p = OUT / f"sub-{sub:02d}" / f"{tr.trial_type}.h5"
        write_canonical(
            p, eeg_fm=eeg_fm, eeg_base=eeg_base, eog=eog64, fs_native=fs, ch_names=out_names,
            ch_groups={"S-full": groups["scalp"], "E-around": groups["around_ear"],
                       "E-in": groups["in_ear"], "S-ear": groups["s_ear"]},
            env_att=stim_env(att), env_comp=stim_env(comp),
            meta=dict(dataset="earsaad", listener_id=f"sub-{sub:02d}", trial_id=tr.trial_type,
                      segment_id=";".join(sorted(f.replace(".wav", "") for f in files)),
                      condition="video" if tr.video_condition == "yes" else "crosshair",
                      attended_talker=tr.attended_speaker, attended_side=tr.attended_ear,
                      side_swap_time_s=-1.0, hearing_status="NH", pta_db=np.nan,
                      licence="CC-BY-NC-SA-4.0 (stricter of two stated; D-001)",
                      n_bad=int(np.isnan(eeg).all(axis=1).sum())))
        paths.append(p)
    return paths


def main(subs: list[int]) -> None:
    import yaml
    c = yaml.safe_load(open(ROOT / "configs" / "constants.yaml"))["datasets"]["earsaad"]
    groups = {"scalp": c["channels"]["scalp"], "around_ear": c["channels"]["around_ear"],
              "in_ear": c["channels"]["in_ear"], "s_ear": c["s_ear_candidates"]}
    check(0.4 * len(subs), "canonical_earsaad")
    for s in subs:
        done = OUT / f"sub-{s:02d}"
        if done.exists() and len(list(done.glob("*.h5"))) == 6 and not list(done.glob("*.tmp.h5")):
            print("sub", s, "6 trials (exists)", flush=True)
            continue
        print("sub", s, len(process_listener(s, groups)), "trials", flush=True)


if __name__ == "__main__":
    main([int(a) for a in sys.argv[1:]] or list(range(1, 16)))
