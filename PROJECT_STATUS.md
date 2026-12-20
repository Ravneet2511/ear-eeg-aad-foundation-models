# EEG foundation models for auditory attention decoding on wearable electrodes: status and instructions

Status as of 20 December 2026. All registered analyses are scored on test data: P1 not supported
(`reports/P1_result.md`); S4, P2, P3, P4, test-time controls and frozen probes in `reports/EXTRA_results.md`
(D-021 T* for DTU S-full, D-022 Ear-SAAD probe features). Manuscript: `paper/main.tex` compiles to
`paper/main.pdf` with tectonic (conda env `tex`). Open: author name, affiliation, email, funding line and venue.

Read this file first. `PROTOCOL.md` is the protocol of record. `DECISIONS.md` lists the implementation
decisions with their evidence.

---

## 1. Study in one paragraph

Can a pretrained EEG foundation model (CBraMod; LaBraM as a frozen probe only) decode auditory attention
from around-ear and in-ear electrodes in listeners and speech never seen in training, with at most a few
minutes of calibration? Two-talker match-mismatch decoding; chance 50 %.
- **Primary P1:** per-listener MESD, adapted CBraMod (M2-adapt) vs the strongest task model (T*, best of
  B1/B2 on validation), on DTU 2020 in-ear (19) + Ear-SAAD around-ear (15), n = 34, one-sided Wilcoxon.
- **P2:** calibration with 1, 2, 5 min of a new listener. **P3:** gaze-incongruent attention (AV-GC-AAD)
  with EOG-only control. **P4:** hearing-impaired vs normal-hearing (DTU 2020).
- **Datasets:** DTU 2020 (22 NH + 22 HI), Ear-SAAD (15), AV-GC-AAD (13); DTU 2018 and KUL for the linear
  reproduction (DTU 2018 also for the EOG-only model).
- **Budget:** 25 GPU-h on an 8 GB GPU, 100 GB of storage.

---

## 2. What has been done

### 2.1 Environment
- Conda env `eegaad` at `C:\Users\LENOVO\miniconda3\envs\eegaad`, defined in `environment.yml`.
  It contains Python 3.11, torch 2.5.1 + CUDA 12.4, mne 1.13, h5py, optuna, mlflow and timm.
- GPU checked: RTX 4060 Laptop, 8 GB.
- **All 31 tests pass** (`tests/`), including GPU smoke tests:
  - CBraMod full fine-tuning (batch 32, 10-s windows) peaks at **1.46 GiB**.
  - LaBraM loads; only `fc_norm`, which the project does not use, is missing.
- Foundation-model weights are in `data/weights/` (CBraMod, LaBraM-base). The vendored MIT code is in `src/models/vendor/`.

### 2.2 Data (all downloads complete, checksums verified)
| Dataset | Raw (GB) | Canonical HDF5 | Notes |
|---|---|---|---|
| Ear-SAAD | 15 | done, 1.8 GB (15 × 6 trials) | envelopes computed from the WAVs |
| DTU 2020 | 29 | done, 2.6 GB (1,401 two-talker trials) | envelopes provided by the dataset |
| AV-GC-AAD | 1.9 | done, 2.3 GB (99 trials) | envelopes provided by the dataset |
| KUL v2.1 | 4.9 | npz cache only (`data/cache/kul`) | linear only |
| DTU 2018 | 18 (includes EEG.zip, 16 GB) | not yet | linear only; EEG.zip only for EOG |

Disk use is about **76 GB of the 100 GB cap** (abort level 90 GB). Step 3 frees about 23 GB:
convert KUL and DTU 2018 to the canonical format, then delete their raw files.

### 2.3 Inventories and splits (`data/inventory/`, `data/splits/`)
- **Ear-SAAD:** the content unit is a single stimulus file (D-002). The 12 files are split 6/6 into halves.
  Every fold has at least 3.0 h of training data.
- **DTU 2020:** 78 audio items: 46 target and 32 masker stories. Target–masker pairings differ by
  listener, so the content unit is the audio item (D-009).
  - Halves were chosen by a seeded swap search (seed 20261214), with attended-talker sex and side
    balanced within 0.5 ± 0.10 in each half as a hard constraint (D-012).
  - Every fold has at least **5.93 h of training** and 1.57 h of test data.
  - Listener folds are stratified by hearing status × in-ear availability.
- **AV-GC-AAD:** split by listener only (one content group), as the protocol specifies. Each fold has 10–11.5 h of training data.
- **Leakage tests pass** for all three datasets (`tests/test_splits.py`).

### 2.4 Gates (PROTOCOL.md 6)
| Gate | Result | Evidence |
|---|---|---|
| KC0 novelty | **Provisional pass**; owner runs Scopus/Xplore; MindMix and ICLR 2026 protocols to check | `reports/KC0_novelty_note.md` |
| KC0b training EEG per fold | **Pass** (Ear-SAAD 3.0 h, DTU 2020 5.93 h, AV-GC-AAD >= 10 h) | `data/splits/*_split_meta.yaml` |
| KC1 linear reproduction | **Pass** on DTU 2018, KUL and Ear-SAAD (all within +/-5 pp) | `reports/KC1_results.md` |
| KC2 B1 nulls | **Pass**: all 3 nulls in all 9 setups | `reports/KC2_results.md` |
| KC3 frozen probe (validation) | **Pass**: CBraMod probe above chance on S-full (DTU 2020 0.546, Ear-SAAD 0.553) and on Ear-SAAD E-around (0.540) and E-in (0.524) | `reports/KC3_results.md` |
| KC4 compute | **Pass** (3.5 spent + 19.5 projected = 23 GPU-h) | `reports/compute_trial.md` |
| G1 M2-adapt recipe | not started | |
| G2 B2 within 5 pp of CoupleFlow (79.6 % at 5 s, DTU 2020) | checked on test after registration; must pass before inference | |
| G3 registration | owner | `reports/OSF_preregistration_draft.md` |
| KC5 runs done by 7 Mar 2027 | open | |

### 2.5 Listener-independent, content-disjoint B1 (`src/b1_li.py`)
| Dataset | Setup | Acc. at 5 s | Acc. at 30 s | Median MESD (s) |
|---|---|---|---|---|
| DTU 2020 | S-full | 68.0 % | 85.0 % | 16.3 |
| DTU 2020 | S-ear | 61.2 % | 71.0 % | 51.5 |
| DTU 2020 | E-in | 50.0 % | 54.9 % | n/a (near chance) |
| Ear-SAAD | S-full | 54.8 % | 64.3 % | 140 |
| Ear-SAAD | S-ear | 54.9 % | 59.1 % | 167 |
| Ear-SAAD | E-around | 52.6 % | 58.8 % | 145 |
| Ear-SAAD | E-in | 50.7 % | 50.3 % | n/a (near chance) |
| AV-GC-AAD | S-full | 57.7 % | 67.6 % | 97 |
| AV-GC-AAD | S-ear | 55.6 % | 63.6 % | 189 |

### 2.6 KC2 null controls on B1
**Pass.** Circular shift, mismatched segment and permuted targets are all at chance in all 9 setups
(`reports/KC2_results.md`). Null 3 needed four fixes to be a valid null; the history is in D-010 and
its three addenda, and it is written up for the methods section in the KC2 report.

### 2.6b Training code
- `src/data/windows.py`: window generation; `src/train.py`: B2, fine-tuned CBraMod and A1 training with
  early stopping, test-grid scoring, checkpoints, GPU ledger and MLflow (SQLite, `mlruns/mlflow.db`);
  `src/tune.py` and `scripts/run_tuning.py`: Optuna studies; `scripts/run_queue.py`: resumable run queues.
- `src/train.py` and `src/probe.py` refuse test scoring until `configs/osf_registration.txt` exists.
- Tuning (48 trials, validation only, `configs/tuned/`): best 5-s validation accuracy, fine-tuned CBraMod
  with the 3-token linear head 0.577 (DTU 2020) / 0.601 (Ear-SAAD); A1 0.596 / 0.617; B2 0.931 / 0.890.
  Validation listeners hear training content, so these values are optimistic. The CBraMod result is the
  reference recipe for G1.
- Two pipeline check runs scored DTU 2020 fold-0 test data on 15 Dec (D-013); outputs quarantined in
  `reports/runs/_pre_registration_smoke/`, excluded from all results, disclosed in the registration.

### 2.7 Implementation decisions (`DECISIONS.md`)
| ID | Decision |
|---|---|
| D-001 | Ear-SAAD licence: CC BY-NC-SA applied |
| D-002 | Ear-SAAD content unit = single file |
| D-003 | Ear-SAAD: Fp1-cr excluded |
| D-004 | DTU 2020 downloaded by parallel byte ranges |
| D-005 | DTU 2020 raw budget 29 GB |
| D-006 | Envelope filterbank runs at 16 kHz |
| D-007 | Ear-SAAD: filter before EOG regression |
| D-008 | AV-GC-AAD: trials matched by conditionID |
| D-009 | DTU 2020 content unit = audio item; split found by local search |
| D-010 | Null-3 for B1 = permuted targets |
| D-012 | DTU 2020 split with sex and side balance as hard constraints |
| D-013 | Two pipeline check runs scored DTU 2020 fold-0 test (disclosed; guard added) |
| D-014 | MESD cap 600 s |

---

## 3. What to do next (in this order)

### Step 1: G1, M2-adapt recipe comparison (validation only, about 4 GPU-h)
1. Implement in `src/train.py` (model `m2adapt`, flag `--recipe`): (a) full fine-tuning with B2's
   envelope encoder and context as head; (b) LP-FT with layer-wise learning-rate decay; (c) LoRA on the
   attention projections.
2. Tune each on the P1 setups (DTU 2020 E-in, Ear-SAAD E-around), cross-dataset as in `src/tune.py`.
3. Tune A1 with the winning recipe on the same setups.
4. Write `configs/m2_recipe.json` and `configs/tstar.json` (best of B1/B2 per setup by validation 5-s
   accuracy). Report G1 in `reports/G1_results.md`.

### Step 2: G2, B2 strength
G2 compares B2 on DTU 2020 S-full test with CoupleFlow (79.6 % at 5 s). It needs test data, so it runs
first after registration, before any other test scoring. If it fails, B2 is fixed (receptive field,
envelope encoder, epochs) and rerun before inference.

### Step 3: free disk and build the EOG-only data
1. Canonical HDF5 for KUL and DTU 2018 (loaders not yet written; base stream, 64 Hz; DTU 2018 EOG from
   EEG.zip channels 67-72).
2. Run the data tests, then delete `data/raw/kul` and `data/raw/dtu2018`.
   **This cannot be undone; confirm with the owner first.**

### Step 4: registration (G3, owner)
Fill and submit `reports/OSF_preregistration_draft.md`; write the DOI into `configs/osf_registration.txt`.

### Step 5: main runs (PROTOCOL.md 5 and 8)
1. B2 on all setups; M2-adapt on 7 setups; A1 on 3; seeds as in the protocol.
2. Probe test scoring (`python -m src.probe ... --test`).
3. P2 calibration runs; S1 learning curves.
4. Controls on every trained model; EOG-only model; AV-GC-AAD per condition.

### Step 6: analysis and paper
1. `src/stats.py`: P1 (primary), Holm families P2 and P3, TOST, bootstrap CIs, P4 mixed model.
2. Explainability; `src/report.py` for figures and tables.
3. Manuscript, citation audit, fresh-clone reproduction test, Zenodo release, submission.

### Owner actions
- Run the **Scopus / IEEE Xplore search** for KC0. The query is in `reports/KC0_novelty_note.md`.
- **OSF pre-registration** (Step 4).
- Ask the Ear-SAAD authors which licence governs (D-001).
- No ethics letter is needed: the study uses public, de-identified data only. The paper still needs an
  ethics statement citing each dataset's original approval. Sole author, so CRediT roles are not needed.

---

## 4. How to run things

All long jobs go through `ctl.py`. Jobs are idempotent: a stopped job restarts and skips finished work.
```
python ctl.py status
python ctl.py start <name> -- <command ...>
python ctl.py pause all | resume all | stop all | restart all
```
Double-click helpers in the project folder: `STATUS.bat`, `PAUSE_ALL.bat`, `RESUME_ALL.bat`,
`STOP_ALL.bat`, `RESTART_ALL.bat`.

Common commands (use the env Python: `C:\Users\LENOVO\miniconda3\envs\eegaad\python.exe -X utf8`):
```
python -m pytest -q tests                                  # all tests
python src/data/inventory.py dtu2020|earsaad|avgc           # trial inventories
python src/data/splits.py dtu2020 39 0.8 hearing_status+has_in_ear   # split (seeded)
python src/data/load_earsaad.py | load_dtu2020.py | load_avgc.py      # canonical HDF5
python -m src.repro_b1 dtu2018|kul|earsaad_scalp            # KC1 reproduction
python -m src.b1_li dtu2020 S-full [--only-null3]          # B1 listener-independent + nulls
```
Channel groups in the canonical files:
- **Ear-SAAD:** `S-full`, `S-ear`, `E-around`, `E-in`
- **DTU 2020:** `S-full`, `S-ear`, `E-in` (19 listeners only)
- **AV-GC-AAD:** `S-full`, `S-ear`, `EOG`

---

## 5. File map
| Path | Purpose |
|---|---|
| `configs/constants.yaml` | Confirmed dataset facts, KC1 targets, model commits |
| `src/data/` | Downloaders (`download*.py`, `tar_index.py`, `httpzip.py`, `fetch_*`), loaders (`load_*.py`), `preprocess.py`, `envelopes.py`, `inventory.py`, `splits.py` |
| `src/models/` | `b1_linear.py`, `b2_dilated.py`, `heads.py`, `fm_wrappers.py`, `vendor/` |
| `src/evaluate.py`, `src/stats.py` | Accuracy grid, MESD (own implementation), statistics |
| `src/repro_b1.py`, `src/b1_li.py` | KC1 reproduction; listener-independent B1 + nulls |
| `reports/` | KC0, KC1 notes; `tables/` result CSVs; `disk_ledger.csv` |
| `data/` (git-ignored) | raw, canonical, cache, inventory, splits, weights |
| `logs/` | job logs and `jobs.json` (ctl registry) |

---

## 6. Exporting or moving the project
- `data/` is git-ignored because the datasets are licensed. Copy `data/inventory/` and `data/splits/` by hand:
  they are small and they are the released index files. Raw data must be downloaded again on a new machine
  (`src/data/download*.py`, `fetch_*`).
- The git repository has **no commits yet**. Make the first commit before exporting. Do not commit `data/`, `logs/` or any secrets.
- Recreate the env with `conda env create -f environment.yml`.

## 7. Known pitfalls on this machine
- Run Python with `-X utf8`. Without it, Windows cp1252 breaks on non-ASCII text, and one report file was wiped by such an encoding error.
- Zenodo answers 429 when there are too many parallel requests. The downloaders back off and retry, so keep parallel connections at 8 or fewer.
- Windows reuses process IDs, so `ctl.py status` can show an old finished job as "running" (for example `canon_earsaad_a`). Trust the log tail instead.
- scipy's LAPACK routines (e.g. `scipy.linalg.lu`, used by sklearn's randomized SVD) crash the `eegaad` env
  with 0xc06d007f. Use numpy or torch linear algebra instead (`src/probe.py` uses `torch.pca_lowrank`).
- AV-GC-AAD `.mat` files: the data follow the `conditionID` order, not `randomization` (D-008). Select channels by label (D-011).
- DTU 2020 trial numbers do not identify content. Use `data/inventory/dtu2020_audio_items.csv`.
