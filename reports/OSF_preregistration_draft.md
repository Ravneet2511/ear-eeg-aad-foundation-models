# OSF pre-registration draft: EEG foundation models for listener-independent auditory attention decoding on wearable electrodes

Template: OSF Preregistration (secondary data). Draft of 16 December 2026, prepared from `PROTOCOL.md`
and `DECISIONS.md`.

> **Owner actions before submission (remove this box afterwards)**
> 1. Author name, affiliation and ORCID in section 1.
> 2. Attach the split files and `SHA256SUMS` (section 4.3) as registration files.
> 3. Submit with "make public immediately"; write the DOI into `configs/osf_registration.txt`.

---

## 1. Study information

**Title.** Can EEG foundation models decode auditory attention from around-ear and in-ear electrodes in
unseen listeners? A listener- and content-disjoint evaluation with calibration and gaze controls.

**Author.** [name, affiliation, ORCID]. Sole author; no funding.

**Description.** A hearing device that follows the listener's attention needs a decoder that works on
electrodes in or around the ear, for a new user, after minutes of calibration. Linear decoders trained
across listeners fail on such electrodes. This study tests whether a self-supervised EEG foundation
model, CBraMod (LaBraM as a frozen probe only), closes that gap. All models are tested on listeners and
speech never seen in training. Results are reported whatever their direction.

**Hypotheses.**

| ID | Hypothesis | Test |
|---|---|---|
| P1 (primary) | On ear-EEG, adapted CBraMod (M2-adapt) gives lower per-listener MESD than the strongest task model (T*). DTU 2020 in-ear (n = 19) and Ear-SAAD around-ear (n = 15), pooled, n = 34. | One-sided Wilcoxon signed-rank, alpha = 0.05 |
| P2 (family 2) | With 1, 2 and 5 min of a new listener's data, M2-adapt reaches lower MESD than B2 calibrated on the same data (DTU 2020 E-in and S-full). | One-sided Wilcoxon per budget and setup, Holm over 6 tests |
| P3 (family 3) | On AV-GC-AAD (n = 13; MovingTargetNoise n = 11), decoders are above chance when gaze is incongruent with the attended talker; an EOG-only model and a direct left/right probe are at chance there. | Wilcoxon vs 50 %; TOST at +/-5 pp; Holm |
| P4 (estimate) | The M2-adapt vs T* difference is the same in hearing-impaired and normal-hearing listeners (DTU 2020 S-full, 22 + 22). | Linear mixed model MESD ~ model x group + PTA, random intercept per listener; 95 % CI |

T* is, per setup, the better of B1 and B2 by validation accuracy at 5 s, fixed in `configs/tstar.json`
before test scoring. A gain is credited to pretraining only if M2-adapt also beats A1 (same architecture,
random initialisation) on the P1 listeners.

Sensitivity at 80 % power, alpha = 0.05: P1 dz = 0.43; P2 dz = 0.60 (n = 19, Holm) and 0.38 (n = 44);
P3 dz = 0.85. P2 to P4 are reported mainly as effect sizes with confidence intervals.

## 2. Design

Observational re-analysis of public EEG datasets; no new participants. Within-listener comparison of
decoders on identical test windows.

**Task.** Two-talker match-mismatch: for each window the decoder receives the EEG and the attended and
competing envelopes in random order (seed 7) and names the attended one. Chance is 50 %.

**Models.**

| Code | Model | Setups |
|---|---|---|
| B1 | Ridge backward decoder, lags 0-400 ms | All |
| B2 | Dilated-convolution match-mismatch network (KU Leuven challenge baseline, PyTorch port) | All |
| M1-probe | LaBraM-Base, frozen, ridge probe | S-full, S-ear |
| M2-probe | CBraMod, frozen, PCA (32) + ridge | All |
| M2-adapt | CBraMod adapted end to end; recipe fixed at gate G1 | DTU 2020 S-full, S-ear, E-in; Ear-SAAD S-full, E-around, E-in; AV-GC-AAD S-full |
| A1 | M2-adapt with random initialisation | DTU 2020 E-in, S-full; Ear-SAAD E-around |
| EOG-only | B2 on EOG channels | AV-GC-AAD, DTU 2018 |

**M2-adapt recipe (gate G1, validation listeners only).** Candidates: (1) full fine-tuning with B2's
envelope encoder as head; (2) linear probe then full fine-tuning with layer-wise learning-rate decay;
(3) LoRA on attention projections. The recipe with the best validation accuracy at 5 s, averaged over
the P1 setups, is used everywhere. It is recorded before registration in `configs/m2_recipe.json`.

**Training.** AdamW; early stopping on validation accuracy at 5 s, patience 3; at most 10 epochs (A1 20).
Learning rate, weight decay and dropout from Optuna (8 trials, TPE, seed 20261214), tuned across datasets
(DTU 2020 settings on Ear-SAAD fold 0 and vice versa). Seeds 11, 22, 33 on the P1 setups, 11 and 22
elsewhere; per-listener MESD averaged over seeds.

**Calibration (P2).** From the fold's trained model, fine-tune on 1, 2 or 5 min of the test listener's
half-A data, score half B. Same minutes and steps for M2-adapt and B2.

## 3. Sampling plan

**Existing data: registration before analysis of any deep-model test result used for inference.**

| Dataset | Listeners | Use |
|---|---|---|
| DTU 2020 | 22 NH + 22 HI; in-ear for 19 | P1, P2, P4 |
| Ear-SAAD | 15 NH; scalp, around-ear, in-ear | P1 |
| AV-GC-AAD | 13 | P3 |
| DTU 2018, KUL v2.1 | 18, 16 | Linear reproduction; EOG-only model (DTU 2018) |

Sample size is fixed by the public datasets; no listener is excluded for performance.

**Knowledge of the data before registration.**
- Linear (B1) results and their null controls on all splits and setups (`reports/KC1_results.md`,
  `reports/KC2_results.md`). They show B1 at chance on in-ear EEG in both DTU 2020 and Ear-SAAD.
- Validation-listener results: frozen probes for all setups (`reports/KC3_results.md`) and
  hyperparameter tuning for B2, fine-tuned CBraMod and A1 on S-full (`configs/tuned/`).
- Two pipeline check runs (B2 and fine-tuned CBraMod, DTU 2020 S-full, fold 0, seed 11, untuned
  defaults) scored the fold-0 test partition on 15 December 2026. They exposed a confounded split, which
  was corrected (DECISIONS D-012). Their outputs are excluded from all results; every registered run is
  trained fresh. No ear-EEG test partition, no calibration data and no AV-GC-AAD test partition of a
  deep model had been scored at registration.

## 4. Variables and splits

### 4.1 Preprocessing
- Foundation-model stream: average reference per electrode group, 0.5-40 Hz, 200 Hz, microvolts / 100,
  bad channels masked.
- Baseline stream: 0.5-32 Hz, 64 Hz, z-scored per recording; B1 1-9 Hz.
- EOG regressed from scalp EEG after band-limiting (Ear-SAAD, DTU 2020).
- Envelopes 64 Hz: dataset-provided where available (DTU 2020 HI: CamEQ-amplified), else gammatone
  filterbank with power-law compression.

### 4.2 Electrode configurations (frozen)

| Setup | DTU 2020 | Ear-SAAD | AV-GC-AAD |
|---|---|---|---|
| S-full | 64 scalp | 29 scalp | 64 scalp |
| S-ear | FT7 FT8 T7 T8 TP7 TP8 P9 P10 | T7 T8 P7 P8 M1 M2 CP5 CP6 | FT7 FT8 T7 T8 TP7 TP8 P9 P10 |
| E-around | n/a | cEL1-cEL9, cER1-cER10 (19) | n/a |
| E-in | EXG3-EXG8 (6), 19 listeners | ELA ELB ELC ELE ELI ELT ERA ERB ERC ERE ERI ERT (12) | n/a |

### 4.3 Splits (frozen; files attached with checksums)
- Listeners into 5 folds (seed 20261214) x content halves A and B. Train: training listeners x A.
  Test: test listeners x B. Validation: one fifth of training listeners on A. Calibration: test
  listeners x A.
- Content unit: DTU 2020 audio item; Ear-SAAD stimulus file. A trial belongs to a half only if both of
  its items do.
- DTU 2020 halves balanced for attended-talker sex and side within 0.5 +/- 0.10; listener folds
  stratified by hearing status x in-ear availability.
- AV-GC-AAD split by listener only; windows crossing the side swap excluded.

```
6c5f78013be819474e28954dbce423b82b1e76bdbbb222384cda61ea1992f76c  dtu2020_fold0.csv
14bfbaf48f90e6b941073276bb48ea95c9353f5d8d83cbc03184687a332cff76  dtu2020_fold1.csv
14f215df112747fff0dcae87744dbdc4aa809b6291fc77e9675d24c6b2c57465  dtu2020_fold2.csv
0fa5e2c34b1d27438a004d0690ce0275eca44dee66949cbdd7a083a47ee015de  dtu2020_fold3.csv
ff3b9e862b33c478ecedd1135cf62f008c82f45123936cc12ac009ef19905aa8  dtu2020_fold4.csv
5692c55c97ecfc0c950432c0e9d1a099ab016132c438499402cb5c14466a9f56  earsaad_fold0.csv
449af123fd3575baeb8c3a32f168982f594e3734f4ec4dee8505c3b6c4d907d7  earsaad_fold1.csv
dedd4da636ca073cd4b7b5999b8c1e92c56b35cd12cd455d0d0cf5960eac0719  earsaad_fold2.csv
615371d53989a38934d402d499e09e8cf4bf37f8d40a39f6610485e6e78492b1  earsaad_fold3.csv
247365dff9dbc200eb11267122a7cdd36f256eb23465ec80f2217d247f90fc67  earsaad_fold4.csv
c498ccb1de3cf0afe3daa088771e977b6f920707f49277da53af85544a505f03  avgc_fold0.csv
be3b610c0a829de3a31c95143c94e21427cdcea2e915c00e7aa9a15a40b710b4  avgc_fold1.csv
f194d7bd47d5058ae025b29bb20334942c5da3209bb5250db4c9352ef2e035bc  avgc_fold2.csv
947f6cb000583c8c521e1118d766faea84cf89d12374cddf451da61fd9e5fc0f  avgc_fold3.csv
ac8792b07eca4b5607a73da84b377471579f3b90d70a7e1975e6938510797beb  avgc_fold4.csv
```

### 4.4 Outcomes
- **Primary:** per-listener MESD (Geirnaert, Francart and Bertrand 2020; N_min = 5, P0 = 0.8,
  c = 0.65) from accuracies at 1, 2, 5, 10, 20, 30 s.
- **Secondary:** accuracy per window length with window counts; expected calibration error at 5 s;
  parameters, peak GPU memory, GPU-hours.

## 5. Data exclusion
Single-talker trials; windows with more than 5 % NaN on valid channels; AV-GC-AAD windows crossing the
side swap; DTU 2020 trials without event markers (7); Ear-SAAD channel Fp1-cr. Exclusions are counted
per listener and window length. No listener is excluded for performance.

## 6. Analysis plan

### 6.1 Unit and aggregation
The listener. Seeds averaged per listener before any test. Identical fold files and test windows for all
models.

### 6.2 MESD cap
Undefined MESD (fewer than two grid points above 50 %) or values above **600 s** are set to 600 s for
every model; capped listeners are counted per model and setup and treated as ties.

### 6.3 Tests
- P1: one-sided Wilcoxon signed-rank on paired per-listener MESD (T* minus M2-adapt), alpha = 0.05;
  matched rank-biserial r; 95 % bootstrap CI over listeners (10,000 resamples). Pretraining check:
  M2-adapt vs A1 on the same listeners.
- P2 and P3: separate Holm families at alpha = 0.05; TOST at +/-5 pp for the equivalence parts of P3.
- P4: estimate with 95 % CI.
- Per-dataset estimates in a forest plot; P1 is the only pooled test.

### 6.4 Controls (reported whatever the outcome)
Circular shift (>= 30 s), mismatched segment and label shuffle for every trained model; EOG-only model;
AV-GC-AAD per condition. An above-chance control withdraws the confirmatory claim for that model.

### 6.5 Exploratory
Frozen vs adapted; electrode sweep S-full to E-in; EOG regressed at test time; learning curves over the
number of training listeners; region occlusion, lag profile, band-stop, Haufe patterns, error analysis.

## 7. Other
- **Gates:** G2 (B2 on DTU 2020 S-full within 5 pp of the published CoupleFlow 5-s accuracy) must pass
  before test scoring. KC5: all runs complete by 7 March 2027.
- **Budget:** 25 GPU-h on one 8 GB GPU; projected 19.5 GPU-h.
- **Changes after registration** are logged in `DECISIONS.md` and reported in the paper.
- **Release:** code and split index files (Zenodo); no dataset redistribution.
- **Ethics:** public, de-identified data collected under the original studies' approvals.
