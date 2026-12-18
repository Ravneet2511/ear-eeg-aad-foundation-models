# Study protocol: EEG foundation models for auditory attention decoding on wearable electrodes

Version of 18 December 2026, frozen before any test scoring. This file is the protocol of record. `DECISIONS.md` records the
implementation decisions taken while building the pipeline; `PROJECT_STATUS.md` records progress.

---

## 1. Question

Can a pretrained EEG foundation model make auditory attention decoding (AAD) work on the electrodes a
hearing device can carry (around-ear and in-ear), for listeners it has never seen, on speech it has
never heard, with at most a few minutes of calibration?

A listener faces two talkers. From a short window of EEG and the two speech envelopes, the decoder names
the attended talker (match-mismatch; chance 50 %). Linear decoders do this well on full-scalp EEG but
fail on ear electrodes across listeners: our listener-independent linear baseline is at chance on in-ear
EEG in both DTU 2020 and Ear-SAAD. Self-supervised EEG models were pretrained on thousands of hours of
scalp EEG, and a frozen CBraMod probe already carries attention information on Ear-SAAD in-ear and
around-ear EEG (validation, `reports/KC3_results.md`). Whether that becomes a usable decoder is the
question.

### 1.1 Position relative to published work

| Work | Covers | Leaves open |
|---|---|---|
| Alavi & Williamson, CoupleFlow (arXiv 2610.32950, 2026) | Content-disjoint, listener-independent AAD on 9 scalp EEG/MEG sets incl. DTU 2020 with hearing-impaired listeners; null tests; strong task-specific decoder | Foundation models; ear-EEG; gaze-incongruent attention (AV-GC-AAD excluded) |
| "Are EEG foundation models worth it?" (ICLR 2026) | Foundation models vs task models across EEG tasks incl. DTU cocktail party | Ear-EEG; calibration with minutes of a new listener's data; strict content-disjoint AAD |
| MindMix (2026) | Multimodal foundation model; LaBraM and CBraMod as AAD baselines | Ear-EEG; split protocol to be checked |
| Geirnaert et al., Ear-SAAD (Sci. Rep. 2025) | Around-ear and in-ear AAD, per-listener linear decoders | Listener-independent decoding; pretrained models |

Content-disjoint, listener-independent evaluation is taken as the standard, not claimed as new.

### 1.2 Known at registration (validation only)

No test listener or test partition has been scored by any deep model (one disclosed pipeline check,
DECISIONS.md D-013). The following validation results are known and stated here so the test analysis
cannot be tuned to them:
- Gate G1 failed on the content-disjoint validation cell (`reports/G1_results.md`): at 5 s, all deep
  models were at 0.47-0.53 on DTU 2020 E-in and Ear-SAAD E-around; M2-adapt beat A1 by 1.0 pp.
- Two stimulus shortcuts were found and removed before freezing (D-015 Ear-SAAD talker roles; D-016
  DTU 2020 target/masker envelope texture). With them, deep models reached 0.68 (DTU E-in) and 0.95-0.98
  (Ear-SAAD) without attention information. A third (attended-talker sex, D-012) was removed earlier.
- B2 on DTU 2020 S-full reached 0.72 at 5 s on the validation cell (`reports/B2_G2_check.md`).

---

## 2. Hypotheses

| ID | Hypothesis | Data | Test |
|---|---|---|---|
| **P1 (primary)** | On ear-EEG, the adapted foundation model (M2-adapt) gives lower per-listener MESD than the strongest task model (T*). | DTU 2020 E-in (n = 19) and Ear-SAAD E-around (n = 15), pooled, n = 34 | One-sided Wilcoxon signed-rank on paired per-listener MESD, alpha = 0.05 |
| P2 (family 2) | With 1, 2 and 5 min of a new listener's data, M2-adapt reaches lower MESD than B2 given the same data. | DTU 2020 E-in and S-full | One-sided Wilcoxon per budget and setup, Holm over 6 tests |
| P3 (family 3) | On AV-GC-AAD, decoders are above chance when gaze is incongruent with the attended talker; an EOG-only model and a direct left/right probe are at chance there. | AV-GC-AAD (n = 13; MovingTargetNoise n = 11) | Wilcoxon vs 50 %; TOST at +/-5 pp for the EOG-only model and the left/right probe; Holm |
| P4 (estimate) | The M2-adapt vs T* difference is the same in hearing-impaired and normal-hearing listeners. | DTU 2020 S-full (22 NH + 22 HI) | Linear mixed model, MESD ~ model x group + PTA, random intercept per listener; estimate with 95 % CI |

Supplementary (descriptive, no test): S1 learning curves over the number of training listeners (5, 10,
20, all) on DTU 2020 S-full and E-in; S2 all setups and window lengths for every model; S3
explainability (section 7); S4 shortcut inflation: B2 and M2-adapt trained with attended-vs-competing
negatives and on the superseded Ear-SAAD split, scored on the same cells as the main models, to measure
how much each shortcut inflates accuracy (validation and test, reported side by side).

**T\*** is chosen per setup on validation listeners before any test scoring: the better of B1 and B2 by
validation accuracy at 5 s. The choice is written to `configs/tstar.json`.

**Sensitivity** (80 % power, alpha = 0.05, noncentral t; Wilcoxon slightly lower): P1 detects dz = 0.43
(n = 34); P2 dz = 0.60 at Holm-adjusted alpha (n = 19) and 0.38 (n = 44); P3 dz = 0.85 (n = 13).
P2 to P4 are reported mainly as effect sizes with confidence intervals.

**Inference.** P1 is supported if p < 0.05 and the median paired difference favours M2-adapt. A gain is
credited to pretraining only if M2-adapt also beats A1 (same architecture, random initialisation) on
the P1 listeners (one-sided Wilcoxon). A null P1 is reported as such.

---

## 3. Data

| Dataset | Listeners | Electrodes | Use | Source |
|---|---|---|---|---|
| DTU 2020 (Fuglsang et al.) | 22 NH + 22 HI | 64 scalp; in-ear for 19 | P1, P2, P4, S1 | Zenodo 10.5281/zenodo.3618205 |
| Ear-SAAD (Geirnaert et al. 2025) | 15 NH | 29 scalp, 19 around-ear, 12 in-ear | P1, S2 | Zenodo 16536441 |
| AV-GC-AAD | 13 | 64 scalp, EOG | P3 | public release |
| DTU 2018 (Fuglsang et al. 2017) | 18 | 64 scalp, EOG | KC1; EOG-only model | Zenodo |
| KUL v2.1 | 16 | 64 scalp | KC1 only | Zenodo |

Public, de-identified data collected under the original studies' approvals. No redistribution; the
release contains code and split index files only.

---

## 4. Task, preprocessing and splits

**Task.** Two-talker match-mismatch. Each decision window gives the decoder the EEG and the attended and
competing envelopes over the same span, in an order randomised per window (seed 7). Single-talker trials
are excluded. Window grid: 1, 2, 5, 10, 20, 30 s; no window is longer than its test trial.

**Preprocessing.**
- Foundation-model stream: average reference per electrode group, band-pass 0.5-40 Hz, 200 Hz,
  microvolts divided by 100, no z-scoring, bad channels masked.
- Baseline stream: 0.5-32 Hz, 64 Hz, z-scored per recording; B1 additionally filters 1-9 Hz.
- EOG regressed from scalp EEG after band-limiting (Ear-SAAD, DTU 2020).
- Envelopes at 64 Hz: dataset-provided where available (DTU 2020: CamEQ-amplified for HI listeners);
  otherwise a 19-band gammatone filterbank (50 Hz-5 kHz) with power-law compression.

**Electrode configurations (frozen).**

| Setup | DTU 2020 | Ear-SAAD | AV-GC-AAD |
|---|---|---|---|
| S-full | 64 scalp | 29 scalp | 64 scalp |
| S-ear | FT7 FT8 T7 T8 TP7 TP8 P9 P10 | T7 T8 P7 P8 M1 M2 CP5 CP6 | FT7 FT8 T7 T8 TP7 TP8 P9 P10 |
| E-around | n/a | cEL1-cEL9, cER1-cER10 (19) | n/a |
| E-in | EXG3-EXG8 (6), 19 listeners | ELA ELB ELC ELE ELI ELT ERA ERB ERC ERE ERI ERT (12) | n/a |

**Splits (frozen; index files and SHA256 checksums released).**
- Two-dimensional split: listeners into 5 folds (seed 20261214) and content units into halves A and B.
  Training uses training listeners x half A; testing uses test listeners x half B.
- Validation uses one fifth of the training listeners on half A.
- Calibration (P2) uses test listeners x half A, the cell that never enters training. A test listener's
  calibration minutes come from half A and the evaluation from half B, so no audio item is shared.
- Content unit: DTU 2020 audio item (78 items); Ear-SAAD stimulus file (12 files). A two-talker trial
  belongs to a half only if both of its items do.
- DTU 2020 halves are balanced for attended-talker sex and side within 0.5 +/- 0.10, and listener folds
  are stratified by hearing status x in-ear availability.
- AV-GC-AAD is split by listener only; windows crossing the 5-min side swap are excluded.
- Ear-SAAD halves are talker-disjoint (half A = both parts of talkers 1, 2, 3), because the attended
  story is always a talker's "Part1"; splitting a talker's two parts flips that talker's role between
  halves (D-015).
- Minimum training EEG per fold (KC0b): Ear-SAAD 2.0 h (talker-disjoint halves give 2.17 h), DTU 2020
  5.93 h, AV-GC-AAD 10 h.

---

## 5. Models

| Code | Model | Setups |
|---|---|---|
| B1 | Ridge backward decoder, lags 0-400 ms, lambda on validation listeners | All |
| B2 | Dilated-convolution match-mismatch network (PyTorch port of the KU Leuven auditory-EEG challenge baseline), with learned envelope encoder | All |
| M1-probe | LaBraM-Base, frozen, ridge probe | S-full, S-ear |
| M2-probe | CBraMod, frozen; PCA (32) of last-layer tokens, ridge to the envelope | All |
| M2-adapt | CBraMod adapted end to end; recipe chosen at gate G1 (section 6) | DTU 2020 S-full, S-ear, E-in; Ear-SAAD S-full, E-around, E-in; AV-GC-AAD S-full |
| A1 | M2-adapt architecture and recipe, random initialisation | DTU 2020 E-in, S-full; Ear-SAAD E-around |
| EOG-only | B2 architecture on EOG channels only | AV-GC-AAD, DTU 2018 |

**M2-adapt candidate recipes** (compared on validation listeners only):
1. Full fine-tuning with B2's envelope encoder and context as the head.
2. LP-FT: linear probe first, then full fine-tuning with layer-wise learning-rate decay.
3. LoRA on the attention projections, rest frozen.

**M2-adapt recipe (fixed at G1):** LP-FT, the best mean validation accuracy over the P1 setups.

**Negatives.** Deep models (B2, M2-adapt, A1, EOG-only) are trained on match-mismatch with a
non-overlapping segment of the same attended stream as the negative; validation and all scoring are
attended vs competing. Training on attended vs competing lets a model learn which stream is target
material instead of reading the EEG (D-016).

**Training.** AdamW; early stopping on validation accuracy at 5-s windows, patience 3; at most 10 epochs
(A1: 20). Learning rate, weight decay and dropout from Optuna (8 trials, TPE, seed 20261214). Settings
for DTU 2020 are tuned on Ear-SAAD fold 0 and vice versa; AV-GC-AAD uses the DTU 2020 settings. Seeds
11, 22, 33 for the P1 setups (DTU 2020 E-in, Ear-SAAD E-around); 11 and 22 elsewhere. Per-listener
results are averaged over seeds before any test.

**Calibration (P2).** Starting from the trained model of the listener's fold, fine-tune on 1, 2 or 5 min
of that listener's half-A data (fixed seed per listener), then score half B. M2-adapt and B2 get the
same minutes and the same number of steps.

---

## 6. Gates

| Gate | When | Pass rule | If it fails |
|---|---|---|---|
| KC0 novelty | Before freezing hypotheses | Scopus/Xplore and the MindMix and ICLR 2026 protocols show no foundation-model AAD study on ear-EEG under listener- and content-disjoint splits | Re-scope before registration |
| KC0b | Splits | Minimum training EEG per fold as in section 4 | Re-split |
| KC1 | Linear reproduction | B1 mean accuracy within +/-5 pp of published results (DTU 2018, KUL, Ear-SAAD) | Fix the pipeline |
| KC2 | B1 nulls | Circular shift, mismatched segment and permuted targets at chance in all setups | Fix the pipeline |
| KC3 | Frozen probe, validation | M2-probe above chance at 5 s on validation listeners (S-full; ear setups reported) | Proceed as a negative study |
| KC4 | Compute | Projected total at most 25 GPU-h on one 8 GB GPU | Cut order, section 8 |
| **G1** | Recipe choice, validation | Best M2-adapt recipe beats A1 by at least 2 pp at 5 s and comes within 5 pp of T* on at least one ear setup | P1 is still tested and reported as a negative result; P2-P4 unchanged. **Outcome: failed (section 1.2).** |
| **G2** | Baseline sanity, first test scoring after G3 | B2 on DTU 2020 S-full test: above chance at 5 s (one-sided Wilcoxon over listeners vs 50 %) and within 5 pp of its validation accuracy (0.72). CoupleFlow's 79.6 % is reported as context only: its split and negatives differ, and a capacity sweep did not move B2 (`reports/B2_G2_check.md`, D-017) | Fix the B2 pipeline and rerun it before any inference |
| KC6 | Shortcut control, every deep model | Envelope-only twin (EEG replaced by noise, same training) at chance at 5 s | That model's claim is withdrawn and reported |
| **G3** | Before test | Protocol and hypotheses public and timestamped (OSF registration) | No test scoring |
| KC5 | Schedule | All runs complete by 7 March 2027 | Cut order |

`src/train.py` and `src/probe.py` refuse test scoring until `configs/osf_registration.txt` exists.

---

## 7. Outcomes and analysis

- **Primary outcome:** per-listener MESD (Geirnaert, Francart and Bertrand 2020; N_min = 5, P0 = 0.8,
  c = 0.65) from the accuracy grid. Undefined or larger values are set to **600 s** for every model;
  capped listeners are counted per model and setup, and treated as ties at the cap.
- **Secondary:** accuracy per window length with window counts; expected calibration error at 5 s;
  parameters, peak GPU memory, GPU-hours.
- **Unit:** the listener. Paired tests on identical test windows. Effect size: matched rank-biserial r
  with a 95 % bootstrap CI (10,000 resamples).
- **Controls for every trained model:** circular shift (>= 30 s), mismatched segment, label shuffle, and
  for deep models the envelope-only twin (KC6); an above-chance control withdraws the confirmatory claim
  for that model and is reported.
- **Exploratory:** frozen vs adapted; electrode sweep S-full to S-ear to E-around to E-in; EOG regressed
  at test time; region occlusion; lag profile; band-stop; Haufe forward patterns; error analysis.

---

## 8. Compute and schedule

Budget 25 GPU-h on an RTX 4060 Laptop (8 GB). Spent before main runs: about 3.5 GPU-h (timing, tuning).

| Block | GPU-h |
|---|---|
| G1 recipe comparison (3 recipes, validation) | 4.0 |
| B2 main runs, all setups, 5 folds | 5.0 |
| M2-adapt main runs | 3.5 |
| A1 | 1.5 |
| P2 calibration | 2.5 |
| S1 learning curves | 2.0 |
| Controls on trained models, EOG-only | 1.0 |
| **Total** | **19.5** |

Cut order if needed: S1 to one setup; seeds 11 and 22 only; epochs capped at 6; LoRA only.

---

## 9. Positioning and Q2 fit (seven-trait gate; every trait must score 4 or 5)

| Trait | Score | Basis |
|---|---|---|
| 1 Significance | 5 | Ear-EEG, minutes of calibration and gaze conflict are the questions a hearing device raises |
| 2 Novelty | 4, conditional on KC0 | First foundation-model AAD on ear-EEG under listener- and content-disjoint splits, with calibration and gaze controls |
| 3 Journal fit | 4 | J. Neurosci. Methods, Frontiers in Neuroscience, Biomed. Phys. Eng. Express; J. Neural Eng. or IEEE TNSRE if P1 is positive |
| 4 Rigour | 5 with G3 | Two-dimensional splits, nulls, A1 control, Holm, power analysis, registration before test |
| 5 Evidence vs claims | 4 | Claims tied to tests; P1 powered for dz = 0.43; requires G2 |
| 6 Clarity | 5 | One primary endpoint; three secondary families; supplementary analyses declared |
| 7 Reproducibility | 5 | Code, split files, Zenodo DOI |

---

## 10. References for the protocol

- Alavi A, Williamson DS. CoupleFlow. arXiv 2610.32950 (2026).
- Are EEG foundation models worth it? ICLR 2026.
- Fuglsang SA et al. EEG and audio dataset for auditory attention decoding (DTU 2020). Zenodo 3618205.
- Geirnaert S, Francart T, Bertrand A. An interpretable performance metric for auditory attention
  decoding algorithms (MESD). IEEE TBME 2020.
- Geirnaert S et al. Ear-SAAD. Sci. Rep. 15, 41655 (2025).
- Wang J et al. CBraMod. ICLR 2025. Jiang W et al. LaBraM. ICLR 2024.
