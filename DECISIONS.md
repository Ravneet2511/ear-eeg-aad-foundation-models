# Implementation decisions

Decisions taken while building the data pipeline and models for `PROTOCOL.md`, with the evidence for
each. Entries dated before the OSF registration are part of the registered protocol. Entries after it
are reported in the paper.

| ID | Date | Change | Reason | Evidence |
|---|---|---|---|---|
| D-001 | 2026-12-12 | Ear-SAAD treated as CC BY-NC-SA 4.0 (not CC BY 4.0) for all release decisions | Zenodo record states CC BY 4.0, but the BIDS `dataset_description.json` states CC BY-NC-SA 4.0. The stricter terms are applied. The release policy (index files and code only) already satisfies both. Ask the dataset authors which licence governs. | `data/inventory/earsaad_zip_listing.tsv`; `bids_dataset/dataset_description.json` |
| D-002 | 2026-12-12 | Ear-SAAD content unit = single stimulus file (speaker-part, 12 files), not speaker-part file pair. Files split 6/6 into halves A and B. A trial is used for training only if both of its files are in A, for testing only if both are in B; mixed trials are discarded. | Pairings differ across listeners (30 unique pairs over 90 trials), so a pair-level split would let test speech appear in training. | `data/inventory/earsaad_events_all.csv` |
| D-003 | 2026-12-12 | Ear-SAAD `Fp1-cr` excluded from all configurations; CAR applied per setup (scalp, around-ear, in-ear) as in the dataset paper. | `Fp1-cr` is the Fp1 copy on the ear amplifier used to merge streams (Geirnaert et al. 2025, Methods). | Sci. Rep. 15, 41655 |
| D-004 | 2026-12-12 | DTU 2020 members fetched by HTTP byte range from a remote tar index, 8 in parallel, instead of one streamed tar. Integrity: exact member size from the tar header plus BDF header parse at load; the whole-archive md5 cannot be computed without streaming all 34.9 GB. Ear-SAAD members are checked by zip CRC-32. | Zenodo throttles each connection to ~1.5 MB/s; one stream would take ~6.5 h. | `src/data/tar_index.py`, `data/inventory/dtu2020_tar_index.tsv` |
| D-005 | 2026-12-12 | DTU 2020 raw budget raised from 20 GB to ~29 GB (selective-attention BDF ≈ 650 MB × 44). Projected peak stays below the 90 GB abort level; KUL and DTU 2018 raw are deleted after canonicalisation. | Measured member sizes. | `data/inventory/dtu2020_tar_index.tsv` |

## Consequences recorded for KC0b (Ear-SAAD)

With the best 6/6 file split (search over all 924 splits, using stimulus metadata only, no EEG or
outcome data), each fold keeps 3.83 h of training-listener EEG on half A (including the validation
listeners; about 3.1 h after the validation fifth is removed) and 0.83–1.0 h of test EEG on half B.
5.3 of 15.0 h are discarded as mixed trials. KC0b (≥ 3 h training EEG per fold) passes with little
margin. All talkers are male, so the final split is balanced for attended side and video condition only.

## Ear-SAAD talker structure (recorded 2026-12-12)

Six male talkers; each talk gives one attended excerpt (Part1) and one unattended excerpt (Part2), and
Part1 is attended in 90/90 trials. With the file-level split, a test trial's attended talker can have
appeared in training only as the unattended voice, so any voice-identity shortcut lowers test
accuracy rather than inflating it. A talker-disjoint split (3/3 talkers) was checked and fails KC0b
(1.8–2.3 h training per fold); talker overlap is reported as a limitation.

## D-006 Envelope working rate 16 kHz (implementation detail)
The protocol specifies 19 ERB bands from 50 Hz to 5 kHz. An 8 kHz working rate puts the top band
above Nyquist (4 kHz), so the filterbank runs at 16 kHz. Bands, compression and 64 Hz output are unchanged.

## D-007 Ear-SAAD: band-limit (0.5-40 Hz) before bad-channel detection and EOG regression
First canonical run regressed EOG on broadband 1 kHz data. Drifts dominated the regression weights and
damaged the 1-9 Hz band: sub-01 scalp B1 accuracy at 60 s was 63.3 %, versus 88.3 % with the authors'
order (filter, then regress). EEG and EOG are now filtered 0.5-40 Hz first; this matches the FM band, so
no information the models use is removed. Found during KC1, before any model was trained; earlier outputs deleted.

## D-008 AV-GC-AAD trial order (loader bug fixed before any use)
The data, metadata and envelope arrays follow the file's top-level conditionID order. The
"randomization" struct is in a different order for 9 of 13 listeners (07, 09-16) and also lists a
trial that is missing from the data (sub14 FixedVideo2). The first loader paired them by position, so
labels (condition, stimulus files, attended side) were wrong for some trials; the EEG-envelope pairing
itself was never wrong. Trials are now matched by conditionID. All AV-GC-AAD canonical files were deleted
and rebuilt. No split or model had used them.

## D-009 DTU 2020 content unit = audio item; split halves found by seeded local search
For DTU 2020, the data show that trial numbers do not identify
content: correlation clustering of all 3,520 envelope files (HI compared on the unamplified 'woa'
version) gives 78 audio items (46 target, 32 masker, none shared between roles). Every listener heard
all 78, but target-masker pairings differ across listeners (116 distinct pairs; each masker is paired
with 3-4 targets), and two target items repeat within each listener (e.g. t012 = t025). Clustering was
unambiguous (no pair correlation between 0.5 and 0.95). As for Ear-SAAD (D-002), the unit is the single
audio item, and a two-talker trial belongs to a half only if both its items do.
With 78 units, exhaustive subset search is not tractable. src/data/splits.search_half runs a seeded
swap search (seed 20261214) with the same objective (test >= 0.8 h per fold, then maximise minimum
training hours); balance terms rank the finalists. Equal halves (39/39) give min 5.81 h training and
1.54 h test per fold (KC0b passes). Listener folds are stratified by hearing status x in-ear availability.
1,401 of 1,408 expected two-talker trials have onset events; the 7 missing trials are excluded.

## D-010 Null-3 for B1: target permutation instead of attended/competing label swap
The label-shuffle null is defined for trained classifiers. Applied to B1 as a random attended/competing swap per training trial, it gave 68.4 % at 5 s on
DTU 2020 (real 70.2 %). This is expected: the ridge decoder then learns to reconstruct speech in general,
and EEG tracks the attended talker more strongly, so it still favours the attended one. It does not
test for pipeline bugs. For B1, Null-3 pairs each training EEG trial with the attended envelope of
another training trial (permutation without fixed points), which breaks the EEG-stimulus link while
keeping envelope statistics. The label swap is used for the probes and trained networks.
Addendum (same day): with one permuted-target decoder per fold, Null-3 still failed in 2 of 7 setups
(Ear-SAAD S-ear 53.1 %, DTU 2020 S-ear 47.8 %), with the bias constant within a fold and growing with
window length. A single permuted decoder is a fixed random filter: its chance overlap with the neural
speech response tilts every window the same way, so a per-window binomial test is invalid for it.
Null-3 for B1 therefore uses 20 permutation draws per fold, and each listener is tested with a
one-sample t-test of the per-draw 5-s accuracies against 0.5 (Holm across listeners).
Addendum 2: with 20 draws, Null-3 passed on DTU 2020 (3 setups) but stayed above chance on Ear-SAAD
(50.6-52.5 %) and AV-GC-AAD (50.9-51.2 %). Cause: content repeats across listeners (Ear-SAAD has 6
attended recordings; AV-GC-AAD reuses podcast pairs), so a trial-level permutation often gave an EEG
trial the time-aligned envelope of the audio that listener actually heard. The permutation is now
content-aware: the source trial must share no audio item with the EEG trial.
Addendum 3: with content-aware permutation, Null-3 passed on DTU 2020 (3 setups) and AV-GC-AAD S-ear,
but Ear-SAAD (4 setups) and AV-GC-AAD S-full stayed about 1 pp off chance, with mixed sign across
listeners. Candidate cause: every trial starts at speech onset, so all source envelopes share an
onset-locked component that keeps permuted decoders time-locked to the test trials. Each permuted
source envelope now also gets an independent uniform random circular shift per draw and trial. Rerun
on all 9 setups so one Null-3 definition applies everywhere.

## D-012 DTU 2020 content split regenerated with attended-sex and side balance as hard constraints
Found 2026-12-15 in the first B2 smoke run (fold 0): validation 0.96 but test 0.20-0.43, far below
chance. Cause: `search_half` ranked candidate halves by training hours and used balance only as a
tiebreak, so it grouped DTU 2020 target items by talker block. In every fold the train partition was
about 92 % attend-male and the test partition about 94 % attend-female. B2 sees the candidate
envelopes, learned "male-talker envelope = attended" and inverted on test. The protocol requires halves
balanced for attended talker sex and side; the old split did not meet it.
Fix: in each half, the share of every two-valued balance column (condition = attended sex,
attended_side) must lie within 0.5 +/- 0.10; among balanced halves, minimum training hours is
maximised as before. New split: attend-male 44-56 % and left 45-58 % in every partition; minimum
training hours 5.93 h (was 5.81 h), minimum test hours 1.57 h. Same seed, folds and listener
assignment. New test `test_split_balance` fails on the old split and passes on the new one.
The old split files are kept in data/splits/_superseded_D012/, and the DTU 2020 B1-LI tables made on
them in reports/tables/_superseded_D012/. All DTU 2020 B1-LI results and KC2 nulls were rerun on the
new split. No trained-model result existed on the old split. Ear-SAAD (talkers disjoint across halves;
condition and side mixed) and AV-GC-AAD (listener-only split) are unaffected.

## D-013 Two pipeline check runs scored the DTU 2020 fold-0 test partition before registration
On 2026-12-15, while checking `src/train.py` end to end, two runs (B2 and fine-tuned CBraMod, DTU 2020
S-full, fold 0, seed 11, default hyperparameters, 10 epochs) scored the test windows of fold 0. They
were run on the superseded split and again on the D-012 split; on the old split they exposed the
sex-confounded split (D-012).
Use: pipeline debugging only. No hyperparameter, architecture or analysis decision was taken from the
test numbers: tuning uses validation accuracy only (`src/tune.py`). Outputs are quarantined in
`reports/runs/_pre_registration_smoke/` and are not part of any result; all registered runs are trained
fresh. No ear-EEG, calibration or AV-GC-AAD test partition was scored.
Safeguard: `src/train.py` and `src/probe.py` refuse test scoring until `configs/osf_registration.txt`
(the OSF DOI) exists, unless `--allow-test` is given.
Disclosure: stated in the registration (data known before registration) and in the paper.

## D-014 MESD cap fixed at 600 s
Undefined MESD values are capped at a value fixed before registration, applied
identically to every model. Owner decision (2026-12-15): **600 s**. Rationale: it is close to the
median B1 MESD on Ear-SAAD in-ear EEG (597 s), the setup where most listeners are near chance, so
at-chance listeners land at or near the cap regardless of noise. Implemented as
`MESD_CAP_S = 600.0` in `src/evaluate.py` (default for `mesd()`); listed in the registration draft (6.2).
The B1 medians in `reports/KC2_results.md` and `PROJECT_STATUS.md` were computed before the cap
(undefined values dropped). They are descriptive; final tables are recomputed with the cap from
the stored per-window results. No test-set result of a deep model existed when the value was chosen.

## D-015 Ear-SAAD split made talker-disjoint; G1 scored on a content-disjoint validation cell
Date: 2026-12-16.
Ear-SAAD always presents the attended story as "Part1" of a talker and the competing story as "Part2"
of another. The content split put Part1 of talkers 1, 2, 6 and Part2 of talkers 3, 4, 5 in half A, so in
half A talkers 1, 2, 6 were always attended and 3, 4, 5 always competing, with the roles reversed in
half B. Talker identity was then a perfect label: deep models reached 0.95-0.98 on the half-A validation
cell and a CBraMod (LoRA) check run scored 0.28 at 5 s and 0.09 at 30 s on validation listeners x half B
(systematic inversion). B1 (linear backward decoder) is not affected. Any split that separates a talker's
two parts flips that talker's role, so halves must be talker-disjoint. Among the ten talker triples,
the metadata-only rule (test hours, then minimum training hours, then side balance) picks {1, 2, 3} vs
{4, 5, 6}: minimum 2.17 h training and 0.5 h test per fold, attended side 50 %. This is below the 3 h
KC0b minimum in four folds; the minimum is relaxed to 2 h for Ear-SAAD and reported. Listener folds and
validation listeners are unchanged. Superseded files: data/splits/_superseded_D015/. Regression test:
tests/test_splits.py::test_earsaad_talker_roles_do_not_leak.
Gate G1 is re-scored on validation listeners x half B (splits.val_b_rows), all 5 folds, because the
half-A cell shares stories with training and saturated every deep model. The epoch is still chosen on
the half-A cell; half B is scored once. No test listener or test partition is read. Earlier Ear-SAAD
results on the old split (B1 KC1/KC2, KC3 probe, G1 half-A tuning) are kept as records; KC1 used the
authors' within-listener protocol and is unaffected.

## D-016 Deep models trained with shifted same-stream negatives; envelope-only control added
Date: 2026-12-16.
On the content-disjoint validation cell, B2 and CBraMod (ft) trained with the EEG replaced by Gaussian
noise reached 0.65-0.73 at 5 s on DTU 2020 E-in, the same as with EEG (0.67-0.69). In DTU 2020 the
target and masker materials differ in temporal texture (per-trial z-scored envelopes; mean absolute
frame-to-frame change 0.253 target vs 0.284 masker, masker higher in 62 % of trials), so a model trained
to pick attended over competing learns the material, not the brain. B1 is immune (0.50). The masker-onset
lead-in is not the cue: trials already start at masker onset (load_dtu2020.py). Deep models are now
trained on match-mismatch with a non-overlapping segment of the same attended stream as the negative
(windows.batch neg="shifted"); validation and scoring stay attended vs competing. Check: B2 envelope-only
with shifted negatives 0.45 at 5 s (fold 0). Every deep-model run carries an envelope-only twin
(train.py --eeg-null); a deep result counts only if its envelope-only twin is at chance. Positive control:
B2 on DTU 2020 S-full with shifted negatives.

## D-017 Gate G2 compares B2 with its own validation level, not with CoupleFlow
Date: 2026-12-18.
G2 asked B2 on DTU 2020 S-full test to come within 5 pp of CoupleFlow's 79.6 % at 5 s. With shifted
negatives (D-016) on the content- and listener-disjoint validation cell, B2 reaches 0.72. A capacity
sweep (layers 3-5, filters 16/32, spatial 8/16, up to 30 epochs; `reports/B2_G2_check.md`) did not
raise it: the reference configuration was best, deeper stacks were worse. CoupleFlow's figure comes
from a different split and negative scheme, so the gap measures the protocol, not the implementation.
G2 now requires B2 on S-full test to be above chance at 5 s and within 5 pp of its validation accuracy;
the CoupleFlow comparison is reported as context. Decided before any test scoring. B2's architecture
stays the reference one; `train.py --layers/--filters/--spatial` and zero-padding of windows shorter
than the receptive field (`b2_dilated.py`) were added for the sweep and do not change the reference model.

## D-018 G2 passed; Ear-SAAD B1 test tables regenerated; MESD numerical guard
Date: 2026-12-18 (after registration commit 5997fa2).
G2 passed: B2 on DTU 2020 S-full test 0.706 at 5 s (n = 44, Wilcoxon vs 0.5 p = 3.8e-09), 1.4 pp below
its validation level; envelope-only twin 0.503 (`reports/G2_result.md`).
The Ear-SAAD B1 tables (`reports/tables/b1_li_earsaad_*.csv`) were produced on 2026-12-15, before the
talker-disjoint split (D-015), so their test partition is not the registered one. They are moved to
`reports/tables/_superseded_D015/` unread and regenerated on the registered split. B1 is T* for
Ear-SAAD E-around (`configs/tstar.json`), so P1 uses only the regenerated tables.
`src/evaluate.mesd` now clips window accuracy at 1 - 1e-6. A listener at 100 % accuracy for one window
length made the chain model divide by zero and the point was silently skipped. The change affects only
such points; MESD tests pass unchanged. Found in a validation dry run of `scripts/analyze_test.py`
before any test result of P1 was read.

## D-019 Ear-SAAD sub-06 has no trial under the talker-disjoint split; P1 n = 33
Date: 2026-12-19 (after test scoring; found while checking listener counts, no analysis changed).
All six sub-06 trials pair a talker from {1, 2, 3} with a talker from {4, 5, 6} (`data/inventory/earsaad_events_all.csv`),
so under the talker-disjoint halves of D-015 every sub-06 trial is a mixed trial and is discarded. sub-06 appears in no
partition of any fold (`data/splits/earsaad_fold*.csv`). This follows from D-015, which predates registration, but the
registered sample sizes (Ear-SAAD n = 15, P1 n = 34) were not updated when D-015 was adopted. Effective sizes: Ear-SAAD
n = 14, P1 n = 33. Sensitivity at n = 33 (80 % power, alpha = 0.05): dz = 0.44 (registered 0.43). Reported as a deviation.

## D-020 P2 calibration procedure fixed; S4 and probe test scoring run after the main analysis
Date: 2026-12-19 (after the P1 test analysis; the registered protocol names P2's data cell and budgets but not the update rule).
Fixed in `src/calibrate.py` before any calibration result was read: start from the MAIN seed-11 checkpoint of the
listener's test fold; take the listener's calibration cell (test listener x half A, `splits.calib_rows`), shuffle its
5-s windows with a seed from the listener id and use the first 12, 24 or 60 windows (1, 2, 5 min); 60 AdamW steps,
batch 12 drawn with replacement, shifted same-stream negatives, the main run's tuned lr and weight decay, M2-adapt fully
trainable with its layer-decay groups, no early stopping; score the listener's half-B test trials on the main grid.
B2 and M2-adapt get the same windows and steps. Budget 0 rescores the checkpoint. Envelope-only twins are calibrated at
5 min from their own checkpoints. Deviation: seed 11 only (protocol: seeds averaged), to fit the GPU budget.
The first run (B2, DTU 2020 E-in, fold 0) doubled as the pipeline check; nothing was changed after it.
S4 (`scripts/run_s4.py`) and frozen-probe test scoring (`scripts/run_probes_test.py`) use the registered definitions.
S4 reads the superseded Ear-SAAD split through `EEG_SPLITS_DIR` (`src/data/windows.py`); default behaviour is unchanged.

## D-021 T* for DTU 2020 S-full (needed by P4) is B2
Date: 2026-12-20 (after test scoring of P1; no P4 test result read before this choice).
G1 chose T* only for the two P1 setups. P4 compares M2-adapt with T* on DTU 2020 S-full, so T* is chosen there with
the same rule (higher validation accuracy at 5 s, B1 vs B2), scored on the val_b cell (validation listeners x half B)
that both models already had: B2 0.727, B1 0.710 (mean of per-listener accuracy over 5 folds); fold 0 alone gives
B2 0.712, B1 0.665. Both readings pick B2. PTA for P4 = mean audiogram threshold at 500, 1000, 2000 and 4000 Hz over
both ears (`participants.tsv`); the group label is the dataset's own hearing_status.

## D-022 Ear-SAAD frozen-probe features re-extracted for test scoring
Date: 2026-12-20 (during probe test scoring).
The feature cache for Ear-SAAD held only trials 1-4 per listener, extracted before the talker-disjoint split
(D-015), so probe test scoring failed on missing trials. `scripts/run_probes_earsaad_test.py` extracts the
missing trials (existing files kept) and refits each Ear-SAAD probe with the unchanged recipe (ridge, lambda chosen
on validation listeners), then scores test. The probe validation numbers for Ear-SAAD therefore come from this
refit, on the registered split. Probe results are descriptive (no envelope-only twin for probes).

## D-023 Writing audit: text corrections and post hoc P1 sensitivity analysis
Date: 2026-12-20 (after all test results were final; no model was retrained and no registered result changed).
Manuscript rewritten and audited (reports/writing_audit/). Corrections traced to logged files or verified sources:
shortcut range 0.65-0.98 (was 0.68-0.98, unsourced); EOG-only model trained on AV-GC-AAD EOG channels (was
stated as DTU 2018); Ear-SAAD within-listener MESD published values 35.4/160/441 s reported beside ours
(35.5/155/629 s, uncapped); seed-11 basis of twins, controls, P2 and S4 references disclosed; 2 linear-probe
epochs added to the epoch cap description; CoupleFlow, Rotaru and Geirhos claims rephrased to match the sources.
Post hoc, descriptive: P1 tie handling. 9 of 33 pairs are capped under both models and are dropped by the
registered Wilcoxon (zero_method="wilcox"); 18 of the 24 informative pairs favour T*. Pratt, zsplit, sign test
and caps of 300/1200 s all give one-sided p > 0.99 (scripts/p1_sensitivity.py, reports/P1_sensitivity.md).
The registered P1 verdict is unchanged.

## D-024 Post hoc positive control: CBraMod pipeline on its own published benchmark
Date: 2026-12-20 (after all registered results were final; written before the data were downloaded or any run).
Reason: reviewers can attribute the P1 null result to a broken foundation-model pipeline (weights, input units,
patching). Test: reproduce CBraMod's published MentalArithmetic result (Wang et al., ICLR 2025, Table 12: balanced
accuracy 0.7256 +- 0.0132, AUROC 0.7905) with OUR loader (src/models/fm_wrappers.load_cbramod, 200 Hz, uV/100,
1-s patches) and the official preprocessing, subject split (files 1-56 train, 57-64 val, 65-72 test), head, loss,
optimiser and model selection (src/posctl_stress.py). Data: PhysioNet eegmat 1.0.0. Seeds 11, 22, 33.
Arms: official recipe (pretrained), same with random initial weights, and our M2-adapt LP-FT recipe with the
DTU 2020 tuned settings. Pass rule, fixed now: official-arm mean test balanced accuracy >= 0.6756 and mean
AUROC >= 0.7405 (published minus 0.05; the test set has only 4 subjects). PASS supports a working pipeline;
FAIL is reported as such and weakens the P1 interpretation. Exploratory; no registered result changes.
Outcome (2026-12-20, after the runs): FAIL. Official recipe, pretrained: test balanced accuracy 0.583 +- 0.025,
AUROC 0.671 +- 0.014; random weights 0.625 / 0.711; M2 LP-FT recipe 0.534 / 0.695. Validation AUROC 0.889
(pretrained) vs 0.799 (random). Weights file SHA-256 matches the official HuggingFace release
(weighting666/CBraMod pretrained_weights.pth). Nothing was changed after seeing results; reported as a limitation
(reports/posctl_stress.md).
Follow-up (2026-12-20, approved by the author): the official CBraMod repository (github.com/wjq-learning/CBraMod,
commit b9e9610) was run unchanged except for data paths, an lmdb stand-in (file-backed dict) and the CUDA index,
with the same weights file. Its preprocessing gave the same 1343/172/192 split. Test balanced accuracy
0.576 +- 0.026, AUROC 0.686 +- 0.051 (seeds 3407, 11, 22, 33). Our integration matches the official code; the
published 0.7256 was not reproduced by either. Our vendored model files are identical to the official ones.

## D-025 Commit messages rewritten; release v1.1.0
Date: 2026-12-20.
At the author's request, "Co-Authored-By" trailers naming an AI assistant were removed from all commit messages
(git filter-branch --msg-filter). Trees, authors and author/commit dates are unchanged; only hashes changed:
5997fa2 -> e289c8a (protocol frozen, 2026-12-18 08:32:06 +0530), 9147afe -> 06ce63d, a28ce25 -> 951c9a1
(tag v1.0.0). The pre-rewrite v1.0.0 snapshot remains archived on Zenodo (10.5281/zenodo.25437386).
Release v1.1.0 adds the CBraMod positive control (D-024).
