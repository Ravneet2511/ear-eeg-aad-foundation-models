# KC1: B1 (ridge backward decoder) reproduces published accuracies (tolerance ±5 pp)

## DTU 2018 (n=18), PASS
Subject-specific, outer 10-fold over trials, inner 5-fold λ. Table: reports/tables/kc1_b1_dtu2018.csv.

| Window (s) | 1 | 5 | 10 | 20 | 30 |
|---|---|---|---|---|---|
| Ours, mean acc (%) | 58.6 | 68.9 | 75.0 | 81.3 | 84.7 |
| Target (Geirnaert et al. 2021 SPM) | 58.5 | 67.0 | 73.0 | 80.0 | 83.5 |
| Difference (pp) | +0.1 | +1.9 | +2.0 | +1.3 | +1.2 |

Median MESD 19.9 s.

## KUL v2.1 (n=16), PASS
Same protocol; 20 trials per subject; EEG 128 to 64 Hz; envelopes from the dry stimuli. Table: reports/tables/kc1_b1_kul.csv.

| Window (s) | 1 | 5 | 10 | 20 | 30 |
|---|---|---|---|---|---|
| Ours, mean acc (%) | 58.5 | 67.5 | 73.3 | 80.4 | 84.4 |
| Target | 59.5 | 67.5 | 73.8 | 80.5 | 84.3 |
| Difference (pp) | -1.0 | 0.0 | -0.5 | -0.1 | +0.1 |

Median MESD 19.8 s.

## Ear-SAAD (n=15), PASS
Participant-specific, leave-one-trial-out (6 x 600 s), 60-s windows, inner 5-fold λ. Uses the canonical
stream after D-007 (filter before EOG regression). Tables: reports/tables/kc1_b1_earsaad_{scalp,around_ear,in_ear}.csv.

| Setup | Ours, 60-s acc (%) | Target (%) | Difference (pp) |
|---|---|---|---|
| Scalp | 85.1 | 83.44 | +1.7 |
| Around-ear | 67.4 | 67.22 | +0.2 |
| In-ear | 57.8 | 61.11 | -3.3 |

Scalp median MESD 35.5 s (target 35.4 s). Remaining differences from the authors' pipeline: 64 Hz instead
of 20 Hz, ridge with CV λ instead of Ledoit-Wolf, no ASR. All results are inside the ±5 pp tolerance.

## KC1 verdict: PASS on all three datasets with published B1 targets.
