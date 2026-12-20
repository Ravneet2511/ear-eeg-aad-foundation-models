# Results of S4, P2, P3, P4, controls and probes (test)

## S4 shortcut inflation (supplementary, descriptive)

Validation = half-A cell of the training listeners (shares stories with training; used for early stopping). Test = test listeners x half B. Mean per-listener accuracy at 5 s; paired Wilcoxon vs the registered model.

| Variant | Setup | Model | EEG | Val acc | Test acc | Registered test acc | Difference | p | Test median MESD (s) |
|---|---|---|---|---|---|---|---|---|---|
| competing negatives | dtu2020 E-in | B2 | real | 0.825 | 0.663 | 0.497 | +0.166 | 0.00013 | 14 |
| competing negatives | dtu2020 E-in | B2 | noise | 0.845 | 0.665 | 0.500 | +0.165 | 0.00013 | 14 |
| competing negatives | dtu2020 E-in | M2 | real | 0.862 | 0.670 | 0.491 | +0.179 | 0.00013 | 11 |
| competing negatives | dtu2020 E-in | M2 | noise | 0.876 | 0.657 | 0.497 | +0.160 | 0.00013 | 12 |
| competing negatives | earsaad E-around | B2 | real | 0.507 | 0.542 | 0.527 | +0.015 | 0.27 | 254 |
| competing negatives | earsaad E-around | B2 | noise | 0.515 | 0.514 | 0.506 | +0.008 | 0.7 | 558 |
| competing negatives | earsaad E-around | M2 | real | 0.506 | 0.561 | 0.514 | +0.047 | 0.12 | 105 |
| competing negatives | earsaad E-around | M2 | noise | 0.523 | 0.514 | 0.510 | +0.005 | 0.75 | 304 |
| competing negatives | dtu2020 S-full | B2 | real | 0.898 | 0.718 | 0.707 | +0.011 | 0.35 | 12 |
| competing negatives | dtu2020 S-full | B2 | noise | 0.926 | 0.688 | 0.503 | +0.185 | 7.6e-09 | 14 |
| competing negatives | dtu2020 S-full | M2 | real | 0.955 | 0.680 | 0.549 | +0.131 | 7.6e-09 | 14 |
| competing negatives | dtu2020 S-full | M2 | noise | 0.955 | 0.699 | 0.527 | +0.172 | 7.6e-09 | 12 |
| competing negatives | earsaad S-full | B2 | real | 0.588 | 0.540 | 0.540 | -0.000 | 0.89 | 139 |
| competing negatives | earsaad S-full | B2 | noise | 0.518 | 0.460 | nan | +nan | nan | 600 |
| competing negatives | earsaad S-full | M2 | real | 0.539 | 0.521 | 0.432 | +0.089 | 0.01 | 600 |
| competing negatives | earsaad S-full | M2 | noise | 0.543 | 0.487 | 0.451 | +0.035 | 0.27 | 600 |
| superseded Ear-SAAD split | earsaad E-around | B2 | real | 0.540 | 0.539 | 0.527 | +0.012 | 0.41 | 451 |
| superseded Ear-SAAD split | earsaad E-around | B2 | noise | 0.545 | 0.468 | 0.506 | -0.038 | 0.011 | 600 |
| superseded Ear-SAAD split | earsaad E-around | M2 | real | 0.603 | 0.454 | 0.514 | -0.060 | 0.013 | 600 |
| superseded Ear-SAAD split | earsaad E-around | M2 | noise | 0.617 | 0.433 | 0.510 | -0.076 | 0.0019 | 600 |
| superseded Ear-SAAD split | earsaad S-full | B2 | real | 0.588 | 0.511 | 0.540 | -0.028 | 0.46 | 600 |
| superseded Ear-SAAD split | earsaad S-full | B2 | noise | 0.576 | 0.429 | nan | +nan | nan | 600 |
| superseded Ear-SAAD split | earsaad S-full | M2 | real | 0.575 | 0.444 | 0.432 | +0.012 | 0.67 | 600 |
| superseded Ear-SAAD split | earsaad S-full | M2 | noise | 0.596 | 0.457 | 0.451 | +0.005 | 0.81 | 600 |

## P2 calibration (family 2): M2-adapt vs B2 with 1, 2, 5 min of the new listener's data

| Setup | Budget (min) | n | M2 acc 5 s | B2 acc 5 s | M2 median MESD | B2 median MESD | capped M2/B2 | p (one-sided) | Holm p | r_rb |
|---|---|---|---|---|---|---|---|---|---|---|
| E-in | 0 | 19 | 0.491 | 0.497 | 588 | 338 | 9/7 | nan | nan | nan |
| E-in | 1 | 19 | 0.490 | 0.533 | 515 | 169 | 9/6 | 0.956 | 1 | -0.50 |
| E-in | 2 | 19 | 0.509 | 0.525 | 337 | 271 | 8/6 | 0.77 | 1 | -0.22 |
| E-in | 5 | 19 | 0.498 | 0.514 | 500 | 198 | 9/8 | 0.818 | 1 | -0.27 |
| S-full | 0 | 44 | 0.549 | 0.707 | 115 | 16 | 3/0 | nan | nan | nan |
| S-full | 1 | 44 | 0.509 | 0.720 | 447 | 17 | 12/0 | 1 | 1 | -1.00 |
| S-full | 2 | 44 | 0.516 | 0.733 | 200 | 15 | 10/0 | 1 | 1 | -1.00 |
| S-full | 5 | 44 | 0.525 | 0.740 | 220 | 14 | 6/0 | 1 | 1 | -1.00 |

Calibration gain over budget 0 (5-s accuracy, paired Wilcoxon over listeners, two-sided):

- E-in B2 1 min: 0.497 -> 0.533 (p = 0.016, n = 19)
- E-in B2 2 min: 0.497 -> 0.525 (p = 0.0074, n = 19)
- E-in B2 5 min: 0.497 -> 0.514 (p = 0.29, n = 19)
- E-in M2 1 min: 0.491 -> 0.490 (p = 1, n = 19)
- E-in M2 2 min: 0.491 -> 0.509 (p = 0.074, n = 19)
- E-in M2 5 min: 0.491 -> 0.498 (p = 0.48, n = 19)
- KC6 E-in B2 envelope-only twin, 5 min: 0.511, min Holm p 1, pass
- KC6 E-in M2 envelope-only twin, 5 min: 0.497, min Holm p 1, pass
- S-full B2 1 min: 0.707 -> 0.720 (p = 0.14, n = 44)
- S-full B2 2 min: 0.707 -> 0.733 (p = 0.0012, n = 44)
- S-full B2 5 min: 0.707 -> 0.740 (p = 0.00019, n = 44)
- S-full M2 1 min: 0.549 -> 0.509 (p = 3.6e-06, n = 44)
- S-full M2 2 min: 0.549 -> 0.516 (p = 1e-05, n = 44)
- S-full M2 5 min: 0.549 -> 0.525 (p = 0.002, n = 44)
- KC6 S-full B2 envelope-only twin, 5 min: 0.492, min Holm p 0.688, pass
- KC6 S-full M2 envelope-only twin, 5 min: 0.525, min Holm p 0.891, pass

## P3 gaze (family 3): AV-GC-AAD per condition, 5-s accuracy

| Model | Condition | n | Mean acc | p (> 0.5) | TOST p (+/-5 pp) |
|---|---|---|---|---|---|
| B2 | NoVisuals | 13 | 0.579 | 0.000366 | 0.958 |
| B2 | FixedVideo | 13 | 0.571 | 0.00061 | 0.945 |
| B2 | MovingVideo | 13 | 0.558 | 0.00061 | 0.773 |
| B2 | MovingTargetNoise | 11 | 0.593 | 0.000488 | 1 |
| M2-adapt | NoVisuals | 13 | 0.513 | 0.122 | 0.00232 |
| M2-adapt | FixedVideo | 13 | 0.482 | 0.735 | 0.0616 |
| M2-adapt | MovingVideo | 13 | 0.504 | 0.446 | 0.0239 |
| M2-adapt | MovingTargetNoise | 11 | 0.502 | 0.26 | 0.00928 |
| EOG-only | NoVisuals | 13 | 0.520 | 0.0597 | 0.00769 |
| EOG-only | FixedVideo | 13 | 0.519 | 0.0144 | 0.00159 |
| EOG-only | MovingVideo | 13 | 0.512 | 0.105 | 0.000366 |
| EOG-only | MovingTargetNoise | 11 | 0.516 | 0.0737 | 0.00244 |
| L/R probe | NoVisuals | 13 | 0.515 | 0.129 | 0.0454 |
| L/R probe | FixedVideo | 13 | 0.638 | 0.000244 | 0.995 |
| L/R probe | MovingVideo | 13 | 0.499 | 0.759 | 0.0193 |
| L/R probe | MovingTargetNoise | 11 | 0.477 | 0.92 | 0.0737 |

Registered P3 tests in MovingTargetNoise (Holm): B2 above chance p = 0.00195; EOG-only equivalent to chance (TOST) p = 0.00732; L/R probe equivalent to chance (TOST) p = 0.147; M2-adapt above chance p = 0.26

## P4 hearing status (estimate): M2-adapt vs T* on DTU 2020 S-full, NH vs HI

T* = B2 (chosen on validation listeners, D-021). n = 44 (22 NH, 22 HI).
Median MESD (s): NH m2: 136, NH tstar: 17, HI m2: 136, HI tstar: 16
Model x group interaction: {"term": "C(model)[T.tstar]:C(group)[T.NH]", "estimate": -52.679, "ci95": [-163.63380675899367, 58.276781693046715], "p": 0.352}

## Test-time controls on trained deep models (5 s; per-listener binomial, Holm)

| Run family | Control | Mean acc | Min Holm p | Pass |
|---|---|---|---|---|
| a1alpftmm_dtu20_ein | null1 | 0.488 | 1 | pass |
| a1alpftmm_dtu20_ein | null2 | 0.458 | 0.145 | pass |
| a1alpftmm_dtu20_sfull | null1 | 0.542 | 0.335 | pass |
| a1alpftmm_dtu20_sfull | null2 | 0.558 | 0.00283 | FAIL |
| a1alpftmm_earsaad_earound | null1 | 0.513 | 0.187 | pass |
| a1alpftmm_earsaad_earound | null2 | 0.480 | 0.056 | pass |
| b2mm_avgc_sear | null1 | 0.495 | 0.739 | pass |
| b2mm_avgc_sear | null2 | 0.496 | 1 | pass |
| b2mm_avgc_sfull | null1 | 0.501 | 1 | pass |
| b2mm_avgc_sfull | null2 | 0.501 | 1 | pass |
| b2mm_dtu20_ein | null1 | 0.512 | 0.731 | pass |
| b2mm_dtu20_ein | null2 | 0.496 | 0.241 | pass |
| b2mm_dtu20_sear | null1 | 0.513 | 1 | pass |
| b2mm_dtu20_sear | null2 | 0.508 | 0.0232 | FAIL |
| b2mm_dtu20_sfull | null1 | 0.500 | 1 | pass |
| b2mm_dtu20_sfull | null2 | 0.497 | 0.891 | pass |
| b2mm_earsaad_earound | null1 | 0.502 | 1 | pass |
| b2mm_earsaad_earound | null2 | 0.515 | 0.316 | pass |
| b2mm_earsaad_ein | null1 | 0.511 | 0.331 | pass |
| b2mm_earsaad_ein | null2 | 0.515 | 0.214 | pass |
| b2mm_earsaad_sear | null1 | 0.494 | 0.0343 | FAIL |
| b2mm_earsaad_sear | null2 | 0.484 | 0.0183 | FAIL |
| b2mm_earsaad_sfull | null1 | 0.503 | 1 | pass |
| b2mm_earsaad_sfull | null2 | 0.489 | 0.427 | pass |
| m2alpftmm_avgc_sfull | null1 | 0.496 | 0.00157 | FAIL |
| m2alpftmm_avgc_sfull | null2 | 0.492 | 8.95e-08 | FAIL |
| m2alpftmm_dtu20_ein | null1 | 0.492 | 0.493 | pass |
| m2alpftmm_dtu20_ein | null2 | 0.495 | 0.00659 | FAIL |
| m2alpftmm_dtu20_sear | null1 | 0.536 | 0.555 | pass |
| m2alpftmm_dtu20_sear | null2 | 0.540 | 0.00436 | FAIL |
| m2alpftmm_dtu20_sfull | null1 | 0.550 | 0.0119 | FAIL |
| m2alpftmm_dtu20_sfull | null2 | 0.548 | 0.00436 | FAIL |
| m2alpftmm_earsaad_earound | null1 | 0.506 | 0.000606 | FAIL |
| m2alpftmm_earsaad_earound | null2 | 0.463 | 0.00154 | FAIL |
| m2alpftmm_earsaad_ein | null1 | 0.478 | 0.461 | pass |
| m2alpftmm_earsaad_ein | null2 | 0.458 | 0.068 | pass |
| m2alpftmm_earsaad_sfull | null1 | 0.446 | 0.00102 | FAIL |
| m2alpftmm_earsaad_sfull | null2 | 0.452 | 0.0106 | FAIL |

## Frozen probes on test listeners (M1 = LaBraM, M2 = CBraMod; ridge, lambda on validation listeners)

| Probe | Dataset | Setup | n | Val acc 5 s | Test acc 5 s | p (> 0.5) | Test median MESD (s) |
|---|---|---|---|---|---|---|---|
| M1 | avgc | S-ear | 13 | 0.513 | 0.524 | 0.000244 | 600 |
| M1 | avgc | S-full | 13 | 0.497 | 0.518 | 0.000244 | 600 |
| M1 | dtu2020 | S-ear | 44 | 0.519 | 0.541 | 8.09e-06 | 151 |
| M1 | dtu2020 | S-full | 44 | 0.503 | 0.551 | 6.35e-07 | 131 |
| M1 | earsaad | S-ear | 14 | 0.519 | 0.503 | 0.319 | 432 |
| M1 | earsaad | S-full | 14 | 0.513 | 0.527 | 0.024 | 523 |
| M2 | avgc | S-ear | 13 | 0.510 | 0.505 | 0.073 | 600 |
| M2 | avgc | S-full | 13 | 0.515 | 0.520 | 0.000122 | 600 |
| M2 | dtu2020 | E-in | 19 | 0.505 | 0.516 | 0.0636 | 231 |
| M2 | dtu2020 | S-ear | 44 | 0.520 | 0.526 | 0.000337 | 152 |
| M2 | dtu2020 | S-full | 44 | 0.546 | 0.535 | 6.13e-05 | 146 |
| M2 | earsaad | E-around | 14 | 0.546 | 0.526 | 0.0512 | 398 |
| M2 | earsaad | E-in | 14 | 0.510 | 0.539 | 0.00545 | 437 |
| M2 | earsaad | S-ear | 14 | 0.527 | 0.523 | 0.0318 | 424 |
| M2 | earsaad | S-full | 14 | 0.542 | 0.511 | 0.165 | 419 |

