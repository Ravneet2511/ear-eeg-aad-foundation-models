# P1 (TEST)

- dtu2020 E-in: T* = B2, n = 19; median MESD M2-adapt 600.0 s (16 capped), T* 235.9 s (6 capped), A1 600.0 s (17 capped)
- earsaad E-around: T* = B1, n = 14; median MESD M2-adapt 600.0 s (9 capped), T* 465.4 s (7 capped), A1 600.0 s (11 capped)

Mean accuracy is in tables/test_S2_accuracy.csv. MESD capped at 600 s; capped listeners are ties at the cap.

**P1 (M2-adapt < T*, one-sided Wilcoxon):** n = 33, W = 37, p = 0.999, median difference -105.2 s (95 % CI -395.6 to 0.0), r_rb = -0.75. Positive difference favours M2-adapt. **NOT SUPPORTED.**

## KC6 envelope-only twins (5 s, per-listener binomial, Holm)

| Setup | Twin | Mean acc | Min adj. p | KC6 |
|---|---|---|---|---|
| dtu2020 S-full | b2_envonly | 0.503 | 1 | pass |
| dtu2020 S-full | m2_envonly | 0.527 | 0.891 | pass |
| dtu2020 S-ear | m2_envonly | 0.499 | 0.555 | pass |
| dtu2020 E-in | b2_envonly | 0.500 | 1 | pass |
| dtu2020 E-in | m2_envonly | 0.497 | 0.192 | pass |
| dtu2020 E-in | a1_envonly | 0.474 | 0.0145 | FAIL |
| earsaad S-full | m2_envonly | 0.451 | 0.00463 | FAIL |
| earsaad E-around | b2_envonly | 0.506 | 0.714 | pass |
| earsaad E-around | m2_envonly | 0.510 | 1 | pass |
| earsaad E-around | a1_envonly | 0.497 | 1 | pass |
| earsaad E-in | m2_envonly | 0.460 | 0.163 | pass |
| avgc S-full | m2_envonly | 0.509 | 0.000527 | FAIL |
