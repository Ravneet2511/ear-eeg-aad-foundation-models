# Gate G1: recipe choice on the content-disjoint validation cell

Validation listeners x half-B content (never test listeners, never training stories), 5 folds.
Epoch chosen on the half-A validation cell; half B scored once. Values: mean accuracy at 5 s
over (fold, listener) units; n = number of units. Replaces the half-A table, whose deep-model
values sat at a 0.95-0.98 ceiling (DECISIONS.md D-015).

| Scored on | n | M2-adapt lora | M2-adapt lpft | M2-adapt ft | A1 (lora, random init) | B2 | B1 | T* |
|---|---|---|---|---|---|---|---|---|
| earsaad E-around | 9 | 0.487 | 0.526 | 0.537 | 0.514 | 0.529 | 0.554 | B1 |
| dtu2020 E-in | 14 | 0.680 | 0.689 | 0.688 | 0.686 | 0.674 | 0.500 | B2 |

Winning recipe (mean over both setups): **ft** (lora 0.584, lpft 0.608, ft 0.612).
Rule a, M2-adapt beats A1 by >= 2 pp (mean over P1 setups): False (gap +1.2 pp; paired Wilcoxon over 23 units, one-sided p = 0.397, descriptive).
Rule b, M2-adapt within 5 pp of T* on at least one P1 setup: True.
**G1: FAIL.** P1 is still tested and reported as a negative result (PROTOCOL.md 6).
