# Gate G2 pre-check: B2 on DTU 2020 S-full (validation only)

Shifted same-stream negatives (D-016); accuracy at 5 s on the content-disjoint validation cell
(validation listeners x half B). No test data read. G2 target: >= 0.746 (CoupleFlow 79.6 % - 5 pp).

| Config (layers/filters/spatial/max epochs) | fold 0 | fold 1 | mean f0-1 | epochs run |
|---|---|---|---|---|
| reference 3/16/8/10 | 0.712 | 0.731 | 0.721 | - |
| 3/16/8/30 | 0.712 | 0.731 | 0.721 | 8, 12 |
| 4/16/8/30 | 0.706 | 0.700 | 0.703 | 13, 12 |
| 5/16/8/30 | 0.585 | 0.718 | 0.652 | 12, 24 |
| 3/32/16/30 | 0.700 | 0.740 | 0.720 | 7, 15 |
| 4/32/16/30 | 0.712 | 0.719 | 0.715 | 11, 11 |
| 5/32/16/30 | 0.682 | 0.647 | 0.665 | 15, 24 |
| 4/32/8/30 | 0.694 | 0.731 | 0.712 | 11, 21 |

Best config 3/16/8/30, 5 folds: 0.712, 0.731, 0.717, 0.723, 0.737; mean **0.724** (reference 3/16/8/10: 0.724).
Envelope-only twin (fold 0): 0.462 (must be near 0.5).
G2 pre-check: **FAIL** (target 0.746).
Caveat: CoupleFlow's 79.6 % is not on a listener- and content-disjoint split; the comparison is indicative.
