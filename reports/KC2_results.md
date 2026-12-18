# KC2: null controls for B1 (listener-independent, content-disjoint)

**Verdict: PASS.** All three nulls are at chance in all 9 dataset x electrode setups (2026-12-15).

Decoder: ridge backward decoder (B1), 1-9 Hz, lags 0-400 ms, lambda chosen on validation listeners,
on the released splits (`src/b1_li.py`). Tables: `reports/tables/b1_li_<dataset>_<setup>.csv`.

## Null definitions
- **Null 1, circular shift:** both candidates are shifted by the same lag (at least 30 s, or a third of
  the trial if shorter). Per-listener binomial test at 5-s windows, Holm across listeners.
- **Null 2, mismatched segment:** both candidates are replaced by envelopes from another test trial of
  the same listener with no shared audio item. Same test.
- **Null 3, permuted targets (D-010 and addenda 1-3):** the decoder is trained on targets in which each
  training EEG trial gets the attended envelope of another training trial with no shared audio item,
  with an independent random circular shift. There are 20 draws per fold, and each listener's per-draw
  5-s accuracies are tested against 0.5 (t-test, Holm across listeners).

Pass rule: no listener significant after Holm correction (alpha 0.05).

## Results (mean accuracy at 5-s windows; minimum Holm p across listeners)

| Dataset | Setup | Null 1 | Null 2 | Null 3 | Real, 5 s / 30 s | Median MESD (s) |
|---|---|---|---|---|---|---|
| DTU 2020 | S-full | 0.493 (p 0.081) | 0.495 (1.000) | 0.502 (1.000) | 0.680 / 0.850 | 16.3 |
| DTU 2020 | S-ear | 0.487 (0.555) | 0.491 (1.000) | 0.504 (1.000) | 0.612 / 0.710 | 51.5 |
| DTU 2020 | E-in | 0.506 (0.915) | 0.509 (0.473) | 0.504 (0.520) | 0.500 / 0.549 | 188.5 |
| Ear-SAAD | S-full | 0.502 (0.251) | 0.485 (1.000) | 0.501 (0.945) | 0.548 / 0.643 | 140.3 |
| Ear-SAAD | S-ear | 0.503 (0.494) | 0.502 (1.000) | 0.496 (0.405) | 0.549 / 0.591 | 166.7 |
| Ear-SAAD | E-around | 0.501 (0.251) | 0.486 (1.000) | 0.501 (1.000) | 0.526 / 0.588 | 144.9 |
| Ear-SAAD | E-in | 0.489 (0.355) | 0.496 (1.000) | 0.502 (0.421) | 0.507 / 0.503 | 597.2 |
| AV-GC-AAD | S-full | 0.501 (0.337) | 0.499 (0.397) | 0.500 (0.713) | 0.577 / 0.676 | 97.0 |
| AV-GC-AAD | S-ear | 0.502 (1.000) | 0.491 (0.739) | 0.500 (1.000) | 0.556 / 0.636 | 189.2 |

DTU 2020 numbers use the balanced split from D-012. MESD is undefined for some listeners when they
are at chance (see the logs).

## How Null 3 was made valid (for the methods section)
Three earlier versions of Null 3 failed for reasons in the null itself, not in the real decoder:
1. **Swapping attended and competing labels** is not a null for a regression decoder. A decoder
   trained on either talker still favours the attended one (68.4 %).
2. **A single permuted decoder** is a fixed random filter. Its chance overlap with the neural speech
   response biases every window the same way, so a per-window binomial test is invalid. This was
   fixed with 20 draws and a test across draws.
3. **Repeated content across listeners** (Ear-SAAD has 6 attended recordings; AV-GC-AAD reuses
   podcast pairs) meant a trial-level permutation often handed an EEG trial the time-aligned envelope
   of its own audio. This was fixed with a content-aware permutation.
4. **Onset-locked structure:** every trial starts at speech onset, so permuted sources still shared a
   time-locked component (about 1 pp off chance on Ear-SAAD). This was fixed with a random circular
   shift of each permuted source.
