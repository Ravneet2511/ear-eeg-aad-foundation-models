# KC4: trial-run timing and GPU-hour projection (measured 2026-12-15, projection 2026-12-16)

GPU: RTX 4060 Laptop, 8 GB. Batch size 64 for all models (largest tested). Raw measurements are in
`reports/compute_trial_raw.jsonl` (40 training steps each, fold 0, no test evaluation).

## Measured
| Model | Dataset / setup | s per step | Steps per epoch | Peak GPU memory |
|---|---|---|---|---|
| B2 | DTU 2020 S-full | 0.229 | 65 | 0.05 GiB |
| B2 | Ear-SAAD S-full | 0.248 | 38 | 0.04 GiB |
| B2 | AV-GC-AAD S-full | 0.234 | 117 | 0.05 GiB |
| CBraMod fine-tuned | DTU 2020 S-full | 0.342 | 63 | 4.54 GiB |
| CBraMod fine-tuned | Ear-SAAD S-full | 0.182 | 38 | 1.97 GiB |
| CBraMod fine-tuned | Ear-SAAD E-around | 0.166 | 38 | 1.29 GiB |
| A1 | DTU 2020 S-full | 0.342 | 63 | 4.54 GiB |
| A1 | Ear-SAAD E-around | 0.130 | 38 | 1.29 GiB |

No configuration comes near the 7 GB limit. Two full 10-epoch pipeline runs (D-013) gave about
4 min per DTU 2020 run including loading, validation and test scoring, which matches the projection.

## Projection for the protocol's run matrix (PROTOCOL.md 8)
Per-run costs from the measurements above (every run at full epochs, +30 % validation, +1 min loading
and scoring). M2-adapt and A1 are costed as fine-tuned CBraMod; LoRA runs are cheaper.

| Block | GPU-h |
|---|---|
| Already spent: timing runs and tuning (48 trials, validation only) | about 3.5 |
| G1 recipe comparison (3 recipes, P1 setups, validation) | 4.0 |
| B2, all setups, 5 folds | 5.0 |
| M2-adapt, 7 setups, 5 folds (3 seeds on P1 setups, 2 elsewhere) | 3.5 |
| A1 (DTU 2020 E-in, S-full; Ear-SAAD E-around) | 1.5 |
| P2 calibration (1, 2, 5 min; M2-adapt and B2) | 2.5 |
| S1 learning curves | 2.0 |
| Controls on trained models, EOG-only | 1.0 |
| **Total remaining** | **19.5** |

**KC4: PASS** (3.5 spent + 19.5 projected = 23 GPU-h, at most 25 allowed). Early stopping (patience 3)
will lower the real total. Cut order if needed: PROTOCOL.md 8.

Note: B2 is cheap on the GPU, but its runs are bound by CPU-side batching. If wall-clock time matters,
two B2 runs can share the GPU. The ledger records the wall-clock time of each run as its GPU time,
which overstates GPU use in that case.
