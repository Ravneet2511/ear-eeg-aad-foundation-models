# KC3: frozen foundation-model probe above chance (validation only)

Ridge probe on frozen features (PCA 32, context t-1..t+1), per fold; score = per-validation-listener
5-s match-mismatch accuracy; one-sided Wilcoxon vs 0.5. No test data used (pre-registration).

Verdict: **PASS**. The KC3 cells (CBraMod = m2, S-full on DTU 2020 and Ear-SAAD) are both above chance.

| Model | Dataset | Setup | Val acc 5 s | p | Pass |
|---|---|---|---|---|---|
| CBraMod (m2) | DTU 2020 | S-full | 0.546 | <0.001 | yes |
| CBraMod (m2) | DTU 2020 | S-ear | 0.520 | 0.030 | yes |
| CBraMod (m2) | DTU 2020 | E-in | 0.505 | 0.229 | no |
| CBraMod (m2) | Ear-SAAD | S-full | 0.553 | 0.020 | yes |
| CBraMod (m2) | Ear-SAAD | S-ear | 0.544 | 0.002 | yes |
| CBraMod (m2) | Ear-SAAD | E-around | 0.540 | 0.006 | yes |
| CBraMod (m2) | Ear-SAAD | E-in | 0.524 | 0.020 | yes |
| CBraMod (m2) | AV-GC-AAD | S-full | 0.515 | 0.031 | yes |
| CBraMod (m2) | AV-GC-AAD | S-ear | 0.510 | 0.031 | yes |
| LaBraM (m1) | DTU 2020 | S-full | 0.503 | 0.616 | no |
| LaBraM (m1) | DTU 2020 | S-ear | 0.519 | 0.033 | yes |
| LaBraM (m1) | Ear-SAAD | S-full | 0.538 | 0.004 | yes |
| LaBraM (m1) | Ear-SAAD | S-ear | 0.553 | 0.004 | yes |
| LaBraM (m1) | AV-GC-AAD | S-full | 0.497 | 0.578 | no |
| LaBraM (m1) | AV-GC-AAD | S-ear | 0.513 | 0.016 | yes |

Per-cell files: reports/probes/*_kc3.json and *_val.parquet.
