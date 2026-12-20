# Positive control: CBraMod on MentalArithmetic (D-024)

Published: balanced accuracy 0.7256 +- 0.0132, AUROC 0.7905, AUC-PR 0.6267.
Pass rule (fixed before running): official-arm mean balanced accuracy >= 0.6756 and mean AUROC >= 0.7405.

```
         val_auroc         test_bal_acc         test_auroc         test_auc_pr         minutes        
              mean     std         mean     std       mean     std        mean     std    mean     std
arm                                                                                                   
m2recipe    0.9130  0.0099       0.5336  0.0401     0.6949  0.0670      0.5057  0.0677  0.3361  0.0891
official    0.8887  0.0137       0.5833  0.0250     0.6713  0.0142      0.4087  0.0316  2.1507  0.0929
random      0.7992  0.0423       0.6250  0.0572     0.7106  0.0499      0.4761  0.0860  2.0874  0.0163
```

Verdict: FAIL

```
     arm  seed  best_epoch  val_auroc  test_bal_acc  test_auroc  test_auc_pr  minutes
official    11          17     0.8849        0.5764      0.6781       0.4128   2.2567
official    22          13     0.9039        0.6111      0.6808       0.4381   2.1120
official    33           5     0.8774        0.5625      0.6549       0.3753   2.0834
  random    11           4     0.8338        0.6597      0.7338       0.4587   2.1057
  random    22           5     0.7520        0.5590      0.6534       0.4001   2.0822
  random    33          10     0.8118        0.6562      0.7446       0.5695   2.0744
m2recipe    11           4     0.9051        0.5104      0.7611       0.5792   0.2473
m2recipe    22           8     0.9099        0.5104      0.6963       0.4918   0.4255
m2recipe    33           6     0.9241        0.5799      0.6272       0.4460   0.3355
```

GPU minutes total: 13.7
## Follow-up: official CBraMod code (commit b9e9610), unchanged except paths, lmdb stand-in, CUDA index

| seed | balanced acc | AUROC | AUC-PR |
|---|---|---|---|
| 3407 | 0.6076 | 0.7535 | 0.5447 |
| 11 | 0.5451 | 0.6515 | 0.4416 |
| 22 | 0.5799 | 0.6981 | 0.4930 |
| 33 | 0.5729 | 0.6421 | 0.3883 |
| mean +- SD | 0.5764 +- 0.0257 | 0.6863 +- 0.0511 | 0.4669 |

Conclusion: our integration (0.583 / 0.671) matches the official code; neither reproduces the published 0.7256 / 0.7905.
