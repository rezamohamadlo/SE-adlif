# DTH validation pilot

Mean ± sample SD across three matched training seeds. Clean training and validation use the same validation-selected weights. No test evaluation.

| Recipe | Clean training (%) | Validation (%) | Gap (pp) |
|---|---:|---:|---:|
| tet_eventmix | 100.00 ± 0.00 | 72.74 ± 0.57 | 27.26 ± 0.57 |
| mean_ce | 100.00 ± 0.00 | 69.91 ± 0.62 | 30.09 ± 0.62 |
| tet | 99.99 ± 0.02 | 68.69 ± 0.45 | 31.31 ± 0.44 |

Selected tet_eventmix with 72.74% mean validation accuracy, below the 84%–86% target. Transfer to six other models awaits review.

[Selection, configuration and evidence](SELECTION.json)
