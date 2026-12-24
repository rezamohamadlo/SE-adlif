# DTH confirmation on CIFAR10-DVS

Mean ± sample SD over three matched fresh seeds. Training accuracy uses the clean training split at the selected validation checkpoint. The screening seed is excluded. No test evaluation.

| Recipe | Clean training (%) | Validation (%) | Gap (pp) | Δ control (pp) |
|---|---:|---:|---:|---:|
| strong_ce_event | 100.00 ± 0.00 | 75.52 ± 0.61 | 24.48 ± 0.61 | +2.43 |
| sqrt_ce_event | 100.00 ± 0.00 | 74.80 ± 0.56 | 25.20 ± 0.56 | +1.70 |
| sqrt_tet_event | 100.00 ± 0.00 | 74.56 ± 0.64 | 25.44 ± 0.64 | +1.46 |
| combined_tet_mix | 99.97 ± 0.01 | 74.35 ± 0.03 | 25.62 ± 0.02 | +1.26 |
| strong_tet_event | 99.99 ± 0.01 | 74.09 ± 0.27 | 25.89 ± 0.26 | +1.00 |
| residual_tet_mix | 100.00 ± 0.00 | 74.07 ± 0.17 | 25.93 ± 0.17 | +0.98 |
| control | 100.00 ± 0.01 | 73.09 ± 0.08 | 26.90 ± 0.09 | +0.00 |

Selected strong_ce_event. The 85% mean validation minimum was missed.
Δ control is the validation difference from the fresh pilot control. All selections reuse the same validation records. Transfer requires separate review.

[Configuration and verified evidence](SELECTION.json)
