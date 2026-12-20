20 DECEMBER 2026     /     35 RUNS     /     5 MATCHED TRAINING SEEDS

# CIFAR10-DVS accuracy across seven models

Values are **mean ± sample SD** across five matched training seeds per model.

| Model | Training (%)† | Validation (%) | Test (%) |
| --- | ---: | ---: | ---: |
| SE-adLIF | 81.13 ± 3.34 | 60.51 ± 1.45 | 57.94 ± 1.38 |
| DTH | 68.61 ± 3.64 | 57.20 ± 1.74 | 55.26 ± 1.80 |
| LT-DTH | 72.84 ± 2.21 | 60.57 ± 1.32 | 57.60 ± 1.29 |
| MT | 79.79 ± 2.35 | 59.86 ± 0.99 | 57.30 ± 0.77 |
| MT-TC | 80.24 ± 3.12 | 60.54 ± 0.54 | 58.08 ± 1.47 |
| AMT | 76.05 ± 1.77 | 59.96 ± 1.33 | 57.30 ± 1.43 |
| SA-MT | 78.44 ± 5.00 | 60.00 ± 0.76 | 57.06 ± 0.70 |

**† Training accuracy.** The training column uses the rounded, Mixup-weighted scores in the 35 run summaries. In all 12 available raw logs, the summary score came from the epoch before the selected checkpoint. The other 23 logs were unavailable, so the exact training accuracy at the selected epoch remains unverified.

**Evaluation.** Each model trained from scratch on 7,200 recordings. Accuracy on 1,800 validation recordings determined which checkpoint to test on 1,000 recordings without augmentation.

**Interpretation.** DTH trained for 40 epochs and the other models for 60. Training settings varied across models. The comparison is exploratory because DTH selection reused one training seed and earlier pilots used the same test split.

[Study design](../../../docs/experiments/cifar10dvs-selected-v1.md)   ·   [PC1 results](../../../results/experiments/cifar10dvs_selected_v1/queues/bcd58c146c874170bc64f0789046e513/SUMMARY.json)   ·   [PC2 results](../../../results/experiments/cifar10dvs_selected_v1/queues/14f09f02b6d74fea930a07256a2806d5/SUMMARY.json)   ·   [PC3 results](../../../results/experiments/cifar10dvs_selected_v1/queues/95553317bb254093a62c742bf2cadff1/SUMMARY.json)   ·   [Verification record](../../../results/provenance/cifar10dvs-selected-v1-pc2-pc3-transfer.json)
