# CIFAR10-DVS two-pixel spatial augmentation

Each run used a checkpoint selected by validation accuracy. Seeds 42 and 123 informed the choice of augmentation. The other three seeds extend the comparison on the same validation split.

| Seed | Baseline accuracy | Two-pixel accuracy | Paired difference (pp) |
|---:|---:|---:|---:|
| 42 | 36.22% | 47.56% | +11.33 |
| 123 | 36.94% | 47.78% | +10.83 |
| 456 | 37.00% | 47.00% | +10.00 |
| 789 | 38.22% | 49.94% | +11.72 |
| 1011 | 37.28% | 48.50% | +11.22 |

Mean paired gain across five seeds: +11.02 pp (sample SD 0.65 pp).
Mean paired gain on the three additional seeds: +10.98 pp.
