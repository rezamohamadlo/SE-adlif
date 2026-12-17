# CIFAR10-DVS MT and DTH test accuracy with two-pixel training augmentation

Each checkpoint was selected by validation accuracy. Training accuracy is measured on shifted inputs. Test scores use ordinary inference on the 1,000 previously evaluated recordings and are exploratory.

| Model | Seed | Selected epoch | Train | Validation | Test | Unaugmented test | Test gain (pp) | Validation minus test (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| MT | 42 | 38 | 55.76% | 46.72% | 42.50% | 32.40% | +10.10 | +4.22 |
| MT | 123 | 39 | 58.03% | 46.94% | 44.40% | 31.70% | +12.70 | +2.54 |
| DTH | 42 | 39 | 60.11% | 48.28% | 43.70% | 32.30% | +11.40 | +4.58 |
| DTH | 123 | 37 | 59.49% | 49.28% | 43.80% | 33.60% | +10.20 | +5.48 |

| Model | Seeds | Mean test accuracy (sample SD) | Mean paired test gain (sample SD) |
|---|---:|---:|---:|
| MT | 2 | 43.45% (1.34 pp) | +11.40 pp (1.84 pp) |
| DTH | 2 | 43.75% (0.07 pp) | +10.80 pp (0.85 pp) |
