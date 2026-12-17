# CIFAR10-DVS two-pixel augmentation test results

Ordinary inference on the fixed 1,000-record test split using five validation-selected checkpoints. This split was previously used for the baseline, so the results are exploratory.
Training accuracy is for shifted inputs. Training and validation accuracies come from the selected epoch.

| Seed | Train accuracy | Validation accuracy | Test accuracy | Baseline test | Test gain (pp) | Validation–test gap (pp) |
|---:|---:|---:|---:|---:|---:|---:|
| 42 | 58.81% | 47.56% | 46.40% | 32.40% | +14.00 | +1.16 |
| 123 | 59.78% | 47.78% | 44.80% | 34.40% | +10.40 | +2.98 |
| 456 | 56.67% | 47.00% | 45.30% | 33.00% | +12.30 | +1.70 |
| 789 | 58.06% | 49.94% | 44.20% | 32.00% | +12.20 | +5.74 |
| 1011 | 55.97% | 48.50% | 42.60% | 32.80% | +9.80 | +5.90 |

Mean test accuracy: 44.66% (sample SD 1.41 pp).
Mean paired test gain: +11.74 pp (sample SD 1.67 pp).
