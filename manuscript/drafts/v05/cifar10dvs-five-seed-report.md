# CIFAR10-DVS Five-Seed Accuracy Report

Test accuracy ranged from **31.70% to 34.50%** across all 15 runs. The three models had similar mean accuracies, ranging from 32.64% to 32.92%.

## Experimental setup

SE-adLIF, MT, and DTH were each trained from scratch for 40 epochs using five matched seeds. The class-stratified split held 7,200 training, 1,800 validation, and 1,000 test recordings. Checkpoints were selected by validation accuracy and evaluated on the same test split used in the pilot.

## Test accuracy by training seed

| Model | 42 | 123 | 456 | 789 | 1011 | Mean ± sample SD |
|---|---:|---:|---:|---:|---:|---:|
| SE-adLIF | 32.40% | 34.40% | 33.00% | 32.00% | 32.80% | 32.92 ± 0.91% |
| MT | 32.40% | 31.70% | 33.20% | 32.80% | 33.10% | 32.64 ± 0.61% |
| DTH | 32.30% | 33.60% | 32.00% | 32.00% | 34.50% | 32.88 ± 1.12% |

Relative to SE-adLIF, the mean paired differences were −0.28 percentage points for MT and −0.04 for DTH. For example, SE-adLIF with seed 42 reached 97.39% training accuracy and 36.22% validation accuracy at the selected epoch. This gap is consistent with substantial overfitting.

## Reporting decision

The completed baseline answers the immediate question about achievable accuracy under the current protocol. A separate regularization study could improve generalization. If CIFAR10-DVS is to become a main manuscript result, we propose testing stronger dropout on SE-adLIF and checking whether validation accuracy improves across seeds. If the gain holds, we would fix the revised settings and compare all three models. Any further results on the previously used test split would be exploratory.

[Five-seed results and per-run evidence](../../../results/experiments/cifar10dvs_full_v1/SUMMARY.json)
