# CIFAR10-DVS Pilot Accuracy Report

Test accuracy ranged from **32.90% to 35.00%** across three models trained with seed 42. A fixed, class-stratified split provided 7,200 training, 1,800 validation, and 1,000 test recordings. Each model trained for 40 epochs, and its best checkpoint was selected by validation accuracy.

## Accuracy results

| Model | Training accuracy | Validation accuracy | Test accuracy |
|---|---:|---:|---:|
| SE-adLIF (reference) | 96.68% | 38.89% | 35.00% |
| MT (multitimescale adaptation) | 97.37% | 35.06% | 32.90% |
| DTH (dynamic threshold) | 97.87% | 37.44% | 35.00% |

Training and validation accuracies are from the epoch selected for each model. The gap of 57.79–62.32 percentage points is consistent with substantial overfitting. DTH matched the reference on the test set, and MT scored 2.10 percentage points lower. [Pilot results](../../../results/experiments/cifar10dvs_pilot_v1/SUMMARY.md)

## Planned experiments

The five-seed comparison uses the same protocol to check whether the low accuracy is consistent across seeds. In a separate follow-up, we will test stronger regularization on SE-adLIF, starting with dropout, and use validation accuracy to assess improvement. If the gain holds across seeds, we will freeze the revised settings and compare all three models under that protocol. Results on the previously used test split will be reported as exploratory.
