# CIFAR10-DVS partial queue results

Fresh training with model-specific validation selections. DTH uses 40 epochs and the other models use 60. DTH selection used seed 123, which also appears in this grid. Differences reflect model and training choices together. Ordinary test after validation selection. Earlier pilots used this same test split. Timing is descriptive across GPUs.

| Model | Seed | Best epoch (1-based) | Validation (%) | Validation CE | Test (%) | Test CE | Spikes/sample | Forward ms/sample |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SE-adLIF | 42 | 50 | 60.389 | 1.32738 | 58.000 | 1.42208 | 8578.08 | 0.53821 |
| MT | 42 | 55 | 60.889 | 1.26015 | 57.500 | 1.35417 | 8693.91 | 0.62098 |
| AMT | 42 | 60 | 61.778 | 1.20530 | 59.000 | 1.31772 | 8618.78 | 0.66790 |
| MT-TC | 42 | 59 | 60.000 | 1.39586 | 58.600 | 1.51593 | 7786.68 | 0.59571 |
| SA-MT | 42 | 56 | 60.556 | 1.28899 | 57.700 | 1.43731 | 7753.06 | 0.56142 |
| SE-adLIF | 789 | 60 | 59.222 | 1.35208 | 57.200 | 1.36640 | 8780.03 | 0.46754 |
| MT | 789 | 55 | 59.000 | 1.34534 | 56.900 | 1.40562 | 9163.33 | 0.56640 |
| DTH | 789 | 39 | 55.944 | 1.27540 | 52.800 | 1.34216 | 9715.35 | 0.61808 |
| AMT | 789 | 60 | 58.778 | 1.30515 | 55.500 | 1.37768 | 8690.14 | 0.72067 |
| MT-TC | 789 | 57 | 60.000 | 1.33568 | 55.800 | 1.50642 | 8499.37 | 0.59803 |
| SA-MT | 789 | 57 | 58.778 | 1.44659 | 56.000 | 1.52991 | 7934.49 | 0.63991 |
| LT-DTH | 789 | 57 | 59.611 | 1.21193 | 57.600 | 1.33205 | 9212.91 | 0.65084 |
