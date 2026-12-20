# CIFAR10-DVS partial queue results

Fresh training with model-specific validation selections. DTH uses 40 epochs and the other models use 60. DTH selection used seed 123, which also appears in this grid. Differences reflect model and training choices together. Ordinary test after validation selection. Earlier pilots used this same test split. Timing is descriptive across GPUs.

| Model | Seed | Best epoch (1-based) | Validation (%) | Validation CE | Test (%) | Test CE | Spikes/sample | Forward ms/sample |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SE-adLIF | 123 | 54 | 61.444 | 1.29846 | 60.100 | 1.40741 | 8119.01 | 0.44374 |
| MT | 123 | 57 | 58.722 | 1.32382 | 58.200 | 1.39258 | 8947.01 | 0.58390 |
| AMT | 123 | 51 | 59.222 | 1.26055 | 56.600 | 1.36349 | 8431.83 | 0.66900 |
| MT-TC | 123 | 47 | 60.611 | 1.26201 | 57.500 | 1.38454 | 8559.28 | 0.57907 |
| SA-MT | 123 | 58 | 59.833 | 1.40727 | 57.700 | 1.47105 | 8474.84 | 0.59841 |
| SE-adLIF | 1011 | 50 | 59.056 | 1.30724 | 56.400 | 1.37883 | 9188.13 | 0.44238 |
| MT | 1011 | 57 | 59.889 | 1.33039 | 56.200 | 1.40763 | 9247.20 | 0.57510 |
| DTH | 1011 | 39 | 56.556 | 1.28145 | 56.500 | 1.32910 | 10204.46 | 0.58075 |
| AMT | 1011 | 53 | 59.056 | 1.27003 | 58.500 | 1.29744 | 9302.00 | 0.65506 |
| MT-TC | 1011 | 51 | 61.222 | 1.25147 | 59.400 | 1.37252 | 8106.86 | 0.57997 |
| SA-MT | 1011 | 57 | 60.667 | 1.29674 | 56.900 | 1.47188 | 7758.38 | 0.60625 |
| LT-DTH | 1011 | 60 | 60.667 | 1.23288 | 59.000 | 1.34317 | 10069.61 | 0.63837 |
