# CIFAR10-DVS partial queue results

Fresh training with the PC3 configuration selected on DTH seed 123. Ordinary test after validation selection. Earlier pilots used this same test split. Timing is descriptive across GPUs.

| Model | Seed | Best epoch (1-based) | Validation (%) | Validation CE | Test (%) | Test CE | Spikes/sample | Forward ms/sample |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SE-adLIF | 42 | 39 | 57.556 | 1.26739 | 54.500 | 1.35704 | 9527.90 | 0.55462 |
| MT | 42 | 35 | 57.167 | 1.30133 | 55.400 | 1.34318 | 9196.35 | 0.58730 |
| AMT | 42 | 37 | 59.056 | 1.24787 | 56.400 | 1.30392 | 9452.65 | 0.69320 |
| MT-TC | 42 | 39 | 56.389 | 1.33425 | 57.500 | 1.36902 | 9059.52 | 0.60597 |
| SA-MT | 42 | 34 | 57.611 | 1.23804 | 53.900 | 1.32886 | 9880.93 | 0.65501 |
| SE-adLIF | 789 | 39 | 57.111 | 1.28425 | 53.400 | 1.37321 | 10059.17 | 0.49400 |
| MT | 789 | 37 | 56.000 | 1.35476 | 52.300 | 1.44731 | 9528.93 | 0.62028 |
| DTH | 789 | 37 | 57.833 | 1.29818 | 52.100 | 1.37467 | 9737.50 | 0.60484 |
