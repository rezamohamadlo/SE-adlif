# CIFAR10-DVS partial queue results

Fresh training with model-specific validation selections. DTH uses 40 epochs and the other models use 60. DTH selection used seed 123, which also appears in this grid. Differences reflect model and training choices together. Ordinary test after validation selection. Earlier pilots used this same test split. Timing is descriptive across GPUs.

| Model | Seed | Best epoch (1-based) | Validation (%) | Validation CE | Test (%) | Test CE | Spikes/sample | Forward ms/sample |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| DTH | 42 | 33 | 55.556 | 1.27992 | 54.400 | 1.32046 | 9915.60 | 0.81295 |
| LT-DTH | 42 | 60 | 59.389 | 1.23849 | 55.600 | 1.33126 | 8385.75 | 0.90844 |
| DTH | 123 | 40 | 59.722 | 1.21184 | 57.400 | 1.30702 | 8921.07 | 0.73749 |
| LT-DTH | 123 | 60 | 62.722 | 1.18881 | 57.400 | 1.32924 | 7832.42 | 0.86505 |
| SE-adLIF | 456 | 60 | 62.444 | 1.31752 | 58.000 | 1.45569 | 8724.02 | 0.64675 |
| MT | 456 | 56 | 60.778 | 1.28678 | 57.700 | 1.36220 | 8520.67 | 0.79587 |
| DTH | 456 | 36 | 58.222 | 1.24592 | 55.200 | 1.35218 | 9550.03 | 0.85042 |
| AMT | 456 | 54 | 60.944 | 1.25111 | 56.900 | 1.33152 | 8499.04 | 0.94592 |
| MT-TC | 456 | 55 | 60.889 | 1.32761 | 59.100 | 1.49261 | 8676.01 | 0.78687 |
| SA-MT | 456 | 38 | 60.167 | 1.23753 | 57.000 | 1.31687 | 8323.58 | 0.70713 |
| LT-DTH | 456 | 59 | 60.444 | 1.23585 | 58.400 | 1.32096 | 7919.86 | 0.70290 |
