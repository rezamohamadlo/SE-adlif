# MT_SE_adLIF validation tuning

Mean and sample SD use only the two repeat seeds. All values are validation accuracy.
The screening seed is shown separately. No test evaluation was performed.

| Candidate | Screen 2027 | Repeat 3037 | Repeat 4049 | n | Mean ± sample SD |
|---|---:|---:|---:|---:|---:|
| 90b81feab16cdb5d | 59.06% | 58.72% | 61.61% | 2 | 60.17% ± 2.04% |
| 0d1ced0fcfdbab14 | 60.94% | 59.50% | 60.28% | 2 | 59.89% ± 0.55% |
| 3ba827bce32727dd | 58.72% | 58.61% | 59.22% | 2 | 58.92% ± 0.43% |
| 435b5c36c19330dd (PC3 settings) | 57.83% | 56.89% | 59.33% | 2 | 58.11% ± 1.73% |

Selected settings for further evaluation: `{"channel": 0.1, "dropout": 0.15, "epochs": 60, "lr": 0.003, "mixup": 0.05, "stem_decay": 0.02}`.

[Full decision and seed records](SELECTION.json)
