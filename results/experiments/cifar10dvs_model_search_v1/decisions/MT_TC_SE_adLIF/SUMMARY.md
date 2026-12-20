# MT_TC_SE_adLIF validation tuning

Mean and sample SD use only the two repeat seeds. All values are validation accuracy.
The screening seed is shown separately. No test evaluation was performed.

| Candidate | Screen 2027 | Repeat 3037 | Repeat 4049 | n | Mean ± sample SD |
|---|---:|---:|---:|---:|---:|
| 0d1ced0fcfdbab14 | 61.11% | 59.61% | 60.22% | 2 | 59.92% ± 0.43% |
| e70601af5e903fb1 | 59.22% | 59.17% | 58.50% | 2 | 58.83% ± 0.47% |
| 3ba827bce32727dd | 59.56% | 58.28% | 58.89% | 2 | 58.58% ± 0.43% |
| 435b5c36c19330dd (PC3 settings) | 58.67% | 57.22% | 57.33% | 2 | 57.28% ± 0.08% |

Selected settings for further evaluation: `{"channel": 0.1, "dropout": 0.15, "epochs": 60, "lr": 0.005, "mixup": 0.05, "stem_decay": 0.0}`.

[Full decision and seed records](SELECTION.json)
