# SE_adLIF validation tuning

Mean and sample SD use only the two repeat seeds. All values are validation accuracy.
The screening seed is shown separately. No test evaluation was performed.

| Candidate | Screen 2027 | Repeat 3037 | Repeat 4049 | n | Mean ± sample SD |
|---|---:|---:|---:|---:|---:|
| 0d1ced0fcfdbab14 | 60.67% | 60.67% | 60.28% | 2 | 60.47% ± 0.27% |
| 07fe66eaa81b94cf | 59.72% | 60.44% | 59.33% | 2 | 59.89% ± 0.79% |
| 3ba827bce32727dd | 59.17% | 57.67% | 58.56% | 2 | 58.11% ± 0.63% |
| 435b5c36c19330dd (PC3 settings) | 56.61% | 58.67% | 56.67% | 2 | 57.67% ± 1.41% |

Selected settings for further evaluation: `{"channel": 0.1, "dropout": 0.15, "epochs": 60, "lr": 0.005, "mixup": 0.05, "stem_decay": 0.0}`.

[Full decision and seed records](SELECTION.json)
