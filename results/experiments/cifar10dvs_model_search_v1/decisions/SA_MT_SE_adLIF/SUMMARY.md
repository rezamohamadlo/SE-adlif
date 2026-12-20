# SA_MT_SE_adLIF validation tuning

Mean and sample SD use only the two repeat seeds. All values are validation accuracy.
The screening seed is shown separately. No test evaluation was performed.

| Candidate | Screen 2027 | Repeat 3037 | Repeat 4049 | n | Mean ± sample SD |
|---|---:|---:|---:|---:|---:|
| 0d1ced0fcfdbab14 | 61.33% | 60.00% | 61.61% | 2 | 60.81% ± 1.14% |
| e70601af5e903fb1 | 59.89% | 58.94% | 58.33% | 2 | 58.64% ± 0.43% |
| 3801b3018676a6e5 | 60.00% | 57.50% | 59.11% | 2 | 58.31% ± 1.14% |
| 435b5c36c19330dd (PC3 settings) | 58.00% | 57.78% | 57.61% | 2 | 57.69% ± 0.12% |

Selected settings for further evaluation: `{"channel": 0.1, "dropout": 0.15, "epochs": 60, "lr": 0.005, "mixup": 0.05, "stem_decay": 0.0}`.

[Full decision and seed records](SELECTION.json)
