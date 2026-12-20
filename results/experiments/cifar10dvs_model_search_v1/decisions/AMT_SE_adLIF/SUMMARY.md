# AMT_SE_adLIF validation tuning

Mean and sample SD use only the two repeat seeds. All values are validation accuracy.
The screening seed is shown separately. No test evaluation was performed.

| Candidate | Screen 2027 | Repeat 3037 | Repeat 4049 | n | Mean ± sample SD |
|---|---:|---:|---:|---:|---:|
| ab0530bd6f328b5c | 60.39% | 59.22% | 60.94% | 2 | 60.08% ± 1.22% |
| 0d1ced0fcfdbab14 | 60.39% | 59.44% | 60.33% | 2 | 59.89% ± 0.63% |
| a2cd8a1e1da0d9b2 | 59.44% | 58.17% | 59.39% | 2 | 58.78% ± 0.86% |
| 435b5c36c19330dd (PC3 settings) | 58.00% | 57.06% | 57.56% | 2 | 57.31% ± 0.35% |

Selected settings for further evaluation: `{"channel": 0.1, "dropout": 0.15, "epochs": 60, "lr": 0.003, "mixup": 0.1, "stem_decay": 0.0}`.

[Full decision and seed records](SELECTION.json)
