# LT_DTH_SE_adLIF validation tuning

Mean and sample SD use only the two repeat seeds. All values are validation accuracy.
The screening seed is shown separately. No test evaluation was performed.

| Candidate | Screen 2027 | Repeat 3037 | Repeat 4049 | n | Mean ± sample SD |
|---|---:|---:|---:|---:|---:|
| 07fe66eaa81b94cf | 59.50% | 61.00% | 60.33% | 2 | 60.67% ± 0.47% |
| cb25f0042bee47df | 58.83% | 59.67% | 58.00% | 2 | 58.83% ± 1.18% |
| a110f62f79f374b8 | 60.28% | 56.89% | 59.00% | 2 | 57.94% ± 1.49% |
| 435b5c36c19330dd (PC3 settings) | 57.50% | 58.78% | 56.56% | 2 | 57.67% ± 1.57% |

Selected settings for further evaluation: `{"channel": 0.1, "dropout": 0.15, "epochs": 60, "lr": 0.003, "mixup": 0.2, "stem_decay": 0.0}`.

[Full decision and seed records](SELECTION.json)
