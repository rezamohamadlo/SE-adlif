# CIFAR10-DVS five-seed comparison

Each run used a validation-selected checkpoint and ordinary inference on the fixed test set.
The split was also used for the pilot.

| Model | Seed | Best validation accuracy | Test accuracy | Test cross-entropy |
|---|---:|---:|---:|---:|
| SE-adLIF | 42 | 36.22% | 32.40% | 4.480275 |
| SE-adLIF | 123 | 36.94% | 34.40% | 4.830346 |
| SE-adLIF | 456 | 37.00% | 33.00% | 4.526617 |
| SE-adLIF | 789 | 38.22% | 32.00% | 3.281883 |
| SE-adLIF | 1011 | 37.28% | 32.80% | 4.504662 |
| MT | 42 | 35.33% | 32.40% | 4.049696 |
| MT | 123 | 34.61% | 31.70% | 3.072822 |
| MT | 456 | 36.17% | 33.20% | 3.796058 |
| MT | 789 | 36.56% | 32.80% | 4.862656 |
| MT | 1011 | 35.78% | 33.10% | 2.804526 |
| DTH | 42 | 37.44% | 32.30% | 3.671865 |
| DTH | 123 | 36.61% | 33.60% | 4.585735 |
| DTH | 456 | 36.83% | 32.00% | 4.478892 |
| DTH | 789 | 37.22% | 32.00% | 4.745833 |
| DTH | 1011 | 35.94% | 34.50% | 4.497514 |

## Across training seeds

Values are mean ± sample SD. Paired differences are model minus reference within each seed. Positive accuracy and negative cross-entropy differences favor the model.

| Model | n | Test accuracy (%) | Test cross-entropy | Paired accuracy difference (pp) | Paired cross-entropy difference |
|---|---:|---:|---:|---:|---:|
| SE-adLIF | 5 | 32.9200 ± 0.9121 | 4.3248 ± 0.6001 | — | — |
| MT | 5 | 32.6400 ± 0.6107 | 3.7172 ± 0.8181 | -0.2800 ± 1.3846 | -0.6076 ± 1.3557 |
| DTH | 5 | 32.8800 ± 1.1212 | 4.3960 ± 0.4183 | -0.0400 ± 1.0644 | 0.0712 ± 0.8416 |
