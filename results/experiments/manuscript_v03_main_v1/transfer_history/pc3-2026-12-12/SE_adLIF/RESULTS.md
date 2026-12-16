# SE_adLIF: full evaluation

Statistics use final test accuracy from completed runs only.
Protocol: paper_classification_v1. Baseline: config/paper_baseline.yaml; dataset settings: config/comparison/.
Dataset losses/protocols: SHD: sum_softmax_over_time (paper_classification_v1); SSC: mean_membrane_potentials (ssc_mean_loss_v1); ECG: summed_membrane_potentials (paper_classification_v1)
SHD* training-derived validation: 20%; ECG: 5%; split seeds: SHD* 42, ECG 42.
SSC uses official train/valid/test. Test evaluation follows validation checkpoint selection.

Epochs/batch: SHD 300/256, SSC 40/256, ECG 400/64
Training settings: SHD: LR=0.01, early stopping=False, patience=50, delta=0.001, scheduler patience=9999, factor=0.9; SSC: LR=0.006, early stopping=False, patience=50, delta=0.001, scheduler patience=9999, factor=0.9; ECG: LR=0.01, early stopping=False, patience=50, delta=0.001, scheduler patience=9999, factor=0.9

| Dataset | Seed 42 | Seed 123 | Seed 456 | Seed 789 | Seed 1011 | n | Mean ± sample SD |
|---|---:|---:|---:|---:|---:|---:|---:|
| SHD* | pending | pending | pending | pending | 93.07% | 1 | 93.07% (n=1; SD unavailable) |
| SSC | pending | pending | pending | pending | 79.99% | 1 | 79.99% (n=1; SD unavailable) |
| ECG | pending | pending | 88.44% | pending | pending | 1 | 88.44% (n=1; SD unavailable) |

<!-- runner-costs:start -->
## Automatically saved test-set activity and cost

Mean ± sample SD across measured completed training seeds. n=1 has no sample SD. Missing measurements remain pending.

| Dataset | n | Total parameters | Trainable parameters | Hidden spikes/sample | Spikes/sample L1 / L2 | Firing fraction (%) L1 / L2 |
|---|---:|---:|---:|---:|---|---|
| SHD* | 1 | 450,760 (n=1) | 450,020 (n=1) | 10,618 (n=1) | 8,752 (n=1) / 1,865 (n=1) | 9.72 (n=1) / 2.07 (n=1) |
| SSC | 1 | 1,689,910 (n=1) | 1,688,435 (n=1) | 44,833 (n=1) | 18,668 (n=1) / 26,165 (n=1) | 8.64 (n=1) / 12.11 (n=1) |
| ECG | 1 | 4,692 (n=1) | 4,614 (n=1) | 26,612 (n=1) | 10,087 (n=1) / 16,526 (n=1) | 21.54 (n=1) / 35.28 (n=1) |

| Dataset | n | SynOps/sample (M) | Dense matrix GFLOPs/sample | Matrix + scalar arithmetic GFLOPs/sample | Logical GOp/sample | Forward ms/sample |
|---|---:|---:|---:|---:|---:|---:|
| SHD* | 1 | 9.97 (n=1) | 0.242895 (n=1) | 0.247824 (n=1) | 0.248414 (n=1) | 1.276 (n=1) |
| SSC | 1 | 52.67 (n=1) | 1.008720 (n=1) | 1.019584 (n=1) | 1.020884 (n=1) | 1.385 (n=1) |
| ECG | 1 | 1.42 (n=1) | 0.011053 (n=1) | 0.013455 (n=1) | 0.013740 (n=1) | 29.558 (n=1) |

Per-seed evidence: `<dataset>/seed_<seed>/COST_RESULTS.json` and `COST_RESULTS.md`. Spikes use stored sequence lengths including minimum padding/burn-in; compute/runtime includes batch padding. ECG SynOps exclude analog input, whose dense MACs are stored separately. Arithmetic excludes nonlinearities/comparisons; logical GOp is not hardware GFLOPs or energy. Runtime covers uninstrumented forward only, excluding transfer/loading/loss/temporal aggregation. Future measurement does not change training settings or validate baseline compatibility.
<!-- runner-costs:end -->

