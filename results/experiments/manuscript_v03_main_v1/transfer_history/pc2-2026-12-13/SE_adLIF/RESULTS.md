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
| SHD* | pending | pending | pending | 94.57% | pending | 1 | 94.57% (n=1; SD unavailable) |
| SSC | pending | pending | pending | 80.18% | pending | 1 | 80.18% (n=1; SD unavailable) |
| ECG | pending | 88.00% | pending | pending | pending | 1 | 88.00% (n=1; SD unavailable) |

<!-- runner-costs:start -->
## Automatically saved test-set activity and cost

Mean ± sample SD across measured completed training seeds. n=1 has no sample SD. Missing measurements remain pending.

| Dataset | n | Total parameters | Trainable parameters | Hidden spikes/sample | Spikes/sample L1 / L2 | Firing fraction (%) L1 / L2 |
|---|---:|---:|---:|---:|---|---|
| SHD* | 1 | 450,760 (n=1) | 450,020 (n=1) | 10,813 (n=1) | 9,046 (n=1) / 1,767 (n=1) | 10.04 (n=1) / 1.96 (n=1) |
| SSC | 1 | 1,689,910 (n=1) | 1,688,435 (n=1) | 45,442 (n=1) | 18,625 (n=1) / 26,818 (n=1) | 8.62 (n=1) / 12.42 (n=1) |
| ECG | 1 | 4,692 (n=1) | 4,614 (n=1) | 25,906 (n=1) | 9,654 (n=1) / 16,252 (n=1) | 20.61 (n=1) / 34.70 (n=1) |

| Dataset | n | SynOps/sample (M) | Dense matrix GFLOPs/sample | Matrix + scalar arithmetic GFLOPs/sample | Logical GOp/sample | Forward ms/sample |
|---|---:|---:|---:|---:|---:|---:|
| SHD* | 1 | 10.14 (n=1) | 0.242895 (n=1) | 0.247824 (n=1) | 0.248414 (n=1) | 1.316 (n=1) |
| SSC | 1 | 53.10 (n=1) | 1.008720 (n=1) | 1.019584 (n=1) | 1.020884 (n=1) | 1.444 (n=1) |
| ECG | 1 | 1.38 (n=1) | 0.011053 (n=1) | 0.013455 (n=1) | 0.013740 (n=1) | 30.162 (n=1) |

Per-seed evidence: `<dataset>/seed_<seed>/COST_RESULTS.json` and `COST_RESULTS.md`. Spikes use stored sequence lengths including minimum padding/burn-in; compute/runtime includes batch padding. ECG SynOps exclude analog input, whose dense MACs are stored separately. Arithmetic excludes nonlinearities/comparisons; logical GOp is not hardware GFLOPs or energy. Runtime covers uninstrumented forward only, excluding transfer/loading/loss/temporal aggregation. Future measurement does not change training settings or validate baseline compatibility.
<!-- runner-costs:end -->

