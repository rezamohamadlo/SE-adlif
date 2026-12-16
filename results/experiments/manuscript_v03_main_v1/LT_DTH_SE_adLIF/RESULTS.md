# LT_DTH_SE_adLIF: full evaluation

Statistics use final test accuracy from completed runs only.
Protocol: paper_classification_v1. Baseline: config/paper_baseline.yaml; dataset settings: config/comparison/.
Dataset losses/protocols: SHD: sum_softmax_over_time (paper_classification_v1); SSC: mean_membrane_potentials (ssc_mean_loss_v1); ECG: summed_membrane_potentials (paper_classification_v1)
SHD* training-derived validation: 20%; ECG: 5%; split seeds: SHD* 42, ECG 42.
SSC uses official train/valid/test. Test evaluation follows validation checkpoint selection.

Epochs/batch: SHD 300/256, SSC 40/256, ECG 400/64
Training settings: SHD: LR=0.01, early stopping=False, patience=50, delta=0.001, scheduler patience=9999, factor=0.9; SSC: LR=0.006, early stopping=False, patience=50, delta=0.001, scheduler patience=9999, factor=0.9; ECG: LR=0.01, early stopping=False, patience=50, delta=0.001, scheduler patience=9999, factor=0.9

| Dataset | Seed 42 | Seed 123 | Seed 456 | Seed 789 | Seed 1011 | n | Mean ± sample SD |
|---|---:|---:|---:|---:|---:|---:|---:|
| SHD* | pending | pending | pending | pending | 94.13% | 1 | 94.13% (n=1; SD unavailable) |
| SSC | pending | pending | pending | pending | 80.44% | 1 | 80.44% (n=1; SD unavailable) |
| ECG | pending | pending | pending | 87.49% | 88.71% | 2 | 88.10% ± 0.86% |

<!-- runner-costs:start -->
## Automatically saved test-set activity and cost

Mean ± sample SD across measured completed training seeds. n=1 has no sample SD. Missing measurements remain pending.

| Dataset | n | Total parameters | Trainable parameters | Hidden spikes/sample | Spikes/sample L1 / L2 | Firing fraction (%) L1 / L2 |
|---|---:|---:|---:|---:|---|---|
| SHD* | 1 | 451,488 (n=1) | 450,748 (n=1) | 11,027 (n=1) | 9,022 (n=1) / 2,004 (n=1) | 10.02 (n=1) / 2.23 (n=1) |
| SSC | 1 | 1,691,358 (n=1) | 1,689,883 (n=1) | 46,615 (n=1) | 20,660 (n=1) / 25,956 (n=1) | 9.56 (n=1) / 12.02 (n=1) |
| ECG | 2 | 4,772 ± 0 | 4,694 ± 0 | 30,588 ± 1,615 | 12,255 ± 741 / 18,333 ± 874 | 26.17 ± 1.58 / 39.14 ± 1.87 |

| Dataset | n | SynOps/sample (M) | Dense matrix GFLOPs/sample | Matrix + scalar arithmetic GFLOPs/sample | Logical GOp/sample | Forward ms/sample |
|---|---:|---:|---:|---:|---:|---:|
| SHD* | 1 | 10.21 (n=1) | 0.242895 (n=1) | 0.250372 (n=1) | 0.251353 (n=1) | 1.912 (n=1) |
| SSC | 1 | 55.37 (n=1) | 1.008720 (n=1) | 1.025202 (n=1) | 1.027365 (n=1) | 2.047 (n=1) |
| ECG | 2 | 1.65 ± 0.09 | 0.011053 ± 0.000000 | 0.014678 ± 0.000000 | 0.015151 ± 0.000000 | 42.277 ± 0.263 |

Per-seed evidence: `<dataset>/seed_<seed>/COST_RESULTS.json` and `COST_RESULTS.md`. Spikes use stored sequence lengths including minimum padding/burn-in; compute/runtime includes batch padding. ECG SynOps exclude analog input, whose dense MACs are stored separately. Arithmetic excludes nonlinearities/comparisons; logical GOp is not hardware GFLOPs or energy. Runtime covers uninstrumented forward only, excluding transfer/loading/loss/temporal aggregation. Future measurement does not change training settings or validate baseline compatibility.
<!-- runner-costs:end -->

