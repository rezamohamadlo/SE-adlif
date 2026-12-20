# CIFAR10-DVS selected configurations

All seven model recipes are available. The six model-specific searches completed 180 runs (30 per model). DTH retains the prior single-seed selection. All scores are ordinary validation accuracy.

| Model | Selected validation accuracy | LR | Epochs | Mixup alpha | Stem decay | Evidence |
|---|---:|---:|---:|---:|---:|---|
| SE_adLIF | 60.47 ± 0.27% | 0.005 | 60 | 0.05 | 0 | [Selection](../../experiments/cifar10dvs_model_search_v1/decisions/SE_adLIF/SELECTION.json) |
| DTH_SE_adLIF | 61.28% (seed 123) | 0.003 | 40 | 0.05 | 0 | [Selection](../../experiments/cifar10dvs_search_input_v1/mixup005/DTH_SE_adLIF/CIFAR10DVS/seed_123/SPATIAL_SHIFT_RESULT.json) |
| MT_SE_adLIF | 60.17 ± 2.04% | 0.003 | 60 | 0.05 | 0.02 | [Selection](../../experiments/cifar10dvs_model_search_v1/decisions/MT_SE_adLIF/SELECTION.json) |
| MT_TC_SE_adLIF | 59.92 ± 0.43% | 0.005 | 60 | 0.05 | 0 | [Selection](../../experiments/cifar10dvs_model_search_v1/decisions/MT_TC_SE_adLIF/SELECTION.json) |
| AMT_SE_adLIF | 60.08 ± 1.22% | 0.003 | 60 | 0.1 | 0 | [Selection](../../experiments/cifar10dvs_model_search_v1/decisions/AMT_SE_adLIF/SELECTION.json) |
| SA_MT_SE_adLIF | 60.81 ± 1.14% | 0.005 | 60 | 0.05 | 0 | [Selection](../../experiments/cifar10dvs_model_search_v1/decisions/SA_MT_SE_adLIF/SELECTION.json) |
| LT_DTH_SE_adLIF | 60.67 ± 0.47% | 0.003 | 60 | 0.2 | 0 | [Selection](../../experiments/cifar10dvs_model_search_v1/decisions/LT_DTH_SE_adLIF/SELECTION.json) |

All recipes use batch 128, binary 32x32 two-polarity inputs over 48 frames, original pooled stem, training-only two-pixel shift, dropout 0.15, channel dropout 0.1, and mean membrane logits. The positive stem-decay option uses AdamW with decay only on the two convolution kernels. MT-TC retains its configured training-only JS term.

The six two-seed means and sample SDs use seeds 3037 and 4049. DTH has a single seed-123 result and its raw history and checkpoints are still absent. The six selected model recipes all have 60 epochs; DTH has 40. These are selection results. Fresh multi-seed final evaluation is pending.

[Machine-readable configuration index](SELECTED_CONFIGS.json) · [Verified transfer manifest](../../provenance/cifar10dvs-model-search-v1-consolidated-20261220T033631Z.json)
