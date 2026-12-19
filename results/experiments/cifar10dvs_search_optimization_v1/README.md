# PC2 CIFAR10-DVS optimization search

The PC2 track uses the pooled DTH-SE-adLIF architecture, split seed 42, and training seed 123. Input encoding, the two-pixel shift, recording-wise channel dropout, and validation selection follow the matched 40-epoch run. Every candidate starts with fresh weights and optimizer state. The official test remains reserved for frozen evaluation.

The [matched 40-epoch receipt](../cifar10dvs_dth_channel_dropout_v1/DTH_SE_adLIF/CIFAR10DVS/seed_123/SPATIAL_SHIFT_RESULT.json) reports 58.78%. The [best prior exploratory receipt](../cifar10dvs_dth_pooled_refinement_v1/late_lr_drop_60/DTH_SE_adLIF/CIFAR10DVS/seed_123/SPATIAL_SHIFT_RESULT.json) reports 58.89% at epoch 55 of 60. Improvements must be interpreted at the matching budget and this single seed. The track goal is validation accuracy above 60%, followed by further search.

## Status

| Candidate | State | Settings and rationale | Result |
|---|---|---|---|
| `adam_lr_002` | Completed and locally verified | [Adam LR 0.002, 40 epochs](REGISTERED_PLANS/adam_lr_002.json) | [56.28%, −2.50 pp, CE 1.3343](adam_lr_002/DTH_SE_adLIF/CIFAR10DVS/seed_123/OPTIMIZATION_RESULT.json) |
| `adamw_stem_002` | Completed and locally verified | [AdamW with 0.02 decay on the two stem kernels](REGISTERED_PLANS/adamw_stem_002.json) | [59.72%, +0.94 pp, CE 1.2675](adamw_stem_002/DTH_SE_adLIF/CIFAR10DVS/seed_123/OPTIMIZATION_RESULT.json) |
| `adamw_stem_004` | Registered for the next run | [AdamW with 0.04 decay on the same kernels](REGISTERED_PLANS/adamw_stem_004.json) | Pending |

At epoch 40 (zero-based index 39), the lower-LR trial recorded 71.96% training accuracy and training CE 0.7642 in the corresponding CSV row, with 1,139,640 parameters and 723.642 seconds of training-worker elapsed time. The automatically generated Markdown summary shows the preceding training epoch's metrics alongside the selected validation epoch. Its parameter count is retained, and the result receipt uses the epoch-matched CSV metrics.

The best verified PC2 configuration is AdamW at LR 0.003 with decay 0.02 on the two stem kernels and zero decay elsewhere. At epoch 37 (index 36), online training accuracy was 75.54% and training CE was 0.6844. Validation accuracy was 59.72% with CE 1.2675, compared with 58.78% and CE 1.3276 for the 40-epoch control. The difference from the 60-epoch reference is +0.83 pp. The 40-epoch run took 714.860 seconds. A dose of 0.04 at otherwise identical settings probes whether this single-seed gain persists at a stronger penalty.

Earlier coupled Adam decay targeted hidden weights of spatial-shift SE-adLIF and stayed at chance accuracy. The available PC3 branch's ±10° rotation uses the matched optimizer; it is a distinct input transform. No PC1 branch was visible when the third candidate was registered.

The [PC2 authorization](../../../docs/experiments/cifar10dvs-autonomous-search/pc2-optimization.md) applies to this search. Each attempt records its local wall timestamps, elapsed seconds, execution mode, and hardware in `ATTEMPTS.json` beside its seed results. Its raw log is under `attempt_logs/` in the same seed directory. Completed candidates retain saved configuration, environment, checkpoint hashes, and selected-epoch metrics.

```powershell
.\.ven\Scripts\python.exe -m scripts.run_cifar10dvs_optimization_search --trial adam_lr_002 --check-only
.\.ven\Scripts\python.exe -m scripts.run_cifar10dvs_optimization_search --trial adam_lr_002
.\.ven\Scripts\python.exe -m scripts.run_cifar10dvs_optimization_search --trial adamw_stem_002 --check-only
.\.ven\Scripts\python.exe -m scripts.run_cifar10dvs_optimization_search --trial adamw_stem_002
.\.ven\Scripts\python.exe -m scripts.run_cifar10dvs_optimization_search --trial adamw_stem_004 --check-only
.\.ven\Scripts\python.exe -m scripts.run_cifar10dvs_optimization_search --trial adamw_stem_004
```
