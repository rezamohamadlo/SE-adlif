# PC2 CIFAR10-DVS optimization search

The PC2 track uses the pooled DTH-SE-adLIF architecture, split seed 42, and training seed 123. Input encoding, the two-pixel shift, recording-wise channel dropout, and validation selection follow the matched 40-epoch run. Every candidate starts with fresh weights and optimizer state. The official test remains reserved for frozen evaluation.

The [matched 40-epoch receipt](../cifar10dvs_dth_channel_dropout_v1/DTH_SE_adLIF/CIFAR10DVS/seed_123/SPATIAL_SHIFT_RESULT.json) reports 58.78%. The [best prior exploratory receipt](../cifar10dvs_dth_pooled_refinement_v1/late_lr_drop_60/DTH_SE_adLIF/CIFAR10DVS/seed_123/SPATIAL_SHIFT_RESULT.json) reports 58.89% at epoch 55 of 60. Improvements must be interpreted at the matching budget and this single seed. The track goal is validation accuracy above 60%, followed by further search.

## Status

| Candidate | State | Settings and rationale | Result |
|---|---|---|---|
| `adam_lr_002` | Completed and locally verified | [Adam LR 0.002, 40 epochs](REGISTERED_PLANS/adam_lr_002.json) | [56.28%, −2.50 pp, CE 1.3343](adam_lr_002/DTH_SE_adLIF/CIFAR10DVS/seed_123/OPTIMIZATION_RESULT.json) |
| `adamw_stem_002` | Registered for the next run | [AdamW with 0.02 decay on the two stem kernels](REGISTERED_PLANS/adamw_stem_002.json) | Pending |

At epoch 40 (zero-based index 39), the lower-LR trial recorded 71.96% training accuracy and training CE 0.7642 in the corresponding CSV row, with 1,139,640 parameters and 723.642 seconds of training-worker elapsed time. The automatically generated Markdown summary shows the preceding training epoch's metrics alongside the selected validation epoch. Its parameter count is retained, and the result receipt uses the epoch-matched CSV metrics.

The lower-LR trial peaked at the end of the matched budget and lost 2.50 pp with nearly unchanged validation CE. Restore the reference LR and examine decoupled decay on only the two convolution kernels. Earlier coupled Adam decay was applied to hidden weights of spatial-shift SE-adLIF and stayed at chance accuracy. The PC3 branch's published ±10° rotation uses the matched optimizer; its input transform is outside PC2's scope. No PC1 branch was visible when this second candidate was registered.

The [PC2 authorization](../../../docs/experiments/cifar10dvs-autonomous-search/pc2-optimization.md) applies to this search. Each attempt records its local wall timestamps, elapsed seconds, execution mode, and hardware in `ATTEMPTS.json` beside its seed results. Its raw log is under `attempt_logs/` in the same seed directory. Completed candidates retain saved configuration, environment, checkpoint hashes, and selected-epoch metrics.

```powershell
.\.ven\Scripts\python.exe -m scripts.run_cifar10dvs_optimization_search --trial adam_lr_002 --check-only
.\.ven\Scripts\python.exe -m scripts.run_cifar10dvs_optimization_search --trial adam_lr_002
.\.ven\Scripts\python.exe -m scripts.run_cifar10dvs_optimization_search --trial adamw_stem_002 --check-only
.\.ven\Scripts\python.exe -m scripts.run_cifar10dvs_optimization_search --trial adamw_stem_002
```
