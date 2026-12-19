# PC2 CIFAR10-DVS optimization search

The PC2 track uses the pooled DTH-SE-adLIF architecture, split seed 42, and training seed 123. Input encoding, the two-pixel shift, recording-wise channel dropout, and validation selection follow the matched 40-epoch run. Every candidate starts with fresh weights and optimizer state. The official test remains reserved for frozen evaluation.

The [matched 40-epoch receipt](../cifar10dvs_dth_channel_dropout_v1/DTH_SE_adLIF/CIFAR10DVS/seed_123/SPATIAL_SHIFT_RESULT.json) reports 58.78%. The [best prior exploratory receipt](../cifar10dvs_dth_pooled_refinement_v1/late_lr_drop_60/DTH_SE_adLIF/CIFAR10DVS/seed_123/SPATIAL_SHIFT_RESULT.json) reports 58.89% at epoch 55 of 60. Improvements must be interpreted at the matching budget and this single seed. The track goal is validation accuracy above 60%, followed by further search.

## Status

| Candidate | State | Settings and rationale | Result |
|---|---|---|---|
| `adam_lr_002` | Pending preflight and launch | [Registered 40-epoch configuration](REGISTERED_PLANS/adam_lr_002.json) | Pending |

The first trial estimates 15 minutes on the local RTX 4090, based on the approximately 12.5-minute completed architecture-screen run. Earlier studies tested coupled Adam weight decay, lower width, label smoothing, cosine scheduling, and late learning-rate reductions. Those configurations were reviewed before selecting a learning-rate-only trial on the matched pooled model. Other previously explored changes to inputs or architecture remain with PC1 and PC3. The next optimization choice will use the actual validation and training curves. Early linear warmup and kernel-only decoupled weight decay are available as distinct follow-up hypotheses.

The [PC2 authorization](../../../docs/experiments/cifar10dvs-autonomous-search/pc2-optimization.md) applies to this search. Each attempt records its local wall timestamps, elapsed seconds, execution mode, and hardware in `ATTEMPTS.json` beside its seed results. Its raw log is under `attempt_logs/` in the same seed directory. Completed candidates retain saved configuration, environment, checkpoint hashes, and selected-epoch metrics.

```powershell
.\.ven\Scripts\python.exe -m scripts.run_cifar10dvs_optimization_search --trial adam_lr_002 --check-only
.\.ven\Scripts\python.exe -m scripts.run_cifar10dvs_optimization_search --trial adam_lr_002
```
