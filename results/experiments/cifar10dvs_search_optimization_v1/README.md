# PC2 CIFAR10-DVS optimization search

The PC2 track uses the pooled DTH-SE-adLIF architecture, split seed 42, and training seed 123. Input encoding, the two-pixel shift, recording-wise channel dropout, and validation selection follow the matched 40-epoch run. Every candidate starts with fresh weights and optimizer state. The official test remains reserved for frozen evaluation.

The [matched 40-epoch receipt](../cifar10dvs_dth_channel_dropout_v1/DTH_SE_adLIF/CIFAR10DVS/seed_123/SPATIAL_SHIFT_RESULT.json) reports 58.78%. The [best prior exploratory receipt](../cifar10dvs_dth_pooled_refinement_v1/late_lr_drop_60/DTH_SE_adLIF/CIFAR10DVS/seed_123/SPATIAL_SHIFT_RESULT.json) reports 58.89% at epoch 55 of 60. Improvements must be interpreted at the matching budget and this single seed. The track goal is validation accuracy above 60%, followed by further search.

## Status

| Candidate | State | Settings and rationale | Result |
|---|---|---|---|
| `adam_lr_002` | Completed and locally verified | [Adam LR 0.002, 40 epochs](REGISTERED_PLANS/adam_lr_002.json) | [56.28%, −2.50 pp, CE 1.3343](adam_lr_002/DTH_SE_adLIF/CIFAR10DVS/seed_123/OPTIMIZATION_RESULT.json) |
| `adamw_stem_002` | Completed and locally verified | [AdamW with 0.02 decay on the two stem kernels](REGISTERED_PLANS/adamw_stem_002.json) | [59.72%, +0.94 pp, CE 1.2675](adamw_stem_002/DTH_SE_adLIF/CIFAR10DVS/seed_123/OPTIMIZATION_RESULT.json) |
| `adamw_stem_004` | Completed and locally verified | [AdamW with 0.04 decay on the same kernels](REGISTERED_PLANS/adamw_stem_004.json) | [58.11%, −0.67 pp, CE 1.3409](adamw_stem_004/DTH_SE_adLIF/CIFAR10DVS/seed_123/OPTIMIZATION_RESULT.json) |
| `adamw_stem_002_late_decay` | Completed and locally verified | [0.02 kernel decay and LR 0.0018 in epochs 32–40](REGISTERED_PLANS/adamw_stem_002_late_decay.json) | [59.50%, +0.72 pp, CE 1.3013](adamw_stem_002_late_decay/DTH_SE_adLIF/CIFAR10DVS/seed_123/OPTIMIZATION_RESULT.json) |
| `adamw_stem_001` | Completed and locally verified | [AdamW with 0.01 decay on the same kernels](REGISTERED_PLANS/adamw_stem_001.json) | [58.72%, −0.06 pp, CE 1.3522](adamw_stem_001/DTH_SE_adLIF/CIFAR10DVS/seed_123/OPTIMIZATION_RESULT.json) |
| `adamw_stem_002_ls005` | Completed and locally verified | [Train-only smoothing 0.05 on constant-LR AdamW](REGISTERED_PLANS/adamw_stem_002_ls005.json) | [59.78%, +1.00 pp, CE 1.2252](adamw_stem_002_ls005/DTH_SE_adLIF/CIFAR10DVS/seed_123/OPTIMIZATION_RESULT.json) |
| `adamw_stem_002_ls0075` | Completed and locally verified | [Train-only smoothing 0.075 on the same recipe](REGISTERED_PLANS/adamw_stem_002_ls0075.json) | [57.61%, −1.17 pp, CE 1.2563](adamw_stem_002_ls0075/DTH_SE_adLIF/CIFAR10DVS/seed_123/OPTIMIZATION_RESULT.json) |
| `adamw_stem_002_ls005_warmup_lr0036` | Completed and locally verified | [Linear warmup over four epochs to LR 0.0036 with smoothing 0.05](REGISTERED_PLANS/adamw_stem_002_ls005_warmup_lr0036.json) | [58.61%, −0.17 pp, CE 1.2349](adamw_stem_002_ls005_warmup_lr0036/DTH_SE_adLIF/CIFAR10DVS/seed_123/OPTIMIZATION_RESULT.json) |
| `adamw_stem_002_ls005_60` | Completed and locally verified, distinct budget | [Fresh 60-epoch run of the 40-epoch leader](REGISTERED_PLANS/adamw_stem_002_ls005_60.json) | [59.56%, +0.67 pp vs prior 60 epochs, CE 1.2987](adamw_stem_002_ls005_60/DTH_SE_adLIF/CIFAR10DVS/seed_123/OPTIMIZATION_RESULT.json) |
| `adamw_stem_002_ls0025` | Completed and locally verified | [Intermediate smoothing 0.025 at the matched budget](REGISTERED_PLANS/adamw_stem_002_ls0025.json) | [59.00%, +0.22 pp, CE 1.2816](adamw_stem_002_ls0025/DTH_SE_adLIF/CIFAR10DVS/seed_123/OPTIMIZATION_RESULT.json) |

At epoch 40 (zero-based index 39), the lower-LR trial recorded 71.96% training accuracy and training CE 0.7642 in the corresponding CSV row, with 1,139,640 parameters and 723.642 seconds of training-worker elapsed time. The automatically generated Markdown summary shows the preceding training epoch's metrics alongside the selected validation epoch. Its parameter count is retained, and the result receipt uses the epoch-matched CSV metrics.

The best verified PC2 configuration uses AdamW at LR 0.003, decay 0.02 on the two stem kernels, zero decay elsewhere, and train-only label smoothing 0.05. Its selected epoch 40 (index 39) reached 59.78% validation accuracy and CE 1.2252. Online training accuracy was 79.53%, smoothed training CE 0.8118, and hard-label training CE 0.6124. The gain is +1.00 pp over the matched 40-epoch control and +0.89 pp over the prior 60-epoch best. Its accuracy exceeds the unsmoothed recipe by one validation recording. Smoothing 0.075 reached 57.61% at epoch 35 with validation CE 1.2563, training accuracy 74.68%, and training hard-label CE 0.7534.

The four-epoch warmup from 0.0009 to 0.0036 followed by constant LR 0.0036 reached 58.61% at epoch 40, with validation CE 1.2349 and training accuracy 77.56%. The joint schedule change fell below the fixed-LR leader. The 60-epoch run at the leader's settings reached 59.56% at epoch 56, validation CE 1.2987, online training accuracy 86.86%, and hard-label CE 0.3975. Its gain versus the prior 60-epoch reference is +0.67 pp. The 40-epoch prefix of this fresh run reached 58.28%, differing from the separate 40-epoch leader despite matching preparation and effective optimization settings during that prefix. The intermediate smoothing dose of 0.025 reached 59.00% at epoch 40, with training accuracy 79.14% and hard-label training CE 0.6022.

## Closeout

Ten fresh seed-123 candidates completed and were verified, including nine at 40 epochs and one at 60. The best prediction count was 1,076 of 1,800 validation records, five correct classifications short of strictly above 60%. The top two candidates differ by one recording. The same recipe's 40-epoch prefixes differed by 1.50 pp across fresh runs, making additional fine single-seed tuning difficult to interpret. Both neighboring nonzero stem-decay doses, both additional smoothing doses, the alternate LR regimens, and the longer budget fell below the 40-epoch leader. The PC2 search is closed for this evidence round. The standalone 0.05 smoothing recipe is the PC2 handoff to PC1 for independent confirmation. The first cross-track combination already fell below both contributors, so its result does not motivate repeating that combination with only a small adjustment.

The [winning configuration](REGISTERED_PLANS/adamw_stem_002_ls005.json) and [verified receipt](adamw_stem_002_ls005/DTH_SE_adLIF/CIFAR10DVS/seed_123/OPTIMIZATION_RESULT.json) identify the validation-selected epoch-40 checkpoint, its SHA-256, and the exact seed, training settings and data manifest. The compact records are published on `explore/cifar10dvs-optimization`. The checkpoint and raw training history remain beside the run on PC2. Confirmation belongs to PC1, with the official test held for frozen selection.

The branch merge preview identified an add/add conflict at `scripts/run_cifar10dvs_optimization_search.py`. PC1's verified historical combination pins the pre-smoothing launcher from PC2 commit `e1124861`, which is present in PC1 commit `21a0ba1f`. Historical verification can use that frozen PC1 checkout. A new combination with the winning label-smoothed recipe needs its own registration and source identity.

The best unsmoothed configuration uses the same optimizer. At epoch 37 (index 36), online training accuracy was 75.54% and training CE was 0.6844. Validation accuracy was 59.72% with CE 1.2675, compared with 58.78% and CE 1.3276 for the 40-epoch control. The difference from the 60-epoch reference is +0.83 pp. The run took 714.860 seconds. The 0.04 decay dose reached 58.11% at epoch 40, with training accuracy 79.11% and training CE 0.5853. Doubling decay reduced validation accuracy by 1.61 pp relative to 0.02 at this seed and budget.

The 0.02 constant-LR run reached its minimum validation CE of 1.2376 at epoch 28. Accuracy ranged from 56.39% to 59.72% over the last five epochs, motivating a smaller step size late in training. The late reduction correctly changed both AdamW parameter groups to LR 0.0018 after epoch 31 and reached 59.50% at epoch 40, with training accuracy 78.32% and training CE 0.6032. The two fresh runs already differed in accuracy and CE before their effective LRs diverged. At the reference LR, decay 0.01 peaked at 58.72% in epoch 40 with training accuracy 78.89% and CE 0.5861.

Earlier coupled Adam decay targeted hidden weights of spatial-shift SE-adLIF and stayed at chance accuracy. Earlier smoothing at epsilon 0.1 was applied to the stem-free DTH model. PC1 verified the combination of the 0.02 optimizer and PC3's scale 0.9 to 1.1 recipe at 58.28%. It fell below both contributors, so the existing evidence favors assessing the strongest stand-alone configuration on the second seed before revisiting scaling. PC3's new causal-occupancy trial and PC1's pixel-unshuffle trial remain distinct from the PC2 optimizer and objective trials.

The [PC2 authorization](../../../docs/experiments/cifar10dvs-autonomous-search/pc2-optimization.md) applies to this search. Each attempt records its local wall timestamps, elapsed seconds, execution mode, and hardware in `ATTEMPTS.json` beside its seed results. Its raw log is under `attempt_logs/` in the same seed directory. Completed candidates retain saved configuration, environment, checkpoint hashes, and selected-epoch metrics.

```powershell
.\.ven\Scripts\python.exe -m scripts.run_cifar10dvs_optimization_search --trial adam_lr_002 --check-only
.\.ven\Scripts\python.exe -m scripts.run_cifar10dvs_optimization_search --trial adam_lr_002
.\.ven\Scripts\python.exe -m scripts.run_cifar10dvs_optimization_search --trial adamw_stem_002 --check-only
.\.ven\Scripts\python.exe -m scripts.run_cifar10dvs_optimization_search --trial adamw_stem_002
.\.ven\Scripts\python.exe -m scripts.run_cifar10dvs_optimization_search --trial adamw_stem_004 --check-only
.\.ven\Scripts\python.exe -m scripts.run_cifar10dvs_optimization_search --trial adamw_stem_004
.\.ven\Scripts\python.exe -m scripts.run_cifar10dvs_optimization_search --trial adamw_stem_002_late_decay --check-only
.\.ven\Scripts\python.exe -m scripts.run_cifar10dvs_optimization_search --trial adamw_stem_002_late_decay
.\.ven\Scripts\python.exe -m scripts.run_cifar10dvs_optimization_search --trial adamw_stem_001 --check-only
.\.ven\Scripts\python.exe -m scripts.run_cifar10dvs_optimization_search --trial adamw_stem_001
.\.ven\Scripts\python.exe -m scripts.run_cifar10dvs_optimization_search --trial adamw_stem_002_ls005 --check-only
.\.ven\Scripts\python.exe -m scripts.run_cifar10dvs_optimization_search --trial adamw_stem_002_ls005
.\.ven\Scripts\python.exe -m scripts.run_cifar10dvs_optimization_search --trial adamw_stem_002_ls0075 --check-only
.\.ven\Scripts\python.exe -m scripts.run_cifar10dvs_optimization_search --trial adamw_stem_002_ls0075
.\.ven\Scripts\python.exe -m scripts.run_cifar10dvs_optimization_search --trial adamw_stem_002_ls005_warmup_lr0036 --check-only
.\.ven\Scripts\python.exe -m scripts.run_cifar10dvs_optimization_search --trial adamw_stem_002_ls005_warmup_lr0036
.\.ven\Scripts\python.exe -m scripts.run_cifar10dvs_optimization_search --trial adamw_stem_002_ls005_60 --check-only
.\.ven\Scripts\python.exe -m scripts.run_cifar10dvs_optimization_search --trial adamw_stem_002_ls005_60
.\.ven\Scripts\python.exe -m scripts.run_cifar10dvs_optimization_search --trial adamw_stem_002_ls0025 --check-only
.\.ven\Scripts\python.exe -m scripts.run_cifar10dvs_optimization_search --trial adamw_stem_002_ls0025
```
