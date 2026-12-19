# CIFAR10-DVS as the fourth classification dataset

**Discontinued on 19 December 2026.** Preserve existing evidence and leave these queues stopped. Use the [new six-model validation search](cifar10dvs-model-search-v1.md) for the next experiment. The instructions below document the original comparison.

This opt-in [runner mode](../../cifar10dvs_comparison.py) extends the [seven-model study](../../manuscript/drafts/v03/five-seed-results.md) with 35 fresh trainings. The three existing dataset defaults and historical results remain separate. The [PC3 selection record](../../results/experiments/cifar10dvs_search_input_v1/mixup005/DTH_SE_adLIF/CIFAR10DVS/seed_123/SPATIAL_SHIFT_RESULT.json) reports 61.28% validation accuracy for DTH on seed 123. This is a screening result. It supplies no trained weights or test score to the grid.

## What the comparison can establish

The primary comparison is ordinary test accuracy for each model against its direct parent on the same five training seeds. Compare MT and DTH with SE-adLIF, AMT, MT-TC and SA-MT with MT, and LT-DTH with DTH. Report all results, including unsuccessful runs and small differences. Use the paired differences and sample SD to describe training-seed variation. Record validation accuracy and CE at the same selected epoch. Keep the four seeds other than 123 visible when discussing generalization beyond the screening seed.

The configuration was tuned on DTH, which may favor DTH. Earlier [pilots](../../results/experiments/cifar10dvs_full_v1/SUMMARY.md) used the same test split. Treat this as a fixed benchmark comparison. A causal estimate of the Mixup gain would also require matched runs without Mixup. No such additional runs are scheduled. Avoid changing the recipe or choosing which models to report after viewing test scores.

## Frozen protocol

- The [shared comparison](../../config/comparison/CIFAR10DVS.yaml) inherits [common settings](../../config/comparison/common.yaml) and [paper baseline](../../config/paper_baseline.yaml). CIFAR10-DVS parameters are local choices. They are checked against the [saved PC3 config](../../results/experiments/cifar10dvs_search_input_v1/mixup005/DTH_SE_adLIF/CIFAR10DVS/seed_123/FULL_RUN_CONFIG.json) before launch.
- Use the existing stratified split with seed 42, 7,200 training, 1,800 validation and 1,000 test recordings. Use 48 binary frames over 1.3 seconds, two polarities, 32 × 32 pixels. The common framewise stem uses two convolutions, ReLU and max pooling, followed by two hidden layers of 360 neurons.
- During training, use zero-filled spatial shifts up to two pixels, recording-wise channel dropout 0.1, hidden dropout 0.15 and full-record Mixup with alpha 0.05. Adam starts at 0.003 with batch size 128 for 40 epochs, no early stopping. Use weighted paired CE over mean membrane logits. MT-TC also uses its five-frame temporal JS penalty with weight 0.1 on the same mixed forward.
- Select the best ordinary validation accuracy per seed. Evaluate that checkpoint on the fixed test set with hard labels and no TTA. Cost measurement rechecks its accuracy, reports hidden spikes, parameters and synchronized forward timing, and counts convolution MACs and the analog first projection separately from hidden-driven SynOps. Compare timings descriptively across machines.

## Three-PC execution

Use the same source revision, project environment and [verified data files](../../results/provenance/cifar10dvs-full-v1-data.json) on each PC. Git does not supply the two cache files. Preserve their exact paths.

```text
data/CIFAR10DVS/PILOT_DATA_MANIFEST.json
data/CIFAR10DVS/pilot_frames_packed.npy
```

The original commands below ran sequential queues from each checkout root. Their `--dry-run` mode checked plans and cache hashes without creating results. The prior DTH search took about 15.5 minutes for one training on PC3, before the new test and cost work. Model and hardware differences affect this estimate.

| PC | SE-adLIF, MT, AMT, MT-TC, SA-MT seeds | DTH and LT-DTH seeds | Jobs |
|---|---|---|---:|
| 1 | 42, 789 | 789 | 12 |
| 2 | 123, 1011 | 1011 | 12 |
| 3 | 456 | 42, 123, 456 | 11 |

```powershell
.\.venv\Scripts\python.exe runner.py --cifar10dvs-pc 1
.\.ven\Scripts\python.exe runner.py --cifar10dvs-pc 2
.\.ven\Scripts\python.exe runner.py --cifar10dvs-pc 3
```

Rerun the same line after interruption with the same code and data. A compatible last checkpoint restores the job's own optimizer and epoch state. An interrupted startup without a checkpoint requires preserving the failed directory separately and starting fresh. A failed cost process leaves completed training intact. Later jobs continue, and rerunning the queue retries missing costs. Never use a search checkpoint to fill a missing result.

## Consolidation after all three queues

The report and optional test commands below use PC1's `.venv`. On PC2 and PC3 use `.ven` instead.

The output root is independent of PC. Per-attempt timing files retain UTC timestamps, elapsed seconds, hardware and status. Queue and worker elapsed times include nested phases, so do not sum overlapping intervals. Queue summaries are partial. Keep all logs, both checkpoints, environment records and completion flags.

```text
results/experiments/cifar10dvs_mixup_v1/<model>/CIFAR10DVS/seed_<seed>/
results/experiments/cifar10dvs_mixup_v1/queues/<attempt>/
```

Consolidate the disjoint directories on one PC with identical code. Use Git for the small records and separately transfer ignored files including `completed.txt`, `logs/` and `ckpt/` at the same relative paths. Keep transfer manifests in `results/provenance/`. The user-run report command checks all 35 raw histories, configurations, checkpoint selections, hashes and cost identities before writing the combined `SUMMARY.md` and `SUMMARY.json`. It performs no training or inference.

```powershell
.\.venv\Scripts\python.exe runner.py --cifar10dvs-report
```

The following optional user-run checks include synthetic forward and backward passes. They require no CIFAR10-DVS recordings.

```powershell
.\.venv\Scripts\python.exe -m unittest tests.test_cifar10dvs_comparison tests.test_runner_costs tests.test_mt_consistency_runner
```
