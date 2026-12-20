# CIFAR10-DVS model-specific validation search

**Completed on 20 December 2026.** All three queues finished 60 jobs each. The 180 run records and 360 checkpoints were verified. The [five-seed comparison](cifar10dvs-selected-v1.md) uses the frozen selections. The instructions below document the search at revision `411d7687`.

The [earlier 35-run comparison](cifar10dvs-mixup-v1.md) was discontinued. Keep its artifacts in place. PC2 completed six jobs and stopped during MT seed 1011. Confirm the old processes have exited on each PC. The new search reads no weights or scores from that comparison.

This six-model study excluded DTH. The [later DTH search](cifar10dvs-dth-search-v1.md) has its own output root. Its [selected configuration](../../results/experiments/cifar10dvs_search_input_v1/mixup005/DTH_SE_adLIF/CIFAR10DVS/seed_123/FULL_RUN_CONFIG.json) reached [61.28% validation accuracy](../../results/experiments/cifar10dvs_search_input_v1/mixup005/DTH_SE_adLIF/CIFAR10DVS/seed_123/SPATIAL_SHIFT_RESULT.json) on one training seed. Keep that score separate from the completed five-seed comparison.

## Launch once per PC

1. If the old comparison is running, press Ctrl+C in its terminal and wait for the worker and queue to exit. Keep all existing files. Use the same revision of `main` on all PCs.
2. Keep the two [verified cache files](../../results/provenance/cifar10dvs-full-v1-data.json) in the repository-relative locations below. They are outside Git. Each launcher checks the split manifest, frame hash, CUDA availability and resolved configurations before training.
3. The original commands for this revision appear below. Run the matching line from the repository root. Append `--check-only` for preflight without training, inference, ranking or result writes. The normal command is user-launched. Keep its terminal open.

```text
data/CIFAR10DVS/PILOT_DATA_MANIFEST.json
data/CIFAR10DVS/pilot_frames_packed.npy
```

| PC | Models | Maximum jobs | Environment |
|---|---|---:|---|
| 1 | AMT and LT-DTH | 60 | `.venv` |
| 2 | MT and MT-TC | 60 | `.ven` |
| 3 | SE-adLIF and SA-MT | 60 | `.ven` |

```powershell
.\.venv\Scripts\python.exe -m scripts.run_cifar10dvs_model_search --pc 1
.\.ven\Scripts\python.exe -m scripts.run_cifar10dvs_model_search --pc 2
.\.ven\Scripts\python.exe -m scripts.run_cifar10dvs_model_search --pc 3
```

Each PC alternates between its two models and runs one worker at a time. The 18-hour wall-clock window begins on the first execution, includes interruptions and never resets on resume. The queue may finish early. It declines a trial when the estimated remaining training time plus an 8% margin and 90 seconds exceeds the time left. Estimates start at 24 seconds per epoch and update from that model's completed fresh attempts. A worker checks the cutoff before each training batch with one minute reserved for shutdown. The parent also limits the worker process time. An incomplete trial cannot enter a ranking. A full schedule is 60 jobs per PC, equivalent to 62–66 runs of 40 epochs, depending on the finalists. At 10–16 minutes per 40 epochs, budget roughly 10–18 hours. These are estimates.

## Selection rules

The [search definition](../../config/studies/cifar10dvs_model_search_v1.yaml) and [launcher](../../scripts/run_cifar10dvs_model_search.py) use the existing runner for Hydra configuration and the training entrypoint in isolated validation-only workers. Shared settings inherit the [CIFAR10-DVS comparison](../../config/comparison/CIFAR10DVS.yaml) and [paper baseline](../../config/paper_baseline.yaml). CIFAR-specific choices are local. The split seed stays 42. Every new job starts with fresh weights, optimizer and epoch zero. Training uses the pooled stem, two-pixel shift, batch size 128 and mean membrane logits. MT-TC keeps its training-only five-frame JS term at weight 0.1. AdamW applies decay only to the two convolution kernels. Alpha zero disables Mixup.

- **Screen** 16 settings per model using seed 2027 for 40 epochs. Include PC3's recipe, a no-Mixup control, learning rate, dropout, channel dropout, Mixup and optimizer variations.
- **Refine** the two highest validation accuracies separately for each model. For each leader, try the nearest untried learning rate, one untried regularization change, and a fresh 60-epoch run. The ordinary validation score at the best epoch ranks each candidate. Break ties by lower validation CE at that epoch, then trial ID.
- **Repeat** the PC3 recipe and the three best alternatives on seeds 3037 and 4049. Rank by mean accuracy on those two seeds only, breaking ties by mean CE then trial ID. Report both scores and sample SD. These are model selection results. They offer no independent five-seed or test confirmation.

No official test evaluation, inference cost measurement, TTA or automatic five-seed follow-up occurs. The two budgets can differ across selected configurations. Report the actual search effort per model and use separate fresh runs for final comparisons. Earlier pilots already accessed the benchmark test split.

## Evidence and recovery

```text
results/experiments/cifar10dvs_model_search_v1/
  queues/<model-pair-id>/BUDGET.json
  queues/<model-pair-id>/PROGRESS.json
  queues/<model-pair-id>/timing/
  <trial-id>/<model>/CIFAR10DVS/seed_<seed>/
  decisions/<model>/REFINEMENT.json
  decisions/<model>/FINALISTS.json
  decisions/<model>/SELECTION.json
  decisions/<model>/SUMMARY.md
```

Each job preserves its resolved config, provenance, attempt times, training log, best and last checkpoints, and verified `RESULT.json`. Read `PROGRESS.json` for the queue state and completed jobs. Queue elapsed time overlaps worker timing. Sum worker attempts separately when excluding idle time. Scheduling and hardware never enter trial IDs.

After an interruption rerun the same line within the original window and keep the source revision unchanged. Complete runs are authenticated and skipped. A consistent history resumes only from its own `last.ckpt`. An interrupted startup without a checkpoint needs a fresh start after preserving its failed directory separately. If a history disagrees with its checkpoint, preserve both and investigate. Keep the original queue budget and lock files in place. Final selections require complete repeat cohorts.

The following optional user-run checks include synthetic forward and backward passes. Use PC1's environment as shown or substitute `.ven` on PC2 and PC3.

```powershell
.\.venv\Scripts\python.exe -m unittest tests.test_cifar10dvs_model_search
```
