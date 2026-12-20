# CIFAR10-DVS DTH validation search

The [initial DTH result](../../results/experiments/cifar10dvs_search_input_v1/mixup005/DTH_SE_adLIF/CIFAR10DVS/seed_123/SPATIAL_SHIFT_RESULT.json) reached 61.28% validation accuracy on one seed. The [fresh run on that seed](../../results/experiments/cifar10dvs_selected_v1/DTH_SE_adLIF/CIFAR10DVS/seed_123/TEST_RESULTS.json) reached 59.72% validation accuracy. Both selected epoch 40. The [completed comparison](cifar10dvs-selected-v1.md) used 40 epochs for DTH and 60 for the other six models. This separate study asks whether a longer budget or different settings improve validation accuracy across fresh seeds.

## Start or resume

Use the DTH-only commands below to start or resume this study. The current [seven-model search](cifar10dvs-seven-search-v1.md) uses different seeds and directories. Keep one queue active per GPU.

Pull the same revision on all three PCs before starting. Run only the matching line below from the repository root. PC1 uses `.venv`. The two existing Windows installations on PC2 and PC3 use `.ven`. Append `--check-only` to validate the local CUDA environment, data, registration and plans without creating runs, training, inference, ranking or tests. Check that the printed source hash matches across PCs.

Each checkout needs the original ignored cache. The launcher checks both files against the frozen manifest.

```text
data/CIFAR10DVS/PILOT_DATA_MANIFEST.json
data/CIFAR10DVS/pilot_frames_packed.npy
```

| PC | Epochs per job | Jobs | Estimated active time |
|---|---:|---:|---:|
| 1 | 80 | 27 | 9–14 hours |
| 2 | 60 | 27 | 7–11 hours |
| 3 | 40 | 27 | 5–7 hours |

These are planning estimates at 15–24 seconds per epoch, excluding startup, verification and idle time. The longest queue goes to the fastest previous session. Each budget runs on a different PC, which can affect reproducibility. No schedule depends on the scores of another PC.

```powershell
# PC1
.\.venv\Scripts\python.exe -m scripts.run_cifar10dvs_dth_search --pc 1
# PC2
.\.ven\Scripts\python.exe -m scripts.run_cifar10dvs_dth_search --pc 2
# PC3
.\.ven\Scripts\python.exe -m scripts.run_cifar10dvs_dth_search --pc 3
```

The [launcher](../../scripts/run_cifar10dvs_dth_search.py) scopes the existing validation worker to the [new study](../../config/studies/cifar10dvs_dth_search_v1.yaml). It uses the runner's [CIFAR10-DVS comparison](../../config/comparison/CIFAR10DVS.yaml) and [paper baseline](../../config/paper_baseline.yaml) plus the authenticated DTH overrides. The split seed stays 42. Each fresh run starts at epoch zero with random weights and a new optimizer. Batch size 128, hidden dropout 0.15, pooled stem, two-pixel shifts, 48 binary frames and mean membrane logits stay fixed. No official test evaluation, TTA or cost measurement occurs.

## Selection

1. Screen 12 Adam settings on seed 2027 at each budget. Cross learning rates 0.003, 0.004 and 0.005 with Mixup alpha 0.025, 0.05, 0.10 and 0.20. Channel dropout is 0.10.
2. Refine the two highest validation scores. For each, change one setting at a time. Try channel dropout 0.05, channel dropout 0.15 and AdamW with decay 0.02 on the two convolution kernels only. Rank all 18 candidates by best validation accuracy, then lower validation cross-entropy at that epoch, then trial ID.
3. Always repeat the original settings at this budget (Adam, LR 0.003, Mixup 0.05, channel dropout 0.10) and the top two other candidates. Use seeds 3037, 4049 and 5051 for all three. Each queue finishes with nine repeats. Only the three repeat seeds enter the selection mean and sample SD. Break ties by lower mean validation cross-entropy, then trial ID.

Training accuracy uses the Mixup-weighted training row from the exact selected epoch in `metrics.csv`. The launcher verifies complete histories, best and last checkpoint identities and saved configuration before accepting a result. Earlier pilots used the test split. Selection on repeat seeds is tuning evidence. Keep the existing five-seed comparison frozen. Any future test comparison needs a separately registered configuration and fresh user-launched runs through the main runner.

## Progress and evidence

```text
results/experiments/cifar10dvs_dth_search_v1/
  queues/epochs_<budget>/REGISTRATION.json
  queues/epochs_<budget>/PROGRESS.json
  queues/epochs_<budget>/timing/
  queues/epochs_<budget>/REFINEMENT.json
  queues/epochs_<budget>/FINALISTS.json
  queues/epochs_<budget>/SELECTION.json
  <trial-id>/DTH_SE_adLIF/CIFAR10DVS/seed_<seed>/
```

Trial IDs depend on settings, including the budget. The PC number affects scheduling and timing provenance only. Keep the terminal open. Monitor `PROGRESS.json` and the per-job training logs. Queue and worker attempts record actual time separately. Exclude idle gaps on resume and avoid counting overlapping queue and worker time twice.

Repeat the same command after interruption. It rechecks completed jobs, resumes consistent histories from their own `last.ckpt` and publishes finished runs missing a receipt. Preserve failed startups with no checkpoint separately before restarting fresh. Investigate incompatible histories or source changes. The worker has a 24-hour timeout per attempt. There is no queue-wide cutoff.

## Combined report

After all queues finish, consolidate all three under the same relative root. Transfer compact evidence through Git and copy the matching ignored raw logs, checkpoints and other run artifacts separately. Retain the queue decisions and timing files. On the machine holding all 81 runs, use the commands below. The first checks the plans and registered artifact hashes. The second revalidates the histories, checkpoints and frozen decisions before writing `SELECTION.json` and `SUMMARY.md` in the study root. Neither command starts a training worker.

```powershell
.\.venv\Scripts\python.exe -m scripts.run_cifar10dvs_dth_search --report --check-only
.\.venv\Scripts\python.exe -m scripts.run_cifar10dvs_dth_search --report
```

Optional user-run contract tests cover planning, selection, report replay and the shared worker.

```powershell
.\.venv\Scripts\python.exe -m unittest tests.test_cifar10dvs_dth_search tests.test_cifar10dvs_model_search
```
