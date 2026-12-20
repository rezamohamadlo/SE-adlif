# CIFAR10-DVS validation search for seven models

This study applies the [DTH search space](../../config/studies/cifar10dvs_dth_search_v1.yaml) to all seven models. The [registration](../../config/studies/cifar10dvs_seven_search_v1.yaml) defines new seeds and a balanced schedule. The [launcher](../../scripts/run_cifar10dvs_seven_search.py) keeps results separate from the [DTH-only study](cifar10dvs-dth-search-v1.md), the [six-model search](cifar10dvs-model-search-v1.md) and the [completed comparison](cifar10dvs-selected-v1.md).

## Start and resume

Pull the same revision of `main` on all three PCs before starting. Use one terminal and one queue per PC. Wait for any other training on that GPU to finish. Run commands from the repository root. Each PC needs its own original cache outside Git.

```text
data/CIFAR10DVS/PILOT_DATA_MANIFEST.json
data/CIFAR10DVS/pilot_frames_packed.npy
```

Append `--check-only` to the matching command to validate the input hashes, CUDA environment, model plans and existing artifacts without starting workers or ranking results. Check that the source hashes agree. The launcher checks all initial settings, representative refinements and repeats, and any frozen choices on resume.

Use only the matching line below for the 567-job study. The current [24-hour search](cifar10dvs-adaptive24-v1.md) uses a separate launcher and fresh seeds. The existing PC2 and PC3 installations use `.ven`. PC1 uses `.venv`.

```powershell
# PC1
.\.venv\Scripts\python.exe -m scripts.run_cifar10dvs_seven_search --pc 1
# PC2
.\.ven\Scripts\python.exe -m scripts.run_cifar10dvs_seven_search --pc 2
# PC3
.\.ven\Scripts\python.exe -m scripts.run_cifar10dvs_seven_search --pc 3
```

| Model | PC1 epochs | PC2 epochs | PC3 epochs |
|---|---:|---:|---:|
| SE-adLIF | 40 | 60 | 80 |
| DTH | 80 | 60 | 40 |
| LT-DTH | 80 | 60 | 40 |
| MT | 40 | 80 | 60 |
| MT-TC | 40 | 80 | 60 |
| AMT | 80 | 40 | 60 |
| SA-MT | 60 | 40 | 80 |

Every cell represents 27 jobs. Each PC runs 189 jobs and 11,340 epochs. The full study contains 567 jobs. The planning estimate at 15–24 seconds per epoch is 47–76 hours per PC plus startup, verification and idle time. Different models and hardware can change the elapsed time. Each schedule runs independently. No queue-wide time limit applies. A single worker attempt has a 24-hour timeout.

## How the search works

The runner builds Hydra plans using the [CIFAR10-DVS comparison](../../config/comparison/CIFAR10DVS.yaml) and [paper baseline](../../config/paper_baseline.yaml). Each new trial starts at epoch zero with fresh weights and optimizer. The validation split uses seed 42 throughout. Batch size 128, hidden dropout 0.15, pooled stem, two-pixel shift, 48 binary frames and mean membrane logits stay fixed. MT-TC retains its training-only five-frame JS penalty with weight 0.1. All models use their registered neurons.

Within every model and budget, the study runs three stages.

1. **Screen 12 settings.** Cross Adam learning rates 0.003, 0.004 and 0.005 with Mixup alpha 0.025, 0.05, 0.10 and 0.20. Use training seed 6043 and channel dropout 0.10.
2. **Refine six settings.** For each of the top two settings, try channel dropout 0.05, channel dropout 0.15 and AdamW with decay 0.02 applied only to the two convolution kernels. Change one factor at a time. If the previous MT control is missing, it occupies the sixth slot in place of the second leader's AdamW variant. All other controls already occur in the initial screen.
3. **Repeat three settings on three new seeds.** Always retain the [previously selected settings for this model](../../config/studies/cifar10dvs_selected_v1.json) with just the epoch budget matched to the current block. Repeat that control and the two strongest other candidates on 7057, 8069 and 9079. No previous weights or scores enter the ranking.

Rank screen and refinement results by best validation accuracy, then lower validation cross-entropy at the chosen epoch, then trial ID. Rank finalists by mean validation accuracy on the three repeats only, then mean validation cross-entropy and trial ID. Each model has nine finalists across the three budgets. The combined report selects one setting per model. The tuning estimates use the same validation split and can reflect hardware differences. No test evaluation, TTA or cost measurement occurs. A subsequent fair comparison would require frozen choices and fresh user-launched jobs through the main runner.

## Progress and integrity

```text
results/experiments/cifar10dvs_seven_search_v1/
  schedules/<schedule-id>/SCHEDULE.json
  schedules/<schedule-id>/PROGRESS.json
  schedules/<schedule-id>/timing/
  queues/<model>/epochs_<budget>/PROGRESS.json
  queues/<model>/epochs_<budget>/timing/
  queues/<model>/epochs_<budget>/REGISTRATION.json
  queues/<model>/epochs_<budget>/REFINEMENT.json
  queues/<model>/epochs_<budget>/FINALISTS.json
  queues/<model>/epochs_<budget>/SELECTION.json
  <trial-id>/<model>/CIFAR10DVS/seed_<seed>/
```

Check the schedule progress file for the active model and budget, then its queue progress file for the current seed and completed runs. The terminal shows worker progress. Timing records distinguish schedule, queue and worker attempts. These overlap. Sum attempts at one level and exclude idle gaps. PC numbers are scheduling and timing metadata. Trial identity follows the recipe, model and seed.

Repeat the same command after interruption. The launcher verifies completed jobs and uses only that run's `last.ckpt` for full resume. Preserve any failed startup without a checkpoint separately before restarting fresh. Investigate damaged histories or changed settings before continuing. Training accuracy is Mixup-weighted and read from the exact selected epoch in `metrics.csv`. Each verified run retains `RESULT.json`, resolved settings, environment, training summary, metrics and both checkpoints.

## Combined report

After all schedules finish, consolidate the study root on one PC, keeping the relative layout. Use Git for compact records. Transfer ignored checkpoints, raw logs and other required artifacts separately. Merge shared trial directories by retaining the distinct model and seed folders. Keep all queue decisions and timing records. Never replace a different run. The report verifies all 567 jobs and replays the original decisions without launching training. It writes `SELECTION.json` and `SUMMARY.md` under the study root.

```powershell
.\.venv\Scripts\python.exe -m scripts.run_cifar10dvs_seven_search --report --check-only
.\.venv\Scripts\python.exe -m scripts.run_cifar10dvs_seven_search --report
```

Optional user-run contract tests cover scheduling, model settings, selection, report integrity and shared worker behavior.

```powershell
.\.venv\Scripts\python.exe -m unittest tests.test_cifar10dvs_seven_search tests.test_cifar10dvs_model_search
```
