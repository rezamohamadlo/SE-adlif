# CIFAR10-DVS five-seed comparison with model-specific settings

All 35 jobs were [verified on 20 December 2026](../../results/provenance/cifar10dvs-selected-v1-pc2-pc3-transfer.json). Each queue trained from random weights, selected the best ordinary validation checkpoint, ran the fixed test set without TTA and measured activity and inference cost. The [new DTH search](cifar10dvs-dth-search-v1.md), [discontinued comparison](cifar10dvs-mixup-v1.md) and [six-model search](cifar10dvs-model-search-v1.md) have separate outputs.

## Frozen settings

The [study file](../../config/studies/cifar10dvs_selected_v1.json) records each selection and its source checksum. Six choices came from validation ranking on seeds 3037 and 4049 after screening on 2027. DTH uses the [earlier seed 123 configuration](../../results/experiments/cifar10dvs_search_input_v1/mixup005/DTH_SE_adLIF/CIFAR10DVS/seed_123/FULL_RUN_CONFIG.json). Its original checkpoint and raw metrics were unavailable during preparation. No run loads search weights.

| Model | Initial LR | Epochs | Mixup alpha | Optimizer |
|---|---:|---:|---:|---|
| SE-adLIF | 0.005 | 60 | 0.05 | Adam |
| DTH | 0.003 | 40 | 0.05 | Adam |
| MT | 0.003 | 60 | 0.05 | AdamW with decay 0.02 on the two convolution kernels only |
| MT-TC | 0.005 | 60 | 0.05 | Adam |
| AMT | 0.003 | 60 | 0.10 | Adam |
| SA-MT | 0.005 | 60 | 0.05 | Adam |
| LT-DTH | 0.003 | 60 | 0.20 | Adam |

The [CIFAR10-DVS comparison](../../config/comparison/CIFAR10DVS.yaml) inherits the [baseline](../../config/paper_baseline.yaml). Each run stores its resolved settings and deviations. All models use batch 128, hidden dropout 0.15, channel dropout 0.1, the pooled stem, two-pixel training shifts, 48 binary frames and mean membrane logits. MT-TC retains its training-only five-frame JS penalty with weight 0.1. Split seed 42 keeps 7,200 training, 1,800 validation and 1,000 test recordings fixed.

Compare the complete model and training choices together. The budgets and optimizers differ. DTH reuses a selection seed in this grid, and earlier experiments used this test split. Report all five seeds and the paired parent differences. Keep timing descriptive across GPUs.

## Run and resume

The original commands are preserved here for reproducibility. The current command file schedules a different study.

```powershell
.\.venv\Scripts\python.exe runner.py --cifar10dvs-pc 1 --study cifar10dvs_selected_v1
.\.ven\Scripts\python.exe runner.py --cifar10dvs-pc 2 --study cifar10dvs_selected_v1
.\.ven\Scripts\python.exe runner.py --cifar10dvs-pc 3 --study cifar10dvs_selected_v1
```

Use the same source revision on each PC. The two ignored data files must already exist under the project root. Append `--dry-run` to the matching command to verify the cache and plans without starting a job. Compare the printed source hash across PCs.

```text
data/CIFAR10DVS/PILOT_DATA_MANIFEST.json
data/CIFAR10DVS/pilot_frames_packed.npy
```

| PC | SE-adLIF, MT, MT-TC, AMT, SA-MT seeds | DTH and LT-DTH seeds | Jobs |
|---|---|---|---:|
| 1 | 42, 789 | 789 | 12 |
| 2 | 123, 1011 | 1011 | 12 |
| 3 | 456 | 42, 123, 456 | 11 |

Run one queue per checkout. Repeat the same command after interruption. Compatible runs resume from their own `last.ckpt`. Preserve a failed startup with no checkpoint separately before restarting it fresh. Rerunning the queue retries missing costs without retraining completed jobs.

## Consolidate after all three queues finish

Copy the disjoint model and seed folders and queue records under the following root. Include logs, both checkpoints, completion markers, timing records and test and cost files. Keep transfer manifests under `results/provenance/`.

```text
results/experiments/cifar10dvs_selected_v1/
```

On the PC with all 35 jobs, run the following command to verify and write the combined summary. PC1 uses `.venv` in place of `.ven`.

```powershell
.\.ven\Scripts\python.exe runner.py --cifar10dvs-report --study cifar10dvs_selected_v1
```

Optional user-run checks include synthetic forward and backward passes.

```powershell
.\.ven\Scripts\python.exe -m unittest tests.test_cifar10dvs_comparison tests.test_runner_costs tests.test_mt_consistency_runner
```
