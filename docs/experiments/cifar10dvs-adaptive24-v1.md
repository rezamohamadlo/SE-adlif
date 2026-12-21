# CIFAR10-DVS adaptive validation search in 24 hours

This study searches for better generalization across seven models. The [previous comparison](cifar10dvs-selected-v1.md) measured training on mixed labels and some summaries lagged one epoch. The new study evaluates every stage's selected checkpoint on the original training recordings and compares that accuracy with validation at the same epoch. The [567-job schedule](cifar10dvs-seven-search-v1.md) and [DTH-only study](cifar10dvs-dth-search-v1.md) remain separate.

## User launch

Use the same revision of `main` on all three PCs. Keep one queue per GPU. Run from the repository root with the terminal visible. Each checkout needs the original ignored cache. The preflight authenticates its manifest and packed frames.

```text
data/CIFAR10DVS/PILOT_DATA_MANIFEST.json
data/CIFAR10DVS/pilot_frames_packed.npy
```

The current [command.txt](../../command.txt) points to the [EventMix follow-up](cifar10dvs-eventmix-v1.md). For this earlier study, append `--check-only` to the matching line below to check data, CUDA, plans and available evidence without starting the clock, executing tests, training, inference or ranking. Compare the printed source hash across PCs. Start the three tracks close together. Use only one matching line per PC.

```powershell
# PC1
.\.venv\Scripts\python.exe -m scripts.cifar10dvs_adaptive.run --pc 1
# PC2
.\.ven\Scripts\python.exe -m scripts.cifar10dvs_adaptive.run --pc 2
# PC3
.\.ven\Scripts\python.exe -m scripts.cifar10dvs_adaptive.run --pc 3
```

The [registration](../../config/studies/cifar10dvs_adaptive24_v1.yaml) defines six candidates per track and model. All settings start from the model's [previous validation choice](../../config/studies/cifar10dvs_selected_v1.json), with a shared horizon of 60 epochs including DTH. The runner inherits [CIFAR10-DVS settings](../../config/comparison/CIFAR10DVS.yaml) and the [paper baseline](../../config/paper_baseline.yaml). Training uses split seed 42, batch size 128, two-pixel shifts, 48 binary frames, the pooled stem and mean membrane logits. MT-TC keeps its training-only five-frame JS term of weight 0.1. All new trials start from random weights and a fresh optimizer.

| PC | Track | Six alternatives per model | Control seed |
|---|---|---|---:|
| 1 | Augmentation | Mixup alpha 0.075 or 0.15, 10% active-bin deletion, coherent ±10% spatial scaling, or EventMix on 50% or 100% of batches | 12007 |
| 2 | Regularization | Hidden dropout 0.25, channel dropout 0.20, both at 0.20/0.15, AdamW stem decay 0.01, smoothing 0.05, or stem decay 0.02 with smoothing 0.025 and hidden dropout 0.20 | 13009 |
| 3 | Optimization and capacity | Cosine, cosine with five warmup epochs, cosine with three warmup epochs and LR 0.004, width 240, width 288 with hidden dropout 0.20, or width 288 with five-epoch warmup, cosine, stem decay 0.02 and channel dropout 0.15 | 14011 |

[Training implementation](../../scripts/cifar10dvs_adaptive/model.py) adapts [EventMix](https://arxiv.org/abs/2205.12054) to cached binary occupancy. One random three-component Gaussian mask per batch spans time and space and is shared across polarities. Label weights use each source's retained fraction of active bins. Empty combinations fall back to the original recording. EventMix replaces ordinary Mixup in those two recipes. The deletion variant is inspired by [EventDrop](https://ijcai.org/proceedings/2021/97) and removes occupied bins without rescaling, because the cache does not retain individual event counts. Scaling uses one nearest-neighbor transform per recording across time and polarities. Smoothing affects only the training CE. Positive decay applies only to the two convolution kernels. Cosine schedules reach 5% of the starting LR at epoch 60.

## Successive halving and confirmation

The [decision rules](../../scripts/cifar10dvs_adaptive/study.py) use successive halving inspired by [Hyperband](https://jmlr.org/papers/v18/16-558.html). Each track cycles through all seven models at each stage. The following counts are per model and track.

| Stage | Runs | Additional epochs each | Total epochs |
|---|---:|---:|---:|
| Screen on seed 11003 | 6 | 24 | 144 |
| Promote three through epoch 40 | 3 | 16 | 48 |
| Promote two through epoch 60 | 2 | 20 | 40 |
| Matched baseline, one assigned seed | 1 | 60 | 60 |
| Confirm one finalist on three fresh seeds | 3 | 60 | 180 |
| **Total** | **15 stage evaluations** | | **472** |

Each PC has 70 distinct runs and 105 stage evaluations, up to 3,304 training epochs. All three tracks together cover 126 starting configurations and up to 9,912 epochs. The projection of 14–22 hours per PC uses 15–24 seconds per training epoch. Worker startup, clean inference, checkpoint verification and interruption time also count against the 24-hour limit. Completion within the window is uncertain.

At each promotion, rank the last five validation epochs by higher mean accuracy, then lower mean CE, then trial ID. Record sample SD across those epochs as a stability diagnostic. An early cutoff may miss slow starters. Save the original best and last checkpoints, settings, metrics and hashes before promotion. Continue only from the same run's verified `last.ckpt` with its optimizer and scheduler. The LR horizon never resets. Resume can change subsequent sampling and dropout.

The three finalists and the model's control use the same three fresh seeds, 12007, 13009 and 14011. Each PC runs all three seeds for its own finalist and one control seed. Rank by mean best-checkpoint validation accuracy, then lower mean validation CE, then trial ID. The control can win. The screening seed and training gap have no role in the final ranking. These are exploratory validation selections with machine and track effects. A subsequent fair comparison would need separately frozen configurations and fresh runs. No test scoring, TTA or cost measurement occurs.

## Evidence and recovery

The [launcher](../../scripts/cifar10dvs_adaptive/run.py) starts an independent 24-hour clock per track at first execution. Repeat the same command to resume within the original window. A stage is declined if its estimated remaining training time plus an 8% margin and 120 seconds exceeds time left. A timed-out track exits with code 2. Preserve partial work and the original budget. A failed startup with no checkpoint needs a fresh start after separately preserving its failed directory. Investigate any disagreement between the training history and the checkpoint.

```text
results/experiments/cifar10dvs_adaptive24_v1/
  queues/<track>/BUDGET.json
  queues/<track>/PROGRESS.json
  queues/<track>/timing/
  queues/<track>/<model>/promote_<epoch>.json
  queues/<track>/TRACK.json
  <trial-id>/<model>/CIFAR10DVS/seed_<seed>/FULL_RUN_CONFIG.json
  <trial-id>/<model>/CIFAR10DVS/seed_<seed>/timing/
  <trial-id>/<model>/CIFAR10DVS/seed_<seed>/stages/<epoch>/
```

Use the terminal and `PROGRESS.json` to monitor work. Queue, stage, training and measurement timings overlap. Sum attempts at one level, excluding idle gaps. PC numbers affect scheduling and timing only. Keep the same source revision while resuming.

The [evidence checks](../../scripts/cifar10dvs_adaptive/evidence.py) bind each clean evaluation to the validation-selected weights and config. Each stage reports ordinary accuracy over all 7,200 training recordings in eval mode and the corresponding accuracy on 1,800 validation recordings. The gap is clean training minus validation in percentage points. Online augmented training accuracy is stored separately. A smaller gap can also reflect underfitting.

## Consolidation

After all three tracks finish, merge their study roots using repository-relative paths. Keep compact tracked records in Git and transfer all ignored checkpoints and logs separately, including the snapshots under each stage. Merge shared trial directories by retaining the distinct model and seed subfolders. Preserve timing and manifests. The first command checks the input files and hashes. The second verifies 315 stage results, replays all decisions and writes `SELECTION.json` and `SUMMARY.md`. Incomplete tracks cannot produce a winner. Neither command starts a training or inference worker.

```powershell
.\.venv\Scripts\python.exe -m scripts.cifar10dvs_adaptive.run --report --check-only
.\.venv\Scripts\python.exe -m scripts.cifar10dvs_adaptive.run --report
```

Optional user-run contracts include synthetic forward and backward passes.

```powershell
.\.venv\Scripts\python.exe -m unittest tests.test_cifar10dvs_adaptive24
```
