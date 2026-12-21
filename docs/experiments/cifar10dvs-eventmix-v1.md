# CIFAR10-DVS follow-up with EventMix

The [seven-model validation study](cifar10dvs-adaptive24-v1.md) finished on 21 December 2026. All three queues recorded 105 of 105 completed stages. The combined local file and checksum preflight passed. The combined selection report remains pending. The input track selected EventMix for all seven models. This follow-up compares changes to its SE-adLIF, DTH and MT-TC recipes. A later extension to the other four models depends on the new validation evidence.

The [registration](../../config/studies/cifar10dvs_eventmix_v1.yaml) records the source path, SHA-256 and trial IDs of the prior augmentation finalists. Prior queue records remain under `results/experiments/cifar10dvs_adaptive24_v1/queues/{augmentation,regularization,optimization}/` in the consolidated study. The [plan builder](../../scripts/cifar10dvs_eventmix/study.py) reconstructs each recipe from the frozen [model settings](../../config/studies/cifar10dvs_selected_v1.json), checks the trial ID, and authenticates the parent file where present. No prior weights, validation scores or optimizer state enter the new search.

## Launch from the project root

Use the same revision of `main` on all three PCs. Git does not transfer the dataset. Every PC needs the previous `data/CIFAR10DVS/PILOT_DATA_MANIFEST.json` and `pilot_frames_packed.npy`. The PC2 queue was discontinued and its outputs removed at the researcher’s request. The active [commands](../../command.txt) now cover the [DTH pilot](cifar10dvs-dth48-v1.md). The historical commands below each run a single EventMix queue. Append `--check-only` for preflight without a budget, training, inference, tests, cache creation or ranking. Check that the printed source hashes agree. The optional `--plans-only` skips the count data check and cannot establish PC1 readiness.

```powershell
# PC1
.\.venv\Scripts\python.exe -m scripts.cifar10dvs_eventmix.run --pc 1
# PC2
.\.ven\Scripts\python.exe -m scripts.cifar10dvs_eventmix.run --pc 2
# PC3
.\.ven\Scripts\python.exe -m scripts.cifar10dvs_eventmix.run --pc 3
```

### PC1 count data

The preferred input is the complete, previously built `data/CIFAR10DVS/event_counts_v1/` folder containing `COUNT_MANIFEST.json` and `frames.npy`. PC1 verifies the registered manifest and the full frame checksum. The binary cache cannot reconstruct event counts.

If this folder is absent, PC1 can build it from the original `data/CIFAR10DVS/CIFAR10DVS.zip` at launch. See [the pilot download instructions](cifar10dvs-manuscript-pilot-v1.md) for the archive. For that route only, install the decoder if missing. Allow space for the 11.2 GB archive, temporary class archive, 3.54 GB count cache and study outputs. The [builder](../../scripts/prepare_cifar10dvs_event_counts.py) checks the archive against the original manifest, decodes only training and validation recordings and checks occupancy against the binary cache. The registered cache hash must match before fitting. A mismatched cache stops the queue.

```powershell
.\.venv\Scripts\python.exe -m pip install --only-binary=:all: --no-deps aedat==2.2.0
.\.venv\Scripts\python.exe -m scripts.cifar10dvs_eventmix.run --pc 1 --check-only
```

## Comparisons

The [model](../../scripts/cifar10dvs_eventmix/model.py) uses the [CIFAR10-DVS comparison configuration](../../config/comparison/CIFAR10DVS.yaml) and [paper baseline](../../config/paper_baseline.yaml) with explicit tuning deviations. Each control uses the pooled stem, two hidden layers of 360 neurons, learning rate 0.003 for DTH and 0.005 otherwise, batch 128, 60 epochs, two-pixel shifts, 48 frames and mean membrane logits. EventMix replaces ordinary Mixup on all three tracks. It applies to 50% of DTH batches and 100% of SE-adLIF and MT-TC batches. Validation and clean training measurements use no augmentation. Split seed 42 fixes 7,200 training and 1,800 validation recordings. The held-out 1,000 are excluded from model evaluation and selection.

| Track | Candidates per model | Runs | Epochs |
|---|---|---:|---:|
| PC1 input | Binary with affine or affine plus flip. Counts alone, counts with affine, or counts with affine plus flip. | 48 | 2,880 |
| PC2 encoder | One or two residual blocks before pooling, or one or two after pooling. | 42 | 2,520 |
| PC3 temporal | EMA, extra JS, EMA with cosine, EMA with extra JS, or EMA with both. | 48 | 2,880 |

- PC1 applies up to 12° rotation and 15% scale change, with optional horizontal reflection at probability 0.5. One nearest-neighbor map per recording covers all times and polarities before mixing. Count inputs use log2(1 + count). The EventMix weights reflect retained fractions of the encoded signal in each source.
- PC2 keeps 2,048 outputs per frame. Each residual block uses two 3×3 convolutions with 32 channels and group normalization. The final normalization scale starts at zero. Before-pooling blocks operate at 16×16, after-pooling blocks at 8×8.
- PC3 uses exponential moving average (EMA) decay 0.99 after parameter constraints. Both live parameters and EMA buffers are checkpointed. Only the averaged parameters are used for validation and clean training when EMA is enabled. Extra temporal Jensen–Shannon (JS) loss adds 0.1 over five-frame windows to the training objective, giving 0.2 total for MT-TC and 0.1 for the other models. MT-TC always retains its native 0.1. Cosine variants warm up for five epochs and decay to 5% of the starting LR.

## Selection and time limits

The [launcher](../../scripts/cifar10dvs_eventmix/run.py) trains every candidate from scratch on seeds 15013 and 16033. Within each track and model, rank by mean validation accuracy over the final five epochs across both seeds, then lower corresponding validation cross-entropy and trial ID. Freeze the winner before confirmation. Run it and the matching EventMix control from scratch on each of 17011, 18013 and 19001 on the same host. Repeated control seeds on different tracks do not create extra independent seeds.

A comparison reports mean ± sample SD at the validation-selected checkpoints. Each clean training pass uses the same checkpoint as validation. The gap is training minus validation in percentage points. A higher mean validation accuracy with a smaller mean gap is the joint improvement criterion. Reduced training accuracy alone does not establish better generalization. Keep all nine comparisons, including worse outcomes. This remains exploratory validation evidence. No test scoring, TTA or cost measurements are performed.

Each track has a 24-hour wall-clock budget. At 15–24 seconds per epoch, the projection is 12–19.2 hours for PC1 and PC3 and 10.5–16.8 hours for PC2 before additional overhead. Residual convolutions and count input may increase these times. There is no guarantee of completion. Idle time, worker startup, count preparation and clean evaluations consume the window. An estimate with an 8% margin and 120 seconds of overhead guards each new job. If time is insufficient, the launcher exits with code 2 and preserves partial results.

## Recovery and reporting

Use the same command within the original time limit and keep the code revision fixed. Interrupted jobs resume their own `last.ckpt` with optimizer and scheduler state. A resumed random sequence can differ. Preserve a failed startup with no checkpoint separately before a fresh retry. Investigate inconsistent histories before resuming.

Outputs use `results/experiments/cifar10dvs_eventmix_v1/`. Queue budgets, timing, progress, screen decisions and `TRACK.json` live in `queues/<track>/`. Each run keeps its resolved config, provenance, timings and `stages/60/` snapshots under `<trial>/<model>/CIFAR10DVS/seed_<seed>/`. Keep ignored logs and weights with their relative paths for the combined report. Transfer compact evidence through Git and the remaining files separately, excluding locks.

After consolidation, run these commands on a trusted checkout. The report checks all 138 runs and replays decisions before writing `COMPARISONS.json` and `SUMMARY.md`. Count data are unnecessary for replay. Neither command starts a training worker.

```powershell
.\.venv\Scripts\python.exe -m scripts.cifar10dvs_eventmix.run --report --check-only
.\.venv\Scripts\python.exe -m scripts.cifar10dvs_eventmix.run --report
```

The optional user-run contracts include synthetic forward and backward passes.

```powershell
.\.venv\Scripts\python.exe -m unittest tests.test_cifar10dvs_eventmix
```
