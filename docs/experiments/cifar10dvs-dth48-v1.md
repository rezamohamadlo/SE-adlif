# DTH-first CIFAR10-DVS validation pilot

The [completed pilot](../../results/experiments/cifar10dvs_dth48_v1/SUMMARY.md) is preserved. The active [commands](../../command.txt) cover the [48-hour follow-up](cifar10dvs-dth85-v1.md). To reproduce the pilot, use [the original registration](../../config/studies/cifar10dvs_dth48_v1.yaml) and the historical commands below. Stop earlier queues before switching. Each PC needs a separate checkout. Pull with `git pull --ff-only` before launch. If Git reports a collision with local results, preserve them and reconcile the files before updating. Keep the revision and tracked edits unchanged during training and resume.

## One-time input preparation

Each PC needs the original `data/CIFAR10DVS/PILOT_DATA_MANIFEST.json` and `pilot_frames_packed.npy`. Git excludes both. Use the same files as in the previous seven-model study. The 32×32 occupancy cache cannot recover the new event counts.

PC2 has the verified archive and decoder. For a fresh setup, choose one PC with the original 11.2 GB `data/CIFAR10DVS/CIFAR10DVS.zip`. If needed, use the [original archive download instructions](cifar10dvs-manuscript-pilot-v1.md). Run from the repository root with its project Python. Only the decoding PC needs the extra package.

```powershell
.\.venv\Scripts\python.exe -m pip install --only-binary=:all: --no-deps aedat==2.2.0
.\.venv\Scripts\python.exe -m scripts.cifar10dvs_dth48.run --prepare-data
```

Use `--prepare-data --check-only` to verify the decoder, archive checksum and class names without building the cache. If the prepared folder exists, this checks the count cache instead.

Preparation verifies the archive against the original manifest, decodes only training and validation recordings and checks each original binary encoding before rebinning. The input has two polarities, 48×48 pixels, 10 equal time bins over the first 1.3 seconds and raw unsigned event counts. Spatial indices use floor scaling from the original 128×128 sensor. The split seed stays 42 with 7,200 training and 1,800 validation records. The remaining 1,000 records stay out of the pilot.

Copy the entire `data/CIFAR10DVS/dth48_v1/` folder to the same relative location on the other two PCs. It contains `MANIFEST.json` and `frames.npy` (about 1.66 GB). Append `--check-only` to the matching historical training line below for preflight. Compare both printed hashes before training. The optional `--plans-only` checks the original cache and configurations alone. Full `--check-only` also verifies the count cache and existing runs. Neither mode creates a budget or starts training.

Run these user tests before the queues. They include synthetic forward and backward passes.

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_cifar10dvs_dth48.py
```

## Three matched training recipes

| PC | Rotation | Seed 21001 | Seed 22003 | Seed 23003 |
|---|---|---|---|---|
| 1 | rotation_a | mean_ce | tet | tet_eventmix |
| 2 | rotation_b | tet | tet_eventmix | mean_ce |
| 3 | rotation_c | tet_eventmix | mean_ce | tet |

Each recipe runs once per PC and once per seed. The first run on every machine shares seed 21001. A comparison after only that first run still confounds machine with recipe. Wait for all nine results before selecting.

- **mean_ce** uses cross-entropy on the mean of the ten logits for each class.
- **tet** changes the objective to 0.999 times mean frame-wise cross-entropy plus 0.001 times mean squared error to a logit of one, adapting [Temporal Efficient Training, equations 12–13](https://arxiv.org/pdf/2202.11946).
- **tet_eventmix** uses the same objective with a 50% chance of mixing each batch. A three-component Gaussian mask acts across time and space, shared by both polarities. Label weights normalize the retained fraction of each source's event count.

All recipes use the same training-only horizontal flips (50%) and circular shifts (up to five pixels per axis) across a recording. The encoder has four stages of two 3×3 convolution, batch normalization and LIF blocks followed by 2×2 average pooling. Stage widths are 64, 128, 256 and 256. The LIF leak is 0.5 with unit threshold, detached zero reset and triangular surrogate. Two 360-unit recurrent DTH layers use normalized feedforward currents with initial gain 5 and dropout 0.2. The readout applies the output weights directly per frame without LI smoothing. Ordinary validation uses mean logits, hard labels and no augmentation.

The plan inherits the CIFAR10-DVS comparison configuration and records tuning overrides in each `FULL_RUN_CONFIG.json`. All runs start with fresh weights and Adam at 0.001, cosine decay over 300 epochs, batch size 32 and no early stopping. This is a new DTH tuning protocol. The changed encoder, split and neuron make a direct paper reproduction claim inappropriate.

## Launch, resume and review

Run only the matching historical training line.

```powershell
# PC1
.\.venv\Scripts\python.exe -m scripts.cifar10dvs_dth48.run --pc 1
# PC2
.\.ven\Scripts\python.exe -m scripts.cifar10dvs_dth48.run --pc 2
# PC3
.\.ven\Scripts\python.exe -m scripts.cifar10dvs_dth48.run --pc 3
```

The first training command opens a permanent 24-hour window per rotation. Preparation, tests and standalone checks are separate. At 900 epochs per PC the average must stay below 96 seconds per epoch including overhead. Speed and peak memory are unmeasured. The launcher checks remaining time before each job, initially estimating 45 seconds per epoch for admission, then using measured stage time with an 8% margin and 120 seconds reserved. It stops near the deadline and can leave the study incomplete.

Repeat the same command within the original window to resume from that job's own `ckpt/last.ckpt` with optimizer and scheduler state. An interrupted launch without a checkpoint needs a fresh start after isolating its incomplete artifacts. A restart can change data order and dropout. Inspect `queues/<rotation>/PROGRESS.json`, `BUDGET.json` and the queue and per-run `timing/` files under `results/experiments/cifar10dvs_dth48_v1/`. The training and clean training evaluation timings are nested in the stage and queue totals.

After the queues complete, consolidate the study under the same relative path on PC2. Preserve each rotation folder and every recipe/model/dataset/seed folder. Use Git for suitable records and copy ignored checkpoint and log files separately, including `stages/300/`. Use only trusted checkpoints from these runs. Run the historical report commands on PC2.

```powershell
.\.ven\Scripts\python.exe -m scripts.cifar10dvs_dth48.run --report --check-only
.\.ven\Scripts\python.exe -m scripts.cifar10dvs_dth48.run --report
```

The check verifies config and file hashes. The report additionally replays checkpoint selection and epoch histories. A missing run blocks selection.

Read `SUMMARY.md` for the mean and sample SD of validation accuracy, clean training accuracy at the same best validation checkpoint, and the training minus validation gap in percentage points. The report ranks by mean validation accuracy, then lower mean validation cross-entropy and recipe name. `SELECTION.json` retains the full evidence and an example resolved config. The review target is 84–86% mean validation accuracy across the selected recipe’s three seeds. The report uses the unrounded mean and includes both endpoints. A mean above 86% exceeds the target. The target does not affect training, checkpoint selection or ranking. There is no test evaluation or automatic transfer.

If the recipe is promising, freeze the encoder, preprocessing, augmentation, optimizer, budget and supervised loss. Register the transfer for the other six models and rerun DTH on fresh matched seeds with the shared comparison runner. Document model-specific changes such as MT-TC's auxiliary loss. Keep the exploratory DTH selection advantage explicit. Reserve the held-out test for the frozen comparison.
