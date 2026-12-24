# DTH generalization search on CIFAR10-DVS

The [completed pilot](../../results/experiments/cifar10dvs_dth48_v1/SUMMARY.md) selected TET with EventMix. Across three seeds it reached 72.74 ± 0.57% validation accuracy and 100.00 ± 0.00% clean training accuracy. Its 27.26 percentage point gap motivated this search. The new minimum is **85% mean validation accuracy**. This is a target for the selected configuration. It provides no assurance about the held-out test.

## Launch

Run the matching line below from each repository root. Keep the original binary pilot files and the verified `data/CIFAR10DVS/dth48_v1/` directory on each PC. If a machine is missing data, copy the cache from PC2 at the same relative path. The [pilot guide](cifar10dvs-dth48-v1.md) describes the files.

```powershell
.\.venv\Scripts\python.exe -m scripts.cifar10dvs_dth85.run --pc 1
.\.ven\Scripts\python.exe -m scripts.cifar10dvs_dth85.run --pc 2
.\.ven\Scripts\python.exe -m scripts.cifar10dvs_dth85.run --pc 3
```

1. Pull the same revision of `main` on the three machines. Use a separate checkout per machine. Preserve any unrelated work if Git reports conflicts.
2. The user can run the synthetic [contract tests](../../tests/test_cifar10dvs_dth85.py) on PC2 with `.\.ven\Scripts\python.exe -m unittest discover -s tests -p test_cifar10dvs_dth85.py`. The tests include forward and backward passes.
3. Run the matching `--check-only` line. Check that all source and cache hashes agree. The cache SHA-256 starts with `2bc25ce2262c`. Preflight composes 37 possible plans per track, checks the data and any existing receipts, and opens no training budget.
4. Launch only the matching training line. All three queues are independent. Each has a fixed 48-hour window starting at its first training command. Leave the revision and tracked edits unchanged. Repeating a command within its window restores the run's own `ckpt/last.ckpt`, optimizer, scheduler and epoch. Data order and dropout can differ after interruption. A startup with no checkpoint needs a fresh start after preserving any partial files.

Each queue has 16 jobs of 300 epochs. At most three hours per job on average are available before overhead. First admission uses an estimate of 25 seconds per epoch. Later admission uses the measured time of a completed stage with an 8% margin and 120 seconds reserved. A deadline can leave incomplete evidence. Preserve partial work separately from any future study. Never reset the budget file.

## Registered plan

The [registration](../../config/studies/cifar10dvs_dth85_v1.yaml) pins the original pilot source, count cache, seeds, policies and threshold. The [plan builder](../../scripts/cifar10dvs_dth85/study.py) inherits the pilot's paper baseline and tuning overrides. The [model](../../scripts/cifar10dvs_dth85/model.py) keeps the two recurrent DTH layers, 48×48 resolution, ten bins, linear readout, batch size 32, 0.001 learning rate and cosine decay. Every new job starts with random weights at epoch zero. The split stays at seed 42 with 7,200 training and 1,800 validation records. The held-out 1,000 records are excluded. Ordinary inference uses no test-time augmentation.

Each PC starts with one fresh control using the original TET and 50% EventMix recipe. Across the three PCs this yields one control run for each confirmation seed. Each track then screens nine configurations on seed 31013. The three row choices below are crossed with three training policies.

| PC | Track | Three choices | Control seed |
|---|---|---|---:|
| 1 | augmentation | original roll and flip only, mild geometry, strong geometry | 32003 |
| 2 | input | log(1 + count), square root, log(1 + current + half the previous bin) | 33013 |
| 3 | encoder | residual spike addition, 10% channel dropout, combined regularization | 34019 |

- **ce_event** applies cross-entropy to mean logits with 50% EventMix. On the original geometry this fills the missing CE with EventMix comparison in the pilot.
- **tet_mix** uses TET and chooses EventMix for 35% of batches, spatial CutMix for 35% and neither for 30%.
- **tet_event** uses TET with 75% EventMix. Both TET policies retain the pilot's per-frame objective and 0.001 mean square penalty.

All candidates share the original training-only flip and circular roll. The additional geometry adapts ideas from [Neuromorphic Data Augmentation](https://arxiv.org/pdf/2203.06145). For each recording, choose one rotation, horizontal shear, zoom or cutout and apply it consistently across time and polarity. Input and encoder tracks use mild geometry. The input transform runs after mixing and is also applied during clean inference. EventMix weights labels by retained event fractions. CutMix shares its patch across all bins and uses the clipped area for labels.

Residual stages add the first and second spike maps before pooling. The channel mask is shared across time and disabled at inference. The combined setting uses residuals, channel dropout, log counts and AdamW with 0.02 decay only on convolution kernels. Other configurations retain Adam. Several settings change together in the combined candidate, so a gain there cannot identify one causal factor.

## Decisions and evidence

Rank each screen by the mean validation accuracy over its last five epochs, then lower mean validation cross-entropy over the same epochs, then trial name. Freeze the first two choices in `queues/<track>/SCREEN.json`. Both finalists restart independently on seeds 32003, 33013 and 34019. Each run selects the checkpoint with highest validation accuracy and measures clean training accuracy at those same weights. Training with mixed targets and clean training accuracy are distinct.

The new study root is `results/experiments/cifar10dvs_dth85_v1/`. Watch `queues/<track>/PROGRESS.json` and the active seed's `logs/mlp_snn/version_0/metrics.csv`. Timing, resolved configs, environment records and snapshots stay in the study. After all tracks finish, merge their folders at the same relative paths on PC2. Keep unique seed directories under `control/`, all three queues, logs and checkpoints including `stages/300/`. Use Git for suitable records and transfer ignored evidence separately. Load only trusted study checkpoints.

Run `.\.ven\Scripts\python.exe -m scripts.cifar10dvs_dth85.run --report --check-only` on PC2, then repeat without `--check-only`. The [report](../../scripts/cifar10dvs_dth85/run.py) requires all 48 receipts, replays the three screening decisions and ranks the six finalists plus the fresh control using only the three confirmation seeds. The primary score is the mean of the three best-checkpoint validation accuracies. Equal scores use lower mean validation CE and then name. The minimum requires at least 4,590 correct predictions in the three passes over the same 1,800 records. This avoids rounding errors at exactly 85%. These are repeated measurements on the same validation split.

`SUMMARY.md` shows means and sample SDs for validation, clean training and gap. `SELECTION.json` preserves the selection and evidence. The screen seed never enters the reported means. If the minimum is missed, keep the six-model transfer pending. If met, review the gap and variability before freezing the recipe for a new matched comparison. The search never starts the six other models or evaluates the test split.
