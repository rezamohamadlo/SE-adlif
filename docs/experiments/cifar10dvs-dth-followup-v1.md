# DTH temporal resolution and label smoothing pilot

The DTH85 report selected `strong_ce_event` at 75.52 ± 0.61% mean validation accuracy and a 24.48 percentage-point clean training–validation gap. This pilot uses that recipe as a fresh control. The original report and exact configuration are pinned in the follow-up registration. [DTH85 report](../../results/experiments/cifar10dvs_dth85_v1/SUMMARY.md) · [Registration](../../config/studies/cifar10dvs_dth_followup_v1.yaml)

| PC | Trial | Time bins in 1.3 seconds | Training CE label smoothing |
|---|---|---:|---:|
| 1 | `control` | 10 | 0.00 |
| 2 | `twenty_bins` | 20 | 0.00 |
| 3 | `label_smoothing` | 10 | 0.10 |

All three runs use training seed 35023, batch size 32, the same 300-epoch cosine schedule, and the same 7,200 training and 1,800 validation recordings from split seed 42. Each starts from random weights. The 20-bin trial uses the same encoder and neuron settings per step, so the physical time per step changes from 130 ms to 65 ms. EventMix uses the trial's time grid. Smoothing applies only to the loss on training targets after EventMix. Validation and clean training measurements use hard labels, ordinary inference and the selected validation checkpoint.

Run only the matching section in [command.txt](../../command.txt) from each project root. Use the same code revision and pinned DTH85 `SELECTION.json` on all three PCs. PC2 prepares the 20-bin cache once with its original archive and decoder. The cache is about 3.32 GB and lives under `data/CIFAR10DVS/dth48_20bins_v1/`. Preparation checks the same binary reference and processes only the training and validation cohort. PC1 and PC3 use their existing pinned 10-bin cache and can start while PC2 prepares its data. `--prepare-data --check-only` authenticates the archive and decoder before preparation. Append `--check-only` to the matching training command to check the plan and its cache without starting training.

The previous 10-bin recipe took about 1 hour 48 minutes per run on PC1. With comparable hardware, the parallel pilot is expected to take roughly 3.5–4 hours of training plus PC2 cache preparation if the 20-bin trial takes about twice as long. The actual 20-bin speed and memory usage are unmeasured. Each 24-hour window starts on its first training command. Repeat the same training command within that window to resume. For a one-PC alternative, prepare the cache on that PC and call the training command without `--pc`. Use one schedule for the entire pilot. Outputs, timing and queue progress live in `results/experiments/cifar10dvs_dth_followup_v1/`. Keep these relative paths when merging the three outputs.

Compare validation accuracy and clean training accuracy at the selected checkpoint against the fresh same-seed control. In the parallel schedule, the trial and machine coincide. Treat differences as screening evidence and confirm any promising gain on three fresh seeds with matched control runs on the same machines. The target for confirmation is strictly above 85% mean validation accuracy. The pilot has no test evaluation.
