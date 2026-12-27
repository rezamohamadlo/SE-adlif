# CIFAR10-DVS five-seed confirmation

Confirm the seven configurations selected by validation accuracy in the [overnight search](cifar10dvs-convnext-six-head-search-v1.md). Each model uses five fresh training seeds, `42013`, `43019`, `44021`, `45007` and `48017`. The original screening seed `41011` stays outside the confirmation. The original DTH encoder initializes every run. Each recurrent head, optimizer and training schedule starts fresh. Interrupted runs resume their own saved training state.

The recipe snapshot fixes model-specific encoder and readout rates, training-only jitter for the selected DTH recipe, 96×96 event maps, the existing split, 65 epochs and validation checkpoint selection. The results describe performance under the selected recipes. Differences between models also reflect their selected training settings. [Frozen selection](../../results/experiments/cifar10dvs_convnext_five_seed_confirmation_v1/SELECTION.json)

Run the appropriate line in [command.txt](../../command.txt) from each confirmation checkout. The schedule assigns 12 runs each to PC1 and PC2 and 11 to PC3. It spreads each model's five seeds across the three PCs. Append `--check-only` for input validation and model construction. Append `--status` to read that PC's assigned run folders and most recent metrics. The researcher authorized this session to launch and resume the experiment on the three PCs and report progress every 30 minutes.

Each worker needs the original pilot manifest and packed frames, the 96×96 event cache, the ConvNeXt initialization file and the selected DTH encoder checkpoint. Verify ignored files at their recorded relative paths. Collect completed `RESULT.json`, `FULL_RUN_CONFIG.json`, `metrics.csv`, timing records and the validation-selected checkpoints into the PC1 results tree. Preserve last checkpoints at the workers for resume. The result paths are independent of PC assignment.

After all 35 training receipts and their checkpoints are verified on PC1, run the held-out evaluation. All 35 checkpoints are fixed by their training and validation records before evaluating the 1,000 previously held-out recordings with ordinary inference. The split was used in earlier experiments. The result summary reports per-seed accuracy and cross-entropy, plus five-seed means and sample SDs. Independent confirmation on unseen data remains a separate question.

```powershell
.\.venv\Scripts\python.exe -u -m scripts.cifar10dvs_dth_arch_search.five_seed_confirmation --evaluate-test
```
