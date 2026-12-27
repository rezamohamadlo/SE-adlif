# CIFAR10-DVS ConvNeXt comparison across five seeds

Use the shared eight-step ConvNeXt recipe from the [seven-model pilot](cifar10dvs-convnext-seven-pilot-v1.md). SE-adLIF, DTH, LT-DTH, MT, MT-TC, AMT and SA-MT each use seeds `41011`, `42013`, `43019`, `44021` and `45007`. Preserve the same split, model configurations, ImageNet-1K initialization source, fresh recurrent weights, optimization, preprocessing, augmentation and validation checkpoint selection. MT-TC retains its training-only consistency loss. Complete each new training for the original 140 epochs.

Reuse only the finished SE-adLIF and MT pilot runs at seed `41011`, with the original result, config, metrics and selected checkpoint verified. Both are part of the five-seed grid. Their original folders keep their pilot identities, and the 33 new jobs use `results/experiments/cifar10dvs_convnext_seven_full_v1/`.

| PC | Jobs at seed 41011 | Other jobs | New trainings |
|---|---|---|---:|
| PC1 | DTH and LT-DTH | SE-adLIF, DTH and LT-DTH at 42013, 43019 and 44021 | 11 |
| PC2 | MT-TC, AMT and SA-MT | MT, MT-TC, AMT and SA-MT at 42013 and 43019 | 11 |
| PC3 | | SE-adLIF, DTH and LT-DTH at 45007. MT, MT-TC, AMT and SA-MT at 44021 and 45007 | 11 |

On PC1 and PC2, wait for the first pilot model’s completion message and `RESULT.json`. The pilot queue automatically advances. Stop it with `Ctrl+C` once the first model is complete, then launch `scripts.cifar10dvs_dth_arch_search.seven_model_full --pc N` in Python module mode. PC3's queue can start independently. Append `--check-only` to check the model, event cache and weights. Repeat the same command after an interruption to resume from the optimizer checkpoint. The newer study has its own [confirmation guide](cifar10dvs-five-seed-confirmation-v1.md).

Each PC needs the previous pilot’s `PILOT_DATA_MANIFEST.json` and `pilot_frames_packed.npy` under `data/CIFAR10DVS/`. A PC that still needs the shared event cache and backbone can copy the `data` folder from the existing transfer package into its checkout root.

```text
F:\result\cifar10dvs_convnext_seven_inputs
```

After training, bring PC2's completed MT pilot folder and the disjoint PC2 and PC3 full-study run folders to PC1 at their original relative paths. Include `FULL_RUN_CONFIG.json`, `metrics.csv`, `RESULT.json`, timing records and the checkpoint directory. Merge queue timing records by filename. The aggregate command reads completed evidence from both studies.

```powershell
.\.venv\Scripts\python.exe -m scripts.cifar10dvs_dth_arch_search.seven_model_full --summarize
```

After all 35 validation-selected checkpoints are verified on PC1, evaluate them on the 1,000 previously held-out recordings. The evaluator requires the original raw archive on PC1, freezes the complete checkpoint roster before inference and uses ordinary single-model inference without TTA. Test scores are recorded separately from validation rankings. Earlier CIFAR10-DVS protocols have used this test split. Repeat the command to continue from verified test receipts if interrupted.

```powershell
.\.venv\Scripts\python.exe -m scripts.cifar10dvs_dth_arch_search.seven_model_full --evaluate-test
```

The final table reports clean training, validation and test accuracy as mean ± sample SD across the five matched seeds, plus paired accuracy differences against each parent. Per-seed scores and validation/test cross-entropy are stored in the machine-readable summary. [DTH validation evidence](../../results/experiments/cifar10dvs_dth_arch_search_v1/SEARCH_RESULTS.md)
