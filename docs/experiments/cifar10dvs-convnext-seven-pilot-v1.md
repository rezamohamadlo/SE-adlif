# CIFAR10-DVS ConvNeXt seven-model pilot

Run all seven recurrent heads with the eight-step ConvNeXt-Tiny recipe that reached 84.07% mean validation accuracy in three DTH confirmation runs. This transfer screen uses a fresh matched training seed, 41011. Each model starts from the same ImageNet-1K backbone and a fresh recurrent head. The event maps have 48×48 spatial bins and eight equal-event windows. The encoder receives 128×128 inputs.

The seven heads inherit their registered CIFAR10-DVS cell settings and share two 360-neuron layers, a 0.6 membrane-timescale multiplier, batch size 16, 140 epochs, AdamW, the same cosine schedule and augmentation, and frame-wise cross-entropy. MT-TC adds its registered five-frame temporal JS loss with weight 0.1 during training. Validation uses mean logits. Report clean training accuracy, validation accuracy and validation cross-entropy at the validation-selected epoch. Use split seed 42 with 7,200 training and 1,800 validation recordings. The held-out 1,000 recordings are excluded from this pilot.

The original pilot commands were `python -m scripts.cifar10dvs_dth_arch_search.seven_model_pilot --pc 1` and `python -m scripts.cifar10dvs_dth_arch_search.seven_model_pilot --pc 2`, using each checkout's project Python. The expanded [five-seed study](cifar10dvs-convnext-seven-full-v1.md) uses the first completed pilot run from each PC. The two pilot assignments keep DTH and LT-DTH together and keep MT with MT-TC, AMT and SA-MT.

The existing pilot data under `data/CIFAR10DVS/` must be available on both PCs. Copy the following additional inputs into the same relative paths on PC2. The prepared transfer folder under `F:\result\cifar10dvs_convnext_seven_inputs` contains those paths.

```text
data/CIFAR10DVS/dth48_equal_events8_v1/MANIFEST.json
data/CIFAR10DVS/dth48_equal_events8_v1/frames.npy
data/CIFAR10DVS/reference_weights/convnext_tiny-983f1562.pth
```

Each PC saves results under `results/experiments/cifar10dvs_convnext_seven_pilot_v1/`. Bring PC2's four model folders and its queue timing records back to the same relative location on PC1. Include the checkpoints so the result hashes can be verified. Then from PC1 regenerate the combined table.

```powershell
.\.venv\Scripts\python.exe -m scripts.cifar10dvs_dth_arch_search.seven_model_pilot --summarize
```

Review the one-seed outcomes before registering any five-seed comparison. The protocol is a validation-only transfer screen. [DTH search results](../../results/experiments/cifar10dvs_dth_arch_search_v1/SEARCH_RESULTS.md)
