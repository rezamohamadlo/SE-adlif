# CIFAR10DVS_SA_MT_SE_adLIF Training Summary — Seed 456

This file is updated automatically whenever training saves a new best checkpoint.

## Run status

- **Status:** Training and testing finished
- **Progress:** 60 epochs completed (`0` through `59`) out of 60
- **Dataset:** CIFAR10DVS
- **Model:** CIFAR10DVS_SA_MT_SE_adLIF
- **Seed:** 456
- **Device:** cuda:0

## Best result

| Metric | Value | Epoch |
|---|---:|---:|
| Best validation accuracy | **60.17%** | 37 |
| Validation loss | **1.2375** | 37 |
| Training accuracy | **70.65%** | 37 |
| Training loss | **0.880899** | 37 |
| Gradient norm | **0.5574** | 37 |
| Learning rate | **0.005** | 37 |

## Model size and computation

| Measurement | Value |
|---|---:|
| Total parameters | **1,141,076** |
| Trainable parameters | **1,140,346** |
| Average padded validation timesteps/sample | **48.00** |
| Estimated dense forward GFLOPs/sample | **0.2288** |

The GFLOPs estimate counts dense feed-forward and recurrent matrix multiply-adds, with one multiply-add equal to two FLOPs. It uses the actual average padded validation sequence length. Elementwise neuron-state updates, loss computation, backward propagation, and data loading are excluded. It is therefore a reproducible forward-compute estimate rather than measured GPU throughput.

## Best checkpoint

```text
ckpt/epoch=37-step=2166.ckpt
```

## Main hyperparameters

| Hyperparameter | Value |
|---|---:|
| Epoch limit | 60 |
| Batch size | 128 |
| Initial learning rate | 0.005 |
| LR scheduler | plateau |
| LR scheduler factor | 0.9 |
| LR scheduler patience | 9999 |
| Early stopping | false |
| Early-stopping patience | 50 |
| Early-stopping minimum delta | 0.001 |
| Dropout | 0.15 |
| Hidden layers | 2 |
| Neurons per hidden layer | 360 |
| Gradient clipping | 1.5 |

## Files

- Metrics: `logs/mlp_snn/version_0/metrics.csv`
- Hyperparameters: `logs/mlp_snn/version_0/hparams.yaml`
- Runtime log: `out.log`
- Checkpoints: `ckpt/`

## Resume command

```powershell
.\.ven\Scripts\python.exe runner.py --cifar10dvs-pc 3
```

## Evaluation note

This run uses `validate_on: validation`. If this is the test split, checkpoint selection is not an unbiased final test evaluation.

## Final test evaluation

The best validation checkpoint was evaluated on the test split after training.

| Metric | Value |
|---|---:|
| Test accuracy | **57.00%** |
| Test loss | **1.3169** |

<!-- test-costs:start -->
## Test-set spike activity and inference cost

Validation-selected checkpoint, epoch 37 (zero-based). No training performed.

| Measurement | Value |
|---|---:|
| Total parameters | 1,141,076.000000 |
| Trainable parameters | 1,140,346.000000 |
| Hidden spikes/sample | 8,323.575000 |
| L1 spikes/sample | 6,107.787000 |
| L2 spikes/sample | 2,215.788000 |
| L1 firing fraction (%) | 35.345990 |
| L2 firing fraction (%) | 12.822847 |
| Synaptic operations/sample | 5,143,387.200000 |
| Analog input dense MACs/sample | 35,389,440.000000 |
| Dense matrix GFLOPs/sample | 0.228773 |
| Matrix + scalar arithmetic GFLOPs/sample | 0.229990 |
| Logical GOp/sample | 0.230980 |
| Forward runtime (ms/sample) | 0.707131 |

Activity uses stored sequence lengths including minimum padding/burn-in; compute includes batch padding.
ECG SynOps exclude analog input. Arithmetic excludes nonlinearities/comparisons; logical operations are not hardware FLOPs or energy.
Runtime is forward-only, excluding data loading, transfer, loss and temporal aggregation.
These test measurements are separate from the validation GFLOPs estimate above.
Detailed measurements, checkpoint identity and environment: [COST_RESULTS.json](COST_RESULTS.json) / [COST_RESULTS.md](COST_RESULTS.md).
Hidden-driven SynOps only. Convolutions and analog first projection counted as dense MACs.
<!-- test-costs:end -->
