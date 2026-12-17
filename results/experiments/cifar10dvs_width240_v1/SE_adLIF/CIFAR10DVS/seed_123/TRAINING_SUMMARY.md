# CIFAR10DVS_SE_adLIF Training Summary — Seed 123

This file is updated automatically whenever training saves a new best checkpoint.

## Run status

- **Status:** Training finished
- **Progress:** 40 epochs completed (`0` through `39`) out of 40
- **Dataset:** CIFAR10DVS
- **Model:** CIFAR10DVS_SE_adLIF
- **Seed:** 123
- **Device:** cuda:0

## Best result

| Metric | Value | Epoch |
|---|---:|---:|
| Best validation accuracy | **45.33%** | 31 |
| Validation loss | **1.5430** | 31 |
| Training accuracy | **49.04%** | 31 |
| Training loss | **1.388823** | 31 |
| Gradient norm | **0.6392** | 31 |
| Learning rate | **0.003** | 31 |

## Model size and computation

| Measurement | Value |
|---|---:|
| Total parameters | **669,620** |
| Trainable parameters | **669,130** |
| Average padded validation timesteps/sample | **48.00** |
| Estimated dense forward GFLOPs/sample | **0.0640** |

The GFLOPs estimate counts dense feed-forward and recurrent matrix multiply-adds, with one multiply-add equal to two FLOPs. It uses the actual average padded validation sequence length. Elementwise neuron-state updates, loss computation, backward propagation, and data loading are excluded. It is therefore a reproducible forward-compute estimate rather than measured GPU throughput.

## Best checkpoint

```text
ckpt/epoch=31-step=1824.ckpt
```

## Main hyperparameters

| Hyperparameter | Value |
|---|---:|
| Epoch limit | 40 |
| Batch size | 128 |
| Initial learning rate | 0.003 |
| LR scheduler | plateau |
| LR scheduler factor | 0.9 |
| LR scheduler patience | 9999 |
| Early stopping | false |
| Early-stopping patience | 50 |
| Early-stopping minimum delta | 0.001 |
| Dropout | 0.15 |
| Hidden layers | 2 |
| Neurons per hidden layer | 240 |
| Gradient clipping | 1.5 |

## Files

- Metrics: `logs/mlp_snn/version_0/metrics.csv`
- Hyperparameters: `logs/mlp_snn/version_0/hparams.yaml`
- Runtime log: `out.log`
- Checkpoints: `ckpt/`

## Resume command

```powershell
.\scripts/run_cifar10dvs_width240.py -Mode reference -ModelVariant SE_adLIF -Datasets CIFAR10DVS -Seeds 123 -Epochs 40 -BatchSize 128 -EarlyStopping 0 -LrSchedulerPatience 9999 -LrSchedulerFactor 0.9 -Resume 1 -LogDir results/experiments/cifar10dvs_width240_v1
```

## Evaluation note

This run uses `validate_on: validation`. If this is the test split, checkpoint selection is not an unbiased final test evaluation.
