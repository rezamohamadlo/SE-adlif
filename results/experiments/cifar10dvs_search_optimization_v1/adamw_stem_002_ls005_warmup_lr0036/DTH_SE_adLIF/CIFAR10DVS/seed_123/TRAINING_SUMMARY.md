# CIFAR10DVS_DTH_SE_adLIF Training Summary — Seed 123

This file is updated automatically whenever training saves a new best checkpoint.

## Run status

- **Status:** Training finished
- **Progress:** 40 epochs completed (`0` through `39`) out of 40
- **Dataset:** CIFAR10DVS
- **Model:** CIFAR10DVS_DTH_SE_adLIF
- **Seed:** 123
- **Device:** cuda:0

## Best result

| Metric | Value | Epoch |
|---|---:|---:|
| Best validation accuracy | **58.61%** | 39 |
| Validation loss | **1.2349** | 39 |
| Training accuracy | **76.38%** | 39 |
| Training loss | **0.872611** | 39 |
| Gradient norm | **0.6966** | 39 |
| Learning rate | **0.0036** | 39 |

## Model size and computation

| Measurement | Value |
|---|---:|
| Total parameters | **1,139,640** |
| Trainable parameters | **1,138,910** |
| Average padded validation timesteps/sample | **48.00** |
| Estimated dense forward GFLOPs/sample | **0.1084** |

The GFLOPs estimate counts dense feed-forward and recurrent matrix multiply-adds, with one multiply-add equal to two FLOPs. It uses the actual average padded validation sequence length. Elementwise neuron-state updates, loss computation, backward propagation, and data loading are excluded. It is therefore a reproducible forward-compute estimate rather than measured GPU throughput.

## Best checkpoint

```text
ckpt/epoch=39-step=2280.ckpt
```

## Main hyperparameters

| Hyperparameter | Value |
|---|---:|
| Epoch limit | 40 |
| Batch size | 128 |
| Initial learning rate | 0.0036 |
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
.\scripts/run_cifar10dvs_optimization_search.py -Mode ours -ModelVariant DTH_SE_adLIF -Datasets CIFAR10DVS -Seeds 123 -Epochs 40 -BatchSize 128 -EarlyStopping 0 -LrSchedulerPatience 9999 -LrSchedulerFactor 0.9 -Resume 1 -LogDir results/experiments/cifar10dvs_search_optimization_v1/adamw_stem_002_ls005_warmup_lr0036
```

## Evaluation note

This run uses `validate_on: validation`. If this is the test split, checkpoint selection is not an unbiased final test evaluation.
