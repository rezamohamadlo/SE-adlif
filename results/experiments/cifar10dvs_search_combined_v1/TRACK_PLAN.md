# PC1 cross-track CIFAR10-DVS combination search

## Round 1 registered combination

The original pooled architecture remains the strongest credible architecture after the [PC1 delayed-pooling result](../cifar10dvs_search_spatial_v1/delayed_pool/DTH_SE_adLIF/CIFAR10DVS/seed_123/SPATIAL_SEARCH_RESULT.json) fell to 55.72%. Use the original pooled 16/32 stem and recording-wise 0.1 channel dropout with the two independently contributing changes. All candidates use fresh weights and optimizer, fixed binary cache, split seed 42, seed 123, 40 epochs, batch 128, LR 0.003, ordinary validation only.

| Condition | Validation accuracy | CE | Evidence |
|---|---:|---:|---|
| Matched original control | 58.78% | 1.3276 | [Verified receipt](../cifar10dvs_dth_channel_dropout_v1/DTH_SE_adLIF/CIFAR10DVS/seed_123/SPATIAL_SHIFT_RESULT.json) |
| PC2 stem AdamW, decay 0.02 | 59.72% | 1.2675 | [PC2 receipt](contributors/pc2/OPTIMIZATION_RESULT.json), branch commit `e1124861` |
| PC3 scale 0.9–1.1 | 59.00% | 1.2393 | [PC3 receipt](contributors/pc3/SPATIAL_SHIFT_RESULT.json), branch commit `d4410ce0` |
| Combination `adamw002_scale10` | 58.28% (−0.50 pp) | 1.2468 | [Frozen full configuration and contributors](registered/adamw002_scale10_seed_123.json), [verified result](adamw002_scale10/DTH_SE_adLIF/CIFAR10DVS/seed_123/COMBINED_SEARCH_RESULT.json) |

PC2's two kernel-only AdamW decay groups and inherited scheduler are reused directly from the published implementation. PC3's nearest-neighbor affine transform and original shift draws are reused directly from the published dataset class. Configuration and environment hashes of the contributor receipts were authenticated from Git, including original CRLF bytes for PC3. Contributor checkpoint and metric hashes are retained in the receipts, with raw artifacts on the originating PCs. The local combination will retain its own checkpoints and raw history. No overlap with peer candidates, and the original control and both one-factor controls are already available at the same seed and budget. This is exploratory validation selection. The official test remains reserved.

The seed-42 confirmation is pending a promising candidate. Estimated runtime for the first combination is 12–18 minutes on RTX 4090, to be updated from actual progress. Logs remain in the candidate directory.

## Round 1 outcome

Completed 40/40 epochs; epoch 37 (index 36) selected. Validation accuracy 58.277780%, CE 1.246793, augmented training accuracy 70.625001%, CE 0.817907, parameters 1,139,640, runtime 785.90 seconds. Locally verified saved history, checkpoint metadata and hashes. The difference is −0.50 pp from the matched reference, −0.61 pp from the prior 60-epoch best, −1.44 pp from PC2's AdamW-only trial, and −0.72 pp from PC3's scale-only trial. The combination lowered CE relative to the reference, with a lower peak validation accuracy. PC2's AdamW-only result remains the strongest overall evidence. Defer confirmation of this combination.

Fetched PC2 `272e34bc` and PC3 `90fb1e27`. PC2's later LR reduction with AdamW reached 59.50%; 0.01 decay reached 58.72%; label smoothing 0.05 on the leading AdamW configuration is registered. PC3's scale20 reached 58.33%; causal occupancy surface is registered. No newer result beats the best prior individual candidates. Continue the [spatial track](../cifar10dvs_search_spatial_v1/TRACK_PLAN.md) before further combinations.

## Frozen PC2 leader confirmation

PC2 closed its first evidence round at `25a93d57`, with ten locally verified trials. The selected 40-epoch configuration, `adamw_stem_002_ls005`, obtained 59.777778% (1,076/1,800) at epoch 40, validation hard-label CE 1.225199, online training accuracy 79.527777%, smoothed CE 0.811770, hard-label CE 0.612421. It exceeds the common reference by 1.00 pp and prior 60-epoch best by 0.89 pp. The 0.05 smoothing result is one recording above the unsmoothed AdamW trial. [Contributor receipt](contributors/pc2_ls005/OPTIMIZATION_RESULT.json) and configuration/environment hashes verified from Git. The exact training-revision implementation from `272e34bc` is frozen in `scripts/cifar10dvs_pc2_frozen_272e34bc.py`; shared training, model, loss, dataset and baseline files were checked against that revision. The PC2 raw checkpoint/history remain on PC2.

The [seed-42 registered plan](registered/pc2_adamw002_ls005_confirmation_seed_42.json) holds all scientific settings fixed except training and paired augmentation seed. The seed-42 matched channel-dropout baseline is 55.56% (CE 1.3673); the seed-42 pooled no-channel-dropout baseline was 57.33%. Ordinary validation only, separate from seed-123 ranking. Preflight passed. Expected 11–14 minutes; the run's own last checkpoint is the only resume source.

## Seed-42 confirmation outcome

Completed 40/40 epochs, selected epoch 40 (index 39). Locally verified validation accuracy 56.888890%, hard-label CE 1.276348, online training accuracy 76.527780%, smoothed CE 0.894924, hard-label CE 0.707490, 1,139,640 parameters, runtime 706.96 seconds. Gain +1.33 pp over seed-42 matched control, −0.44 pp from seed-42 pooled no-channel-dropout control. [Local confirmation receipt](pc2_adamw002_ls005_confirmation/DTH_SE_adLIF/CIFAR10DVS/seed_42/CONFIRMATION_RESULT.json).

| Training seed | Matched control | Frozen PC2 recipe | Paired gain (pp) |
|---|---:|---:|---:|
| 123 | 58.78% | 59.78% | +1.00 |
| 42 | 55.56% | 56.89% | +1.33 |
| Mean ± sample SD (n=2) | 57.17 ± 2.28% | 58.33 ± 2.04% | +1.17 ± 0.24 |

The recipe improved both matched channel-dropout controls. The 60% target has not been reached. This is a fixed validation split with only two training seeds, including the seed used for selection. The separate seed-123 ranking remains 59.78% (PC2) and the official test stays reserved.

PC3 fetched at `0a4113e8`, recording Mixup with Beta(0.2,0.2) reached 59.39% and a 0.1 dose is registered. Mixup changes supervised targets; combining directly with label smoothing would introduce another target regularization interaction. Consider the best Mixup dose with the independently verified unsmoothed AdamW stem-decay recipe after the lighter dose completes. The next local job is the registered [learned pooling spatial trial](../cifar10dvs_search_spatial_v1/TRACK_PLAN.md).

## Round 2 combination registration

PC3 at `6772a52e` verified Mixup 0.1 at 59.777778%, ordinary validation CE 1.210195, epoch 40, weighted mixed-input train accuracy 69.537824%, weighted training CE 0.937804. Its [receipt](contributors/pc3_mixup01/SPATIAL_SHIFT_RESULT.json) and configuration/environment hashes were verified. Its original training implementation from `0a4113e8` is preserved in `scripts/cifar10dvs_pc3_frozen_0a4113e8.py`. Shared training/model/dataset/baseline files match the source training revision. The class uses identical full-record pairing, deterministic per-batch Beta draws and hard-label validation. PC3's raw artifacts remain on its PC.

Register `adamw002_mixup01`, with PC2's 59.72% stem-only AdamW decay 0.02 and PC3's 59.78% Mixup 0.1 on the original pooled architecture. The original, AdamW-only, and Mixup-only matched 40-epoch controls already exist. Mixup replaces the ordinary hard-label training objective with weighted two-target CE, while validation is the original hard-label CE. Label smoothing is absent in this combination to isolate the optimizer–Mixup interaction. Python method resolution was checked to select PC2's exact optimizer and PC3's exact training step. [Frozen settings](registered/adamw002_mixup01_seed_123.json). Preflight passed, estimated 11–14 minutes, seed 123 only. Seed-42 confirmation depends on this outcome.

## Round 2 outcome — target exceeded

**60.333335% ordinary validation accuracy (1,086/1,800), epoch 40 of 40 (index 39).** The combined recipe improves the matched 40-epoch reference by +1.56 pp and prior 60-epoch best by +1.44 pp. It improves PC2's AdamW-only result by +0.61 pp and PC3's Mixup-only result by +0.56 pp. Validation hard-label CE is 1.180054. Weighted mixed-training accuracy is 70.375025%, weighted two-target training CE 0.914682, parameters 1,139,640, runtime 657.32 seconds. Both checkpoint identities and hashes, full history, config and environment locally verified. [Authoritative receipt](adamw002_mixup01/DTH_SE_adLIF/CIFAR10DVS/seed_123/COMBINED_SEARCH_RESULT.json). This is an exploratory result at the selection seed; selection uses the existing validation set only.

| Seed-123 40-epoch condition | Ordinary validation accuracy | CE |
|---|---:|---:|
| Original pooled matched control | 58.78% | 1.3276 |
| Stem-only AdamW 0.02 | 59.72% | 1.2675 |
| Recording Mixup 0.1 | 59.78% | 1.2102 |
| Stem AdamW 0.02 + recording Mixup 0.1 | **60.33%** | **1.1801** |

Freeze this recipe for [seed-42 confirmation](registered/adamw002_mixup01_seed_42.json), preflight passed. The training and augmentation seed change to 42; all other scientific settings are fixed. Continue improvements after threshold achievement. PC3 at `6772a52e` is still screening Mixup 0.05, and PC2's first round is closed. The next spatial or combined hypothesis will be chosen from this confirmation and peer evidence. The official test remains reserved.

## Frozen source after integration

The registered combinations use the contributor files pinned by PC1 at commit `d386f9e7`. Run the combination commands below from that revision in a separate checkout with the project environment, original binary cache and any required run artifacts in their recorded locations. The integrated `main` uses the current PC2 optimization launcher and the current PC3 dataset implementation. The combination preflight deliberately rejects those newer contributor files for the older registrations.

PC3 subsequently verified **61.28%** at seed 123 with Mixup 0.05 and the original optimizer. This recipe requires its own independent confirmation registration. [PC3 result](../cifar10dvs_search_input_v1/mixup005/DTH_SE_adLIF/CIFAR10DVS/seed_123/SPATIAL_SHIFT_RESULT.json)

```powershell
.\.venv\Scripts\python.exe -m scripts.run_cifar10dvs_mixup_combined --seed 123 --check-only --register
.\.venv\Scripts\python.exe -m scripts.run_cifar10dvs_mixup_combined --seed 123
```

```powershell
.\.venv\Scripts\python.exe -m scripts.run_cifar10dvs_pc1_confirmation --check-only --register
.\.venv\Scripts\python.exe -m scripts.run_cifar10dvs_pc1_confirmation
```

```powershell
.\.venv\Scripts\python.exe -m scripts.run_cifar10dvs_combined_search --seed 123 --check-only --register
.\.venv\Scripts\python.exe -m scripts.run_cifar10dvs_combined_search --seed 123
```
