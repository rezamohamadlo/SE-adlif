# PC1 cross-track CIFAR10-DVS combination search

## Round 1 registered combination

The original pooled architecture remains the strongest credible architecture after the [PC1 delayed-pooling result](../cifar10dvs_search_spatial_v1/delayed_pool/DTH_SE_adLIF/CIFAR10DVS/seed_123/SPATIAL_SEARCH_RESULT.json) fell to 55.72%. Use the original pooled 16/32 stem and recording-wise 0.1 channel dropout with the two independently contributing changes. All candidates use fresh weights and optimizer, fixed binary cache, split seed 42, seed 123, 40 epochs, batch 128, LR 0.003, ordinary validation only.

| Condition | Validation accuracy | CE | Evidence |
|---|---:|---:|---|
| Matched original control | 58.78% | 1.3276 | [Verified receipt](../cifar10dvs_dth_channel_dropout_v1/DTH_SE_adLIF/CIFAR10DVS/seed_123/SPATIAL_SHIFT_RESULT.json) |
| PC2 stem AdamW, decay 0.02 | 59.72% | 1.2675 | [PC2 receipt](contributors/pc2/OPTIMIZATION_RESULT.json), branch commit `e1124861` |
| PC3 scale 0.9–1.1 | 59.00% | 1.2393 | [PC3 receipt](contributors/pc3/SPATIAL_SHIFT_RESULT.json), branch commit `d4410ce0` |
| Combination `adamw002_scale10` | Pending, preflight passed | Pending | [Frozen full configuration and contributors](registered/adamw002_scale10_seed_123.json) |

PC2's two kernel-only AdamW decay groups and inherited scheduler are reused directly from the published implementation. PC3's nearest-neighbor affine transform and original shift draws are reused directly from the published dataset class. Configuration and environment hashes of the contributor receipts were authenticated from Git, including original CRLF bytes for PC3. Contributor checkpoint and metric hashes are retained in the receipts, with raw artifacts on the originating PCs. The local combination will retain its own checkpoints and raw history. No overlap with peer candidates, and the original control and both one-factor controls are already available at the same seed and budget. This is exploratory validation selection. The official test remains reserved.

The seed-42 confirmation is pending a promising candidate. Estimated runtime for the first combination is 12–18 minutes on RTX 4090, to be updated from actual progress. Logs remain in the candidate directory.

```powershell
.\.venv\Scripts\python.exe -m scripts.run_cifar10dvs_combined_search --seed 123 --check-only --register
.\.venv\Scripts\python.exe -m scripts.run_cifar10dvs_combined_search --seed 123
```
