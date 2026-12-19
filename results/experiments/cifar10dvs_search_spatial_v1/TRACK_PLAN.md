# PC1 CIFAR10-DVS spatial search and coordination

Task-specific autonomous execution and branch publication authorized by the [PC1 instructions](../../../docs/experiments/cifar10dvs-autonomous-search/pc1-spatial-architecture.md), 2026-12-19. Base main commit `4fecdd08` includes the completed architecture screen. All fresh candidates use the fixed 7,200/1,800/1,000 split, seed 123, split seed 42, original binary 48-frame cache, 40 epochs, Adam 0.003, batch 128, two-pixel shift, 0.1 recording-wise channel dropout, and unchanged two 360-neuron DTH layers. Selection is ordinary validation only. The original paper baseline is inherited through the runner.

Reference [configuration](../cifar10dvs_dth_channel_dropout_v1/DTH_SE_adLIF/CIFAR10DVS/seed_123/FULL_RUN_CONFIG.json) and [verified receipt](../cifar10dvs_dth_channel_dropout_v1/DTH_SE_adLIF/CIFAR10DVS/seed_123/SPATIAL_SHIFT_RESULT.json) report 58.777779%, epoch index 39, CE 1.327587. The matched CSV reports training accuracy 77.50%, CE 0.633685 at index 39. The best prior [60-epoch LR refinement](../cifar10dvs_dth_pooled_refinement_v1/late_lr_drop_60/DTH_SE_adLIF/CIFAR10DVS/seed_123/SPATIAL_SHIFT_RESULT.json) reports 58.888888%, index 54. Seed 42 channel dropout was detrimental. Single-seed rankings are exploratory.

## Candidate register

| Candidate | State | Scientific rationale |
|---|---|---|
| `delayed_pool` | Registered, preflight passed | Delay first reduction until after full-resolution convolution and recording-wise dropout. Preserve local information and 2,048 output features. [Frozen settings and identity](registered/delayed_pool.json). |
| `space_to_depth` | Hypothesis | Preserve the four spatial offsets explicitly before a learned convolution. |
| `large_kernel` | Hypothesis | Larger receptive fields with the original stride and max pooling. |
| `learned_pool` | Hypothesis | Learn local depthwise spatial reduction instead of the terminal max pool. |

The next candidate depends on measured performance and runtime. Prior [roadmap](../../../manuscript/drafts/v05/roadmap.md) and saved configurations cover original dropout, spatial/temporal shifts, event counts, width, weight decay, flip/Cutout, convolutional screen, channel-dropout confirmation, pooled refinement and architecture screen. The previous best 40-epoch spatial stems are pooled (58.78% with dropout), 8x8 residual (58.78%), third convolution (58.67%), and wide stem (57.78%). Mixed pooling (57.33%) and framewise GroupNorm (54.44%) were weaker. None used full-resolution first convolution followed by pooling, pixel unshuffle, 5x5 kernels, or depthwise learned pooling.

## Coordination

- PC2 `origin/explore/cifar10dvs-optimization` at `7e2883b1`: verified LR 0.002 trial 56.28% (−2.50 pp), registered AdamW stem decay 0.02. Retains the original spatial stem.
- PC3 `origin/explore/cifar10dvs-input` at `b2547b2e`: registered recording-coherent ±10-degree rotation; original spatial stem and optimizer. No completed result published at inspection.
- Neither track duplicates the registered PC1 configuration. Fetch and review both branches between jobs. Combination and seed-42 confirmation are pending evidence and belong to PC1.

## Execution

Initial preflight verified the original cache manifest and frame hash, checkpoint/history identity of the matched reference, inherited baseline and resolved configuration. RTX 4090, 24 GB, approximately 180 GB free on the results drive and no active Python training at inspection. Expected first runtime 15–25 minutes, refined from observed progress. Raw logs remain local under the candidate root. Preserve the same checkpoint and source revision for resume.

```powershell
.\.venv\Scripts\python.exe -m scripts.run_cifar10dvs_spatial_search --variant delayed_pool --check-only --register
.\.venv\Scripts\python.exe -m scripts.run_cifar10dvs_spatial_search --variant delayed_pool
```
