# PC1 CIFAR10-DVS spatial search and coordination

Task-specific autonomous execution and branch publication authorized by the [PC1 instructions](../../../docs/experiments/cifar10dvs-autonomous-search/pc1-spatial-architecture.md), 2026-12-19. Base main commit `4fecdd08` includes the completed architecture screen. All fresh candidates use the fixed 7,200/1,800/1,000 split, seed 123, split seed 42, original binary 48-frame cache, 40 epochs, Adam 0.003, batch 128, two-pixel shift, 0.1 recording-wise channel dropout, and unchanged two 360-neuron DTH layers. Selection is ordinary validation only. The original paper baseline is inherited through the runner.

Reference [configuration](../cifar10dvs_dth_channel_dropout_v1/DTH_SE_adLIF/CIFAR10DVS/seed_123/FULL_RUN_CONFIG.json) and [verified receipt](../cifar10dvs_dth_channel_dropout_v1/DTH_SE_adLIF/CIFAR10DVS/seed_123/SPATIAL_SHIFT_RESULT.json) report 58.777779%, epoch index 39, CE 1.327587. The matched CSV reports training accuracy 77.50%, CE 0.633685 at index 39. The best prior [60-epoch LR refinement](../cifar10dvs_dth_pooled_refinement_v1/late_lr_drop_60/DTH_SE_adLIF/CIFAR10DVS/seed_123/SPATIAL_SHIFT_RESULT.json) reports 58.888888%, index 54. Seed 42 channel dropout was detrimental. Single-seed rankings are exploratory.

## Candidate register

| Candidate | State | Scientific rationale |
|---|---|---|
| `delayed_pool` | Completed and locally verified, 55.72% (−3.06 pp) | Delay first reduction until after full-resolution convolution and recording-wise dropout. [Frozen settings and identity](registered/delayed_pool.json), [verified result](delayed_pool/DTH_SE_adLIF/CIFAR10DVS/seed_123/SPATIAL_SEARCH_RESULT.json). |
| `space_to_depth` | Completed and locally verified, 57.50% (−1.28 pp) | Preserve the four spatial offsets explicitly before a learned convolution. [Frozen settings and identity](registered/space_to_depth.json), [verified result](space_to_depth/DTH_SE_adLIF/CIFAR10DVS/seed_123/SPATIAL_SEARCH_RESULT.json). |
| `large_kernel` | Completed and locally verified, 57.06% (−1.72 pp) | Larger receptive fields with the original stride and max pooling. [Frozen settings and identity](registered/large_kernel.json), [verified result](large_kernel/DTH_SE_adLIF/CIFAR10DVS/seed_123/SPATIAL_SEARCH_RESULT.json). |
| `learned_pool` | Completed and locally verified, 56.06% (−2.72 pp) | Learn local depthwise spatial reduction instead of the terminal max pool. [Frozen settings and identity](registered/learned_pool.json), [verified result](learned_pool/DTH_SE_adLIF/CIFAR10DVS/seed_123/SPATIAL_SEARCH_RESULT.json). |

The next candidate depends on measured performance and runtime. Prior [roadmap](../../../manuscript/drafts/v05/roadmap.md) and saved configurations cover original dropout, spatial/temporal shifts, event counts, width, weight decay, flip/Cutout, convolutional screen, channel-dropout confirmation, pooled refinement and architecture screen. The previous best 40-epoch spatial stems are pooled (58.78% with dropout), 8x8 residual (58.78%), third convolution (58.67%), and wide stem (57.78%). Mixed pooling (57.33%) and framewise GroupNorm (54.44%) were weaker. None used full-resolution first convolution followed by pooling, pixel unshuffle, 5x5 kernels, or depthwise learned pooling.

## Coordination

- PC2 `origin/explore/cifar10dvs-optimization` at `7e2883b1`: verified LR 0.002 trial 56.28% (−2.50 pp), registered AdamW stem decay 0.02. Retains the original spatial stem.
- PC3 `origin/explore/cifar10dvs-input` at `b2547b2e`: registered recording-coherent ±10-degree rotation; original spatial stem and optimizer. No completed result published at inspection.
- Neither track duplicates the registered PC1 configuration. Fetch and review both branches between jobs. Combination and seed-42 confirmation are pending evidence and belong to PC1.

## Round 1 evidence and next step

The delayed-pooling run finished 40/40 epochs in 696.41 seconds. At epoch 40 (index 39), validation accuracy was 55.722225%, CE 1.391060, online augmented training accuracy 72.861111%, CE 0.745008, and parameter count 1,139,640. The score is −3.06 pp against the matched control and −3.17 pp against the 60-epoch prior best. The saved metrics and both checkpoint hashes were verified. The original pooled stem remains the strongest supported architecture. The next spatial hypothesis is pixel unshuffle, preserving offset information without an early maximum operation.

After fetching PC2 `e1124861` and PC3 `d4410ce0`, their respective best published results are 59.72% (stem-only AdamW decay 0.02) and 59.00% (±10% isotropic scaling). Both improve validation CE at the same seed/budget. The other completed trials were weaker. A combination of these two settings with the original pooled stem is registered in the [separate combination study](../cifar10dvs_search_combined_v1/TRACK_PLAN.md) and will run before the next architecture trial. Both contributing configs and environment hashes match the published receipts when original line endings are reconstructed. Checkpoints and raw metrics from PC2 and PC3 remain on their respective PCs.

## Round 2 registration

The first [combination receipt](../cifar10dvs_search_combined_v1/adamw002_scale10/DTH_SE_adLIF/CIFAR10DVS/seed_123/COMBINED_SEARCH_RESULT.json) reached 58.28%, below both individual contributors. PC2 `272e34bc` and PC3 `90fb1e27` confirm the strongest individual results remain 59.72% and 59.00%. Newly registered PC2 label smoothing and PC3 causal occupancy change only their assigned families; neither duplicates this spatial candidate. The original optimizer, augmentation, recurrent model, and budget are restored for `space_to_depth`; only spatial processing changes. Expect 11–14 minutes from the preceding local runs. GPU available, 180.5 GB free, no other Python training process at preflight.

## Round 2 outcome and round 3 registration

Pixel unshuffle completed 40/40 epochs in 703.41 seconds. Selected epoch 34 (index 33), validation 57.50%, CE 1.314568, online training accuracy 72.958332%, CE 0.749833, 1,140,504 parameters. The difference is −1.28 pp versus the matched reference and −1.39 pp versus the prior 60-epoch best. Both checkpoints and raw history were locally verified. It outperformed delayed pooling while remaining below the pooled reference. Next, `large_kernel` directly expands the receptive field using two 5x5 kernels with the original strides and max pool; the 2,048 DTH features and all non-spatial settings remain matched. Preflight passed. Estimated 12–15 minutes.

Fetched PC2 at `25a93d57`. Its ten completed trials conclude that the top 40-epoch configuration is stem-only AdamW decay 0.02 and train-only label smoothing 0.05, 59.78% with ordinary validation CE 1.2252; one additional correct record over AdamW alone, still exploratory. PC2 proposed independent confirmation by PC1. PC3 remains at `90fb1e27`, best 59.00% and causal occupancy in progress. No peer variant duplicates the 5x5 stem. Register confirmation of promising evidence after the spatial trial and the next peer fetch.

## Round 3 outcome

The 5x5 stem completed 40/40 epochs in 686.94 seconds, selected epoch 38 (index 37), validation accuracy 57.055557%, CE 1.376502, online augmented training accuracy 77.055556%, CE 0.639329, 1,148,344 parameters. The difference is −1.72 pp from the matched reference and −1.83 pp from the 60-epoch prior best. The original pooled stem remains the strongest supported architecture. The next coordinator job is the [frozen seed-42 PC2 confirmation](../cifar10dvs_search_combined_v1/TRACK_PLAN.md), followed by the remaining learned spatial reduction hypothesis. PC3 at `9abc62dd` completed causal occupancy at 57.28%, retained its 59.00% scale10 leader, and is correcting a Mixup startup failure. No duplicate configuration.

## Round 4 registration

The [seed-42 confirmation](../cifar10dvs_search_combined_v1/pc2_adamw002_ls005_confirmation/DTH_SE_adLIF/CIFAR10DVS/seed_42/CONFIRMATION_RESULT.json) reached 56.89% (+1.33 pp vs matched seed-42 control); the two-seed mean of the frozen PC2 recipe is 58.33% vs 57.17% matched control. PC3 at `0a4113e8` improved its leader to 59.39% with recording Mixup 0.2 and registered 0.1. No peer variant duplicates the learned spatial reduction. `learned_pool` replaces terminal max pooling with a learned depthwise 3x3 stride-2 convolution and ReLU, preserving the original first and second convolution, 2,048 DTH features, and all non-spatial settings. Preflight passed on RTX 4090, no active Python job, 180.43 GB free. Estimated 11–14 minutes.

## Round 4 outcome

Learned pooling completed 40/40 epochs in 684.68 seconds. Selected epoch 38 (index 37), validation accuracy 56.055558%, CE 1.330694, online augmented training accuracy 72.611111%, CE 0.766760, 1,139,928 parameters. Gain −2.72 pp versus matched reference and −2.83 pp versus prior best. The four newly tested stems all performed below the original pooled control. PC3 at `6772a52e` published 59.78% using recording Mixup 0.1, tying the PC2 label-smoothing leader, and registered a lighter dose. The second cross-track combination uses PC2's separately verified stem AdamW recipe and PC3's Mixup 0.1, with the original pooled stem. [Combination registration](../cifar10dvs_search_combined_v1/TRACK_PLAN.md).

The second combination exceeded the target at **60.33%**, 40 epochs, seed 123. [Verified combination result](../cifar10dvs_search_combined_v1/adamw002_mixup01/DTH_SE_adLIF/CIFAR10DVS/seed_123/COMBINED_SEARCH_RESULT.json). The original pooled stem remains the strongest supported architecture. The seed-42 confirmation is registered and ready; further search continues based on this evidence and peer results.

## Execution

Initial preflight verified the original cache manifest and frame hash, checkpoint/history identity of the matched reference, inherited baseline and resolved configuration. RTX 4090, 24 GB, approximately 180 GB free on the results drive and no active Python training at inspection. Expected first runtime 15–25 minutes, refined from observed progress. Raw logs remain local under the candidate root. Preserve the same checkpoint and source revision for resume.

```powershell
.\.venv\Scripts\python.exe -m scripts.run_cifar10dvs_spatial_search --variant delayed_pool --check-only --register
.\.venv\Scripts\python.exe -m scripts.run_cifar10dvs_spatial_search --variant delayed_pool
```
