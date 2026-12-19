# PC3 CIFAR10-DVS input search

## Contract and reference

- Task-specific user authorization (2026-12-19, PC3 input-representation instructions) covers autonomous training, validation, analysis, monitoring, resume, and publishing code and compact evidence to `explore/cifar10dvs-input`. The repository-wide execution policy is unchanged.
- Seed 123; fixed split seed 42, sealed 7,200 training and 1,800 validation records. The test records are excluded from training, selection, and augmentation. All candidates start from fresh weights and optimizer, with the original 40-epoch budget unless explicitly registered otherwise.
- Common control: [matched config](../cifar10dvs_dth_channel_dropout_v1/DTH_SE_adLIF/CIFAR10DVS/seed_123/FULL_RUN_CONFIG.json), [receipt](../cifar10dvs_dth_channel_dropout_v1/DTH_SE_adLIF/CIFAR10DVS/seed_123/SPATIAL_SHIFT_RESULT.json), 58.777779% validation accuracy, epoch index 39, CE 1.327587. The receipt and configuration were authenticated; its raw checkpoints and history are absent on this PC. Best prior result: [60-epoch LR refinement](../cifar10dvs_dth_pooled_refinement_v1/late_lr_drop_60/DTH_SE_adLIF/CIFAR10DVS/seed_123/SPATIAL_SHIFT_RESULT.json), 58.888888%, epoch index 54.
- Original packed binary cache exists and passes full frame and manifest hash verification (manifest SHA-256 `76ae18d8630a4b2abc13aaeef27fc7cd247749b72ada1c7a2cb4577ee53557b4`). Raw `data/CIFAR10DVS/CIFAR10DVS.zip` and `data/CIFAR10DVS/event_counts_v1/COUNT_MANIFEST.json` / `frames.npy` are absent. Start with binary-cache transformations; no new cache is required.
- Reviewed [v05 roadmap](../../../manuscript/drafts/v05/roadmap.md) and prior configurations: original dropout, spatial shifts (2/4 px), temporal shift, event counts, width/weight decay, flip/Cutout, convolutional screen, channel-dropout confirmation, pooled refinements and architecture screen. Two-pixel shift improved several models; flips alone and flip/Cutout were unfavorable. Affine geometry is a distinct hypothesis, preserving identical geometry across every timestep and polarity.
- Initial remote fetch found no PC1/PC2 search branches yet. PC3 owns input changes only. Fetch and check published plans/results before each subsequent candidate; no cross-track combinations or second-seed confirmation here.

## Candidate register

| Candidate | Status | Scientific configuration | Validation accuracy | Rationale |
|---|---|---|---:|---|
| rotate10 | Completed and verified | [Full resolved config](rotate10/DTH_SE_adLIF/CIFAR10DVS/seed_123/FULL_RUN_CONFIG.json), `c01815f345b1f0073762a7d4afbb8061e36c3b32d71281743c78cfa7c15e1cd0` | 57.50% (−1.28 pp) | Uniform ±10° rotation about image center, shared across recording, nearest sampling, zero-fill, matched two-pixel shift draws. |
| scale10 | Completed and verified | [Full resolved config](scale10/DTH_SE_adLIF/CIFAR10DVS/seed_123/FULL_RUN_CONFIG.json), `51b01ba307bfd1e09babd30c2ff2bfbd6a82088bd20c3baada97f56d46b2caf6` | **59.00% (+0.22 pp)** | Modest size variation distinct from flip/Cutout; test independently after rotate10 weakened accuracy. |
| scale20 | Completed and verified | [Full resolved config](scale20/DTH_SE_adLIF/CIFAR10DVS/seed_123/FULL_RUN_CONFIG.json), `56a19000475bf93305bef7bb99e278e5d0da919ae38f460315c025dc83c5b563` | 58.33% (−0.44 pp) | Double scale range to 0.8–1.2 with original translation, without rotation. Test dose after scale10 improved both validation accuracy and CE. |
| rotate_scale10 | Deferred | Both affine transforms, original shift | Pending | Rotation alone reduced accuracy; reconsider only if further evidence supports an interaction. |
| surface50 | Preflight passed; pending execution | [Full resolved config](surface50/DTH_SE_adLIF/CIFAR10DVS/seed_123/FULL_RUN_CONFIG.json), `2f9455cbfcddc2e587f58ff8c6a4ba14d163357418a9852aa2d995361b417357` | Pending | Causal occupancy surface (half-life one bin), same 48 steps/shape and original training-only two-pixel shift. |

The first candidate's zero-rotation/unit-scale translation parity and temporal coherence were verified on synthetic binary frames. Preflight compared all resolved settings to the authenticated matched control, verified the local packed cache, and scanned historical CIFAR10-DVS configurations for duplicate scientific identities. CUDA 12.4 PyTorch 2.6.0 on RTX 4090 is available; no Python training process was active at initial inspection, with approximately 246 GB free on the results drive. A recent local 40-epoch architecture trial took about 15 minutes by timestamps, so estimate 15–25 minutes for the first candidate and refine once epochs start. Other GPU desktop/game activity was observed.

## Round 1 evidence (2026-12-19)

`rotate10` completed 40/40 epochs in 1011.67 seconds (16.86 min). Best checkpoint selected at epoch index 35 (36th epoch), validation accuracy 57.50%, CE 1.299436, augmented training accuracy 69.305557%, CE 0.858305, 1,139,640 parameters. Difference from the common control is −1.277781 pp and from the best prior 60-epoch LR refinement −1.388890 pp. The same-epoch training row in the raw CSV is authoritative; the auto-written summary gives 68.39% and CE 0.874423 from its callback snapshot. Lower training accuracy/CE behavior and reduced validation accuracy do not support adding rotation to the coordinator's combination presently. [Verified receipt](rotate10/DTH_SE_adLIF/CIFAR10DVS/seed_123/SPATIAL_SHIFT_RESULT.json) includes raw history and checkpoint SHA-256 hashes. The local raw artifacts were verified and retained. The candidate is the best PC3 result so far, below both earlier controls.

Fetched PC2's published plans/results at `cb6210ce`: Adam LR 0.002, AdamW stem-only decay 0.02 and planned decay 0.04, all using original two-pixel spatial shifts. No duplicate preprocessing recipe. PC1's branch was still absent at this fetch. PC2's 59.72% result is available for PC1's independently coordinated combination, with the PC3 optimizer still fixed at the common reference. Proceed with `scale10`, estimated 17 minutes, to isolate scale variation from rotation.

## Round 2 evidence (2026-12-19)

`scale10` completed 40/40 epochs in 1008.13 seconds (16.80 min). Best checkpoint selected at epoch index 39 (40th epoch), validation accuracy 59.00%, CE 1.239325, augmented training accuracy 72.763890%, CE 0.758716, 1,139,640 parameters. Difference from the common control is +0.222218 pp and from the best prior 60-epoch LR refinement +0.111109 pp. [Verified receipt](scale10/DTH_SE_adLIF/CIFAR10DVS/seed_123/SPATIAL_SHIFT_RESULT.json) includes raw history and checkpoint SHA-256 hashes. The CSV's selected training epoch row gives the stated values; the callback-written summary lists 72.49% and CE 0.761597. Use the CSV for selection-aligned metrics. The decrease in validation CE and modest accuracy increase motivate a larger scale range; this is exploratory single-seed evidence. Scale10 is the strongest PC3 recipe so far and a concrete candidate for PC1 to consider combining with other tracks after the dose trial. The trial uses recording-coherent inverse nearest-neighbor sampling with uniform 0.9–1.1 isotropic scale around the 32x32 image center, zero-fill, and original two-pixel shifts drawn from the existing per-index/per-epoch seeded RNG; only training is augmented, validation remains the original binary encoding.

Fetched `origin/explore/cifar10dvs-spatial` at `9fe449ac`, delayed spatial pooling with original two-pixel shift, and `origin/explore/cifar10dvs-optimization` at `e1124861`, including the stem-only AdamW 0.04 and 0.02 + late-decay trials. The registered scientific configurations and hypothesis families differ from scale20; no duplicate. Runtime estimate remains approximately 17 minutes. Keep the two completed candidate source fingerprints and original receipts unchanged; the launcher now permits verifying completed candidates after registering new variants.

## Round 3 evidence (2026-12-19)

`scale20` completed 40/40 epochs in 1016.75 seconds (16.95 min). Best checkpoint selected at epoch index 35 (36th epoch), validation accuracy 58.33%, CE 1.231627, augmented training accuracy 66.236109%, CE 0.938113, 1,139,640 parameters. Difference from the common control is −0.444448 pp and from the best prior 60-epoch LR refinement −0.555557 pp. [Verified receipt](scale20/DTH_SE_adLIF/CIFAR10DVS/seed_123/SPATIAL_SHIFT_RESULT.json) includes raw history and checkpoint SHA-256 hashes. The CSV's selected training epoch row gives the stated values; the callback-written summary lists 66.04% and CE 0.950143. A stronger dose of scaling lowered accuracy despite a slightly lower CE. Retain `scale10` as the best PC3 recipe; do not combine with rotation at this point.

Next change the representation itself. `surface50` uses the existing sealed binary cache, with `s[0] = x[0]` and `s[t] = max(x[t], 0.5 * s[t-1])` for each of the 2,048 polarity/pixel features. Thus every occupied bin resets its own value to 1 and empty bins decay causally, without future information, count fitting, new cache or changed split. Ordinary training and validation use this deterministic representation; only training receives the original two-pixel shift. It is distinct from the earlier log-count and temporal-shift studies. Synthetic checks verified causal decay, reset, channel independence and input immutability. The shape, recording order, labels and masks remain the same. Estimated runtime 17–20 minutes. The test split is still inaccessible through the study dataset.

Fetched PC1 at `063e8a71` and PC2 at `d22979af`. PC1 registered the 59.00% scale10 recipe with PC2's 59.72% stem-only AdamW as its separate combination, with the original pooled stem. PC2 registered lighter stem decay after the late-drop trial. No duplicate temporal-surface configuration in either track. PC1's combination uses different settings and remains PC1-owned.

## Launch and follow-up

```powershell
.\.ven\Scripts\python.exe -m scripts.run_cifar10dvs_input_search --variant rotate10 --check-only
.\.ven\Scripts\python.exe -m scripts.run_cifar10dvs_input_search --variant rotate10
.\.ven\Scripts\python.exe -m scripts.run_cifar10dvs_input_search --variant scale10 --check-only
.\.ven\Scripts\python.exe -m scripts.run_cifar10dvs_input_search --variant scale10
.\.ven\Scripts\python.exe -m scripts.run_cifar10dvs_input_search --variant scale20 --check-only
.\.ven\Scripts\python.exe -m scripts.run_cifar10dvs_input_search --variant scale20
.\.ven\Scripts\python.exe -m scripts.run_cifar10dvs_input_search --variant surface50 --check-only
.\.ven\Scripts\python.exe -m scripts.run_cifar10dvs_input_search --variant surface50
```

The run's own last checkpoint is the sole resume source. Track runtime under the candidate root and preserve raw logs/checkpoints locally. After each completion, authenticate selection and publish the compact config/receipt/environment/summary and updated candidate register. The search target is strictly above 60% ordinary validation accuracy; keep iterating after exceeding it. All seed-123 findings are exploratory.
