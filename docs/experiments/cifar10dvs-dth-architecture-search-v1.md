# DTH architecture search on CIFAR10-DVS

The 20-bin pilot reached 77.61% validation accuracy with seed 35023. The 10-bin control reached 75.33%. The follow-up search aims for strictly above 85% mean validation accuracy on three fresh seeds. [Pilot evidence](../../results/experiments/cifar10dvs_dth_followup_v1/twenty_bins/DTH_SE_adLIF/CIFAR10DVS/seed_35023/stages/300/RESULT.json) · [Registration](../../config/studies/cifar10dvs_dth_arch_search_v1.yaml)

The first reference adapts the 48×48 spiking VGG configuration in *Rethinking the Dynamics of Spiking Neural Networks*. It uses eight contiguous equal-event bins over the whole recording, trainable initial membrane potentials and temporal gains, per-frame label-smoothed CE, SGD and a 200-epoch cosine schedule. It uses our split, direct spatial binning, average pooling, a local surrogate and a linear readout. The published 87.80% uses a 90/10 split and a different implementation. [NeurIPS paper, Table 2 and Appendix A.8](https://proceedings.neurips.cc/paper_files/paper/2024/file/a867a94a427bacbe3f4de16c7ac10ba8-Paper-Conference.pdf) · [Reference configuration](https://github.com/StephenTaylor1998/IMP-SNN/blob/db05f3e44a203c8edbf6369a85bab82729fe844b/experiment/configs/cifar10dvs-48x48/cifar10dvs-48_t8_imp_tet-s.py)

The first DTH candidate replaces the linear readout with two recurrent DTH layers. Further candidates vary augmentation, log-count inputs, optimizer or features. The hybrid trial weights DTH logits by 0.75 and linear logits by 0.25. Its result has a separate identity. Each candidate starts with fresh weights. Screen on seed 36007. Any frozen confirmation uses seeds 37003, 38011 and 39019. The same 7,200 training and 1,800 validation records are used throughout. The held-out 1,000 recordings are excluded from training, cache preparation and evaluation.

Run from the project root using the repository environment. Preparation decodes the original verified archive once and preserves the prior 10- and 20-bin caches. The new cache lives under `data/CIFAR10DVS/dth48_equal_events8_v1/`.

```powershell
.\.venv\Scripts\python.exe -m scripts.cifar10dvs_dth_arch_search.data
.\.venv\Scripts\python.exe -m scripts.cifar10dvs_dth_arch_search.run --trials imp_reference imp_dth --check-only
.\.venv\Scripts\python.exe -m scripts.cifar10dvs_dth_arch_search.run --search
```

Run configs, per-epoch metrics, checkpoints and timing are in `results/experiments/cifar10dvs_dth_arch_search_v1/`. Each run preserves its last completed epoch and best validation checkpoint. The search confirms pure DTH candidates that clear 85% in screening, continues screening afterward, and confirms the two highest-scoring pure DTH candidates when the initial screen is complete. `RANKING.json` is updated as evidence becomes available. Repeat the same command to resume. The registered cutoff is Saturday, 26 December 2026 at 07:00 Tehran time. For this task, the researcher authorized the agent to execute, monitor and iterate the study until the cutoff. The authorization is specific to this search.

A second search uses an event-volume ResNet-18 with random initial weights. It trains on the same recordings as the spiking reference and uses no external pretraining. The stronger teacher is frozen at its validation-selected checkpoint. Its probabilities on augmented training inputs inform the objective of fresh DTH students. Each student retains ordinary DTH inference. The second search uses the highest-scoring pure DTH configuration from the first search and preserves the exact teacher checkpoint hash and input identity. Single-seed scores are screening evidence. The best student is repeated on the registered confirmation seeds. [Distillation registration](../../config/studies/cifar10dvs_dth_distillation_v1.yaml)

Some student trials also replace EventMix with teacher-guided spatial patches. A relevance magnitude map from training input gradients times event counts sets the donor patch location and the label weights. The spatial packing variants translate two estimated object regions toward opposite sides before combining their count maps. Each spatial transformation spans all time bins and both polarities. These variants follow the idea of using task relevance to guide event augmentation. [EventRPG](https://openreview.net/pdf?id=i7LCsDMcZ4)

```powershell
.\.venv\Scripts\python.exe -m scripts.cifar10dvs_dth_arch_search.distill
```

A separate transfer-learning study pairs an ImageNet-1K ResNet-18 with the recurrent DTH head. It compares pinned public backbone initialization with scratch controls and varies temporal grouping, input size and training settings. The 8-bin and 20-bin caches are recorded for their respective trials. These hybrid encoder runs use external pretraining and have their own results root. Timing for trials sharing the GPU is descriptive. [Weight source](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html) · [Visual transfer registration](../../config/studies/cifar10dvs_dth_visual_transfer_v1.yaml)

```powershell
.\.venv\Scripts\python.exe -m scripts.cifar10dvs_dth_arch_search.visual_transfer
```

After the registered screens, local refinement alternates between the spiking and visual encoder families. It starts from each family's highest validation-scoring DTH recipe and prioritizes membrane timescale, adaptation timescale and target firing rate before exploring other neighboring settings. The search confirms a new family best above 85% on the three fresh seeds and continues screening until the same cutoff. Each proposal is saved before training under `results/experiments/cifar10dvs_dth_refinement_v1/plans/`.

```powershell
.\.venv\Scripts\python.exe -m scripts.cifar10dvs_dth_arch_search.refine
```

A shorter diagnostic freezes a ConvNeXt-Tiny encoder initialized on ImageNet-1K. It encodes four temporal groups from the verified 20-bin cache. The encoder sees four fixed views of the training recordings and one ordinary view of each validation recording. A fresh DTH head and a linear probe use the same features. The probe results are tracked alongside the fine-tuned encoder variants, with a separate cache and result identity. [ConvNeXt checkpoint](https://docs.pytorch.org/vision/main/models/generated/torchvision.models.convnext_tiny.html)

```powershell
.\.venv\Scripts\python.exe -m scripts.cifar10dvs_dth_arch_search.frozen_features
```

A separate 20-bin branch reuses the 77.61% pilot checkpoint as a frozen teacher for training augmentation. All students use fresh weights and the pilot's encoder and recurrent DTH layers. The screen varies relevance-guided spatial packing, supervised loss and whether the teacher also supplies logits. Ordinary validation uses the unaugmented input and the student alone. The fixed 20-bin cache and teacher snapshot are authenticated before execution.

```powershell
.\.venv\Scripts\python.exe -m scripts.cifar10dvs_dth_arch_search.twenty_saliency
```

A lower-cost 20-bin branch precomputes the frozen teacher's relevance maps on the training recordings. Each sampled crop and flip is applied to the counts and their map together. The screen compares a delayed packing schedule, lighter mixing, a recipe without packing, and shorter DTH membrane timescales. Validation and clean training measurements use the same ordinary inputs as before.

```powershell
.\.venv\Scripts\python.exe -m scripts.cifar10dvs_dth_arch_search.cached_saliency --prepare
.\.venv\Scripts\python.exe -m scripts.cifar10dvs_dth_arch_search.cached_saliency
```

All four cached-saliency screens finished. The best reached 75.56% on the screening seed. Confirmation of that recipe was paused at epoch 3 to give the higher-scoring ConvNeXt branch GPU time. The saved checkpoint includes the optimizer state. [Cached-saliency ranking](../../results/experiments/cifar10dvs_dth_cached_saliency_v1/RANKING.json) · [Pause record](../../results/experiments/cifar10dvs_dth_cached_saliency_v1/cached_light_pack/CIFAR10DVS/seed_37003/PAUSE.json)

A later visual transfer branch fine-tunes the ImageNet-initialized ConvNeXt-Tiny encoder jointly with a fresh DTH head. It compares eight steps, a 20-bin input grouped into five steps, and a shorter membrane-timescale variant with frame-wise CE. This follows the observed advantage of fine-tuning the ResNet encoder over freezing it. [ConvNeXt checkpoint](https://docs.pytorch.org/vision/main/models/generated/torchvision.models.convnext_tiny.html)

```powershell
.\.venv\Scripts\python.exe -m scripts.cifar10dvs_dth_arch_search.convnext_transfer
```

The eight-step ConvNeXt-Tiny trial reached 82.22% validation on the screening seed. The follow-up combines this recipe with 96×96 event maps and the within-animal loss. The encoder still receives inputs at 128×128. This combined trial tests whether the changes that helped the ResNet study transfer to ConvNeXt. [ConvNeXt screening receipt](../../results/experiments/cifar10dvs_dth_convnext_transfer_v1/convnext_eight/CIFAR10DVS/seed_36007/RESULT.json)

```powershell
.\.venv\Scripts\python.exe -m scripts.cifar10dvs_dth_arch_search.convnext_detail
```

After the registered ConvNeXt screens, the confirmation command selects the highest completed screen and reuses its exact configuration on the registered seeds. The chosen recipe and source receipt are frozen in a confirmation plan.

```powershell
.\.venv\Scripts\python.exe -m scripts.cifar10dvs_dth_arch_search.convnext_confirmation
```

The completed ConvNeXt temporal recipe reached 83.33% on the screening seed and 84.07% ± 0.36 percentage points across three fresh seeds. It used frame-wise CE, a lower learning rate, and DTH membrane timescales scaled by 0.6. A separate screen retains those settings and uses 96×96 event maps at the same encoder input size. The fixed four-model ConvNeXt ensemble reached 85.06%. Adding the 96×96 temporal model produced 85.44%. Adding its independently trained weight-averaged counterpart produced 85.89% (1,546 of 1,800). Each ensemble uses equal-weight logits in one common-split validation evaluation. Averaging the original four-model ensemble with two ResNet families gave 84.17%. [Three-seed confirmation](../../results/experiments/cifar10dvs_dth_convnext_transfer_v1/CONFIRMATION_convnext_eight_temporal.json) · [Six-model ensemble](../../results/experiments/cifar10dvs_dth_ensemble_audit_v1/VALIDATION_CONVNEXT_6.json)

```powershell
.\.venv\Scripts\python.exe -m scripts.cifar10dvs_dth_arch_search.convnext_temporal_detail
.\.venv\Scripts\python.exe -m scripts.cifar10dvs_dth_arch_search.ensemble_audit
.\.venv\Scripts\python.exe -m scripts.cifar10dvs_dth_arch_search.ensemble_extension --include-ema
```

The 96×96 temporal recipe reached 84.78% on the screening seed. The next recipe preserves that configuration and averages each floating-point model weight and running buffer after every optimizer step using decay 0.995. Integer buffers are copied from the trained model. Optimization uses the live weights. Validation and checkpoint selection use the averaged weights. [96×96 temporal receipt](../../results/experiments/cifar10dvs_dth_convnext_temporal_detail_v1/convnext_eight_temporal96/CIFAR10DVS/seed_36007/RESULT.json)

```powershell
.\.venv\Scripts\python.exe -m scripts.cifar10dvs_dth_arch_search.convnext_ema
```

A short continuation starts from the exact selected temporal 96×96 checkpoint at epoch 136. After reproducing its validation score, it trains for 30 epochs with a new AdamW optimizer, an initial learning rate of 0.00003, cosine decay, and weight averaging at decay 0.99. This is a one-seed continuation on the same split.

```powershell
.\.venv\Scripts\python.exe -m scripts.cifar10dvs_dth_arch_search.convnext_continuation
```

A replay of the leading two transfer checkpoints reproduced the saved validation counts. Errors were concentrated in the six animal classes. The spatial-detail branch screens 64×64 event-count bins with the same eight-step temporal representation and adds a within-animal loss for a separate pair of trials. Cache preparation again processes only the sealed training and validation cohort. [Class-level replay](../../results/experiments/cifar10dvs_dth_visual_transfer_v1/transfer_eight/CIFAR10DVS/seed_36007/VALIDATION_CLASS_BREAKDOWN.json)

```powershell
.\.venv\Scripts\python.exe -m scripts.cifar10dvs_dth_arch_search.spatial_detail --prepare
.\.venv\Scripts\python.exe -m scripts.cifar10dvs_dth_arch_search.spatial_detail
```

The 64×64 screen reached 79.44% with ordinary CE and 80.67% with the within-animal loss. The matched 48×48 screen with that loss reached 78.50%. The confirmation command reuses the winning screen's exact recipe on the three registered fresh seeds. [Spatial screen ranking](../../results/experiments/cifar10dvs_dth_spatial_detail_v1/RANKING.json)

```powershell
.\.venv\Scripts\python.exe -m scripts.cifar10dvs_dth_arch_search.spatial_confirmation
```

The higher-resolution follow-up keeps the within-animal loss and eight equal-event bins. It increases the count-map resolution to 96×96 while keeping the encoder input at 96×96. A second recipe uses 128×128 for both. The new caches contain only the registered training and validation cohort. A screen above 85% triggers the same three-seed confirmation.

```powershell
.\.venv\Scripts\python.exe -m scripts.cifar10dvs_dth_arch_search.fine_resolution --prepare
.\.venv\Scripts\python.exe -m scripts.cifar10dvs_dth_arch_search.fine_resolution
```

A temporal-context screen keeps the local polarity counts and replaces the third input channel with event density from either the whole recording or the elapsed groups. This checks whether added shape information helps the ResNet-18 with DTH at four or eight steps. The whole-recording view is an offline classification setting. Compare each recipe against its matched four- or eight-step transfer screen with the same split, seed and initialization source.

```powershell
.\.venv\Scripts\python.exe -m scripts.cifar10dvs_dth_arch_search.temporal_context
```

A checkpoint-averaging diagnostic replayed the two selected weights and interpolated them with their own final weights at 25%, 50%, and 75% final-weight contribution. The wider-input trial improved from 77.17% to 77.56% at 25%. The eight-step leader remained best at 78.72% using its selected checkpoint. These are exploratory scores from the same validation split and screening seed. [Eight-step replay](../../results/experiments/cifar10dvs_dth_checkpoint_average_v1/transfer_eight/CIFAR10DVS/seed_36007/VALIDATION_AVERAGE.json) · [Wider-input replay](../../results/experiments/cifar10dvs_dth_checkpoint_average_v1/transfer_wider_input/CIFAR10DVS/seed_36007/VALIDATION_AVERAGE.json)

Equal-weight averaging of the three fine-tuned eight-step DTH models' logits reached 81.11% on the common validation set. This is one ensemble evaluation. The ensemble supplies soft labels for a separate distillation screen on training inputs. Each student starts with fresh weights and uses the spiking encoder and recurrent DTH head from `imp_dth_augmented`. Student validation uses the student alone. [Ensemble replay](../../results/experiments/cifar10dvs_dth_transfer_distill_v1/ENSEMBLE_VALIDATION.json)

```powershell
.\.venv\Scripts\python.exe -m scripts.cifar10dvs_dth_arch_search.transfer_distill
```

The search stopped at 07:00 Tehran time on 26 December 2026. The closeout verifies 59 screening results, eight three-seed confirmations and five resumable checkpoints from unfinished runs. The best individual configuration remained below the three-seed target. The highest exploratory ensemble reached 85.89% validation. The held-out test set was excluded from training, selection and evaluation. [Verified results](../../results/experiments/cifar10dvs_dth_arch_search_v1/SEARCH_RESULTS.md) · [Closeout evidence](../../results/experiments/cifar10dvs_dth_arch_search_v1/CLOSEOUT.json)
