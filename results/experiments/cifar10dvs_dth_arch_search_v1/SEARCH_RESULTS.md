# DTH validation search results

Registered cutoff 2026-12-26T07:00:00+03:30. The held-out test set was excluded.

## Three-seed confirmation

| Recipe | Model | Validation | Clean training | Above 85% |
|---|---|---:|---:|---:|
| convnext_eight_temporal | DTH with ImageNet initialization | 84.07% ± 0.36 pp | 100.00% | No |
| detail64_fine | DTH with ImageNet initialization | 79.30% ± 0.38 pp | 100.00% | No |
| context8_recording | DTH with ImageNet initialization | 79.15% ± 1.04 pp | 100.00% | No |
| transfer_eight | DTH with ImageNet initialization | 79.06% ± 1.08 pp | 100.00% | No |
| context8_cumulative | DTH with ImageNet initialization | 78.63% ± 0.43 pp | 100.00% | No |
| transfer_twenty_four | DTH with ImageNet initialization | 77.39% ± 1.38 pp | 100.00% | No |
| frozen_dth_high_dropout | ImageNet frozen features, dth | 64.35% ± 0.32 pp | 87.03% | No |
| frozen_dth_high_mix | ImageNet frozen features, dth | 64.09% ± 0.81 pp | 89.80% | No |

## Fixed ensemble validation

Each row is one exploratory ConvNeXt/DTH ensemble evaluation with equal-weight logits.

| Members | Correct | Validation | Evidence |
|---:|---:|---:|---|
| 6 | 1546/1800 | 85.89% | [Receipt](../cifar10dvs_dth_ensemble_audit_v1/VALIDATION_CONVNEXT_6.json) |
| 5 | 1538/1800 | 85.44% | [Receipt](../cifar10dvs_dth_ensemble_audit_v1/VALIDATION_CONVNEXT_5.json) |
| 4 | 1531/1800 | 85.06% | [Receipt](../cifar10dvs_dth_ensemble_audit_v1/VALIDATION_ENSEMBLE.json) |

## One-seed screening

| Recipe | Model | Validation | Clean training |
|---|---|---:|---:|
| convnext_eight_temporal96 | DTH with ImageNet initialization | 84.78% | 100.00% |
| convnext_eight_temporal96_ema | DTH with ImageNet initialization | 84.61% | 100.00% |
| convnext_eight_temporal96_continued | DTH weights-only continuation | 84.28% | 100.00% |
| convnext_eight_temporal | DTH with ImageNet initialization | 83.33% | 100.00% |
| convnext_detail96_fine | DTH with ImageNet initialization | 82.78% | 100.00% |
| convnext_eight | DTH with ImageNet initialization | 82.22% | 100.00% |
| detail128_fine | DTH with ImageNet initialization | 80.83% | 100.00% |
| detail64_fine | DTH with ImageNet initialization | 80.67% | 100.00% |
| convnext_twenty_five | DTH with ImageNet initialization | 79.94% | 100.00% |
| detail64 | DTH with ImageNet initialization | 79.44% | 100.00% |
| detail96_fine | DTH with ImageNet initialization | 79.44% | 100.00% |
| visual_transfer_004 | DTH with ImageNet initialization | 79.33% | 100.00% |
| transfer_distilled | DTH with frozen-teacher distillation | 79.22% | 99.99% |
| visual_transfer_008 | DTH with ImageNet initialization | 78.89% | 100.00% |
| context8_cumulative | DTH with ImageNet initialization | 78.83% | 100.00% |
| transfer_eight | DTH with ImageNet initialization | 78.72% | 100.00% |
| distill_20 | DTH with frozen-teacher distillation | 78.67% | 100.00% |
| visual_transfer_002 | DTH with ImageNet initialization | 78.67% | 100.00% |
| context8_recording | DTH with ImageNet initialization | 78.61% | 100.00% |
| volume_teacher | teacher | 78.56% | 100.00% |
| detail48_fine | DTH with ImageNet initialization | 78.50% | 100.00% |
| spiking_scratch_007 | dth | 78.50% | 100.00% |
| distill_40 | DTH with frozen-teacher distillation | 78.28% | 99.96% |
| visual_transfer_006 | DTH with ImageNet initialization | 78.11% | 100.00% |
| distill_60 | DTH with frozen-teacher distillation | 77.94% | 99.97% |
| spiking_scratch_005 | dth | 77.72% | 100.00% |
| context4_recording | DTH with ImageNet initialization | 77.61% | 100.00% |
| transfer_twenty_four | DTH with ImageNet initialization | 77.56% | 100.00% |
| spiking_scratch_001 | dth | 77.50% | 99.99% |
| transfer_wider_input | DTH with ImageNet initialization | 77.17% | 100.00% |
| imp_dth_augmented | dth | 76.78% | 100.00% |
| transfer_four | DTH with ImageNet initialization | 76.72% | 100.00% |
| transfer_strong_mix | DTH with ImageNet initialization | 76.11% | 100.00% |
| spiking_scratch_003 | dth | 76.00% | 99.96% |
| imp_dth_hybrid | hybrid | 75.94% | 100.00% |
| imp_dth_wide | dth | 75.94% | 100.00% |
| cached_light_pack | DTH with teacher-guided mixing | 75.56% | 100.00% |
| imp_dth_mean_ce | dth | 75.50% | 100.00% |
| cached_late_pack | DTH with teacher-guided mixing | 75.33% | 99.99% |
| imp_dth_high_decay | dth | 75.33% | 100.00% |
| imp_dth_high_mix | dth | 75.33% | 100.00% |
| transfer_tet | DTH with ImageNet initialization | 75.33% | 100.00% |
| imp_dth_sharp_surrogate | dth | 75.28% | 100.00% |
| imp_reference | linear | 75.28% | 100.00% |
| imp_dth_sqrt | dth | 75.22% | 100.00% |
| imp_dth_adamw | dth | 75.00% | 100.00% |
| cached_no_pack | DTH with teacher-guided mixing | 74.83% | 100.00% |
| cached_quick_membrane | DTH with teacher-guided mixing | 74.72% | 100.00% |
| transfer_gentle | DTH with ImageNet initialization | 74.39% | 100.00% |
| imp_dth_high_dropout | dth | 74.28% | 100.00% |
| imp_dth | dth | 73.50% | 100.00% |
| scratch_twenty_four | dth | 73.00% | 99.93% |
| scratch_four | dth | 72.89% | 99.99% |
| frozen_dth_high_mix | ImageNet frozen features, dth | 64.83% | 95.69% |
| frozen_dth_high_dropout | ImageNet frozen features, dth | 64.67% | 84.75% |
| frozen_dth | ImageNet frozen features, dth | 64.00% | 95.76% |
| frozen_dth_bare | ImageNet frozen features, dth | 62.33% | 84.83% |
| frozen_linear | ImageNet frozen features, linear | 62.28% | 68.57% |
| transfer_frozen | DTH with ImageNet initialization | 54.22% | 64.38% |
