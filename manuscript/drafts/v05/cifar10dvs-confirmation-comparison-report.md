# CIFAR10-DVS five-seed confirmation

27 December 2026

**AMT achieved the highest mean test accuracy at 85.06 ± 0.11%.** DTH had the highest mean validation accuracy at 85.33 ± 0.27%. All 35 training runs and 35 test evaluations were verified.

## Experimental setup

We evaluated seven recurrent spiking heads across five matched training seeds. The fixed split contained 7,200 training, 1,800 validation, and 1,000 test recordings. Each 65-epoch run used eight time steps and 96 × 96 event-count maps. All models started from a shared ConvNeXt-Tiny encoder pretrained on ImageNet and then adapted to CIFAR10-DVS with DTH. The recurrent heads started fresh.

We selected the recipes and checkpoints by validation performance. The test evaluation used ordinary inference without test-time augmentation. [Study protocol](../../../docs/experiments/cifar10dvs-five-seed-confirmation-v1.md)

## Accuracy across five seeds

| Model | Clean training (%) | Validation (%) | Test (%) |
|---|---:|---:|---:|
| SE-adLIF | 100.00 ± 0.00 | 85.01 ± 0.32 | 84.68 ± 0.48 |
| DTH | 100.00 ± 0.00 | **85.33 ± 0.27** | 84.80 ± 0.49 |
| LT-DTH | 100.00 ± 0.00 | 85.04 ± 0.33 | 84.52 ± 0.44 |
| MT | 100.00 ± 0.00 | 85.14 ± 0.25 | 84.80 ± 0.45 |
| MT-TC | 100.00 ± 0.00 | 84.74 ± 0.50 | 84.54 ± 0.92 |
| AMT | 100.00 ± 0.00 | 85.26 ± 0.23 | **85.06 ± 0.11** |
| SA-MT | 100.00 ± 0.00 | 85.04 ± 0.38 | 84.72 ± 0.65 |

Values are mean ± sample standard deviation. Clean training accuracy was measured without augmentation at the validation-selected checkpoints. [Per-seed results](../../../results/experiments/cifar10dvs_convnext_five_seed_confirmation_v1/SUMMARY.json)

## Interpretation

Six models averaged above 85% on validation, and AMT alone exceeded 85% on test. The results describe complete model recipes, which used model-specific training settings. The test split had been evaluated in earlier experiments. Independent confirmation requires previously unseen recordings.

<!-- pagebreak -->

# Comparison with published spiking models

SpikingResformer-S provides a transfer-learning reference at 84.8%. At AMT’s eight time steps, sliding PSN reported 85.30% and IMP + TET-S reported 87.80%.

| Method | Steps | Accuracy (%) (Δ paper) | Training or evaluation detail | Source |
|---|---:|---:|---|---|
| PLIF | 20 | 74.80 | Learnable membrane time constant | [ICCV 2021](https://openaccess.thecvf.com/content/ICCV2021/papers/Fang_Incorporating_Learnable_Membrane_Time_Constant_To_Enhance_Learning_of_Spiking_ICCV_2021_paper.pdf) |
| TET | 10 | 83.17 ± 0.15 | Spiking VGG with augmentation | [ICLR 2022](https://arxiv.org/pdf/2202.11946) |
| Spikformer | 16 | 80.90 | Spiking transformer with augmentation | [ICLR 2023](https://openreview.net/references/pdf?id=3vpCFLiah#page=9) |
| Sliding PSN | 8 / 10 | 85.30 / 85.90 | Parallel spiking neurons in a VGG-style network | [NeurIPS 2023](https://papers.nips.cc/paper_files/paper/2023/file/a834ac3dfdb90da54292c2c932c997cc-Paper-Conference.pdf#page=10) |
| QKFormer | 16 | 84.00 | Hierarchical spiking transformer | [NeurIPS 2024](https://papers.nips.cc/paper_files/paper/2024/file/179f5dcdeedc149443ebd3ba70811dbd-Paper-Conference.pdf#page=7) |
| SpikingResformer-S | 10 | 84.80 | ImageNet-pretrained spiking backbone, fine-tuned on CIFAR10-DVS | [CVPR 2024](https://openaccess.thecvf.com/content/CVPR2024/supplemental/Shi_SpikingResformer_Bridging_ResNet_CVPR_2024_supplemental.pdf#page=5) |
| EventRPG | 10 | 85.55 | Spike-VGG11 with saliency-guided augmentation | [ICLR 2024](https://proceedings.iclr.cc/paper_files/paper/2024/file/19dbb86f771ddbf9986cf0c9b1c61c17-Paper-Conference.pdf#page=8) |
| IMP + TET-S | 8 | 87.80 | Spiking VGG with learnable initial membrane potentials and label smoothing | [NeurIPS 2024](https://papers.neurips.cc/paper_files/paper/2024/file/a867a94a427bacbe3f4de16c7ac10ba8-Paper-Conference.pdf#page=8) |
| Max-Former | 16 | 84.20 | Max-pooling token mixing | [NeurIPS 2025](https://papers.nips.cc/paper_files/paper/2025/file/956834836f36dd07df7064ff42ca69f2-Paper-Conference.pdf#page=8) |
| SAFformer | 16 | 85.00 | Spiking transformer with active predictive filtering | [IJCAI 2026](https://ijcai.org/proceedings/2026/212) |
| I2E Transfer-II | — | 92.50 | Pretrained on synthetic CIFAR-10 events, then fine-tuned on CIFAR10-DVS | [AAAI 2026](https://ojs.aaai.org/index.php/AAAI/article/download/37179/41141#page=6) |
| TranSpikformer | — | 95.90 | Publisher-reported. Exact split and checkpoint rule unverified. | [KBS 2026](https://www.sciencedirect.com/science/article/abs/pii/S0950705126000018) |
| **AMT (this study)** | **8** | **85.06 ± 0.11 (+0.26 pp)** | Five-seed ordinary test mean with a transferred ConvNeXt-Tiny encoder | [This study](../../../results/experiments/cifar10dvs_convnext_five_seed_confirmation_v1/SUMMARY.md) |

Δ paper is the approximate difference between AMT’s test mean and SpikingResformer-S’s reported 84.8%, in percentage points. A dash indicates unverified time steps for the reported score.

The published values provide benchmark context. Differences in data splits, initialization, augmentation, and checkpoint selection limit direct cross-paper comparisons.
