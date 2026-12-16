# Five-seed main results for manuscript v03

The comparison covers 105 runs across seven models, three datasets and training seeds 42, 123, 456, 789 and 1011. SE-adLIF is the locally trained implementation of the published reference architecture. The original three-seed tables are retained as a separate review snapshot. [Three-seed reference evidence](reference-evidence.md)

Each checkpoint was selected by maximum Untransformed Validation accuracy. Validation accuracy and supervised cross-entropy (CE) come from that checkpoint's saved epoch. The ordinary final test evaluated the corresponding saved checkpoint without test-time augmentation. Earlier test scores were observed during model development. The five-seed test summaries therefore describe performance on the fixed benchmark test sets. SHD* uses 20% of the official training set for validation, ECG uses 5%, and both fix the split seed at 42. SSC uses the official validation set. Supervised CE uses sum of frame softmaxes on SHD*, the mean membrane potential on SSC, and temporal block sums on ECG. MT-TC also uses its training-only Jensen–Shannon penalty. [Protocol and source ledger](evidence-map.json)

The SHD* test-batch fingerprint for seed 789 is reproduced by storing the same label values as `int32` instead of `int64` before hashing. Both digests were reproduced from the same cached inputs, label values, masks and lengths. Classification CE converts targets to `torch.long`. [Fingerprint evidence](evidence-map.json)

## Classification performance

Entries are means ± sample standard deviations across five runs. Accuracy is given in percent and supervised CE is in the dataset's loss units.

| Dataset | Model | n | Untransformed Validation accuracy (%) | Validation CE | Ordinary test accuracy (%) | Test CE |
| --- | --- | --- | --- | --- | --- | --- |
| SHD* | SE-adLIF | 5 | 99.117 ± 0.166 | 0.06481 ± 0.01587 | 93.419 ± 0.709 | 0.55384 ± 0.08462 |
| SHD* | MT | 5 | 99.191 ± 0.110 | 0.07051 ± 0.01972 | 93.869 ± 1.052 | 0.50092 ± 0.13332 |
| SHD* | DTH | 5 | 99.080 ± 0.043 | 0.06516 ± 0.01128 | 94.081 ± 0.729 | 0.45892 ± 0.08665 |
| SHD* | AMT | 5 | 99.093 ± 0.126 | 0.06730 ± 0.01873 | 93.251 ± 1.586 | 0.55819 ± 0.20468 |
| SHD* | MT-TC | 5 | 99.191 ± 0.067 | 0.06460 ± 0.01072 | 93.763 ± 0.675 | 0.51315 ± 0.14964 |
| SHD* | SA-MT | 5 | 99.215 ± 0.205 | 0.06615 ± 0.01977 | 93.922 ± 0.471 | 0.51065 ± 0.07374 |
| SHD* | LT-DTH | 5 | 99.154 ± 0.235 | 0.06415 ± 0.01038 | 93.754 ± 0.735 | 0.53724 ± 0.13671 |
| SSC | SE-adLIF | 5 | 82.016 ± 0.206 | 0.61489 ± 0.01807 | 80.313 ± 0.262 | 0.68742 ± 0.01949 |
| SSC | MT | 5 | 82.114 ± 0.220 | 0.61933 ± 0.01495 | 80.027 ± 0.319 | 0.69909 ± 0.02309 |
| SSC | DTH | 5 | 81.741 ± 0.333 | 0.63350 ± 0.02046 | 79.935 ± 0.336 | 0.71229 ± 0.03189 |
| SSC | AMT | 5 | 82.060 ± 0.141 | 0.62277 ± 0.01558 | 80.261 ± 0.140 | 0.69838 ± 0.01756 |
| SSC | MT-TC | 5 | 82.158 ± 0.150 | 0.61633 ± 0.01269 | 80.313 ± 0.248 | 0.69371 ± 0.01397 |
| SSC | SA-MT | 5 | 81.813 ± 0.142 | 0.62918 ± 0.01258 | 79.985 ± 0.381 | 0.70651 ± 0.01565 |
| SSC | LT-DTH | 5 | 81.741 ± 0.220 | 0.62895 ± 0.01845 | 80.189 ± 0.212 | 0.69781 ± 0.01396 |
| ECG | SE-adLIF | 5 | 86.457 ± 0.549 | 0.37254 ± 0.01959 | 88.007 ± 0.325 | 0.32030 ± 0.00987 |
| ECG | MT | 5 | 86.469 ± 0.370 | 0.36853 ± 0.00689 | 88.135 ± 0.563 | 0.32074 ± 0.01388 |
| ECG | DTH | 5 | 86.316 ± 0.453 | 0.37069 ± 0.01479 | 87.861 ± 0.400 | 0.32586 ± 0.01011 |
| ECG | AMT | 5 | 86.602 ± 0.268 | 0.36652 ± 0.00461 | 87.856 ± 0.394 | 0.32639 ± 0.00878 |
| ECG | MT-TC | 5 | 86.285 ± 0.359 | 0.37535 ± 0.01386 | 87.949 ± 0.430 | 0.32060 ± 0.01270 |
| ECG | SA-MT | 5 | 86.612 ± 0.417 | 0.36509 ± 0.01615 | 88.403 ± 0.285 | 0.31037 ± 0.00676 |
| ECG | LT-DTH | 5 | 86.578 ± 0.320 | 0.36341 ± 0.01322 | 87.844 ± 0.654 | 0.32397 ± 0.01694 |

## Hidden spike activity and parameters

Spikes are counted over both hidden layers per stored test sequence, including the saved minimum padding and burn-in. Firing fractions are percentages per neuron and timestep on the same extent. Parameter counts are constant across the five seeds in each row.

| Dataset | Model | n | Parameters | Trainable parameters | Hidden spikes / sequence | L1 firing (%) | L2 firing (%) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| SHD* | SE-adLIF | 5 | 450,760 | 450,020 | 10,505.6 ± 552.2 | 9.57 ± 0.62 | 2.09 ± 0.12 |
| SHD* | MT | 5 | 452,200 | 451,460 | 10,753.8 ± 482.1 | 9.53 ± 0.54 | 2.41 ± 0.33 |
| SHD* | DTH | 5 | 451,484 | 450,744 | 10,441.2 ± 487.3 | 9.38 ± 0.40 | 2.21 ± 0.47 |
| SHD* | AMT | 5 | 452,920 | 452,180 | 10,794.5 ± 281.6 | 9.59 ± 0.08 | 2.39 ± 0.38 |
| SHD* | MT-TC | 5 | 452,200 | 451,460 | 10,846.3 ± 630.7 | 9.70 ± 0.78 | 2.34 ± 0.27 |
| SHD* | SA-MT | 5 | 452,920 | 452,180 | 10,966.4 ± 592.2 | 9.59 ± 0.53 | 2.58 ± 0.39 |
| SHD* | LT-DTH | 5 | 451,488 | 450,748 | 10,495.4 ± 524.8 | 9.63 ± 0.57 | 2.02 ± 0.13 |
| SSC | SE-adLIF | 5 | 1,689,910 | 1,688,435 | 45,235.9 ± 1,183.0 | 8.77 ± 0.26 | 12.18 ± 0.36 |
| SSC | MT | 5 | 1,692,790 | 1,691,315 | 48,239.7 ± 2,110.2 | 9.69 ± 0.64 | 12.65 ± 0.44 |
| SSC | DTH | 5 | 1,691,354 | 1,689,879 | 45,045.1 ± 2,982.4 | 8.79 ± 0.82 | 12.06 ± 0.60 |
| SSC | AMT | 5 | 1,694,230 | 1,692,755 | 49,187.2 ± 1,901.3 | 10.04 ± 0.67 | 12.73 ± 0.29 |
| SSC | MT-TC | 5 | 1,692,790 | 1,691,315 | 48,556.1 ± 1,534.7 | 9.83 ± 0.51 | 12.65 ± 0.43 |
| SSC | SA-MT | 5 | 1,694,230 | 1,692,755 | 49,151.1 ± 1,468.4 | 10.17 ± 0.75 | 12.58 ± 0.16 |
| SSC | LT-DTH | 5 | 1,691,358 | 1,689,883 | 44,409.7 ± 1,733.2 | 8.86 ± 0.56 | 11.70 ± 0.41 |
| ECG | SE-adLIF | 5 | 4,692 | 4,614 | 26,709.7 ± 1,168.0 | 21.43 ± 2.11 | 35.59 ± 1.63 |
| ECG | MT | 5 | 4,836 | 4,758 | 26,099.1 ± 824.1 | 20.85 ± 1.92 | 34.87 ± 2.10 |
| ECG | DTH | 5 | 4,768 | 4,690 | 29,321.1 ± 2,815.5 | 24.40 ± 3.23 | 38.20 ± 3.37 |
| ECG | AMT | 5 | 4,908 | 4,830 | 26,733.6 ± 1,172.5 | 21.96 ± 1.45 | 35.12 ± 1.38 |
| ECG | MT-TC | 5 | 4,836 | 4,758 | 27,342.9 ± 1,630.6 | 23.26 ± 2.69 | 35.12 ± 1.22 |
| ECG | SA-MT | 5 | 4,908 | 4,830 | 26,875.7 ± 1,078.1 | 22.10 ± 1.87 | 35.28 ± 1.64 |
| ECG | LT-DTH | 5 | 4,772 | 4,694 | 30,108.7 ± 1,379.4 | 25.70 ± 3.70 | 38.59 ± 1.75 |

## Estimated operations and saved forward time

SynOps count estimated event-driven fan-out. The saved ECG convention excludes the analog input projection from SynOps. Dense and arithmetic GFLOPs use batch-padded execution, and arithmetic adds measured scalar totals under the saved counting convention. Forward time is synchronized forward wall time per sample, excluding loading, transfer, loss and prediction reduction. Times summarize separate recorded sessions and are descriptive. Spike counts and operation estimates do not measure energy.

| Dataset | Model | n | SynOps / sequence (millions) | Dense GFLOPs / sample | Arithmetic GFLOPs / sample | Forward ms / sample |
| --- | --- | --- | --- | --- | --- | --- |
| SHD* | SE-adLIF | 5 | 9.880 ± 0.397 | 0.24290 ± 0.00000 | 0.24782 ± 0.00000 | 1.263 ± 0.034 |
| SHD* | MT | 5 | 9.962 ± 0.329 | 0.24290 ± 0.00000 | 0.24901 ± 0.00000 | 1.822 ± 0.266 |
| SHD* | DTH | 5 | 9.799 ± 0.272 | 0.24290 ± 0.00000 | 0.25037 ± 0.00000 | 1.582 ± 0.048 |
| SHD* | AMT | 5 | 9.996 ± 0.092 | 0.24290 ± 0.00000 | 0.25077 ± 0.00000 | 1.852 ± 0.104 |
| SHD* | MT-TC | 5 | 10.049 ± 0.471 | 0.24290 ± 0.00000 | 0.24901 ± 0.00000 | 1.575 ± 0.089 |
| SHD* | SA-MT | 5 | 10.061 ± 0.368 | 0.24290 ± 0.00000 | 0.24979 ± 0.00000 | 1.637 ± 0.091 |
| SHD* | LT-DTH | 5 | 9.894 ± 0.371 | 0.24290 ± 0.00000 | 0.25037 ± 0.00000 | 1.794 ± 0.078 |
| SSC | SE-adLIF | 5 | 53.156 ± 1.230 | 1.00872 ± 0.00000 | 1.01958 ± 0.00000 | 1.409 ± 0.054 |
| SSC | MT | 5 | 56.769 ± 2.497 | 1.00872 ± 0.00000 | 1.02219 ± 0.00000 | 1.761 ± 0.135 |
| SSC | DTH | 5 | 53.048 ± 3.444 | 1.00872 ± 0.00000 | 1.02520 ± 0.00000 | 1.731 ± 0.116 |
| SSC | AMT | 5 | 58.001 ± 2.400 | 1.00872 ± 0.00000 | 1.02608 ± 0.00000 | 2.081 ± 0.211 |
| SSC | MT-TC | 5 | 57.218 ± 1.813 | 1.00872 ± 0.00000 | 1.02219 ± 0.00000 | 1.802 ± 0.107 |
| SSC | SA-MT | 5 | 58.175 ± 2.196 | 1.00872 ± 0.00000 | 1.02392 ± 0.00000 | 1.801 ± 0.085 |
| SSC | LT-DTH | 5 | 52.664 ± 2.070 | 1.00872 ± 0.00000 | 1.02520 ± 0.00000 | 2.046 ± 0.229 |
| ECG | SE-adLIF | 5 | 1.422 ± 0.074 | 0.01105 ± 0.00000 | 0.01345 ± 0.00000 | 31.497 ± 5.632 |
| ECG | MT | 5 | 1.388 ± 0.051 | 0.01105 ± 0.00000 | 0.01403 ± 0.00000 | 41.656 ± 4.144 |
| ECG | DTH | 5 | 1.574 ± 0.160 | 0.01105 ± 0.00000 | 0.01468 ± 0.00000 | 41.351 ± 3.517 |
| ECG | AMT | 5 | 1.431 ± 0.068 | 0.01105 ± 0.00000 | 0.01488 ± 0.00000 | 47.318 ± 2.012 |
| ECG | MT-TC | 5 | 1.475 ± 0.105 | 0.01105 ± 0.00000 | 0.01403 ± 0.00000 | 44.891 ± 2.022 |
| ECG | SA-MT | 5 | 1.439 ± 0.067 | 0.01105 ± 0.00000 | 0.01441 ± 0.00000 | 41.398 ± 1.614 |
| ECG | LT-DTH | 5 | 1.625 ± 0.107 | 0.01105 ± 0.00000 | 0.01468 ± 0.00000 | 44.458 ± 2.151 |

## Matched spike activity differences

Differences are extension minus direct parent. Positive values indicate more activity in the extension. Firing fraction differences are in percentage points. Values are means ± sample standard deviations across matched seed differences.

| Dataset | Extension / parent | Paired n | Hidden spikes / sequence | L1 firing (pp) | L2 firing (pp) |
| --- | --- | --- | --- | --- | --- |
| SHD* | AMT / MT | 5 | +40.7 ± 478.9 | +0.06 ± 0.60 | -0.01 ± 0.49 |
| SHD* | MT-TC / MT | 5 | +92.6 ± 580.9 | +0.17 ± 0.97 | -0.07 ± 0.48 |
| SHD* | SA-MT / MT | 5 | +212.6 ± 405.8 | +0.06 ± 0.37 | +0.18 ± 0.17 |
| SHD* | LT-DTH / DTH | 5 | +54.2 ± 923.1 | +0.25 ± 0.63 | -0.19 ± 0.48 |
| SSC | AMT / MT | 5 | +947.4 ± 2,595.9 | +0.35 ± 0.66 | +0.09 ± 0.68 |
| SSC | MT-TC / MT | 5 | +316.4 ± 2,770.9 | +0.14 ± 0.70 | +0.00 ± 0.63 |
| SSC | SA-MT / MT | 5 | +911.3 ± 2,050.9 | +0.49 ± 0.89 | -0.07 ± 0.57 |
| SSC | LT-DTH / DTH | 5 | -635.5 ± 3,969.0 | +0.06 ± 1.06 | -0.36 ± 0.92 |
| ECG | AMT / MT | 5 | +634.5 ± 427.9 | +1.11 ± 1.35 | +0.25 ± 1.38 |
| ECG | MT-TC / MT | 5 | +1,243.8 ± 1,092.5 | +2.41 ± 2.81 | +0.25 ± 0.93 |
| ECG | SA-MT / MT | 5 | +776.6 ± 1,029.0 | +1.25 ± 1.99 | +0.41 ± 0.85 |
| ECG | LT-DTH / DTH | 5 | +787.5 ± 2,656.9 | +1.30 ± 3.14 | +0.38 ± 3.21 |

## Matched performance differences

Accuracy differences are model minus comparator in percentage points (pp). CE benefits are comparator minus model. Positive values favor the first model. Each row uses the same five seeds on both sides. The nominal paired 95% Student t intervals use the five seed differences with four degrees of freedom. They are unadjusted, descriptive of training-seed variation on fixed evaluation splits and sensitive to individual seeds. The test intervals are exploratory because earlier test results informed development.

### Extensions versus direct parents

| Dataset | Model / comparator | Split | Paired n | Accuracy difference (pp) | 95% interval (pp) | CE benefit | 95% interval (CE) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| SHD* | AMT / MT | Validation | 5 | -0.098 ± 0.219 | [-0.370, +0.174] | +0.00320 ± 0.02998 | [-0.03403, +0.04043] |
| SHD* | AMT / MT | Test | 5 | -0.618 ± 2.225 | [-3.382, +2.145] | -0.05727 ± 0.26672 | [-0.38844, +0.27391] |
| SHD* | MT-TC / MT | Validation | 5 | +0.000 ± 0.130 | [-0.161, +0.161] | +0.00590 ± 0.01469 | [-0.01233, +0.02414] |
| SHD* | MT-TC / MT | Test | 5 | -0.106 ± 1.127 | [-1.506, +1.294] | -0.01223 ± 0.14442 | [-0.19154, +0.16709] |
| SHD* | SA-MT / MT | Validation | 5 | +0.025 ± 0.259 | [-0.297, +0.346] | +0.00435 ± 0.01994 | [-0.02041, +0.02912] |
| SHD* | SA-MT / MT | Test | 5 | +0.053 ± 1.361 | [-1.637, +1.743] | -0.00973 ± 0.12462 | [-0.16447, +0.14501] |
| SHD* | LT-DTH / DTH | Validation | 5 | +0.074 ± 0.272 | [-0.264, +0.411] | +0.00102 ± 0.01501 | [-0.01762, +0.01965] |
| SHD* | LT-DTH / DTH | Test | 5 | -0.327 ± 0.669 | [-1.157, +0.504] | -0.07832 ± 0.11970 | [-0.22694, +0.07031] |
| SSC | AMT / MT | Validation | 5 | -0.054 ± 0.326 | [-0.459, +0.351] | -0.00344 ± 0.02270 | [-0.03162, +0.02474] |
| SSC | AMT / MT | Test | 5 | +0.234 ± 0.338 | [-0.187, +0.654] | +0.00070 ± 0.02912 | [-0.03545, +0.03686] |
| SSC | MT-TC / MT | Validation | 5 | +0.044 ± 0.368 | [-0.412, +0.501] | +0.00300 ± 0.02165 | [-0.02389, +0.02989] |
| SSC | MT-TC / MT | Test | 5 | +0.286 ± 0.440 | [-0.261, +0.832] | +0.00538 ± 0.02599 | [-0.02689, +0.03764] |
| SSC | SA-MT / MT | Validation | 5 | -0.301 ± 0.200 | [-0.549, -0.052] | -0.00985 ± 0.01295 | [-0.02592, +0.00623] |
| SSC | SA-MT / MT | Test | 5 | -0.042 ± 0.665 | [-0.868, +0.784] | -0.00743 ± 0.03401 | [-0.04966, +0.03480] |
| SSC | LT-DTH / DTH | Validation | 5 | +0.000 ± 0.241 | [-0.299, +0.299] | +0.00454 ± 0.02687 | [-0.02881, +0.03790] |
| SSC | LT-DTH / DTH | Test | 5 | +0.254 ± 0.474 | [-0.334, +0.843] | +0.01448 ± 0.03366 | [-0.02732, +0.05627] |
| ECG | AMT / MT | Validation | 5 | +0.133 ± 0.307 | [-0.249, +0.514] | +0.00201 ± 0.00847 | [-0.00852, +0.01253] |
| ECG | AMT / MT | Test | 5 | -0.279 ± 0.602 | [-1.026, +0.468] | -0.00566 ± 0.01130 | [-0.01969, +0.00837] |
| ECG | MT-TC / MT | Validation | 5 | -0.184 ± 0.294 | [-0.549, +0.182] | -0.00682 ± 0.00871 | [-0.01763, +0.00399] |
| ECG | MT-TC / MT | Test | 5 | -0.187 ± 0.788 | [-1.166, +0.792] | +0.00014 ± 0.02045 | [-0.02526, +0.02553] |
| ECG | SA-MT / MT | Validation | 5 | +0.143 ± 0.403 | [-0.358, +0.644] | +0.00344 ± 0.01155 | [-0.01091, +0.01779] |
| ECG | SA-MT / MT | Test | 5 | +0.268 ± 0.548 | [-0.412, +0.948] | +0.01036 ± 0.00995 | [-0.00199, +0.02272] |
| ECG | LT-DTH / DTH | Validation | 5 | +0.262 ± 0.286 | [-0.093, +0.617] | +0.00728 ± 0.01401 | [-0.01012, +0.02467] |
| ECG | LT-DTH / DTH | Test | 5 | -0.017 ± 0.710 | [-0.899, +0.865] | +0.00189 ± 0.01690 | [-0.01908, +0.02287] |

### Parent models versus SE-adLIF

| Dataset | Model / comparator | Split | Paired n | Accuracy difference (pp) | 95% interval (pp) | CE benefit | 95% interval (CE) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| SHD* | MT / SE-adLIF | Validation | 5 | +0.074 ± 0.159 | [-0.123, +0.271] | -0.00570 ± 0.02067 | [-0.03136, +0.01996] |
| SHD* | MT / SE-adLIF | Test | 5 | +0.451 ± 1.475 | [-1.381, +2.282] | +0.05292 ± 0.19081 | [-0.18400, +0.28984] |
| SHD* | DTH / SE-adLIF | Validation | 5 | -0.037 ± 0.166 | [-0.242, +0.169] | -0.00036 ± 0.01613 | [-0.02039, +0.01967] |
| SHD* | DTH / SE-adLIF | Test | 5 | +0.663 ± 1.400 | [-1.075, +2.400] | +0.09492 ± 0.16619 | [-0.11143, +0.30127] |
| SSC | MT / SE-adLIF | Validation | 5 | +0.098 ± 0.259 | [-0.224, +0.420] | -0.00445 ± 0.03091 | [-0.04282, +0.03393] |
| SSC | MT / SE-adLIF | Test | 5 | -0.286 ± 0.440 | [-0.832, +0.260] | -0.01166 ± 0.03926 | [-0.06041, +0.03709] |
| SSC | DTH / SE-adLIF | Validation | 5 | -0.275 ± 0.350 | [-0.710, +0.161] | -0.01861 ± 0.03544 | [-0.06262, +0.02539] |
| SSC | DTH / SE-adLIF | Test | 5 | -0.378 ± 0.312 | [-0.766, +0.010] | -0.02487 ± 0.04690 | [-0.08311, +0.03337] |
| ECG | MT / SE-adLIF | Validation | 5 | +0.012 ± 0.788 | [-0.966, +0.990] | +0.00401 ± 0.02346 | [-0.02511, +0.03314] |
| ECG | MT / SE-adLIF | Test | 5 | +0.129 ± 0.800 | [-0.865, +1.122] | -0.00043 ± 0.02218 | [-0.02797, +0.02711] |
| ECG | DTH / SE-adLIF | Validation | 5 | -0.141 ± 0.741 | [-1.061, +0.778] | +0.00186 ± 0.02950 | [-0.03477, +0.03849] |
| ECG | DTH / SE-adLIF | Test | 5 | -0.146 ± 0.684 | [-0.995, +0.703] | -0.00556 ± 0.01889 | [-0.02901, +0.01790] |

## Paired performance by seed

Each seed cell gives the accuracy difference in pp followed by CE benefit. The order and signs use the definitions above.

| Dataset | Model / comparator | Split | 42 | 123 | 456 | 789 | 1011 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| SHD* | AMT / MT | Validation | -0.368 / +0.02150 | -0.123 / +0.00499 | -0.245 / -0.04852 | +0.123 / +0.02543 | +0.123 / +0.01261 |
| SHD* | AMT / MT | Test | -0.398 / +0.11374 | -3.887 / -0.43487 | -1.413 / -0.19388 | +0.574 / -0.01828 | +2.032 / +0.24696 |
| SHD* | MT-TC / MT | Validation | -0.184 / +0.01276 | +0.000 / -0.00788 | -0.061 / -0.01110 | +0.123 / +0.02288 | +0.123 / +0.01285 |
| SHD* | MT-TC / MT | Test | -0.133 / -0.00296 | -1.678 / -0.17295 | -0.618 / -0.10542 | +0.707 / +0.20729 | +1.193 / +0.01291 |
| SHD* | SA-MT / MT | Validation | -0.368 / -0.00222 | -0.061 / -0.01246 | +0.061 / +0.00178 | +0.307 / +0.03880 | +0.184 / -0.00413 |
| SHD* | SA-MT / MT | Test | -0.707 / -0.08172 | -1.369 / -0.14736 | -0.574 / -0.05306 | +0.972 / +0.07131 | +1.943 / +0.16218 |
| SHD* | LT-DTH / DTH | Validation | -0.184 / -0.00595 | -0.123 / +0.00570 | +0.490 / +0.02514 | +0.000 / -0.01217 | +0.184 / -0.00764 |
| SHD* | LT-DTH / DTH | Test | -0.044 / +0.00528 | -1.458 / -0.23425 | -0.044 / -0.00952 | -0.353 / -0.17967 | +0.265 / +0.02659 |
| SSC | AMT / MT | Validation | +0.250 / -0.03460 | -0.050 / +0.01571 | -0.521 / +0.00764 | -0.200 / -0.02029 | +0.250 / +0.01435 |
| SSC | AMT / MT | Test | +0.231 / -0.02245 | +0.471 / +0.04860 | -0.147 / +0.00774 | +0.657 / -0.01337 | -0.044 / -0.01700 |
| SSC | MT-TC / MT | Validation | +0.210 / +0.00893 | +0.230 / +0.03294 | -0.561 / -0.02326 | -0.030 / -0.01200 | +0.371 / +0.00841 |
| SSC | MT-TC / MT | Test | +0.113 / +0.03366 | +0.069 / +0.03373 | +0.034 / -0.01715 | +1.070 / -0.00965 | +0.142 / -0.01370 |
| SSC | SA-MT / MT | Validation | -0.180 / -0.00123 | -0.050 / +0.00794 | -0.581 / -0.02423 | -0.341 / -0.01635 | -0.351 / -0.01537 |
| SSC | SA-MT / MT | Test | +0.128 / +0.01878 | +0.343 / +0.03705 | -0.393 / -0.02877 | +0.707 / -0.02005 | -0.996 / -0.04413 |
| SSC | LT-DTH / DTH | Validation | -0.190 / +0.02032 | -0.170 / +0.04268 | +0.401 / -0.01747 | +0.030 / -0.00165 | -0.070 / -0.02116 |
| SSC | LT-DTH / DTH | Test | -0.515 / +0.01515 | +0.412 / +0.07213 | +0.751 / -0.01145 | +0.191 / +0.00064 | +0.432 / -0.00409 |
| ECG | AMT / MT | Validation | +0.131 / -0.00158 | +0.290 / +0.00469 | +0.556 / +0.01556 | -0.215 / -0.00297 | -0.097 / -0.00566 |
| ECG | AMT / MT | Test | +0.391 / +0.01022 | -0.365 / -0.01114 | +0.035 / -0.00108 | -0.234 / -0.00623 | -1.223 / -0.02007 |
| ECG | MT-TC / MT | Validation | -0.169 / -0.01847 | +0.164 / +0.00323 | -0.415 / -0.01251 | +0.036 / -0.00512 | -0.535 / -0.00124 |
| ECG | MT-TC / MT | Test | +0.521 / +0.01847 | -0.202 / -0.00033 | +0.642 / +0.01785 | -1.213 / -0.03162 | -0.681 / -0.00366 |
| ECG | SA-MT / MT | Validation | -0.215 / -0.00172 | +0.597 / +0.01844 | +0.161 / -0.00975 | +0.479 / -0.00206 | -0.307 / +0.01229 |
| ECG | SA-MT / MT | Test | +0.996 / +0.02345 | +0.459 / +0.01826 | +0.294 / +0.00595 | +0.102 / +0.00038 | -0.511 / +0.00379 |
| ECG | LT-DTH / DTH | Validation | +0.643 / +0.02484 | +0.459 / +0.02009 | +0.213 / -0.00461 | +0.031 / -0.00179 | -0.033 / -0.00215 |
| ECG | LT-DTH / DTH | Test | +0.516 / +0.01704 | -0.697 / -0.00913 | +0.309 / +0.00870 | -0.865 / -0.02207 | +0.651 / +0.01494 |
| SHD* | MT / SE-adLIF | Validation | +0.123 / -0.03039 | -0.184 / -0.01863 | +0.245 / +0.02182 | +0.061 / -0.00850 | +0.123 / +0.00721 |
| SHD* | MT / SE-adLIF | Test | +1.943 / +0.17568 | +1.634 / +0.16420 | +0.795 / +0.22861 | -1.502 / -0.11089 | -0.618 / -0.19301 |
| SHD* | DTH / SE-adLIF | Validation | +0.000 / +0.01082 | -0.307 / -0.02281 | -0.061 / -0.01229 | +0.061 / +0.01162 | +0.123 / +0.01087 |
| SHD* | DTH / SE-adLIF | Test | +1.767 / +0.23433 | +1.988 / +0.26327 | +0.265 / +0.10154 | -1.502 / -0.14360 | +0.795 / +0.01906 |
| SSC | MT / SE-adLIF | Validation | -0.220 / -0.01045 | +0.180 / -0.04409 | +0.471 / +0.02070 | -0.050 / +0.03198 | +0.110 / -0.02038 |
| SSC | MT / SE-adLIF | Test | -0.687 / -0.03289 | -0.348 / -0.06924 | -0.152 / +0.01849 | -0.638 / +0.02508 | +0.397 / +0.00023 |
| SSC | DTH / SE-adLIF | Validation | -0.381 / -0.02549 | -0.100 / -0.07238 | -0.812 / +0.00564 | -0.200 / +0.02003 | +0.120 / -0.02088 |
| SSC | DTH / SE-adLIF | Test | -0.231 / -0.02570 | -0.486 / -0.09833 | -0.819 / +0.01427 | -0.378 / +0.01774 | +0.025 / -0.03233 |
| ECG | MT / SE-adLIF | Validation | -0.095 / -0.01074 | -1.097 / -0.02184 | -0.079 / +0.00375 | +0.228 / +0.00896 | +1.102 / +0.03993 |
| ECG | MT / SE-adLIF | Test | -0.867 / -0.03097 | +0.183 / -0.00067 | -0.462 / -0.01205 | +0.750 / +0.02142 | +1.041 / +0.02013 |
| ECG | DTH / SE-adLIF | Validation | -0.471 / -0.02188 | -1.115 / -0.03014 | -0.323 / -0.00090 | +0.651 / +0.02174 | +0.551 / +0.04046 |
| ECG | DTH / SE-adLIF | Test | -0.317 / -0.01753 | -0.194 / -0.01490 | -1.175 / -0.02484 | +0.451 / +0.01495 | +0.504 / +0.01455 |

## Absolute results by seed

Every row gives the selected epoch (zero-based), the saved validation and test metrics, and hidden spike counts. Additional per-layer and compute measurements, environments, full-precision values and checksums are recorded in the evidence map. [Evidence map](evidence-map.json)

### SHD*

| Model | Seed | Best epoch | Validation accuracy (%) | Validation CE | Test accuracy (%) | Test CE | Hidden spikes / sequence | Source |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SE-adLIF | 42 | 261 | 99.1416 | 0.063479 | 92.9329 | 0.622011 | 11,199.3 | [Metrics](../../../results/valid/reference/SHD/seed_42/logs/mlp_snn/version_0/metrics.csv) |
| SE-adLIF | 123 | 204 | 99.3869 | 0.038375 | 92.8887 | 0.616454 | 10,026.0 | [Metrics](../../../results/valid/reference/SHD/seed_123/logs/mlp_snn/version_0/metrics.csv) |
| SE-adLIF | 456 | 243 | 99.0803 | 0.070487 | 93.6396 | 0.589467 | 9,872.0 | [Metrics](../../../results/valid/reference/SHD/seed_456/logs/mlp_snn/version_0/metrics.csv) |
| SE-adLIF | 789 | 226 | 99.0190 | 0.079789 | 94.5671 | 0.420823 | 10,813.1 | [Metrics](../../../results/experiments/manuscript_v03_main_v1/SE_adLIF/SHD/seed_789/logs/mlp_snn/version_0/metrics.csv) |
| SE-adLIF | 1011 | 176 | 98.9577 | 0.071907 | 93.0654 | 0.520462 | 10,617.6 | [Metrics](../../../results/experiments/manuscript_v03_main_v1/SE_adLIF/SHD/seed_1011/logs/mlp_snn/version_0/metrics.csv) |
| MT | 42 | 199 | 99.2643 | 0.093870 | 94.8763 | 0.446333 | 11,092.9 | [Metrics](../../../results/valid/MT_SE_adLIF/SHD/seed_42/logs/mlp_snn/version_0/metrics.csv) |
| MT | 123 | 137 | 99.2029 | 0.057002 | 94.5230 | 0.452250 | 10,873.1 | [Metrics](../../../results/valid/MT_SE_adLIF/SHD/seed_123/logs/mlp_snn/version_0/metrics.csv) |
| MT | 456 | 107 | 99.3256 | 0.048669 | 94.4346 | 0.360855 | 9,946.2 | [Metrics](../../../results/valid/MT_SE_adLIF/SHD/seed_456/logs/mlp_snn/version_0/metrics.csv) |
| MT | 789 | 275 | 99.0803 | 0.088292 | 93.0654 | 0.531714 | 10,719.4 | [Metrics](../../../results/experiments/manuscript_v03_main_v1/MT_SE_adLIF/SHD/seed_789/logs/mlp_snn/version_0/metrics.csv) |
| MT | 1011 | 81 | 99.0803 | 0.064698 | 92.4470 | 0.713468 | 11,137.3 | [Metrics](../../../results/experiments/manuscript_v03_main_v1/MT_SE_adLIF/SHD/seed_1011/logs/mlp_snn/version_0/metrics.csv) |
| DTH | 42 | 178 | 99.1416 | 0.052656 | 94.6996 | 0.387681 | 10,896.5 | [Metrics](../../../results/valid/DTH_SE_adLIF/SHD/seed_42/logs/mlp_snn/version_0/metrics.csv) |
| DTH | 123 | 247 | 99.0803 | 0.061183 | 94.8763 | 0.353182 | 9,807.4 | [Metrics](../../../results/valid/DTH_SE_adLIF/SHD/seed_123/logs/mlp_snn/version_0/metrics.csv) |
| DTH | 456 | 98 | 99.0190 | 0.082774 | 93.9046 | 0.487929 | 10,837.8 | [Metrics](../../../results/valid/DTH_SE_adLIF/SHD/seed_456/logs/mlp_snn/version_0/metrics.csv) |
| DTH | 789 | 224 | 99.0803 | 0.068171 | 93.0654 | 0.564427 | 10,614.8 | [Metrics](../../../results/experiments/manuscript_v03_main_v1/DTH_SE_adLIF/SHD/seed_789/logs/mlp_snn/version_0/metrics.csv) |
| DTH | 1011 | 216 | 99.0803 | 0.061037 | 93.8604 | 0.501403 | 10,049.4 | [Metrics](../../../results/experiments/manuscript_v03_main_v1/DTH_SE_adLIF/SHD/seed_1011/logs/mlp_snn/version_0/metrics.csv) |
| AMT | 42 | 70 | 98.8964 | 0.072373 | 94.4788 | 0.332591 | 11,116.0 | [Metrics](../../../results/not_improved/AMT_SE_adLIF/SHD/seed_42/logs/mlp_snn/version_0/metrics.csv) |
| AMT | 123 | 299 | 99.0803 | 0.052011 | 90.6360 | 0.887117 | 10,364.7 | [Metrics](../../../results/not_improved/AMT_SE_adLIF/SHD/seed_123/logs/mlp_snn/version_0/metrics.csv) |
| AMT | 456 | 204 | 99.0803 | 0.097188 | 93.0212 | 0.554730 | 10,738.2 | [Metrics](../../../results/not_improved/AMT_SE_adLIF/SHD/seed_456/logs/mlp_snn/version_0/metrics.csv) |
| AMT | 789 | 156 | 99.2029 | 0.062863 | 93.6396 | 0.549997 | 10,798.2 | [Metrics](../../../results/experiments/manuscript_v03_main_v1/AMT_SE_adLIF/SHD/seed_789/logs/mlp_snn/version_0/metrics.csv) |
| AMT | 1011 | 83 | 99.2029 | 0.052088 | 94.4788 | 0.466511 | 10,955.3 | [Metrics](../../../results/experiments/manuscript_v03_main_v1/AMT_SE_adLIF/SHD/seed_1011/logs/mlp_snn/version_0/metrics.csv) |
| MT-TC | 42 | 232 | 99.0803 | 0.081114 | 94.7438 | 0.449289 | 11,158.3 | [Metrics](../../../results/experiments/mt_consistency_runner_v1/MT_TC_SE_adLIF/SHD/seed_42/logs/mlp_snn/version_0/metrics.csv) |
| MT-TC | 123 | 249 | 99.2029 | 0.064885 | 92.8445 | 0.625204 | 10,130.9 | [Metrics](../../../results/experiments/mt_consistency_runner_v1/MT_TC_SE_adLIF/SHD/seed_123/logs/mlp_snn/version_0/metrics.csv) |
| MT-TC | 456 | 226 | 99.2643 | 0.059769 | 93.8163 | 0.466274 | 10,595.2 | [Metrics](../../../results/experiments/mt_consistency_runner_v1/MT_TC_SE_adLIF/SHD/seed_456/logs/mlp_snn/version_0/metrics.csv) |
| MT-TC | 789 | 89 | 99.2029 | 0.065408 | 93.7721 | 0.324421 | 10,580.0 | [Metrics](../../../results/experiments/manuscript_v03_main_v1/MT_TC_SE_adLIF/SHD/seed_789/logs/mlp_snn/version_0/metrics.csv) |
| MT-TC | 1011 | 286 | 99.2029 | 0.051850 | 93.6396 | 0.700558 | 11,767.3 | [Metrics](../../../results/experiments/manuscript_v03_main_v1/MT_TC_SE_adLIF/SHD/seed_1011/logs/mlp_snn/version_0/metrics.csv) |
| SA-MT | 42 | 188 | 98.8964 | 0.096086 | 94.1696 | 0.528055 | 11,390.9 | [Metrics](../../../results/experiments/sa_mt_v1/SA_MT_SE_adLIF/SHD/seed_42/logs/mlp_snn/version_0/metrics.csv) |
| SA-MT | 123 | 188 | 99.1416 | 0.069464 | 93.1537 | 0.599606 | 10,384.0 | [Metrics](../../../results/experiments/sa_mt_v1/SA_MT_SE_adLIF/SHD/seed_123/logs/mlp_snn/version_0/metrics.csv) |
| SA-MT | 456 | 99 | 99.3869 | 0.046891 | 93.8604 | 0.413913 | 10,361.6 | [Metrics](../../../results/experiments/sa_mt_v1/SA_MT_SE_adLIF/SHD/seed_456/logs/mlp_snn/version_0/metrics.csv) |
| SA-MT | 789 | 260 | 99.3869 | 0.049490 | 94.0371 | 0.460404 | 11,011.2 | [Metrics](../../../results/experiments/manuscript_v03_main_v1/SA_MT_SE_adLIF/SHD/seed_789/logs/mlp_snn/version_0/metrics.csv) |
| SA-MT | 1011 | 290 | 99.2643 | 0.068827 | 94.3905 | 0.551289 | 11,684.3 | [Metrics](../../../results/experiments/manuscript_v03_main_v1/SA_MT_SE_adLIF/SHD/seed_1011/logs/mlp_snn/version_0/metrics.csv) |
| LT-DTH | 42 | 223 | 98.9577 | 0.058605 | 94.6555 | 0.382403 | 10,309.1 | [Metrics](../../../results/not_improved/LT_DTH_SE_adLIF/SHD/seed_42/logs/mlp_snn/version_0/metrics.csv) |
| LT-DTH | 123 | 253 | 98.9577 | 0.055481 | 93.4187 | 0.587430 | 10,672.9 | [Metrics](../../../results/not_improved/LT_DTH_SE_adLIF/SHD/seed_123/logs/mlp_snn/version_0/metrics.csv) |
| LT-DTH | 456 | 192 | 99.5095 | 0.057639 | 93.8604 | 0.497454 | 9,678.9 | [Metrics](../../../results/not_improved/LT_DTH_SE_adLIF/SHD/seed_456/logs/mlp_snn/version_0/metrics.csv) |
| LT-DTH | 789 | 161 | 99.0803 | 0.080340 | 92.7120 | 0.744098 | 10,789.2 | [Metrics](../../../results/experiments/manuscript_v03_main_v1/LT_DTH_SE_adLIF/SHD/seed_789/logs/mlp_snn/version_0/metrics.csv) |
| LT-DTH | 1011 | 157 | 99.2643 | 0.068675 | 94.1254 | 0.474815 | 11,026.9 | [Metrics](../../../results/experiments/manuscript_v03_main_v1/LT_DTH_SE_adLIF/SHD/seed_1011/logs/mlp_snn/version_0/metrics.csv) |

### SSC

| Model | Seed | Best epoch | Validation accuracy (%) | Validation CE | Test accuracy (%) | Test CE | Hidden spikes / sequence | Source |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SE-adLIF | 42 | 18 | 82.2162 | 0.601614 | 80.6938 | 0.670582 | 45,261.4 | [Metrics](../../../results/valid/reference/SSC/seed_42/logs/mlp_snn/version_0/metrics.csv) |
| SE-adLIF | 123 | 13 | 81.8155 | 0.596326 | 80.3258 | 0.668418 | 43,681.2 | [Metrics](../../../results/valid/reference/SSC/seed_123/logs/mlp_snn/version_0/metrics.csv) |
| SE-adLIF | 456 | 27 | 81.9958 | 0.633121 | 80.3797 | 0.704944 | 46,960.9 | [Metrics](../../../results/valid/reference/SSC/seed_456/logs/mlp_snn/version_0/metrics.csv) |
| SE-adLIF | 789 | 28 | 82.2362 | 0.635107 | 80.1786 | 0.710733 | 45,442.4 | [Metrics](../../../results/experiments/manuscript_v03_main_v1/SE_adLIF/SSC/seed_789/logs/mlp_snn/version_0/metrics.csv) |
| SE-adLIF | 1011 | 16 | 81.8155 | 0.608262 | 79.9872 | 0.682427 | 44,833.5 | [Metrics](../../../results/experiments/manuscript_v03_main_v1/SE_adLIF/SSC/seed_1011/logs/mlp_snn/version_0/metrics.csv) |
| MT | 42 | 23 | 81.9958 | 0.612064 | 80.0069 | 0.703467 | 48,897.2 | [Metrics](../../../results/valid/MT_SE_adLIF/SSC/seed_42/logs/mlp_snn/version_0/metrics.csv) |
| MT | 123 | 36 | 81.9958 | 0.640417 | 79.9774 | 0.737656 | 50,055.7 | [Metrics](../../../results/valid/MT_SE_adLIF/SSC/seed_123/logs/mlp_snn/version_0/metrics.csv) |
| MT | 456 | 17 | 82.4667 | 0.612423 | 80.2276 | 0.686458 | 49,547.3 | [Metrics](../../../results/valid/MT_SE_adLIF/SSC/seed_456/logs/mlp_snn/version_0/metrics.csv) |
| MT | 789 | 16 | 82.1862 | 0.603125 | 79.5408 | 0.685651 | 44,733.1 | [Metrics](../../../results/experiments/manuscript_v03_main_v1/MT_SE_adLIF/SSC/seed_789/logs/mlp_snn/version_0/metrics.csv) |
| MT | 1011 | 18 | 81.9257 | 0.628640 | 80.3847 | 0.682193 | 47,965.5 | [Metrics](../../../results/experiments/manuscript_v03_main_v1/MT_SE_adLIF/SSC/seed_1011/logs/mlp_snn/version_0/metrics.csv) |
| DTH | 42 | 19 | 81.8355 | 0.627100 | 80.4632 | 0.696285 | 45,402.2 | [Metrics](../../../results/valid/DTH_SE_adLIF/SSC/seed_42/logs/mlp_snn/version_0/metrics.csv) |
| DTH | 123 | 39 | 81.7153 | 0.668702 | 79.8401 | 0.766744 | 49,728.4 | [Metrics](../../../results/valid/DTH_SE_adLIF/SSC/seed_123/logs/mlp_snn/version_0/metrics.csv) |
| DTH | 456 | 11 | 81.1843 | 0.627482 | 79.5604 | 0.690673 | 41,673.9 | [Metrics](../../../results/valid/DTH_SE_adLIF/SSC/seed_456/logs/mlp_snn/version_0/metrics.csv) |
| DTH | 789 | 18 | 82.0359 | 0.615073 | 79.8008 | 0.692989 | 43,594.1 | [Metrics](../../../results/experiments/manuscript_v03_main_v1/DTH_SE_adLIF/SSC/seed_789/logs/mlp_snn/version_0/metrics.csv) |
| DTH | 1011 | 24 | 81.9357 | 0.629138 | 80.0118 | 0.714757 | 44,827.0 | [Metrics](../../../results/experiments/manuscript_v03_main_v1/DTH_SE_adLIF/SSC/seed_1011/logs/mlp_snn/version_0/metrics.csv) |
| AMT | 42 | 35 | 82.2463 | 0.646666 | 80.2375 | 0.725922 | 52,178.5 | [Metrics](../../../results/not_improved/AMT_SE_adLIF/SSC/seed_42/logs/mlp_snn/version_0/metrics.csv) |
| AMT | 123 | 27 | 81.9457 | 0.624710 | 80.4484 | 0.689057 | 48,573.6 | [Metrics](../../../results/not_improved/AMT_SE_adLIF/SSC/seed_123/logs/mlp_snn/version_0/metrics.csv) |
| AMT | 456 | 13 | 81.9457 | 0.604784 | 80.0805 | 0.678715 | 47,397.9 | [Metrics](../../../results/not_improved/AMT_SE_adLIF/SSC/seed_456/logs/mlp_snn/version_0/metrics.csv) |
| AMT | 789 | 24 | 81.9858 | 0.623413 | 80.1982 | 0.699020 | 47,954.8 | [Metrics](../../../results/experiments/manuscript_v03_main_v1/AMT_SE_adLIF/SSC/seed_789/logs/mlp_snn/version_0/metrics.csv) |
| AMT | 1011 | 25 | 82.1761 | 0.614289 | 80.3405 | 0.699191 | 49,830.9 | [Metrics](../../../results/experiments/manuscript_v03_main_v1/AMT_SE_adLIF/SSC/seed_1011/logs/mlp_snn/version_0/metrics.csv) |
| MT-TC | 42 | 16 | 82.2062 | 0.603137 | 80.1197 | 0.669804 | 47,150.0 | [Metrics](../../../results/experiments/mt_consistency_runner_v1/MT_TC_SE_adLIF/SSC/seed_42/logs/mlp_snn/version_0/metrics.csv) |
| MT-TC | 123 | 26 | 82.2262 | 0.607480 | 80.0461 | 0.703927 | 47,100.8 | [Metrics](../../../results/experiments/mt_consistency_runner_v1/MT_TC_SE_adLIF/SSC/seed_123/logs/mlp_snn/version_0/metrics.csv) |
| MT-TC | 456 | 28 | 81.9056 | 0.635688 | 80.2620 | 0.703603 | 50,825.8 | [Metrics](../../../results/experiments/mt_consistency_runner_v1/MT_TC_SE_adLIF/SSC/seed_456/logs/mlp_snn/version_0/metrics.csv) |
| MT-TC | 789 | 25 | 82.1561 | 0.615129 | 80.6103 | 0.695303 | 48,858.3 | [Metrics](../../../results/experiments/manuscript_v03_main_v1/MT_TC_SE_adLIF/SSC/seed_789/logs/mlp_snn/version_0/metrics.csv) |
| MT-TC | 1011 | 22 | 82.2964 | 0.620226 | 80.5269 | 0.695891 | 48,845.6 | [Metrics](../../../results/experiments/manuscript_v03_main_v1/MT_TC_SE_adLIF/SSC/seed_1011/logs/mlp_snn/version_0/metrics.csv) |
| SA-MT | 42 | 13 | 81.8155 | 0.613298 | 80.1344 | 0.684688 | 47,746.4 | [Metrics](../../../results/experiments/sa_mt_v1/SA_MT_SE_adLIF/SSC/seed_42/logs/mlp_snn/version_0/metrics.csv) |
| SA-MT | 123 | 26 | 81.9457 | 0.632473 | 80.3209 | 0.700609 | 48,746.7 | [Metrics](../../../results/experiments/sa_mt_v1/SA_MT_SE_adLIF/SSC/seed_123/logs/mlp_snn/version_0/metrics.csv) |
| SA-MT | 456 | 27 | 81.8856 | 0.636652 | 79.8351 | 0.715228 | 50,959.8 | [Metrics](../../../results/experiments/sa_mt_v1/SA_MT_SE_adLIF/SSC/seed_456/logs/mlp_snn/version_0/metrics.csv) |
| SA-MT | 789 | 24 | 81.8455 | 0.619473 | 80.2473 | 0.705705 | 47,883.2 | [Metrics](../../../results/experiments/manuscript_v03_main_v1/SA_MT_SE_adLIF/SSC/seed_789/logs/mlp_snn/version_0/metrics.csv) |
| SA-MT | 1011 | 23 | 81.5750 | 0.644011 | 79.3887 | 0.726325 | 50,419.4 | [Metrics](../../../results/experiments/manuscript_v03_main_v1/SA_MT_SE_adLIF/SSC/seed_1011/logs/mlp_snn/version_0/metrics.csv) |
| LT-DTH | 42 | 16 | 81.6451 | 0.606780 | 79.9480 | 0.681136 | 42,425.4 | [Metrics](../../../results/not_improved/LT_DTH_SE_adLIF/SSC/seed_42/logs/mlp_snn/version_0/metrics.csv) |
| LT-DTH | 123 | 20 | 81.5449 | 0.626019 | 80.2522 | 0.694614 | 43,726.5 | [Metrics](../../../results/not_improved/LT_DTH_SE_adLIF/SSC/seed_123/logs/mlp_snn/version_0/metrics.csv) |
| LT-DTH | 456 | 24 | 81.5850 | 0.644957 | 80.3111 | 0.702120 | 45,789.6 | [Metrics](../../../results/not_improved/LT_DTH_SE_adLIF/SSC/seed_456/logs/mlp_snn/version_0/metrics.csv) |
| LT-DTH | 789 | 18 | 82.0659 | 0.616722 | 79.9922 | 0.692353 | 43,491.4 | [Metrics](../../../results/experiments/manuscript_v03_main_v1/LT_DTH_SE_adLIF/SSC/seed_789/logs/mlp_snn/version_0/metrics.csv) |
| LT-DTH | 1011 | 32 | 81.8655 | 0.650296 | 80.4435 | 0.718849 | 46,615.4 | [Metrics](../../../results/experiments/manuscript_v03_main_v1/LT_DTH_SE_adLIF/SSC/seed_1011/logs/mlp_snn/version_0/metrics.csv) |

### ECG

| Model | Seed | Best epoch | Validation accuracy (%) | Validation CE | Test accuracy (%) | Test CE | Hidden spikes / sequence | Source |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SE-adLIF | 42 | 267 | 86.3413 | 0.361738 | 88.1292 | 0.311869 | 28,303.5 | [Metrics](../../../results/experiments/manuscript_v03_main_v1/SE_adLIF/ECG/seed_42/logs/mlp_snn/version_0/metrics.csv) |
| SE-adLIF | 123 | 351 | 87.4046 | 0.348009 | 88.0038 | 0.320586 | 25,906.1 | [Metrics](../../../results/experiments/manuscript_v03_main_v1/SE_adLIF/ECG/seed_123/logs/mlp_snn/version_0/metrics.csv) |
| SE-adLIF | 456 | 270 | 86.2465 | 0.380773 | 88.4426 | 0.309161 | 26,612.3 | [Metrics](../../../results/experiments/manuscript_v03_main_v1/SE_adLIF/ECG/seed_456/logs/mlp_snn/version_0/metrics.csv) |
| SE-adLIF | 789 | 389 | 86.3131 | 0.372299 | 87.9051 | 0.327934 | 27,368.7 | [Metrics](../../../results/experiments/manuscript_v03_main_v1/SE_adLIF/ECG/seed_789/logs/mlp_snn/version_0/metrics.csv) |
| SE-adLIF | 1011 | 389 | 85.9800 | 0.399894 | 87.5529 | 0.331975 | 25,358.0 | [Metrics](../../../results/experiments/manuscript_v03_main_v1/SE_adLIF/ECG/seed_1011/logs/mlp_snn/version_0/metrics.csv) |
| MT | 42 | 398 | 86.2465 | 0.372476 | 87.2618 | 0.342844 | 27,022.5 | [Metrics](../../../results/valid/MT_SE_adLIF/ECG/seed_42/logs/mlp_snn/version_0/metrics.csv) |
| MT | 123 | 396 | 86.3080 | 0.369846 | 88.1864 | 0.321259 | 26,703.9 | [Metrics](../../../results/valid/MT_SE_adLIF/ECG/seed_123/logs/mlp_snn/version_0/metrics.csv) |
| MT | 456 | 393 | 86.1670 | 0.377019 | 87.9803 | 0.321215 | 26,269.5 | [Metrics](../../../results/valid/MT_SE_adLIF/ECG/seed_456/logs/mlp_snn/version_0/metrics.csv) |
| MT | 789 | 335 | 86.5411 | 0.363341 | 88.6547 | 0.306513 | 25,134.7 | [Metrics](../../../results/experiments/manuscript_v03_main_v1/MT_SE_adLIF/ECG/seed_789/logs/mlp_snn/version_0/metrics.csv) |
| MT | 1011 | 352 | 87.0817 | 0.359961 | 88.5936 | 0.311846 | 25,364.9 | [Metrics](../../../results/experiments/manuscript_v03_main_v1/MT_SE_adLIF/ECG/seed_1011/logs/mlp_snn/version_0/metrics.csv) |
| DTH | 42 | 385 | 85.8698 | 0.383620 | 87.8119 | 0.329401 | 31,739.6 | [Metrics](../../../results/valid/DTH_SE_adLIF/ECG/seed_42/logs/mlp_snn/version_0/metrics.csv) |
| DTH | 123 | 213 | 86.2900 | 0.378151 | 87.8097 | 0.335490 | 26,799.4 | [Metrics](../../../results/valid/DTH_SE_adLIF/ECG/seed_123/logs/mlp_snn/version_0/metrics.csv) |
| DTH | 456 | 341 | 85.9236 | 0.381672 | 87.2678 | 0.334003 | 31,634.2 | [Metrics](../../../results/valid/DTH_SE_adLIF/ECG/seed_456/logs/mlp_snn/version_0/metrics.csv) |
| DTH | 789 | 257 | 86.9639 | 0.350558 | 88.3559 | 0.312985 | 25,796.7 | [Metrics](../../../results/experiments/manuscript_v03_main_v1/DTH_SE_adLIF/ECG/seed_789/logs/mlp_snn/version_0/metrics.csv) |
| DTH | 1011 | 285 | 86.5309 | 0.359429 | 88.0572 | 0.317426 | 30,635.7 | [Metrics](../../../results/experiments/manuscript_v03_main_v1/DTH_SE_adLIF/ECG/seed_1011/logs/mlp_snn/version_0/metrics.csv) |
| AMT | 42 | 372 | 86.3771 | 0.374054 | 87.6532 | 0.332624 | 27,982.5 | [Metrics](../../../results/not_improved/AMT_SE_adLIF/ECG/seed_42/logs/mlp_snn/version_0/metrics.csv) |
| AMT | 123 | 394 | 86.5975 | 0.365159 | 87.8217 | 0.332398 | 27,302.2 | [Metrics](../../../results/not_improved/AMT_SE_adLIF/ECG/seed_123/logs/mlp_snn/version_0/metrics.csv) |
| AMT | 456 | 386 | 86.7230 | 0.361462 | 88.0158 | 0.322298 | 27,324.0 | [Metrics](../../../results/not_improved/AMT_SE_adLIF/ECG/seed_456/logs/mlp_snn/version_0/metrics.csv) |
| AMT | 789 | 368 | 86.3259 | 0.366314 | 88.4208 | 0.312740 | 25,100.4 | [Metrics](../../../results/experiments/manuscript_v03_main_v1/AMT_SE_adLIF/ECG/seed_789/logs/mlp_snn/version_0/metrics.csv) |
| AMT | 1011 | 390 | 86.9844 | 0.365623 | 87.3709 | 0.331914 | 25,959.0 | [Metrics](../../../results/experiments/manuscript_v03_main_v1/AMT_SE_adLIF/ECG/seed_1011/logs/mlp_snn/version_0/metrics.csv) |
| MT-TC | 42 | 288 | 86.0774 | 0.390949 | 87.7830 | 0.324374 | 28,498.3 | [Metrics](../../../results/experiments/mt_consistency_runner_v1/MT_TC_SE_adLIF/ECG/seed_42/logs/mlp_snn/version_0/metrics.csv) |
| MT-TC | 123 | 392 | 86.4719 | 0.366611 | 87.9841 | 0.321593 | 29,144.0 | [Metrics](../../../results/experiments/mt_consistency_runner_v1/MT_TC_SE_adLIF/ECG/seed_123/logs/mlp_snn/version_0/metrics.csv) |
| MT-TC | 456 | 379 | 85.7520 | 0.389528 | 88.6220 | 0.303368 | 27,201.7 | [Metrics](../../../results/experiments/mt_consistency_runner_v1/MT_TC_SE_adLIF/ECG/seed_456/logs/mlp_snn/version_0/metrics.csv) |
| MT-TC | 789 | 352 | 86.5770 | 0.368461 | 87.4412 | 0.338136 | 26,953.6 | [Metrics](../../../results/experiments/manuscript_v03_main_v1/MT_TC_SE_adLIF/ECG/seed_789/logs/mlp_snn/version_0/metrics.csv) |
| MT-TC | 1011 | 399 | 86.5462 | 0.361204 | 87.9127 | 0.315508 | 24,917.0 | [Metrics](../../../results/experiments/manuscript_v03_main_v1/MT_TC_SE_adLIF/ECG/seed_1011/logs/mlp_snn/version_0/metrics.csv) |
| SA-MT | 42 | 366 | 86.0313 | 0.374197 | 88.2578 | 0.319397 | 27,500.4 | [Metrics](../../../results/experiments/sa_mt_v1/SA_MT_SE_adLIF/ECG/seed_42/logs/mlp_snn/version_0/metrics.csv) |
| SA-MT | 123 | 368 | 86.9049 | 0.351410 | 88.6454 | 0.303002 | 27,904.5 | [Metrics](../../../results/experiments/sa_mt_v1/SA_MT_SE_adLIF/ECG/seed_123/logs/mlp_snn/version_0/metrics.csv) |
| SA-MT | 456 | 310 | 86.3285 | 0.386765 | 88.2742 | 0.315260 | 26,094.6 | [Metrics](../../../results/experiments/sa_mt_v1/SA_MT_SE_adLIF/ECG/seed_456/logs/mlp_snn/version_0/metrics.csv) |
| SA-MT | 789 | 364 | 87.0202 | 0.365402 | 88.7571 | 0.306136 | 27,490.5 | [Metrics](../../../results/experiments/manuscript_v03_main_v1/SA_MT_SE_adLIF/ECG/seed_789/logs/mlp_snn/version_0/metrics.csv) |
| SA-MT | 1011 | 397 | 86.7743 | 0.347669 | 88.0828 | 0.308056 | 25,388.4 | [Metrics](../../../results/experiments/manuscript_v03_main_v1/SA_MT_SE_adLIF/ECG/seed_1011/logs/mlp_snn/version_0/metrics.csv) |
| LT-DTH | 42 | 249 | 86.5129 | 0.358781 | 88.3281 | 0.312366 | 31,382.5 | [Metrics](../../../results/not_improved/LT_DTH_SE_adLIF/ECG/seed_42/logs/mlp_snn/version_0/metrics.csv) |
| LT-DTH | 123 | 324 | 86.7487 | 0.358060 | 87.1130 | 0.344622 | 29,454.8 | [Metrics](../../../results/not_improved/LT_DTH_SE_adLIF/ECG/seed_123/logs/mlp_snn/version_0/metrics.csv) |
| LT-DTH | 456 | 321 | 86.1363 | 0.386280 | 87.5764 | 0.325303 | 28,529.4 | [Metrics](../../../results/not_improved/LT_DTH_SE_adLIF/ECG/seed_456/logs/mlp_snn/version_0/metrics.csv) |
| LT-DTH | 789 | 329 | 86.9946 | 0.352352 | 87.4913 | 0.335057 | 29,446.7 | [Metrics](../../../results/experiments/manuscript_v03_main_v1/LT_DTH_SE_adLIF/ECG/seed_789/logs/mlp_snn/version_0/metrics.csv) |
| LT-DTH | 1011 | 327 | 86.4976 | 0.361577 | 88.7086 | 0.302485 | 31,730.0 | [Metrics](../../../results/experiments/manuscript_v03_main_v1/LT_DTH_SE_adLIF/ECG/seed_1011/logs/mlp_snn/version_0/metrics.csv) |
