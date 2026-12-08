# Reference SE-adLIF evidence for manuscript v03

The matched reference covers three seeds per dataset. The three newly completed ECG reference runs match the shared ECG study settings. Earlier ECG reference runs remain listed as historical evidence. The reference denotes the locally trained implementation of the published SE-adLIF architecture.

## Accuracy and supervised cross-entropy by seed

Validation scores are from the epoch selected by validation accuracy. Best epochs are zero-based. The test columns give ordinary accuracy and supervised CE. The ECG runs marked Matched use the new reference checkpoints. Earlier test values were visible during development.

| Dataset | Seed | Protocol | Completed epochs | Best epoch | Untransformed validation accuracy (%) | Untransformed validation CE | Ordinary test accuracy (%) | Ordinary test CE | Evidence |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SHD* | 42 | Matched | 300 | 261 | 99.1416 | 0.063479 | 92.9329 | 0.622011 | [Record](../../../results/valid/reference/SHD/seed_42/REFERENCE_RESULT.json) |
| SHD* | 123 | Matched | 300 | 204 | 99.3869 | 0.038375 | 92.8887 | 0.616454 | [Record](../../../results/valid/reference/SHD/seed_123/REFERENCE_RESULT.json) |
| SHD* | 456 | Matched | 300 | 243 | 99.0803 | 0.070487 | 93.6396 | 0.589467 | [Record](../../../results/valid/reference/SHD/seed_456/REFERENCE_RESULT.json) |
| SSC | 42 | Matched | 40 | 18 | 82.2162 | 0.601614 | 80.6938 | 0.670582 | [Record](../../../results/valid/reference/SSC/seed_42/REFERENCE_RESULT.json) |
| SSC | 123 | Matched | 40 | 13 | 81.8155 | 0.596326 | 80.3258 | 0.668418 | [Record](../../../results/valid/reference/SSC/seed_123/REFERENCE_RESULT.json) |
| SSC | 456 | Matched | 40 | 27 | 81.9958 | 0.633121 | 80.3797 | 0.704944 | [Record](../../../results/valid/reference/SSC/seed_456/REFERENCE_RESULT.json) |
| ECG | 42 | Matched | 400 | 267 | 86.3413 | 0.361738 | 88.1292 | 0.311869 | [Record](../../../results/experiments/manuscript_v03_main_v1/SE_adLIF/ECG/seed_42/COST_RESULTS.json) |
| ECG | 123 | Matched | 400 | 351 | 87.4046 | 0.348009 | 88.0038 | 0.320586 | [Record](../../../results/experiments/manuscript_v03_main_v1/SE_adLIF/ECG/seed_123/COST_RESULTS.json) |
| ECG | 456 | Matched | 400 | 270 | 86.2465 | 0.380773 | 88.4426 | 0.309161 | [Record](../../../results/experiments/manuscript_v03_main_v1/SE_adLIF/ECG/seed_456/COST_RESULTS.json) |
| ECG | 42 | Historical | 383 | 267 | 86.3413 | 0.361738 | 88.1292 | 0.311869 | [Record](../../../results/valid/reference/ECG/seed_42/REFERENCE_RESULT.json) |
| ECG | 123 | Historical | 283 | 232 | 86.1850 | 0.376484 | 88.7250 | 0.304461 | [Record](../../../results/valid/reference/ECG/seed_123/REFERENCE_RESULT.json) |
| ECG | 456 | Historical | 185 | 168 | 84.7707 | 0.400340 | 88.1128 | 0.318649 | [Record](../../../results/valid/reference/ECG/seed_456/REFERENCE_RESULT.json) |

Each matched reference checkpoint is linked to its validation history, final test result and cost record. SSC seed 42 was tested separately using the saved validation-selected checkpoint. Each of the new ECG references completed 400 epochs with batch size 64 and early stopping disabled. The test-data hash matches the corresponding saved MT record for every reference.

The historical ECG records use a different training budget or stopping rule. Seed 42 completed 383 epochs as recorded in its training configuration and history. Seeds 123 and 456 used early stopping and completed 283 and 185 of 400 epochs. The summary and paired comparisons use the new matched ECG reference set.

## Saved hidden activity and compute

Values are per stored test sequence, except trainable and total parameter counts and per-layer firing percentages. Estimated operations and recorded forward time have different scopes. Forward time is descriptive across measurement sessions. The ECG input-projection convention remains in effect.

| Dataset | Seed | Protocol | Parameters (total / trainable) | Hidden spikes | Firing L1 / L2 (%) | SynOps (millions) | Arithmetic GFLOPs | Forward ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SHD* | 42 | Matched | 450,760 / 450,020 | 11199.3 | 10.25 / 2.19 | 10.350 | 0.2478 | 1.233 |
| SHD* | 123 | Matched | 450,760 / 450,020 | 10026.0 | 8.88 / 2.25 | 9.487 | 0.2478 | 1.237 |
| SHD* | 456 | Matched | 450,760 / 450,020 | 9872.0 | 8.97 / 1.99 | 9.455 | 0.2478 | 1.254 |
| SSC | 42 | Matched | 1,689,910 / 1,688,435 | 45261.4 | 8.97 / 11.98 | 53.482 | 1.0196 | 1.325 |
| SSC | 123 | Matched | 1,689,910 / 1,688,435 | 43681.2 | 8.49 / 11.73 | 51.578 | 1.0196 | 1.456 |
| SSC | 456 | Matched | 1,689,910 / 1,688,435 | 46960.9 | 9.10 / 12.64 | 54.950 | 1.0196 | 1.436 |
| ECG | 42 | Matched | 4,692 / 4,614 | 28303.5 | 25.04 / 35.39 | 1.540 | 0.0135 | 28.185 |
| ECG | 123 | Matched | 4,692 / 4,614 | 25906.1 | 20.61 / 34.70 | 1.377 | 0.0135 | 30.162 |
| ECG | 456 | Matched | 4,692 / 4,614 | 26612.3 | 21.54 / 35.28 | 1.420 | 0.0135 | 29.558 |
| ECG | 42 | Historical | 4,692 / 4,614 | 28303.5 | 25.04 / 35.39 | 1.540 | 0.0135 | 38.640 |
| ECG | 123 | Historical | 4,692 / 4,614 | 25118.6 | 20.46 / 33.18 | 1.342 | 0.0135 | 33.380 |
| ECG | 456 | Historical | 4,692 / 4,614 | 24579.2 | 19.61 / 32.86 | 1.307 | 0.0135 | 29.602 |

## Provisional main performance table

Mean ± sample SD across the fixed seeds 42, 123 and 456. Values are within-dataset. The ECG reference row uses the new matched runs. The comparison combines these with ordinary test results already observed during development.

| Dataset | Model | n | Untransformed validation accuracy (%) | Untransformed validation CE | Ordinary test accuracy (%) | Ordinary test CE |
| --- | --- | --- | --- | --- | --- | --- |
| SHD* | SE-adLIF | 3 | 99.203 ± 0.162 | 0.05745 ± 0.01688 | 93.154 ± 0.421 | 0.60931 ± 0.01741 |
| SHD* | MT | 3 | 99.264 ± 0.061 | 0.06651 ± 0.02406 | 94.611 ± 0.234 | 0.41981 ± 0.05114 |
| SHD* | DTH | 3 | 99.080 ± 0.061 | 0.06554 ± 0.01552 | 94.494 ± 0.518 | 0.40960 ± 0.07000 |
| SHD* | AMT | 3 | 99.019 ± 0.106 | 0.07386 ± 0.02263 | 92.712 ± 1.940 | 0.59148 ± 0.27908 |
| SHD* | MT-TC | 3 | 99.183 ± 0.094 | 0.06859 ± 0.01114 | 93.802 ± 0.950 | 0.51359 ± 0.09703 |
| SHD* | SA-MT | 3 | 99.142 ± 0.245 | 0.07081 ± 0.02463 | 93.728 ± 0.521 | 0.51386 ± 0.09366 |
| SHD* | LT-DTH | 3 | 99.142 ± 0.319 | 0.05724 ± 0.00160 | 93.978 ± 0.627 | 0.48910 ± 0.10277 |
| SSC | SE-adLIF | 3 | 82.009 ± 0.201 | 0.61035 ± 0.01989 | 80.466 ± 0.199 | 0.68131 ± 0.02049 |
| SSC | MT | 3 | 82.153 ± 0.272 | 0.62163 ± 0.01627 | 80.071 ± 0.137 | 0.70919 ± 0.02607 |
| SSC | DTH | 3 | 81.578 ± 0.347 | 0.64109 ± 0.02391 | 79.955 ± 0.462 | 0.71790 ± 0.04239 |
| SSC | AMT | 3 | 82.046 ± 0.174 | 0.62539 ± 0.02095 | 80.255 ± 0.185 | 0.69790 ± 0.02481 |
| SSC | MT-TC | 3 | 82.113 ± 0.180 | 0.61543 ± 0.01767 | 80.143 ± 0.110 | 0.69244 ± 0.01961 |
| SSC | SA-MT | 3 | 81.882 ± 0.065 | 0.62747 ± 0.01245 | 80.097 ± 0.245 | 0.70018 ± 0.01527 |
| SSC | LT-DTH | 3 | 81.592 ± 0.050 | 0.62592 ± 0.01909 | 80.170 ± 0.195 | 0.69262 ± 0.01063 |
| ECG | SE-adLIF | 3 | 86.664 ± 0.643 | 0.36351 ± 0.01645 | 88.192 ± 0.226 | 0.31387 ± 0.00597 |
| ECG | MT | 3 | 86.240 ± 0.071 | 0.37311 ± 0.00363 | 87.810 ± 0.485 | 0.32844 ± 0.01247 |
| ECG | DTH | 3 | 86.028 ± 0.229 | 0.38115 ± 0.00277 | 87.630 ± 0.313 | 0.33296 ± 0.00317 |
| ECG | AMT | 3 | 86.566 ± 0.175 | 0.36689 ± 0.00647 | 87.830 ± 0.181 | 0.32911 ± 0.00590 |
| ECG | MT-TC | 3 | 86.100 ± 0.361 | 0.38236 ± 0.01366 | 88.130 ± 0.438 | 0.31645 ± 0.01141 |
| ECG | SA-MT | 3 | 86.422 ± 0.444 | 0.37079 ± 0.01792 | 88.392 ± 0.219 | 0.31255 ± 0.00853 |
| ECG | LT-DTH | 3 | 86.466 ± 0.309 | 0.36771 ± 0.01609 | 87.673 ± 0.613 | 0.32743 ± 0.01623 |

## Paired performance by direct parent

Each seed entry is variant minus parent accuracy in percentage points, followed by parent minus variant CE. Positive values favor the variant. Means and sample SDs are calculated directly from the three saved paired differences. Inference over training seeds is deferred to the agreed final comparison. Speech and ECG use separate CE definitions.

| Dataset | Variant / parent | Split | Seed 42 | Seed 123 | Seed 456 | Accuracy gap (pp) | CE benefit |
| --- | --- | --- | --- | --- | --- | --- | --- |
| SHD* | AMT / MT | Untransformed validation | −0.368 / +0.0215 | −0.123 / +0.0050 | −0.245 / −0.0485 | −0.245 ± 0.123 | −0.00734 ± 0.03660 |
| SHD* | AMT / MT | Historical test | −0.398 / +0.1137 | −3.887 / −0.4349 | −1.413 / −0.1939 | −1.899 ± 1.795 | −0.17167 ± 0.27498 |
| SHD* | MT-TC / MT | Untransformed validation | −0.184 / +0.0128 | +0.000 / −0.0079 | −0.061 / −0.0111 | −0.082 ± 0.094 | −0.00208 ± 0.01295 |
| SHD* | MT-TC / MT | Historical test | −0.133 / −0.0030 | −1.678 / −0.1730 | −0.618 / −0.1054 | −0.810 ± 0.791 | −0.09378 ± 0.08559 |
| SHD* | SA-MT / MT | Untransformed validation | −0.368 / −0.0022 | −0.061 / −0.0125 | +0.061 / +0.0018 | −0.123 ± 0.221 | −0.00430 ± 0.00734 |
| SHD* | SA-MT / MT | Historical test | −0.707 / −0.0817 | −1.369 / −0.1474 | −0.574 / −0.0531 | −0.883 ± 0.426 | −0.09405 ± 0.04834 |
| SHD* | LT-DTH / DTH | Untransformed validation | −0.184 / −0.0059 | −0.123 / +0.0057 | +0.490 / +0.0251 | +0.061 ± 0.373 | +0.00830 ± 0.01570 |
| SHD* | LT-DTH / DTH | Historical test | −0.044 / +0.0053 | −1.458 / −0.2342 | −0.044 / −0.0095 | −0.515 ± 0.816 | −0.07950 ± 0.13422 |
| SSC | AMT / MT | Untransformed validation | +0.250 / −0.0346 | −0.050 / +0.0157 | −0.521 / +0.0076 | −0.107 ± 0.389 | −0.00375 ± 0.02702 |
| SSC | AMT / MT | Historical test | +0.231 / −0.0225 | +0.471 / +0.0486 | −0.147 / +0.0077 | +0.185 ± 0.312 | +0.01130 ± 0.03566 |
| SSC | MT-TC / MT | Untransformed validation | +0.210 / +0.0089 | +0.230 / +0.0329 | −0.561 / −0.0233 | −0.040 ± 0.451 | +0.00620 ± 0.02820 |
| SSC | MT-TC / MT | Historical test | +0.113 / +0.0337 | +0.069 / +0.0337 | +0.034 / −0.0171 | +0.072 ± 0.039 | +0.01675 ± 0.02935 |
| SSC | SA-MT / MT | Untransformed validation | −0.180 / −0.0012 | −0.050 / +0.0079 | −0.581 / −0.0242 | −0.271 ± 0.277 | −0.00584 ± 0.01657 |
| SSC | SA-MT / MT | Historical test | +0.128 / +0.0188 | +0.343 / +0.0370 | −0.393 / −0.0288 | +0.026 ± 0.378 | +0.00902 ± 0.03398 |
| SSC | LT-DTH / DTH | Untransformed validation | −0.190 / +0.0203 | −0.170 / +0.0427 | +0.401 / −0.0175 | +0.013 ± 0.336 | +0.01518 ± 0.03041 |
| SSC | LT-DTH / DTH | Historical test | −0.515 / +0.0151 | +0.412 / +0.0721 | +0.751 / −0.0114 | +0.216 ± 0.655 | +0.02528 ± 0.04270 |
| ECG | AMT / MT | Untransformed validation | +0.131 / −0.0016 | +0.290 / +0.0047 | +0.556 / +0.0156 | +0.325 ± 0.215 | +0.00622 ± 0.00867 |
| ECG | AMT / MT | Historical test | +0.391 / +0.0102 | −0.365 / −0.0111 | +0.035 / −0.0011 | +0.021 ± 0.378 | −0.00067 ± 0.01069 |
| ECG | MT-TC / MT | Untransformed validation | −0.169 / −0.0185 | +0.164 / +0.0032 | −0.415 / −0.0125 | −0.140 ± 0.291 | −0.00925 ± 0.01121 |
| ECG | MT-TC / MT | Historical test | +0.521 / +0.0185 | −0.202 / −0.0003 | +0.642 / +0.0178 | +0.320 ± 0.456 | +0.01199 ± 0.01068 |
| ECG | SA-MT / MT | Untransformed validation | −0.215 / −0.0017 | +0.597 / +0.0184 | +0.161 / −0.0097 | +0.181 ± 0.406 | +0.00232 ± 0.01452 |
| ECG | SA-MT / MT | Historical test | +0.996 / +0.0234 | +0.459 / +0.0183 | +0.294 / +0.0060 | +0.583 ± 0.367 | +0.01589 ± 0.00898 |
| ECG | LT-DTH / DTH | Untransformed validation | +0.643 / +0.0248 | +0.459 / +0.0201 | +0.213 / −0.0046 | +0.438 ± 0.216 | +0.01344 ± 0.01581 |
| ECG | LT-DTH / DTH | Historical test | +0.516 / +0.0170 | −0.697 / −0.0091 | +0.309 / +0.0087 | +0.043 ± 0.649 | +0.00553 ± 0.01337 |

## Paired performance of the parent models against SE-adLIF

Each dataset uses the same three seeds. Positive values favor MT or DTH relative to the reference. ECG uses the new matched reference histories.

| Dataset | Model vs. SE-adLIF | Split | Seed 42 | Seed 123 | Seed 456 | Accuracy gap (pp) | CE benefit |
| --- | --- | --- | --- | --- | --- | --- | --- |
| SHD* | MT | Untransformed validation | +0.123 / −0.0304 | −0.184 / −0.0186 | +0.245 / +0.0218 | +0.061 ± 0.221 | −0.00907 ± 0.02739 |
| SHD* | MT | Ordinary test | +1.943 / +0.1757 | +1.634 / +0.1642 | +0.795 / +0.2286 | +1.458 ± 0.594 | +0.18950 ± 0.03436 |
| SHD* | DTH | Untransformed validation | −0.000 / +0.0108 | −0.307 / −0.0228 | −0.061 / −0.0123 | −0.123 ± 0.162 | −0.00809 ± 0.01720 |
| SHD* | DTH | Ordinary test | +1.767 / +0.2343 | +1.988 / +0.2633 | +0.265 / +0.1015 | +1.340 ± 0.937 | +0.19971 ± 0.08624 |
| SSC | MT | Untransformed validation | −0.220 / −0.0105 | +0.180 / −0.0441 | +0.471 / +0.0207 | +0.144 ± 0.347 | −0.01128 ± 0.03240 |
| SSC | MT | Ordinary test | −0.687 / −0.0329 | −0.348 / −0.0692 | −0.152 / +0.0185 | −0.396 ± 0.271 | −0.02788 ± 0.04408 |
| SSC | DTH | Untransformed validation | −0.381 / −0.0255 | −0.100 / −0.0724 | −0.812 / +0.0056 | −0.431 ± 0.358 | −0.03074 ± 0.03927 |
| SSC | DTH | Ordinary test | −0.231 / −0.0257 | −0.486 / −0.0983 | −0.819 / +0.0143 | −0.512 ± 0.295 | −0.03659 ± 0.05708 |
| ECG | MT | Untransformed validation | −0.095 / −0.0107 | −1.097 / −0.0218 | −0.079 / +0.0038 | −0.424 ± 0.583 | −0.00961 ± 0.01283 |
| ECG | MT | Ordinary test | −0.867 / −0.0310 | +0.183 / −0.0007 | −0.462 / −0.0121 | −0.382 ± 0.530 | −0.01457 ± 0.01531 |
| ECG | DTH | Untransformed validation | −0.471 / −0.0219 | −1.115 / −0.0301 | −0.323 / −0.0009 | −0.636 ± 0.421 | −0.01764 ± 0.01508 |
| ECG | DTH | Ordinary test | −0.317 / −0.0175 | −0.194 / −0.0149 | −1.175 / −0.0248 | −0.562 ± 0.534 | −0.01909 ± 0.00515 |

Source records include the [matched SHD* reference](../../../results/valid/reference/SHD/RESULTS.md), [matched SSC reference](../../../results/valid/reference/SSC/RESULTS.md), [historical ECG reference](../../../results/valid/reference/ECG/RESULTS.md), [stage-8 validation rows](../../../results/experiments/adaptation_stage8_synthesis_v1/VALIDATION_PER_SEED.csv), [new reference ECG run inputs and test costs](evidence-map.json), and [stage-8 test and cost records](../../../results/experiments/adaptation_stage8_synthesis_v1/COST_RECORDS.json). Linked per-run histories and checksums are listed in [the evidence map](evidence-map.json).
