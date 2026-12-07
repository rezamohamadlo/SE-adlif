# Quantitative evidence for Contribution 4

Positive coefficients associate higher values of a feature with greater paired CE benefit, defined as CE of the parent minus CE of the variant. CE is computed within dataset. The three seed columns reproduce the saved fits in seed order. The sample SD describes variation across three training seeds. Associations are conditional on the trained checkpoints and the assessed cohorts.

## Adjusted feature associations

| Dataset | Variant / parent | Predictor | Valid n | Seed 42 | Seed 123 | Seed 456 | Mean ± sample SD | Saved interval | Same direction |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SHD* | AMT / MT | Fast/slow contrast | 1631 | −0.00749 | −0.04611 | +0.06789 | +0.00476 ± 0.05798 | [−0.02662, +0.05440] | No |
| SHD* | AMT / MT | Autocorr. decay (ms) | 1631 | −0.02379 | +0.09233 | +0.01177 | +0.02677 ± 0.05949 | [+0.00304, +0.06377] | No |
| SHD* | MT-TC / MT | Fast/slow contrast | 1631 | +0.02204 | +0.01049 | +0.00477 | +0.01243 ± 0.00880 | [−0.05693, +0.07856] | Yes |
| SHD* | MT-TC / MT | Autocorr. decay (ms) | 1631 | +0.05570 | +0.08215 | −0.04659 | +0.03042 ± 0.06799 | [−0.00886, +0.11190] | No |
| SHD* | SA-MT / MT | Fast/slow contrast | 1631 | −0.03590 | −0.03308 | +0.00999 | −0.01966 ± 0.02572 | [−0.04762, +0.00122] | No |
| SHD* | SA-MT / MT | Autocorr. decay (ms) | 1631 | +0.09686 | +0.03909 | −0.03894 | +0.03234 ± 0.06815 | [+0.00539, +0.07885] | No |
| SHD* | LT-DTH / DTH | Fast/slow contrast | 1631 | −0.02390 | −0.00897 | +0.00277 | −0.01003 ± 0.01336 | [−0.06178, +0.02417] | No |
| SHD* | LT-DTH / DTH | Autocorr. decay (ms) | 1631 | −0.06648 | +0.03137 | −0.00698 | −0.01403 ± 0.04931 | [−0.05394, +0.00890] | No |
| SSC | AMT / MT | Fast/slow contrast | 9979 | +0.02449 | −0.00719 | +0.01820 | +0.01183 ± 0.01677 | [−0.02266, +0.04472] | No |
| SSC | AMT / MT | Autocorr. decay (ms) | 9979 | −0.01515 | +0.02215 | −0.00891 | −0.00064 ± 0.01998 | [−0.02801, +0.02709] | No |
| SSC | MT-TC / MT | Fast/slow contrast | 9979 | +0.00378 | −0.00046 | +0.04199 | +0.01510 ± 0.02338 | [−0.02336, +0.05030] | No |
| SSC | MT-TC / MT | Autocorr. decay (ms) | 9979 | +0.00450 | −0.00583 | −0.01333 | −0.00488 ± 0.00895 | [−0.02962, +0.02110] | No |
| SSC | SA-MT / MT | Fast/slow contrast | 9979 | −0.00334 | −0.01113 | +0.01643 | +0.00065 ± 0.01421 | [−0.03225, +0.03470] | No |
| SSC | SA-MT / MT | Autocorr. decay (ms) | 9979 | +0.02111 | +0.04558 | +0.00813 | +0.02494 ± 0.01901 | [−0.00281, +0.05244] | Yes |
| SSC | LT-DTH / DTH | Fast/slow contrast | 9979 | −0.01021 | −0.00861 | −0.00882 | −0.00921 ± 0.00087 | [−0.04821, +0.03079] | Yes |
| SSC | LT-DTH / DTH | Autocorr. decay (ms) | 9979 | +0.02620 | −0.01775 | −0.02701 | −0.00619 ± 0.02842 | [−0.03250, +0.01661] | No |
| ECG | AMT / MT | Fast/slow contrast | 30 | −0.00765 | −0.00559 | +0.05779 | +0.01485 ± 0.03720 | — | No (descriptive) |
| ECG | AMT / MT | Autocorr. decay (steps) | 30 | +0.01788 | −0.00637 | −0.00434 | +0.00239 ± 0.01345 | — | No (descriptive) |
| ECG | MT-TC / MT | Fast/slow contrast | 30 | −0.07441 | −0.04824 | +0.00486 | −0.03926 ± 0.04039 | — | No (descriptive) |
| ECG | MT-TC / MT | Autocorr. decay (steps) | 30 | +0.03095 | +0.01085 | +0.01438 | +0.01873 ± 0.01074 | — | Yes (descriptive) |
| ECG | SA-MT / MT | Fast/slow contrast | 30 | −0.04822 | +0.01990 | −0.04198 | −0.02343 ± 0.03766 | — | No (descriptive) |
| ECG | SA-MT / MT | Autocorr. decay (steps) | 30 | +0.02125 | −0.01027 | +0.02516 | +0.01205 ± 0.01943 | — | No (descriptive) |
| ECG | LT-DTH / DTH | Fast/slow contrast | 30 | −0.04114 | +0.02122 | −0.07757 | −0.03250 ± 0.04996 | — | No (descriptive) |
| ECG | LT-DTH / DTH | Autocorr. decay (steps) | 30 | −0.01087 | +0.01588 | −0.01192 | −0.00230 ± 0.01576 | — | No (descriptive) |

Coefficients are reported per original-cohort standard deviation of each predictor. SHD* and SSC use the saved speaker-clustered approximate percentile intervals, adjusted within their original two-feature per-pair and eight-feature across-pair families, respectively. Their nominal per-interval coverage is 97.5% and 99.375%, targeting 95% within each family. SSC has 9,979 joint complete cases. ECG uses the saved descriptive fits for 30 records. The displayed ECG direction is a sign check across the three estimates. No patient-level interval is available.

AMT and SA-MT have positive adjusted autocorrelation intervals on SHD*, with mixed signs across the three training seeds. The SHD* AMT interval for fast/slow contrast and the LT-DTH interval for autocorrelation include zero. The available coefficients do not support choosing a mechanism from an input feature or attributing a performance difference to a feature causally.

## Input feature coverage and distribution

| Dataset | Feature | Valid / total | Censored / invalid / missing | Q25 | Median | Q75 |
| --- | --- | --- | --- | --- | --- | --- |
| SHD* | Mean input activity (events/s) | 1631 / 1631 | 0 / 0 / 0 | 8663.3188 | 11106.6667 | 13269.8760 |
| SHD* | Fast/slow contrast | 1631 / 1631 | 0 / 0 / 0 | 0.3332 | 0.5543 | 0.9036 |
| SHD* | Autocorr. decay (ms) | 1631 / 1631 | 0 / 0 / 0 | 60.0000 | 76.0000 | 100.0000 |
| SSC | Mean input activity (events/s) | 9981 / 9981 | 0 / 0 / 0 | 6806.6038 | 8318.2731 | 10055.4435 |
| SSC | Fast/slow contrast | 9981 / 9981 | 0 / 0 / 0 | 1.0427 | 1.3760 | 1.7836 |
| SSC | Autocorr. decay (ms) | 9979 / 9981 | 2 / 0 / 0 | 64.0000 | 84.0000 | 104.0000 |
| ECG | Mean input activity (events/step) | 30 / 30 | 0 / 0 / 0 | 0.2462 | 0.2959 | 0.4825 |
| ECG | Fast/slow contrast | 30 / 30 | 0 / 0 / 0 | 0.8538 | 1.3988 | 1.5590 |
| ECG | Autocorr. decay (steps) | 30 / 30 | 0 / 0 / 0 | 8.0000 | 9.0000 | 10.0000 |

Mean input activity appears in the descriptive distribution and in the original adjustment design where estimable. The archived table supplies no separate activity–benefit coefficient. The two censored SSC autocorrelation observations are excluded from the feature summary and the joint association fits.

Source records are [the saved coefficients](../../../results/experiments/adaptation_stage8_synthesis_v1/ASSOCIATIONS.csv), [the saved input feature distributions](../../../results/experiments/adaptation_stage8_synthesis_v1/FEATURE_DISTRIBUTIONS.csv), and [the saved study synthesis and methods](../../../results/experiments/adaptation_stage8_synthesis_v1/SUMMARY.md).
