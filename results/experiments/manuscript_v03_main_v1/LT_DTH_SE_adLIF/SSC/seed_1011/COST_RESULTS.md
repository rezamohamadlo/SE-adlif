# Test-set activity and forward costs

Validation-selected checkpoint; no training. See `COST_RESULTS.json` for provenance and exact counts.

| Measurement | Value |
|---|---:|
| total_parameters | 1691358.000000 |
| trainable_parameters | 1689883.000000 |
| spikes_total_per_sample | 46615.413355 |
| spikes_l1_per_sample | 20659.903493 |
| spikes_l2_per_sample | 25955.509862 |
| firing_l1_percent | 9.564770 |
| firing_l2_percent | 12.016440 |
| synops_per_sample | 55372795.014719 |
| analog_input_dense_macs_per_sample | 0.000000 |
| dense_gflops_test_padded | 1.008720 |
| arithmetic_gflops_test_padded | 1.025202 |
| logical_gops_test_padded | 1.027365 |
| forward_ms_per_sample | 2.047021 |

Activity is per stored sequence (including minimum padding/burn-in); compute includes batch padding.
ECG SynOps exclude analog input; arithmetic/logical estimates are not exact full end-to-end FLOPs or energy.
