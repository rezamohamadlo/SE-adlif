# Test-set activity and forward costs

Validation-selected checkpoint; no training. See `COST_RESULTS.json` for provenance and exact counts.

| Measurement | Value |
|---|---:|
| total_parameters | 4692.000000 |
| trainable_parameters | 4614.000000 |
| spikes_total_per_sample | 27368.723404 |
| spikes_l1_per_sample | 9389.453901 |
| spikes_l2_per_sample | 17979.269504 |
| firing_l1_percent | 20.047515 |
| firing_l2_percent | 38.387714 |
| synops_per_sample | 1430453.829787 |
| analog_input_dense_macs_per_sample | 187344.000000 |
| dense_gflops_test_padded | 0.011053 |
| arithmetic_gflops_test_padded | 0.013455 |
| logical_gops_test_padded | 0.013740 |
| forward_ms_per_sample | 41.449731 |

Activity is per stored sequence (including minimum padding/burn-in); compute includes batch padding.
ECG SynOps exclude analog input; arithmetic/logical estimates are not exact full end-to-end FLOPs or energy.
