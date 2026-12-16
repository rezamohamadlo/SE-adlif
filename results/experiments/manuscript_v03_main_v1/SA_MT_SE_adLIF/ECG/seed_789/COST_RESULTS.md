# Test-set activity and forward costs

Validation-selected checkpoint; no training. See `COST_RESULTS.json` for provenance and exact counts.

| Measurement | Value |
|---|---:|
| total_parameters | 4908.000000 |
| trainable_parameters | 4830.000000 |
| spikes_total_per_sample | 27490.460993 |
| spikes_l1_per_sample | 11287.163121 |
| spikes_l2_per_sample | 16203.297872 |
| firing_l1_percent | 24.099332 |
| firing_l2_percent | 34.595819 |
| synops_per_sample | 1492476.893617 |
| analog_input_dense_macs_per_sample | 187344.000000 |
| dense_gflops_test_padded | 0.011053 |
| arithmetic_gflops_test_padded | 0.014407 |
| logical_gops_test_padded | 0.014696 |
| forward_ms_per_sample | 39.818891 |

Activity is per stored sequence (including minimum padding/burn-in); compute includes batch padding.
ECG SynOps exclude analog input; arithmetic/logical estimates are not exact full end-to-end FLOPs or energy.
