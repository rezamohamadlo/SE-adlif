# Test-set activity and forward costs

Validation-selected checkpoint; no training. See `COST_RESULTS.json` for provenance and exact counts.

| Measurement | Value |
|---|---:|
| total_parameters | 4772.000000 |
| trainable_parameters | 4694.000000 |
| spikes_total_per_sample | 31729.950355 |
| spikes_l1_per_sample | 12778.829787 |
| spikes_l2_per_sample | 18951.120567 |
| firing_l1_percent | 27.284204 |
| firing_l2_percent | 40.462722 |
| synops_per_sample | 1715236.936170 |
| analog_input_dense_macs_per_sample | 187344.000000 |
| dense_gflops_test_padded | 0.011053 |
| arithmetic_gflops_test_padded | 0.014678 |
| logical_gops_test_padded | 0.015151 |
| forward_ms_per_sample | 42.091070 |

Activity is per stored sequence (including minimum padding/burn-in); compute includes batch padding.
ECG SynOps exclude analog input; arithmetic/logical estimates are not exact full end-to-end FLOPs or energy.
