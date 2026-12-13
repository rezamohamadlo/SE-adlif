# Test-set activity and forward costs

Validation-selected checkpoint; no training. See `COST_RESULTS.json` for provenance and exact counts.

| Measurement | Value |
|---|---:|
| total_parameters | 4692.000000 |
| trainable_parameters | 4614.000000 |
| spikes_total_per_sample | 25357.985816 |
| spikes_l1_per_sample | 9338.361702 |
| spikes_l2_per_sample | 16019.624113 |
| firing_l1_percent | 19.938427 |
| firing_l2_percent | 34.203656 |
| synops_per_sample | 1344536.212766 |
| analog_input_dense_macs_per_sample | 187344.000000 |
| dense_gflops_test_padded | 0.011053 |
| arithmetic_gflops_test_padded | 0.013455 |
| logical_gops_test_padded | 0.013740 |
| forward_ms_per_sample | 28.131027 |

Activity is per stored sequence (including minimum padding/burn-in); compute includes batch padding.
ECG SynOps exclude analog input; arithmetic/logical estimates are not exact full end-to-end FLOPs or energy.
