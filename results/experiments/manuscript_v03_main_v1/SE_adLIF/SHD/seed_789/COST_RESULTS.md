# Test-set activity and forward costs

Validation-selected checkpoint; no training. See `COST_RESULTS.json` for provenance and exact counts.

| Measurement | Value |
|---|---:|
| total_parameters | 450760.000000 |
| trainable_parameters | 450020.000000 |
| spikes_total_per_sample | 10813.077297 |
| spikes_l1_per_sample | 9045.879859 |
| spikes_l2_per_sample | 1767.197438 |
| firing_l1_percent | 10.044802 |
| firing_l2_percent | 1.962346 |
| synops_per_sample | 10140246.121908 |
| analog_input_dense_macs_per_sample | 0.000000 |
| dense_gflops_test_padded | 0.242895 |
| arithmetic_gflops_test_padded | 0.247824 |
| logical_gops_test_padded | 0.248414 |
| forward_ms_per_sample | 1.315616 |

Activity is per stored sequence (including minimum padding/burn-in); compute includes batch padding.
ECG SynOps exclude analog input; arithmetic/logical estimates are not exact full end-to-end FLOPs or energy.
