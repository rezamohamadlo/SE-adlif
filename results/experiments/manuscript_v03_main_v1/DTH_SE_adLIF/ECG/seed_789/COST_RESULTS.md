# Test-set activity and forward costs

Validation-selected checkpoint; no training. See `COST_RESULTS.json` for provenance and exact counts.

| Measurement | Value |
|---|---:|
| total_parameters | 4768.000000 |
| trainable_parameters | 4690.000000 |
| spikes_total_per_sample | 25796.673759 |
| spikes_l1_per_sample | 10157.262411 |
| spikes_l2_per_sample | 15639.411348 |
| firing_l1_percent | 21.686870 |
| firing_l2_percent | 33.391860 |
| synops_per_sample | 1387499.787234 |
| analog_input_dense_macs_per_sample | 187344.000000 |
| dense_gflops_test_padded | 0.011053 |
| arithmetic_gflops_test_padded | 0.014678 |
| logical_gops_test_padded | 0.015150 |
| forward_ms_per_sample | 37.525682 |

Activity is per stored sequence (including minimum padding/burn-in); compute includes batch padding.
ECG SynOps exclude analog input; arithmetic/logical estimates are not exact full end-to-end FLOPs or energy.
