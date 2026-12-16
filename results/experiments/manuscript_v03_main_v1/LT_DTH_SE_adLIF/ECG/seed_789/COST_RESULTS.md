# Test-set activity and forward costs

Validation-selected checkpoint; no training. See `COST_RESULTS.json` for provenance and exact counts.

| Measurement | Value |
|---|---:|
| total_parameters | 4772.000000 |
| trainable_parameters | 4694.000000 |
| spikes_total_per_sample | 29446.659574 |
| spikes_l1_per_sample | 11731.056738 |
| spikes_l2_per_sample | 17715.602837 |
| firing_l1_percent | 25.047094 |
| firing_l2_percent | 37.824756 |
| synops_per_sample | 1587940.765957 |
| analog_input_dense_macs_per_sample | 187344.000000 |
| dense_gflops_test_padded | 0.011053 |
| arithmetic_gflops_test_padded | 0.014678 |
| logical_gops_test_padded | 0.015151 |
| forward_ms_per_sample | 42.463328 |

Activity is per stored sequence (including minimum padding/burn-in); compute includes batch padding.
ECG SynOps exclude analog input; arithmetic/logical estimates are not exact full end-to-end FLOPs or energy.
