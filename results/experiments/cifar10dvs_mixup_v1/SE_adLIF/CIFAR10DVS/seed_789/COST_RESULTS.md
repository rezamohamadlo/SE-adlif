# Test-set activity and forward costs

Validation-selected checkpoint; no training. See `COST_RESULTS.json` for provenance and exact counts.

| Measurement | Value |
|---|---:|
| total_parameters | 1138916.000000 |
| trainable_parameters | 1138186.000000 |
| spikes_total_per_sample | 10059.166000 |
| spikes_l1_per_sample | 7046.007000 |
| spikes_l2_per_sample | 3013.159000 |
| firing_l1_percent | 40.775503 |
| firing_l2_percent | 17.437263 |
| synops_per_sample | 6105785.710000 |
| analog_input_dense_macs_per_sample | 35389440.000000 |
| dense_gflops_test_padded | 0.228773 |
| arithmetic_gflops_test_padded | 0.229642 |
| logical_gops_test_padded | 0.230631 |
| forward_ms_per_sample | 0.494005 |

Activity is per stored sequence (including minimum padding/burn-in); compute includes batch padding.
ECG SynOps exclude analog input; arithmetic/logical estimates are not exact full end-to-end FLOPs or energy.
Hidden-driven SynOps only. Convolutions and analog first projection counted as dense MACs.
Convolution MACs/sample: 60162048
