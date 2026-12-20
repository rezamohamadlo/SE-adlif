# Test-set activity and forward costs

Validation-selected checkpoint; no training. See `COST_RESULTS.json` for provenance and exact counts.

| Measurement | Value |
|---|---:|
| total_parameters | 1139644.000000 |
| trainable_parameters | 1138914.000000 |
| spikes_total_per_sample | 10069.610000 |
| spikes_l1_per_sample | 7136.201000 |
| spikes_l2_per_sample | 2933.409000 |
| firing_l1_percent | 41.297459 |
| firing_l2_percent | 16.975747 |
| synops_per_sample | 6140186.490000 |
| analog_input_dense_macs_per_sample | 35389440.000000 |
| dense_gflops_test_padded | 0.228773 |
| arithmetic_gflops_test_padded | 0.230092 |
| logical_gops_test_padded | 0.231150 |
| forward_ms_per_sample | 0.638374 |

Activity is per stored sequence (including minimum padding/burn-in); compute includes batch padding.
ECG SynOps exclude analog input; arithmetic/logical estimates are not exact full end-to-end FLOPs or energy.
Hidden-driven SynOps only. Convolutions and analog first projection counted as dense MACs.
Convolution MACs/sample: 60162048
