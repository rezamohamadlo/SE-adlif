# Test-set activity and forward costs

Validation-selected checkpoint; no training. See `COST_RESULTS.json` for provenance and exact counts.

| Measurement | Value |
|---|---:|
| total_parameters | 1138916.000000 |
| trainable_parameters | 1138186.000000 |
| spikes_total_per_sample | 10750.194000 |
| spikes_l1_per_sample | 7457.977000 |
| spikes_l2_per_sample | 3292.217000 |
| firing_l1_percent | 43.159589 |
| firing_l2_percent | 19.052182 |
| synops_per_sample | 6500430.890000 |
| analog_input_dense_macs_per_sample | 35389440.000000 |
| dense_gflops_test_padded | 0.228773 |
| arithmetic_gflops_test_padded | 0.229642 |
| logical_gops_test_padded | 0.230631 |
| forward_ms_per_sample | 0.495977 |

Activity is per stored sequence (including minimum padding/burn-in); compute includes batch padding.
ECG SynOps exclude analog input; arithmetic/logical estimates are not exact full end-to-end FLOPs or energy.
Hidden-driven SynOps only. Convolutions and analog first projection counted as dense MACs.
Convolution MACs/sample: 60162048
