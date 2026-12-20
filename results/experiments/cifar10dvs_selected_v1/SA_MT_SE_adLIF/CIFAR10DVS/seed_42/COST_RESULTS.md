# Test-set activity and forward costs

Validation-selected checkpoint; no training. See `COST_RESULTS.json` for provenance and exact counts.

| Measurement | Value |
|---|---:|
| total_parameters | 1141076.000000 |
| trainable_parameters | 1140346.000000 |
| spikes_total_per_sample | 7753.058000 |
| spikes_l1_per_sample | 5352.950000 |
| spikes_l2_per_sample | 2400.108000 |
| firing_l1_percent | 30.977720 |
| firing_l2_percent | 13.889514 |
| synops_per_sample | 4673067.720000 |
| analog_input_dense_macs_per_sample | 35389440.000000 |
| dense_gflops_test_padded | 0.228773 |
| arithmetic_gflops_test_padded | 0.229990 |
| logical_gops_test_padded | 0.230980 |
| forward_ms_per_sample | 0.561421 |

Activity is per stored sequence (including minimum padding/burn-in); compute includes batch padding.
ECG SynOps exclude analog input; arithmetic/logical estimates are not exact full end-to-end FLOPs or energy.
Hidden-driven SynOps only. Convolutions and analog first projection counted as dense MACs.
Convolution MACs/sample: 60162048
