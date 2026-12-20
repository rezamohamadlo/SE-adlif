# Test-set activity and forward costs

Validation-selected checkpoint; no training. See `COST_RESULTS.json` for provenance and exact counts.

| Measurement | Value |
|---|---:|
| total_parameters | 1141076.000000 |
| trainable_parameters | 1140346.000000 |
| spikes_total_per_sample | 8431.833000 |
| spikes_l1_per_sample | 5535.845000 |
| spikes_l2_per_sample | 2895.988000 |
| firing_l1_percent | 32.036140 |
| firing_l2_percent | 16.759190 |
| synops_per_sample | 4982616.760000 |
| analog_input_dense_macs_per_sample | 35389440.000000 |
| dense_gflops_test_padded | 0.228773 |
| arithmetic_gflops_test_padded | 0.230163 |
| logical_gops_test_padded | 0.231187 |
| forward_ms_per_sample | 0.669005 |

Activity is per stored sequence (including minimum padding/burn-in); compute includes batch padding.
ECG SynOps exclude analog input; arithmetic/logical estimates are not exact full end-to-end FLOPs or energy.
Hidden-driven SynOps only. Convolutions and analog first projection counted as dense MACs.
Convolution MACs/sample: 60162048
