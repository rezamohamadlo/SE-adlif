# Test-set activity and forward costs

Validation-selected checkpoint; no training. See `COST_RESULTS.json` for provenance and exact counts.

| Measurement | Value |
|---|---:|
| total_parameters | 1139640.000000 |
| trainable_parameters | 1138910.000000 |
| spikes_total_per_sample | 8921.073000 |
| spikes_l1_per_sample | 5856.556000 |
| spikes_l2_per_sample | 3064.517000 |
| firing_l1_percent | 33.892106 |
| firing_l2_percent | 17.734473 |
| synops_per_sample | 5280598.250000 |
| analog_input_dense_macs_per_sample | 35389440.000000 |
| dense_gflops_test_padded | 0.228773 |
| arithmetic_gflops_test_padded | 0.230092 |
| logical_gops_test_padded | 0.231150 |
| forward_ms_per_sample | 0.737487 |

Activity is per stored sequence (including minimum padding/burn-in); compute includes batch padding.
ECG SynOps exclude analog input; arithmetic/logical estimates are not exact full end-to-end FLOPs or energy.
Hidden-driven SynOps only. Convolutions and analog first projection counted as dense MACs.
Convolution MACs/sample: 60162048
