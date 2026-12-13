# Test-set activity and forward costs

Validation-selected checkpoint; no training. See `COST_RESULTS.json` for provenance and exact counts.

| Measurement | Value |
|---|---:|
| total_parameters | 450760.000000 |
| trainable_parameters | 450020.000000 |
| spikes_total_per_sample | 10617.601148 |
| spikes_l1_per_sample | 8752.220406 |
| spikes_l2_per_sample | 1865.380742 |
| firing_l1_percent | 9.718714 |
| firing_l2_percent | 2.071372 |
| synops_per_sample | 9967355.530035 |
| analog_input_dense_macs_per_sample | 0.000000 |
| dense_gflops_test_padded | 0.242895 |
| arithmetic_gflops_test_padded | 0.247824 |
| logical_gops_test_padded | 0.248414 |
| forward_ms_per_sample | 1.275655 |

Activity is per stored sequence (including minimum padding/burn-in); compute includes batch padding.
ECG SynOps exclude analog input; arithmetic/logical estimates are not exact full end-to-end FLOPs or energy.
