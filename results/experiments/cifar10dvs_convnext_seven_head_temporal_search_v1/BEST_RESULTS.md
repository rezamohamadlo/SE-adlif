# Seven-head CIFAR10-DVS validation search

Cutoff 2026-12-27T07:00:00+03:30. The table shows the best completed screening checkpoint for each model.
Change is measured from each model’s pre-continuation validation result. The original DTH screen used seed 36007.
The new matched screens use seed 41011 and validation-based selection. Five-seed confirmation remains pending.

| Model | Best recipe | Seed | Clean train | Validation | Change (pp) |
|---|---|---:|---:|---:|---:|
| SE_adLIF | medium_encoder | 41011 | 100.00% | 85.67% | +0.78 |
| DTH_SE_adLIF | selected_rates_jitter96 | 41011 | 100.00% | 85.61% | +0.83 |
| LT_DTH_SE_adLIF | medium_encoder | 41011 | 100.00% | 85.61% | +0.61 |
| MT_SE_adLIF | slow_encoder | 41011 | 100.00% | 85.39% | +0.83 |
| MT_TC_SE_adLIF | medium_encoder | 41011 | 100.00% | 85.78% | +1.50 |
| AMT_SE_adLIF | slow_encoder | 41011 | 100.00% | 86.11% | +0.94 |
| SA_MT_SE_adLIF | medium_encoder | 41011 | 100.00% | 85.72% | +0.56 |
