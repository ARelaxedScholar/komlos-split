# `komlos-split` — Discrepancy Ablation & Performance Study

Head-to-head comparison of **Guo–Fang–Lu Spectral-Potential Walk (`arXiv:2609.33215`)** against **Rademacher Random Signs**, **Greedy**, and **Gram–Schmidt Walk (STOC 2018)** across 5 trials per regime (lower `||Ax||_inf` is better).

| Matrix Family | Rademacher ‖Ax‖∞ | Greedy ‖Ax‖∞ | Gram–Schmidt ‖Ax‖∞ | Guo–Fang–Lu ‖Ax‖∞ | Time: Greedy / GSW / GFL |
|---|---:|---:|---:|---:|---:|
| Komlós dense (32×64) | 2.938 | 1.835 | 1.345 | **0.951** (+67.6% vs Rand) | 0.00 / 0.70 / 13.62 ms |
| Komlós dense (64×128) | 3.399 | 1.966 | 1.640 | **1.913** (+43.7% vs Rand) | 0.02 / 10.48 / 162.31 ms |
| Komlós dense (128×256) | 3.594 | 2.297 | 1.582 | **2.520** (+29.9% vs Rand) | 0.06 / 170.67 / 1412.37 ms |
| Beck-Fiala k=8 (64×128) | 10.600 | 4.200 | 4.000 | **2.200** (+79.2% vs Rand) | 0.02 / 10.33 / 23.91 ms |
| Beck-Fiala k=12 (128×256) | 14.000 | 5.000 | 4.000 | **3.000** (+78.6% vs Rand) | 0.06 / 170.13 / 827.97 ms |
| A/B Covariates (32×256) | 6.547 | 2.120 | 1.232 | **0.926** (+85.9% vs Rand) | 0.02 / 10.46 / 397.12 ms |
| A/B Covariates (64×256) | 5.140 | 2.313 | 1.242 | **1.569** (+69.5% vs Rand) | 0.03 / 40.83 / 738.29 ms |
