# `komlos-split` — Discrepancy Ablation & Performance Study

Head-to-head comparison of **Guo–Fang–Lu Spectral-Potential Walk (`arXiv:2609.33215`)** against **Rademacher Random Signs**, **Greedy**, and **Gram–Schmidt Walk (STOC 2018)** across 5 trials per regime (lower `||Ax||_inf` is better).

| Matrix Family | Rademacher `||Ax||_inf` | Greedy `||Ax||_inf` | Gram-Schmidt `||Ax||_inf` | Guo-Fang-Lu `||Ax||_inf` | Time: Greedy / GSW / GFL |
|---|---:|---:|---:|---:|---:|
| Komlós dense (32×64) | 2.938 | 1.835 | 1.345 | **2.263** (+22.9% vs Rand) | 0.00 / 0.70 / 2.61 ms |
| Komlós dense (64×128) | 3.399 | 1.966 | 1.640 | **2.337** (+31.2% vs Rand) | 0.02 / 10.64 / 20.92 ms |
| Komlós dense (128×256) | 3.594 | 2.297 | 1.582 | **2.360** (+34.3% vs Rand) | 0.06 / 167.58 / 209.69 ms |
| Beck-Fiala k=8 (64×128) | 10.600 | 4.200 | 4.000 | **5.600** (+47.2% vs Rand) | 0.02 / 10.50 / 24.89 ms |
| Beck-Fiala k=12 (128×256) | 14.000 | 5.000 | 4.000 | **7.000** (+50.0% vs Rand) | 0.07 / 161.47 / 260.74 ms |
| A/B Covariates (32×256) | 6.547 | 2.120 | 1.232 | **2.160** (+67.0% vs Rand) | 0.02 / 10.16 / 77.00 ms |
| A/B Covariates (64×256) | 5.140 | 2.313 | 1.242 | **2.322** (+54.8% vs Rand) | 0.03 / 40.45 / 145.39 ms |
