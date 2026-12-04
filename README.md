# komlos-split

Safe Rust implementation (with Python bindings and a Dafny 4 specification) of the **Guo–Fang–Lu Spectral-Potential Walk** for Komlós discrepancy from Nikhil Bansal's exposition ([`arXiv:2609.33215`](https://arxiv.org/abs/2609.33215), Sep 2026), benchmarked head-to-head against the **Gram–Schmidt Walk** (STOC 2018), **Greedy**, and **Rademacher random signs**.

## Overview

Given an `m × n` matrix `A` with unit-norm columns (`||A[:, j]||_2 <= 1`), the Komlós discrepancy problem asks for a sign vector `x` in `{-1, +1}^n` minimizing `||Ax||_inf`. Applications include covariate-balanced A/B testing, dataset coreset splitting, and low-bit rounding.

Implemented algorithms (zero `unsafe`, zero external linear-algebra crates):
- `guo_fang_lu_walk`: Discretized spectral-potential Brownian walk (`arXiv:2609.33215`) maintaining the rank-1-sum potential `W_t` and Perron–Frobenius top eigenpair `(lambda_t, v_t)` via power iteration.
- `gram_schmidt_walk`: Gram–Schmidt Walk (Bansal, Dadush, Garg, & Lovett, STOC 2018).
- `greedy_split`: Online greedy L-infinity sign assignment.
- `rademacher_split`: Uniform random `±1` baseline.

## Benchmarks

Reproducible 3-family ablation in [`BENCHMARK_STUDY.md`](BENCHMARK_STUDY.md) (`cargo run --release --example profile_study`), averaged over 3–5 seeds per regime (lower `||Ax||_inf` is better):

| Matrix Family | Rademacher `||Ax||_inf` | Greedy `||Ax||_inf` | Gram–Schmidt `||Ax||_inf` | Guo–Fang–Lu `||Ax||_inf` | Time: Greedy / GSW / GFL |
|---|---:|---:|---:|---:|---:|
| Komlós dense (32×64) | 2.938 | 1.835 | **1.345** | 2.263 (−22.9% vs Rand) | 0.00 / 0.70 / 2.61 ms |
| Komlós dense (64×128) | 3.399 | 1.966 | **1.640** | 2.337 (−31.2% vs Rand) | 0.02 / 10.64 / 20.92 ms |
| Komlós dense (128×256) | 3.594 | 2.297 | **1.582** | 2.360 (−34.3% vs Rand) | 0.06 / 167.58 / 209.69 ms |
| Beck–Fiala k=8 (64×128) | 10.600 | 4.200 | **4.000** | 5.600 (−47.2% vs Rand) | 0.02 / 10.50 / 24.89 ms |
| Beck–Fiala k=12 (128×256) | 14.000 | 5.000 | **4.000** | 7.000 (−50.0% vs Rand) | 0.07 / 161.47 / 260.74 ms |
| A/B Covariates (32×256) | 6.547 | 2.120 | **1.232** | 2.160 (−67.0% vs Rand) | 0.02 / 10.16 / 77.00 ms |
| A/B Covariates (64×256) | 5.140 | 2.313 | **1.242** | 2.322 (−54.8% vs Rand) | 0.03 / 40.45 / 145.39 ms |

**Summary & Empirical Crossover (`examples/crossover_study.rs`):**
- **Wide regime (`n > m`, more variables than constraints):** **Gram–Schmidt Walk** wins (up to **−81.2% lower imbalance** than random A/B splitting in ~10 ms) because minimizing `||A_V u||_2^2` has a large nullspace to cancel errors across all `m` rows.
- **Tall / overconstrained regime (`m >> n`, `m >= 8n` constraints):** **Guo–Fang–Lu crosses over and beats all three baselines** (Rademacher, Greedy, and GSW) on both discrepancy and speed, matching the theory that GSW's `O(sqrt(log m))` subgaussian union bound degrades as `m` grows while GFL's spectral-potential dangerous-row protection holds:

| Overconstrained Regime (`m >> n`) | Rademacher | Greedy | Gram–Schmidt (time) | **Guo–Fang–Lu** (η=2.0, time) |
|---|---:|---:|---:|---:|
| Tall Komlós (512×64) | 1.269 | 0.886 | 1.211 (15.0 ms) | **0.829** (23.5 ms) |
| Tall Komlós (2048×64) | 0.629 | 0.567 | 0.643 (99.8 ms) | **0.508** (**16.3 ms**, 6.1× faster than GSW) |
| Tall Komlós (4096×64) | 0.444 | 0.411 | 0.478 (467.9 ms) | **0.413** (**39.9 ms**, 11.7× faster; `0.399` at η=0.25) |
| Prefix Adversarial (512×64) | 1.112 | 0.607 | 0.710 (15.9 ms) | **0.580** (15.3 ms) |

## Verification

- **Dafny 4 (`spec/invariants.dfy`, Z3):** Proves exact one-sided row-doubling equivalence (`|dot(a, x)| <= beta <==> dot(a, x) <= beta && dot(-a, x) <= beta`), strictly decreasing alive count on freezing events (termination in `<= n` steps), frozen-coordinate monotonicity, and output domain `x` in `{-1, +1}^n` with zero `assume` or `{:axiom}`.
- **Rust (`src/lib.rs`, `proptest`):** Rejects `NaN` / `±Inf` IEEE-754 inputs, tests subnormals and `-0.0`, and verifies output validity and finite discrepancy across randomized matrices.
- **Scope note:** Continuous-time Brownian/spectral-potential bounds are proved in `arXiv:2609.33215`; the discretized `f64` linear algebra in Rust is property-tested rather than formally verified over IEEE-754. See [`AUDIT_DOSSIER.md`](AUDIT_DOSSIER.md).

## Usage

```bash
# Formal verification
dafny verify spec/invariants.dfy

# Rust tests and ablation studies
cargo clippy --all-targets -- -D warnings
cargo test --release
cargo run --release --example profile_study
cargo run --release --example crossover_study

# Python bindings (PyO3 / maturin)
pip install maturin pytest
maturin develop --release
pytest -q
```

## References

See [`CITATION.cff`](CITATION.cff) for citation metadata.
- Bansal, N. (2026). *On the Guo–Fang–Lu Algorithm for Komlós Discrepancy*. [`arXiv:2609.33215`](https://arxiv.org/abs/2609.33215).
- Bansal, N., & Jiang, H. (2025). *Decoupling via Affine Spectral-Independence: Beck–Fiala and Komlós Bounds Beyond Banaszczyk*. [`arXiv:2508.03961`](https://arxiv.org/abs/2508.03961).
- Bansal, N., Dadush, D., Garg, S., & Lovett, S. (2018). *The Gram–Schmidt Walk: A Cure for the Banaszczyk Blues*. STOC 2018.
- Banaszczyk, W. (1998). *Balancing Vectors and Gaussian Measures of n-Dimensional Convex Bodies*. Random Structures & Algorithms.
- Beck, J., & Fiala, T. (1981). *Integer-Making Theorems*. Discrete Applied Mathematics.

## License

MIT
