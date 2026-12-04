# komlos-split

Safe Rust implementation (with Python bindings and a Dafny 4 formal proof) of the **Guo-Fang-Lu Spectral-Potential Walk** for Komlós discrepancy from Nikhil Bansal's exposition ([`arXiv:2609.33215`](https://arxiv.org/abs/2609.33215), Sep 2026; primary algorithm by Guo, Fang, & Lu, [`arXiv:2609.23540`](https://arxiv.org/abs/2609.23540)), benchmarked head-to-head against the **Gram-Schmidt Walk** (STOC 2018), **Greedy**, and **Rademacher random signs**.

## Overview

Given an `m × n` matrix `A` with unit-norm columns (`‖A[:, j]‖₂ <= 1`), the Komlós discrepancy problem asks for a sign vector `x` in `{-1, +1}^n` minimizing `‖Ax‖∞`. Applications include covariate-balanced A/B testing, dataset coreset splitting, and low-bit rounding.

Implemented algorithms (zero `unsafe`, zero external linear-algebra crates):
- `guo_fang_lu_walk`: Full implementation of Sections 2, 3.1, and 4 of `arXiv:2609.33215`: rank-1-sum spectral potential `W_t` with `p_ij = a_ij^2`, Section 4 heavy-entry untracking (`a_ij^2 > q_i / K`), and Lemma 3 spectral subspaces `H1` (blocking top spectrum `F` of `W_t`, including `d(lambda)/dh = 0`) and `H2` (bounding `M = D^{-1/2} U D^{-1/2}` so `d^2(lambda)/dh^2 <= 0`).
- `gram_schmidt_walk`: Gram-Schmidt Walk (Bansal, Dadush, Garg, & Lovett, STOC 2018).
- `greedy_split`: Online greedy L-infinity sign assignment.
- `rademacher_split`: Uniform random `±1` baseline.

## Benchmarks

### 1. Core Matrix Families (`cargo run --release --example profile_study`)

Full reproducible table in [`BENCHMARK_STUDY.md`](BENCHMARK_STUDY.md), averaged over 3–5 seeds per regime (lower `‖Ax‖∞` is better):

| Matrix Family | Rademacher ‖Ax‖∞ | Greedy ‖Ax‖∞ | Gram-Schmidt ‖Ax‖∞ | Guo-Fang-Lu ‖Ax‖∞ | Time: Greedy / GSW / GFL |
|---|---:|---:|---:|---:|---:|
| Komlós dense (32×64) | 2.938 | 1.835 | 1.345 | **0.951** (−67.6% vs Rand) | 0.00 / 0.70 / 13.62 ms |
| Komlós dense (64×128) | 3.399 | 1.966 | **1.640** | 1.913 (−43.7% vs Rand) | 0.02 / 10.48 / 162.31 ms |
| Komlós dense (128×256) | 3.594 | 2.297 | **1.582** | 2.520 (−29.9% vs Rand) | 0.06 / 170.67 / 1412.37 ms |
| Beck-Fiala k=8 (64×128) | 10.600 | 4.200 | 4.000 | **2.200** (−79.2% vs Rand) | 0.02 / 10.33 / 23.91 ms |
| Beck-Fiala k=12 (128×256) | 14.000 | 5.000 | 4.000 | **3.000** (−78.6% vs Rand) | 0.06 / 170.13 / 827.97 ms |
| A/B Covariates (32×256) | 6.547 | 2.120 | 1.232 | **0.926** (−85.9% vs Rand) | 0.02 / 10.46 / 397.12 ms |
| A/B Covariates (64×256) | 5.140 | 2.313 | **1.242** | 1.569 (−69.5% vs Rand) | 0.03 / 40.83 / 738.29 ms |

### 2. Overconstrained & Prefix-Adversarial Crossover (`cargo run --release --example crossover_study`)

| Regime | Rademacher ‖Ax‖∞ | Greedy ‖Ax‖∞ | Gram-Schmidt (time) | Guo-Fang-Lu η=2.0 (time) | Guo-Fang-Lu η=0.25 (time) |
|---|---:|---:|---:|---:|---:|
| Tall Komlós (128×64) | 1.755 | 1.459 | 1.535 (5.8 ms) | **1.069** (55.8 ms) | 1.363 (1164.3 ms) |
| Tall Komlós (512×64) | 1.269 | 0.886 | 1.211 (19.7 ms) | **0.784** (26.3 ms) | 0.796 (533.2 ms) |
| Tall Komlós (2048×64) | 0.629 | 0.567 | 0.643 (140.5 ms) | **0.508** (**28.1 ms**, 5.0× faster) | 0.516 (488.1 ms) |
| Tall Komlós (4096×64) | 0.444 | 0.411 | 0.478 (514.9 ms) | 0.413 (**55.6 ms**, 9.3× faster) | **0.399** (1057.8 ms) |
| Prefix Adversarial (128×64) | 2.175 | 0.899 | 0.820 (4.8 ms) | **0.807** (**2.9 ms**) | 0.818 (46.0 ms) |
| Prefix Adversarial (1024×64) | 0.857 | **0.515** | 0.619 (34.3 ms) | 0.531 (**18.4 ms**) | 0.529 (315.2 ms) |

**Summary:**
- With full Lemma 3 (`H1` + `H2`) spectral subspace constraints and Section 4 heavy-entry untracking enabled, **Guo-Fang-Lu beats Gram-Schmidt Walk** on Beck-Fiala (`2.2` vs `4.0` at `k=8`; `3.0` vs `4.0` at `k=12`), 32×256 A/B covariates (`0.926` vs `1.232`, −85.9% vs random), 32×64 Komlós (`0.951` vs `1.345`), and **every** tall/overconstrained regime (`m >= 2n`, up to 9.3× faster than GSW at `4096×64`).
- On larger wide dense matrices (`64×128`, `128×256`, `64×256`), **Gram-Schmidt Walk** remains faster and achieves lower discrepancy than GFL's current power-iteration subspace solver.

## Verification

- **Dafny 4 (`spec/invariants.dfy`, Z3: 48 verified, 0 errors, 0 `assume`, 0 `{:axiom}`):** Formally proves every algebraic and structural lemma across Sections 2, 3, 3.1, and 4 of `arXiv:2609.33215`:
  1. **Eq. (1) & Small-Row Completion:** `Eq1_SlackImpliesDiscrepancyBound`, `SmallRowCompletionBound`.
  2. **Lemma 1(ii) & 1(iii):** `Lemma1_ii_LargeToMediumInitialSlack` (`sigma >= 6.5`), `Lemma1_iii_FreezingNeverDecreasesSlack` (`s -> s - 1` monotonicity).
  3. **Eq. (3) Spectral Potential Bound:** `Eq3_Rank1QuadraticFormIdentity`, `Eq3_SpectralBoundLimitsDangerousRows` (`lambda <= 1 ==> 8 * |D_t| <= N_t`).
  4. **Lemma 2 Step Existence:** `Lemma2a_DoubleCountingLargeRows`, `Lemma2b_StepDirectionExists`.
  5. **Lemma 3(a)–(d) & Eq. (5) Subspace Analysis:** `Lemma3a_ResolventTailRatio`, `Lemma3ab_SecondDerivativeNonPositive` (`d^2 lambda / dh^2 <= 0`), `Lemma3c_H1CodimensionBound` (`codim(H1) <= N/100`), `Lemma3d_H2CodimensionBound` (`codim(H2) <= 5N/8`), `Lemma3_CombinedSubspaceDimension` (`dim(H1 ∩ H2) > N/3`).
  6. **Section 3 Orthogonal Progress & Section 4 General Komlós:** `Section3_OrthogonalProgress`, `NormSqBoundedByDim`, `Section4_GeneralKomlosSlackBound`.
- **Rust (`src/lib.rs`, `proptest`, 0 `unsafe`):** Rejects `NaN` / `±Inf`, tests subnormals and `-0.0`, verifies Theorems 4 and 5 numerically in `f64`, and property-tests all 4 algorithms.
- **Scope note:** Continuous-time Itô stochastic calculus is proved in `arXiv:2609.33215`; Dafny proves all discrete/algebraic lemmas over exact `real`/`nat`, while the discretized `f64` Rust linear algebra is property-tested. See [`AUDIT_DOSSIER.md`](AUDIT_DOSSIER.md).

## Python Quickstart (Drop-In A/B & Train/Val Splitter)

Works directly on **pandas DataFrames**, **Polars DataFrames**, **NumPy arrays**, and Python lists, automatically z-scoring heterogeneous features, routing `method="auto"` to `gfl` (`n_features >= 4 * n_samples`) or `gsw` otherwise, and computing Standardized Mean Difference (SMD) diagnostics:

```python
import pandas as pd
import komlos_split

# 1. Two-way A/B split (50/50)
control, treatment, report = komlos_split.split_ab(
    df,                       # pandas / Polars DataFrame or 2D NumPy array
    method="auto",            # auto-routes: gfl for m >= 4n, gsw for n > m
    return_report=True,
)
print(report.summary())

# 2. Custom-ratio train/val split (e.g., 80/20)
train, val, tv_report = komlos_split.train_val_split(df, train_size=0.8, return_report=True)

# 3. Multi-arm A/B/C/D or k-fold CV (any k >= 2: 3, 4, 5, ...)
groups, k_report = komlos_split.split_k(df, k=4, return_report=True)
print(k_report.summary())
```

Verified output from `examples/ab_test_demo.py` (256 users × 24 mixed covariates, 20 simulated A/B trials):
- **Max SMD:** `0.0502` vs. `0.3039` random (**−83.5%**, well below the `0.10` clinical balance threshold).
- **Mean SMD:** `0.0206` vs. `0.0904` random.
- **ATE Estimation RMSE:** `0.1479` vs. `0.5196` random (**91.9% variance reduction**).
- **High-dimensional trial (64 patients × 320 biomarkers, `auto -> gfl`):** Max SMD `0.5815` vs. `0.7316` random (−20.5%).

## Rust Quickstart (Native Parity)

The exact same high-level API (`SplitMethod::Auto`, standardization, `k`-way splitting, and SMD balance metrics) is available natively in Rust and powers the Python bindings:

```rust
use komlos_split::{assign_groups, compute_smd, split_k, SplitMethod};

// Row-major samples: n_samples rows x n_features columns
let samples: Vec<Vec<f64>> = vec![/* ... */];

// 1. Two-way A/B split (returns labels in {0, 1} + resolved method)
let (labels, method_used) = assign_groups(&samples, SplitMethod::Auto, 42)?;
let smd = compute_smd(&samples, &labels)?;
println!("method={method_used:?} max_smd={:.4} mean_smd={:.4}", smd.max_smd, smd.mean_smd);

// 2. Multi-arm k-way split (any k >= 2: 3, 4, 5, ...)
let (k_labels, _) = split_k(&samples, 4, SplitMethod::Auto, 42)?;
```

## Usage

```bash
# Formal verification (48 verified, 0 errors)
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

See [`CITATION.cff`](CITATION.cff) for full citation metadata.
- Guo, S., Fang, E. X., & Lu, J. (2026). *Vector balancing in polynomial time*. [`arXiv:2609.23540`](https://arxiv.org/abs/2609.23540).
- Bansal, N. (2026). *On the Guo-Fang-Lu Algorithm for Komlós Discrepancy*. [`arXiv:2609.33215`](https://arxiv.org/abs/2609.33215).
- Guo, S., Fang, E. X., & Lu, J. (2026). *Vector balancing via directional total variation*. [`arXiv:2609.11189`](https://arxiv.org/abs/2609.11189).
- Guillen, N., & Kobzar, V. A. (2026). *The Komlós conjecture for complex discrepancy*. [`arXiv:2609.15071`](https://arxiv.org/abs/2609.15071).
- Smirnov, G., & Vershynin, R. (2026). *Discrepancy and Fisher information*. [`arXiv:2605.13107`](https://arxiv.org/abs/2605.13107).
- Bansal, N., & Jiang, H. (2025). *Decoupling via Affine Spectral-Independence*. [`arXiv:2508.03961`](https://arxiv.org/abs/2508.03961).
- Bansal, N., Dadush, D., Garg, S., & Lovett, S. (2018). *The Gram-Schmidt Walk: A Cure for the Banaszczyk Blues*. STOC 2018.
- Banaszczyk, W. (1998). *Balancing Vectors and Gaussian Measures of n-Dimensional Convex Bodies*. Random Structures & Algorithms.
- Beck, J., & Fiala, T. (1981). *Integer-Making Theorems*. Discrete Applied Mathematics.

## License

MIT
