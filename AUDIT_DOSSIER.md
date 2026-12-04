# Alignment & Attribution Audit Dossier: komlos-split

**Primary Papers:**
- S. Guo, E. X. Fang, & J. Lu (2026), *Vector balancing in polynomial time* ([arXiv:2609.23540](https://arxiv.org/abs/2609.23540))
- Nikhil Bansal (2026), *On the Guo-Fang-Lu Algorithm for Komlós Discrepancy* ([arXiv:2609.33215](https://arxiv.org/abs/2609.33215))

## Verification Scope & Refinement Boundary

1. **Formally verified in Dafny 4 (`spec/invariants.dfy`, Z3: 44 verified, 0 errors, 0 `assume`, 0 `{:axiom}`):**
   - **Eq. (1) & Small-Row Completion:** `Eq1_SlackImpliesDiscrepancyBound`, `SmallRowCompletionBound`.
   - **Lemma 1(ii) & 1(iii):** `Lemma1_ii_LargeToMediumInitialSlack`, `Lemma1_iii_FreezingNeverDecreasesSlack`.
   - **Eq. (3) Spectral Potential Bound:** `Eq3_Rank1QuadraticFormIdentity`, `Eq3_SpectralBoundLimitsDangerousRows` (`lambda <= 1 ==> 8 * |D_t| <= N_t`).
   - **Lemma 2 Existence:** `Lemma2a_DoubleCountingLargeRows`, `Lemma2b_StepDirectionExists`.
   - **Lemma 3(a)–(d) & Eq. (5):** `Lemma3a_ResolventTailRatio`, `Lemma3ab_SecondDerivativeNonPositive` (`d^2 lambda / dh^2 <= 0`), `Lemma3c_H1CodimensionBound` (`codim(H1) <= N/100`), `Lemma3d_H2CodimensionBound` (`codim(H2) <= 5N/8`), `Lemma3_CombinedSubspaceDimension` (`dim(H1 ∩ H2) > N/3`).
   - **Section 3 Progress & Section 4 General Komlós:** `Section3_OrthogonalProgress`, `NormSqBoundedByDim`, `Section4_GeneralKomlosSlackBound`.

2. **Implemented in Rust (`src/lib.rs`, 0 `unsafe`):**
   - Full Sections 2, 3.1 (`H1` + `H2` spectral subspaces via deflated power iteration), and 4 (`p_ij = a_ij^2` + heavy-entry untracking `a_ij^2 > q_i / K`).
   - Rejects `NaN` and `+/-Inf` IEEE-754 inputs, tests subnormals and `-0.0`, and verifies Theorems 4 and 5 numerically in `f64` alongside randomized `proptest`.

3. **Explicit Refinement Boundary:**
   - Continuous-time Itô stochastic calculus is proved in `arXiv:2609.33215` (not mechanized in Dafny).
   - Dafny proves all 44 algebraic and structural obligations over exact `real` and `nat`; the discretized `f64` Rust linear algebra is property-tested rather than formally verified against IEEE-754 rounding.
