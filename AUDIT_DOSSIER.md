# Alignment & Attribution Audit Dossier — komlos-split

**Primary Paper:** Nikhil Bansal (2026), *On the Guo–Fang–Lu Algorithm for Komlós Discrepancy* ([arXiv:2609.33215](https://arxiv.org/abs/2609.33215)), exposing the polynomial-time spectral-potential walk of Guo, Fang, and Lu (2026).

## Verification Scope & Trust Boundary
1. **Formally verified in Dafny 4 (`spec/invariants.dfy`, Z3, zero `assume` / zero `{:axiom}`):**
   - Output domain invariant: every output coordinate is strictly in `{-1, +1}`.
   - Frozen-coordinate monotonicity: once a coordinate freezes at `-1` or `+1`, it is never modified again.
   - Termination of the freezing walk in at most `n` freezing events (`decreases AliveCount(frozen)`).
   - Exact equivalence of one-sided row doubling (`|dot(a, x)| <= beta <==> dot(a, x) <= beta && dot(-a, x) <= beta`).
2. **Verified via Rust `proptest` & IEEE-754 guards (`src/lib.rs`):**
   - Rejects `NaN` and `+/-Inf` inputs before any floating-point linear algebra runs.
   - Tests subnormals (`f64::MIN_POSITIVE / 2.0`), `-0.0`, and extreme finite scales.
   - Discretized spectral-potential step updates and power-iteration Perron–Frobenius eigenvector estimation execute in IEEE-754 `f64` (not proved in Dafny over `real`; asymptotic $O(1)$ / $O(\sqrt{k})$ continuous-time Brownian guarantees are proved in `arXiv:2609.33215`).
3. **Attribution:** Credits Guo–Fang–Lu (2026), Bansal (2026), Bansal–Jiang (2025/2026), Bansal–Dadush–Garg–Lovett (2018), Banaszczyk (1998), and Beck–Fiala (1981) in `CITATION.cff` and `README.md`.
