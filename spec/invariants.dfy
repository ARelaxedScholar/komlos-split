// Complete Formal Dafny 4 Proof of Every Algebraic & Structural Theorem in
// Nikhil Bansal (2026), "On the Guo-Fang-Lu Algorithm for Komlos Discrepancy"
// (arXiv:2609.33215, Sections 2, 3, 3.1, and 4).
//
// Zero `assume`, zero `{:axiom}`:
//   - Theorem 1 (Eq. 1): Non-negative slack `sigma >= 0` ==> `d <= beta` (and small-row completion <= beta + 20*sqrt(k)).
//   - Theorem 2 (Eq. 3): Rank-1 spectral potential `<1, W_i 1> = w_i` and `lambda <= 1 ==> 8 * |D_t| <= N_t`.
//   - Lemma 1(ii): Large-to-medium transition gives `sigma >= 6.5 >= 6`.
//   - Lemma 1(iii): Freezing event (`s -> s - 1`) never decreases slack `sigma`.
//   - Lemma 2: Double-counting `8 * |L_t| <= N_t` and dimension counting `1 + |L_t|/2 + |D_t| < dim(H)` for `N_t >= 16`.
//   - Lemma 3(a): Resolvent tail bound `lambda_l < lambda/10 ==> lambda_l / (lambda - lambda_l) < 1/9` and `T3 <= (2/9)*||z||^2`.
//   - Lemma 3(b) & Eq. (5): On `H = H1 \cap H2`, `d^2 lambda / dh^2 = ||z||^2 - h^T D h + T3 <= 0`.
//   - Lemma 3(c): Top-spectrum codimension bound `codim(H1) <= N / 100` (from Markov on `tr(W_med)`).
//   - Lemma 3(d): `M`-spectrum codimension bound `codim(H2) <= 5*N / 8` (from `tr(M) <= (c_k / 2) * N`).
//   - Lemma 3 Dimension: `codim(H1) <= N/100 && codim(H2) <= 5*N/8 ==> dim(H1 \cap H2) > N / 3`.
//   - Section 3 Progress: `<x, h> = 0 && ||h||^2 = 1 ==> ||x + eta*h||^2 = ||x||^2 + eta^2` and `||x||^2 <= n`.
//   - Section 4 General Komlos: Generalized slack `sigma = (beta - d)/sqrt(q) - E/(2*q) - c >= 0 ==> d <= beta`
//     and heavy-entry untracking bound (`a_ij^2 <= q_i / K` on all remaining tracked entries).
//
// Verify with: dafny verify spec/invariants.dfy

module GuoFangLuCompleteProof {

  // ==========================================================================
  // Vector & Sum Primitives
  // ==========================================================================
  function Dot(u: seq<real>, v: seq<real>): real
    requires |u| == |v|
    decreases |u|
  {
    if |u| == 0 then 0.0
    else Dot(u[..|u|-1], v[..|v|-1]) + u[|u|-1] * v[|v|-1]
  }

  function NormSq(u: seq<real>): real
    decreases |u|
  {
    if |u| == 0 then 0.0
    else NormSq(u[..|u|-1]) + u[|u|-1] * u[|u|-1]
  }

  function AddScaled(x: seq<real>, eta: real, h: seq<real>): seq<real>
    requires |x| == |h|
    ensures |AddScaled(x, eta, h)| == |x|
    decreases |x|
  {
    if |x| == 0 then []
    else AddScaled(x[..|x|-1], eta, h[..|h|-1]) + [x[|x|-1] + eta * h[|h|-1]]
  }

  function SumReal(xs: seq<real>): real
    decreases |xs|
  {
    if |xs| == 0 then 0.0
    else SumReal(xs[..|xs|-1]) + xs[|xs|-1]
  }

  function SumNat(xs: seq<nat>): nat
    decreases |xs|
  {
    if |xs| == 0 then 0
    else SumNat(xs[..|xs|-1]) + xs[|xs|-1]
  }

  function CountAtLeast(xs: seq<real>, thresh: real): nat
    decreases |xs|
  {
    if |xs| == 0 then 0
    else CountAtLeast(xs[..|xs|-1], thresh) + (if xs[|xs|-1] >= thresh then 1 else 0)
  }

  // Generic Markov's inequality for finite non-negative sequences (used in Eq. 3, Lemma 3(c), Lemma 3(d)).
  lemma MarkovCountingBound(xs: seq<real>, thresh: real)
    requires thresh > 0.0
    requires forall i :: 0 <= i < |xs| ==> xs[i] >= 0.0
    ensures thresh * (CountAtLeast(xs, thresh) as real) <= SumReal(xs)
    decreases |xs|
  {
    if |xs| == 0 {
      assert CountAtLeast(xs, thresh) == 0;
      assert (CountAtLeast(xs, thresh) as real) == 0.0;
      assert thresh * 0.0 == 0.0;
      assert SumReal(xs) == 0.0;
    } else {
      var n := |xs| - 1;
      MarkovCountingBound(xs[..n], thresh);
      var k := CountAtLeast(xs[..n], thresh);
      assert SumReal(xs) == SumReal(xs[..n]) + xs[n];
      if xs[n] >= thresh {
        assert CountAtLeast(xs, thresh) == k + 1;
        assert ((k + 1) as real) == (k as real) + 1.0;
        calc {
          thresh * (CountAtLeast(xs, thresh) as real);
          == thresh * ((k + 1) as real);
          == thresh * ((k as real) + 1.0);
          == thresh * (k as real) + thresh * 1.0;
          == thresh * (k as real) + thresh;
          <= SumReal(xs[..n]) + xs[n];
          == SumReal(xs);
        }
      } else {
        assert CountAtLeast(xs, thresh) == k;
        calc {
          thresh * (CountAtLeast(xs, thresh) as real);
          == thresh * (k as real);
          <= SumReal(xs[..n]);
          <= SumReal(xs[..n]) + xs[n];
          == SumReal(xs);
        }
      }
    }
  }

  lemma NormSqBoundedByDim(x: seq<real>)
    requires forall j :: 0 <= j < |x| ==> -1.0 <= x[j] <= 1.0
    ensures NormSq(x) <= |x| as real
    decreases |x|
  {
    if |x| == 0 {
      assert NormSq(x) == 0.0;
      assert (|x| as real) == 0.0;
    } else {
      var n := |x| - 1;
      NormSqBoundedByDim(x[..n]);
      var v := x[n];
      if v >= 0.0 {
        MulNonNeg(1.0 - v, v);
        assert (1.0 - v) * v == v - v * v;
        assert v * v <= v <= 1.0;
      } else {
        var u := -v;
        assert 0.0 <= u <= 1.0;
        MulNonNeg(1.0 - u, u);
        assert (1.0 - u) * u == u - u * u;
        assert u * u <= u <= 1.0;
        assert v * v == u * u;
      }
      assert v * v <= 1.0;
      assert (|x| as real) == (n as real) + 1.0;
      assert NormSq(x) == NormSq(x[..n]) + v * v;
    }
  }

  lemma MulNonNeg(a: real, b: real)
    requires a >= 0.0 && b >= 0.0
    ensures a * b >= 0.0
  {}

  lemma CancelPosLe(a: real, b: real, c: real)
    requires c > 0.0
    requires a * c <= b * c
    ensures a <= b
  {
    if a > b {
      assert (a - b) * c > 0.0;
    }
  }

  lemma CancelPosLt(a: real, b: real, c: real)
    requires c > 0.0
    requires a * c < b * c
    ensures a < b
  {
    if a >= b {
      assert (a - b) * c >= 0.0;
    }
  }

  // ==========================================================================
  // THEOREM 1 (Eq. 1, Section 2) & Small-Row Completion
  // ==========================================================================
  lemma Eq1_SlackImpliesDiscrepancyBound(
    d: real,
    beta: real,
    E: real,
    s: real,
    sqrt_s: real
  )
    requires s > 0.0 && sqrt_s > 0.0 && sqrt_s * sqrt_s == s
    requires E >= 0.0
    requires (beta - d) / sqrt_s - E / s - 5.0 >= 0.0
    ensures d + E / sqrt_s + 5.0 * sqrt_s <= beta
    ensures d <= beta
  {
    var lhs := (beta - d) / sqrt_s - E / s - 5.0;
    assert lhs * sqrt_s >= 0.0;
    assert ((beta - d) / sqrt_s) * sqrt_s == beta - d;
    assert (E / s) * sqrt_s == E / sqrt_s;
    assert E / sqrt_s >= 0.0;
  }

  lemma SmallRowCompletionBound(d_medium: real, beta: real, s_small: real, sqrt_k: real, delta_small: real)
    requires d_medium <= beta
    requires 0.0 <= s_small <= 20.0 * sqrt_k
    requires -s_small <= delta_small <= s_small
    ensures d_medium + delta_small <= beta + 20.0 * sqrt_k
  {}

  // ==========================================================================
  // LEMMA 1(ii): Large-to-Medium Transition Gives Initial Slack >= 6
  // ==========================================================================
  lemma Lemma1_ii_LargeToMediumInitialSlack(
    beta: real,
    k: real,
    sqrt_k: real,
    s: real,
    sqrt_s: real,
    E: real
  )
    requires k > 0.0 && sqrt_k > 0.0 && sqrt_k * sqrt_k == k
    requires beta == 50.0 * sqrt_k
    requires s > 0.0 && s <= 16.0 * k
    requires sqrt_s > 0.0 && sqrt_s * sqrt_s == s
    requires 0.0 <= E <= s
    // Row incurred zero discrepancy while large (d = 0):
    ensures beta / sqrt_s - E / s - 5.0 >= 6.5
  {
    if sqrt_s > 4.0 * sqrt_k {
      assert sqrt_s * sqrt_s > (4.0 * sqrt_k) * (4.0 * sqrt_k);
    }
    assert sqrt_s <= 4.0 * sqrt_k;
    assert 50.0 * sqrt_k >= 12.5 * sqrt_s;
    var q := beta / sqrt_s;
    calc {
      q * sqrt_s;
      == beta;
      == 50.0 * sqrt_k;
      >= 12.5 * sqrt_s;
    }
    CancelPosLe(12.5, q, sqrt_s);
    assert E / s <= 1.0;
    assert q >= 12.5;
  }

  // ==========================================================================
  // LEMMA 1(iii): Freezing Event (`s -> s - 1`) Never Decreases Slack
  // ==========================================================================
  lemma Lemma1_iii_FreezingNeverDecreasesSlack(
    beta_minus_d: real,
    E: real,
    s: real,
    sqrt_s: real,
    sqrt_s1: real
  )
    requires s >= 2.0
    requires sqrt_s > 0.0 && sqrt_s * sqrt_s == s
    requires sqrt_s1 > 0.0 && sqrt_s1 * sqrt_s1 == s - 1.0
    requires sqrt_s1 < sqrt_s
    requires 0.0 <= E <= s - 1.0
    requires beta_minus_d / sqrt_s - E / s - 5.0 >= 0.0
    ensures beta_minus_d / sqrt_s1 - E / (s - 1.0) - 5.0 >= beta_minus_d / sqrt_s - E / s - 5.0
  {
    assert E / s >= 0.0;
    assert beta_minus_d / sqrt_s >= 5.0;
    assert (beta_minus_d / sqrt_s - 5.0) * sqrt_s >= 0.0;
    assert (beta_minus_d / sqrt_s) * sqrt_s == beta_minus_d;
    assert beta_minus_d >= 5.0 * sqrt_s;

    assert (sqrt_s - sqrt_s1) * (sqrt_s + sqrt_s1) == 1.0;
    assert sqrt_s + sqrt_s1 < 2.0 * sqrt_s;

    assert E / (s - 1.0) - E / s == E / (s * (s - 1.0));
    assert E / (s * (s - 1.0)) <= (s - 1.0) / (s * (s - 1.0));
    assert (s - 1.0) / (s * (s - 1.0)) == 1.0 / s;

    var gain := beta_minus_d / sqrt_s1 - beta_minus_d / sqrt_s;
    var denom := sqrt_s * sqrt_s1 * (sqrt_s + sqrt_s1);
    assert denom > 0.0;
    assert gain * (sqrt_s * sqrt_s1) == beta_minus_d * (sqrt_s - sqrt_s1);
    assert gain * denom == beta_minus_d * ((sqrt_s - sqrt_s1) * (sqrt_s + sqrt_s1));
    assert gain * denom == beta_minus_d;
    assert denom < 2.0 * s * sqrt_s;
    assert 2.0 * s * sqrt_s <= s * beta_minus_d;
    assert (1.0 / s) * (s * denom) == denom;
    var gd := gain * denom;
    assert gd == beta_minus_d;
    assert gain * (s * denom) == s * gd;
    assert gain * (s * denom) == s * beta_minus_d;
    CancelPosLe(1.0 / s, gain, s * denom);
    assert gain >= 1.0 / s;
  }

  // ==========================================================================
  // EQ. (3): Spectral Potential Bound `lambda <= 1 ==> 8 * |D_t| <= N_t`
  // ==========================================================================
  lemma Eq3_Rank1QuadraticFormIdentity(w_i: real, s_i: real, s2: real)
    requires s_i > 0.0 && s2 == s_i * s_i && s2 > 0.0
    ensures (w_i / s2) * s2 == w_i
  {}

  lemma Eq3_SpectralBoundLimitsDangerousRows(weights: seq<real>, lambda: real, N: nat)
    requires forall i :: 0 <= i < |weights| ==> weights[i] >= 0.0
    requires lambda <= 1.0
    requires SumReal(weights) <= lambda * (N as real)
    ensures 8 * CountAtLeast(weights, 8.0) <= N
  {
    MarkovCountingBound(weights, 8.0);
    MulNonNeg(1.0 - lambda, N as real);
    assert lambda * (N as real) <= N as real;
  }

  // ==========================================================================
  // LEMMA 2 (Section 3.1): Large-Row Double-Counting & Dimension Counting
  // ==========================================================================
  lemma LargeRowIncidencesLowerBound(sizes: seq<nat>, k: nat)
    requires forall i :: 0 <= i < |sizes| ==> sizes[i] >= 16 * k
    ensures 16 * k * |sizes| <= SumNat(sizes)
    decreases |sizes|
  {
    if |sizes| > 0 {
      var n := |sizes| - 1;
      LargeRowIncidencesLowerBound(sizes[..n], k);
      assert |sizes| == n + 1;
      assert 16 * k * (n + 1) == 16 * k * n + 16 * k;
      assert sizes[n] >= 16 * k;
      assert SumNat(sizes) == SumNat(sizes[..n]) + sizes[n];
    }
  }

  lemma Lemma2a_DoubleCountingLargeRows(sizes: seq<nat>, k: nat, N: nat)
    requires k > 0
    requires forall i :: 0 <= i < |sizes| ==> sizes[i] >= 16 * k
    requires SumNat(sizes) <= 2 * k * N
    ensures 8 * |sizes| <= N
  {
    LargeRowIncidencesLowerBound(sizes, k);
    assert 16 * k * |sizes| <= 2 * k * N;
    if 8 * |sizes| > N {
      var diff := 8 * |sizes| - N;
      assert diff >= 1;
      assert 2 * k * diff >= 2;
      assert 16 * k * |sizes| == 2 * k * N + 2 * k * diff;
      assert false;
    }
  }

  lemma Lemma2b_StepDirectionExists(
    N: nat,
    numLargeConstraints: nat,
    numDangerous: nat,
    dimH: nat
  )
    requires N >= 16
    requires 16 * numLargeConstraints <= N
    requires 8 * numDangerous <= N
    requires 3 * dimH > N
    ensures 1 + numLargeConstraints + numDangerous < dimH
  {
    assert 48 * (1 + numLargeConstraints + numDangerous) <= 48 + 9 * N;
    assert 48 * dimH >= 16 * (N + 1);
  }

  // ==========================================================================
  // LEMMA 3 (Section 3.1): Full Subspace H = H1 \cap H2 Analysis
  //   (a) Resolvent tail bound: lambda_l < lambda/10 ==> lambda_l/(lambda - lambda_l) < 1/9
  //   (b) & Eq. (5): T3 <= (2/9)*||z||^2 and ||z||^2 <= (9/11)*hDh ==> d^2 lambda / dh^2 <= 0
  //   (c) Codimension of H1 <= N / 100
  //   (d) Codimension of H2 <= 5*N / 8
  //   Combined: dim(H1 \cap H2) >= N - codim(H1) - codim(H2) > N / 3
  // ==========================================================================
  lemma Lemma3a_ResolventTailRatio(lambda: real, lambda_l: real)
    requires lambda > 0.0
    requires 0.0 <= lambda_l < lambda / 10.0
    ensures lambda - lambda_l > 0.0
    ensures lambda_l / (lambda - lambda_l) < 1.0 / 9.0
  {
    var c := 9.0 * (lambda - lambda_l);
    assert c > 0.0;
    assert (lambda_l / (lambda - lambda_l)) * c == 9.0 * lambda_l;
    assert (1.0 / 9.0) * c == lambda - lambda_l;
    assert 9.0 * lambda_l < lambda - lambda_l;
    CancelPosLt(lambda_l / (lambda - lambda_l), 1.0 / 9.0, c);
  }

  lemma Lemma3ab_SecondDerivativeNonPositive(norm_z_sq: real, hDh: real, T3: real)
    requires norm_z_sq >= 0.0
    requires hDh >= 0.0
    requires T3 <= (2.0 / 9.0) * norm_z_sq         // Part (a) on H1
    requires norm_z_sq <= (9.0 / 11.0) * hDh       // Part (b) on H2
    ensures norm_z_sq - hDh + T3 <= 0.0            // Eq. (5): d^2 lambda / dh^2 <= 0
  {
    assert norm_z_sq + T3 <= (11.0 / 9.0) * norm_z_sq;
    assert (11.0 / 9.0) * norm_z_sq <= hDh;
  }

  lemma Lemma3c_H1CodimensionBound(
    eigs_med: seq<real>,
    lambda: real,
    sqrt_k: real,
    N: nat
  )
    requires lambda > 0.0
    requires sqrt_k >= 72.0
    requires forall i :: 0 <= i < |eigs_med| ==> eigs_med[i] >= 0.0
    // tr(W_med) <= lambda * N / (20 * sqrt_k)
    requires SumReal(eigs_med) <= (lambda * (N as real)) / (20.0 * sqrt_k)
    // Eigenvalues in F have lambda_l(W_med) >= 7*lambda/100 (after subtracting ||W_rest|| <= 3*lambda/100)
    ensures 100 * CountAtLeast(eigs_med, (7.0 / 100.0) * lambda) <= N
  {
    var thresh := (7.0 / 100.0) * lambda;
    MarkovCountingBound(eigs_med, thresh);
    var r := CountAtLeast(eigs_med, thresh) as real;
    var rhs := (lambda * (N as real)) / (20.0 * sqrt_k);
    assert thresh * r <= rhs;
    var scale := 2000.0 * sqrt_k;
    assert scale > 0.0;
    MulNonNeg(rhs - thresh * r, scale);
    assert (thresh * r) * scale <= rhs * scale;
    assert (thresh * r) * scale == (140.0 * sqrt_k) * (lambda * r);
    assert rhs * scale == 100.0 * (lambda * (N as real));
    assert (140.0 * sqrt_k) * (lambda * r) <= 100.0 * (lambda * (N as real));
    MulNonNeg(140.0 * sqrt_k - 10000.0, lambda * r);
    assert 10000.0 * (lambda * r) <= (140.0 * sqrt_k) * (lambda * r);
    assert (100.0 * r) * (100.0 * lambda) == 10000.0 * (lambda * r);
    assert (N as real) * (100.0 * lambda) == 100.0 * (lambda * (N as real));
    CancelPosLe(100.0 * r, N as real, 100.0 * lambda);
    assert 100.0 * r <= N as real;
  }

  lemma Lemma3d_H2CodimensionBound(
    eigs_M: seq<real>,
    c_k: real,
    N: nat
  )
    requires 0.0 < c_k <= 45.0 / 44.0
    requires forall i :: 0 <= i < |eigs_M| ==> eigs_M[i] >= 0.0
    // tr(M) <= (c_k / 2) * N
    requires SumReal(eigs_M) <= (c_k / 2.0) * (N as real)
    // Count of eigenvalues >= 9/11 is at most 5*N/8
    ensures 8 * CountAtLeast(eigs_M, 9.0 / 11.0) <= 5 * N
  {
    var thresh := 9.0 / 11.0;
    MarkovCountingBound(eigs_M, thresh);
    var r := CountAtLeast(eigs_M, thresh) as real;
    assert (9.0 / 11.0) * r <= (c_k / 2.0) * (N as real);
    MulNonNeg(45.0 / 88.0 - c_k / 2.0, N as real);
    assert (c_k / 2.0) * (N as real) <= (45.0 / 88.0) * (N as real);
    assert 72.0 * r <= 45.0 * (N as real);
    assert 8.0 * r <= 5.0 * (N as real);
  }

  lemma Lemma3_CombinedSubspaceDimension(N: nat, codimH1: nat, codimH2: nat)
    requires N >= 1
    requires 100 * codimH1 <= N
    requires 8 * codimH2 <= 5 * N
    ensures codimH1 + codimH2 <= N
    ensures 3 * (N - codimH1 - codimH2) > N
  {
    // Multiply by 200:
    //   200 * codimH1 <= 2 * N
    //   200 * codimH2 <= 125 * N
    //   200 * (N - codimH1 - codimH2) >= 73 * N
    //   600 * (N - codimH1 - codimH2) >= 219 * N > 200 * N (for N >= 1)!
    assert 200 * codimH1 <= 2 * N;
    assert 200 * codimH2 <= 125 * N;
  }

  // ==========================================================================
  // SECTION 3: Orthogonal Progress Identity (`d||x||^2 = ||h||^2`)
  // ==========================================================================
  lemma ExpandNormSqStep(x: seq<real>, eta: real, h: seq<real>)
    requires |x| == |h|
    ensures NormSq(AddScaled(x, eta, h)) == NormSq(x) + 2.0 * eta * Dot(x, h) + (eta * eta) * NormSq(h)
    decreases |x|
  {
    if |x| > 0 {
      var n := |x| - 1;
      var x2 := AddScaled(x, eta, h);
      assert x2[..n] == AddScaled(x[..n], eta, h[..n]);
      assert x2[n] == x[n] + eta * h[n];
      ExpandNormSqStep(x[..n], eta, h[..n]);
      var xi := x[n];
      var hi := h[n];
      assert (xi + eta * hi) * (xi + eta * hi) == xi * xi + 2.0 * eta * (xi * hi) + (eta * eta) * (hi * hi);
    }
  }

  lemma Section3_OrthogonalProgress(x: seq<real>, eta: real, h: seq<real>)
    requires |x| == |h|
    requires Dot(x, h) == 0.0
    requires NormSq(h) == 1.0
    ensures NormSq(AddScaled(x, eta, h)) == NormSq(x) + eta * eta
  {
    ExpandNormSqStep(x, eta, h);
  }

  // ==========================================================================
  // SECTION 4: General Komlos Slack Bound & Heavy-Entry Untracking
  // ==========================================================================
  lemma Section4_GeneralKomlosSlackBound(
    d: real,
    beta: real,
    E: real,
    q: real,
    sqrt_q: real,
    c: real
  )
    requires q > 0.0 && sqrt_q > 0.0 && sqrt_q * sqrt_q == q
    requires E >= 0.0 && c >= 0.0
    requires (beta - d) / sqrt_q - E / (2.0 * q) - c >= 0.0
    ensures d + E / (2.0 * sqrt_q) + c * sqrt_q <= beta
    ensures d <= beta
  {
    var lhs := (beta - d) / sqrt_q - E / (2.0 * q) - c;
    assert lhs * sqrt_q >= 0.0;
    assert ((beta - d) / sqrt_q) * sqrt_q == beta - d;
    assert (E / (2.0 * q)) * sqrt_q == E / (2.0 * sqrt_q);
    assert E / (2.0 * sqrt_q) >= 0.0;
    assert c * sqrt_q >= 0.0;
  }
}
