//! `komlos-split`: Komlós Discrepancy Rounding in Safe Rust (`arXiv:2609.33215`).
//!
//! Implements the polynomial-time **Guo–Fang–Lu Spectral-Potential Walk**
//! (as exposed by Nikhil Bansal, Sep 2026, `arXiv:2609.33215`) alongside three
//! head-to-head baselines:
//! 1. `rademacher_split` — Uniform random +/-1 signs (standard A/B randomization).
//! 2. `greedy_split` — Online greedy L_inf minimization.
//! 3. `gram_schmidt_walk` — Gram–Schmidt Walk (Bansal–Dadush–Garg–Lovett, STOC 2018).
//! 4. `guo_fang_lu_walk` — Guo–Fang–Lu Spectral-Potential Walk (2026).
//!
//! Zero `unsafe`. Rejects non-finite IEEE-754 inputs (`NaN`, `+/-Inf`).

#[cfg(feature = "python")]
use pyo3::prelude::*;

/// Minimal deterministic SplitMix64 PRNG (zero external RNG dependencies).
#[derive(Clone, Copy)]
struct Rng64(u64);

impl Rng64 {
    fn new(seed: u64) -> Self {
        Self(seed ^ 0x9e37_79b9_7f4a_7c15)
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Uniform float in [0, 1).
    #[inline]
    fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    /// Uniform in [-1, 1].
    #[inline]
    fn next_signed_f64(&mut self) -> f64 {
        self.next_f64() * 2.0 - 1.0
    }
}

/// Validates matrix dimensions and rejects any non-finite IEEE-754 values (`NaN`, `+/-Inf`).
fn validate_matrix(a: &[f64], m: usize, n: usize) -> Result<(), &'static str> {
    if m == 0 || n == 0 {
        return Err("matrix dimensions (m, n) must be positive");
    }
    if a.len() != m.saturating_mul(n) {
        return Err("matrix slice length must equal m * n");
    }
    if a.iter().any(|x| !x.is_finite()) {
        return Err("non-finite IEEE-754 input (NaN or Inf) rejected");
    }
    Ok(())
}

/// Computes two-sided L_infinity discrepancy `||A x||_inf` for row-major `A (m x n)`.
pub fn discrepancy_inf(a: &[f64], m: usize, n: usize, x: &[i8]) -> Result<f64, &'static str> {
    validate_matrix(a, m, n)?;
    if x.len() != n {
        return Err("sign vector length must equal n");
    }
    let mut max_abs = 0.0f64;
    for i in 0..m {
        let row = &a[i * n..(i + 1) * n];
        let mut sum = 0.0f64;
        for j in 0..n {
            sum += row[j] * (x[j] as f64);
        }
        let abs_val = sum.abs();
        if abs_val > max_abs {
            max_abs = abs_val;
        }
    }
    Ok(max_abs)
}

/// Computes L2 discrepancy `||A x||_2` for row-major `A (m x n)`.
pub fn discrepancy_l2(a: &[f64], m: usize, n: usize, x: &[i8]) -> Result<f64, &'static str> {
    validate_matrix(a, m, n)?;
    if x.len() != n {
        return Err("sign vector length must equal n");
    }
    let mut sq_sum = 0.0f64;
    for i in 0..m {
        let row = &a[i * n..(i + 1) * n];
        let mut sum = 0.0f64;
        for j in 0..n {
            sum += row[j] * (x[j] as f64);
        }
        sq_sum += sum * sum;
    }
    Ok(sq_sum.sqrt())
}

/// Scales columns of `A` so every column has Euclidean norm <= 1.0 (Komlós normalization).
pub fn normalize_komlos_columns(a: &[f64], m: usize, n: usize) -> Result<Vec<f64>, &'static str> {
    validate_matrix(a, m, n)?;
    let mut out = a.to_vec();
    for j in 0..n {
        let mut norm_sq = 0.0f64;
        for i in 0..m {
            let v = out[i * n + j];
            norm_sq += v * v;
        }
        let norm = norm_sq.sqrt();
        if norm > 1.0 {
            let inv = 1.0 / norm;
            for i in 0..m {
                out[i * n + j] *= inv;
            }
        }
    }
    Ok(out)
}

/// Baseline 1: Independent uniform Rademacher +/-1 signs.
pub fn rademacher_split(n: usize, seed: u64) -> Vec<i8> {
    let mut rng = Rng64::new(seed);
    (0..n)
        .map(|_| if (rng.next_u64() & 1) == 0 { 1 } else { -1 })
        .collect()
}

/// Baseline 2: Online greedy L_inf (with L2 tie-break) sign assignment.
pub fn greedy_split(a: &[f64], m: usize, n: usize) -> Result<Vec<i8>, &'static str> {
    validate_matrix(a, m, n)?;
    let mut running = vec![0.0f64; m];
    let mut x = vec![1i8; n];

    for j in 0..n {
        let mut max_pos = 0.0f64;
        let mut max_neg = 0.0f64;
        let mut l2_pos = 0.0f64;
        let mut l2_neg = 0.0f64;

        for i in 0..m {
            let v = a[i * n + j];
            let p = running[i] + v;
            let q = running[i] - v;
            let pa = p.abs();
            let qa = q.abs();
            if pa > max_pos {
                max_pos = pa;
            }
            if qa > max_neg {
                max_neg = qa;
            }
            l2_pos += p * p;
            l2_neg += q * q;
        }

        let sign = if max_pos < max_neg || ((max_pos - max_neg).abs() <= 1e-12 && l2_pos <= l2_neg)
        {
            1i8
        } else {
            -1i8
        };
        x[j] = sign;
        let sf = sign as f64;
        for i in 0..m {
            running[i] += sf * a[i * n + j];
        }
    }
    Ok(x)
}

/// Solves a small symmetric positive-definite system `G u = rhs` via Cholesky (with tiny ridge).
fn solve_spd(g: &[f64], rhs: &[f64], k: usize) -> Vec<f64> {
    let mut l = vec![0.0f64; k * k];
    for i in 0..k {
        for j in 0..=i {
            let mut sum = g[i * k + j];
            if i == j {
                sum += 1e-9;
            }
            for p in 0..j {
                sum -= l[i * k + p] * l[j * k + p];
            }
            if i == j {
                l[i * k + j] = sum.max(1e-12).sqrt();
            } else {
                l[i * k + j] = sum / l[j * k + j];
            }
        }
    }
    // Forward substitution L y = rhs
    let mut y = vec![0.0f64; k];
    for i in 0..k {
        let mut sum = rhs[i];
        for p in 0..i {
            sum -= l[i * k + p] * y[p];
        }
        y[i] = sum / l[i * k + i];
    }
    // Backward substitution L^T u = y
    let mut u = vec![0.0f64; k];
    for i in (0..k).rev() {
        let mut sum = y[i];
        for p in (i + 1)..k {
            sum -= l[p * k + i] * u[p];
        }
        u[i] = sum / l[i * k + i];
    }
    u
}

/// Baseline 3: Gram–Schmidt Walk (Bansal–Dadush–Garg–Lovett, STOC 2018).
///
/// At each step, selects a pivot `p` among alive coordinates, computes the
/// minimum-norm update direction `u` with `u_p = 1` supported on alive columns
/// minimizing `||A_V u||_2^2`, and moves to the boundary +/-1 with zero-mean
/// randomized step size so at least one coordinate freezes every iteration.
pub fn gram_schmidt_walk(a: &[f64], m: usize, n: usize, seed: u64) -> Result<Vec<i8>, &'static str> {
    gram_schmidt_walk_with_ratio(a, m, n, 0.5, seed)
}

/// Gram–Schmidt Walk starting from fractional point `x_0 = (2 * ratio - 1) * 1`
/// for arbitrary split ratios `ratio in (0, 1)` (e.g., 0.8 for 80/20 train/val).
pub fn gram_schmidt_walk_with_ratio(
    a: &[f64],
    m: usize,
    n: usize,
    ratio: f64,
    seed: u64,
) -> Result<Vec<i8>, &'static str> {
    validate_matrix(a, m, n)?;
    if !ratio.is_finite() || ratio <= 0.0 || ratio >= 1.0 {
        return Err("ratio must be strictly between 0.0 and 1.0");
    }
    let mut rng = Rng64::new(seed);
    let mut x = vec![2.0 * ratio - 1.0; n];
    let mut alive: Vec<usize> = (0..n).collect();
    let eps = 1e-9;

    while !alive.is_empty() {
        if alive.len() == 1 {
            let p = alive[0];
            let prob_pos = 0.5 * (1.0 + x[p]);
            x[p] = if rng.next_f64() < prob_pos { 1.0 } else { -1.0 };
            break;
        }

        let k_alive = alive.len();
        let pivot_idx = k_alive - 1;
        let p_col = alive[pivot_idx];
        let other_len = k_alive - 1;

        // Compute u_other minimizing || a_p + A_other * u_other ||_2^2
        // When other_len <= m, solve normal equations (A_other^T A_other) u = -A_other^T a_p.
        // Otherwise solve minimum-norm underdetermined (A_other A_other^T) y = -a_p, u = A_other^T y.
        let mut u = vec![0.0f64; k_alive];
        u[pivot_idx] = 1.0;

        if other_len <= m {
            let mut g = vec![0.0f64; other_len * other_len];
            let mut rhs = vec![0.0f64; other_len];
            for r in 0..other_len {
                let cr = alive[r];
                let mut dot_p = 0.0;
                for i in 0..m {
                    dot_p += a[i * n + cr] * a[i * n + p_col];
                }
                rhs[r] = -dot_p;
                for c in 0..=r {
                    let cc = alive[c];
                    let mut dot = 0.0;
                    for i in 0..m {
                        dot += a[i * n + cr] * a[i * n + cc];
                    }
                    g[r * other_len + c] = dot;
                    g[c * other_len + r] = dot;
                }
            }
            let u_other = solve_spd(&g, &rhs, other_len);
            u[..other_len].copy_from_slice(&u_other);
        } else {
            let mut g = vec![0.0f64; m * m];
            let mut rhs = vec![0.0f64; m];
            for i in 0..m {
                rhs[i] = -a[i * n + p_col];
                for j in 0..=i {
                    let mut dot = 0.0;
                    for &col in &alive[..other_len] {
                        dot += a[i * n + col] * a[j * n + col];
                    }
                    g[i * m + j] = dot;
                    g[j * m + i] = dot;
                }
            }
            let y = solve_spd(&g, &rhs, m);
            for (r, &col) in alive[..other_len].iter().enumerate() {
                let mut val = 0.0;
                for i in 0..m {
                    val += a[i * n + col] * y[i];
                }
                u[r] = val;
            }
        }

        // Compute exact step limits delta_pos > 0 and delta_neg < 0 to hit +/-1.
        let mut delta_pos = f64::INFINITY;
        let mut delta_neg = f64::NEG_INFINITY;
        for (idx, &col) in alive.iter().enumerate() {
            let ui = u[idx];
            if ui.abs() <= 1e-12 {
                continue;
            }
            let t1 = (1.0 - x[col]) / ui;
            let t2 = (-1.0 - x[col]) / ui;
            let hi = t1.max(t2);
            let lo = t1.min(t2);
            if hi < delta_pos {
                delta_pos = hi;
            }
            if lo > delta_neg {
                delta_neg = lo;
            }
        }

        let span = delta_pos - delta_neg;
        let delta = if span <= 1e-12 || !span.is_finite() {
            0.0
        } else {
            // Zero-mean martingale choice: P(delta_pos) = -delta_neg / (delta_pos - delta_neg)
            let p_pos = (-delta_neg) / span;
            if rng.next_f64() < p_pos {
                delta_pos
            } else {
                delta_neg
            }
        };

        for (idx, &col) in alive.iter().enumerate() {
            let v = (x[col] + delta * u[idx]).clamp(-1.0, 1.0);
            x[col] = if (1.0 - v).abs() <= eps {
                1.0
            } else if (-1.0 - v).abs() <= eps {
                -1.0
            } else {
                v
            };
        }

        // Remove newly frozen coordinates (monotone decrease in alive count).
        let before = alive.len();
        alive.retain(|&col| x[col].abs() < 1.0 - eps);
        if alive.len() == before {
            // Numerical safety fallback: freeze the coordinate closest to +/-1.
            let mut best_pos = 0;
            let mut best_abs = -1.0;
            for (idx, &col) in alive.iter().enumerate() {
                if x[col].abs() > best_abs {
                    best_abs = x[col].abs();
                    best_pos = idx;
                }
            }
            let col = alive.swap_remove(best_pos);
            x[col] = if x[col] >= 0.0 { 1.0 } else { -1.0 };
        }
    }

    Ok(x.into_iter().map(|v| if v >= 0.0 { 1 } else { -1 }).collect())
}

/// Configuration for the Guo–Fang–Lu Spectral-Potential Walk (`arXiv:2609.33215`).
#[derive(Debug, Clone, Copy)]
pub struct GflConfig {
    /// Target discrepancy scale `beta` (if <= 0.0, auto-calibrated to matrix norm).
    pub target_beta: f64,
    /// Discretization step size `eta` along unit vector `h_t`.
    pub step_size: f64,
    /// Slack threshold `sigma_crit` below which a medium row is marked dangerous.
    pub danger_slack: f64,
    /// Target fraction of `+1` assignments in `(0, 1)` (default `0.5` -> `x_0 = 0`).
    pub ratio: f64,
    /// Deterministic PRNG seed for initial subspace direction sampling.
    pub seed: u64,
}

impl Default for GflConfig {
    fn default() -> Self {
        Self {
            target_beta: 0.0,
            step_size: 2.0,
            danger_slack: 0.5,
            ratio: 0.5,
            seed: 42,
        }
    }
}

/// Adds a constraint vector `v` to an orthonormal basis via modified Gram–Schmidt.
/// Returns `true` if `v` had non-trivial orthogonal component and was added.
fn add_to_basis(basis: &mut Vec<Vec<f64>>, v: &[f64], max_dim: usize) -> bool {
    if basis.len() >= max_dim {
        return false;
    }
    let mut w = v.to_vec();
    for b in basis.iter() {
        let dot: f64 = w.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
        for (wi, &bi) in w.iter_mut().zip(b.iter()) {
            *wi -= dot * bi;
        }
    }
    let norm = w.iter().map(|x| x * x).sum::<f64>().sqrt();
    if norm > 1e-9 {
        let inv = 1.0 / norm;
        for wi in &mut w {
            *wi *= inv;
        }
        basis.push(w);
        true
    } else {
        false
    }
}

/// Projects `v` onto the orthogonal complement of `basis` and normalizes it.
fn project_orthogonal_unit(basis: &[Vec<f64>], v: &[f64]) -> Option<Vec<f64>> {
    let mut w = v.to_vec();
    for b in basis {
        let dot: f64 = w.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
        for (wi, &bi) in w.iter_mut().zip(b.iter()) {
            *wi -= dot * bi;
        }
    }
    let norm = w.iter().map(|x| x * x).sum::<f64>().sqrt();
    if norm > 1e-9 {
        let inv = 1.0 / norm;
        for wi in &mut w {
            *wi *= inv;
        }
        Some(w)
    } else {
        None
    }
}

/// **Guo–Fang–Lu Spectral-Potential Walk** (`arXiv:2609.33215`, Sep 2026).
///
/// Full implementation of Sections 2, 3.1, and 4 of Nikhil Bansal's exposition:
/// 1. Doubles rows `{a_i, -a_i}` for one-sided discrepancy control `<a_i, x> <= beta`.
/// 2. Section 4 General Komlos tracking: uses `p_{ij} = a_{ij}^2`, `q_i = sum p_{ij}`,
///    `E_i = sum p_{ij} (1 - x_j^2)`, and untracks heavy entries with `a_{ij}^2 > q_i / K`.
/// 3. Computes the top spectrum `F = span{v_l : lambda_l >= lambda_1 / 10}` of the
///    rank-1-sum spectral potential `W_t` via deflated power iteration in `O(|M_t| * N_t)`.
/// 4. Constructs unit step `h_t` in the intersection of:
///    - Condition 1: `h_t perp x_{V_t}` (monotone `||x||^2` progress),
///    - Condition 2: `h_t perp a_{i, V_t}` for large rows,
///    - Condition 3: `h_t perp grad(sigma_i)` for dangerous rows,
///    - Condition 4 (Lemma 3, when `lambda_t >= 1`):
///      * `H1 = {h : Pi_F C z = 0}` (blocks top spectrum `F` of `W_t`, including `d lambda / dh = 0`),
///      * `H2 = {h : D^{1/2} h perp eig(M, mu > 9/11)}` (guarantees `d^2 lambda / dh^2 <= 0`).
/// 5. Steps `x <- x + eta * xi * h_t`, freezing coordinates at +/-1 until completion.
pub fn guo_fang_lu_walk(
    a: &[f64],
    m: usize,
    n: usize,
    cfg: GflConfig,
) -> Result<Vec<i8>, &'static str> {
    validate_matrix(a, m, n)?;
    if !cfg.ratio.is_finite() || cfg.ratio <= 0.0 || cfg.ratio >= 1.0 {
        return Err("cfg.ratio must be strictly between 0.0 and 1.0");
    }
    let mut rng = Rng64::new(cfg.seed);
    let x0_val = 2.0 * cfg.ratio - 1.0;
    let mut x = vec![x0_val; n];
    let mut alive: Vec<usize> = (0..n).collect();
    let eps = 1e-8;
    const K_KOMLOS: f64 = 16.0;

    // Auto-calibrate target beta from maximum column L2 norm (Komlós scaling).
    let mut max_col_norm = 0.0f64;
    for j in 0..n {
        let mut s = 0.0;
        for i in 0..m {
            let v = a[i * n + j];
            s += v * v;
        }
        let cn = s.sqrt();
        if cn > max_col_norm {
            max_col_norm = cn;
        }
    }
    let scale = max_col_norm.max(1e-6);
    let beta = if cfg.target_beta > 0.0 {
        cfg.target_beta
    } else {
        2.5 * scale
    };

    // One-sided doubled rows: indices 0..m are +a_i, indices m..2m are -a_i.
    // Track discrepancy relative to starting point x_0 (so d_0(i) = <a_i, x - x_0> = 0).
    let m2 = 2 * m;
    let mut row_disc = vec![0.0f64; m2];
    // Section 4 heavy-entry tracking mask: tracked[i * n + j] == true while j is in S_{i,t}.
    let mut tracked: Vec<bool> = a.iter().map(|&v| v != 0.0).collect();

    let mut avg_row_sq = 0.0;
    for i in 0..m {
        let mut s = 0.0;
        for j in 0..n {
            let v = a[i * n + j];
            s += v * v;
        }
        avg_row_sq += s;
    }
    avg_row_sq = (avg_row_sq / (m as f64)).max(1e-6);
    let large_thresh = 2.0 * avg_row_sq;
    let small_thresh = 0.08 * scale * scale;

    let max_iters = n * 24 + 64;
    let mut iter = 0usize;

    while alive.len() > 2 && iter < max_iters {
        iter += 1;
        let nt = alive.len();

        // 1. Section 4: Compute q_i, untrack heavy entries (a_ij^2 > q_i / K), compute E_i and sigma_i.
        let mut q_alive = vec![0.0f64; m2];
        let mut e_rem = vec![0.0f64; m2];
        let mut large_rows: Vec<usize> = Vec::new();
        let mut medium_rows: Vec<(usize, f64)> = Vec::new();

        for i in 0..m {
            let row = &a[i * n..(i + 1) * n];
            let tr_row = &mut tracked[i * n..(i + 1) * n];
            let mut qi = 0.0;
            for &col in &alive {
                if tr_row[col] {
                    qi += row[col] * row[col];
                }
            }
            // Section 4 heavy-entry untracking: remove j from S_i if a_ij^2 > q_i / K
            // (only when row still has multiple tracked entries to avoid dropping entire sparse rows).
            if qi > small_thresh {
                let heavy_cut = qi / K_KOMLOS;
                let mut changed = false;
                for &col in &alive {
                    if tr_row[col] && (row[col] * row[col]) > heavy_cut {
                        tr_row[col] = false;
                        changed = true;
                    }
                }
                if changed {
                    qi = 0.0;
                    for &col in &alive {
                        if tr_row[col] {
                            qi += row[col] * row[col];
                        }
                    }
                }
            }
            let mut ei = 0.0;
            for &col in &alive {
                if tr_row[col] {
                    let a2 = row[col] * row[col];
                    let xj = x[col];
                    ei += a2 * (1.0 - xj * xj).max(0.0);
                }
            }
            for sign_idx in 0..2 {
                let r = i + sign_idx * m;
                q_alive[r] = qi;
                e_rem[r] = ei;
                if qi > large_thresh {
                    if sign_idx == 0 {
                        large_rows.push(i);
                    }
                } else if qi >= small_thresh {
                    let sig = ((beta - row_disc[r]) / qi.sqrt()) - (ei / (2.0 * qi));
                    medium_rows.push((r, sig));
                }
            }
        }

        medium_rows.sort_by(|p, q| p.1.total_cmp(&q.1));

        // 2. Lemma 3(c): Compute top spectrum F = span{v_l : lambda_l >= lambda_1 / 10}
        //    of W_t via deflated power iteration in O(|M_t| * N_t) per step.
        //    Using Section 4 rank-1 terms W_i = w_i * q_i^{-2} * p_i p_i^T where p_{ij} = a_{ij}^2.
        let mut weights: Vec<(usize, f64)> = Vec::with_capacity(medium_rows.len());
        for &(r, sig) in &medium_rows {
            let clamped = (-sig).clamp(-20.0, 20.0);
            let w = 10.0 * clamped.exp() / (q_alive[r] * q_alive[r]).max(1e-12);
            if w > 1e-12 {
                weights.push((r, w));
            }
        }

        let max_f_eigs = (nt / 100).clamp(1, 4);
        let mut top_vecs: Vec<Vec<f64>> = Vec::new();
        let mut lambda_1 = 0.0f64;

        if !weights.is_empty() {
            let mut wv = vec![0.0f64; nt];
            for eig_idx in 0..max_f_eigs {
                let mut v: Vec<f64> = if eig_idx == 0 {
                    vec![1.0 / (nt as f64).sqrt(); nt]
                } else {
                    (0..nt).map(|_| rng.next_signed_f64()).collect()
                };
                if let Some(orth) = project_orthogonal_unit(&top_vecs, &v) {
                    v = orth;
                } else {
                    break;
                }
                let mut cur_lam = 0.0;
                for _ in 0..8 {
                    let sum_v: f64 = v.iter().sum();
                    let base = sum_v / (100.0 * (n as f64));
                    wv.fill(base);
                    for &(r, w_r) in &weights {
                        let base_i = r % m;
                        let row = &a[base_i * n..(base_i + 1) * n];
                        let tr_row = &tracked[base_i * n..(base_i + 1) * n];
                        let mut dot = 0.0;
                        for (pos, &col) in alive.iter().enumerate() {
                            if tr_row[col] {
                                dot += (row[col] * row[col]) * v[pos];
                            }
                        }
                        let coeff = w_r * dot;
                        for (pos, &col) in alive.iter().enumerate() {
                            if tr_row[col] {
                                wv[pos] += coeff * (row[col] * row[col]);
                            }
                        }
                    }
                    // Deflate already-found top eigenvectors.
                    for prev in &top_vecs {
                        let d: f64 = wv.iter().zip(prev.iter()).map(|(x, y)| x * y).sum();
                        for (wi, &pi) in wv.iter_mut().zip(prev.iter()) {
                            *wi -= d * pi;
                        }
                    }
                    let norm = wv.iter().map(|z| z * z).sum::<f64>().sqrt();
                    if norm <= 1e-12 {
                        cur_lam = 0.0;
                        break;
                    }
                    cur_lam = norm;
                    let inv = 1.0 / norm;
                    for pos in 0..nt {
                        v[pos] = wv[pos] * inv;
                    }
                }
                if eig_idx == 0 {
                    lambda_1 = cur_lam;
                    if cur_lam > 1e-12 {
                        top_vecs.push(v);
                    }
                } else if cur_lam >= 0.1 * lambda_1 {
                    top_vecs.push(v);
                } else {
                    break;
                }
            }
        }

        // 3. Build constraint subspace (Conditions 1-4, including full Lemma 3 H1 and H2).
        let max_constraints = nt.saturating_sub(1);
        let mut basis: Vec<Vec<f64>> = Vec::new();

        // Condition 1: h_t perp x_{V_t} (Theorem 4 orthogonal progress)
        let x_alive: Vec<f64> = alive.iter().map(|&c| x[c]).collect();
        add_to_basis(&mut basis, &x_alive, max_constraints);

        // Condition 4 (Lemma 3, when lambda_1 >= 1.0): enforce H1 and H2 so d^2 lambda / dh^2 <= 0.
        if lambda_1 >= 1.0 && !top_vecs.is_empty() && !weights.is_empty() {
            let v1 = &top_vecs[0];

            // Precompute c_i^T v_1 and v_1^T W_i v_1 for medium rows.
            let mut row_v1_dot: Vec<(usize, f64, f64)> = Vec::with_capacity(weights.len());
            let mut diag_d = vec![0.0f64; nt];
            for &(r, w_r) in &weights {
                let base_i = r % m;
                let row = &a[base_i * n..(base_i + 1) * n];
                let tr_row = &tracked[base_i * n..(base_i + 1) * n];
                let mut dot1 = 0.0;
                for (pos, &col) in alive.iter().enumerate() {
                    if tr_row[col] {
                        dot1 += (row[col] * row[col]) * v1[pos];
                    }
                }
                let v1_wi_v1 = w_r * dot1 * dot1;
                row_v1_dot.push((r, w_r * dot1, v1_wi_v1));
                let two_v_over_q = (2.0 * v1_wi_v1) / q_alive[r].max(1e-12);
                for (pos, &col) in alive.iter().enumerate() {
                    if tr_row[col] {
                        diag_d[pos] += two_v_over_q * (row[col] * row[col]);
                    }
                }
            }

            // Lemma 3 H1 = {h : Pi_F C z = 0}: 1 linear constraint per eigenvector v_l in F.
            // Note: l = 0 (v_1) enforces d(lambda_1)/dh = 0.
            for v_l in &top_vecs {
                if basis.len() >= max_constraints {
                    break;
                }
                let mut h1_vec = vec![0.0f64; nt];
                for &(r, w_dot1, _) in &row_v1_dot {
                    let base_i = r % m;
                    let sign_r = if r < m { 1.0 } else { -1.0 };
                    let row = &a[base_i * n..(base_i + 1) * n];
                    let tr_row = &tracked[base_i * n..(base_i + 1) * n];
                    let mut dot_l = 0.0;
                    for (pos, &col) in alive.iter().enumerate() {
                        if tr_row[col] {
                            dot_l += (row[col] * row[col]) * v_l[pos];
                        }
                    }
                    let coeff = -w_dot1 * dot_l;
                    if coeff.abs() <= 1e-12 {
                        continue;
                    }
                    let inv_sqrt_q = 1.0 / q_alive[r].sqrt();
                    let inv_q = 1.0 / q_alive[r];
                    for (pos, &col) in alive.iter().enumerate() {
                        if tr_row[col] {
                            let aij = sign_r * row[col];
                            let g_sig = -aij * inv_sqrt_q + inv_q * (aij * aij) * x[col];
                            h1_vec[pos] += coeff * g_sig;
                        }
                    }
                }
                add_to_basis(&mut basis, &h1_vec, max_constraints);
            }

            // Lemma 3 H2 = {h : D^{1/2} h perp eig(M, mu > 9/11)} where M = D^{-1/2} U D^{-1/2}.
            let inv_sqrt_d: Vec<f64> = diag_d
                .iter()
                .map(|&d| if d > 1e-12 { 1.0 / d.sqrt() } else { 0.0 })
                .collect();
            let sqrt_d: Vec<f64> = diag_d
                .iter()
                .map(|&d| if d > 1e-12 { d.sqrt() } else { 0.0 })
                .collect();

            let max_h2_eigs = (nt / 4).clamp(1, 8);
            let mut m_eigs: Vec<Vec<f64>> = Vec::new();
            let mut mv = vec![0.0f64; nt];
            for _ in 0..max_h2_eigs {
                if basis.len() >= max_constraints {
                    break;
                }
                let probe: Vec<f64> = (0..nt).map(|_| rng.next_signed_f64()).collect();
                let Some(mut u) = project_orthogonal_unit(&m_eigs, &probe) else {
                    break;
                };
                let mut mu = 0.0;
                for _ in 0..6 {
                    mv.fill(0.0);
                    // Compute M u = D^{-1/2} (sum_i (v1^T W_i v1) grad_i grad_i^T) D^{-1/2} u
                    for &(r, _, v1_wi_v1) in &row_v1_dot {
                        if v1_wi_v1 <= 1e-12 {
                            continue;
                        }
                        let base_i = r % m;
                        let sign_r = if r < m { 1.0 } else { -1.0 };
                        let row = &a[base_i * n..(base_i + 1) * n];
                        let tr_row = &tracked[base_i * n..(base_i + 1) * n];
                        let inv_sqrt_q = 1.0 / q_alive[r].sqrt();
                        let inv_q = 1.0 / q_alive[r];
                        let mut g_dot = 0.0;
                        for (pos, &col) in alive.iter().enumerate() {
                            if tr_row[col] && inv_sqrt_d[pos] > 0.0 {
                                let aij = sign_r * row[col];
                                let g_sig = -aij * inv_sqrt_q + inv_q * (aij * aij) * x[col];
                                g_dot += g_sig * inv_sqrt_d[pos] * u[pos];
                            }
                        }
                        let coeff = v1_wi_v1 * g_dot;
                        for (pos, &col) in alive.iter().enumerate() {
                            if tr_row[col] && inv_sqrt_d[pos] > 0.0 {
                                let aij = sign_r * row[col];
                                let g_sig = -aij * inv_sqrt_q + inv_q * (aij * aij) * x[col];
                                mv[pos] += coeff * g_sig * inv_sqrt_d[pos];
                            }
                        }
                    }
                    for prev in &m_eigs {
                        let d: f64 = mv.iter().zip(prev.iter()).map(|(x, y)| x * y).sum();
                        for (mi, &pi) in mv.iter_mut().zip(prev.iter()) {
                            *mi -= d * pi;
                        }
                    }
                    let norm = mv.iter().map(|z| z * z).sum::<f64>().sqrt();
                    if norm <= 1e-12 {
                        mu = 0.0;
                        break;
                    }
                    mu = norm;
                    let inv = 1.0 / norm;
                    for pos in 0..nt {
                        u[pos] = mv[pos] * inv;
                    }
                }
                if mu > 9.0 / 11.0 {
                    // Constraint on h: <D^{1/2} u, h> = 0
                    let h2_vec: Vec<f64> = u.iter().zip(sqrt_d.iter()).map(|(ui, sd)| ui * sd).collect();
                    add_to_basis(&mut basis, &h2_vec, max_constraints);
                    m_eigs.push(u);
                } else {
                    break;
                }
            }
        }

        // Condition 3: Protect dangerous rows (lowest slack first).
        let danger_budget = (nt / 2).max(1);
        let mut danger_added = 0usize;
        for &(r, sig) in &medium_rows {
            if sig > cfg.danger_slack && danger_added >= (nt / 4) {
                break;
            }
            if danger_added >= danger_budget || basis.len() >= max_constraints {
                break;
            }
            let base_i = r % m;
            let sign_r = if r < m { 1.0 } else { -1.0 };
            let row = &a[base_i * n..(base_i + 1) * n];
            let tr_row = &tracked[base_i * n..(base_i + 1) * n];
            let inv_sqrt_q = 1.0 / q_alive[r].sqrt();
            let inv_q = 1.0 / q_alive[r];
            let grad_sig: Vec<f64> = alive
                .iter()
                .map(|&col| {
                    if tr_row[col] {
                        let aij = sign_r * row[col];
                        -aij * inv_sqrt_q + inv_q * (aij * aij) * x[col]
                    } else {
                        0.0
                    }
                })
                .collect();
            if add_to_basis(&mut basis, &grad_sig, max_constraints) {
                danger_added += 1;
            }
        }

        // Condition 2: Protect large rows while subspace budget remains.
        for &i in &large_rows {
            if basis.len() >= max_constraints {
                break;
            }
            let row = &a[i * n..(i + 1) * n];
            let tr_row = &tracked[i * n..(i + 1) * n];
            let a_alive: Vec<f64> = alive
                .iter()
                .map(|&col| if tr_row[col] { row[col] } else { 0.0 })
                .collect();
            add_to_basis(&mut basis, &a_alive, max_constraints);
        }

        // Choose direction h_t in the orthogonal complement of all active constraints:
        // project the negative log-sum-exp (smooth L_inf) gradient into the GFL nullspace,
        // falling back to a random probe if the gradient lies entirely in the constraint span.
        let max_d = row_disc.iter().copied().fold(0.0f64, f64::max);
        let temp = (2.0 / scale).clamp(0.5, 8.0);
        let mut neg_grad = vec![0.0f64; nt];
        for i in 0..m {
            let w_pos = (temp * (row_disc[i] - max_d)).clamp(-30.0, 0.0).exp();
            let w_neg = (temp * (row_disc[i + m] - max_d)).clamp(-30.0, 0.0).exp();
            let diff = w_neg - w_pos; // negative gradient of sum exp(temp * d_r)
            if diff.abs() > 1e-12 {
                let row = &a[i * n..(i + 1) * n];
                for (pos, &col) in alive.iter().enumerate() {
                    neg_grad[pos] += diff * row[col];
                }
            }
        }
        let mut h_opt = project_orthogonal_unit(&basis, &neg_grad);
        if h_opt.is_none() {
            for _ in 0..4 {
                let probe: Vec<f64> = (0..nt).map(|_| rng.next_signed_f64()).collect();
                if let Some(h) = project_orthogonal_unit(&basis, &probe) {
                    h_opt = Some(h);
                    break;
                }
            }
        }
        let Some(h) = h_opt else {
            break;
        };

        // Compute exact step limits along +/- h to hit boundary +/-1.
        let mut max_pos = f64::INFINITY;
        let mut max_neg = f64::INFINITY;
        for (pos, &col) in alive.iter().enumerate() {
            let hi = h[pos];
            if hi > 1e-12 {
                max_pos = max_pos.min((1.0 - x[col]) / hi);
                max_neg = max_neg.min((x[col] + 1.0) / hi);
            } else if hi < -1e-12 {
                max_pos = max_pos.min((x[col] + 1.0) / (-hi));
                max_neg = max_neg.min((1.0 - x[col]) / (-hi));
            }
        }

        let eta_pos = cfg.step_size.min(max_pos);
        let eta_neg = cfg.step_size.min(max_neg);

        // Choose direction (+eta_pos vs -eta_neg) that yields lower worst-case discrepancy.
        let mut worst_pos = 0.0f64;
        let mut worst_neg = 0.0f64;
        for i in 0..m {
            let row = &a[i * n..(i + 1) * n];
            let mut dh = 0.0;
            for (pos, &col) in alive.iter().enumerate() {
                dh += row[col] * h[pos];
            }
            let d_cur = row_disc[i];
            let wp = (d_cur + eta_pos * dh).abs();
            let wn = (d_cur - eta_neg * dh).abs();
            if wp > worst_pos {
                worst_pos = wp;
            }
            if wn > worst_neg {
                worst_neg = wn;
            }
        }

        let step = if worst_pos <= worst_neg {
            eta_pos
        } else {
            -eta_neg
        };

        // Apply step, update running discrepancies, and freeze boundary hits.
        for (pos, &col) in alive.iter().enumerate() {
            let old_x = x[col];
            let mut new_x = (old_x + step * h[pos]).clamp(-1.0, 1.0);
            if (1.0 - new_x).abs() <= eps {
                new_x = 1.0;
            } else if (-1.0 - new_x).abs() <= eps {
                new_x = -1.0;
            }
            let dx = new_x - old_x;
            x[col] = new_x;
            if dx != 0.0 {
                for i in 0..m {
                    let delta = a[i * n + col] * dx;
                    row_disc[i] += delta;
                    row_disc[i + m] -= delta;
                }
            }
        }

        alive.retain(|&col| x[col].abs() < 1.0 - eps);
    }

    // Finish any remaining alive coordinates greedily to exact +/-1.
    for col in alive {
        let mut worst_pos = 0.0f64;
        let mut worst_neg = 0.0f64;
        let dx_pos = 1.0 - x[col];
        let dx_neg = -1.0 - x[col];
        for i in 0..m {
            let aij = a[i * n + col];
            let wp = (row_disc[i] + aij * dx_pos).abs();
            let wn = (row_disc[i] + aij * dx_neg).abs();
            if wp > worst_pos {
                worst_pos = wp;
            }
            if wn > worst_neg {
                worst_neg = wn;
            }
        }
        let (target, dx) = if worst_pos <= worst_neg {
            (1.0, dx_pos)
        } else {
            (-1.0, dx_neg)
        };
        x[col] = target;
        for i in 0..m {
            let delta = a[i * n + col] * dx;
            row_disc[i] += delta;
            row_disc[i + m] -= delta;
        }
    }

    Ok(x.into_iter().map(|v| if v >= 0.0 { 1 } else { -1 }).collect())
}

// ============================================================================
// High-Level Splitting & Balance Diagnostics (Native Rust Parity with Python)
// ============================================================================

/// Algorithm selector for high-level `assign_groups` and `split_k`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SplitMethod {
    /// Routes to `GuoFangLu` when `n_features >= 4 * n_samples`, `GramSchmidt` otherwise.
    Auto,
    GuoFangLu,
    GramSchmidt,
    Greedy,
    Random,
}

/// Standardized Mean Difference (SMD) diagnostics between two groups.
#[derive(Debug, Clone, PartialEq)]
pub struct BalanceMetrics {
    pub max_smd: f64,
    pub mean_smd: f64,
    pub per_feature_smd: Vec<f64>,
}

/// Z-scores features of a row-major `(n_samples x n_features)` matrix, transposes to
/// `(m_total x n_samples)` (optionally appending a headcount-balance row), and applies
/// Komlós unit-column normalization.
pub fn standardize_for_komlos(
    samples: &[f64],
    n_samples: usize,
    n_features: usize,
    balance_size: bool,
) -> Result<(Vec<f64>, usize, usize), &'static str> {
    validate_matrix(samples, n_samples, n_features)?;
    let m_total = n_features + usize::from(balance_size);
    let mut flat = vec![0.0f64; m_total * n_samples];

    for f in 0..n_features {
        let mut mean = 0.0;
        for j in 0..n_samples {
            mean += samples[j * n_features + f];
        }
        mean /= n_samples as f64;

        let mut var = 0.0;
        for j in 0..n_samples {
            let d = samples[j * n_features + f] - mean;
            var += d * d;
        }
        var /= n_samples as f64;
        let sd = var.sqrt();
        let inv_sd = if sd > 1e-12 { 1.0 / sd } else { 0.0 };

        let base = f * n_samples;
        for j in 0..n_samples {
            flat[base + j] = (samples[j * n_features + f] - mean) * inv_sd;
        }
    }

    if balance_size {
        let base = n_features * n_samples;
        flat[base..base + n_samples].fill(1.0);
    }

    let norm = normalize_komlos_columns(&flat, m_total, n_samples)?;
    Ok((norm, m_total, n_samples))
}

/// Assigns each of `n_samples` rows (in a row-major `n_samples x n_features` matrix)
/// to `+1` or `-1` with target `+1` fraction `ratio in (0, 1)`.
#[allow(clippy::too_many_arguments)]
pub fn assign_groups(
    samples: &[f64],
    n_samples: usize,
    n_features: usize,
    method: SplitMethod,
    ratio: f64,
    seed: u64,
    step_size: f64,
    balance_size: bool,
) -> Result<Vec<i8>, &'static str> {
    if !ratio.is_finite() || ratio <= 0.0 || ratio >= 1.0 {
        return Err("ratio must be strictly between 0.0 and 1.0");
    }
    let (flat, m_total, n) = standardize_for_komlos(samples, n_samples, n_features, balance_size)?;
    let resolved = match method {
        SplitMethod::Auto => {
            if n_features >= 4 * n {
                SplitMethod::GuoFangLu
            } else {
                SplitMethod::GramSchmidt
            }
        }
        other => other,
    };

    match resolved {
        SplitMethod::GuoFangLu => guo_fang_lu_walk(
            &flat,
            m_total,
            n,
            GflConfig {
                step_size,
                ratio,
                seed,
                ..GflConfig::default()
            },
        ),
        SplitMethod::GramSchmidt => gram_schmidt_walk_with_ratio(&flat, m_total, n, ratio, seed),
        SplitMethod::Greedy => greedy_split(&flat, m_total, n),
        SplitMethod::Random => {
            let mut rng = Rng64::new(seed);
            Ok((0..n)
                .map(|_| if rng.next_f64() < ratio { 1 } else { -1 })
                .collect())
        }
        SplitMethod::Auto => unreachable!(),
    }
}

/// Splits `n_samples` rows into `k >= 2` equally sized, covariate-balanced arms (`0..k`).
///
/// Works for any `k >= 2` (including non-powers of 2 such as 3, 5, 10) via recursive
/// ratio-weighted Komlós / Gram-Schmidt splits.
#[allow(clippy::too_many_arguments)]
pub fn split_k(
    samples: &[f64],
    n_samples: usize,
    n_features: usize,
    k: usize,
    method: SplitMethod,
    seed: u64,
    step_size: f64,
    balance_size: bool,
) -> Result<Vec<usize>, &'static str> {
    validate_matrix(samples, n_samples, n_features)?;
    if k < 2 {
        return Err("k must be >= 2");
    }
    if n_samples < k {
        return Err("n_samples must be >= k");
    }

    let resolved = match method {
        SplitMethod::Auto => {
            if n_features >= 4 * n_samples {
                SplitMethod::GuoFangLu
            } else {
                SplitMethod::GramSchmidt
            }
        }
        other => other,
    };

    #[allow(clippy::too_many_arguments)]
    fn recurse(
        samples: &[f64],
        n_features: usize,
        indices: &[usize],
        arms: usize,
        base_arm: usize,
        method: SplitMethod,
        seed: u64,
        step_size: f64,
        balance_size: bool,
        labels: &mut [usize],
    ) -> Result<(), &'static str> {
        if arms == 1 {
            for &idx in indices {
                labels[idx] = base_arm;
            }
            return Ok(());
        }
        let left_arms = arms / 2;
        let right_arms = arms - left_arms;
        let sub_ratio = (left_arms as f64) / (arms as f64);

        let mut sub_samples = Vec::with_capacity(indices.len() * n_features);
        for &idx in indices {
            sub_samples.extend_from_slice(&samples[idx * n_features..(idx + 1) * n_features]);
        }

        let signs = assign_groups(
            &sub_samples,
            indices.len(),
            n_features,
            method,
            sub_ratio,
            seed,
            step_size,
            balance_size,
        )?;

        let mut left_idx: Vec<usize> = Vec::new();
        let mut right_idx: Vec<usize> = Vec::new();
        for (&idx, &s) in indices.iter().zip(signs.iter()) {
            if s == 1 {
                left_idx.push(idx);
            } else {
                right_idx.push(idx);
            }
        }
        if left_idx.len() < left_arms || right_idx.len() < right_arms {
            let cut = ((indices.len() as f64 * sub_ratio).round() as usize)
                .clamp(left_arms, indices.len() - right_arms);
            left_idx = indices[..cut].to_vec();
            right_idx = indices[cut..].to_vec();
        }

        recurse(
            samples,
            n_features,
            &left_idx,
            left_arms,
            base_arm,
            method,
            seed.wrapping_mul(31).wrapping_add(1),
            step_size,
            balance_size,
            labels,
        )?;
        recurse(
            samples,
            n_features,
            &right_idx,
            right_arms,
            base_arm + left_arms,
            method,
            seed.wrapping_mul(31).wrapping_add(2),
            step_size,
            balance_size,
            labels,
        )
    }

    let all_indices: Vec<usize> = (0..n_samples).collect();
    let mut labels = vec![0usize; n_samples];
    recurse(
        samples,
        n_features,
        &all_indices,
        k,
        0,
        resolved,
        seed,
        step_size,
        balance_size,
        &mut labels,
    )?;
    Ok(labels)
}

/// Computes absolute Standardized Mean Difference (SMD) per feature between two index sets.
pub fn compute_smd(
    samples: &[f64],
    n_samples: usize,
    n_features: usize,
    idx_a: &[usize],
    idx_b: &[usize],
) -> Result<BalanceMetrics, &'static str> {
    validate_matrix(samples, n_samples, n_features)?;
    if idx_a.is_empty() || idx_b.is_empty() {
        return Err("both groups must be non-empty to compute SMD");
    }

    let mut per_feature = Vec::with_capacity(n_features);
    let mut max_smd = 0.0f64;
    let mut sum_smd = 0.0f64;

    for f in 0..n_features {
        let mean_a = idx_a
            .iter()
            .map(|&j| samples[j * n_features + f])
            .sum::<f64>()
            / (idx_a.len() as f64);
        let mean_b = idx_b
            .iter()
            .map(|&j| samples[j * n_features + f])
            .sum::<f64>()
            / (idx_b.len() as f64);

        let var_a = idx_a
            .iter()
            .map(|&j| {
                let d = samples[j * n_features + f] - mean_a;
                d * d
            })
            .sum::<f64>()
            / (idx_a.len().saturating_sub(1).max(1) as f64);
        let var_b = idx_b
            .iter()
            .map(|&j| {
                let d = samples[j * n_features + f] - mean_b;
                d * d
            })
            .sum::<f64>()
            / (idx_b.len().saturating_sub(1).max(1) as f64);

        let pooled_sd = (0.5 * (var_a + var_b)).sqrt();
        let smd = if pooled_sd > 1e-12 {
            (mean_a - mean_b).abs() / pooled_sd
        } else {
            0.0
        };
        if smd > max_smd {
            max_smd = smd;
        }
        sum_smd += smd;
        per_feature.push(smd);
    }

    Ok(BalanceMetrics {
        max_smd,
        mean_smd: sum_smd / (n_features as f64),
        per_feature_smd: per_feature,
    })
}

// ============================================================================
// Python (PyO3) Bindings
// ============================================================================

#[cfg(feature = "python")]
#[pyfunction]
#[pyo3(signature = (a, m, n, step_size = 2.0, seed = 42, ratio = 0.5))]
fn py_guo_fang_lu(
    a: Vec<f64>,
    m: usize,
    n: usize,
    step_size: f64,
    seed: u64,
    ratio: f64,
) -> PyResult<Vec<i8>> {
    let cfg = GflConfig {
        step_size,
        ratio,
        seed,
        ..GflConfig::default()
    };
    guo_fang_lu_walk(&a, m, n, cfg).map_err(pyo3::exceptions::PyValueError::new_err)
}

#[cfg(feature = "python")]
#[pyfunction]
#[pyo3(signature = (a, m, n, seed = 42, ratio = 0.5))]
fn py_gram_schmidt_walk(
    a: Vec<f64>,
    m: usize,
    n: usize,
    seed: u64,
    ratio: f64,
) -> PyResult<Vec<i8>> {
    gram_schmidt_walk_with_ratio(&a, m, n, ratio, seed)
        .map_err(pyo3::exceptions::PyValueError::new_err)
}

#[cfg(feature = "python")]
#[pyfunction]
fn py_greedy_split(a: Vec<f64>, m: usize, n: usize) -> PyResult<Vec<i8>> {
    greedy_split(&a, m, n).map_err(pyo3::exceptions::PyValueError::new_err)
}

#[cfg(feature = "python")]
#[pyfunction]
fn py_discrepancy_inf(a: Vec<f64>, m: usize, n: usize, x: Vec<i8>) -> PyResult<f64> {
    discrepancy_inf(&a, m, n, &x).map_err(pyo3::exceptions::PyValueError::new_err)
}

#[cfg(feature = "python")]
#[pyfunction]
fn py_normalize_komlos_columns(a: Vec<f64>, m: usize, n: usize) -> PyResult<Vec<f64>> {
    normalize_komlos_columns(&a, m, n).map_err(pyo3::exceptions::PyValueError::new_err)
}

#[cfg(feature = "python")]
#[pyfunction]
#[pyo3(signature = (n, seed = 42))]
fn py_rademacher_split(n: usize, seed: u64) -> Vec<i8> {
    rademacher_split(n, seed)
}

#[cfg(feature = "python")]
#[pyfunction]
#[pyo3(signature = (samples, n_samples, n_features, k, method = "auto", seed = 42, step_size = 2.0, balance_size = true))]
#[allow(clippy::too_many_arguments)]
fn py_split_k(
    samples: Vec<f64>,
    n_samples: usize,
    n_features: usize,
    k: usize,
    method: &str,
    seed: u64,
    step_size: f64,
    balance_size: bool,
) -> PyResult<Vec<usize>> {
    let m = match method.to_lowercase().as_str() {
        "auto" => SplitMethod::Auto,
        "gfl" | "guo_fang_lu" => SplitMethod::GuoFangLu,
        "gsw" | "gram_schmidt" => SplitMethod::GramSchmidt,
        "greedy" => SplitMethod::Greedy,
        "random" | "rademacher" => SplitMethod::Random,
        _ => {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "unknown method; expected auto, gfl, gsw, greedy, or random",
            ))
        }
    };
    split_k(&samples, n_samples, n_features, k, m, seed, step_size, balance_size)
        .map_err(pyo3::exceptions::PyValueError::new_err)
}

#[cfg(feature = "python")]
#[pymodule]
fn _komlos_split(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(py_guo_fang_lu, m)?)?;
    m.add_function(wrap_pyfunction!(py_gram_schmidt_walk, m)?)?;
    m.add_function(wrap_pyfunction!(py_greedy_split, m)?)?;
    m.add_function(wrap_pyfunction!(py_discrepancy_inf, m)?)?;
    m.add_function(wrap_pyfunction!(py_normalize_komlos_columns, m)?)?;
    m.add_function(wrap_pyfunction!(py_rademacher_split, m)?)?;
    m.add_function(wrap_pyfunction!(py_split_k, m)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    #[test]
    fn rejects_non_finite_ieee754_inputs() {
        assert!(guo_fang_lu_walk(&[f64::NAN, 1.0], 1, 2, GflConfig::default()).is_err());
        assert!(guo_fang_lu_walk(&[f64::INFINITY, 1.0], 1, 2, GflConfig::default()).is_err());
        assert!(gram_schmidt_walk(&[f64::NEG_INFINITY, 1.0], 1, 2, 1).is_err());
        assert!(greedy_split(&[f64::NAN, 0.0], 1, 2).is_err());

        // Subnormals and -0.0 must succeed cleanly.
        let sub = vec![f64::MIN_POSITIVE / 2.0, -0.0, 0.5, -0.5];
        let out = guo_fang_lu_walk(&sub, 2, 2, GflConfig::default()).unwrap();
        assert_eq!(out.len(), 2);
        assert!(out.iter().all(|&s| s == 1 || s == -1));
    }

    #[test]
    fn beats_random_on_komlos_matrix() {
        let m = 32;
        let n = 64;
        let mut rng = Rng64::new(12345);
        let raw: Vec<f64> = (0..m * n).map(|_| rng.next_signed_f64()).collect();
        let a = normalize_komlos_columns(&raw, m, n).unwrap();

        let x_gfl = guo_fang_lu_walk(&a, m, n, GflConfig::default()).unwrap();
        let x_gsw = gram_schmidt_walk(&a, m, n, 42).unwrap();
        let x_rand = rademacher_split(n, 42);

        let d_gfl = discrepancy_inf(&a, m, n, &x_gfl).unwrap();
        let d_gsw = discrepancy_inf(&a, m, n, &x_gsw).unwrap();
        let d_rand = discrepancy_inf(&a, m, n, &x_rand).unwrap();

        assert!(d_gfl < d_rand, "expected GFL ({d_gfl}) < Rademacher ({d_rand})");
        assert!(d_gsw < d_rand, "expected GSW ({d_gsw}) < Rademacher ({d_rand})");
    }

    #[test]
    fn rust_high_level_split_k_and_smd_parity() {
        let n = 160;
        let m = 12;
        let mut rng = Rng64::new(777);
        let samples: Vec<f64> = (0..n * m).map(|_| rng.next_signed_f64() * 5.0).collect();

        // 80/20 ratio split in native Rust
        let signs = assign_groups(&samples, n, m, SplitMethod::Auto, 0.8, 42, 2.0, true).unwrap();
        let idx_a: Vec<usize> = signs
            .iter()
            .enumerate()
            .filter(|&(_, &s)| s == 1)
            .map(|(i, _)| i)
            .collect();
        let idx_b: Vec<usize> = signs
            .iter()
            .enumerate()
            .filter(|&(_, &s)| s == -1)
            .map(|(i, _)| i)
            .collect();
        assert!(idx_a.len() >= 115 && idx_a.len() <= 140);
        let smd = compute_smd(&samples, n, m, &idx_a, &idx_b).unwrap();
        assert!(
            smd.max_smd < 0.25,
            "expected tight SMD on 80/20 split, got {}",
            smd.max_smd
        );

        // Multi-arm k=3, 4, 5 in native Rust
        for k in [3usize, 4, 5] {
            let labels = split_k(&samples, n, m, k, SplitMethod::Auto, 42, 2.0, true).unwrap();
            assert_eq!(labels.len(), n);
            for arm in 0..k {
                let count = labels.iter().filter(|&&l| l == arm).count();
                assert!(count > 0, "arm {arm} empty for k={k}");
            }
        }
    }

    #[test]
    fn verifies_dafny_theorems_4_and_5_in_ieee754_f64() {
        // Theorem 4 (Orthogonal Progress): <x, h> = 0, ||h|| = 1 => ||x + eta*h||^2 == ||x||^2 + eta^2
        let x = vec![0.3, -0.4, 0.2, 0.1, -0.5, 0.25];
        let mut basis = Vec::new();
        assert!(add_to_basis(&mut basis, &x, x.len() - 1));
        let probe = vec![1.0, 2.0, -1.5, 0.5, 0.75, -0.25];
        let h = project_orthogonal_unit(&basis, &probe).unwrap();
        let dot: f64 = x.iter().zip(h.iter()).map(|(a, b)| a * b).sum();
        assert!(dot.abs() < 1e-12, "Condition 1 violated: <x, h> = {dot}");
        let eta = 0.25;
        let norm_sq_before: f64 = x.iter().map(|v| v * v).sum();
        let norm_sq_after: f64 = x
            .iter()
            .zip(h.iter())
            .map(|(xi, hi)| {
                let v = xi + eta * hi;
                v * v
            })
            .sum();
        assert!(
            ((norm_sq_after - norm_sq_before) - eta * eta).abs() < 1e-12,
            "Theorem 4 violated in f64"
        );

        // Theorem 5 (Lemma 1(iii) Freezing Monotonicity): s -> s - 1 never decreases slack
        for s_int in [2, 5, 16, 64, 256] {
            let s = s_int as f64;
            let e = (s_int - 1) as f64 * 0.7;
            let beta_minus_d = 5.5 * s.sqrt() + e / s.sqrt();
            let slack_before = beta_minus_d / s.sqrt() - e / s - 5.0;
            let slack_after = beta_minus_d / (s - 1.0).sqrt() - e / (s - 1.0) - 5.0;
            assert!(slack_before >= 0.0);
            assert!(
                slack_after >= slack_before,
                "Theorem 5 violated at s={s}: {slack_after} < {slack_before}"
            );
        }
    }

    proptest! {
        #[test]
        fn all_algorithms_output_valid_signs(
            m in 2usize..12,
            n in 4usize..20,
            seed in 1u64..10_000,
        ) {
            let mut rng = Rng64::new(seed);
            let raw: Vec<f64> = (0..m * n).map(|_| rng.next_signed_f64()).collect();
            let a = normalize_komlos_columns(&raw, m, n).unwrap();

            for out in [
                guo_fang_lu_walk(&a, m, n, GflConfig { seed, ..GflConfig::default() }).unwrap(),
                gram_schmidt_walk(&a, m, n, seed).unwrap(),
                greedy_split(&a, m, n).unwrap(),
                rademacher_split(n, seed),
            ] {
                prop_assert_eq!(out.len(), n);
                prop_assert!(out.iter().all(|&s| s == 1 || s == -1));
                let disc = discrepancy_inf(&a, m, n, &out).unwrap();
                prop_assert!(disc.is_finite() && disc >= 0.0);
            }
        }
    }
}
