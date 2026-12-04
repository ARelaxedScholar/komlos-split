//! Crossover Study: Where (if anywhere at practical scale) does Guo-Fang-Lu
//! surpass Gram-Schmidt Walk and Greedy?
//!
//! Tests:
//!   1. High aspect ratio (m >> n): m = 128, 512, 2048, 4096 with n = 64
//!      (GSW's subgaussian union bound grows as O(sqrt(log m)); GFL targets O(1)).
//!   2. Correlated / Adversarial Prefix Matrices (block-correlated rows + prefix sums)
//!      designed to punish L2-only walks (GSW) and online Greedy.
//!   3. Step-size ablation for GFL (eta = 0.25 vs 0.5 vs 2.0).
//!
//! Run with:
//!   cargo run --release --example crossover_study

use komlos_split::{
    discrepancy_inf, gram_schmidt_walk, greedy_split, guo_fang_lu_walk, normalize_komlos_columns,
    rademacher_split, GflConfig,
};
use std::time::Instant;

struct Rng(u64);
impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }
    fn next_signed(&mut self) -> f64 {
        self.next_f64() * 2.0 - 1.0
    }
}

fn gen_tall_komlos(m: usize, n: usize, seed: u64) -> Vec<f64> {
    let mut rng = Rng(seed);
    let raw: Vec<f64> = (0..m * n).map(|_| rng.next_signed()).collect();
    normalize_komlos_columns(&raw, m, n).unwrap()
}

/// Sparse multi-scale prefix + random hypergraph (adversarial for Greedy & L2 walks).
fn gen_prefix_adversarial(m: usize, n: usize, seed: u64) -> Vec<f64> {
    let mut rng = Rng(seed);
    let mut raw = vec![0.0f64; m * n];
    // First half of rows: nested prefix intervals of varying lengths.
    let half = m / 2;
    for i in 0..half {
        let end = ((i + 1) * n / half).clamp(1, n);
        for j in 0..end {
            raw[i * n + j] = 1.0;
        }
    }
    // Second half of rows: sparse random +/-1 constraints.
    for i in half..m {
        for j in 0..n {
            if rng.next_u64().is_multiple_of(8) {
                raw[i * n + j] = if (rng.next_u64() & 1) == 0 { 1.0 } else { -1.0 };
            }
        }
    }
    normalize_komlos_columns(&raw, m, n).unwrap()
}

fn run_row(label: &str, m: usize, n: usize, trials: usize, gen: impl Fn(u64) -> Vec<f64>) {
    let (mut d_rad, mut d_grd, mut d_gsw, mut d_gfl_fast, mut d_gfl_fine) = (0.0, 0.0, 0.0, 0.0, 0.0);
    let (mut t_gsw, mut t_gfl_fast, mut t_gfl_fine) = (0.0, 0.0, 0.0);

    for t in 0..trials {
        let seed = 700 + (t as u64) * 53;
        let a = gen(seed);

        let xr = rademacher_split(n, seed);
        d_rad += discrepancy_inf(&a, m, n, &xr).unwrap();

        let xg = greedy_split(&a, m, n).unwrap();
        d_grd += discrepancy_inf(&a, m, n, &xg).unwrap();

        let t0 = Instant::now();
        let xw = gram_schmidt_walk(&a, m, n, seed).unwrap();
        t_gsw += t0.elapsed().as_secs_f64() * 1000.0;
        d_gsw += discrepancy_inf(&a, m, n, &xw).unwrap();

        let t0 = Instant::now();
        let xf1 = guo_fang_lu_walk(
            &a,
            m,
            n,
            GflConfig {
                step_size: 2.0,
                seed,
                ..GflConfig::default()
            },
        )
        .unwrap();
        t_gfl_fast += t0.elapsed().as_secs_f64() * 1000.0;
        d_gfl_fast += discrepancy_inf(&a, m, n, &xf1).unwrap();

        let t0 = Instant::now();
        let xf2 = guo_fang_lu_walk(
            &a,
            m,
            n,
            GflConfig {
                step_size: 0.25,
                seed,
                ..GflConfig::default()
            },
        )
        .unwrap();
        t_gfl_fine += t0.elapsed().as_secs_f64() * 1000.0;
        d_gfl_fine += discrepancy_inf(&a, m, n, &xf2).unwrap();
    }

    let d = trials as f64;
    println!(
        "| {label} ({m}×{n}) | {:.3} | {:.3} | {:.3} ({:.1}ms) | {:.3} ({:.1}ms) | {:.3} ({:.1}ms) |",
        d_rad / d,
        d_grd / d,
        d_gsw / d,
        t_gsw / d,
        d_gfl_fast / d,
        t_gfl_fast / d,
        d_gfl_fine / d,
        t_gfl_fine / d,
    );
}

fn main() {
    println!("| Regime | Rand | Greedy | GSW (time) | GFL eta=2.0 (time) | GFL eta=0.25 (time) |");
    println!("|---|---:|---:|---:|---:|---:|");
    run_row("Tall Komlós", 128, 64, 3, |s| gen_tall_komlos(128, 64, s));
    run_row("Tall Komlós", 512, 64, 3, |s| gen_tall_komlos(512, 64, s));
    run_row("Tall Komlós", 2048, 64, 2, |s| gen_tall_komlos(2048, 64, s));
    run_row("Tall Komlós", 4096, 64, 2, |s| gen_tall_komlos(4096, 64, s));
    run_row("Prefix Adversarial", 128, 64, 3, |s| gen_prefix_adversarial(128, 64, s));
    run_row("Prefix Adversarial", 512, 64, 3, |s| gen_prefix_adversarial(512, 64, s));
    run_row("Prefix Adversarial", 1024, 64, 2, |s| gen_prefix_adversarial(1024, 64, s));
}
