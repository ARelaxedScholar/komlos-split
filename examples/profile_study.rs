//! DeepSeek-Style Ablation & Performance Study for `komlos-split`.
//!
//! Compares 4 algorithms head-to-head across 3 matrix families (averaged over 5 seeds):
//!   1. Rademacher random +/-1 signs (standard A/B randomization baseline)
//!   2. Greedy online L_inf balancing
//!   3. Gram-Schmidt Walk (Bansal-Dadush-Garg-Lovett, STOC 2018)
//!   4. Guo-Fang-Lu Spectral-Potential Walk (arXiv:2609.33215, Sep 2026)
//!
//! Matrix families:
//!   A. Unit-Norm Komlos Matrices (dense, ||col_j||_2 = 1)
//!   B. Beck-Fiala Sparse Incidence Matrices ({0, 1}, column sparsity k)
//!   C. A/B Testing Covariate Balancing Matrices (m features x n subjects, normalized)
//!
//! Run with:
//!   cargo run --release --example profile_study

use komlos_split::{
    discrepancy_inf, gram_schmidt_walk, greedy_split, guo_fang_lu_walk,
    normalize_komlos_columns, rademacher_split, GflConfig,
};
use std::fs;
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

fn gen_komlos(m: usize, n: usize, seed: u64) -> Vec<f64> {
    let mut rng = Rng(seed);
    let raw: Vec<f64> = (0..m * n).map(|_| rng.next_signed()).collect();
    normalize_komlos_columns(&raw, m, n).unwrap()
}

fn gen_beck_fiala(m: usize, n: usize, k: usize, seed: u64) -> Vec<f64> {
    let mut rng = Rng(seed);
    let mut a = vec![0.0f64; m * n];
    for j in 0..n {
        let mut chosen = 0;
        while chosen < k.min(m) {
            let row = (rng.next_u64() as usize) % m;
            if a[row * n + j] == 0.0 {
                a[row * n + j] = 1.0;
                chosen += 1;
            }
        }
    }
    a
}

fn gen_ab_covariates(m: usize, n: usize, seed: u64) -> Vec<f64> {
    // Standardized covariates (unit-norm columns representing balanced multi-feature A/B cohorts).
    let mut rng = Rng(seed);
    let mut raw = vec![0.0f64; m * n];
    for val in &mut raw {
        // Approximate N(0, 1) via Irwin-Hall (sum of 6 uniforms - 3).
        let s: f64 = (0..6).map(|_| rng.next_f64()).sum();
        *val = s - 3.0;
    }
    normalize_komlos_columns(&raw, m, n).unwrap()
}

struct Metrics {
    inf_mean: f64,
    ms_mean: f64,
}

fn eval_family(
    name: &str,
    m: usize,
    n: usize,
    trials: usize,
    gen: impl Fn(u64) -> Vec<f64>,
) -> String {
    let mut rad = (0.0, 0.0);
    let mut grd = (0.0, 0.0);
    let mut gsw = (0.0, 0.0);
    let mut gfl = (0.0, 0.0);

    for t in 0..trials {
        let seed = 1000 + (t as u64) * 37;
        let a = gen(seed);

        let t0 = Instant::now();
        let x = rademacher_split(n, seed);
        rad.1 += t0.elapsed().as_secs_f64() * 1000.0;
        rad.0 += discrepancy_inf(&a, m, n, &x).unwrap();

        let t0 = Instant::now();
        let x = greedy_split(&a, m, n).unwrap();
        grd.1 += t0.elapsed().as_secs_f64() * 1000.0;
        grd.0 += discrepancy_inf(&a, m, n, &x).unwrap();

        let t0 = Instant::now();
        let x = gram_schmidt_walk(&a, m, n, seed).unwrap();
        gsw.1 += t0.elapsed().as_secs_f64() * 1000.0;
        gsw.0 += discrepancy_inf(&a, m, n, &x).unwrap();

        let t0 = Instant::now();
        let x = guo_fang_lu_walk(
            &a,
            m,
            n,
            GflConfig {
                seed,
                ..GflConfig::default()
            },
        )
        .unwrap();
        gfl.1 += t0.elapsed().as_secs_f64() * 1000.0;
        gfl.0 += discrepancy_inf(&a, m, n, &x).unwrap();
    }

    let d = trials as f64;
    let fmt = |v: (f64, f64)| Metrics {
        inf_mean: v.0 / d,
        ms_mean: v.1 / d,
    };
    let (mr, mg, ms, mf) = (fmt(rad), fmt(grd), fmt(gsw), fmt(gfl));
    let vs_rad = (1.0 - mf.inf_mean / mr.inf_mean) * 100.0;

    format!(
        "| {name} ({m}×{n}) | {:.3} | {:.3} | {:.3} | **{:.3}** ({vs_rad:+.1}% vs Rand) | {:.2} / {:.2} / {:.2} ms |\n",
        mr.inf_mean, mg.inf_mean, ms.inf_mean, mf.inf_mean, mg.ms_mean, ms.ms_mean, mf.ms_mean
    )
}

fn main() {
    let mut md = String::new();
    md.push_str("# `komlos-split` — Discrepancy Ablation & Performance Study\n\n");
    md.push_str(
        "Head-to-head comparison of **Guo–Fang–Lu Spectral-Potential Walk (`arXiv:2609.33215`)** against **Rademacher Random Signs**, **Greedy**, and **Gram–Schmidt Walk (STOC 2018)** across 5 trials per regime (lower `||Ax||_inf` is better).\n\n",
    );
    md.push_str("| Matrix Family | Rademacher `||Ax||_inf` | Greedy `||Ax||_inf` | Gram-Schmidt `||Ax||_inf` | Guo-Fang-Lu `||Ax||_inf` | Time: Greedy / GSW / GFL |\n");
    md.push_str("|---|---:|---:|---:|---:|---:|\n");

    md.push_str(&eval_family("Komlós dense", 32, 64, 5, |s| gen_komlos(32, 64, s)));
    md.push_str(&eval_family("Komlós dense", 64, 128, 5, |s| gen_komlos(64, 128, s)));
    md.push_str(&eval_family("Komlós dense", 128, 256, 3, |s| gen_komlos(128, 256, s)));
    md.push_str(&eval_family("Beck-Fiala k=8", 64, 128, 5, |s| gen_beck_fiala(64, 128, 8, s)));
    md.push_str(&eval_family("Beck-Fiala k=12", 128, 256, 3, |s| gen_beck_fiala(128, 256, 12, s)));
    md.push_str(&eval_family("A/B Covariates", 32, 256, 5, |s| gen_ab_covariates(32, 256, s)));
    md.push_str(&eval_family("A/B Covariates", 64, 256, 5, |s| gen_ab_covariates(64, 256, s)));

    println!("{md}");
    fs::write("BENCHMARK_STUDY.md", &md).expect("failed to write BENCHMARK_STUDY.md");
    eprintln!("Saved ablation study to BENCHMARK_STUDY.md");
}
