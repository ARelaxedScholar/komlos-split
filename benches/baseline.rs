use criterion::{black_box, criterion_group, criterion_main, Criterion};
use komlos_split::{
    gram_schmidt_walk, greedy_split, guo_fang_lu_walk, normalize_komlos_columns, GflConfig,
};

fn bench_discrepancy_algorithms(c: &mut Criterion) {
    let m = 32;
    let n = 64;
    let raw: Vec<f64> = (0..m * n)
        .map(|i| (((i as f64) * 0.6180339887).sin() * 2.0) - 0.5)
        .collect();
    let a = normalize_komlos_columns(&raw, m, n).unwrap();

    c.bench_function("guo_fang_lu_32x64", |b| {
        b.iter(|| guo_fang_lu_walk(black_box(&a), m, n, GflConfig::default()).unwrap())
    });

    c.bench_function("gram_schmidt_walk_32x64", |b| {
        b.iter(|| gram_schmidt_walk(black_box(&a), m, n, 42).unwrap())
    });

    c.bench_function("greedy_split_32x64", |b| {
        b.iter(|| greedy_split(black_box(&a), m, n).unwrap())
    });
}

criterion_group!(benches, bench_discrepancy_algorithms);
criterion_main!(benches);
