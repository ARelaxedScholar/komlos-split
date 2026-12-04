"""Practical A/B Testing & High-Dimensional Clinical Trial Demo for `komlos-split`.

Compares `komlos_split.split_ab` against standard random coin-flip assignment on:
  1. Product A/B Test (256 users x 24 mixed covariates: age, spend, tenure, flags)
     + measures actual Average Treatment Effect (ATE) estimation RMSE across 20 runs!
  2. High-Dimensional Biomarker Trial (64 patients x 320 biomarkers, m = 5n -> auto-routes to GFL!)

Run with:
  python3 examples/ab_test_demo.py
"""

import numpy as np
import pandas as pd
import komlos_split


def demo_product_ab_test() -> None:
    rng = np.random.default_rng(2026)
    n, m = 256, 24
    X = rng.normal(size=(n, m))
    df = pd.DataFrame(X, columns=[f"cov_{i}" for i in range(m)])
    # Realistic heterogeneous scales (age, revenue, tenure, binary flags)
    df["cov_0"] = df["cov_0"] * 12.0 + 38.0
    df["cov_1"] = np.exp(df["cov_1"] * 0.6 + 4.0)
    df["cov_2"] = (df["cov_2"] > 0.0).astype(float)

    ctrl, trt, report = komlos_split.split_ab(df, method="auto", seed=42, return_report=True)
    print("=== 1. Product A/B Test (256 users x 24 mixed covariates) ===")
    print(report.summary())

    # Simulate true outcome Y = X @ w + true_effect * T + noise (true_effect = 1.0)
    w = rng.normal(scale=1.0, size=m)
    true_effect = 1.0
    rand_errs, komlos_errs = [], []
    for trial in range(20):
        noise = rng.normal(scale=0.5, size=n)
        y_base = X @ w + noise
        for errs, meth in [(rand_errs, "random"), (komlos_errs, "auto")]:
            signs = np.array(komlos_split.assign_groups(df, method=meth, seed=100 + trial))
            is_t = signs == 1
            y_obs = y_base + true_effect * is_t
            est = y_obs[is_t].mean() - y_obs[~is_t].mean()
            errs.append((est - true_effect) ** 2)

    rmse_rand = float(np.sqrt(np.mean(rand_errs)))
    rmse_komlos = float(np.sqrt(np.mean(komlos_errs)))
    var_red = (1.0 - (rmse_komlos / rmse_rand) ** 2) * 100.0
    print(f"  ATE RMSE (20 trials): random={rmse_rand:.4f} vs komlos-split={rmse_komlos:.4f} (variance reduction: {var_red:.1f}%)\n")


def demo_high_dim_trial() -> None:
    rng = np.random.default_rng(99)
    n, m = 64, 320  # m = 5n -> auto-routes to Guo-Fang-Lu (arXiv:2609.33215)
    X = rng.normal(size=(n, m))
    _, _, report = komlos_split.split_ab(X, method="auto", seed=42, return_report=True)
    print("=== 2. High-Dimensional Biomarker Trial (64 patients x 320 features, auto -> GFL) ===")
    print(report.summary())


if __name__ == "__main__":
    demo_product_ab_test()
    demo_high_dim_trial()
