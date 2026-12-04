"""komlos-split v0.2: Covariate-balanced 2-way, custom-ratio, and k-way splitting backed by Rust.

Implements the Guo-Fang-Lu Spectral-Potential Walk (arXiv:2609.23540 / arXiv:2609.33215)
and Gram-Schmidt Walk (STOC 2018) with automatic regime routing:
  - Tall/overconstrained (n_features >= 4 * n_samples): Guo-Fang-Lu
  - Wide (n_samples > n_features): Gram-Schmidt Walk
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

from ._komlos_split import (
    py_discrepancy_inf as discrepancy_inf,
    py_gram_schmidt_walk as gram_schmidt_walk,
    py_greedy_split as greedy_split,
    py_guo_fang_lu as guo_fang_lu,
    py_normalize_komlos_columns as normalize_komlos_columns,
    py_rademacher_split as rademacher_split,
)

__all__ = [
    "BalanceReport",
    "MultiBalanceReport",
    "assign_groups",
    "split_ab",
    "split_k",
    "train_val_split",
    "guo_fang_lu",
    "gram_schmidt_walk",
    "greedy_split",
    "rademacher_split",
    "discrepancy_inf",
    "normalize_komlos_columns",
]


@dataclass
class BalanceReport:
    """Covariate balance diagnostics using Standardized Mean Difference (SMD)."""

    method_used: str
    n_group_a: int
    n_group_b: int
    max_smd: float
    mean_smd: float
    random_max_smd: float
    random_mean_smd: float
    per_feature_smd: dict[str, float]

    def summary(self) -> str:
        reduction = (
            (1.0 - self.max_smd / self.random_max_smd) * 100.0
            if self.random_max_smd > 0.0
            else 0.0
        )
        lines = [
            f"komlos-split BalanceReport (method={self.method_used})",
            f"  Group sizes : A={self.n_group_a}, B={self.n_group_b}",
            f"  Max SMD     : {self.max_smd:.4f} (random baseline: {self.random_max_smd:.4f}, {reduction:+.1f}%)",
            f"  Mean SMD    : {self.mean_smd:.4f} (random baseline: {self.random_mean_smd:.4f})",
        ]
        return "\n".join(lines)


@dataclass
class MultiBalanceReport:
    """Pairwise covariate balance diagnostics across k >= 2 groups."""

    k: int
    method_used: str
    group_sizes: list[int]
    max_pairwise_smd: float
    mean_pairwise_smd: float
    random_max_pairwise_smd: float

    def summary(self) -> str:
        reduction = (
            (1.0 - self.max_pairwise_smd / self.random_max_pairwise_smd) * 100.0
            if self.random_max_pairwise_smd > 0.0
            else 0.0
        )
        return "\n".join(
            [
                f"komlos-split MultiBalanceReport (k={self.k}, method={self.method_used})",
                f"  Group sizes      : {self.group_sizes}",
                f"  Max Pairwise SMD : {self.max_pairwise_smd:.4f} (random: {self.random_max_pairwise_smd:.4f}, {reduction:+.1f}%)",
                f"  Mean Pairwise SMD: {self.mean_pairwise_smd:.4f}",
            ]
        )


def _extract_matrix(
    data: Any, covariates: Sequence[str] | None = None
) -> tuple[list[list[float]], list[str], str]:
    """Extract (rows_by_sample, feature_names, kind) from pandas, polars, numpy, or list."""
    cls_mod = type(data).__module__
    cls_name = type(data).__name__

    if cls_mod.startswith("pandas") and cls_name == "DataFrame":
        if covariates is None:
            num_df = data.select_dtypes(include=["number", "bool"])
            cols = list(num_df.columns)
        else:
            cols = list(covariates)
            num_df = data[cols]
        rows = num_df.astype(float).values.tolist()
        return rows, [str(c) for c in cols], "pandas"

    if cls_mod.startswith("polars") and cls_name == "DataFrame":
        cols = list(covariates) if covariates is not None else list(data.columns)
        sub = data.select(cols)
        rows = [[float(v) for v in r] for r in sub.iter_rows()]
        return rows, [str(c) for c in cols], "polars"

    if cls_mod.startswith("numpy") and hasattr(data, "ndim"):
        if data.ndim != 2:
            raise ValueError(f"Expected 2D array (n_samples, n_features), got ndim={data.ndim}")
        rows = data.astype(float).tolist()
        n_feat = len(rows[0]) if rows else 0
        names = [str(c) for c in covariates] if covariates is not None else [f"f{i}" for i in range(n_feat)]
        return rows, names, "numpy"

    rows = [[float(v) for v in r] for r in data]
    n_feat = len(rows[0]) if rows else 0
    names = [str(c) for c in covariates] if covariates is not None else [f"f{i}" for i in range(n_feat)]
    return rows, names, "list"


def _compute_smd_indices(
    rows: list[list[float]], feature_names: list[str], idx_a: list[int], idx_b: list[int]
) -> tuple[float, float, dict[str, float]]:
    """Compute absolute Standardized Mean Difference (SMD) per feature between two index sets."""
    m = len(feature_names)
    if not idx_a or not idx_b:
        inf_map = {name: float("inf") for name in feature_names}
        return float("inf"), float("inf"), inf_map

    per_feat: dict[str, float] = {}
    for f in range(m):
        vals_a = [rows[j][f] for j in idx_a]
        vals_b = [rows[j][f] for j in idx_b]
        mean_a = sum(vals_a) / len(vals_a)
        mean_b = sum(vals_b) / len(vals_b)
        var_a = sum((v - mean_a) ** 2 for v in vals_a) / max(1, len(vals_a) - 1)
        var_b = sum((v - mean_b) ** 2 for v in vals_b) / max(1, len(vals_b) - 1)
        pooled_sd = math.sqrt(0.5 * (var_a + var_b))
        smd = abs(mean_a - mean_b) / pooled_sd if pooled_sd > 1e-12 else 0.0
        per_feat[feature_names[f]] = smd

    vals = list(per_feat.values())
    return max(vals, default=0.0), (sum(vals) / len(vals) if vals else 0.0), per_feat


def _compute_smd(
    rows: list[list[float]], feature_names: list[str], signs: list[int]
) -> tuple[float, float, dict[str, float]]:
    idx_a = [j for j, s in enumerate(signs) if s == 1]
    idx_b = [j for j, s in enumerate(signs) if s == -1]
    return _compute_smd_indices(rows, feature_names, idx_a, idx_b)


def _standardize_for_komlos(rows: list[list[float]], balance_size: bool = True) -> tuple[list[float], int, int]:
    """Z-score features, transpose to (m_rows, n_samples), append size-balance row, and unit-normalize columns."""
    n = len(rows)
    if n == 0:
        raise ValueError("Input data must contain at least 1 sample.")
    m = len(rows[0])
    if m == 0:
        raise ValueError("Input data must contain at least 1 numeric covariate.")

    for r in rows:
        if len(r) != m:
            raise ValueError("All sample rows must have identical feature length.")
        for v in r:
            if not math.isfinite(v):
                raise ValueError("Input contains non-finite values (NaN or Inf). Impute or drop before splitting.")

    m_total = m + (1 if balance_size else 0)
    flat = [0.0] * (m_total * n)

    for f in range(m):
        col = [rows[j][f] for j in range(n)]
        mean = sum(col) / n
        var = sum((v - mean) ** 2 for v in col) / n
        sd = math.sqrt(var)
        inv_sd = 1.0 / sd if sd > 1e-12 else 0.0
        base = f * n
        for j in range(n):
            flat[base + j] = (col[j] - mean) * inv_sd

    if balance_size:
        base = m * n
        for j in range(n):
            flat[base + j] = 1.0

    norm_flat = normalize_komlos_columns(flat, m_total, n)
    return norm_flat, m_total, n


def _random_signs_with_ratio(n: int, ratio: float, seed: int) -> list[int]:
    """Deterministic Bernoulli(ratio) +/-1 baseline."""
    x = seed ^ 0x9E3779B97F4A7C15
    out: list[int] = []
    for _ in range(n):
        x = (x + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
        z = x
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
        z = z ^ (z >> 31)
        u = (z >> 11) * (1.0 / (1 << 53))
        out.append(1 if u < ratio else -1)
    return out


def assign_groups(
    data: Any,
    covariates: Sequence[str] | None = None,
    method: str = "auto",
    ratio: float = 0.5,
    seed: int = 42,
    step_size: float = 2.0,
    balance_size: bool = True,
) -> list[int]:
    """Return a balanced {-1, +1} assignment vector with target `+1` fraction `ratio` in (0, 1)."""
    if not (0.0 < ratio < 1.0):
        raise ValueError(f"ratio must be strictly between 0.0 and 1.0, got {ratio}")

    rows, _, _ = _extract_matrix(data, covariates=covariates)
    flat, m_total, n = _standardize_for_komlos(rows, balance_size=balance_size)

    chosen = method.lower()
    if chosen == "auto":
        n_features = len(rows[0])
        chosen = "gfl" if n_features >= 4 * n else "gsw"

    if chosen in ("gfl", "guo_fang_lu"):
        return list(guo_fang_lu(flat, m_total, n, step_size=step_size, seed=seed, ratio=ratio))
    if chosen in ("gsw", "gram_schmidt"):
        return list(gram_schmidt_walk(flat, m_total, n, seed=seed, ratio=ratio))
    if chosen == "greedy":
        return list(greedy_split(flat, m_total, n))
    if chosen in ("random", "rademacher"):
        return _random_signs_with_ratio(n, ratio, seed)
    raise ValueError(f"Unknown method '{method}'. Expected one of: auto, gfl, gsw, greedy, random.")


def _slice_indices(data: Any, kind: str, indices: list[int]) -> Any:
    if kind == "pandas":
        return data.iloc[indices].copy()
    if kind == "polars":
        return data[indices]
    if kind == "numpy":
        return data[indices]
    return [data[i] for i in indices]


def split_ab(
    data: Any,
    covariates: Sequence[str] | None = None,
    method: str = "auto",
    ratio: float = 0.5,
    seed: int = 42,
    step_size: float = 2.0,
    balance_size: bool = True,
    return_report: bool = False,
) -> Any:
    """Split `data` into two covariate-balanced groups with target Group A fraction `ratio`."""
    rows, feature_names, kind = _extract_matrix(data, covariates=covariates)
    n = len(rows)
    n_features = len(feature_names)
    resolved = ("gfl" if n_features >= 4 * n else "gsw") if method.lower() == "auto" else method.lower()

    signs = assign_groups(
        rows,
        method=resolved,
        ratio=ratio,
        seed=seed,
        step_size=step_size,
        balance_size=balance_size,
    )
    idx_a = [i for i, s in enumerate(signs) if s == 1]
    idx_b = [i for i, s in enumerate(signs) if s == -1]
    group_a = _slice_indices(data, kind, idx_a)
    group_b = _slice_indices(data, kind, idx_b)

    if not return_report:
        return group_a, group_b

    max_smd, mean_smd, per_feat = _compute_smd_indices(rows, feature_names, idx_a, idx_b)
    rand_signs = _random_signs_with_ratio(n, ratio, seed)
    r_max_smd, r_mean_smd, _ = _compute_smd(rows, feature_names, rand_signs)
    report = BalanceReport(
        method_used=resolved,
        n_group_a=len(idx_a),
        n_group_b=len(idx_b),
        max_smd=max_smd,
        mean_smd=mean_smd,
        random_max_smd=r_max_smd,
        random_mean_smd=r_mean_smd,
        per_feature_smd=per_feat,
    )
    return group_a, group_b, report


def train_val_split(
    data: Any,
    train_size: float = 0.8,
    covariates: Sequence[str] | None = None,
    method: str = "auto",
    seed: int = 42,
    return_report: bool = False,
) -> Any:
    """Split `data` into covariate-balanced `(train, val)` with arbitrary `train_size` (default 0.8)."""
    return split_ab(
        data,
        covariates=covariates,
        method=method,
        ratio=train_size,
        seed=seed,
        return_report=return_report,
    )


def split_k(
    data: Any,
    k: int = 4,
    covariates: Sequence[str] | None = None,
    method: str = "auto",
    seed: int = 42,
    step_size: float = 2.0,
    balance_size: bool = True,
    return_report: bool = False,
) -> Any:
    """Split `data` into `k >= 2` equally sized, covariate-balanced groups (A/B/C/D or k-fold CV).

    Works for any `k >= 2` (including non-powers of 2 like 3, 5, 10) via recursive
    ratio-weighted Komlos / Gram-Schmidt splits.
    """
    if k < 2:
        raise ValueError(f"k must be >= 2, got {k}")
    rows, feature_names, kind = _extract_matrix(data, covariates=covariates)
    n = len(rows)
    if n < k:
        raise ValueError(f"Cannot split {n} samples into {k} non-empty groups.")

    n_features = len(feature_names)
    resolved = ("gfl" if n_features >= 4 * n else "gsw") if method.lower() == "auto" else method.lower()

    def _recurse(indices: list[int], arms: int, cur_seed: int) -> list[list[int]]:
        if arms == 1:
            return [indices]
        left_arms = arms // 2
        right_arms = arms - left_arms
        sub_ratio = left_arms / arms
        sub_rows = [rows[i] for i in indices]
        signs = assign_groups(
            sub_rows,
            method=resolved,
            ratio=sub_ratio,
            seed=cur_seed,
            step_size=step_size,
            balance_size=balance_size,
        )
        left_idx = [idx for idx, s in zip(indices, signs) if s == 1]
        right_idx = [idx for idx, s in zip(indices, signs) if s == -1]
        # Safety guard if tiny subgroup degenerated
        if len(left_idx) < left_arms or len(right_idx) < right_arms:
            cut = max(left_arms, min(len(indices) - right_arms, round(len(indices) * sub_ratio)))
            left_idx = indices[:cut]
            right_idx = indices[cut:]
        return _recurse(left_idx, left_arms, cur_seed * 31 + 1) + _recurse(
            right_idx, right_arms, cur_seed * 31 + 2
        )

    group_indices = _recurse(list(range(n)), k, seed)
    groups = [_slice_indices(data, kind, idxs) for idxs in group_indices]

    if not return_report:
        return groups

    # Pairwise SMD across all k(k-1)/2 pairs
    pair_maxes: list[float] = []
    pair_means: list[float] = []
    for i in range(k):
        for j in range(i + 1, k):
            mx, mn, _ = _compute_smd_indices(rows, feature_names, group_indices[i], group_indices[j])
            pair_maxes.append(mx)
            pair_means.append(mn)

    # Same-seed random k-way baseline
    x = seed ^ 0x9E3779B97F4A7C15
    rand_buckets: list[list[int]] = [[] for _ in range(k)]
    for idx in range(n):
        x = (x + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
        z = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
        rand_buckets[(z >> 16) % k].append(idx)
    rand_pair_maxes = [
        _compute_smd_indices(rows, feature_names, rand_buckets[i], rand_buckets[j])[0]
        for i in range(k)
        for j in range(i + 1, k)
    ]

    report = MultiBalanceReport(
        k=k,
        method_used=resolved,
        group_sizes=[len(g) for g in group_indices],
        max_pairwise_smd=max(pair_maxes, default=0.0),
        mean_pairwise_smd=sum(pair_means) / len(pair_means) if pair_means else 0.0,
        random_max_pairwise_smd=max(rand_pair_maxes, default=0.0),
    )
    return groups, report
