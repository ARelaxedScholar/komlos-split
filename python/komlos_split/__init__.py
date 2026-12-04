"""komlos-split: Drop-in covariate-balanced A/B & train/val splitting backed by Rust.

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
    "assign_groups",
    "split_ab",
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


def _extract_matrix(
    data: Any, covariates: Sequence[str] | None = None
) -> tuple[list[list[float]], list[str], str]:
    """Extract (rows_by_sample, feature_names, kind) from pandas, polars, numpy, or list."""
    cls_mod = type(data).__module__
    cls_name = type(data).__name__

    # 1. pandas DataFrame
    if cls_mod.startswith("pandas") and cls_name == "DataFrame":
        if covariates is None:
            num_df = data.select_dtypes(include=["number", "bool"])
            cols = list(num_df.columns)
        else:
            cols = list(covariates)
            num_df = data[cols]
        rows = num_df.astype(float).values.tolist()
        return rows, [str(c) for c in cols], "pandas"

    # 2. Polars DataFrame
    if cls_mod.startswith("polars") and cls_name == "DataFrame":
        cols = list(covariates) if covariates is not None else list(data.columns)
        sub = data.select(cols)
        rows = [[float(v) for v in r] for r in sub.iter_rows()]
        return rows, [str(c) for c in cols], "polars"

    # 3. NumPy ndarray
    if cls_mod.startswith("numpy") and hasattr(data, "ndim"):
        if data.ndim != 2:
            raise ValueError(f"Expected 2D array (n_samples, n_features), got ndim={data.ndim}")
        rows = data.astype(float).tolist()
        n_feat = len(rows[0]) if rows else 0
        names = [str(c) for c in covariates] if covariates is not None else [f"f{i}" for i in range(n_feat)]
        return rows, names, "numpy"

    # 4. Plain Python sequence of rows
    rows = [[float(v) for v in r] for r in data]
    n_feat = len(rows[0]) if rows else 0
    names = [str(c) for c in covariates] if covariates is not None else [f"f{i}" for i in range(n_feat)]
    return rows, names, "list"


def _compute_smd(
    rows: list[list[float]], feature_names: list[str], signs: list[int]
) -> tuple[float, float, dict[str, float]]:
    """Compute absolute Standardized Mean Difference (SMD) per feature between +1 and -1 groups."""
    n = len(rows)
    m = len(feature_names)
    idx_a = [j for j, s in enumerate(signs) if s == 1]
    idx_b = [j for j, s in enumerate(signs) if s == -1]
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


def _standardize_for_komlos(rows: list[list[float]], balance_size: bool = True) -> tuple[list[float], int, int]:
    """Z-score features, transpose to (m_rows, n_samples), append size-balance row, and unit-normalize columns."""
    n = len(rows)
    if n == 0:
        raise ValueError("Input data must contain at least 1 sample.")
    m = len(rows[0])
    if m == 0:
        raise ValueError("Input data must contain at least 1 numeric covariate.")

    # Validate finite inputs early
    for r in rows:
        if len(r) != m:
            raise ValueError("All sample rows must have identical feature length.")
        for v in r:
            if not math.isfinite(v):
                raise ValueError("Input contains non-finite values (NaN or Inf). Impute or drop before splitting.")

    # Z-score each feature across samples and pack row-major (m_total x n)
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
        # Weight the headcount-balance row so |group_a| ≈ |group_b|
        base = m * n
        for j in range(n):
            flat[base + j] = 1.0

    norm_flat = normalize_komlos_columns(flat, m_total, n)
    return norm_flat, m_total, n


def assign_groups(
    data: Any,
    covariates: Sequence[str] | None = None,
    method: str = "auto",
    seed: int = 42,
    step_size: float = 2.0,
    balance_size: bool = True,
) -> list[int]:
    """Return a balanced {-1, +1} assignment vector for each sample in `data`.

    Parameters
    ----------
    data : pandas.DataFrame | polars.DataFrame | numpy.ndarray | list[list[float]]
        Input samples of shape (n_samples, n_features).
    covariates : sequence of str, optional
        Column names to balance (for DataFrames). Defaults to all numeric columns.
    method : {"auto", "gfl", "gsw", "greedy", "random"}
        "auto" routes to Guo-Fang-Lu when n_features >= 4 * n_samples (tall/overconstrained)
        and Gram-Schmidt Walk otherwise.
    seed : int
        Deterministic PRNG seed.
    step_size : float
        Step size eta for Guo-Fang-Lu (default 2.0; use 0.25 for tighter high-m discrepancy).
    balance_size : bool
        Include an explicit headcount-balance constraint so groups stay ~50/50.
    """
    rows, _, _ = _extract_matrix(data, covariates=covariates)
    flat, m_total, n = _standardize_for_komlos(rows, balance_size=balance_size)

    chosen = method.lower()
    if chosen == "auto":
        n_features = len(rows[0])
        chosen = "gfl" if n_features >= 4 * n else "gsw"

    if chosen in ("gfl", "guo_fang_lu"):
        return list(guo_fang_lu(flat, m_total, n, step_size=step_size, seed=seed))
    if chosen in ("gsw", "gram_schmidt"):
        return list(gram_schmidt_walk(flat, m_total, n, seed=seed))
    if chosen == "greedy":
        return list(greedy_split(flat, m_total, n))
    if chosen in ("random", "rademacher"):
        return list(rademacher_split(n, seed=seed))
    raise ValueError(f"Unknown method '{method}'. Expected one of: auto, gfl, gsw, greedy, random.")


def _slice_by_mask(data: Any, kind: str, mask_a: list[bool]) -> tuple[Any, Any]:
    mask_b = [not b for b in mask_a]
    if kind == "pandas":
        return data.loc[mask_a].copy(), data.loc[mask_b].copy()
    if kind == "polars":
        import polars as pl  # type: ignore

        return data.filter(pl.Series(mask_a)), data.filter(pl.Series(mask_b))
    if kind == "numpy":
        import numpy as np  # type: ignore

        arr_a = np.asarray(mask_a, dtype=bool)
        return data[arr_a], data[~arr_a]
    return (
        [row for row, m in zip(data, mask_a) if m],
        [row for row, m in zip(data, mask_b) if m],
    )


def split_ab(
    data: Any,
    covariates: Sequence[str] | None = None,
    method: str = "auto",
    seed: int = 42,
    step_size: float = 2.0,
    balance_size: bool = True,
    return_report: bool = False,
) -> Any:
    """Split `data` into two covariate-balanced groups (Group A / Group B).

    Preserves the input type (pandas DataFrame, Polars DataFrame, NumPy ndarray, or list).
    Set `return_report=True` to also receive a `BalanceReport` with Standardized Mean
    Difference (SMD) diagnostics compared against a same-seed random split.
    """
    rows, feature_names, kind = _extract_matrix(data, covariates=covariates)
    n = len(rows)
    n_features = len(feature_names)
    resolved = ("gfl" if n_features >= 4 * n else "gsw") if method.lower() == "auto" else method.lower()

    signs = assign_groups(
        rows,
        method=resolved,
        seed=seed,
        step_size=step_size,
        balance_size=balance_size,
    )
    mask_a = [s == 1 for s in signs]
    group_a, group_b = _slice_by_mask(data, kind, mask_a)

    if not return_report:
        return group_a, group_b

    max_smd, mean_smd, per_feat = _compute_smd(rows, feature_names, signs)
    rand_signs = list(rademacher_split(n, seed=seed))
    r_max_smd, r_mean_smd, _ = _compute_smd(rows, feature_names, rand_signs)
    report = BalanceReport(
        method_used=resolved,
        n_group_a=sum(mask_a),
        n_group_b=n - sum(mask_a),
        max_smd=max_smd,
        mean_smd=mean_smd,
        random_max_smd=r_max_smd,
        random_mean_smd=r_mean_smd,
        per_feature_smd=per_feat,
    )
    return group_a, group_b, report


def train_val_split(
    data: Any,
    covariates: Sequence[str] | None = None,
    method: str = "auto",
    seed: int = 42,
    return_report: bool = False,
) -> Any:
    """Alias for `split_ab` for creating covariate-balanced 50/50 train/validation splits."""
    return split_ab(
        data,
        covariates=covariates,
        method=method,
        seed=seed,
        return_report=return_report,
    )
