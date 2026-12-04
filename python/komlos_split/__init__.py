"""Komlos Discrepancy Rounding (arXiv:2609.33215) — Python bindings."""

from ._komlos_split import (
    py_discrepancy_inf as discrepancy_inf,
    py_gram_schmidt_walk as gram_schmidt_walk,
    py_greedy_split as greedy_split,
    py_guo_fang_lu as guo_fang_lu,
)

__all__ = ["guo_fang_lu", "gram_schmidt_walk", "greedy_split", "discrepancy_inf"]
