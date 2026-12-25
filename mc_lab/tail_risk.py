"""Exact empirical VaR and Expected Shortfall (tail-mass weighted).

Fixes the off-by-one tail-slicing bug in discrete empirical Expected Shortfall
(Item 3, #39 Portfolio Credit Risk):
- Uses exact tail probability mass ``q = 1 - alpha`` (``k = N * (1 - alpha)``).
- Handles fractional tail boundaries accurately (matching Acerbi–Tasche 2002).
- Shares fractional boundary weight equally across all tied loss scenarios so
  portfolio ES and per-name ES contributions are strictly permutation-invariant.
- Guarantees exact Euler / linear additivity: per-name ES contributions sum to
  portfolio ES to machine precision.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class TailRiskResult:
    """Exact empirical VaR, Expected Shortfall, tail weights, and name contributions."""

    alpha: float
    var: float
    es: float
    tail_weights: np.ndarray
    component_es: np.ndarray | None = None


def compute_var_es(
    losses: Any,
    alpha: float,
    component_losses: Any | None = None,
) -> TailRiskResult:
    """Compute exact tail-mass-weighted VaR, ES, and optional per-name ES contributions."""
    loss_arr = np.asarray(losses, dtype=float)
    if loss_arr.ndim != 1 or loss_arr.size == 0:
        raise ValueError("losses must be a non-empty 1D sequence of finite numbers.")
    if not np.all(np.isfinite(loss_arr)):
        raise ValueError("losses must contain only finite numbers.")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must lie strictly in (0, 1) (got {alpha!r}).")

    n_scen = loss_arr.size
    tail_count = n_scen * (1.0 - alpha)

    uniq_vals, inv_idx, counts = np.unique(loss_arr, return_inverse=True, return_counts=True)

    weights = np.zeros(n_scen, dtype=float)
    remaining = tail_count
    for grp in range(len(uniq_vals) - 1, -1, -1):
        if remaining <= 1e-15:
            break
        grp_count = int(counts[grp])
        if remaining >= grp_count:
            w_each = 1.0 / tail_count
            remaining -= grp_count
        else:
            w_each = (remaining / grp_count) / tail_count
            remaining = 0.0
        weights[inv_idx == grp] = w_each

    sorted_losses = np.sort(loss_arr)
    var_idx = max(0, min(n_scen - 1, math.ceil(alpha * n_scen) - 1))
    var_val = float(sorted_losses[var_idx])
    es_val = float(np.dot(weights, loss_arr))

    comp_es: np.ndarray | None = None
    if component_losses is not None:
        comp_arr = np.asarray(component_losses, dtype=float)
        if comp_arr.ndim != 2 or comp_arr.shape[0] != n_scen:
            raise ValueError(
                f"component_losses must have shape ({n_scen}, K), got {comp_arr.shape}."
            )
        if not np.all(np.isfinite(comp_arr)):
            raise ValueError("component_losses must contain only finite numbers.")
        comp_es = weights @ comp_arr

    return TailRiskResult(
        alpha=float(alpha),
        var=var_val,
        es=es_val,
        tail_weights=weights,
        component_es=comp_es,
    )
