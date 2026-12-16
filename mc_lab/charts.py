"""Chart Agent — clean Matplotlib visualizations (zero Streamlit dependency).

Axis labels use concise universal English & finance notation (S_T, K, sigma, T)
so Linux cloud deployments without CJK fonts never render missing-glyph boxes,
while Streamlit headers and captions provide full English/Chinese guidance.
"""

from __future__ import annotations

from math import sqrt
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from mc_lab.pricing import black_scholes_greeks

COLOR_PRIMARY = "#1f6feb"
COLOR_STRIKE = "#d9383a"
COLOR_MUTED = "#94a3b8"
COLOR_TEAL = "#1a936f"
COLOR_AMBER = "#d97706"


def _style_axis(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, linestyle=":", linewidth=0.6, alpha=0.5)


def sample_display_paths(
    S0: float,
    T: float,
    r: float,
    sigma: float,
    seed: int,
    n_display: int = 200,
    n_steps: int = 252,
) -> np.ndarray:
    """Generate sample daily GBM paths for visual display."""
    rng = np.random.default_rng(seed + 1)
    dt = T / n_steps
    z = rng.standard_normal((n_display, n_steps))
    increments = (r - 0.5 * sigma**2) * dt + sigma * sqrt(dt) * z
    log_paths = np.cumsum(increments, axis=1)
    return S0 * np.exp(np.concatenate([np.zeros((n_display, 1)), log_paths], axis=1))


def chart_paths(
    paths: np.ndarray, K: float, option_type: str = "call"
) -> plt.Figure:
    """Plot sample GBM paths colored by ITM (paying) vs OTM (worthless) finish."""
    terminal = paths[:, -1]
    is_itm = (terminal > K) if option_type == "call" else (terminal < K)
    fig, ax = plt.subplots(figsize=(7.5, 4.0))

    if np.any(~is_itm):
        ax.plot(paths[~is_itm].T, color=COLOR_MUTED, alpha=0.22, linewidth=0.65)
    if np.any(is_itm):
        ax.plot(paths[is_itm].T, color=COLOR_PRIMARY, alpha=0.32, linewidth=0.8)

    # Clean legend handles
    ax.plot([], [], color=COLOR_PRIMARY, linewidth=1.6, label=f"ITM paths ({int(is_itm.sum())})")
    ax.plot([], [], color=COLOR_MUTED, linewidth=1.6, label=f"OTM paths ({int((~is_itm).sum())})")
    ax.axhline(K, color=COLOR_STRIKE, linestyle="--", linewidth=1.3, label=f"Strike K = {K:g}")

    ax.set_title(f"GBM price paths (first {len(paths)}, {option_type.title()})")
    ax.set_xlabel("Trading day")
    ax.set_ylabel("Stock price")
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    _style_axis(ax)
    fig.tight_layout()
    return fig


def chart_distribution(
    s_terminal: np.ndarray, K: float, option_type: str = "call"
) -> plt.Figure:
    """Histogram of terminal prices with the paying (ITM) tail highlighted."""
    counts, edges = np.histogram(s_terminal, bins=60)
    centers = 0.5 * (edges[:-1] + edges[1:])
    widths = np.diff(edges)
    is_itm = (centers >= K) if option_type == "call" else (centers <= K)

    fig, ax = plt.subplots(figsize=(7.5, 4.0))
    if np.any(~is_itm):
        ax.bar(
            centers[~is_itm],
            counts[~is_itm],
            width=widths[~is_itm],
            color="#cbd5e1",
            alpha=0.85,
            label="OTM (payoff = 0)",
        )
    if np.any(is_itm):
        ax.bar(
            centers[is_itm],
            counts[is_itm],
            width=widths[is_itm],
            color=COLOR_PRIMARY,
            alpha=0.82,
            label="ITM (positive payoff)",
        )
    ax.axvline(K, color=COLOR_STRIKE, linestyle="--", linewidth=1.3, label=f"Strike K = {K:g}")

    ax.set_title(f"Terminal stock price distribution ({option_type.title()})")
    ax.set_xlabel("Stock price at expiry $S_T$")
    ax.set_ylabel("Number of paths")
    ax.legend(frameon=False, fontsize=8.5)
    _style_axis(ax)
    fig.tight_layout()
    return fig


def _running_stats(
    samples: np.ndarray, discount: float, step_multiplier: int = 1
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute log-spaced running price and running SE without NaN/sqrt issues."""
    n = len(samples)
    counts = np.arange(1, n + 1, dtype=float)
    cumsum = np.cumsum(samples)
    cumsum_sq = np.cumsum(samples * samples)
    running_mean = cumsum / counts
    running_var = np.maximum(
        (cumsum_sq - (cumsum * cumsum) / counts) / np.maximum(counts - 1.0, 1.0),
        0.0,
    )
    running_se = discount * np.sqrt(running_var / counts)
    running_price = discount * running_mean

    start = min(10, n)
    idx = np.unique(
        np.logspace(np.log10(start), np.log10(n), num=220).astype(int) - 1
    )
    idx = np.clip(idx, 0, n - 1)
    x_paths = (idx + 1) * step_multiplier
    return x_paths, running_price[idx], running_se[idx]


def chart_convergence(res: dict[str, Any], discount: float) -> plt.Figure:
    """Plot Monte Carlo convergence with a 95% confidence cone (and AV comparison)."""
    bs_price = res["bs_price"]
    opt = res["option_type"]
    fig, ax = plt.subplots(figsize=(10.0, 4.0))

    if res.get("antithetic") and res.get("pair_payoffs") is not None:
        if res.get("std_payoffs") is not None:
            xs_std, ys_std, _ = _running_stats(res["std_payoffs"], discount, 1)
            ax.plot(
                xs_std,
                ys_std,
                color=COLOR_MUTED,
                linestyle="-",
                linewidth=1.1,
                alpha=0.85,
                label="Standard MC (same path budget)",
            )
        xs, ys, ses = _running_stats(res["pair_payoffs"], discount, step_multiplier=2)
        ax.fill_between(
            xs,
            ys - 1.96 * ses,
            ys + 1.96 * ses,
            color=COLOR_TEAL,
            alpha=0.18,
            label="Antithetic 95% CI band",
        )
        ax.plot(xs, ys, color=COLOR_TEAL, linewidth=1.6, label="Antithetic MC (running)")
        title = f"Convergence: Antithetic vs Standard MC ({opt.title()})"
    else:
        xs, ys, ses = _running_stats(res["payoffs"], discount, step_multiplier=1)
        ax.fill_between(
            xs,
            ys - 1.96 * ses,
            ys + 1.96 * ses,
            color=COLOR_PRIMARY,
            alpha=0.16,
            label="95% CI band (±1.96 SE)",
        )
        ax.plot(xs, ys, color=COLOR_PRIMARY, linewidth=1.6, label="Monte Carlo estimate (running)")
        title = f"Monte Carlo convergence & 95% CI cone ({opt.title()})"

    ax.axhline(
        bs_price,
        color=COLOR_STRIKE,
        linestyle="--",
        linewidth=1.4,
        label=f"Black-Scholes = {bs_price:.4f}",
    )
    ax.set_xscale("log")
    ax.set_title(title)
    ax.set_xlabel("Number of simulated paths (log scale)")
    ax.set_ylabel(f"European {opt} price")
    ax.legend(frameon=False, fontsize=8.5)
    _style_axis(ax)
    fig.tight_layout()
    return fig


def chart_sensitivity(
    S0: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    axis: str,
    option_type: str = "call",
) -> plt.Figure:
    """Plot Black-Scholes price sensitivity to volatility (sigma) or expiry (T)."""
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    current_price = black_scholes_greeks(S0, K, T, r, sigma, option_type)["price"]

    if axis == "sigma":
        xs = np.linspace(0.05, 0.80, 70)
        ys = [black_scholes_greeks(S0, K, T, r, float(s), option_type)["price"] for s in xs]
        ax.plot(xs * 100.0, ys, color=COLOR_PRIMARY, linewidth=1.8)
        ax.axvline(
            sigma * 100.0,
            color=COLOR_STRIKE,
            linestyle="--",
            linewidth=1.1,
            label=f"Current sigma = {sigma * 100:.0f}%",
        )
        ax.scatter([sigma * 100.0], [current_price], color=COLOR_STRIKE, zorder=5, s=36)
        ax.set_title(f"{option_type.title()} price vs volatility (Vega effect)")
        ax.set_xlabel("Volatility sigma (%)")
    else:
        xs = np.linspace(0.05, 3.0, 70)
        ys = [black_scholes_greeks(S0, K, float(t), r, sigma, option_type)["price"] for t in xs]
        ax.plot(xs, ys, color=COLOR_AMBER, linewidth=1.8)
        ax.axvline(
            T,
            color=COLOR_STRIKE,
            linestyle="--",
            linewidth=1.1,
            label=f"Current T = {T:.2f} years",
        )
        ax.scatter([T], [current_price], color=COLOR_STRIKE, zorder=5, s=36)
        ax.set_title(f"{option_type.title()} price vs time to expiry")
        ax.set_xlabel("Time to expiry T (years)")

    ax.set_ylabel(f"European {option_type} price")
    ax.legend(frameon=False, fontsize=8.5)
    _style_axis(ax)
    fig.tight_layout()
    return fig
