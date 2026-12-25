import math
import sys
from pathlib import Path

import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from mc_lab.lab_chrome import VerificationCheck, render_verification_panel  # noqa: E402
from mc_lab.state_store import NO_DEFAULT, run_with_state_persistence  # noqa: E402

# R5 cross-page edit persistence allowlist: session key -> default
# (NO_DEFAULT = page init/default applies; "*" = dynamic key prefix;
# language value is carried by canonical flab::lang, default declares style).
PERSISTED_PARAMS = {
    'lang': "en",
    'inp_S0': NO_DEFAULT,
    'inp_K': NO_DEFAULT,
    'inp_T': NO_DEFAULT,
    'inp_r_pct': NO_DEFAULT,
    'inp_v0': NO_DEFAULT,
    'inp_theta': NO_DEFAULT,
    'inp_kappa': NO_DEFAULT,
    'inp_xi': NO_DEFAULT,
    'inp_rho': NO_DEFAULT,
    'inp_steps': NO_DEFAULT,
    'inp_paths': NO_DEFAULT,
    'inp_seed': NO_DEFAULT,
    'lab_j_initialized': NO_DEFAULT,
}
from mc_lab.stats_helpers import norm_cdf, norm_pdf  # noqa: E402

# =============================================================================
# 1. Mathematical Core: Black-Scholes, Heston Semi-Analytic CF & Full-Truncation MC
# =============================================================================

SQRT_2 = math.sqrt(2.0)
SQRT_2PI = math.sqrt(2.0 * math.pi)
DEFAULT_SEED = 42

BENCH_HESTON = {
    "S0": 100.0,
    "K": 100.0,
    "T": 1.0,
    "r": 0.05,
    "v0": 0.04,
    "theta": 0.04,
    "kappa": 2.0,
    "xi": 0.30,
    "rho": -0.70,
    "n_paths": 16000,
    "n_steps": 100,
    "seed": DEFAULT_SEED,
}

PRESETS = {
    "equity_skew": {
        "S0": 100.0,
        "K": 100.0,
        "T": 1.0,
        "r_pct": 5.0,
        "v0": 0.04,
        "theta": 0.04,
        "kappa": 2.0,
        "xi": 0.30,
        "rho": -0.70,
    },
    "feller_violated": {
        "S0": 100.0,
        "K": 100.0,
        "T": 1.0,
        "r_pct": 5.0,
        "v0": 0.04,
        "theta": 0.04,
        "kappa": 1.5,
        "xi": 0.60,
        "rho": -0.75,
    },
    "symmetric_smile": {
        "S0": 100.0,
        "K": 100.0,
        "T": 1.0,
        "r_pct": 5.0,
        "v0": 0.04,
        "theta": 0.04,
        "kappa": 2.0,
        "xi": 0.50,
        "rho": 0.00,
    },
    "bs_limit": {
        "S0": 100.0,
        "K": 100.0,
        "T": 1.0,
        "r_pct": 5.0,
        "v0": 0.04,
        "theta": 0.04,
        "kappa": 2.0,
        "xi": 0.001,
        "rho": -0.70,
    },
}




def bs_price(S, K, T, r, sigma, option_type="call"):
    """Exact Black-Scholes-Merton price for a non-dividend European option."""
    if T <= 0.0:
        return max(0.0, S - K) if option_type == "call" else max(0.0, K - S)
    disc_k = K * math.exp(-r * T)
    if sigma <= 0.0:
        return max(0.0, S - disc_k) if option_type == "call" else max(0.0, disc_k - S)
    if S <= 0.0:
        return 0.0 if option_type == "call" else disc_k

    vol_sqrt_t = sigma * math.sqrt(T)
    d1 = (math.log(S / K) + (r + 0.5 * sigma * sigma) * T) / vol_sqrt_t
    d2 = d1 - vol_sqrt_t
    if option_type == "call":
        return S * norm_cdf(d1) - disc_k * norm_cdf(d2)
    return disc_k * norm_cdf(-d2) - S * norm_cdf(-d1)


def bs_vega(S, K, T, r, sigma):
    """Analytical Black-Scholes Vega (dPrice / dSigma)."""
    if T <= 0.0 or sigma <= 0.0 or S <= 0.0 or K <= 0.0:
        return 0.0
    sqrt_t = math.sqrt(T)
    d1 = (math.log(S / K) + (r + 0.5 * sigma * sigma) * T) / (sigma * sqrt_t)
    return S * sqrt_t * norm_pdf(d1)


def solve_iv_call(market_price, S, K, T, r, tol=1e-9, max_iter=100):
    """Safeguarded Newton-bisection Black-Scholes IV solver for a European Call."""
    disc_k = K * math.exp(-r * T)
    lower = max(0.0, S - disc_k)
    upper = S
    if market_price <= lower + 1e-12 or market_price >= upper - 1e-12:
        return None

    lo = 1e-6
    hi = 5.0
    while bs_price(S, K, T, r, hi, "call") < market_price and hi < 20.0:
        hi *= 2.0
    if bs_price(S, K, T, r, hi, "call") < market_price:
        return None

    sigma = 0.25
    if not (lo < sigma < hi):
        sigma = 0.5 * (lo + hi)

    for _ in range(max_iter):
        price = bs_price(S, K, T, r, sigma, "call")
        diff = price - market_price
        if abs(diff) < tol or 0.5 * (hi - lo) < tol:
            return float(sigma)
        if diff < 0.0:
            lo = sigma
        else:
            hi = sigma
        vega = bs_vega(S, K, T, r, sigma)
        if vega > 1e-10:
            cand = sigma - diff / vega
            sigma = cand if (lo < cand < hi) else 0.5 * (lo + hi)
        else:
            sigma = 0.5 * (lo + hi)
    return float(0.5 * (lo + hi))


def feller_diagnostics(kappa, theta, xi):
    """Evaluate the Feller condition 2 * kappa * theta > xi^2."""
    lhs = 2.0 * float(kappa) * float(theta)
    rhs = float(xi) * float(xi)
    if rhs <= 1e-16:
        ratio = math.inf
        satisfied = True
    else:
        ratio = lhs / rhs
        satisfied = lhs > rhs
    return {
        "lhs": lhs,
        "rhs": rhs,
        "ratio": ratio,
        "satisfied": satisfied,
    }


def heston_cf_log_forward(z, T, v0, theta, kappa, xi, rho):
    """
    Heston characteristic function of log-forward return Y = ln(S_T / (S_0 * exp(r*T)))
    evaluated at complex array z:
        psi(z) = E[exp(i * z * Y)] = exp(C_fwd(T, z) + D(T, z) * v0)

    Uses the Albrecher et al. (2007) 'Little Heston Trap' branch-cut-free formulation
    with conjugate-rationalized factors so xi -> 0 is smooth down to xi = 0.0 without
    catastrophic cancellation.
    """
    z_arr = np.asarray(z, dtype=np.complex128)
    quad = z_arr * z_arr + 1j * z_arr  # u^2 + 1/4 when z = u - i/2

    # Exact deterministic-variance limit when xi == 0
    if xi <= 1e-12:
        if kappa > 1e-10:
            v_int = theta * T + (v0 - theta) * (1.0 - math.exp(-kappa * T)) / kappa
        else:
            v_int = v0 * T
        return np.exp(-0.5 * quad * v_int)

    beta = kappa - 1j * rho * xi * z_arr
    xi2 = xi * xi
    d = np.sqrt(beta * beta + xi2 * quad)

    # Guarantee Re(d) >= 0 so exp(-d * T) never overflows
    d = np.where(np.real(d) < 0.0, -d, d)

    denom = beta + d
    # Rationalized r_- = (beta - d) / xi^2 = -quad / (beta + d)
    r_minus = -quad / denom
    g = -xi2 * quad / (denom * denom)

    exp_neg_dt = np.exp(-d * T)
    one_minus_exp = 1.0 - exp_neg_dt
    one_minus_g = 1.0 - g
    one_minus_ge = 1.0 - g * exp_neg_dt

    D_val = r_minus * (one_minus_exp / one_minus_ge)

    # Numerically stable evaluation of ln((1 - g*exp(-dT)) / (1 - g)) / xi^2
    # Let w = g * (1 - exp(-dT)) / (1 - g); then ratio = 1 + w.
    w = g * one_minus_exp / one_minus_g
    w_over_xi2 = (-quad / (denom * denom)) * (one_minus_exp / one_minus_g)

    small_w = np.abs(w) < 1e-4
    log_over_xi2_series = w_over_xi2 * (1.0 - 0.5 * w + (w * w) / 3.0 - (w * w * w) / 4.0)
    log_over_xi2_exact = np.log(one_minus_ge / one_minus_g) / xi2
    log_over_xi2 = np.where(small_w, log_over_xi2_series, log_over_xi2_exact)

    C_fwd = kappa * theta * (r_minus * T - 2.0 * log_over_xi2)
    return np.exp(C_fwd + D_val * v0)


def _simpson_weights(n_intervals, du):
    """Composite Simpson's rule quadrature weights for an even number of intervals."""
    w = np.ones(n_intervals + 1, dtype=np.float64)
    w[1:-1:2] = 4.0
    w[2:-2:2] = 2.0
    return w * (du / 3.0)


def _heston_u_max(T, v0, theta, kappa, xi, rho):
    """Adaptive Fourier truncation limit covering both Gaussian and Heston exponential tails."""
    sigma_scale = max(0.05, math.sqrt(max(v0, theta, 1e-6)))
    u_gauss = 38.0 / (sigma_scale * math.sqrt(T))
    if xi > 1e-6:
        decay_rate = (math.sqrt(max(1e-4, 1.0 - rho * rho)) / xi) * (v0 + kappa * theta * T)
        u_exp = 32.0 / max(decay_rate, 1e-4)
    else:
        u_exp = 0.0
    return max(120.0, min(800.0, max(u_gauss, u_exp)))


def _build_graded_simpson_grid(u_min, u_max):
    """
    Build a multi-panel composite Simpson quadrature grid (u, weights) over [u_min, u_max].
    Uses fine spacing near u = 0 (du = 0.0075 on [0, 3]) to resolve the sharp 1/(u^2 + 1/4)
    Lorentzian peak in the Lewis kernel to < 1e-9 accuracy, while keeping tail panels compact.
    """
    raw_edges = [float(u_min), 3.0, 15.0, 60.0, float(u_max)]
    edges = [float(u_min)]
    for e in raw_edges[1:]:
        if e > edges[-1] + 1e-9 and e <= float(u_max) + 1e-9:
            edges.append(min(e, float(u_max)))
    if edges[-1] < float(u_max) - 1e-9:
        edges.append(float(u_max))

    u_parts = []
    w_parts = []
    for seg_idx in range(len(edges) - 1):
        a = edges[seg_idx]
        b = edges[seg_idx + 1]
        span = b - a
        if a < 3.0:
            n_int = 400
        elif a < 15.0:
            n_int = 800
        elif a < 60.0:
            n_int = 450
        else:
            n_int = min(1200, max(400, int(2 * math.ceil(span / 0.5))))
        n_int += n_int % 2
        u_seg = np.linspace(a, b, n_int + 1)
        du = span / float(n_int)
        w_seg = _simpson_weights(n_int, du)
        u_parts.append(u_seg)
        w_parts.append(w_seg)

    return np.concatenate(u_parts), np.concatenate(w_parts)


def heston_price_lewis(
    S0,
    strikes,
    T,
    r,
    v0,
    theta,
    kappa,
    xi,
    rho,
    option_type="call",
):
    """
    Semi-analytic Heston European Call / Put pricer via Lewis (2001) single-integral
    Fourier representation integrated with graded composite Simpson's rule (pure NumPy).
    Vectorized across an array of strikes (or a single scalar strike).
    """
    is_scalar = np.ndim(strikes) == 0
    k_arr = np.array([float(strikes)], dtype=np.float64) if is_scalar else np.asarray(strikes, dtype=np.float64)
    disc = math.exp(-r * T)

    if T <= 0.0:
        out = np.maximum(S0 - k_arr, 0.0) if option_type == "call" else np.maximum(k_arr - S0, 0.0)
        return float(out[0]) if is_scalar else out

    u_max = _heston_u_max(T, v0, theta, kappa, xi, rho)
    u_grid, weights = _build_graded_simpson_grid(0.0, u_max)

    psi_vals = heston_cf_log_forward(u_grid - 0.5j, T, v0, theta, kappa, xi, rho)
    kernel = psi_vals / (u_grid * u_grid + 0.25)

    # Vectorized over all strikes: shape (n_strikes, len(u_grid))
    fwd = S0 * math.exp(r * T)
    log_fk = np.log(fwd / k_arr)
    phase = np.exp(1j * np.outer(log_fk, u_grid))
    integrals = np.real(phase @ (kernel * weights))

    common_term = (np.sqrt(S0 * k_arr) * math.exp(-0.5 * r * T) / math.pi) * integrals
    if option_type == "call":
        prices = S0 - common_term
        prices = np.maximum(prices, np.maximum(S0 - k_arr * disc, 0.0))
    else:
        prices = k_arr * disc - common_term
        prices = np.maximum(prices, np.maximum(k_arr * disc - S0, 0.0))

    return float(prices[0]) if is_scalar else prices


def heston_price_gil_pelaez(
    S0,
    K,
    T,
    r,
    v0,
    theta,
    kappa,
    xi,
    rho,
    option_type="put",
):
    """
    Independent semi-analytic Heston pricer via classic Gil-Pelaez P1 / P2
    characteristic-function integrals (graded composite Simpson's rule).
    Used for independent Put pricing and Put-Call Parity verification.
    """
    disc_k = K * math.exp(-r * T)
    if T <= 0.0:
        return max(0.0, S0 - K) if option_type == "call" else max(0.0, K - S0)

    u_min = 1e-7
    u_max = _heston_u_max(T, v0, theta, kappa, xi, rho)
    u_grid, weights = _build_graded_simpson_grid(u_min, u_max)

    log_fk = math.log((S0 * math.exp(r * T)) / K)
    phase = np.exp(1j * u_grid * log_fk)

    psi2 = heston_cf_log_forward(u_grid, T, v0, theta, kappa, xi, rho)
    psi1 = heston_cf_log_forward(u_grid - 1j, T, v0, theta, kappa, xi, rho)

    f2 = np.real(phase * psi2 / (1j * u_grid))
    f1 = np.real(phase * psi1 / (1j * u_grid))

    # Include tiny [0, u_min] slice via rectangle rule
    int2 = u_min * float(f2[0]) + float(np.dot(f2, weights))
    int1 = u_min * float(f1[0]) + float(np.dot(f1, weights))

    p2 = 0.5 + int2 / math.pi
    p1 = 0.5 + int1 / math.pi

    if option_type == "call":
        return float(max(0.0, S0 * p1 - disc_k * p2))
    return float(max(0.0, disc_k * (1.0 - p2) - S0 * (1.0 - p1)))


def heston_mc_full_truncation(
    S0,
    K,
    T,
    r,
    v0,
    theta,
    kappa,
    xi,
    rho,
    n_paths=20000,
    n_steps=100,
    smile_strikes=None,
    seed=DEFAULT_SEED,
    store_sample_paths=False,
):
    """
    Antithetic Monte Carlo simulation for the Heston model using the
    Lord-Koekkoek-Van Dijk (2010) Full-Truncation Euler scheme:
        v_pos = max(v_k, 0)
        ln S_{k+1} = ln S_k + (r - 0.5 * v_pos) * dt + sqrt(v_pos * dt) * Z_S
        v_{k+1}    = v_k + kappa * (theta - v_pos) * dt + xi * sqrt(v_pos * dt) * Z_v

    Uses paired antithetic draws (+Z1, +Z2) and (-Z1, -Z2) preserving exact
    correlation rho, with fixed numpy.random.default_rng(seed).
    """
    half = max(1, int(n_paths) // 2)
    steps = max(1, int(n_steps))
    dt = T / float(steps)
    sqrt_dt = math.sqrt(dt)
    sqrt_one_minus_rho2 = math.sqrt(max(0.0, 1.0 - rho * rho))

    rng = np.random.default_rng(int(seed))

    log_s_pos = np.full(half, math.log(S0), dtype=np.float64)
    log_s_neg = np.full(half, math.log(S0), dtype=np.float64)
    v_pos = np.full(half, float(v0), dtype=np.float64)
    v_neg = np.full(half, float(v0), dtype=np.float64)

    n_vis = min(25, half)
    if store_sample_paths:
        vis_s = np.empty((n_vis, steps + 1), dtype=np.float64)
        vis_v = np.empty((n_vis, steps + 1), dtype=np.float64)
        vis_s[:, 0] = S0
        vis_v[:, 0] = v0
    else:
        vis_s = None
        vis_v = None

    neg_v_hits = 0
    total_v_evals = 2 * half * steps

    for step in range(1, steps + 1):
        z1 = rng.standard_normal(half)
        z2 = rng.standard_normal(half)
        zv = rho * z1 + sqrt_one_minus_rho2 * z2

        # Positive antithetic branch
        vp_plus = np.maximum(v_pos, 0.0)
        sqrt_vp = np.sqrt(vp_plus) * sqrt_dt
        log_s_pos += (r - 0.5 * vp_plus) * dt + sqrt_vp * z1
        v_pos += kappa * (theta - vp_plus) * dt + xi * sqrt_vp * zv

        # Negative antithetic branch (-z1, -zv)
        vn_plus = np.maximum(v_neg, 0.0)
        sqrt_vn = np.sqrt(vn_plus) * sqrt_dt
        log_s_neg += (r - 0.5 * vn_plus) * dt - sqrt_vn * z1
        v_neg += kappa * (theta - vn_plus) * dt - xi * sqrt_vn * zv

        neg_v_hits += int(np.sum(v_pos < 0.0)) + int(np.sum(v_neg < 0.0))

        if store_sample_paths:
            vis_s[:, step] = np.exp(log_s_pos[:n_vis])
            vis_v[:, step] = v_pos[:n_vis]

    s_t_pos = np.exp(log_s_pos)
    s_t_neg = np.exp(log_s_neg)
    disc = math.exp(-r * T)

    call_pair = 0.5 * disc * (np.maximum(s_t_pos - K, 0.0) + np.maximum(s_t_neg - K, 0.0))
    put_pair = 0.5 * disc * (np.maximum(K - s_t_pos, 0.0) + np.maximum(K - s_t_neg, 0.0))
    fwd_pair = 0.5 * disc * ((s_t_pos - K) + (s_t_neg - K))

    call_price = float(np.mean(call_pair))
    call_se = math.sqrt(float(np.var(call_pair, ddof=1)) / float(half))
    put_price = float(np.mean(put_pair))
    put_se = math.sqrt(float(np.var(put_pair, ddof=1)) / float(half))
    fwd_mc = float(np.mean(fwd_pair))
    fwd_se = math.sqrt(float(np.var(fwd_pair, ddof=1)) / float(half))

    smile_mc_prices = None
    smile_mc_ses = None
    if smile_strikes is not None:
        k_arr = np.asarray(smile_strikes, dtype=np.float64)
        smile_mc_prices = np.empty(len(k_arr), dtype=np.float64)
        smile_mc_ses = np.empty(len(k_arr), dtype=np.float64)
        for idx, k_val in enumerate(k_arr):
            cp = 0.5 * disc * (np.maximum(s_t_pos - k_val, 0.0) + np.maximum(s_t_neg - k_val, 0.0))
            smile_mc_prices[idx] = float(np.mean(cp))
            smile_mc_ses[idx] = math.sqrt(float(np.var(cp, ddof=1)) / float(half))

    return {
        "n_paths": 2 * half,
        "n_steps": steps,
        "call_price": call_price,
        "call_se": call_se,
        "put_price": put_price,
        "put_se": put_se,
        "fwd_mc": fwd_mc,
        "fwd_se": fwd_se,
        "truncation_rate": float(neg_v_hits) / float(max(total_v_evals, 1)),
        "mean_term_vol": float(
            0.5 * (np.mean(np.sqrt(np.maximum(v_pos, 0.0))) + np.mean(np.sqrt(np.maximum(v_neg, 0.0))))
        ),
        "smile_mc_prices": smile_mc_prices,
        "smile_mc_ses": smile_mc_ses,
        "sample_s": vis_s,
        "sample_v": vis_v,
    }


# =============================================================================
# 2. Bilingual Copy Dictionary (English & Simplified Chinese — Strictly Symmetric)
# =============================================================================

TEXT = {
    "en": {
        "page_title": "#14 · Heston Stochastic Volatility",
        "title": "#14 · Heston Stochastic Volatility",
        "subtitle": (
            "Price European options under the Heston (1993) stochastic volatility model via "
            "branch-cut-free characteristic-function integration (Lewis / Gil-Pelaez, pure NumPy) "
            "and full-truncation Euler Monte Carlo, inspect the implied-volatility smile and Feller "
            "condition, and audit live verification checks."
        ),
        "lang_label": "Language / 语言",
        "intro_expander": "Plain-Language Guide: Why Stochastic Volatility & How Heston Works",
        "intro_body": (
            "Black-Scholes assumes volatility is a single constant number $\\sigma$, which forces implied volatility "
            "to be a flat line across strikes. Real markets display pronounced **volatility skews and smiles** because "
            "volatility itself fluctuates randomly and tends to spike when stock prices drop.\n\n"
            "The **Heston (1993) model** lets instantaneous variance $v_t = \\sigma_t^2$ evolve randomly via a mean-reverting "
            "CIR square-root process correlated with the stock:\n\n"
            "$$dS_t = r S_t\\,dt + \\sqrt{v_t}S_t\\,dW_t^S, \\qquad dv_t = \\kappa(\\theta - v_t)\\,dt + \\xi\\sqrt{v_t}\\,dW_t^v, "
            "\\qquad d\\langle W^S, W^v \\rangle_t = \\rho\\,dt$$\n\n"
            "- **$v_0$ & $\\theta$**: Initial variance and long-run mean variance ($\\sqrt{v_0}, \\sqrt{\\theta}$ are volatilities).\n"
            "- **$\\kappa$**: Speed at which variance reverts back toward $\\theta$.\n"
            "- **$\\xi$ (Vol-of-Vol)**: Controls how wildly variance moves—higher $\\xi$ creates heavier tails and stronger **smile curvature**.\n"
            "- **$\\rho$ (Spot-Vol Correlation)**: Negative $\\rho$ (the equity leverage effect) tilts the smile into a **downward skew**.\n"
            "- **Feller Condition ($2\\kappa\\theta > \\xi^2$)**: Guarantees continuous variance $v_t$ stays strictly positive. "
            "When violated, **full-truncation Euler** handles zero-boundary excursions cleanly in Monte Carlo."
        ),
        "sidebar_header": "Heston Model & MC Controls",
        "presets_label": "Quick Volatility Regime Presets",
        "preset_skew": "Equity Skew (Feller Satisfied)",
        "preset_feller_viol": "Steep Skew (Feller Violated)",
        "preset_sym": "Symmetric Smile (ρ = 0)",
        "preset_bs_lim": "Black-Scholes Limit (ξ → 0)",
        "market_header": "Contract & Market Parameters",
        "spot": "Spot Price (S₀)",
        "strike": "Strike Price (K)",
        "maturity": "Time to Maturity T (years)",
        "rate": "Risk-Free Rate r (%)",
        "heston_header": "Heston Variance Parameters",
        "inp_v0": "Initial Variance v₀",
        "inp_theta": "Long-Run Variance θ",
        "inp_kappa": "Mean-Reversion Speed κ",
        "inp_xi": "Vol-of-Vol ξ",
        "inp_rho": "Spot-Vol Correlation ρ",
        "mc_header": "Full-Truncation Euler MC",
        "inp_steps": "Euler Time Steps (N_steps)",
        "inp_paths": "Antithetic MC Paths (N_paths)",
        "inp_seed": "Random Seed (Fixed)",
        "err_positive_params": "Spot (S₀), strike (K), maturity (T), initial variance (v₀), long-run variance (θ), and mean-reversion speed (κ) must all be strictly positive.",
        "err_rho_bounds": "Correlation ρ must lie strictly inside (-1, 1).",
        "err_xi_neg": "Vol-of-vol ξ must be non-negative (ξ >= 0).",
        "sec1_header": "1. Heston Pricing Snapshot & Feller Condition",
        "sec1_desc": (
            "Compares semi-analytic Heston characteristic-function integration (Lewis 2001, graded composite Simpson's rule) "
            "against Antithetic Full-Truncation Euler Monte Carlo and a flat-volatility Black-Scholes reference at σ = √v₀."
        ),
        "metric_cf_call": "Heston CF Call",
        "metric_mc_call": "Heston MC Call",
        "metric_bs_call": "BS Call (σ=√v₀)",
        "metric_cf_put": "Heston CF Put",
        "metric_feller_ratio": "Feller Ratio 2κθ/ξ²",
        "metric_feller_status": "Feller Condition",
        "feller_pass": "SATISFIED",
        "feller_fail": "VIOLATED",
        "feller_box_pass": (
            "Feller Condition SATISFIED: 2κθ = {lhs:.4f} > ξ² = {rhs:.4f} (ratio = {ratio:.2f}x). "
            "Continuous variance v_t stays strictly positive almost surely (Euler negative-v truncation rate = {trunc:.2f}%)."
        ),
        "feller_box_fail": (
            "Feller Condition VIOLATED: 2κθ = {lhs:.4f} <= ξ² = {rhs:.4f} (ratio = {ratio:.2f}x). "
            "Continuous variance can touch zero—common in real equity calibrations! Full-truncation Euler handles "
            "zero-boundary hits cleanly (Euler negative-v truncation rate = {trunc:.2f}%)."
        ),
        "mc_stats_caption": (
            "Parameters: √v₀ = {s0_vol:.2f}%, √θ = {th_vol:.2f}% | "
            "Full-Truncation Antithetic MC (seed={seed}, N={n:,}, steps={steps}): "
            "Call = {c:.4f} ± {c_se:.4f} | Put = {p:.4f} ± {p_se:.4f} | Mean Terminal Vol = {tv:.2f}%"
        ),
        "sec2_header": "2. Implied Volatility Smile Across Strikes",
        "sec2_desc": (
            "Inverts Heston semi-analytic call prices across 11 strikes (75%–125% of S₀) into Black-Scholes implied volatility, "
            "overlaid with Monte Carlo implied volatility (±1.96 SE) and the flat Black-Scholes baseline."
        ),
        "smile_tbl_k": "Strike (K)",
        "smile_tbl_mny": "K / S₀",
        "smile_tbl_cf": "Heston CF Call",
        "smile_tbl_mc": "Heston MC Call (±SE)",
        "smile_tbl_bs": "BS Call (√v₀)",
        "smile_tbl_iv": "Heston IV (%)",
        "smile_tbl_skew": "IV - √v₀ (bps)",
        "sec3_header": "3. Full-Truncation Euler Paths: Spot & Stochastic Volatility Dynamics",
        "sec3_desc": (
            "Simulated risk-neutral trajectories (seed={seed}) showing how random variance shocks drive volatility clustering "
            "and correlated spot drawdowns."
        ),
        "euler_caption": (
            "Left: Sample spot trajectories S(t) vs strike K. Right: Corresponding instantaneous volatility √v(t)⁺ "
            "fluctuating around long-run level √θ = {th_vol:.2f}% (Euler negative-variance excursions: {trunc:.2f}% of steps)."
        ),
        "sec4_header": "4. Verification Panel — Reference Values & Error Checks",
        "verif_intro": (
            "This panel automatically audits three core Heston model identities: "
            "(1) convergence to Black-Scholes as vol-of-vol ξ -> 0 with θ = v₀, "
            "(2) agreement between Full-Truncation Euler MC and semi-analytic CF pricing within standard error, and "
            "(3) exact Put-Call Parity across independent Fourier integrals and Monte Carlo."
        ),
        "badge_pass": "PASS",
        "badge_fail": "CHECK / FAIL",
        "verif_metric": "Verification Check",
        "verif_ref": "Reference / Target",
        "verif_computed": "Computed Value",
        "verif_error": "Error / Margin",
        "verif_status": "Status",
        "check1_title": "Check 1 — Heston Price -> Black-Scholes as Vol-of-Vol ξ -> 0 (with θ = v₀)",
        "check1_desc": (
            "Fixes θ = v₀ ({v0:.4f}, constant BS volatility σ = {sig:.2f}%) at current S₀, K, T, r, κ, ρ and sweeps "
            "vol-of-vol ξ from 0.50 down to 0.00, confirming Heston CF converges smoothly to Black-Scholes."
        ),
        "c1_col_xi": "Vol-of-Vol ξ",
        "c1_col_heston": "Heston CF Call (θ=v₀)",
        "c1_col_bs": "Black-Scholes Call",
        "lbl_c1_small_xi": "Heston CF at ξ = 1e-4 (θ = v₀) vs. Black-Scholes",
        "lbl_c1_zero_xi": "Heston CF at ξ = 0.0 (θ = v₀) vs. Black-Scholes",
        "lbl_c1_mono": "Small-ξ monotone decay (ξ ≤ 0.05) & limit convergence",
        "c1_zero_crossing_note": (
            "Note: For ρ < 0, skew (∝ ρξ) and vol-of-vol convexity (∝ ξ²) can partially offset at moderate ξ, "
            "producing a zero-crossing in signed error; |error| decays monotonically in the asymptotic "
            "small-ξ regime (ξ ≤ 0.05) down to < 1e-6 at ξ = 0."
        ),
        "check2_title": "Check 2 — Monte Carlo vs. Semi-Analytic CF Agreement Within Standard Error",
        "check2_desc": (
            "Compares Antithetic Full-Truncation Euler MC against semi-analytic Heston CF pricing within 3.5 standard errors "
            "(plus an independent cross-check between Lewis and Gil-Pelaez Fourier integrators)."
        ),
        "lbl_c2_curr_call": "Current Params Call: Full-Truncation MC vs. CF (3.5 SE tol)",
        "lbl_c2_curr_put": "Current Params Put: Full-Truncation MC vs. CF (3.5 SE tol)",
        "lbl_c2_lewis_gp": "Independent CF Integrators: Lewis vs. Gil-Pelaez Call",
        "lbl_c2_bench_call": "Canonical Benchmark Call (ξ=0.30, ρ=-0.70): MC vs. CF",
        "check3_title": "Check 3 — Put-Call Parity (C - P = S₀ - K·e^(-rT))",
        "check3_desc": (
            "Verifies Put-Call Parity using independent Lewis Call and Gil-Pelaez Put Fourier integrals at the active strike "
            "and across all 11 smile strikes, plus Monte Carlo Call vs. Put parity."
        ),
        "lbl_c3_cf_curr": "Semi-Analytic CF Parity at K = {k:.2f} (Lewis C - Gil-Pelaez P)",
        "lbl_c3_cf_grid": "Max CF Parity Error Across All 11 Smile Strikes",
        "lbl_c3_mc_curr": "Monte Carlo Parity (C_MC - P_MC) vs. S₀ - K·e^(-rT) (3 SE tol)",
        "lbl_c3_mc_pathwise": "Exact Pathwise MC Parity: (C_MC - P_MC) vs. e^(-rT)·E_MC[S_T - K]",
        "cjk_font_fallback_note": "Note: Plot axes use English/symbolic labels because no CJK font was detected on this system.",
    },
    "zh": {
        "page_title": "#14 · Heston 随机波动率模型",
        "title": "#14 · Heston 随机波动率模型",
        "subtitle": (
            "分别采用无支割线特征函数数值积分（Lewis / Gil-Pelaez，纯 NumPy）与全截断欧拉蒙特卡洛方法为 Heston (1993) "
            "随机波动率模型下的欧式期权定价，展示隐含波动率微笑与 Feller 条件，并实时核验三大理论检验。"
        ),
        "lang_label": "Language / 语言",
        "intro_expander": "通俗导读：为什么需要随机波动率与 Heston 模型？",
        "intro_body": (
            "经典 Black-Scholes 模型假设波动率是恒定常数 $\\sigma$，这意味着同一到期日下所有行权价的隐含波动率应当是一条水平直线。"
            "但在真实市场中，波动率本身会随机起伏且在股价下跌时急剧放大，形成了显著的**波动率偏斜与微笑（Skew & Smile）**。\n\n"
            "**Heston (1993) 模型**让瞬时方差 $v_t = \\sigma_t^2$ 服从与股价相关的均值回归 CIR 平方根随机过程：\n\n"
            "$$dS_t = r S_t\\,dt + \\sqrt{v_t}S_t\\,dW_t^S, \\qquad dv_t = \\kappa(\\theta - v_t)\\,dt + \\xi\\sqrt{v_t}\\,dW_t^v, "
            "\\qquad d\\langle W^S, W^v \\rangle_t = \\rho\\,dt$$\n\n"
            "- **$v_0$ 与 $\\theta$**：初始方差与长期均值方差（对应波动率 $\\sqrt{v_0}, \\sqrt{\\theta}$）。\n"
            "- **$\\kappa$**：方差向长期均值 $\\theta$ 回归的速度。\n"
            "- **$\\xi$（波动率的波动率 / Vol-of-Vol）**：控制方差随机起伏的剧烈程度，$\\xi$ 越大尾部越厚、**微笑曲率越强**。\n"
            "- **$\\rho$（股价-方差相关系数）**：负相关（股票市场的杠杆效应）将微笑倾斜为典型的**向左上方翘起的偏斜**。\n"
            "- **Feller 条件（$2\\kappa\\theta > \\xi^2$）**：保证连续方差过程 $v_t$ 几乎必然严格大于 0；"
            "当现实校准违背 Feller 条件时，**全截断欧拉（Full-Truncation Euler）**能在蒙特卡洛模拟中稳健处理零边界触碰。"
        ),
        "sidebar_header": "Heston 参数与蒙特卡洛设置",
        "presets_label": "一键载入典型波动率情景",
        "preset_skew": "股票偏斜（满足 Feller）",
        "preset_feller_viol": "陡峭偏斜（违背 Feller）",
        "preset_sym": "对称微笑 (ρ = 0)",
        "preset_bs_lim": "Black-Scholes 极限 (ξ → 0)",
        "market_header": "合约与市场参数",
        "spot": "标的现价 (S₀)",
        "strike": "行权价 (K)",
        "maturity": "到期时间 T（年）",
        "rate": "无风险利率 r (%)",
        "heston_header": "Heston 随机方差参数",
        "inp_v0": "初始方差 v₀",
        "inp_theta": "长期均值方差 θ",
        "inp_kappa": "均值回归速度 κ",
        "inp_xi": "方差波动率 ξ (Vol-of-Vol)",
        "inp_rho": "股价-方差相关系数 ρ",
        "mc_header": "全截断欧拉蒙特卡洛设置",
        "inp_steps": "欧拉时间步数 (N_steps)",
        "inp_paths": "对偶模拟路径数 (N_paths)",
        "inp_seed": "固定随机种子 (Seed)",
        "err_positive_params": "标的现价 (S₀)、行权价 (K)、到期时间 (T)、初始方差 (v₀)、长期方差 (θ) 与回归速度 (κ) 必须全部严格大于 0。",
        "err_rho_bounds": "相关系数 ρ 必须严格位于 (-1, 1) 区间内。",
        "err_xi_neg": "波动率的波动率 ξ 必须非负（ξ >= 0）。",
        "sec1_header": "1. Heston 定价结果与 Feller 条件诊断",
        "sec1_desc": "对比 Heston 半解析特征函数积分（Lewis 2001 分段加密辛普森求积）、对偶全截断欧拉蒙特卡洛与恒定波动率 σ = √v₀ 的 Black-Scholes 基准价。",
        "metric_cf_call": "Heston 特征函数看涨",
        "metric_mc_call": "Heston 蒙特卡洛看涨",
        "metric_bs_call": "BS 看涨 (σ=√v₀)",
        "metric_cf_put": "Heston 特征函数看跌",
        "metric_feller_ratio": "Feller 比值 2κθ/ξ²",
        "metric_feller_status": "Feller 条件状态",
        "feller_pass": "满足 SATISFIED",
        "feller_fail": "违背 VIOLATED",
        "feller_box_pass": (
            "满足 Feller 条件：2κθ = {lhs:.4f} > ξ² = {rhs:.4f}（比值 = {ratio:.2f}x）。"
            "连续方差过程 v_t 几乎必然保持严格为正（欧拉离散负方差截断比例 = {trunc:.2f}%）。"
        ),
        "feller_box_fail": (
            "违背 Feller 条件：2κθ = {lhs:.4f} <= ξ² = {rhs:.4f}（比值 = {ratio:.2f}x）。"
            "连续方差过程可能触及零边界——这在真实股票期权校准中十分常见！全截断欧拉格式能稳健处理该情形"
            "（欧拉离散负方差截断比例 = {trunc:.2f}%）。"
        ),
        "mc_stats_caption": (
            "对应波动率：√v₀ = {s0_vol:.2f}%，√θ = {th_vol:.2f}% | "
            "全截断对偶 MC（seed={seed}, N={n:,}, steps={steps}）："
            "看涨 = {c:.4f} ± {c_se:.4f} | 看跌 = {p:.4f} ± {p_se:.4f} | 平均到期波动率 = {tv:.2f}%"
        ),
        "sec2_header": "2. 不同行权价的 Heston 隐含波动率微笑曲线",
        "sec2_desc": "在 11 个行权价（现价 S₀ 的 75%–125%）上由 Heston 半解析看涨价格反推 Black-Scholes 隐含波动率，并叠加蒙特卡洛隐含波动率（±1.96 SE）与平坦基准线。",
        "smile_tbl_k": "行权价 (K)",
        "smile_tbl_mny": "价值比 K/S₀",
        "smile_tbl_cf": "Heston CF 看涨",
        "smile_tbl_mc": "Heston MC 看涨 (±SE)",
        "smile_tbl_bs": "BS 看涨 (√v₀)",
        "smile_tbl_iv": "Heston IV (%)",
        "smile_tbl_skew": "相对 √v₀ 偏斜 (bps)",
        "sec3_header": "3. 全截断欧拉模拟轨迹：股价路径与随机波动率演化",
        "sec3_desc": "基于固定随机种子（seed={seed}）模拟风险中性股价与瞬时波动率路径，直观呈现波动率聚集效应与负相关杠杆冲击。",
        "euler_caption": (
            "左图：样本股价路径 S(t) 与行权价 K；右图：对应瞬时波动率 √v(t)⁺ 围绕长期均衡 √θ = {th_vol:.2f}% 均值回归"
            "（全截断欧拉触发负方差截断步数占比：{trunc:.2f}%）。"
        ),
        "sec4_header": "4. 数值验证面板 — 参考值与误差校验",
        "verif_intro": (
            "本面板实时检验 Heston 模型的三项核心理论性质："
            "(1) 当 θ = v₀ 且波动率的波动率 ξ → 0 时，Heston 价格收敛至 Black-Scholes 解析解；"
            "(2) 全截断欧拉蒙特卡洛与半解析特征函数积分在标准误范围内一致；"
            "(3) 独立特征函数积分与蒙特卡洛的看涨-看跌平价检验。"
        ),
        "badge_pass": "通过 PASS",
        "badge_fail": "异常 / 未通过",
        "verif_metric": "校验项 / 指标",
        "verif_ref": "参考值 / 理论目标",
        "verif_computed": "计算结果",
        "verif_error": "误差 / 余量",
        "verif_status": "状态",
        "check1_title": "校验 1 — θ = v₀ 且 ξ → 0 时 Heston 价格收敛至 Black-Scholes",
        "check1_desc": "固定当前 S₀、K、T、r、κ、ρ 并令 θ = v₀（{v0:.4f}，对应恒定 BS 波动率 σ = {sig:.2f}%），将 ξ 从 0.50 逐步缩小至 0.00，验证 Heston CF 平滑收敛至 Black-Scholes。",
        "c1_col_xi": "方差波动率 ξ",
        "c1_col_heston": "Heston CF 看涨 (θ=v₀)",
        "c1_col_bs": "Black-Scholes 看涨",
        "lbl_c1_small_xi": "ξ = 1e-4（θ = v₀）时 Heston CF vs. Black-Scholes",
        "lbl_c1_zero_xi": "ξ = 0.0（θ = v₀）时 Heston CF vs. Black-Scholes",
        "lbl_c1_mono": "小 ξ 区间单调收敛（ξ ≤ 0.05）与极限逼近",
        "c1_zero_crossing_note": (
            "说明：当 ρ < 0 时，偏度项（∝ ρξ）与波动率的波动率凸性项（∝ ξ²）在中等 ξ 处可能相互抵消，"
            "使带符号误差穿过零点；在渐近小 ξ 区间（ξ ≤ 0.05）内，|误差| 单调递减并于 ξ = 0 处收敛至 < 1e-6。"
        ),
        "check2_title": "校验 2 — 蒙特卡洛与半解析特征函数积分在标准误内一致",
        "check2_desc": "在 3.5 倍标准误容差内检验全截断对偶 MC 与半解析特征函数价格的一致性，并交叉核验 Lewis 与 Gil-Pelaez 两种独立傅里叶积分算法。",
        "lbl_c2_curr_call": "当前参数看涨期权：全截断 MC vs. CF（3.5 SE 容差）",
        "lbl_c2_curr_put": "当前参数看跌期权：全截断 MC vs. CF（3.5 SE 容差）",
        "lbl_c2_lewis_gp": "独立傅里叶积分核验：Lewis vs. Gil-Pelaez 看涨",
        "lbl_c2_bench_call": "标准算例看涨期权 (ξ=0.30, ρ=-0.70)：MC vs. CF",
        "check3_title": "校验 3 — 看涨-看跌平价检验 (C - P = S₀ - K·e^(-rT))",
        "check3_desc": "使用独立的 Lewis 看涨积分与 Gil-Pelaez 看跌积分检验当前行权价及全部 11 个微笑行权价的平价关系，并同步检验蒙特卡洛平价。",
        "lbl_c3_cf_curr": "当前行权价 K = {k:.2f} 半解析平价（Lewis C - Gil-Pelaez P）",
        "lbl_c3_cf_grid": "全部 11 个微笑行权价最大半解析平价误差",
        "lbl_c3_mc_curr": "蒙特卡洛平价 (C_MC - P_MC) vs. S₀ - K·e^(-rT)（3 SE 容差）",
        "lbl_c3_mc_pathwise": "精确同路径蒙特卡洛平价：(C_MC - P_MC) vs. e^(-rT)·E_MC[S_T - K]",
        "cjk_font_fallback_note": "提示：当前运行环境未检测到中文字体，图表坐标轴自动采用英文与数学符号以避免乱码。",
    },
}


# =============================================================================
# 3. Matplotlib Font Configuration & Plotting Helpers
# =============================================================================

CJK_FONT_CANDIDATES = [
    "PingFang SC",
    "Hiragino Sans GB",
    "Microsoft YaHei",
    "SimHei",
    "Noto Sans CJK SC",
    "Noto Sans SC",
    "WenQuanYi Micro Hei",
    "Source Han Sans SC",
    "STHeiti",
]


def configure_matplotlib_fonts(lang):
    """Configure Matplotlib fonts cleanly and detect whether CJK glyphs are available."""
    plt.rcParams["axes.unicode_minus"] = False
    if lang != "zh":
        plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Helvetica"]
        return False

    available_fonts = {f.name for f in fm.fontManager.ttflist}
    for candidate in CJK_FONT_CANDIDATES:
        if candidate in available_fonts:
            plt.rcParams["font.sans-serif"] = [candidate, "DejaVu Sans"]
            return True

    plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
    return False


def plot_smile_and_prices(
    strikes,
    cf_prices,
    mc_prices,
    mc_ses,
    bs_prices,
    cf_ivs,
    mc_ivs,
    mc_iv_ses,
    S0,
    v0,
    use_zh_labels,
):
    """
    Dual-panel chart:
      Left:  Implied Volatility Smile from Heston CF prices (+ MC IV error bars & BS flat line).
      Right: Option price comparison Heston CF vs Black-Scholes across strikes.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.4), dpi=120)

    # Left: IV Smile
    valid_cf = [i for i, iv in enumerate(cf_ivs) if iv is not None]
    if valid_cf:
        ks_cf = [strikes[i] for i in valid_cf]
        ivs_cf = [cf_ivs[i] * 100.0 for i in valid_cf]
        ax1.plot(
            ks_cf,
            ivs_cf,
            "o-",
            color="#7C3AED",
            linewidth=2.4,
            markersize=6,
            markerfacecolor="#FFFFFF",
            markeredgewidth=2.0,
            label=("Heston 特征函数隐含波动率" if use_zh_labels else "Heston Semi-Analytic IV"),
        )

    valid_mc = [
        i
        for i, (iv, se) in enumerate(zip(mc_ivs, mc_iv_ses, strict=True))
        if (iv is not None and se is not None and se * 100.0 < 8.0)
    ]
    if valid_mc:
        ks_mc = [strikes[i] for i in valid_mc]
        ivs_mc = [mc_ivs[i] * 100.0 for i in valid_mc]
        errs_mc = [1.96 * mc_iv_ses[i] * 100.0 for i in valid_mc]
        ax1.errorbar(
            ks_mc,
            ivs_mc,
            yerr=errs_mc,
            fmt="s",
            color="#2563EB",
            markersize=4.5,
            capsize=3,
            alpha=0.85,
            label=("全截断欧拉 MC IV (±1.96 SE)" if use_zh_labels else "Full-Truncation MC IV (±1.96 SE)"),
        )

    ax1.axhline(
        math.sqrt(v0) * 100.0,
        color="#DC2626",
        linestyle="--",
        linewidth=1.5,
        label=(f"BS 基准 √v₀ = {math.sqrt(v0) * 100.0:.2f}%" if use_zh_labels else f"Flat BS √v₀ = {math.sqrt(v0) * 100.0:.2f}%"),
    )
    ax1.axvline(S0, color="#6B7280", linestyle=":", linewidth=1.2)
    ax1.set_title(
        "Heston 隐含波动率微笑 / 偏斜曲线" if use_zh_labels else "Heston Implied Volatility Smile / Skew",
        fontsize=11,
        fontweight="bold",
    )
    ax1.set_xlabel("行权价 K" if use_zh_labels else "Strike Price (K)")
    ax1.set_ylabel("隐含波动率 IV (%)" if use_zh_labels else "Implied Volatility (%)")
    ax1.grid(True, linestyle=":", alpha=0.55)
    ax1.legend(frameon=True, fontsize=8.0)

    # Right: Heston vs BS Price Difference (Heston - BS) across strikes
    diff_cf = cf_prices - bs_prices
    diff_mc = mc_prices - bs_prices
    ax2.axhline(0.0, color="#374151", linewidth=1.1)
    ax2.axvline(S0, color="#6B7280", linestyle=":", linewidth=1.2)
    ax2.plot(
        strikes,
        diff_cf,
        "o-",
        color="#059669",
        linewidth=2.3,
        markersize=5.5,
        label=("Heston CF − BS(√v₀)" if use_zh_labels else "Heston CF − BS(√v₀)"),
    )
    ax2.errorbar(
        strikes,
        diff_mc,
        yerr=1.96 * mc_ses,
        fmt="s",
        color="#2563EB",
        markersize=4.5,
        capsize=3,
        alpha=0.80,
        label=("Heston MC − BS(√v₀) (±1.96 SE)" if use_zh_labels else "Heston MC − BS(√v₀) (±1.96 SE)"),
    )
    ax2.set_title(
        "Heston 与 Black-Scholes 价格差（微笑溢价）"
        if use_zh_labels
        else "Heston vs. Black-Scholes Price Difference Across Strikes",
        fontsize=11,
        fontweight="bold",
    )
    ax2.set_xlabel("行权价 K" if use_zh_labels else "Strike Price (K)")
    ax2.set_ylabel("C_Heston − C_BS" if not use_zh_labels else "价格差 C_Heston − C_BS")
    ax2.grid(True, linestyle=":", alpha=0.55)
    ax2.legend(frameon=True, fontsize=8.0)

    fig.tight_layout()
    return fig


def plot_mc_paths_and_vol(mc_res, K, T, theta, use_zh_labels):
    """Plot sample spot paths S(t) and instantaneous volatility paths sqrt(v(t)+)."""
    s_paths = mc_res["sample_s"]
    v_paths = mc_res["sample_v"]
    t_grid = np.linspace(0.0, T, mc_res["n_steps"] + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.1), dpi=120)

    n_show = min(20, s_paths.shape[0])
    for idx in range(1, n_show):
        ax1.plot(t_grid, s_paths[idx], color="#CBD5E1", linewidth=0.9, alpha=0.75)
        ax2.plot(
            t_grid,
            np.sqrt(np.maximum(v_paths[idx], 0.0)) * 100.0,
            color="#CBD5E1",
            linewidth=0.9,
            alpha=0.75,
        )

    ax1.plot(
        t_grid,
        s_paths[0],
        color="#2563EB",
        linewidth=2.1,
        label=("高亮路径 #1 S(t)" if use_zh_labels else "Highlighted Path #1 S(t)"),
    )
    ax1.axhline(
        K,
        color="#DC2626",
        linestyle="--",
        linewidth=1.5,
        label=(f"行权价 K = {K:.2f}" if use_zh_labels else f"Strike K = {K:.2f}"),
    )
    ax1.set_title(
        "全截断欧拉模拟股价路径 S(t)" if use_zh_labels else "Full-Truncation Euler Spot Paths S(t)",
        fontsize=10.8,
        fontweight="bold",
    )
    ax1.set_xlabel("时间 t（年）" if use_zh_labels else "Time t (Years)")
    ax1.set_ylabel("标的股价 S(t)" if use_zh_labels else "Spot Price S(t)")
    ax1.grid(True, linestyle=":", alpha=0.55)
    ax1.legend(frameon=True, fontsize=8.2)

    ax2.plot(
        t_grid,
        np.sqrt(np.maximum(v_paths[0], 0.0)) * 100.0,
        color="#7C3AED",
        linewidth=2.1,
        label=("高亮路径 #1 √v(t)⁺" if use_zh_labels else "Highlighted Path #1 √v(t)⁺"),
    )
    ax2.axhline(
        math.sqrt(theta) * 100.0,
        color="#059669",
        linestyle="--",
        linewidth=1.6,
        label=(f"长期波动率 √θ = {math.sqrt(theta) * 100.0:.2f}%" if use_zh_labels else f"Long-Run Vol √θ = {math.sqrt(theta) * 100.0:.2f}%"),
    )
    ax2.set_title(
        "随机瞬时波动率路径 √v(t)⁺ (%)" if use_zh_labels else "Stochastic Instantaneous Volatility Paths √v(t)⁺ (%)",
        fontsize=10.8,
        fontweight="bold",
    )
    ax2.set_xlabel("时间 t（年）" if use_zh_labels else "Time t (Years)")
    ax2.set_ylabel("瞬时波动率 (%)" if use_zh_labels else "Instantaneous Volatility (%)")
    ax2.grid(True, linestyle=":", alpha=0.55)
    ax2.legend(frameon=True, fontsize=8.2)

    fig.tight_layout()
    return fig


def plot_xi_convergence(xi_vals, errs, use_zh_labels):
    """Log-log convergence of |C_Heston(xi) - C_BS| as xi -> 0 (with theta = v0)."""
    fig, ax = plt.subplots(figsize=(7.6, 3.6), dpi=120)
    pos_x = [x for x in xi_vals if x > 0.0]
    pos_e = [max(e, 1e-16) for x, e in zip(xi_vals, errs, strict=True) if x > 0.0]

    ax.loglog(
        pos_x,
        pos_e,
        "o-",
        color="#2563EB",
        linewidth=2.2,
        markersize=6,
        label=("|Heston CF(ξ) − Black-Scholes|" if use_zh_labels else "|Heston CF(ξ) − Black-Scholes|"),
    )
    ax.invert_xaxis()
    ax.set_title(
        "Heston 收敛至 Black-Scholes（θ = v₀，ξ → 0）"
        if use_zh_labels
        else "Heston Convergence to Black-Scholes as ξ -> 0 (θ = v₀)",
        fontsize=10.8,
        fontweight="bold",
    )
    ax.set_xlabel("方差波动率 ξ（向右趋近于 0）" if use_zh_labels else "Vol-of-Vol ξ (Smaller -> Right)")
    ax.set_ylabel("|C_Heston − C_BS|")
    ax.grid(True, which="both", linestyle=":", alpha=0.55)
    ax.legend(frameon=True, fontsize=8.5)
    fig.tight_layout()
    return fig


# =============================================================================
# 4. Pure-Markdown Table Helper (Zero pandas Dependency)
# =============================================================================

def render_markdown_table(headers, rows, alignments=None):
    """Render a Markdown table without pandas."""
    if alignments is None:
        alignments = ["left"] * len(headers)

    align_tokens = []
    for align in alignments:
        if align == "right":
            align_tokens.append("---:")
        elif align == "center":
            align_tokens.append(":---:")
        else:
            align_tokens.append(":---")

    lines = [
        "| " + " | ".join(str(h) for h in headers) + " |",
        "| " + " | ".join(align_tokens) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(cell) for cell in row) + " |")

    st.markdown("\n".join(lines))


# =============================================================================
# 5. Session State Initialization & Preset Callbacks
# =============================================================================

def apply_preset(preset_key):
    cfg = PRESETS[preset_key]
    st.session_state["inp_S0"] = float(cfg["S0"])
    st.session_state["inp_K"] = float(cfg["K"])
    st.session_state["inp_T"] = float(cfg["T"])
    st.session_state["inp_r_pct"] = float(cfg["r_pct"])
    st.session_state["inp_v0"] = float(cfg["v0"])
    st.session_state["inp_theta"] = float(cfg["theta"])
    st.session_state["inp_kappa"] = float(cfg["kappa"])
    st.session_state["inp_xi"] = float(cfg["xi"])
    st.session_state["inp_rho"] = float(cfg["rho"])


def init_session_state():
    """Initialize widget defaults cleanly on first load."""
    if "lang" not in st.session_state:
        st.session_state["lang"] = "en"
    if "inp_steps" not in st.session_state:
        st.session_state["inp_steps"] = 100
    if "inp_paths" not in st.session_state:
        st.session_state["inp_paths"] = 20000
    if "inp_seed" not in st.session_state:
        st.session_state["inp_seed"] = DEFAULT_SEED
    if "lab_j_initialized" not in st.session_state:
        apply_preset("equity_skew")
        st.session_state["lab_j_initialized"] = True


def cb_load_preset(preset_key):
    apply_preset(preset_key)


# =============================================================================
# 6. Main Streamlit Application
# =============================================================================

def main():
    st.set_page_config(
        page_title="#14 · Heston Stochastic Volatility",
        page_icon="🌊",
        layout="wide",
    )
    init_session_state()

    header_col, lang_col = st.columns([4.2, 1.3])
    with lang_col:
        st.radio(
            TEXT[st.session_state["lang"]]["lang_label"],
            options=["en", "zh"],
            format_func=lambda x: "English" if x == "en" else "中文",
            horizontal=True,
            key="lang",
        )

    lang = st.session_state["lang"]
    t = TEXT[lang]
    use_zh_plot = configure_matplotlib_fonts(lang)

    with header_col:
        st.title(t["title"])
        st.caption(t["subtitle"])

    with st.expander(t["intro_expander"], expanded=False):
        st.markdown(t["intro_body"])

    # -------------------------------------------------------------------------
    # Sidebar Controls
    # -------------------------------------------------------------------------
    with st.sidebar:
        st.header(t["sidebar_header"])

        st.markdown(f"**{t['presets_label']}**")
        st.button(t["preset_skew"], on_click=cb_load_preset, args=("equity_skew",))
        st.button(t["preset_feller_viol"], on_click=cb_load_preset, args=("feller_violated",))
        st.button(t["preset_sym"], on_click=cb_load_preset, args=("symmetric_smile",))
        st.button(t["preset_bs_lim"], on_click=cb_load_preset, args=("bs_limit",))

        st.divider()
        st.subheader(t["market_header"])
        st.number_input(
            t["spot"],
            min_value=0.01,
            max_value=100000.0,
            step=1.0,
            format="%.2f",
            key="inp_S0",
        )
        st.number_input(
            t["strike"],
            min_value=0.01,
            max_value=100000.0,
            step=1.0,
            format="%.2f",
            key="inp_K",
        )
        st.number_input(
            t["maturity"],
            min_value=0.05,
            max_value=10.0,
            step=0.05,
            format="%.2f",
            key="inp_T",
        )
        st.number_input(
            t["rate"],
            min_value=-5.0,
            max_value=25.0,
            step=0.25,
            format="%.2f",
            key="inp_r_pct",
        )

        st.divider()
        st.subheader(t["heston_header"])
        st.number_input(
            t["inp_v0"],
            min_value=0.0004,
            max_value=1.00,
            step=0.005,
            format="%.4f",
            key="inp_v0",
        )
        st.number_input(
            t["inp_theta"],
            min_value=0.0004,
            max_value=1.00,
            step=0.005,
            format="%.4f",
            key="inp_theta",
        )
        st.number_input(
            t["inp_kappa"],
            min_value=0.05,
            max_value=15.0,
            step=0.25,
            format="%.2f",
            key="inp_kappa",
        )
        st.number_input(
            t["inp_xi"],
            min_value=0.0,
            max_value=2.0,
            step=0.05,
            format="%.4f",
            key="inp_xi",
        )
        st.slider(
            t["inp_rho"],
            min_value=-0.95,
            max_value=0.95,
            step=0.05,
            key="inp_rho",
        )

        st.divider()
        st.subheader(t["mc_header"])
        st.slider(t["inp_steps"], min_value=25, max_value=250, step=25, key="inp_steps")
        st.slider(t["inp_paths"], min_value=2000, max_value=40000, step=2000, key="inp_paths")
        st.number_input(t["inp_seed"], min_value=0, max_value=999999, step=1, key="inp_seed")

    S0 = float(st.session_state["inp_S0"])
    K = float(st.session_state["inp_K"])
    T = float(st.session_state["inp_T"])
    r = float(st.session_state["inp_r_pct"]) / 100.0
    v0 = float(st.session_state["inp_v0"])
    theta = float(st.session_state["inp_theta"])
    kappa = float(st.session_state["inp_kappa"])
    xi = float(st.session_state["inp_xi"])
    rho = float(st.session_state["inp_rho"])
    n_steps = int(st.session_state["inp_steps"])
    n_paths = int(st.session_state["inp_paths"])
    seed = int(st.session_state["inp_seed"])

    # Friendly Input Validation
    if S0 <= 0.0 or K <= 0.0 or T <= 0.0 or v0 <= 0.0 or theta <= 0.0 or kappa <= 0.0:
        st.error(t["err_positive_params"])
        return
    if not (-1.0 < rho < 1.0):
        st.error(t["err_rho_bounds"])
        return
    if xi < 0.0:
        st.error(t["err_xi_neg"])
        return

    # -------------------------------------------------------------------------
    # Core Computations: Semi-Analytic CF, Smile Grid & Full-Truncation MC
    # -------------------------------------------------------------------------
    smile_ratios = np.array([0.75, 0.80, 0.85, 0.90, 0.95, 1.00, 1.05, 1.10, 1.15, 1.20, 1.25], dtype=np.float64)
    smile_strikes = np.round(S0 * smile_ratios, 2)

    cf_call_k = heston_price_lewis(S0, K, T, r, v0, theta, kappa, xi, rho, option_type="call")
    cf_put_k = heston_price_gil_pelaez(S0, K, T, r, v0, theta, kappa, xi, rho, option_type="put")
    bs_call_k = bs_price(S0, K, T, r, math.sqrt(v0), option_type="call")

    smile_cf_calls = heston_price_lewis(S0, smile_strikes, T, r, v0, theta, kappa, xi, rho, option_type="call")
    smile_bs_calls = np.array(
        [bs_price(S0, float(k_val), T, r, math.sqrt(v0), "call") for k_val in smile_strikes],
        dtype=np.float64,
    )

    mc_res = heston_mc_full_truncation(
        S0,
        K,
        T,
        r,
        v0,
        theta,
        kappa,
        xi,
        rho,
        n_paths=n_paths,
        n_steps=n_steps,
        smile_strikes=smile_strikes,
        seed=seed,
        store_sample_paths=True,
    )
    feller = feller_diagnostics(kappa, theta, xi)

    # -------------------------------------------------------------------------
    # Section 1: Pricing Snapshot & Feller Condition Display
    # -------------------------------------------------------------------------
    st.header(t["sec1_header"])
    st.markdown(t["sec1_desc"])

    feller_ratio_str = "∞" if math.isinf(feller["ratio"]) else f"{feller['ratio']:.2f}x"
    m1, m2, m3, m4, m5, m6 = st.columns(6)
    m1.metric(t["metric_cf_call"], f"{cf_call_k:.4f}")
    m2.metric(
        t["metric_mc_call"],
        f"{mc_res['call_price']:.4f}",
        delta=f"±{mc_res['call_se']:.4f} SE",
        delta_color="off",
    )
    m3.metric(t["metric_bs_call"], f"{bs_call_k:.4f}")
    m4.metric(t["metric_cf_put"], f"{cf_put_k:.4f}")
    m5.metric(t["metric_feller_ratio"], feller_ratio_str)
    m6.metric(
        t["metric_feller_status"],
        t["feller_pass"] if feller["satisfied"] else t["feller_fail"],
    )

    if feller["satisfied"]:
        st.success(
            t["feller_box_pass"].format(
                lhs=feller["lhs"],
                rhs=feller["rhs"],
                ratio=feller["ratio"] if not math.isinf(feller["ratio"]) else 9999.0,
                trunc=mc_res["truncation_rate"] * 100.0,
            )
        )
    else:
        st.warning(
            t["feller_box_fail"].format(
                lhs=feller["lhs"],
                rhs=feller["rhs"],
                ratio=feller["ratio"],
                trunc=mc_res["truncation_rate"] * 100.0,
            )
        )

    st.caption(
        t["mc_stats_caption"].format(
            s0_vol=math.sqrt(v0) * 100.0,
            th_vol=math.sqrt(theta) * 100.0,
            seed=seed,
            n=mc_res["n_paths"],
            steps=mc_res["n_steps"],
            c=mc_res["call_price"],
            c_se=mc_res["call_se"],
            p=mc_res["put_price"],
            p_se=mc_res["put_se"],
            tv=mc_res["mean_term_vol"] * 100.0,
        )
    )

    st.divider()

    # -------------------------------------------------------------------------
    # Section 2: Implied Volatility Smile Across Strikes
    # -------------------------------------------------------------------------
    st.header(t["sec2_header"])
    st.markdown(t["sec2_desc"])

    cf_ivs = []
    mc_ivs = []
    mc_iv_ses = []
    for idx, k_val in enumerate(smile_strikes):
        iv_cf = solve_iv_call(float(smile_cf_calls[idx]), S0, float(k_val), T, r)
        iv_mc = solve_iv_call(float(mc_res["smile_mc_prices"][idx]), S0, float(k_val), T, r)
        cf_ivs.append(iv_cf)
        mc_ivs.append(iv_mc)
        if iv_mc is not None:
            v_g = bs_vega(S0, float(k_val), T, r, iv_mc)
            mc_iv_ses.append(float(mc_res["smile_mc_ses"][idx]) / v_g if v_g > 0.5 else None)
        else:
            mc_iv_ses.append(None)

    fig_smile = plot_smile_and_prices(
        smile_strikes,
        smile_cf_calls,
        mc_res["smile_mc_prices"],
        mc_res["smile_mc_ses"],
        smile_bs_calls,
        cf_ivs,
        mc_ivs,
        mc_iv_ses,
        S0,
        v0,
        use_zh_plot,
    )
    st.pyplot(fig_smile)
    plt.close(fig_smile)

    base_vol = math.sqrt(v0)
    smile_rows = []
    for idx, k_val in enumerate(smile_strikes):
        iv_val = cf_ivs[idx]
        iv_str = f"{iv_val * 100.0:.3f}%" if iv_val is not None else "—"
        skew_str = f"{(iv_val - base_vol) * 1e4:+.1f}" if iv_val is not None else "—"
        smile_rows.append(
            [
                f"{float(k_val):.2f}",
                f"{float(k_val) / S0:.2f}x",
                f"{float(smile_cf_calls[idx]):.4f}",
                f"{float(mc_res['smile_mc_prices'][idx]):.4f} (±{float(mc_res['smile_mc_ses'][idx]):.4f})",
                f"{float(smile_bs_calls[idx]):.4f}",
                iv_str,
                skew_str,
            ]
        )

    render_markdown_table(
        [
            t["smile_tbl_k"],
            t["smile_tbl_mny"],
            t["smile_tbl_cf"],
            t["smile_tbl_mc"],
            t["smile_tbl_bs"],
            t["smile_tbl_iv"],
            t["smile_tbl_skew"],
        ],
        smile_rows,
        alignments=["right", "right", "right", "right", "right", "right", "right"],
    )

    st.divider()

    # -------------------------------------------------------------------------
    # Section 3: Full-Truncation Euler MC Paths & Variance Dynamics
    # -------------------------------------------------------------------------
    st.header(t["sec3_header"])
    st.markdown(t["sec3_desc"].format(seed=seed))

    fig_paths = plot_mc_paths_and_vol(mc_res, K, T, theta, use_zh_plot)
    st.pyplot(fig_paths)
    plt.close(fig_paths)

    st.caption(
        t["euler_caption"].format(
            th_vol=math.sqrt(theta) * 100.0,
            trunc=mc_res["truncation_rate"] * 100.0,
        )
    )

    if lang == "zh" and not use_zh_plot:
        st.caption(t["cjk_font_fallback_note"])

    st.divider()

    # -------------------------------------------------------------------------
    # Section 4: Verification Panel (3 Required Checks)
    # -------------------------------------------------------------------------
    st.header(t["sec4_header"])
    st.markdown(t["verif_intro"])

    # Round 4 uniform summary panel: slot reserved at the top of this section,
    # filled at the end once every detailed check below has been computed.
    verification_panel_slot = st.empty()

    # --- Check 1: Heston Price -> Black-Scholes as Vol-of-Vol xi -> 0 with theta = v0 ---
    st.subheader(t["check1_title"])
    st.caption(t["check1_desc"].format(v0=v0, sig=math.sqrt(v0) * 100.0))

    xi_sweep = [0.50, 0.20, 0.05, 0.01, 1e-4, 0.0]
    bs_ref_v0 = bs_price(S0, K, T, r, math.sqrt(v0), option_type="call")
    xi_prices = [
        heston_price_lewis(S0, K, T, r, v0, v0, kappa, x_val, rho, option_type="call")
        for x_val in xi_sweep
    ]
    xi_errs = [abs(p - bs_ref_v0) for p in xi_prices]

    c1_sweep_rows = []
    for x_val, h_p, err_p in zip(xi_sweep, xi_prices, xi_errs, strict=True):
        x_str = f"{x_val:.4f}" if x_val >= 0.001 else (f"{x_val:.1e}" if x_val > 0.0 else "0.0")
        c1_sweep_rows.append([x_str, f"{h_p:.8f}", f"{bs_ref_v0:.8f}", f"{err_p:.2e}"])

    render_markdown_table(
        [t["c1_col_xi"], t["c1_col_heston"], t["c1_col_bs"], t["verif_error"]],
        c1_sweep_rows,
        alignments=["right", "right", "right", "right"],
    )
    st.caption(t["c1_zero_crossing_note"])

    err_xi_1e4 = xi_errs[-2]
    err_xi_0 = xi_errs[-1]
    # Strict limit checks unchanged (xi = 0 check is stricter than 1e-6 on this page).
    limit_1e4_ok = err_xi_1e4 < 1e-3
    limit_0_ok = err_xi_0 < 1e-8
    # For rho < 0 the signed error can cross zero at moderate xi (skew vs.
    # vol-of-vol convexity), so |err| is not globally monotone; require
    # monotone decay in the asymptotic small-xi tail plus overall decay.
    # xi_sweep is in descending order: [0.50, 0.20, 0.05, 0.01, 1e-4, 0.0].
    small_xi_errs = [
        err for xi_val, err in zip(xi_sweep, xi_errs, strict=True) if xi_val <= 0.05
    ]
    tail_monotone = len(small_xi_errs) >= 2 and all(
        small_xi_errs[i] >= small_xi_errs[i + 1] - 1e-12
        for i in range(len(small_xi_errs) - 1)
    )
    overall_decay = xi_errs[-1] < xi_errs[-2] < xi_errs[0]
    bs_limit_monotone_ok = bool(tail_monotone and overall_decay)

    render_markdown_table(
        [t["verif_metric"], t["verif_ref"], t["verif_computed"], t["verif_error"], t["verif_status"]],
        [
            [
                t["lbl_c1_small_xi"],
                f"{bs_ref_v0:.8f}",
                f"{xi_prices[-2]:.8f}",
                f"{err_xi_1e4:.2e}",
                t["badge_pass"] if limit_1e4_ok else t["badge_fail"],
            ],
            [
                t["lbl_c1_zero_xi"],
                f"{bs_ref_v0:.8f}",
                f"{xi_prices[-1]:.8f}",
                f"{err_xi_0:.2e}",
                t["badge_pass"] if limit_0_ok else t["badge_fail"],
            ],
            [
                t["lbl_c1_mono"],
                "e(0.05) >= e(0.01) >= e(1e-4) >= e(0)",
                f"{small_xi_errs[0]:.2e} → {err_xi_0:.2e}",
                f"ratio {small_xi_errs[0] / max(err_xi_0, 1e-16):.1e}x",
                t["badge_pass"] if bs_limit_monotone_ok else t["badge_fail"],
            ],
        ],
        alignments=["left", "right", "right", "right", "center"],
    )

    fig_xi = plot_xi_convergence(xi_sweep, xi_errs, use_zh_plot)
    st.pyplot(fig_xi)
    plt.close(fig_xi)

    # --- Check 2: MC vs. Semi-Analytic CF Agreement Within Standard Error ---
    st.subheader(t["check2_title"])
    st.caption(t["check2_desc"])

    gp_call_k = heston_price_gil_pelaez(S0, K, T, r, v0, theta, kappa, xi, rho, option_type="call")
    err_lewis_gp = abs(cf_call_k - gp_call_k)

    err_mc_call = abs(mc_res["call_price"] - cf_call_k)
    z_mc_call = err_mc_call / max(mc_res["call_se"], 1e-12)
    tol_mc_call = max(3.5 * mc_res["call_se"], 0.01)

    err_mc_put = abs(mc_res["put_price"] - cf_put_k)
    z_mc_put = err_mc_put / max(mc_res["put_se"], 1e-12)
    tol_mc_put = max(3.5 * mc_res["put_se"], 0.01)

    # Canonical benchmark MC vs CF check
    bm = BENCH_HESTON
    bm_cf = heston_price_lewis(
        bm["S0"], bm["K"], bm["T"], bm["r"], bm["v0"], bm["theta"], bm["kappa"], bm["xi"], bm["rho"], "call"
    )
    bm_mc = heston_mc_full_truncation(
        bm["S0"],
        bm["K"],
        bm["T"],
        bm["r"],
        bm["v0"],
        bm["theta"],
        bm["kappa"],
        bm["xi"],
        bm["rho"],
        n_paths=bm["n_paths"],
        n_steps=bm["n_steps"],
        seed=bm["seed"],
    )
    err_bm_mc = abs(bm_mc["call_price"] - bm_cf)
    z_bm_mc = err_bm_mc / max(bm_mc["call_se"], 1e-12)
    tol_bm_mc = max(3.5 * bm_mc["call_se"], 0.01)

    c2_rows = [
        [
            t["lbl_c2_curr_call"],
            f"{cf_call_k:.5f} (±{tol_mc_call:.4f})",
            f"{mc_res['call_price']:.5f}",
            f"{err_mc_call:.5f} ({z_mc_call:.2f} SE)",
            t["badge_pass"] if err_mc_call <= tol_mc_call else t["badge_fail"],
        ],
        [
            t["lbl_c2_curr_put"],
            f"{cf_put_k:.5f} (±{tol_mc_put:.4f})",
            f"{mc_res['put_price']:.5f}",
            f"{err_mc_put:.5f} ({z_mc_put:.2f} SE)",
            t["badge_pass"] if err_mc_put <= tol_mc_put else t["badge_fail"],
        ],
        [
            t["lbl_c2_lewis_gp"],
            f"{gp_call_k:.8f}",
            f"{cf_call_k:.8f}",
            f"{err_lewis_gp:.2e}",
            t["badge_pass"] if err_lewis_gp < 1e-6 else t["badge_fail"],
        ],
        [
            t["lbl_c2_bench_call"],
            f"{bm_cf:.5f} (±{tol_bm_mc:.4f})",
            f"{bm_mc['call_price']:.5f}",
            f"{err_bm_mc:.5f} ({z_bm_mc:.2f} SE)",
            t["badge_pass"] if err_bm_mc <= tol_bm_mc else t["badge_fail"],
        ],
    ]
    render_markdown_table(
        [t["verif_metric"], t["verif_ref"], t["verif_computed"], t["verif_error"], t["verif_status"]],
        c2_rows,
        alignments=["left", "right", "right", "right", "center"],
    )

    # --- Check 3: Put-Call Parity ---
    st.subheader(t["check3_title"])
    st.caption(t["check3_desc"])

    parity_rhs_k = S0 - K * math.exp(-r * T)
    cf_lhs_k = cf_call_k - cf_put_k
    err_pcp_cf_k = abs(cf_lhs_k - parity_rhs_k)

    # Independent Lewis Call - Gil-Pelaez Put across all 11 smile strikes
    grid_pcp_errs = []
    for idx, k_val in enumerate(smile_strikes):
        kf = float(k_val)
        p_gp = heston_price_gil_pelaez(S0, kf, T, r, v0, theta, kappa, xi, rho, option_type="put")
        rhs_i = S0 - kf * math.exp(-r * T)
        grid_pcp_errs.append(abs((float(smile_cf_calls[idx]) - p_gp) - rhs_i))
    max_grid_pcp_err = max(grid_pcp_errs)

    mc_lhs_k = mc_res["call_price"] - mc_res["put_price"]
    err_pcp_mc_exact = abs(mc_lhs_k - parity_rhs_k)
    tol_pcp_mc = max(3.0 * mc_res["fwd_se"], 1e-6)
    err_pcp_mc_pathwise = abs(mc_lhs_k - mc_res["fwd_mc"])

    c3_rows = [
        [
            t["lbl_c3_cf_curr"].format(k=K),
            f"{parity_rhs_k:+.8f}",
            f"{cf_lhs_k:+.8f}",
            f"{err_pcp_cf_k:.2e}",
            t["badge_pass"] if err_pcp_cf_k < 1e-6 else t["badge_fail"],
        ],
        [
            t["lbl_c3_cf_grid"],
            "0.00000000",
            f"{max_grid_pcp_err:.2e}",
            f"{max_grid_pcp_err:.2e}",
            t["badge_pass"] if max_grid_pcp_err < 1e-6 else t["badge_fail"],
        ],
        [
            t["lbl_c3_mc_curr"],
            f"{parity_rhs_k:+.5f} (±{tol_pcp_mc:.4f})",
            f"{mc_lhs_k:+.5f}",
            f"{err_pcp_mc_exact:.5f} ({err_pcp_mc_exact / max(mc_res['fwd_se'], 1e-12):.2f} SE)",
            t["badge_pass"] if err_pcp_mc_exact <= tol_pcp_mc else t["badge_fail"],
        ],
        [
            t["lbl_c3_mc_pathwise"],
            f"{mc_res['fwd_mc']:+.10f}",
            f"{mc_lhs_k:+.10f}",
            f"{err_pcp_mc_pathwise:.2e}",
            t["badge_pass"] if err_pcp_mc_pathwise < 1e-11 * max(1.0, S0) else t["badge_fail"],
        ],
    ]
    render_markdown_table(
        [t["verif_metric"], t["verif_ref"], t["verif_computed"], t["verif_error"], t["verif_status"]],
        c3_rows,
        alignments=["left", "right", "right", "right", "center"],
    )


    # --- Round 4 uniform summary panel (rendered in the slot at the top) ---
    with verification_panel_slot.container():
        render_verification_panel(
            [
                VerificationCheck(
                    name_en="Black–Scholes limit (vol-of-vol → 0)",
                    name_zh="波动率的波动率趋零收敛至 Black–Scholes",
                    passed=bool(
                        limit_1e4_ok and limit_0_ok and bs_limit_monotone_ok
                    ),
                    expected=bs_ref_v0,
                    actual=xi_prices[-1],
                    tolerance=1e-8,
                    detail_en=(
                        f"xi=1e-4 err {err_xi_1e4:.2e} (tol 1e-3); "
                        f"small-xi (xi <= 0.05) monotone decay & overall decay: "
                        f"{bs_limit_monotone_ok}"
                    ),
                    detail_zh=(
                        f"ξ=1e-4 误差 {err_xi_1e4:.2e}（容差 1e-3）；"
                        f"小 ξ 区间（ξ ≤ 0.05）单调递减与整体衰减："
                        f"{bs_limit_monotone_ok}"
                    ),
                ),
                VerificationCheck(
                    name_en="Lewis vs Gil-Pelaez semi-analytic agreement",
                    name_zh="Lewis 与 Gil-Pelaez 半解析解一致性",
                    passed=bool(err_lewis_gp < 1e-6),
                    expected=gp_call_k,
                    actual=cf_call_k,
                    tolerance=1e-6,
                ),
                VerificationCheck(
                    name_en="Heston MC vs semi-analytic within SE",
                    name_zh="Heston 蒙特卡洛与半解析解误差在标准误内",
                    passed=bool(
                        err_mc_call <= tol_mc_call
                        and err_mc_put <= tol_mc_put
                        and err_bm_mc <= tol_bm_mc
                    ),
                    expected=cf_call_k,
                    actual=mc_res["call_price"],
                    tolerance=f"3.5 SE ({tol_mc_call:.4f})",
                    detail_en=(
                        f"call err {err_mc_call:.5f} ({z_mc_call:.2f} SE); "
                        f"put err {err_mc_put:.5f} ({z_mc_put:.2f} SE, "
                        f"tol {tol_mc_put:.4f}); benchmark call err "
                        f"{err_bm_mc:.5f} ({z_bm_mc:.2f} SE, "
                        f"tol {tol_bm_mc:.4f})"
                    ),
                    detail_zh=(
                        f"看涨误差 {err_mc_call:.5f}（{z_mc_call:.2f} SE）；"
                        f"看跌误差 {err_mc_put:.5f}（{z_mc_put:.2f} SE，"
                        f"容差 {tol_mc_put:.4f}）；基准看涨误差 "
                        f"{err_bm_mc:.5f}（{z_bm_mc:.2f} SE，"
                        f"容差 {tol_bm_mc:.4f}）"
                    ),
                ),
                VerificationCheck(
                    name_en="Put–call parity",
                    name_zh="看涨–看跌平价检验",
                    passed=bool(
                        err_pcp_cf_k < 1e-6
                        and max_grid_pcp_err < 1e-6
                        and err_pcp_mc_exact <= tol_pcp_mc
                        and err_pcp_mc_pathwise < 1e-11 * max(1.0, S0)
                    ),
                    expected=parity_rhs_k,
                    actual=cf_lhs_k,
                    tolerance=1e-6,
                    detail_en=(
                        f"max grid err {max_grid_pcp_err:.2e}; MC err "
                        f"{err_pcp_mc_exact:.5f} (tol {tol_pcp_mc:.4f}); "
                        f"pathwise err {err_pcp_mc_pathwise:.2e}"
                    ),
                    detail_zh=(
                        f"网格最大误差 {max_grid_pcp_err:.2e}；蒙特卡洛误差 "
                        f"{err_pcp_mc_exact:.5f}（容差 {tol_pcp_mc:.4f}）；"
                        f"逐路径误差 {err_pcp_mc_pathwise:.2e}"
                    ),
                ),
            ],
            lang=lang,
            show_heading=False,
        )


if __name__ == "__main__":
    run_with_state_persistence(main, "lab14", PERSISTED_PARAMS)
