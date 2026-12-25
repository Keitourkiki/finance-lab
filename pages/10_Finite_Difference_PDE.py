import math
import sys
from pathlib import Path

import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
from mc_lab.lab_chrome import VerificationCheck, render_verification_panel  # noqa: E402
from mc_lab.state_store import NO_DEFAULT, run_with_state_persistence  # noqa: E402

# R5 cross-page edit persistence allowlist: session key -> default
# (NO_DEFAULT = page init/default applies; "*" = dynamic key prefix;
# language value is carried by canonical flab::lang, default declares style).
PERSISTED_PARAMS = {
    'lang': "en",
    'inp_option_type': NO_DEFAULT,
    'inp_style': NO_DEFAULT,
    'inp_S': NO_DEFAULT,
    'inp_K': NO_DEFAULT,
    'inp_T': NO_DEFAULT,
    'inp_r_pct': NO_DEFAULT,
    'inp_sigma_pct': NO_DEFAULT,
    'inp_M': NO_DEFAULT,
    'inp_N': NO_DEFAULT,
}
from mc_lab.stats_helpers import norm_cdf, norm_pdf  # noqa: E402

# =============================================================================
# 1. Mathematical Core: Black-Scholes Analytic & Finite-Difference PDE Solvers
# =============================================================================

SQRT_2 = math.sqrt(2.0)
SQRT_2PI = math.sqrt(2.0 * math.pi)

DEFAULT_BENCH = {
    "S": 100.0,
    "K": 100.0,
    "T": 1.0,
    "r": 0.05,
    "sigma": 0.20,
}




def bs_price_scalar(S, K, T, r, sigma, option_type="call"):
    """Exact Black-Scholes-Merton price for a non-dividend European option (scalar S)."""
    if T <= 0.0:
        return max(0.0, S - K) if option_type == "call" else max(0.0, K - S)
    disc_k = K * math.exp(-r * T)
    if sigma <= 0.0:
        return max(0.0, S - disc_k) if option_type == "call" else max(0.0, disc_k - S)
    if S <= 0.0:
        return 0.0 if option_type == "call" else disc_k

    sqrt_t = math.sqrt(T)
    vol_sqrt_t = sigma * sqrt_t
    d1 = (math.log(S / K) + (r + 0.5 * sigma * sigma) * T) / vol_sqrt_t
    d2 = d1 - vol_sqrt_t
    if option_type == "call":
        return S * norm_cdf(d1) - disc_k * norm_cdf(d2)
    return disc_k * norm_cdf(-d2) - S * norm_cdf(-d1)


def bs_price_array(S_arr, K, T, r, sigma, option_type="call"):
    """Vectorized Black-Scholes European price over a 1D array of spot prices."""
    s = np.asarray(S_arr, dtype=np.float64)
    return np.fromiter(
        (bs_price_scalar(float(sv), K, T, r, sigma, option_type=option_type) for sv in s),
        dtype=np.float64,
        count=s.size,
    )


def bs_greeks_scalar(S, K, T, r, sigma, option_type="call"):
    """Analytical Black-Scholes Delta, Gamma, and annual Theta."""
    sqrt_t = math.sqrt(T)
    vol_sqrt_t = sigma * sqrt_t
    disc_k = K * math.exp(-r * T)
    d1 = (math.log(S / K) + (r + 0.5 * sigma * sigma) * T) / vol_sqrt_t
    d2 = d1 - vol_sqrt_t
    pdf_d1 = norm_pdf(d1)

    gamma = pdf_d1 / (S * vol_sqrt_t)
    if option_type == "call":
        delta = norm_cdf(d1)
        theta = -(S * pdf_d1 * sigma) / (2.0 * sqrt_t) - r * disc_k * norm_cdf(d2)
    else:
        delta = norm_cdf(d1) - 1.0
        theta = -(S * pdf_d1 * sigma) / (2.0 * sqrt_t) + r * disc_k * norm_cdf(-d2)
    return {"delta": delta, "gamma": gamma, "theta": theta}


def interp_cubic_uniform(x_grid, y_grid, x_target):
    """
    4-point Lagrange cubic interpolation on a sorted 1D grid x_grid.
    Preserves O(dx^4) accuracy when S0 does not coincide with a grid node.
    """
    n = len(x_grid)
    if x_target <= x_grid[0]:
        return float(y_grid[0])
    if x_target >= x_grid[-1]:
        return float(y_grid[-1])

    idx = int(np.searchsorted(x_grid, x_target))
    if abs(x_grid[idx] - x_target) < 1e-13:
        return float(y_grid[idx])

    start = max(0, min(n - 4, idx - 2))
    xs = x_grid[start : start + 4]
    ys = y_grid[start : start + 4]

    val = 0.0
    for i in range(4):
        li = 1.0
        xi = float(xs[i])
        for j in range(4):
            if i != j:
                li *= (x_target - float(xs[j])) / (xi - float(xs[j]))
        val += float(ys[i]) * li
    return float(val)


def build_log_spot_grid(S0, K, T, r, sigma, M):
    """
    Build a uniform log-spot grid x = ln(S / K) centered symmetrically on [-L, +L]
    with M even intervals so strike K (x = 0) lies directly on grid node M // 2.
    """
    M_even = int(M) + (int(M) % 2)
    x0 = math.log(S0 / K)
    nu = r - 0.5 * sigma * sigma
    half_width = max(
        5.0 * sigma * math.sqrt(T) + abs(nu) * T,
        abs(x0) + 2.5 * sigma * math.sqrt(T),
        1.5,
    )
    half_width = min(half_width, 6.0)
    x_grid = np.linspace(-half_width, half_width, M_even + 1)
    dx = float(x_grid[1] - x_grid[0])
    S_grid = K * np.exp(x_grid)
    return x_grid, S_grid, dx, half_width


def boundary_values(S_min, S_max, K, tau, r, option_type, exercise_style):
    """Dirichlet boundary values at x_min (S_min) and x_max (S_max) at time-to-maturity tau."""
    disc_k = K * math.exp(-r * tau)
    if option_type == "call":
        v_low = 0.0
        v_high_eu = max(0.0, S_max - disc_k)
        v_high = max(v_high_eu, S_max - K) if exercise_style == "american" else v_high_eu
    else:
        v_low_eu = max(0.0, disc_k - S_min)
        v_low = max(v_low_eu, K - S_min) if exercise_style == "american" else v_low_eu
        v_high = 0.0
    return v_low, v_high


def explicit_stability_metrics(dx, dt, r, sigma):
    """
    Compute exact stability diagnostics for the explicit finite-difference scheme
    on the log-spot Black-Scholes PDE:
        dV/dtau = 0.5 * sigma^2 * d2V/dx2 + (r - 0.5 * sigma^2) * dV/dx - r * V
    """
    nu = r - 0.5 * sigma * sigma
    cfl_ratio = (sigma * sigma * dt) / (dx * dx)  # hard diffusion limit: <= 1.0
    dt_hard_max = 1.0 / ((sigma * sigma) / (dx * dx) + max(r, 0.0))
    dt_diff_limit = (dx * dx) / (sigma * sigma)
    dt_conservative = (dx * dx) / (2.0 * sigma * sigma)  # conservative half-step rule

    a_e = dt * (0.5 * sigma * sigma / (dx * dx) - 0.5 * nu / dx)
    b_e = 1.0 - dt * (sigma * sigma / (dx * dx) + r)
    c_e = dt * (0.5 * sigma * sigma / (dx * dx) + 0.5 * nu / dx)
    peclet = abs(nu) * dx / (sigma * sigma) if sigma > 0.0 else math.inf

    # Von Neumann exact maximum amplification across frequencies theta in [0, pi]
    theta = np.linspace(0.0, math.pi, 361)
    real_g = 1.0 - r * dt - cfl_ratio * (1.0 - np.cos(theta))
    imag_g = (nu * dt / dx) * np.sin(theta)
    mag_g = np.sqrt(real_g * real_g + imag_g * imag_g)
    max_amp = float(np.max(mag_g))

    is_von_neumann_stable = max_amp <= 1.0 + 1e-12
    is_monotone = (a_e >= -1e-12) and (b_e >= -1e-12) and (c_e >= -1e-12)
    is_conservative = dt <= dt_conservative + 1e-12

    return {
        "dx": dx,
        "dt": dt,
        "nu": nu,
        "cfl_ratio": cfl_ratio,
        "dt_hard_max": dt_hard_max,
        "dt_diff_limit": dt_diff_limit,
        "dt_conservative": dt_conservative,
        "peclet": peclet,
        "a_e": a_e,
        "b_e": b_e,
        "c_e": c_e,
        "max_amp": max_amp,
        "is_vn_stable": is_von_neumann_stable,
        "is_monotone": is_monotone,
        "is_conservative": is_conservative,
    }


def thomas_factorize(m, lower, diag, upper):
    """Pre-factorize a constant-coefficient tridiagonal matrix of size m x m."""
    inv_pivots = np.empty(m, dtype=np.float64)
    c_prime = np.empty(m - 1, dtype=np.float64) if m > 1 else np.empty(0, dtype=np.float64)

    inv_p = 1.0 / diag
    inv_pivots[0] = inv_p
    if m > 1:
        c_prime[0] = upper * inv_p
        for k in range(1, m - 1):
            inv_p = 1.0 / (diag - lower * c_prime[k - 1])
            inv_pivots[k] = inv_p
            c_prime[k] = upper * inv_p
        inv_pivots[m - 1] = 1.0 / (diag - lower * c_prime[m - 2])
    return inv_pivots, c_prime


def thomas_solve_prefactored(rhs, lower, inv_pivots, c_prime):
    """Solve tridiagonal linear system in O(m) using pre-factorized pivots."""
    m = len(rhs)
    d_prime = np.empty(m, dtype=np.float64)
    d_prime[0] = rhs[0] * inv_pivots[0]
    for k in range(1, m):
        d_prime[k] = (rhs[k] - lower * d_prime[k - 1]) * inv_pivots[k]

    x = np.empty(m, dtype=np.float64)
    x[m - 1] = d_prime[m - 1]
    for k in range(m - 2, -1, -1):
        x[k] = d_prime[k] - c_prime[k] * x[k + 1]
    return x


def psor_solve_tridiagonal(v_init, rhs, payoff, lower, diag, upper, omega=1.25, tol=1e-9, max_iter=300):
    """
    Vectorized Red-Black Projected Successive Over-Relaxation (PSOR) solver
    for the 1D tridiagonal American option Linear Complementarity Problem:
        A v >= rhs,   v >= payoff,   (A v - rhs)^T (v - payoff) = 0
    """
    m = len(rhs)
    v_pad = np.zeros(m + 2, dtype=np.float64)
    v_pad[1 : m + 1] = np.maximum(v_init, payoff)
    inv_diag = 1.0 / diag

    rhs_even = rhs[0::2]
    rhs_odd = rhs[1::2]
    pay_even = payoff[0::2]
    pay_odd = payoff[1::2]

    for _ in range(max_iter):
        v_prev = v_pad[1 : m + 1].copy()

        # Red sweep: even indices k = 0, 2, 4, ...
        gs_even = (rhs_even - lower * v_pad[0:m:2] - upper * v_pad[2 : m + 2 : 2]) * inv_diag
        cur_even = v_pad[1 : m + 1 : 2]
        v_pad[1 : m + 1 : 2] = np.maximum(pay_even, cur_even + omega * (gs_even - cur_even))

        # Black sweep: odd indices k = 1, 3, 5, ...
        if m > 1:
            gs_odd = (rhs_odd - lower * v_pad[1:m:2] - upper * v_pad[3 : m + 2 : 2]) * inv_diag
            cur_odd = v_pad[2 : m + 1 : 2]
            v_pad[2 : m + 1 : 2] = np.maximum(pay_odd, cur_odd + omega * (gs_odd - cur_odd))

        if float(np.max(np.abs(v_pad[1 : m + 1] - v_prev))) < tol:
            break

    return v_pad[1 : m + 1]


def extract_pde_greeks(x_grid, S_grid, v_final, v_prev, dt, S0, K):
    """Extract PDE Delta, Gamma, and annual Theta at spot S0 using centered differences in x."""
    x0 = math.log(S0 / K)
    idx = int(np.argmin(np.abs(x_grid - x0)))
    idx = max(1, min(len(x_grid) - 2, idx))
    dx = float(x_grid[1] - x_grid[0])

    # Compute local derivatives at grid points near S0 and interpolate to x0
    dv_dx = np.zeros_like(v_final)
    d2v_dx2 = np.zeros_like(v_final)
    dv_dx[1:-1] = (v_final[2:] - v_final[:-2]) / (2.0 * dx)
    d2v_dx2[1:-1] = (v_final[2:] - 2.0 * v_final[1:-1] + v_final[:-2]) / (dx * dx)

    dv_dx_0 = interp_cubic_uniform(x_grid[1:-1], dv_dx[1:-1], x0)
    d2v_dx2_0 = interp_cubic_uniform(x_grid[1:-1], d2v_dx2[1:-1], x0)
    v_now_0 = interp_cubic_uniform(x_grid, v_final, x0)
    v_prev_0 = interp_cubic_uniform(x_grid, v_prev, x0)

    delta = dv_dx_0 / S0
    gamma = (d2v_dx2_0 - dv_dx_0) / (S0 * S0)
    theta = -(v_now_0 - v_prev_0) / dt
    return {"delta": float(delta), "gamma": float(gamma), "theta": float(theta)}


def solve_bs_pde(
    S0,
    K,
    T,
    r,
    sigma,
    M,
    N,
    option_type="call",
    exercise_style="european",
    scheme="crank_nicolson",
    store_surface=False,
):
    """
    Solve the Black-Scholes PDE on a uniform log-spot grid x = ln(S/K) using either:
      - scheme="explicit"        (forward Euler in tau, central differences in x)
      - scheme="crank_nicolson"  (theta=0.5, Thomas algorithm for European, Red-Black PSOR for American)
    """
    x_grid, S_grid, dx, half_width = build_log_spot_grid(S0, K, T, r, sigma, M)
    M_eff = len(x_grid) - 1
    N_eff = int(N)
    dt = T / float(N_eff)
    nu = r - 0.5 * sigma * sigma

    payoff = np.maximum(S_grid - K, 0.0) if option_type == "call" else np.maximum(K - S_grid, 0.0)
    v = payoff.copy()
    v_prev = v.copy()

    # Coefficients of spatial operator L: (LV)_i = alpha V_{i-1} + beta V_i + gamma V_{i+1}
    alpha = 0.5 * sigma * sigma / (dx * dx) - 0.5 * nu / dx
    beta = -(sigma * sigma) / (dx * dx) - r
    gamma = 0.5 * sigma * sigma / (dx * dx) + 0.5 * nu / dx

    stability = explicit_stability_metrics(dx, dt, r, sigma)
    is_american = exercise_style == "american"

    # Decide which time indices to record for surface / slice plots (up to ~60 time slices)
    if store_surface:
        max_slices = min(N_eff + 1, 61)
        record_steps = sorted({int(round(k * N_eff / (max_slices - 1))) for k in range(max_slices)})
        record_set = set(record_steps)
        surface_taus = [0.0]
        surface_vals = [v.copy()]
        exercise_boundary = [K]
    else:
        record_set = set()
        surface_taus = None
        surface_vals = None
        exercise_boundary = None

    blew_up = False
    blowup_step = None
    overflow_cap = 1e7 * max(S0, K, 1.0)

    if scheme == "explicit":
        a_e = dt * alpha
        b_e = 1.0 + dt * beta
        c_e = dt * gamma

        for n in range(1, N_eff + 1):
            tau = n * dt
            v_prev = v.copy()
            v_new = np.empty_like(v)
            v_new[1:-1] = a_e * v[:-2] + b_e * v[1:-1] + c_e * v[2:]
            v_low, v_high = boundary_values(S_grid[0], S_grid[-1], K, tau, r, option_type, exercise_style)
            v_new[0] = v_low
            v_new[-1] = v_high

            if is_american:
                v_new = np.maximum(v_new, payoff)

            if (not np.all(np.isfinite(v_new))) or float(np.max(np.abs(v_new))) > overflow_cap:
                blew_up = True
                blowup_step = n
                v = v_new
                break

            v = v_new
            if store_surface and n in record_set:
                surface_taus.append(tau)
                surface_vals.append(v.copy())
                if is_american:
                    ex_mask = (payoff > 1e-8) & (np.abs(v - payoff) < 1e-5 * max(K, 1.0))
                    if np.any(ex_mask):
                        if option_type == "put":
                            ex_idx = int(np.where(ex_mask)[0][-1])
                        else:
                            ex_idx = int(np.where(ex_mask)[0][0])
                        exercise_boundary.append(float(S_grid[ex_idx]))
                    else:
                        exercise_boundary.append(float("nan"))

    else:
        # Crank-Nicolson (theta = 0.5)
        l_a = -0.5 * dt * alpha
        d_a = 1.0 - 0.5 * dt * beta
        u_a = -0.5 * dt * gamma

        l_b = 0.5 * dt * alpha
        d_b = 1.0 + 0.5 * dt * beta
        u_b = 0.5 * dt * gamma

        m_int = M_eff - 1
        inv_pivots, c_prime = thomas_factorize(m_int, l_a, d_a, u_a)
        payoff_int = payoff[1:-1]

        for n in range(1, N_eff + 1):
            tau = n * dt
            v_prev = v.copy()
            v_low, v_high = boundary_values(S_grid[0], S_grid[-1], K, tau, r, option_type, exercise_style)

            rhs = l_b * v[:-2] + d_b * v[1:-1] + u_b * v[2:]
            rhs[0] -= l_a * v_low
            rhs[-1] -= u_a * v_high

            v_new = np.empty_like(v)
            v_new[0] = v_low
            v_new[-1] = v_high

            if is_american:
                v_new[1:-1] = psor_solve_tridiagonal(
                    v[1:-1], rhs, payoff_int, l_a, d_a, u_a, omega=1.25, tol=1e-9, max_iter=300
                )
            else:
                v_new[1:-1] = thomas_solve_prefactored(rhs, l_a, inv_pivots, c_prime)

            v = v_new
            if store_surface and n in record_set:
                surface_taus.append(tau)
                surface_vals.append(v.copy())
                if is_american:
                    ex_mask = (payoff > 1e-8) & (np.abs(v - payoff) < 1e-5 * max(K, 1.0))
                    if np.any(ex_mask):
                        if option_type == "put":
                            ex_idx = int(np.where(ex_mask)[0][-1])
                        else:
                            ex_idx = int(np.where(ex_mask)[0][0])
                        exercise_boundary.append(float(S_grid[ex_idx]))
                    else:
                        exercise_boundary.append(float("nan"))

    x0 = math.log(S0 / K)
    if blew_up:
        price_at_s0 = float("nan")
        greeks = {"delta": float("nan"), "gamma": float("nan"), "theta": float("nan")}
    else:
        price_at_s0 = interp_cubic_uniform(x_grid, v, x0)
        greeks = extract_pde_greeks(x_grid, S_grid, v, v_prev, dt, S0, K)

    return {
        "scheme": scheme,
        "M": M_eff,
        "N": N_eff,
        "dx": dx,
        "dt": dt,
        "half_width": half_width,
        "x_grid": x_grid,
        "S_grid": S_grid,
        "payoff": payoff,
        "values": v,
        "price": price_at_s0,
        "greeks": greeks,
        "stability": stability,
        "blew_up": blew_up,
        "blowup_step": blowup_step,
        "surface_taus": np.array(surface_taus, dtype=np.float64) if store_surface else None,
        "surface_vals": np.array(surface_vals, dtype=np.float64) if store_surface else None,
        "exercise_boundary": np.array(exercise_boundary, dtype=np.float64) if (store_surface and is_american) else None,
    }


def min_stable_steps_for_explicit(S0, K, T, r, sigma, M, conservative=False):
    """Return the minimum time steps N needed for explicit stability at a given M."""
    _, _, dx, _ = build_log_spot_grid(S0, K, T, r, sigma, M)
    if conservative:
        dt_lim = (dx * dx) / (2.0 * sigma * sigma)
    else:
        dt_lim = 1.0 / ((sigma * sigma) / (dx * dx) + max(r, 0.0))
    return max(20, int(math.ceil(T / dt_lim)) + 2)


# =============================================================================
# 2. Bilingual Copy Dictionary (English & Simplified Chinese — Strictly Symmetric)
# =============================================================================

TEXT = {
    "en": {
        "page_title": "#10 · Finite Difference PDE",
        "title": "#10 · Finite Difference PDE",
        "subtitle": (
            "Price European and American options by solving the Black-Scholes PDE on a log-spot/time grid "
            "with Explicit and Crank-Nicolson schemes, inspect price surfaces and slices, explore explicit "
            "CFL stability limits, and audit live verification checks."
        ),
        "lang_label": "Language / 语言",
        "intro_expander": "Plain-Language Guide: How Finite-Difference PDE Pricing Works",
        "intro_body": (
            "The **Black-Scholes Partial Differential Equation (PDE)** describes how an option's value $V(S, t)$ "
            "evolves smoothly across stock price $S$ and time remaining $\\tau = T - t$. Switching to **log-spot coordinates** "
            "$x = \\ln(S/K)$ turns it into a constant-coefficient diffusion-convection equation:\n\n"
            "$$\\frac{\\partial V}{\\partial \\tau} = \\frac{1}{2}\\sigma^2 \\frac{\\partial^2 V}{\\partial x^2} "
            "+ \\left(r - \\frac{1}{2}\\sigma^2\\right)\\frac{\\partial V}{\\partial x} - r V$$\n\n"
            "To solve it numerically, we lay down a rectangular grid of $M$ space steps ($\\Delta x$) and $N$ time steps ($\\Delta t = T/N$), "
            "start at expiration ($\\tau = 0$) where the payoff is known, and march forward in $\\tau$ (backward in calendar time):\n"
            "- **Explicit Scheme**: Computes each new time slice directly from the previous slice. It is simple and fast per step, "
            "but **conditionally stable**: if $\\Delta t$ is too large relative to $\\Delta x^2 / \\sigma^2$, tiny rounding errors amplify exponentially and explode.\n"
            "- **Crank-Nicolson Scheme**: Averages the current and next time levels and solves a tridiagonal linear system at each step "
            "(Thomas algorithm for European; vectorized Red-Black PSOR for American early exercise). It is **unconditionally stable** "
            "and **second-order accurate** in both space and time ($O(\\Delta t^2 + \\Delta x^2)$)."
        ),
        "sidebar_header": "Option & PDE Grid Controls",
        "presets_label": "Quick Scenario Presets",
        "preset_default": "Default ATM Call (Stable)",
        "preset_am_put": "American Put (Early Exercise)",
        "preset_unstable": "Explicit Instability Demo (λ > 1)",
        "option_type": "Option Type",
        "call": "Call",
        "put": "Put",
        "exercise_style": "Exercise Style",
        "european": "European",
        "american": "American",
        "spot": "Spot Price (S₀)",
        "strike": "Strike Price (K)",
        "maturity": "Time to Maturity T (years)",
        "rate": "Risk-Free Rate r (%)",
        "vol": "Volatility σ (%)",
        "grid_header": "Finite-Difference Grid",
        "space_steps": "Log-Spot Grid Steps (M)",
        "time_steps": "Time Steps (N)",
        "btn_snap_stable": "Snap N to Safe Explicit Stability",
        "btn_snap_help": "Sets N so Δt <= Δx² / (2σ²), giving a 2x safety margin for the explicit scheme.",
        "err_positive_params": "Spot (S₀), strike (K), maturity (T), and volatility (σ) must all be strictly positive.",
        "sec1_header": "1. PDE Pricing Snapshot & Explicit Stability Diagnostics",
        "metric_cn": "Crank-Nicolson Price",
        "metric_exp": "Explicit Price",
        "metric_bs": "Black-Scholes (European)",
        "metric_eep": "Early-Exercise Premium",
        "metric_cfl": "Explicit Ratio σ²Δt/Δx²",
        "metric_stab": "Explicit Stability",
        "stab_conservative": "Safe (<= 0.5)",
        "stab_marginal": "Stable (<= 1.0)",
        "stab_unstable": "UNSTABLE (> 1.0)",
        "blew_up_val": "DIVERGED",
        "explicit_unstable_warn": (
            "Explicit scheme violated the CFL stability limit (σ²Δt/Δx² = {cfl:.3f} > 1.0; max von Neumann |G| = {amp:.3f}). "
            "{detail} Notice that Crank-Nicolson remains completely stable and accurate on the exact same grid! "
            "Use the sidebar button to snap N >= {min_n_cons} (conservative Δt <= Δx²/(2σ²)) or N >= {min_n_hard} (hard limit)."
        ),
        "blew_up_detail": "Overflow occurred at time step {step} / {total}.",
        "osc_detail": "High-frequency checkerboard oscillations are growing across time steps.",
        "grid_caption": (
            "Log-spot domain x = ln(S/K) ∈ [-{hw:.2f}, +{hw:.2f}] (S ∈ [{smin:.2f}, {smax:.2f}]) | "
            "Δx = {dx:.5f}, Δt = {dt:.5f} yr | Hard limit Δt <= {dt_hard:.5f} | Conservative Δt <= {dt_cons:.5f} | "
            "Spatial Peclet |ν|Δx/σ² = {pec:.4f}"
        ),
        "greeks_expander": "Compare PDE-Extracted Greeks vs. Analytical Black-Scholes Greeks",
        "greeks_note": (
            "PDE Greeks are differentiated directly on the log-spot/time grid around S₀. "
            "For American options, PDE Greeks include early-exercise curvature while Black-Scholes Greeks are European."
        ),
        "sec2_header": "2. Option Price Slices & Full (τ, S) Price Surface",
        "sec2_desc": (
            "Left: Cross-sectional price slices V(S, τ) at four times to maturity (including intrinsic payoff at τ = 0 "
            "and exact European Black-Scholes at τ = T). Right: Filled-contour price surface over time-to-maturity τ and spot S."
        ),
        "am_boundary_note": (
            "For American options, the dashed crimson curve on the right surface marks the PDE-detected optimal "
            "early-exercise boundary S*(τ), where immediate exercise matches continuation value."
        ),
        "sec3_header": "3. Explicit Scheme Stability Analysis (Log-Spot CFL Condition)",
        "sec3_body": (
            "In log-spot coordinates $x = \\ln(S/K)$, the Black-Scholes PDE has diffusion coefficient $D = \\frac{1}{2}\\sigma^2$. "
            "Von Neumann Fourier analysis yields two key stability rules for the explicit scheme:\n"
            "1. **Diffusion CFL Limit**: $D\\frac{\\Delta t}{\\Delta x^2} \\le \\frac{1}{2} \\iff \\Delta t \\le \\frac{\\Delta x^2}{\\sigma^2}$ "
            "(strictly $\\Delta t \\le \\frac{1}{\\sigma^2/\\Delta x^2 + r}$). Beyond this boundary, the highest-frequency mode $\\theta = \\pi$ "
            "has amplification factor $|G(\\pi)| > 1$ and blows up exponentially.\n"
            "2. **Conservative Safe Rule**: Choosing $\\Delta t \\le \\frac{\\Delta x^2}{2\\sigma^2}$ (i.e. $\\frac{\\sigma^2\\Delta t}{\\Delta x^2} \\le 0.5$) "
            "keeps the center stencil weight $b_e \\ge 0.5$ and provides a 2× stability cushion.\n"
            "3. **Spatial Peclet Condition**: Ensuring non-negative off-diagonal weights requires $|r - \\frac{1}{2}\\sigma^2|\\Delta x \\le \\sigma^2$.\n\n"
            "Because halving $\\Delta x$ forces explicit $\\Delta t$ to shrink by **4×** ($N \\propto M^2$), fine grids become expensive for the explicit scheme—whereas "
            "**Crank-Nicolson** satisfies $|G(\\theta)| \\le 1$ for *all* $\\Delta t > 0$ and achieves $O(\\Delta t^2 + \\Delta x^2)$ accuracy with $N \\propto M$."
        ),
        "sec4_header": "4. Verification Panel — Reference Values & Error Checks",
        "verif_intro": (
            "This panel automatically audits three core PDE requirements: "
            "(1) Explicit and Crank-Nicolson PDE prices vs. Black-Scholes closed form at default parameters, "
            "(2) grid-refinement convergence verifying that error shrinks as the grid refines, and "
            "(3) American put >= European put everywhere."
        ),
        "badge_pass": "PASS",
        "badge_fail": "CHECK / FAIL",
        "verif_metric": "Verification Check",
        "verif_ref": "Reference / Target",
        "verif_computed": "Computed Value",
        "verif_error": "Absolute Error",
        "verif_status": "Status",
        "check1_title": "Check 1 — PDE Price vs. Black-Scholes Closed Form (Default Benchmark)",
        "check1_desc": (
            "Evaluates both Crank-Nicolson and Explicit schemes at canonical default parameters "
            "(S = K = 100, T = 1.0, r = 5%, σ = 20%, M = 160, N = 260) against exact Black-Scholes prices, "
            "plus your current European parameter settings."
        ),
        "lbl_c1_cn_call": "Default Benchmark Call — Crank-Nicolson (M=320, N=260)",
        "lbl_c1_exp_call": "Default Benchmark Call — Explicit (M=160, N=260)",
        "lbl_c1_cn_put": "Default Benchmark Put — Crank-Nicolson (M=320, N=260)",
        "lbl_c1_exp_put": "Default Benchmark Put — Explicit (M=160, N=260)",
        "lbl_c1_curr_cn": "Current Params European {otype} — Crank-Nicolson (M={m}, N={n})",
        "check2_title": "Check 2 — Grid-Refinement Convergence (Error Shrinks as Grid Refines)",
        "check2_desc": (
            "Refines the log-spot grid across M ∈ {40, 80, 160, 320} at default benchmark Call parameters. "
            "Crank-Nicolson halves both Δx and Δt together (N = M); Explicit scales N ∝ M² to preserve stability."
        ),
        "c2_col_grid": "Grid Level (M, N)",
        "c2_col_dx": "Δx",
        "c2_col_cn_err": "CN |PDE - BS|",
        "c2_col_cn_ord": "CN Order p",
        "c2_col_exp_grid": "Explicit N (Stable)",
        "c2_col_exp_err": "Explicit |PDE - BS|",
        "c2_col_exp_ord": "Exp Order p",
        "c2_summary_mono_cn": "Crank-Nicolson Monotonic Error Reduction (M=40 → 320)",
        "c2_summary_mono_exp": "Explicit Monotonic Error Reduction (M=40 → 320)",
        "check3_title": "Check 3 — American Put >= European Put",
        "check3_desc": (
            "Verifies that the American put price equals or exceeds the European put price at spot S₀ "
            "and across every single spatial grid node (no negative early-exercise premium anywhere)."
        ),
        "lbl_c3_bench_cn": "Default Benchmark Put Premium — Crank-Nicolson (M=320, N=260)",
        "lbl_c3_bench_exp": "Default Benchmark Put Premium — Explicit (M=160, N=260)",
        "lbl_c3_curr_cn": "Current Params Put Premium at S₀ — Crank-Nicolson (M={m}, N={n})",
        "lbl_c3_curr_grid": "Current Params Min Grid Gap min_i(V_Am - V_Eu) — CN",
        "lbl_c3_curr_exp": "Current Params Put Premium at S₀ — Explicit (M={m}, N={n})",
        "lbl_na": "N/A (Unstable)",
        "cjk_font_fallback_note": "Note: Plot axes use English/symbolic labels because no CJK font was detected on this system.",
    },
    "zh": {
        "page_title": "#10 · 有限差分 PDE 定价",
        "title": "#10 · 有限差分 PDE 定价",
        "subtitle": (
            "在对数股价-时间网格上利用显式差分与 Crank-Nicolson 格式数值求解 Black-Scholes 偏微分方程（支持欧式与美式期权），"
            "可视化价格曲面与时间切片，剖析显式格式的稳定性条件，并实时校验精度、网格收敛性与美式提前行权溢价。"
        ),
        "lang_label": "Language / 语言",
        "intro_expander": "通俗导读：有限差分 PDE 是如何给期权定价的？",
        "intro_body": (
            "**Black-Scholes 偏微分方程（PDE）**刻画了期权价值 $V(S, t)$ 随标的股价 $S$ 和剩余期限 $\\tau = T - t$ 的连续演化规律。"
            "引入**对数股价坐标** $x = \\ln(S/K)$ 后，原方程化为常系数的对流-扩散方程：\n\n"
            "$$\\frac{\\partial V}{\\partial \\tau} = \\frac{1}{2}\\sigma^2 \\frac{\\partial^2 V}{\\partial x^2} "
            "+ \\left(r - \\frac{1}{2}\\sigma^2\\right)\\frac{\\partial V}{\\partial x} - r V$$\n\n"
            "数值求解时，我们在 $(x, \\tau)$ 平面铺设 $M$ 个空间步（$\\Delta x$）与 $N$ 个时间步（$\\Delta t = T/N$）的矩形网格，"
            "从已知到期收益的 $\\tau = 0$ 出发，沿剩余期限逐步推进至 $\\tau = T$：\n"
            "- **显式格式（Explicit）**：直接由上一时间层的三个相邻节点显式算出下一层，单步计算极快，"
            "但属于**条件稳定**——当 $\\Delta t$ 相对 $\\Delta x^2 / \\sigma^2$ 过大时，微小舍入误差会被指数放大导致数值发散。\n"
            "- **Crank-Nicolson 格式**：对当前层与下一层取半隐式平均，每步求解一个三对角线性方程组"
            "（欧式采用 Thomas 追赶法，美式采用向量化红黑 PSOR 投影松弛法）。该格式**无条件稳定**，"
            "且在空间与时间上同时具备**二阶精度**（$O(\\Delta t^2 + \\Delta x^2)$）。"
        ),
        "sidebar_header": "期权参数与 PDE 网格设置",
        "presets_label": "一键载入典型情景",
        "preset_default": "标准平值看涨（稳定）",
        "preset_am_put": "美式看跌期权（含提前行权）",
        "preset_unstable": "显式格式失稳演示 (λ > 1)",
        "option_type": "期权类型",
        "call": "看涨期权 (Call)",
        "put": "看跌期权 (Put)",
        "exercise_style": "行权方式",
        "european": "欧式 (European)",
        "american": "美式 (American)",
        "spot": "标的现价 (S₀)",
        "strike": "行权价 (K)",
        "maturity": "到期时间 T（年）",
        "rate": "无风险利率 r (%)",
        "vol": "波动率 σ (%)",
        "grid_header": "有限差分网格参数",
        "space_steps": "对数股价空间步数 (M)",
        "time_steps": "时间步数 (N)",
        "btn_snap_stable": "一键将 N 调整至显式安全稳定步数",
        "btn_snap_help": "自动设置 N 满足 Δt <= Δx² / (2σ²)，为显式格式留出 2 倍安全余量。",
        "err_positive_params": "标的现价 (S₀)、行权价 (K)、到期时间 (T) 和波动率 (σ) 必须全部大于 0。",
        "sec1_header": "1. PDE 定价结果与显式稳定性诊断",
        "metric_cn": "Crank-Nicolson 价格",
        "metric_exp": "显式差分价格",
        "metric_bs": "Black-Scholes（欧式）",
        "metric_eep": "美式提前行权溢价",
        "metric_cfl": "显式稳定比 σ²Δt/Δx²",
        "metric_stab": "显式稳定性状态",
        "stab_conservative": "安全稳定 (<= 0.5)",
        "stab_marginal": "条件稳定 (<= 1.0)",
        "stab_unstable": "数值失稳 (> 1.0)",
        "blew_up_val": "已发散",
        "explicit_unstable_warn": (
            "显式格式超出 CFL 稳定性上限（σ²Δt/Δx² = {cfl:.3f} > 1.0；冯·诺依曼最大放大因子 |G| = {amp:.3f}）。"
            "{detail} 对比可见，Crank-Nicolson 格式在完全相同的网格上依然保持高精度与绝对稳定！"
            "可点击左侧栏按钮自动调整至 N >= {min_n_cons}（保守条件 Δt <= Δx²/(2σ²)）或 N >= {min_n_hard}（硬稳定下限）。"
        ),
        "blew_up_detail": "在第 {step} / {total} 个时间步发生数值溢出。",
        "osc_detail": "高频棋盘格振荡正在随时间步迅速放大。",
        "grid_caption": (
            "对数股价计算域 x = ln(S/K) ∈ [-{hw:.2f}, +{hw:.2f}]（对应 S ∈ [{smin:.2f}, {smax:.2f}]）| "
            "Δx = {dx:.5f}, Δt = {dt:.5f} 年 | 硬稳定上限 Δt <= {dt_hard:.5f} | 保守上限 Δt <= {dt_cons:.5f} | "
            "空间佩克莱数 |ν|Δx/σ² = {pec:.4f}"
        ),
        "greeks_expander": "对比 PDE 网格差分希腊字母 vs. Black-Scholes 解析希腊字母",
        "greeks_note": (
            "PDE 希腊字母由终层与相邻时间层网格直接做中心差分求得。"
            "美式期权的 PDE 希腊字母包含提前行权效应，而 Black-Scholes 希腊字母对应欧式期权。"
        ),
        "sec2_header": "2. 期权价格时间切片与完整 (τ, S) 价格曲面",
        "sec2_desc": (
            "左图：不同剩余期限 τ 下的价格切片 V(S, τ)（含到期收益 τ = 0 及 τ = T 的 Black-Scholes 精确欧式曲线）；"
            "右图：剩余期限 τ 与标的股价 S 平面上的期权价格等高线热力曲面。"
        ),
        "am_boundary_note": (
            "对于美式期权，右图中的红色虚线标出了 PDE 检测到的最优提前行权边界 S*(τ)——"
            "越过该边界时立即行权优于继续持有。"
        ),
        "sec3_header": "3. 显式格式稳定性剖析（对数坐标 CFL 条件）",
        "sec3_body": (
            "在对数股价坐标 $x = \\ln(S/K)$ 下，Black-Scholes PDE 的扩散系数为 $D = \\frac{1}{2}\\sigma^2$。"
            "冯·诺依曼傅里叶稳定性分析给出显式格式的三条核心判据：\n"
            "1. **扩散 CFL 硬稳定上限**：$D\\frac{\\Delta t}{\\Delta x^2} \\le \\frac{1}{2} \\iff \\Delta t \\le \\frac{\\Delta x^2}{\\sigma^2}$"
            "（精确含贴现项为 $\\Delta t \\le \\frac{1}{\\sigma^2/\\Delta x^2 + r}$）。一旦越界，最高频模态 $\\theta = \\pi$ 的放大因子 $|G(\\pi)| > 1$，误差将呈指数级爆炸。\n"
            "2. **保守安全判据**：采用 $\\Delta t \\le \\frac{\\Delta x^2}{2\\sigma^2}$（即 $\\frac{\\sigma^2\\Delta t}{\\Delta x^2} \\le 0.5$）可确保中心差分权重 $b_e \\ge 0.5$，提供 2 倍安全余量。\n"
            "3. **空间佩克莱条件（Peclet）**：保证左右权重非负需满足 $|r - \\frac{1}{2}\\sigma^2|\\Delta x \\le \\sigma^2$。\n\n"
            "由于空间步长 $\\Delta x$ 每减半，显式时间步长 $\\Delta t$ 必须缩小为原来的 **1/4**（$N \\propto M^2$），加密网格时计算量剧增；"
            "而 **Crank-Nicolson** 对任意 $\\Delta t > 0$ 恒有 $|G(\\theta)| \\le 1$，只需 $N \\propto M$ 即可稳定达到二阶精度 $O(\\Delta t^2 + \\Delta x^2)$。"
        ),
        "sec4_header": "4. 数值验证面板 — 参考值与误差校验",
        "verif_intro": (
            "本面板实时执行三项核心检验：(1) 标准参数下显式与 Crank-Nicolson PDE 价格 vs. Black-Scholes 解析解误差；"
            "(2) 网格加密收敛测试（验证误差随网格加密单调缩小）；(3) 美式看跌期权价格 >= 欧式看跌期权检验。"
        ),
        "badge_pass": "通过 PASS",
        "badge_fail": "异常 / 未通过",
        "verif_metric": "校验项 / 指标",
        "verif_ref": "参考值 / 理论目标",
        "verif_computed": "计算结果",
        "verif_error": "绝对误差",
        "verif_status": "状态",
        "check1_title": "校验 1 — 标准参数下 PDE 价格 vs. Black-Scholes 解析解",
        "check1_desc": (
            "在默认标准参数（S = K = 100, T = 1.0, r = 5%, σ = 20%, M = 160, N = 260）下对比 Crank-Nicolson 与显式差分价格与精确 Black-Scholes 解析价，"
            "并同步显示当前用户参数的欧式校验结果。"
        ),
        "lbl_c1_cn_call": "标准算例看涨 — Crank-Nicolson (M=320, N=260)",
        "lbl_c1_exp_call": "标准算例看涨 — 显式差分 (M=160, N=260)",
        "lbl_c1_cn_put": "标准算例看跌 — Crank-Nicolson (M=320, N=260)",
        "lbl_c1_exp_put": "标准算例看跌 — 显式差分 (M=160, N=260)",
        "lbl_c1_curr_cn": "当前参数欧式{otype} — Crank-Nicolson (M={m}, N={n})",
        "check2_title": "校验 2 — 网格加密收敛性检验（误差随网格加密单调递减）",
        "check2_desc": (
            "在标准看涨算例上依次将空间网格从 M = 40 加密至 80、160、320。"
            "Crank-Nicolson 同步加倍时间步（N = M），显式差分按 N ∝ M² 保持稳定，验证二阶收敛阶数 p ≈ 2。"
        ),
        "c2_col_grid": "网格级别 (M, N)",
        "c2_col_dx": "空间步 Δx",
        "c2_col_cn_err": "CN |PDE - BS|",
        "c2_col_cn_ord": "CN 收敛阶 p",
        "c2_col_exp_grid": "显式稳定 N",
        "c2_col_exp_err": "显式 |PDE - BS|",
        "c2_col_exp_ord": "显式收敛阶 p",
        "c2_summary_mono_cn": "Crank-Nicolson 误差单调递减检验 (M=40 → 320)",
        "c2_summary_mono_exp": "显式差分误差单调递减检验 (M=40 → 320)",
        "check3_title": "校验 3 — 美式看跌期权 >= 欧式看跌期权",
        "check3_desc": (
            "在现价 S₀ 以及全部空间网格节点上检验美式看跌期权价格不低于欧式看跌期权（无负提前行权溢价）。"
        ),
        "lbl_c3_bench_cn": "标准算例看跌提前行权溢价 — Crank-Nicolson (M=320, N=260)",
        "lbl_c3_bench_exp": "标准算例看跌提前行权溢价 — 显式差分 (M=160, N=260)",
        "lbl_c3_curr_cn": "当前参数 S₀ 处看跌溢价 — Crank-Nicolson (M={m}, N={n})",
        "lbl_c3_curr_grid": "当前参数全网格最小差值 min_i(V_Am - V_Eu) — CN",
        "lbl_c3_curr_exp": "当前参数 S₀ 处看跌溢价 — 显式差分 (M={m}, N={n})",
        "lbl_na": "不适用（显式失稳）",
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


def plot_slices_and_surface(cn_res, exp_res, S0, K, T, r, sigma, option_type, exercise_style, use_zh_labels):
    """Dual-panel chart: (Left) V(S, tau) time slices; (Right) filled-contour price surface."""
    S_grid = cn_res["S_grid"]
    taus = cn_res["surface_taus"]
    surf = cn_res["surface_vals"]

    # Focus display window around [0.45*min(S0,K), 1.65*max(S0,K)] for clean visual detail
    s_lo = max(float(S_grid[0]), 0.45 * min(S0, K))
    s_hi = min(float(S_grid[-1]), 1.65 * max(S0, K))
    mask = (S_grid >= s_lo) & (S_grid <= s_hi)
    s_vis = S_grid[mask]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.7), dpi=120)

    # --- Left Panel: Time Slices ---
    slice_fracs = [0.0, 0.25, 0.5, 1.0]
    slice_colors = ["#6B7280", "#0EA5E9", "#8B5CF6", "#2563EB"]
    slice_styles = [":", "-.", "--", "-"]

    for frac, col, ls in zip(slice_fracs, slice_colors, slice_styles, strict=True):
        t_idx = int(np.argmin(np.abs(taus - frac * T)))
        tau_val = float(taus[t_idx])
        if frac == 0.0:
            lbl = "到期收益 (τ=0)" if use_zh_labels else "Payoff (τ=0)"
        else:
            lbl = f"CN (τ={tau_val:.2f}y)"
        ax1.plot(
            s_vis,
            surf[t_idx, mask],
            color=col,
            linestyle=ls,
            linewidth=2.3 if frac == 1.0 else 1.6,
            label=lbl,
        )

    # Overlay Exact Black-Scholes European at tau = T
    bs_curve = bs_price_array(s_vis, K, T, r, sigma, option_type=option_type)
    ax1.plot(
        s_vis,
        bs_curve,
        color="#DC2626",
        linestyle="--",
        linewidth=1.5,
        alpha=0.85,
        label=("Black-Scholes 欧式解析解" if use_zh_labels else "Black-Scholes (European)"),
    )

    # Overlay Explicit curve at tau = T if it did not overflow completely
    if not exp_res["blew_up"]:
        exp_vis = exp_res["values"][mask]
        y_cap = max(float(np.max(surf[-1, mask])) * 2.5, 1.0)
        if float(np.max(np.abs(exp_vis))) <= y_cap:
            ax1.plot(
                s_vis,
                exp_vis,
                color="#059669",
                linestyle=":",
                linewidth=2.0,
                label=("显式差分 (τ=T)" if use_zh_labels else "Explicit PDE (τ=T)"),
            )

    ax1.axvline(S0, color="#374151", linestyle=":", linewidth=1.1)
    ax1.set_title(
        "不同剩余期限的期权价格切片 V(S, τ)"
        if use_zh_labels
        else "Option Price Slices Across Time-to-Maturity V(S, τ)",
        fontsize=11,
        fontweight="bold",
    )
    ax1.set_xlabel("标的股价 S" if use_zh_labels else "Spot Price (S)")
    ax1.set_ylabel("期权价格 V" if use_zh_labels else "Option Price (V)")
    ax1.grid(True, linestyle=":", alpha=0.55)
    ax1.legend(frameon=True, fontsize=8.0)

    # --- Right Panel: 2D Filled-Contour Surface over (tau, S) ---
    T_mesh, S_mesh = np.meshgrid(taus, s_vis, indexing="ij")
    Z_vis = surf[:, mask]

    cf = ax2.contourf(T_mesh, S_mesh, Z_vis, levels=22, cmap="viridis")
    ax2.contour(T_mesh, S_mesh, Z_vis, levels=10, colors="white", linewidths=0.5, alpha=0.45)
    cbar = fig.colorbar(cf, ax=ax2, pad=0.02)
    cbar.set_label("期权价格 V" if use_zh_labels else "Option Price V", fontsize=9)

    ax2.axhline(K, color="#F8FAFC", linestyle=":", linewidth=1.1, alpha=0.85)
    ax2.scatter([T], [S0], color="#FACC15", edgecolors="#111827", s=65, zorder=6)

    if exercise_style == "american" and cn_res["exercise_boundary"] is not None:
        eb = cn_res["exercise_boundary"]
        valid_eb = np.isfinite(eb) & (eb >= s_lo) & (eb <= s_hi)
        if np.any(valid_eb):
            ax2.plot(
                taus[valid_eb],
                eb[valid_eb],
                color="#F87171",
                linestyle="--",
                linewidth=2.2,
                label=("提前行权边界 S*(τ)" if use_zh_labels else "Early-Exercise Boundary S*(τ)"),
            )
            ax2.legend(loc="best", frameon=True, fontsize=8.2)

    ax2.set_title(
        "Crank-Nicolson 价格曲面 V(τ, S)"
        if use_zh_labels
        else "Crank-Nicolson Option Price Surface V(τ, S)",
        fontsize=11,
        fontweight="bold",
    )
    ax2.set_xlabel("剩余到期时间 τ（年）" if use_zh_labels else "Time to Maturity τ (Years)")
    ax2.set_ylabel("标的股价 S" if use_zh_labels else "Spot Price (S)")

    fig.tight_layout()
    return fig


def plot_stability_diagnostics(stab, r, sigma, use_zh_labels):
    """
    Dual-panel stability plot:
      Left:  Von Neumann amplification |G(theta)| for Explicit vs Crank-Nicolson.
      Right: (dx, dt) stability region with dt = dx^2/sigma^2 and dt = dx^2/(2*sigma^2).
    """
    dx = stab["dx"]
    dt = stab["dt"]
    nu = stab["nu"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.1), dpi=120)

    # Left: Von Neumann amplification factor |G(theta)| vs theta in [0, pi]
    theta = np.linspace(0.0, math.pi, 300)
    lam_diff = (sigma * sigma * dt) / (dx * dx)
    mu_adv = (nu * dt) / dx

    # Explicit G(theta)
    g_exp = (1.0 - r * dt - lam_diff * (1.0 - np.cos(theta))) + 1j * (mu_adv * np.sin(theta))
    mag_exp = np.abs(g_exp)

    # Crank-Nicolson G(theta) = (1 + 0.5*dt*z) / (1 - 0.5*dt*z)
    dt_z = (-r * dt - lam_diff * (1.0 - np.cos(theta))) + 1j * (mu_adv * np.sin(theta))
    g_cn = (1.0 + 0.5 * dt_z) / (1.0 - 0.5 * dt_z)
    mag_cn = np.abs(g_cn)

    ax1.plot(
        theta / math.pi,
        mag_exp,
        color="#DC2626" if not stab["is_vn_stable"] else "#059669",
        linewidth=2.2,
        label=("显式格式 |G(θ)|" if use_zh_labels else "Explicit |G(θ)|"),
    )
    ax1.plot(
        theta / math.pi,
        mag_cn,
        color="#2563EB",
        linewidth=2.2,
        linestyle="--",
        label=("Crank-Nicolson |G(θ)|" if use_zh_labels else "Crank-Nicolson |G(θ)|"),
    )
    ax1.axhline(1.0, color="#111827", linestyle=":", linewidth=1.4, label=("稳定界线 |G| = 1" if use_zh_labels else "Stability Limit |G| = 1"))
    ax1.set_title(
        "冯·诺依曼放大因子 |G(θ)| 对比" if use_zh_labels else "Von Neumann Amplification Factor |G(θ)|",
        fontsize=10.8,
        fontweight="bold",
    )
    ax1.set_xlabel("归一化空间频率 θ / π" if use_zh_labels else "Normalized Spatial Frequency (θ / π)")
    ax1.set_ylabel("|G(θ)|")
    ax1.set_ylim(0.0, min(max(1.25, float(np.max(mag_exp)) * 1.08), 5.0))
    ax1.grid(True, linestyle=":", alpha=0.55)
    ax1.legend(frameon=True, fontsize=8.5)

    # Right: Stability region in (dx, dt) plane
    dx_max_plot = max(dx * 2.2, 0.05)
    dx_line = np.linspace(dx * 0.25, dx_max_plot, 200)
    dt_hard_curve = (dx_line * dx_line) / (sigma * sigma)
    dt_cons_curve = (dx_line * dx_line) / (2.0 * sigma * sigma)

    y_top = max(dt * 1.4, float(np.max(dt_hard_curve)) * 0.6)
    ax2.fill_between(
        dx_line,
        0.0,
        np.minimum(dt_cons_curve, y_top),
        color="#10B981",
        alpha=0.18,
        label=("保守稳定区 Δt <= Δx²/(2σ²)" if use_zh_labels else "Safe Region: Δt <= Δx²/(2σ²)"),
    )
    ax2.fill_between(
        dx_line,
        np.minimum(dt_cons_curve, y_top),
        np.minimum(dt_hard_curve, y_top),
        color="#F59E0B",
        alpha=0.18,
        label=("条件稳定带 Δx²/(2σ²) < Δt <= Δx²/σ²" if use_zh_labels else "Marginal Band: <= Δx²/σ²"),
    )
    ax2.plot(dx_line, dt_hard_curve, color="#DC2626", linewidth=2.0, label="Δt = Δx² / σ²")
    ax2.plot(dx_line, dt_cons_curve, color="#059669", linewidth=1.8, linestyle="--", label="Δt = Δx² / (2σ²)")

    pt_color = "#DC2626" if not stab["is_vn_stable"] else ("#059669" if stab["is_conservative"] else "#D97706")
    ax2.scatter(
        [dx],
        [dt],
        color=pt_color,
        edgecolors="#111827",
        s=95,
        zorder=6,
        label=("当前网格 (Δx, Δt)" if use_zh_labels else "Current Grid (Δx, Δt)"),
    )
    ax2.set_ylim(0.0, y_top)
    ax2.set_xlim(0.0, dx_max_plot)
    ax2.set_title(
        "显式格式 (Δx, Δt) 稳定性区域图" if use_zh_labels else "Explicit Scheme Stability Map (Δx vs. Δt)",
        fontsize=10.8,
        fontweight="bold",
    )
    ax2.set_xlabel("对数空间步长 Δx" if use_zh_labels else "Log-Spot Step (Δx)")
    ax2.set_ylabel("时间步长 Δt（年）" if use_zh_labels else "Time Step Δt (Years)")
    ax2.grid(True, linestyle=":", alpha=0.55)
    ax2.legend(loc="upper left", frameon=True, fontsize=7.8)

    fig.tight_layout()
    return fig


def plot_grid_convergence(dxs, cn_errs, exp_errs, use_zh_labels):
    """Log-log convergence plot showing O(dx^2) error decay under grid refinement."""
    fig, ax = plt.subplots(figsize=(7.6, 3.8), dpi=120)

    dx_arr = np.asarray(dxs, dtype=np.float64)
    cn_arr = np.maximum(np.asarray(cn_errs, dtype=np.float64), 1e-14)
    exp_arr = np.maximum(np.asarray(exp_errs, dtype=np.float64), 1e-14)

    ax.loglog(
        dx_arr,
        cn_arr,
        "o-",
        color="#2563EB",
        linewidth=2.2,
        markersize=6,
        label=("Crank-Nicolson (N = M)" if use_zh_labels else "Crank-Nicolson (N = M)"),
    )
    ax.loglog(
        dx_arr,
        exp_arr,
        "s--",
        color="#059669",
        linewidth=2.0,
        markersize=6,
        label=("显式差分（稳定 N ∝ M²）" if use_zh_labels else "Explicit (Stable N ∝ M²)"),
    )

    # Reference O(dx^2) slope line anchored at first CN point
    ref_line = cn_arr[0] * (dx_arr / dx_arr[0]) ** 2
    ax.loglog(
        dx_arr,
        ref_line,
        ":",
        color="#6B7280",
        linewidth=1.6,
        label=("O(Δx²) 参考斜率" if use_zh_labels else "O(Δx²) Reference Slope"),
    )

    ax.invert_xaxis()
    ax.set_title(
        "网格加密误差收敛图（双对数坐标）" if use_zh_labels else "Grid-Refinement Error Convergence (Log-Log)",
        fontsize=11,
        fontweight="bold",
    )
    ax.set_xlabel("对数空间步长 Δx（向右更细）" if use_zh_labels else "Log-Spot Step Δx (Finer -> Right)")
    ax.set_ylabel("|PDE - Black-Scholes|")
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

def init_session_state():
    """Initialize widget defaults for a clean first-load experience."""
    defaults = {
        "lang": "en",
        "inp_option_type": "call",
        "inp_style": "european",
        "inp_S": 100.0,
        "inp_K": 100.0,
        "inp_T": 1.0,
        "inp_r_pct": 5.0,
        "inp_sigma_pct": 20.0,
        "inp_M": 120,
        "inp_N": 200,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def cb_preset_default():
    st.session_state["inp_option_type"] = "call"
    st.session_state["inp_style"] = "european"
    st.session_state["inp_S"] = 100.0
    st.session_state["inp_K"] = 100.0
    st.session_state["inp_T"] = 1.0
    st.session_state["inp_r_pct"] = 5.0
    st.session_state["inp_sigma_pct"] = 20.0
    st.session_state["inp_M"] = 120
    st.session_state["inp_N"] = 200


def cb_preset_am_put():
    st.session_state["inp_option_type"] = "put"
    st.session_state["inp_style"] = "american"
    st.session_state["inp_S"] = 100.0
    st.session_state["inp_K"] = 100.0
    st.session_state["inp_T"] = 1.0
    st.session_state["inp_r_pct"] = 5.0
    st.session_state["inp_sigma_pct"] = 20.0
    st.session_state["inp_M"] = 120
    st.session_state["inp_N"] = 200


def cb_preset_unstable():
    st.session_state["inp_option_type"] = "call"
    st.session_state["inp_style"] = "european"
    st.session_state["inp_S"] = 100.0
    st.session_state["inp_K"] = 100.0
    st.session_state["inp_T"] = 1.0
    st.session_state["inp_r_pct"] = 5.0
    st.session_state["inp_sigma_pct"] = 20.0
    st.session_state["inp_M"] = 120
    st.session_state["inp_N"] = 50


def cb_snap_stable_n():
    """Set N to satisfy the conservative explicit stability rule dt <= dx^2 / (2*sigma^2)."""
    S0 = float(st.session_state["inp_S"])
    K = float(st.session_state["inp_K"])
    T = float(st.session_state["inp_T"])
    r = float(st.session_state["inp_r_pct"]) / 100.0
    sigma = float(st.session_state["inp_sigma_pct"]) / 100.0
    M = int(st.session_state["inp_M"])
    if S0 > 0.0 and K > 0.0 and T > 0.0 and sigma > 0.0:
        n_safe = min_stable_steps_for_explicit(S0, K, T, r, sigma, M, conservative=True)
        st.session_state["inp_N"] = min(2000, max(20, int(n_safe)))


# =============================================================================
# 6. Main Streamlit Application
# =============================================================================

def main():
    st.set_page_config(
        page_title="#10 · Finite Difference PDE",
        page_icon="🧮",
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
        st.button(t["preset_default"], on_click=cb_preset_default)
        st.button(t["preset_am_put"], on_click=cb_preset_am_put)
        st.button(t["preset_unstable"], on_click=cb_preset_unstable)

        st.divider()

        st.selectbox(
            t["option_type"],
            options=["call", "put"],
            format_func=lambda x: t["call"] if x == "call" else t["put"],
            key="inp_option_type",
        )
        st.selectbox(
            t["exercise_style"],
            options=["european", "american"],
            format_func=lambda x: t["european"] if x == "european" else t["american"],
            key="inp_style",
        )
        st.number_input(
            t["spot"],
            min_value=0.01,
            max_value=100000.0,
            step=1.0,
            format="%.2f",
            key="inp_S",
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
            min_value=0.01,
            max_value=20.0,
            step=0.05,
            format="%.4f",
            key="inp_T",
        )
        st.number_input(
            t["rate"],
            min_value=-5.0,
            max_value=30.0,
            step=0.25,
            format="%.2f",
            key="inp_r_pct",
        )
        st.number_input(
            t["vol"],
            min_value=1.0,
            max_value=150.0,
            step=1.0,
            format="%.2f",
            key="inp_sigma_pct",
        )

        st.divider()
        st.subheader(t["grid_header"])
        st.slider(t["space_steps"], min_value=40, max_value=240, step=10, key="inp_M")
        st.slider(t["time_steps"], min_value=20, max_value=2000, step=10, key="inp_N")
        st.button(
            t["btn_snap_stable"],
            on_click=cb_snap_stable_n,
            help=t["btn_snap_help"],
        )

    option_type = st.session_state["inp_option_type"]
    exercise_style = st.session_state["inp_style"]
    S0 = float(st.session_state["inp_S"])
    K = float(st.session_state["inp_K"])
    T = float(st.session_state["inp_T"])
    r = float(st.session_state["inp_r_pct"]) / 100.0
    sigma = float(st.session_state["inp_sigma_pct"]) / 100.0
    M = int(st.session_state["inp_M"])
    N = int(st.session_state["inp_N"])

    if S0 <= 0.0 or K <= 0.0 or T <= 0.0 or sigma <= 0.0:
        st.error(t["err_positive_params"])
        return

    # -------------------------------------------------------------------------
    # Solve Current Parameters with Both Schemes
    # -------------------------------------------------------------------------
    cn_res = solve_bs_pde(
        S0,
        K,
        T,
        r,
        sigma,
        M,
        N,
        option_type=option_type,
        exercise_style=exercise_style,
        scheme="crank_nicolson",
        store_surface=True,
    )
    exp_res = solve_bs_pde(
        S0,
        K,
        T,
        r,
        sigma,
        M,
        N,
        option_type=option_type,
        exercise_style=exercise_style,
        scheme="explicit",
        store_surface=False,
    )

    if exercise_style == "american":
        cn_eu_for_eep = solve_bs_pde(
            S0,
            K,
            T,
            r,
            sigma,
            M,
            N,
            option_type=option_type,
            exercise_style="european",
            scheme="crank_nicolson",
            store_surface=False,
        )
        eep_val = cn_res["price"] - cn_eu_for_eep["price"]
    else:
        eep_val = 0.0

    bs_eu_val = bs_price_scalar(S0, K, T, r, sigma, option_type=option_type)
    stab = cn_res["stability"]

    # -------------------------------------------------------------------------
    # Section 1: Pricing Snapshot & Explicit Stability Diagnostics
    # -------------------------------------------------------------------------
    st.header(t["sec1_header"])

    if stab["is_conservative"] and stab["is_vn_stable"]:
        stab_label = t["stab_conservative"]
    elif stab["is_vn_stable"]:
        stab_label = t["stab_marginal"]
    else:
        stab_label = t["stab_unstable"]

    exp_price_str = (
        t["blew_up_val"]
        if (exp_res["blew_up"] or not math.isfinite(exp_res["price"]))
        else f"{exp_res['price']:.4f}"
    )

    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric(t["metric_cn"], f"{cn_res['price']:.4f}")
    c2.metric(t["metric_exp"], exp_price_str)
    c3.metric(t["metric_bs"], f"{bs_eu_val:.4f}")
    c4.metric(t["metric_eep"], f"{eep_val:+.4f}")
    c5.metric(t["metric_cfl"], f"{stab['cfl_ratio']:.3f}")
    c6.metric(t["metric_stab"], stab_label)

    if not stab["is_vn_stable"] or exp_res["blew_up"]:
        min_n_hard = min_stable_steps_for_explicit(S0, K, T, r, sigma, M, conservative=False)
        min_n_cons = min_stable_steps_for_explicit(S0, K, T, r, sigma, M, conservative=True)
        detail_msg = (
            t["blew_up_detail"].format(step=exp_res["blowup_step"], total=N)
            if exp_res["blew_up"]
            else t["osc_detail"]
        )
        st.warning(
            t["explicit_unstable_warn"].format(
                cfl=stab["cfl_ratio"],
                amp=stab["max_amp"],
                detail=detail_msg,
                min_n_cons=min_n_cons,
                min_n_hard=min_n_hard,
            )
        )

    st.caption(
        t["grid_caption"].format(
            hw=cn_res["half_width"],
            smin=float(cn_res["S_grid"][0]),
            smax=float(cn_res["S_grid"][-1]),
            dx=cn_res["dx"],
            dt=cn_res["dt"],
            dt_hard=stab["dt_hard_max"],
            dt_cons=stab["dt_conservative"],
            pec=stab["peclet"],
        )
    )

    with st.expander(t["greeks_expander"], expanded=False):
        bs_g = bs_greeks_scalar(S0, K, T, r, sigma, option_type=option_type)
        cn_g = cn_res["greeks"]
        exp_g = exp_res["greeks"]

        def fmt_g(val):
            return f"{val:+.6f}" if math.isfinite(val) else t["blew_up_val"]

        render_markdown_table(
            ["Greek", "Crank-Nicolson PDE", "Explicit PDE", "Black-Scholes (European)"],
            [
                ["Delta (Δ)", fmt_g(cn_g["delta"]), fmt_g(exp_g["delta"]), f"{bs_g['delta']:+.6f}"],
                ["Gamma (Γ)", fmt_g(cn_g["gamma"]), fmt_g(exp_g["gamma"]), f"{bs_g['gamma']:+.6f}"],
                ["Theta (Θ / yr)", fmt_g(cn_g["theta"]), fmt_g(exp_g["theta"]), f"{bs_g['theta']:+.6f}"],
            ],
            alignments=["left", "right", "right", "right"],
        )
        st.caption(t["greeks_note"])

    st.divider()

    # -------------------------------------------------------------------------
    # Section 2: Option Price Slices & Full Surface
    # -------------------------------------------------------------------------
    st.header(t["sec2_header"])
    st.markdown(t["sec2_desc"])

    fig_surf = plot_slices_and_surface(
        cn_res, exp_res, S0, K, T, r, sigma, option_type, exercise_style, use_zh_plot
    )
    st.pyplot(fig_surf)
    plt.close(fig_surf)

    if exercise_style == "american":
        st.caption(t["am_boundary_note"])

    st.divider()

    # -------------------------------------------------------------------------
    # Section 3: Explicit Scheme Stability Discussion & Diagnostic Plots
    # -------------------------------------------------------------------------
    st.header(t["sec3_header"])
    st.markdown(t["sec3_body"])

    fig_stab = plot_stability_diagnostics(stab, r, sigma, use_zh_plot)
    st.pyplot(fig_stab)
    plt.close(fig_stab)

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

    bS = DEFAULT_BENCH["S"]
    bK = DEFAULT_BENCH["K"]
    bT = DEFAULT_BENCH["T"]
    br = DEFAULT_BENCH["r"]
    bsig = DEFAULT_BENCH["sigma"]

    # --- Check 1: PDE Price vs. Black-Scholes Closed Form at Default Parameters ---
    st.subheader(t["check1_title"])
    st.caption(t["check1_desc"])

    bs_def_call = bs_price_scalar(bS, bK, bT, br, bsig, option_type="call")
    bs_def_put = bs_price_scalar(bS, bK, bT, br, bsig, option_type="put")

    cn_def_call = solve_bs_pde(bS, bK, bT, br, bsig, 320, 260, "call", "european", "crank_nicolson")
    exp_def_call = solve_bs_pde(bS, bK, bT, br, bsig, 160, 260, "call", "european", "explicit")
    cn_def_put = solve_bs_pde(bS, bK, bT, br, bsig, 320, 260, "put", "european", "crank_nicolson")
    exp_def_put = solve_bs_pde(bS, bK, bT, br, bsig, 160, 260, "put", "european", "explicit")

    cn_curr_eu = (
        cn_res
        if exercise_style == "european"
        else solve_bs_pde(S0, K, T, r, sigma, M, N, option_type, "european", "crank_nicolson")
    )

    err_cn_call = abs(cn_def_call["price"] - bs_def_call)
    err_exp_call = abs(exp_def_call["price"] - bs_def_call)
    err_cn_put = abs(cn_def_put["price"] - bs_def_put)
    err_exp_put = abs(exp_def_put["price"] - bs_def_put)
    err_curr_cn = abs(cn_curr_eu["price"] - bs_eu_val)

    otype_txt = ("看涨" if option_type == "call" else "看跌") if lang == "zh" else option_type.capitalize()
    curr_tol = max(0.02, 0.002 * max(S0, K))

    c1_rows = [
        [
            t["lbl_c1_cn_call"],
            f"{bs_def_call:.6f}",
            f"{cn_def_call['price']:.6f}",
            f"{err_cn_call:.6f}",
            t["badge_pass"] if err_cn_call < 0.005 else t["badge_fail"],
        ],
        [
            t["lbl_c1_exp_call"],
            f"{bs_def_call:.6f}",
            f"{exp_def_call['price']:.6f}",
            f"{err_exp_call:.6f}",
            t["badge_pass"] if err_exp_call < 0.01 else t["badge_fail"],
        ],
        [
            t["lbl_c1_cn_put"],
            f"{bs_def_put:.6f}",
            f"{cn_def_put['price']:.6f}",
            f"{err_cn_put:.6f}",
            t["badge_pass"] if err_cn_put < 0.005 else t["badge_fail"],
        ],
        [
            t["lbl_c1_exp_put"],
            f"{bs_def_put:.6f}",
            f"{exp_def_put['price']:.6f}",
            f"{err_exp_put:.6f}",
            t["badge_pass"] if err_exp_put < 0.01 else t["badge_fail"],
        ],
        [
            t["lbl_c1_curr_cn"].format(otype=otype_txt, m=M, n=N),
            f"{bs_eu_val:.6f}",
            f"{cn_curr_eu['price']:.6f}",
            f"{err_curr_cn:.6f}",
            t["badge_pass"] if err_curr_cn < curr_tol else t["badge_fail"],
        ],
    ]

    render_markdown_table(
        [t["verif_metric"], t["verif_ref"], t["verif_computed"], t["verif_error"], t["verif_status"]],
        c1_rows,
        alignments=["left", "right", "right", "right", "center"],
    )

    # --- Check 2: Grid-Refinement Convergence ---
    st.subheader(t["check2_title"])
    st.caption(t["check2_desc"])

    refine_ms = [40, 80, 160, 320]
    refine_dxs = []
    cn_errs = []
    exp_errs = []
    exp_ns = []

    for m_lvl in refine_ms:
        cn_r = solve_bs_pde(bS, bK, bT, br, bsig, m_lvl, m_lvl, "call", "european", "crank_nicolson")
        n_exp_lvl = min_stable_steps_for_explicit(bS, bK, bT, br, bsig, m_lvl, conservative=True)
        exp_r = solve_bs_pde(bS, bK, bT, br, bsig, m_lvl, n_exp_lvl, "call", "european", "explicit")
        refine_dxs.append(cn_r["dx"])
        cn_errs.append(abs(cn_r["price"] - bs_def_call))
        exp_errs.append(abs(exp_r["price"] - bs_def_call))
        exp_ns.append(n_exp_lvl)

    c2_rows = []
    for idx, m_lvl in enumerate(refine_ms):
        if idx == 0:
            cn_ord_str = "—"
            exp_ord_str = "—"
        else:
            cn_ord = math.log2(cn_errs[idx - 1] / max(cn_errs[idx], 1e-16))
            exp_ord = math.log2(exp_errs[idx - 1] / max(exp_errs[idx], 1e-16))
            cn_ord_str = f"{cn_ord:.2f}"
            exp_ord_str = f"{exp_ord:.2f}"

        c2_rows.append(
            [
                f"M={m_lvl}, N={m_lvl}",
                f"{refine_dxs[idx]:.5f}",
                f"{cn_errs[idx]:.6f}",
                cn_ord_str,
                f"N={exp_ns[idx]}",
                f"{exp_errs[idx]:.6f}",
                exp_ord_str,
            ]
        )

    render_markdown_table(
        [
            t["c2_col_grid"],
            t["c2_col_dx"],
            t["c2_col_cn_err"],
            t["c2_col_cn_ord"],
            t["c2_col_exp_grid"],
            t["c2_col_exp_err"],
            t["c2_col_exp_ord"],
        ],
        c2_rows,
        alignments=["left", "right", "right", "right", "right", "right", "right"],
    )

    cn_mono_ok = all(cn_errs[i + 1] < cn_errs[i] for i in range(len(cn_errs) - 1))
    exp_mono_ok = all(exp_errs[i + 1] < exp_errs[i] for i in range(len(exp_errs) - 1))

    render_markdown_table(
        [t["verif_metric"], t["verif_ref"], t["verif_computed"], t["verif_error"], t["verif_status"]],
        [
            [
                t["c2_summary_mono_cn"],
                "e(40) > e(80) > e(160) > e(320)",
                f"{cn_errs[0]:.5f} → {cn_errs[-1]:.6f}",
                f"ratio {cn_errs[0] / max(cn_errs[-1], 1e-16):.1f}x",
                t["badge_pass"] if cn_mono_ok else t["badge_fail"],
            ],
            [
                t["c2_summary_mono_exp"],
                "e(40) > e(80) > e(160) > e(320)",
                f"{exp_errs[0]:.5f} → {exp_errs[-1]:.6f}",
                f"ratio {exp_errs[0] / max(exp_errs[-1], 1e-16):.1f}x",
                t["badge_pass"] if exp_mono_ok else t["badge_fail"],
            ],
        ],
        alignments=["left", "right", "right", "right", "center"],
    )

    fig_conv = plot_grid_convergence(refine_dxs, cn_errs, exp_errs, use_zh_plot)
    st.pyplot(fig_conv)
    plt.close(fig_conv)

    # --- Check 3: American Put >= European Put ---
    st.subheader(t["check3_title"])
    st.caption(t["check3_desc"])

    cn_def_am_put = solve_bs_pde(bS, bK, bT, br, bsig, 320, 260, "put", "american", "crank_nicolson")
    exp_def_am_put = solve_bs_pde(bS, bK, bT, br, bsig, 160, 260, "put", "american", "explicit")

    prem_bench_cn = cn_def_am_put["price"] - cn_def_put["price"]
    prem_bench_exp = exp_def_am_put["price"] - exp_def_put["price"]

    cn_curr_eu_put = solve_bs_pde(S0, K, T, r, sigma, M, N, "put", "european", "crank_nicolson")
    cn_curr_am_put = solve_bs_pde(S0, K, T, r, sigma, M, N, "put", "american", "crank_nicolson")
    prem_curr_cn = cn_curr_am_put["price"] - cn_curr_eu_put["price"]
    min_grid_gap_cn = float(np.min(cn_curr_am_put["values"] - cn_curr_eu_put["values"]))

    exp_curr_eu_put = solve_bs_pde(S0, K, T, r, sigma, M, N, "put", "european", "explicit")
    exp_curr_am_put = solve_bs_pde(S0, K, T, r, sigma, M, N, "put", "american", "explicit")

    c3_rows = [
        [
            t["lbl_c3_bench_cn"],
            ">= 0.000000",
            f"Am {cn_def_am_put['price']:.5f} - Eu {cn_def_put['price']:.5f}",
            f"{prem_bench_cn:+.6f}",
            t["badge_pass"] if prem_bench_cn >= -1e-10 else t["badge_fail"],
        ],
        [
            t["lbl_c3_bench_exp"],
            ">= 0.000000",
            f"Am {exp_def_am_put['price']:.5f} - Eu {exp_def_put['price']:.5f}",
            f"{prem_bench_exp:+.6f}",
            t["badge_pass"] if prem_bench_exp >= -1e-10 else t["badge_fail"],
        ],
        [
            t["lbl_c3_curr_cn"].format(m=M, n=N),
            ">= 0.000000",
            f"Am {cn_curr_am_put['price']:.5f} - Eu {cn_curr_eu_put['price']:.5f}",
            f"{prem_curr_cn:+.6f}",
            t["badge_pass"] if prem_curr_cn >= -1e-10 else t["badge_fail"],
        ],
        [
            t["lbl_c3_curr_grid"],
            ">= 0.000000",
            f"{min_grid_gap_cn:+.2e}",
            f"{min_grid_gap_cn:+.2e}",
            t["badge_pass"] if min_grid_gap_cn >= -1e-8 else t["badge_fail"],
        ],
    ]

    if stab["is_vn_stable"] and (not exp_curr_eu_put["blew_up"]) and (not exp_curr_am_put["blew_up"]):
        prem_curr_exp = exp_curr_am_put["price"] - exp_curr_eu_put["price"]
        c3_rows.append(
            [
                t["lbl_c3_curr_exp"].format(m=M, n=N),
                ">= 0.000000",
                f"Am {exp_curr_am_put['price']:.5f} - Eu {exp_curr_eu_put['price']:.5f}",
                f"{prem_curr_exp:+.6f}",
                t["badge_pass"] if prem_curr_exp >= -1e-10 else t["badge_fail"],
            ]
        )
    else:
        c3_rows.append(
            [
                t["lbl_c3_curr_exp"].format(m=M, n=N),
                ">= 0.000000",
                t["lbl_na"],
                "—",
                t["badge_fail"],
            ]
        )

    render_markdown_table(
        [t["verif_metric"], t["verif_ref"], t["verif_computed"], t["verif_error"], t["verif_status"]],
        c3_rows,
        alignments=["left", "right", "right", "right", "center"],
    )


    # --- Round 4 uniform summary panel (rendered in the slot at the top) ---
    cn_observed_order = math.log2(cn_errs[0] / max(cn_errs[-1], 1e-16)) / (len(cn_errs) - 1)
    exp_observed_order = math.log2(exp_errs[0] / max(exp_errs[-1], 1e-16)) / (len(exp_errs) - 1)
    with verification_panel_slot.container():
        render_verification_panel(
            [
                VerificationCheck(
                    name_en="PDE vs Black–Scholes closed form",
                    name_zh="有限差分 PDE 与 Black–Scholes 闭式解对比",
                    passed=bool(
                        err_cn_call < 0.005
                        and err_exp_call < 0.01
                        and err_cn_put < 0.005
                        and err_exp_put < 0.01
                        and err_curr_cn < curr_tol
                    ),
                    detail_en="CN/explicit call and put at benchmark, plus current CN",
                    detail_zh="基准参数下 CN/显式格式看涨与看跌，及当前 CN",
                    expected=bs_def_call,
                    actual=float(cn_def_call["price"]),
                    tolerance=0.005,
                ),
                VerificationCheck(
                    name_en="Second-order grid convergence",
                    name_zh="二阶网格收敛性检验",
                    passed=bool(
                        cn_mono_ok
                        and exp_mono_ok
                        and abs(cn_observed_order - 2.0) <= 0.5
                    ),
                    detail_en=(
                        f"CN overall order M=40 to 320; explicit order "
                        f"{exp_observed_order:.2f}; errors decrease monotonically"
                    ),
                    detail_zh=(
                        f"CN 在 M=40 至 320 的整体收敛阶；显式格式 "
                        f"{exp_observed_order:.2f}；误差单调减小"
                    ),
                    expected="~2.0",
                    actual=float(cn_observed_order),
                    tolerance="+-0.5 plus monotone error decrease",
                ),
                VerificationCheck(
                    name_en="American put ≥ European put",
                    name_zh="美式看跌价格不低于欧式看跌",
                    passed=bool(
                        prem_bench_cn >= -1e-10
                        and prem_bench_exp >= -1e-10
                        and prem_curr_cn >= -1e-10
                        and min_grid_gap_cn >= -1e-8
                        and (
                            prem_curr_exp >= -1e-10
                            if (
                                stab["is_vn_stable"]
                                and not exp_curr_eu_put["blew_up"]
                                and not exp_curr_am_put["blew_up"]
                            )
                            else False
                        )
                    ),
                    detail_en="minimum premium/gap: benchmark, current and full grid",
                    detail_zh="基准、当前参数与完整网格的最小溢价/间隔",
                    expected=">= 0",
                    actual=float(
                        min(prem_bench_cn, prem_bench_exp, prem_curr_cn, min_grid_gap_cn)
                    ),
                    tolerance=1e-10,
                ),
            ],
            lang=lang,
            show_heading=False,
        )


if __name__ == "__main__":
    run_with_state_persistence(main, "lab10", PERSISTED_PARAMS)
