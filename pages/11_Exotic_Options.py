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
    'inp_S': NO_DEFAULT,
    'inp_K': NO_DEFAULT,
    'inp_T': NO_DEFAULT,
    'inp_r_pct': NO_DEFAULT,
    'inp_sigma_pct': NO_DEFAULT,
    'inp_asian_type': NO_DEFAULT,
    'inp_barrier_type': NO_DEFAULT,
    'inp_H': NO_DEFAULT,
    'inp_m': NO_DEFAULT,
    'inp_n_paths': NO_DEFAULT,
    'inp_seed': NO_DEFAULT,
}
from mc_lab.stats_helpers import norm_cdf  # noqa: E402

# =============================================================================
# 1. Mathematical Core: Black-Scholes, Kemna-Vorst Asian, Analytical Barrier
#    & Antithetic / Control-Variate / Brownian-Bridge Monte Carlo (Pure NumPy)
# =============================================================================

SQRT_2 = math.sqrt(2.0)
SQRT_2PI = math.sqrt(2.0 * math.pi)
DEFAULT_SEED = 42

BENCH_PARAMS = {
    "S": 100.0,
    "K": 100.0,
    "T": 1.0,
    "r": 0.05,
    "sigma": 0.20,
    "m": 50,
    "n_paths": 20000,
    "seed": DEFAULT_SEED,
}



def mills_ratio(a):
    """High-precision Mills' ratio Phi(-a) / phi(a) for a > 0 via Laplace continued fraction."""
    cf = 0.0
    for k in range(30, 0, -1):
        cf = float(k) / (a + cf)
    return 1.0 / (a + cf)


def scaled_norm_cdf(log_scale, z):
    """
    Safely compute exp(log_scale) * Phi(z) without overflow or inf * 0 = NaN
    even when the barrier ratio H / S is huge (e.g., H -> infinity).
    """
    z_f = float(z)
    if z_f < -4.0:
        a = -z_f
        mr = mills_ratio(a)
        log_val = float(log_scale) - 0.5 * z_f * z_f - math.log(SQRT_2PI) + math.log(mr)
        if log_val < -700.0:
            return 0.0
        if log_val > 700.0:
            return math.inf
        return math.exp(log_val)

    cdf_val = norm_cdf(z_f)
    if cdf_val <= 0.0:
        return 0.0
    log_val = float(log_scale) + math.log(cdf_val)
    if log_val < -700.0:
        return 0.0
    if log_val > 700.0:
        return math.inf
    return math.exp(log_val)


def bs_price(S, K, T, r, sigma, option_type="call"):
    """Exact Black-Scholes-Merton price for a non-dividend European option."""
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


def geometric_asian_closed_form(S, K, T, r, sigma, option_type="call", m=None):
    """
    Exact closed-form Kemna-Vorst price for a Geometric Average Asian option.
      - If m is None: continuous-monitoring Kemna-Vorst limit (m -> infinity).
      - If m is an integer >= 1: exact discrete-monitoring formula for equally
        spaced monitoring dates t_k = k * T / m (k = 1, ..., m), matching MC
        with zero time-discretization bias.
    """
    if T <= 0.0:
        return max(0.0, S - K) if option_type == "call" else max(0.0, K - S)

    if m is None:
        sigma_g = sigma / math.sqrt(3.0)
        b_g = 0.5 * (r - (sigma * sigma) / 6.0)
    else:
        mf = float(m)
        sigma_g = sigma * math.sqrt(((mf + 1.0) * (2.0 * mf + 1.0)) / (6.0 * mf * mf))
        b_g = (r - 0.5 * sigma * sigma) * ((mf + 1.0) / (2.0 * mf)) + 0.5 * sigma_g * sigma_g

    sqrt_t = math.sqrt(T)
    vol_sqrt_t = sigma_g * sqrt_t
    d1 = (math.log(S / K) + (b_g + 0.5 * sigma_g * sigma_g) * T) / vol_sqrt_t
    d2 = d1 - vol_sqrt_t

    disc = math.exp(-r * T)
    fwd_g = S * math.exp(b_g * T)
    if option_type == "call":
        return disc * (fwd_g * norm_cdf(d1) - K * norm_cdf(d2))
    return disc * (K * norm_cdf(-d2) - fwd_g * norm_cdf(-d1))


def barrier_call_closed_form(S, K, H, T, r, sigma, barrier_type="up_and_out"):
    """
    Exact continuous-monitoring analytical price (Reiner-Rubinstein / Hull) for
    non-dividend Up-and-Out and Down-and-Out European Call options.
    Uses overflow-safe scaled_norm_cdf so H -> infinity stays numerically exact.
    """
    if T <= 0.0:
        if barrier_type == "up_and_out":
            return 0.0 if S >= H else max(0.0, S - K)
        return 0.0 if S <= H else max(0.0, S - K)

    c_bs = bs_price(S, K, T, r, sigma, option_type="call")
    sqrt_t = math.sqrt(T)
    vol_sqrt_t = sigma * sqrt_t
    lam = (r + 0.5 * sigma * sigma) / (sigma * sigma)
    disc_k = K * math.exp(-r * T)

    log_h_over_s = math.log(H / S)
    log_scale_s = 2.0 * lam * log_h_over_s
    log_scale_k = (2.0 * lam - 2.0) * log_h_over_s

    x1 = math.log(S / H) / vol_sqrt_t + lam * vol_sqrt_t
    y1 = math.log(H / S) / vol_sqrt_t + lam * vol_sqrt_t
    y = math.log((H * H) / (S * K)) / vol_sqrt_t + lam * vol_sqrt_t

    if barrier_type == "up_and_out":
        if S >= H or H <= K:
            return 0.0
        term1 = S * norm_cdf(x1) - disc_k * norm_cdf(x1 - vol_sqrt_t)
        term2 = -S * (
            scaled_norm_cdf(log_scale_s, -y) - scaled_norm_cdf(log_scale_s, -y1)
        )
        term3 = disc_k * (
            scaled_norm_cdf(log_scale_k, -y + vol_sqrt_t)
            - scaled_norm_cdf(log_scale_k, -y1 + vol_sqrt_t)
        )
        c_ui = term1 + term2 + term3
        return max(0.0, c_bs - c_ui)

    # Down-and-Out Call
    if S <= H:
        return 0.0
    if H <= K:
        c_di = S * scaled_norm_cdf(log_scale_s, y) - disc_k * scaled_norm_cdf(
            log_scale_k, y - vol_sqrt_t
        )
        return max(0.0, c_bs - c_di)

    # H > K and S > H
    c_do = (
        S * norm_cdf(x1)
        - disc_k * norm_cdf(x1 - vol_sqrt_t)
        - S * scaled_norm_cdf(log_scale_s, y1)
        + disc_k * scaled_norm_cdf(log_scale_k, y1 - vol_sqrt_t)
    )
    return max(0.0, c_do)


def simulate_antithetic_gbm_paths(S0, T, r, sigma, m, n_paths, seed=DEFAULT_SEED):
    """
    Simulate n_paths (even) geometric Brownian motion paths using antithetic variates.
    Returns (S_pos, S_neg) each of shape (half, m + 1) including S_0 at column 0.
    """
    half = max(1, int(n_paths) // 2)
    m_eff = int(m)
    dt = T / float(m_eff)
    drift = (r - 0.5 * sigma * sigma) * dt
    vol_step = sigma * math.sqrt(dt)

    rng = np.random.default_rng(int(seed))
    z = rng.standard_normal((half, m_eff))

    inc_pos = drift + vol_step * z
    inc_neg = drift - vol_step * z

    log_s0 = math.log(S0)
    log_pos = np.empty((half, m_eff + 1), dtype=np.float64)
    log_neg = np.empty((half, m_eff + 1), dtype=np.float64)
    log_pos[:, 0] = log_s0
    log_neg[:, 0] = log_s0
    np.cumsum(inc_pos, axis=1, out=log_pos[:, 1:])
    log_pos[:, 1:] += log_s0
    np.cumsum(inc_neg, axis=1, out=log_neg[:, 1:])
    log_neg[:, 1:] += log_s0

    return np.exp(log_pos), np.exp(log_neg), log_pos, log_neg


def price_asian_mc(S0, K, T, r, sigma, m, n_paths, option_type="call", seed=DEFAULT_SEED):
    """
    Price Arithmetic and Geometric Asian options by Antithetic Monte Carlo,
    with exact discrete Kemna-Vorst Geometric Asian control variate.
    """
    S_pos, S_neg, log_pos, log_neg = simulate_antithetic_gbm_paths(
        S0, T, r, sigma, m, n_paths, seed=seed
    )
    half = S_pos.shape[0]
    disc = math.exp(-r * T)

    # Monitoring dates t_1, ..., t_m (columns 1..m)
    arith_pos = np.mean(S_pos[:, 1:], axis=1)
    arith_neg = np.mean(S_neg[:, 1:], axis=1)
    geom_pos = np.exp(np.mean(log_pos[:, 1:], axis=1))
    geom_neg = np.exp(np.mean(log_neg[:, 1:], axis=1))
    term_pos = S_pos[:, -1]
    term_neg = S_neg[:, -1]

    if option_type == "call":
        y_a_pos = disc * np.maximum(arith_pos - K, 0.0)
        y_a_neg = disc * np.maximum(arith_neg - K, 0.0)
        y_g_pos = disc * np.maximum(geom_pos - K, 0.0)
        y_g_neg = disc * np.maximum(geom_neg - K, 0.0)
        y_v_pos = disc * np.maximum(term_pos - K, 0.0)
        y_v_neg = disc * np.maximum(term_neg - K, 0.0)
    else:
        y_a_pos = disc * np.maximum(K - arith_pos, 0.0)
        y_a_neg = disc * np.maximum(K - arith_neg, 0.0)
        y_g_pos = disc * np.maximum(K - geom_pos, 0.0)
        y_g_neg = disc * np.maximum(K - geom_neg, 0.0)
        y_v_pos = disc * np.maximum(K - term_pos, 0.0)
        y_v_neg = disc * np.maximum(K - term_neg, 0.0)

    # Antithetic pair averages
    pair_a = 0.5 * (y_a_pos + y_a_neg)
    pair_g = 0.5 * (y_g_pos + y_g_neg)
    pair_v = 0.5 * (y_v_pos + y_v_neg)

    # Reference closed-form prices
    geom_exact_disc = geometric_asian_closed_form(S0, K, T, r, sigma, option_type=option_type, m=m)
    geom_exact_cont = geometric_asian_closed_form(S0, K, T, r, sigma, option_type=option_type, m=None)
    vanilla_exact = bs_price(S0, K, T, r, sigma, option_type=option_type)

    # Crude (non-antithetic equivalent at same total path budget 2*half) SE for comparison
    var_crude_single = float(np.var(y_a_pos, ddof=1))
    se_crude_equiv = math.sqrt(var_crude_single / float(2 * half))

    # Antithetic MC estimates
    arith_av_price = float(np.mean(pair_a))
    var_pair_a = float(np.var(pair_a, ddof=1))
    arith_av_se = math.sqrt(var_pair_a / float(half))

    geom_av_price = float(np.mean(pair_g))
    var_pair_g = float(np.var(pair_g, ddof=1))
    geom_av_se = math.sqrt(var_pair_g / float(half))

    vanilla_av_price = float(np.mean(pair_v))
    vanilla_av_se = math.sqrt(float(np.var(pair_v, ddof=1)) / float(half))

    # Control variate: Y_cv = Y_a - beta * (Y_g - E[Y_g])
    if var_pair_g > 1e-16:
        cov_ag = float(np.cov(pair_a, pair_g, ddof=1)[0, 1])
        beta_cv = cov_ag / var_pair_g
        corr_ag = cov_ag / math.sqrt(max(var_pair_a * var_pair_g, 1e-32))
    else:
        beta_cv = 0.0
        corr_ag = 0.0

    pair_cv = pair_a - beta_cv * (pair_g - geom_exact_disc)
    arith_cv_price = float(np.mean(pair_cv))
    var_pair_cv = float(np.var(pair_cv, ddof=1))
    arith_cv_se = math.sqrt(var_pair_cv / float(half))

    vrf_av = (se_crude_equiv ** 2) / max(arith_av_se ** 2, 1e-32)
    vrf_cv_vs_av = (arith_av_se ** 2) / max(arith_cv_se ** 2, 1e-32)
    vrf_cv_vs_crude = (se_crude_equiv ** 2) / max(arith_cv_se ** 2, 1e-32)

    # Keep small sample for distribution and path visualization
    n_vis_paths = min(25, half)
    n_vis_hist = min(4000, half)
    return {
        "n_paths": 2 * half,
        "m": int(m),
        "vanilla_exact": vanilla_exact,
        "vanilla_mc": vanilla_av_price,
        "vanilla_se": vanilla_av_se,
        "geom_exact_disc": geom_exact_disc,
        "geom_exact_cont": geom_exact_cont,
        "geom_mc": geom_av_price,
        "geom_se": geom_av_se,
        "arith_av_price": arith_av_price,
        "arith_av_se": arith_av_se,
        "arith_cv_price": arith_cv_price,
        "arith_cv_se": arith_cv_se,
        "se_crude_equiv": se_crude_equiv,
        "beta_cv": beta_cv,
        "corr_ag": corr_ag,
        "vrf_av": vrf_av,
        "vrf_cv_vs_av": vrf_cv_vs_av,
        "vrf_cv_vs_crude": vrf_cv_vs_crude,
        "sample_paths": S_pos[:n_vis_paths].copy(),
        "hist_term": term_pos[:n_vis_hist].copy(),
        "hist_arith": arith_pos[:n_vis_hist].copy(),
        "hist_geom": geom_pos[:n_vis_hist].copy(),
    }


def compute_barrier_survival_probs(log_paths, log_H, sigma, dt, barrier_type="up_and_out"):
    """
    Given log-spot paths of shape (k, m + 1), return:
      - discrete_alive: boolean array of shape (k,) for naive discrete monitoring
      - bb_survive_prob: float array in [0, 1] of shape (k,) with exact Brownian-bridge
        inter-step survival probability product.
    """
    if barrier_type == "up_and_out":
        discrete_alive = np.all(log_paths < log_H, axis=1)
    else:
        discrete_alive = np.all(log_paths > log_H, axis=1)

    bb_survive = np.zeros(log_paths.shape[0], dtype=np.float64)
    if not np.any(discrete_alive):
        return discrete_alive, bb_survive

    alive_logs = log_paths[discrete_alive]
    dist_left = log_H - alive_logs[:, :-1]
    dist_right = log_H - alive_logs[:, 1:]
    # Product is strictly positive on both up-and-out (both > 0) and down-and-out (both < 0)
    denom = sigma * sigma * dt
    exponent = -2.0 * (dist_left * dist_right) / denom
    p_hit = np.exp(np.clip(exponent, -700.0, 0.0))
    step_survive = np.clip(1.0 - p_hit, 0.0, 1.0)
    bb_survive[discrete_alive] = np.prod(step_survive, axis=1)
    return discrete_alive, bb_survive


def price_barrier_call_mc(
    S0,
    K,
    H,
    T,
    r,
    sigma,
    m,
    n_paths,
    barrier_type="up_and_out",
    seed=DEFAULT_SEED,
):
    """
    Price Up-and-Out or Down-and-Out European Call by Antithetic Monte Carlo,
    comparing Naive Discrete Monitoring vs. Brownian-Bridge Crossing Correction
    and the continuous-monitoring analytical benchmark.
    """
    S_pos, S_neg, log_pos, log_neg = simulate_antithetic_gbm_paths(
        S0, T, r, sigma, m, n_paths, seed=seed
    )
    half = S_pos.shape[0]
    dt = T / float(m)
    disc = math.exp(-r * T)
    log_H = math.log(H)

    vanilla_exact = bs_price(S0, K, T, r, sigma, option_type="call")
    cont_exact = barrier_call_closed_form(S0, K, H, T, r, sigma, barrier_type=barrier_type)

    already_knocked = (barrier_type == "up_and_out" and S0 >= H) or (
        barrier_type == "down_and_out" and S0 <= H
    )

    alive_pos, bb_pos = compute_barrier_survival_probs(log_pos, log_H, sigma, dt, barrier_type)
    alive_neg, bb_neg = compute_barrier_survival_probs(log_neg, log_H, sigma, dt, barrier_type)

    payoff_pos = disc * np.maximum(S_pos[:, -1] - K, 0.0)
    payoff_neg = disc * np.maximum(S_neg[:, -1] - K, 0.0)

    y_disc_pos = payoff_pos * alive_pos.astype(np.float64)
    y_disc_neg = payoff_neg * alive_neg.astype(np.float64)
    y_bb_pos = payoff_pos * bb_pos
    y_bb_neg = payoff_neg * bb_neg

    pair_disc = 0.5 * (y_disc_pos + y_disc_neg)
    pair_bb = 0.5 * (y_bb_pos + y_bb_neg)
    pair_van = 0.5 * (payoff_pos + payoff_neg)

    disc_price = float(np.mean(pair_disc))
    disc_se = math.sqrt(float(np.var(pair_disc, ddof=1)) / float(half))

    bb_price = float(np.mean(pair_bb))
    bb_se = math.sqrt(float(np.var(pair_bb, ddof=1)) / float(half))

    van_mc_price = float(np.mean(pair_van))
    van_mc_se = math.sqrt(float(np.var(pair_van, ddof=1)) / float(half))

    ko_rate_disc = 1.0 - 0.5 * (float(np.mean(alive_pos)) + float(np.mean(alive_neg)))
    ko_rate_bb = 1.0 - 0.5 * (float(np.mean(bb_pos)) + float(np.mean(bb_neg)))

    n_vis = min(30, half)
    return {
        "n_paths": 2 * half,
        "m": int(m),
        "already_knocked": already_knocked,
        "vanilla_exact": vanilla_exact,
        "vanilla_mc": van_mc_price,
        "vanilla_se": van_mc_se,
        "cont_exact": cont_exact,
        "disc_price": disc_price,
        "disc_se": disc_se,
        "bb_price": bb_price,
        "bb_se": bb_se,
        "ko_rate_disc": ko_rate_disc,
        "ko_rate_bb": ko_rate_bb,
        "sample_paths": S_pos[:n_vis].copy(),
        "sample_alive": alive_pos[:n_vis].copy(),
        "sample_bb_surv": bb_pos[:n_vis].copy(),
    }


# =============================================================================
# 2. Bilingual Copy Dictionary (English & Simplified Chinese — Strictly Symmetric)
# =============================================================================

TEXT = {
    "en": {
        "page_title": "#11 · Exotic Options",
        "title": "#11 · Exotic Options",
        "subtitle": (
            "Price path-dependent Asian and Barrier options using Antithetic Monte Carlo, "
            "apply Kemna-Vorst geometric control variates and Brownian-bridge barrier crossing "
            "corrections, and inspect live mathematical verification checks."
        ),
        "lang_label": "Language / 语言",
        "intro_expander": "Plain-Language Guide: Asian Options, Barrier Options & Variance Reduction",
        "intro_body": (
            "Unlike vanilla options whose payoff depends only on the final stock price $S_T$, **exotic path-dependent "
            "options** depend on the entire price path along the way:\n\n"
            "- **Asian Options**: Pay off on the **average** stock price over monitoring dates $t_1, \\dots, t_m$. "
            "Because averaging smooths out random swings, Asian options are cheaper and less sensitive to end-of-day price manipulation. "
            "Arithmetic averages have no simple closed form, but **geometric averages** do (**Kemna-Vorst formula**). "
            "Because the arithmetic and geometric averages move almost in lockstep ($\\rho > 0.99$), using the geometric payoff as a "
            "**control variate** slashes Monte Carlo standard error dramatically.\n"
            "- **Knock-Out Barrier Calls (Up-and-Out / Down-and-Out)**: Act like a vanilla call unless the stock touches a barrier $H$, "
            "which cancels the option. **Naive discrete MC** only checks $H$ at grid dates $t_k$, missing crossings *between* dates and "
            "overpricing the option. The **Brownian-bridge correction** computes the exact probability of hitting $H$ inside every step "
            "$[t_k, t_{k+1}]$, eliminating discretization bias.\n"
            "- **Antithetic Variates**: Pairs every random draw $+Z$ with its mirror image $-Z$, canceling odd-order sampling noise."
        ),
        "sidebar_header": "Exotic Option & MC Controls",
        "presets_label": "Quick Scenario Presets",
        "preset_default": "Default ATM (Up-and-Out H=130)",
        "preset_down_out": "Down-and-Out Call (H=85)",
        "preset_tight_bar": "Tight Barrier Stress (H=112)",
        "market_header": "Market & Contract Parameters",
        "spot": "Spot Price (S₀)",
        "strike": "Strike Price (K)",
        "maturity": "Time to Maturity T (years)",
        "rate": "Risk-Free Rate r (%)",
        "vol": "Volatility σ (%)",
        "asian_type_label": "Asian Option Type",
        "call": "Call",
        "put": "Put",
        "barrier_type_label": "Barrier Call Type",
        "up_and_out": "Up-and-Out Call",
        "down_and_out": "Down-and-Out Call",
        "barrier_level": "Barrier Level (H)",
        "mc_header": "Monte Carlo Settings",
        "mon_steps": "Monitoring Dates (m)",
        "n_paths": "Total Antithetic Paths (N)",
        "rng_seed": "Random Seed (Fixed)",
        "err_positive_params": "Spot (S₀), strike (K), barrier (H), maturity (T), and volatility (σ) must all be strictly positive.",
        "sec1_header": "1. Asian Options — Antithetic MC vs. Kemna-Vorst Control Variate",
        "sec1_desc": (
            "Compares Arithmetic Asian Antithetic MC against the exact discrete-monitoring **Kemna-Vorst** Geometric Asian "
            "closed form used as a control variate (plus the continuous $m \\to \\infty$ Kemna-Vorst limit)."
        ),
        "metric_van_bs": "Vanilla BS Price",
        "metric_arith_cv": "Arithmetic Asian (CV MC)",
        "metric_arith_av": "Arithmetic Asian (Antithetic)",
        "metric_geom_exact": "Geometric Asian (Exact m-step)",
        "metric_geom_cont": "Geometric Asian (Cont. KV)",
        "metric_vrf_cv": "CV Variance Reduction",
        "asian_cv_caption": (
            "Control-Variate Diagnostics (seed={seed}, N={n:,}, m={m}): "
            "Corr(Arith, Geom) = {corr:.5f} | Optimal β = {beta:.4f} | "
            "Antithetic VRF vs Crude = {vrf_av:.1f}x | Total CV VRF vs Crude = {vrf_tot:.0f}x"
        ),
        "asian_tbl_est": "Estimator / Reference",
        "asian_tbl_price": "Price",
        "asian_tbl_se": "Std Error (1 SE)",
        "asian_tbl_ci": "95% Confidence Interval",
        "asian_tbl_vrf": "Var Reduction vs Crude",
        "lbl_van_bs_row": "Vanilla European Black-Scholes (Exact)",
        "lbl_arith_cv_row": "Arithmetic Asian — Antithetic + Kemna-Vorst CV",
        "lbl_arith_av_row": "Arithmetic Asian — Antithetic MC Only",
        "lbl_geom_exact_row": "Geometric Asian — Exact Discrete Kemna-Vorst (m={m})",
        "lbl_geom_mc_row": "Geometric Asian — Antithetic MC",
        "lbl_geom_cont_row": "Geometric Asian — Continuous Kemna-Vorst (m -> ∞)",
        "sec2_header": "2. Barrier Call Options — Brownian-Bridge Correction vs. Naive Discrete MC",
        "sec2_desc": (
            "Evaluates {btype} at barrier H = {h:.2f} with {m} monitoring steps. "
            "Naive discrete MC only checks H at monitoring dates (overpricing knock-outs), whereas the Brownian-bridge "
            "estimator accounts for intra-step crossings to match continuous-monitoring theory."
        ),
        "warn_already_ko": (
            "Spot S₀ = {s:.2f} already breaches the {btype} barrier H = {h:.2f}. "
            "The option is knocked out immediately at t = 0 (price = 0.0000). Adjust H to explore active barrier behavior."
        ),
        "warn_uo_below_k": (
            "For an Up-and-Out Call with H ({h:.2f}) <= K ({k:.2f}), the spot cannot finish in the money without "
            "first breaching the barrier, so the option value is identically 0."
        ),
        "metric_bar_cont": "Continuous Analytical",
        "metric_bar_bb": "Brownian-Bridge MC",
        "metric_bar_disc": "Naive Discrete MC",
        "metric_bar_bias": "Discrete Monitoring Bias",
        "metric_ko_bb": "Knock-Out Prob (Cont. BB)",
        "metric_ko_disc": "Knock-Out Prob (Discrete)",
        "bar_caption": (
            "Notice how Naive Discrete MC overprices the knock-out call by {bias:+.4f} at m = {m} steps "
            "because it misses inter-step barrier touches ({ko_bb:.1f}% continuous vs {ko_disc:.1f}% discrete KO rate). "
            "Brownian-Bridge MC error vs Continuous Analytical: {bb_err:+.4f} (1 SE = {bb_se:.4f})."
        ),
        "sec3_header": "3. Verification Panel — Reference Values & Error Checks",
        "verif_intro": (
            "This panel automatically audits three mathematical requirements: "
            "(1) Geometric Asian closed form vs. its own Monte Carlo within standard error, "
            "(2) Barrier Call price converging to Vanilla Black-Scholes as barrier H -> ∞, and "
            "(3) Asian option price <= Vanilla option price for the same strike."
        ),
        "badge_pass": "PASS",
        "badge_fail": "CHECK / FAIL",
        "badge_info": "INFO",
        "verif_metric": "Verification Check",
        "verif_ref": "Reference / Target",
        "verif_computed": "Computed Value",
        "verif_error": "Error / Margin",
        "verif_status": "Status",
        "check1_title": "Check 1 — Geometric Asian Closed Form (Kemna-Vorst) vs. Its Own MC",
        "check1_desc": (
            "Verifies that the Antithetic MC Geometric Asian estimator agrees with the exact discrete-monitoring "
            "Kemna-Vorst closed-form formula within 3 standard errors (|MC - Exact| <= 3 SE)."
        ),
        "lbl_c1_curr": "Current Params Geometric Asian {otype} (m={m}, N={n:,})",
        "lbl_c1_bench": "Default Benchmark Geometric Asian Call (S=K=100, T=1, r=5%, σ=20%, m=50)",
        "lbl_c1_cont_gap": "Discrete (m={m}) vs. Continuous Kemna-Vorst Gap (Expected O(1/m))",
        "check2_title": "Check 2 — Barrier Option Price -> Vanilla Black-Scholes as Barrier H -> ∞",
        "check2_desc": (
            "Evaluates an Up-and-Out Call (current S₀, K, T, r, σ) across increasing barriers H up to 100×max(S₀, K). "
            "As H -> ∞, knock-out probability vanishes and both analytical and Brownian-bridge MC prices converge to Vanilla BS."
        ),
        "c2_col_h": "Barrier H",
        "c2_col_ratio": "H / max(S₀, K)",
        "c2_col_cont": "Analytical UO Call",
        "c2_col_bb": "Brownian-Bridge MC",
        "c2_col_disc": "Naive Discrete MC",
        "c2_col_gap_bs": "|Analytical - Vanilla BS|",
        "lbl_c2_lim_exact": "Analytical Up-and-Out at H = {h:,.0f} vs. Vanilla BS",
        "lbl_c2_lim_mc": "Brownian-Bridge MC at H = {h:,.0f} vs. Vanilla BS (3 SE tol)",
        "lbl_c2_lim_path": "Brownian-Bridge MC vs. Same-Path Vanilla MC at H = {h:,.0f}",
        "check3_title": "Check 3 — Asian Price <= Vanilla Price for Same Strike",
        "check3_desc": (
            "For any Call option with r >= 0, averaging lowers variance and forward mean, guaranteeing "
            "Geometric Asian <= Arithmetic Asian <= Vanilla Black-Scholes. Checks both the canonical Call benchmark and current parameters."
        ),
        "lbl_c3_bench_arith": "Default Benchmark Call: Arithmetic Asian (CV) <= Vanilla BS",
        "lbl_c3_bench_geom": "Default Benchmark Call: Geometric Asian <= Arithmetic Asian (CV)",
        "lbl_c3_curr_arith": "Current Params {otype}: Arithmetic Asian (CV) <= Vanilla BS",
        "lbl_c3_curr_geom": "Current Params {otype}: Geometric Asian <= Vanilla BS",
        "c3_put_note": (
            "Note on Asian Puts with positive interest rates (r > 0): because the average stock price has a lower "
            "expected value than the terminal stock price S_T, a deep in-the-money Asian Put can exceed a Vanilla Put, "
            "and by AM-GM (G <= A) a Geometric Put >= Arithmetic Put."
        ),
        "cjk_font_fallback_note": "Note: Plot axes use English/symbolic labels because no CJK font was detected on this system.",
    },
    "zh": {
        "page_title": "#11 · 奇异期权（亚式与障碍）",
        "title": "#11 · 奇异期权（亚式与障碍）",
        "subtitle": (
            "使用对偶变量蒙特卡洛方法为路径依赖的亚式期权与障碍期权定价，"
            "结合 Kemna-Vorst 几何亚式控制变量与布朗桥越界修正技术，并实时核验三大数值检验。"
        ),
        "lang_label": "Language / 语言",
        "intro_expander": "通俗导读：亚式期权、障碍期权与方差缩减技术",
        "intro_body": (
            "与仅依赖到期股价 $S_T$ 的香草欧式期权不同，**路径依赖奇异期权（Exotic Options）**的收益取决于标的资产在存续期内的完整价格轨迹：\n\n"
            "- **亚式期权（Asian Options）**：收益基于多个观测日 $t_1, \\dots, t_m$ 的**平均股价**。"
            "平均化效应平滑了价格波动，使亚式期权通常比香草期权更便宜，且能有效防范到期日操纵。"
            "算术平均亚式期权没有简单解析解，但**几何平均亚式期权**拥有精确闭式解（**Kemna-Vorst 公式**）。"
            "由于算术平均与几何平均高度相关（$\\rho > 0.99$），将几何亚式收益作为**控制变量（Control Variate）**可使蒙特卡洛误差大幅下降。\n"
            "- **敲出障碍看涨期权（Up-and-Out / Down-and-Out Call）**：若标的触及障碍水平 $H$ 则合约失效。"
            "**朴素离散监控 MC** 只在网格时间点检查 $H$，会遗漏相邻时间点之间的隐蔽越界，从而高估期权价格；"
            "**布朗桥修正（Brownian-Bridge Correction）**精确计算每个区间 $[t_k, t_{k+1}]$ 内的连续越界概率，彻底消除离散化偏差。\n"
            "- **对偶变量（Antithetic Variates）**：将每组随机正态抽样 $+Z$ 与镜像 $-Z$ 成对模拟，有效抵消对称抽样噪声。"
        ),
        "sidebar_header": "奇异期权与蒙特卡洛设置",
        "presets_label": "一键载入典型情景",
        "preset_default": "标准平值（向上敲出 H=130）",
        "preset_down_out": "向下敲出看涨（H=85）",
        "preset_tight_bar": "紧障碍压力测试（H=112）",
        "market_header": "市场与合约参数",
        "spot": "标的现价 (S₀)",
        "strike": "行权价 (K)",
        "maturity": "到期时间 T（年）",
        "rate": "无风险利率 r (%)",
        "vol": "波动率 σ (%)",
        "asian_type_label": "亚式期权类型",
        "call": "看涨期权 (Call)",
        "put": "看跌期权 (Put)",
        "barrier_type_label": "障碍看涨期权类型",
        "up_and_out": "向上敲出看涨 (Up-and-Out Call)",
        "down_and_out": "向下敲出看涨 (Down-and-Out Call)",
        "barrier_level": "障碍价格水平 (H)",
        "mc_header": "蒙特卡洛模拟设置",
        "mon_steps": "路径观测步数 (m)",
        "n_paths": "对偶模拟总路径数 (N)",
        "rng_seed": "固定随机种子 (Seed)",
        "err_positive_params": "标的现价 (S₀)、行权价 (K)、障碍价 (H)、到期时间 (T) 和波动率 (σ) 必须全部大于 0。",
        "sec1_header": "1. 亚式期权 — 对偶蒙特卡洛 vs. Kemna-Vorst 控制变量",
        "sec1_desc": (
            "对比算术平均亚式期权的对偶 MC 与以精确离散 **Kemna-Vorst** 几何亚式闭式解为控制变量的方差缩减估计"
            "（并列示连续观测极限 $m \\to \\infty$ 的 Kemna-Vorst 理论值）。"
        ),
        "metric_van_bs": "香草 BS 理论价",
        "metric_arith_cv": "算术亚式（控制变量 MC）",
        "metric_arith_av": "算术亚式（纯对偶 MC）",
        "metric_geom_exact": "几何亚式（精确离散 KV）",
        "metric_geom_cont": "几何亚式（连续 KV）",
        "metric_vrf_cv": "控制变量方差缩减倍数",
        "asian_cv_caption": (
            "控制变量诊断（seed={seed}, N={n:,}, m={m}）："
            "相关系数 Corr(算术, 几何) = {corr:.5f} | 最优 β = {beta:.4f} | "
            "对偶法相对普通 MC 缩减 = {vrf_av:.1f}x | 控制变量总缩减倍数 = {vrf_tot:.0f}x"
        ),
        "asian_tbl_est": "估计方法 / 参考基准",
        "asian_tbl_price": "期权价格",
        "asian_tbl_se": "标准误 (1 SE)",
        "asian_tbl_ci": "95% 置信区间",
        "asian_tbl_vrf": "相对普通 MC 方差缩减",
        "lbl_van_bs_row": "香草欧式 Black-Scholes（解析解）",
        "lbl_arith_cv_row": "算术亚式 — 对偶 + Kemna-Vorst 控制变量",
        "lbl_arith_av_row": "算术亚式 — 纯对偶蒙特卡洛",
        "lbl_geom_exact_row": "几何亚式 — 精确离散 Kemna-Vorst (m={m})",
        "lbl_geom_mc_row": "几何亚式 — 对偶蒙特卡洛",
        "lbl_geom_cont_row": "几何亚式 — 连续极限 Kemna-Vorst (m -> ∞)",
        "sec2_header": "2. 障碍看涨期权 — 布朗桥越界修正 vs. 朴素离散监控 MC",
        "sec2_desc": (
            "在障碍水平 H = {h:.2f}、观测步数 m = {m} 下评估{btype}。"
            "朴素离散监控仅在观测日检查 H（会系统性高估敲出期权价格），而布朗桥修正计入步间隐蔽触障概率，精准逼近连续监控理论价。"
        ),
        "warn_already_ko": (
            "当前标的现价 S₀ = {s:.2f} 已经触发{btype}的障碍水平 H = {h:.2f}，"
            "期权在 t = 0 立即敲出（价格 = 0.0000）。请调整 H 以观察活跃障碍期权行为。"
        ),
        "warn_uo_below_k": (
            "对于向上敲出看涨期权，当 H ({h:.2f}) <= K ({k:.2f}) 时，股价在进入实值之前必然先触及障碍敲出，因此理论价格恒为 0。"
        ),
        "metric_bar_cont": "连续监控解析解",
        "metric_bar_bb": "布朗桥修正 MC",
        "metric_bar_disc": "朴素离散监控 MC",
        "metric_bar_bias": "离散监控高估偏差",
        "metric_ko_bb": "敲出概率（布朗桥连续）",
        "metric_ko_disc": "敲出概率（离散网格）",
        "bar_caption": (
            "在 m = {m} 步下，朴素离散监控因漏检步间越界（连续敲出率 {ko_bb:.1f}% vs. 离散 {ko_disc:.1f}%）"
            "高估了 {bias:+.4f}；而布朗桥 MC 相对连续解析解的误差仅为 {bb_err:+.4f}（1 SE = {bb_se:.4f}）。"
        ),
        "sec3_header": "3. 数值验证面板 — 参考值与误差校验",
        "verif_intro": (
            "本面板实时执行三项核心检验：(1) 几何亚式闭式解与自身蒙特卡洛在标准误范围内一致；"
            "(2) 障碍期权价格随障碍 H -> ∞ 收敛至香草 Black-Scholes 价格；"
            "(3) 相同行权价下亚式期权价格 <= 香草期权价格。"
        ),
        "badge_pass": "通过 PASS",
        "badge_fail": "异常 / 未通过",
        "badge_info": "参考 INFO",
        "verif_metric": "校验项 / 指标",
        "verif_ref": "参考值 / 理论目标",
        "verif_computed": "计算结果",
        "verif_error": "误差 / 余量",
        "verif_status": "状态",
        "check1_title": "校验 1 — 几何亚式闭式解（Kemna-Vorst）vs. 自身蒙特卡洛",
        "check1_desc": "检验对偶蒙特卡洛几何亚式估计值与精确离散 Kemna-Vorst 闭式解是否在 3 倍标准误以内一致（|MC - 闭式| <= 3 SE）。",
        "lbl_c1_curr": "当前参数几何亚式{otype}（m={m}, N={n:,}）",
        "lbl_c1_bench": "标准算例几何亚式看涨（S=K=100, T=1, r=5%, σ=20%, m=50）",
        "lbl_c1_cont_gap": "离散（m={m}）与连续 Kemna-Vorst 理论差值（O(1/m)）",
        "check2_title": "校验 2 — 障碍期权价格随障碍 H -> ∞ 收敛至香草 Black-Scholes",
        "check2_desc": (
            "在当前 S₀, K, T, r, σ 下逐步抬高向上敲出看涨期权的障碍 H 直至 100×max(S₀, K)。"
            "随着 H -> ∞，敲出概率趋于零，解析解与布朗桥 MC 均收敛至香草 Black-Scholes 价格。"
        ),
        "c2_col_h": "障碍水平 H",
        "c2_col_ratio": "H / max(S₀, K)",
        "c2_col_cont": "连续解析向上敲出",
        "c2_col_bb": "布朗桥修正 MC",
        "c2_col_disc": "朴素离散 MC",
        "c2_col_gap_bs": "|解析障碍 - 香草 BS|",
        "lbl_c2_lim_exact": "H = {h:,.0f} 处解析向上敲出 vs. 香草 BS",
        "lbl_c2_lim_mc": "H = {h:,.0f} 处布朗桥 MC vs. 香草 BS（3 SE 容差）",
        "lbl_c2_lim_path": "H = {h:,.0f} 处布朗桥 MC vs. 同路径香草 MC",
        "check3_title": "校验 3 — 相同行权价下亚式期权价格 <= 香草期权价格",
        "check3_desc": (
            "对于任意非负利率（r >= 0）的看涨期权，平均化同时降低方差与远期均值，严格保证 "
            "几何亚式 <= 算术亚式 <= 香草 Black-Scholes。同时检验标准算例与当前参数。"
        ),
        "lbl_c3_bench_arith": "标准算例看涨：算术亚式（CV）<= 香草 BS",
        "lbl_c3_bench_geom": "标准算例看涨：几何亚式 <= 算术亚式（CV）",
        "lbl_c3_curr_arith": "当前参数{otype}：算术亚式（CV）<= 香草 BS",
        "lbl_c3_curr_geom": "当前参数{otype}：几何亚式 <= 香草 BS",
        "c3_put_note": (
            "关于正利率（r > 0）下亚式看跌期权的说明：由于平均股价的期望值低于到期股价 S_T，"
            "深度实值的亚式看跌期权价格在理论上可能略高于香草看跌期权；且由均值不等式 G <= A 可知几何看跌 >= 算术看跌。"
        ),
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


def plot_asian_diagnostics(asian_res, K, T, use_zh_labels):
    """
    Dual-panel Asian chart:
      Left:  Sample GBM paths with running arithmetic vs geometric average for Path 1.
      Right: Distribution of terminal S_T vs arithmetic average and geometric average.
    """
    paths = asian_res["sample_paths"]
    m = asian_res["m"]
    t_grid = np.linspace(0.0, T, m + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.4), dpi=120)

    # Left: Sample paths & running averages on path 0
    for idx in range(1, min(18, paths.shape[0])):
        ax1.plot(t_grid, paths[idx], color="#CBD5E1", linewidth=0.9, alpha=0.75)

    p0 = paths[0]
    run_arith = np.cumsum(p0[1:]) / np.arange(1, m + 1, dtype=np.float64)
    run_geom = np.exp(np.cumsum(np.log(p0[1:])) / np.arange(1, m + 1, dtype=np.float64))

    ax1.plot(
        t_grid,
        p0,
        color="#2563EB",
        linewidth=2.1,
        label=("示例标的股价路径 S(t)" if use_zh_labels else "Sample Path S(t)"),
    )
    ax1.plot(
        t_grid[1:],
        run_arith,
        color="#DC2626",
        linewidth=2.0,
        linestyle="--",
        label=("累计算术平均 A(t)" if use_zh_labels else "Running Arithmetic Avg A(t)"),
    )
    ax1.plot(
        t_grid[1:],
        run_geom,
        color="#059669",
        linewidth=1.8,
        linestyle="-.",
        label=("累计几何平均 G(t)" if use_zh_labels else "Running Geometric Avg G(t)"),
    )
    ax1.axhline(
        K,
        color="#111827",
        linestyle=":",
        linewidth=1.3,
        label=(f"行权价 K = {K:.2f}" if use_zh_labels else f"Strike K = {K:.2f}"),
    )
    ax1.set_title(
        "亚式期权模拟路径与累计均值对比" if use_zh_labels else "Sample Paths: Spot vs. Running Averages",
        fontsize=11,
        fontweight="bold",
    )
    ax1.set_xlabel("时间 t（年）" if use_zh_labels else "Time t (Years)")
    ax1.set_ylabel("价格" if use_zh_labels else "Price")
    ax1.grid(True, linestyle=":", alpha=0.55)
    ax1.legend(frameon=True, fontsize=8.0)

    # Right: Histogram comparing S_T vs Arithmetic Average vs Geometric Average
    h_term = asian_res["hist_term"]
    h_arith = asian_res["hist_arith"]
    h_geom = asian_res["hist_geom"]

    lo_q = float(np.percentile(h_term, 1.0))
    hi_q = float(np.percentile(h_term, 99.0))
    bins = np.linspace(lo_q, hi_q, 45)

    ax2.hist(
        h_term,
        bins=bins,
        density=True,
        alpha=0.35,
        color="#64748B",
        label=("到期股价 S_T（方差更大）" if use_zh_labels else "Terminal Spot S_T (Wider)"),
    )
    ax2.hist(
        h_arith,
        bins=bins,
        density=True,
        alpha=0.50,
        color="#2563EB",
        label=("算术平均股价 A" if use_zh_labels else "Arithmetic Average A"),
    )
    ax2.hist(
        h_geom,
        bins=bins,
        density=True,
        histtype="step",
        linewidth=1.9,
        color="#059669",
        label=("几何平均股价 G" if use_zh_labels else "Geometric Average G"),
    )
    ax2.axvline(K, color="#DC2626", linestyle="--", linewidth=1.4, label=f"K = {K:.2f}")
    ax2.set_title(
        "分布对比：平均化显著压缩尾部波动"
        if use_zh_labels
        else "Distribution Comparison: Averaging Shrinks Variance",
        fontsize=11,
        fontweight="bold",
    )
    ax2.set_xlabel("价格水平" if use_zh_labels else "Price Level")
    ax2.set_ylabel("概率密度" if use_zh_labels else "Density")
    ax2.grid(True, linestyle=":", alpha=0.55)
    ax2.legend(frameon=True, fontsize=8.0)

    fig.tight_layout()
    return fig


def plot_barrier_diagnostics(bar_res, S0, K, H, T, r, sigma, barrier_type, seed, use_zh_labels):
    """
    Dual-panel Barrier chart:
      Left:  Sample paths color-coded by discrete knockout, bridge risk, and survival.
      Right: Price vs monitoring frequency m comparing Naive Discrete MC vs Brownian-Bridge MC.
    """
    paths = bar_res["sample_paths"]
    alive = bar_res["sample_alive"]
    bb_surv = bar_res["sample_bb_surv"]
    m_curr = bar_res["m"]
    t_grid = np.linspace(0.0, T, m_curr + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.4), dpi=120)

    # Left: Sample paths with barrier
    lbl_ko_added = False
    lbl_risk_added = False
    lbl_safe_added = False

    for idx in range(paths.shape[0]):
        if not alive[idx]:
            lbl = ("离散已敲出路径" if use_zh_labels else "Discretely Knocked Out") if not lbl_ko_added else None
            lbl_ko_added = True
            ax1.plot(t_grid, paths[idx], color="#EF4444", linewidth=1.0, alpha=0.50, label=lbl)
        elif bb_surv[idx] < 0.85:
            lbl = (
                ("离散存活但步间高触障风险" if use_zh_labels else "Discrete Alive, High Bridge Hit Prob")
                if not lbl_risk_added
                else None
            )
            lbl_risk_added = True
            ax1.plot(t_grid, paths[idx], color="#D97706", linewidth=1.7, alpha=0.90, label=lbl)
        else:
            lbl = ("安全存活路径" if use_zh_labels else "Survived Path") if not lbl_safe_added else None
            lbl_safe_added = True
            ax1.plot(t_grid, paths[idx], color="#2563EB", linewidth=1.1, alpha=0.65, label=lbl)

    ax1.axhline(
        H,
        color="#B91C1C",
        linestyle="--",
        linewidth=2.1,
        label=(f"障碍水平 H = {H:.2f}" if use_zh_labels else f"Barrier H = {H:.2f}"),
    )
    ax1.axhline(
        K,
        color="#111827",
        linestyle=":",
        linewidth=1.3,
        label=(f"行权价 K = {K:.2f}" if use_zh_labels else f"Strike K = {K:.2f}"),
    )
    ax1.set_title(
        "障碍期权模拟路径与触障分类" if use_zh_labels else "Barrier Call Sample Paths & Crossing Risk",
        fontsize=11,
        fontweight="bold",
    )
    ax1.set_xlabel("时间 t（年）" if use_zh_labels else "Time t (Years)")
    ax1.set_ylabel("标的股价 S(t)" if use_zh_labels else "Spot Price S(t)")
    ax1.grid(True, linestyle=":", alpha=0.55)
    ax1.legend(frameon=True, fontsize=7.8)

    # Right: Price vs Monitoring Frequency m (fixed lightweight path count for snappy plotting)
    m_levels = [12, 25, 50, 100, 200]
    n_scan = min(10000, bar_res["n_paths"])
    disc_prices = []
    bb_prices = []
    bb_ses = []
    for m_lvl in m_levels:
        res_m = price_barrier_call_mc(
            S0, K, H, T, r, sigma, m_lvl, n_scan, barrier_type=barrier_type, seed=seed
        )
        disc_prices.append(res_m["disc_price"])
        bb_prices.append(res_m["bb_price"])
        bb_ses.append(res_m["bb_se"])

    ax2.plot(
        m_levels,
        disc_prices,
        "s--",
        color="#D97706",
        linewidth=2.0,
        markersize=6,
        label=("朴素离散监控 MC（向上偏误）" if use_zh_labels else "Naive Discrete MC (Upward Bias)"),
    )
    ax2.errorbar(
        m_levels,
        bb_prices,
        yerr=[1.96 * s for s in bb_ses],
        fmt="o-",
        color="#2563EB",
        linewidth=2.1,
        markersize=6,
        capsize=3,
        label=("布朗桥修正 MC (±1.96 SE)" if use_zh_labels else "Brownian-Bridge MC (±1.96 SE)"),
    )
    ax2.axhline(
        bar_res["cont_exact"],
        color="#059669",
        linestyle="-.",
        linewidth=1.9,
        label=(
            f"连续监控解析解 = {bar_res['cont_exact']:.4f}"
            if use_zh_labels
            else f"Continuous Analytical = {bar_res['cont_exact']:.4f}"
        ),
    )
    ax2.set_title(
        "监控频率 m 对障碍期权估值偏差的影响"
        if use_zh_labels
        else "Monitoring Frequency m: Discrete Bias vs. Brownian Bridge",
        fontsize=11,
        fontweight="bold",
    )
    ax2.set_xlabel("监控步数 m" if use_zh_labels else "Monitoring Steps (m)")
    ax2.set_ylabel("障碍看涨期权价格" if use_zh_labels else "Barrier Call Price")
    ax2.grid(True, linestyle=":", alpha=0.55)
    ax2.legend(frameon=True, fontsize=8.0)

    fig.tight_layout()
    return fig


def plot_barrier_to_vanilla(ratios, cont_vals, bb_vals, bs_val, use_zh_labels):
    """Plot Up-and-Out Call converging to Vanilla Black-Scholes as barrier H -> infinity."""
    fig, ax = plt.subplots(figsize=(7.6, 3.6), dpi=120)

    ax.semilogx(
        ratios,
        cont_vals,
        "o-",
        color="#059669",
        linewidth=2.2,
        markersize=6,
        label=("连续解析向上敲出看涨" if use_zh_labels else "Analytical Up-and-Out Call"),
    )
    ax.semilogx(
        ratios,
        bb_vals,
        "s--",
        color="#2563EB",
        linewidth=1.9,
        markersize=5.5,
        label=("布朗桥修正 MC" if use_zh_labels else "Brownian-Bridge MC"),
    )
    ax.axhline(
        bs_val,
        color="#DC2626",
        linestyle=":",
        linewidth=1.8,
        label=(f"香草 BS 看涨 = {bs_val:.4f}" if use_zh_labels else f"Vanilla BS Call = {bs_val:.4f}"),
    )
    ax.set_title(
        "向上敲出看涨期权随障碍 H → ∞ 收敛至香草期权"
        if use_zh_labels
        else "Up-and-Out Call Converging to Vanilla BS as H -> ∞",
        fontsize=10.8,
        fontweight="bold",
    )
    ax.set_xlabel("障碍倍数 H / max(S₀, K)（对数坐标）" if use_zh_labels else "Barrier Ratio H / max(S₀, K) (Log Scale)")
    ax.set_ylabel("期权价格" if use_zh_labels else "Option Price")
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
    """Initialize all persistent widget defaults cleanly."""
    defaults = {
        "lang": "en",
        "inp_S": 100.0,
        "inp_K": 100.0,
        "inp_T": 1.0,
        "inp_r_pct": 5.0,
        "inp_sigma_pct": 20.0,
        "inp_asian_type": "call",
        "inp_barrier_type": "up_and_out",
        "inp_H": 130.0,
        "inp_m": 50,
        "inp_n_paths": 20000,
        "inp_seed": DEFAULT_SEED,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def cb_preset_default():
    st.session_state["inp_S"] = 100.0
    st.session_state["inp_K"] = 100.0
    st.session_state["inp_T"] = 1.0
    st.session_state["inp_r_pct"] = 5.0
    st.session_state["inp_sigma_pct"] = 20.0
    st.session_state["inp_asian_type"] = "call"
    st.session_state["inp_barrier_type"] = "up_and_out"
    st.session_state["inp_H"] = 130.0
    st.session_state["inp_m"] = 50
    st.session_state["inp_n_paths"] = 20000
    st.session_state["inp_seed"] = DEFAULT_SEED


def cb_preset_down_out():
    st.session_state["inp_S"] = 100.0
    st.session_state["inp_K"] = 100.0
    st.session_state["inp_T"] = 1.0
    st.session_state["inp_r_pct"] = 5.0
    st.session_state["inp_sigma_pct"] = 25.0
    st.session_state["inp_asian_type"] = "call"
    st.session_state["inp_barrier_type"] = "down_and_out"
    st.session_state["inp_H"] = 85.0
    st.session_state["inp_m"] = 50
    st.session_state["inp_n_paths"] = 20000
    st.session_state["inp_seed"] = DEFAULT_SEED


def cb_preset_tight_bar():
    st.session_state["inp_S"] = 100.0
    st.session_state["inp_K"] = 95.0
    st.session_state["inp_T"] = 1.0
    st.session_state["inp_r_pct"] = 5.0
    st.session_state["inp_sigma_pct"] = 25.0
    st.session_state["inp_asian_type"] = "call"
    st.session_state["inp_barrier_type"] = "up_and_out"
    st.session_state["inp_H"] = 112.0
    st.session_state["inp_m"] = 24
    st.session_state["inp_n_paths"] = 20000
    st.session_state["inp_seed"] = DEFAULT_SEED


# =============================================================================
# 6. Main Streamlit Application
# =============================================================================

def main():
    st.set_page_config(
        page_title="#11 · Exotic Options",
        page_icon="🎲",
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
        st.button(t["preset_down_out"], on_click=cb_preset_down_out)
        st.button(t["preset_tight_bar"], on_click=cb_preset_tight_bar)

        st.divider()
        st.subheader(t["market_header"])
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
            max_value=15.0,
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
        st.selectbox(
            t["asian_type_label"],
            options=["call", "put"],
            format_func=lambda x: t["call"] if x == "call" else t["put"],
            key="inp_asian_type",
        )
        st.selectbox(
            t["barrier_type_label"],
            options=["up_and_out", "down_and_out"],
            format_func=lambda x: t["up_and_out"] if x == "up_and_out" else t["down_and_out"],
            key="inp_barrier_type",
        )
        st.number_input(
            t["barrier_level"],
            min_value=0.01,
            max_value=1000000.0,
            step=1.0,
            format="%.2f",
            key="inp_H",
        )

        st.divider()
        st.subheader(t["mc_header"])
        st.slider(t["mon_steps"], min_value=12, max_value=252, step=1, key="inp_m")
        st.slider(t["n_paths"], min_value=2000, max_value=40000, step=2000, key="inp_n_paths")
        st.number_input(t["rng_seed"], min_value=0, max_value=999999, step=1, key="inp_seed")

    S0 = float(st.session_state["inp_S"])
    K = float(st.session_state["inp_K"])
    T = float(st.session_state["inp_T"])
    r = float(st.session_state["inp_r_pct"]) / 100.0
    sigma = float(st.session_state["inp_sigma_pct"]) / 100.0
    asian_type = st.session_state["inp_asian_type"]
    barrier_type = st.session_state["inp_barrier_type"]
    H = float(st.session_state["inp_H"])
    m = int(st.session_state["inp_m"])
    n_paths = int(st.session_state["inp_n_paths"])
    seed = int(st.session_state["inp_seed"])

    if S0 <= 0.0 or K <= 0.0 or H <= 0.0 or T <= 0.0 or sigma <= 0.0:
        st.error(t["err_positive_params"])
        return

    # Run core simulations
    asian_res = price_asian_mc(
        S0, K, T, r, sigma, m, n_paths, option_type=asian_type, seed=seed
    )
    bar_res = price_barrier_call_mc(
        S0, K, H, T, r, sigma, m, n_paths, barrier_type=barrier_type, seed=seed
    )

    # -------------------------------------------------------------------------
    # Section 1: Asian Options Lab
    # -------------------------------------------------------------------------
    st.header(t["sec1_header"])
    st.markdown(t["sec1_desc"])

    a1, a2, a3, a4, a5, a6 = st.columns(6)
    a1.metric(t["metric_van_bs"], f"{asian_res['vanilla_exact']:.4f}")
    a2.metric(
        t["metric_arith_cv"],
        f"{asian_res['arith_cv_price']:.4f}",
        delta=f"±{asian_res['arith_cv_se']:.5f} SE",
        delta_color="off",
    )
    a3.metric(
        t["metric_arith_av"],
        f"{asian_res['arith_av_price']:.4f}",
        delta=f"±{asian_res['arith_av_se']:.5f} SE",
        delta_color="off",
    )
    a4.metric(t["metric_geom_exact"], f"{asian_res['geom_exact_disc']:.4f}")
    a5.metric(t["metric_geom_cont"], f"{asian_res['geom_exact_cont']:.4f}")
    a6.metric(t["metric_vrf_cv"], f"{asian_res['vrf_cv_vs_av']:.1f}x")

    st.caption(
        t["asian_cv_caption"].format(
            seed=seed,
            n=asian_res["n_paths"],
            m=m,
            corr=asian_res["corr_ag"],
            beta=asian_res["beta_cv"],
            vrf_av=asian_res["vrf_av"],
            vrf_tot=asian_res["vrf_cv_vs_crude"],
        )
    )

    def ci95(price, se):
        return f"[{price - 1.96 * se:.5f}, {price + 1.96 * se:.5f}]"

    asian_rows = [
        [t["lbl_van_bs_row"], f"{asian_res['vanilla_exact']:.6f}", "0 (Exact)", "—", "—"],
        [
            t["lbl_arith_cv_row"],
            f"{asian_res['arith_cv_price']:.6f}",
            f"{asian_res['arith_cv_se']:.6f}",
            ci95(asian_res["arith_cv_price"], asian_res["arith_cv_se"]),
            f"{asian_res['vrf_cv_vs_crude']:.1f}x",
        ],
        [
            t["lbl_arith_av_row"],
            f"{asian_res['arith_av_price']:.6f}",
            f"{asian_res['arith_av_se']:.6f}",
            ci95(asian_res["arith_av_price"], asian_res["arith_av_se"]),
            f"{asian_res['vrf_av']:.1f}x",
        ],
        [t["lbl_geom_exact_row"].format(m=m), f"{asian_res['geom_exact_disc']:.6f}", "0 (Exact)", "—", "—"],
        [
            t["lbl_geom_mc_row"],
            f"{asian_res['geom_mc']:.6f}",
            f"{asian_res['geom_se']:.6f}",
            ci95(asian_res["geom_mc"], asian_res["geom_se"]),
            "—",
        ],
        [t["lbl_geom_cont_row"], f"{asian_res['geom_exact_cont']:.6f}", "0 (Exact)", "—", "—"],
    ]
    render_markdown_table(
        [t["asian_tbl_est"], t["asian_tbl_price"], t["asian_tbl_se"], t["asian_tbl_ci"], t["asian_tbl_vrf"]],
        asian_rows,
        alignments=["left", "right", "right", "center", "right"],
    )

    fig_asian = plot_asian_diagnostics(asian_res, K, T, use_zh_plot)
    st.pyplot(fig_asian)
    plt.close(fig_asian)

    st.divider()

    # -------------------------------------------------------------------------
    # Section 2: Barrier Call Options Lab
    # -------------------------------------------------------------------------
    btype_label = t["up_and_out"] if barrier_type == "up_and_out" else t["down_and_out"]
    st.header(t["sec2_header"])
    st.markdown(t["sec2_desc"].format(btype=btype_label, h=H, m=m))

    if bar_res["already_knocked"]:
        st.warning(t["warn_already_ko"].format(s=S0, btype=btype_label, h=H))
    elif barrier_type == "up_and_out" and H <= K:
        st.warning(t["warn_uo_below_k"].format(h=H, k=K))

    disc_bias = bar_res["disc_price"] - bar_res["cont_exact"]
    bb_err = bar_res["bb_price"] - bar_res["cont_exact"]

    b1, b2, b3, b4, b5, b6 = st.columns(6)
    b1.metric(t["metric_bar_cont"], f"{bar_res['cont_exact']:.4f}")
    b2.metric(
        t["metric_bar_bb"],
        f"{bar_res['bb_price']:.4f}",
        delta=f"±{bar_res['bb_se']:.4f} SE",
        delta_color="off",
    )
    b3.metric(
        t["metric_bar_disc"],
        f"{bar_res['disc_price']:.4f}",
        delta=f"±{bar_res['disc_se']:.4f} SE",
        delta_color="off",
    )
    b4.metric(t["metric_bar_bias"], f"{disc_bias:+.4f}")
    b5.metric(t["metric_ko_bb"], f"{bar_res['ko_rate_bb'] * 100.0:.1f}%")
    b6.metric(t["metric_ko_disc"], f"{bar_res['ko_rate_disc'] * 100.0:.1f}%")

    st.caption(
        t["bar_caption"].format(
            m=m,
            bias=disc_bias,
            ko_bb=bar_res["ko_rate_bb"] * 100.0,
            ko_disc=bar_res["ko_rate_disc"] * 100.0,
            bb_err=bb_err,
            bb_se=bar_res["bb_se"],
        )
    )

    fig_bar = plot_barrier_diagnostics(
        bar_res, S0, K, H, T, r, sigma, barrier_type, seed, use_zh_plot
    )
    st.pyplot(fig_bar)
    plt.close(fig_bar)

    if lang == "zh" and not use_zh_plot:
        st.caption(t["cjk_font_fallback_note"])

    st.divider()

    # -------------------------------------------------------------------------
    # Section 3: Verification Panel (3 Required Checks)
    # -------------------------------------------------------------------------
    st.header(t["sec3_header"])
    st.markdown(t["verif_intro"])

    # Round 4 uniform summary panel: slot reserved at the top of this section,
    # filled at the end once every detailed check below has been computed.
    verification_panel_slot = st.empty()

    # --- Check 1: Geometric Asian Closed Form vs. Its Own MC ---
    st.subheader(t["check1_title"])
    st.caption(t["check1_desc"])

    bench_asian = price_asian_mc(
        BENCH_PARAMS["S"],
        BENCH_PARAMS["K"],
        BENCH_PARAMS["T"],
        BENCH_PARAMS["r"],
        BENCH_PARAMS["sigma"],
        BENCH_PARAMS["m"],
        BENCH_PARAMS["n_paths"],
        option_type="call",
        seed=BENCH_PARAMS["seed"],
    )

    err_g_curr = abs(asian_res["geom_mc"] - asian_res["geom_exact_disc"])
    z_curr = err_g_curr / max(asian_res["geom_se"], 1e-12)
    tol_g_curr = max(3.0 * asian_res["geom_se"], 1e-8)

    err_g_bench = abs(bench_asian["geom_mc"] - bench_asian["geom_exact_disc"])
    z_bench = err_g_bench / max(bench_asian["geom_se"], 1e-12)
    tol_g_bench = max(3.0 * bench_asian["geom_se"], 1e-8)

    disc_vs_cont_gap = abs(asian_res["geom_exact_disc"] - asian_res["geom_exact_cont"])
    otype_txt = t["call"] if asian_type == "call" else t["put"]

    c1_rows = [
        [
            t["lbl_c1_curr"].format(otype=otype_txt, m=m, n=asian_res["n_paths"]),
            f"{asian_res['geom_exact_disc']:.6f}",
            f"{asian_res['geom_mc']:.6f} (±{asian_res['geom_se']:.5f})",
            f"{err_g_curr:.6f} ({z_curr:.2f} SE)",
            t["badge_pass"] if err_g_curr <= tol_g_curr else t["badge_fail"],
        ],
        [
            t["lbl_c1_bench"],
            f"{bench_asian['geom_exact_disc']:.6f}",
            f"{bench_asian['geom_mc']:.6f} (±{bench_asian['geom_se']:.5f})",
            f"{err_g_bench:.6f} ({z_bench:.2f} SE)",
            t["badge_pass"] if err_g_bench <= tol_g_bench else t["badge_fail"],
        ],
        [
            t["lbl_c1_cont_gap"].format(m=m),
            f"{asian_res['geom_exact_cont']:.6f}",
            f"{asian_res['geom_exact_disc']:.6f}",
            f"{disc_vs_cont_gap:.6f}",
            t["badge_info"],
        ],
    ]
    render_markdown_table(
        [t["verif_metric"], t["verif_ref"], t["verif_computed"], t["verif_error"], t["verif_status"]],
        c1_rows,
        alignments=["left", "right", "right", "right", "center"],
    )

    # --- Check 2: Barrier Option Price -> Vanilla Black-Scholes as Barrier -> Infinity ---
    st.subheader(t["check2_title"])
    st.caption(t["check2_desc"])

    base_ref = max(S0, K)
    h_ratios = [1.2, 1.5, 2.0, 5.0, 100.0]
    h_values = [round(base_ref * mult, 2) for mult in h_ratios]
    van_call_bs = bs_price(S0, K, T, r, sigma, option_type="call")

    n_lim_paths = min(16000, n_paths)
    c2_scan_rows = []
    cont_vals = []
    bb_vals = []
    last_bar_res = None

    for mult, h_val in zip(h_ratios, h_values, strict=True):
        res_h = price_barrier_call_mc(
            S0, K, h_val, T, r, sigma, m, n_lim_paths, barrier_type="up_and_out", seed=seed
        )
        gap_bs = abs(res_h["cont_exact"] - van_call_bs)
        cont_vals.append(res_h["cont_exact"])
        bb_vals.append(res_h["bb_price"])
        last_bar_res = res_h
        c2_scan_rows.append(
            [
                f"{h_val:,.2f}",
                f"{mult:g}x",
                f"{res_h['cont_exact']:.6f}",
                f"{res_h['bb_price']:.6f} (±{res_h['bb_se']:.4f})",
                f"{res_h['disc_price']:.6f}",
                f"{gap_bs:.2e}",
            ]
        )

    render_markdown_table(
        [
            t["c2_col_h"],
            t["c2_col_ratio"],
            t["c2_col_cont"],
            t["c2_col_bb"],
            t["c2_col_disc"],
            t["c2_col_gap_bs"],
        ],
        c2_scan_rows,
        alignments=["right", "right", "right", "right", "right", "right"],
    )

    h_inf = h_values[-1]
    err_lim_exact = abs(last_bar_res["cont_exact"] - van_call_bs)
    err_lim_mc_bs = abs(last_bar_res["bb_price"] - van_call_bs)
    err_lim_same_path = abs(last_bar_res["bb_price"] - last_bar_res["vanilla_mc"])
    tol_lim_mc = max(3.0 * last_bar_res["bb_se"], 1e-8)

    c2_summary_rows = [
        [
            t["lbl_c2_lim_exact"].format(h=h_inf),
            f"{van_call_bs:.8f}",
            f"{last_bar_res['cont_exact']:.8f}",
            f"{err_lim_exact:.2e}",
            t["badge_pass"] if err_lim_exact < 1e-8 else t["badge_fail"],
        ],
        [
            t["lbl_c2_lim_mc"].format(h=h_inf),
            f"{van_call_bs:.6f}",
            f"{last_bar_res['bb_price']:.6f}",
            f"{err_lim_mc_bs:.6f} ({err_lim_mc_bs / max(last_bar_res['bb_se'], 1e-12):.2f} SE)",
            t["badge_pass"] if err_lim_mc_bs <= tol_lim_mc else t["badge_fail"],
        ],
        [
            t["lbl_c2_lim_path"].format(h=h_inf),
            f"{last_bar_res['vanilla_mc']:.8f}",
            f"{last_bar_res['bb_price']:.8f}",
            f"{err_lim_same_path:.2e}",
            t["badge_pass"] if err_lim_same_path < 1e-8 else t["badge_fail"],
        ],
    ]
    render_markdown_table(
        [t["verif_metric"], t["verif_ref"], t["verif_computed"], t["verif_error"], t["verif_status"]],
        c2_summary_rows,
        alignments=["left", "right", "right", "right", "center"],
    )

    fig_lim = plot_barrier_to_vanilla(h_ratios, cont_vals, bb_vals, van_call_bs, use_zh_plot)
    st.pyplot(fig_lim)
    plt.close(fig_lim)

    # --- Check 3: Asian Price <= Vanilla Price for Same Strike ---
    st.subheader(t["check3_title"])
    st.caption(t["check3_desc"])

    bench_margin_av = bench_asian["vanilla_exact"] - bench_asian["arith_cv_price"]
    bench_margin_ga = bench_asian["arith_cv_price"] - bench_asian["geom_exact_disc"]

    curr_margin_av = asian_res["vanilla_exact"] - asian_res["arith_cv_price"]
    curr_margin_gv = asian_res["vanilla_exact"] - asian_res["geom_exact_disc"]

    curr_arith_ok = curr_margin_av >= -3.0 * asian_res["arith_cv_se"] - 1e-9
    curr_geom_ok = curr_margin_gv >= -1e-9

    c3_rows = [
        [
            t["lbl_c3_bench_arith"],
            f"<= {bench_asian['vanilla_exact']:.6f}",
            f"{bench_asian['arith_cv_price']:.6f}",
            f"margin {bench_margin_av:+.6f}",
            t["badge_pass"] if bench_margin_av >= -3.0 * bench_asian["arith_cv_se"] else t["badge_fail"],
        ],
        [
            t["lbl_c3_bench_geom"],
            f"<= {bench_asian['arith_cv_price']:.6f}",
            f"{bench_asian['geom_exact_disc']:.6f}",
            f"margin {bench_margin_ga:+.6f}",
            t["badge_pass"] if bench_margin_ga >= -3.0 * bench_asian["arith_cv_se"] else t["badge_fail"],
        ],
        [
            t["lbl_c3_curr_arith"].format(otype=otype_txt),
            f"<= {asian_res['vanilla_exact']:.6f}",
            f"{asian_res['arith_cv_price']:.6f}",
            f"margin {curr_margin_av:+.6f}",
            t["badge_pass"] if curr_arith_ok else (t["badge_info"] if asian_type == "put" and r > 0 else t["badge_fail"]),
        ],
        [
            t["lbl_c3_curr_geom"].format(otype=otype_txt),
            f"<= {asian_res['vanilla_exact']:.6f}",
            f"{asian_res['geom_exact_disc']:.6f}",
            f"margin {curr_margin_gv:+.6f}",
            t["badge_pass"] if curr_geom_ok else (t["badge_info"] if asian_type == "put" and r > 0 else t["badge_fail"]),
        ],
    ]
    render_markdown_table(
        [t["verif_metric"], t["verif_ref"], t["verif_computed"], t["verif_error"], t["verif_status"]],
        c3_rows,
        alignments=["left", "right", "right", "right", "center"],
    )

    if asian_type == "put":
        st.info(t["c3_put_note"])


    # --- Round 4 uniform summary panel (rendered in the slot at the top) ---
    _c3_curr_info = asian_type == "put" and r > 0
    with verification_panel_slot.container():
        render_verification_panel(
            [
                VerificationCheck(
                    name_en="Geometric Asian MC vs Kemna–Vorst closed form",
                    name_zh="几何亚式蒙特卡洛与 Kemna–Vorst 闭式解对比",
                    passed=bool(
                        err_g_curr <= tol_g_curr and err_g_bench <= tol_g_bench
                    ),
                    expected=asian_res["geom_exact_disc"],
                    actual=asian_res["geom_mc"],
                    tolerance=f"3 SE ({tol_g_curr:.4f})",
                    detail_en=(
                        f"current err {err_g_curr:.6f} ({z_curr:.2f} SE); "
                        f"benchmark err {err_g_bench:.6f} ({z_bench:.2f} SE, "
                        f"tol {tol_g_bench:.4f})"
                    ),
                    detail_zh=(
                        f"当前误差 {err_g_curr:.6f}（{z_curr:.2f} SE）；"
                        f"基准误差 {err_g_bench:.6f}（{z_bench:.2f} SE，"
                        f"容差 {tol_g_bench:.4f}）"
                    ),
                ),
                VerificationCheck(
                    name_en="Barrier → vanilla limit (B → ∞)",
                    name_zh="高障碍价下障碍期权收敛至香草期权",
                    passed=bool(
                        err_lim_exact < 1e-8
                        and err_lim_mc_bs <= tol_lim_mc
                        and err_lim_same_path < 1e-8
                    ),
                    expected=van_call_bs,
                    actual=last_bar_res["cont_exact"],
                    tolerance=(
                        f"exact/path < 1e-8; MC 3 SE ({tol_lim_mc:.4f})"
                    ),
                    detail_en=(
                        f"H={h_inf:,.2f}: exact err {err_lim_exact:.2e}; "
                        f"Brownian-bridge MC {last_bar_res['bb_price']:.6f} "
                        f"err {err_lim_mc_bs:.6f}; same-path err "
                        f"{err_lim_same_path:.2e}"
                    ),
                    detail_zh=(
                        f"H={h_inf:,.2f}：解析误差 {err_lim_exact:.2e}；"
                        f"布朗桥蒙特卡洛 {last_bar_res['bb_price']:.6f}，"
                        f"误差 {err_lim_mc_bs:.6f}；同路径误差 "
                        f"{err_lim_same_path:.2e}"
                    ),
                ),
                VerificationCheck(
                    name_en="Asian price ≤ vanilla price",
                    name_zh="亚式期权价格不高于香草期权",
                    passed=bool(
                        bench_margin_av >= -3.0 * bench_asian["arith_cv_se"]
                        and bench_margin_ga >= -3.0 * bench_asian["arith_cv_se"]
                        and (curr_arith_ok or _c3_curr_info)
                        and (curr_geom_ok or _c3_curr_info)
                    ),
                    expected=f"<= {asian_res['vanilla_exact']:.6f}",
                    actual=asian_res["arith_cv_price"],
                    tolerance=(
                        f"arith 3 SE ({3.0 * asian_res['arith_cv_se']:.4f}); "
                        "geom margin >= -1e-9"
                    ),
                    detail_en=(
                        f"margins: bench arith {bench_margin_av:+.6f}, bench "
                        f"geom {bench_margin_ga:+.6f}, current arith "
                        f"{curr_margin_av:+.6f}, current geom "
                        f"{curr_margin_gv:+.6f}"
                        + ("; current put rows are info-only when r > 0" if _c3_curr_info else "")
                    ),
                    detail_zh=(
                        f"价差：基准算术 {bench_margin_av:+.6f}，基准几何 "
                        f"{bench_margin_ga:+.6f}，当前算术 "
                        f"{curr_margin_av:+.6f}，当前几何 "
                        f"{curr_margin_gv:+.6f}"
                        + ("；r > 0 时当前看跌行仅供参考" if _c3_curr_info else "")
                    ),
                ),
            ],
            lang=lang,
            show_heading=False,
        )


if __name__ == "__main__":
    run_with_state_persistence(main, "lab11", PERSISTED_PARAMS)
