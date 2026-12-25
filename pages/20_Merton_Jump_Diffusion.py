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
    'inp_q_pct': NO_DEFAULT,
    'inp_sigma_pct': NO_DEFAULT,
    'inp_lam': NO_DEFAULT,
    'inp_mu_j': NO_DEFAULT,
    'inp_sigma_j': NO_DEFAULT,
    'inp_n_paths': NO_DEFAULT,
    'inp_seed': NO_DEFAULT,
    'lab_p_initialized': NO_DEFAULT,
}
from mc_lab.stats_helpers import norm_cdf, norm_pdf  # noqa: E402

# =============================================================================
# 1. Mathematical Core: Black-Scholes, Merton Jump-Diffusion Series & MC, IV
# =============================================================================

DEFAULT_SEED = 42
SQRT_2 = math.sqrt(2.0)
INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)

PRESETS = {
    "equity_crash": {
        "S0": 100.0,
        "K": 100.0,
        "T": 0.50,
        "r_pct": 4.0,
        "q_pct": 0.0,
        "sigma_pct": 18.0,
        "lam": 0.75,
        "mu_j": -0.12,
        "sigma_j": 0.15,
        "n_paths": 80000,
    },
    "upside_rally": {
        "S0": 100.0,
        "K": 100.0,
        "T": 0.50,
        "r_pct": 4.0,
        "q_pct": 0.0,
        "sigma_pct": 18.0,
        "lam": 0.75,
        "mu_j": 0.12,
        "sigma_j": 0.15,
        "n_paths": 80000,
    },
    "symmetric_smile": {
        "S0": 100.0,
        "K": 100.0,
        "T": 0.50,
        "r_pct": 4.0,
        "q_pct": 0.0,
        "sigma_pct": 16.0,
        "lam": 1.20,
        "mu_j": 0.00,
        "sigma_j": 0.18,
        "n_paths": 80000,
    },
    "near_bs": {
        "S0": 100.0,
        "K": 100.0,
        "T": 0.50,
        "r_pct": 4.0,
        "q_pct": 0.0,
        "sigma_pct": 20.0,
        "lam": 0.02,
        "mu_j": -0.10,
        "sigma_j": 0.12,
        "n_paths": 80000,
    },
}


def bs_price(S, K, T, r, q, sigma, option_type="call"):
    """Exact Black-Scholes-Merton price for a European call or put."""
    S = float(S)
    K = float(K)
    T = float(T)
    r = float(r)
    q = float(q)
    sigma = float(sigma)

    if T <= 0.0:
        return max(S - K, 0.0) if option_type == "call" else max(K - S, 0.0)

    disc_q = math.exp(-q * T)
    disc_r = math.exp(-r * T)
    if sigma <= 1e-12:
        fwd_diff = S * disc_q - K * disc_r
        return max(fwd_diff, 0.0) if option_type == "call" else max(-fwd_diff, 0.0)

    vol_sqrt_t = sigma * math.sqrt(T)
    d1 = (math.log(S / K) + (r - q + 0.5 * sigma * sigma) * T) / vol_sqrt_t
    d2 = d1 - vol_sqrt_t

    if option_type == "call":
        return S * disc_q * norm_cdf(d1) - K * disc_r * norm_cdf(d2)
    return K * disc_r * norm_cdf(-d2) - S * disc_q * norm_cdf(-d1)


def bs_vega(S, K, T, r, q, sigma):
    """Black-Scholes vega dV/d(sigma) for a European call or put."""
    if T <= 0.0 or sigma <= 1e-12:
        return 0.0
    vol_sqrt_t = sigma * math.sqrt(T)
    d1 = (math.log(S / K) + (r - q + 0.5 * sigma * sigma) * T) / vol_sqrt_t
    return S * math.exp(-q * T) * norm_pdf(d1) * math.sqrt(T)


def merton_moments(sigma, lam, mu_j, sigma_j, T):
    """
    Exact risk-neutral jump compensator, compensated intensity, total annualized volatility,
    and horizon-T log-return skewness and excess kurtosis under Merton's jump-diffusion model.
    """
    kappa = math.exp(mu_j + 0.5 * sigma_j * sigma_j) - 1.0
    lam_prime = lam * (1.0 + kappa)
    var_rate = sigma * sigma + lam * (mu_j * mu_j + sigma_j * sigma_j)
    total_ann_vol = math.sqrt(max(var_rate, 0.0))

    c2 = var_rate * T
    c3 = lam * T * (mu_j ** 3 + 3.0 * mu_j * (sigma_j ** 2))
    c4 = lam * T * (mu_j ** 4 + 6.0 * (mu_j ** 2) * (sigma_j ** 2) + 3.0 * (sigma_j ** 4))

    skewness = c3 / (c2 ** 1.5) if c2 > 1e-18 else 0.0
    excess_kurt = c4 / (c2 * c2) if c2 > 1e-18 else 0.0

    return {
        "kappa": kappa,
        "lam_prime": lam_prime,
        "total_ann_vol": total_ann_vol,
        "expected_jumps": lam * T,
        "skewness": skewness,
        "excess_kurtosis": excess_kurt,
    }


def merton_series_price(
    S,
    K,
    T,
    r,
    q,
    sigma,
    lam,
    mu_j,
    sigma_j,
    option_type="call",
    tol=1e-14,
    return_details=False,
):
    """
    Analytic Merton (1976) European option price via Poisson-weighted sum of Black-Scholes prices:
        V = sum_{n=0}^inf [ exp(-lam' * T) * (lam' * T)^n / n! ] * BS(S, K, T, r_n, q, sigma_n)
    where:
        kappa   = exp(mu_j + 0.5 * sigma_j^2) - 1
        lam'    = lam * (1 + kappa)
        sigma_n = sqrt(sigma^2 + n * sigma_j^2 / T)
        r_n     = r - lam * kappa + n * (mu_j + 0.5 * sigma_j^2) / T
    Uses log-gamma weights to prevent factorial overflow at high jump intensities.
    """
    S = float(S)
    K = float(K)
    T = float(T)
    r = float(r)
    q = float(q)
    sigma = float(sigma)
    lam = float(lam)
    mu_j = float(mu_j)
    sigma_j = float(sigma_j)

    if lam <= 0.0 or T <= 0.0:
        p0 = bs_price(S, K, T, r, q, sigma, option_type)
        if not return_details:
            return p0
        return {
            "price": p0,
            "terms_used": 1,
            "n_vals": np.array([0], dtype=np.int64),
            "weights": np.array([1.0], dtype=np.float64),
            "term_contrib": np.array([p0], dtype=np.float64),
            "cum_prices": np.array([p0], dtype=np.float64),
        }

    log_jump_mean = mu_j + 0.5 * sigma_j * sigma_j
    kappa = math.exp(log_jump_mean) - 1.0
    lam_prime = lam * (1.0 + kappa)
    lam_p_T = lam_prime * T
    log_lam_p_T = math.log(lam_p_T)

    n_max = max(60, int(math.ceil(lam_p_T + 12.0 * math.sqrt(max(lam_p_T, 1.0)) + 25)))

    total = 0.0
    weight_sum = 0.0
    n_list = []
    w_list = []
    contrib_list = []
    cum_list = []

    for n in range(n_max + 1):
        if n == 0:
            log_w = -lam_p_T
        else:
            log_w = -lam_p_T + n * log_lam_p_T - math.lgamma(n + 1)

        w = math.exp(log_w) if log_w > -740.0 else 0.0
        sigma_n = math.sqrt(sigma * sigma + (n * sigma_j * sigma_j) / T)
        r_n = r - lam * kappa + (n * log_jump_mean) / T
        bs_n = bs_price(S, K, T, r_n, q, sigma_n, option_type)
        contrib = w * bs_n

        total += contrib
        weight_sum += w

        if return_details:
            n_list.append(n)
            w_list.append(w)
            contrib_list.append(contrib)
            cum_list.append(total)

        if n > lam_p_T and (1.0 - weight_sum) < tol and contrib < tol * max(1.0, total):
            break

    if not return_details:
        return total

    return {
        "price": total,
        "terms_used": len(n_list),
        "n_vals": np.array(n_list, dtype=np.int64),
        "weights": np.array(w_list, dtype=np.float64),
        "term_contrib": np.array(contrib_list, dtype=np.float64),
        "cum_prices": np.array(cum_list, dtype=np.float64),
    }


@st.cache_data(show_spinner=False)
def merton_mc_price(S, K, T, r, q, sigma, lam, mu_j, sigma_j, n_paths, seed=DEFAULT_SEED):
    """
    Exact terminal Monte Carlo simulation of Merton's jump-diffusion model with compound Poisson jumps:
        ln(S_T / S_0) = (r - q - lam * kappa - 0.5 * sigma^2) * T
                        + sigma * sqrt(T) * Z
                        + N * mu_j + sqrt(N) * sigma_j * Z_J
    where Z, Z_J ~ i.i.d. N(0, 1) and N ~ Poisson(lam * T).
    """
    m = int(n_paths)
    rng = np.random.default_rng(int(seed))

    kappa = math.exp(mu_j + 0.5 * sigma_j * sigma_j) - 1.0
    drift = (r - q - lam * kappa - 0.5 * sigma * sigma) * T

    z_diff = rng.standard_normal(m)
    if lam > 0.0:
        n_jumps = rng.poisson(lam * T, size=m)
        z_jump = rng.standard_normal(m)
        jump_sum = n_jumps * mu_j + np.sqrt(n_jumps.astype(np.float64)) * sigma_j * z_jump
    else:
        n_jumps = np.zeros(m, dtype=np.int64)
        jump_sum = np.zeros(m, dtype=np.float64)

    log_ret = drift + sigma * math.sqrt(T) * z_diff + jump_sum
    s_T = S * np.exp(log_ret)

    disc = math.exp(-r * T)
    call_payoffs = disc * np.maximum(s_T - K, 0.0)
    put_payoffs = disc * np.maximum(K - s_T, 0.0)
    parity_diff = call_payoffs - put_payoffs  # equals disc * (S_T - K)

    call_price = float(np.mean(call_payoffs))
    call_se = float(np.std(call_payoffs, ddof=1) / math.sqrt(m))
    put_price = float(np.mean(put_payoffs))
    put_se = float(np.std(put_payoffs, ddof=1) / math.sqrt(m))
    parity_mean = float(np.mean(parity_diff))
    parity_se = float(np.std(parity_diff, ddof=1) / math.sqrt(m))

    # Running convergence curve at 60 log-spaced checkpoints
    checkpoints = np.unique(
        np.clip(
            np.round(np.geomspace(200, m, 60)).astype(np.int64),
            1,
            m,
        )
    )
    cum_sum = np.cumsum(call_payoffs)
    cum_sq = np.cumsum(call_payoffs * call_payoffs)
    run_mean = cum_sum[checkpoints - 1] / checkpoints
    run_var = np.maximum(
        (cum_sq[checkpoints - 1] - checkpoints * (run_mean ** 2)) / np.maximum(checkpoints - 1, 1),
        0.0,
    )
    run_se = np.sqrt(run_var / checkpoints)

    # Keep a bounded subsample of log-returns for fast histogram rendering
    hist_sample = log_ret[: min(m, 30000)].copy()

    return {
        "call_price": call_price,
        "call_se": call_se,
        "put_price": put_price,
        "put_se": put_se,
        "parity_mean": parity_mean,
        "parity_se": parity_se,
        "avg_jumps": float(np.mean(n_jumps)),
        "disc_spot_mean": float(np.mean(disc * s_T)),
        "checkpoints": checkpoints,
        "run_mean": run_mean,
        "run_se": run_se,
        "hist_log_ret": hist_sample,
    }


def simulate_merton_paths(S, T, r, q, sigma, lam, mu_j, sigma_j, n_paths=18, n_steps=160, seed=DEFAULT_SEED):
    """Simulate time-stepped Merton jump-diffusion paths for visual inspection of jumps."""
    rng = np.random.default_rng(int(seed) + 101)
    dt = T / float(n_steps)
    sqrt_dt = math.sqrt(dt)
    kappa = math.exp(mu_j + 0.5 * sigma_j * sigma_j) - 1.0
    drift_dt = (r - q - lam * kappa - 0.5 * sigma * sigma) * dt

    t_grid = np.linspace(0.0, T, n_steps + 1)
    paths = np.empty((n_paths, n_steps + 1), dtype=np.float64)
    paths[:, 0] = S

    z = rng.standard_normal((n_paths, n_steps))
    if lam > 0.0:
        dn = rng.poisson(lam * dt, size=(n_paths, n_steps))
        zj = rng.standard_normal((n_paths, n_steps))
        jumps = dn * mu_j + np.sqrt(dn.astype(np.float64)) * sigma_j * zj
    else:
        dn = np.zeros((n_paths, n_steps), dtype=np.int64)
        jumps = np.zeros((n_paths, n_steps), dtype=np.float64)

    log_inc = drift_dt + sigma * sqrt_dt * z + jumps
    paths[:, 1:] = S * np.exp(np.cumsum(log_inc, axis=1))
    jump_mask = dn > 0
    return t_grid, paths, jump_mask


def implied_vol_bs(price, S, K, T, r, q, option_type="call", tol=1e-11, max_iter=100):
    """
    Invert Black-Scholes formula via safeguarded Newton-Raphson + bisection (zero SciPy).
    Returns NaN if price violates no-arbitrage bounds.
    """
    disc_q = math.exp(-q * T)
    disc_r = math.exp(-r * T)
    if option_type == "call":
        intrinsic = max(S * disc_q - K * disc_r, 0.0)
        upper = S * disc_q
    else:
        intrinsic = max(K * disc_r - S * disc_q, 0.0)
        upper = K * disc_r

    if price <= intrinsic + 1e-13 or price >= upper - 1e-13:
        return float("nan")

    lo = 1e-6
    hi = 3.0
    while bs_price(S, K, T, r, q, hi, option_type) < price and hi < 25.0:
        hi *= 2.0
    if bs_price(S, K, T, r, q, hi, option_type) < price:
        return float("nan")

    vol = 0.25
    if not (lo < vol < hi):
        vol = 0.5 * (lo + hi)

    for _ in range(max_iter):
        p = bs_price(S, K, T, r, q, vol, option_type)
        diff = p - price
        if abs(diff) < tol:
            return vol

        if diff > 0.0:
            hi = vol
        else:
            lo = vol

        vega = bs_vega(S, K, T, r, q, vol)
        if vega > 1e-12:
            cand = vol - diff / vega
            if lo < cand < hi:
                vol = cand
            else:
                vol = 0.5 * (lo + hi)
        else:
            vol = 0.5 * (lo + hi)

        if (hi - lo) < tol:
            return 0.5 * (lo + hi)

    return 0.5 * (lo + hi)


def merton_implied_vol_at_strike(S, K, T, r, q, sigma, lam, mu_j, sigma_j):
    """
    Compute exact Merton implied volatility at strike K by pricing the out-of-the-money
    option (put for K < F, call for K >= F) for maximum numerical precision in the wings.
    """
    fwd = S * math.exp((r - q) * T)
    opt_type = "put" if K < fwd else "call"
    otm_price = merton_series_price(S, K, T, r, q, sigma, lam, mu_j, sigma_j, option_type=opt_type)
    return implied_vol_bs(otm_price, S, K, T, r, q, option_type=opt_type)


def compute_iv_smile(S, T, r, q, sigma, lam, mu_j, sigma_j, strike_ratios):
    """Evaluate Merton implied volatility across an array of moneyness ratios K / S."""
    strikes = S * np.asarray(strike_ratios, dtype=np.float64)
    ivs = np.empty(len(strikes), dtype=np.float64)
    for i, k_val in enumerate(strikes):
        ivs[i] = merton_implied_vol_at_strike(S, float(k_val), T, r, q, sigma, lam, mu_j, sigma_j)
    return strikes, ivs


def merton_logreturn_pdf(x_grid, T, r, q, sigma, lam, mu_j, sigma_j):
    """Exact Poisson-weighted Gaussian mixture PDF for ln(S_T / S_0)."""
    x = np.asarray(x_grid, dtype=np.float64)
    kappa = math.exp(mu_j + 0.5 * sigma_j * sigma_j) - 1.0
    base_mean = (r - q - lam * kappa - 0.5 * sigma * sigma) * T
    base_var = sigma * sigma * T

    if lam <= 0.0:
        std0 = math.sqrt(max(base_var, 1e-18))
        return np.exp(-0.5 * ((x - base_mean) / std0) ** 2) * (INV_SQRT_2PI / std0)

    lam_T = lam * T
    log_lam_T = math.log(lam_T)
    n_max = max(50, int(math.ceil(lam_T + 10.0 * math.sqrt(max(lam_T, 1.0)) + 20)))

    pdf = np.zeros_like(x)
    w_sum = 0.0
    for n in range(n_max + 1):
        log_w = -lam_T if n == 0 else (-lam_T + n * log_lam_T - math.lgamma(n + 1))
        w = math.exp(log_w) if log_w > -740.0 else 0.0
        mean_n = base_mean + n * mu_j
        var_n = max(base_var + n * sigma_j * sigma_j, 1e-18)
        std_n = math.sqrt(var_n)
        pdf += w * np.exp(-0.5 * ((x - mean_n) / std_n) ** 2) * (INV_SQRT_2PI / std_n)
        w_sum += w
        if n > lam_T and (1.0 - w_sum) < 1e-12:
            break
    return pdf


# =============================================================================
# 2. Bilingual Copy Dictionary (English & Simplified Chinese — Strictly Symmetric)
# =============================================================================

TEXT = {
    "en": {
        "page_title": "#20 · Merton Jump-Diffusion",
        "title": "#20 · Merton Jump-Diffusion",
        "subtitle": (
            "Price European options under Merton's (1976) jump-diffusion model via (a) exact Poisson-weighted "
            "Black-Scholes series and (b) seed-fixed compound-Poisson Monte Carlo, inspect the implied-volatility "
            "smile and skew flip, and verify four mathematical identities."
        ),
        "lang_label": "Language / 语言",
        "intro_expander": "Plain-Language Guide: What Is Merton's Jump-Diffusion Model?",
        "intro_body": (
            "Standard Black-Scholes assumes asset prices move smoothly with constant volatility, which produces a **flat** "
            "implied volatility curve and underestimates sudden market crashes or gap rallies.\n\n"
            "Robert Merton (1976) augmented geometric Brownian motion with sudden **compound Poisson jumps** under the "
            "risk-neutral measure $\\mathbb{Q}$:\n\n"
            "$$\\frac{dS_t}{S_{t^-}} = (r - q - \\lambda \\kappa)\\,dt + \\sigma\\,dW_t + (J - 1)\\,dN_t, "
            "\\qquad N_t \\sim \\text{Poisson}(\\lambda t), \\quad \\ln J \\sim \\mathcal{N}(\\mu_J, \\sigma_J^2)$$\n\n"
            "- **$\\sigma$ (Diffusion Volatility)**: Smooth day-to-day background volatility between jumps.\n"
            "- **$\\lambda \\ge 0$ (Jump Intensity)**: Average number of jumps per year (setting $\\lambda = 0$ recovers Black-Scholes exactly).\n"
            "- **$\\mu_J$ (Mean Log-Jump Size)**: Average direction of a jump. Negative $\\mu_J$ creates downward crash skew; "
            "positive $\\mu_J$ flips the smile into an upward rally skew.\n"
            "- **$\\sigma_J \\ge 0$ (Jump-Size Volatility)**: Randomness of each jump's magnitude, generating **fat tails** (excess kurtosis) and smile curvature.\n"
            "- **Drift Compensator $\\kappa = e^{\\mu_J + \\frac{1}{2}\\sigma_J^2} - 1$**: Ensures discounted prices remain a risk-neutral martingale "
            "so $\\mathbb{E}^{\\mathbb{Q}}[S_T] = S_0 e^{(r-q)T}$ and Put-Call Parity holds exactly.\n"
            "- **Closed-Form Series**: Conditioning on exactly $n$ jumps makes $\\ln(S_T/S_0)$ Gaussian, so the Merton option price "
            "is a Poisson-weighted sum of Black-Scholes prices with adjusted rate $r_n$ and volatility $\\sigma_n$."
        ),
        "sidebar_header": "Merton Jump-Diffusion Controls",
        "presets_label": "Quick Regime Presets",
        "preset_crash": "Equity Crash Skew (μ_J = -0.12)",
        "preset_rally": "Upside Rally Skew (μ_J = +0.12)",
        "preset_sym": "Symmetric Fat-Tail Smile (μ_J = 0)",
        "preset_bs": "Near-Black-Scholes Limit (λ = 0.02)",
        "market_header": "Market & Contract Parameters",
        "inp_S0": "Spot Price S₀",
        "inp_K": "Strike Price K",
        "inp_T": "Time to Maturity T (years)",
        "inp_r": "Risk-Free Rate r (%)",
        "inp_q": "Dividend Yield q (%)",
        "inp_sigma": "Diffusion Volatility σ (%)",
        "jump_header": "Compound Poisson Jump Parameters",
        "inp_lam": "Jump Intensity λ (jumps / year)",
        "inp_mu_j": "Mean Log-Jump Size μ_J",
        "inp_sigma_j": "Log-Jump Volatility σ_J",
        "mc_header": "Monte Carlo Settings",
        "inp_n_paths": "Monte Carlo Paths (M)",
        "inp_seed": "Random Seed (Fixed)",
        "err_positive_spot": "Spot price S₀ and strike price K must be strictly positive (S₀ > 0, K > 0).",
        "err_positive_T": "Time to maturity T must be strictly positive (T > 0).",
        "err_positive_sigma": "Diffusion volatility σ must be strictly positive (σ > 0).",
        "err_nonneg_jump": "Jump intensity λ and jump volatility σ_J must be non-negative (λ >= 0, σ_J >= 0).",
        "err_extreme_jump": (
            "Jump parameters produce an extreme compensator κ = {kappa:.2f} (μ_J + 0.5·σ_J² = {exp_arg:.2f}). "
            "Keep μ_J and σ_J within realistic market ranges so exp(μ_J + 0.5·σ_J²) stays bounded."
        ),
        "sec1_header": "1. European Option Pricing — Analytic Series vs. Compound-Poisson Monte Carlo",
        "sec1_desc": (
            "Evaluates Merton's exact Poisson-weighted Black-Scholes series (truncated to tolerance 1e-14 in {terms} terms) "
            "side by side with an exact terminal compound-Poisson Monte Carlo simulation ({m:,} paths, seed={seed})."
        ),
        "metric_call_series": "Merton Call (Series)",
        "metric_call_mc": "Merton Call (MC)",
        "metric_put_series": "Merton Put (Series)",
        "metric_bs_call": "Pure BS Call (λ=0)",
        "metric_jump_prem": "Call Jump Premium",
        "metric_tot_vol": "Total Ann. Vol",
        "tbl_metric": "Pricing Quantity",
        "tbl_series": "Analytic Series",
        "tbl_mc": "Monte Carlo",
        "tbl_bs": "Black-Scholes (λ=0)",
        "tbl_diff": "MC − Series (z-score)",
        "lbl_call": "European Call C₀",
        "lbl_put": "European Put P₀",
        "lbl_call_se": "MC Call Std. Error / 95% CI",
        "lbl_put_se": "MC Put Std. Error / 95% CI",
        "lbl_terms": "Series Terms / Avg MC Jumps",
        "pricing_caption": (
            "Compensator κ = {kappa:+.4f} | Compensated Intensity λ' = {lamp:.4f}/yr | "
            "Expected Jumps λT = {ej:.3f} (MC Avg = {mcj:.3f}) | "
            "Log-Return Skewness = {skew:+.3f}, Excess Kurtosis = {kurt:.3f}"
        ),
        "sec2_header": "2. Sample Jump-Diffusion Trajectories & Terminal Log-Return Distribution",
        "sec2_desc": (
            "Left: Time-stepped Merton sample paths showing smooth diffusion punctuated by sudden Poisson jumps (red markers). "
            "Right: Exact Merton Gaussian-mixture log-return density and Monte Carlo histogram compared to a variance-matched Gaussian."
        ),
        "sec3_header": "3. Implied-Volatility Smile & Skew Flip Analysis",
        "sec3_desc": (
            "Inverts Black-Scholes from Merton analytic prices across strikes K/S₀ ∈ [0.70, 1.30] (using OTM options for wing accuracy). "
            "Compare the current smile (μ_J = {mu:+.2f}) against the opposite-sign jump mean ({mu_flip:+.2f}), symmetric jumps (μ_J = 0), "
            "and flat Black-Scholes diffusion σ = {sig:.1f}%."
        ),
        "tbl_strike": "Strike K",
        "tbl_moneyness": "K / S₀",
        "tbl_merton_call": "Merton Call",
        "tbl_merton_put": "Merton Put",
        "tbl_iv": "Implied Vol (%)",
        "tbl_iv_spread": "IV − σ (pp)",
        "sec4_header": "4. Verification Panel — Reference Values & Error Checks",
        "verif_intro": (
            "This panel automatically verifies four core Merton jump-diffusion properties: "
            "(1) analytic series and Monte Carlo agree within standard error, "
            "(2) Merton prices converge to exact Black-Scholes as jump intensity λ → 0, "
            "(3) Put-Call Parity C − P = S₀e^(-qT) − Ke^(-rT) holds for both series and Monte Carlo, and "
            "(4) implied-volatility smile skew direction flips when the sign of mean jump μ_J flips."
        ),
        "badge_pass": "PASS",
        "badge_fail": "CHECK / FAIL",
        "verif_check": "Verification Check",
        "verif_ref": "Reference / Target",
        "verif_computed": "Computed Value",
        "verif_error": "Error / Margin",
        "verif_status": "Status",
        "check1_title": "Check 1 — Analytic Series vs. Monte Carlo Agreement (Within Standard Error)",
        "check1_desc": (
            "Verifies that Monte Carlo call and put estimates agree with the exact Poisson-weighted series within 3 standard errors (|z| <= 3.0)."
        ),
        "lbl_c1_call": "European Call: MC vs. Analytic Series (SE = {se:.5f})",
        "lbl_c1_put": "European Put: MC vs. Analytic Series (SE = {se:.5f})",
        "check2_title": "Check 2 — Convergence to Black-Scholes as Jump Intensity λ → 0",
        "check2_desc": (
            "Evaluates Merton analytic call and put prices at λ = 0 and vanishing intensities λ ∈ {{1e-6, 1e-4, 1e-2}} "
            "against exact Black-Scholes (σ = {sig:.2f}%)."
        ),
        "lbl_c2_exact_call": "Exact Limit λ = 0 (Call) vs. Black-Scholes Call",
        "lbl_c2_exact_put": "Exact Limit λ = 0 (Put) vs. Black-Scholes Put",
        "lbl_c2_lam_small": "Vanishing Intensity λ = {lam:.0e} (Call) vs. Black-Scholes",
        "lbl_c2_monotone": "Monotone Decay |C(1e-6)−BS| < |C(1e-4)−BS| < |C(1e-2)−BS|",
        "check3_title": "Check 3 — Put-Call Parity Identity: C − P = S₀e^(−qT) − Ke^(−rT)",
        "check3_desc": (
            "Checks exact Put-Call Parity for both the analytic series (machine tolerance 1e-11) and "
            "Monte Carlo (within 3 standard errors of the discounted forward difference)."
        ),
        "lbl_c3_series": "Analytic Series: (C_series − P_series) vs. S₀e^(−qT) − Ke^(−rT)",
        "lbl_c3_mc": "Monte Carlo: (C_MC − P_MC) vs. S₀e^(−qT) − Ke^(−rT) (SE = {se:.5f})",
        "check4_title": "Check 4 — Implied Volatility Smile Skew Direction Flips with Mean Jump Sign",
        "check4_desc": (
            "Measures wing skew Skew(μ_J) = IV(K_high) − IV(K_low) at log-symmetric strikes around the forward "
            "(K_low = {kl:.2f}, K_high = {kh:.2f}) using λ_test = {lam_t:.2f} and |μ_J|_test = {mu_t:.2f}."
        ),
        "lbl_c4_neg": "Negative Mean Jump (μ_J = {mu:+.2f}): Downward Skew (IV_hi − IV_lo < 0)",
        "lbl_c4_pos": "Positive Mean Jump (μ_J = {mu:+.2f}): Upward Skew (IV_hi − IV_lo > 0)",
        "lbl_c4_flip": "Sign Flip Check: Skew(−|μ_J|) < 0 < Skew(+|μ_J|)",
        "cjk_font_fallback_note": "Note: Plot axes use English/symbolic labels because no CJK font was detected on this system.",
    },
    "zh": {
        "page_title": "#20 · 默顿跳跃扩散模型",
        "title": "#20 · 默顿跳跃扩散模型",
        "subtitle": (
            "在 Merton (1976) 跳跃扩散模型下，分别通过 (a) 泊松加权 Black-Scholes 解析级数与 (b) 固定种子复合泊松蒙特卡洛"
            "为欧式期权定价，绘制隐含波动率微笑与偏斜翻转特征，并实时核验四项核心数学性质。"
        ),
        "lang_label": "Language / 语言",
        "intro_expander": "通俗导读：什么是 Merton 跳跃扩散模型？",
        "intro_body": (
            "经典 Black-Scholes 模型假设资产价格连续平滑波动且波动率恒定，这会导致平坦的隐含波动率曲线，"
            "无法解释真实市场中的突发暴跌、跳空暴涨以及期权隐含波动率微笑（Smile / Skew）。\n\n"
            "Robert Merton (1976) 在几何布朗运动基础上加入了**复合泊松跳跃（Compound Poisson Jumps）**，"
            "在风险中性测度 $\\mathbb{Q}$ 下满足：\n\n"
            "$$\\frac{dS_t}{S_{t^-}} = (r - q - \\lambda \\kappa)\\,dt + \\sigma\\,dW_t + (J - 1)\\,dN_t, "
            "\\qquad N_t \\sim \\text{Poisson}(\\lambda t), \\quad \\ln J \\sim \\mathcal{N}(\\mu_J, \\sigma_J^2)$$\n\n"
            "- **$\\sigma$（扩散波动率）**：无跳跃时的日常连续波动率。\n"
            "- **$\\lambda \\ge 0$（跳跃强度）**：平均每年的跳跃次数（当 $\\lambda = 0$ 时模型精确退化为 Black-Scholes）。\n"
            "- **$\\mu_J$（对数跳跃均值）**：单次跳跃的平均方向。$\\mu_J < 0$ 产生向下倾斜的股指崩盘偏斜；"
            "$\\mu_J > 0$ 则使偏斜方向反转为向上倾斜的暴涨偏斜。\n"
            "- **$\\sigma_J \\ge 0$（对数跳跃波动率）**：单次跳跃幅度的不确定性，带来**肥尾（超额峰度）**与微笑曲率。\n"
            "- **漂移补偿项 $\\kappa = e^{\\mu_J + \\frac{1}{2}\\sigma_J^2} - 1$**：保证折现股价保持风险中性鞅性质，"
            "满足 $\\mathbb{E}^{\\mathbb{Q}}[S_T] = S_0 e^{(r-q)T}$ 与精确的看涨-看跌平价关系。\n"
            "- **解析级数定价**：给定到期前恰好发生 $n$ 次跳跃时，$\\ln(S_T/S_0)$ 服从正态分布，因此 Merton 欧式期权价格"
            "可表示为以调整利率 $r_n$ 和调整波动率 $\\sigma_n$ 计算的 Black-Scholes 价格的泊松加权和。"
        ),
        "sidebar_header": "Merton 跳跃扩散参数控制",
        "presets_label": "一键载入典型情景",
        "preset_crash": "股指崩盘左偏情景 (μ_J = -0.12)",
        "preset_rally": "上行跳空右偏情景 (μ_J = +0.12)",
        "preset_sym": "对称肥尾微笑情景 (μ_J = 0)",
        "preset_bs": "近 Black-Scholes 极限 (λ = 0.02)",
        "market_header": "市场与合约参数",
        "inp_S0": "标的现价 S₀",
        "inp_K": "行权价 K",
        "inp_T": "到期期限 T（年）",
        "inp_r": "无风险利率 r (%)",
        "inp_q": "连续股息率 q (%)",
        "inp_sigma": "扩散波动率 σ (%)",
        "jump_header": "复合泊松跳跃参数",
        "inp_lam": "跳跃强度 λ（次/年）",
        "inp_mu_j": "对数跳跃均值 μ_J",
        "inp_sigma_j": "对数跳跃波动率 σ_J",
        "mc_header": "蒙特卡洛模拟设置",
        "inp_n_paths": "蒙特卡洛模拟路径数 (M)",
        "inp_seed": "固定随机种子 (Seed)",
        "err_positive_spot": "标的现价 S₀ 与行权价 K 必须严格大于 0（S₀ > 0, K > 0）。",
        "err_positive_T": "到期期限 T 必须严格大于 0（T > 0）。",
        "err_positive_sigma": "扩散波动率 σ 必须严格大于 0（σ > 0）。",
        "err_nonneg_jump": "跳跃强度 λ 与跳跃波动率 σ_J 必须非负（λ >= 0, σ_J >= 0）。",
        "err_extreme_jump": (
            "跳跃参数导致漂移补偿项过大：κ = {kappa:.2f}（μ_J + 0.5·σ_J² = {exp_arg:.2f}）。"
            "请将 μ_J 和 σ_J 调整至合理市场范围，以保证 exp(μ_J + 0.5·σ_J²) 有界。"
        ),
        "sec1_header": "1. 欧式期权定价 — 解析泊松级数 vs. 复合泊松蒙特卡洛",
        "sec1_desc": (
            "并行计算 Merton 泊松加权 Black-Scholes 解析级数（收敛容差 1e-14，共累加 {terms} 项）"
            "与精确期末复合泊松蒙特卡洛模拟（{m:,} 条路径，seed={seed}）。"
        ),
        "metric_call_series": "Merton 看涨（级数）",
        "metric_call_mc": "Merton 看涨（MC）",
        "metric_put_series": "Merton 看跌（级数）",
        "metric_bs_call": "纯 BS 看涨 (λ=0)",
        "metric_jump_prem": "看涨跳跃溢价",
        "metric_tot_vol": "总年化波动率",
        "tbl_metric": "定价指标",
        "tbl_series": "解析级数",
        "tbl_mc": "蒙特卡洛 (MC)",
        "tbl_bs": "Black-Scholes (λ=0)",
        "tbl_diff": "MC − 级数（z 值）",
        "lbl_call": "欧式看涨期权 C₀",
        "lbl_put": "欧式看跌期权 P₀",
        "lbl_call_se": "MC 看涨标准误 / 95% 置信区间",
        "lbl_put_se": "MC 看跌标准误 / 95% 置信区间",
        "lbl_terms": "级数项数 / MC 平均跳跃次数",
        "pricing_caption": (
            "漂移补偿 κ = {kappa:+.4f} | 补偿跳跃强度 λ' = {lamp:.4f}/年 | "
            "期望跳跃次数 λT = {ej:.3f}（MC 均值 = {mcj:.3f}）| "
            "对数收益率偏度 = {skew:+.3f}，超额峰度 = {kurt:.3f}"
        ),
        "sec2_header": "2. 跳跃扩散样本路径与期末对数收益率分布",
        "sec2_desc": (
            "左图：离散时间步模拟的 Merton 价格样本路径，红点标出泊松跳跃发生时刻；"
            "右图：Merton 精确混合高斯对数收益率密度与蒙特卡洛直方图，并与等方差正态分布对比肥尾与偏斜特征。"
        ),
        "sec3_header": "3. 隐含波动率微笑与偏斜翻转分析",
        "sec3_desc": (
            "在行权价区间 K/S₀ ∈ [0.70, 1.30] 内，由 Merton 解析期权价格反推 Black-Scholes 隐含波动率（两翼采用虚值期权以确保精度）。"
            "对比当前均值 μ_J = {mu:+.2f}、反号均值 {mu_flip:+.2f}、对称跳跃 μ_J = 0 以及水平扩散波动率 σ = {sig:.1f}%。"
        ),
        "tbl_strike": "行权价 K",
        "tbl_moneyness": "在值度 K / S₀",
        "tbl_merton_call": "Merton 看涨",
        "tbl_merton_put": "Merton 看跌",
        "tbl_iv": "隐含波动率 (%)",
        "tbl_iv_spread": "IV − σ (百分点)",
        "sec4_header": "4. 数值验证面板 — 参考值与误差校验",
        "verif_intro": (
            "本面板实时核验 Merton 跳跃扩散模型的四项核心数学性质："
            "(1) 解析级数与蒙特卡洛定价在标准误范围内一致；"
            "(2) 当跳跃强度 λ → 0 时，价格精确收敛至 Black-Scholes；"
            "(3) 解析级数与蒙特卡洛均满足看涨-看跌平价关系 C − P = S₀e^(-qT) − Ke^(-rT)；"
            "(4) 隐含波动率微笑的偏斜方向随平均跳跃均值 μ_J 符号翻转而翻转。"
        ),
        "badge_pass": "通过 PASS",
        "badge_fail": "异常 / 未通过",
        "verif_check": "校验项 / 指标",
        "verif_ref": "参考值 / 理论目标",
        "verif_computed": "计算结果",
        "verif_error": "误差 / 余量",
        "verif_status": "状态",
        "check1_title": "校验 1 — 解析级数与蒙特卡洛定价在标准误范围内一致",
        "check1_desc": "检验蒙特卡洛看涨与看跌期权估值与精确泊松级数解之差是否处于 3 倍标准误之内（|z| <= 3.0）。",
        "lbl_c1_call": "欧式看涨：MC vs. 解析级数（SE = {se:.5f}）",
        "lbl_c1_put": "欧式看跌：MC vs. 解析级数（SE = {se:.5f}）",
        "check2_title": "校验 2 — 当跳跃强度 λ → 0 时收敛至 Black-Scholes 价格",
        "check2_desc": (
            "检验 λ = 0 及递减跳跃强度 λ ∈ {{1e-6, 1e-4, 1e-2}} 下的 Merton 解析价格与精确 Black-Scholes（σ = {sig:.2f}%）的误差。"
        ),
        "lbl_c2_exact_call": "精确极限 λ = 0（看涨）vs. Black-Scholes 看涨",
        "lbl_c2_exact_put": "精确极限 λ = 0（看跌）vs. Black-Scholes 看跌",
        "lbl_c2_lam_small": "极小强度 λ = {lam:.0e}（看涨）vs. Black-Scholes",
        "lbl_c2_monotone": "单调收敛校验 |C(1e-6)−BS| < |C(1e-4)−BS| < |C(1e-2)−BS|",
        "check3_title": "校验 3 — 看涨-看跌平价恒等式：C − P = S₀e^(−qT) − Ke^(−rT)",
        "check3_desc": "分别检验解析级数（机器精度容差 1e-11）与蒙特卡洛模拟（3 倍标准误内）的看涨-看跌平价关系。",
        "lbl_c3_series": "解析级数：(C_series − P_series) vs. S₀e^(−qT) − Ke^(−rT)",
        "lbl_c3_mc": "蒙特卡洛：(C_MC − P_MC) vs. S₀e^(−qT) − Ke^(−rT)（SE = {se:.5f}）",
        "check4_title": "校验 4 — 隐含波动率微笑偏斜方向随平均跳跃符号 μ_J 翻转",
        "check4_desc": (
            "以远期价为中心取对数对称两翼行权价（K_low = {kl:.2f}，K_high = {kh:.2f}），"
            "在 λ_test = {lam_t:.2f}、|μ_J|_test = {mu_t:.2f} 下检验偏斜 Skew(μ_J) = IV(K_high) − IV(K_low) 的正负号翻转。"
        ),
        "lbl_c4_neg": "负均值跳跃（μ_J = {mu:+.2f}）：向下偏斜（IV_hi − IV_lo < 0）",
        "lbl_c4_pos": "正均值跳跃（μ_J = {mu:+.2f}）：向上偏斜（IV_hi − IV_lo > 0）",
        "lbl_c4_flip": "符号翻转检验：Skew(−|μ_J|) < 0 < Skew(+|μ_J|)",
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


def plot_pricing_convergence(series_detail, mc_res, bs_call, use_zh_labels):
    """Dual-panel pricing convergence plot: (Left) Poisson series terms; (Right) MC running convergence."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.3), dpi=120)

    # Left: Poisson series cumulative price + weights
    n_show = min(len(series_detail["n_vals"]), max(10, int(np.searchsorted(np.cumsum(series_detail["weights"]), 0.9995)) + 3))
    n_vals = series_detail["n_vals"][:n_show]
    cum_p = series_detail["cum_prices"][:n_show]
    weights = series_detail["weights"][:n_show]

    ax1_w = ax1.twinx()
    ax1_w.bar(
        n_vals,
        weights,
        color="#93C5FD",
        alpha=0.45,
        width=0.65,
        label=("泊松权重 w_n" if use_zh_labels else "Poisson Weight w_n"),
    )
    ax1_w.set_ylabel("泊松权重 w_n" if use_zh_labels else "Poisson Weight w_n", color="#3B82F6")
    ax1_w.set_ylim(0.0, max(float(np.max(weights)) * 1.35, 0.1))

    ax1.plot(
        n_vals,
        cum_p,
        color="#1D4ED8",
        marker="o",
        markersize=4.0,
        linewidth=2.1,
        label=("级数累计看涨价格" if use_zh_labels else "Cumulative Series Call Price"),
    )
    ax1.axhline(
        bs_call,
        color="#059669",
        linestyle=":",
        linewidth=1.6,
        label=(f"纯 BS 价格 = {bs_call:.3f}" if use_zh_labels else f"Pure BS Price = {bs_call:.3f}"),
    )
    ax1.set_title(
        "泊松加权解析级数逐项收敛"
        if use_zh_labels
        else "Poisson-Weighted Analytic Series Convergence",
        fontsize=10.6,
        fontweight="bold",
    )
    ax1.set_xlabel("跳跃次数 n" if use_zh_labels else "Jump Count n")
    ax1.set_ylabel("累计期权价格" if use_zh_labels else "Cumulative Option Price")
    ax1.grid(True, linestyle=":", alpha=0.55)
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax1_w.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="lower right", frameon=True, fontsize=7.8)

    # Right: Monte Carlo running estimate vs analytic series
    ck = mc_res["checkpoints"]
    rm = mc_res["run_mean"]
    rse = mc_res["run_se"]
    ref_price = series_detail["price"]

    ax2.fill_between(
        ck,
        rm - 1.96 * rse,
        rm + 1.96 * rse,
        color="#FCA5A5",
        alpha=0.35,
        label=("MC 95% 置信区间 (±1.96 SE)" if use_zh_labels else "MC 95% CI (±1.96 SE)"),
    )
    ax2.plot(
        ck,
        rm,
        color="#DC2626",
        linewidth=2.0,
        label=("MC 累计看涨均值" if use_zh_labels else "MC Running Call Estimate"),
    )
    ax2.axhline(
        ref_price,
        color="#1D4ED8",
        linestyle="--",
        linewidth=1.8,
        label=(f"解析级数价格 = {ref_price:.4f}" if use_zh_labels else f"Analytic Series = {ref_price:.4f}"),
    )
    ax2.set_xscale("log")
    ax2.set_title(
        "蒙特卡洛定价收敛轨迹（对数路径数）"
        if use_zh_labels
        else "Monte Carlo Call Convergence (Log Path Scale)",
        fontsize=10.6,
        fontweight="bold",
    )
    ax2.set_xlabel("模拟路径数 M" if use_zh_labels else "Number of Simulated Paths (M)")
    ax2.set_ylabel("欧式看涨期权价格" if use_zh_labels else "European Call Price")
    ax2.grid(True, linestyle=":", alpha=0.55)
    ax2.legend(loc="best", frameon=True, fontsize=7.9)

    fig.tight_layout()
    return fig


def plot_paths_and_density(
    t_grid,
    paths,
    jump_mask,
    K,
    T,
    r,
    q,
    sigma,
    lam,
    mu_j,
    sigma_j,
    mc_hist_log_ret,
    use_zh_labels,
):
    """Dual-panel chart: (Left) Sample jump-diffusion paths; (Right) Terminal log-return density."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.4), dpi=120)

    # Left: Sample paths with jump markers
    n_show = paths.shape[0]
    jump_labeled = False
    for i in range(n_show):
        ax1.plot(t_grid, paths[i], linewidth=1.0, alpha=0.72)
        j_steps = np.where(jump_mask[i])[0]
        if len(j_steps) > 0:
            ax1.scatter(
                t_grid[j_steps + 1],
                paths[i, j_steps + 1],
                color="#DC2626",
                s=18,
                zorder=5,
                alpha=0.85,
                label=("泊松跳跃时刻" if use_zh_labels else "Poisson Jump Event") if not jump_labeled else None,
            )
            jump_labeled = True

    ax1.axhline(
        K,
        color="#111827",
        linestyle="--",
        linewidth=1.4,
        label=(f"行权价 K = {K:.1f}" if use_zh_labels else f"Strike K = {K:.1f}"),
    )
    ax1.set_title(
        "Merton 跳跃扩散样本价格路径"
        if use_zh_labels
        else "Sample Merton Jump-Diffusion Price Paths",
        fontsize=10.6,
        fontweight="bold",
    )
    ax1.set_xlabel("时间 t（年）" if use_zh_labels else "Time t (Years)")
    ax1.set_ylabel("标的资产价格 S_t" if use_zh_labels else "Underlying Price S_t")
    ax1.grid(True, linestyle=":", alpha=0.55)
    ax1.legend(loc="upper left", frameon=True, fontsize=8.0)

    # Right: Terminal log-return distribution vs variance-matched Gaussian
    mean_emp = float(np.mean(mc_hist_log_ret))
    std_emp = max(float(np.std(mc_hist_log_ret, ddof=1)), 1e-4)
    x_lo = mean_emp - 4.5 * std_emp
    x_hi = mean_emp + 4.5 * std_emp
    x_grid = np.linspace(x_lo, x_hi, 320)

    pdf_merton = merton_logreturn_pdf(x_grid, T, r, q, sigma, lam, mu_j, sigma_j)

    # Variance-matched Gaussian (same mean & total variance as Merton)
    mom = merton_moments(sigma, lam, mu_j, sigma_j, T)
    tot_std = max(mom["total_ann_vol"] * math.sqrt(T), 1e-6)
    kappa = mom["kappa"]
    exact_mean = (r - q - lam * kappa - 0.5 * sigma * sigma) * T + lam * T * mu_j
    pdf_gauss = np.exp(-0.5 * ((x_grid - exact_mean) / tot_std) ** 2) * (INV_SQRT_2PI / tot_std)

    ax2.hist(
        mc_hist_log_ret,
        bins=65,
        range=(x_lo, x_hi),
        density=True,
        color="#93C5FD",
        alpha=0.55,
        label=("MC 期末对数收益率直方图" if use_zh_labels else "MC Terminal Log-Return Hist"),
    )
    ax2.plot(
        x_grid,
        pdf_merton,
        color="#1D4ED8",
        linewidth=2.2,
        label=("Merton 精确混合高斯密度" if use_zh_labels else "Exact Merton Mixture PDF"),
    )
    ax2.plot(
        x_grid,
        pdf_gauss,
        color="#059669",
        linestyle="--",
        linewidth=1.8,
        label=("等方差正态分布参考" if use_zh_labels else "Variance-Matched Gaussian"),
    )
    ax2.set_title(
        "期末对数收益率 ln(S_T/S_0) 密度（偏斜与肥尾）"
        if use_zh_labels
        else "Terminal Log-Return ln(S_T/S_0) Density (Skew & Fat Tails)",
        fontsize=10.6,
        fontweight="bold",
    )
    ax2.set_xlabel("对数收益率 ln(S_T / S_0)" if use_zh_labels else "Log-Return ln(S_T / S_0)")
    ax2.set_ylabel("概率密度" if use_zh_labels else "Probability Density")
    ax2.grid(True, linestyle=":", alpha=0.55)
    ax2.legend(loc="upper left", frameon=True, fontsize=7.8)

    fig.tight_layout()
    return fig


def plot_iv_smile(S, T, r, q, sigma, lam, mu_j, sigma_j, strike_ratios, use_zh_labels):
    """Dual-panel IV smile chart: (Left) Skew flip comparison; (Right) Maturity term-structure of smile."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.4), dpi=120)

    # Left: Current mu_j vs flipped mu_j vs symmetric mu_j=0 vs flat BS
    _, iv_curr = compute_iv_smile(S, T, r, q, sigma, lam, mu_j, sigma_j, strike_ratios)

    lam_cmp = lam if lam > 0.0 else 0.50
    if abs(mu_j) >= 0.02:
        mu_flip = -mu_j
    else:
        mu_flip = 0.12

    _, iv_flip = compute_iv_smile(S, T, r, q, sigma, lam_cmp, mu_flip, sigma_j, strike_ratios)
    _, iv_sym = compute_iv_smile(S, T, r, q, sigma, lam_cmp, 0.0, sigma_j, strike_ratios)

    ax1.plot(
        strike_ratios,
        iv_curr * 100.0,
        color="#1D4ED8",
        linewidth=2.4,
        label=(f"当前 Merton (μ_J={mu_j:+.2f})" if use_zh_labels else f"Current Merton (μ_J={mu_j:+.2f})"),
    )
    ax1.plot(
        strike_ratios,
        iv_flip * 100.0,
        color="#DC2626",
        linewidth=2.0,
        linestyle="--",
        label=(
            f"反号均值 (μ_J={mu_flip:+.2f}, λ={lam_cmp:.2f})"
            if use_zh_labels
            else f"Flipped Sign (μ_J={mu_flip:+.2f}, λ={lam_cmp:.2f})"
        ),
    )
    ax1.plot(
        strike_ratios,
        iv_sym * 100.0,
        color="#7C3AED",
        linewidth=1.6,
        linestyle="-.",
        label=(f"对称跳跃 (μ_J=0, λ={lam_cmp:.2f})" if use_zh_labels else f"Symmetric Jumps (μ_J=0, λ={lam_cmp:.2f})"),
    )
    ax1.axhline(
        sigma * 100.0,
        color="#059669",
        linestyle=":",
        linewidth=1.6,
        label=(f"纯 BS 扩散波动率 σ={sigma*100:.1f}%" if use_zh_labels else f"Flat BS Diffusion σ={sigma*100:.1f}%"),
    )
    ax1.axvline(1.0, color="#6B7280", linestyle=":", linewidth=1.0, alpha=0.7)
    ax1.set_title(
        "隐含波动率微笑与跳跃均值符号翻转"
        if use_zh_labels
        else "Implied Volatility Smile & Mean-Jump Skew Flip",
        fontsize=10.6,
        fontweight="bold",
    )
    ax1.set_xlabel("行权价比例 K / S_0" if use_zh_labels else "Moneyness (K / S_0)")
    ax1.set_ylabel("隐含波动率 (%)" if use_zh_labels else "Implied Volatility (%)")
    ax1.grid(True, linestyle=":", alpha=0.55)
    ax1.legend(loc="best", frameon=True, fontsize=7.6)

    # Right: Smile across maturities (short, current, long)
    maturities = [max(0.08, 0.4 * T), T, min(3.0, 2.0 * T)]
    colors = ["#EA580C", "#1D4ED8", "#0F766E"]
    styles = ["--", "-", "-."]
    for t_mat, col, ls in zip(maturities, colors, styles, strict=True):
        _, iv_t = compute_iv_smile(S, t_mat, r, q, sigma, lam, mu_j, sigma_j, strike_ratios)
        lbl = f"T = {t_mat:.2f} 年" if use_zh_labels else f"T = {t_mat:.2f} yr"
        ax2.plot(strike_ratios, iv_t * 100.0, color=col, linestyle=ls, linewidth=2.0, label=lbl)

    ax2.axhline(
        sigma * 100.0,
        color="#059669",
        linestyle=":",
        linewidth=1.4,
        label=(f"扩散波动率 σ={sigma*100:.1f}%" if use_zh_labels else f"Diffusion σ={sigma*100:.1f}%"),
    )
    ax2.axvline(1.0, color="#6B7280", linestyle=":", linewidth=1.0, alpha=0.7)
    ax2.set_title(
        "不同到期期限下的隐含波动率微笑演变"
        if use_zh_labels
        else "Implied Volatility Smile Across Maturities",
        fontsize=10.6,
        fontweight="bold",
    )
    ax2.set_xlabel("行权价比例 K / S_0" if use_zh_labels else "Moneyness (K / S_0)")
    ax2.set_ylabel("隐含波动率 (%)" if use_zh_labels else "Implied Volatility (%)")
    ax2.grid(True, linestyle=":", alpha=0.55)
    ax2.legend(loc="best", frameon=True, fontsize=8.0)

    fig.tight_layout()
    return fig, iv_curr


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
    st.session_state["inp_q_pct"] = float(cfg["q_pct"])
    st.session_state["inp_sigma_pct"] = float(cfg["sigma_pct"])
    st.session_state["inp_lam"] = float(cfg["lam"])
    st.session_state["inp_mu_j"] = float(cfg["mu_j"])
    st.session_state["inp_sigma_j"] = float(cfg["sigma_j"])
    st.session_state["inp_n_paths"] = int(cfg["n_paths"])


def init_session_state():
    """Initialize all persistent widget defaults cleanly."""
    if "lang" not in st.session_state:
        st.session_state["lang"] = "en"
    if "inp_seed" not in st.session_state:
        st.session_state["inp_seed"] = DEFAULT_SEED
    if "lab_p_initialized" not in st.session_state:
        apply_preset("equity_crash")
        st.session_state["lab_p_initialized"] = True


def cb_load_preset(preset_key):
    apply_preset(preset_key)


# =============================================================================
# 6. Main Streamlit Application
# =============================================================================

def main():
    st.set_page_config(
        page_title="#20 · Merton Jump-Diffusion",
        page_icon="⚡",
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
        st.button(t["preset_crash"], on_click=cb_load_preset, args=("equity_crash",))
        st.button(t["preset_rally"], on_click=cb_load_preset, args=("upside_rally",))
        st.button(t["preset_sym"], on_click=cb_load_preset, args=("symmetric_smile",))
        st.button(t["preset_bs"], on_click=cb_load_preset, args=("near_bs",))

        st.divider()
        st.subheader(t["market_header"])
        st.number_input(t["inp_S0"], min_value=1.0, max_value=10000.0, step=5.0, format="%.2f", key="inp_S0")
        st.number_input(t["inp_K"], min_value=1.0, max_value=10000.0, step=5.0, format="%.2f", key="inp_K")
        st.slider(t["inp_T"], min_value=0.05, max_value=3.00, step=0.05, key="inp_T")
        st.slider(t["inp_r"], min_value=-2.0, max_value=15.0, step=0.25, key="inp_r_pct")
        st.slider(t["inp_q"], min_value=0.0, max_value=10.0, step=0.25, key="inp_q_pct")
        st.slider(t["inp_sigma"], min_value=2.0, max_value=80.0, step=1.0, key="inp_sigma_pct")

        st.divider()
        st.subheader(t["jump_header"])
        st.slider(t["inp_lam"], min_value=0.00, max_value=5.00, step=0.05, key="inp_lam")
        st.slider(t["inp_mu_j"], min_value=-0.35, max_value=0.35, step=0.01, key="inp_mu_j")
        st.slider(t["inp_sigma_j"], min_value=0.00, max_value=0.45, step=0.01, key="inp_sigma_j")

        st.divider()
        st.subheader(t["mc_header"])
        st.slider(t["inp_n_paths"], min_value=10000, max_value=200000, step=10000, key="inp_n_paths")
        st.number_input(t["inp_seed"], min_value=0, max_value=999999, step=1, key="inp_seed")

    S0 = float(st.session_state["inp_S0"])
    K = float(st.session_state["inp_K"])
    T = float(st.session_state["inp_T"])
    r = float(st.session_state["inp_r_pct"]) / 100.0
    q = float(st.session_state["inp_q_pct"]) / 100.0
    sigma = float(st.session_state["inp_sigma_pct"]) / 100.0
    lam = float(st.session_state["inp_lam"])
    mu_j = float(st.session_state["inp_mu_j"])
    sigma_j = float(st.session_state["inp_sigma_j"])
    n_paths = int(st.session_state["inp_n_paths"])
    seed = int(st.session_state["inp_seed"])

    # Friendly Input Validation
    if S0 <= 0.0 or K <= 0.0:
        st.error(t["err_positive_spot"])
        return
    if T <= 0.0:
        st.error(t["err_positive_T"])
        return
    if sigma <= 0.0:
        st.error(t["err_positive_sigma"])
        return
    if lam < 0.0 or sigma_j < 0.0:
        st.error(t["err_nonneg_jump"])
        return
    exp_arg = mu_j + 0.5 * sigma_j * sigma_j
    if exp_arg > 1.5:
        st.error(t["err_extreme_jump"].format(kappa=math.exp(exp_arg) - 1.0, exp_arg=exp_arg))
        return

    # -------------------------------------------------------------------------
    # Core Computations
    # -------------------------------------------------------------------------
    mom = merton_moments(sigma, lam, mu_j, sigma_j, T)
    bs_call = bs_price(S0, K, T, r, q, sigma, "call")
    bs_put = bs_price(S0, K, T, r, q, sigma, "put")

    call_detail = merton_series_price(
        S0, K, T, r, q, sigma, lam, mu_j, sigma_j, option_type="call", return_details=True
    )
    call_series = call_detail["price"]
    put_series = merton_series_price(
        S0, K, T, r, q, sigma, lam, mu_j, sigma_j, option_type="put", return_details=False
    )

    mc_res = merton_mc_price(S0, K, T, r, q, sigma, lam, mu_j, sigma_j, n_paths=n_paths, seed=seed)

    # -------------------------------------------------------------------------
    # Section 1: Analytic Series vs. Monte Carlo Pricing
    # -------------------------------------------------------------------------
    st.header(t["sec1_header"])
    st.markdown(
        t["sec1_desc"].format(terms=call_detail["terms_used"], m=n_paths, seed=seed)
    )

    diff_call = mc_res["call_price"] - call_series
    z_call = diff_call / mc_res["call_se"] if mc_res["call_se"] > 0.0 else 0.0
    diff_put = mc_res["put_price"] - put_series
    z_put = diff_put / mc_res["put_se"] if mc_res["put_se"] > 0.0 else 0.0

    m1, m2, m3, m4, m5, m6 = st.columns(6)
    m1.metric(t["metric_call_series"], f"{call_series:.4f}")
    m2.metric(t["metric_call_mc"], f"{mc_res['call_price']:.4f}", delta=f"±{1.96 * mc_res['call_se']:.4f} (95%)")
    m3.metric(t["metric_put_series"], f"{put_series:.4f}")
    m4.metric(t["metric_bs_call"], f"{bs_call:.4f}")
    m5.metric(t["metric_jump_prem"], f"{call_series - bs_call:+.4f}")
    m6.metric(t["metric_tot_vol"], f"{mom['total_ann_vol'] * 100.0:.2f}%")

    render_markdown_table(
        [t["tbl_metric"], t["tbl_series"], t["tbl_mc"], t["tbl_bs"], t["tbl_diff"]],
        [
            [
                t["lbl_call"],
                f"{call_series:.6f}",
                f"{mc_res['call_price']:.6f}",
                f"{bs_call:.6f}",
                f"{diff_call:+.6f} (z = {z_call:+.2f})",
            ],
            [
                t["lbl_put"],
                f"{put_series:.6f}",
                f"{mc_res['put_price']:.6f}",
                f"{bs_put:.6f}",
                f"{diff_put:+.6f} (z = {z_put:+.2f})",
            ],
            [
                t["lbl_call_se"],
                "—",
                f"±{mc_res['call_se']:.5f} / [{mc_res['call_price'] - 1.96 * mc_res['call_se']:.4f}, {mc_res['call_price'] + 1.96 * mc_res['call_se']:.4f}]",
                "—",
                "—",
            ],
            [
                t["lbl_put_se"],
                "—",
                f"±{mc_res['put_se']:.5f} / [{mc_res['put_price'] - 1.96 * mc_res['put_se']:.4f}, {mc_res['put_price'] + 1.96 * mc_res['put_se']:.4f}]",
                "—",
                "—",
            ],
            [
                t["lbl_terms"],
                f"{call_detail['terms_used']} terms",
                f"{mc_res['avg_jumps']:.4f} jumps/path",
                "1 term (n = 0)",
                "—",
            ],
        ],
        alignments=["left", "right", "right", "right", "right"],
    )

    st.caption(
        t["pricing_caption"].format(
            kappa=mom["kappa"],
            lamp=mom["lam_prime"],
            ej=mom["expected_jumps"],
            mcj=mc_res["avg_jumps"],
            skew=mom["skewness"],
            kurt=mom["excess_kurtosis"],
        )
    )

    fig_conv = plot_pricing_convergence(call_detail, mc_res, bs_call, use_zh_plot)
    st.pyplot(fig_conv)
    plt.close(fig_conv)

    st.divider()

    # -------------------------------------------------------------------------
    # Section 2: Sample Jump-Diffusion Paths & Terminal Log-Return Distribution
    # -------------------------------------------------------------------------
    st.header(t["sec2_header"])
    st.markdown(t["sec2_desc"])

    t_grid, paths, jump_mask = simulate_merton_paths(
        S0, T, r, q, sigma, lam, mu_j, sigma_j, n_paths=18, n_steps=160, seed=seed
    )
    fig_paths = plot_paths_and_density(
        t_grid,
        paths,
        jump_mask,
        K,
        T,
        r,
        q,
        sigma,
        lam,
        mu_j,
        sigma_j,
        mc_res["hist_log_ret"],
        use_zh_plot,
    )
    st.pyplot(fig_paths)
    plt.close(fig_paths)

    st.divider()

    # -------------------------------------------------------------------------
    # Section 3: Implied-Volatility Smile & Skew Flip Analysis
    # -------------------------------------------------------------------------
    st.header(t["sec3_header"])
    mu_flip_display = -mu_j if abs(mu_j) >= 0.02 else 0.12
    st.markdown(
        t["sec3_desc"].format(mu=mu_j, mu_flip=mu_flip_display, sig=sigma * 100.0)
    )

    strike_ratios = np.linspace(0.70, 1.30, 31)
    fig_smile, iv_curr = plot_iv_smile(S0, T, r, q, sigma, lam, mu_j, sigma_j, strike_ratios, use_zh_plot)
    st.pyplot(fig_smile)
    plt.close(fig_smile)

    # Compact table of key strikes across the smile
    key_ratios = [0.75, 0.85, 0.95, 1.00, 1.05, 1.15, 1.25]
    smile_rows = []
    for ratio in key_ratios:
        k_val = S0 * ratio
        c_k = merton_series_price(S0, k_val, T, r, q, sigma, lam, mu_j, sigma_j, "call")
        p_k = merton_series_price(S0, k_val, T, r, q, sigma, lam, mu_j, sigma_j, "put")
        iv_k = merton_implied_vol_at_strike(S0, k_val, T, r, q, sigma, lam, mu_j, sigma_j)
        iv_str = f"{iv_k * 100.0:.3f}%" if math.isfinite(iv_k) else "N/A"
        sp_str = f"{(iv_k - sigma) * 100.0:+.3f}" if math.isfinite(iv_k) else "N/A"
        smile_rows.append([
            f"{k_val:.2f}",
            f"{ratio:.2f}",
            f"{c_k:.4f}",
            f"{p_k:.4f}",
            iv_str,
            sp_str,
        ])

    render_markdown_table(
        [t["tbl_strike"], t["tbl_moneyness"], t["tbl_merton_call"], t["tbl_merton_put"], t["tbl_iv"], t["tbl_iv_spread"]],
        smile_rows,
        alignments=["right", "right", "right", "right", "right", "right"],
    )

    if lang == "zh" and not use_zh_plot:
        st.caption(t["cjk_font_fallback_note"])

    st.divider()

    # -------------------------------------------------------------------------
    # Section 4: Verification Panel (4 Required Checks)
    # -------------------------------------------------------------------------
    st.header(t["sec4_header"])
    st.markdown(t["verif_intro"])

    # Round 4 uniform summary panel: slot reserved at the top of this section,
    # filled at the end once every detailed check below has been computed.
    verification_panel_slot = st.empty()

    # --- Check 1: Analytic Series vs. Monte Carlo Agreement ---
    st.subheader(t["check1_title"])
    st.caption(t["check1_desc"])

    c1_rows = [
        [
            t["lbl_c1_call"].format(se=mc_res["call_se"]),
            f"{call_series:.6f}",
            f"{mc_res['call_price']:.6f}",
            f"{diff_call:+.6f} (|z| = {abs(z_call):.2f})",
            t["badge_pass"] if abs(z_call) <= 3.0 else t["badge_fail"],
        ],
        [
            t["lbl_c1_put"].format(se=mc_res["put_se"]),
            f"{put_series:.6f}",
            f"{mc_res['put_price']:.6f}",
            f"{diff_put:+.6f} (|z| = {abs(z_put):.2f})",
            t["badge_pass"] if abs(z_put) <= 3.0 else t["badge_fail"],
        ],
    ]
    render_markdown_table(
        [t["verif_check"], t["verif_ref"], t["verif_computed"], t["verif_error"], t["verif_status"]],
        c1_rows,
        alignments=["left", "right", "right", "right", "center"],
    )

    # --- Check 2: Price -> Black-Scholes as Jump Intensity -> 0 ---
    st.subheader(t["check2_title"])
    st.caption(t["check2_desc"].format(sig=sigma * 100.0))

    c_lam0 = merton_series_price(S0, K, T, r, q, sigma, 0.0, mu_j, sigma_j, "call")
    p_lam0 = merton_series_price(S0, K, T, r, q, sigma, 0.0, mu_j, sigma_j, "put")
    err_lam0_c = abs(c_lam0 - bs_call)
    err_lam0_p = abs(p_lam0 - bs_put)

    # Use effective jump parameters if both mu_j and sigma_j are zero so vanishing lambda shows non-trivial decay
    mu_decay = mu_j if (abs(mu_j) > 1e-6 or sigma_j > 1e-6) else -0.10
    sig_j_decay = sigma_j if (abs(mu_j) > 1e-6 or sigma_j > 1e-6) else 0.15

    lam_grid = [1e-6, 1e-4, 1e-2]
    decay_prices = [
        merton_series_price(S0, K, T, r, q, sigma, lv, mu_decay, sig_j_decay, "call")
        for lv in lam_grid
    ]
    decay_errs = [abs(pv - bs_call) for pv in decay_prices]
    monotone_ok = decay_errs[0] <= decay_errs[1] <= decay_errs[2] and decay_errs[0] < 1e-4

    c2_rows = [
        [
            t["lbl_c2_exact_call"],
            f"{bs_call:.10f}",
            f"{c_lam0:.10f}",
            f"{err_lam0_c:.2e}",
            t["badge_pass"] if err_lam0_c < 1e-12 else t["badge_fail"],
        ],
        [
            t["lbl_c2_exact_put"],
            f"{bs_put:.10f}",
            f"{p_lam0:.10f}",
            f"{err_lam0_p:.2e}",
            t["badge_pass"] if err_lam0_p < 1e-12 else t["badge_fail"],
        ],
    ]
    for lv, pv, ev in zip(lam_grid, decay_prices, decay_errs, strict=True):
        c2_rows.append([
            t["lbl_c2_lam_small"].format(lam=lv),
            f"{bs_call:.8f}",
            f"{pv:.8f}",
            f"{ev:.3e}",
            t["badge_pass"] if ev < max(1.0, S0) * lv * 2.0 + 1e-12 else t["badge_fail"],
        ])
    c2_rows.append([
        t["lbl_c2_monotone"],
        "Decreasing to 0",
        f"{decay_errs[0]:.2e} <= {decay_errs[1]:.2e} <= {decay_errs[2]:.2e}",
        f"Ratio = {decay_errs[2] / max(decay_errs[0], 1e-18):.1e}x",
        t["badge_pass"] if monotone_ok else t["badge_fail"],
    ])
    render_markdown_table(
        [t["verif_check"], t["verif_ref"], t["verif_computed"], t["verif_error"], t["verif_status"]],
        c2_rows,
        alignments=["left", "right", "right", "right", "center"],
    )

    # --- Check 3: Put-Call Parity ---
    st.subheader(t["check3_title"])
    st.caption(t["check3_desc"])

    parity_target = S0 * math.exp(-q * T) - K * math.exp(-r * T)
    parity_series = call_series - put_series
    err_parity_series = abs(parity_series - parity_target)

    parity_mc = mc_res["call_price"] - mc_res["put_price"]
    diff_parity_mc = parity_mc - parity_target
    z_parity_mc = diff_parity_mc / mc_res["parity_se"] if mc_res["parity_se"] > 0.0 else 0.0

    c3_rows = [
        [
            t["lbl_c3_series"],
            f"{parity_target:.10f}",
            f"{parity_series:.10f}",
            f"{err_parity_series:.2e}",
            t["badge_pass"] if err_parity_series < 1e-11 else t["badge_fail"],
        ],
        [
            t["lbl_c3_mc"].format(se=mc_res["parity_se"]),
            f"{parity_target:.6f}",
            f"{parity_mc:.6f}",
            f"{diff_parity_mc:+.6f} (|z| = {abs(z_parity_mc):.2f})",
            t["badge_pass"] if abs(z_parity_mc) <= 3.0 else t["badge_fail"],
        ],
    ]
    render_markdown_table(
        [t["verif_check"], t["verif_ref"], t["verif_computed"], t["verif_error"], t["verif_status"]],
        c3_rows,
        alignments=["left", "right", "right", "right", "center"],
    )

    # --- Check 4: Implied-Volatility Smile Skew Direction Flips with Mean Jump Sign ---
    st.subheader(t["check4_title"])

    fwd = S0 * math.exp((r - q) * T)
    k_low = fwd * math.exp(-0.15)
    k_high = fwd * math.exp(0.15)

    # Ensure non-degenerate jump parameters so the sign-flip test is always well-posed
    lam_test = lam if lam >= 0.05 else 0.75
    min_mu_for_sign = max(0.08, 0.6 * sigma_j * sigma_j + 0.04)
    mu_mag = abs(mu_j) if abs(mu_j) >= min_mu_for_sign else max(0.12, min_mu_for_sign)

    st.caption(
        t["check4_desc"].format(kl=k_low, kh=k_high, lam_t=lam_test, mu_t=mu_mag)
    )

    iv_neg_lo = merton_implied_vol_at_strike(S0, k_low, T, r, q, sigma, lam_test, -mu_mag, sigma_j)
    iv_neg_hi = merton_implied_vol_at_strike(S0, k_high, T, r, q, sigma, lam_test, -mu_mag, sigma_j)
    skew_neg = iv_neg_hi - iv_neg_lo

    iv_pos_lo = merton_implied_vol_at_strike(S0, k_low, T, r, q, sigma, lam_test, +mu_mag, sigma_j)
    iv_pos_hi = merton_implied_vol_at_strike(S0, k_high, T, r, q, sigma, lam_test, +mu_mag, sigma_j)
    skew_pos = iv_pos_hi - iv_pos_lo

    flip_ok = math.isfinite(skew_neg) and math.isfinite(skew_pos) and (skew_neg < 0.0) and (skew_pos > 0.0)

    c4_rows = [
        [
            t["lbl_c4_neg"].format(mu=-mu_mag),
            "< 0.00 pp",
            f"{skew_neg * 100.0:+.3f} pp (hi={iv_neg_hi * 100.0:.2f}%, lo={iv_neg_lo * 100.0:.2f}%)",
            f"Sign = {'-' if skew_neg < 0 else '+'}",
            t["badge_pass"] if skew_neg < 0.0 else t["badge_fail"],
        ],
        [
            t["lbl_c4_pos"].format(mu=+mu_mag),
            "> 0.00 pp",
            f"{skew_pos * 100.0:+.3f} pp (hi={iv_pos_hi * 100.0:.2f}%, lo={iv_pos_lo * 100.0:.2f}%)",
            f"Sign = {'+' if skew_pos > 0 else '-'}",
            t["badge_pass"] if skew_pos > 0.0 else t["badge_fail"],
        ],
        [
            t["lbl_c4_flip"],
            "Opposite Signs",
            f"ΔSkew = {(skew_pos - skew_neg) * 100.0:+.3f} pp",
            f"Product = {(skew_neg * skew_pos) * 1e4:+.2f} pp²",
            t["badge_pass"] if flip_ok else t["badge_fail"],
        ],
    ]
    render_markdown_table(
        [t["verif_check"], t["verif_ref"], t["verif_computed"], t["verif_error"], t["verif_status"]],
        c4_rows,
        alignments=["left", "right", "right", "right", "center"],
    )


    # --- Round 4 uniform summary panel (rendered in the slot at the top) ---
    with verification_panel_slot.container():
        render_verification_panel(
            [
                VerificationCheck(
                    name_en="Poisson series vs Monte Carlo within SE",
                    name_zh="\u6cca\u677e\u7ea7\u6570\u89e3\u4e0e\u8499\u7279\u5361\u6d1b\u8bef\u5dee\u5728\u6807\u51c6\u8bef\u5185",
                    passed=bool(abs(z_call) <= 3.0 and abs(z_put) <= 3.0),
                    expected=float(call_series),
                    actual=float(mc_res["call_price"]),
                    tolerance=f"3 SE ({3.0 * mc_res['call_se']:.4f})",
                    detail_en=(
                        f"call shown (|z| = {abs(z_call):.2f}); "
                        f"put diff {diff_put:+.4f} (|z| = {abs(z_put):.2f})"
                    ),
                    detail_zh=(
                        f"\u663e\u793a\u770b\u6da8\uff08|z| = {abs(z_call):.2f}\uff09\uff1b"
                        f"\u770b\u8dcc\u5dee {diff_put:+.4f}\uff08|z| = {abs(z_put):.2f}\uff09"
                    ),
                ),
                VerificationCheck(
                    name_en="Black\u2013Scholes limit (\u03bb \u2192 0)",
                    name_zh="\u96f6\u8df3\u8dc3\u5f3a\u5ea6\u6781\u9650\uff08\u03bb \u2192 0 \u6536\u655b\u81f3 Black\u2013Scholes\uff09",
                    passed=bool(
                        err_lam0_c < 1e-12
                        and err_lam0_p < 1e-12
                        and all(
                            ev < max(1.0, S0) * lv * 2.0 + 1e-12
                            for lv, ev in zip(lam_grid, decay_errs, strict=True)
                        )
                        and monotone_ok
                    ),
                    expected=float(bs_call),
                    actual=float(c_lam0),
                    tolerance=1e-12,
                    detail_en=(
                        f"call at \u03bb=0; put err {err_lam0_p:.2e}, "
                        f"decay errs {decay_errs[0]:.2e} \u2192 {decay_errs[-1]:.2e}"
                    ),
                    detail_zh=(
                        f"\u03bb=0 \u770b\u6da8\uff1b\u770b\u8dcc\u8bef\u5dee {err_lam0_p:.2e}\uff0c"
                        f"\u8870\u51cf\u8bef\u5dee {decay_errs[0]:.2e} \u2192 {decay_errs[-1]:.2e}"
                    ),
                ),
                VerificationCheck(
                    name_en="Put\u2013call parity",
                    name_zh="\u770b\u6da8\u2013\u770b\u8dcc\u5e73\u4ef7\u68c0\u9a8c",
                    passed=bool(
                        err_parity_series < 1e-11 and abs(z_parity_mc) <= 3.0
                    ),
                    expected=float(parity_target),
                    actual=float(parity_series),
                    tolerance=1e-11,
                    detail_en=(
                        f"series parity; MC parity diff {diff_parity_mc:+.4f} "
                        f"(|z| = {abs(z_parity_mc):.2f}, 3 SE)"
                    ),
                    detail_zh=(
                        f"\u7ea7\u6570\u5e73\u4ef7\uff1bMC \u5e73\u4ef7\u5dee {diff_parity_mc:+.4f}"
                        f"\uff08|z| = {abs(z_parity_mc):.2f}\uff0c3 SE\uff09"
                    ),
                ),
                VerificationCheck(
                    name_en="IV smile skew flips with mean jump sign",
                    name_zh="\u9690\u542b\u6ce2\u52a8\u7387\u504f\u659c\u65b9\u5411\u968f\u8df3\u8dc3\u5747\u503c\u7b26\u53f7\u7ffb\u8f6c",
                    passed=bool(skew_neg < 0.0 and skew_pos > 0.0 and flip_ok),
                    expected="skew(\u03bc<0) < 0 < skew(\u03bc>0)",
                    actual=(
                        f"{skew_neg * 100.0:+.3f} pp / {skew_pos * 100.0:+.3f} pp"
                    ),
                    tolerance="sign only",
                    detail_en=f"\u0394skew {(skew_pos - skew_neg) * 100.0:+.3f} pp",
                    detail_zh=f"\u0394\u504f\u659c {(skew_pos - skew_neg) * 100.0:+.3f} pp",
                ),
            ],
            lang=lang,
            show_heading=False,
        )


if __name__ == "__main__":
    run_with_state_persistence(main, "lab20", PERSISTED_PARAMS)
