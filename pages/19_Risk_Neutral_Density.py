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
    'inp_T': NO_DEFAULT,
    'inp_r_pct': NO_DEFAULT,
    'inp_alpha': NO_DEFAULT,
    'inp_beta': NO_DEFAULT,
    'inp_rho': NO_DEFAULT,
    'inp_nu': NO_DEFAULT,
    'inp_noise_bps': NO_DEFAULT,
    'inp_k_low_pct': NO_DEFAULT,
    'inp_k_high_pct': NO_DEFAULT,
    'lab_o_initialized': NO_DEFAULT,
}
from mc_lab.stats_helpers import norm_cdf as norm_cdf_scalar  # noqa: E402
from mc_lab.stats_helpers import norm_cdf_array  # noqa: E402

# =============================================================================
# 1. Mathematical Core: Black-Scholes, SABR Smile, Pure-NumPy SVI Smoothing
#    & Breeden-Litzenberger Risk-Neutral Density Extraction
# =============================================================================

SQRT_2 = math.sqrt(2.0)
SQRT_2PI = math.sqrt(2.0 * math.pi)
DEFAULT_SEED = 42

PRESETS = {
    "equity_skew": {
        "S0": 100.0,
        "T": 1.0,
        "r_pct": 4.5,
        "alpha": 0.22,
        "beta": 0.80,
        "rho": -0.60,
        "nu": 0.45,
        "noise_bps": 0.0,
    },
    "symmetric_smile": {
        "S0": 100.0,
        "T": 1.0,
        "r_pct": 4.5,
        "alpha": 0.20,
        "beta": 1.00,
        "rho": 0.00,
        "nu": 0.55,
        "noise_bps": 0.0,
    },
    "flat_lognormal": {
        "S0": 100.0,
        "T": 1.0,
        "r_pct": 4.5,
        "alpha": 0.20,
        "beta": 1.00,
        "rho": 0.00,
        "nu": 0.01,
        "noise_bps": 0.0,
    },
    "noisy_market": {
        "S0": 100.0,
        "T": 1.0,
        "r_pct": 4.5,
        "alpha": 0.22,
        "beta": 0.85,
        "rho": -0.55,
        "nu": 0.45,
        "noise_bps": 15.0,
    },
}


def bs_call_price(S0, K, T, r, sigma):
    """Black-Scholes European Call price supporting scalar or NumPy array K and sigma."""
    is_scalar = np.ndim(K) == 0 and np.ndim(sigma) == 0
    k_arr = np.asarray(K, dtype=np.float64)
    s_arr = np.asarray(sigma, dtype=np.float64)
    if is_scalar:
        k_arr = np.array([float(K)], dtype=np.float64)
        s_arr = np.array([float(sigma)], dtype=np.float64)

    disc = math.exp(-r * T)
    if T <= 0.0:
        out = np.maximum(S0 - k_arr, 0.0)
        return float(out[0]) if is_scalar else out

    sqrt_t = math.sqrt(T)
    vol_st = np.maximum(s_arr * sqrt_t, 1e-12)
    k_safe = np.maximum(k_arr, 1e-12)
    d1 = (np.log(S0 / k_safe) + (r + 0.5 * s_arr * s_arr) * T) / vol_st
    d2 = d1 - vol_st
    out = S0 * norm_cdf_array(d1) - k_arr * disc * norm_cdf_array(d2)
    out = np.maximum(out, np.maximum(S0 - k_arr * disc, 0.0))
    return float(out[0]) if is_scalar else out


def bs_put_price(S0, K, T, r, sigma):
    """Black-Scholes European Put price supporting scalar or NumPy array K and sigma."""
    is_scalar = np.ndim(K) == 0 and np.ndim(sigma) == 0
    k_arr = np.asarray(K, dtype=np.float64)
    s_arr = np.asarray(sigma, dtype=np.float64)
    if is_scalar:
        k_arr = np.array([float(K)], dtype=np.float64)
        s_arr = np.array([float(sigma)], dtype=np.float64)

    disc = math.exp(-r * T)
    if T <= 0.0:
        out = np.maximum(k_arr - S0, 0.0)
        return float(out[0]) if is_scalar else out

    sqrt_t = math.sqrt(T)
    vol_st = np.maximum(s_arr * sqrt_t, 1e-12)
    k_safe = np.maximum(k_arr, 1e-12)
    d1 = (np.log(S0 / k_safe) + (r + 0.5 * s_arr * s_arr) * T) / vol_st
    d2 = d1 - vol_st
    out = k_arr * disc * norm_cdf_array(-d2) - S0 * norm_cdf_array(-d1)
    out = np.maximum(out, np.maximum(k_arr * disc - S0, 0.0))
    return float(out[0]) if is_scalar else out


def sabr_hagan_iv(F, K, T, alpha, beta, rho, nu):
    """
    Hagan et al. (2002) lognormal SABR implied volatility approximation.
    Accepts scalar or NumPy array K > 0.
    """
    is_scalar = np.ndim(K) == 0
    k_arr = np.array([float(K)], dtype=np.float64) if is_scalar else np.asarray(K, dtype=np.float64)
    f_val = float(F)
    one_m_b = 1.0 - float(beta)

    # Scale alpha so beta != 1 keeps ATM volatility intuitive (alpha_eff = alpha * F^(1-beta))
    alpha_eff = float(alpha) * (f_val ** one_m_b)

    fk = np.maximum(f_val * k_arr, 1e-16)
    fk_pow = fk ** (0.5 * one_m_b)
    log_fk = np.log(f_val / np.maximum(k_arr, 1e-16))
    log_fk2 = log_fk * log_fk
    log_fk4 = log_fk2 * log_fk2

    denom_base = fk_pow * (
        1.0 + (one_m_b * one_m_b / 24.0) * log_fk2 + (one_m_b ** 4 / 1920.0) * log_fk4
    )

    # z / x(z) factor with smooth Taylor expansion near ATM or nu -> 0
    z = (float(nu) / max(alpha_eff, 1e-12)) * fk_pow * log_fk
    small_z = np.abs(z) < 1e-5
    z_safe = np.where(small_z, 1.0, z)
    disc_rad = np.sqrt(np.maximum(1.0 - 2.0 * float(rho) * z_safe + z_safe * z_safe, 1e-16))
    x_z = np.log(np.maximum((disc_rad + z_safe - float(rho)) / (1.0 - float(rho)), 1e-16))
    z_over_x = np.where(
        small_z,
        1.0 - 0.5 * float(rho) * z + ((2.0 - 3.0 * float(rho) * float(rho)) / 12.0) * z * z,
        z_safe / np.where(np.abs(x_z) < 1e-14, 1.0, x_z),
    )

    # Time correction factor
    c1 = (one_m_b * one_m_b / 24.0) * (alpha_eff * alpha_eff) / (fk ** one_m_b)
    c2 = 0.25 * (float(rho) * float(beta) * float(nu) * alpha_eff) / fk_pow
    c3 = ((2.0 - 3.0 * float(rho) * float(rho)) / 24.0) * float(nu) * float(nu)
    time_corr = 1.0 + (c1 + c2 + c3) * float(T)

    iv = (alpha_eff / denom_base) * z_over_x * time_corr
    iv = np.maximum(iv, 1e-4)
    return float(iv[0]) if is_scalar else iv


def eval_svi_total_variance(k, a, b, rho_s, m, s):
    """Raw SVI total implied variance w(k) = a + b * (rho_s*(k - m) + sqrt((k - m)^2 + s^2))."""
    km = np.asarray(k, dtype=np.float64) - float(m)
    return float(a) + float(b) * (float(rho_s) * km + np.sqrt(km * km + float(s) * float(s)))


def fit_svi_smile(strikes, obs_ivs, F, T):
    """
    Fit a smooth 5-parameter SVI total-variance smile to observed implied volatilities
    using pure-NumPy variable projection (no SciPy):
      - For any (m, s), w(k) = c0 + c1*(k - m) + c2*sqrt((k - m)^2 + s^2) is linear in (c0, c1, c2).
      - Search over (m, s) on a 2D grid + coordinate refinement enforcing |rho_s| < 0.999 and b > 0.
    """
    k_arr = np.log(np.asarray(strikes, dtype=np.float64) / float(F))
    w_obs = (np.asarray(obs_ivs, dtype=np.float64) ** 2) * float(T)
    n_pts = len(k_arr)

    def solve_linear_for_ms(m_val, s_val):
        km = k_arr - m_val
        rad = np.sqrt(km * km + s_val * s_val)
        design = np.column_stack([np.ones(n_pts, dtype=np.float64), km, rad])
        c, _, _, _ = np.linalg.lstsq(design, w_obs, rcond=None)
        a_v, c1, b_v = float(c[0]), float(c[1]), float(c[2])
        if b_v <= 1e-10:
            return None
        rho_v = c1 / b_v
        if abs(rho_v) >= 0.995:
            return None
        w_hat = design @ c
        if float(np.min(w_hat)) <= 1e-8:
            return None
        # Check wing non-negativity at extreme k
        if a_v + b_v * s_val * math.sqrt(1.0 - rho_v * rho_v) <= 1e-8:
            return None
        sse = float(np.sum((w_hat - w_obs) ** 2))
        return sse, a_v, b_v, rho_v, m_val, s_val

    best = None
    m_grid = np.linspace(-0.45, 0.45, 19)
    s_grid = np.geomspace(0.05, 1.20, 18)

    for m_v in m_grid:
        for s_v in s_grid:
            res = solve_linear_for_ms(float(m_v), float(s_v))
            if res is not None and (best is None or res[0] < best[0]):
                best = res

    # Fallback flat variance if extreme inputs prevent valid SVI
    if best is None:
        w_mean = max(1e-6, float(np.mean(w_obs)))
        return {
            "a": w_mean,
            "b": 1e-6,
            "rho_s": 0.0,
            "m": 0.0,
            "s": 0.25,
            "rmse_iv": float(np.sqrt(np.mean((np.sqrt(w_mean / T) - obs_ivs) ** 2))),
        }

    # Local coordinate refinement around best (m, s)
    step_m = 0.05
    step_s = 0.08
    for _ in range(18):
        improved = False
        _, _, _, _, bm, bs = best
        for dm, ds in [
            (step_m, 0.0),
            (-step_m, 0.0),
            (0.0, step_s),
            (0.0, -step_s),
            (step_m, step_s),
            (-step_m, -step_s),
            (step_m, -step_s),
            (-step_m, step_s),
        ]:
            cand_s = bs + ds
            if cand_s <= 0.01 or cand_s > 3.0:
                continue
            res = solve_linear_for_ms(bm + dm, cand_s)
            if res is not None and res[0] < best[0]:
                best = res
                improved = True
        if not improved:
            step_m *= 0.5
            step_s *= 0.5
            if step_m < 1e-5 and step_s < 1e-5:
                break

    _, a_opt, b_opt, rho_opt, m_opt, s_opt = best
    w_fit = eval_svi_total_variance(k_arr, a_opt, b_opt, rho_opt, m_opt, s_opt)
    iv_fit = np.sqrt(np.maximum(w_fit, 1e-10) / float(T))
    rmse_iv = float(np.sqrt(np.mean((iv_fit - obs_ivs) ** 2)))

    return {
        "a": float(a_opt),
        "b": float(b_opt),
        "rho_s": float(rho_opt),
        "m": float(m_opt),
        "s": float(s_opt),
        "rmse_iv": rmse_iv,
    }


def extract_breeden_litzenberger_rnd(S0, T, r, svi_params, sigma_atm, n_grid=600):
    """
    Extract the risk-neutral density q(K) and CDF F_Q(K) via Breeden-Litzenberger (1978):
        F_Q(K) = 1 + exp(r*T) * dC/dK
        q(K)   = exp(r*T) * d2C/dK2

    Uses a dense uniform strike grid spanning [K_min, K_max] covering >= 5.5 standard
    deviations on both sides of the forward price F = S0 * exp(r*T).
    """
    F = float(S0) * math.exp(float(r) * float(T))
    std_log = max(0.05, float(sigma_atm) * math.sqrt(float(T)))
    k_min = max(1e-3, F * math.exp(-5.5 * std_log))
    k_max = F * math.exp(5.5 * std_log)

    K_grid = np.linspace(k_min, k_max, int(n_grid))
    dK = float(K_grid[1] - K_grid[0])

    # Evaluate smooth SVI implied volatility and Black-Scholes call prices on K_grid
    log_mny = np.log(K_grid / F)
    w_grid = eval_svi_total_variance(
        log_mny,
        svi_params["a"],
        svi_params["b"],
        svi_params["rho_s"],
        svi_params["m"],
        svi_params["s"],
    )
    iv_grid = np.sqrt(np.maximum(w_grid, 1e-10) / float(T))
    C_grid = bs_call_price(S0, K_grid, T, r, iv_grid)

    # Central finite differences for dC/dK and d2C/dK2
    disc_inv = math.exp(float(r) * float(T))
    dC_dK = np.gradient(C_grid, dK)
    d2C_dK2 = np.zeros_like(C_grid)
    d2C_dK2[1:-1] = (C_grid[2:] - 2.0 * C_grid[1:-1] + C_grid[:-2]) / (dK * dK)
    d2C_dK2[0] = d2C_dK2[1]
    d2C_dK2[-1] = d2C_dK2[-2]

    cdf_raw = np.clip(1.0 + disc_inv * dC_dK, 0.0, 1.0)
    pdf_raw = disc_inv * d2C_dK2
    min_pdf = float(np.min(pdf_raw))
    has_butterfly_arb = min_pdf < -1e-6

    # Clean non-negative density for moment / repricing integrals
    pdf = np.maximum(pdf_raw, 0.0)
    integral_q = float(np.trapezoid(pdf, K_grid))
    mean_q = float(np.trapezoid(K_grid * pdf, K_grid))
    var_q = float(np.trapezoid(((K_grid - mean_q) ** 2) * pdf, K_grid))
    std_q = math.sqrt(max(var_q, 1e-16))
    skew_q = float(np.trapezoid((((K_grid - mean_q) / std_q) ** 3) * pdf, K_grid))
    kurt_q = float(np.trapezoid((((K_grid - mean_q) / std_q) ** 4) * pdf, K_grid))

    # Cumulative integral CDF from pdf for smooth monotonic CDF display
    cdf_int = np.zeros_like(K_grid)
    cdf_int[1:] = np.cumsum(0.5 * (pdf[:-1] + pdf[1:]) * dK)

    # Lognormal (flat Black-Scholes at sigma_atm) reference density
    mu_ln = math.log(F) - 0.5 * sigma_atm * sigma_atm * T
    pdf_bs = np.exp(-0.5 * ((np.log(K_grid) - mu_ln) / std_log) ** 2) / (K_grid * std_log * SQRT_2PI)

    return {
        "F": F,
        "K_grid": K_grid,
        "dK": dK,
        "iv_grid": iv_grid,
        "C_grid": C_grid,
        "pdf_raw": pdf_raw,
        "pdf": pdf,
        "pdf_bs": pdf_bs,
        "cdf_deriv": cdf_raw,
        "cdf_int": cdf_int,
        "min_pdf": min_pdf,
        "has_butterfly_arb": has_butterfly_arb,
        "integral": integral_q,
        "mean": mean_q,
        "std": std_q,
        "skew": skew_q,
        "kurt": kurt_q,
    }


def reprice_options_from_rnd(strikes, rnd, T, r):
    """Reprice European Calls and Puts at given strikes by integrating against extracted q(K)."""
    K_grid = rnd["K_grid"]
    pdf = rnd["pdf"]
    disc = math.exp(-float(r) * float(T))

    k_arr = np.asarray(strikes, dtype=np.float64)
    calls = np.empty(len(k_arr), dtype=np.float64)
    puts = np.empty(len(k_arr), dtype=np.float64)

    for idx, k_val in enumerate(k_arr):
        calls[idx] = disc * float(np.trapezoid(np.maximum(K_grid - k_val, 0.0) * pdf, K_grid))
        puts[idx] = disc * float(np.trapezoid(np.maximum(k_val - K_grid, 0.0) * pdf, K_grid))

    return calls, puts


# =============================================================================
# 2. Bilingual Copy Dictionary (English & Simplified Chinese — Strictly Symmetric)
# =============================================================================

TEXT = {
    "en": {
        "page_title": "#19 · Risk-Neutral Density",
        "title": "#19 · Risk-Neutral Density",
        "subtitle": (
            "Generate a SABR-style implied-volatility smile, smooth observed call prices with a pure-NumPy "
            "SVI parametric fit, extract the risk-neutral probability density and CDF via Breeden-Litzenberger, "
            "inspect tail probabilities, and audit four live verification checks."
        ),
        "lang_label": "Language / 语言",
        "intro_expander": "Plain-Language Guide: What Is Breeden-Litzenberger Risk-Neutral Density?",
        "intro_body": (
            "Option prices across strikes encode the market's collective probability distribution for where the "
            "stock price $S_T$ will finish at expiration—known as the **Risk-Neutral Density (RND)** $q(K)$.\n\n"
            "**Breeden & Litzenberger (1978)** proved a remarkable relationship: differentiating European call prices "
            "twice with respect to strike $K$ recovers the exact probability density:\n\n"
            "$$F_{\\mathbb{Q}}(K) = \\mathbb{P}^{\\mathbb{Q}}(S_T \\le K) = 1 + e^{rT}\\frac{\\partial C(K)}{\\partial K}, "
            "\\qquad q(K) = e^{rT}\\frac{\\partial^2 C(K)}{\\partial K^2}$$\n\n"
            "In practice, differentiating noisy discrete market quotes directly magnifies tiny bid-ask errors. "
            "So quant desks first fit a smooth **parametric volatility smile** (here, **SVI** fitted via pure-NumPy "
            "variable projection to **SABR**-generated call quotes), then apply Breeden-Litzenberger on a dense strike grid. "
            "Negative skew ($\\rho < 0$) creates a **fatter left tail** (crash risk), while higher vol-of-vol ($\\nu$) "
            "thickens **both tails** compared with a flat Black-Scholes lognormal bell curve."
        ),
        "sidebar_header": "SABR Smile & Tail Controls",
        "presets_label": "Quick Smile Regime Presets",
        "preset_skew": "Equity Skew (Fat Left Tail)",
        "preset_sym": "Symmetric Smile (Fat Both Tails)",
        "preset_flat": "Flat Black-Scholes (Lognormal)",
        "preset_noisy": "Noisy Market Quotes (Seed 42)",
        "market_header": "Market Parameters",
        "inp_S0": "Spot Price (S₀)",
        "inp_T": "Time to Maturity T (years)",
        "inp_r": "Risk-Free Rate r (%)",
        "sabr_header": "SABR Parametric Smile Controls",
        "inp_alpha": "ATM Vol Level α",
        "inp_beta": "CEV Backbone β",
        "inp_rho": "Skew Correlation ρ",
        "inp_nu": "Vol-of-Vol ν (Smile Curvature)",
        "inp_noise": "Quote IV Noise (bps, Seed 42)",
        "tail_header": "Tail Probability Thresholds",
        "inp_k_low": "Left-Tail Threshold (% of F)",
        "inp_k_high": "Right-Tail Threshold (% of F)",
        "err_positive": "Spot (S₀), maturity (T), and SABR α must be strictly positive.",
        "err_rho": "SABR correlation ρ must lie strictly inside (-1, 1).",
        "sec1_header": "1. SABR Market Smile & Pure-NumPy SVI Smoothing Fit",
        "sec1_desc": (
            "Generates 15 discrete market call quotes from the SABR smile (optionally perturbed with seed-42 noise), "
            "fits a smooth 5-parameter SVI total-variance curve via pure-NumPy least squares, and prepares the call curve for differentiation."
        ),
        "metric_fwd": "Forward Price F = S₀e^(rT)",
        "metric_atm_iv": "ATM Implied Vol",
        "metric_svi_rmse": "SVI Fit RMSE (bps)",
        "metric_skew": "RND Skewness",
        "metric_kurt": "RND Excess Kurtosis",
        "metric_arb": "Butterfly Arbitrage",
        "arb_none": "None (q >= 0)",
        "arb_detected": "Minor Neg. Density",
        "svi_caption": (
            "Fitted SVI Parameters: a = {a:.5f}, b = {b:.5f}, ρ_SVI = {rho:+.4f}, m = {m:+.4f}, s = {s:.4f} | "
            "Forward F = {F:.2f} | Extracted RND Mean = {mean:.2f}, Std = {std:.2f}"
        ),
        "sec2_header": "2. Extracted Risk-Neutral Density, CDF & Tail Probabilities",
        "sec2_desc": (
            "Left: Breeden-Litzenberger risk-neutral PDF $q(K)$ compared against a flat Black-Scholes lognormal density "
            "at $\\sigma_{\\text{ATM}}$, with shaded left and right tail regions. "
            "Right: Implied risk-neutral CDF $F_{\\mathbb{Q}}(K)$ comparing derivative vs. integrated density."
        ),
        "tail_sub": "Implied Tail Probabilities (Smile RND vs. Flat Black-Scholes Lognormal)",
        "tail_col_event": "Terminal Spot Event",
        "tail_col_rnd": "Smile RND Probability",
        "tail_col_bs": "Flat BS Lognormal Prob",
        "tail_col_diff": "Smile − BS Difference",
        "lbl_tail_left": "Left Tail: P(S_T <= {kl:.2f}) ({lp}% of F)",
        "lbl_tail_mid": "Center Range: P({kl:.2f} < S_T < {kh:.2f})",
        "lbl_tail_right": "Right Tail: P(S_T >= {kh:.2f}) ({hp}% of F)",
        "sec3_header": "3. Verification Panel — Reference Values & Error Checks",
        "verif_intro": (
            "This panel automatically audits four core Breeden-Litzenberger identities: "
            "(1) extracted density integrates to 1, "
            "(2) density mean matches the forward price F = S₀e^(rT), "
            "(3) repricing the 15 input calls from the extracted density reproduces them within tolerance, and "
            "(4) exact Put-Call Parity consistency."
        ),
        "badge_pass": "PASS",
        "badge_fail": "CHECK / FAIL",
        "verif_metric": "Verification Check",
        "verif_ref": "Reference / Target",
        "verif_computed": "Computed Value",
        "verif_error": "Absolute Error",
        "verif_status": "Status",
        "check1_title": "Check 1 — Density Integrates to 1 (∫ q(K) dK = 1)",
        "check1_desc": "Verifies total probability mass of the extracted risk-neutral density over the strike grid.",
        "lbl_c1_int": "Integral ∫ q(K) dK (600-point trapezoid)",
        "lbl_c1_cdf_end": "Cumulative CDF F_Q(K_max) at Upper Grid Edge",
        "check2_title": "Check 2 — Density Mean Matches the Forward Price (E_Q[S_T] = F)",
        "check2_desc": "Under the risk-neutral measure, the expected terminal stock price must equal the forward price F = S₀·exp(rT).",
        "lbl_c2_mean": "Density Mean ∫ K·q(K) dK vs. Forward F = S₀e^(rT)",
        "lbl_c2_rel": "Relative Forward Mean Error |Mean − F| / F",
        "check3_title": "Check 3 — Repricing Input Calls from Extracted Density",
        "check3_desc": (
            "Integrates discounted call payoffs e^(-rT) ∫ max(S − K_i, 0) q(S) dS at all 15 input strikes "
            "and compares against both the smoothed SVI call prices and the raw SABR input call prices."
        ),
        "lbl_c3_svi_max": "Max Repricing Error vs. Smoothed SVI Calls (15 strikes)",
        "lbl_c3_svi_rmse": "RMSE Repricing Error vs. Smoothed SVI Calls",
        "lbl_c3_raw_max": "Max Repricing Error vs. Input Market Calls (15 strikes)",
        "check4_title": "Check 4 — Put-Call Parity Consistency (C − P = S₀ − K·e^(-rT))",
        "check4_desc": (
            "Verifies Put-Call Parity across all 15 input strikes for both density-repriced Calls & Puts "
            "and Black-Scholes Calls & Puts evaluated on the fitted SVI smile."
        ),
        "lbl_c4_rnd_pcp": "Max Put-Call Parity Error (Density-Repriced Calls & Puts)",
        "lbl_c4_bs_pcp": "Max Put-Call Parity Error (Fitted-Smile BS Calls & Puts)",
        "reprice_expander": "Inspect All 15 Input Strikes: Observed vs. Density-Repriced Calls & Puts",
        "col_k": "Strike K",
        "col_iv_in": "Input IV (%)",
        "col_iv_fit": "SVI IV (%)",
        "col_c_in": "Input Call",
        "col_c_rep": "RND Call",
        "col_c_err": "|Call Err|",
        "col_p_rep": "RND Put",
        "col_pcp_err": "|PCP Err|",
        "cjk_font_fallback_note": "Note: Plot axes use English/symbolic labels because no CJK font was detected on this system.",
    },
    "zh": {
        "page_title": "#19 · 风险中性密度提取",
        "title": "#19 · 风险中性密度提取",
        "subtitle": (
            "由 SABR 参数化波动率微笑生成市场看涨期权报价，使用纯 NumPy SVI 平滑拟合微笑曲线，"
            "基于 Breeden-Litzenberger 二阶导数公式提取风险中性概率密度与累积分布函数，分析尾部概率并实时核验四项校验。"
        ),
        "lang_label": "Language / 语言",
        "intro_expander": "通俗导读：什么是 Breeden-Litzenberger 风险中性概率密度？",
        "intro_body": (
            "同一到期日下不同行权价的期权价格，隐含了市场对到期股价 $S_T$ 分布的集体共识，即**风险中性概率密度（RND）** $q(K)$。\n\n"
            "**Breeden & Litzenberger (1978)** 证明：将欧式看涨期权价格对行权价 $K$ 求一阶与二阶偏导，即可精确反推出风险中性累积分布与概率密度：\n\n"
            "$$F_{\\mathbb{Q}}(K) = \\mathbb{P}^{\\mathbb{Q}}(S_T \\le K) = 1 + e^{rT}\\frac{\\partial C(K)}{\\partial K}, "
            "\\qquad q(K) = e^{rT}\\frac{\\partial^2 C(K)}{\\partial K^2}$$\n\n"
            "在实务中，直接对离散且带噪声的市场报价求二阶差分会急剧放大误差。因此交易台通常先用平滑的**参数化波动率微笑**"
            "（本实验采用纯 NumPy 变量投影法拟合 **SVI** 曲线）平滑 **SABR** 报价，再在加密行权价网格上应用 Breeden-Litzenberger 公式。"
            "负偏斜（$\\rho < 0$）会产生**更厚的左尾（暴跌风险）**，而更高的波动率的波动率（$\\nu$）会同时加厚**双侧尾部**。"
        ),
        "sidebar_header": "SABR 微笑与尾部概率设置",
        "presets_label": "一键载入微笑形态预设",
        "preset_skew": "股票负偏斜（厚左尾）",
        "preset_sym": "对称微笑（双侧厚尾）",
        "preset_flat": "平坦 Black-Scholes（对数正态）",
        "preset_noisy": "带噪声市场报价（Seed 42）",
        "market_header": "市场基础参数",
        "inp_S0": "标的现价 (S₀)",
        "inp_T": "到期时间 T（年）",
        "inp_r": "无风险利率 r (%)",
        "sabr_header": "SABR 参数化微笑控制",
        "inp_alpha": "平值波动率水平 α",
        "inp_beta": "CEV 骨架指数 β",
        "inp_rho": "偏斜相关系数 ρ",
        "inp_nu": "波动率的波动率 ν（微笑曲率）",
        "inp_noise": "报价 IV 噪声（bps，Seed 42）",
        "tail_header": "尾部概率阈值设置",
        "inp_k_low": "左尾阈值（占远期价 F %）",
        "inp_k_high": "右尾阈值（占远期价 F %）",
        "err_positive": "标的现价 (S₀)、到期时间 (T) 与 SABR 参数 α 必须严格大于 0。",
        "err_rho": "SABR 相关系数 ρ 必须严格位于 (-1, 1) 区间内。",
        "sec1_header": "1. SABR 市场微笑与纯 NumPy SVI 平滑拟合",
        "sec1_desc": "由 SABR 微笑生成 15 个离散行权价看涨报价（可选叠加 seed=42 噪声），以纯 NumPy 最小二乘拟合平滑的 5 参数 SVI 总方差曲线。",
        "metric_fwd": "远期价格 F = S₀e^(rT)",
        "metric_atm_iv": "平值隐含波动率",
        "metric_svi_rmse": "SVI 拟合 RMSE (bps)",
        "metric_skew": "RND 偏度 (Skewness)",
        "metric_kurt": "RND 超额峰度",
        "metric_arb": "蝶式套利检测",
        "arb_none": "无套利 (q >= 0)",
        "arb_detected": "存在轻微负密度",
        "svi_caption": (
            "SVI 拟合参数：a = {a:.5f}, b = {b:.5f}, ρ_SVI = {rho:+.4f}, m = {m:+.4f}, s = {s:.4f} | "
            "远期价 F = {F:.2f} | 提取 RND 均值 = {mean:.2f}，标准差 = {std:.2f}"
        ),
        "sec2_header": "2. 提取的风险中性密度、累积分布函数与尾部概率",
        "sec2_desc": (
            "左图：Breeden-Litzenberger 提取的风险中性密度 $q(K)$ 对比平坦 Black-Scholes 对数正态密度，并高亮左右尾部区域；"
            "右图：风险中性累积分布函数 $F_{\\mathbb{Q}}(K)$（一阶导数法 vs. 密度积分法）。"
        ),
        "tail_sub": "隐含尾部概率对比（微笑 RND vs. 平坦 Black-Scholes 对数正态）",
        "tail_col_event": "到期股价区间事件",
        "tail_col_rnd": "微笑 RND 概率",
        "tail_col_bs": "平坦 BS 对数正态概率",
        "tail_col_diff": "微笑 − BS 差值",
        "lbl_tail_left": "左尾：P(S_T <= {kl:.2f})（F 的 {lp}%）",
        "lbl_tail_mid": "中间区间：P({kl:.2f} < S_T < {kh:.2f})",
        "lbl_tail_right": "右尾：P(S_T >= {kh:.2f})（F 的 {hp}%）",
        "sec3_header": "3. 数值验证面板 — 参考值与误差校验",
        "verif_intro": (
            "本面板实时检验 Breeden-Litzenberger 风险中性密度的四项核心性质："
            "(1) 密度总积分为 1；(2) 密度期望均值等于远期价格 F = S₀e^(rT)；"
            "(3) 用提取的密度重算 15 个输入看涨期权与原报价一致；(4) 看涨-看跌平价一致性。"
        ),
        "badge_pass": "通过 PASS",
        "badge_fail": "异常 / 未通过",
        "verif_metric": "校验项 / 指标",
        "verif_ref": "参考值 / 理论目标",
        "verif_computed": "计算结果",
        "verif_error": "绝对误差",
        "verif_status": "状态",
        "check1_title": "校验 1 — 风险中性密度总积分为 1 (∫ q(K) dK = 1)",
        "check1_desc": "检验提取的风险中性概率密度在整个行权价网格上的总概率质量是否等于 1。",
        "lbl_c1_int": "数值积分 ∫ q(K) dK（600 点梯形积分）",
        "lbl_c1_cdf_end": "网格右端累积分布函数 F_Q(K_max)",
        "check2_title": "校验 2 — 风险中性密度均值等于远期价格 (E_Q[S_T] = F)",
        "check2_desc": "在风险中性测度下，到期股价的期望值必须严格等于远期价格 F = S₀·exp(rT)。",
        "lbl_c2_mean": "密度均值 ∫ K·q(K) dK vs. 远期价 F = S₀e^(rT)",
        "lbl_c2_rel": "相对远期均值误差 |Mean − F| / F",
        "check3_title": "校验 3 — 由提取密度重算输入看涨期权价格",
        "check3_desc": "在全部 15 个输入行权价上计算 e^(-rT) ∫ max(S − K_i, 0) q(S) dS，与平滑 SVI 看涨价及原始输入报价对比。",
        "lbl_c3_svi_max": "相对平滑 SVI 看涨价最大重算误差（15 个行权价）",
        "lbl_c3_svi_rmse": "相对平滑 SVI 看涨价均方根误差 (RMSE)",
        "lbl_c3_raw_max": "相对原始输入看涨报价最大重算误差（15 个行权价）",
        "check4_title": "校验 4 — 看涨-看跌平价一致性检验 (C − P = S₀ − K·e^(-rT))",
        "check4_desc": "在全部 15 个行权价上检验由提取密度重算的看涨/看跌期权及拟合微笑 BS 期权的看涨-看跌平价关系。",
        "lbl_c4_rnd_pcp": "密度重算看涨与看跌期权最大平价误差",
        "lbl_c4_bs_pcp": "拟合微笑 BS 看涨与看跌期权最大平价误差",
        "reprice_expander": "展开查看全部 15 个输入行权价的观测与密度重算明细",
        "col_k": "行权价 K",
        "col_iv_in": "输入 IV (%)",
        "col_iv_fit": "SVI IV (%)",
        "col_c_in": "输入看涨价",
        "col_c_rep": "RND 重算看涨",
        "col_c_err": "|看涨误差|",
        "col_p_rep": "RND 重算看跌",
        "col_pcp_err": "|平价误差|",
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


def plot_smile_and_calls(strikes, obs_ivs, fit_ivs, obs_calls, rnd, F, use_zh_labels):
    """Dual-panel chart: (Left) SABR Input IVs vs Smooth SVI Fit; (Right) Call Price Curve."""
    K_grid = rnd["K_grid"]
    k_lo = max(float(K_grid[0]), float(strikes[0]) * 0.90)
    k_hi = min(float(K_grid[-1]), float(strikes[-1]) * 1.10)
    mask = (K_grid >= k_lo) & (K_grid <= k_hi)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.2), dpi=120)

    # Left: Implied Volatility Smile
    ax1.scatter(
        strikes,
        obs_ivs * 100.0,
        color="#111827",
        s=48,
        zorder=5,
        label=("SABR 市场输入 IV" if use_zh_labels else "SABR Input Market IVs"),
    )
    ax1.plot(
        K_grid[mask],
        rnd["iv_grid"][mask] * 100.0,
        color="#7C3AED",
        linewidth=2.3,
        label=("SVI 平滑拟合微笑" if use_zh_labels else "Smooth SVI Parametric Fit"),
    )
    ax1.axvline(F, color="#6B7280", linestyle=":", linewidth=1.3, label=f"F = {F:.2f}")
    ax1.set_title(
        "隐含波动率微笑：SABR 报价 vs. SVI 平滑拟合"
        if use_zh_labels
        else "Implied Volatility Smile: SABR Quotes vs. SVI Smooth Fit",
        fontsize=10.8,
        fontweight="bold",
    )
    ax1.set_xlabel("行权价 K" if use_zh_labels else "Strike Price (K)")
    ax1.set_ylabel("隐含波动率 IV (%)" if use_zh_labels else "Implied Volatility (%)")
    ax1.grid(True, linestyle=":", alpha=0.55)
    ax1.legend(frameon=True, fontsize=8.2)

    # Right: Call Price Curve C(K)
    ax2.plot(
        K_grid[mask],
        rnd["C_grid"][mask],
        color="#2563EB",
        linewidth=2.3,
        label=("平滑看涨期权曲线 C(K)" if use_zh_labels else "Smoothed Call Price Curve C(K)"),
    )
    ax2.scatter(
        strikes,
        obs_calls,
        color="#DC2626",
        s=38,
        zorder=5,
        label=("15 个输入看涨报价" if use_zh_labels else "15 Input Call Prices"),
    )
    ax2.axvline(F, color="#6B7280", linestyle=":", linewidth=1.3)
    ax2.set_title(
        "看涨期权价格曲线 C(K)（用于二阶求导）"
        if use_zh_labels
        else "Call Price Curve C(K) (Differentiated Twice in K)",
        fontsize=10.8,
        fontweight="bold",
    )
    ax2.set_xlabel("行权价 K" if use_zh_labels else "Strike Price (K)")
    ax2.set_ylabel("看涨期权价格 C(K)" if use_zh_labels else "Call Option Price C(K)")
    ax2.grid(True, linestyle=":", alpha=0.55)
    ax2.legend(frameon=True, fontsize=8.2)

    fig.tight_layout()
    return fig


def plot_rnd_and_cdf(rnd, k_low, k_high, use_zh_labels):
    """Dual-panel chart: (Left) Extracted RND PDF vs Lognormal BS with shaded tails; (Right) CDF."""
    K_grid = rnd["K_grid"]
    pdf = rnd["pdf"]
    pdf_bs = rnd["pdf_bs"]
    F = rnd["F"]

    # Focus x-axis around [F - 3.6*std, F + 3.6*std] for crisp readability
    x_lo = max(float(K_grid[0]), F - 3.6 * rnd["std"])
    x_hi = min(float(K_grid[-1]), F + 3.6 * rnd["std"])
    mask = (K_grid >= x_lo) & (K_grid <= x_hi)
    km = K_grid[mask]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.5), dpi=120)

    # Left: Risk-Neutral Density PDF
    ax1.plot(
        km,
        pdf[mask],
        color="#2563EB",
        linewidth=2.4,
        label=("Breeden-Litzenberger 风险中性密度 q(K)" if use_zh_labels else "Breeden-Litzenberger RND q(K)"),
    )
    ax1.plot(
        km,
        pdf_bs[mask],
        color="#6B7280",
        linewidth=1.8,
        linestyle="--",
        label=("平坦 BS 对数正态密度" if use_zh_labels else "Flat BS Lognormal Density"),
    )

    left_m = km <= k_low
    right_m = km >= k_high
    if np.any(left_m):
        ax1.fill_between(
            km[left_m],
            0.0,
            pdf[mask][left_m],
            color="#EF4444",
            alpha=0.28,
            label=(f"左尾区域 (<= {k_low:.1f})" if use_zh_labels else f"Left Tail (<= {k_low:.1f})"),
        )
    if np.any(right_m):
        ax1.fill_between(
            km[right_m],
            0.0,
            pdf[mask][right_m],
            color="#10B981",
            alpha=0.28,
            label=(f"右尾区域 (>= {k_high:.1f})" if use_zh_labels else f"Right Tail (>= {k_high:.1f})"),
        )

    ax1.axvline(F, color="#111827", linestyle=":", linewidth=1.3, label=f"F = {F:.2f}")
    ax1.set_title(
        "风险中性概率密度 q(K) vs. 对数正态基准"
        if use_zh_labels
        else "Risk-Neutral Probability Density q(K) vs. Lognormal",
        fontsize=10.8,
        fontweight="bold",
    )
    ax1.set_xlabel("到期股价 K" if use_zh_labels else "Terminal Spot Price (K)")
    ax1.set_ylabel("概率密度 q(K)" if use_zh_labels else "Probability Density q(K)")
    ax1.grid(True, linestyle=":", alpha=0.55)
    ax1.legend(frameon=True, fontsize=7.8)

    # Right: Risk-Neutral CDF
    ax2.plot(
        km,
        rnd["cdf_int"][mask],
        color="#2563EB",
        linewidth=2.3,
        label=("积分累积分布 ∫ q(s) ds" if use_zh_labels else "Integrated CDF ∫ q(s) ds"),
    )
    ax2.plot(
        km,
        rnd["cdf_deriv"][mask],
        color="#DC2626",
        linewidth=1.6,
        linestyle="--",
        label=("一阶导数 CDF (1 + e^(rT) dC/dK)" if use_zh_labels else "Derivative CDF (1 + e^(rT) dC/dK)"),
    )
    ax2.axvline(k_low, color="#EF4444", linestyle=":", linewidth=1.3)
    ax2.axvline(k_high, color="#10B981", linestyle=":", linewidth=1.3)
    ax2.set_ylim(-0.02, 1.04)
    ax2.set_title(
        "风险中性累积分布函数 F_Q(K)" if use_zh_labels else "Risk-Neutral Cumulative Distribution F_Q(K)",
        fontsize=10.8,
        fontweight="bold",
    )
    ax2.set_xlabel("到期股价 K" if use_zh_labels else "Terminal Spot Price (K)")
    ax2.set_ylabel("累积概率 F_Q(K)" if use_zh_labels else "Cumulative Probability F_Q(K)")
    ax2.grid(True, linestyle=":", alpha=0.55)
    ax2.legend(frameon=True, fontsize=8.0)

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
    st.session_state["inp_T"] = float(cfg["T"])
    st.session_state["inp_r_pct"] = float(cfg["r_pct"])
    st.session_state["inp_alpha"] = float(cfg["alpha"])
    st.session_state["inp_beta"] = float(cfg["beta"])
    st.session_state["inp_rho"] = float(cfg["rho"])
    st.session_state["inp_nu"] = float(cfg["nu"])
    st.session_state["inp_noise_bps"] = float(cfg["noise_bps"])


def init_session_state():
    """Initialize widget defaults cleanly on first load."""
    if "lang" not in st.session_state:
        st.session_state["lang"] = "en"
    if "inp_k_low_pct" not in st.session_state:
        st.session_state["inp_k_low_pct"] = 80
    if "inp_k_high_pct" not in st.session_state:
        st.session_state["inp_k_high_pct"] = 120
    if "lab_o_initialized" not in st.session_state:
        apply_preset("equity_skew")
        st.session_state["lab_o_initialized"] = True


def cb_load_preset(preset_key):
    apply_preset(preset_key)


# =============================================================================
# 6. Main Streamlit Application
# =============================================================================

def main():
    st.set_page_config(
        page_title="#19 · Risk-Neutral Density",
        page_icon="🔔",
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
        st.button(t["preset_sym"], on_click=cb_load_preset, args=("symmetric_smile",))
        st.button(t["preset_flat"], on_click=cb_load_preset, args=("flat_lognormal",))
        st.button(t["preset_noisy"], on_click=cb_load_preset, args=("noisy_market",))

        st.divider()
        st.subheader(t["market_header"])
        st.number_input(
            t["inp_S0"], min_value=1.0, max_value=100000.0, step=1.0, format="%.2f", key="inp_S0"
        )
        st.number_input(
            t["inp_T"], min_value=0.10, max_value=5.0, step=0.10, format="%.2f", key="inp_T"
        )
        st.number_input(
            t["inp_r"], min_value=-2.0, max_value=20.0, step=0.25, format="%.2f", key="inp_r_pct"
        )

        st.divider()
        st.subheader(t["sabr_header"])
        st.slider(t["inp_alpha"], min_value=0.05, max_value=0.60, step=0.01, key="inp_alpha")
        st.slider(t["inp_beta"], min_value=0.20, max_value=1.00, step=0.05, key="inp_beta")
        st.slider(t["inp_rho"], min_value=-0.85, max_value=0.85, step=0.05, key="inp_rho")
        st.slider(t["inp_nu"], min_value=0.01, max_value=0.90, step=0.02, key="inp_nu")
        st.slider(t["inp_noise"], min_value=0.0, max_value=30.0, step=2.5, key="inp_noise_bps")

        st.divider()
        st.subheader(t["tail_header"])
        st.slider(t["inp_k_low"], min_value=55, max_value=95, step=5, key="inp_k_low_pct")
        st.slider(t["inp_k_high"], min_value=105, max_value=150, step=5, key="inp_k_high_pct")

    S0 = float(st.session_state["inp_S0"])
    T = float(st.session_state["inp_T"])
    r = float(st.session_state["inp_r_pct"]) / 100.0
    alpha = float(st.session_state["inp_alpha"])
    beta = float(st.session_state["inp_beta"])
    rho = float(st.session_state["inp_rho"])
    nu = float(st.session_state["inp_nu"])
    noise_bps = float(st.session_state["inp_noise_bps"])
    k_low_pct = int(st.session_state["inp_k_low_pct"])
    k_high_pct = int(st.session_state["inp_k_high_pct"])

    if S0 <= 0.0 or T <= 0.0 or alpha <= 0.0:
        st.error(t["err_positive"])
        return
    if not (-1.0 < rho < 1.0):
        st.error(t["err_rho"])
        return

    # -------------------------------------------------------------------------
    # Core Computations: SABR Quotes -> SVI Smooth Fit -> Breeden-Litzenberger
    # -------------------------------------------------------------------------
    F = S0 * math.exp(r * T)
    sigma_atm = sabr_hagan_iv(F, F, T, alpha, beta, rho, nu)

    # 15 discrete input strikes spanning roughly +/- 2.0 standard deviations around F
    mny_grid = np.linspace(-2.0 * sigma_atm * math.sqrt(T), 2.0 * sigma_atm * math.sqrt(T), 15)
    input_strikes = np.round(F * np.exp(mny_grid), 2)
    sabr_ivs = sabr_hagan_iv(F, input_strikes, T, alpha, beta, rho, nu)

    if noise_bps > 0.0:
        rng = np.random.default_rng(DEFAULT_SEED)
        obs_ivs = np.maximum(0.01, sabr_ivs + rng.normal(0.0, noise_bps * 1e-4, size=len(input_strikes)))
    else:
        obs_ivs = sabr_ivs.copy()

    obs_calls = bs_call_price(S0, input_strikes, T, r, obs_ivs)

    # Smooth parametric SVI fit via pure-NumPy variable projection
    svi = fit_svi_smile(input_strikes, obs_ivs, F, T)
    fit_w_in = eval_svi_total_variance(
        np.log(input_strikes / F), svi["a"], svi["b"], svi["rho_s"], svi["m"], svi["s"]
    )
    fit_ivs_in = np.sqrt(np.maximum(fit_w_in, 1e-10) / T)
    fit_calls_in = bs_call_price(S0, input_strikes, T, r, fit_ivs_in)
    fit_puts_in = bs_put_price(S0, input_strikes, T, r, fit_ivs_in)

    # Extract Breeden-Litzenberger RND on dense 600-point grid
    rnd = extract_breeden_litzenberger_rnd(S0, T, r, svi, sigma_atm, n_grid=600)

    # Reprice input strikes by integrating against extracted q(K)
    rep_calls, rep_puts = reprice_options_from_rnd(input_strikes, rnd, T, r)

    # -------------------------------------------------------------------------
    # Section 1: SABR Smile & SVI Smoothing
    # -------------------------------------------------------------------------
    st.header(t["sec1_header"])
    st.markdown(t["sec1_desc"])

    m1, m2, m3, m4, m5, m6 = st.columns(6)
    m1.metric(t["metric_fwd"], f"{F:.2f}")
    m2.metric(t["metric_atm_iv"], f"{sigma_atm * 100.0:.2f}%")
    m3.metric(t["metric_svi_rmse"], f"{svi['rmse_iv'] * 1e4:.2f}")
    m4.metric(t["metric_skew"], f"{rnd['skew']:+.3f}")
    m5.metric(t["metric_kurt"], f"{rnd['kurt'] - 3.0:+.3f}")
    m6.metric(t["metric_arb"], t["arb_detected"] if rnd["has_butterfly_arb"] else t["arb_none"])

    st.caption(
        t["svi_caption"].format(
            a=svi["a"],
            b=svi["b"],
            rho=svi["rho_s"],
            m=svi["m"],
            s=svi["s"],
            F=F,
            mean=rnd["mean"],
            std=rnd["std"],
        )
    )

    fig_smile = plot_smile_and_calls(input_strikes, obs_ivs, fit_ivs_in, obs_calls, rnd, F, use_zh_plot)
    st.pyplot(fig_smile)
    plt.close(fig_smile)

    st.divider()

    # -------------------------------------------------------------------------
    # Section 2: Extracted Risk-Neutral Density, CDF & Tail Probabilities
    # -------------------------------------------------------------------------
    st.header(t["sec2_header"])
    st.markdown(t["sec2_desc"])

    k_low = F * (k_low_pct / 100.0)
    k_high = F * (k_high_pct / 100.0)

    fig_rnd = plot_rnd_and_cdf(rnd, k_low, k_high, use_zh_plot)
    st.pyplot(fig_rnd)
    plt.close(fig_rnd)

    # Compute tail probabilities from extracted RND vs flat Black-Scholes lognormal
    p_left_rnd = float(np.interp(k_low, rnd["K_grid"], rnd["cdf_int"]))
    p_right_rnd = max(0.0, rnd["integral"] - float(np.interp(k_high, rnd["K_grid"], rnd["cdf_int"])))
    p_mid_rnd = max(0.0, rnd["integral"] - p_left_rnd - p_right_rnd)

    std_ln = sigma_atm * math.sqrt(T)
    mu_ln = math.log(F) - 0.5 * sigma_atm * sigma_atm * T
    p_left_bs = norm_cdf_scalar((math.log(k_low) - mu_ln) / std_ln)
    p_right_bs = 1.0 - norm_cdf_scalar((math.log(k_high) - mu_ln) / std_ln)
    p_mid_bs = max(0.0, 1.0 - p_left_bs - p_right_bs)

    st.subheader(t["tail_sub"])
    render_markdown_table(
        [t["tail_col_event"], t["tail_col_rnd"], t["tail_col_bs"], t["tail_col_diff"]],
        [
            [
                t["lbl_tail_left"].format(kl=k_low, lp=k_low_pct),
                f"{p_left_rnd * 100.0:.2f}%",
                f"{p_left_bs * 100.0:.2f}%",
                f"{(p_left_rnd - p_left_bs) * 100.0:+.2f}%",
            ],
            [
                t["lbl_tail_mid"].format(kl=k_low, kh=k_high),
                f"{p_mid_rnd * 100.0:.2f}%",
                f"{p_mid_bs * 100.0:.2f}%",
                f"{(p_mid_rnd - p_mid_bs) * 100.0:+.2f}%",
            ],
            [
                t["lbl_tail_right"].format(kh=k_high, hp=k_high_pct),
                f"{p_right_rnd * 100.0:.2f}%",
                f"{p_right_bs * 100.0:.2f}%",
                f"{(p_right_rnd - p_right_bs) * 100.0:+.2f}%",
            ],
        ],
        alignments=["left", "right", "right", "right"],
    )

    if lang == "zh" and not use_zh_plot:
        st.caption(t["cjk_font_fallback_note"])

    st.divider()

    # -------------------------------------------------------------------------
    # Section 3: Verification Panel (4 Required Checks)
    # -------------------------------------------------------------------------
    st.header(t["sec3_header"])
    st.markdown(t["verif_intro"])

    # Round 4 uniform summary panel: slot reserved at the top of this section,
    # filled at the end once every detailed check below has been computed.
    verification_panel_slot = st.empty()

    # --- Check 1: Density Integrates to 1 ---
    st.subheader(t["check1_title"])
    st.caption(t["check1_desc"])

    err_int = abs(rnd["integral"] - 1.0)
    err_cdf_end = abs(float(rnd["cdf_int"][-1]) - 1.0)
    render_markdown_table(
        [t["verif_metric"], t["verif_ref"], t["verif_computed"], t["verif_error"], t["verif_status"]],
        [
            [
                t["lbl_c1_int"],
                "1.000000",
                f"{rnd['integral']:.6f}",
                f"{err_int:.2e}",
                t["badge_pass"] if err_int < 5e-3 else t["badge_fail"],
            ],
            [
                t["lbl_c1_cdf_end"],
                "1.000000",
                f"{float(rnd['cdf_int'][-1]):.6f}",
                f"{err_cdf_end:.2e}",
                t["badge_pass"] if err_cdf_end < 5e-3 else t["badge_fail"],
            ],
        ],
        alignments=["left", "right", "right", "right", "center"],
    )

    # --- Check 2: Density Mean Matches Forward Price ---
    st.subheader(t["check2_title"])
    st.caption(t["check2_desc"])

    err_mean = abs(rnd["mean"] - F)
    rel_mean = err_mean / F
    render_markdown_table(
        [t["verif_metric"], t["verif_ref"], t["verif_computed"], t["verif_error"], t["verif_status"]],
        [
            [
                t["lbl_c2_mean"],
                f"{F:.6f}",
                f"{rnd['mean']:.6f}",
                f"{err_mean:.6f}",
                t["badge_pass"] if rel_mean < 5e-3 else t["badge_fail"],
            ],
            [
                t["lbl_c2_rel"],
                "< 0.50%",
                f"{rel_mean * 100.0:.4f}%",
                f"{rel_mean:.2e}",
                t["badge_pass"] if rel_mean < 5e-3 else t["badge_fail"],
            ],
        ],
        alignments=["left", "right", "right", "right", "center"],
    )

    # --- Check 3: Repricing Input Calls from Extracted Density ---
    st.subheader(t["check3_title"])
    st.caption(t["check3_desc"])

    err_svi_calls = np.abs(rep_calls - fit_calls_in)
    max_svi_reprice = float(np.max(err_svi_calls))
    rmse_svi_reprice = float(np.sqrt(np.mean(err_svi_calls ** 2)))
    max_raw_reprice = float(np.max(np.abs(rep_calls - obs_calls)))

    tol_svi_rep = max(0.05, 0.002 * S0)
    tol_raw_rep = tol_svi_rep + (noise_bps * 1e-4) * S0 * math.sqrt(T) * 1.5

    render_markdown_table(
        [t["verif_metric"], t["verif_ref"], t["verif_computed"], t["verif_error"], t["verif_status"]],
        [
            [
                t["lbl_c3_svi_max"],
                f"<= {tol_svi_rep:.4f}",
                f"{max_svi_reprice:.6f}",
                f"{max_svi_reprice:.2e}",
                t["badge_pass"] if max_svi_reprice <= tol_svi_rep else t["badge_fail"],
            ],
            [
                t["lbl_c3_svi_rmse"],
                f"<= {tol_svi_rep:.4f}",
                f"{rmse_svi_reprice:.6f}",
                f"{rmse_svi_reprice:.2e}",
                t["badge_pass"] if rmse_svi_reprice <= tol_svi_rep else t["badge_fail"],
            ],
            [
                t["lbl_c3_raw_max"],
                f"<= {tol_raw_rep:.4f}",
                f"{max_raw_reprice:.6f}",
                f"{max_raw_reprice:.2e}",
                t["badge_pass"] if max_raw_reprice <= tol_raw_rep else t["badge_fail"],
            ],
        ],
        alignments=["left", "right", "right", "right", "center"],
    )

    # --- Check 4: Put-Call Parity Consistency ---
    st.subheader(t["check4_title"])
    st.caption(t["check4_desc"])

    disc = math.exp(-r * T)
    pcp_rhs = S0 - input_strikes * disc
    pcp_err_rnd = np.abs((rep_calls - rep_puts) - pcp_rhs)
    pcp_err_bs = np.abs((fit_calls_in - fit_puts_in) - pcp_rhs)

    max_pcp_rnd = float(np.max(pcp_err_rnd))
    max_pcp_bs = float(np.max(pcp_err_bs))
    tol_pcp_rnd = max(0.05, 0.005 * S0)

    render_markdown_table(
        [t["verif_metric"], t["verif_ref"], t["verif_computed"], t["verif_error"], t["verif_status"]],
        [
            [
                t["lbl_c4_rnd_pcp"],
                "0.000000",
                f"{max_pcp_rnd:.6f}",
                f"{max_pcp_rnd:.2e}",
                t["badge_pass"] if max_pcp_rnd <= tol_pcp_rnd else t["badge_fail"],
            ],
            [
                t["lbl_c4_bs_pcp"],
                "0.00000000",
                f"{max_pcp_bs:.2e}",
                f"{max_pcp_bs:.2e}",
                t["badge_pass"] if max_pcp_bs < 1e-10 * max(1.0, S0) else t["badge_fail"],
            ],
        ],
        alignments=["left", "right", "right", "right", "center"],
    )


    # --- Round 4 uniform summary panel (rendered in the slot at the top) ---
    with verification_panel_slot.container():
        render_verification_panel(
            [
                VerificationCheck(
                    name_en="Risk-neutral density integrates to 1",
                    name_zh="\u98ce\u9669\u4e2d\u6027\u5bc6\u5ea6\u79ef\u5206\u4e3a 1",
                    passed=bool(err_int < 5e-3 and err_cdf_end < 5e-3),
                    expected=1.0,
                    actual=float(rnd["integral"]),
                    tolerance=5e-3,
                    detail_en=f"CDF endpoint err {err_cdf_end:.2e}",
                    detail_zh=f"CDF \u7aef\u70b9\u8bef\u5dee {err_cdf_end:.2e}",
                ),
                VerificationCheck(
                    name_en="Density mean \u2248 forward price",
                    name_zh="\u5bc6\u5ea6\u671f\u671b\u8fd1\u4f3c\u7b49\u4e8e\u8fdc\u671f\u4ef7\u683c",
                    passed=bool(rel_mean < 5e-3),
                    expected=float(F),
                    actual=float(rnd["mean"]),
                    tolerance=f"0.5% of forward ({0.005 * F:.4f})",
                    detail_en=f"relative err {rel_mean * 100.0:.4f}%",
                    detail_zh=f"\u76f8\u5bf9\u8bef\u5dee {rel_mean * 100.0:.4f}%",
                ),
                VerificationCheck(
                    name_en="Repricing reproduces input call prices",
                    name_zh="\u57fa\u4e8e\u63d0\u53d6\u5bc6\u5ea6\u7684\u91cd\u5b9a\u4ef7\u8fd8\u539f\u8f93\u5165\u770b\u6da8\u671f\u6743\u4ef7",
                    passed=bool(
                        max_svi_reprice <= tol_svi_rep
                        and rmse_svi_reprice <= tol_svi_rep
                        and max_raw_reprice <= tol_raw_rep
                    ),
                    expected=0.0,
                    actual=float(max_svi_reprice),
                    tolerance=float(tol_svi_rep),
                    detail_en=(
                        f"max SVI reprice err; RMSE {rmse_svi_reprice:.2e}, "
                        f"max raw err {max_raw_reprice:.4f} (tol {tol_raw_rep:.4f})"
                    ),
                    detail_zh=(
                        f"SVI \u91cd\u5b9a\u4ef7\u6700\u5927\u8bef\u5dee\uff1bRMSE {rmse_svi_reprice:.2e}\uff0c"
                        f"\u539f\u59cb\u6700\u5927\u8bef\u5dee {max_raw_reprice:.4f}"
                        f"\uff08\u5bb9\u5dee {tol_raw_rep:.4f}\uff09"
                    ),
                ),
                VerificationCheck(
                    name_en="Put\u2013call parity consistency",
                    name_zh="\u770b\u6da8\u2013\u770b\u8dcc\u5e73\u4ef7\u4e00\u81f4\u6027",
                    passed=bool(
                        max_pcp_rnd <= tol_pcp_rnd
                        and max_pcp_bs < 1e-10 * max(1.0, S0)
                    ),
                    expected=0.0,
                    actual=float(max_pcp_rnd),
                    tolerance=float(tol_pcp_rnd),
                    detail_en=f"max density parity err; BS-input err {max_pcp_bs:.2e}",
                    detail_zh=f"\u5bc6\u5ea6\u5e73\u4ef7\u6700\u5927\u8bef\u5dee\uff1bBS \u8f93\u5165\u8bef\u5dee {max_pcp_bs:.2e}",
                ),
            ],
            lang=lang,
            show_heading=False,
        )

    with st.expander(t["reprice_expander"], expanded=False):
        detail_rows = []
        for idx in range(len(input_strikes)):
            detail_rows.append(
                [
                    f"{float(input_strikes[idx]):.2f}",
                    f"{float(obs_ivs[idx]) * 100.0:.2f}",
                    f"{float(fit_ivs_in[idx]) * 100.0:.2f}",
                    f"{float(obs_calls[idx]):.4f}",
                    f"{float(rep_calls[idx]):.4f}",
                    f"{float(err_svi_calls[idx]):.4f}",
                    f"{float(rep_puts[idx]):.4f}",
                    f"{float(pcp_err_rnd[idx]):.4f}",
                ]
            )
        render_markdown_table(
            [
                t["col_k"],
                t["col_iv_in"],
                t["col_iv_fit"],
                t["col_c_in"],
                t["col_c_rep"],
                t["col_c_err"],
                t["col_p_rep"],
                t["col_pcp_err"],
            ],
            detail_rows,
            alignments=["right", "right", "right", "right", "right", "right", "right", "right"],
        )


if __name__ == "__main__":
    run_with_state_persistence(main, "lab19", PERSISTED_PARAMS)
