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
    'inp_mode': NO_DEFAULT,
    'inp_D': NO_DEFAULT,
    'inp_T': NO_DEFAULT,
    'inp_r_pct': NO_DEFAULT,
    'inp_muV_pct': NO_DEFAULT,
    'inp_max_mat': NO_DEFAULT,
    'inp_mc_paths': NO_DEFAULT,
    'inp_E0': NO_DEFAULT,
    'inp_sigE_pct': NO_DEFAULT,
    'inp_V0': NO_DEFAULT,
    'inp_sigV_pct': NO_DEFAULT,
    'lab_i_initialized': NO_DEFAULT,
}
from mc_lab.stats_helpers import norm_cdf, norm_pdf  # noqa: E402

# =============================================================================
# 1. Mathematical Core: Merton Structural Credit Model & Calibration Engine
# =============================================================================

SQRT_2 = math.sqrt(2.0)
SQRT_2PI = math.sqrt(2.0 * math.pi)
MC_SEED = 42

TEXTBOOK_CALIB_BENCH = {
    "E0": 40.0,
    "sigma_E": 0.40,
    "D": 70.0,
    "T": 1.0,
    "r": 0.05,
    "mu_V": 0.08,
}

PRESETS = {
    "textbook": {
        "mode": "calibrate",
        "E0": 40.0,
        "sigE_pct": 40.0,
        "V0": 106.5,
        "sigV_pct": 16.0,
        "D": 70.0,
        "T": 1.0,
        "r_pct": 5.0,
        "muV_pct": 8.0,
    },
    "ig": {
        "mode": "calibrate",
        "E0": 65.0,
        "sigE_pct": 28.0,
        "V0": 103.0,
        "sigV_pct": 18.0,
        "D": 40.0,
        "T": 2.0,
        "r_pct": 4.5,
        "muV_pct": 7.5,
    },
    "hy": {
        "mode": "calibrate",
        "E0": 30.0,
        "sigE_pct": 60.0,
        "V0": 99.0,
        "sigV_pct": 22.0,
        "D": 75.0,
        "T": 2.0,
        "r_pct": 5.0,
        "muV_pct": 8.5,
    },
    "distressed": {
        "mode": "calibrate",
        "E0": 12.0,
        "sigE_pct": 95.0,
        "V0": 92.0,
        "sigV_pct": 25.0,
        "D": 95.0,
        "T": 2.0,
        "r_pct": 5.0,
        "muV_pct": 7.0,
    },
}




def bs_call_price(S, K, T, r, sigma):
    """Independent Black-Scholes European Call price."""
    if T <= 0.0:
        return max(0.0, S - K)
    disc_k = K * math.exp(-r * T)
    if sigma <= 0.0:
        return max(0.0, S - disc_k)
    if S <= 0.0:
        return 0.0
    vol_sqrt_t = sigma * math.sqrt(T)
    d1 = (math.log(S / K) + (r + 0.5 * sigma * sigma) * T) / vol_sqrt_t
    d2 = d1 - vol_sqrt_t
    return S * norm_cdf(d1) - disc_k * norm_cdf(d2)


def bs_put_price(S, K, T, r, sigma):
    """Independent Black-Scholes European Put price."""
    if T <= 0.0:
        return max(0.0, K - S)
    disc_k = K * math.exp(-r * T)
    if sigma <= 0.0:
        return max(0.0, disc_k - S)
    if S <= 0.0:
        return disc_k
    vol_sqrt_t = sigma * math.sqrt(T)
    d1 = (math.log(S / K) + (r + 0.5 * sigma * sigma) * T) / vol_sqrt_t
    d2 = d1 - vol_sqrt_t
    return disc_k * norm_cdf(-d2) - S * norm_cdf(-d1)


def bs_call_delta(S, K, T, r, sigma):
    """Independent Black-Scholes European Call Delta."""
    vol_sqrt_t = sigma * math.sqrt(T)
    d1 = (math.log(S / K) + (r + 0.5 * sigma * sigma) * T) / vol_sqrt_t
    return norm_cdf(d1)


def merton_forward(V0, sigma_V, D, T, r, mu_V=None):
    """
    Evaluate the full Merton (1974) structural credit model from firm asset
    value V0 and asset volatility sigma_V.

    Computes Equity E (call on assets) and Risky Debt B independently from their
    closed-form expressions so E + B = V0 can be verified directly.
    """
    if mu_V is None:
        mu_V = r

    sqrt_t = math.sqrt(T)
    vol_sqrt_t = sigma_V * sqrt_t
    disc = math.exp(-r * T)
    rf_debt = D * disc

    d1 = (math.log(V0 / D) + (r + 0.5 * sigma_V * sigma_V) * T) / vol_sqrt_t
    d2 = d1 - vol_sqrt_t

    nd1 = norm_cdf(d1)
    nd2 = norm_cdf(d2)
    n_neg_d1 = norm_cdf(-d1)
    n_neg_d2 = norm_cdf(-d2)

    # Equity as a call on assets; risky debt computed independently (not by V0 - E)
    equity = V0 * nd1 - rf_debt * nd2
    debt_direct = rf_debt * nd2 + V0 * n_neg_d1
    default_put = rf_debt * n_neg_d2 - V0 * n_neg_d1

    # Risk-neutral distance-to-default & default probability
    dd_rn = d2
    pd_rn = n_neg_d2

    # Physical (real-world) distance-to-default & default probability
    dd_phys = (math.log(V0 / D) + (mu_V - 0.5 * sigma_V * sigma_V) * T) / vol_sqrt_t
    pd_phys = norm_cdf(-dd_phys)

    # Implied equity volatility via Ito's lemma: sigma_E = (V * N(d1) / E) * sigma_V
    if equity > 1e-15:
        elasticity = (V0 * nd1) / equity
        sigma_E = elasticity * sigma_V
    else:
        elasticity = math.inf
        sigma_E = math.inf

    # Risky debt yield and credit spread (using log1p for high accuracy at small spreads)
    put_ratio = default_put / rf_debt if rf_debt > 0.0 else 0.0
    if put_ratio <= 0.0:
        credit_spread = 0.0
    elif put_ratio < 1.0 - 1e-15:
        credit_spread = -math.log1p(-put_ratio) / T
    else:
        credit_spread = -math.log(max(debt_direct / rf_debt, 1e-300)) / T
    debt_yield = r + credit_spread

    # Conditional expected recovery rate given default (under risk-neutral measure)
    if pd_rn > 1e-15:
        expected_recovery = (V0 * math.exp(r * T) / D) * (n_neg_d1 / pd_rn)
        expected_recovery = max(0.0, min(1.0, expected_recovery))
    else:
        expected_recovery = 1.0

    return {
        "V0": float(V0),
        "sigma_V": float(sigma_V),
        "D": float(D),
        "T": float(T),
        "r": float(r),
        "mu_V": float(mu_V),
        "d1": float(d1),
        "d2": float(d2),
        "delta_E": float(nd1),
        "equity": float(equity),
        "debt": float(debt_direct),
        "rf_debt": float(rf_debt),
        "default_put": float(default_put),
        "sigma_E": float(sigma_E),
        "elasticity": float(elasticity),
        "dd_rn": float(dd_rn),
        "pd_rn": float(pd_rn),
        "dd_phys": float(dd_phys),
        "pd_phys": float(pd_phys),
        "debt_yield": float(debt_yield),
        "credit_spread": float(credit_spread),
        "expected_recovery": float(expected_recovery),
        "leverage_face": float(D / V0),
        "leverage_pv": float(rf_debt / V0),
    }


def _solve_v_given_sigma_v(E0, D, T, r, sigma_V, tol=1e-13, max_iter=120):
    """
    Given sigma_V > 0, solve E(V, sigma_V) = E0 for the unique V in (E0, E0 + D*exp(-rT)).
    Uses safeguarded Newton-bisection on the guaranteed bracket.
    """
    rf_debt = D * math.exp(-r * T)
    lo = float(E0)
    hi = float(E0) + rf_debt
    v = lo + 0.5 * rf_debt

    for _ in range(max_iter):
        vol_sqrt_t = sigma_V * math.sqrt(T)
        d1 = (math.log(v / D) + (r + 0.5 * sigma_V * sigma_V) * T) / vol_sqrt_t
        d2 = d1 - vol_sqrt_t
        nd1 = norm_cdf(d1)
        f_val = v * nd1 - rf_debt * norm_cdf(d2) - E0

        if abs(f_val) < tol * max(1.0, E0) or (hi - lo) < tol * max(1.0, v):
            return v

        if f_val < 0.0:
            lo = v
        else:
            hi = v

        # Take Newton step if it stays strictly inside (lo, hi), else bisect
        if nd1 > 1e-12:
            v_new = v - f_val / nd1
            if lo < v_new < hi:
                v = v_new
            else:
                v = 0.5 * (lo + hi)
        else:
            v = 0.5 * (lo + hi)

    return 0.5 * (lo + hi)


def calibrate_merton_bisection(E0, sigma_E, D, T, r, tol=1e-11, max_iter=120):
    """
    Guaranteed 1D nested bisection calibration of (V0, sigma_V) from (E0, sigma_E).

    Mathematically, sigma_V always lies strictly inside:
        (sigma_E * E0 / (E0 + D*exp(-rT)),  sigma_E)
    because E0 < V * N(d1) < E0 + D*exp(-rT).
    """
    rf_debt = D * math.exp(-r * T)
    sig_lo = max(1e-8, 0.90 * sigma_E * (E0 / (E0 + rf_debt)))
    sig_hi = min(10.0, 1.05 * sigma_E)

    # Expand upper bound defensively if needed
    def residual_sig(sv):
        v = _solve_v_given_sigma_v(E0, D, T, r, sv)
        d1 = (math.log(v / D) + (r + 0.5 * sv * sv) * T) / (sv * math.sqrt(T))
        impl_sige = (v * norm_cdf(d1) / E0) * sv
        return impl_sige - sigma_E, v

    f_lo, _ = residual_sig(sig_lo)
    while f_lo > 0.0 and sig_lo > 1e-10:
        sig_lo *= 0.5
        f_lo, _ = residual_sig(sig_lo)

    f_hi, _ = residual_sig(sig_hi)
    while f_hi < 0.0 and sig_hi < 20.0:
        sig_hi *= 1.5
        f_hi, _ = residual_sig(sig_hi)

    v_mid = E0 + 0.5 * rf_debt
    sig_mid = 0.5 * (sig_lo + sig_hi)
    converged = False
    iters = 0

    for step in range(1, max_iter + 1):
        iters = step
        sig_mid = 0.5 * (sig_lo + sig_hi)
        f_mid, v_mid = residual_sig(sig_mid)
        if abs(f_mid) < tol or 0.5 * (sig_hi - sig_lo) < tol:
            converged = True
            break
        if f_mid < 0.0:
            sig_lo = sig_mid
        else:
            sig_hi = sig_mid

    chk = merton_forward(v_mid, sig_mid, D, T, r)
    return {
        "converged": converged,
        "method": "bisection",
        "V0": float(v_mid),
        "sigma_V": float(sig_mid),
        "iterations": iters,
        "err_E": abs(chk["equity"] - E0),
        "err_sigma_E": abs(chk["sigma_E"] - sigma_E),
    }


def calibrate_merton_newton(E0, sigma_E, D, T, r, tol=1e-11, max_iter=50):
    """
    Solve the 2x2 Merton calibration system for (V0, sigma_V) via damped 2D
    Newton-Raphson with exact analytical Jacobian, falling back to guaranteed
    1D nested bisection if needed.
    """
    rf_debt = D * math.exp(-r * T)
    sqrt_t = math.sqrt(T)

    # Classic KMV initial guess
    V = E0 + rf_debt * 0.95
    sigma_V = max(1e-4, sigma_E * (E0 / (E0 + rf_debt)))
    history = []
    converged = False

    def eval_system(v_val, sv_val):
        vol_st = sv_val * sqrt_t
        d1 = (math.log(v_val / D) + (r + 0.5 * sv_val * sv_val) * T) / vol_st
        d2 = d1 - vol_st
        nd1 = norm_cdf(d1)
        nd2 = norm_cdf(d2)
        pdf_d1 = norm_pdf(d1)

        f1 = v_val * nd1 - rf_debt * nd2 - E0
        f2 = v_val * nd1 * sv_val - E0 * sigma_E

        # Exact 2x2 Jacobian
        j11 = nd1
        j12 = v_val * sqrt_t * pdf_d1
        j21 = sv_val * nd1 + pdf_d1 / sqrt_t
        j22 = v_val * (nd1 - d2 * pdf_d1)
        return f1, f2, j11, j12, j21, j22

    for step in range(1, max_iter + 1):
        f1, f2, j11, j12, j21, j22 = eval_system(V, sigma_V)
        err_e = abs(f1)
        err_sige = abs(f2) / E0
        history.append(
            {
                "iter": step,
                "V": float(V),
                "sigma_V": float(sigma_V),
                "err_E": float(err_e),
                "err_sigma_E": float(err_sige),
            }
        )

        if err_e < tol * max(1.0, E0) and err_sige < tol:
            converged = True
            break

        det = j11 * j22 - j12 * j21
        if abs(det) < 1e-18 or not math.isfinite(det):
            break

        # Exact 2x2 inverse solve
        dV = -(j22 * f1 - j12 * f2) / det
        dS = -(-j21 * f1 + j11 * f2) / det

        # Backtracking line search keeping V strictly inside (E0, E0 + rf_debt * 1.5) and sigma_V > 0
        curr_norm = (f1 / max(1.0, E0)) ** 2 + (f2 / max(1e-6, E0 * sigma_E)) ** 2
        alpha = 1.0
        accepted = False
        for _ in range(25):
            v_try = V + alpha * dV
            s_try = sigma_V + alpha * dS
            if v_try > E0 * 1.0000001 and s_try > 1e-6 and s_try < 10.0:
                f1_t, f2_t, _, _, _, _ = eval_system(v_try, s_try)
                try_norm = (f1_t / max(1.0, E0)) ** 2 + (f2_t / max(1e-6, E0 * sigma_E)) ** 2
                if try_norm < curr_norm or alpha < 1e-3:
                    V, sigma_V = v_try, s_try
                    accepted = True
                    break
            alpha *= 0.5

        if not accepted:
            break

    if converged:
        chk = merton_forward(V, sigma_V, D, T, r)
        return {
            "converged": True,
            "method": "newton_2d",
            "V0": float(V),
            "sigma_V": float(sigma_V),
            "iterations": len(history),
            "err_E": abs(chk["equity"] - E0),
            "err_sigma_E": abs(chk["sigma_E"] - sigma_E),
            "history": history,
        }

    # Guaranteed fallback to nested bisection
    fb = calibrate_merton_bisection(E0, sigma_E, D, T, r, tol=tol)
    fb["history"] = history
    return fb


def simulate_merton_gbm(V0, sigma_V, D, T, r, n_paths=20000, n_steps=50, seed=MC_SEED):
    """
    Seed-fixed antithetic risk-neutral GBM simulation of firm asset value V_t
    for visual path exploration and Monte Carlo cross-check of Equity, Debt & PD.
    """
    half = max(1, int(n_paths) // 2)
    dt = T / float(n_steps)
    drift = (r - 0.5 * sigma_V * sigma_V) * dt
    vol_step = sigma_V * math.sqrt(dt)

    rng = np.random.default_rng(int(seed))
    z = rng.standard_normal((half, int(n_steps)))

    log_v0 = math.log(V0)
    log_pos = np.empty((half, n_steps + 1), dtype=np.float64)
    log_neg = np.empty((half, n_steps + 1), dtype=np.float64)
    log_pos[:, 0] = log_v0
    log_neg[:, 0] = log_v0

    np.cumsum(drift + vol_step * z, axis=1, out=log_pos[:, 1:])
    log_pos[:, 1:] += log_v0
    np.cumsum(drift - vol_step * z, axis=1, out=log_neg[:, 1:])
    log_neg[:, 1:] += log_v0

    v_t_pos = np.exp(log_pos[:, -1])
    v_t_neg = np.exp(log_neg[:, -1])
    disc = math.exp(-r * T)

    eq_pair = 0.5 * disc * (np.maximum(v_t_pos - D, 0.0) + np.maximum(v_t_neg - D, 0.0))
    debt_pair = 0.5 * disc * (np.minimum(v_t_pos, D) + np.minimum(v_t_neg, D))
    def_pair = 0.5 * ((v_t_pos < D).astype(np.float64) + (v_t_neg < D).astype(np.float64))

    eq_mc = float(np.mean(eq_pair))
    eq_se = math.sqrt(float(np.var(eq_pair, ddof=1)) / float(half))
    debt_mc = float(np.mean(debt_pair))
    debt_se = math.sqrt(float(np.var(debt_pair, ddof=1)) / float(half))
    pd_mc = float(np.mean(def_pair))
    pd_se = math.sqrt(float(np.var(def_pair, ddof=1)) / float(half))

    n_vis_paths = min(35, half)
    n_vis_hist = min(6000, half)
    return {
        "n_paths": 2 * half,
        "n_steps": int(n_steps),
        "eq_mc": eq_mc,
        "eq_se": eq_se,
        "debt_mc": debt_mc,
        "debt_se": debt_se,
        "pd_mc": pd_mc,
        "pd_se": pd_se,
        "sample_paths": np.exp(log_pos[:n_vis_paths]),
        "hist_vt": v_t_pos[:n_vis_hist].copy(),
    }


# =============================================================================
# 2. Bilingual Copy Dictionary (English & Simplified Chinese — Strictly Symmetric)
# =============================================================================

TEXT = {
    "en": {
        "page_title": "#13 · Merton Credit Risk",
        "title": "#13 · Merton Credit Risk",
        "subtitle": (
            "Model corporate default structurally by treating equity as a call option on firm assets, "
            "calibrate unobserved asset value and volatility from equity market data, inspect credit spread "
            "term structures, and audit four live verification checks."
        ),
        "lang_label": "Language / 语言",
        "intro_expander": "Plain-Language Guide: How Does the Merton Structural Credit Model Work?",
        "intro_body": (
            "In **Merton's (1974) structural credit model**, a company has total assets $V_t$ that fluctuate like a "
            "geometric Brownian motion and a single zero-coupon debt obligation of face value $D$ due at time $T$:\n\n"
            "- **Equity as a Call Option**: At maturity $T$, shareholders pay off debt $D$ and keep the rest if $V_T > D$, "
            "or walk away under limited liability if $V_T < D$. Thus equity payoff is $\\max(V_T - D, 0)$—identical to a "
            "**European Call option** on the firm's assets with strike $D$.\n"
            "- **Risky Debt = Risk-Free Debt − Put Option to Default**: Bondholders receive $\\min(V_T, D) = D - \\max(D - V_T, 0)$, "
            "so risky debt is worth $B = D e^{-rT} - P_{\\text{BS}}(V_0, D, T, r, \\sigma_V)$, and $E + B = V_0$ identically.\n"
            "- **Distance-to-Default (DD) & Default Probability (PD)**: $DD_{\\mathbb{Q}} = d_2$ measures how many standard deviations "
            "expected log-assets sit above the default barrier $D$; risk-neutral default probability is $PD_{\\mathbb{Q}} = \\Phi(-d_2)$.\n"
            "- **Calibration from Equity Markets**: Total firm asset value $V_0$ and asset volatility $\\sigma_V$ are not directly traded. "
            "We invert the two Merton equations linking $(V_0, \\sigma_V)$ to observable equity value $E_0$ and equity volatility $\\sigma_E$."
        ),
        "sidebar_header": "Merton Model & Calibration Controls",
        "mode_label": "Input Workflow Mode",
        "mode_calibrate": "Calibrate from Market Equity (E₀, σ_E → V₀, σ_V)",
        "mode_direct": "Direct Firm Asset Inputs (V₀, σ_V → E₀, σ_E)",
        "presets_label": "Quick Credit Profile Presets",
        "preset_textbook": "Textbook Calibration (E=40, D=70)",
        "preset_ig": "Investment Grade (Low Leverage)",
        "preset_hy": "High-Yield / Leveraged Firm",
        "preset_distressed": "Distressed Firm (High Leverage)",
        "inputs_header": "Firm & Market Inputs",
        "inp_E0": "Observed Equity Value (E₀)",
        "inp_sigE": "Observed Equity Volatility σ_E (%)",
        "inp_V0": "Firm Asset Value (V₀)",
        "inp_sigV": "Firm Asset Volatility σ_V (%)",
        "inp_D": "Debt Face Value (D)",
        "inp_T": "Debt Maturity T (years)",
        "inp_r": "Risk-Free Rate r (%)",
        "inp_muV": "Physical Asset Drift μ_V (%)",
        "display_header": "Charts & Simulation Settings",
        "max_mat_label": "Credit Spread Curve Max Maturity (yr)",
        "mc_paths_label": "GBM Simulation Paths (Seed 42)",
        "err_positive_params": "All prices, debt face value, maturity, and volatilities must be strictly positive.",
        "err_calib_failed": "Calibration did not converge for the entered parameters. Try adjusting equity value or volatility.",
        "sec1_header": "1. Structural Credit Valuation & Calibration Results",
        "sec1_desc_calib": (
            "Calibrated unobserved firm asset value V₀ and asset volatility σ_V from observable equity (E₀, σ_E) "
            "by solving the two Merton equations via damped 2D Newton-Raphson."
        ),
        "sec1_desc_direct": (
            "Evaluated equity value, risky debt, credit spread, and default probabilities directly from firm "
            "asset value V₀ and asset volatility σ_V."
        ),
        "metric_V0": "Firm Asset Value (V₀)",
        "metric_sigV": "Asset Volatility (σ_V)",
        "metric_E0": "Equity Value (E₀)",
        "metric_B": "Risky Debt Value (B)",
        "metric_spread": "Credit Spread (bps)",
        "metric_pd_rn": "Risk-Neutral PD",
        "summary_tbl_item": "Merton Credit Metric",
        "summary_tbl_val": "Value",
        "lbl_lev_face": "Face-Value Leverage (D / V₀)",
        "lbl_lev_pv": "Quasi-Debt Ratio (D·e^(-rT) / V₀)",
        "lbl_rf_debt": "Risk-Free Debt Value (D·e^(-rT))",
        "lbl_def_put": "Default Put Option Value (D·e^(-rT) - B)",
        "lbl_dd_rn": "Risk-Neutral Distance-to-Default (d₂)",
        "lbl_pd_rn": "Risk-Neutral Default Probability Φ(-d₂)",
        "lbl_dd_phys": "Physical Distance-to-Default (using μ_V)",
        "lbl_pd_phys": "Physical Default Probability (using μ_V)",
        "lbl_yield_debt": "Implied Yield on Risky Debt y(T)",
        "lbl_spread_bps": "Credit Spread s(T) = y(T) - r",
        "lbl_recovery": "Expected Recovery Rate Given Default (RN)",
        "lbl_elasticity": "Equity-to-Asset Elasticity Ω_E = V·Δ/E",
        "calib_expander": "Inspect 2D Newton-Raphson Calibration Trace & Bisection Cross-Check",
        "calib_summary_caption": (
            "Solver: {method} converged in {iters} iteration(s) | "
            "1D Nested Bisection agreed to |ΔV₀| = {dv:.2e}, |Δσ_V| = {ds:.2e} ({bis_iters} iters)."
        ),
        "col_iter": "Iter",
        "col_v": "Asset V₀",
        "col_sigv": "Asset σ_V (%)",
        "col_err_e": "|E(V,σ_V) - E₀|",
        "col_err_sige": "|σ_E(V,σ_V) - σ_E|",
        "sec2_header": "2. Credit Spread Term Structure & Capital Structure Valuation",
        "sec2_desc": (
            "Left: Merton credit spread s(T) vs. maturity across leverage regimes—healthy firms display humped spreads "
            "(near-zero at tiny T, rising then tapering), while distressed firms show inverted spreads peaking at short maturities. "
            "Right: Value split between Equity (call) and Risky Debt (capped) across firm asset values."
        ),
        "sec3_header": "3. Seed-42 Asset GBM Simulation & Terminal Default Distribution",
        "sec3_desc": (
            "Simulated risk-neutral firm asset paths V_t (seed=42) against the maturity-T default barrier D, "
            "illustrating how default occurs whenever V_T finishes below D."
        ),
        "mc_caption": (
            "Antithetic Risk-Neutral MC (seed=42, N={n:,}): "
            "MC Equity = {eq:.4f} ± {eq_se:.4f} (Exact {eq_ex:.4f}) | "
            "MC Risky Debt = {db:.4f} ± {db_se:.4f} (Exact {db_ex:.4f}) | "
            "MC Default Prob = {pd:.2f}% ± {pd_se:.2f}% (Exact {pd_ex:.2f}%)"
        ),
        "sec4_header": "4. Verification Panel — Reference Values & Error Checks",
        "verif_intro": (
            "This panel automatically audits four core Merton structural credit identities: "
            "(1) Equity + Debt = Asset Value identity, "
            "(2) calibrated parameters reproducing input Equity value and Equity volatility, "
            "(3) Default Probability -> 0 as leverage -> 0, and "
            "(4) exact Black-Scholes equity and default-put formula cross-check."
        ),
        "badge_pass": "PASS",
        "badge_fail": "CHECK / FAIL",
        "verif_metric": "Verification Check",
        "verif_ref": "Reference / Target",
        "verif_computed": "Computed Value",
        "verif_error": "Absolute Error",
        "verif_status": "Status",
        "check1_title": "Check 1 — Equity + Debt = Asset Value Identity (E + B = V₀)",
        "check1_desc": (
            "Computes Equity E via the call formula and Risky Debt B independently via D·e^(-rT)·Φ(d₂) + V₀·Φ(-d₁), "
            "then verifies E + B = V₀ and B = D·e^(-rT) - Put_BS to machine precision."
        ),
        "lbl_c1_curr": "Current Firm: E + B vs. V₀",
        "lbl_c1_put": "Current Firm: B vs. (Risk-Free Debt - Default Put)",
        "lbl_c1_bench": "Textbook Benchmark (E=40, D=70): E + B vs. V₀",
        "check2_title": "Check 2 — Calibrated Parameters Reproduce Input Equity Value & Volatility",
        "check2_desc": (
            "Plugs calibrated (V̂₀, σ̂_V) back into Merton's equity value and equity volatility equations "
            "for both current inputs and the textbook benchmark (E₀=40, σ_E=40%, D=70, T=1, r=5%), "
            "and cross-checks 2D Newton-Raphson against independent 1D nested bisection."
        ),
        "lbl_c2_curr_e": "Current Firm: Recomputed Equity E(V̂₀, σ̂_V) vs. Input E₀",
        "lbl_c2_curr_sige": "Current Firm: Recomputed σ_E(V̂₀, σ̂_V) vs. Input σ_E",
        "lbl_c2_curr_bis": "Current Firm: 2D Newton vs. 1D Bisection |ΔV₀| + |Δσ_V|",
        "lbl_c2_bench_e": "Textbook Benchmark: Recomputed Equity vs. E₀ = 40.0",
        "lbl_c2_bench_sige": "Textbook Benchmark: Recomputed σ_E vs. 40.0%",
        "lbl_c2_bench_bis": "Textbook Benchmark: 2D Newton vs. 1D Bisection |ΔV₀| + |Δσ_V|",
        "check3_title": "Check 3 — Default Probability -> 0 as Leverage -> 0",
        "check3_desc": (
            "Sweeps leverage D / V₀ down from 0.80 toward 0 (holding current V₀, σ_V, T, r fixed), "
            "confirming strictly shrinking default probability and credit spread approaching 0."
        ),
        "c3_col_lev": "Leverage (D / V₀)",
        "c3_col_d": "Debt Face Value D",
        "c3_col_dd": "Distance-to-Default d₂",
        "c3_col_pd": "Risk-Neutral PD",
        "c3_col_spread": "Credit Spread (bps)",
        "lbl_c3_mono": "Monotonic Decrease of PD as D/V₀ Drops (0.80 → 0.01)",
        "lbl_c3_limit": "Low-Leverage Limit PD at D/V₀ = {lev:.1e}",
        "check4_title": "Check 4 — Black-Scholes Equity Formula Cross-Check",
        "check4_desc": (
            "Compares Merton Equity, Default Put, and Equity Delta directly against independent "
            "Black-Scholes Call/Put/Delta formulas at S = V₀, K = D, σ = σ_V, plus Seed-42 MC validation."
        ),
        "lbl_c4_eq": "Merton Equity E vs. Black-Scholes Call(V₀, D, T, r, σ_V)",
        "lbl_c4_debt_put": "Merton Default Put (D·e^(-rT) - B) vs. BS Put(V₀, D, T, r, σ_V)",
        "lbl_c4_delta": "Merton ∂E/∂V vs. Black-Scholes Call Delta Φ(d₁)",
        "lbl_c4_mc_eq": "Seed-42 MC Discounted Equity Payoff vs. Exact Equity (3 SE tol)",
        "lbl_c4_mc_pd": "Seed-42 MC Default Probability vs. Exact Φ(-d₂) (3 SE tol)",
        "cjk_font_fallback_note": "Note: Plot axes use English/symbolic labels because no CJK font was detected on this system.",
    },
    "zh": {
        "page_title": "#13 · 默顿结构化信用风险",
        "title": "#13 · 默顿结构化信用风险",
        "subtitle": (
            "将公司股权建模为以公司资产为标的的看涨期权，从公开市场股权价值与波动率反推未观测的资产价值与资产波动率，"
            "绘制信用利差期限结构曲线，并实时核验四项核心理论检验。"
        ),
        "lang_label": "Language / 语言",
        "intro_expander": "通俗导读：Merton 结构化信用风险模型是如何工作的？",
        "intro_body": (
            "在 **Merton (1974) 结构化信用模型**中，公司总资产 $V_t$ 服从几何布朗运动，并在到期日 $T$ 有一笔面值为 $D$ 的零息债务：\n\n"
            "- **股权即看涨期权**：到期时若资产 $V_T > D$，股东偿还债务后保留剩余价值 $V_T - D$；若 $V_T < D$，股东在有限责任保护下选择违约放弃公司。"
            "因此股权到期收益为 $\\max(V_T - D, 0)$，完全等价于一份**以公司资产为标的、行权价为 $D$ 的欧式看涨期权**。\n"
            "- **风险债券 = 无风险债券 − 违约看跌期权**：债权人到期获得 $\\min(V_T, D) = D - \\max(D - V_T, 0)$，"
            "因此风险债券现值为 $B = D e^{-rT} - P_{\\text{BS}}(V_0, D, T, r, \\sigma_V)$，且恒有 $E + B = V_0$。\n"
            "- **违约距离（DD）与违约概率（PD）**：风险中性违约距离 $DD_{\\mathbb{Q}} = d_2$ 衡量预期对数资产高出违约线 $D$ 多少个标准差，"
            "对应的风险中性违约概率为 $PD_{\\mathbb{Q}} = \\Phi(-d_2)$。\n"
            "- **从股权市场校准资产参数**：公司总资产现值 $V_0$ 与资产波动率 $\\sigma_V$ 无法直接在市场交易中观测。"
            "通过联立求解两条 Merton 非线性方程，即可由可观测的股权市值 $E_0$ 与股权波动率 $\\sigma_E$ 精确反推 $(V_0, \\sigma_V)$。"
        ),
        "sidebar_header": "Merton 模型与校准参数",
        "mode_label": "输入工作模式",
        "mode_calibrate": "从股权市场反推校准 (E₀, σ_E → V₀, σ_V)",
        "mode_direct": "直接输入公司资产参数 (V₀, σ_V → E₀, σ_E)",
        "presets_label": "一键载入典型信用情景",
        "preset_textbook": "教科书校准算例 (E=40, D=70)",
        "preset_ig": "投资级企业（低杠杆）",
        "preset_hy": "高收益 / 高杠杆企业",
        "preset_distressed": "困境企业（极高杠杆）",
        "inputs_header": "公司与市场参数",
        "inp_E0": "观测股权市值 (E₀)",
        "inp_sigE": "观测股权波动率 σ_E (%)",
        "inp_V0": "公司资产现值 (V₀)",
        "inp_sigV": "公司资产波动率 σ_V (%)",
        "inp_D": "债务面值 (D)",
        "inp_T": "债务到期期限 T（年）",
        "inp_r": "无风险利率 r (%)",
        "inp_muV": "真实世界资产漂移率 μ_V (%)",
        "display_header": "图表与模拟设置",
        "max_mat_label": "信用利差曲线最大期限（年）",
        "mc_paths_label": "GBM 模拟路径数 (Seed 42)",
        "err_positive_params": "所有资产/股权价格、债务面值、到期期限与波动率必须严格大于 0。",
        "err_calib_failed": "当前输入参数未能完成校准收敛，请适当调整股权价值或波动率。",
        "sec1_header": "1. 结构化信用估值与参数校准结果",
        "sec1_desc_calib": "通过带阻尼的二维牛顿-拉夫逊法联立求解两条 Merton 方程，由可观测股权数据 (E₀, σ_E) 反推出资产价值 V₀ 与资产波动率 σ_V。",
        "sec1_desc_direct": "由公司总资产价值 V₀ 与资产波动率 σ_V 直接计算股权价值、风险债务、信用利差与违约概率。",
        "metric_V0": "公司资产价值 (V₀)",
        "metric_sigV": "资产波动率 (σ_V)",
        "metric_E0": "股权价值 (E₀)",
        "metric_B": "风险债务价值 (B)",
        "metric_spread": "信用利差 (bps)",
        "metric_pd_rn": "风险中性违约概率",
        "summary_tbl_item": "Merton 信用风险指标",
        "summary_tbl_val": "数值",
        "lbl_lev_face": "面值杠杆率 (D / V₀)",
        "lbl_lev_pv": "准债务杠杆率 (D·e^(-rT) / V₀)",
        "lbl_rf_debt": "无风险债务现值 (D·e^(-rT))",
        "lbl_def_put": "违约看跌期权价值 (D·e^(-rT) - B)",
        "lbl_dd_rn": "风险中性违约距离 (d₂)",
        "lbl_pd_rn": "风险中性违约概率 Φ(-d₂)",
        "lbl_dd_phys": "真实世界违约距离（使用 μ_V）",
        "lbl_pd_phys": "真实世界违约概率（使用 μ_V）",
        "lbl_yield_debt": "风险债券隐含到期收益率 y(T)",
        "lbl_spread_bps": "信用利差 s(T) = y(T) - r",
        "lbl_recovery": "违约条件下预期回收率（风险中性）",
        "lbl_elasticity": "股权对资产弹性 Ω_E = V·Δ/E",
        "calib_expander": "展开查看二维牛顿法校准迭代轨迹与二分法核验",
        "calib_summary_caption": (
            "求解器：{method} 经过 {iters} 次迭代收敛 | "
            "独立一维嵌套二分法核验差值：|ΔV₀| = {dv:.2e}，|Δσ_V| = {ds:.2e}（{bis_iters} 步）。"
        ),
        "col_iter": "迭代步",
        "col_v": "资产 V₀",
        "col_sigv": "资产 σ_V (%)",
        "col_err_e": "|E(V,σ_V) - E₀|",
        "col_err_sige": "|σ_E(V,σ_V) - σ_E|",
        "sec2_header": "2. 信用利差期限结构与资本结构估值",
        "sec2_desc": (
            "左图：不同杠杆水平下的 Merton 信用利差期限结构 s(T)——健康企业呈现经典的驼峰形态（极短期接近 0，中期抬升后回落），"
            "而高杠杆困境企业呈短端高企的倒挂形态；右图：股权（看涨期权）与风险债务（封顶收益）随公司资产价值的拆分关系。"
        ),
        "sec3_header": "3. Seed-42 公司资产 GBM 模拟与到期违约分布",
        "sec3_desc": "使用固定随机种子（seed=42）模拟风险中性公司资产路径 V_t 与到期债务违约线 D，直观展示 V_T < D 时的违约尾部区域。",
        "mc_caption": (
            "对偶风险中性蒙特卡洛（seed=42, N={n:,}）："
            "MC 股权 = {eq:.4f} ± {eq_se:.4f}（精确 {eq_ex:.4f}）| "
            "MC 风险债务 = {db:.4f} ± {db_se:.4f}（精确 {db_ex:.4f}）| "
            "MC 违约概率 = {pd:.2f}% ± {pd_se:.2f}%（精确 {pd_ex:.2f}%）"
        ),
        "sec4_header": "4. 数值验证面板 — 参考值与误差校验",
        "verif_intro": (
            "本面板实时检验 Merton 信用模型的四项核心数学性质："
            "(1) 股权 + 债务 = 公司资产恒等式；"
            "(2) 校准参数精确还原输入的股权市值与股权波动率；"
            "(3) 杠杆趋于 0 时违约概率趋于 0；"
            "(4) 与独立 Black-Scholes 期权公式交叉核验。"
        ),
        "badge_pass": "通过 PASS",
        "badge_fail": "异常 / 未通过",
        "verif_metric": "校验项 / 指标",
        "verif_ref": "参考值 / 理论目标",
        "verif_computed": "计算结果",
        "verif_error": "绝对误差",
        "verif_status": "状态",
        "check1_title": "校验 1 — 股权 + 债务 = 公司资产恒等式 (E + B = V₀)",
        "check1_desc": "分别由看涨公式计算股权 E、由 D·e^(-rT)·Φ(d₂) + V₀·Φ(-d₁) 独立计算风险债务 B，检验 E + B = V₀ 与 B = D·e^(-rT) - Put_BS。",
        "lbl_c1_curr": "当前企业：E + B vs. V₀",
        "lbl_c1_put": "当前企业：B vs. (无风险债务 - 违约看跌期权)",
        "lbl_c1_bench": "教科书算例 (E=40, D=70)：E + B vs. V₀",
        "check2_title": "校验 2 — 校准参数回代还原输入股权价值与股权波动率",
        "check2_desc": "将校准所得 (V̂₀, σ̂_V) 重新代入 Merton 股权价值与股权波动率公式，在当前参数与教科书算例（E₀=40, σ_E=40%, D=70, T=1, r=5%）上检验回代误差，并与独立一维二分法对比。",
        "lbl_c2_curr_e": "当前企业：回代股权价值 E(V̂₀, σ̂_V) vs. 输入 E₀",
        "lbl_c2_curr_sige": "当前企业：回代股权波动率 σ_E(V̂₀, σ̂_V) vs. 输入 σ_E",
        "lbl_c2_curr_bis": "当前企业：二维牛顿法 vs. 一维二分法 |ΔV₀| + |Δσ_V|",
        "lbl_c2_bench_e": "教科书算例：回代股权价值 vs. E₀ = 40.0",
        "lbl_c2_bench_sige": "教科书算例：回代股权波动率 vs. 40.0%",
        "lbl_c2_bench_bis": "教科书算例：二维牛顿法 vs. 一维二分法 |ΔV₀| + |Δσ_V|",
        "check3_title": "校验 3 — 杠杆率趋于 0 时违约概率趋于 0",
        "check3_desc": "固定当前 V₀、σ_V、T、r，将杠杆率 D / V₀ 从 0.80 逐步降至接近 0，检验违约概率与信用利差单调递减并收敛到 0。",
        "c3_col_lev": "杠杆率 (D / V₀)",
        "c3_col_d": "债务面值 D",
        "c3_col_dd": "违约距离 d₂",
        "c3_col_pd": "风险中性违约概率",
        "c3_col_spread": "信用利差 (bps)",
        "lbl_c3_mono": "违约概率随杠杆下降单调递减 (0.80 → 0.01)",
        "lbl_c3_limit": "极低杠杆极限违约概率 (D/V₀ = {lev:.1e})",
        "check4_title": "校验 4 — Black-Scholes 股权公式交叉核验",
        "check4_desc": "在 S = V₀、K = D、σ = σ_V 下将 Merton 股权、违约看跌期权与股权 Delta 与独立 Black-Scholes 公式逐项比对，并附带 Seed-42 蒙特卡洛核验。",
        "lbl_c4_eq": "Merton 股权 E vs. Black-Scholes Call(V₀, D, T, r, σ_V)",
        "lbl_c4_debt_put": "Merton 违约看跌 (D·e^(-rT) - B) vs. BS Put(V₀, D, T, r, σ_V)",
        "lbl_c4_delta": "Merton ∂E/∂V vs. Black-Scholes Call Delta Φ(d₁)",
        "lbl_c4_mc_eq": "Seed-42 蒙特卡洛股权贴现收益 vs. 精确股权（3 SE 容差）",
        "lbl_c4_mc_pd": "Seed-42 蒙特卡洛违约概率 vs. 精确 Φ(-d₂)（3 SE 容差）",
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


def plot_spread_and_capital_structure(merton_res, max_mat, use_zh_labels):
    """
    Dual-panel plot:
      Left:  Merton credit spread term structure s(T) in bps vs maturity across leverage regimes.
      Right: Equity (Call), Risky Debt, and Total Asset value vs firm asset value V.
    """
    V0 = merton_res["V0"]
    sigma_V = merton_res["sigma_V"]
    D = merton_res["D"]
    T_curr = merton_res["T"]
    r = merton_res["r"]

    t_grid = np.linspace(0.15, float(max_mat), 140)
    sp_curr = [merton_forward(V0, sigma_V, D, float(tm), r)["credit_spread"] * 1e4 for tm in t_grid]
    sp_low = [merton_forward(V0, sigma_V, 0.40 * V0, float(tm), r)["credit_spread"] * 1e4 for tm in t_grid]
    sp_high = [merton_forward(V0, sigma_V, 0.90 * V0, float(tm), r)["credit_spread"] * 1e4 for tm in t_grid]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.5), dpi=120)

    # Left: Credit spread term structure
    ax1.plot(
        t_grid,
        sp_curr,
        color="#2563EB",
        linewidth=2.5,
        label=(
            f"当前企业 (D/V₀={D / V0:.2f})" if use_zh_labels else f"Current Firm (D/V₀={D / V0:.2f})"
        ),
    )
    ax1.plot(
        t_grid,
        sp_low,
        color="#059669",
        linewidth=1.7,
        linestyle="--",
        label=("低杠杆参考 (D/V₀=0.40)" if use_zh_labels else "Low Leverage Ref (D/V₀=0.40)"),
    )
    ax1.plot(
        t_grid,
        sp_high,
        color="#DC2626",
        linewidth=1.7,
        linestyle="-.",
        label=("高杠杆参考 (D/V₀=0.90)" if use_zh_labels else "High Leverage Ref (D/V₀=0.90)"),
    )
    if T_curr <= max_mat:
        ax1.scatter(
            [T_curr],
            [merton_res["credit_spread"] * 1e4],
            color="#2563EB",
            edgecolors="#111827",
            s=75,
            zorder=6,
        )

    ax1.set_title(
        "Merton 信用利差期限结构 s(T)" if use_zh_labels else "Merton Credit Spread Curve vs. Maturity",
        fontsize=11,
        fontweight="bold",
    )
    ax1.set_xlabel("债务到期期限 T（年）" if use_zh_labels else "Debt Maturity T (Years)")
    ax1.set_ylabel("信用利差 (bps)" if use_zh_labels else "Credit Spread (bps)")
    ax1.grid(True, linestyle=":", alpha=0.55)
    ax1.legend(frameon=True, fontsize=8.2)

    # Right: Capital structure decomposition vs Asset Value V
    v_max = max(V0 * 1.8, D * 2.0)
    v_grid = np.linspace(max(0.05 * D, 1e-3), v_max, 180)
    eq_vals = [merton_forward(float(vv), sigma_V, D, T_curr, r)["equity"] for vv in v_grid]
    debt_vals = [merton_forward(float(vv), sigma_V, D, T_curr, r)["debt"] for vv in v_grid]

    ax2.plot(
        v_grid,
        eq_vals,
        color="#2563EB",
        linewidth=2.3,
        label=("股权价值 E(V)（看涨期权）" if use_zh_labels else "Equity Value E(V) (Call)"),
    )
    ax2.plot(
        v_grid,
        debt_vals,
        color="#059669",
        linewidth=2.3,
        label=("风险债务 B(V) = D·e^(-rT) - Put" if use_zh_labels else "Risky Debt B(V)"),
    )
    ax2.plot(
        v_grid,
        v_grid,
        color="#9CA3AF",
        linewidth=1.3,
        linestyle=":",
        label=("总资产 V = E + B" if use_zh_labels else "Total Assets V = E + B"),
    )
    ax2.axhline(
        merton_res["rf_debt"],
        color="#D97706",
        linewidth=1.3,
        linestyle="--",
        label=(f"无风险债务上限 = {merton_res['rf_debt']:.2f}" if use_zh_labels else f"Risk-Free Debt Cap = {merton_res['rf_debt']:.2f}"),
    )
    ax2.axvline(V0, color="#374151", linewidth=1.2, linestyle=":")
    ax2.scatter([V0, V0], [merton_res["equity"], merton_res["debt"]], color=["#2563EB", "#059669"], s=60, zorder=6)

    ax2.set_title(
        f"资本结构价值拆分（T = {T_curr:g} 年）" if use_zh_labels else f"Capital Structure Split vs. Asset Value (T = {T_curr:g}y)",
        fontsize=11,
        fontweight="bold",
    )
    ax2.set_xlabel("公司资产现值 V" if use_zh_labels else "Firm Asset Value (V)")
    ax2.set_ylabel("证券价值" if use_zh_labels else "Claim Value")
    ax2.grid(True, linestyle=":", alpha=0.55)
    ax2.legend(frameon=True, fontsize=8.0)

    fig.tight_layout()
    return fig


def plot_gbm_paths_and_default_tail(mc_res, merton_res, use_zh_labels):
    """
    Dual-panel Seed-42 GBM chart:
      Left:  Sample firm asset paths V_t color-coded by survival vs default at maturity T.
      Right: Terminal asset distribution V_T with shaded default tail V_T < D.
    """
    paths = mc_res["sample_paths"]
    T = merton_res["T"]
    D = merton_res["D"]
    t_grid = np.linspace(0.0, T, mc_res["n_steps"] + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.3), dpi=120)

    # Left: Sample paths
    lbl_def_added = False
    lbl_surv_added = False
    for idx in range(paths.shape[0]):
        is_def = paths[idx, -1] < D
        if is_def:
            lbl = ("到期违约路径 (V_T < D)" if use_zh_labels else "Defaulted Path (V_T < D)") if not lbl_def_added else None
            lbl_def_added = True
            ax1.plot(t_grid, paths[idx], color="#DC2626", linewidth=1.35, alpha=0.80, label=lbl)
        else:
            lbl = ("安全存续路径 (V_T >= D)" if use_zh_labels else "Survived Path (V_T >= D)") if not lbl_surv_added else None
            lbl_surv_added = True
            ax1.plot(t_grid, paths[idx], color="#2563EB", linewidth=0.95, alpha=0.50, label=lbl)

    ax1.axhline(
        D,
        color="#111827",
        linestyle="--",
        linewidth=2.0,
        label=(f"债务面值违约线 D = {D:.2f}" if use_zh_labels else f"Debt Default Barrier D = {D:.2f}"),
    )
    ax1.set_title(
        "风险中性公司资产路径模拟（Seed = 42）" if use_zh_labels else "Simulated Risk-Neutral Asset Paths (Seed = 42)",
        fontsize=10.8,
        fontweight="bold",
    )
    ax1.set_xlabel("时间 t（年）" if use_zh_labels else "Time t (Years)")
    ax1.set_ylabel("公司资产价值 V(t)" if use_zh_labels else "Firm Asset Value V(t)")
    ax1.grid(True, linestyle=":", alpha=0.55)
    ax1.legend(frameon=True, fontsize=8.0)

    # Right: Terminal V_T histogram with default region shaded in red
    vt = mc_res["hist_vt"]
    lo_q = min(float(np.percentile(vt, 0.5)), D * 0.6)
    hi_q = max(float(np.percentile(vt, 98.5)), D * 1.25)
    bins = np.linspace(max(0.0, lo_q), hi_q, 48)
    counts, edges = np.histogram(vt, bins=bins, density=True)
    centers = 0.5 * (edges[:-1] + edges[1:])
    widths = np.diff(edges)

    colors = ["#EF4444" if c < D else "#2563EB" for c in centers]
    ax2.bar(centers, counts, width=widths * 0.92, color=colors, alpha=0.70)
    ax2.axvline(D, color="#111827", linestyle="--", linewidth=2.0, label=f"D = {D:.2f}")
    ax2.bar([], [], color="#EF4444", alpha=0.70, label=(f"违约尾部 (精确 PD = {merton_res['pd_rn'] * 100.0:.2f}%)" if use_zh_labels else f"Default Tail (Exact PD = {merton_res['pd_rn'] * 100.0:.2f}%)"))
    ax2.bar([], [], color="#2563EB", alpha=0.70, label=("存续区域 (V_T >= D)" if use_zh_labels else "Survival Region (V_T >= D)"))

    ax2.set_title(
        "到期资产价值分布 V_T 与违约尾部" if use_zh_labels else "Terminal Asset Value Distribution V_T & Default Tail",
        fontsize=10.8,
        fontweight="bold",
    )
    ax2.set_xlabel("到期资产价值 V_T" if use_zh_labels else "Terminal Asset Value (V_T)")
    ax2.set_ylabel("概率密度" if use_zh_labels else "Density")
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
    st.session_state["inp_mode"] = cfg["mode"]
    st.session_state["inp_E0"] = float(cfg["E0"])
    st.session_state["inp_sigE_pct"] = float(cfg["sigE_pct"])
    st.session_state["inp_V0"] = float(cfg["V0"])
    st.session_state["inp_sigV_pct"] = float(cfg["sigV_pct"])
    st.session_state["inp_D"] = float(cfg["D"])
    st.session_state["inp_T"] = float(cfg["T"])
    st.session_state["inp_r_pct"] = float(cfg["r_pct"])
    st.session_state["inp_muV_pct"] = float(cfg["muV_pct"])


def init_session_state():
    """Initialize widget defaults cleanly on first load."""
    if "lang" not in st.session_state:
        st.session_state["lang"] = "en"
    if "inp_max_mat" not in st.session_state:
        st.session_state["inp_max_mat"] = 10
    if "inp_mc_paths" not in st.session_state:
        st.session_state["inp_mc_paths"] = 20000
    if "lab_i_initialized" not in st.session_state:
        apply_preset("textbook")
        st.session_state["lab_i_initialized"] = True


def cb_load_preset(preset_key):
    apply_preset(preset_key)


# =============================================================================
# 6. Main Streamlit Application
# =============================================================================

def main():
    st.set_page_config(
        page_title="#13 · Merton Credit Risk",
        page_icon="🏦",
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

        st.radio(
            t["mode_label"],
            options=["calibrate", "direct"],
            format_func=lambda m: t["mode_calibrate"] if m == "calibrate" else t["mode_direct"],
            key="inp_mode",
        )

        st.markdown(f"**{t['presets_label']}**")
        st.button(t["preset_textbook"], on_click=cb_load_preset, args=("textbook",))
        st.button(t["preset_ig"], on_click=cb_load_preset, args=("ig",))
        st.button(t["preset_hy"], on_click=cb_load_preset, args=("hy",))
        st.button(t["preset_distressed"], on_click=cb_load_preset, args=("distressed",))

        st.divider()
        st.subheader(t["inputs_header"])

        if st.session_state["inp_mode"] == "calibrate":
            st.number_input(
                t["inp_E0"],
                min_value=0.01,
                max_value=1000000.0,
                step=1.0,
                format="%.2f",
                key="inp_E0",
            )
            st.number_input(
                t["inp_sigE"],
                min_value=1.0,
                max_value=300.0,
                step=1.0,
                format="%.2f",
                key="inp_sigE_pct",
            )
        else:
            st.number_input(
                t["inp_V0"],
                min_value=0.01,
                max_value=1000000.0,
                step=1.0,
                format="%.2f",
                key="inp_V0",
            )
            st.number_input(
                t["inp_sigV"],
                min_value=0.5,
                max_value=200.0,
                step=1.0,
                format="%.2f",
                key="inp_sigV_pct",
            )

        st.number_input(
            t["inp_D"],
            min_value=0.01,
            max_value=1000000.0,
            step=1.0,
            format="%.2f",
            key="inp_D",
        )
        st.number_input(
            t["inp_T"],
            min_value=0.10,
            max_value=20.0,
            step=0.25,
            format="%.2f",
            key="inp_T",
        )
        st.number_input(
            t["inp_r"],
            min_value=-2.0,
            max_value=25.0,
            step=0.25,
            format="%.2f",
            key="inp_r_pct",
        )
        st.number_input(
            t["inp_muV"],
            min_value=-10.0,
            max_value=30.0,
            step=0.50,
            format="%.2f",
            key="inp_muV_pct",
        )

        st.divider()
        st.subheader(t["display_header"])
        st.slider(t["max_mat_label"], min_value=3, max_value=20, step=1, key="inp_max_mat")
        st.slider(t["mc_paths_label"], min_value=2000, max_value=40000, step=2000, key="inp_mc_paths")

    mode = st.session_state["inp_mode"]
    D = float(st.session_state["inp_D"])
    T = float(st.session_state["inp_T"])
    r = float(st.session_state["inp_r_pct"]) / 100.0
    mu_V = float(st.session_state["inp_muV_pct"]) / 100.0
    max_mat = int(st.session_state["inp_max_mat"])
    mc_paths = int(st.session_state["inp_mc_paths"])

    # -------------------------------------------------------------------------
    # Input Validation & Core Solve
    # -------------------------------------------------------------------------
    if mode == "calibrate":
        E0_in = float(st.session_state["inp_E0"])
        sigE_in = float(st.session_state["inp_sigE_pct"]) / 100.0
        if E0_in <= 0.0 or sigE_in <= 0.0 or D <= 0.0 or T <= 0.0:
            st.error(t["err_positive_params"])
            return

        calib_res = calibrate_merton_newton(E0_in, sigE_in, D, T, r)
        calib_bis = calibrate_merton_bisection(E0_in, sigE_in, D, T, r)
        if not calib_res["converged"]:
            st.error(t["err_calib_failed"])
            return

        V0 = calib_res["V0"]
        sigma_V = calib_res["sigma_V"]
        merton_res = merton_forward(V0, sigma_V, D, T, r, mu_V=mu_V)
    else:
        V0 = float(st.session_state["inp_V0"])
        sigma_V = float(st.session_state["inp_sigV_pct"]) / 100.0
        if V0 <= 0.0 or sigma_V <= 0.0 or D <= 0.0 or T <= 0.0:
            st.error(t["err_positive_params"])
            return

        merton_res = merton_forward(V0, sigma_V, D, T, r, mu_V=mu_V)
        E0_in = merton_res["equity"]
        sigE_in = merton_res["sigma_E"]
        calib_res = calibrate_merton_newton(E0_in, sigE_in, D, T, r)
        calib_bis = calibrate_merton_bisection(E0_in, sigE_in, D, T, r)

    mc_res = simulate_merton_gbm(V0, sigma_V, D, T, r, n_paths=mc_paths, n_steps=50, seed=MC_SEED)

    # -------------------------------------------------------------------------
    # Section 1: Structural Credit Valuation & Calibration Snapshot
    # -------------------------------------------------------------------------
    st.header(t["sec1_header"])
    st.markdown(t["sec1_desc_calib"] if mode == "calibrate" else t["sec1_desc_direct"])

    m1, m2, m3, m4, m5, m6 = st.columns(6)
    m1.metric(t["metric_V0"], f"{merton_res['V0']:.4f}")
    m2.metric(t["metric_sigV"], f"{merton_res['sigma_V'] * 100.0:.2f}%")
    m3.metric(t["metric_E0"], f"{merton_res['equity']:.4f}")
    m4.metric(t["metric_B"], f"{merton_res['debt']:.4f}")
    m5.metric(t["metric_spread"], f"{merton_res['credit_spread'] * 1e4:.2f}")
    m6.metric(t["metric_pd_rn"], f"{merton_res['pd_rn'] * 100.0:.2f}%")

    summary_rows = [
        [t["lbl_lev_face"], f"{merton_res['leverage_face'] * 100.0:.2f}%"],
        [t["lbl_lev_pv"], f"{merton_res['leverage_pv'] * 100.0:.2f}%"],
        [t["lbl_rf_debt"], f"{merton_res['rf_debt']:.6f}"],
        [t["lbl_def_put"], f"{merton_res['default_put']:.6f}"],
        [t["lbl_dd_rn"], f"{merton_res['dd_rn']:+.4f}"],
        [t["lbl_pd_rn"], f"{merton_res['pd_rn'] * 100.0:.4f}%"],
        [t["lbl_dd_phys"], f"{merton_res['dd_phys']:+.4f}"],
        [t["lbl_pd_phys"], f"{merton_res['pd_phys'] * 100.0:.4f}%"],
        [t["lbl_yield_debt"], f"{merton_res['debt_yield'] * 100.0:.4f}%"],
        [t["lbl_spread_bps"], f"{merton_res['credit_spread'] * 1e4:.2f} bps"],
        [t["lbl_recovery"], f"{merton_res['expected_recovery'] * 100.0:.2f}%"],
        [t["lbl_elasticity"], f"{merton_res['elasticity']:.4f}x"],
    ]
    render_markdown_table(
        [t["summary_tbl_item"], t["summary_tbl_val"]],
        summary_rows,
        alignments=["left", "right"],
    )

    with st.expander(t["calib_expander"], expanded=False):
        dv_bis = abs(calib_res["V0"] - calib_bis["V0"])
        ds_bis = abs(calib_res["sigma_V"] - calib_bis["sigma_V"])
        st.caption(
            t["calib_summary_caption"].format(
                method=calib_res["method"],
                iters=calib_res["iterations"],
                dv=dv_bis,
                ds=ds_bis,
                bis_iters=calib_bis["iterations"],
            )
        )
        if calib_res.get("history"):
            hist_rows = [
                [
                    row["iter"],
                    f"{row['V']:.8f}",
                    f"{row['sigma_V'] * 100.0:.6f}",
                    f"{row['err_E']:.2e}",
                    f"{row['err_sigma_E']:.2e}",
                ]
                for row in calib_res["history"]
            ]
            render_markdown_table(
                [t["col_iter"], t["col_v"], t["col_sigv"], t["col_err_e"], t["col_err_sige"]],
                hist_rows,
                alignments=["right", "right", "right", "right", "right"],
            )

    st.divider()

    # -------------------------------------------------------------------------
    # Section 2: Credit Spread Term Structure & Capital Structure Split
    # -------------------------------------------------------------------------
    st.header(t["sec2_header"])
    st.markdown(t["sec2_desc"])

    fig_spread = plot_spread_and_capital_structure(merton_res, max_mat, use_zh_plot)
    st.pyplot(fig_spread)
    plt.close(fig_spread)

    st.divider()

    # -------------------------------------------------------------------------
    # Section 3: Seed-42 Firm Asset GBM Simulation & Default Distribution
    # -------------------------------------------------------------------------
    st.header(t["sec3_header"])
    st.markdown(t["sec3_desc"])

    fig_mc = plot_gbm_paths_and_default_tail(mc_res, merton_res, use_zh_plot)
    st.pyplot(fig_mc)
    plt.close(fig_mc)

    st.caption(
        t["mc_caption"].format(
            n=mc_res["n_paths"],
            eq=mc_res["eq_mc"],
            eq_se=mc_res["eq_se"],
            eq_ex=merton_res["equity"],
            db=mc_res["debt_mc"],
            db_se=mc_res["debt_se"],
            db_ex=merton_res["debt"],
            pd=mc_res["pd_mc"] * 100.0,
            pd_se=mc_res["pd_se"] * 100.0,
            pd_ex=merton_res["pd_rn"] * 100.0,
        )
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

    # Run independent textbook calibration benchmark for Checks 1 & 2
    tb = TEXTBOOK_CALIB_BENCH
    tb_calib = calibrate_merton_newton(tb["E0"], tb["sigma_E"], tb["D"], tb["T"], tb["r"])
    tb_bis = calibrate_merton_bisection(tb["E0"], tb["sigma_E"], tb["D"], tb["T"], tb["r"])
    tb_merton = merton_forward(tb_calib["V0"], tb_calib["sigma_V"], tb["D"], tb["T"], tb["r"], mu_V=tb["mu_V"])

    # --- Check 1: Equity + Debt = Asset Value Identity ---
    st.subheader(t["check1_title"])
    st.caption(t["check1_desc"])

    eb_sum_curr = merton_res["equity"] + merton_res["debt"]
    err_eb_curr = abs(eb_sum_curr - merton_res["V0"])

    b_from_put_curr = merton_res["rf_debt"] - merton_res["default_put"]
    err_b_put_curr = abs(merton_res["debt"] - b_from_put_curr)

    eb_sum_tb = tb_merton["equity"] + tb_merton["debt"]
    err_eb_tb = abs(eb_sum_tb - tb_merton["V0"])

    c1_rows = [
        [
            t["lbl_c1_curr"],
            f"{merton_res['V0']:.10f}",
            f"{eb_sum_curr:.10f}",
            f"{err_eb_curr:.2e}",
            t["badge_pass"] if err_eb_curr < 1e-10 * max(1.0, merton_res["V0"]) else t["badge_fail"],
        ],
        [
            t["lbl_c1_put"],
            f"{b_from_put_curr:.10f}",
            f"{merton_res['debt']:.10f}",
            f"{err_b_put_curr:.2e}",
            t["badge_pass"] if err_b_put_curr < 1e-10 * max(1.0, merton_res["V0"]) else t["badge_fail"],
        ],
        [
            t["lbl_c1_bench"],
            f"{tb_merton['V0']:.10f}",
            f"{eb_sum_tb:.10f}",
            f"{err_eb_tb:.2e}",
            t["badge_pass"] if err_eb_tb < 1e-10 * max(1.0, tb_merton["V0"]) else t["badge_fail"],
        ],
    ]
    render_markdown_table(
        [t["verif_metric"], t["verif_ref"], t["verif_computed"], t["verif_error"], t["verif_status"]],
        c1_rows,
        alignments=["left", "right", "right", "right", "center"],
    )

    # --- Check 2: Calibrated Parameters Reproduce Input Equity Value & Volatility ---
    st.subheader(t["check2_title"])
    st.caption(t["check2_desc"])

    recomp_curr = merton_forward(calib_res["V0"], calib_res["sigma_V"], D, T, r)
    err_c2_e = abs(recomp_curr["equity"] - E0_in)
    err_c2_s = abs(recomp_curr["sigma_E"] - sigE_in)
    err_c2_bis = abs(calib_res["V0"] - calib_bis["V0"]) + abs(calib_res["sigma_V"] - calib_bis["sigma_V"])

    recomp_tb = merton_forward(tb_calib["V0"], tb_calib["sigma_V"], tb["D"], tb["T"], tb["r"])
    err_tb_e = abs(recomp_tb["equity"] - tb["E0"])
    err_tb_s = abs(recomp_tb["sigma_E"] - tb["sigma_E"])
    err_tb_bis = abs(tb_calib["V0"] - tb_bis["V0"]) + abs(tb_calib["sigma_V"] - tb_bis["sigma_V"])

    c2_rows = [
        [
            t["lbl_c2_curr_e"],
            f"{E0_in:.8f}",
            f"{recomp_curr['equity']:.8f}",
            f"{err_c2_e:.2e}",
            t["badge_pass"] if err_c2_e < 1e-8 * max(1.0, E0_in) else t["badge_fail"],
        ],
        [
            t["lbl_c2_curr_sige"],
            f"{sigE_in * 100.0:.8f}%",
            f"{recomp_curr['sigma_E'] * 100.0:.8f}%",
            f"{err_c2_s:.2e}",
            t["badge_pass"] if err_c2_s < 1e-8 else t["badge_fail"],
        ],
        [
            t["lbl_c2_curr_bis"],
            "0.00000000",
            f"{err_c2_bis:.2e}",
            f"{err_c2_bis:.2e}",
            t["badge_pass"] if err_c2_bis < 1e-7 * max(1.0, calib_res["V0"]) else t["badge_fail"],
        ],
        [
            t["lbl_c2_bench_e"],
            f"{tb['E0']:.8f}",
            f"{recomp_tb['equity']:.8f}",
            f"{err_tb_e:.2e}",
            t["badge_pass"] if err_tb_e < 1e-8 else t["badge_fail"],
        ],
        [
            t["lbl_c2_bench_sige"],
            f"{tb['sigma_E'] * 100.0:.8f}%",
            f"{recomp_tb['sigma_E'] * 100.0:.8f}%",
            f"{err_tb_s:.2e}",
            t["badge_pass"] if err_tb_s < 1e-8 else t["badge_fail"],
        ],
        [
            t["lbl_c2_bench_bis"],
            "0.00000000",
            f"{err_tb_bis:.2e}",
            f"{err_tb_bis:.2e}",
            t["badge_pass"] if err_tb_bis < 1e-7 * max(1.0, tb_calib["V0"]) else t["badge_fail"],
        ],
    ]
    render_markdown_table(
        [t["verif_metric"], t["verif_ref"], t["verif_computed"], t["verif_error"], t["verif_status"]],
        c2_rows,
        alignments=["left", "right", "right", "right", "center"],
    )

    # --- Check 3: Default Probability -> 0 as Leverage -> 0 ---
    st.subheader(t["check3_title"])
    st.caption(t["check3_desc"])

    # Choose asymptotic low leverage deep enough that d2 >= 8 even under high vol / long T
    tiny_lev = min(1e-4, math.exp(-(8.5 * sigma_V * math.sqrt(T) + abs(r - 0.5 * sigma_V * sigma_V) * T)))
    tiny_lev = max(tiny_lev, 1e-120)
    lev_sweep = [0.80, 0.50, 0.25, 0.10, 0.01, tiny_lev]

    c3_sweep_rows = []
    sweep_pds = []
    for lev in lev_sweep:
        d_lev = V0 * lev
        m_lev = merton_forward(V0, sigma_V, d_lev, T, r)
        sweep_pds.append(m_lev["pd_rn"])
        lev_str = f"{lev:.2f}" if lev >= 0.01 else f"{lev:.1e}"
        d_str = f"{d_lev:.4f}" if d_lev >= 0.01 else f"{d_lev:.2e}"
        pd_str = f"{m_lev['pd_rn'] * 100.0:.4f}%" if m_lev["pd_rn"] >= 1e-6 else f"{m_lev['pd_rn']:.2e}"
        sp_str = f"{m_lev['credit_spread'] * 1e4:.2f}" if m_lev["credit_spread"] >= 1e-8 else f"{m_lev['credit_spread'] * 1e4:.2e}"
        c3_sweep_rows.append([lev_str, d_str, f"{m_lev['dd_rn']:+.4f}", pd_str, sp_str])

    render_markdown_table(
        [t["c3_col_lev"], t["c3_col_d"], t["c3_col_dd"], t["c3_col_pd"], t["c3_col_spread"]],
        c3_sweep_rows,
        alignments=["right", "right", "right", "right", "right"],
    )

    mono_pd_ok = all(sweep_pds[i + 1] <= sweep_pds[i] for i in range(len(sweep_pds) - 1)) and (
        sweep_pds[-1] < sweep_pds[0]
    )
    limit_pd = sweep_pds[-1]

    render_markdown_table(
        [t["verif_metric"], t["verif_ref"], t["verif_computed"], t["verif_error"], t["verif_status"]],
        [
            [
                t["lbl_c3_mono"],
                "PD(0.80) >= ... >= PD(tiny)",
                f"{sweep_pds[0] * 100.0:.2f}% → {limit_pd:.2e}",
                "Monotonic" if mono_pd_ok else "Non-monotonic",
                t["badge_pass"] if mono_pd_ok else t["badge_fail"],
            ],
            [
                t["lbl_c3_limit"].format(lev=tiny_lev),
                "< 1e-12 (→ 0)",
                f"{limit_pd:.2e}",
                f"{limit_pd:.2e}",
                t["badge_pass"] if limit_pd < 1e-12 else t["badge_fail"],
            ],
        ],
        alignments=["left", "right", "right", "right", "center"],
    )

    # --- Check 4: Black-Scholes Equity Formula Cross-Check ---
    st.subheader(t["check4_title"])
    st.caption(t["check4_desc"])

    bs_c = bs_call_price(V0, D, T, r, sigma_V)
    bs_p = bs_put_price(V0, D, T, r, sigma_V)
    bs_d = bs_call_delta(V0, D, T, r, sigma_V)

    err_bs_eq = abs(merton_res["equity"] - bs_c)
    err_bs_put = abs((merton_res["rf_debt"] - merton_res["debt"]) - bs_p)
    err_bs_delta = abs(merton_res["delta_E"] - bs_d)

    err_mc_eq = abs(mc_res["eq_mc"] - merton_res["equity"])
    tol_mc_eq = max(3.0 * mc_res["eq_se"], 1e-6)
    err_mc_pd = abs(mc_res["pd_mc"] - merton_res["pd_rn"])
    tol_mc_pd = max(3.0 * mc_res["pd_se"], 1e-4)

    c4_rows = [
        [
            t["lbl_c4_eq"],
            f"{bs_c:.10f}",
            f"{merton_res['equity']:.10f}",
            f"{err_bs_eq:.2e}",
            t["badge_pass"] if err_bs_eq < 1e-11 * max(1.0, V0) else t["badge_fail"],
        ],
        [
            t["lbl_c4_debt_put"],
            f"{bs_p:.10f}",
            f"{merton_res['rf_debt'] - merton_res['debt']:.10f}",
            f"{err_bs_put:.2e}",
            t["badge_pass"] if err_bs_put < 1e-11 * max(1.0, V0) else t["badge_fail"],
        ],
        [
            t["lbl_c4_delta"],
            f"{bs_d:.10f}",
            f"{merton_res['delta_E']:.10f}",
            f"{err_bs_delta:.2e}",
            t["badge_pass"] if err_bs_delta < 1e-12 else t["badge_fail"],
        ],
        [
            t["lbl_c4_mc_eq"],
            f"{merton_res['equity']:.5f} (±{tol_mc_eq:.5f})",
            f"{mc_res['eq_mc']:.5f}",
            f"{err_mc_eq:.5f} ({err_mc_eq / max(mc_res['eq_se'], 1e-12):.2f} SE)",
            t["badge_pass"] if err_mc_eq <= tol_mc_eq else t["badge_fail"],
        ],
        [
            t["lbl_c4_mc_pd"],
            f"{merton_res['pd_rn'] * 100.0:.3f}% (±{tol_mc_pd * 100.0:.3f}%)",
            f"{mc_res['pd_mc'] * 100.0:.3f}%",
            f"{err_mc_pd * 100.0:.3f}% ({err_mc_pd / max(mc_res['pd_se'], 1e-12):.2f} SE)",
            t["badge_pass"] if err_mc_pd <= tol_mc_pd else t["badge_fail"],
        ],
    ]
    render_markdown_table(
        [t["verif_metric"], t["verif_ref"], t["verif_computed"], t["verif_error"], t["verif_status"]],
        c4_rows,
        alignments=["left", "right", "right", "right", "center"],
    )


    # --- Round 4 uniform summary panel (rendered in the slot at the top) ---
    with verification_panel_slot.container():
        render_verification_panel(
            [
                VerificationCheck(
                    name_en="Balance-sheet identity (E + D = V)",
                    name_zh="资产负债恒等式（股权 + 债权 = 资产）",
                    passed=bool(
                        err_eb_curr < 1e-10 * max(1.0, merton_res["V0"])
                        and err_b_put_curr < 1e-10 * max(1.0, merton_res["V0"])
                        and err_eb_tb < 1e-10 * max(1.0, tb_merton["V0"])
                    ),
                    expected=merton_res["V0"],
                    actual=eb_sum_curr,
                    tolerance=1e-10 * max(1.0, merton_res["V0"]),
                    detail_en=(
                        f"debt-vs-default-put err {err_b_put_curr:.2e}; "
                        f"textbook err {err_eb_tb:.2e}"
                    ),
                    detail_zh=(
                        f"债权与违约看跌期权误差 {err_b_put_curr:.2e}；"
                        f"教材基准误差 {err_eb_tb:.2e}"
                    ),
                ),
                VerificationCheck(
                    name_en="Calibration reproduces equity value & volatility",
                    name_zh="校准参数还原输入股权价值与波动率",
                    passed=bool(
                        err_c2_e < 1e-8 * max(1.0, E0_in)
                        and err_c2_s < 1e-8
                        and err_c2_bis < 1e-7 * max(1.0, calib_res["V0"])
                        and err_tb_e < 1e-8
                        and err_tb_s < 1e-8
                        and err_tb_bis < 1e-7 * max(1.0, tb_calib["V0"])
                    ),
                    expected=0.0,
                    actual=max(
                        err_c2_e, err_c2_s, err_c2_bis,
                        err_tb_e, err_tb_s, err_tb_bis,
                    ),
                    tolerance=(
                        "equity/vol < 1e-8 (current equity scaled by "
                        "max(1, E0)); Newton–bisection < 1e-7*max(1, V0)"
                    ),
                    detail_en=(
                        f"max of current/textbook equity, vol and "
                        f"Newton–bisection errors; current equity err "
                        f"{err_c2_e:.2e}, vol err {err_c2_s:.2e}"
                    ),
                    detail_zh=(
                        f"当前/教材股权、波动率与牛顿–二分误差的最大值；"
                        f"当前股权误差 {err_c2_e:.2e}，波动率误差 "
                        f"{err_c2_s:.2e}"
                    ),
                ),
                VerificationCheck(
                    name_en="Default probability → 0 as leverage → 0",
                    name_zh="杠杆趋零时违约概率趋零",
                    passed=bool(mono_pd_ok and limit_pd < 1e-12),
                    expected=0.0,
                    actual=limit_pd,
                    tolerance=1e-12,
                    detail_en=(
                        f"PD sweep {sweep_pds[0] * 100.0:.2f}% → "
                        f"{limit_pd:.2e}, monotonic: {mono_pd_ok}"
                    ),
                    detail_zh=(
                        f"违约概率扫描 {sweep_pds[0] * 100.0:.2f}% → "
                        f"{limit_pd:.2e}，单调：{mono_pd_ok}"
                    ),
                ),
                VerificationCheck(
                    name_en="Black–Scholes equity cross-check & MC agreement",
                    name_zh="Black–Scholes 股权公式交叉校验与蒙特卡洛一致性",
                    passed=bool(
                        err_bs_eq < 1e-11 * max(1.0, V0)
                        and err_bs_put < 1e-11 * max(1.0, V0)
                        and err_bs_delta < 1e-12
                        and err_mc_eq <= tol_mc_eq
                        and err_mc_pd <= tol_mc_pd
                    ),
                    expected=bs_c,
                    actual=merton_res["equity"],
                    tolerance=1e-11 * max(1.0, V0),
                    detail_en=(
                        f"put err {err_bs_put:.2e}; delta err "
                        f"{err_bs_delta:.2e}; MC equity err {err_mc_eq:.5f} "
                        f"(tol {tol_mc_eq:.5f}); MC PD err "
                        f"{err_mc_pd * 100.0:.3f}% "
                        f"(tol {tol_mc_pd * 100.0:.3f}%)"
                    ),
                    detail_zh=(
                        f"看跌期权误差 {err_bs_put:.2e}；Delta 误差 "
                        f"{err_bs_delta:.2e}；蒙特卡洛股权误差 "
                        f"{err_mc_eq:.5f}（容差 {tol_mc_eq:.5f}）；"
                        f"蒙特卡洛违约概率误差 {err_mc_pd * 100.0:.3f}%"
                        f"（容差 {tol_mc_pd * 100.0:.3f}%）"
                    ),
                ),
            ],
            lang=lang,
            show_heading=False,
        )


if __name__ == "__main__":
    run_with_state_persistence(main, "lab13", PERSISTED_PARAMS)
