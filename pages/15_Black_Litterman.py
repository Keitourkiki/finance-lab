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
    'inp_rf_pct': NO_DEFAULT,
    'inp_delta': NO_DEFAULT,
    'inp_tau': NO_DEFAULT,
    'inp_sim_paths': NO_DEFAULT,
    'v_on_*': NO_DEFAULT,
    'v_type_*': NO_DEFAULT,
    'v_a_*': NO_DEFAULT,
    'v_q_*': NO_DEFAULT,
    'v_conf_*': NO_DEFAULT,
    'w_mkt_*': NO_DEFAULT,
    'sig_*': NO_DEFAULT,
    'v_b_*': NO_DEFAULT,
    'corr_*': NO_DEFAULT,
    'lab_k_initialized': NO_DEFAULT,
}

# =============================================================================
# 1. Mathematical Core: Black-Litterman Model (Pure NumPy, No SciPy, No Pandas)
# =============================================================================

NUM_ASSETS = 5
MAX_VIEWS = 3
MC_SEED = 42

ASSET_NAMES = {
    "en": ["US Equities", "Intl Developed", "Emerging Markets", "Gov Bonds", "Gold"],
    "zh": ["美股", "国际发达股票", "新兴市场股票", "国债", "黄金"],
}

DEFAULT_CORR = {
    (0, 1): 0.78,
    (0, 2): 0.65,
    (0, 3): -0.15,
    (0, 4): 0.06,
    (1, 2): 0.72,
    (1, 3): -0.10,
    (1, 4): 0.12,
    (2, 3): -0.05,
    (2, 4): 0.18,
    (3, 4): 0.20,
}

PRESETS = {
    "balanced": {
        "rf_pct": 3.0,
        "delta": 2.50,
        "tau": 0.05,
        "w_pct": [35.0, 20.0, 10.0, 25.0, 10.0],
        "sig_pct": [16.0, 17.5, 22.0, 6.5, 14.0],
        "views": [
            {"active": True, "vtype": "relative", "a": 2, "b": 1, "q_pct": 2.00, "conf_pct": 60.0},
            {"active": True, "vtype": "absolute", "a": 4, "b": 0, "q_pct": 4.50, "conf_pct": 50.0},
            {"active": False, "vtype": "relative", "a": 0, "b": 3, "q_pct": 4.00, "conf_pct": 55.0},
        ],
    },
    "high_conv": {
        "rf_pct": 3.0,
        "delta": 2.50,
        "tau": 0.05,
        "w_pct": [35.0, 20.0, 10.0, 25.0, 10.0],
        "sig_pct": [16.0, 17.5, 22.0, 6.5, 14.0],
        "views": [
            {"active": True, "vtype": "relative", "a": 2, "b": 1, "q_pct": 2.50, "conf_pct": 90.0},
            {"active": True, "vtype": "absolute", "a": 4, "b": 0, "q_pct": 5.00, "conf_pct": 85.0},
            {"active": False, "vtype": "relative", "a": 0, "b": 3, "q_pct": 4.00, "conf_pct": 75.0},
        ],
    },
    "no_views": {
        "rf_pct": 3.0,
        "delta": 2.50,
        "tau": 0.05,
        "w_pct": [35.0, 20.0, 10.0, 25.0, 10.0],
        "sig_pct": [16.0, 17.5, 22.0, 6.5, 14.0],
        "views": [
            {"active": False, "vtype": "relative", "a": 2, "b": 1, "q_pct": 2.00, "conf_pct": 60.0},
            {"active": False, "vtype": "absolute", "a": 4, "b": 0, "q_pct": 4.50, "conf_pct": 50.0},
            {"active": False, "vtype": "relative", "a": 0, "b": 3, "q_pct": 4.00, "conf_pct": 55.0},
        ],
    },
    "risk_off": {
        "rf_pct": 3.5,
        "delta": 2.75,
        "tau": 0.05,
        "w_pct": [35.0, 20.0, 10.0, 25.0, 10.0],
        "sig_pct": [16.0, 17.5, 22.0, 6.5, 14.0],
        "views": [
            {"active": True, "vtype": "absolute", "a": 0, "b": 1, "q_pct": 1.50, "conf_pct": 65.0},
            {"active": True, "vtype": "relative", "a": 4, "b": 2, "q_pct": 3.00, "conf_pct": 70.0},
            {"active": True, "vtype": "relative", "a": 3, "b": 1, "q_pct": 1.00, "conf_pct": 55.0},
        ],
    },
}

FALLBACK_VERIF_VIEWS = [
    {"active": True, "vtype": "relative", "a": 2, "b": 1, "q_pct": 2.00, "conf_pct": 60.0},
    {"active": True, "vtype": "absolute", "a": 4, "b": 0, "q_pct": 4.50, "conf_pct": 50.0},
]


def build_covariance_matrix(vols_dec, corr_matrix):
    """Construct covariance matrix Sigma = diag(sigma) @ R @ diag(sigma)."""
    vols = np.asarray(vols_dec, dtype=np.float64)
    corr = np.asarray(corr_matrix, dtype=np.float64)
    cov = corr * np.outer(vols, vols)
    return 0.5 * (cov + cov.T)


def project_to_valid_correlation(corr_matrix, min_eig=1e-3):
    """Spectral projection onto the nearest strictly positive-definite correlation matrix."""
    sym = 0.5 * (corr_matrix + corr_matrix.T)
    eigvals, eigvecs = np.linalg.eigh(sym)
    clipped = np.maximum(eigvals, min_eig)
    psd = (eigvecs * clipped) @ eigvecs.T
    inv_diag = 1.0 / np.sqrt(np.diag(psd))
    corr_valid = psd * np.outer(inv_diag, inv_diag)
    corr_valid = 0.5 * (corr_valid + corr_valid.T)
    corr_valid = np.clip(corr_valid, -0.99, 0.99)
    np.fill_diagonal(corr_valid, 1.0)
    return corr_valid


def equilibrium_implied_returns(delta, cov, w_mkt):
    """Reverse-optimized equilibrium excess returns Pi = delta * Sigma * w_mkt."""
    return float(delta) * (np.asarray(cov, dtype=np.float64) @ np.asarray(w_mkt, dtype=np.float64))


def optimize_mv_weights(mu_excess, cov, delta, budget_constrained=True):
    """
    Mean-variance optimal risky weights maximizing w^T mu - (delta / 2) * w^T Sigma w.
      - Unconstrained: w = (1 / delta) * Sigma^{-1} mu
      - Budget-constrained (sum(w) = 1): projects cleanly onto the full-investment
        hyperplane via exact Lagrange multiplier; equals w_mkt identically when mu = Pi.
    """
    mu_arr = np.asarray(mu_excess, dtype=np.float64)
    cov_arr = np.asarray(cov, dtype=np.float64)
    w_uncon = np.linalg.solve(cov_arr, mu_arr) / float(delta)
    if not budget_constrained:
        return w_uncon

    ones = np.ones(len(mu_arr), dtype=np.float64)
    inv_ones = np.linalg.solve(cov_arr, ones)
    lam = (float(np.sum(w_uncon)) - 1.0) / float(ones @ inv_ones)
    return w_uncon - lam * inv_ones


def build_view_matrices(views, n_assets, tau, cov, confidence_override=None):
    """
    Build pick matrix P (k x n), view vector Q (k,), and diagonal uncertainty matrix
    Omega (k x k) using He-Litterman confidence scaling:
        Omega_{kk} = ((1 - c_k) / c_k) * (P * tau * Sigma * P^T)_{kk}

    Supports limiting values cleanly:
      - c = 0.0 -> zero confidence (omega_mode = "infinite")
      - c = 1.0 -> infinite confidence / exact view (Omega = 0)
    """
    active = [v for v in views if v["active"]]
    k = len(active)
    if k == 0:
        return {
            "k": 0,
            "P": np.zeros((0, n_assets), dtype=np.float64),
            "Q": np.zeros(0, dtype=np.float64),
            "Omega": np.zeros((0, 0), dtype=np.float64),
            "view_prior_var": np.zeros(0, dtype=np.float64),
            "confs": np.zeros(0, dtype=np.float64),
            "zero_confidence": True,
        }

    P = np.zeros((k, n_assets), dtype=np.float64)
    Q = np.zeros(k, dtype=np.float64)
    confs = np.zeros(k, dtype=np.float64)

    for idx, view in enumerate(active):
        a_idx = int(view["a"])
        b_idx = int(view["b"])
        P[idx, a_idx] = 1.0
        if view["vtype"] == "relative":
            P[idx, b_idx] = -1.0
        Q[idx] = float(view["q_pct"]) / 100.0
        if confidence_override is not None:
            confs[idx] = float(confidence_override)
        else:
            confs[idx] = float(view["conf_pct"]) / 100.0

    tau_cov = float(tau) * np.asarray(cov, dtype=np.float64)
    p_tau_cov_pt = P @ tau_cov @ P.T
    view_prior_var = np.maximum(np.diag(p_tau_cov_pt), 1e-16)

    if np.all(confs <= 0.0):
        return {
            "k": k,
            "P": P,
            "Q": Q,
            "Omega": np.diag(np.full(k, math.inf, dtype=np.float64)),
            "view_prior_var": view_prior_var,
            "confs": confs,
            "zero_confidence": True,
        }

    omega_diag = np.empty(k, dtype=np.float64)
    for idx in range(k):
        c = confs[idx]
        if c >= 1.0 - 1e-15:
            omega_diag[idx] = 0.0
        elif c <= 1e-15:
            omega_diag[idx] = 1e18 * view_prior_var[idx]
        else:
            omega_diag[idx] = ((1.0 - c) / c) * view_prior_var[idx]

    return {
        "k": k,
        "P": P,
        "Q": Q,
        "Omega": np.diag(omega_diag),
        "view_prior_var": view_prior_var,
        "confs": confs,
        "zero_confidence": False,
    }


def solve_black_litterman(pi, cov, tau, delta, view_pack):
    """
    Solve the Black-Litterman posterior via the numerically stable Kalman / Woodbury
    Master Formula:
        S       = P (tau * Sigma) P^T + Omega
        K       = (tau * Sigma) P^T S^{-1}
        mu_BL   = Pi + K (Q - P Pi)
        M_post  = (I - K P) (tau * Sigma)
        Sigma_BL = Sigma + M_post

    Handles both Omega -> infinity (confidence -> 0) and Omega = 0 (infinite confidence)
    smoothly without singular matrix inversions.
    """
    pi_arr = np.asarray(pi, dtype=np.float64)
    cov_arr = np.asarray(cov, dtype=np.float64)
    tau_cov = float(tau) * cov_arr

    k = view_pack["k"]
    if k == 0 or view_pack["zero_confidence"]:
        mu_bl = pi_arr.copy()
        m_post = tau_cov.copy()
        cov_bl = 0.5 * ((cov_arr + m_post) + (cov_arr + m_post).T)
        w_bl = optimize_mv_weights(mu_bl, cov_arr, delta, budget_constrained=True)
        w_bl_uncon = optimize_mv_weights(mu_bl, cov_arr, delta, budget_constrained=False)
        return {
            "mu_bl": mu_bl,
            "m_post": m_post,
            "cov_bl": cov_bl,
            "w_bl": w_bl,
            "w_bl_uncon": w_bl_uncon,
        }

    P = view_pack["P"]
    Q = view_pack["Q"]
    Omega = view_pack["Omega"]

    S_mat = P @ tau_cov @ P.T + Omega
    S_mat = 0.5 * (S_mat + S_mat.T)

    # Solve S_mat * X = P * tau_cov  =>  K = X^T = tau_cov * P^T * S_mat^{-1}
    p_tau_cov = P @ tau_cov
    x_sol = np.linalg.solve(S_mat, p_tau_cov)
    kalman_gain = x_sol.T

    innovation = Q - P @ pi_arr
    mu_bl = pi_arr + kalman_gain @ innovation
    m_post = tau_cov - kalman_gain @ p_tau_cov
    m_post = 0.5 * (m_post + m_post.T)
    cov_bl = 0.5 * ((cov_arr + m_post) + (cov_arr + m_post).T)

    w_bl = optimize_mv_weights(mu_bl, cov_arr, delta, budget_constrained=True)
    w_bl_uncon = optimize_mv_weights(mu_bl, cov_arr, delta, budget_constrained=False)

    return {
        "mu_bl": mu_bl,
        "m_post": m_post,
        "cov_bl": cov_bl,
        "w_bl": w_bl,
        "w_bl_uncon": w_bl_uncon,
    }


def solve_black_litterman_precision_form(pi, cov, tau, view_pack):
    """
    Classic precision-matrix Black-Litterman formula for independent cross-checking
    whenever Omega is strictly positive definite (0 < confidence < 1):
        mu_BL = [(tau*Sigma)^{-1} + P^T Omega^{-1} P]^{-1} [(tau*Sigma)^{-1} Pi + P^T Omega^{-1} Q]
    """
    if view_pack["k"] == 0 or view_pack["zero_confidence"]:
        return np.asarray(pi, dtype=np.float64).copy()

    omega_diag = np.diag(view_pack["Omega"])
    if np.any(omega_diag <= 0.0) or not np.all(np.isfinite(omega_diag)):
        return None

    P = view_pack["P"]
    Q = view_pack["Q"]
    tau_cov_inv = np.linalg.inv(float(tau) * np.asarray(cov, dtype=np.float64))
    omega_inv = np.diag(1.0 / omega_diag)

    lhs = tau_cov_inv + P.T @ omega_inv @ P
    rhs = tau_cov_inv @ np.asarray(pi, dtype=np.float64) + P.T @ omega_inv @ Q
    return np.linalg.solve(lhs, rhs)


def portfolio_stats(w, mu_excess, cov, rf):
    """Compute portfolio excess return, total return, volatility, and Sharpe ratio."""
    w_arr = np.asarray(w, dtype=np.float64)
    ex_ret = float(w_arr @ np.asarray(mu_excess, dtype=np.float64))
    var_p = float(w_arr @ np.asarray(cov, dtype=np.float64) @ w_arr)
    vol_p = math.sqrt(max(var_p, 0.0))
    sharpe = ex_ret / vol_p if vol_p > 1e-12 else 0.0
    return {
        "excess_ret": ex_ret,
        "total_ret": ex_ret + float(rf),
        "var": var_p,
        "vol": vol_p,
        "sharpe": sharpe,
    }


def simulate_portfolio_returns_seed42(w_mkt, w_bl, pi, mu_bl, cov, cov_bl, rf, n_paths=10000, seed=MC_SEED):
    """
    Seed-fixed multivariate normal simulation comparing 1-year total return distributions
    of the Market Equilibrium Portfolio (under prior) vs. Black-Litterman Posterior Portfolio.
    """
    rng = np.random.default_rng(int(seed))
    n_assets = len(w_mkt)
    z = rng.standard_normal((int(n_paths), n_assets))

    chol_prior = np.linalg.cholesky(cov)
    chol_post = np.linalg.cholesky(cov_bl)

    r_assets_prior = (rf + pi)[None, :] + z @ chol_prior.T
    r_assets_post = (rf + mu_bl)[None, :] + z @ chol_post.T

    ret_mkt = r_assets_prior @ w_mkt
    ret_bl = r_assets_post @ w_bl

    return {
        "ret_mkt": ret_mkt,
        "ret_bl": ret_bl,
        "mean_mkt": float(np.mean(ret_mkt)),
        "std_mkt": float(np.std(ret_mkt, ddof=1)),
        "var95_mkt": float(-np.percentile(ret_mkt, 5.0)),
        "mean_bl": float(np.mean(ret_bl)),
        "std_bl": float(np.std(ret_bl, ddof=1)),
        "var95_bl": float(-np.percentile(ret_bl, 5.0)),
    }


# =============================================================================
# 2. Bilingual Copy Dictionary (English & Simplified Chinese — Strictly Symmetric)
# =============================================================================

TEXT = {
    "en": {
        "page_title": "#15 · Black-Litterman",
        "title": "#15 · Black-Litterman",
        "subtitle": (
            "Combine market-equilibrium implied returns (reverse optimization) with absolute and relative "
            "investor views in a Bayesian Black-Litterman framework, compare posterior weights against the "
            "equilibrium portfolio, and audit four live mathematical verification checks."
        ),
        "lang_label": "Language / 语言",
        "intro_expander": "Plain-Language Guide: How Does the Black-Litterman Model Work?",
        "intro_body": (
            "Classic Markowitz optimization is notoriously sensitive to small errors in expected returns—changing "
            "one asset's forecast by 1% can cause wild, concentrated portfolio swings. **Black & Litterman (1992)** "
            "solved this problem with a two-step Bayesian approach:\n\n"
            "1. **Start from Market Equilibrium (Prior)**: Instead of guessing expected returns from scratch, we assume "
            "the observable market-capitalization weights $w_{\\text{mkt}}$ are already optimal for an investor with risk "
            "aversion $\\delta$, and back out the **implied equilibrium excess returns** via reverse optimization: "
            "$\\Pi = \\delta \\Sigma w_{\\text{mkt}}$.\n"
            "2. **Blend with Investor Views (Posterior)**: You specify only the views you actually hold—either "
            "**absolute** (e.g., *Gold excess return = 4.5%*) or **relative** (e.g., *Emerging Markets beat Intl Developed by 2%*)—"
            "together with a **confidence level** (translated into view uncertainty $\\Omega$). Black-Litterman blends the "
            "prior $\\Pi$ and views $Q$ into smooth **posterior expected returns $\\mu_{\\text{BL}}$** and well-behaved "
            "**posterior weights $w_{\\text{BL}}$** that tilt cleanly away from $w_{\\text{mkt}}$ only where views are expressed."
        ),
        "sidebar_header": "Equilibrium & Model Controls",
        "presets_label": "Quick Scenario Presets",
        "preset_balanced": "Balanced Views (Default)",
        "preset_high_conv": "High-Conviction Views (85–90%)",
        "preset_no_views": "No-View Equilibrium (Prior Only)",
        "preset_risk_off": "Risk-Off Bearish Equity Tilt",
        "prior_header": "Prior Equilibrium Parameters",
        "inp_rf": "Risk-Free Rate r_f (%)",
        "inp_delta": "Risk Aversion Coefficient δ",
        "inp_tau": "Prior Uncertainty Scalar τ",
        "btn_norm_weights": "Normalize Market Weights to 100%",
        "sim_paths_label": "Seed-42 MC Simulation Paths",
        "sec1_header": "1. Market Equilibrium Inputs (Weights, Volatilities & Correlations)",
        "sec1_help": (
            "Edit market-cap weights, annual volatilities, and pairwise correlations below. "
            "Implied equilibrium excess returns Π = δ Σ w_mkt update automatically."
        ),
        "asset_sub": "Market Weights, Volatilities & Implied Prior Π",
        "corr_sub": "Pairwise Correlations ρ(i, j)",
        "col_asset": "Asset",
        "col_w_mkt": "Mkt Weight (%)",
        "col_vol": "Volatility σ (%)",
        "col_pi": "Implied Π (%)",
        "warn_weights_norm": (
            "Entered market weights sum to {raw_sum:.2f}%. They have been automatically normalized to 100% "
            "for reverse optimization (click the sidebar button to update the input fields)."
        ),
        "err_weights_zero": "At least one asset must have a strictly positive market weight.",
        "err_vol_pos": "Every asset must have strictly positive volatility (σ > 0).",
        "err_corr_bounds": "All pairwise correlations must lie strictly inside (-1, 1).",
        "err_not_pd": (
            "The correlation matrix is not positive definite (smallest eigenvalue = {min_eig:.4f}). "
            "Adjust correlations or click the button below to project to the nearest valid correlation matrix."
        ),
        "btn_fix_corr": "Project to Nearest Valid Correlation Matrix",
        "sec2_header": "2. Investor Views Builder (Absolute & Relative Views with Uncertainty)",
        "sec2_help": (
            "Configure up to 3 investor views. Higher confidence shrinks view uncertainty Ω_kk = ((1 - c)/c) · (P τ Σ Pᵀ)_kk, "
            "pulling posterior returns and weights closer to your views."
        ),
        "col_v_on": "Active",
        "col_v_type": "View Type",
        "col_v_a": "Asset A (Long / Target)",
        "col_v_b": "Asset B (Short, Relative)",
        "col_v_q": "View Q (%)",
        "col_v_conf": "Confidence (%)",
        "col_v_std": "Implied √Ω (%)",
        "vtype_abs": "Absolute",
        "vtype_rel": "Relative (A - B)",
        "err_same_asset": "View #{idx} is a Relative view with identical Asset A and Asset B. Choose two different assets.",
        "err_rank_def": (
            "Active views are linearly dependent (rank {rank} < {k} active views), meaning two or more views "
            "contradict or duplicate each other. Modify or disable a redundant view."
        ),
        "info_no_views": "No investor views are currently active — the Black-Litterman posterior equals the market equilibrium prior identically.",
        "sec3_header": "3. Posterior Returns & Portfolio Weights vs. Equilibrium Prior",
        "metric_mkt_ret": "Prior Portfolio E[R_ex]",
        "metric_bl_ret": "BL Posterior E[R_ex]",
        "metric_mkt_vol": "Prior Portfolio Vol",
        "metric_bl_vol": "BL Portfolio Vol (Σ)",
        "metric_mkt_sr": "Prior Sharpe Ratio",
        "metric_bl_sr": "BL Sharpe Ratio",
        "bl_summary_caption": (
            "Posterior Predictive Vol (including estimation uncertainty Σ_BL = Σ + M_post): {vol_bl_pred:.2f}% | "
            "Active Views: {k} | Prior Market Implied Sharpe = δ·σ_mkt = {imp_sr:.3f} | "
            "Active Turnover ½ Σ|w_BL - w_mkt| = {turn:.2f}%"
        ),
        "tbl_asset": "Asset",
        "tbl_w_mkt": "Prior w_mkt (%)",
        "tbl_w_bl": "Posterior w_BL (%)",
        "tbl_w_diff": "Tilt Δw (%)",
        "tbl_pi": "Prior Π (%)",
        "tbl_mu_bl": "Posterior μ_BL (%)",
        "tbl_mu_diff": "Shift Δμ (bps)",
        "tbl_tot_bl": "BL Total E[R] (%)",
        "sec4_header": "4. Visual Comparison: Returns, Weights, Confidence Sweep & MC Distribution",
        "sec4_desc": (
            "Top: Side-by-side equilibrium vs. Black-Litterman expected excess returns and portfolio weights. "
            "Bottom: How posterior returns smoothly interpolate from prior to views as confidence increases, "
            "plus a seed-42 Monte Carlo 1-year total return comparison."
        ),
        "sens_sub": "View Confidence Interpolation & Seed-42 1-Year Return Simulation",
        "sens_caption": (
            "Left: Sweeping uniform confidence from 1% to 99% traces a smooth path from equilibrium Π toward the view-implied returns. "
            "Right: Multivariate normal simulation (seed=42, N={n:,}) comparing Prior vs. Posterior 1-year total returns."
        ),
        "mc_caption": (
            "Seed-42 1Y Total Return Summary — Prior Market: Mean {m_m:.2f}%, Vol {s_m:.2f}%, 95% VaR {v_m:.2f}% | "
            "BL Posterior (Predictive Σ_BL): Mean {m_b:.2f}%, Vol {s_b:.2f}%, 95% VaR {v_b:.2f}%"
        ),
        "sec5_header": "5. Verification Panel — Reference Values & Error Checks",
        "verif_intro": (
            "This panel continuously audits four core mathematical properties of Black-Litterman: "
            "(1) posterior equals prior when view confidence -> 0, "
            "(2) posterior view-portfolio return P·μ_BL matches Q as confidence -> ∞, "
            "(3) portfolio weights sum to 1, and "
            "(4) implied equilibrium returns Π reproduce market weights w_mkt under the prior."
        ),
        "badge_pass": "PASS",
        "badge_fail": "CHECK / FAIL",
        "verif_metric": "Verification Check",
        "verif_ref": "Reference / Target",
        "verif_computed": "Computed Value",
        "verif_error": "Absolute Error",
        "verif_status": "Status",
        "check1_title": "Check 1 — Posterior = Prior When View Confidence -> 0 (Ω -> ∞)",
        "check1_desc": (
            "Sweeps view confidence down toward 0 (Ω -> ∞), verifying ||μ_BL - Π||_∞ -> 0 and ||w_BL - w_mkt||_∞ -> 0, "
            "and cross-checks the Kalman/Woodbury solver against the classic precision-matrix BL formula."
        ),
        "check1_fallback_note": "Note: No user views are active, so Checks 1 & 2 automatically run on the canonical 2-view benchmark (EM - Intl Dev = +2%, Gold = +4.5%).",
        "c1_col_conf": "Uniform Confidence c",
        "c1_col_mu_err": "||μ_BL - Π||_∞",
        "c1_col_w_err": "||w_BL - w_mkt||_∞",
        "lbl_c1_zero_mu": "Posterior μ_BL vs. Prior Π at Confidence -> 0",
        "lbl_c1_zero_w": "Posterior w_BL vs. Market w_mkt at Confidence -> 0",
        "lbl_c1_prec_cross": "Woodbury/Kalman vs. Classic Precision Formula ||Δμ||_∞",
        "check2_title": "Check 2 — Posterior View-Portfolio Return P·μ_BL -> Q as Confidence -> ∞ (Ω -> 0)",
        "check2_desc": (
            "Evaluates P·μ_BL as confidence approaches 100% (Ω -> 0), confirming that each posterior view portfolio "
            "matches its stated target return Q_k to machine precision."
        ),
        "c2_col_view": "View Description",
        "c2_col_target": "View Target Q (%)",
        "c2_col_prior": "Prior P·Π (%)",
        "c2_col_post_inf": "Posterior P·μ_BL (Ω=0) (%)",
        "lbl_c2_inf_err": "Max View Error ||P·μ_BL - Q||_∞ at Confidence -> ∞ (Ω = 0)",
        "lbl_c2_mono": "View Error Shrinks Monotonically (c = 25% → 99% → 100%)",
        "check3_title": "Check 3 — Portfolio Weights Sum to 1 (Σ w_i = 1)",
        "check3_desc": "Verifies exact full-investment budget compliance across market, posterior, infinite-confidence, and re-optimized prior portfolios.",
        "lbl_c3_mkt": "Normalized Market Equilibrium Weights Σ w_mkt",
        "lbl_c3_bl": "Black-Litterman Posterior Weights Σ w_BL",
        "lbl_c3_bl_inf": "Infinite-Confidence BL Weights Σ w_BL(Ω=0)",
        "lbl_c3_prior_reopt": "Prior Reverse-Optimized Weights Σ w*(Π)",
        "check4_title": "Check 4 — Implied Returns Reproduce Market Weights Under the Prior",
        "check4_desc": (
            "Feeds equilibrium excess returns Π = δ Σ w_mkt back into unconstrained MV optimization, "
            "budget-constrained MV optimization, and tangency normalization, confirming exact recovery of w_mkt."
        ),
        "lbl_c4_uncon": "Unconstrained Reverse Check: (δ Σ)⁻¹ Π vs. w_mkt",
        "lbl_c4_budget": "Budget-Constrained MV Utility at Π vs. w_mkt",
        "lbl_c4_tangency": "Normalized Tangency (Σ⁻¹ Π / 1ᵀ Σ⁻¹ Π) vs. w_mkt",
        "lbl_c4_pi_check": "Round-Trip Implied Return: δ Σ w*(Π) vs. Π",
        "cjk_font_fallback_note": "Note: Plot axes use English/symbolic labels because no CJK font was detected on this system.",
    },
    "zh": {
        "page_title": "#15 · Black-Litterman 资产配置",
        "title": "#15 · Black-Litterman 资产配置",
        "subtitle": (
            "通过逆向优化提取市场均衡隐含超额收益，将绝对观点与相对观点连同不确定性矩阵融合为贝叶斯后验收益与组合权重，"
            "直观对比先验与后验配置，并实时核验四项核心理论检验。"
        ),
        "lang_label": "Language / 语言",
        "intro_expander": "通俗导读：Black-Litterman 模型是如何融合市场均衡与主观观点的？",
        "intro_body": (
            "传统马科维茨优化对预期收益率的微小估计误差极为敏感，单资产预测变动 1% 就可能引发剧烈、极端的权重跳变。"
            "**Black & Litterman (1992)** 提出了一套优雅的两步贝叶斯框架来化解该难题：\n\n"
            "1. **从市场均衡出发（先验 Prior）**：不再凭空猜测所有资产的收益率，而是假定可观测的市值权重 $w_{\\text{mkt}}$ "
            "本身已处于均衡最优状态，通过**逆向优化（Reverse Optimization）**反推出市场隐含均衡超额收益："
            "$\\Pi = \\delta \\Sigma w_{\\text{mkt}}$。\n"
            "2. **融合投资者观点（后验 Posterior）**：投资者只需表达真正有把握的**绝对观点**（如“黄金超额收益为 4.5%”）"
            "或**相对观点**（如“新兴市场跑赢国际发达市场 2%”），并赋予**置信度**（映射为观点不确定性矩阵 $\\Omega$）。"
            "模型据此给出平滑稳健的**后验预期收益 $\\mu_{\\text{BL}}$**与**后验权重 $w_{\\text{BL}}$**，仅围绕存在观点的资产做适度偏离。"
        ),
        "sidebar_header": "均衡参数与模型设置",
        "presets_label": "一键载入典型配置情景",
        "preset_balanced": "均衡观点配置（默认）",
        "preset_high_conv": "高置信度观点（85–90%）",
        "preset_no_views": "无主观观点（纯市场均衡）",
        "preset_risk_off": "避险看空美股情景",
        "prior_header": "先验均衡参数",
        "inp_rf": "无风险利率 r_f (%)",
        "inp_delta": "风险厌恶系数 δ",
        "inp_tau": "先验不确定性缩放因子 τ",
        "btn_norm_weights": "将市场权重归一化为 100%",
        "sim_paths_label": "Seed-42 蒙特卡洛模拟路径数",
        "sec1_header": "1. 市场均衡输入（市值权重、波动率与相关系数）",
        "sec1_help": "可直接修改下方各资产市场权重、年化波动率与两两相关系数，系统实时逆向求解隐含均衡超额收益 Π = δ Σ w_mkt。",
        "asset_sub": "市场权重、波动率与隐含先验 Π",
        "corr_sub": "两两相关系数 ρ(i, j)",
        "col_asset": "资产",
        "col_w_mkt": "市场权重 (%)",
        "col_vol": "波动率 σ (%)",
        "col_pi": "隐含 Π (%)",
        "warn_weights_norm": "当前输入的市场权重之和为 {raw_sum:.2f}%，计算时已自动按比例归一化至 100%（可点击左侧栏按钮同步更新输入框）。",
        "err_weights_zero": "至少需要有一项资产的市场权重严格大于 0。",
        "err_vol_pos": "每项资产的波动率必须严格大于 0（σ > 0）。",
        "err_corr_bounds": "所有两两相关系数必须严格位于 (-1, 1) 区间内。",
        "err_not_pd": "当前相关系数矩阵非正定（最小特征值 = {min_eig:.4f}）。请调整相关系数，或点击下方按钮一键投影为最近的有效正定相关矩阵。",
        "btn_fix_corr": "一键修正为最近的有效相关系数矩阵",
        "sec2_header": "2. 投资者观点构建器（绝对观点 / 相对观点与置信度）",
        "sec2_help": "下方最多可配置 3 条主观观点。置信度越高，观点不确定性 Ω_kk = ((1 - c)/c) · (P τ Σ Pᵀ)_kk 越小，后验结果越贴近观点。",
        "col_v_on": "启用",
        "col_v_type": "观点类型",
        "col_v_a": "资产 A（多头 / 目标）",
        "col_v_b": "资产 B（相对空头）",
        "col_v_q": "观点收益 Q (%)",
        "col_v_conf": "置信度 (%)",
        "col_v_std": "隐含 √Ω (%)",
        "vtype_abs": "绝对观点",
        "vtype_rel": "相对观点 (A - B)",
        "err_same_asset": "观点 #{idx} 为相对观点，但资产 A 与资产 B 相同，请选择两项不同资产。",
        "err_rank_def": "当前启用的观点存在线性相关（矩阵秩 {rank} < {k} 条观点），说明存在重复或矛盾观点，请修改或关闭冗余观点。",
        "info_no_views": "当前未启用任何主观观点——Black-Litterman 后验预期收益与权重与市场均衡先验完全一致。",
        "sec3_header": "3. 后验预期收益与后验权重 vs. 市场均衡先验",
        "metric_mkt_ret": "先验组合超额收益",
        "metric_bl_ret": "后验组合超额收益",
        "metric_mkt_vol": "先验组合波动率",
        "metric_bl_vol": "后验组合波动率 (Σ)",
        "metric_mkt_sr": "先验夏普比率",
        "metric_bl_sr": "后验夏普比率",
        "bl_summary_caption": (
            "含估计不确定性的后验预测波动率（Σ_BL = Σ + M_post）：{vol_bl_pred:.2f}% | "
            "启用观点数：{k} | 市场均衡隐含夏普 = δ·σ_mkt = {imp_sr:.3f} | "
            "相对基准主动换手率 ½ Σ|w_BL - w_mkt| = {turn:.2f}%"
        ),
        "tbl_asset": "资产",
        "tbl_w_mkt": "先验 w_mkt (%)",
        "tbl_w_bl": "后验 w_BL (%)",
        "tbl_w_diff": "权重偏离 Δw (%)",
        "tbl_pi": "先验 Π (%)",
        "tbl_mu_bl": "后验 μ_BL (%)",
        "tbl_mu_diff": "收益偏移 Δμ (bps)",
        "tbl_tot_bl": "后验总收益 E[R] (%)",
        "sec4_header": "4. 可视化对比：收益、权重、置信度扫描与蒙特卡洛分布",
        "sec4_desc": "上方对比市场均衡与 Black-Litterman 后验超额收益及资产权重；下方展示后验收益随置信度变化的平滑过渡及 Seed-42 一年期收益模拟分布。",
        "sens_sub": "观点置信度插值曲线与 Seed-42 一年期收益分布模拟",
        "sens_caption": "左图：将统一置信度从 1% 扫至 99%，观察后验收益如何从先验 Π 平滑收敛至观点目标；右图：多元正态模拟（seed=42, N={n:,}）对比先验与后验一年期总收益分布。",
        "mc_caption": (
            "Seed-42 一年期总收益模拟摘要 — 市场先验组合：均值 {m_m:.2f}%，波动率 {s_m:.2f}%，95% VaR {v_m:.2f}% | "
            "BL 后验组合（预测协方差 Σ_BL）：均值 {m_b:.2f}%，波动率 {s_b:.2f}%，95% VaR {v_b:.2f}%"
        ),
        "sec5_header": "5. 数值验证面板 — 参考值与误差校验",
        "verif_intro": (
            "本面板实时检验 Black-Litterman 模型的四项核心数学性质："
            "(1) 观点置信度趋于 0 时后验严格退化为先验；"
            "(2) 观点置信度趋于无穷大时观点组合后验收益 P·μ_BL 精确等于观点 Q；"
            "(3) 组合权重之和严格等于 1；"
            "(4) 隐含均衡收益 Π 在先验优化下精确还原市场权重 w_mkt。"
        ),
        "badge_pass": "通过 PASS",
        "badge_fail": "异常 / 未通过",
        "verif_metric": "校验项 / 指标",
        "verif_ref": "参考值 / 理论目标",
        "verif_computed": "计算结果",
        "verif_error": "绝对误差",
        "verif_status": "状态",
        "check1_title": "校验 1 — 观点置信度 → 0 时后验 = 先验 (Ω → ∞)",
        "check1_desc": "逐步降低观点置信度直至 0（Ω → ∞），检验 ||μ_BL - Π||_∞ → 0 且 ||w_BL - w_mkt||_∞ → 0，并将 Woodbury/Kalman 求解与经典精度矩阵公式交叉核验。",
        "check1_fallback_note": "提示：当前未启用用户观点，校验 1 与校验 2 自动在标准双观点算例（新兴跑赢国际发达 +2%、黄金绝对收益 +4.5%）上运行。",
        "c1_col_conf": "统一置信度 c",
        "c1_col_mu_err": "||μ_BL - Π||_∞",
        "c1_col_w_err": "||w_BL - w_mkt||_∞",
        "lbl_c1_zero_mu": "置信度 → 0 时后验 μ_BL vs. 先验 Π",
        "lbl_c1_zero_w": "置信度 → 0 时后验 w_BL vs. 市场权重 w_mkt",
        "lbl_c1_prec_cross": "Woodbury/Kalman vs. 经典精度矩阵公式 ||Δμ||_∞",
        "check2_title": "校验 2 — 置信度 → ∞ 时后验观点组合收益 P·μ_BL = Q (Ω → 0)",
        "check2_desc": "评估置信度趋近 100%（Ω → 0）时的后验观点收益 P·μ_BL，验证每条观点组合的后验收益精确收敛至目标值 Q_k。",
        "c2_col_view": "观点描述",
        "c2_col_target": "观点目标 Q (%)",
        "c2_col_prior": "先验 P·Π (%)",
        "c2_col_post_inf": "极限后验 P·μ_BL (Ω=0) (%)",
        "lbl_c2_inf_err": "置信度 → ∞ (Ω = 0) 时最大观点误差 ||P·μ_BL - Q||_∞",
        "lbl_c2_mono": "观点误差随置信度提升单调递减 (c = 25% → 99% → 100%)",
        "check3_title": "校验 3 — 投资组合权重之和严格等于 1 (Σ w_i = 1)",
        "check3_desc": "检验市场均衡权重、后验 BL 权重、极限高置信度 BL 权重及先验重优化权重均精确满足满仓预算约束。",
        "lbl_c3_mkt": "归一化市场均衡权重之和 Σ w_mkt",
        "lbl_c3_bl": "Black-Litterman 后验权重之和 Σ w_BL",
        "lbl_c3_bl_inf": "无穷置信度 BL 权重之和 Σ w_BL(Ω=0)",
        "lbl_c3_prior_reopt": "先验逆向重优化权重之和 Σ w*(Π)",
        "check4_title": "校验 4 — 隐含均衡收益 Π 在先验下精确还原市场权重 w_mkt",
        "check4_desc": "将 Π = δ Σ w_mkt 代回无约束均值-方差优化、预算约束均值-方差优化及切点归一化公式，检验三者均精确还原 w_mkt。",
        "lbl_c4_uncon": "无约束逆向还原：(δ Σ)⁻¹ Π vs. w_mkt",
        "lbl_c4_budget": "预算约束均值-方差优化 w*(Π) vs. w_mkt",
        "lbl_c4_tangency": "切点归一化 (Σ⁻¹ Π / 1ᵀ Σ⁻¹ Π) vs. w_mkt",
        "lbl_c4_pi_check": "回代隐含收益校验：δ Σ w*(Π) vs. Π",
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


def plot_returns_and_weights(asset_labels, pi, mu_bl, w_mkt, w_bl, views, use_zh_labels):
    """Dual-panel grouped bar chart: (Left) Prior vs Posterior Returns; (Right) Prior vs Posterior Weights."""
    x = np.arange(len(asset_labels))
    width = 0.36

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.4), dpi=120)

    # Left: Expected Excess Returns
    ax1.bar(
        x - 0.5 * width,
        pi * 100.0,
        width=width,
        color="#64748B",
        label=("市场均衡先验 Π" if use_zh_labels else "Equilibrium Prior Π"),
    )
    ax1.bar(
        x + 0.5 * width,
        mu_bl * 100.0,
        width=width,
        color="#2563EB",
        label=("Black-Litterman 后验 μ_BL" if use_zh_labels else "BL Posterior μ_BL"),
    )

    # Mark active absolute views directly on their target asset
    abs_plotted = False
    for v in views:
        if v["active"] and v["vtype"] == "absolute":
            lbl = ("绝对观点目标 Q" if use_zh_labels else "Absolute View Target Q") if not abs_plotted else None
            abs_plotted = True
            ax1.scatter(
                [int(v["a"]) + 0.5 * width],
                [float(v["q_pct"])],
                marker="D",
                s=65,
                color="#DC2626",
                zorder=6,
                label=lbl,
            )

    ax1.axhline(0.0, color="#374151", linewidth=0.9)
    ax1.set_xticks(x)
    ax1.set_xticklabels(asset_labels, rotation=18, ha="right", fontsize=8.8)
    ax1.set_ylabel("预期超额收益 (%)" if use_zh_labels else "Expected Excess Return (%)")
    ax1.set_title(
        "预期超额收益：均衡先验 vs. BL 后验" if use_zh_labels else "Expected Excess Returns: Prior Π vs. Posterior μ_BL",
        fontsize=10.8,
        fontweight="bold",
    )
    ax1.grid(True, axis="y", linestyle=":", alpha=0.55)
    ax1.legend(frameon=True, fontsize=8.2)

    # Right: Portfolio Weights
    ax2.bar(
        x - 0.5 * width,
        w_mkt * 100.0,
        width=width,
        color="#64748B",
        label=("市场均衡权重 w_mkt" if use_zh_labels else "Prior Market Weights w_mkt"),
    )
    ax2.bar(
        x + 0.5 * width,
        w_bl * 100.0,
        width=width,
        color="#059669",
        label=("Black-Litterman 后验权重 w_BL" if use_zh_labels else "BL Posterior Weights w_BL"),
    )
    ax2.axhline(0.0, color="#374151", linewidth=0.9)
    ax2.set_xticks(x)
    ax2.set_xticklabels(asset_labels, rotation=18, ha="right", fontsize=8.8)
    ax2.set_ylabel("配置权重 (%)" if use_zh_labels else "Portfolio Weight (%)")
    ax2.set_title(
        "组合权重：市场均衡 vs. BL 后验（负值表示做空）"
        if use_zh_labels
        else "Portfolio Weights: Equilibrium vs. BL Posterior",
        fontsize=10.8,
        fontweight="bold",
    )
    ax2.grid(True, axis="y", linestyle=":", alpha=0.55)
    ax2.legend(frameon=True, fontsize=8.2)

    fig.tight_layout()
    return fig


def plot_confidence_sweep_and_mc(asset_labels, pi, cov, tau, delta, views_for_sweep, mc_res, use_zh_labels):
    """
    Dual-panel figure:
      Left:  Posterior excess returns vs uniform view confidence (1% -> 99%).
      Right: Seed-42 1-year total return histogram for Prior Market vs BL Posterior.
    """
    conf_grid = np.linspace(0.01, 0.99, 60)
    mu_paths = np.empty((len(conf_grid), len(asset_labels)), dtype=np.float64)
    for idx, c_val in enumerate(conf_grid):
        vp = build_view_matrices(views_for_sweep, len(asset_labels), tau, cov, confidence_override=float(c_val))
        res_c = solve_black_litterman(pi, cov, tau, delta, vp)
        mu_paths[idx] = res_c["mu_bl"] * 100.0

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.2), dpi=120)

    palette = ["#2563EB", "#7C3AED", "#DC2626", "#059669", "#D97706"]
    for a_idx, name in enumerate(asset_labels):
        ax1.plot(
            conf_grid * 100.0,
            mu_paths[:, a_idx],
            color=palette[a_idx % len(palette)],
            linewidth=2.0,
            label=name,
        )
    ax1.set_title(
        "后验预期超额收益随观点置信度演化"
        if use_zh_labels
        else "Posterior Expected Excess Returns vs. View Confidence",
        fontsize=10.8,
        fontweight="bold",
    )
    ax1.set_xlabel("统一观点置信度 c (%)" if use_zh_labels else "Uniform View Confidence c (%)")
    ax1.set_ylabel("后验超额收益 μ_BL (%)" if use_zh_labels else "Posterior Excess Return μ_BL (%)")
    ax1.grid(True, linestyle=":", alpha=0.55)
    ax1.legend(frameon=True, fontsize=8.0, ncol=2)

    # Right: Seed-42 1Y total return distribution
    r_m = mc_res["ret_mkt"] * 100.0
    r_b = mc_res["ret_bl"] * 100.0
    lo_q = min(float(np.percentile(r_m, 0.5)), float(np.percentile(r_b, 0.5)))
    hi_q = max(float(np.percentile(r_m, 99.5)), float(np.percentile(r_b, 99.5)))
    bins = np.linspace(lo_q, hi_q, 48)

    ax2.hist(
        r_m,
        bins=bins,
        density=True,
        alpha=0.40,
        color="#64748B",
        label=(f"先验市场组合 (均值 {mc_res['mean_mkt'] * 100.0:.2f}%)" if use_zh_labels else f"Prior Market (Mean {mc_res['mean_mkt'] * 100.0:.2f}%)"),
    )
    ax2.hist(
        r_b,
        bins=bins,
        density=True,
        alpha=0.45,
        color="#2563EB",
        label=(f"BL 后验组合 (均值 {mc_res['mean_bl'] * 100.0:.2f}%)" if use_zh_labels else f"BL Posterior (Mean {mc_res['mean_bl'] * 100.0:.2f}%)"),
    )
    ax2.axvline(mc_res["mean_mkt"] * 100.0, color="#475569", linestyle="--", linewidth=1.6)
    ax2.axvline(mc_res["mean_bl"] * 100.0, color="#1D4ED8", linestyle="-", linewidth=1.8)
    ax2.set_title(
        "Seed-42 一年期组合总收益分布对比"
        if use_zh_labels
        else "Seed-42 Simulated 1-Year Total Return Distribution",
        fontsize=10.8,
        fontweight="bold",
    )
    ax2.set_xlabel("一年期组合总收益率 (%)" if use_zh_labels else "1-Year Portfolio Total Return (%)")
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
# 5. Session State Initialization & Callbacks
# =============================================================================

def apply_preset(preset_key):
    cfg = PRESETS[preset_key]
    st.session_state["inp_rf_pct"] = float(cfg["rf_pct"])
    st.session_state["inp_delta"] = float(cfg["delta"])
    st.session_state["inp_tau"] = float(cfg["tau"])
    for idx in range(NUM_ASSETS):
        st.session_state[f"w_mkt_{idx}"] = float(cfg["w_pct"][idx])
        st.session_state[f"sig_{idx}"] = float(cfg["sig_pct"][idx])
    for (i, j), val in DEFAULT_CORR.items():
        st.session_state[f"corr_{i}_{j}"] = float(val)
    for v_idx, v in enumerate(cfg["views"]):
        st.session_state[f"v_on_{v_idx}"] = bool(v["active"])
        st.session_state[f"v_type_{v_idx}"] = v["vtype"]
        st.session_state[f"v_a_{v_idx}"] = int(v["a"])
        st.session_state[f"v_b_{v_idx}"] = int(v["b"])
        st.session_state[f"v_q_{v_idx}"] = float(v["q_pct"])
        st.session_state[f"v_conf_{v_idx}"] = float(v["conf_pct"])


def init_session_state():
    """Initialize widget defaults cleanly on first load."""
    if "lang" not in st.session_state:
        st.session_state["lang"] = "en"
    if "inp_sim_paths" not in st.session_state:
        st.session_state["inp_sim_paths"] = 10000
    if "lab_k_initialized" not in st.session_state:
        apply_preset("balanced")
        st.session_state["lab_k_initialized"] = True


def cb_load_preset(preset_key):
    apply_preset(preset_key)


def cb_normalize_weights():
    raw = [max(0.0, float(st.session_state[f"w_mkt_{i}"])) for i in range(NUM_ASSETS)]
    total = sum(raw)
    if total <= 0.0:
        return
    normed = [round(100.0 * w / total, 2) for w in raw]
    # Keep exact 100.00% sum on the first element
    diff = round(100.0 - sum(normed), 2)
    normed[0] = round(normed[0] + diff, 2)
    for i, val in enumerate(normed):
        st.session_state[f"w_mkt_{i}"] = float(val)


def cb_fix_correlation():
    corr = np.eye(NUM_ASSETS, dtype=np.float64)
    for i in range(NUM_ASSETS):
        for j in range(i + 1, NUM_ASSETS):
            val = float(st.session_state[f"corr_{i}_{j}"])
            corr[i, j] = val
            corr[j, i] = val
    fixed = project_to_valid_correlation(corr)
    for i in range(NUM_ASSETS):
        for j in range(i + 1, NUM_ASSETS):
            st.session_state[f"corr_{i}_{j}"] = round(float(fixed[i, j]), 3)


# =============================================================================
# 6. Main Streamlit Application
# =============================================================================

def main():
    st.set_page_config(
        page_title="#15 · Black-Litterman",
        page_icon="⚖️",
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
    asset_labels = ASSET_NAMES[lang]
    plot_labels = ASSET_NAMES["zh" if use_zh_plot else "en"]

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
        st.button(t["preset_balanced"], on_click=cb_load_preset, args=("balanced",))
        st.button(t["preset_high_conv"], on_click=cb_load_preset, args=("high_conv",))
        st.button(t["preset_no_views"], on_click=cb_load_preset, args=("no_views",))
        st.button(t["preset_risk_off"], on_click=cb_load_preset, args=("risk_off",))

        st.divider()
        st.subheader(t["prior_header"])
        st.number_input(
            t["inp_rf"],
            min_value=-2.0,
            max_value=20.0,
            step=0.25,
            format="%.2f",
            key="inp_rf_pct",
        )
        st.slider(
            t["inp_delta"],
            min_value=0.50,
            max_value=6.00,
            step=0.25,
            key="inp_delta",
        )
        st.slider(
            t["inp_tau"],
            min_value=0.01,
            max_value=0.50,
            step=0.01,
            key="inp_tau",
        )
        st.button(t["btn_norm_weights"], on_click=cb_normalize_weights)

        st.divider()
        st.slider(
            t["sim_paths_label"],
            min_value=2000,
            max_value=30000,
            step=2000,
            key="inp_sim_paths",
        )

    rf = float(st.session_state["inp_rf_pct"]) / 100.0
    delta = float(st.session_state["inp_delta"])
    tau = float(st.session_state["inp_tau"])
    sim_paths = int(st.session_state["inp_sim_paths"])

    # -------------------------------------------------------------------------
    # Section 1: Market Equilibrium Inputs & Reverse Optimization
    # -------------------------------------------------------------------------
    st.header(t["sec1_header"])
    st.caption(t["sec1_help"])

    col_assets, col_corrs = st.columns([1.1, 1.2])

    raw_w_pct = []
    vols_pct = []
    with col_assets:
        st.subheader(t["asset_sub"])
        hdr = st.columns([1.3, 1.0, 1.0])
        hdr[0].markdown(f"**{t['col_asset']}**")
        hdr[1].markdown(f"**{t['col_w_mkt']}**")
        hdr[2].markdown(f"**{t['col_vol']}**")

        for idx in range(NUM_ASSETS):
            row = st.columns([1.3, 1.0, 1.0])
            row[0].markdown(f"**{asset_labels[idx]}**")
            wv = row[1].number_input(
                f"w_{idx}",
                min_value=0.0,
                max_value=100.0,
                step=1.0,
                format="%.2f",
                key=f"w_mkt_{idx}",
                label_visibility="collapsed",
            )
            sv = row[2].number_input(
                f"sig_{idx}",
                min_value=0.5,
                max_value=120.0,
                step=0.5,
                format="%.2f",
                key=f"sig_{idx}",
                label_visibility="collapsed",
            )
            raw_w_pct.append(float(wv))
            vols_pct.append(float(sv))

    corr_matrix = np.eye(NUM_ASSETS, dtype=np.float64)
    pairs = [(i, j) for i in range(NUM_ASSETS) for j in range(i + 1, NUM_ASSETS)]
    with col_corrs:
        st.subheader(t["corr_sub"])
        pcols = st.columns(2)
        for p_idx, (i, j) in enumerate(pairs):
            with pcols[p_idx % 2]:
                cv = st.number_input(
                    f"{asset_labels[i]} – {asset_labels[j]}",
                    min_value=-0.99,
                    max_value=0.99,
                    step=0.05,
                    format="%.2f",
                    key=f"corr_{i}_{j}",
                )
                corr_matrix[i, j] = float(cv)
                corr_matrix[j, i] = float(cv)

    # Input Validation for Market Weights & Covariance
    raw_w_sum = sum(raw_w_pct)
    if raw_w_sum <= 1e-9:
        st.error(t["err_weights_zero"])
        return

    vols = np.array(vols_pct, dtype=np.float64) / 100.0
    if np.any(vols <= 0.0):
        st.error(t["err_vol_pos"])
        return

    off_diag = ~np.eye(NUM_ASSETS, dtype=bool)
    if np.any(np.abs(corr_matrix[off_diag]) >= 1.0):
        st.error(t["err_corr_bounds"])
        return

    min_eig = float(np.min(np.linalg.eigvalsh(corr_matrix)))
    if min_eig <= 1e-8:
        st.error(t["err_not_pd"].format(min_eig=min_eig))
        st.button(t["btn_fix_corr"], on_click=cb_fix_correlation)
        return

    if abs(raw_w_sum - 100.0) > 1e-3:
        st.info(t["warn_weights_norm"].format(raw_sum=raw_w_sum))

    w_mkt = np.array(raw_w_pct, dtype=np.float64) / float(raw_w_sum)
    cov = build_covariance_matrix(vols, corr_matrix)
    pi = equilibrium_implied_returns(delta, cov, w_mkt)

    # Compact read-out of implied equilibrium returns
    render_markdown_table(
        [t["col_asset"], t["col_w_mkt"], t["col_vol"], t["col_pi"]],
        [
            [
                asset_labels[i],
                f"{w_mkt[i] * 100.0:.2f}%",
                f"{vols[i] * 100.0:.2f}%",
                f"{pi[i] * 100.0:+.4f}%",
            ]
            for i in range(NUM_ASSETS)
        ],
        alignments=["left", "right", "right", "right"],
    )

    st.divider()

    # -------------------------------------------------------------------------
    # Section 2: Investor Views Builder
    # -------------------------------------------------------------------------
    st.header(t["sec2_header"])
    st.caption(t["sec2_help"])

    vhdr = st.columns([0.55, 1.15, 1.35, 1.35, 0.95, 1.05, 0.90])
    vhdr[0].markdown(f"**{t['col_v_on']}**")
    vhdr[1].markdown(f"**{t['col_v_type']}**")
    vhdr[2].markdown(f"**{t['col_v_a']}**")
    vhdr[3].markdown(f"**{t['col_v_b']}**")
    vhdr[4].markdown(f"**{t['col_v_q']}**")
    vhdr[5].markdown(f"**{t['col_v_conf']}**")
    vhdr[6].markdown(f"**{t['col_v_std']}**")

    views = []
    for v_idx in range(MAX_VIEWS):
        vc = st.columns([0.55, 1.15, 1.35, 1.35, 0.95, 1.05, 0.90])
        is_on = vc[0].checkbox(
            f"on_{v_idx}", key=f"v_on_{v_idx}", label_visibility="collapsed"
        )
        vtype = vc[1].selectbox(
            f"type_{v_idx}",
            options=["relative", "absolute"],
            format_func=lambda vt: t["vtype_rel"] if vt == "relative" else t["vtype_abs"],
            key=f"v_type_{v_idx}",
            label_visibility="collapsed",
        )
        a_idx = vc[2].selectbox(
            f"a_{v_idx}",
            options=list(range(NUM_ASSETS)),
            format_func=lambda idx: asset_labels[idx],
            key=f"v_a_{v_idx}",
            label_visibility="collapsed",
        )
        if vtype == "relative":
            b_idx = vc[3].selectbox(
                f"b_{v_idx}",
                options=list(range(NUM_ASSETS)),
                format_func=lambda idx: asset_labels[idx],
                key=f"v_b_{v_idx}",
                label_visibility="collapsed",
            )
        else:
            b_idx = int(st.session_state[f"v_b_{v_idx}"])
            vc[3].markdown("—")

        q_val = vc[4].number_input(
            f"q_{v_idx}",
            min_value=-25.0,
            max_value=40.0,
            step=0.25,
            format="%.2f",
            key=f"v_q_{v_idx}",
            label_visibility="collapsed",
        )
        conf_val = vc[5].slider(
            f"conf_{v_idx}",
            min_value=5.0,
            max_value=95.0,
            step=5.0,
            key=f"v_conf_{v_idx}",
            label_visibility="collapsed",
        )

        # Display implied view std dev sqrt(Omega_kk)
        p_row = np.zeros(NUM_ASSETS, dtype=np.float64)
        p_row[int(a_idx)] = 1.0
        if vtype == "relative":
            p_row[int(b_idx)] -= 1.0
        p_var = float(p_row @ (tau * cov) @ p_row)
        c_dec = float(conf_val) / 100.0
        om_std_pct = math.sqrt(max(0.0, ((1.0 - c_dec) / c_dec) * p_var)) * 100.0
        vc[6].markdown(f"`{om_std_pct:.2f}%`" if (is_on and p_var > 0.0) else "—")

        views.append(
            {
                "active": bool(is_on),
                "vtype": vtype,
                "a": int(a_idx),
                "b": int(b_idx),
                "q_pct": float(q_val),
                "conf_pct": float(conf_val),
            }
        )

    # Validate active views
    for idx, v in enumerate(views, start=1):
        if v["active"] and v["vtype"] == "relative" and v["a"] == v["b"]:
            st.error(t["err_same_asset"].format(idx=idx))
            return

    view_pack = build_view_matrices(views, NUM_ASSETS, tau, cov)
    if view_pack["k"] > 0:
        rank_p = int(np.linalg.matrix_rank(view_pack["P"]))
        if rank_p < view_pack["k"]:
            st.error(t["err_rank_def"].format(rank=rank_p, k=view_pack["k"]))
            return
    else:
        st.info(t["info_no_views"])

    # Solve Black-Litterman Posterior
    bl_res = solve_black_litterman(pi, cov, tau, delta, view_pack)
    mu_bl = bl_res["mu_bl"]
    w_bl = bl_res["w_bl"]
    cov_bl = bl_res["cov_bl"]

    stats_mkt = portfolio_stats(w_mkt, pi, cov, rf)
    stats_bl = portfolio_stats(w_bl, mu_bl, cov, rf)
    stats_bl_pred = portfolio_stats(w_bl, mu_bl, cov_bl, rf)

    mc_res = simulate_portfolio_returns_seed42(
        w_mkt, w_bl, pi, mu_bl, cov, cov_bl, rf, n_paths=sim_paths, seed=MC_SEED
    )

    st.divider()

    # -------------------------------------------------------------------------
    # Section 3: Posterior Expected Returns & Portfolio Weights Comparison
    # -------------------------------------------------------------------------
    st.header(t["sec3_header"])

    m1, m2, m3, m4, m5, m6 = st.columns(6)
    m1.metric(t["metric_mkt_ret"], f"{stats_mkt['excess_ret'] * 100.0:.2f}%")
    m2.metric(
        t["metric_bl_ret"],
        f"{stats_bl['excess_ret'] * 100.0:.2f}%",
        delta=f"{(stats_bl['excess_ret'] - stats_mkt['excess_ret']) * 100.0:+.2f}%",
    )
    m3.metric(t["metric_mkt_vol"], f"{stats_mkt['vol'] * 100.0:.2f}%")
    m4.metric(
        t["metric_bl_vol"],
        f"{stats_bl['vol'] * 100.0:.2f}%",
        delta=f"{(stats_bl['vol'] - stats_mkt['vol']) * 100.0:+.2f}%",
        delta_color="inverse",
    )
    m5.metric(t["metric_mkt_sr"], f"{stats_mkt['sharpe']:.3f}")
    m6.metric(
        t["metric_bl_sr"],
        f"{stats_bl['sharpe']:.3f}",
        delta=f"{stats_bl['sharpe'] - stats_mkt['sharpe']:+.3f}",
    )

    active_turnover = 0.5 * float(np.sum(np.abs(w_bl - w_mkt)))
    st.caption(
        t["bl_summary_caption"].format(
            vol_bl_pred=stats_bl_pred["vol"] * 100.0,
            k=view_pack["k"],
            imp_sr=delta * stats_mkt["vol"],
            turn=active_turnover * 100.0,
        )
    )

    comp_rows = []
    for i in range(NUM_ASSETS):
        dw_pct = (w_bl[i] - w_mkt[i]) * 100.0
        dmu_bps = (mu_bl[i] - pi[i]) * 1e4
        comp_rows.append(
            [
                asset_labels[i],
                f"{w_mkt[i] * 100.0:.2f}%",
                f"{w_bl[i] * 100.0:+.2f}%",
                f"{dw_pct:+.2f}%",
                f"{pi[i] * 100.0:+.3f}%",
                f"{mu_bl[i] * 100.0:+.3f}%",
                f"{dmu_bps:+.1f}",
                f"{(rf + mu_bl[i]) * 100.0:.3f}%",
            ]
        )

    render_markdown_table(
        [
            t["tbl_asset"],
            t["tbl_w_mkt"],
            t["tbl_w_bl"],
            t["tbl_w_diff"],
            t["tbl_pi"],
            t["tbl_mu_bl"],
            t["tbl_mu_diff"],
            t["tbl_tot_bl"],
        ],
        comp_rows,
        alignments=["left", "right", "right", "right", "right", "right", "right", "right"],
    )

    st.divider()

    # -------------------------------------------------------------------------
    # Section 4: Visual Charts (Returns, Weights, Confidence Sweep & Seed-42 MC)
    # -------------------------------------------------------------------------
    st.header(t["sec4_header"])
    st.markdown(t["sec4_desc"])

    fig_rw = plot_returns_and_weights(plot_labels, pi, mu_bl, w_mkt, w_bl, views, use_zh_plot)
    st.pyplot(fig_rw)
    plt.close(fig_rw)

    st.subheader(t["sens_sub"])
    views_for_checks = views if view_pack["k"] > 0 else FALLBACK_VERIF_VIEWS
    fig_sens = plot_confidence_sweep_and_mc(
        plot_labels, pi, cov, tau, delta, views_for_checks, mc_res, use_zh_plot
    )
    st.pyplot(fig_sens)
    plt.close(fig_sens)

    st.caption(t["sens_caption"].format(n=sim_paths))
    st.caption(
        t["mc_caption"].format(
            m_m=mc_res["mean_mkt"] * 100.0,
            s_m=mc_res["std_mkt"] * 100.0,
            v_m=mc_res["var95_mkt"] * 100.0,
            m_b=mc_res["mean_bl"] * 100.0,
            s_b=mc_res["std_bl"] * 100.0,
            v_b=mc_res["var95_bl"] * 100.0,
        )
    )

    if lang == "zh" and not use_zh_plot:
        st.caption(t["cjk_font_fallback_note"])

    st.divider()

    # -------------------------------------------------------------------------
    # Section 5: Verification Panel (4 Required Checks)
    # -------------------------------------------------------------------------
    st.header(t["sec5_header"])
    st.markdown(t["verif_intro"])

    # Round 4 uniform summary panel: slot reserved at the top of this section,
    # filled at the end once every detailed check below has been computed.
    verification_panel_slot = st.empty()

    used_fallback = view_pack["k"] == 0
    if used_fallback:
        st.info(t["check1_fallback_note"])

    # --- Check 1: Posterior = Prior When View Confidence -> 0 ---
    st.subheader(t["check1_title"])
    st.caption(t["check1_desc"])

    low_confs = [0.50, 0.10, 0.01, 1e-4, 1e-8, 0.0]
    c1_sweep_rows = []
    for c_val in low_confs:
        vp_c = build_view_matrices(views_for_checks, NUM_ASSETS, tau, cov, confidence_override=c_val)
        res_c = solve_black_litterman(pi, cov, tau, delta, vp_c)
        err_mu = float(np.max(np.abs(res_c["mu_bl"] - pi)))
        err_w = float(np.max(np.abs(res_c["w_bl"] - w_mkt)))
        c_str = f"{c_val * 100.0:.2f}%" if c_val >= 0.01 else (f"{c_val:.1e}" if c_val > 0.0 else "0 (Ω = ∞)")
        c1_sweep_rows.append([c_str, f"{err_mu:.2e}", f"{err_w:.2e}"])

    render_markdown_table(
        [t["c1_col_conf"], t["c1_col_mu_err"], t["c1_col_w_err"]],
        c1_sweep_rows,
        alignments=["right", "right", "right"],
    )

    vp_zero = build_view_matrices(views_for_checks, NUM_ASSETS, tau, cov, confidence_override=1e-10)
    res_zero = solve_black_litterman(pi, cov, tau, delta, vp_zero)
    err_zero_mu = float(np.max(np.abs(res_zero["mu_bl"] - pi)))
    err_zero_w = float(np.max(np.abs(res_zero["w_bl"] - w_mkt)))

    # Cross-check Kalman/Woodbury vs Classic Precision formula on finite confidence views
    vp_active_chk = build_view_matrices(views_for_checks, NUM_ASSETS, tau, cov)
    res_active_chk = solve_black_litterman(pi, cov, tau, delta, vp_active_chk)
    mu_prec = solve_black_litterman_precision_form(pi, cov, tau, vp_active_chk)
    err_prec_cross = float(np.max(np.abs(res_active_chk["mu_bl"] - mu_prec)))

    render_markdown_table(
        [t["verif_metric"], t["verif_ref"], t["verif_computed"], t["verif_error"], t["verif_status"]],
        [
            [
                t["lbl_c1_zero_mu"],
                "0.00000000",
                f"{err_zero_mu:.2e}",
                f"{err_zero_mu:.2e}",
                t["badge_pass"] if err_zero_mu < 1e-8 else t["badge_fail"],
            ],
            [
                t["lbl_c1_zero_w"],
                "0.00000000",
                f"{err_zero_w:.2e}",
                f"{err_zero_w:.2e}",
                t["badge_pass"] if err_zero_w < 1e-7 else t["badge_fail"],
            ],
            [
                t["lbl_c1_prec_cross"],
                "0.00000000",
                f"{err_prec_cross:.2e}",
                f"{err_prec_cross:.2e}",
                t["badge_pass"] if err_prec_cross < 1e-12 else t["badge_fail"],
            ],
        ],
        alignments=["left", "right", "right", "right", "center"],
    )

    # --- Check 2: Posterior View-Portfolio Return Matches View as Confidence -> Infinity ---
    st.subheader(t["check2_title"])
    st.caption(t["check2_desc"])

    vp_inf = build_view_matrices(views_for_checks, NUM_ASSETS, tau, cov, confidence_override=1.0)
    res_inf = solve_black_litterman(pi, cov, tau, delta, vp_inf)
    P_chk = vp_inf["P"]
    Q_chk = vp_inf["Q"]
    prior_view_rets = P_chk @ pi
    post_view_rets_inf = P_chk @ res_inf["mu_bl"]
    view_errs_inf = np.abs(post_view_rets_inf - Q_chk)
    max_inf_err = float(np.max(view_errs_inf))

    active_v_list = [v for v in views_for_checks if v["active"]]
    c2_view_rows = []
    for idx, v in enumerate(active_v_list):
        if v["vtype"] == "absolute":
            v_desc = f"{asset_labels[v['a']]}"
        else:
            v_desc = f"{asset_labels[v['a']]} − {asset_labels[v['b']]}"
        c2_view_rows.append(
            [
                v_desc,
                f"{Q_chk[idx] * 100.0:+.4f}%",
                f"{prior_view_rets[idx] * 100.0:+.4f}%",
                f"{post_view_rets_inf[idx] * 100.0:+.6f}%",
                f"{view_errs_inf[idx]:.2e}",
            ]
        )

    render_markdown_table(
        [t["c2_col_view"], t["c2_col_target"], t["c2_col_prior"], t["c2_col_post_inf"], t["verif_error"]],
        c2_view_rows,
        alignments=["left", "right", "right", "right", "right"],
    )

    # Monotonic convergence across increasing confidence levels
    high_confs = [0.25, 0.75, 0.99, 1.0 - 1e-6, 1.0]
    high_errs = []
    for c_val in high_confs:
        vp_h = build_view_matrices(views_for_checks, NUM_ASSETS, tau, cov, confidence_override=c_val)
        res_h = solve_black_litterman(pi, cov, tau, delta, vp_h)
        high_errs.append(float(np.max(np.abs(vp_h["P"] @ res_h["mu_bl"] - vp_h["Q"]))))
    mono_inf_ok = all(high_errs[i + 1] <= high_errs[i] + 1e-14 for i in range(len(high_errs) - 1))

    render_markdown_table(
        [t["verif_metric"], t["verif_ref"], t["verif_computed"], t["verif_error"], t["verif_status"]],
        [
            [
                t["lbl_c2_inf_err"],
                "0.00000000",
                f"{max_inf_err:.2e}",
                f"{max_inf_err:.2e}",
                t["badge_pass"] if max_inf_err < 1e-12 else t["badge_fail"],
            ],
            [
                t["lbl_c2_mono"],
                "e(25%) >= ... >= e(100%)",
                f"{high_errs[0]:.2e} → {high_errs[-1]:.2e}",
                "Monotonic" if mono_inf_ok else "Non-monotonic",
                t["badge_pass"] if mono_inf_ok else t["badge_fail"],
            ],
        ],
        alignments=["left", "right", "right", "right", "center"],
    )

    # --- Check 3: Weights Sum to 1 ---
    st.subheader(t["check3_title"])
    st.caption(t["check3_desc"])

    w_prior_reopt = optimize_mv_weights(pi, cov, delta, budget_constrained=True)
    sum_mkt = float(np.sum(w_mkt))
    sum_bl = float(np.sum(w_bl))
    sum_bl_inf = float(np.sum(res_inf["w_bl"]))
    sum_prior_re = float(np.sum(w_prior_reopt))

    c3_rows = [
        [
            t["lbl_c3_mkt"],
            "1.00000000",
            f"{sum_mkt:.10f}",
            f"{abs(sum_mkt - 1.0):.2e}",
            t["badge_pass"] if abs(sum_mkt - 1.0) < 1e-12 else t["badge_fail"],
        ],
        [
            t["lbl_c3_bl"],
            "1.00000000",
            f"{sum_bl:.10f}",
            f"{abs(sum_bl - 1.0):.2e}",
            t["badge_pass"] if abs(sum_bl - 1.0) < 1e-12 else t["badge_fail"],
        ],
        [
            t["lbl_c3_bl_inf"],
            "1.00000000",
            f"{sum_bl_inf:.10f}",
            f"{abs(sum_bl_inf - 1.0):.2e}",
            t["badge_pass"] if abs(sum_bl_inf - 1.0) < 1e-12 else t["badge_fail"],
        ],
        [
            t["lbl_c3_prior_reopt"],
            "1.00000000",
            f"{sum_prior_re:.10f}",
            f"{abs(sum_prior_re - 1.0):.2e}",
            t["badge_pass"] if abs(sum_prior_re - 1.0) < 1e-12 else t["badge_fail"],
        ],
    ]
    render_markdown_table(
        [t["verif_metric"], t["verif_ref"], t["verif_computed"], t["verif_error"], t["verif_status"]],
        c3_rows,
        alignments=["left", "right", "right", "right", "center"],
    )

    # --- Check 4: Implied Returns Reproduce Market Weights Under the Prior ---
    st.subheader(t["check4_title"])
    st.caption(t["check4_desc"])

    w_uncon_prior = optimize_mv_weights(pi, cov, delta, budget_constrained=False)
    inv_sig_pi = np.linalg.solve(cov, pi)
    w_tan_prior = inv_sig_pi / float(np.sum(inv_sig_pi))
    pi_round_trip = equilibrium_implied_returns(delta, cov, w_prior_reopt)

    err_uncon = float(np.max(np.abs(w_uncon_prior - w_mkt)))
    err_budget = float(np.max(np.abs(w_prior_reopt - w_mkt)))
    err_tan = float(np.max(np.abs(w_tan_prior - w_mkt)))
    err_pi_rt = float(np.max(np.abs(pi_round_trip - pi)))

    c4_rows = [
        [
            t["lbl_c4_uncon"],
            "||w - w_mkt||_∞ = 0",
            f"{err_uncon:.2e}",
            f"{err_uncon:.2e}",
            t["badge_pass"] if err_uncon < 1e-12 else t["badge_fail"],
        ],
        [
            t["lbl_c4_budget"],
            "||w - w_mkt||_∞ = 0",
            f"{err_budget:.2e}",
            f"{err_budget:.2e}",
            t["badge_pass"] if err_budget < 1e-12 else t["badge_fail"],
        ],
        [
            t["lbl_c4_tangency"],
            "||w - w_mkt||_∞ = 0",
            f"{err_tan:.2e}",
            f"{err_tan:.2e}",
            t["badge_pass"] if err_tan < 1e-12 else t["badge_fail"],
        ],
        [
            t["lbl_c4_pi_check"],
            "||Π_rt - Π||_∞ = 0",
            f"{err_pi_rt:.2e}",
            f"{err_pi_rt:.2e}",
            t["badge_pass"] if err_pi_rt < 1e-12 else t["badge_fail"],
        ],
    ]
    render_markdown_table(
        [t["verif_metric"], t["verif_ref"], t["verif_computed"], t["verif_error"], t["verif_status"]],
        c4_rows,
        alignments=["left", "right", "right", "right", "center"],
    )


    # --- Round 4 uniform summary panel (rendered in the slot at the top) ---
    _max_w_sum_err = max(
        abs(sum_mkt - 1.0),
        abs(sum_bl - 1.0),
        abs(sum_bl_inf - 1.0),
        abs(sum_prior_re - 1.0),
    )
    with verification_panel_slot.container():
        render_verification_panel(
            [
                VerificationCheck(
                    name_en="Zero-confidence limit (posterior → prior)",
                    name_zh="零信心极限（后验收敛至先验）",
                    passed=bool(
                        err_zero_mu < 1e-8
                        and err_zero_w < 1e-7
                        and err_prec_cross < 1e-12
                    ),
                    expected=0.0,
                    actual=err_zero_mu,
                    tolerance=1e-8,
                    detail_en=(
                        f"weight err {err_zero_w:.2e} (tol 1e-7); "
                        f"Kalman/Woodbury vs precision-form err "
                        f"{err_prec_cross:.2e} (tol 1e-12)"
                    ),
                    detail_zh=(
                        f"权重误差 {err_zero_w:.2e}（容差 1e-7）；"
                        f"Kalman/Woodbury 与精度矩阵形式误差 "
                        f"{err_prec_cross:.2e}（容差 1e-12）"
                    ),
                ),
                VerificationCheck(
                    name_en="Full-confidence limit (posterior → view)",
                    name_zh="满信心极限（后验收敛至观点）",
                    passed=bool(max_inf_err < 1e-12 and mono_inf_ok),
                    expected=0.0,
                    actual=max_inf_err,
                    tolerance=1e-12,
                    detail_en=(
                        f"view err sweep {high_errs[0]:.2e} → "
                        f"{high_errs[-1]:.2e}, monotonic: {mono_inf_ok}"
                    ),
                    detail_zh=(
                        f"观点误差扫描 {high_errs[0]:.2e} → "
                        f"{high_errs[-1]:.2e}，单调：{mono_inf_ok}"
                    ),
                ),
                VerificationCheck(
                    name_en="Portfolio weights sum to 1",
                    name_zh="组合权重加总为 1",
                    passed=bool(_max_w_sum_err < 1e-12),
                    expected=1.0,
                    actual=sum_bl,
                    tolerance=1e-12,
                    detail_en=(
                        f"max |sum - 1| across market, BL, full-confidence "
                        f"BL and re-optimized prior: {_max_w_sum_err:.2e}"
                    ),
                    detail_zh=(
                        f"市场、BL、满信心 BL 与先验重优化权重中 "
                        f"|加总 - 1| 最大值：{_max_w_sum_err:.2e}"
                    ),
                ),
                VerificationCheck(
                    name_en="Implied returns reproduce market weights",
                    name_zh="均衡隐含收益还原市场权重",
                    passed=bool(
                        err_uncon < 1e-12
                        and err_budget < 1e-12
                        and err_tan < 1e-12
                        and err_pi_rt < 1e-12
                    ),
                    expected=0.0,
                    actual=max(err_uncon, err_budget, err_tan, err_pi_rt),
                    tolerance=1e-12,
                    detail_en=(
                        f"unconstrained {err_uncon:.2e}; budget "
                        f"{err_budget:.2e}; tangency {err_tan:.2e}; "
                        f"implied-return round-trip {err_pi_rt:.2e}"
                    ),
                    detail_zh=(
                        f"无约束 {err_uncon:.2e}；预算约束 "
                        f"{err_budget:.2e}；切线组合 {err_tan:.2e}；"
                        f"隐含收益往返 {err_pi_rt:.2e}"
                    ),
                ),
            ],
            lang=lang,
            show_heading=False,
        )


if __name__ == "__main__":
    run_with_state_persistence(main, "lab15", PERSISTED_PARAMS)
