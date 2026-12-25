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
    'flab::w::lab03::lang': "English",
    'n_assets': NO_DEFAULT,
    'W0': NO_DEFAULT,
    'T': NO_DEFAULT,
    'n_paths': NO_DEFAULT,
    'seed': NO_DEFAULT,
    'w_*': NO_DEFAULT,
    'mu_*': NO_DEFAULT,
    'sig_*': NO_DEFAULT,
    'corr_*': NO_DEFAULT,
}
from mc_lab.stats_helpers import norm_cdf as _norm_cdf_scalar  # noqa: E402
from mc_lab.stats_helpers import (  # noqa: E402
    norm_cdf_array,
    norm_pdf_array,
    norm_ppf,  # noqa: E402
)
from mc_lab.stats_helpers import norm_pdf as _norm_pdf_scalar  # noqa: E402

# ---------------------------------------------------------------------------
# Page Configuration (must be the first Streamlit call)
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Portfolio Risk Lab | 投资组合风险实验室",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Constants & Pure-Python / NumPy Normal Distribution (no SciPy required)
# ---------------------------------------------------------------------------
SQRT_2 = math.sqrt(2.0)
INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)
TRADING_DAYS_PER_YEAR = 252
DEFAULT_SEED = 42

ASSET_DEFAULTS = [
    {"en": "Asset 1 (Equities)", "zh": "资产 1（股票）", "w": 50.0, "mu": 8.0, "sig": 18.0},
    {"en": "Asset 2 (Bonds)", "zh": "资产 2（债券）", "w": 35.0, "mu": 3.5, "sig": 6.0},
    {"en": "Asset 3 (Gold)", "zh": "资产 3（黄金）", "w": 15.0, "mu": 4.5, "sig": 15.0},
    {"en": "Asset 4 (REITs)", "zh": "资产 4（房地产信托）", "w": 15.0, "mu": 6.5, "sig": 16.0},
]

PAIR_DEFAULT_CORRS = {
    (0, 1): 0.10,
    (0, 2): 0.05,
    (0, 3): 0.55,
    (1, 2): 0.20,
    (1, 3): 0.25,
    (2, 3): 0.10,
}


def norm_pdf(x):
    return norm_pdf_array(x) if isinstance(x, np.ndarray) else _norm_pdf_scalar(x)


def norm_cdf(x):
    return norm_cdf_array(x) if isinstance(x, np.ndarray) else _norm_cdf_scalar(x)


Z_95 = norm_ppf(0.95)
Z_99 = norm_ppf(0.99)


# ---------------------------------------------------------------------------
# Correlation Matrix Validation, Analytic Portfolio Math & Monte Carlo Engine
# ---------------------------------------------------------------------------
def ensure_valid_corr_matrix(corr_raw):
    """
    Validate that a symmetric unit-diagonal correlation matrix is positive definite.
    If not, project it to the nearest valid positive-definite correlation matrix.
    Returns (corr_valid, was_adjusted, min_eig_raw).
    """
    corr = 0.5 * (corr_raw + corr_raw.T)
    np.fill_diagonal(corr, 1.0)
    eigvals, eigvecs = np.linalg.eigh(corr)
    min_eig = float(np.min(eigvals))
    if min_eig >= 1e-8:
        return corr, False, min_eig

    clipped = np.maximum(eigvals, 1e-6)
    rebuilt = (eigvecs * clipped) @ eigvecs.T
    rebuilt = 0.5 * (rebuilt + rebuilt.T)
    inv_diag = 1.0 / np.sqrt(np.diag(rebuilt))
    proj = rebuilt * np.outer(inv_diag, inv_diag)
    proj = 0.5 * (proj + proj.T)
    np.fill_diagonal(proj, 1.0)
    return proj, True, min_eig


def analytic_portfolio_metrics(weights, mus, sigmas, corr, W0, T):
    """
    Closed-form Modern Portfolio Theory and Log-Normal terminal wealth analytics
    for a continuously rebalanced multi-asset portfolio:
      dW_t / W_t = mu_p dt + sum_i w_i sigma_i dB_{i,t}
    where Cov(dB_i, dB_j) = rho_{ij} dt.
    """
    w = np.asarray(weights, dtype=np.float64)
    mu = np.asarray(mus, dtype=np.float64)
    sig = np.asarray(sigmas, dtype=np.float64)
    R = np.asarray(corr, dtype=np.float64)

    cov = np.outer(sig, sig) * R
    mu_p = float(w @ mu)
    var_p = float(w @ cov @ w)
    vol_p = math.sqrt(max(var_p, 1e-16))

    # Decomposition into own-variance vs cross-covariance terms
    own_var = float(np.sum((w * sig) ** 2))
    cross_cov = var_p - own_var

    # Diversification & Euler risk decomposition
    weighted_avg_vol = float(np.sum(np.abs(w) * sig))
    div_benefit = weighted_avg_vol - vol_p
    div_ratio = weighted_avg_vol / vol_p if vol_p > 0 else 1.0

    cov_w = cov @ w
    mctr = cov_w / vol_p
    ctr = w * mctr
    risk_share = ctr / vol_p

    # Exact Log-Normal terminal wealth moments: ln(W_T / W_0) ~ N(m_T, s_T^2)
    m_T = (mu_p - 0.5 * var_p) * T
    s_T = vol_p * math.sqrt(T)

    exp_wealth = W0 * math.exp(mu_p * T)
    med_wealth = W0 * math.exp(m_T)
    std_wealth = exp_wealth * math.sqrt(max(math.exp(var_p * T) - 1.0, 0.0))

    # Exact Log-Normal VaR and Expected Shortfall (dollar losses: L = W_0 - W_T)
    q05_wealth = W0 * math.exp(m_T - Z_95 * s_T)
    q01_wealth = W0 * math.exp(m_T - Z_99 * s_T)
    var_95 = W0 - q05_wealth
    var_99 = W0 - q01_wealth

    tail_mean_95 = exp_wealth * norm_cdf(-Z_95 - s_T) / 0.05
    tail_mean_99 = exp_wealth * norm_cdf(-Z_99 - s_T) / 0.01
    es_95 = W0 - tail_mean_95
    es_99 = W0 - tail_mean_99

    prob_loss = norm_cdf(-m_T / s_T) if s_T > 0 else (1.0 if m_T < 0 else 0.0)

    return {
        "cov": cov,
        "mu_p": mu_p,
        "var_p": var_p,
        "vol_p": vol_p,
        "own_var": own_var,
        "cross_cov": cross_cov,
        "weighted_avg_vol": weighted_avg_vol,
        "div_benefit": div_benefit,
        "div_ratio": div_ratio,
        "mctr": mctr,
        "ctr": ctr,
        "risk_share": risk_share,
        "m_T": m_T,
        "s_T": s_T,
        "exp_wealth": exp_wealth,
        "med_wealth": med_wealth,
        "std_wealth": std_wealth,
        "var_95": var_95,
        "es_95": es_95,
        "var_99": var_99,
        "es_99": es_99,
        "prob_loss": prob_loss,
    }


def lognorm_wealth_pdf(w_grid, W0, m_T, s_T):
    """Exact probability density function of terminal wealth W_T."""
    w = np.asarray(w_grid, dtype=np.float64)
    z = (np.log(w / W0) - m_T) / s_T
    return np.exp(-0.5 * z * z) / (w * s_T * math.sqrt(2.0 * math.pi))


@st.cache_data(show_spinner=False)
def run_portfolio_simulation(
    weights_t,
    mus_t,
    sigmas_t,
    corr_flat_t,
    W0,
    T,
    n_paths,
    n_steps,
    seed,
):
    """
    Seed-fixed multi-asset correlated Monte Carlo simulation using Cholesky
    factorization of the correlation matrix. Reproducible for identical inputs.
    """
    n_assets = len(weights_t)
    w = np.asarray(weights_t, dtype=np.float64)
    mu = np.asarray(mus_t, dtype=np.float64)
    sig = np.asarray(sigmas_t, dtype=np.float64)
    R = np.asarray(corr_flat_t, dtype=np.float64).reshape((n_assets, n_assets))

    L_corr = np.linalg.cholesky(R)
    chol_residual = float(np.linalg.norm(L_corr @ L_corr.T - R, ord="fro"))

    dt = T / n_steps
    sqrt_dt = math.sqrt(dt)
    mu_p = float(w @ mu)
    cov_analytic = np.outer(sig, sig) * R
    var_p_analytic = float(w @ cov_analytic @ w)
    drift_step = (mu_p - 0.5 * var_p_analytic) * dt

    rng = np.random.default_rng(int(seed))

    n_sample_paths = min(80, n_paths)
    sample_paths = np.empty((n_sample_paths, n_steps + 1), dtype=np.float64)
    sample_paths[:, 0] = W0

    # Percentile fan bands tracked at every time step
    q_levels = [0.05, 0.25, 0.50, 0.75, 0.95]
    fan_bands = np.empty((len(q_levels), n_steps + 1), dtype=np.float64)
    fan_bands[:, 0] = W0

    log_w = np.full(n_paths, math.log(W0), dtype=np.float64)

    # Online sufficient statistics across all (n_paths * n_steps) increments
    step_count = n_paths * n_steps
    sum_port_ret = 0.0
    sum_port_ret_sq = 0.0
    sum_asset_shocks = np.zeros(n_assets, dtype=np.float64)
    sum_asset_outer = np.zeros((n_assets, n_assets), dtype=np.float64)

    sig_sqrt_dt = sig * sqrt_dt

    for step in range(1, n_steps + 1):
        eps = rng.standard_normal((n_paths, n_assets))
        z_corr = eps @ L_corr.T
        asset_shocks = z_corr * sig_sqrt_dt
        port_shock = asset_shocks @ w
        port_log_ret = drift_step + port_shock

        log_w += port_log_ret

        # Accumulate exact sample covariance and step volatility stats
        sum_port_ret += float(np.sum(port_log_ret))
        sum_port_ret_sq += float(np.sum(port_log_ret * port_log_ret))
        sum_asset_shocks += np.sum(asset_shocks, axis=0)
        sum_asset_outer += asset_shocks.T @ asset_shocks

        # Store sample paths and cross-sectional wealth percentiles
        sample_paths[:, step] = np.exp(log_w[:n_sample_paths])
        fan_bands[:, step] = np.exp(np.quantile(log_w, q_levels))

    # Annualized step-level portfolio variance & covariance matrix
    mean_step_ret = sum_port_ret / step_count
    var_step = (sum_port_ret_sq - step_count * mean_step_ret * mean_step_ret) / (step_count - 1)
    sim_step_var_ann = float(var_step / dt)
    sim_step_vol_ann = math.sqrt(max(sim_step_var_ann, 0.0))

    mean_asset_shock = sum_asset_shocks / step_count
    cov_step_sample = (
        sum_asset_outer - step_count * np.outer(mean_asset_shock, mean_asset_shock)
    ) / (step_count - 1)
    sim_cov_ann = cov_step_sample / dt
    sim_var_from_cov = float(w @ sim_cov_ann @ w)

    # Terminal wealth distribution and tail risk metrics
    w_terminal = np.exp(log_w)
    term_log_ret = log_w - math.log(W0)
    sim_term_var_ann = float(np.var(term_log_ret, ddof=1) / T)
    sim_term_vol_ann = math.sqrt(max(sim_term_var_ann, 0.0))

    sim_exp_wealth = float(np.mean(w_terminal))
    sim_exp_wealth_se = float(np.std(w_terminal, ddof=1) / math.sqrt(n_paths))
    sim_med_wealth = float(np.median(w_terminal))
    sim_std_wealth = float(np.std(w_terminal, ddof=1))

    losses = W0 - w_terminal
    sorted_losses = np.sort(losses)[::-1]
    k95 = max(1, int(round(0.05 * n_paths)))
    k99 = max(1, int(round(0.01 * n_paths)))

    sim_var_95 = float(np.quantile(losses, 0.95))
    sim_es_95 = float(np.mean(sorted_losses[:k95]))
    sim_var_99 = float(np.quantile(losses, 0.99))
    sim_es_99 = float(np.mean(sorted_losses[:k99]))
    sim_prob_loss = float(np.mean(losses > 0.0))

    t_grid = np.linspace(0.0, T, n_steps + 1)

    return {
        "t_grid": t_grid,
        "sample_paths": sample_paths,
        "fan_bands": fan_bands,
        "w_terminal": w_terminal,
        "losses": losses,
        "chol_residual": chol_residual,
        "sim_cov_ann": sim_cov_ann,
        "sim_var_from_cov": sim_var_from_cov,
        "sim_step_var_ann": sim_step_var_ann,
        "sim_step_vol_ann": sim_step_vol_ann,
        "sim_term_var_ann": sim_term_var_ann,
        "sim_term_vol_ann": sim_term_vol_ann,
        "sim_exp_wealth": sim_exp_wealth,
        "sim_exp_wealth_se": sim_exp_wealth_se,
        "sim_med_wealth": sim_med_wealth,
        "sim_std_wealth": sim_std_wealth,
        "sim_var_95": sim_var_95,
        "sim_es_95": sim_es_95,
        "sim_var_99": sim_var_99,
        "sim_es_99": sim_es_99,
        "sim_prob_loss": sim_prob_loss,
        "step_count": step_count,
    }


# ---------------------------------------------------------------------------
# Matplotlib CJK Font Detection (graceful fallback if no CJK font installed)
# ---------------------------------------------------------------------------
@st.cache_resource
def detect_cjk_font():
    preferred = [
        "PingFang SC",
        "Hiragino Sans GB",
        "Heiti SC",
        "Microsoft YaHei",
        "SimHei",
        "Noto Sans CJK SC",
        "Noto Sans CJK JP",
        "WenQuanYi Micro Hei",
        "Source Han Sans SC",
        "Arial Unicode MS",
    ]
    available = {f.name for f in fm.fontManager.ttflist}
    for font_name in preferred:
        if font_name in available:
            return font_name
    return None


def configure_matplotlib(lang):
    cjk_font = detect_cjk_font()
    plt.rcParams["axes.unicode_minus"] = False
    if lang == "zh" and cjk_font:
        plt.rcParams["font.sans-serif"] = [cjk_font, "DejaVu Sans"]
        return True
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
    return False


# ---------------------------------------------------------------------------
# Bilingual Text Dictionary (English & Simplified Chinese)
# ---------------------------------------------------------------------------
TEXT = {
    "en": {
        "title": "#03 · Portfolio Risk",
        "subtitle": (
            "Interactive multi-asset Monte Carlo portfolio lab: configure 2 to 4 assets "
            "(weights, expected returns, volatilities, and correlations), explore simulated "
            "wealth paths, VaR (95% / 99%), and Expected Shortfall, and verify every simulated "
            "risk metric against closed-form portfolio theory."
        ),
        "sidebar_header": "Portfolio & Simulation Setup",
        "presets_label": "Quick Scenarios",
        "preset_6040": "60/40 Classic (2)",
        "preset_bal3": "Balanced 3-Asset",
        "preset_all4": "All-Weather (4)",
        "preset_highcorr": "High-Corr Tech (3)",
        "num_assets": "Number of Assets",
        "horizon_label": "Investment Horizon T (years)",
        "init_wealth": "Initial Portfolio Value W₀ ($)",
        "num_paths": "Monte Carlo Paths (N)",
        "seed_label": "Random Seed (fixed = reproducible)",
        "assets_section": "Asset Weights, Returns & Volatilities",
        "weight_raw": "Weight",
        "weight_norm_note": "Normalized weights (sum = 100%): ",
        "zero_weight_warn": "All weights were 0; equal weights applied automatically.",
        "mu_label": "Exp. Return μ (%)",
        "sig_label": "Volatility σ (%)",
        "corr_section": "Pairwise Correlations (ρ)",
        "corr_adjusted_warn": (
            "Your pairwise correlation combination is not mathematically positive definite "
            "(min eigenvalue = {min_eig:.4f}). To keep the simulation and analytic formula "
            "consistent, the lab projected it to the nearest valid correlation matrix."
        ),
        "verif_badge_pass": (
            "Verified: Simulated Step Volatility ({sim:.4%}) vs. Analytic √(wᵀΣw) ({ana:.4%}) "
            "— Abs Error = {err:.4%} (PASS, seed={seed})"
        ),
        "verif_badge_warn": (
            "Check Precision: Simulated Step Volatility ({sim:.4%}) vs. Analytic √(wᵀΣw) ({ana:.4%}) "
            "— Abs Error = {err:.4%}"
        ),
        "kpi_mu": "Portfolio Exp. Return (μₚ)",
        "kpi_vol_ana": "Analytic Volatility (σₚ)",
        "kpi_vol_sim": "Simulated Vol (Terminal)",
        "kpi_div": "Diversification Benefit",
        "kpi_var95": "95% VaR (Simulated)",
        "kpi_es95": "95% ES / CVaR (Sim)",
        "kpi_var99": "99% VaR (Simulated)",
        "kpi_es99": "99% ES / CVaR (Sim)",
        "kpi_vs_ana": "Analytic: {val}",
        "kpi_div_sub": "Weighted avg σ: {wavg:.2%}",
        "tab_paths": "Portfolio Paths & Risk Mix",
        "tab_dist": "VaR, ES & Terminal Wealth",
        "tab_explainer": "How Portfolio Risk Works",
        "tab_verify": "Verification Panel",
        "paths_intro": (
            "Each faint line is one simulated portfolio trajectory drawn from correlated "
            "multi-asset shocks via Cholesky factorization. Shaded bands show the 5th–95th "
            "and 25th–75th percentiles across all N simulated paths, overlaid with the "
            "exact closed-form expected and median wealth curves."
        ),
        "risk_mix_header": "Diversification & Component Risk Breakdown",
        "risk_mix_intro": (
            "Compare the portfolio's diversified volatility against a naive weighted average "
            "of individual volatilities (left), and compare each asset's capital weight "
            "against its true share of total portfolio risk (right)."
        ),
        "dist_intro": (
            "Histogram of simulated terminal portfolio values overlaid with the exact "
            "closed-form Log-Normal density (left), paired with the Profit/Loss tail view "
            "highlighting 95% and 99% Value-at-Risk (VaR) and Expected Shortfall (right)."
        ),
        "live_tail_header": "Plain-Language Reading (With Your Current Portfolio)",
        "live_tail_body": (
            "Starting with **${W0:,.0f}** over **{T:.2f} year(s)** (expected return **{mu:.2%}**, "
            "analytic volatility **{vol:.2%}**):\n"
            "- **95% VaR = ${var95:,.0f} ({var95_pct:.2%})**: In the worst 5% of simulated outcomes, "
            "the portfolio loses at least **${var95:,.0f}** (ending below **${w95:,.0f}**).\n"
            "- **95% Expected Shortfall (CVaR) = ${es95:,.0f} ({es95_pct:.2%})**: *When* an outcome "
            "lands in that worst 5% tail, the **average** loss is **${es95:,.0f}** — always larger "
            "than VaR because ES measures the full severity of the tail.\n"
            "- **99% VaR = ${var99:,.0f} ({var99_pct:.2%})** and **99% ES = ${es99:,.0f} ({es99_pct:.2%})**: "
            "Extreme 1-in-100 tail benchmarks. Probability of finishing below initial wealth: **{ploss:.1%}**."
        ),
        "dist_table_header": "Simulated vs. Exact Closed-Form Tail Risk Summary",
        "exp_div_header": "1. Why Diversification Works: Own-Variance vs. Cross-Covariance",
        "exp_div_text": (
            "Portfolio variance is **σₚ² = wᵀΣw = Σ wᵢ²σᵢ² + Σᵢ≠ⱼ wᵢwⱼρᵢⱼσᵢσⱼ**. "
            "Notice there are two pieces: each asset's standalone variance and the cross-asset "
            "covariance terms controlled by correlation ρ. When correlations are less than +1, "
            "bad days in one asset are partly offset by another, pulling total portfolio volatility "
            "below the weighted average of its parts."
        ),
        "exp_own_var": "Own-Variance Terms (Σ wᵢ²σᵢ²)",
        "exp_cross_cov": "Cross-Covariance Terms (Σᵢ≠ⱼ wᵢwⱼρᵢⱼσᵢσⱼ)",
        "exp_total_var": "Total Analytic Variance (wᵀΣw)",
        "exp_var_es_header": "2. VaR vs. Expected Shortfall (CVaR)",
        "exp_var_es_text": (
            "- **Value-at-Risk (VaR)** marks a single boundary on the loss distribution "
            "(e.g., the 95th percentile loss). It tells you *how bad things have to get* to enter "
            "the worst 5%, but says nothing about how catastrophic losses are *beyond* that line.\n"
            "- **Expected Shortfall (ES / CVaR)** takes the average of all losses beyond the VaR "
            "threshold. Because it captures extreme tail severity and always rewards diversification "
            "(subadditivity), modern banking standards (Basel III) rely heavily on ES alongside VaR."
        ),
        "exp_corr_header": "3. How Correlation Shifts Portfolio Risk (Live Sweep)",
        "exp_corr_intro": (
            "Holding your current weights, returns, and volatilities fixed, the charts below "
            "sweep a uniform pairwise correlation across all assets. The red star shows where "
            "your actual portfolio currently sits."
        ),
        "exp_rc_header": "4. Risk Contribution Table (Capital Weight vs. Risk Share)",
        "exp_rc_intro": (
            "A common surprise in portfolio management: an asset with 50%–60% of the dollars "
            "can generate 80%–90% of the risk if its volatility is much higher than the rest "
            "of the portfolio. Euler's theorem guarantees that Component Risk Contributions sum "
            "exactly to total portfolio volatility σₚ."
        ),
        "col_asset": "Asset",
        "col_weight": "Weight (wᵢ)",
        "col_mu": "Exp. Return (μᵢ)",
        "col_sig": "Volatility (σᵢ)",
        "col_mctr": "Marginal Risk (MCTR)",
        "col_ctr": "Component Risk (CTR)",
        "col_rshare": "Share of Total Risk",
        "verify_header": "Simulated vs. Analytic Portfolio Risk Verification",
        "verify_intro": (
            "Every key quantity from the seed-fixed Monte Carlo simulation is checked against "
            "its exact closed-form value from Modern Portfolio Theory (σₚ = √(wᵀΣw)) and "
            "exact Log-Normal wealth dynamics. Increase N in the sidebar to watch Monte Carlo "
            "errors shrink at rate 1/√N."
        ),
        "v_step_vol": "Step-Level Vol Abs Error",
        "v_term_vol": "Terminal Vol Abs Error",
        "v_cov_err": "Cov Matrix Max Entry Err",
        "col_metric": "Quantity",
        "col_analytic": "Analytic (Closed-Form)",
        "col_sim": "Monte Carlo Simulated",
        "col_abs_err": "Abs Error",
        "col_rel_err": "Rel Error",
        "col_status": "Status",
        "status_pass": "PASS",
        "status_check": "CHECK",
        "ident_header": "Exact Matrix & Accounting Identities",
        "col_ident": "Identity",
        "col_lhs": "Computed Value",
        "col_rhs": "Exact Target",
        "col_res": "Abs Residual",
        "cov_comp_header": "Target vs. Simulated Annualized Covariance Matrix (Σ)",
        "cov_target_label": "Analytic Covariance Matrix Σ = diag(σ) · R · diag(σ)",
        "cov_sim_label": "Simulated Annualized Covariance Matrix Σ̂ (from all step shocks)",
        "bench_header": "Fixed Textbook Reference Benchmark (2-Asset 60/40 Case)",
        "bench_intro": (
            "Independently checks a classic 2-asset portfolio (w=[0.6, 0.4], μ=[8%, 3%], "
            "σ=[20%, 8%], ρ=0.25, W₀=$100,000, T=1.0) on every run against exact hand-verified "
            "reference values."
        ),
        "col_bench_qty": "Benchmark Quantity",
        "col_bench_comp": "Computed",
        "col_bench_ref": "Exact Reference",
        "font_fallback_note": "",
        "chart": {
            "paths_title": "Simulated Portfolio Wealth Paths (N = {n:,}, Seed = {seed})",
            "paths_x": "Time (Years)",
            "paths_y": "Portfolio Value ($)",
            "band_90": "5th–95th Percentile",
            "band_50": "25th–75th Percentile",
            "sim_med": "Simulated Median",
            "ana_mean": "Analytic Mean W₀·e^(μₚt)",
            "ana_med": "Analytic Median",
            "sample_path": "Sample Paths",
            "div_title": "Diversification Effect (Annualized Vol)",
            "div_wavg": "Weighted Avg σ",
            "div_port": "Portfolio σₚ",
            "rc_title": "Capital Weight vs. Share of Total Risk",
            "rc_weight": "Capital Weight (%)",
            "rc_risk": "Risk Share (%)",
            "dist_title": "Terminal Wealth Distribution vs. Exact Log-Normal PDF",
            "dist_x": "Terminal Portfolio Value W_T ($)",
            "dist_y": "Probability Density",
            "pdf_label": "Exact Log-Normal PDF",
            "sim_hist": "Simulated W_T",
            "init_w": "Initial W₀",
            "loss_title": "Terminal Loss Distribution (L = W₀ − W_T) & Tail Risk",
            "loss_x": "Dollar Loss ($; negative = gain)",
            "loss_y": "Probability Density",
            "corr_vol_title": "Portfolio Volatility vs. Pairwise Correlation",
            "corr_tail_title": "95% VaR & Expected Shortfall vs. Correlation",
            "corr_x": "Uniform Pairwise Correlation (ρ)",
            "corr_curr": "Current Portfolio",
            "var95_lbl": "95% VaR",
            "es95_lbl": "95% ES (CVaR)",
            "var99_lbl": "99% VaR",
            "es99_lbl": "99% ES (CVaR)",
        },
    },
    "zh": {
        "title": "#03 · 投资组合风险与 VaR",
        "subtitle": (
            "交互式多资产蒙特卡洛风险实验：自由配置 2 至 4 个资产的权重、预期收益率、波动率与相关性，"
            "观察投资组合财富路径、VaR（95% / 99%）、期望亏空（Expected Shortfall）及期末财富分布，"
            "并将全部模拟指标与闭式组合方差公式逐项校验。"
        ),
        "sidebar_header": "组合与模拟参数",
        "presets_label": "快捷情景预设",
        "preset_6040": "经典 60/40（2 资产）",
        "preset_bal3": "均衡 3 资产",
        "preset_all4": "全天候 4 资产",
        "preset_highcorr": "高相关科技（3 资产）",
        "num_assets": "资产数量",
        "horizon_label": "投资期限 T（年）",
        "init_wealth": "初始组合本金 W₀ ($)",
        "num_paths": "蒙特卡洛模拟路径数 (N)",
        "seed_label": "随机种子（固定即可完全复现）",
        "assets_section": "各资产权重、预期收益与波动率",
        "weight_raw": "权重",
        "weight_norm_note": "归一化权重（总和 = 100%）：",
        "zero_weight_warn": "所有权重均为 0，已自动切换为等权重配置。",
        "mu_label": "年化预期收益 μ (%)",
        "sig_label": "年化波动率 σ (%)",
        "corr_section": "两两相关系数 (ρ)",
        "corr_adjusted_warn": (
            "当前输入的相关系数矩阵不满足数学正定条件（最小特征值 = {min_eig:.4f}）。"
            "为保证解析公式与 Cholesky 模拟严格一致，已自动将其投影至最近的有效正定相关矩阵。"
        ),
        "verif_badge_pass": (
            "校验通过：步长模拟年化波动率 ({sim:.4%}) vs. 解析解 √(wᵀΣw) ({ana:.4%}) "
            "— 绝对误差 = {err:.4%}（PASS，seed={seed}）"
        ),
        "verif_badge_warn": (
            "请关注精度：步长模拟年化波动率 ({sim:.4%}) vs. 解析解 √(wᵀΣw) ({ana:.4%}) "
            "— 绝对误差 = {err:.4%}"
        ),
        "kpi_mu": "组合预期年化收益 (μₚ)",
        "kpi_vol_ana": "组合解析波动率 (σₚ)",
        "kpi_vol_sim": "期末模拟年化波动率",
        "kpi_div": "分散化降波收益",
        "kpi_var95": "95% VaR（模拟值）",
        "kpi_es95": "95% 期望亏空 ES（模拟）",
        "kpi_var99": "99% VaR（模拟值）",
        "kpi_es99": "99% 期望亏空 ES（模拟）",
        "kpi_vs_ana": "解析值：{val}",
        "kpi_div_sub": "加权平均 σ：{wavg:.2%}",
        "tab_paths": "模拟路径与风险构成",
        "tab_dist": "VaR、期望亏空与期末财富",
        "tab_explainer": "组合风险原理解读",
        "tab_verify": "数值校验面板",
        "paths_intro": (
            "每一条浅色细线代表一条由 Cholesky 分解生成的相关多资产蒙特卡洛路径。"
            "阴影带展示全部 N 条路径的 5%–95% 与 25%–75% 分位数区间，并叠加闭式解析均值与中位数曲线。"
        ),
        "risk_mix_header": "分散化降险效果与各资产风险贡献",
        "risk_mix_intro": (
            "左图对比组合实际波动率与各资产波动率简单加权平均值（直观呈现分散化收益）；"
            "右图对比各资产的资金权重与它实际贡献的风险占比。"
        ),
        "dist_intro": (
            "左图展示蒙特卡洛期末财富直方图并叠加精确的对数正态理论密度曲线；"
            "右图展示损益尾部视角，清晰标出 95% 与 99% 的 VaR 临界线及期望亏空（ES）均值。"
        ),
        "live_tail_header": "当前组合的通俗风险读数",
        "live_tail_body": (
            "以 **${W0:,.0f}** 初始本金投资 **{T:.2f} 年**（年化预期收益 **{mu:.2%}**，解析波动率 **{vol:.2%}**）：\n"
            "- **95% VaR = ${var95:,.0f}（{var95_pct:.2%}）**：在最差的 5% 模拟情景中，"
            "组合至少亏损 **${var95:,.0f}**（期末财富跌破 **${w95:,.0f}**）。\n"
            "- **95% 期望亏空 (ES / CVaR) = ${es95:,.0f}（{es95_pct:.2%}）**：一旦落入这最差的 5% 尾部，"
            "**平均**亏损高达 **${es95:,.0f}** —— ES 始终大于 VaR，因为它衡量的是整个尾部的平均严重程度。\n"
            "- **99% VaR = ${var99:,.0f}（{var99_pct:.2%}）**，**99% ES = ${es99:,.0f}（{es99_pct:.2%}）**："
            "百年一遇级别的极端尾部指标。期末亏损（低于初始本金）的模拟概率约为 **{ploss:.1%}**。"
        ),
        "dist_table_header": "尾部风险与期末分布：模拟值 vs. 闭式精确解",
        "exp_div_header": "1. 分散化为什么有效？自身方差项 vs. 交叉协方差项",
        "exp_div_text": (
            "组合方差满足 **σₚ² = wᵀΣw = Σ wᵢ²σᵢ² + Σᵢ≠ⱼ wᵢwⱼρᵢⱼσᵢσⱼ**。"
            "它由两部分构成：各资产自身的方差，以及由相关系数 ρ 控制的交叉协方差项。"
            "只要资产之间不是完全正相关（ρ < 1），一个资产下跌时另一个资产可能企稳或上涨，"
            "从而把组合总波动率拉低到各资产波动率的加权平均值以下。"
        ),
        "exp_own_var": "自身方差项之和 (Σ wᵢ²σᵢ²)",
        "exp_cross_cov": "交叉协方差项之和 (Σᵢ≠ⱼ wᵢwⱼρᵢⱼσᵢσⱼ)",
        "exp_total_var": "组合总解析方差 (wᵀΣw)",
        "exp_var_es_header": "2. VaR 与期望亏空（Expected Shortfall / CVaR）的区别",
        "exp_var_es_text": (
            "- **在险价值 (VaR)** 只刻画损失分布上的一个分位点边界（例如第 95 百分位亏损）。"
            "它告诉你进入最差 5% 情景的门槛是多少，却对突破门槛之后的极端巨亏“视而不见”。\n"
            "- **期望亏空 (ES / CVaR)** 计算的是超过 VaR 阈值的所有尾部情景的**平均亏损**。"
            "由于 ES 能捕捉极端尾部风险且满足次可加性（分散化必然不增风险），巴塞尔协议 III 等现代监管标准已广泛采用 ES。"
        ),
        "exp_corr_header": "3. 相关系数如何改变组合风险（实时扫描）",
        "exp_corr_intro": (
            "保持当前权重、预期收益与波动率不变，下图将所有资产间的两两相关系数统一从低到高扫描，"
            "直观展示相关性飙升时波动率与尾部风险如何急剧放大。红色五角星标示您当前组合所处的位置。"
        ),
        "exp_rc_header": "4. 风险贡献拆解表（资金权重 vs. 实际风险占比）",
        "exp_rc_intro": (
            "投资组合管理中一个经典反直觉现象：某项高波动资产即便只占 50%–60% 的资金，"
            "往往贡献了 80%–90% 的组合总风险。根据欧拉齐次函数定理，各资产的成分风险贡献（CTR）之和严格等于组合总波动率 σₚ。"
        ),
        "col_asset": "资产",
        "col_weight": "资金权重 (wᵢ)",
        "col_mu": "预期收益 (μᵢ)",
        "col_sig": "波动率 (σᵢ)",
        "col_mctr": "边际风险贡献 (MCTR)",
        "col_ctr": "成分风险贡献 (CTR)",
        "col_rshare": "占总风险比例",
        "verify_header": "模拟组合风险 vs. 解析闭式公式校验",
        "verify_intro": (
            "下表将固定随机种子的蒙特卡洛模拟结果与现代投资组合理论闭式公式（σₚ = √(wᵀΣw)）"
            "及精确对数正态期末分布逐一比对。增大左侧路径数 N，可直观观察蒙特卡洛误差按 1/√N 收敛。"
        ),
        "v_step_vol": "步长模拟波动率绝对误差",
        "v_term_vol": "期末模拟波动率绝对误差",
        "v_cov_err": "协方差矩阵最大元素误差",
        "col_metric": "校验指标",
        "col_analytic": "解析闭式参考值",
        "col_sim": "蒙特卡洛模拟值",
        "col_abs_err": "绝对误差",
        "col_rel_err": "相对误差",
        "col_status": "状态",
        "status_pass": "通过",
        "status_check": "检查",
        "ident_header": "精确矩阵与恒等式校验",
        "col_ident": "数学恒等式",
        "col_lhs": "程序计算值",
        "col_rhs": "理论精确值",
        "col_res": "绝对残差",
        "cov_comp_header": "目标解析协方差矩阵 vs. 模拟协方差矩阵 (Σ)",
        "cov_target_label": "解析协方差矩阵 Σ = diag(σ) · R · diag(σ)",
        "cov_sim_label": "模拟年化协方差矩阵 Σ̂（基于全部步长随机冲击）",
        "bench_header": "固定教材标准基准校验（经典 2 资产 60/40 案例）",
        "bench_intro": (
            "每次运行都会独立核对这组固定教材参数（w=[0.6, 0.4], μ=[8%, 3%], σ=[20%, 8%], "
            "ρ=0.25, W₀=$100,000, T=1.0），确保核心矩阵与风险公式始终精确无误。"
        ),
        "col_bench_qty": "基准指标",
        "col_bench_comp": "程序计算值",
        "col_bench_ref": "精确标准参考值",
        "font_fallback_note": (
            "提示：当前运行环境未检测到中文字体，图表坐标轴自动采用英文与数学符号显示以避免乱码。"
        ),
        "chart": {
            "paths_title": "蒙特卡洛组合财富路径（N = {n:,}，Seed = {seed}）",
            "paths_x": "时间（年）",
            "paths_y": "组合价值 ($)",
            "band_90": "5%–95% 分位区间",
            "band_50": "25%–75% 分位区间",
            "sim_med": "模拟中位数",
            "ana_mean": "解析均值 W₀·e^(μₚt)",
            "ana_med": "解析中位数",
            "sample_path": "抽样模拟路径",
            "div_title": "分散化降波效果（年化波动率）",
            "div_wavg": "加权平均 σ",
            "div_port": "组合实际 σₚ",
            "rc_title": "资金权重 vs. 实际风险占比",
            "rc_weight": "资金权重 (%)",
            "rc_risk": "风险占比 (%)",
            "dist_title": "期末财富分布直方图 vs. 精确对数正态密度",
            "dist_x": "期末组合价值 W_T ($)",
            "dist_y": "概率密度",
            "pdf_label": "精确对数正态理论密度",
            "sim_hist": "模拟期末财富 W_T",
            "init_w": "初始本金 W₀",
            "loss_title": "期末亏损分布 (L = W₀ − W_T) 与尾部风险",
            "loss_x": "亏损金额（$；负值代表盈利）",
            "loss_y": "概率密度",
            "corr_vol_title": "组合波动率 vs. 两两相关系数",
            "corr_tail_title": "95% VaR 与期望亏空 vs. 相关系数",
            "corr_x": "统一两两相关系数 (ρ)",
            "corr_curr": "当前组合位置",
            "var95_lbl": "95% VaR",
            "es95_lbl": "95% 期望亏空 ES",
            "var99_lbl": "99% VaR",
            "es99_lbl": "99% 期望亏空 ES",
        },
    },
}


# ---------------------------------------------------------------------------
# Plotting Functions (Matplotlib only)
# ---------------------------------------------------------------------------
def plot_wealth_paths(sim, ana, W0, n_paths, seed, lang, cjk_ready):
    """Plot sample Monte Carlo paths, percentile fan bands, and analytic curves."""
    plot_lang = "zh" if (lang == "zh" and cjk_ready) else "en"
    ch = TEXT[plot_lang]["chart"]

    t_grid = sim["t_grid"]
    fan = sim["fan_bands"]
    samples = sim["sample_paths"]

    ana_mean_curve = W0 * np.exp(ana["mu_p"] * t_grid)
    ana_med_curve = W0 * np.exp((ana["mu_p"] - 0.5 * ana["var_p"]) * t_grid)

    fig, ax = plt.subplots(figsize=(11.5, 4.6), dpi=120)
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#fafbfd")

    # Faint sample paths
    for i in range(min(60, samples.shape[0])):
        ax.plot(
            t_grid,
            samples[i],
            color="#5dade2",
            alpha=0.14,
            linewidth=0.8,
            label=ch["sample_path"] if i == 0 else None,
        )

    # Shaded percentile bands
    ax.fill_between(t_grid, fan[0], fan[4], color="#2e86c1", alpha=0.14, label=ch["band_90"])
    ax.fill_between(t_grid, fan[1], fan[3], color="#2e86c1", alpha=0.26, label=ch["band_50"])

    # Central tendency curves
    ax.plot(t_grid, fan[2], color="#1b4f72", linewidth=2.2, label=ch["sim_med"])
    ax.plot(t_grid, ana_med_curve, color="#f39c12", linewidth=1.6, linestyle="--", label=ch["ana_med"])
    ax.plot(t_grid, ana_mean_curve, color="#c0392b", linewidth=1.8, linestyle=":", label=ch["ana_mean"])

    ax.axhline(W0, color="#7f8c8d", linewidth=0.9, linestyle="-.")

    ax.set_title(ch["paths_title"].format(n=n_paths, seed=seed), fontsize=12, fontweight="bold", color="#1b2631")
    ax.set_xlabel(ch["paths_x"], fontsize=9.8, color="#34495e")
    ax.set_ylabel(ch["paths_y"], fontsize=9.8, color="#34495e")
    ax.grid(True, linestyle="-", linewidth=0.5, color="#e1e7ed")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(fontsize=8.5, frameon=True, facecolor="white", framealpha=0.92, loc="upper left", ncol=2)

    fig.tight_layout(pad=1.3)
    return fig


def plot_diversification_and_risk_share(weights, ana, asset_names, lang, cjk_ready):
    """Side-by-side diversification bar chart and weight vs. risk-share chart."""
    plot_lang = "zh" if (lang == "zh" and cjk_ready) else "en"
    ch = TEXT[plot_lang]["chart"]
    labels = [a[plot_lang] for a in asset_names]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 3.8), dpi=120)
    fig.patch.set_facecolor("#ffffff")

    # Left: Weighted Avg Volatility vs Diversified Portfolio Volatility
    ax1.set_facecolor("#fafbfd")
    bars = ax1.bar(
        [ch["div_wavg"], ch["div_port"]],
        [ana["weighted_avg_vol"] * 100.0, ana["vol_p"] * 100.0],
        color=["#95a5a6", "#1f4e79"],
        width=0.46,
    )
    for bar in bars:
        h = bar.get_height()
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            h + max(0.3, h * 0.03),
            f"{h:.2f}%",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
            color="#1b2631",
        )
    ax1.set_title(ch["div_title"], fontsize=11, fontweight="bold", color="#1b2631")
    ax1.set_ylabel("%", fontsize=9.5)
    ax1.set_ylim(0, max(ana["weighted_avg_vol"], ana["vol_p"]) * 122.0)
    ax1.grid(True, axis="y", linestyle="-", linewidth=0.5, color="#e1e7ed")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Right: Capital Weight % vs Risk Share %
    ax2.set_facecolor("#fafbfd")
    x = np.arange(len(labels))
    width = 0.35
    w_pct = np.asarray(weights) * 100.0
    r_pct = np.asarray(ana["risk_share"]) * 100.0

    ax2.bar(x - width / 2.0, w_pct, width, color="#5dade2", label=ch["rc_weight"])
    ax2.bar(x + width / 2.0, r_pct, width, color="#c0392b", alpha=0.88, label=ch["rc_risk"])
    ax2.axhline(0.0, color="#2c3e50", linewidth=0.8)

    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.5, rotation=8)
    ax2.set_title(ch["rc_title"], fontsize=11, fontweight="bold", color="#1b2631")
    ax2.set_ylabel("%", fontsize=9.5)
    ax2.grid(True, axis="y", linestyle="-", linewidth=0.5, color="#e1e7ed")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(fontsize=8.5, frameon=True, facecolor="white", loc="best")

    fig.tight_layout(pad=1.5)
    return fig


def plot_terminal_and_loss_distributions(sim, ana, W0, lang, cjk_ready):
    """Plot Terminal Wealth histogram + exact Log-Normal PDF, and Loss Tail with VaR/ES."""
    plot_lang = "zh" if (lang == "zh" and cjk_ready) else "en"
    ch = TEXT[plot_lang]["chart"]

    w_term = sim["w_terminal"]
    losses = sim["losses"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.5), dpi=120)
    fig.patch.set_facecolor("#ffffff")

    # Left: Terminal Wealth Distribution + Closed-Form Log-Normal PDF
    ax1.set_facecolor("#fafbfd")
    w_lo = max(1e-3, float(np.quantile(w_term, 0.001)))
    w_hi = float(np.quantile(w_term, 0.999))
    w_clipped = w_term[(w_term >= w_lo) & (w_term <= w_hi)]

    ax1.hist(
        w_clipped,
        bins=55,
        density=True,
        color="#5dade2",
        alpha=0.55,
        edgecolor="#ffffff",
        linewidth=0.4,
        label=ch["sim_hist"],
    )
    w_grid = np.linspace(w_lo, w_hi, 300)
    pdf_vals = lognorm_wealth_pdf(w_grid, W0, ana["m_T"], ana["s_T"])
    ax1.plot(w_grid, pdf_vals, color="#1b4f72", linewidth=2.2, label=ch["pdf_label"])

    ax1.axvline(W0, color="#2c3e50", linestyle="-.", linewidth=1.3, label=ch["init_w"])
    ax1.axvline(W0 - sim["sim_var_95"], color="#e67e22", linestyle="--", linewidth=1.7, label=ch["var95_lbl"])
    ax1.axvline(W0 - sim["sim_es_95"], color="#c0392b", linestyle=":", linewidth=1.9, label=ch["es95_lbl"])

    ax1.set_title(ch["dist_title"], fontsize=10.8, fontweight="bold", color="#1b2631")
    ax1.set_xlabel(ch["dist_x"], fontsize=9.2, color="#34495e")
    ax1.set_ylabel(ch["dist_y"], fontsize=9.2, color="#34495e")
    ax1.grid(True, linestyle="-", linewidth=0.5, color="#e1e7ed")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(fontsize=8.0, frameon=True, facecolor="white", loc="upper right")

    # Right: Dollar Loss Distribution & Highlighted Tail Region
    ax2.set_facecolor("#fafbfd")
    l_lo = float(np.quantile(losses, 0.002))
    l_hi = float(np.quantile(losses, 0.999))
    l_clipped = losses[(losses >= l_lo) & (losses <= l_hi)]

    counts, edges, patches = ax2.hist(
        l_clipped,
        bins=55,
        density=True,
        color="#85c1e9",
        alpha=0.65,
        edgecolor="#ffffff",
        linewidth=0.4,
    )
    for left_edge, patch in zip(edges[:-1], patches, strict=True):
        if left_edge >= sim["sim_var_99"]:
            patch.set_facecolor("#922b21")
            patch.set_alpha(0.85)
        elif left_edge >= sim["sim_var_95"]:
            patch.set_facecolor("#e67e22")
            patch.set_alpha(0.75)

    ax2.axvline(0.0, color="#2c3e50", linestyle="-.", linewidth=1.1)
    ax2.axvline(sim["sim_var_95"], color="#d35400", linestyle="--", linewidth=1.8, label=f"{ch['var95_lbl']}: ${sim['sim_var_95']:,.0f}")
    ax2.axvline(sim["sim_es_95"], color="#c0392b", linestyle="-", linewidth=1.8, label=f"{ch['es95_lbl']}: ${sim['sim_es_95']:,.0f}")
    ax2.axvline(sim["sim_var_99"], color="#78281f", linestyle="--", linewidth=1.6, label=f"{ch['var99_lbl']}: ${sim['sim_var_99']:,.0f}")
    ax2.axvline(sim["sim_es_99"], color="#4a235a", linestyle=":", linewidth=2.0, label=f"{ch['es99_lbl']}: ${sim['sim_es_99']:,.0f}")

    ax2.set_title(ch["loss_title"], fontsize=10.8, fontweight="bold", color="#1b2631")
    ax2.set_xlabel(ch["loss_x"], fontsize=9.2, color="#34495e")
    ax2.set_ylabel(ch["loss_y"], fontsize=9.2, color="#34495e")
    ax2.grid(True, linestyle="-", linewidth=0.5, color="#e1e7ed")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(fontsize=7.8, frameon=True, facecolor="white", loc="upper left")

    fig.tight_layout(pad=1.5)
    return fig


def plot_correlation_sensitivity(weights, mus, sigmas, corr_used, ana_curr, W0, T, lang, cjk_ready):
    """Sweep uniform pairwise correlation across its valid PSD range and mark current portfolio."""
    plot_lang = "zh" if (lang == "zh" and cjk_ready) else "en"
    ch = TEXT[plot_lang]["chart"]

    n = len(weights)
    rho_min = -0.95 if n == 2 else (-0.45 if n == 3 else -0.30)
    rho_grid = np.linspace(rho_min, 0.95, 100)

    vols = []
    var95s = []
    es95s = []
    for rho in rho_grid:
        R_test = np.full((n, n), rho, dtype=np.float64)
        np.fill_diagonal(R_test, 1.0)
        m = analytic_portfolio_metrics(weights, mus, sigmas, R_test, W0, T)
        vols.append(m["vol_p"] * 100.0)
        var95s.append(m["var_95"])
        es95s.append(m["es_95"])

    # Average off-diagonal correlation of the current portfolio
    off_diag = [corr_used[i, j] for i in range(n) for j in range(i + 1, n)]
    avg_rho = float(np.mean(off_diag))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 3.9), dpi=120)
    fig.patch.set_facecolor("#ffffff")

    ax1.set_facecolor("#fafbfd")
    ax1.plot(rho_grid, vols, color="#1f4e79", linewidth=2.2)
    ax1.scatter(
        [avg_rho],
        [ana_curr["vol_p"] * 100.0],
        color="#d63031",
        marker="*",
        s=140,
        zorder=5,
        label=ch["corr_curr"],
    )
    ax1.set_title(ch["corr_vol_title"], fontsize=10.8, fontweight="bold", color="#1b2631")
    ax1.set_xlabel(ch["corr_x"], fontsize=9.2)
    ax1.set_ylabel("σₚ (%)", fontsize=9.2)
    ax1.grid(True, linestyle="-", linewidth=0.5, color="#e1e7ed")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(fontsize=8.5, frameon=True, facecolor="white", loc="upper left")

    ax2.set_facecolor("#fafbfd")
    ax2.plot(rho_grid, var95s, color="#e67e22", linewidth=2.1, label=ch["var95_lbl"])
    ax2.plot(rho_grid, es95s, color="#c0392b", linewidth=2.1, linestyle="--", label=ch["es95_lbl"])
    ax2.scatter([avg_rho], [ana_curr["var_95"]], color="#d63031", marker="*", s=130, zorder=5)
    ax2.scatter([avg_rho], [ana_curr["es_95"]], color="#922b21", marker="*", s=130, zorder=5)
    ax2.set_title(ch["corr_tail_title"], fontsize=10.8, fontweight="bold", color="#1b2631")
    ax2.set_xlabel(ch["corr_x"], fontsize=9.2)
    ax2.set_ylabel("$", fontsize=9.2)
    ax2.grid(True, linestyle="-", linewidth=0.5, color="#e1e7ed")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(fontsize=8.5, frameon=True, facecolor="white", loc="upper left")

    fig.tight_layout(pad=1.4)
    return fig


# ---------------------------------------------------------------------------
# Session State Initialization & Presets
# ---------------------------------------------------------------------------
def init_state():
    defaults = {
        "n_assets": 3,
        "W0": 100_000,
        "T": 1.0,
        "n_paths": 10_000,
        "seed": DEFAULT_SEED,
    }
    for i, a in enumerate(ASSET_DEFAULTS):
        defaults[f"w_{i}"] = a["w"]
        defaults[f"mu_{i}"] = a["mu"]
        defaults[f"sig_{i}"] = a["sig"]
    for (i, j), val in PAIR_DEFAULT_CORRS.items():
        defaults[f"corr_{i}_{j}"] = val

    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def apply_preset(n_assets, weights, mus, sigs, corrs, T=1.0):
    st.session_state["n_assets"] = n_assets
    st.session_state["T"] = float(T)
    for i in range(n_assets):
        st.session_state[f"w_{i}"] = float(weights[i])
        st.session_state[f"mu_{i}"] = float(mus[i])
        st.session_state[f"sig_{i}"] = float(sigs[i])
    for (i, j), val in corrs.items():
        st.session_state[f"corr_{i}_{j}"] = float(val)


def format_matrix_table(mat, labels):
    """Convert a square NumPy matrix to a plain list of dicts for st.table (no pandas)."""
    rows = []
    for i, row_lbl in enumerate(labels):
        row_dict = {"": row_lbl}
        for j, col_lbl in enumerate(labels):
            row_dict[col_lbl] = f"{mat[i, j]:+.6f}"
        rows.append(row_dict)
    return rows


# ---------------------------------------------------------------------------
# Main Application
# ---------------------------------------------------------------------------
def main():
    init_state()

    # Sidebar: Language Toggle
    lang_choice = st.sidebar.radio(
        "Language / 语言",
        options=["English", "中文"],
        horizontal=True, key="flab::w::lab03::lang",
    )
    lang = "en" if lang_choice == "English" else "zh"
    t = TEXT[lang]
    cjk_ready = configure_matplotlib(lang)

    st.sidebar.markdown(f"### {t['sidebar_header']}")

    # Quick Scenario Presets
    st.sidebar.caption(t["presets_label"])
    pc1, pc2 = st.sidebar.columns(2)
    pc1.button(
        t["preset_6040"],
        on_click=apply_preset,
        args=(2, [60, 40], [8.0, 3.5], [18.0, 6.0], {(0, 1): 0.15}, 1.0),
        width="stretch",
    )
    pc2.button(
        t["preset_bal3"],
        on_click=apply_preset,
        args=(3, [50, 35, 15], [8.0, 3.5, 4.5], [18.0, 6.0, 15.0], {(0, 1): 0.10, (0, 2): 0.05, (1, 2): 0.20}, 1.0),
        width="stretch",
    )
    pc3, pc4 = st.sidebar.columns(2)
    pc3.button(
        t["preset_all4"],
        on_click=apply_preset,
        args=(
            4,
            [40, 30, 15, 15],
            [8.0, 3.5, 4.5, 6.5],
            [18.0, 6.0, 15.0, 16.0],
            {(0, 1): 0.10, (0, 2): 0.05, (0, 3): 0.55, (1, 2): 0.20, (1, 3): 0.25, (2, 3): 0.10},
            1.0,
        ),
        width="stretch",
    )
    pc4.button(
        t["preset_highcorr"],
        on_click=apply_preset,
        args=(3, [34, 33, 33], [11.0, 10.0, 12.0], [28.0, 25.0, 30.0], {(0, 1): 0.85, (0, 2): 0.80, (1, 2): 0.82}, 1.0),
        width="stretch",
    )

    st.sidebar.divider()

    # Portfolio & Monte Carlo Controls
    n_assets = st.sidebar.radio(
        t["num_assets"],
        options=[2, 3, 4],
        horizontal=True,
        key="n_assets",
    )
    W0 = float(
        st.sidebar.number_input(
            t["init_wealth"],
            min_value=10_000,
            max_value=10_000_000,
            step=10_000,
            key="W0",
        )
    )
    T = float(st.sidebar.slider(t["horizon_label"], min_value=0.25, max_value=5.0, step=0.25, key="T"))
    n_paths = int(
        st.sidebar.select_slider(
            t["num_paths"],
            options=[2_000, 5_000, 10_000, 25_000],
            key="n_paths",
        )
    )
    seed = int(st.sidebar.number_input(t["seed_label"], min_value=0, max_value=999_999, step=1, key="seed"))

    # Asset Parameters
    st.sidebar.divider()
    st.sidebar.markdown(f"**{t['assets_section']}**")

    raw_weights = []
    mus = []
    sigmas = []
    active_assets = ASSET_DEFAULTS[:n_assets]

    for i, a in enumerate(active_assets):
        with st.sidebar.expander(a[lang], expanded=(i < 2)):
            wi = st.slider(f"{t['weight_raw']} ({i + 1})", 0.0, 100.0, step=1.0, key=f"w_{i}")
            mui = st.slider(f"{t['mu_label']} ({i + 1})", -5.0, 25.0, step=0.5, key=f"mu_{i}")
            sigi = st.slider(f"{t['sig_label']} ({i + 1})", 1.0, 60.0, step=0.5, key=f"sig_{i}")
            raw_weights.append(wi)
            mus.append(mui / 100.0)
            sigmas.append(sigi / 100.0)

    w_sum = sum(raw_weights)
    if w_sum <= 0.0:
        st.sidebar.warning(t["zero_weight_warn"])
        weights = np.full(n_assets, 1.0 / n_assets, dtype=np.float64)
    else:
        weights = np.asarray(raw_weights, dtype=np.float64) / w_sum

    norm_str = " | ".join(f"A{i + 1}: {weights[i]:.1%}" for i in range(n_assets))
    st.sidebar.caption(f"{t['weight_norm_note']}{norm_str}")

    # Pairwise Correlations
    st.sidebar.divider()
    st.sidebar.markdown(f"**{t['corr_section']}**")
    corr_raw = np.eye(n_assets, dtype=np.float64)
    for i in range(n_assets):
        for j in range(i + 1, n_assets):
            rho_ij = st.sidebar.slider(
                f"ρ({i + 1}, {j + 1})",
                min_value=-0.95,
                max_value=0.95,
                step=0.05,
                key=f"corr_{i}_{j}",
            )
            corr_raw[i, j] = rho_ij
            corr_raw[j, i] = rho_ij

    corr_used, was_adjusted, min_eig_raw = ensure_valid_corr_matrix(corr_raw)

    # Run Analytic Formulas & Seed-Fixed Monte Carlo Simulation
    n_steps = max(24, min(TRADING_DAYS_PER_YEAR, int(round(TRADING_DAYS_PER_YEAR * T))))
    ana = analytic_portfolio_metrics(weights, mus, sigmas, corr_used, W0, T)
    sim = run_portfolio_simulation(
        tuple(float(x) for x in weights),
        tuple(float(x) for x in mus),
        tuple(float(x) for x in sigmas),
        tuple(float(x) for x in corr_used.ravel()),
        W0,
        T,
        n_paths,
        n_steps,
        seed,
    )

    step_vol_err = abs(sim["sim_step_vol_ann"] - ana["vol_p"])
    term_vol_err = abs(sim["sim_term_vol_ann"] - ana["vol_p"])
    step_vol_rel = step_vol_err / ana["vol_p"] if ana["vol_p"] > 0 else 0.0
    term_vol_rel = term_vol_err / ana["vol_p"] if ana["vol_p"] > 0 else 0.0
    cov_max_err = float(np.max(np.abs(sim["sim_cov_ann"] - ana["cov"])))

    # Standard error tolerances (within ~3.5 MC SE or 1.5% relative error)
    step_se_vol = ana["vol_p"] / math.sqrt(2.0 * sim["step_count"])
    term_se_vol = ana["vol_p"] / math.sqrt(2.0 * n_paths)
    verif_pass = (step_vol_err <= max(4.0 * step_se_vol, 0.002)) and (
        term_vol_err <= max(4.0 * term_se_vol, 0.005)
    )

    # Header
    st.title(t["title"])
    st.caption(t["subtitle"])

    if was_adjusted:
        st.warning(t["corr_adjusted_warn"].format(min_eig=min_eig_raw))

    if verif_pass:
        st.success(
            t["verif_badge_pass"].format(
                sim=sim["sim_step_vol_ann"],
                ana=ana["vol_p"],
                err=step_vol_err,
                seed=seed,
            )
        )
    else:
        st.warning(
            t["verif_badge_warn"].format(
                sim=sim["sim_step_vol_ann"],
                ana=ana["vol_p"],
                err=step_vol_err,
            )
        )

    # Top KPI Rows
    r1 = st.columns(4)
    r1[0].metric(t["kpi_mu"], f"{ana['mu_p']:.2%}")
    r1[1].metric(t["kpi_vol_ana"], f"{ana['vol_p']:.3%}")
    r1[2].metric(
        t["kpi_vol_sim"],
        f"{sim['sim_term_vol_ann']:.3%}",
        f"Δ = {(sim['sim_term_vol_ann'] - ana['vol_p']):+.3%}",
    )
    r1[3].metric(
        t["kpi_div"],
        f"-{ana['div_benefit']:.2%}",
        t["kpi_div_sub"].format(wavg=ana["weighted_avg_vol"]),
    )

    r2 = st.columns(4)
    r2[0].metric(
        t["kpi_var95"],
        f"${sim['sim_var_95']:,.0f}",
        t["kpi_vs_ana"].format(val=f"${ana['var_95']:,.0f}"),
    )
    r2[1].metric(
        t["kpi_es95"],
        f"${sim['sim_es_95']:,.0f}",
        t["kpi_vs_ana"].format(val=f"${ana['es_95']:,.0f}"),
    )
    r2[2].metric(
        t["kpi_var99"],
        f"${sim['sim_var_99']:,.0f}",
        t["kpi_vs_ana"].format(val=f"${ana['var_99']:,.0f}"),
    )
    r2[3].metric(
        t["kpi_es99"],
        f"${sim['sim_es_99']:,.0f}",
        t["kpi_vs_ana"].format(val=f"${ana['es_99']:,.0f}"),
    )

    st.divider()

    # Main Workspace Tabs
    tab_paths, tab_dist, tab_exp, tab_verify = st.tabs(
        [t["tab_paths"], t["tab_dist"], t["tab_explainer"], t["tab_verify"]]
    )

    # -----------------------------------------------------------------------
    # Tab 1: Portfolio Paths & Risk Mix
    # -----------------------------------------------------------------------
    with tab_paths:
        st.write(t["paths_intro"])
        if lang == "zh" and not cjk_ready:
            st.caption(t["font_fallback_note"])

        fig_paths = plot_wealth_paths(sim, ana, W0, n_paths, seed, lang, cjk_ready)
        st.pyplot(fig_paths)
        plt.close(fig_paths)

        st.subheader(t["risk_mix_header"])
        st.caption(t["risk_mix_intro"])
        fig_mix = plot_diversification_and_risk_share(weights, ana, active_assets, lang, cjk_ready)
        st.pyplot(fig_mix)
        plt.close(fig_mix)

    # -----------------------------------------------------------------------
    # Tab 2: VaR, Expected Shortfall & Terminal Wealth Distribution
    # -----------------------------------------------------------------------
    with tab_dist:
        st.write(t["dist_intro"])
        if lang == "zh" and not cjk_ready:
            st.caption(t["font_fallback_note"])

        fig_dist = plot_terminal_and_loss_distributions(sim, ana, W0, lang, cjk_ready)
        st.pyplot(fig_dist)
        plt.close(fig_dist)

        st.subheader(t["live_tail_header"])
        st.info(
            t["live_tail_body"].format(
                W0=W0,
                T=T,
                mu=ana["mu_p"],
                vol=ana["vol_p"],
                var95=sim["sim_var_95"],
                var95_pct=sim["sim_var_95"] / W0,
                w95=W0 - sim["sim_var_95"],
                es95=sim["sim_es_95"],
                es95_pct=sim["sim_es_95"] / W0,
                var99=sim["sim_var_99"],
                var99_pct=sim["sim_var_99"] / W0,
                es99=sim["sim_es_99"],
                es99_pct=sim["sim_es_99"] / W0,
                ploss=sim["sim_prob_loss"],
            )
        )

        st.subheader(t["dist_table_header"])
        tail_rows = [
            ("Expected Terminal Wealth E[W_T]", ana["exp_wealth"], sim["sim_exp_wealth"]),
            ("Median Terminal Wealth", ana["med_wealth"], sim["sim_med_wealth"]),
            ("Terminal Wealth Std Dev", ana["std_wealth"], sim["sim_std_wealth"]),
            ("95% VaR ($ Loss)", ana["var_95"], sim["sim_var_95"]),
            ("95% Expected Shortfall ($ Loss)", ana["es_95"], sim["sim_es_95"]),
            ("99% VaR ($ Loss)", ana["var_99"], sim["sim_var_99"]),
            ("99% Expected Shortfall ($ Loss)", ana["es_99"], sim["sim_es_99"]),
        ]
        dist_table = []
        for label, a_val, s_val in tail_rows:
            ae = abs(s_val - a_val)
            re_str = f"{(ae / abs(a_val)):.2%}" if abs(a_val) > 1e-6 else "N/A"
            dist_table.append(
                {
                    t["col_metric"]: label,
                    t["col_analytic"]: f"${a_val:,.2f}",
                    t["col_sim"]: f"${s_val:,.2f}",
                    t["col_abs_err"]: f"${ae:,.2f}",
                    t["col_rel_err"]: re_str,
                }
            )
        st.table(dist_table)

    # -----------------------------------------------------------------------
    # Tab 3: How Portfolio Risk Works (Plain-Language Explainer)
    # -----------------------------------------------------------------------
    with tab_exp:
        st.subheader(t["exp_div_header"])
        st.write(t["exp_div_text"])

        vc = st.columns(3)
        vc[0].metric(t["exp_own_var"], f"{ana['own_var']:.6f}", f"{(ana['own_var'] / ana['var_p']):.1%} of σₚ²")
        vc[1].metric(t["exp_cross_cov"], f"{ana['cross_cov']:+.6f}", f"{(ana['cross_cov'] / ana['var_p']):+.1%} of σₚ²")
        vc[2].metric(t["exp_total_var"], f"{ana['var_p']:.6f}", f"σₚ = {ana['vol_p']:.2%}")

        st.divider()

        st.subheader(t["exp_var_es_header"])
        st.markdown(t["exp_var_es_text"])

        st.divider()

        st.subheader(t["exp_corr_header"])
        st.caption(t["exp_corr_intro"])
        if lang == "zh" and not cjk_ready:
            st.caption(t["font_fallback_note"])
        fig_corr = plot_correlation_sensitivity(weights, mus, sigmas, corr_used, ana, W0, T, lang, cjk_ready)
        st.pyplot(fig_corr)
        plt.close(fig_corr)

        st.divider()

        st.subheader(t["exp_rc_header"])
        st.caption(t["exp_rc_intro"])
        rc_rows = []
        for i, a in enumerate(active_assets):
            rc_rows.append(
                {
                    t["col_asset"]: a[lang],
                    t["col_weight"]: f"{weights[i]:.2%}",
                    t["col_mu"]: f"{mus[i]:.2%}",
                    t["col_sig"]: f"{sigmas[i]:.2%}",
                    t["col_mctr"]: f"{ana['mctr'][i]:+.4%}",
                    t["col_ctr"]: f"{ana['ctr'][i]:+.4%}",
                    t["col_rshare"]: f"{ana['risk_share'][i]:.2%}",
                }
            )
        st.table(rc_rows)

    # -----------------------------------------------------------------------
    # Tab 4: Verification Panel
    # -----------------------------------------------------------------------
    with tab_verify:
        # Round 4 uniform verification summary (details remain below).
        _step_vol_tol = max(4.0 * step_se_vol, 0.002)
        _ctr_sum = float(np.sum(ana["ctr"]))
        render_verification_panel(
            [
                VerificationCheck(
                    name_en="Simulated vs analytic portfolio volatility",
                    name_zh="模拟波动率与解析波动率对比",
                    passed=bool(step_vol_err <= _step_vol_tol),
                    expected=f"{ana['vol_p']:.4%}",
                    actual=f"{sim['sim_step_vol_ann']:.4%}",
                    tolerance=f"{_step_vol_tol:.4%}",
                    detail_en=f"step-level, seed={seed}",
                    detail_zh=f"步长层面，种子 {seed}",
                ),
                VerificationCheck(
                    name_en="Euler risk-contribution identity",
                    name_zh="欧拉风险贡献加总恒等式",
                    passed=bool(abs(_ctr_sum - ana["vol_p"]) <= 1e-12),
                    expected=ana["vol_p"],
                    actual=_ctr_sum,
                    tolerance=1e-12,
                ),
                VerificationCheck(
                    name_en="Diversification benefit bound",
                    name_zh="分散化风险降低基准",
                    passed=bool(ana["vol_p"] <= ana["weighted_avg_vol"] + 1e-12),
                    expected=f"<= {ana['weighted_avg_vol']:.4%}",
                    actual=f"{ana['vol_p']:.4%}",
                    tolerance=1e-12,
                    detail_en=f"benefit {ana['div_benefit']:.4%}",
                    detail_zh=f"分散化收益 {ana['div_benefit']:.4%}",
                ),
            ],
            lang=lang,
            show_heading=False,
        )
        st.subheader(t["verify_header"])
        st.write(t["verify_intro"])

        vm = st.columns(3)
        vm[0].metric(t["v_step_vol"], f"{step_vol_err:.4%}", f"Rel: {step_vol_rel:.3%}")
        vm[1].metric(t["v_term_vol"], f"{term_vol_err:.4%}", f"Rel: {term_vol_rel:.3%}")
        vm[2].metric(t["v_cov_err"], f"{cov_max_err:.2e}")

        # Primary Verification Table (Analytic vs Monte Carlo)
        verif_items = [
            (
                "Annualized Portfolio Volatility σₚ (Step-Level)",
                ana["vol_p"],
                sim["sim_step_vol_ann"],
                "pct",
                max(4.0 * step_se_vol, 0.002),
            ),
            (
                "Annualized Portfolio Variance σₚ² = wᵀΣw (Step-Level)",
                ana["var_p"],
                sim["sim_step_var_ann"],
                "num6",
                max(4.0 * ana["var_p"] * math.sqrt(2.0 / sim["step_count"]), 5e-4),
            ),
            (
                "Annualized Portfolio Volatility σₚ (Terminal Horizon)",
                ana["vol_p"],
                sim["sim_term_vol_ann"],
                "pct",
                max(4.0 * term_se_vol, 0.005),
            ),
            (
                "Expected Terminal Wealth E[W_T] = W₀·e^(μₚT)",
                ana["exp_wealth"],
                sim["sim_exp_wealth"],
                "usd",
                max(4.0 * sim["sim_exp_wealth_se"], 0.01 * W0),
            ),
            (
                "Median Terminal Wealth",
                ana["med_wealth"],
                sim["sim_med_wealth"],
                "usd",
                max(4.5 * sim["sim_exp_wealth_se"], 0.01 * W0),
            ),
            (
                "95% VaR (Dollar Loss)",
                ana["var_95"],
                sim["sim_var_95"],
                "usd",
                max(0.04 * abs(ana["var_95"]), 0.01 * W0),
            ),
            (
                "95% Expected Shortfall (Dollar Loss)",
                ana["es_95"],
                sim["sim_es_95"],
                "usd",
                max(0.05 * abs(ana["es_95"]), 0.012 * W0),
            ),
            (
                "99% VaR (Dollar Loss)",
                ana["var_99"],
                sim["sim_var_99"],
                "usd",
                max(0.06 * abs(ana["var_99"]), 0.015 * W0),
            ),
            (
                "99% Expected Shortfall (Dollar Loss)",
                ana["es_99"],
                sim["sim_es_99"],
                "usd",
                max(0.07 * abs(ana["es_99"]), 0.018 * W0),
            ),
        ]

        def fmt_val(val, style):
            if style == "pct":
                return f"{val:.5%}"
            if style == "usd":
                return f"${val:,.2f}"
            return f"{val:.8f}"

        verif_rows = []
        for name, a_val, s_val, style, tol in verif_items:
            ae = abs(s_val - a_val)
            re_str = f"{(ae / abs(a_val)):.3%}" if abs(a_val) > 1e-10 else "N/A"
            verif_rows.append(
                {
                    t["col_metric"]: name,
                    t["col_analytic"]: fmt_val(a_val, style),
                    t["col_sim"]: fmt_val(s_val, style),
                    t["col_abs_err"]: fmt_val(ae, style),
                    t["col_rel_err"]: re_str,
                    t["col_status"]: t["status_pass"] if ae <= tol else t["status_check"],
                }
            )
        st.table(verif_rows)

        # Exact Matrix & Accounting Identities
        st.subheader(t["ident_header"])
        identities = [
            ("Weight Normalization: Σ wᵢ = 1", float(np.sum(weights)), 1.0),
            ("Euler Risk Sum: Σ CTRᵢ = σₚ", float(np.sum(ana["ctr"])), ana["vol_p"]),
            ("Variance Decomposition: Own-Var + Cross-Cov = wᵀΣw", ana["own_var"] + ana["cross_cov"], ana["var_p"]),
            ("Cholesky Factorization: ||L·Lᵀ − R||_F = 0", sim["chol_residual"], 0.0),
            ("Sample Cov Variance Identity: wᵀΣ̂w vs Step Var", sim["sim_var_from_cov"], sim["sim_step_var_ann"]),
        ]
        ident_rows = [
            {
                t["col_ident"]: name,
                t["col_lhs"]: f"{lhs:.12f}",
                t["col_rhs"]: f"{rhs:.12f}",
                t["col_res"]: f"{abs(lhs - rhs):.3e}",
            }
            for name, lhs, rhs in identities
        ]
        st.table(ident_rows)

        # Target vs Simulated Covariance Matrices
        st.subheader(t["cov_comp_header"])
        short_labels = [f"A{i + 1}" for i in range(n_assets)]
        cc1, cc2 = st.columns(2)
        with cc1:
            st.caption(t["cov_target_label"])
            st.table(format_matrix_table(ana["cov"], short_labels))
        with cc2:
            st.caption(t["cov_sim_label"])
            st.table(format_matrix_table(sim["sim_cov_ann"], short_labels))

        # Fixed Textbook Benchmark Suite (independent of slider values)
        st.subheader(t["bench_header"])
        st.caption(t["bench_intro"])
        b_corr = np.array([[1.0, 0.25], [0.25, 1.0]], dtype=np.float64)
        b_ana = analytic_portfolio_metrics([0.6, 0.4], [0.08, 0.03], [0.20, 0.08], b_corr, 100_000.0, 1.0)
        benchmarks = [
            ("Portfolio Expected Return μₚ", b_ana["mu_p"], 0.0600000000),
            ("Portfolio Variance σₚ² = wᵀΣw", b_ana["var_p"], 0.0173440000),
            ("Portfolio Volatility σₚ = √(wᵀΣw)", b_ana["vol_p"], 0.1316966211),
            ("Diversification Risk Reduction (w̄σ − σₚ)", b_ana["div_benefit"], 0.0203033789),
            ("Asset 1 Share of Total Risk", float(b_ana["risk_share"][0]), 0.8856088561),
            ("Expected Terminal Wealth W₀·e^(μₚT)", b_ana["exp_wealth"], 106183.654655),
        ]
        bench_rows = [
            {
                t["col_bench_qty"]: label,
                t["col_bench_comp"]: f"{comp:.10f}" if comp < 1000 else f"{comp:,.6f}",
                t["col_bench_ref"]: f"{ref:.10f}" if ref < 1000 else f"{ref:,.6f}",
                t["col_abs_err"]: f"{abs(comp - ref):.3e}",
            }
            for label, comp, ref in benchmarks
        ]
        st.table(bench_rows)


if __name__ == "__main__":
    run_with_state_persistence(main, "lab03", PERSISTED_PARAMS)
