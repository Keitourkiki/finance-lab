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
    'inp_n_assets': NO_DEFAULT,
    'inp_rf_pct': NO_DEFAULT,
    'inp_cal_alloc_pct': NO_DEFAULT,
    'inp_show_cloud': NO_DEFAULT,
    'inp_target_ret_pct': NO_DEFAULT,
    'asset_mu_*': NO_DEFAULT,
    'asset_sig_*': NO_DEFAULT,
    'corr_*': NO_DEFAULT,
    'lab_e_initialized': NO_DEFAULT,
}

# =============================================================================
# 1. Mathematical Core: Markowitz Mean-Variance Engine (Pure NumPy, No SciPy)
# =============================================================================

MAX_ASSETS = 5
CLOUD_SEED = 42
CLOUD_COUNT = 3000

ASSET_NAMES = {
    "en": ["US Equities", "Intl Equities", "Gov Bonds", "Gold", "Real Estate"],
    "zh": ["美股", "国际股票", "国债", "黄金", "房地产"],
}

PRESETS = {
    "multi_asset_4": {
        "n": 4,
        "rf_pct": 3.0,
        "mu_pct": [9.0, 8.2, 4.2, 5.6, 7.4],
        "sig_pct": [16.0, 18.0, 6.5, 14.0, 13.5],
        "corr": {
            (0, 1): 0.72,
            (0, 2): -0.15,
            (0, 3): 0.08,
            (0, 4): 0.55,
            (1, 2): -0.10,
            (1, 3): 0.14,
            (1, 4): 0.48,
            (2, 3): 0.22,
            (2, 4): 0.05,
            (3, 4): 0.12,
        },
    },
    "core_3": {
        "n": 3,
        "rf_pct": 2.5,
        "mu_pct": [9.5, 4.0, 5.8, 7.5, 7.0],
        "sig_pct": [17.0, 6.0, 14.5, 15.0, 13.0],
        "corr": {
            (0, 1): -0.20,
            (0, 2): 0.05,
            (0, 3): 0.50,
            (0, 4): 0.45,
            (1, 2): 0.25,
            (1, 3): 0.00,
            (1, 4): 0.10,
            (2, 3): 0.15,
            (2, 4): 0.12,
            (3, 4): 0.40,
        },
    },
    "global_5": {
        "n": 5,
        "rf_pct": 3.2,
        "mu_pct": [8.8, 9.6, 4.4, 5.5, 7.6],
        "sig_pct": [15.5, 20.0, 6.2, 13.8, 13.0],
        "corr": {
            (0, 1): 0.70,
            (0, 2): -0.12,
            (0, 3): 0.06,
            (0, 4): 0.58,
            (1, 2): -0.08,
            (1, 3): 0.18,
            (1, 4): 0.50,
            (2, 3): 0.24,
            (2, 4): 0.08,
            (3, 4): 0.15,
        },
    },
}


def build_covariance_matrix(vols_dec, corr_matrix):
    """Construct covariance matrix Sigma = diag(sigma) @ R @ diag(sigma)."""
    vols = np.asarray(vols_dec, dtype=np.float64)
    corr = np.asarray(corr_matrix, dtype=np.float64)
    return corr * np.outer(vols, vols)


def project_to_valid_correlation(corr_matrix, min_eig=1e-3):
    """Project a symmetric matrix to the nearest strictly positive-definite correlation matrix."""
    sym = 0.5 * (corr_matrix + corr_matrix.T)
    eigvals, eigvecs = np.linalg.eigh(sym)
    clipped = np.maximum(eigvals, min_eig)
    psd = (eigvecs * clipped) @ eigvecs.T
    inv_diag = 1.0 / np.sqrt(np.diag(psd))
    corr_valid = psd * np.outer(inv_diag, inv_diag)
    corr_valid = 0.5 * (corr_valid + corr_valid.T)
    np.fill_diagonal(corr_valid, 1.0)
    # Round slightly while preserving strict PD
    corr_valid = np.clip(corr_valid, -0.99, 0.99)
    np.fill_diagonal(corr_valid, 1.0)
    return corr_valid


def solve_markowitz_analytic(mu, cov):
    """
    Solve the unconstrained Markowitz mean-variance problem analytically via
    the two-fund theorem using pure NumPy linear algebra (np.linalg.solve).

    Computes A, B, C, D = A*C - B^2, Global Minimum-Variance Portfolio (MVP),
    and the two-fund basis vectors g and h such that w*(mu_p) = g + h * mu_p.
    """
    mu_arr = np.asarray(mu, dtype=np.float64)
    cov_arr = np.asarray(cov, dtype=np.float64)
    n = len(mu_arr)
    ones = np.ones(n, dtype=np.float64)

    u = np.linalg.solve(cov_arr, ones)
    v = np.linalg.solve(cov_arr, mu_arr)

    A = float(ones @ u)
    B = float(ones @ v)
    C = float(mu_arr @ v)
    D = A * C - B * B

    w_mvp = u / A
    mu_mvp = B / A
    var_mvp_analytic = 1.0 / A
    var_mvp_direct = float(w_mvp @ cov_arr @ w_mvp)
    std_mvp = math.sqrt(max(var_mvp_direct, 0.0))

    g = (C * u - B * v) / D
    h = (A * v - B * u) / D

    return {
        "n": n,
        "A": A,
        "B": B,
        "C": C,
        "D": D,
        "u": u,
        "v": v,
        "g": g,
        "h": h,
        "w_mvp": w_mvp,
        "mu_mvp": mu_mvp,
        "var_mvp_analytic": var_mvp_analytic,
        "var_mvp_direct": var_mvp_direct,
        "std_mvp": std_mvp,
    }


def frontier_portfolio_analytic(target_mu, model, cov):
    """Evaluate minimum-variance frontier weights and variance at a target return."""
    t_mu = float(target_mu)
    w = model["g"] + model["h"] * t_mu
    var_analytic = (
        model["A"] * t_mu * t_mu - 2.0 * model["B"] * t_mu + model["C"]
    ) / model["D"]
    var_direct = float(w @ cov @ w)
    return {
        "target_mu": t_mu,
        "weights": w,
        "var_analytic": float(var_analytic),
        "var_direct": var_direct,
        "std_direct": math.sqrt(max(var_direct, 0.0)),
    }


def frontier_portfolio_kkt(target_mu, mu, cov):
    """
    Independently solve the constrained minimum-variance portfolio at target_mu
    via the direct (n+2) x (n+2) KKT linear system using np.linalg.solve:
        [ 2*Sigma  -mu  -1 ] [ w ]   [   0   ]
        [   mu^T    0    0 ] [ l1] = [ mu_p  ]
        [    1^T    0    0 ] [ l2]   [   1   ]
    """
    mu_arr = np.asarray(mu, dtype=np.float64)
    cov_arr = np.asarray(cov, dtype=np.float64)
    n = len(mu_arr)
    ones = np.ones(n, dtype=np.float64)

    kkt = np.zeros((n + 2, n + 2), dtype=np.float64)
    kkt[:n, :n] = 2.0 * cov_arr
    kkt[:n, n] = -mu_arr
    kkt[:n, n + 1] = -ones
    kkt[n, :n] = mu_arr
    kkt[n + 1, :n] = ones

    rhs = np.zeros(n + 2, dtype=np.float64)
    rhs[n] = float(target_mu)
    rhs[n + 1] = 1.0

    sol = np.linalg.solve(kkt, rhs)
    w = sol[:n]
    var_val = float(w @ cov_arr @ w)
    return w, var_val


def solve_tangency_portfolio(mu, cov, rf, model):
    """
    Compute the maximum-Sharpe tangency portfolio for risk-free rate rf.
    Valid on the efficient upper branch whenever rf < mu_mvp.
    """
    if rf >= model["mu_mvp"] - 1e-10:
        return {"valid": False}

    z = model["v"] - float(rf) * model["u"]
    denom = float(np.sum(z))
    if denom <= 1e-12:
        return {"valid": False}

    w_tan = z / denom
    mu_tan = float(w_tan @ mu)
    var_tan = float(w_tan @ cov @ w_tan)
    std_tan = math.sqrt(max(var_tan, 0.0))
    sharpe = (mu_tan - float(rf)) / std_tan if std_tan > 0.0 else 0.0

    return {
        "valid": True,
        "weights": w_tan,
        "mu": mu_tan,
        "var": var_tan,
        "std": std_tan,
        "sharpe": sharpe,
    }


def simulate_random_portfolios(mu, cov, rf, n_portfolios=CLOUD_COUNT, seed=CLOUD_SEED):
    """
    Generate reproducible seed-fixed long-only portfolios on the simplex via
    Dirichlet sampling (using numpy.random.default_rng(seed)).
    """
    rng = np.random.default_rng(seed)
    n = len(mu)
    # Mix uniform Dirichlet(1) and sparse Dirichlet(0.35) to cover interior and edges well
    n_uniform = n_portfolios // 2
    n_sparse = n_portfolios - n_uniform
    w_uni = rng.dirichlet(np.ones(n), size=n_uniform)
    w_spa = rng.dirichlet(np.full(n, 0.35), size=n_sparse)
    weights = np.vstack([w_uni, w_spa])

    rets = weights @ mu
    vars_arr = np.einsum("ij,jk,ik->i", weights, cov, weights)
    stds = np.sqrt(np.maximum(vars_arr, 0.0))
    sharpes = np.where(stds > 1e-12, (rets - rf) / stds, 0.0)
    return {"weights": weights, "rets": rets, "stds": stds, "sharpes": sharpes}


def two_asset_closed_form(mu1, mu2, sig1, sig2, rho, rf):
    """
    Independent scalar closed-form Markowitz formulas for two risky assets.
    Returns MVP weights/variance and (when rf < mu_mvp) Tangency weights/variance.
    """
    v1 = sig1 * sig1
    v2 = sig2 * sig2
    cov12 = rho * sig1 * sig2
    denom_mvp = v1 + v2 - 2.0 * cov12

    w1_mvp = (v2 - cov12) / denom_mvp
    w2_mvp = 1.0 - w1_mvp
    mu_mvp = w1_mvp * mu1 + w2_mvp * mu2
    var_mvp = (v1 * v2 * (1.0 - rho * rho)) / denom_mvp

    e1 = mu1 - rf
    e2 = mu2 - rf
    denom_tan = e1 * v2 + e2 * v1 - (e1 + e2) * cov12
    tan_valid = (rf < mu_mvp - 1e-10) and (denom_tan > 1e-12)
    if tan_valid:
        w1_tan = (e1 * v2 - e2 * cov12) / denom_tan
        w2_tan = 1.0 - w1_tan
        mu_tan = w1_tan * mu1 + w2_tan * mu2
        var_tan = w1_tan * w1_tan * v1 + w2_tan * w2_tan * v2 + 2.0 * w1_tan * w2_tan * cov12
    else:
        w1_tan = None
        w2_tan = None
        mu_tan = None
        var_tan = None

    return {
        "w1_mvp": w1_mvp,
        "w2_mvp": w2_mvp,
        "mu_mvp": mu_mvp,
        "var_mvp": var_mvp,
        "tan_valid": tan_valid,
        "w1_tan": w1_tan,
        "w2_tan": w2_tan,
        "mu_tan": mu_tan,
        "var_tan": var_tan,
    }


# =============================================================================
# 2. Bilingual Copy Dictionary (English & Simplified Chinese — Strictly Symmetric)
# =============================================================================

TEXT = {
    "en": {
        "page_title": "#09 · Efficient Frontier",
        "title": "#09 · Efficient Frontier",
        "subtitle": (
            "Optimize multi-asset portfolios with Markowitz mean-variance linear algebra (pure NumPy), "
            "plot the Efficient Frontier and Capital Allocation Line, inspect Minimum-Variance and "
            "Tangency weights, and audit four automated mathematical verification checks."
        ),
        "lang_label": "Language / 语言",
        "intro_expander": "Plain-Language Guide: What Are the Efficient Frontier & Tangency Portfolio?",
        "intro_body": (
            "**Modern Portfolio Theory (Markowitz, 1952)** shows that combining imperfectly correlated assets "
            "reduces total portfolio risk below that of holding assets in isolation:\n\n"
            "- **Minimum-Variance Frontier**: The curved boundary showing the lowest possible volatility $\\sigma_p$ "
            "achievable for every target expected return $\\mu_p$. The **Efficient Frontier** is its upper half "
            "(above the **Global Minimum-Variance Portfolio, GMVP**), where no other portfolio offers higher return "
            "for the same risk.\n"
            "- **Two-Fund Theorem**: Every unconstrained frontier portfolio is an exact linear combination of just "
            "two basis portfolios ($w^*(\\mu_p) = g + h\\,\\mu_p$), solved directly with linear algebra—no iterative "
            "optimizer required.\n"
            "- **Tangency Portfolio & Capital Allocation Line (CAL)**: When you can also invest or borrow at a "
            "risk-free rate $r_f$, the best risky portfolio is the **Tangency Portfolio** (maximum Sharpe ratio). "
            "Mixing cash ($r_f$) with the Tangency Portfolio traces the straight **CAL**, which dominates every "
            "purely risky portfolio on the frontier."
        ),
        "sidebar_header": "Portfolio & Market Controls",
        "presets_label": "Quick Market Presets",
        "preset_4": "4-Asset Balanced Multi-Asset",
        "preset_3": "3-Asset Core (Stocks / Bonds / Gold)",
        "preset_5": "5-Asset Global Mix",
        "num_assets_label": "Number of Assets (3–5)",
        "rf_label": "Risk-Free Rate r_f (%)",
        "target_ret_label": "Target Frontier Return μ_target (%)",
        "cal_alloc_label": "CAL Allocation to Tangency Portfolio (%)",
        "show_cloud_label": "Show Seed-42 Random Long-Only Cloud (3,000 pts)",
        "sec1_header": "1. Asset Return, Volatility & Correlation Inputs",
        "sec1_help": (
            "Edit expected annual returns, annual volatilities, and pairwise correlations below. "
            "The unconstrained Markowitz frontier updates immediately."
        ),
        "asset_params_sub": "Expected Returns & Volatilities",
        "corr_matrix_sub": "Pairwise Correlations ρ(i, j)",
        "col_asset": "Asset",
        "col_mu": "Expected Return μ (%)",
        "col_sigma": "Volatility σ (%)",
        "col_var": "Variance σ²",
        "err_positive_vol": "Every asset must have strictly positive volatility (σ > 0).",
        "err_corr_bounds": "All pairwise correlations must lie strictly inside (-1, 1).",
        "err_not_pd": (
            "The entered correlation matrix is not positive definite (smallest eigenvalue = {min_eig:.4f}). "
            "Some pairwise correlations contradict each other mathematically. Adjust them or click the button below "
            "to project to the nearest valid correlation matrix."
        ),
        "btn_fix_corr": "Project to Nearest Valid Correlation Matrix",
        "err_equal_mu": (
            "All assets currently share the exact same expected return, so the frontier collapses to a single point. "
            "Give at least two assets different expected returns."
        ),
        "warn_rf_high": (
            "Risk-free rate r_f ({rf:.2f}%) is at or above the Minimum-Variance Portfolio return "
            "({mvp_mu:.2f}%). The tangency portfolio on the upper efficient branch requires r_f < μ_MVP; "
            "lower r_f below {mvp_mu:.2f}% to display the Tangency Portfolio and Capital Allocation Line."
        ),
        "sec2_header": "2. Key Portfolio Summary (GMVP, Tangency, Target & CAL)",
        "metric_mvp_ret": "GMVP Return",
        "metric_mvp_vol": "GMVP Volatility",
        "metric_tan_ret": "Tangency Return",
        "metric_tan_vol": "Tangency Volatility",
        "metric_tan_sharpe": "Max Sharpe Ratio",
        "metric_cal_ret_vol": "CAL Mix Return / Vol",
        "summary_tbl_port": "Portfolio",
        "summary_tbl_ret": "Expected Return (%)",
        "summary_tbl_vol": "Volatility (%)",
        "summary_tbl_var": "Variance",
        "summary_tbl_sharpe": "Sharpe Ratio",
        "summary_tbl_sumw": "Sum of Weights",
        "port_mvp": "Global Minimum-Variance (GMVP)",
        "port_tan": "Tangency Portfolio (Max Sharpe)",
        "port_target": "Selected Target Frontier Portfolio",
        "port_cal": "CAL Portfolio ({alloc}% Tangency + {cash}% Cash)",
        "na_txt": "N/A",
        "sec3_header": "3. Efficient Frontier, Capital Allocation Line & Portfolio Weights",
        "sec3_desc": (
            "The unconstrained Markowitz frontier (allowing short positions) is plotted alongside the Capital "
            "Allocation Line and individual assets. Optional long-only random portfolios (seed=42) illustrate "
            "the feasible long-only interior."
        ),
        "cloud_caption": (
            "Note: Unconstrained Markowitz allows negative (short) weights, so its frontier can sit slightly "
            "to the left of the long-only random portfolio cloud (3,000 Dirichlet samples, seed=42)."
        ),
        "weights_sub": "Optimal Portfolio Weights & Asset Correlation Heatmap",
        "weights_expander": "Inspect Exact Weight Allocation Table (%)",
        "sec4_header": "4. Verification Panel — Reference Values & Error Checks",
        "verif_intro": (
            "This panel continuously audits four mathematical properties of the Markowitz engine: "
            "(1) analytic frontier variance vs. direct w^T Σ w recomputation (and KKT solver cross-check), "
            "(2) budget constraint Σ w_i = 1, "
            "(3) GMVP variance <= every single-asset variance, and "
            "(4) exact 2-asset closed-form verification."
        ),
        "badge_pass": "PASS",
        "badge_fail": "CHECK / FAIL",
        "badge_na": "N/A",
        "verif_metric": "Verification Check",
        "verif_ref": "Reference / Target",
        "verif_computed": "Computed Value",
        "verif_error": "Absolute Error",
        "verif_status": "Status",
        "check1_title": "Check 1 — Frontier Portfolio Variance vs. w^T Σ w Recomputation",
        "check1_desc": (
            "Compares the two-fund analytic variance formula (A·μ² - 2B·μ + C)/D against direct matrix "
            "multiplication w^T Σ w and an independent (n+2)×(n+2) KKT linear system solve across sample target returns."
        ),
        "c1_col_target": "Target Return μ_p (%)",
        "c1_col_analytic": "Analytic Variance",
        "c1_col_direct": "Direct w^T Σ w",
        "c1_col_kkt_err": "|w_2fund - w_KKT|_max",
        "c1_lbl_max_grid": "Max Error Across 120-Point Frontier Grid",
        "check2_title": "Check 2 — Portfolio Weights Sum to 1 (Σ w_i = 1)",
        "check2_desc": "Verifies exact full-investment budget compliance for GMVP, Tangency, Target, and the entire frontier grid.",
        "c2_lbl_mvp": "Global Minimum-Variance Portfolio (GMVP)",
        "c2_lbl_tan": "Tangency Portfolio",
        "c2_lbl_target": "Selected Target Frontier Portfolio",
        "c2_lbl_grid_max": "Max |Σ w_i - 1| Across 120-Point Frontier Grid",
        "check3_title": "Check 3 — Minimum-Variance Portfolio Variance <= Every Single-Asset Variance",
        "check3_desc": (
            "Because each single asset is a valid portfolio (weight 1 on asset i, 0 elsewhere), "
            "the Global Minimum-Variance Portfolio must have variance <= every individual asset's variance."
        ),
        "c3_col_asset": "Single Asset",
        "c3_col_asset_var": "Asset Variance σ_i²",
        "c3_col_mvp_var": "GMVP Variance σ_MVP²",
        "c3_col_reduction": "Variance Reduction (%)",
        "c3_lbl_min_single": "Lowest Single-Asset Variance vs. GMVP",
        "check4_title": "Check 4 — Two-Asset Closed-Form Cross-Check",
        "check4_desc": (
            "Compares our general N-asset NumPy solver against exact scalar 2-asset closed-form formulas "
            "on both a canonical textbook benchmark (μ=[8%, 12%], σ=[15%, 25%], ρ=0.20, r_f=3%) and your current Assets 1 & 2."
        ),
        "c4_lbl_bench_w1": "Textbook 2-Asset MVP Weight w₁",
        "c4_lbl_bench_var": "Textbook 2-Asset MVP Variance σ²",
        "c4_lbl_bench_tan_w1": "Textbook 2-Asset Tangency Weight w₁",
        "c4_lbl_curr_w1": "Current Assets 1–2 MVP Weight w₁",
        "c4_lbl_curr_var": "Current Assets 1–2 MVP Variance σ²",
        "c4_lbl_curr_tan_w1": "Current Assets 1–2 Tangency Weight w₁",
        "cjk_font_fallback_note": "Note: Plot axes use English/symbolic labels because no CJK font was detected on this system.",
    },
    "zh": {
        "page_title": "#09 · 马科维茨有效前沿",
        "title": "#09 · 马科维茨有效前沿",
        "subtitle": (
            "使用纯 NumPy 线性代数实现 3–5 资产马科维茨均值-方差优化，绘制有效前沿与资本配置线（CAL），"
            "对比最小方差组合与切点组合权重，并实时核验四项核心数学检验。"
        ),
        "lang_label": "Language / 语言",
        "intro_expander": "通俗导读：什么是有效前沿与切点组合？",
        "intro_body": (
            "**现代投资组合理论（Markowitz, 1952）**揭示了通过组合非完全相关的资产，可以把整体风险压低至任意单一资产以下：\n\n"
            "- **最小方差前沿与有效前沿**：在给定每一个目标预期收益率 $\\mu_p$ 时，能实现最小波动率 $\\sigma_p$ 的组合构成一条双曲线边界。"
            "**有效前沿（Efficient Frontier）**是其位于**全局最小方差组合（GMVP）**以上的上半支——在同等风险下没有其他风险资产组合能提供更高收益。\n"
            "- **两基金分离定理（Two-Fund Theorem）**：无卖空限制下的任意前沿组合都是两个基底组合的精确线性组合"
            "（$w^*(\\mu_p) = g + h\\,\\mu_p$），直接通过线性方程组即可解析求得，无需迭代优化器。\n"
            "- **切点组合与资本配置线（CAL）**：引入无风险利率 $r_f$ 后，最优风险资产组合是夏普比率最大的**切点组合（Tangency Portfolio）**。"
            "将现金（$r_f$）与切点组合按不同比例混合，形成与有效前沿相切的直线 **CAL**，在任何风险水平上都优于纯风险资产前沿。"
        ),
        "sidebar_header": "投资组合与市场参数设置",
        "presets_label": "一键载入市场情景预设",
        "preset_4": "4 资产均衡多资产组合",
        "preset_3": "3 资产核心配置（股 / 债 / 黄金）",
        "preset_5": "5 资产全球配置",
        "num_assets_label": "资产数量（3–5）",
        "rf_label": "无风险利率 r_f (%)",
        "target_ret_label": "目标前沿收益率 μ_target (%)",
        "cal_alloc_label": "CAL 中切点组合配置比例 (%)",
        "show_cloud_label": "叠加显示 Seed-42 随机纯多头组合云（3,000 点）",
        "sec1_header": "1. 资产预期收益率、波动率与相关系数设置",
        "sec1_help": "可直接修改下方各资产年化预期收益率、年化波动率及两两相关系数，有效前沿与校验面板将实时更新。",
        "asset_params_sub": "预期收益率与波动率",
        "corr_matrix_sub": "两两相关系数 ρ(i, j)",
        "col_asset": "资产",
        "col_mu": "预期收益率 μ (%)",
        "col_sigma": "波动率 σ (%)",
        "col_var": "方差 σ²",
        "err_positive_vol": "每项资产的波动率必须严格大于 0（σ > 0）。",
        "err_corr_bounds": "所有两两相关系数必须严格位于 (-1, 1) 区间内。",
        "err_not_pd": (
            "当前输入的相关系数矩阵不是正定矩阵（最小特征值 = {min_eig:.4f}），说明部分两两相关性在数学上互相矛盾。"
            "请调整相关系数，或点击下方按钮一键投影到最近的有效正定相关矩阵。"
        ),
        "btn_fix_corr": "一键修正为最近的有效相关系数矩阵",
        "err_equal_mu": "当前所有资产的预期收益率完全相同，导致有效前沿退化为单一点。请至少设置两个不同的预期收益率。",
        "warn_rf_high": (
            "无风险利率 r_f（{rf:.2f}%）高于或等于最小方差组合收益率（{mvp_mu:.2f}%）。"
            "位于有效前沿上半支的最大夏普切点组合要求 r_f < μ_MVP；请将 r_f 调低至 {mvp_mu:.2f}% 以下以显示切点组合与资本配置线。"
        ),
        "sec2_header": "2. 核心组合指标概览（最小方差、切点、目标与 CAL 组合）",
        "metric_mvp_ret": "最小方差组合收益",
        "metric_mvp_vol": "最小方差组合波动率",
        "metric_tan_ret": "切点组合收益",
        "metric_tan_vol": "切点组合波动率",
        "metric_tan_sharpe": "最大夏普比率",
        "metric_cal_ret_vol": "CAL 组合收益 / 波动率",
        "summary_tbl_port": "投资组合",
        "summary_tbl_ret": "预期收益率 (%)",
        "summary_tbl_vol": "年化波动率 (%)",
        "summary_tbl_var": "组合方差",
        "summary_tbl_sharpe": "夏普比率",
        "summary_tbl_sumw": "权重之和",
        "port_mvp": "全局最小方差组合 (GMVP)",
        "port_tan": "切点组合 (最大夏普比率)",
        "port_target": "当前所选目标前沿组合",
        "port_cal": "CAL 组合（{alloc}% 切点 + {cash}% 无风险）",
        "na_txt": "不适用",
        "sec3_header": "3. 有效前沿、资本配置线与最优权重可视化",
        "sec3_desc": (
            "图中展示无卖空限制下的马科维茨有效前沿、资本配置线（CAL）及各单一资产位置；"
            "叠加的随机纯多头组合云（seed=42）直观呈现纯多头可行域。"
        ),
        "cloud_caption": (
            "提示：无约束马科维茨允许负权重（卖空），因此其前沿通常会略微位于纯多头随机组合云（3,000 个 Dirichlet 样本，seed=42）的左上方。"
        ),
        "weights_sub": "最优组合权重对比与资产相关性热力图",
        "weights_expander": "展开查看精确权重配置表 (%)",
        "sec4_header": "4. 数值验证面板 — 参考值与误差校验",
        "verif_intro": (
            "本面板实时检验马科维茨求解引擎的四项核心数学性质："
            "(1) 前沿组合解析方差与 w^T Σ w 直接重算对比（含 KKT 线性系统核验）；"
            "(2) 权重之和严格等于 1；"
            "(3) 最小方差组合方差 <= 任意单一资产方差；"
            "(4) 两资产闭式解析解交叉核验。"
        ),
        "badge_pass": "通过 PASS",
        "badge_fail": "异常 / 未通过",
        "badge_na": "不适用",
        "verif_metric": "校验项 / 指标",
        "verif_ref": "参考值 / 理论目标",
        "verif_computed": "计算结果",
        "verif_error": "绝对误差",
        "verif_status": "状态",
        "check1_title": "校验 1 — 前沿组合方差 vs. w^T Σ w 直接重算",
        "check1_desc": (
            "在多个样本目标收益率下，将两基金解析方差公式 (A·μ² - 2B·μ + C)/D 与直接矩阵乘法 w^T Σ w "
            "及独立的 (n+2)×(n+2) KKT 线性方程组求解结果进行对比。"
        ),
        "c1_col_target": "目标收益率 μ_p (%)",
        "c1_col_analytic": "解析方差",
        "c1_col_direct": "直接重算 w^T Σ w",
        "c1_col_kkt_err": "|w_两基金 - w_KKT|_max",
        "c1_lbl_max_grid": "120 点前沿网格最大方差误差",
        "check2_title": "校验 2 — 组合权重之和等于 1（Σ w_i = 1）",
        "check2_desc": "检验最小方差组合、切点组合、所选目标组合及整条前沿网格是否精确满足满仓预算约束。",
        "c2_lbl_mvp": "全局最小方差组合 (GMVP)",
        "c2_lbl_tan": "切点组合 (Tangency)",
        "c2_lbl_target": "当前所选目标前沿组合",
        "c2_lbl_grid_max": "120 点前沿网格最大 |Σ w_i - 1|",
        "check3_title": "校验 3 — 最小方差组合方差 <= 任意单一资产方差",
        "check3_desc": (
            "由于每个单一资产本身都是一个可行组合（对应权重为 1，其余为 0），"
            "全局最小方差组合的方差在数学上必然小于等于所有单一资产的方差。"
        ),
        "c3_col_asset": "单一资产",
        "c3_col_asset_var": "单一资产方差 σ_i²",
        "c3_col_mvp_var": "GMVP 方差 σ_MVP²",
        "c3_col_reduction": "方差降幅 (%)",
        "c3_lbl_min_single": "最低单一资产方差 vs. GMVP",
        "check4_title": "校验 4 — 两资产闭式公式交叉核验",
        "check4_desc": (
            "将通用 N 资产 NumPy 矩阵求解器与独立推导的两资产标量闭式公式进行对比，"
            "同时检验经典教科书算例（μ=[8%, 12%], σ=[15%, 25%], ρ=0.20, r_f=3%）与当前资产 1、2 子组合。"
        ),
        "c4_lbl_bench_w1": "教科书两资产 GMVP 权重 w₁",
        "c4_lbl_bench_var": "教科书两资产 GMVP 方差 σ²",
        "c4_lbl_bench_tan_w1": "教科书两资产切点权重 w₁",
        "c4_lbl_curr_w1": "当前资产 1–2 GMVP 权重 w₁",
        "c4_lbl_curr_var": "当前资产 1–2 GMVP 方差 σ²",
        "c4_lbl_curr_tan_w1": "当前资产 1–2 切点权重 w₁",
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


def plot_efficient_frontier(
    mu,
    vols,
    asset_labels,
    model,
    tan,
    target_port,
    rf,
    cal_alloc,
    frontier_mus,
    frontier_stds,
    cloud,
    use_zh_labels,
):
    """Plot the Markowitz Efficient Frontier, CAL, individual assets, and random cloud."""
    fig, ax = plt.subplots(figsize=(10.6, 5.2), dpi=120)

    # Optional seed-42 random long-only portfolio cloud
    if cloud is not None:
        sc = ax.scatter(
            cloud["stds"] * 100.0,
            cloud["rets"] * 100.0,
            c=cloud["sharpes"],
            cmap="viridis",
            s=10,
            alpha=0.32,
            edgecolors="none",
            zorder=1,
            label=("随机纯多头组合 (seed=42)" if use_zh_labels else "Random Long-Only Cloud (seed=42)"),
        )
        cbar = fig.colorbar(sc, ax=ax, pad=0.015)
        cbar.set_label("夏普比率" if use_zh_labels else "Sharpe Ratio", fontsize=9)

    # Split minimum-variance frontier into efficient upper branch and inefficient lower branch
    upper_mask = frontier_mus >= model["mu_mvp"] - 1e-12
    lower_mask = frontier_mus <= model["mu_mvp"] + 1e-12

    ax.plot(
        frontier_stds[lower_mask] * 100.0,
        frontier_mus[lower_mask] * 100.0,
        color="#9CA3AF",
        linewidth=1.8,
        linestyle=":",
        zorder=2,
        label=("最小方差下支（非有效）" if use_zh_labels else "Inefficient Lower Branch"),
    )
    ax.plot(
        frontier_stds[upper_mask] * 100.0,
        frontier_mus[upper_mask] * 100.0,
        color="#2563EB",
        linewidth=2.8,
        zorder=3,
        label=("马科维茨有效前沿" if use_zh_labels else "Efficient Frontier (Unconstrained)"),
    )

    # Capital Allocation Line (when tangency portfolio is valid)
    max_plot_std = max(
        float(np.max(vols)) * 1.25,
        float(np.max(frontier_stds)) * 1.02,
        (tan["std"] * max(1.35, cal_alloc * 1.1) if tan["valid"] else 0.0),
    )

    if tan["valid"]:
        cal_x = np.linspace(0.0, max_plot_std, 120)
        cal_y = rf + tan["sharpe"] * cal_x
        ax.plot(
            cal_x * 100.0,
            cal_y * 100.0,
            color="#DC2626",
            linewidth=2.1,
            linestyle="--",
            zorder=4,
            label=(
                f"资本配置线 CAL (Sharpe={tan['sharpe']:.2f})"
                if use_zh_labels
                else f"Capital Allocation Line (Sharpe={tan['sharpe']:.2f})"
            ),
        )
        # Risk-free anchor on y-axis
        ax.scatter([0.0], [rf * 100.0], color="#DC2626", s=55, zorder=6)

        # Tangency portfolio star
        ax.scatter(
            [tan["std"] * 100.0],
            [tan["mu"] * 100.0],
            marker="*",
            s=230,
            color="#DC2626",
            edgecolors="#7F1D1D",
            linewidths=1.0,
            zorder=7,
            label=("切点组合 (Tangency)" if use_zh_labels else "Tangency Portfolio"),
        )

        # User-selected CAL allocation point
        cal_std = cal_alloc * tan["std"]
        cal_ret = rf + cal_alloc * (tan["mu"] - rf)
        ax.scatter(
            [cal_std * 100.0],
            [cal_ret * 100.0],
            marker="o",
            s=95,
            color="#F59E0B",
            edgecolors="#78350F",
            linewidths=1.2,
            zorder=7,
            label=(
                f"CAL 组合 ({int(round(cal_alloc * 100))}% 切点)"
                if use_zh_labels
                else f"CAL Portfolio ({int(round(cal_alloc * 100))}% Tangency)"
            ),
        )

    # GMVP star
    ax.scatter(
        [model["std_mvp"] * 100.0],
        [model["mu_mvp"] * 100.0],
        marker="*",
        s=220,
        color="#059669",
        edgecolors="#064E3B",
        linewidths=1.0,
        zorder=7,
        label=("全局最小方差组合 (GMVP)" if use_zh_labels else "Global Min-Variance (GMVP)"),
    )

    # Selected target frontier portfolio
    ax.scatter(
        [target_port["std_direct"] * 100.0],
        [target_port["target_mu"] * 100.0],
        marker="D",
        s=85,
        color="#7C3AED",
        edgecolors="#FFFFFF",
        linewidths=1.2,
        zorder=7,
        label=("目标前沿组合" if use_zh_labels else "Selected Target Portfolio"),
    )

    # Individual assets
    ax.scatter(
        vols * 100.0,
        mu * 100.0,
        marker="^",
        s=85,
        color="#111827",
        zorder=6,
        label=("单一资产" if use_zh_labels else "Individual Assets"),
    )
    for idx, name in enumerate(asset_labels):
        ax.annotate(
            name,
            xy=(vols[idx] * 100.0, mu[idx] * 100.0),
            xytext=(6, 5),
            textcoords="offset points",
            fontsize=8.5,
            fontweight="bold",
            color="#111827",
        )

    ax.set_title(
        "马科维茨有效前沿与资本配置线（CAL）"
        if use_zh_labels
        else "Markowitz Efficient Frontier & Capital Allocation Line (CAL)",
        fontsize=12,
        fontweight="bold",
    )
    ax.set_xlabel("年化波动率 σ (%)" if use_zh_labels else "Annualized Volatility σ (%)")
    ax.set_ylabel("年化预期收益率 E[R] (%)" if use_zh_labels else "Expected Annual Return E[R] (%)")
    ax.set_xlim(left=0.0, right=max_plot_std * 100.0)
    ax.grid(True, linestyle=":", alpha=0.55)
    ax.legend(loc="best", frameon=True, fontsize=8.2)
    fig.tight_layout()
    return fig


def plot_weights_and_correlation(asset_labels, w_mvp, w_tan, w_target, corr_matrix, use_zh_labels):
    """Side-by-side grouped bar chart of optimal weights and correlation heatmap."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.1), dpi=120, gridspec_kw={"width_ratios": [1.35, 1.0]})

    # Left: Optimal portfolio weights bar chart
    x = np.arange(len(asset_labels))
    if w_tan is not None:
        width = 0.26
        ax1.bar(
            x - width,
            w_mvp * 100.0,
            width=width,
            color="#059669",
            label=("最小方差 GMVP" if use_zh_labels else "GMVP"),
        )
        ax1.bar(
            x,
            w_tan * 100.0,
            width=width,
            color="#DC2626",
            label=("切点组合 Tangency" if use_zh_labels else "Tangency"),
        )
        ax1.bar(
            x + width,
            w_target * 100.0,
            width=width,
            color="#7C3AED",
            label=("目标前沿组合" if use_zh_labels else "Target Frontier"),
        )
    else:
        width = 0.34
        ax1.bar(
            x - 0.5 * width,
            w_mvp * 100.0,
            width=width,
            color="#059669",
            label=("最小方差 GMVP" if use_zh_labels else "GMVP"),
        )
        ax1.bar(
            x + 0.5 * width,
            w_target * 100.0,
            width=width,
            color="#7C3AED",
            label=("目标前沿组合" if use_zh_labels else "Target Frontier"),
        )

    ax1.axhline(0.0, color="#374151", linewidth=1.0)
    ax1.set_xticks(x)
    ax1.set_xticklabels(asset_labels, fontsize=9)
    ax1.set_ylabel("权重 (%)" if use_zh_labels else "Portfolio Weight (%)")
    ax1.set_title(
        "核心组合权重对比（负值表示卖空）"
        if use_zh_labels
        else "Optimal Portfolio Weights (Negative = Short)",
        fontsize=10.8,
        fontweight="bold",
    )
    ax1.grid(True, axis="y", linestyle=":", alpha=0.55)
    ax1.legend(frameon=True, fontsize=8.5)

    # Right: Correlation heatmap
    im = ax2.imshow(corr_matrix, cmap="coolwarm", vmin=-1.0, vmax=1.0)
    n = len(asset_labels)
    ax2.set_xticks(range(n))
    ax2.set_yticks(range(n))
    ax2.set_xticklabels(asset_labels, rotation=30, ha="right", fontsize=8.5)
    ax2.set_yticklabels(asset_labels, fontsize=8.5)
    for i in range(n):
        for j in range(n):
            val = corr_matrix[i, j]
            txt_color = "#FFFFFF" if abs(val) > 0.62 else "#111827"
            ax2.text(j, i, f"{val:.2f}", ha="center", va="center", color=txt_color, fontsize=8.5, fontweight="bold")
    ax2.set_title(
        "资产相关系数矩阵" if use_zh_labels else "Asset Correlation Matrix",
        fontsize=10.8,
        fontweight="bold",
    )
    fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)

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

def apply_preset_to_state(preset_key):
    """Write preset parameters into Streamlit session_state."""
    cfg = PRESETS[preset_key]
    st.session_state["inp_n_assets"] = cfg["n"]
    st.session_state["inp_rf_pct"] = float(cfg["rf_pct"])
    for idx in range(MAX_ASSETS):
        st.session_state[f"asset_mu_{idx}"] = float(cfg["mu_pct"][idx])
        st.session_state[f"asset_sig_{idx}"] = float(cfg["sig_pct"][idx])
    for i in range(MAX_ASSETS):
        for j in range(i + 1, MAX_ASSETS):
            st.session_state[f"corr_{i}_{j}"] = float(cfg["corr"][(i, j)])
    # Place target return comfortably near the middle-upper range
    mus = cfg["mu_pct"][: cfg["n"]]
    st.session_state["inp_target_ret_pct"] = round(0.5 * (min(mus) + max(mus)) + 0.5, 2)


def init_session_state():
    """Initialize all persistent widget state with sensible defaults."""
    if "lang" not in st.session_state:
        st.session_state["lang"] = "en"
    if "inp_cal_alloc_pct" not in st.session_state:
        st.session_state["inp_cal_alloc_pct"] = 100
    if "inp_show_cloud" not in st.session_state:
        st.session_state["inp_show_cloud"] = True
    if "lab_e_initialized" not in st.session_state:
        apply_preset_to_state("multi_asset_4")
        st.session_state["lab_e_initialized"] = True


def cb_load_preset(preset_key):
    apply_preset_to_state(preset_key)


def cb_fix_correlation(n_assets):
    """Project the currently active n x n correlation matrix to the nearest valid PD matrix."""
    corr = np.eye(n_assets, dtype=np.float64)
    for i in range(n_assets):
        for j in range(i + 1, n_assets):
            val = float(st.session_state[f"corr_{i}_{j}"])
            corr[i, j] = val
            corr[j, i] = val
    fixed = project_to_valid_correlation(corr)
    for i in range(n_assets):
        for j in range(i + 1, n_assets):
            st.session_state[f"corr_{i}_{j}"] = round(float(fixed[i, j]), 3)


# =============================================================================
# 6. Main Streamlit Application
# =============================================================================

def main():
    st.set_page_config(
        page_title="#09 · Efficient Frontier",
        page_icon="📊",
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
        st.button(t["preset_4"], on_click=cb_load_preset, args=("multi_asset_4",))
        st.button(t["preset_3"], on_click=cb_load_preset, args=("core_3",))
        st.button(t["preset_5"], on_click=cb_load_preset, args=("global_5",))

        st.divider()

        n_assets = st.select_slider(
            t["num_assets_label"],
            options=[3, 4, 5],
            key="inp_n_assets",
        )
        st.number_input(
            t["rf_label"],
            min_value=-5.0,
            max_value=20.0,
            step=0.25,
            format="%.2f",
            key="inp_rf_pct",
        )
        st.slider(
            t["cal_alloc_label"],
            min_value=0,
            max_value=150,
            step=5,
            key="inp_cal_alloc_pct",
        )
        st.checkbox(t["show_cloud_label"], key="inp_show_cloud")

    n_assets = int(st.session_state["inp_n_assets"])
    rf = float(st.session_state["inp_rf_pct"]) / 100.0
    cal_alloc = float(st.session_state["inp_cal_alloc_pct"]) / 100.0
    show_cloud = bool(st.session_state["inp_show_cloud"])

    asset_labels = ASSET_NAMES[lang][:n_assets]
    plot_asset_labels = ASSET_NAMES["zh" if use_zh_plot else "en"][:n_assets]

    # -------------------------------------------------------------------------
    # Section 1: Editable Asset Parameters & Pairwise Correlations
    # -------------------------------------------------------------------------
    st.header(t["sec1_header"])
    st.caption(t["sec1_help"])

    col_assets, col_corrs = st.columns([1.05, 1.25])

    mu_pct_list = []
    sig_pct_list = []
    with col_assets:
        st.subheader(t["asset_params_sub"])
        hdr = st.columns([1.15, 1.15, 1.15, 0.85])
        hdr[0].markdown(f"**{t['col_asset']}**")
        hdr[1].markdown(f"**{t['col_mu']}**")
        hdr[2].markdown(f"**{t['col_sigma']}**")
        hdr[3].markdown(f"**{t['col_var']}**")

        for idx in range(n_assets):
            row = st.columns([1.15, 1.15, 1.15, 0.85])
            row[0].markdown(f"**{asset_labels[idx]}**")
            mu_val = row[1].number_input(
                f"mu_{idx}",
                min_value=-20.0,
                max_value=60.0,
                step=0.25,
                format="%.2f",
                key=f"asset_mu_{idx}",
                label_visibility="collapsed",
            )
            sig_val = row[2].number_input(
                f"sig_{idx}",
                min_value=0.10,
                max_value=150.0,
                step=0.50,
                format="%.2f",
                key=f"asset_sig_{idx}",
                label_visibility="collapsed",
            )
            row[3].markdown(f"`{(float(sig_val) / 100.0) ** 2:.5f}`")
            mu_pct_list.append(float(mu_val))
            sig_pct_list.append(float(sig_val))

    corr_matrix = np.eye(n_assets, dtype=np.float64)
    pairs = [(i, j) for i in range(n_assets) for j in range(i + 1, n_assets)]
    with col_corrs:
        st.subheader(t["corr_matrix_sub"])
        pair_cols = st.columns(2)
        for p_idx, (i, j) in enumerate(pairs):
            with pair_cols[p_idx % 2]:
                c_val = st.number_input(
                    f"{asset_labels[i]} – {asset_labels[j]}",
                    min_value=-0.99,
                    max_value=0.99,
                    step=0.05,
                    format="%.2f",
                    key=f"corr_{i}_{j}",
                )
                corr_matrix[i, j] = float(c_val)
                corr_matrix[j, i] = float(c_val)

    mu = np.array(mu_pct_list, dtype=np.float64) / 100.0
    vols = np.array(sig_pct_list, dtype=np.float64) / 100.0

    # Friendly Input Validation
    if np.any(vols <= 0.0):
        st.error(t["err_positive_vol"])
        return

    off_diag_mask = ~np.eye(n_assets, dtype=bool)
    if np.any(np.abs(corr_matrix[off_diag_mask]) >= 1.0):
        st.error(t["err_corr_bounds"])
        return

    eigvals_corr = np.linalg.eigvalsh(corr_matrix)
    min_eig = float(np.min(eigvals_corr))
    if min_eig <= 1e-8:
        st.error(t["err_not_pd"].format(min_eig=min_eig))
        st.button(t["btn_fix_corr"], on_click=cb_fix_correlation, args=(n_assets,))
        return

    if float(np.ptp(mu)) < 1e-8:
        st.error(t["err_equal_mu"])
        return

    cov = build_covariance_matrix(vols, corr_matrix)
    model = solve_markowitz_analytic(mu, cov)
    tan = solve_tangency_portfolio(mu, cov, rf, model)

    # Sidebar Target Frontier Return slider (clamped safely to dynamic bounds)
    mu_min_pct = min(float(np.min(mu)), model["mu_mvp"]) * 100.0
    mu_max_pct = max(
        float(np.max(mu)) * 100.0 + 3.0,
        (tan["mu"] * 100.0 + 2.0) if tan["valid"] else (model["mu_mvp"] * 100.0 + 5.0),
    )
    slider_lo = round(model["mu_mvp"] * 100.0, 2)
    slider_hi = round(max(slider_lo + 1.0, mu_max_pct), 2)

    if "inp_target_ret_pct" not in st.session_state:
        st.session_state["inp_target_ret_pct"] = round(0.5 * (slider_lo + slider_hi), 2)
    else:
        st.session_state["inp_target_ret_pct"] = max(
            slider_lo, min(slider_hi, float(st.session_state["inp_target_ret_pct"]))
        )

    with st.sidebar:
        st.slider(
            t["target_ret_label"],
            min_value=slider_lo,
            max_value=slider_hi,
            step=0.10,
            key="inp_target_ret_pct",
        )

    target_mu = float(st.session_state["inp_target_ret_pct"]) / 100.0
    target_port = frontier_portfolio_analytic(target_mu, model, cov)

    if not tan["valid"]:
        st.warning(
            t["warn_rf_high"].format(
                rf=rf * 100.0,
                mvp_mu=model["mu_mvp"] * 100.0,
            )
        )

    # Build 120-point minimum-variance frontier grid
    grid_lo = min(mu_min_pct / 100.0 - 0.015, model["mu_mvp"] - 0.02)
    grid_hi = max(slider_hi / 100.0, target_mu + 0.01)
    frontier_mus = np.linspace(grid_lo, grid_hi, 120)
    frontier_vars_analytic = (
        model["A"] * frontier_mus * frontier_mus
        - 2.0 * model["B"] * frontier_mus
        + model["C"]
    ) / model["D"]
    frontier_weights = model["g"][None, :] + frontier_mus[:, None] * model["h"][None, :]
    frontier_vars_direct = np.einsum("ij,jk,ik->i", frontier_weights, cov, frontier_weights)
    frontier_stds = np.sqrt(np.maximum(frontier_vars_direct, 0.0))

    cloud = (
        simulate_random_portfolios(mu, cov, rf, n_portfolios=CLOUD_COUNT, seed=CLOUD_SEED)
        if show_cloud
        else None
    )

    st.divider()

    # -------------------------------------------------------------------------
    # Section 2: Key Portfolio Summary
    # -------------------------------------------------------------------------
    st.header(t["sec2_header"])

    mvp_sharpe = (model["mu_mvp"] - rf) / model["std_mvp"] if model["std_mvp"] > 0.0 else 0.0
    tgt_sharpe = (target_mu - rf) / target_port["std_direct"] if target_port["std_direct"] > 0.0 else 0.0

    m1, m2, m3, m4, m5, m6 = st.columns(6)
    m1.metric(t["metric_mvp_ret"], f"{model['mu_mvp'] * 100.0:.2f}%")
    m2.metric(t["metric_mvp_vol"], f"{model['std_mvp'] * 100.0:.2f}%")
    if tan["valid"]:
        cal_ret = rf + cal_alloc * (tan["mu"] - rf)
        cal_std = cal_alloc * tan["std"]
        m3.metric(t["metric_tan_ret"], f"{tan['mu'] * 100.0:.2f}%")
        m4.metric(t["metric_tan_vol"], f"{tan['std'] * 100.0:.2f}%")
        m5.metric(t["metric_tan_sharpe"], f"{tan['sharpe']:.3f}")
        m6.metric(t["metric_cal_ret_vol"], f"{cal_ret * 100.0:.2f}% / {cal_std * 100.0:.2f}%")
    else:
        m3.metric(t["metric_tan_ret"], t["na_txt"])
        m4.metric(t["metric_tan_vol"], t["na_txt"])
        m5.metric(t["metric_tan_sharpe"], t["na_txt"])
        m6.metric(t["metric_cal_ret_vol"], t["na_txt"])

    summary_rows = [
        [
            t["port_mvp"],
            f"{model['mu_mvp'] * 100.0:.4f}",
            f"{model['std_mvp'] * 100.0:.4f}",
            f"{model['var_mvp_direct']:.6f}",
            f"{mvp_sharpe:+.4f}",
            f"{float(np.sum(model['w_mvp'])):.8f}",
        ],
    ]
    if tan["valid"]:
        summary_rows.append(
            [
                t["port_tan"],
                f"{tan['mu'] * 100.0:.4f}",
                f"{tan['std'] * 100.0:.4f}",
                f"{tan['var']:.6f}",
                f"{tan['sharpe']:+.4f}",
                f"{float(np.sum(tan['weights'])):.8f}",
            ]
        )
    summary_rows.append(
        [
            t["port_target"],
            f"{target_mu * 100.0:.4f}",
            f"{target_port['std_direct'] * 100.0:.4f}",
            f"{target_port['var_direct']:.6f}",
            f"{tgt_sharpe:+.4f}",
            f"{float(np.sum(target_port['weights'])):.8f}",
        ]
    )
    if tan["valid"]:
        cal_ret = rf + cal_alloc * (tan["mu"] - rf)
        cal_std = cal_alloc * tan["std"]
        cal_var = cal_std * cal_std
        cal_sharpe = tan["sharpe"] if cal_alloc > 0.0 else 0.0
        alloc_pct = int(round(cal_alloc * 100.0))
        cash_pct = 100 - alloc_pct
        summary_rows.append(
            [
                t["port_cal"].format(alloc=alloc_pct, cash=cash_pct),
                f"{cal_ret * 100.0:.4f}",
                f"{cal_std * 100.0:.4f}",
                f"{cal_var:.6f}",
                f"{cal_sharpe:+.4f}",
                "1.00000000",
            ]
        )

    render_markdown_table(
        [
            t["summary_tbl_port"],
            t["summary_tbl_ret"],
            t["summary_tbl_vol"],
            t["summary_tbl_var"],
            t["summary_tbl_sharpe"],
            t["summary_tbl_sumw"],
        ],
        summary_rows,
        alignments=["left", "right", "right", "right", "right", "right"],
    )

    st.divider()

    # -------------------------------------------------------------------------
    # Section 3: Efficient Frontier, CAL & Weights Charts
    # -------------------------------------------------------------------------
    st.header(t["sec3_header"])
    st.markdown(t["sec3_desc"])

    fig_ef = plot_efficient_frontier(
        mu,
        vols,
        plot_asset_labels,
        model,
        tan,
        target_port,
        rf,
        cal_alloc,
        frontier_mus,
        frontier_stds,
        cloud,
        use_zh_plot,
    )
    st.pyplot(fig_ef)
    plt.close(fig_ef)

    if show_cloud:
        st.caption(t["cloud_caption"])

    st.subheader(t["weights_sub"])
    fig_w = plot_weights_and_correlation(
        plot_asset_labels,
        model["w_mvp"],
        tan["weights"] if tan["valid"] else None,
        target_port["weights"],
        corr_matrix,
        use_zh_plot,
    )
    st.pyplot(fig_w)
    plt.close(fig_w)

    with st.expander(t["weights_expander"], expanded=False):
        w_headers = [t["col_asset"], t["port_mvp"], t["port_target"]]
        w_align = ["left", "right", "right"]
        if tan["valid"]:
            w_headers.insert(2, t["port_tan"])
            w_align.append("right")

        w_rows = []
        for idx, name in enumerate(asset_labels):
            row_cells = [name, f"{model['w_mvp'][idx] * 100.0:+.2f}%"]
            if tan["valid"]:
                row_cells.append(f"{tan['weights'][idx] * 100.0:+.2f}%")
            row_cells.append(f"{target_port['weights'][idx] * 100.0:+.2f}%")
            w_rows.append(row_cells)

        render_markdown_table(w_headers, w_rows, alignments=w_align)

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

    # --- Check 1: Frontier Portfolio Variance vs. w^T Sigma w Recomputation ---
    st.subheader(t["check1_title"])
    st.caption(t["check1_desc"])

    sample_mus = sorted(
        {
            round(model["mu_mvp"], 6),
            round(target_mu, 6),
            round(float(np.min(mu)), 6),
            round(float(np.max(mu)), 6),
            round(0.5 * (model["mu_mvp"] + float(np.max(mu))), 6),
        }
    )

    c1_rows = []
    max_c1_var_err = 0.0
    max_c1_kkt_err = 0.0
    for s_mu in sample_mus:
        fp = frontier_portfolio_analytic(s_mu, model, cov)
        w_kkt, _ = frontier_portfolio_kkt(s_mu, mu, cov)
        var_err = abs(fp["var_analytic"] - fp["var_direct"])
        kkt_w_err = float(np.max(np.abs(fp["weights"] - w_kkt)))
        max_c1_var_err = max(max_c1_var_err, float(var_err))
        max_c1_kkt_err = max(max_c1_kkt_err, kkt_w_err)
        ok = (var_err < 1e-12) and (kkt_w_err < 1e-10)
        c1_rows.append(
            [
                f"{s_mu * 100.0:.4f}%",
                f"{fp['var_analytic']:.8f}",
                f"{fp['var_direct']:.8f}",
                f"{var_err:.2e}",
                f"{kkt_w_err:.2e}",
                t["badge_pass"] if ok else t["badge_fail"],
            ]
        )

    max_grid_var_err = float(np.max(np.abs(frontier_vars_analytic - frontier_vars_direct)))
    c1_rows.append(
        [
            f"**{t['c1_lbl_max_grid']}**",
            "—",
            "—",
            f"**{max_grid_var_err:.2e}**",
            "—",
            t["badge_pass"] if max_grid_var_err < 1e-12 else t["badge_fail"],
        ]
    )

    render_markdown_table(
        [
            t["c1_col_target"],
            t["c1_col_analytic"],
            t["c1_col_direct"],
            t["verif_error"],
            t["c1_col_kkt_err"],
            t["verif_status"],
        ],
        c1_rows,
        alignments=["right", "right", "right", "right", "right", "center"],
    )

    # --- Check 2: Weights Sum to 1 ---
    st.subheader(t["check2_title"])
    st.caption(t["check2_desc"])

    sum_mvp = float(np.sum(model["w_mvp"]))
    err_sum_mvp = abs(sum_mvp - 1.0)
    sum_tgt = float(np.sum(target_port["weights"]))
    err_sum_tgt = abs(sum_tgt - 1.0)
    max_grid_sum_err = float(np.max(np.abs(np.sum(frontier_weights, axis=1) - 1.0)))

    c2_rows = [
        [
            t["c2_lbl_mvp"],
            "1.00000000",
            f"{sum_mvp:.10f}",
            f"{err_sum_mvp:.2e}",
            t["badge_pass"] if err_sum_mvp < 1e-11 else t["badge_fail"],
        ],
    ]
    if tan["valid"]:
        sum_tan = float(np.sum(tan["weights"]))
        err_sum_tan = abs(sum_tan - 1.0)
        c2_rows.append(
            [
                t["c2_lbl_tan"],
                "1.00000000",
                f"{sum_tan:.10f}",
                f"{err_sum_tan:.2e}",
                t["badge_pass"] if err_sum_tan < 1e-11 else t["badge_fail"],
            ]
        )
    else:
        c2_rows.append([t["c2_lbl_tan"], "1.00000000", t["na_txt"], "—", t["badge_na"]])

    c2_rows.append(
        [
            t["c2_lbl_target"],
            "1.00000000",
            f"{sum_tgt:.10f}",
            f"{err_sum_tgt:.2e}",
            t["badge_pass"] if err_sum_tgt < 1e-11 else t["badge_fail"],
        ]
    )
    c2_rows.append(
        [
            t["c2_lbl_grid_max"],
            "0.00000000",
            f"{max_grid_sum_err:.2e}",
            f"{max_grid_sum_err:.2e}",
            t["badge_pass"] if max_grid_sum_err < 1e-11 else t["badge_fail"],
        ]
    )

    render_markdown_table(
        [t["verif_metric"], t["verif_ref"], t["verif_computed"], t["verif_error"], t["verif_status"]],
        c2_rows,
        alignments=["left", "right", "right", "right", "center"],
    )

    # --- Check 3: Minimum-Variance Portfolio Variance <= Every Single-Asset Variance ---
    st.subheader(t["check3_title"])
    st.caption(t["check3_desc"])

    single_vars = np.diag(cov)
    mvp_var = model["var_mvp_direct"]
    c3_rows = []
    for idx, name in enumerate(asset_labels):
        s_var = float(single_vars[idx])
        reduction_pct = (1.0 - mvp_var / s_var) * 100.0 if s_var > 0.0 else 0.0
        ok_asset = mvp_var <= s_var + 1e-12
        c3_rows.append(
            [
                name,
                f"{s_var:.6f}",
                f"{mvp_var:.6f}",
                f"{reduction_pct:+.2f}%",
                t["badge_pass"] if ok_asset else t["badge_fail"],
            ]
        )

    min_single_var = float(np.min(single_vars))
    min_red_pct = (1.0 - mvp_var / min_single_var) * 100.0 if min_single_var > 0.0 else 0.0
    c3_rows.append(
        [
            f"**{t['c3_lbl_min_single']}**",
            f"**{min_single_var:.6f}**",
            f"**{mvp_var:.6f}**",
            f"**{min_red_pct:+.2f}%**",
            t["badge_pass"] if mvp_var <= min_single_var + 1e-12 else t["badge_fail"],
        ]
    )

    render_markdown_table(
        [t["c3_col_asset"], t["c3_col_asset_var"], t["c3_col_mvp_var"], t["c3_col_reduction"], t["verif_status"]],
        c3_rows,
        alignments=["left", "right", "right", "right", "center"],
    )

    # --- Check 4: Two-Asset Closed-Form Cross-Check ---
    st.subheader(t["check4_title"])
    st.caption(t["check4_desc"])

    # (a) Canonical textbook 2-asset benchmark: mu=[8%, 12%], sig=[15%, 25%], rho=0.20, rf=3%
    b_mu = np.array([0.08, 0.12], dtype=np.float64)
    b_vols = np.array([0.15, 0.25], dtype=np.float64)
    b_rho = 0.20
    b_rf = 0.03
    b_corr = np.array([[1.0, b_rho], [b_rho, 1.0]], dtype=np.float64)
    b_cov = build_covariance_matrix(b_vols, b_corr)

    b_model = solve_markowitz_analytic(b_mu, b_cov)
    b_tan = solve_tangency_portfolio(b_mu, b_cov, b_rf, b_model)
    b_cf = two_asset_closed_form(b_mu[0], b_mu[1], b_vols[0], b_vols[1], b_rho, b_rf)

    err_b_w1 = abs(float(b_model["w_mvp"][0]) - b_cf["w1_mvp"])
    err_b_var = abs(b_model["var_mvp_direct"] - b_cf["var_mvp"])
    err_b_tan = abs(float(b_tan["weights"][0]) - b_cf["w1_tan"])

    # (b) Current user Assets 1 & 2 subproblem
    c2_mu = mu[:2]
    c2_vols = vols[:2]
    c2_rho = float(corr_matrix[0, 1])
    c2_corr = np.array([[1.0, c2_rho], [c2_rho, 1.0]], dtype=np.float64)
    c2_cov = build_covariance_matrix(c2_vols, c2_corr)
    c2_cf = two_asset_closed_form(c2_mu[0], c2_mu[1], c2_vols[0], c2_vols[1], c2_rho, rf)

    c4_rows = [
        [
            t["c4_lbl_bench_w1"],
            f"{b_cf['w1_mvp']:.8f}",
            f"{float(b_model['w_mvp'][0]):.8f}",
            f"{err_b_w1:.2e}",
            t["badge_pass"] if err_b_w1 < 1e-12 else t["badge_fail"],
        ],
        [
            t["c4_lbl_bench_var"],
            f"{b_cf['var_mvp']:.8f}",
            f"{b_model['var_mvp_direct']:.8f}",
            f"{err_b_var:.2e}",
            t["badge_pass"] if err_b_var < 1e-12 else t["badge_fail"],
        ],
        [
            t["c4_lbl_bench_tan_w1"],
            f"{b_cf['w1_tan']:.8f}",
            f"{float(b_tan['weights'][0]):.8f}",
            f"{err_b_tan:.2e}",
            t["badge_pass"] if err_b_tan < 1e-12 else t["badge_fail"],
        ],
    ]

    if abs(c2_mu[0] - c2_mu[1]) > 1e-8:
        c2_model = solve_markowitz_analytic(c2_mu, c2_cov)
        c2_tan = solve_tangency_portfolio(c2_mu, c2_cov, rf, c2_model)
        err_c_w1 = abs(float(c2_model["w_mvp"][0]) - c2_cf["w1_mvp"])
        err_c_var = abs(c2_model["var_mvp_direct"] - c2_cf["var_mvp"])

        c4_rows.append(
            [
                t["c4_lbl_curr_w1"],
                f"{c2_cf['w1_mvp']:.8f}",
                f"{float(c2_model['w_mvp'][0]):.8f}",
                f"{err_c_w1:.2e}",
                t["badge_pass"] if err_c_w1 < 1e-12 else t["badge_fail"],
            ]
        )
        c4_rows.append(
            [
                t["c4_lbl_curr_var"],
                f"{c2_cf['var_mvp']:.8f}",
                f"{c2_model['var_mvp_direct']:.8f}",
                f"{err_c_var:.2e}",
                t["badge_pass"] if err_c_var < 1e-12 else t["badge_fail"],
            ]
        )
        if c2_tan["valid"] and c2_cf["tan_valid"]:
            err_c_tan = abs(float(c2_tan["weights"][0]) - c2_cf["w1_tan"])
            c4_rows.append(
                [
                    t["c4_lbl_curr_tan_w1"],
                    f"{c2_cf['w1_tan']:.8f}",
                    f"{float(c2_tan['weights'][0]):.8f}",
                    f"{err_c_tan:.2e}",
                    t["badge_pass"] if err_c_tan < 1e-12 else t["badge_fail"],
                ]
            )
        else:
            c4_rows.append([t["c4_lbl_curr_tan_w1"], t["na_txt"], t["na_txt"], "—", t["badge_na"]])
    else:
        # Even if mu1 == mu2, MVP is still well-defined via Sigma^-1 * 1 / (1^T Sigma^-1 1)
        u2 = np.linalg.solve(c2_cov, np.ones(2, dtype=np.float64))
        w2_mvp = u2 / float(np.sum(u2))
        var2_mvp = float(w2_mvp @ c2_cov @ w2_mvp)
        err_c_w1 = abs(float(w2_mvp[0]) - c2_cf["w1_mvp"])
        err_c_var = abs(var2_mvp - c2_cf["var_mvp"])
        c4_rows.append(
            [
                t["c4_lbl_curr_w1"],
                f"{c2_cf['w1_mvp']:.8f}",
                f"{float(w2_mvp[0]):.8f}",
                f"{err_c_w1:.2e}",
                t["badge_pass"] if err_c_w1 < 1e-12 else t["badge_fail"],
            ]
        )
        c4_rows.append(
            [
                t["c4_lbl_curr_var"],
                f"{c2_cf['var_mvp']:.8f}",
                f"{var2_mvp:.8f}",
                f"{err_c_var:.2e}",
                t["badge_pass"] if err_c_var < 1e-12 else t["badge_fail"],
            ]
        )
        c4_rows.append([t["c4_lbl_curr_tan_w1"], t["na_txt"], t["na_txt"], "—", t["badge_na"]])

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
                    name_en="Analytic frontier vs KKT solution",
                    name_zh="解析有效前沿与 KKT 解一致性",
                    passed=bool(
                        max_c1_var_err < 1e-12
                        and max_c1_kkt_err < 1e-10
                        and max_grid_var_err < 1e-12
                    ),
                    detail_en="sampled target returns and full frontier grid",
                    detail_zh="采样目标收益与完整有效前沿网格",
                    expected=0.0,
                    actual=float(max(max_c1_kkt_err, max_grid_var_err)),
                    tolerance="KKT weights <1e-10, variance <1e-12",
                ),
                VerificationCheck(
                    name_en="Portfolio weights sum to 1",
                    name_zh="组合权重加总为 1",
                    passed=bool(
                        err_sum_mvp < 1e-11
                        and err_sum_tgt < 1e-11
                        and max_grid_sum_err < 1e-11
                        and (err_sum_tan < 1e-11 if tan["valid"] else True)
                    ),
                    detail_en="MVP, target, tangency (if valid) and frontier grid",
                    detail_zh="最小方差、目标、切点（若有效）组合与前沿网格",
                    expected=1.0,
                    actual=sum_tgt,
                    tolerance=1e-11,
                ),
                VerificationCheck(
                    name_en="MVP variance ≤ every single-asset variance",
                    name_zh="最小方差组合方差不高于任一单资产方差",
                    passed=bool(mvp_var <= min_single_var + 1e-12),
                    detail_en="against the smallest single-asset variance",
                    detail_zh="与最小的单资产方差比较",
                    expected=f"<= {min_single_var:.6f}",
                    actual=float(mvp_var),
                    tolerance=1e-12,
                ),
                VerificationCheck(
                    name_en="Two-asset closed-form benchmark",
                    name_zh="两资产闭式解基准对比",
                    passed=bool(
                        err_b_w1 < 1e-12
                        and err_b_var < 1e-12
                        and err_b_tan < 1e-12
                        and err_c_w1 < 1e-12
                        and err_c_var < 1e-12
                        and (
                            err_c_tan < 1e-12
                            if (
                                abs(c2_mu[0] - c2_mu[1]) > 1e-8
                                and c2_tan["valid"]
                                and c2_cf["tan_valid"]
                            )
                            else True
                        )
                    ),
                    detail_en="textbook and current two-asset MVP/tangency weights and variance",
                    detail_zh="教材与当前两资产的最小方差/切点权重及方差",
                    expected=float(b_cf["var_mvp"]),
                    actual=float(b_model["var_mvp_direct"]),
                    tolerance=1e-12,
                ),
            ],
            lang=lang,
            show_heading=False,
        )


if __name__ == "__main__":
    run_with_state_persistence(main, "lab09", PERSISTED_PARAMS)
