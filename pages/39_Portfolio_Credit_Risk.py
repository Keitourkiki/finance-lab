from __future__ import annotations

import math
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from mc_lab.lab_chrome import VerificationCheck, render_verification_panel  # noqa: E402
from mc_lab.stats_helpers import norm_cdf, norm_pdf  # noqa: E402


# =============================================================================
# Configuration & Constants
# =============================================================================

SEED = 42

RATINGS = ("AAA", "AA", "A", "BBB", "BB", "B", "CCC", "D")
NON_DEFAULT_RATINGS = RATINGS[:-1]
RATING_TO_IDX = {r: idx for idx, r in enumerate(RATINGS)}

# Classic CreditMetrics 1-year transition matrix (rows sum strictly to 1.0000)
TRANSITION_MATRIX = np.array(
    [
        [0.9081, 0.0833, 0.0068, 0.0006, 0.0012, 0.0000, 0.0000, 0.0000],  # AAA
        [0.0070, 0.9065, 0.0779, 0.0064, 0.0006, 0.0014, 0.0002, 0.0000],  # AA
        [0.0009, 0.0227, 0.9105, 0.0552, 0.0074, 0.0026, 0.0001, 0.0006],  # A
        [0.0002, 0.0033, 0.0595, 0.8693, 0.0530, 0.0117, 0.0012, 0.0018],  # BBB
        [0.0003, 0.0014, 0.0067, 0.0773, 0.8053, 0.0884, 0.0100, 0.0106],  # BB
        [0.0000, 0.0011, 0.0024, 0.0043, 0.0648, 0.8346, 0.0407, 0.0521],  # B
        [0.0022, 0.0000, 0.0022, 0.0130, 0.0238, 0.1124, 0.6486, 0.1978],  # CCC
        [0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 1.0000],  # D
    ],
    dtype=np.float64,
)

# Default credit spreads in basis points (bps) for AAA .. CCC
DEFAULT_SPREADS_BPS = {
    "AAA": 20.0,
    "AA": 40.0,
    "A": 75.0,
    "BBB": 140.0,
    "BB": 290.0,
    "B": 480.0,
    "CCC": 950.0,
}

# Curated portfolio presets: (name, rating, notional_M, coupon_pct, maturity_yr)
PORTFOLIO_PRESETS = {
    "balanced": [
        ("Bond 01 (Utilities)", "AAA", 8.0, 3.8, 5),
        ("Bond 02 (Healthcare)", "AA", 10.0, 4.1, 6),
        ("Bond 03 (Tech Core)", "A", 10.0, 4.5, 5),
        ("Bond 04 (Industrials)", "A", 8.0, 4.6, 7),
        ("Bond 05 (Telecom)", "BBB", 10.0, 5.2, 5),
        ("Bond 06 (Consumer)", "BBB", 10.0, 5.4, 6),
        ("Bond 07 (Energy)", "BBB", 8.0, 5.5, 4),
        ("Bond 08 (Autos)", "BB", 9.0, 6.6, 5),
        ("Bond 09 (Materials)", "BB", 8.0, 6.8, 6),
        ("Bond 10 (Retail)", "B", 8.0, 8.2, 4),
        ("Bond 11 (Airlines)", "B", 6.0, 8.5, 5),
        ("Bond 12 (Speculative)", "CCC", 5.0, 11.5, 3),
    ],
    "ig": [
        ("IG-01 (Sovereign Agency)", "AAA", 12.0, 3.7, 5),
        ("IG-02 (Pharma)", "AA", 12.0, 4.0, 6),
        ("IG-03 (Software)", "AA", 10.0, 4.1, 4),
        ("IG-04 (Railroads)", "A", 10.0, 4.4, 7),
        ("IG-05 (Insurance)", "A", 10.0, 4.5, 5),
        ("IG-06 (Food & Bev)", "A", 10.0, 4.6, 6),
        ("IG-07 (Logistics)", "BBB", 10.0, 5.2, 5),
        ("IG-08 (Power Grid)", "BBB", 9.0, 5.3, 8),
        ("IG-09 (Chemicals)", "BBB", 9.0, 5.4, 4),
        ("IG-10 (Media)", "BBB", 8.0, 5.5, 6),
    ],
    "hy": [
        ("HY-01 (Midstream)", "BB", 12.0, 6.5, 5),
        ("HY-02 (Packaging)", "BB", 12.0, 6.7, 6),
        ("HY-03 (Gaming)", "BB", 10.0, 6.9, 4),
        ("HY-04 (Chemicals HY)", "BB", 10.0, 6.8, 5),
        ("HY-05 (Apparel)", "B", 10.0, 8.1, 4),
        ("HY-06 (Hospitality)", "B", 10.0, 8.4, 5),
        ("HY-07 (Shipping)", "B", 10.0, 8.6, 6),
        ("HY-08 (Drilling)", "B", 10.0, 8.8, 4),
        ("HY-09 (Distressed A)", "CCC", 8.0, 11.2, 3),
        ("HY-10 (Distressed B)", "CCC", 8.0, 11.8, 3),
    ],
}

RATING_COLORS = {
    "AAA": "#1b5e20",
    "AA": "#2e7d32",
    "A": "#558b2f",
    "BBB": "#f9a825",
    "BB": "#ef6c00",
    "B": "#d84315",
    "CCC": "#b71c1c",
    "D": "#4a148c",
}


# =============================================================================
# Bilingual Dictionary (English & Chinese)
# =============================================================================

TEXTS = {
    "en": {
        "page_title": "#39 · Portfolio Credit Risk",
        "app_title": "#39 · Portfolio Credit Risk",
        "app_subtitle": (
            "Simulate correlated 1-year credit rating migrations with a one-factor Gaussian copula, "
            "revalue each bond with rating-specific credit spreads, and quantify portfolio EL, VaR, "
            "and Expected Shortfall."
        ),
        "lang_label": "Language / 语言",
        "sidebar_header": "Simulation Controls",
        "preset_label": "Portfolio Preset",
        "preset_balanced": "Balanced Corporate (12 bonds, AAA–CCC)",
        "preset_ig": "Investment-Grade Focus (10 bonds, AAA–BBB)",
        "preset_hy": "High-Yield Focus (10 bonds, BB–CCC)",
        "preset_custom": "Custom Portfolio",
        "n_sims_label": "Monte Carlo Scenarios",
        "n_sims_help": "Number of correlated 1-year paths simulated using fixed seed 42.",
        "rho_label": "Asset Correlation (rho)",
        "rho_help": (
            "Pairwise correlation of standardized obligor asset returns in the one-factor Gaussian copula. "
            "Higher rho increases joint downgrades and defaults."
        ),
        "alpha_label": "Confidence Level (alpha)",
        "alpha_help": "Tail probability level for Value-at-Risk (VaR) and Expected Shortfall (ES).",
        "rf_label": "Risk-Free Rate (%)",
        "rf_help": "Flat annual risk-free yield used to discount forward bond cash flows.",
        "recovery_label": "Default Recovery Rate (%)",
        "recovery_help": "Fraction of face value recovered when a bond migrates to Default (D).",
        "spreads_expander": "Rating-Specific Spreads (bps)",
        "spreads_help": "Credit spread added to the risk-free rate when revaluing a bond in each rating state.",
        "spread_unit": "bps",
        "seed_badge": "Deterministic RNG Seed: 42 (pure NumPy + math, no SciPy/pandas)",
        "val_spread_nonmono": (
            "Heads-up: rating spreads are not strictly increasing from AAA to CCC. "
            "Simulation still runs so you can inspect the effect."
        ),
        "val_invalid_matrix": "Transition matrix validation failed: {reason}",
        "val_single_bond_warn": (
            "Single-bond portfolio detected: asset correlation (rho) only affects joint outcomes across "
            "2 or more bonds."
        ),
        "val_notional_error": "All bond notionals must be strictly positive.",
        "val_yield_error": "Discount yield (risk-free + spread) must remain greater than -95%.",
        "val_no_bonds_error": "Please include at least 1 bond in the portfolio.",
        "kpi_notional": "Total Face Value",
        "kpi_mtm": "Current MTM Value (V0)",
        "kpi_el": "Expected Loss (EL)",
        "kpi_var": "Portfolio VaR ({alpha:.1f}%)",
        "kpi_es": "Expected Shortfall ({alpha:.1f}%)",
        "kpi_ul": "Unexpected Loss (VaR - EL)",
        "tab_overview": "Loss Distribution",
        "tab_portfolio": "Portfolio & Revaluation",
        "tab_copula": "Copula & Migrations",
        "tab_corr": "Correlation Sensitivity",
        "tab_verify": "Verification Panel",
        "overview_explainer_title": "How CreditMetrics Works (Plain-Language Guide)",
        "overview_explainer_body": (
            "1. **Correlated Asset Returns**: Each borrower gets a random 1-year asset return "
            "`X_i = sqrt(rho) * M + sqrt(1 - rho) * eps_i`, driven by one shared economy factor (`M`) "
            "and one company-specific shock (`eps_i`).\n"
            "2. **Rating Migration**: Each return `X_i` is mapped onto Gaussian thresholds derived from "
            "the 1-year transition matrix, yielding a new rating (`AAA` to `D`).\n"
            "3. **Mark-to-Market Revaluation**: Surviving bonds receive their Year-1 coupon plus the "
            "present value of remaining cash flows discounted at `r_f + spread(new_rating)`. Defaulted "
            "bonds pay `Recovery * Face`.\n"
            "4. **Portfolio Credit Loss**: For each scenario, loss equals `V1(unchanged rating) - V1(simulated)`. "
            "Upgrades create negative losses (gains); downgrades and defaults create positive losses. "
            "**EL** is the average loss, **VaR** is the loss exceeded only `(1 - alpha)` of the time, and "
            "**ES (CVaR)** is the average loss inside that worst tail."
        ),
        "chart_loss_title": "Simulated 1-Year Portfolio Credit Loss Distribution (rho = {rho:.2f})",
        "chart_loss_xlabel": "Portfolio Credit Loss ($M)",
        "chart_loss_ylabel": "Density",
        "chart_loss_tail_label": "Tail Losses >= VaR",
        "chart_cdf_title": "Empirical Cumulative Loss Distribution (CDF)",
        "chart_cdf_xlabel": "Portfolio Credit Loss ($M)",
        "chart_cdf_ylabel": "Cumulative Probability",
        "legend_el": "EL: ${val:.2f}M",
        "legend_var": "VaR ({alpha:.1f}%): ${val:.2f}M",
        "legend_es": "ES ({alpha:.1f}%): ${val:.2f}M",
        "summary_table_title": "Portfolio Risk Summary",
        "col_metric": "Metric",
        "col_value": "Value",
        "col_pct_notional": "% of Face",
        "col_note": "Plain-Language Meaning",
        "m_total_face": "Total Face Value",
        "m_total_face_note": "Sum of par principals across all bonds in the portfolio.",
        "m_v0": "Initial MTM Value (V0)",
        "m_v0_note": "Present value today discounted at each bond's initial rating yield.",
        "m_v1_base": "No-Migration Horizon Value (V1 base)",
        "m_v1_base_note": "Year-1 value (including Year-1 coupon) if every bond keeps its initial rating.",
        "m_v1_exp": "Expected Horizon Value E[V1]",
        "m_v1_exp_note": "Average simulated Year-1 portfolio value across all migration/default scenarios.",
        "m_el": "Expected Loss (EL)",
        "m_el_note": "Average shortfall vs. unchanged-rating value (V1 base - E[V1]).",
        "m_sd": "Loss Standard Deviation",
        "m_sd_note": "Dispersion of 1-year credit losses around the expected loss.",
        "m_var": "Value-at-Risk (VaR {alpha:.1f}%)",
        "m_var_note": "Loss threshold not exceeded in {alpha:.1f}% of simulated years.",
        "m_ul": "Unexpected Loss (VaR - EL)",
        "m_ul_note": "CreditMetrics economic capital buffer above expected loss.",
        "m_es": "Expected Shortfall (ES {alpha:.1f}%)",
        "m_es_note": "Average credit loss given that loss falls in the worst {tail:.1f}% tail.",
        "m_excess_es": "Excess ES (ES - EL)",
        "m_excess_es_note": "Tail capital buffer above expected loss (coherent risk measure).",
        "m_avg_defaults": "Expected Number of Defaults",
        "m_avg_defaults_note": "Average count of bonds defaulting within 1 year across all scenarios.",
        "m_prob_any_default": "Probability of >= 1 Default",
        "m_prob_any_default_note": "Fraction of simulated years experiencing at least one bond default.",
        "port_header": "Portfolio Holdings & Single-Name Risk Decomposition",
        "port_desc": (
            "Each bond is valued under every possible ending rating state. Tail ES Contribution measures "
            "each bond's average loss inside the portfolio's worst {tail:.1f}% scenarios (Euler allocation), "
            "summing exactly to Portfolio ES."
        ),
        "custom_editor_title": "Custom Portfolio Builder",
        "custom_num_bonds": "Number of Bonds",
        "custom_bond_label": "Bond {idx}",
        "col_bond": "Bond",
        "col_rating": "Init Rating",
        "col_notional_m": "Face ($M)",
        "col_coupon_pct": "Coupon (%)",
        "col_maturity_yr": "Maturity (Yr)",
        "col_v0_m": "V0 ($M)",
        "col_v1_base_m": "V1 Base ($M)",
        "col_el_exact_k": "Exact EL ($k)",
        "col_el_sim_k": "Sim EL ($k)",
        "col_sd_k": "Standalone SD ($k)",
        "col_es_contrib_k": "ES Contrib ($k)",
        "col_pd_pct": "1Y PD (%)",
        "reval_header": "1-Year Forward Revaluation Table Across Rating Scenarios",
        "reval_desc": (
            "Inspect how each bond's value (or credit loss relative to unchanged rating) responds to "
            "upgrades, downgrades, and default."
        ),
        "reval_mode_label": "Display Mode",
        "reval_mode_value": "Horizon Value V1 ($M)",
        "reval_mode_loss": "Credit Loss V1(init) - V1(k) ($M)",
        "chart_contrib_title": "Single-Name Expected Loss vs. Tail ES Contribution",
        "chart_contrib_el": "Exact Expected Loss ($M)",
        "chart_contrib_es": "Portfolio ES Contribution ($M)",
        "chart_contrib_ylabel": "Amount ($M)",
        "copula_header": "One-Factor Gaussian Copula & Transition Thresholds",
        "copula_explainer": (
            "To map a standard normal asset return `X ~ N(0, 1)` into discrete ratings, CreditMetrics "
            "stacks transition probabilities from Default (`D`) upward and applies the inverse normal CDF "
            "`z = Phi^(-1)(cum_prob)`. Because `X_i` is always marginally standard normal regardless of `rho`, "
            "individual bond rating probabilities stay unchanged while joint extreme outcomes cluster together "
            "as `rho` rises."
        ),
        "tm_header": "1-Year Rating Transition Matrix (%)",
        "tm_desc": "Rows represent initial ratings; columns represent ending ratings after 1 year. Every row sums to 100.00%.",
        "thresh_header": "Gaussian Migration Thresholds & Simulated Frequencies",
        "thresh_select_rating": "Inspect Initial Rating",
        "thresh_chart_title": "Standard Normal Thresholds for Initial Rating {rating}",
        "thresh_chart_xlabel": "Standardized Asset Return (X)",
        "thresh_chart_ylabel": "PDF",
        "mig_chart_title": "Simulated vs. Matrix Transition Probabilities ({rating}, n={n_sims:,})",
        "mig_chart_theo": "Transition Matrix (%)",
        "mig_chart_sim": "Simulated MC (%)",
        "mig_chart_ylabel": "Probability (%)",
        "scatter_title": "Joint Asset Returns for First Two Portfolio Bonds (rho = {rho:.2f})",
        "scatter_xlabel": "{b1} Asset Return (Init {r1})",
        "scatter_ylabel": "{b2} Asset Return (Init {r2})",
        "scatter_joint_def": "Joint Default",
        "scatter_single_def": "Single Default",
        "scatter_no_def": "Neither Defaults",
        "scatter_note": (
            "Showing a sample of 3,000 scenarios. Dashed lines mark each bond's default threshold "
            "z_D = Phi^(-1)(PD). Increasing rho tilts the cloud along the 45-degree diagonal, pushing "
            "more points into the lower-left joint-default quadrant."
        ),
        "corr_header": "Asset Correlation Sensitivity (rho Sweep)",
        "corr_explainer": (
            "Asset correlation controls diversification. Because Expected Loss is linear (`E[sum L_i] = sum E[L_i]`), "
            "**EL does not change with rho**. However, higher correlation causes borrowers to downgrade and default "
            "together, dramatically increasing loss volatility, **VaR**, and **Expected Shortfall**."
        ),
        "corr_chart_left_title": "Portfolio Risk Metrics vs. Asset Correlation (rho)",
        "corr_chart_left_xlabel": "Asset Correlation (rho)",
        "corr_chart_left_ylabel": "Portfolio Credit Loss ($M)",
        "corr_chart_right_title": "Loss Distribution Tail Fattening Across rho",
        "corr_chart_right_xlabel": "Portfolio Credit Loss ($M)",
        "corr_chart_right_ylabel": "Density",
        "corr_table_title": "Risk Metrics Across Asset Correlations (Common Random Numbers, Seed 42)",
        "col_rho": "rho",
        "col_el_m": "EL ($M)",
        "col_sd_m": "Std Dev ($M)",
        "col_var_m": "VaR ($M)",
        "col_es_m": "ES ($M)",
        "col_ul_m": "UL = VaR - EL ($M)",
        "corr_single_bond_note": "Add at least 2 bonds to observe how asset correlation affects portfolio tail risk.",
        "verify_header": "Automated Quantitative Verification Panel",
        "verify_intro": (
            "Every check below compares Monte Carlo outputs (seed 42) against exact analytical or structural "
            "CreditMetrics benchmarks, displaying reference values, simulated values, errors, and statistical "
            "tolerances."
        ),
        "verify_all_pass": "All verification checks PASSED within analytical and Monte Carlo tolerances.",
        "verify_some_fail": "One or more verification checks did not pass under the current settings. Inspect details below.",
        "vcol_check": "Verification Check",
        "vcol_ref": "Reference Value",
        "vcol_sim": "Simulated Value",
        "vcol_err": "Error / Diff",
        "vcol_tol": "Tolerance / Criterion",
        "vcol_status": "Status",
        "status_pass": "PASS",
        "status_fail": "FAIL",
        "status_na": "N/A",
        "chk1_name": "1. Migration Frequencies Match Transition Matrix (56 cells)",
        "chk1_detail": "Worst cell: {r_from}->{r_to} (ref {ref:.4%}, sim {sim:.4%})",
        "chk2_name": "2. Single-Name Default Probability Matches Matrix",
        "chk2_detail": "Max PD error across portfolio bonds ({bond}, {rating})",
        "chk3a_name": "3a. Portfolio EL Equals Sum of Exact Single-Name ELs (MC)",
        "chk3a_detail": "Simulated E[L_p] vs. analytical sum_i EL_i",
        "chk3b_name": "3b. Portfolio EL Equals Sum of Simulated Single-Name ELs",
        "chk3b_detail": "Exact numerical additivity check",
        "chk4_name": "4. Correlation -> 0 Recovers Independent-Loss Variance",
        "chk4_detail": "Sample Var(L_p) at rho=0 vs. analytical sum_i Var(L_i) (rel err {rel:.2%})",
        "chk5_name": "5. Portfolio VaR Increases with Asset Correlation",
        "chk5_detail": "Grid rho in {{0.00, 0.15, 0.30, 0.50}}: VaR rises +${uplift:.2f}M (+{pct:.1f}%)",
        "chk5_single_bond": "Requires >= 2 bonds (single bond marginal distribution is invariant to rho)",
        "verify_pd_table_title": "Per-Bond Single-Name Default Probability Verification",
        "vpd_col_bond": "Bond",
        "vpd_col_rating": "Rating",
        "vpd_col_ref": "Matrix PD",
        "vpd_col_sim": "Simulated PD",
        "vpd_col_err": "Abs Error",
        "vpd_col_tol": "MC Tolerance",
        "vpd_col_status": "Status",
        "verify_var_table_title": "VaR Monotonicity Check Across Correlation Grid",
        "verify_notes_title": "Methodology & Tolerance Formulas",
        "verify_notes_body": (
            "- **Migration & PD tolerances**: `4 * sqrt(p*(1-p)/N) + 3/N` (normal 4-sigma band plus small-count "
            "Poisson cushion for ultra-rare transitions).\n"
            "- **EL tolerance**: `4 * SE(EL_hat) = 4 * SD(L_p) / sqrt(N)`.\n"
            "- **Independent variance tolerance (rho = 0)**: `4 * SE(s^2)` computed from the exact analytical "
            "fourth central moment `mu_4(L_p)` of the independent sum `sum_i L_i` via cumulant additivity.\n"
            "- **VaR monotonicity**: Evaluated on `rho in {{0.00, 0.15, 0.30, 0.50}}` with common random numbers "
            "(seed 42); verifies non-decreasing VaR with strictly positive uplift `VaR(0.50) > VaR(0.00)`."
        ),
    },
    "zh": {
        "page_title": "#39 · 投资组合信用风险",
        "app_title": "#39 · 投资组合信用风险",
        "app_subtitle": (
            "使用单因子高斯 Copula 模拟相关的 1 年期信用评级迁移，结合分评级信用利差重估每只债券，"
            "并计算组合预期损失（EL）、在险价值（VaR）与预期亏损（ES）。"
        ),
        "lang_label": "Language / 语言",
        "sidebar_header": "模拟参数设置",
        "preset_label": "债券组合预设",
        "preset_balanced": "均衡企业债组合（12 只债券，AAA–CCC）",
        "preset_ig": "投资级组合（10 只债券，AAA–BBB）",
        "preset_hy": "高收益债组合（10 只债券，BB–CCC）",
        "preset_custom": "自定义债券组合",
        "n_sims_label": "蒙特卡洛模拟情景数",
        "n_sims_help": "使用固定随机种子 42 生成的 1 年期相关路径数量。",
        "rho_label": "资产相关性（rho）",
        "rho_help": (
            "单因子高斯 Copula 中各发行人标准化资产收益率的两两相关系数。"
            "rho 越高，债券同时降级与违约的概率越大。"
        ),
        "alpha_label": "置信水平（alpha）",
        "alpha_help": "用于计算在险价值（VaR）与预期亏损（ES）的尾部置信水平。",
        "rf_label": "无风险利率（%）",
        "rf_help": "用于折现债券未来现金流的平坦年化无风险收益率。",
        "recovery_label": "违约回收率（%）",
        "recovery_help": "当债券迁移至违约状态（D）时，按面值比例可收回的金额占比。",
        "spreads_expander": "分评级信用利差（bps）",
        "spreads_help": "在不同评级状态下重估债券时，加在无风险利率之上的信用利差（基点）。",
        "spread_unit": "bps",
        "seed_badge": "固定随机种子：42（纯 NumPy + math，无 SciPy/pandas 依赖）",
        "val_spread_nonmono": (
            "提示：从 AAA 到 CCC 的信用利差并非严格递增。系统仍会正常运行模拟，便于观察影响。"
        ),
        "val_invalid_matrix": "转移矩阵校验失败：{reason}",
        "val_single_bond_warn": "当前为单只债券组合：资产相关性（rho）仅在包含 2 只及以上债券时影响联合尾部风险。",
        "val_notional_error": "所有债券的面值必须严格大于 0。",
        "val_yield_error": "折现收益率（无风险利率 + 利差）必须大于 -95%。",
        "val_no_bonds_error": "请至少在组合中保留 1 只债券。",
        "kpi_notional": "组合总面值",
        "kpi_mtm": "当前市值（V0）",
        "kpi_el": "预期损失（EL）",
        "kpi_var": "组合 VaR（{alpha:.1f}%）",
        "kpi_es": "预期亏损 ES（{alpha:.1f}%）",
        "kpi_ul": "非预期损失（VaR - EL）",
        "tab_overview": "损失分布",
        "tab_portfolio": "组合与债券重估",
        "tab_copula": "Copula 与评级迁移",
        "tab_corr": "相关性敏感性",
        "tab_verify": "模型验证面板",
        "overview_explainer_title": "CreditMetrics 核心原理（通俗解读）",
        "overview_explainer_body": (
            "1. **相关资产收益**：每家发行人的 1 年期标准化资产收益由共同宏观因子（`M`）和个体冲击（`eps_i`）"
            "共同决定：`X_i = sqrt(rho) * M + sqrt(1 - rho) * eps_i`。\n"
            "2. **信用评级迁移**：利用 1 年期评级转移矩阵反推高斯分位阈值，将连续资产收益 `X_i` 映射为"
            "1 年后的新评级（`AAA` 至 `D`）。\n"
            "3. **分评级重估**：未违约债券在年末获得第 1 年票息，并将剩余现金流按 `r_f + spread(新评级)` "
            "折现；违约债券则按 `回收率 * 面值` 估值。\n"
            "4. **组合信用损失**：定义信用损失为 `V1(评级不变) - V1(模拟情景)`。评级上调带来负损失（收益），"
            "降级和违约带来正损失。**EL** 是平均损失，**VaR** 是仅有 `(1 - alpha)` 概率被超过的损失阈值，"
            "**ES（CVaR）** 是落入最坏尾部时的平均损失。"
        ),
        "chart_loss_title": "1 年期组合信用损失蒙特卡洛分布（rho = {rho:.2f}）",
        "chart_loss_xlabel": "组合信用损失（百万美元）",
        "chart_loss_ylabel": "概率密度",
        "chart_loss_tail_label": "尾部损失 >= VaR",
        "chart_cdf_title": "经验累积损失分布（CDF）",
        "chart_cdf_xlabel": "组合信用损失（百万美元）",
        "chart_cdf_ylabel": "累积概率",
        "legend_el": "EL: ${val:.2f}M",
        "legend_var": "VaR ({alpha:.1f}%): ${val:.2f}M",
        "legend_es": "ES ({alpha:.1f}%): ${val:.2f}M",
        "summary_table_title": "组合风险指标汇总",
        "col_metric": "风险指标",
        "col_value": "数值",
        "col_pct_notional": "占面值比例",
        "col_note": "通俗含义",
        "m_total_face": "组合总面值",
        "m_total_face_note": "组合内所有债券面值本金之和。",
        "m_v0": "初始市值（V0）",
        "m_v0_note": "按各债券初始评级对应收益率折现得到的当前价值。",
        "m_v1_base": "评级不变基准价值（V1 Base）",
        "m_v1_base_note": "假设所有债券 1 年后评级不变时的期末价值（含第 1 年票息）。",
        "m_v1_exp": "预期期末价值 E[V1]",
        "m_v1_exp_note": "考虑所有评级迁移与违约情景后的期末平均组合价值。",
        "m_el": "预期损失（EL）",
        "m_el_note": "相对评级不变基准的平均价值缺口（V1 Base - E[V1]）。",
        "m_sd": "损失标准差",
        "m_sd_note": "1 年期信用损失围绕预期损失的波动幅度。",
        "m_var": "在险价值（VaR {alpha:.1f}%）",
        "m_var_note": "在 {alpha:.1f}% 的模拟年份中不会被超过的信用损失上限。",
        "m_ul": "非预期损失（VaR - EL）",
        "m_ul_note": "高于预期损失的经济资本缓冲（CreditMetrics 资本口径）。",
        "m_es": "预期亏损（ES {alpha:.1f}%）",
        "m_es_note": "当损失落入最坏 {tail:.1f}% 尾部情景时的平均信用损失。",
        "m_excess_es": "超额预期亏损（ES - EL）",
        "m_excess_es_note": "高于预期损失的尾部资本缓冲（满足次可加性的一致性风险度量）。",
        "m_avg_defaults": "预期违约债券数",
        "m_avg_defaults_note": "所有模拟情景中 1 年内发生违约的平均债券数量。",
        "m_prob_any_default": "至少 1 只违约概率",
        "m_prob_any_default_note": "模拟年份中至少出现 1 只债券违约的情景占比。",
        "port_header": "组合持仓与单券风险分解",
        "port_desc": (
            "每只债券都会在 8 种年末评级下进行重估。尾部 ES 贡献（欧拉分解）衡量组合处于最坏 {tail:.1f}% "
            "情景时各债券的平均损失，各券贡献之和严格等于组合 ES。"
        ),
        "custom_editor_title": "自定义组合编辑器",
        "custom_num_bonds": "债券数量",
        "custom_bond_label": "债券 {idx}",
        "col_bond": "债券",
        "col_rating": "初始评级",
        "col_notional_m": "面值 ($M)",
        "col_coupon_pct": "票息 (%)",
        "col_maturity_yr": "期限 (年)",
        "col_v0_m": "V0 ($M)",
        "col_v1_base_m": "V1基准 ($M)",
        "col_el_exact_k": "解析 EL ($k)",
        "col_el_sim_k": "模拟 EL ($k)",
        "col_sd_k": "单券标准差 ($k)",
        "col_es_contrib_k": "ES 贡献 ($k)",
        "col_pd_pct": "1年违约率 (%)",
        "reval_header": "分评级 1 年期末重估矩阵",
        "reval_desc": "查看每只债券在不同年末评级（上调、不变、降级、违约）下的期末价值或信用损失。",
        "reval_mode_label": "展示口径",
        "reval_mode_value": "期末价值 V1（百万美元）",
        "reval_mode_loss": "信用损失 V1(初始) - V1(k)（百万美元）",
        "chart_contrib_title": "单券预期损失 vs. 组合尾部 ES 贡献",
        "chart_contrib_el": "解析预期损失 ($M)",
        "chart_contrib_es": "组合 ES 贡献 ($M)",
        "chart_contrib_ylabel": "金额（百万美元）",
        "copula_header": "单因子高斯 Copula 与评级迁移阈值",
        "copula_explainer": (
            "为了将标准正态资产收益 `X ~ N(0, 1)` 映射到离散信用评级，CreditMetrics 从违约（`D`）向上累加"
            "转移概率，并取标准正态逆累积分布函数 `z = Phi^(-1)(累积概率)` 作为阈值。无论相关性 `rho` 取何值，"
            "单券资产收益的边际分布始终为标准正态，因此单券迁移概率不变，但 `rho` 升高会让联合违约与联合降级显著聚集。"
        ),
        "tm_header": "1 年期评级转移矩阵（%）",
        "tm_desc": "行为初始评级，列为 1 年后的期末评级；每一行概率之和严格等于 100.00%。",
        "thresh_header": "高斯迁移阈值与模拟频率对比",
        "thresh_select_rating": "选择查看的初始评级",
        "thresh_chart_title": "初始评级 {rating} 对应的标准正态迁移阈值区间",
        "thresh_chart_xlabel": "标准化资产收益率（X）",
        "thresh_chart_ylabel": "概率密度",
        "mig_chart_title": "模拟迁移频率 vs. 转移矩阵概率（{rating}，n={n_sims:,}）",
        "mig_chart_theo": "转移矩阵概率（%）",
        "mig_chart_sim": "蒙特卡洛模拟（%）",
        "mig_chart_ylabel": "概率（%）",
        "scatter_title": "组合前两只债券的联合资产收益率散点图（rho = {rho:.2f}）",
        "scatter_xlabel": "{b1} 资产收益率（初始 {r1}）",
        "scatter_ylabel": "{b2} 资产收益率（初始 {r2}）",
        "scatter_joint_def": "联合违约",
        "scatter_single_def": "单一违约",
        "scatter_no_def": "均未违约",
        "scatter_note": (
            "展示前 3,000 条模拟情景。虚线为各债券违约阈值 z_D = Phi^(-1)(PD)。提高 rho 会让散点沿 45 度"
            "对角线收拢，从而将更多样本推入左下角的联合违约区域。"
        ),
        "corr_header": "资产相关性敏感性分析（rho 扫描）",
        "corr_explainer": (
            "资产相关性决定了风险分散效果。由于期望具有线性性（`E[sum L_i] = sum E[L_i]`），**预期损失 EL "
            "不随 rho 变化**；但相关性升高会导致发行人同时降级或违约，使损失波动率、**VaR** 与 **ES** 显著上升。"
        ),
        "corr_chart_left_title": "组合风险指标随资产相关性（rho）的变化",
        "corr_chart_left_xlabel": "资产相关性（rho）",
        "corr_chart_left_ylabel": "组合信用损失（百万美元）",
        "corr_chart_right_title": "不同相关性下损失分布右尾增厚效应",
        "corr_chart_right_xlabel": "组合信用损失（百万美元）",
        "corr_chart_right_ylabel": "概率密度",
        "corr_table_title": "不同资产相关性下的组合风险指标（公共随机数，种子 42）",
        "col_rho": "rho",
        "col_el_m": "EL ($M)",
        "col_sd_m": "标准差 ($M)",
        "col_var_m": "VaR ($M)",
        "col_es_m": "ES ($M)",
        "col_ul_m": "UL = VaR - EL ($M)",
        "corr_single_bond_note": "请至少配置 2 只债券，以观察资产相关性对组合尾部风险的影响。",
        "verify_header": "自动化定量验证面板",
        "verify_intro": (
            "以下每项检验均将蒙特卡洛模拟结果（种子 42）与 CreditMetrics 解析基准或理论结构性质进行对比，"
            "给出参考值、模拟值、误差与统计容差。"
        ),
        "verify_all_pass": "所有验证检验均在解析与蒙特卡洛统计容差范围内通过（PASS）。",
        "verify_some_fail": "当前设置下存在未通过项，请检查下方明细。",
        "vcol_check": "验证项目",
        "vcol_ref": "参考值",
        "vcol_sim": "模拟值",
        "vcol_err": "误差 / 差值",
        "vcol_tol": "容差 / 判据",
        "vcol_status": "状态",
        "status_pass": "PASS",
        "status_fail": "FAIL",
        "status_na": "N/A",
        "chk1_name": "1. 模拟迁移频率与转移矩阵一致（全部 56 格）",
        "chk1_detail": "最大误差单元格：{r_from}->{r_to}（参考 {ref:.4%}，模拟 {sim:.4%}）",
        "chk2_name": "2. 单券违约概率与转移矩阵一致",
        "chk2_detail": "组合内最大违约率误差债券（{bond}，{rating}）",
        "chk3a_name": "3a. 组合 EL 等于单券解析 EL 之和（蒙特卡洛收敛）",
        "chk3a_detail": "模拟 E[L_p] 对比解析 sum_i EL_i",
        "chk3b_name": "3b. 组合 EL 等于单券模拟 EL 之和（样本可加性）",
        "chk3b_detail": "数值线性可加性精确校验",
        "chk4_name": "4. 相关性 -> 0 恢复独立损失方差",
        "chk4_detail": "rho=0 样本方差 Var(L_p) 对比解析 sum_i Var(L_i)（相对误差 {rel:.2%}）",
        "chk5_name": "5. 组合 VaR 随资产相关性递增",
        "chk5_detail": "相关性网格 rho in {{0.00, 0.15, 0.30, 0.50}}：VaR 上升 +${uplift:.2f}M (+{pct:.1f}%)",
        "chk5_single_bond": "需至少 2 只债券（单券边际分布与 rho 无关）",
        "verify_pd_table_title": "逐券违约概率验证明细",
        "vpd_col_bond": "债券",
        "vpd_col_rating": "评级",
        "vpd_col_ref": "矩阵 PD",
        "vpd_col_sim": "模拟 PD",
        "vpd_col_err": "绝对误差",
        "vpd_col_tol": "MC 容差",
        "vpd_col_status": "状态",
        "verify_var_table_title": "相关性网格 VaR 单调性检验明细",
        "verify_notes_title": "验证方法与容差公式说明",
        "verify_notes_body": (
            "- **迁移频率与违约率容差**：`4 * sqrt(p*(1-p)/N) + 3/N`（4 倍二项标准误外加小概率泊松缓冲）。\n"
            "- **预期损失 EL 容差**：`4 * SE(EL_hat) = 4 * SD(L_p) / sqrt(N)`。\n"
            "- **独立损失方差容差（rho = 0）**：基于独立和 `sum_i L_i` 的累计量可加性精确计算四阶中心矩 "
            "`mu_4(L_p)`，进而得到精确样本方差标准误 `4 * SE(s^2)`。\n"
            "- **VaR 单调性**：在 `rho in {{0.00, 0.15, 0.30, 0.50}}` 上使用公共随机数（种子 42）评估，"
            "检验 VaR 非递减且总体严格抬升 `VaR(0.50) > VaR(0.00)`。"
        ),
    },
}


# =============================================================================
# Pure Python / NumPy Math Utilities (No SciPy, No pandas)
# =============================================================================

SQRT_2 = math.sqrt(2.0)
INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)


def norm_ppf(p: float) -> float:
    """
    Inverse standard normal CDF via Acklam's rational approximation plus one
    Newton refinement step for near machine-precision accuracy without SciPy.
    """
    if p <= 0.0:
        return float("-inf")
    if p >= 1.0:
        return float("inf")

    a = (
        -3.969683028665376e01,
        2.209460984245205e02,
        -2.759285104469687e02,
        1.383577518672690e02,
        -3.066479806614716e01,
        2.506628277459239e00,
    )
    b = (
        -5.447609879822406e01,
        1.615858368580409e02,
        -1.556989798598866e02,
        6.680131188771972e01,
        -1.328068155288572e01,
    )
    c = (
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e00,
        -2.549732539343734e00,
        4.374664141464968e00,
        2.938163982698783e00,
    )
    d = (
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e00,
        3.754408661907416e00,
    )

    p_low = 0.02425
    p_high = 1.0 - p_low

    if p < p_low:
        q = math.sqrt(-2.0 * math.log(p))
        num = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5])
        den = ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
        x = num / den
    elif p <= p_high:
        q = p - 0.5
        r = q * q
        num = (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q
        den = (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)
        x = num / den
    else:
        q = math.sqrt(-2.0 * math.log(1.0 - p))
        num = -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5])
        den = ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
        x = num / den

    # Single Newton polish step
    pdf = norm_pdf(x)
    if pdf > 1e-300:
        x = x - (norm_cdf(x) - p) / pdf
    return x


def validate_transition_matrix(matrix: np.ndarray) -> tuple[bool, str]:
    """Check transition matrix shape, probability bounds, row sums, and absorbing default row."""
    if matrix.shape != (8, 8):
        return False, "Shape must be (8, 8)."
    if np.any(matrix < 0.0) or np.any(matrix > 1.0):
        return False, "Entries must lie in [0, 1]."
    row_sums = np.sum(matrix, axis=1)
    if not np.allclose(row_sums, 1.0, atol=1e-9):
        return False, "Row sums must equal 1.0."
    if not np.allclose(matrix[7], np.array([0, 0, 0, 0, 0, 0, 0, 1], dtype=np.float64)):
        return False, "Default row must be absorbing."
    return True, "OK"


def compute_migration_thresholds(matrix: np.ndarray) -> np.ndarray:
    """
    Compute ascending Gaussian thresholds z[r, m] for r in 0..6 (AAA..CCC), m in 0..6.
    m = 0 -> cumulative prob of D (index 7)
    m = 1 -> cumulative prob of D + CCC (indices 7, 6)
    ...
    m = 6 -> cumulative prob of D..AA (1 - P(AAA))
    Mapping a normal draw X via searchsorted(z[r], X, side='left') returns bin m in 0..7,
    which maps to rating index (7 - m) with exact probability matrix[r, 7 - m].
    """
    thresholds = np.empty((7, 7), dtype=np.float64)
    for r in range(7):
        cum = 0.0
        for m in range(7):
            dest_idx = 7 - m
            cum += float(matrix[r, dest_idx])
            if cum <= 0.0:
                thresholds[r, m] = float("-inf")
            elif cum >= 1.0 - 1e-15:
                thresholds[r, m] = float("inf")
            else:
                thresholds[r, m] = norm_ppf(cum)
    return thresholds


# =============================================================================
# Bond Valuation & CreditMetrics Engine
# =============================================================================

def price_bond(face: float, coupon_rate: float, maturity: int, yield_rate: float) -> float:
    """Present value of an annual-coupon fixed-rate bond."""
    if maturity <= 0:
        return face
    coupon = face * coupon_rate
    pv = 0.0
    disc = 1.0 + yield_rate
    for t in range(1, maturity + 1):
        pv += coupon / (disc ** t)
    pv += face / (disc ** maturity)
    return pv


def compute_bond_valuation_tables(
    portfolio: tuple[tuple[str, str, float, float, int], ...],
    rf: float,
    spreads_dec: tuple[float, ...],
    recovery: float,
) -> dict[str, np.ndarray]:
    """
    Compute current values V0, 1-year forward values V1[i, k], and 1-year credit losses
    L[i, k] = V1[i, init_rating] - V1[i, k] for every bond i and ending rating k in 0..7.
    """
    n_bonds = len(portfolio)
    init_idx = np.empty(n_bonds, dtype=np.int64)
    notionals = np.empty(n_bonds, dtype=np.float64)
    v0 = np.empty(n_bonds, dtype=np.float64)
    v1_matrix = np.empty((n_bonds, 8), dtype=np.float64)
    loss_matrix = np.empty((n_bonds, 8), dtype=np.float64)
    v1_base = np.empty(n_bonds, dtype=np.float64)

    for i, (_name, rating, notional, coupon_pct, maturity) in enumerate(portfolio):
        r_idx = RATING_TO_IDX[rating]
        init_idx[i] = r_idx
        notionals[i] = notional
        c_rate = coupon_pct / 100.0
        coupon = notional * c_rate

        y0 = rf + spreads_dec[r_idx]
        v0[i] = price_bond(notional, c_rate, maturity, y0)

        rem_mat = maturity - 1
        for k in range(7):
            y_k = rf + spreads_dec[k]
            if rem_mat <= 0:
                v1_matrix[i, k] = coupon + notional
            else:
                v1_matrix[i, k] = coupon + price_bond(notional, c_rate, rem_mat, y_k)
        v1_matrix[i, 7] = recovery * notional

        v1_base[i] = v1_matrix[i, r_idx]
        loss_matrix[i, :] = v1_base[i] - v1_matrix[i, :]

    return {
        "init_idx": init_idx,
        "notionals": notionals,
        "v0": v0,
        "v1_base": v1_base,
        "v1_matrix": v1_matrix,
        "loss_matrix": loss_matrix,
    }


def compute_analytical_single_name_moments(
    init_idx: np.ndarray,
    loss_matrix: np.ndarray,
    transition_matrix: np.ndarray,
) -> dict[str, np.ndarray | float]:
    """
    Exact analytical single-name EL, variance, and 4th central moment, plus exact
    independent-portfolio variance and 4th central moment via cumulant additivity.
    """
    n_bonds = init_idx.shape[0]
    el_exact = np.empty(n_bonds, dtype=np.float64)
    var_exact = np.empty(n_bonds, dtype=np.float64)
    mu4_exact = np.empty(n_bonds, dtype=np.float64)
    pd_exact = np.empty(n_bonds, dtype=np.float64)

    for i in range(n_bonds):
        probs = transition_matrix[init_idx[i], :]
        losses = loss_matrix[i, :]
        mu = float(np.dot(probs, losses))
        diff = losses - mu
        var = float(np.dot(probs, diff ** 2))
        mu4 = float(np.dot(probs, diff ** 4))
        el_exact[i] = mu
        var_exact[i] = var
        mu4_exact[i] = mu4
        pd_exact[i] = float(probs[7])

    port_el_exact = float(np.sum(el_exact))
    port_var_indep = float(np.sum(var_exact))
    # Cumulant additivity for independent sum: kappa4(sum L_i) = sum (mu4_i - 3 * var_i^2)
    kappa4_indep = float(np.sum(mu4_exact - 3.0 * (var_exact ** 2)))
    port_mu4_indep = kappa4_indep + 3.0 * (port_var_indep ** 2)

    return {
        "el_exact": el_exact,
        "var_exact": var_exact,
        "sd_exact": np.sqrt(np.maximum(var_exact, 0.0)),
        "mu4_exact": mu4_exact,
        "pd_exact": pd_exact,
        "port_el_exact": port_el_exact,
        "port_var_indep": port_var_indep,
        "port_sd_indep": math.sqrt(max(port_var_indep, 0.0)),
        "port_mu4_indep": port_mu4_indep,
    }


def compute_var_es(losses: np.ndarray, alpha: float) -> tuple[float, float, np.ndarray]:
    """
    Compute VaR and Expected Shortfall at confidence alpha using exact order-statistic
    tail averaging so ES >= VaR always holds even with discrete mass points.
    """
    n = losses.shape[0]
    order = np.argsort(losses, kind="mergesort")
    idx = int(math.ceil(alpha * n)) - 1
    idx = min(max(idx, 0), n - 1)
    var_val = float(losses[order[idx]])
    tail_indices = order[idx:]
    es_val = float(np.mean(losses[tail_indices]))
    return var_val, es_val, tail_indices


def simulate_portfolio_from_factors(
    market_factor: np.ndarray,
    idio_factors: np.ndarray,
    rho: float,
    init_idx: np.ndarray,
    thresholds: np.ndarray,
    loss_matrix: np.ndarray,
    alpha: float,
) -> dict[str, np.ndarray | float]:
    """Run one-factor Gaussian copula migration and loss aggregation given pre-drawn factors."""
    n_sims, n_bonds = idio_factors.shape
    sqrt_rho = math.sqrt(rho)
    sqrt_one_minus_rho = math.sqrt(1.0 - rho)
    asset_returns = sqrt_rho * market_factor + sqrt_one_minus_rho * idio_factors

    migrated = np.empty((n_sims, n_bonds), dtype=np.int64)
    bond_losses = np.empty((n_sims, n_bonds), dtype=np.float64)

    for i in range(n_bonds):
        r_i = int(init_idx[i])
        bins = np.searchsorted(thresholds[r_i], asset_returns[:, i], side="left")
        dest = 7 - bins
        migrated[:, i] = dest
        bond_losses[:, i] = loss_matrix[i, dest]

    port_losses = np.sum(bond_losses, axis=1)
    el_sim = float(np.mean(port_losses))
    var_sim_stat = float(np.var(port_losses, ddof=1))
    sd_sim = math.sqrt(max(var_sim_stat, 0.0))
    var_alpha, es_alpha, tail_indices = compute_var_es(port_losses, alpha)

    bond_el_sim = np.mean(bond_losses, axis=0)
    bond_pd_sim = np.mean(migrated == 7, axis=0)
    bond_es_contrib = np.mean(bond_losses[tail_indices, :], axis=0)

    defaults_per_scenario = np.sum(migrated == 7, axis=1)
    avg_defaults = float(np.mean(defaults_per_scenario))
    prob_any_default = float(np.mean(defaults_per_scenario >= 1))

    return {
        "asset_returns": asset_returns,
        "migrated": migrated,
        "bond_losses": bond_losses,
        "port_losses": port_losses,
        "el_sim": el_sim,
        "var_stat": var_sim_stat,
        "sd_sim": sd_sim,
        "var_alpha": var_alpha,
        "es_alpha": es_alpha,
        "bond_el_sim": bond_el_sim,
        "bond_pd_sim": bond_pd_sim,
        "bond_es_contrib": bond_es_contrib,
        "avg_defaults": avg_defaults,
        "prob_any_default": prob_any_default,
    }


@st.cache_data(show_spinner=False)
def run_full_lab_engine(
    portfolio: tuple[tuple[str, str, float, float, int], ...],
    n_sims: int,
    rho: float,
    alpha: float,
    rf: float,
    spreads_dec: tuple[float, ...],
    recovery: float,
) -> dict[str, object]:
    """
    Execute the complete CreditMetrics simulation, correlation sweep, and verification suite
    deterministically using SEED = 42.
    """
    thresholds = compute_migration_thresholds(TRANSITION_MATRIX)
    val_tables = compute_bond_valuation_tables(portfolio, rf, spreads_dec, recovery)
    moments = compute_analytical_single_name_moments(
        val_tables["init_idx"], val_tables["loss_matrix"], TRANSITION_MATRIX
    )

    n_bonds = len(portfolio)

    # 1. Main simulation (seed 42)
    rng_main = np.random.default_rng(SEED)
    market_factor = rng_main.standard_normal((n_sims, 1))
    idio_factors = rng_main.standard_normal((n_sims, n_bonds))

    main_sim = simulate_portfolio_from_factors(
        market_factor=market_factor,
        idio_factors=idio_factors,
        rho=rho,
        init_idx=val_tables["init_idx"],
        thresholds=thresholds,
        loss_matrix=val_tables["loss_matrix"],
        alpha=alpha,
    )

    # 2. Full 7-row transition matrix frequency check (seed 42)
    rng_tm = np.random.default_rng(SEED)
    sim_tm = np.zeros((7, 8), dtype=np.float64)
    for r in range(7):
        z_draws = rng_tm.standard_normal(n_sims)
        bins = np.searchsorted(thresholds[r], z_draws, side="left")
        dest = 7 - bins
        counts = np.bincount(dest, minlength=8)
        sim_tm[r, :] = counts / float(n_sims)

    # 3. Correlation sensitivity sweep (common random numbers from seed 42)
    rho_sweep_grid = (0.00, 0.05, 0.10, 0.15, 0.25, 0.30, 0.40, 0.50, 0.65, 0.80)
    sweep_rows = []
    sweep_losses_sample = {}
    for r_val in rho_sweep_grid:
        res_r = simulate_portfolio_from_factors(
            market_factor=market_factor,
            idio_factors=idio_factors,
            rho=r_val,
            init_idx=val_tables["init_idx"],
            thresholds=thresholds,
            loss_matrix=val_tables["loss_matrix"],
            alpha=alpha,
        )
        sweep_rows.append(
            {
                "rho": r_val,
                "el": res_r["el_sim"],
                "sd": res_r["sd_sim"],
                "var_stat": res_r["var_stat"],
                "var_alpha": res_r["var_alpha"],
                "es_alpha": res_r["es_alpha"],
                "ul": res_r["var_alpha"] - res_r["el_sim"],
            }
        )
        if r_val in (0.00, 0.25, 0.65):
            sweep_losses_sample[r_val] = res_r["port_losses"]

    # 4. Verification metrics
    # Check 1: Simulated migration frequencies vs Transition Matrix (all 7x8 = 56 cells)
    tm_ref = TRANSITION_MATRIX[:7, :]
    tm_abs_err = np.abs(sim_tm - tm_ref)
    tm_tol = 4.0 * np.sqrt(tm_ref * (1.0 - tm_ref) / float(n_sims)) + (3.0 / float(n_sims))
    tm_cell_pass = tm_abs_err <= tm_tol + 1e-12
    worst_tm_flat = int(np.argmax(tm_abs_err))
    worst_r, worst_c = divmod(worst_tm_flat, 8)
    chk1_pass = bool(np.all(tm_cell_pass))

    # Check 2: Single-name default probability vs matrix entry (all portfolio bonds)
    pd_ref = moments["pd_exact"]
    pd_sim = main_sim["bond_pd_sim"]
    pd_err = np.abs(pd_sim - pd_ref)
    pd_tol = 4.0 * np.sqrt(pd_ref * (1.0 - pd_ref) / float(n_sims)) + (3.0 / float(n_sims))
    pd_pass_arr = pd_err <= pd_tol + 1e-12
    worst_pd_idx = int(np.argmax(pd_err))
    chk2_pass = bool(np.all(pd_pass_arr))

    # Check 3a & 3b: Portfolio EL equals sum of single-name ELs
    el_ref_exact = float(moments["port_el_exact"])
    el_sim_port = float(main_sim["el_sim"])
    el_sim_sum = float(np.sum(main_sim["bond_el_sim"]))
    el_err_exact = abs(el_sim_port - el_ref_exact)
    el_tol_exact = 4.0 * float(main_sim["sd_sim"]) / math.sqrt(float(n_sims)) + 1e-9
    chk3a_pass = bool(el_err_exact <= el_tol_exact)

    el_err_add = abs(el_sim_port - el_sim_sum)
    el_tol_add = 1e-9 * max(1.0, abs(el_sim_port))
    chk3b_pass = bool(el_err_add <= el_tol_add)

    # Check 4: Correlation -> 0 recovers independent-loss variance
    rho0_row = sweep_rows[0]  # rho == 0.00
    var_ref_indep = float(moments["port_var_indep"])
    var_sim_rho0 = float(rho0_row["var_stat"])
    var_err_rho0 = abs(var_sim_rho0 - var_ref_indep)
    var_rel_err = var_err_rho0 / var_ref_indep if var_ref_indep > 0.0 else 0.0
    mu4_indep = float(moments["port_mu4_indep"])
    se_var_sq = (
        mu4_indep - ((n_sims - 3.0) / max(n_sims - 1.0, 1.0)) * (var_ref_indep ** 2)
    ) / float(n_sims)
    se_var = math.sqrt(max(se_var_sq, 0.0))
    var_tol_rho0 = 4.0 * se_var + 1e-9
    chk4_pass = bool(var_err_rho0 <= var_tol_rho0)

    # Check 5: VaR increases with asset correlation (rho in {0.00, 0.15, 0.30, 0.50})
    verify_rhos = (0.00, 0.15, 0.30, 0.50)
    rho_to_row = {row["rho"]: row for row in sweep_rows}
    var_grid_rows = [rho_to_row[rv] for rv in verify_rhos]
    var_vals = [row["var_alpha"] for row in var_grid_rows]
    if n_bonds < 2 or var_ref_indep <= 1e-12:
        chk5_status = "NA"
        var_uplift = 0.0
        var_uplift_pct = 0.0
    else:
        non_decreasing = all(var_vals[j + 1] >= var_vals[j] - 1e-9 for j in range(len(var_vals) - 1))
        var_uplift = var_vals[-1] - var_vals[0]
        var_uplift_pct = (100.0 * var_uplift / abs(var_vals[0])) if abs(var_vals[0]) > 1e-9 else 0.0
        chk5_status = "PASS" if (non_decreasing and var_uplift > 0.0) else "FAIL"

    verification = {
        "sim_tm": sim_tm,
        "chk1": {
            "pass": chk1_pass,
            "worst_r": worst_r,
            "worst_c": worst_c,
            "ref": float(tm_ref[worst_r, worst_c]),
            "sim": float(sim_tm[worst_r, worst_c]),
            "err": float(tm_abs_err[worst_r, worst_c]),
            "tol": float(tm_tol[worst_r, worst_c]),
        },
        "chk2": {
            "pass": chk2_pass,
            "worst_idx": worst_pd_idx,
            "ref": float(pd_ref[worst_pd_idx]),
            "sim": float(pd_sim[worst_pd_idx]),
            "err": float(pd_err[worst_pd_idx]),
            "tol": float(pd_tol[worst_pd_idx]),
            "pd_ref": pd_ref,
            "pd_sim": pd_sim,
            "pd_err": pd_err,
            "pd_tol": pd_tol,
            "pd_pass": pd_pass_arr,
        },
        "chk3a": {
            "pass": chk3a_pass,
            "ref": el_ref_exact,
            "sim": el_sim_port,
            "err": el_err_exact,
            "tol": el_tol_exact,
        },
        "chk3b": {
            "pass": chk3b_pass,
            "ref": el_sim_sum,
            "sim": el_sim_port,
            "err": el_err_add,
            "tol": el_tol_add,
        },
        "chk4": {
            "pass": chk4_pass,
            "ref": var_ref_indep,
            "sim": var_sim_rho0,
            "err": var_err_rho0,
            "rel_err": var_rel_err,
            "tol": var_tol_rho0,
        },
        "chk5": {
            "status": chk5_status,
            "rows": var_grid_rows,
            "var_low": var_vals[0],
            "var_high": var_vals[-1],
            "uplift": var_uplift,
            "uplift_pct": var_uplift_pct,
        },
    }

    return {
        "thresholds": thresholds,
        "val_tables": val_tables,
        "moments": moments,
        "main_sim": main_sim,
        "sweep_rows": sweep_rows,
        "sweep_losses_sample": sweep_losses_sample,
        "verification": verification,
    }


# =============================================================================
# Rendering Helpers (Pure Markdown Tables & Matplotlib Styling)
# =============================================================================

def configure_matplotlib_fonts() -> None:
    """Configure fallback fonts so both English and Chinese labels render cleanly."""
    plt.rcParams["font.sans-serif"] = [
        "SimHei",
        "Microsoft YaHei",
        "PingFang SC",
        "Hiragino Sans GB",
        "Noto Sans CJK SC",
        "WenQuanYi Zen Hei",
        "Arial Unicode MS",
        "DejaVu Sans",
    ]
    plt.rcParams["axes.unicode_minus"] = False


def render_md_table(headers: list[str], rows: list[list[str]], align: list[str] | None = None) -> None:
    """Render a clean Markdown table without requiring pandas."""
    if align is None:
        align = ["left"] * len(headers)
    sep_map = {"left": ":---", "right": "---:", "center": ":---:"}
    header_line = "| " + " | ".join(headers) + " |"
    sep_line = "| " + " | ".join(sep_map.get(a, ":---") for a in align) + " |"
    body_lines = ["| " + " | ".join(row) + " |" for row in rows]
    st.markdown("\n".join([header_line, sep_line] + body_lines))


def plot_loss_distribution(
    port_losses: np.ndarray,
    el_val: float,
    var_val: float,
    es_val: float,
    rho: float,
    alpha: float,
    t: dict[str, str],
) -> plt.Figure:
    """Plot histogram of simulated portfolio losses + empirical CDF side-by-side."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.4))
    fig.patch.set_facecolor("white")

    # Left panel: Histogram with shaded tail >= VaR
    p_lo = float(np.quantile(port_losses, 0.001))
    p_hi = float(np.quantile(port_losses, 0.9995))
    if p_hi <= p_lo:
        p_hi = p_lo + 1.0
    bins = np.linspace(p_lo, p_hi, 65)

    counts, edges = np.histogram(port_losses, bins=bins, density=True)
    centers = 0.5 * (edges[:-1] + edges[1:])
    widths = edges[1:] - edges[:-1]

    body_mask = centers < var_val
    tail_mask = ~body_mask

    ax1.bar(
        centers[body_mask],
        counts[body_mask],
        width=widths[body_mask] * 0.92,
        color="#3b82f6",
        alpha=0.72,
        edgecolor="#1d4ed8",
        linewidth=0.4,
    )
    ax1.bar(
        centers[tail_mask],
        counts[tail_mask],
        width=widths[tail_mask] * 0.92,
        color="#ef4444",
        alpha=0.82,
        edgecolor="#991b1b",
        linewidth=0.4,
        label=t["chart_loss_tail_label"],
    )

    ax1.axvline(
        el_val,
        color="#0f766e",
        linestyle="--",
        linewidth=2.0,
        label=t["legend_el"].format(val=el_val),
    )
    ax1.axvline(
        var_val,
        color="#d97706",
        linestyle="-",
        linewidth=2.2,
        label=t["legend_var"].format(alpha=alpha * 100.0, val=var_val),
    )
    ax1.axvline(
        es_val,
        color="#7f1d1d",
        linestyle=":",
        linewidth=2.4,
        label=t["legend_es"].format(alpha=alpha * 100.0, val=es_val),
    )

    ax1.set_title(t["chart_loss_title"].format(rho=rho), fontsize=10.5, fontweight="bold")
    ax1.set_xlabel(t["chart_loss_xlabel"], fontsize=9.5)
    ax1.set_ylabel(t["chart_loss_ylabel"], fontsize=9.5)
    ax1.grid(True, linestyle=":", alpha=0.45)
    ax1.legend(fontsize=8.2, loc="upper right", framealpha=0.92)

    # Right panel: Empirical CDF
    sorted_l = np.sort(port_losses)
    n = sorted_l.shape[0]
    step = max(1, n // 1000)
    x_cdf = sorted_l[::step]
    y_cdf = np.linspace(1.0 / n, 1.0, n)[::step]

    ax2.plot(x_cdf, y_cdf, color="#1d4ed8", linewidth=2.0)
    ax2.axhline(alpha, color="#d97706", linestyle="--", linewidth=1.3, alpha=0.85)
    ax2.axvline(var_val, color="#d97706", linestyle="--", linewidth=1.3, alpha=0.85)
    ax2.scatter([var_val], [alpha], color="#d97706", s=45, zorder=5)
    ax2.set_title(t["chart_cdf_title"], fontsize=10.5, fontweight="bold")
    ax2.set_xlabel(t["chart_cdf_xlabel"], fontsize=9.5)
    ax2.set_ylabel(t["chart_cdf_ylabel"], fontsize=9.5)
    ax2.set_ylim(0.0, 1.02)
    ax2.grid(True, linestyle=":", alpha=0.45)

    fig.tight_layout()
    return fig


def plot_bond_contributions(
    bond_names: list[str],
    el_exact: np.ndarray,
    es_contrib: np.ndarray,
    t: dict[str, str],
) -> plt.Figure:
    """Grouped bar chart comparing single-name exact EL and Euler ES contribution."""
    fig, ax = plt.subplots(figsize=(11.5, 4.2))
    fig.patch.set_facecolor("white")

    x = np.arange(len(bond_names))
    w = 0.38
    ax.bar(x - w / 2.0, el_exact, width=w, color="#0f766e", alpha=0.85, label=t["chart_contrib_el"])
    ax.bar(x + w / 2.0, es_contrib, width=w, color="#dc2626", alpha=0.85, label=t["chart_contrib_es"])

    ax.set_xticks(x)
    ax.set_xticklabels(bond_names, rotation=28, ha="right", fontsize=8.5)
    ax.set_ylabel(t["chart_contrib_ylabel"], fontsize=9.5)
    ax.set_title(t["chart_contrib_title"], fontsize=10.5, fontweight="bold")
    ax.grid(True, axis="y", linestyle=":", alpha=0.45)
    ax.legend(fontsize=8.8)

    fig.tight_layout()
    return fig


def plot_rating_thresholds_and_freq(
    rating_idx: int,
    thresholds: np.ndarray,
    tm_row: np.ndarray,
    sim_row: np.ndarray,
    n_sims: int,
    t: dict[str, str],
) -> plt.Figure:
    """Plot standard normal threshold intervals and simulated vs. theoretical migration bars."""
    rating_name = RATINGS[rating_idx]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.3))
    fig.patch.set_facecolor("white")

    # Left: Standard normal PDF partitioned by migration thresholds
    x_grid = np.linspace(-4.2, 4.2, 600)
    y_grid = INV_SQRT_2PI * np.exp(-0.5 * x_grid * x_grid)
    ax1.plot(x_grid, y_grid, color="#111827", linewidth=1.6)

    # Intervals from D (7) up to AAA (0)
    bounds = [-4.2] + [float(np.clip(z, -4.2, 4.2)) for z in thresholds[rating_idx]] + [4.2]
    for m in range(8):
        dest_idx = 7 - m
        lo, hi = bounds[m], bounds[m + 1]
        if hi - lo > 1e-4 and tm_row[dest_idx] > 0.0:
            mask = (x_grid >= lo) & (x_grid <= hi)
            ax1.fill_between(
                x_grid[mask],
                0.0,
                y_grid[mask],
                color=RATING_COLORS[RATINGS[dest_idx]],
                alpha=0.72,
                label=f"{RATINGS[dest_idx]} ({tm_row[dest_idx] * 100.0:.2f}%)",
            )
        if 0 < m < 7 and -4.15 < bounds[m] < 4.15:
            ax1.axvline(bounds[m], color="#374151", linestyle="--", linewidth=0.8, alpha=0.65)

    ax1.set_title(t["thresh_chart_title"].format(rating=rating_name), fontsize=10.5, fontweight="bold")
    ax1.set_xlabel(t["thresh_chart_xlabel"], fontsize=9.5)
    ax1.set_ylabel(t["thresh_chart_ylabel"], fontsize=9.5)
    ax1.set_xlim(-4.2, 4.2)
    ax1.grid(True, linestyle=":", alpha=0.4)
    ax1.legend(fontsize=7.6, loc="upper right", ncol=2, framealpha=0.92)

    # Right: Simulated vs Matrix migration frequencies
    x_pos = np.arange(8)
    w = 0.38
    ax2.bar(x_pos - w / 2.0, tm_row * 100.0, width=w, color="#2563eb", alpha=0.85, label=t["mig_chart_theo"])
    ax2.bar(x_pos + w / 2.0, sim_row * 100.0, width=w, color="#f59e0b", alpha=0.88, label=t["mig_chart_sim"])
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(RATINGS, fontsize=9.0)
    ax2.set_ylabel(t["mig_chart_ylabel"], fontsize=9.5)
    ax2.set_title(
        t["mig_chart_title"].format(rating=rating_name, n_sims=n_sims),
        fontsize=10.5,
        fontweight="bold",
    )
    ax2.grid(True, axis="y", linestyle=":", alpha=0.45)
    ax2.legend(fontsize=8.5)

    fig.tight_layout()
    return fig


def plot_copula_scatter(
    asset_returns: np.ndarray,
    thresholds: np.ndarray,
    init_idx: np.ndarray,
    bond_names: list[str],
    rho: float,
    t: dict[str, str],
) -> plt.Figure:
    """Scatter plot of simulated correlated asset returns for the first two bonds."""
    n_plot = min(3000, asset_returns.shape[0])
    x1 = asset_returns[:n_plot, 0]
    x2 = asset_returns[:n_plot, 1]
    r1 = int(init_idx[0])
    r2 = int(init_idx[1])
    z1 = float(thresholds[r1, 0])
    z2 = float(thresholds[r2, 0])

    d1 = x1 <= z1
    d2 = x2 <= z2
    both = d1 & d2
    single = d1 ^ d2
    neither = ~(d1 | d2)

    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    fig.patch.set_facecolor("white")

    ax.scatter(x1[neither], x2[neither], s=8, alpha=0.35, color="#3b82f6", label=t["scatter_no_def"])
    if np.any(single):
        ax.scatter(x1[single], x2[single], s=14, alpha=0.75, color="#f59e0b", label=t["scatter_single_def"])
    if np.any(both):
        ax.scatter(x1[both], x2[both], s=26, alpha=0.95, color="#dc2626", label=t["scatter_joint_def"])

    if math.isfinite(z1):
        ax.axvline(z1, color="#dc2626", linestyle="--", linewidth=1.2)
    if math.isfinite(z2):
        ax.axhline(z2, color="#dc2626", linestyle="--", linewidth=1.2)

    ax.set_xlim(-4.2, 4.2)
    ax.set_ylim(-4.2, 4.2)
    ax.set_title(t["scatter_title"].format(rho=rho), fontsize=10.5, fontweight="bold")
    ax.set_xlabel(t["scatter_xlabel"].format(b1=bond_names[0], r1=RATINGS[r1]), fontsize=9.2)
    ax.set_ylabel(t["scatter_ylabel"].format(b2=bond_names[1], r2=RATINGS[r2]), fontsize=9.2)
    ax.grid(True, linestyle=":", alpha=0.45)
    ax.legend(fontsize=8.5, loc="upper left", framealpha=0.92)

    fig.tight_layout()
    return fig


def plot_correlation_sensitivity(
    sweep_rows: list[dict[str, float]],
    sweep_losses_sample: dict[float, np.ndarray],
    alpha: float,
    t: dict[str, str],
) -> plt.Figure:
    """Plot VaR/ES/EL vs rho alongside overlaid loss density curves for low/medium/high rho."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.4))
    fig.patch.set_facecolor("white")

    rhos = [r["rho"] for r in sweep_rows]
    els = [r["el"] for r in sweep_rows]
    vars_ = [r["var_alpha"] for r in sweep_rows]
    ess = [r["es_alpha"] for r in sweep_rows]

    ax1.plot(rhos, ess, marker="s", linewidth=2.1, color="#991b1b", label=f"ES ({alpha * 100.0:.1f}%)")
    ax1.plot(rhos, vars_, marker="o", linewidth=2.1, color="#d97706", label=f"VaR ({alpha * 100.0:.1f}%)")
    ax1.plot(rhos, els, marker="^", linewidth=2.0, linestyle="--", color="#0f766e", label="EL")
    ax1.set_title(t["corr_chart_left_title"], fontsize=10.5, fontweight="bold")
    ax1.set_xlabel(t["corr_chart_left_xlabel"], fontsize=9.5)
    ax1.set_ylabel(t["corr_chart_left_ylabel"], fontsize=9.5)
    ax1.grid(True, linestyle=":", alpha=0.45)
    ax1.legend(fontsize=8.8)

    # Right panel: Overlaid step histograms for rho = 0.00, 0.25, 0.65
    all_sample = np.concatenate(list(sweep_losses_sample.values()))
    lo = float(np.quantile(all_sample, 0.002))
    hi = float(np.quantile(all_sample, 0.998))
    if hi <= lo:
        hi = lo + 1.0
    bins = np.linspace(lo, hi, 60)

    palette = {0.00: "#0f766e", 0.25: "#2563eb", 0.65: "#dc2626"}
    for rv in (0.00, 0.25, 0.65):
        arr = sweep_losses_sample[rv]
        counts, edges = np.histogram(arr, bins=bins, density=True)
        centers = 0.5 * (edges[:-1] + edges[1:])
        ax2.plot(centers, counts, linewidth=2.0, color=palette[rv], label=f"rho = {rv:.2f}")
        ax2.fill_between(centers, 0.0, counts, color=palette[rv], alpha=0.12)

    ax2.set_title(t["corr_chart_right_title"], fontsize=10.5, fontweight="bold")
    ax2.set_xlabel(t["corr_chart_right_xlabel"], fontsize=9.5)
    ax2.set_ylabel(t["corr_chart_right_ylabel"], fontsize=9.5)
    ax2.grid(True, linestyle=":", alpha=0.45)
    ax2.legend(fontsize=8.8)

    fig.tight_layout()
    return fig


# =============================================================================
# Main Streamlit App
# =============================================================================

def main() -> None:
    st.set_page_config(
        page_title="#39 · Portfolio Credit Risk",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    configure_matplotlib_fonts()

    # Sidebar language toggle
    lang_choice = st.sidebar.radio(
        TEXTS["en"]["lang_label"],
        options=("en", "zh"),
        format_func=lambda x: "English" if x == "en" else "中文",
        horizontal=True,
    )
    t = TEXTS[lang_choice]

    st.title(t["app_title"])
    st.caption(t["app_subtitle"])

    # Validate fixed transition matrix
    tm_ok, tm_reason = validate_transition_matrix(TRANSITION_MATRIX)
    if not tm_ok:
        st.error(t["val_invalid_matrix"].format(reason=tm_reason))
        return

    # Sidebar controls
    st.sidebar.header(t["sidebar_header"])

    preset_options = {
        "balanced": t["preset_balanced"],
        "ig": t["preset_ig"],
        "hy": t["preset_hy"],
        "custom": t["preset_custom"],
    }
    preset_key = st.sidebar.selectbox(
        t["preset_label"],
        options=list(preset_options.keys()),
        format_func=lambda k: preset_options[k],
    )

    n_sims = int(
        st.sidebar.slider(
            t["n_sims_label"],
            min_value=2000,
            max_value=60000,
            value=20000,
            step=2000,
            help=t["n_sims_help"],
        )
    )

    rho = float(
        st.sidebar.slider(
            t["rho_label"],
            min_value=0.00,
            max_value=0.90,
            value=0.25,
            step=0.05,
            help=t["rho_help"],
        )
    )

    alpha = float(
        st.sidebar.selectbox(
            t["alpha_label"],
            options=(0.95, 0.975, 0.99, 0.995),
            index=2,
            format_func=lambda a: f"{a * 100.0:.1f}%",
            help=t["alpha_help"],
        )
    )

    rf_pct = float(
        st.sidebar.number_input(
            t["rf_label"],
            min_value=0.0,
            max_value=20.0,
            value=3.5,
            step=0.25,
            help=t["rf_help"],
        )
    )
    rf = rf_pct / 100.0

    recovery_pct = float(
        st.sidebar.slider(
            t["recovery_label"],
            min_value=0.0,
            max_value=90.0,
            value=40.0,
            step=5.0,
            help=t["recovery_help"],
        )
    )
    recovery = recovery_pct / 100.0

    # Rating-specific spreads
    spreads_bps_list = []
    with st.sidebar.expander(t["spreads_expander"], expanded=False):
        st.caption(t["spreads_help"])
        for r_name in NON_DEFAULT_RATINGS:
            sp_val = float(
                st.number_input(
                    f"{r_name} ({t['spread_unit']})",
                    min_value=0.0,
                    max_value=5000.0,
                    value=DEFAULT_SPREADS_BPS[r_name],
                    step=10.0,
                    key=f"spread_{r_name}",
                )
            )
            spreads_bps_list.append(sp_val)

    spreads_dec = tuple(sp / 10000.0 for sp in spreads_bps_list)
    st.sidebar.info(t["seed_badge"])

    # Spread validation warnings
    if any((rf + s) <= -0.95 for s in spreads_dec):
        st.error(t["val_yield_error"])
        return

    if any(spreads_bps_list[j] > spreads_bps_list[j + 1] for j in range(len(spreads_bps_list) - 1)):
        st.warning(t["val_spread_nonmono"])

    # Build portfolio (either preset or custom editor)
    if preset_key != "custom":
        portfolio_list = list(PORTFOLIO_PRESETS[preset_key])
    else:
        with st.expander(t["custom_editor_title"], expanded=True):
            default_custom = PORTFOLIO_PRESETS["balanced"]
            n_custom = int(
                st.slider(
                    t["custom_num_bonds"],
                    min_value=1,
                    max_value=12,
                    value=6,
                    step=1,
                )
            )
            portfolio_list = []
            for i in range(n_custom):
                base_name, base_r, base_n, base_c, base_m = default_custom[i % len(default_custom)]
                c1, c2, c3, c4 = st.columns([1.4, 1.2, 1.2, 1.2])
                with c1:
                    r_pick = st.selectbox(
                        f"{t['custom_bond_label'].format(idx=i + 1)} — {t['col_rating']}",
                        options=NON_DEFAULT_RATINGS,
                        index=NON_DEFAULT_RATINGS.index(base_r),
                        key=f"cust_r_{i}",
                    )
                with c2:
                    n_pick = float(
                        st.number_input(
                            f"{t['col_notional_m']} #{i + 1}",
                            min_value=0.1,
                            max_value=500.0,
                            value=float(base_n),
                            step=1.0,
                            key=f"cust_n_{i}",
                        )
                    )
                with c3:
                    c_pick = float(
                        st.number_input(
                            f"{t['col_coupon_pct']} #{i + 1}",
                            min_value=0.0,
                            max_value=30.0,
                            value=float(base_c),
                            step=0.25,
                            key=f"cust_c_{i}",
                        )
                    )
                with c4:
                    m_pick = int(
                        st.number_input(
                            f"{t['col_maturity_yr']} #{i + 1}",
                            min_value=1,
                            max_value=30,
                            value=int(base_m),
                            step=1,
                            key=f"cust_m_{i}",
                        )
                    )
                portfolio_list.append(
                    (t["custom_bond_label"].format(idx=i + 1), r_pick, n_pick, c_pick, m_pick)
                )

    if len(portfolio_list) == 0:
        st.error(t["val_no_bonds_error"])
        return

    if any(b[2] <= 0.0 for b in portfolio_list):
        st.error(t["val_notional_error"])
        return

    if len(portfolio_list) == 1:
        st.warning(t["val_single_bond_warn"])

    portfolio_tuple = tuple(portfolio_list)

    # Run deterministic CreditMetrics engine
    engine = run_full_lab_engine(
        portfolio=portfolio_tuple,
        n_sims=n_sims,
        rho=rho,
        alpha=alpha,
        rf=rf,
        spreads_dec=spreads_dec,
        recovery=recovery,
    )

    val_tables = engine["val_tables"]
    moments = engine["moments"]
    main_sim = engine["main_sim"]
    thresholds = engine["thresholds"]
    sweep_rows = engine["sweep_rows"]
    sweep_losses_sample = engine["sweep_losses_sample"]
    ver = engine["verification"]

    total_face = float(np.sum(val_tables["notionals"]))
    total_v0 = float(np.sum(val_tables["v0"]))
    total_v1_base = float(np.sum(val_tables["v1_base"]))
    el_sim = float(main_sim["el_sim"])
    sd_sim = float(main_sim["sd_sim"])
    var_alpha = float(main_sim["var_alpha"])
    es_alpha = float(main_sim["es_alpha"])
    ul_alpha = var_alpha - el_sim
    excess_es = es_alpha - el_sim
    exp_v1 = total_v1_base - el_sim

    # Top KPI banner
    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric(t["kpi_notional"], f"${total_face:,.2f}M")
    k2.metric(t["kpi_mtm"], f"${total_v0:,.2f}M")
    k3.metric(t["kpi_el"], f"${el_sim:,.2f}M", f"{100.0 * el_sim / total_face:.2f}%")
    k4.metric(
        t["kpi_var"].format(alpha=alpha * 100.0),
        f"${var_alpha:,.2f}M",
        f"{100.0 * var_alpha / total_face:.2f}%",
    )
    k5.metric(
        t["kpi_es"].format(alpha=alpha * 100.0),
        f"${es_alpha:,.2f}M",
        f"{100.0 * es_alpha / total_face:.2f}%",
    )
    k6.metric(t["kpi_ul"], f"${ul_alpha:,.2f}M", f"{100.0 * ul_alpha / total_face:.2f}%")

    # Main navigation tabs
    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        [
            t["tab_overview"],
            t["tab_portfolio"],
            t["tab_copula"],
            t["tab_corr"],
            t["tab_verify"],
        ]
    )

    # -------------------------------------------------------------------------
    # Tab 1: Overview & Loss Distribution
    # -------------------------------------------------------------------------
    with tab1:
        with st.expander(t["overview_explainer_title"], expanded=True):
            st.markdown(t["overview_explainer_body"])

        fig_loss = plot_loss_distribution(
            port_losses=main_sim["port_losses"],
            el_val=el_sim,
            var_val=var_alpha,
            es_val=es_alpha,
            rho=rho,
            alpha=alpha,
            t=t,
        )
        st.pyplot(fig_loss, width="stretch")
        plt.close(fig_loss)

        st.subheader(t["summary_table_title"])
        pct_tail = (1.0 - alpha) * 100.0
        summary_rows = [
            [t["m_total_face"], f"${total_face:,.2f}M", "100.00%", t["m_total_face_note"]],
            [t["m_v0"], f"${total_v0:,.2f}M", f"{100.0 * total_v0 / total_face:.2f}%", t["m_v0_note"]],
            [
                t["m_v1_base"],
                f"${total_v1_base:,.2f}M",
                f"{100.0 * total_v1_base / total_face:.2f}%",
                t["m_v1_base_note"],
            ],
            [t["m_v1_exp"], f"${exp_v1:,.2f}M", f"{100.0 * exp_v1 / total_face:.2f}%", t["m_v1_exp_note"]],
            [t["m_el"], f"${el_sim:,.3f}M", f"{100.0 * el_sim / total_face:.3f}%", t["m_el_note"]],
            [t["m_sd"], f"${sd_sim:,.3f}M", f"{100.0 * sd_sim / total_face:.3f}%", t["m_sd_note"]],
            [
                t["m_var"].format(alpha=alpha * 100.0),
                f"${var_alpha:,.3f}M",
                f"{100.0 * var_alpha / total_face:.2f}%",
                t["m_var_note"].format(alpha=alpha * 100.0),
            ],
            [t["m_ul"], f"${ul_alpha:,.3f}M", f"{100.0 * ul_alpha / total_face:.2f}%", t["m_ul_note"]],
            [
                t["m_es"].format(alpha=alpha * 100.0),
                f"${es_alpha:,.3f}M",
                f"{100.0 * es_alpha / total_face:.2f}%",
                t["m_es_note"].format(tail=pct_tail),
            ],
            [
                t["m_excess_es"],
                f"${excess_es:,.3f}M",
                f"{100.0 * excess_es / total_face:.2f}%",
                t["m_excess_es_note"],
            ],
            [
                t["m_avg_defaults"],
                f"{main_sim['avg_defaults']:.3f}",
                f"{100.0 * main_sim['avg_defaults'] / len(portfolio_tuple):.2f}%",
                t["m_avg_defaults_note"],
            ],
            [
                t["m_prob_any_default"],
                f"{100.0 * main_sim['prob_any_default']:.2f}%",
                "—",
                t["m_prob_any_default_note"],
            ],
        ]
        render_md_table(
            headers=[t["col_metric"], t["col_value"], t["col_pct_notional"], t["col_note"]],
            rows=summary_rows,
            align=["left", "right", "right", "left"],
        )

    # -------------------------------------------------------------------------
    # Tab 2: Portfolio & Bond Valuation Matrix
    # -------------------------------------------------------------------------
    with tab2:
        st.subheader(t["port_header"])
        st.markdown(t["port_desc"].format(tail=(1.0 - alpha) * 100.0))

        bond_names = [b[0] for b in portfolio_tuple]
        port_rows = []
        for i, (b_name, b_rat, b_face, b_cpn, b_mat) in enumerate(portfolio_tuple):
            port_rows.append(
                [
                    b_name,
                    b_rat,
                    f"{b_face:.2f}",
                    f"{b_cpn:.2f}%",
                    str(b_mat),
                    f"{val_tables['v0'][i]:.3f}",
                    f"{val_tables['v1_base'][i]:.3f}",
                    f"{moments['el_exact'][i] * 1000.0:.1f}",
                    f"{main_sim['bond_el_sim'][i] * 1000.0:.1f}",
                    f"{moments['sd_exact'][i] * 1000.0:.1f}",
                    f"{main_sim['bond_es_contrib'][i] * 1000.0:.1f}",
                    f"{moments['pd_exact'][i] * 100.0:.2f}%",
                ]
            )
        render_md_table(
            headers=[
                t["col_bond"],
                t["col_rating"],
                t["col_notional_m"],
                t["col_coupon_pct"],
                t["col_maturity_yr"],
                t["col_v0_m"],
                t["col_v1_base_m"],
                t["col_el_exact_k"],
                t["col_el_sim_k"],
                t["col_sd_k"],
                t["col_es_contrib_k"],
                t["col_pd_pct"],
            ],
            rows=port_rows,
            align=[
                "left",
                "center",
                "right",
                "right",
                "right",
                "right",
                "right",
                "right",
                "right",
                "right",
                "right",
                "right",
            ],
        )

        st.markdown("---")
        fig_contrib = plot_bond_contributions(
            bond_names=bond_names,
            el_exact=moments["el_exact"],
            es_contrib=main_sim["bond_es_contrib"],
            t=t,
        )
        st.pyplot(fig_contrib, width="stretch")
        plt.close(fig_contrib)

        st.subheader(t["reval_header"])
        st.caption(t["reval_desc"])
        reval_mode = st.radio(
            t["reval_mode_label"],
            options=("value", "loss"),
            format_func=lambda m: t["reval_mode_value"] if m == "value" else t["reval_mode_loss"],
            horizontal=True,
        )
        mat_to_show = val_tables["v1_matrix"] if reval_mode == "value" else val_tables["loss_matrix"]
        reval_rows = []
        for i, (b_name, b_rat, *_rest) in enumerate(portfolio_tuple):
            row = [b_name, b_rat] + [f"{mat_to_show[i, k]:+.3f}" if reval_mode == "loss" else f"{mat_to_show[i, k]:.3f}" for k in range(8)]
            reval_rows.append(row)

        render_md_table(
            headers=[t["col_bond"], t["col_rating"]] + list(RATINGS),
            rows=reval_rows,
            align=["left", "center"] + ["right"] * 8,
        )

    # -------------------------------------------------------------------------
    # Tab 3: Copula & Rating Migrations
    # -------------------------------------------------------------------------
    with tab3:
        st.subheader(t["copula_header"])
        st.markdown(t["copula_explainer"])

        st.subheader(t["thresh_header"])
        sel_rating = st.selectbox(
            t["thresh_select_rating"],
            options=NON_DEFAULT_RATINGS,
            index=3,  # BBB default
        )
        sel_r_idx = RATING_TO_IDX[sel_rating]

        fig_thresh = plot_rating_thresholds_and_freq(
            rating_idx=sel_r_idx,
            thresholds=thresholds,
            tm_row=TRANSITION_MATRIX[sel_r_idx],
            sim_row=ver["sim_tm"][sel_r_idx],
            n_sims=n_sims,
            t=t,
        )
        st.pyplot(fig_thresh, width="stretch")
        plt.close(fig_thresh)

        if len(portfolio_tuple) >= 2:
            st.markdown("---")
            fig_scat = plot_copula_scatter(
                asset_returns=main_sim["asset_returns"],
                thresholds=thresholds,
                init_idx=val_tables["init_idx"],
                bond_names=[b[0] for b in portfolio_tuple],
                rho=rho,
                t=t,
            )
            st.pyplot(fig_scat, width="content")
            plt.close(fig_scat)
            st.caption(t["scatter_note"])

        st.markdown("---")
        st.subheader(t["tm_header"])
        st.caption(t["tm_desc"])
        tm_rows = []
        for r_i, r_label in enumerate(RATINGS):
            tm_rows.append([r_label] + [f"{TRANSITION_MATRIX[r_i, c_i] * 100.0:.2f}%" for c_i in range(8)])
        render_md_table(
            headers=["Init \\ End"] + list(RATINGS),
            rows=tm_rows,
            align=["center"] + ["right"] * 8,
        )

    # -------------------------------------------------------------------------
    # Tab 4: Correlation Sensitivity
    # -------------------------------------------------------------------------
    with tab4:
        st.subheader(t["corr_header"])
        st.markdown(t["corr_explainer"])

        if len(portfolio_tuple) < 2:
            st.info(t["corr_single_bond_note"])
        else:
            fig_corr = plot_correlation_sensitivity(
                sweep_rows=sweep_rows,
                sweep_losses_sample=sweep_losses_sample,
                alpha=alpha,
                t=t,
            )
            st.pyplot(fig_corr, width="stretch")
            plt.close(fig_corr)

            st.subheader(t["corr_table_title"])
            c_rows = [
                [
                    f"{row['rho']:.2f}",
                    f"${row['el']:.3f}M",
                    f"${row['sd']:.3f}M",
                    f"${row['var_alpha']:.3f}M",
                    f"${row['es_alpha']:.3f}M",
                    f"${row['ul']:.3f}M",
                ]
                for row in sweep_rows
            ]
            render_md_table(
                headers=[
                    t["col_rho"],
                    t["col_el_m"],
                    t["col_sd_m"],
                    t["col_var_m"],
                    t["col_es_m"],
                    t["col_ul_m"],
                ],
                rows=c_rows,
                align=["right"] * 6,
            )

    # -------------------------------------------------------------------------
    # Tab 5: Verification Panel
    # -------------------------------------------------------------------------
    with tab5:
        st.subheader(t["verify_header"])
        st.markdown(t["verify_intro"])

        # Round 4 uniform summary panel: slot reserved at the top of this tab,
        # filled at the end once every detailed check below has been computed.
        verification_panel_slot = st.empty()

        c1 = ver["chk1"]
        c2 = ver["chk2"]
        c3a = ver["chk3a"]
        c3b = ver["chk3b"]
        c4 = ver["chk4"]
        c5 = ver["chk5"]

        all_passed = (
            c1["pass"]
            and c2["pass"]
            and c3a["pass"]
            and c3b["pass"]
            and c4["pass"]
            and (c5["status"] in ("PASS", "NA"))
        )
        if all_passed:
            st.success(t["verify_all_pass"])
        else:
            st.error(t["verify_some_fail"])

        def badge(flag: bool | str) -> str:
            if flag is True or flag == "PASS":
                return f"**{t['status_pass']}**"
            if flag == "NA":
                return f"**{t['status_na']}**"
            return f"**{t['status_fail']}**"

        worst_bond_name = portfolio_tuple[c2["worst_idx"]][0]
        worst_bond_rating = portfolio_tuple[c2["worst_idx"]][1]

        if c5["status"] == "NA":
            c5_ref_str = t["chk5_single_bond"]
            c5_sim_str = "—"
            c5_err_str = "—"
            c5_tol_str = "N >= 2"
        else:
            c5_ref_str = f"VaR(0.00)=${c5['var_low']:.3f}M"
            c5_sim_str = f"VaR(0.50)=${c5['var_high']:.3f}M"
            c5_err_str = f"+${c5['uplift']:.3f}M (+{c5['uplift_pct']:.1f}%)"
            c5_tol_str = "Monotonic & > 0"

        verify_rows = [
            [
                f"{t['chk1_name']}<br>{t['chk1_detail'].format(r_from=RATINGS[c1['worst_r']], r_to=RATINGS[c1['worst_c']], ref=c1['ref'], sim=c1['sim'])}",
                f"{c1['ref']:.4%}",
                f"{c1['sim']:.4%}",
                f"{c1['err']:.4%}",
                f"<= {c1['tol']:.4%}",
                badge(c1["pass"]),
            ],
            [
                f"{t['chk2_name']}<br>{t['chk2_detail'].format(bond=worst_bond_name, rating=worst_bond_rating)}",
                f"{c2['ref']:.4%}",
                f"{c2['sim']:.4%}",
                f"{c2['err']:.4%}",
                f"<= {c2['tol']:.4%}",
                badge(c2["pass"]),
            ],
            [
                f"{t['chk3a_name']}<br>{t['chk3a_detail']}",
                f"${c3a['ref']:.4f}M",
                f"${c3a['sim']:.4f}M",
                f"${c3a['err']:.4f}M",
                f"<= ${c3a['tol']:.4f}M",
                badge(c3a["pass"]),
            ],
            [
                f"{t['chk3b_name']}<br>{t['chk3b_detail']}",
                f"${c3b['ref']:.6f}M",
                f"${c3b['sim']:.6f}M",
                f"{c3b['err']:.2e}",
                f"<= {c3b['tol']:.2e}",
                badge(c3b["pass"]),
            ],
            [
                f"{t['chk4_name']}<br>{t['chk4_detail'].format(rel=c4['rel_err'])}",
                f"{c4['ref']:.4f} ($M^2)",
                f"{c4['sim']:.4f} ($M^2)",
                f"{c4['err']:.4f} ({c4['rel_err']:.2%})",
                f"<= {c4['tol']:.4f}",
                badge(c4["pass"]),
            ],
            [
                (
                    f"{t['chk5_name']}<br>{t['chk5_detail'].format(uplift=c5['uplift'], pct=c5['uplift_pct'])}"
                    if c5["status"] != "NA"
                    else f"{t['chk5_name']}<br>{t['chk5_single_bond']}"
                ),
                c5_ref_str,
                c5_sim_str,
                c5_err_str,
                c5_tol_str,
                badge(c5["status"]),
            ],
        ]

        render_md_table(
            headers=[
                t["vcol_check"],
                t["vcol_ref"],
                t["vcol_sim"],
                t["vcol_err"],
                t["vcol_tol"],
                t["vcol_status"],
            ],
            rows=verify_rows,
            align=["left", "right", "right", "right", "right", "center"],
        )

        st.markdown("---")
        col_left, col_right = st.columns([1.4, 1.0])

        with col_left:
            st.subheader(t["verify_pd_table_title"])
            pd_rows = []
            for i, (b_name, b_rat, *_rest) in enumerate(portfolio_tuple):
                pd_rows.append(
                    [
                        b_name,
                        b_rat,
                        f"{c2['pd_ref'][i]:.4%}",
                        f"{c2['pd_sim'][i]:.4%}",
                        f"{c2['pd_err'][i]:.4%}",
                        f"<= {c2['pd_tol'][i]:.4%}",
                        badge(bool(c2["pd_pass"][i])),
                    ]
                )
            render_md_table(
                headers=[
                    t["vpd_col_bond"],
                    t["vpd_col_rating"],
                    t["vpd_col_ref"],
                    t["vpd_col_sim"],
                    t["vpd_col_err"],
                    t["vpd_col_tol"],
                    t["vpd_col_status"],
                ],
                rows=pd_rows,
                align=["left", "center", "right", "right", "right", "right", "center"],
            )

        with col_right:
            st.subheader(t["verify_var_table_title"])
            vgrid_rows = [
                [
                    f"{row['rho']:.2f}",
                    f"${row['el']:.3f}M",
                    f"${row['var_alpha']:.3f}M",
                    f"${row['es_alpha']:.3f}M",
                ]
                for row in c5["rows"]
            ]
            render_md_table(
                headers=[t["col_rho"], t["col_el_m"], t["col_var_m"], t["col_es_m"]],
                rows=vgrid_rows,
                align=["right", "right", "right", "right"],
            )

            with st.expander(t["verify_notes_title"], expanded=True):
                st.markdown(t["verify_notes_body"])

        # --- Round 4 uniform summary panel (rendered in the slot at the top) ---
        with verification_panel_slot.container():
            render_verification_panel(
                [
                    VerificationCheck(
                        name_en=(
                            "Migration frequencies match transition matrix "
                            "(56 cells)"
                        ),
                        name_zh="模拟迁移频率与转移矩阵一致（全部 56 格）",
                        passed=bool(c1["pass"]),
                        expected=f"{c1['ref']:.4%} (worst cell)",
                        actual=f"{c1['sim']:.4%}",
                        tolerance=f"<= {c1['tol']:.4%} (worst cell)",
                        detail_en=(
                            f"worst cell {RATINGS[c1['worst_r']]}->"
                            f"{RATINGS[c1['worst_c']]}, abs err {c1['err']:.4%}; "
                            f"all 56 cells within their 4-SE tolerances"
                        ),
                        detail_zh=(
                            f"最大误差单元格 {RATINGS[c1['worst_r']]}->"
                            f"{RATINGS[c1['worst_c']]}，绝对误差 {c1['err']:.4%}；"
                            f"全部 56 格均在各自 4 倍标准误容差内"
                        ),
                    ),
                    VerificationCheck(
                        name_en=(
                            "Single-name default probabilities match "
                            "transition matrix"
                        ),
                        name_zh="单券违约概率与转移矩阵一致",
                        passed=bool(
                            c2["pass"]
                            and all(bool(x) for x in c2["pd_pass"])
                        ),
                        expected=f"{c2['ref']:.4%} (max-err bond)",
                        actual=f"{c2['sim']:.4%}",
                        tolerance=f"<= {c2['tol']:.4%} (max-err bond)",
                        detail_en=(
                            f"max PD err {c2['err']:.4%} "
                            f"({worst_bond_name}, {worst_bond_rating}); every "
                            f"bond row in the PD table within its tolerance"
                        ),
                        detail_zh=(
                            f"最大违约率误差 {c2['err']:.4%}"
                            f"（{worst_bond_name}，{worst_bond_rating}）；"
                            f"违约率表中每只债券均在各自容差内"
                        ),
                    ),
                    VerificationCheck(
                        name_en="Expected loss additivity exact",
                        name_zh="预期损失可加性精确成立",
                        passed=bool(c3a["pass"] and c3b["pass"]),
                        expected=(
                            f"${c3a['ref']:.4f}M exact sum / "
                            f"${c3b['ref']:.6f}M simulated sum"
                        ),
                        actual=f"${c3a['sim']:.4f}M",
                        tolerance=(
                            f"MC <= ${c3a['tol']:.4f}M; "
                            f"additivity <= {c3b['tol']:.2e}"
                        ),
                        detail_en=(
                            f"MC err vs exact sum ${c3a['err']:.4f}M; sample "
                            f"additivity err {c3b['err']:.2e}"
                        ),
                        detail_zh=(
                            f"相对解析之和的 MC 误差 ${c3a['err']:.4f}M；"
                            f"样本可加性误差 {c3b['err']:.2e}"
                        ),
                    ),
                    VerificationCheck(
                        name_en=(
                            "Zero-correlation limit (ρ = 0) recovers "
                            "independent variance"
                        ),
                        name_zh="零相关极限（ρ = 0）还原独立方差",
                        passed=bool(c4["pass"]),
                        expected=f"{c4['ref']:.4f} ($M^2)",
                        actual=f"{c4['sim']:.4f} ($M^2)",
                        tolerance=f"<= {c4['tol']:.4f} ($M^2)",
                        detail_en=(
                            f"sample Var(L_p) at ρ=0 vs analytical independent "
                            f"variance; rel err {c4['rel_err']:.2%}"
                        ),
                        detail_zh=(
                            f"ρ=0 样本方差 Var(L_p) 对比解析独立方差；"
                            f"相对误差 {c4['rel_err']:.2%}"
                        ),
                    ),
                    VerificationCheck(
                        name_en="Portfolio VaR monotone increasing in ρ",
                        name_zh="组合 VaR 随资产相关性 ρ 单调递增",
                        passed=bool(c5["status"] in ("PASS", "NA")),
                        expected=c5_ref_str,
                        actual=c5_sim_str,
                        tolerance=c5_tol_str,
                        detail_en=(
                            f"status {c5['status']}; VaR grid ρ ∈ "
                            f"{{0.00, 0.15, 0.30, 0.50}}, change {c5_err_str}"
                        ),
                        detail_zh=(
                            f"状态 {c5['status']}；VaR 网格 ρ ∈ "
                            f"{{0.00, 0.15, 0.30, 0.50}}，变化 {c5_err_str}"
                        ),
                    ),
                ],
                lang=lang_choice,
                show_heading=False,
            )


if __name__ == "__main__":
    main()
