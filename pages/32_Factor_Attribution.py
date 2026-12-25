"""
#32 · Factor Attribution
Standalone Streamlit application for synthetic Fama-French three-factor modeling,
OLS parameter recovery, R-squared variance decomposition, per-period return attribution,
and quantitative verification.

Dependencies: Python stdlib (math), streamlit, numpy, matplotlib only.
All randomness uses fixed seed 42 for reproducibility.
"""

import math
import sys
from pathlib import Path
from typing import Any

import matplotlib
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
    'preset_key': NO_DEFAULT,
    'n_periods': NO_DEFAULT,
    'true_alpha_ann': NO_DEFAULT,
    'true_b_mkt': NO_DEFAULT,
    'true_b_smb': NO_DEFAULT,
    'true_b_hml': NO_DEFAULT,
    'true_idio_vol': NO_DEFAULT,
    'mu_mkt': NO_DEFAULT,
    'mu_smb': NO_DEFAULT,
    'mu_hml': NO_DEFAULT,
    'vol_mkt': NO_DEFAULT,
    'vol_smb': NO_DEFAULT,
    'vol_hml': NO_DEFAULT,
    'rho_ms': NO_DEFAULT,
    'rho_mh': NO_DEFAULT,
    'rho_sh': NO_DEFAULT,
    'rf_ann': NO_DEFAULT,
}

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
SEED = 42
PERIODS_PER_YEAR = 12
FACTOR_NAMES = ("MKT", "SMB", "HML")
PARAM_NAMES = ("Alpha", "MKT", "SMB", "HML")
ATTRIBUTION_TOL = 1e-10
R2_IDENTITY_TOL = 1e-10
T_STAT_TRUTH_TOL = 3.0

PRESETS: dict[str, dict[str, float]] = {
    "default": {
        "n_periods": 120,
        "true_alpha_ann": 2.4,
        "true_b_mkt": 1.15,
        "true_b_smb": 0.45,
        "true_b_hml": -0.30,
        "true_idio_vol": 12.0,
    },
    "growth_tech": {
        "n_periods": 120,
        "true_alpha_ann": 4.2,
        "true_b_mkt": 1.35,
        "true_b_smb": -0.20,
        "true_b_hml": -0.75,
        "true_idio_vol": 16.0,
    },
    "small_value": {
        "n_periods": 180,
        "true_alpha_ann": 1.5,
        "true_b_mkt": 0.95,
        "true_b_smb": 0.85,
        "true_b_hml": 0.70,
        "true_idio_vol": 14.0,
    },
    "zero_alpha": {
        "n_periods": 240,
        "true_alpha_ann": 0.0,
        "true_b_mkt": 1.00,
        "true_b_smb": 0.15,
        "true_b_hml": 0.10,
        "true_idio_vol": 8.0,
    },
}

DEFAULT_FACTOR_ENV: dict[str, float] = {
    "mu_mkt": 7.5,
    "mu_smb": 2.0,
    "mu_hml": 3.0,
    "vol_mkt": 16.0,
    "vol_smb": 10.0,
    "vol_hml": 11.0,
    "rho_ms": 0.25,
    "rho_mh": -0.15,
    "rho_sh": -0.10,
    "rf_ann": 3.0,
}

# ---------------------------------------------------------------------------
# Bilingual Translation Dictionaries (Strict 1-to-1 Key Parity)
# ---------------------------------------------------------------------------
TRANSLATIONS: dict[str, dict[str, str]] = {
    "en": {
        "page_title": "#32 · Factor Attribution",
        "app_title": "#32 · Factor Attribution",
        "app_subtitle": (
            "Synthetic Fama-French three-factor return generation, OLS recovery, "
            "variance decomposition, per-period attribution, and automated verification."
        ),
        "lang_label": "Language / 语言",
        "sidebar_header": "Simulation Controls",
        "seed_badge": "Fixed Random Seed: 42 (Reproducible)",
        "preset_label": "Scenario Preset",
        "preset_default": "Balanced Active Stock (Default)",
        "preset_growth_tech": "Growth Tech Tilt",
        "preset_small_value": "Small-Cap Value Tilt",
        "preset_zero_alpha": "Zero-Alpha Closet Indexer",
        "dgp_section": "True Stock Parameters (DGP)",
        "n_periods_label": "Sample Length T (Months)",
        "true_alpha_label": "True Annualized Alpha (%)",
        "true_b_mkt_label": "True Market Beta (MKT)",
        "true_b_smb_label": "True Size Beta (SMB)",
        "true_b_hml_label": "True Value Beta (HML)",
        "true_idio_vol_label": "True Annualized Idiosyncratic Vol (%)",
        "factor_env_expander": "Factor Market Environment (Annualized)",
        "mu_mkt_label": "MKT Mean Return (%)",
        "mu_smb_label": "SMB Mean Return (%)",
        "mu_hml_label": "HML Mean Return (%)",
        "vol_mkt_label": "MKT Volatility (%)",
        "vol_smb_label": "SMB Volatility (%)",
        "vol_hml_label": "HML Volatility (%)",
        "rho_ms_label": "Corr(MKT, SMB)",
        "rho_mh_label": "Corr(MKT, HML)",
        "rho_sh_label": "Corr(SMB, HML)",
        "rf_ann_label": "Annualized Risk-Free Rate (%)",
        "reset_env_btn": "Reset Market Defaults",
        "guide_expander": "Plain-Language Guide: How Factor Attribution Works",
        "guide_body": (
            "**What are we measuring?** A stock's excess return (return above the risk-free rate) "
            "can be broken into two broad pieces: **systematic factor exposure** (what you could get "
            "from broad market styles) and **idiosyncratic return** (stock-specific skill plus noise).\n\n"
            "- **MKT (Market):** Sensitivity to the overall equity market. A beta of 1.15 means the stock "
            "typically moves 1.15% when the market moves 1%.\n"
            "- **SMB (Small Minus Big):** Exposure to small-cap stocks vs. large-cap stocks.\n"
            "- **HML (High Minus Low):** Exposure to value stocks (high book-to-market) vs. growth stocks.\n"
            "- **Alpha (Skill / Unexplained Drift):** Average excess return left over after accounting for "
            "MKT, SMB, and HML. True alpha = 0 means no persistent outperformance beyond factor exposures.\n"
            "- **OLS Recovery & Standard Errors:** Ordinary Least Squares estimates alpha and betas from "
            "noisy historical data. Standard errors quantify estimation uncertainty, which shrinks as the "
            "sample length T grows.\n"
            "- **R-squared Decomposition:** Measures the share of return variance explained by the three "
            "factors together, split cleanly across MKT, SMB, and HML using covariance attribution.\n"
            "- **Per-Period Attribution:** In every single month t, the sum of factor contributions plus "
            "idiosyncratic return (estimated alpha + residual noise) equals total excess return exactly."
        ),
        "val_error_header": "Input Validation Issue",
        "val_err_periods": "Sample length T must be at least 12 months (got {t}).",
        "val_err_vol": "All volatilities must be strictly positive (minimum 0.5%).",
        "val_err_corr_range": "Pairwise correlations must lie strictly between -0.99 and 0.99.",
        "val_err_corr_pd": (
            "The 3x3 factor correlation matrix is not positive definite "
            "(minimum eigenvalue = {min_eig:.4f}). Please adjust the pairwise correlations "
            "so they are mutually consistent."
        ),
        "val_err_singular": (
            "The regression design matrix is nearly singular (condition number = {cond:.2e}). "
            "Increase sample length or factor volatilities."
        ),
        "kpi_alpha": "Est. Annualized Alpha",
        "kpi_alpha_delta": "vs True {val:+.2f}%",
        "kpi_r2": "Model R-squared",
        "kpi_r2_delta": "Adj. R-sq: {val:.2%}",
        "kpi_bmkt": "Est. Market Beta",
        "kpi_bmkt_delta": "vs True {val:.2f}",
        "kpi_attr_err": "Max Attribution Error",
        "kpi_attr_ok": "Closes < 1e-10",
        "kpi_attr_fail": "Exceeds 1e-10",
        "tab_ols": "1. OLS Recovery",
        "tab_r2": "2. R-squared Decomposition",
        "tab_attr": "3. Per-Period Attribution",
        "tab_verify": "4. Verification Panel",
        "ols_intro": (
            "OLS regresses monthly excess stock returns onto an intercept and the three synthetic "
            "Fama-French factors. Below, compare the recovered estimates against the known ground truth."
        ),
        "ols_table_title": "OLS Parameter Estimates vs. Ground Truth",
        "col_param": "Parameter",
        "col_true": "True Value",
        "col_est": "OLS Estimate",
        "col_err": "Error (Est - True)",
        "col_se": "Std. Error",
        "col_ci95": "95% Conf. Interval",
        "col_t0": "t-stat (vs 0)",
        "col_p0": "p-value (vs 0)",
        "col_t_truth": "t-stat (vs Truth)",
        "param_alpha_mo": "Alpha (Monthly, %)",
        "param_alpha_ann": "Alpha (Annualized, %)",
        "param_mkt": "Beta MKT",
        "param_smb": "Beta SMB",
        "param_hml": "Beta HML",
        "ols_diag_note": (
            "**Regression Diagnostics:** Observations T = {t} | Degrees of freedom = {df} | "
            "Residual Vol (Monthly) = {s_mo:.3f}% | Residual Vol (Annualized) = {s_ann:.2f}% "
            "(True = {true_vol:.2f}%) | Condition Number = {cond:.2f}"
        ),
        "ols_chart1_title": "Parameter Recovery with 95% Confidence Intervals",
        "ols_chart2_title": "Model Fit and Residual Distribution",
        "r2_intro": (
            "Because factors can be correlated, total explained variance (R-squared) is decomposed "
            "additively using covariance attribution: each factor's share is Cov(beta_j * F_j, r) / Var(r). "
            "These shares sum exactly to R-squared, and adding idiosyncratic variance share equals 100%."
        ),
        "r2_table_title": "Variance & R-squared Decomposition",
        "col_component": "Component",
        "col_var": "Monthly Var (bp^2)",
        "col_share_total": "Share of Total Var (%)",
        "col_standalone": "Standalone Var Share (%)",
        "col_share_exp": "Share of Explained Var (%)",
        "comp_mkt": "MKT Factor",
        "comp_smb": "SMB Factor",
        "comp_hml": "HML Factor",
        "comp_cov_int": "Cross-Factor Covariance Effect",
        "comp_factors_total": "Total Explained (R-squared)",
        "comp_idio": "Idiosyncratic Residual (1 - R-squared)",
        "comp_total": "Total Excess Return",
        "r2_plain_note": (
            "**Plain-Language Takeaway:** About **{r2_pct:.1f}%** of this stock's month-to-month "
            "ups and downs come from the three broad market factors, while **{idio_pct:.1f}%** "
            "comes from stock-specific noise. Cross-factor correlation contributes **{cov_pct:+.1f}%** "
            "relative to summing standalone factor variances."
        ),
        "attr_intro": (
            "In every period t, total excess return splits cleanly into systematic factor contributions "
            "(MKT + SMB + HML) and idiosyncratic return (estimated Alpha + period Residual). "
            "The accounting identity closes to machine precision every single month."
        ),
        "attr_cum_title": "Cumulative Return Attribution Over Full Sample",
        "attr_summary_title": "Full-Sample Cumulative & Average Monthly Attribution",
        "col_cum_ret": "Cumulative Sum (%)",
        "col_avg_ret": "Mean Monthly (%)",
        "col_ann_ret": "Annualized Mean (%)",
        "row_mkt_c": "MKT Contribution",
        "row_smb_c": "SMB Contribution",
        "row_hml_c": "HML Contribution",
        "row_fac_tot": "Total Factor Contributions",
        "row_alpha_c": "Estimated Alpha",
        "row_res_c": "Idiosyncratic Residual",
        "row_idio_tot": "Total Idiosyncratic (Alpha + Residual)",
        "row_excess_tot": "Total Excess Return (Identity Check)",
        "attr_window_title": "Per-Period Attribution Window (Stacked Bars)",
        "attr_window_slider": "Select Starting Month for 24-Month Window",
        "attr_inspect_title": "Single-Period Attribution Inspector",
        "attr_period_slider": "Inspect Specific Month (t)",
        "attr_period_readout": (
            "**Month {t} Identity:** Factors ({fac:+.3f}%) + Idiosyncratic ({idio:+.3f}%) "
            "= **{recon:+.3f}%** vs. Actual Excess Return **{actual:+.3f}%** "
            "(Abs. Error = `{err:.2e}` | Total Return incl. Rf = {tot:+.3f}%)"
        ),
        "verify_intro": (
            "Automated verification checks confirm statistical recovery against known ground truth, "
            "exact algebraic identities, and asymptotic zero-alpha consistency using fixed seed 42."
        ),
        "verify_all_pass": "ALL 4 VERIFICATION CHECKS PASSED",
        "verify_some_fail": "ONE OR MORE VERIFICATION CHECKS FLAGGED — REVIEW DETAILS BELOW",
        "status_pass": "PASS",
        "status_fail": "FAIL",
        "v1_title": "Check 1 — OLS Parameter Recovery vs. True Values",
        "v1_desc": (
            "Each OLS estimate should stay statistically consistent with its true DGP value "
            "(tolerance: |t-stat vs truth| <= {tol:.1f})."
        ),
        "v2_title": "Check 2 — Per-Period Attribution Identity & OLS Orthogonality",
        "v2_desc": (
            "Factor contributions + idiosyncratic return must equal total excess return every period "
            "within tolerance {tol:.0e}."
        ),
        "v3_title": "Check 3 — R-squared = Explained Variance Share Identity",
        "v3_desc": (
            "All algebraic forms of R-squared (1 - SSE/SST, Var(fitted)/Var(actual), and the sum "
            "of factor covariance shares) must match within tolerance {tol:.0e}."
        ),
        "v4_title": "Check 4 — Alpha Estimate Converges to 0 When True Alpha = 0 (Seed 42)",
        "v4_desc": (
            "Holding your current true betas and idiosyncratic volatility fixed while setting "
            "true alpha = 0, a deterministic seed-42 scaling study tests T in [36, 120, 360, 1200, 6000] "
            "(single growing path + 40-run Monte Carlo RMSE)."
        ),
        "col_check": "Metric / Identity",
        "col_ref": "Reference Value",
        "col_measured": "Measured Value",
        "col_abs_err": "Abs. Error / Metric",
        "col_tol": "Tolerance",
        "col_status": "Status",
        "v2_m1": "Max Per-Period Attribution Error",
        "v2_m2": "Mean Per-Period Attribution Error",
        "v2_m3": "Cumulative Attribution Sum Error",
        "v2_m4": "Max OLS Orthogonality |X'e|/T",
        "v3_m1": "R-sq (1 - SSE/SST) vs Var(fitted)/Var(r)",
        "v3_m2": "Sum of Factor R-sq Shares vs R-sq",
        "v3_m3": "(SSR + SSE) / SST vs 1.0",
        "col_sample_t": "Sample Size T",
        "col_path_alpha": "Single-Path Est. Alpha (Ann, %)",
        "col_path_se": "Single-Path SE (Ann, %)",
        "col_path_t": "|t-stat vs 0|",
        "col_mc_rmse": "40-Run MC RMSE (Ann, %)",
        "col_theo_se": "Theoretical SE (Ann, %)",
        "v4_m1": "Large-Sample (T=6000) |Est. Alpha| vs 3*SE",
        "v4_m2": "Monotonic MC RMSE Reduction (T=36 to T=6000)",
        "v4_m3": "SE Scaling Ratio SE(6000)/SE(36) vs sqrt(36/6000)",
        "v4_chart_title": "Zero-Alpha Convergence Diagnostics (True Alpha = 0, Seed 42)",
        "chart_true": "True",
        "chart_est": "OLS Est. (95% CI)",
        "chart_betas_title": "Factor Betas: True vs. OLS Estimate",
        "chart_alpha_title": "Annualized Alpha (%): True vs. OLS",
        "chart_actual_vs_fit": "Actual vs. Fitted Excess Return (%)",
        "chart_actual_axis": "Actual Excess Return (%)",
        "chart_fitted_axis": "Fitted Excess Return (%)",
        "chart_resid_hist": "Residual Distribution vs. Normal",
        "chart_resid_axis": "Monthly Residual (%)",
        "chart_density_axis": "Density",
        "chart_var_stack_title": "Total Variance Decomposition (Sums to 100%)",
        "chart_var_comp_title": "Standalone vs. Covariance-Adjusted Factor Shares (%)",
        "chart_standalone_lbl": "Standalone Var Share",
        "chart_covadj_lbl": "Covariance-Adjusted R-sq Share",
        "chart_cum_title": "Cumulative Return Attribution (%)",
        "chart_month_axis": "Month (t)",
        "chart_cum_axis": "Cumulative Return (%)",
        "chart_win_title": "Per-Period Attribution Window (Months {s}–{e})",
        "chart_ret_axis": "Monthly Excess Return (%)",
        "chart_wf_title": "Month {t} Return Attribution Bridge (%)",
        "chart_conv_left": "Single-Path Est. Alpha & 95% Funnel (True Alpha = 0)",
        "chart_conv_right": "Monte Carlo RMSE vs. Theoretical 1/sqrt(T) Scaling",
        "chart_t_axis": "Sample Size T (Months, Log Scale)",
        "chart_alpha_ann_axis": "Annualized Alpha (%)",
        "chart_rmse_axis": "Annualized Error / RMSE (%)",
        "chart_factors_lbl": "Factors (MKT+SMB+HML)",
        "chart_idio_lbl": "Idiosyncratic (Alpha+Resid)",
        "chart_total_lbl": "Total Excess Return",
        "chart_alpha_lbl": "Alpha",
        "chart_resid_lbl": "Residual",
    },
    "zh": {
        "page_title": "#32 · 多因子归因分析",
        "app_title": "#32 · 多因子归因分析",
        "app_subtitle": (
            "合成 Fama-French 三因子收益生成、OLS 参数还原、方差与 R 方分解、"
            "逐期收益归因及自动化数值验证。"
        ),
        "lang_label": "Language / 语言",
        "sidebar_header": "模拟参数设置",
        "seed_badge": "固定随机种子：42（结果完全可复现）",
        "preset_label": "预设情景",
        "preset_default": "均衡主动型股票（默认）",
        "preset_growth_tech": "成长科技风格偏向",
        "preset_small_value": "小盘价值风格偏向",
        "preset_zero_alpha": "零超额收益（准指数型）",
        "dgp_section": "真实股票参数（数据生成过程）",
        "n_periods_label": "样本长度 T（月数）",
        "true_alpha_label": "真实年化 Alpha（%）",
        "true_b_mkt_label": "真实市场因子 Beta（MKT）",
        "true_b_smb_label": "真实规模因子 Beta（SMB）",
        "true_b_hml_label": "真实价值因子 Beta（HML）",
        "true_idio_vol_label": "真实年化特质波动率（%）",
        "factor_env_expander": "因子市场环境设置（年化）",
        "mu_mkt_label": "MKT 年化期望收益（%）",
        "mu_smb_label": "SMB 年化期望收益（%）",
        "mu_hml_label": "HML 年化期望收益（%）",
        "vol_mkt_label": "MKT 年化波动率（%）",
        "vol_smb_label": "SMB 年化波动率（%）",
        "vol_hml_label": "HML 年化波动率（%）",
        "rho_ms_label": "相关系数 Corr(MKT, SMB)",
        "rho_mh_label": "相关系数 Corr(MKT, HML)",
        "rho_sh_label": "相关系数 Corr(SMB, HML)",
        "rf_ann_label": "年化无风险利率（%）",
        "reset_env_btn": "重置因子市场默认参数",
        "guide_expander": "通俗说明：什么是因子收益归因？",
        "guide_body": (
            "**我们在拆解什么？** 一只股票的超额收益（高于无风险利率的收益）可以清晰地拆成两部分："
            "**系统性因子暴露**（来自大盘和常见风格）和**特质收益**（个股自身超额能力与随机噪声）。\n\n"
            "- **MKT（市场因子）：** 股票对大盘整体涨跌的敏感度。Beta 为 1.15 意味着大盘涨 1% 时，股票平均涨 1.15%。\n"
            "- **SMB（规模因子，小盘减大盘）：** 衡量股票偏向小市值还是大市值风格。\n"
            "- **HML（价值因子，高账面市值比减低账面市值比）：** 衡量股票偏向价值股还是成长股。\n"
            "- **Alpha（超额收益截距）：** 扣除 MKT、SMB、HML 三个因子贡献后剩下的平均超额收益。真实 Alpha 为 0 表示没有超出因子暴露的持续超额能力。\n"
            "- **OLS 估计与标准误：** 普通最小二乘法从含噪声的历史数据中反推 Alpha 和各因子 Beta；标准误衡量估计的不确定性，样本越长，估计越精确。\n"
            "- **R 方（决定系数）分解：** 衡量股票收益波动中能被三大因子解释的比例，并通过协方差分解精确分配给 MKT、SMB 和 HML。\n"
            "- **逐期收益归因：** 在每一个月份 t 中，三大因子贡献之和加上特质收益（估计 Alpha + 当期残差）严格等于当期总超额收益。"
        ),
        "val_error_header": "输入参数校验提示",
        "val_err_periods": "样本长度 T 至少需要 12 个月（当前为 {t}）。",
        "val_err_vol": "所有波动率参数必须严格大于 0（最低 0.5%）。",
        "val_err_corr_range": "两两相关系数必须严格位于 -0.99 与 0.99 之间。",
        "val_err_corr_pd": (
            "3x3 因子相关系数矩阵非正定（最小特征值 = {min_eig:.4f}）。"
            "请调整各因子两两相关系数，使其在数学上相互兼容。"
        ),
        "val_err_singular": (
            "回归设计矩阵接近奇异（条件数 = {cond:.2e}）。请增大样本长度或因子波动率。"
        ),
        "kpi_alpha": "估计年化 Alpha",
        "kpi_alpha_delta": "真实值 {val:+.2f}%",
        "kpi_r2": "模型 R 方（解释度）",
        "kpi_r2_delta": "调整 R 方：{val:.2%}",
        "kpi_bmkt": "估计市场 Beta",
        "kpi_bmkt_delta": "真实值 {val:.2f}",
        "kpi_attr_err": "最大逐期归因误差",
        "kpi_attr_ok": "闭合误差 < 1e-10",
        "kpi_attr_fail": "超过 1e-10 容差",
        "tab_ols": "1. OLS 参数还原",
        "tab_r2": "2. R 方与方差分解",
        "tab_attr": "3. 逐期收益归因",
        "tab_verify": "4. 验证面板",
        "ols_intro": (
            "使用普通最小二乘法（OLS）将月度股票超额收益对截距项和三大合成因子回归。"
            "下表对比了 OLS 估计结果与已知真实参数。"
        ),
        "ols_table_title": "OLS 参数估计值 vs. 真实参数",
        "col_param": "参数",
        "col_true": "真实值",
        "col_est": "OLS 估计值",
        "col_err": "估计误差 (估计 - 真实)",
        "col_se": "标准误 (SE)",
        "col_ci95": "95% 置信区间",
        "col_t0": "t 统计量 (对比 0)",
        "col_p0": "p 值 (对比 0)",
        "col_t_truth": "t 统计量 (对比真值)",
        "param_alpha_mo": "Alpha（月度，%）",
        "param_alpha_ann": "Alpha（年化，%）",
        "param_mkt": "市场 Beta (MKT)",
        "param_smb": "规模 Beta (SMB)",
        "param_hml": "价值 Beta (HML)",
        "ols_diag_note": (
            "**回归诊断：** 样本量 T = {t} | 自由度 = {df} | "
            "残差月度波动率 = {s_mo:.3f}% | 残差年化波动率 = {s_ann:.2f}% "
            "（真实值 = {true_vol:.2f}%）| 条件数 = {cond:.2f}"
        ),
        "ols_chart1_title": "参数还原与 95% 置信区间",
        "ols_chart2_title": "拟合效果与残差分布诊断",
        "r2_intro": (
            "由于因子之间可能存在相关性，这里采用协方差加性分解（Euler/Pratt 分解）："
            "每个因子的解释方差占比为 Cov(beta_j * F_j, r) / Var(r)。"
            "三大因子占比之和严格等于 R 方，再加上特质方差占比恰好等于 100%。"
        ),
        "r2_table_title": "方差与 R 方分解表",
        "col_component": "组成项",
        "col_var": "月度方差 (bp^2)",
        "col_share_total": "占总方差比例 (%)",
        "col_standalone": "独立方差占比 (%)",
        "col_share_exp": "占已解释方差比例 (%)",
        "comp_mkt": "市场因子 (MKT)",
        "comp_smb": "规模因子 (SMB)",
        "comp_hml": "价值因子 (HML)",
        "comp_cov_int": "因子间协方差交互项",
        "comp_factors_total": "因子总解释部分 (R 方)",
        "comp_idio": "特质残差部分 (1 - R 方)",
        "comp_total": "总超额收益",
        "r2_plain_note": (
            "**通俗解读：** 该股票月度收益波动中，约 **{r2_pct:.1f}%** 来源于三大系统性市场风格因子，"
            "其余 **{idio_pct:.1f}%** 来自个股特有波动。因子间的相关性带来了 **{cov_pct:+.1f}%** "
            "的协方差交互方差占比。"
        ),
        "attr_intro": (
            "在每一个月份 t，股票总超额收益都精确拆分为系统性因子贡献（MKT + SMB + HML）"
            "与特质收益（估计 Alpha + 当期残差噪声）。该恒等式在每一期均精确闭合至机器精度。"
        ),
        "attr_cum_title": "全样本累计收益归因轨迹",
        "attr_summary_title": "全样本累计归因与月均归因汇总",
        "col_cum_ret": "累计收益之和 (%)",
        "col_avg_ret": "月均收益 (%)",
        "col_ann_ret": "年化均值 (%)",
        "row_mkt_c": "MKT 因子贡献",
        "row_smb_c": "SMB 因子贡献",
        "row_hml_c": "HML 因子贡献",
        "row_fac_tot": "系统性因子总贡献",
        "row_alpha_c": "估计 Alpha 贡献",
        "row_res_c": "当期特质残差",
        "row_idio_tot": "特质收益合计 (Alpha + 残差)",
        "row_excess_tot": "总超额收益（恒等式核对）",
        "attr_window_title": "逐期归因窗口堆叠图（连续 24 个月）",
        "attr_window_slider": "选择 24 个月归因窗口起始月份",
        "attr_inspect_title": "单期收益归因检视器",
        "attr_period_slider": "选择要查看的月份 (t)",
        "attr_period_readout": (
            "**第 {t} 月归因恒等式：** 因子贡献（{fac:+.3f}%）+ 特质收益（{idio:+.3f}%）"
            "= **{recon:+.3f}%** vs. 实际超额收益 **{actual:+.3f}%** "
            "（绝对误差 = `{err:.2e}` | 含无风险利率总收益 = {tot:+.3f}%）"
        ),
        "verify_intro": (
            "自动化验证面板对参数统计还原度、逐期归因恒等式、R 方解释方差恒等式，"
            "以及真实 Alpha = 0 时的渐近收敛性进行严格校验（统一使用种子 42）。"
        ),
        "verify_all_pass": "全部 4 项验证测试均通过",
        "verify_some_fail": "部分验证项未达标 — 请查看下方详细诊断",
        "status_pass": "通过",
        "status_fail": "未通过",
        "v1_title": "验证 1 — OLS 参数估计值还原真实参数",
        "v1_desc": (
            "OLS 估计的 Alpha 与各因子 Beta 应在统计容差范围内还原真实值"
            "（判定标准：|对比真值的 t 统计量| <= {tol:.1f}）。"
        ),
        "v2_title": "验证 2 — 逐期归因恒等式与 OLS 正交性",
        "v2_desc": (
            "每一期中「因子贡献 + 特质收益 = 总超额收益」的最大绝对误差必须小于 {tol:.0e}。"
        ),
        "v3_title": "验证 3 — R 方 = 解释方差占比恒等式",
        "v3_desc": (
            "三种等价计算方式（1 - SSE/SST、Var(拟合)/Var(实际)、各因子 R 方占比之和）"
            "之间的误差均必须小于 {tol:.0e}。"
        ),
        "v4_title": "验证 4 — 当真实 Alpha = 0 时，估计 Alpha 随样本增大收敛于 0（种子 42）",
        "v4_desc": (
            "保持当前真实 Beta 与特质波动率不变、将真实 Alpha 设为 0，使用种子 42 在样本量 "
            "T = [36, 120, 360, 1200, 6000] 上检验单路径收敛与 40 次蒙特卡洛 RMSE 缩放。"
        ),
        "col_check": "校验项 / 恒等式",
        "col_ref": "参考基准值",
        "col_measured": "实测计算值",
        "col_abs_err": "绝对误差 / 指标",
        "col_tol": "容差阈值",
        "col_status": "状态",
        "v2_m1": "单期归因最大绝对误差",
        "v2_m2": "单期归因平均绝对误差",
        "v2_m3": "累计归因总和绝对误差",
        "v2_m4": "OLS 残差正交性误差 max|X'e|/T",
        "v3_m1": "R 方 (1 - SSE/SST) vs Var(拟合)/Var(r)",
        "v3_m2": "各因子 R 方占比之和 vs 总 R 方",
        "v3_m3": "(SSR + SSE) / SST vs 1.0",
        "col_sample_t": "样本量 T",
        "col_path_alpha": "单路径估计 Alpha (年化, %)",
        "col_path_se": "单路径标准误 (年化, %)",
        "col_path_t": "|t 统计量 vs 0|",
        "col_mc_rmse": "40次蒙特卡洛 RMSE (年化, %)",
        "col_theo_se": "理论标准误 (年化, %)",
        "v4_m1": "大样本 (T=6000) |估计 Alpha| 落在 3*SE 内",
        "v4_m2": "蒙特卡洛 RMSE 随样本增大单调下降 (T=36 至 6000)",
        "v4_m3": "标准误缩放比 SE(6000)/SE(36) vs sqrt(36/6000)",
        "v4_chart_title": "零 Alpha 渐近收敛诊断（真实 Alpha = 0，种子 42）",
        "chart_true": "真实值",
        "chart_est": "OLS 估计 (95% CI)",
        "chart_betas_title": "因子 Beta：真实值 vs. OLS 估计",
        "chart_alpha_title": "年化 Alpha (%)：真实值 vs. OLS",
        "chart_actual_vs_fit": "实际超额收益 vs. 拟合超额收益 (%)",
        "chart_actual_axis": "实际超额收益 (%)",
        "chart_fitted_axis": "模型拟合收益 (%)",
        "chart_resid_hist": "残差分布 vs. 正态密度",
        "chart_resid_axis": "月度残差 (%)",
        "chart_density_axis": "概率密度",
        "chart_var_stack_title": "总方差分解（合计 100%）",
        "chart_var_comp_title": "独立方差占比 vs. 协方差调整 R 方占比 (%)",
        "chart_standalone_lbl": "独立方差占比",
        "chart_covadj_lbl": "协方差调整 R 方占比",
        "chart_cum_title": "累计收益归因轨迹 (%)",
        "chart_month_axis": "月份 (t)",
        "chart_cum_axis": "累计收益 (%)",
        "chart_win_title": "逐期收益归因（第 {s}–{e} 月）",
        "chart_ret_axis": "月度超额收益 (%)",
        "chart_wf_title": "第 {t} 月收益归因分解桥 (%)",
        "chart_conv_left": "单路径估计 Alpha 与 95% 置信漏斗 (真实 Alpha = 0)",
        "chart_conv_right": "蒙特卡洛 RMSE vs. 理论 1/sqrt(T) 缩放",
        "chart_t_axis": "样本量 T（月数，对数坐标）",
        "chart_alpha_ann_axis": "年化 Alpha (%)",
        "chart_rmse_axis": "年化误差 / RMSE (%)",
        "chart_factors_lbl": "因子合计 (MKT+SMB+HML)",
        "chart_idio_lbl": "特质收益 (Alpha+残差)",
        "chart_total_lbl": "总超额收益",
        "chart_alpha_lbl": "Alpha",
        "chart_resid_lbl": "残差",
    },
}

assert set(TRANSLATIONS["en"].keys()) == set(
    TRANSLATIONS["zh"].keys()
), "Translation dictionaries must have identical key sets."


# ---------------------------------------------------------------------------
# Pure-Math Student-t Distribution Utilities (No SciPy)
# ---------------------------------------------------------------------------
def _betacf(a: float, b: float, x: float) -> float:
    """Lentz's continued fraction for the regularized incomplete beta function."""
    max_iter = 200
    eps = 3.0e-12
    fpmin = 1.0e-300

    qab = a + b
    qap = a + 1.0
    qam = a - 1.0

    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d

    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c

        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break

    return h


def _reg_incomplete_beta(a: float, b: float, x: float) -> float:
    """Regularized incomplete beta function I_x(a, b) in pure Python math."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0

    ln_bt = (
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log(1.0 - x)
    )
    bt = math.exp(ln_bt)
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def student_t_two_sided_p(t_stat: float, df: int) -> float:
    """Exact two-sided Student-t p-value using I_{df/(df+t^2)}(df/2, 1/2)."""
    if df <= 0 or math.isnan(t_stat):
        return 1.0
    if math.isinf(t_stat):
        return 0.0
    t2 = float(t_stat) * float(t_stat)
    x = df / (df + t2)
    p = _reg_incomplete_beta(0.5 * df, 0.5, x)
    return max(0.0, min(1.0, p))


def student_t_critical(df: int, two_sided_alpha: float = 0.05) -> float:
    """Two-sided Student-t critical value via monotonic bisection."""
    if df <= 0:
        return 1.96
    lo = 0.0
    hi = 4.0
    while student_t_two_sided_p(hi, df) > two_sided_alpha:
        hi *= 2.0
        if hi > 1.0e6:
            break
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if student_t_two_sided_p(mid, df) > two_sided_alpha:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


# ---------------------------------------------------------------------------
# Quantitative Core: Validation, Synthetic DGP, OLS, R^2 & Attribution
# ---------------------------------------------------------------------------
def build_corr_matrix(rho_ms: float, rho_mh: float, rho_sh: float) -> np.ndarray:
    """Construct the symmetric 3x3 factor correlation matrix."""
    return np.array(
        [
            [1.0, rho_ms, rho_mh],
            [rho_ms, 1.0, rho_sh],
            [rho_mh, rho_sh, 1.0],
        ],
        dtype=float,
    )


def validate_inputs(
    n_periods: int,
    vols_pct: tuple[float, float, float, float],
    corrs: tuple[float, float, float],
    t: dict[str, str],
) -> tuple[bool, list[str]]:
    """Validate user inputs and return (is_valid, list_of_error_messages)."""
    errors: list[str] = []
    if n_periods < 12:
        errors.append(t["val_err_periods"].format(t=n_periods))
    if any(v < 0.5 for v in vols_pct):
        errors.append(t["val_err_vol"])
    if any(abs(c) >= 0.99 for c in corrs):
        errors.append(t["val_err_corr_range"])

    corr_mat = build_corr_matrix(corrs[0], corrs[1], corrs[2])
    min_eig = float(np.linalg.eigvalsh(corr_mat).min())
    if min_eig <= 1.0e-6:
        errors.append(t["val_err_corr_pd"].format(min_eig=min_eig))

    return (len(errors) == 0), errors


def generate_synthetic_ff3(
    n_periods: int,
    true_alpha_ann_pct: float,
    true_betas: tuple[float, float, float],
    true_idio_vol_ann_pct: float,
    factor_means_ann_pct: tuple[float, float, float],
    factor_vols_ann_pct: tuple[float, float, float],
    factor_corrs: tuple[float, float, float],
    rf_ann_pct: float,
    seed: int = SEED,
) -> dict[str, Any]:
    """Generate synthetic Fama-French 3-factor returns and stock excess returns."""
    rng = np.random.default_rng(seed)

    mu_per = np.array(factor_means_ann_pct, dtype=float) / 100.0 / PERIODS_PER_YEAR
    vol_per = (
        np.array(factor_vols_ann_pct, dtype=float)
        / 100.0
        / math.sqrt(PERIODS_PER_YEAR)
    )
    corr_mat = build_corr_matrix(*factor_corrs)
    cov_per = np.outer(vol_per, vol_per) * corr_mat
    chol_l = np.linalg.cholesky(cov_per)

    z_factors = rng.standard_normal((n_periods, 3))
    factors = mu_per + z_factors @ chol_l.T

    alpha_per = (true_alpha_ann_pct / 100.0) / PERIODS_PER_YEAR
    betas_vec = np.array(true_betas, dtype=float)
    idio_vol_per = (true_idio_vol_ann_pct / 100.0) / math.sqrt(PERIODS_PER_YEAR)
    eps = idio_vol_per * rng.standard_normal(n_periods)

    r_excess = alpha_per + factors @ betas_vec + eps
    rf_per = (rf_ann_pct / 100.0) / PERIODS_PER_YEAR
    r_total = r_excess + rf_per

    true_theta = np.array([alpha_per, betas_vec[0], betas_vec[1], betas_vec[2]], dtype=float)

    return {
        "periods": np.arange(1, n_periods + 1, dtype=int),
        "factors": factors,
        "r_excess": r_excess,
        "r_total": r_total,
        "rf_per": rf_per,
        "eps": eps,
        "true_theta": true_theta,
        "true_alpha_ann": true_alpha_ann_pct / 100.0,
        "true_idio_vol_per": idio_vol_per,
        "true_idio_vol_ann": true_idio_vol_ann_pct / 100.0,
        "cov_per": cov_per,
    }


def fit_ols_ff3(
    factors: np.ndarray,
    r_excess: np.ndarray,
    true_theta: np.ndarray,
) -> dict[str, Any]:
    """Fit OLS via QR decomposition and compute SEs, CIs, t-stats, p-values, and diagnostics."""
    n_obs = factors.shape[0]
    k_params = 4
    df = n_obs - k_params

    x_mat = np.column_stack([np.ones(n_obs, dtype=float), factors])
    q_mat, r_mat = np.linalg.qr(x_mat, mode="reduced")
    cond_num = float(np.linalg.cond(r_mat))

    theta_hat = np.linalg.solve(r_mat, q_mat.T @ r_excess)
    fitted = x_mat @ theta_hat
    residuals = r_excess - fitted

    sse = float(np.dot(residuals, residuals))
    r_mean = float(np.mean(r_excess))
    sst = float(np.sum((r_excess - r_mean) ** 2))
    ssr = float(np.sum((fitted - r_mean) ** 2))

    s2 = sse / df
    s_resid = math.sqrt(max(0.0, s2))

    r_inv = np.linalg.solve(r_mat, np.eye(k_params, dtype=float))
    xtx_inv = r_inv @ r_inv.T
    cov_theta = s2 * xtx_inv
    se = np.sqrt(np.maximum(0.0, np.diag(cov_theta)))

    t_crit_95 = student_t_critical(df, two_sided_alpha=0.05)
    ci_low = theta_hat - t_crit_95 * se
    ci_high = theta_hat + t_crit_95 * se

    t_vs_zero = np.where(se > 0.0, theta_hat / se, 0.0)
    p_vs_zero = np.array([student_t_two_sided_p(val, df) for val in t_vs_zero], dtype=float)
    errors_vs_truth = theta_hat - true_theta
    t_vs_truth = np.where(se > 0.0, errors_vs_truth / se, 0.0)

    r2_sse = 1.0 - (sse / sst) if sst > 0.0 else 0.0
    adj_r2 = 1.0 - (1.0 - r2_sse) * ((n_obs - 1) / df) if sst > 0.0 else 0.0

    orthog_err = float(np.max(np.abs(x_mat.T @ residuals)) / n_obs)

    return {
        "n_obs": n_obs,
        "df": df,
        "cond_num": cond_num,
        "theta_hat": theta_hat,
        "se": se,
        "t_crit_95": t_crit_95,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "t_vs_zero": t_vs_zero,
        "p_vs_zero": p_vs_zero,
        "errors_vs_truth": errors_vs_truth,
        "t_vs_truth": t_vs_truth,
        "fitted": fitted,
        "residuals": residuals,
        "sst": sst,
        "ssr": ssr,
        "sse": sse,
        "s_resid": s_resid,
        "r2": r2_sse,
        "adj_r2": adj_r2,
        "orthog_err": orthog_err,
    }


def compute_r2_decomposition(
    factors: np.ndarray,
    r_excess: np.ndarray,
    ols: dict[str, Any],
) -> dict[str, Any]:
    """Compute covariance-based (Euler/Pratt) R-squared and variance decomposition."""
    betas = ols["theta_hat"][1:]
    fitted = ols["fitted"]
    residuals = ols["residuals"]

    var_total = float(np.var(r_excess, ddof=1))
    var_fitted = float(np.var(fitted, ddof=1))
    var_resid = float(np.var(residuals, ddof=1))

    contribs = factors * betas[np.newaxis, :]
    cov_shares = np.zeros(3, dtype=float)
    standalone_shares = np.zeros(3, dtype=float)
    cov_vars = np.zeros(3, dtype=float)

    for j in range(3):
        cov_jr = float(np.cov(contribs[:, j], r_excess, ddof=1)[0, 1])
        var_j = float(np.var(contribs[:, j], ddof=1))
        cov_vars[j] = cov_jr
        cov_shares[j] = cov_jr / var_total if var_total > 0.0 else 0.0
        standalone_shares[j] = var_j / var_total if var_total > 0.0 else 0.0

    r2_var_ratio = var_fitted / var_total if var_total > 0.0 else 0.0
    r2_sum_factors = float(np.sum(cov_shares))
    cov_interaction_share = r2_var_ratio - float(np.sum(standalone_shares))
    idio_var_share = var_resid / var_total if var_total > 0.0 else 0.0

    err_r2_vs_var = abs(ols["r2"] - r2_var_ratio)
    err_sum_vs_r2 = abs(r2_sum_factors - ols["r2"])
    err_ss_identity = abs((ols["ssr"] + ols["sse"]) / ols["sst"] - 1.0) if ols["sst"] > 0 else 0.0

    return {
        "var_total": var_total,
        "var_fitted": var_fitted,
        "var_resid": var_resid,
        "cov_vars": cov_vars,
        "cov_shares": cov_shares,
        "standalone_shares": standalone_shares,
        "cov_interaction_share": cov_interaction_share,
        "cov_interaction_var": cov_interaction_share * var_total,
        "idio_var_share": idio_var_share,
        "r2_var_ratio": r2_var_ratio,
        "r2_sum_factors": r2_sum_factors,
        "err_r2_vs_var": err_r2_vs_var,
        "err_sum_vs_r2": err_sum_vs_r2,
        "err_ss_identity": err_ss_identity,
    }


def compute_attribution(
    factors: np.ndarray,
    r_excess: np.ndarray,
    ols: dict[str, Any],
) -> dict[str, Any]:
    """Compute per-period factor + idiosyncratic attribution and verify exact closure."""
    n_obs = factors.shape[0]
    alpha_hat = float(ols["theta_hat"][0])
    betas_hat = ols["theta_hat"][1:]
    residuals = ols["residuals"]

    c_mkt = betas_hat[0] * factors[:, 0]
    c_smb = betas_hat[1] * factors[:, 1]
    c_hml = betas_hat[2] * factors[:, 2]
    c_factors = c_mkt + c_smb + c_hml
    c_alpha = np.full(n_obs, alpha_hat, dtype=float)
    c_resid = residuals
    c_idio = c_alpha + c_resid

    reconstructed = c_factors + c_idio
    period_errors = reconstructed - r_excess
    abs_errors = np.abs(period_errors)

    max_abs_err = float(np.max(abs_errors))
    mean_abs_err = float(np.mean(abs_errors))
    cum_sum_err = float(abs(np.sum(reconstructed) - np.sum(r_excess)))

    return {
        "c_mkt": c_mkt,
        "c_smb": c_smb,
        "c_hml": c_hml,
        "c_factors": c_factors,
        "c_alpha": c_alpha,
        "c_resid": c_resid,
        "c_idio": c_idio,
        "reconstructed": reconstructed,
        "period_errors": period_errors,
        "max_abs_err": max_abs_err,
        "mean_abs_err": mean_abs_err,
        "cum_sum_err": cum_sum_err,
        "cum_excess": np.cumsum(r_excess),
        "cum_mkt": np.cumsum(c_mkt),
        "cum_smb": np.cumsum(c_smb),
        "cum_hml": np.cumsum(c_hml),
        "cum_factors": np.cumsum(c_factors),
        "cum_alpha": np.cumsum(c_alpha),
        "cum_resid": np.cumsum(c_resid),
        "cum_idio": np.cumsum(c_idio),
    }


def run_zero_alpha_convergence(
    true_betas: tuple[float, float, float],
    true_idio_vol_ann_pct: float,
    factor_means_ann_pct: tuple[float, float, float],
    factor_vols_ann_pct: tuple[float, float, float],
    factor_corrs: tuple[float, float, float],
    seed: int = SEED,
) -> dict[str, Any]:
    """
    Verify that OLS alpha -> 0 when true alpha = 0 as sample size grows.
    Uses fixed seed 42 for both a nested growing path and a 40-run Monte Carlo study.
    """
    sample_sizes = [36, 120, 360, 1200, 6000]
    mc_runs = 40
    max_t = max(sample_sizes)

    rng = np.random.default_rng(seed)

    mu_per = np.array(factor_means_ann_pct, dtype=float) / 100.0 / PERIODS_PER_YEAR
    vol_per = (
        np.array(factor_vols_ann_pct, dtype=float)
        / 100.0
        / math.sqrt(PERIODS_PER_YEAR)
    )
    corr_mat = build_corr_matrix(*factor_corrs)
    cov_per = np.outer(vol_per, vol_per) * corr_mat
    chol_l = np.linalg.cholesky(cov_per)

    betas_vec = np.array(true_betas, dtype=float)
    idio_vol_per = (true_idio_vol_ann_pct / 100.0) / math.sqrt(PERIODS_PER_YEAR)

    # Theoretical asymptotic SE of alpha: sigma_eps * sqrt((1 + mu' Sigma^-1 mu) / T)
    cov_inv_mu = np.linalg.solve(cov_per, mu_per)
    sharpe_sq = float(np.dot(mu_per, cov_inv_mu))
    se_factor = idio_vol_per * math.sqrt(1.0 + sharpe_sq)

    # 1. Single nested path of length max_t
    z_path = rng.standard_normal((max_t, 3))
    f_path = mu_per + z_path @ chol_l.T
    eps_path = idio_vol_per * rng.standard_normal(max_t)
    r_path = f_path @ betas_vec + eps_path

    true_theta_zero = np.array([0.0, betas_vec[0], betas_vec[1], betas_vec[2]], dtype=float)

    path_alphas_ann: list[float] = []
    path_ses_ann: list[float] = []
    path_abs_t: list[float] = []
    theo_ses_ann: list[float] = []
    mc_rmse_ann: list[float] = []

    for t_len in sample_sizes:
        ols_t = fit_ols_ff3(f_path[:t_len], r_path[:t_len], true_theta_zero)
        alpha_ann = float(ols_t["theta_hat"][0]) * PERIODS_PER_YEAR
        se_ann = float(ols_t["se"][0]) * PERIODS_PER_YEAR
        t_abs = abs(float(ols_t["t_vs_truth"][0]))
        theo_se = (se_factor / math.sqrt(t_len)) * PERIODS_PER_YEAR

        path_alphas_ann.append(alpha_ann)
        path_ses_ann.append(se_ann)
        path_abs_t.append(t_abs)
        theo_ses_ann.append(theo_se)

        # 2. 40-run Monte Carlo at this sample size
        sq_errs = np.zeros(mc_runs, dtype=float)
        for m in range(mc_runs):
            z_mc = rng.standard_normal((t_len, 3))
            f_mc = mu_per + z_mc @ chol_l.T
            r_mc = f_mc @ betas_vec + idio_vol_per * rng.standard_normal(t_len)
            x_mc = np.column_stack([np.ones(t_len, dtype=float), f_mc])
            q_mc, r_qr = np.linalg.qr(x_mc, mode="reduced")
            th_mc = np.linalg.solve(r_qr, q_mc.T @ r_mc)
            sq_errs[m] = (float(th_mc[0]) * PERIODS_PER_YEAR) ** 2
        mc_rmse_ann.append(float(math.sqrt(np.mean(sq_errs))))

    large_t_within_3se = abs(path_alphas_ann[-1]) <= T_STAT_TRUTH_TOL * path_ses_ann[-1]
    mc_monotonic = all(
        mc_rmse_ann[i + 1] < mc_rmse_ann[i] for i in range(len(mc_rmse_ann) - 1)
    )
    se_ratio_measured = path_ses_ann[-1] / path_ses_ann[0] if path_ses_ann[0] > 0 else 0.0
    se_ratio_theory = math.sqrt(sample_sizes[0] / sample_sizes[-1])
    se_ratio_err = abs(se_ratio_measured - se_ratio_theory)
    se_ratio_ok = se_ratio_err < 0.03

    return {
        "sample_sizes": sample_sizes,
        "path_alphas_ann": path_alphas_ann,
        "path_ses_ann": path_ses_ann,
        "path_abs_t": path_abs_t,
        "theo_ses_ann": theo_ses_ann,
        "mc_rmse_ann": mc_rmse_ann,
        "large_t_within_3se": large_t_within_3se,
        "mc_monotonic": mc_monotonic,
        "se_ratio_measured": se_ratio_measured,
        "se_ratio_theory": se_ratio_theory,
        "se_ratio_err": se_ratio_err,
        "se_ratio_ok": se_ratio_ok,
        "all_pass": bool(large_t_within_3se and mc_monotonic and se_ratio_ok),
    }


# ---------------------------------------------------------------------------
# UI & Matplotlib Formatting Helpers
# ---------------------------------------------------------------------------
def configure_matplotlib_fonts(lang: str) -> dict[str, str]:
    """
    Configure matplotlib fonts cleanly. Uses a CJK font if available when lang=='zh';
    otherwise falls back gracefully to English chart labels so no tofu boxes appear.
    """
    matplotlib.rcParams["axes.unicode_minus"] = False
    if lang != "zh":
        matplotlib.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Helvetica"]
        return TRANSLATIONS["en"]

    cjk_candidates = [
        "PingFang SC",
        "Hiragino Sans GB",
        "Microsoft YaHei",
        "SimHei",
        "Noto Sans CJK SC",
        "Noto Sans SC",
        "WenQuanYi Micro Hei",
        "Source Han Sans SC",
        "Arial Unicode MS",
    ]
    available = {f.name for f in fm.fontManager.ttflist}
    matched = [name for name in cjk_candidates if name in available]
    if matched:
        matplotlib.rcParams["font.sans-serif"] = matched + ["DejaVu Sans"]
        return TRANSLATIONS["zh"]

    matplotlib.rcParams["font.sans-serif"] = ["DejaVu Sans"]
    return TRANSLATIONS["en"]


def build_markdown_table(
    headers: list[str],
    rows: list[list[str]],
    alignments: list[str],
) -> str:
    """Render a clean Markdown table without requiring pandas."""
    align_map = {"l": ":---", "r": "---:", "c": ":---:"}
    sep_row = [align_map.get(a, "---") for a in alignments]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(sep_row) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Matplotlib Charts
# ---------------------------------------------------------------------------
def plot_parameter_recovery(
    ols: dict[str, Any],
    true_theta: np.ndarray,
    ct: dict[str, str],
) -> plt.Figure:
    """Grouped comparison of true vs estimated betas and annualized alpha with 95% CIs."""
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(10.5, 4.0), gridspec_kw={"width_ratios": [2.2, 1.0]}
    )

    # Panel 1: Betas
    idx = np.arange(3)
    width = 0.34
    true_b = true_theta[1:]
    est_b = ols["theta_hat"][1:]
    err_b = ols["t_crit_95"] * ols["se"][1:]

    ax1.bar(idx - width / 2, true_b, width, label=ct["chart_true"], color="#4C78A8", alpha=0.9)
    ax1.bar(
        idx + width / 2,
        est_b,
        width,
        yerr=err_b,
        capsize=5,
        label=ct["chart_est"],
        color="#F58518",
        alpha=0.9,
        error_kw={"ecolor": "#222222", "lw": 1.4},
    )
    ax1.axhline(0.0, color="#666666", lw=0.9, ls="--")
    ax1.set_xticks(idx)
    ax1.set_xticklabels(FACTOR_NAMES, fontsize=10)
    ax1.set_title(ct["chart_betas_title"], fontsize=11, fontweight="bold")
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(frameon=False, fontsize=9)

    # Panel 2: Annualized Alpha (%)
    true_a_ann = true_theta[0] * PERIODS_PER_YEAR * 100.0
    est_a_ann = ols["theta_hat"][0] * PERIODS_PER_YEAR * 100.0
    err_a_ann = ols["t_crit_95"] * ols["se"][0] * PERIODS_PER_YEAR * 100.0

    ax2.bar([-0.18], [true_a_ann], 0.30, label=ct["chart_true"], color="#4C78A8", alpha=0.9)
    ax2.bar(
        [0.18],
        [est_a_ann],
        0.30,
        yerr=[err_a_ann],
        capsize=5,
        label=ct["chart_est"],
        color="#F58518",
        alpha=0.9,
        error_kw={"ecolor": "#222222", "lw": 1.4},
    )
    ax2.axhline(0.0, color="#666666", lw=0.9, ls="--")
    ax2.set_xticks([0.0])
    ax2.set_xticklabels([ct["chart_alpha_lbl"]], fontsize=10)
    ax2.set_title(ct["chart_alpha_title"], fontsize=11, fontweight="bold")
    ax2.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    return fig


def plot_fit_and_residuals(
    r_excess: np.ndarray,
    ols: dict[str, Any],
    ct: dict[str, str],
) -> plt.Figure:
    """Actual vs fitted scatter plot and residual histogram with Normal density overlay."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))

    actual_pct = r_excess * 100.0
    fitted_pct = ols["fitted"] * 100.0
    resid_pct = ols["residuals"] * 100.0

    ax1.scatter(actual_pct, fitted_pct, alpha=0.65, s=26, color="#4C78A8", edgecolors="none")
    lo = min(float(np.min(actual_pct)), float(np.min(fitted_pct)))
    hi = max(float(np.max(actual_pct)), float(np.max(fitted_pct)))
    ax1.plot([lo, hi], [lo, hi], color="#E45756", lw=1.4, ls="--", label="y = x")
    ax1.set_xlabel(ct["chart_actual_axis"], fontsize=9.5)
    ax1.set_ylabel(ct["chart_fitted_axis"], fontsize=9.5)
    ax1.set_title(ct["chart_actual_vs_fit"], fontsize=11, fontweight="bold")
    ax1.text(
        0.05,
        0.90,
        f"R² = {ols['r2']:.3f}",
        transform=ax1.transAxes,
        fontsize=10,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "#F7F7F7", "edgecolor": "#CCCCCC"},
    )
    ax1.grid(alpha=0.25)

    bins = min(30, max(12, int(math.sqrt(len(resid_pct)) * 1.4)))
    ax2.hist(resid_pct, bins=bins, density=True, color="#72B7B2", alpha=0.75, edgecolor="#FFFFFF")
    s_pct = ols["s_resid"] * 100.0
    if s_pct > 0.0:
        xs = np.linspace(float(np.min(resid_pct)), float(np.max(resid_pct)), 200)
        pdf = (1.0 / (s_pct * math.sqrt(2.0 * math.pi))) * np.exp(-0.5 * (xs / s_pct) ** 2)
        ax2.plot(xs, pdf, color="#E45756", lw=2.0)
    ax2.axvline(0.0, color="#444444", lw=0.9, ls="--")
    ax2.set_xlabel(ct["chart_resid_axis"], fontsize=9.5)
    ax2.set_ylabel(ct["chart_density_axis"], fontsize=9.5)
    ax2.set_title(ct["chart_resid_hist"], fontsize=11, fontweight="bold")
    ax2.grid(alpha=0.25)

    fig.tight_layout()
    return fig


def plot_r2_decomposition(
    r2_dec: dict[str, Any],
    ct: dict[str, str],
) -> plt.Figure:
    """Stacked total variance bar and standalone vs covariance-adjusted factor shares."""
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(10.0, 5.6), gridspec_kw={"height_ratios": [1.0, 1.8]}
    )

    # Top panel: horizontal breakdown (handles potential negative covariance shares cleanly)
    labels = ["MKT", "SMB", "HML", ct["chart_resid_lbl"]]
    vals_pct = [
        r2_dec["cov_shares"][0] * 100.0,
        r2_dec["cov_shares"][1] * 100.0,
        r2_dec["cov_shares"][2] * 100.0,
        r2_dec["idio_var_share"] * 100.0,
    ]
    colors = ["#4C78A8", "#F58518", "#54A24B", "#B279A2"]

    pos_left = 0.0
    neg_left = 0.0
    for lbl, val, col in zip(labels, vals_pct, colors, strict=True):
        if val >= 0.0:
            ax1.barh([0], [val], left=pos_left, height=0.45, color=col, label=f"{lbl}: {val:.1f}%")
            if val >= 6.0:
                ax1.text(
                    pos_left + val / 2.0,
                    0,
                    f"{val:.1f}%",
                    ha="center",
                    va="center",
                    color="white",
                    fontsize=9,
                    fontweight="bold",
                )
            pos_left += val
        else:
            ax1.barh([0], [val], left=neg_left, height=0.45, color=col, label=f"{lbl}: {val:.1f}%")
            neg_left += val

    ax1.axvline(0.0, color="#333333", lw=0.9)
    ax1.axvline(100.0, color="#666666", lw=0.9, ls=":")
    ax1.set_yticks([])
    ax1.set_xlabel("%")
    ax1.set_title(ct["chart_var_stack_title"], fontsize=11, fontweight="bold")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.35), ncol=4, frameon=False, fontsize=9)
    ax1.grid(axis="x", alpha=0.25)

    # Bottom panel: Standalone vs Covariance-Adjusted
    idx = np.arange(3)
    width = 0.34
    s_pct = r2_dec["standalone_shares"] * 100.0
    c_pct = r2_dec["cov_shares"] * 100.0

    ax2.bar(idx - width / 2, s_pct, width, label=ct["chart_standalone_lbl"], color="#9ECAE9")
    ax2.bar(idx + width / 2, c_pct, width, label=ct["chart_covadj_lbl"], color="#4C78A8")
    ax2.axhline(0.0, color="#555555", lw=0.9)
    ax2.set_xticks(idx)
    ax2.set_xticklabels(FACTOR_NAMES, fontsize=10)
    ax2.set_ylabel("%")
    ax2.set_title(ct["chart_var_comp_title"], fontsize=11, fontweight="bold")
    ax2.legend(frameon=False, fontsize=9)
    ax2.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    return fig


def plot_cumulative_attribution(
    periods: np.ndarray,
    attr: dict[str, Any],
    ct: dict[str, str],
) -> plt.Figure:
    """Plot cumulative total excess return alongside cumulative factor and idiosyncratic paths."""
    fig, ax = plt.subplots(figsize=(10.5, 4.3))

    ax.plot(
        periods,
        attr["cum_excess"] * 100.0,
        color="#111111",
        lw=2.3,
        label=ct["chart_total_lbl"],
        zorder=5,
    )
    ax.plot(periods, attr["cum_mkt"] * 100.0, color="#4C78A8", lw=1.6, label="MKT")
    ax.plot(periods, attr["cum_smb"] * 100.0, color="#F58518", lw=1.4, label="SMB")
    ax.plot(periods, attr["cum_hml"] * 100.0, color="#54A24B", lw=1.4, label="HML")
    ax.plot(
        periods,
        attr["cum_alpha"] * 100.0,
        color="#E45756",
        lw=1.6,
        ls="--",
        label=ct["chart_alpha_lbl"],
    )
    ax.plot(
        periods,
        attr["cum_resid"] * 100.0,
        color="#B279A2",
        lw=1.3,
        ls=":",
        label=ct["chart_resid_lbl"],
    )

    ax.axhline(0.0, color="#777777", lw=0.8)
    ax.set_xlabel(ct["chart_month_axis"], fontsize=9.5)
    ax.set_ylabel(ct["chart_cum_axis"], fontsize=9.5)
    ax.set_title(ct["chart_cum_title"], fontsize=11, fontweight="bold")
    ax.legend(loc="upper left", ncol=3, frameon=False, fontsize=8.8)
    ax.grid(alpha=0.25)

    fig.tight_layout()
    return fig


def plot_window_stacked_attribution(
    periods: np.ndarray,
    r_excess: np.ndarray,
    attr: dict[str, Any],
    start_idx: int,
    window_len: int,
    ct: dict[str, str],
) -> plt.Figure:
    """Stacked bar chart of per-period attribution over a selected window."""
    end_idx = min(len(periods), start_idx + window_len)
    sl = slice(start_idx, end_idx)
    x = periods[sl]

    series_list = [
        ("MKT", attr["c_mkt"][sl] * 100.0, "#4C78A8"),
        ("SMB", attr["c_smb"][sl] * 100.0, "#F58518"),
        ("HML", attr["c_hml"][sl] * 100.0, "#54A24B"),
        (ct["chart_alpha_lbl"], attr["c_alpha"][sl] * 100.0, "#E45756"),
        (ct["chart_resid_lbl"], attr["c_resid"][sl] * 100.0, "#B279A2"),
    ]

    fig, ax = plt.subplots(figsize=(10.5, 4.1))
    pos_bottom = np.zeros(len(x), dtype=float)
    neg_bottom = np.zeros(len(x), dtype=float)

    for lbl, vals, col in series_list:
        pos_vals = np.maximum(vals, 0.0)
        neg_vals = np.minimum(vals, 0.0)
        ax.bar(x, pos_vals, bottom=pos_bottom, color=col, width=0.72, label=lbl, alpha=0.9)
        ax.bar(x, neg_vals, bottom=neg_bottom, color=col, width=0.72, alpha=0.9)
        pos_bottom += pos_vals
        neg_bottom += neg_vals

    ax.plot(
        x,
        r_excess[sl] * 100.0,
        color="#111111",
        marker="o",
        ms=4.2,
        lw=1.4,
        label=ct["chart_total_lbl"],
        zorder=6,
    )
    ax.axhline(0.0, color="#444444", lw=0.9)
    ax.set_xlabel(ct["chart_month_axis"], fontsize=9.5)
    ax.set_ylabel(ct["chart_ret_axis"], fontsize=9.5)
    ax.set_title(ct["chart_win_title"].format(s=int(x[0]), e=int(x[-1])), fontsize=11, fontweight="bold")
    ax.legend(loc="upper right", ncol=3, frameon=False, fontsize=8.5)
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    return fig


def plot_period_waterfall(
    period_idx: int,
    r_excess: np.ndarray,
    attr: dict[str, Any],
    ct: dict[str, str],
) -> plt.Figure:
    """Waterfall bridge for a single month showing exact closure to total excess return."""
    steps_labels = [
        "MKT",
        "SMB",
        "HML",
        ct["chart_alpha_lbl"],
        ct["chart_resid_lbl"],
        ct["chart_total_lbl"],
    ]
    step_vals = [
        float(attr["c_mkt"][period_idx]) * 100.0,
        float(attr["c_smb"][period_idx]) * 100.0,
        float(attr["c_hml"][period_idx]) * 100.0,
        float(attr["c_alpha"][period_idx]) * 100.0,
        float(attr["c_resid"][period_idx]) * 100.0,
    ]
    total_val = float(r_excess[period_idx]) * 100.0

    bottoms: list[float] = []
    heights: list[float] = []
    colors: list[str] = []
    running = 0.0
    step_colors = ["#4C78A8", "#F58518", "#54A24B", "#E45756", "#B279A2"]

    for val, col in zip(step_vals, step_colors, strict=True):
        bottoms.append(running)
        heights.append(val)
        colors.append(col)
        running += val

    bottoms.append(0.0)
    heights.append(total_val)
    colors.append("#222222")

    fig, ax = plt.subplots(figsize=(9.5, 3.7))
    x = np.arange(len(steps_labels))
    ax.bar(x, heights, bottom=bottoms, color=colors, width=0.56, alpha=0.92)

    # Connector lines between bridge steps
    cum = 0.0
    for i, val in enumerate(step_vals):
        cum += val
        ax.plot([i + 0.28, i + 0.72], [cum, cum], color="#888888", lw=0.9, ls=":")

    for i, (b, h) in enumerate(zip(bottoms, heights, strict=True)):
        y_text = b + h + (0.12 if h >= 0 else -0.18)
        va = "bottom" if h >= 0 else "top"
        ax.text(i, y_text, f"{h:+.2f}%", ha="center", va=va, fontsize=8.8, fontweight="bold")

    ax.axhline(0.0, color="#444444", lw=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(steps_labels, fontsize=9.5)
    ax.set_ylabel(ct["chart_ret_axis"], fontsize=9.5)
    ax.set_title(ct["chart_wf_title"].format(t=period_idx + 1), fontsize=11, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    return fig


def plot_zero_alpha_convergence(
    conv: dict[str, Any],
    ct: dict[str, str],
) -> plt.Figure:
    """Visualize alpha -> 0 convergence (confidence funnel + log-log 1/sqrt(T) RMSE scaling)."""
    ts = np.array(conv["sample_sizes"], dtype=float)
    alphas_pct = np.array(conv["path_alphas_ann"], dtype=float) * 100.0
    ses_pct = np.array(conv["path_ses_ann"], dtype=float) * 100.0
    mc_rmse_pct = np.array(conv["mc_rmse_ann"], dtype=float) * 100.0
    theo_se_pct = np.array(conv["theo_ses_ann"], dtype=float) * 100.0

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))

    # Left: Single path + 95% confidence funnel around 0
    ax1.fill_between(ts, -1.96 * theo_se_pct, 1.96 * theo_se_pct, color="#4C78A8", alpha=0.18, label="±1.96 × SE")
    ax1.axhline(0.0, color="#E45756", lw=1.3, ls="--", label="True Alpha = 0")
    ax1.errorbar(
        ts,
        alphas_pct,
        yerr=1.96 * ses_pct,
        fmt="o-",
        color="#222222",
        ecolor="#4C78A8",
        capsize=4,
        lw=1.6,
        label=ct["chart_alpha_lbl"],
    )
    ax1.set_xscale("log")
    ax1.set_xticks(ts)
    ax1.set_xticklabels([str(int(v)) for v in ts])
    ax1.set_xlabel(ct["chart_t_axis"], fontsize=9.5)
    ax1.set_ylabel(ct["chart_alpha_ann_axis"], fontsize=9.5)
    ax1.set_title(ct["chart_conv_left"], fontsize=10.5, fontweight="bold")
    ax1.legend(frameon=False, fontsize=8.5)
    ax1.grid(alpha=0.25)

    # Right: Log-log RMSE vs Theoretical 1/sqrt(T)
    ax2.loglog(ts, mc_rmse_pct, "o-", color="#F58518", lw=2.0, ms=6, label="40-Run MC RMSE")
    ax2.loglog(ts, theo_se_pct, "s--", color="#4C78A8", lw=1.6, ms=5, label="Theoretical ~ 1/sqrt(T)")
    ax2.set_xticks(ts)
    ax2.set_xticklabels([str(int(v)) for v in ts])
    ax2.set_xlabel(ct["chart_t_axis"], fontsize=9.5)
    ax2.set_ylabel(ct["chart_rmse_axis"], fontsize=9.5)
    ax2.set_title(ct["chart_conv_right"], fontsize=10.5, fontweight="bold")
    ax2.legend(frameon=False, fontsize=8.5)
    ax2.grid(True, which="both", alpha=0.25)

    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Session State Management
# ---------------------------------------------------------------------------
def init_session_state() -> None:
    """Initialize all sidebar widget keys once with sensible defaults."""
    if "lang" not in st.session_state:
        st.session_state["lang"] = "en"
    if "preset_key" not in st.session_state:
        st.session_state["preset_key"] = "default"

    for k, v in PRESETS["default"].items():
        if k not in st.session_state:
            st.session_state[k] = v

    for k, v in DEFAULT_FACTOR_ENV.items():
        if k not in st.session_state:
            st.session_state[k] = v


def apply_selected_preset() -> None:
    """Callback when user chooses a different scenario preset."""
    chosen = st.session_state["preset_key"]
    if chosen in PRESETS:
        for k, v in PRESETS[chosen].items():
            st.session_state[k] = v


def reset_factor_env() -> None:
    """Callback to restore realistic Fama-French factor market defaults."""
    for k, v in DEFAULT_FACTOR_ENV.items():
        st.session_state[k] = v


# ---------------------------------------------------------------------------
# Main Application
# ---------------------------------------------------------------------------
def main() -> None:
    init_session_state()

    lang_initial = st.session_state["lang"]
    st.set_page_config(
        page_title=TRANSLATIONS[lang_initial]["page_title"],
        layout="wide",
    )

    # Sidebar: Language Toggle & Controls
    with st.sidebar:
        lang_choice = st.radio(
            TRANSLATIONS[st.session_state["lang"]]["lang_label"],
            options=["en", "zh"],
            format_func=lambda code: "English" if code == "en" else "中文",
            horizontal=True,
            key="lang",
        )
        t = TRANSLATIONS[lang_choice]
        ct = configure_matplotlib_fonts(lang_choice)

        st.header(t["sidebar_header"])
        st.caption(t["seed_badge"])

        preset_labels = {
            "default": t["preset_default"],
            "growth_tech": t["preset_growth_tech"],
            "small_value": t["preset_small_value"],
            "zero_alpha": t["preset_zero_alpha"],
        }
        st.selectbox(
            t["preset_label"],
            options=list(PRESETS.keys()),
            format_func=lambda k: preset_labels[k],
            key="preset_key",
            on_change=apply_selected_preset,
        )

        st.subheader(t["dgp_section"])
        st.slider(t["n_periods_label"], min_value=24, max_value=600, step=12, key="n_periods")
        st.slider(
            t["true_alpha_label"], min_value=-12.0, max_value=12.0, step=0.3, key="true_alpha_ann"
        )
        st.slider(t["true_b_mkt_label"], min_value=-1.0, max_value=2.5, step=0.05, key="true_b_mkt")
        st.slider(t["true_b_smb_label"], min_value=-1.5, max_value=1.5, step=0.05, key="true_b_smb")
        st.slider(t["true_b_hml_label"], min_value=-1.5, max_value=1.5, step=0.05, key="true_b_hml")
        st.slider(
            t["true_idio_vol_label"], min_value=2.0, max_value=45.0, step=0.5, key="true_idio_vol"
        )

        with st.expander(t["factor_env_expander"], expanded=False):
            st.slider(t["mu_mkt_label"], min_value=-10.0, max_value=20.0, step=0.5, key="mu_mkt")
            st.slider(t["mu_smb_label"], min_value=-10.0, max_value=15.0, step=0.5, key="mu_smb")
            st.slider(t["mu_hml_label"], min_value=-10.0, max_value=15.0, step=0.5, key="mu_hml")
            st.slider(t["vol_mkt_label"], min_value=3.0, max_value=40.0, step=0.5, key="vol_mkt")
            st.slider(t["vol_smb_label"], min_value=2.0, max_value=30.0, step=0.5, key="vol_smb")
            st.slider(t["vol_hml_label"], min_value=2.0, max_value=30.0, step=0.5, key="vol_hml")
            st.slider(t["rho_ms_label"], min_value=-0.95, max_value=0.95, step=0.05, key="rho_ms")
            st.slider(t["rho_mh_label"], min_value=-0.95, max_value=0.95, step=0.05, key="rho_mh")
            st.slider(t["rho_sh_label"], min_value=-0.95, max_value=0.95, step=0.05, key="rho_sh")
            st.slider(t["rf_ann_label"], min_value=0.0, max_value=10.0, step=0.25, key="rf_ann")
            st.button(t["reset_env_btn"], on_click=reset_factor_env)

    # Header & Plain-Language Guide
    st.title(t["app_title"])
    st.markdown(t["app_subtitle"])

    with st.expander(t["guide_expander"], expanded=False):
        st.markdown(t["guide_body"])
        st.latex(
            r"r_t = R_t - R_{f,t} = \alpha + \beta_{\mathrm{MKT}}\,\mathrm{MKT}_t "
            r"+ \beta_{\mathrm{SMB}}\,\mathrm{SMB}_t + \beta_{\mathrm{HML}}\,\mathrm{HML}_t + \varepsilon_t"
        )

    # Extract & Validate Parameters
    n_periods = int(st.session_state["n_periods"])
    true_alpha_ann = float(st.session_state["true_alpha_ann"])
    true_betas = (
        float(st.session_state["true_b_mkt"]),
        float(st.session_state["true_b_smb"]),
        float(st.session_state["true_b_hml"]),
    )
    true_idio_vol = float(st.session_state["true_idio_vol"])
    factor_means = (
        float(st.session_state["mu_mkt"]),
        float(st.session_state["mu_smb"]),
        float(st.session_state["mu_hml"]),
    )
    factor_vols = (
        float(st.session_state["vol_mkt"]),
        float(st.session_state["vol_smb"]),
        float(st.session_state["vol_hml"]),
    )
    factor_corrs = (
        float(st.session_state["rho_ms"]),
        float(st.session_state["rho_mh"]),
        float(st.session_state["rho_sh"]),
    )
    rf_ann = float(st.session_state["rf_ann"])

    is_valid, val_errors = validate_inputs(
        n_periods=n_periods,
        vols_pct=(factor_vols[0], factor_vols[1], factor_vols[2], true_idio_vol),
        corrs=factor_corrs,
        t=t,
    )
    if not is_valid:
        st.error(f"**{t['val_error_header']}**\n\n" + "\n".join(f"- {e}" for e in val_errors))
        return

    # Run Synthetic DGP, OLS, R^2 Decomposition, Attribution & Zero-Alpha Convergence
    sim = generate_synthetic_ff3(
        n_periods=n_periods,
        true_alpha_ann_pct=true_alpha_ann,
        true_betas=true_betas,
        true_idio_vol_ann_pct=true_idio_vol,
        factor_means_ann_pct=factor_means,
        factor_vols_ann_pct=factor_vols,
        factor_corrs=factor_corrs,
        rf_ann_pct=rf_ann,
        seed=SEED,
    )
    ols = fit_ols_ff3(sim["factors"], sim["r_excess"], sim["true_theta"])
    if ols["cond_num"] > 1.0e10:
        st.error(t["val_err_singular"].format(cond=ols["cond_num"]))
        return

    r2_dec = compute_r2_decomposition(sim["factors"], sim["r_excess"], ols)
    attr = compute_attribution(sim["factors"], sim["r_excess"], ols)
    conv = run_zero_alpha_convergence(
        true_betas=true_betas,
        true_idio_vol_ann_pct=true_idio_vol,
        factor_means_ann_pct=factor_means,
        factor_vols_ann_pct=factor_vols,
        factor_corrs=factor_corrs,
        seed=SEED,
    )

    # Top KPI Strip
    est_alpha_ann_pct = float(ols["theta_hat"][0]) * PERIODS_PER_YEAR * 100.0
    k1, k2, k3, k4 = st.columns(4)
    k1.metric(
        t["kpi_alpha"],
        f"{est_alpha_ann_pct:+.2f}%",
        t["kpi_alpha_delta"].format(val=true_alpha_ann),
    )
    k2.metric(
        t["kpi_r2"],
        f"{ols['r2']:.2%}",
        t["kpi_r2_delta"].format(val=ols["adj_r2"]),
    )
    k3.metric(
        t["kpi_bmkt"],
        f"{ols['theta_hat'][1]:.3f}",
        t["kpi_bmkt_delta"].format(val=true_betas[0]),
    )
    k4.metric(
        t["kpi_attr_err"],
        f"{attr['max_abs_err']:.2e}",
        t["kpi_attr_ok"] if attr["max_abs_err"] < ATTRIBUTION_TOL else t["kpi_attr_fail"],
    )

    # Main Analytical Tabs
    tab1, tab2, tab3, tab4 = st.tabs(
        [t["tab_ols"], t["tab_r2"], t["tab_attr"], t["tab_verify"]]
    )

    # -----------------------------------------------------------------------
    # TAB 1: OLS Recovery & Diagnostics
    # -----------------------------------------------------------------------
    with tab1:
        st.markdown(t["ols_intro"])
        st.subheader(t["ols_table_title"])

        ols_headers = [
            t["col_param"],
            t["col_true"],
            t["col_est"],
            t["col_err"],
            t["col_se"],
            t["col_ci95"],
            t["col_t0"],
            t["col_p0"],
            t["col_t_truth"],
        ]
        ols_rows: list[list[str]] = []

        # Row 0a: Monthly Alpha (%)
        a_scale = 100.0
        ols_rows.append(
            [
                t["param_alpha_mo"],
                f"{sim['true_theta'][0] * a_scale:+.4f}%",
                f"{ols['theta_hat'][0] * a_scale:+.4f}%",
                f"{ols['errors_vs_truth'][0] * a_scale:+.4f}%",
                f"{ols['se'][0] * a_scale:.4f}%",
                f"[{ols['ci_low'][0] * a_scale:+.3f}%, {ols['ci_high'][0] * a_scale:+.3f}%]",
                f"{ols['t_vs_zero'][0]:+.2f}",
                f"{ols['p_vs_zero'][0]:.4f}",
                f"{ols['t_vs_truth'][0]:+.2f}",
            ]
        )
        # Row 0b: Annualized Alpha (%)
        ann_scale = PERIODS_PER_YEAR * 100.0
        ols_rows.append(
            [
                t["param_alpha_ann"],
                f"{sim['true_theta'][0] * ann_scale:+.2f}%",
                f"{ols['theta_hat'][0] * ann_scale:+.2f}%",
                f"{ols['errors_vs_truth'][0] * ann_scale:+.2f}%",
                f"{ols['se'][0] * ann_scale:.2f}%",
                f"[{ols['ci_low'][0] * ann_scale:+.2f}%, {ols['ci_high'][0] * ann_scale:+.2f}%]",
                f"{ols['t_vs_zero'][0]:+.2f}",
                f"{ols['p_vs_zero'][0]:.4f}",
                f"{ols['t_vs_truth'][0]:+.2f}",
            ]
        )
        # Rows 1..3: Betas
        beta_labels = [t["param_mkt"], t["param_smb"], t["param_hml"]]
        for j, lbl in enumerate(beta_labels, start=1):
            ols_rows.append(
                [
                    lbl,
                    f"{sim['true_theta'][j]:+.3f}",
                    f"{ols['theta_hat'][j]:+.3f}",
                    f"{ols['errors_vs_truth'][j]:+.3f}",
                    f"{ols['se'][j]:.3f}",
                    f"[{ols['ci_low'][j]:+.3f}, {ols['ci_high'][j]:+.3f}]",
                    f"{ols['t_vs_zero'][j]:+.2f}",
                    f"{ols['p_vs_zero'][j]:.4f}",
                    f"{ols['t_vs_truth'][j]:+.2f}",
                ]
            )

        st.markdown(
            build_markdown_table(ols_headers, ols_rows, ["l", "r", "r", "r", "r", "c", "r", "r", "r"])
        )
        st.markdown(
            t["ols_diag_note"].format(
                t=ols["n_obs"],
                df=ols["df"],
                s_mo=ols["s_resid"] * 100.0,
                s_ann=ols["s_resid"] * math.sqrt(PERIODS_PER_YEAR) * 100.0,
                true_vol=true_idio_vol,
                cond=ols["cond_num"],
            )
        )

        st.subheader(t["ols_chart1_title"])
        fig_rec = plot_parameter_recovery(ols, sim["true_theta"], ct)
        st.pyplot(fig_rec)
        plt.close(fig_rec)

        st.subheader(t["ols_chart2_title"])
        fig_fit = plot_fit_and_residuals(sim["r_excess"], ols, ct)
        st.pyplot(fig_fit)
        plt.close(fig_fit)

    # -----------------------------------------------------------------------
    # TAB 2: R-squared & Variance Decomposition
    # -----------------------------------------------------------------------
    with tab2:
        st.markdown(t["r2_intro"])
        st.subheader(t["r2_table_title"])

        bp2 = 1.0e8  # 1 percentage point = 100 bp, so variance in decimal -> bp^2 = 1e8
        r2_val = ols["r2"]
        r2_headers = [
            t["col_component"],
            t["col_var"],
            t["col_share_total"],
            t["col_standalone"],
            t["col_share_exp"],
        ]
        comp_labels = [t["comp_mkt"], t["comp_smb"], t["comp_hml"]]
        r2_rows: list[list[str]] = []
        for j, lbl in enumerate(comp_labels):
            exp_share = (r2_dec["cov_shares"][j] / r2_val * 100.0) if r2_val > 1e-12 else 0.0
            r2_rows.append(
                [
                    lbl,
                    f"{r2_dec['cov_vars'][j] * bp2:,.1f}",
                    f"{r2_dec['cov_shares'][j] * 100.0:+.2f}%",
                    f"{r2_dec['standalone_shares'][j] * 100.0:.2f}%",
                    f"{exp_share:+.2f}%",
                ]
            )

        r2_rows.append(
            [
                t["comp_cov_int"],
                f"{r2_dec['cov_interaction_var'] * bp2:+,.1f}",
                "—",
                f"{r2_dec['cov_interaction_share'] * 100.0:+.2f}%",
                "—",
            ]
        )
        r2_rows.append(
            [
                f"**{t['comp_factors_total']}**",
                f"**{r2_dec['var_fitted'] * bp2:,.1f}**",
                f"**{r2_dec['r2_sum_factors'] * 100.0:.2f}%**",
                f"**{(np.sum(r2_dec['standalone_shares']) + r2_dec['cov_interaction_share']) * 100.0:.2f}%**",
                "**100.00%**",
            ]
        )
        r2_rows.append(
            [
                t["comp_idio"],
                f"{r2_dec['var_resid'] * bp2:,.1f}",
                f"{r2_dec['idio_var_share'] * 100.0:.2f}%",
                f"{r2_dec['idio_var_share'] * 100.0:.2f}%",
                "—",
            ]
        )
        r2_rows.append(
            [
                f"**{t['comp_total']}**",
                f"**{r2_dec['var_total'] * bp2:,.1f}**",
                "**100.00%**",
                "**100.00%**",
                "—",
            ]
        )

        st.markdown(build_markdown_table(r2_headers, r2_rows, ["l", "r", "r", "r", "r"]))
        st.info(
            t["r2_plain_note"].format(
                r2_pct=ols["r2"] * 100.0,
                idio_pct=r2_dec["idio_var_share"] * 100.0,
                cov_pct=r2_dec["cov_interaction_share"] * 100.0,
            )
        )

        fig_r2 = plot_r2_decomposition(r2_dec, ct)
        st.pyplot(fig_r2)
        plt.close(fig_r2)

    # -----------------------------------------------------------------------
    # TAB 3: Per-Period Return Attribution
    # -----------------------------------------------------------------------
    with tab3:
        st.markdown(t["attr_intro"])

        st.subheader(t["attr_cum_title"])
        fig_cum = plot_cumulative_attribution(sim["periods"], attr, ct)
        st.pyplot(fig_cum)
        plt.close(fig_cum)

        st.subheader(t["attr_summary_title"])
        attr_headers = [t["col_component"], t["col_cum_ret"], t["col_avg_ret"], t["col_ann_ret"]]
        summary_specs = [
            (t["row_mkt_c"], attr["c_mkt"], False),
            (t["row_smb_c"], attr["c_smb"], False),
            (t["row_hml_c"], attr["c_hml"], False),
            (t["row_fac_tot"], attr["c_factors"], True),
            (t["row_alpha_c"], attr["c_alpha"], False),
            (t["row_res_c"], attr["c_resid"], False),
            (t["row_idio_tot"], attr["c_idio"], True),
            (t["row_excess_tot"], sim["r_excess"], True),
        ]
        attr_rows: list[list[str]] = []
        for lbl, arr, bold in summary_specs:
            cum_s = float(np.sum(arr)) * 100.0
            avg_s = float(np.mean(arr)) * 100.0
            ann_s = avg_s * PERIODS_PER_YEAR
            if bold:
                attr_rows.append(
                    [f"**{lbl}**", f"**{cum_s:+.2f}%**", f"**{avg_s:+.3f}%**", f"**{ann_s:+.2f}%**"]
                )
            else:
                attr_rows.append([lbl, f"{cum_s:+.2f}%", f"{avg_s:+.3f}%", f"{ann_s:+.2f}%"])
        st.markdown(build_markdown_table(attr_headers, attr_rows, ["l", "r", "r", "r"]))

        st.subheader(t["attr_window_title"])
        window_len = min(24, n_periods)
        max_start = max(1, n_periods - window_len + 1)
        if max_start > 1:
            start_month = st.slider(
                t["attr_window_slider"],
                min_value=1,
                max_value=max_start,
                value=max_start, key="flab::w::lab32::start_month",
            )
        else:
            start_month = 1
        fig_win = plot_window_stacked_attribution(
            sim["periods"], sim["r_excess"], attr, start_month - 1, window_len, ct
        )
        st.pyplot(fig_win)
        plt.close(fig_win)

        st.subheader(t["attr_inspect_title"])
        sel_month = st.slider(
            t["attr_period_slider"],
            min_value=1,
            max_value=n_periods,
            value=min(12, n_periods), key="flab::w::lab32::sel_month",
        )
        p_idx = sel_month - 1
        st.markdown(
            t["attr_period_readout"].format(
                t=sel_month,
                fac=float(attr["c_factors"][p_idx]) * 100.0,
                idio=float(attr["c_idio"][p_idx]) * 100.0,
                recon=float(attr["reconstructed"][p_idx]) * 100.0,
                actual=float(sim["r_excess"][p_idx]) * 100.0,
                err=abs(float(attr["period_errors"][p_idx])),
                tot=float(sim["r_total"][p_idx]) * 100.0,
            )
        )
        fig_wf = plot_period_waterfall(p_idx, sim["r_excess"], attr, ct)
        st.pyplot(fig_wf)
        plt.close(fig_wf)

    # -----------------------------------------------------------------------
    # TAB 4: Verification Panel
    # -----------------------------------------------------------------------
    with tab4:
        st.markdown(t["verify_intro"])

        # Round 4 uniform summary panel: slot reserved at the top of this tab,
        # filled at the end once every detailed check below has been computed.
        verification_panel_slot = st.empty()

        # Evaluate all 4 verification checks
        v1_flags = [abs(float(val)) <= T_STAT_TRUTH_TOL for val in ols["t_vs_truth"]]
        v1_pass = all(v1_flags)

        v2_pass = (
            attr["max_abs_err"] < ATTRIBUTION_TOL
            and attr["cum_sum_err"] < ATTRIBUTION_TOL
            and ols["orthog_err"] < ATTRIBUTION_TOL
        )

        v3_pass = (
            r2_dec["err_r2_vs_var"] < R2_IDENTITY_TOL
            and r2_dec["err_sum_vs_r2"] < R2_IDENTITY_TOL
            and r2_dec["err_ss_identity"] < R2_IDENTITY_TOL
        )

        v4_pass = conv["all_pass"]
        overall_pass = v1_pass and v2_pass and v3_pass and v4_pass

        if overall_pass:
            st.success(t["verify_all_pass"])
        else:
            st.warning(t["verify_some_fail"])

        def badge(ok: bool) -> str:
            return f"**{t['status_pass']}**" if ok else f"**{t['status_fail']}**"

        # Check 1: Parameter Recovery vs Truth
        st.subheader(t["v1_title"])
        st.markdown(t["v1_desc"].format(tol=T_STAT_TRUTH_TOL))
        v1_headers = [
            t["col_param"],
            t["col_ref"],
            t["col_measured"],
            t["col_err"],
            t["col_se"],
            t["col_t_truth"],
            t["col_status"],
        ]
        v1_rows = [
            [
                t["param_alpha_ann"],
                f"{sim['true_theta'][0] * PERIODS_PER_YEAR * 100.0:+.3f}%",
                f"{ols['theta_hat'][0] * PERIODS_PER_YEAR * 100.0:+.3f}%",
                f"{ols['errors_vs_truth'][0] * PERIODS_PER_YEAR * 100.0:+.3f}%",
                f"{ols['se'][0] * PERIODS_PER_YEAR * 100.0:.3f}%",
                f"{ols['t_vs_truth'][0]:+.3f}",
                badge(v1_flags[0]),
            ]
        ]
        for j, lbl in enumerate([t["param_mkt"], t["param_smb"], t["param_hml"]], start=1):
            v1_rows.append(
                [
                    lbl,
                    f"{sim['true_theta'][j]:+.4f}",
                    f"{ols['theta_hat'][j]:+.4f}",
                    f"{ols['errors_vs_truth'][j]:+.4f}",
                    f"{ols['se'][j]:.4f}",
                    f"{ols['t_vs_truth'][j]:+.3f}",
                    badge(v1_flags[j]),
                ]
            )
        st.markdown(build_markdown_table(v1_headers, v1_rows, ["l", "r", "r", "r", "r", "r", "c"]))

        # Check 2: Attribution Identity Closure
        st.subheader(t["v2_title"])
        st.markdown(t["v2_desc"].format(tol=ATTRIBUTION_TOL))
        v2_headers = [
            t["col_check"],
            t["col_ref"],
            t["col_measured"],
            t["col_tol"],
            t["col_status"],
        ]
        v2_rows = [
            [
                t["v2_m1"],
                "0.00e+00",
                f"{attr['max_abs_err']:.2e}",
                f"< {ATTRIBUTION_TOL:.0e}",
                badge(attr["max_abs_err"] < ATTRIBUTION_TOL),
            ],
            [
                t["v2_m2"],
                "0.00e+00",
                f"{attr['mean_abs_err']:.2e}",
                f"< {ATTRIBUTION_TOL:.0e}",
                badge(attr["mean_abs_err"] < ATTRIBUTION_TOL),
            ],
            [
                t["v2_m3"],
                "0.00e+00",
                f"{attr['cum_sum_err']:.2e}",
                f"< {ATTRIBUTION_TOL:.0e}",
                badge(attr["cum_sum_err"] < ATTRIBUTION_TOL),
            ],
            [
                t["v2_m4"],
                "0.00e+00",
                f"{ols['orthog_err']:.2e}",
                f"< {ATTRIBUTION_TOL:.0e}",
                badge(ols["orthog_err"] < ATTRIBUTION_TOL),
            ],
        ]
        st.markdown(build_markdown_table(v2_headers, v2_rows, ["l", "r", "r", "r", "c"]))

        # Check 3: R-squared = Explained Variance Share
        st.subheader(t["v3_title"])
        st.markdown(t["v3_desc"].format(tol=R2_IDENTITY_TOL))
        v3_headers = [
            t["col_check"],
            t["col_ref"],
            t["col_measured"],
            t["col_abs_err"],
            t["col_tol"],
            t["col_status"],
        ]
        v3_rows = [
            [
                t["v3_m1"],
                f"{ols['r2']:.10f}",
                f"{r2_dec['r2_var_ratio']:.10f}",
                f"{r2_dec['err_r2_vs_var']:.2e}",
                f"< {R2_IDENTITY_TOL:.0e}",
                badge(r2_dec["err_r2_vs_var"] < R2_IDENTITY_TOL),
            ],
            [
                t["v3_m2"],
                f"{ols['r2']:.10f}",
                f"{r2_dec['r2_sum_factors']:.10f}",
                f"{r2_dec['err_sum_vs_r2']:.2e}",
                f"< {R2_IDENTITY_TOL:.0e}",
                badge(r2_dec["err_sum_vs_r2"] < R2_IDENTITY_TOL),
            ],
            [
                t["v3_m3"],
                "1.0000000000",
                f"{(ols['ssr'] + ols['sse']) / ols['sst']:.10f}",
                f"{r2_dec['err_ss_identity']:.2e}",
                f"< {R2_IDENTITY_TOL:.0e}",
                badge(r2_dec["err_ss_identity"] < R2_IDENTITY_TOL),
            ],
        ]
        st.markdown(build_markdown_table(v3_headers, v3_rows, ["l", "r", "r", "r", "r", "c"]))

        # Check 4: Zero-Alpha Convergence as Sample Grows
        st.subheader(t["v4_title"])
        st.markdown(t["v4_desc"])

        v4_summary_rows = [
            [
                t["v4_m1"],
                "0.000%",
                f"{conv['path_alphas_ann'][-1] * 100.0:+.4f}%",
                f"|t| = {conv['path_abs_t'][-1]:.2f}",
                f"<= {T_STAT_TRUTH_TOL:.1f}",
                badge(conv["large_t_within_3se"]),
            ],
            [
                t["v4_m2"],
                "Strictly Decreasing",
                f"{conv['mc_rmse_ann'][0] * 100.0:.2f}% -> {conv['mc_rmse_ann'][-1] * 100.0:.3f}%",
                f"Ratio = {conv['mc_rmse_ann'][-1] / conv['mc_rmse_ann'][0]:.3f}",
                "Monotone",
                badge(conv["mc_monotonic"]),
            ],
            [
                t["v4_m3"],
                f"{conv['se_ratio_theory']:.4f}",
                f"{conv['se_ratio_measured']:.4f}",
                f"{conv['se_ratio_err']:.4f}",
                "< 0.0300",
                badge(conv["se_ratio_ok"]),
            ],
        ]
        st.markdown(build_markdown_table(v3_headers, v4_summary_rows, ["l", "r", "r", "r", "r", "c"]))

        conv_headers = [
            t["col_sample_t"],
            t["col_path_alpha"],
            t["col_path_se"],
            t["col_path_t"],
            t["col_mc_rmse"],
            t["col_theo_se"],
        ]
        conv_rows: list[list[str]] = []
        for idx_s, t_len in enumerate(conv["sample_sizes"]):
            conv_rows.append(
                [
                    str(t_len),
                    f"{conv['path_alphas_ann'][idx_s] * 100.0:+.4f}%",
                    f"{conv['path_ses_ann'][idx_s] * 100.0:.4f}%",
                    f"{conv['path_abs_t'][idx_s]:.2f}",
                    f"{conv['mc_rmse_ann'][idx_s] * 100.0:.4f}%",
                    f"{conv['theo_ses_ann'][idx_s] * 100.0:.4f}%",
                ]
            )
        st.markdown(build_markdown_table(conv_headers, conv_rows, ["r", "r", "r", "r", "r", "r"]))

        st.subheader(t["v4_chart_title"])
        fig_conv = plot_zero_alpha_convergence(conv, ct)
        st.pyplot(fig_conv)
        plt.close(fig_conv)


        # --- Round 4 uniform summary panel (rendered in the slot at the top) ---
        with verification_panel_slot.container():
            render_verification_panel(
                [
                    VerificationCheck(
                        name_en="OLS betas recover true FF3 loadings",
                        name_zh="OLS 回归贝塔还原真实三因子载荷",
                        passed=bool(v1_pass),
                        expected=(
                            f"{sim['true_theta'][1]:+.3f} / "
                            f"{sim['true_theta'][2]:+.3f} / "
                            f"{sim['true_theta'][3]:+.3f}"
                        ),
                        actual=(
                            f"{ols['theta_hat'][1]:+.3f} / "
                            f"{ols['theta_hat'][2]:+.3f} / "
                            f"{ols['theta_hat'][3]:+.3f}"
                        ),
                        tolerance=(
                            f"|t vs truth| <= {T_STAT_TRUTH_TOL:.1f} "
                            "(alpha + MKT/SMB/HML)"
                        ),
                        detail_en=(
                            f"max |t vs truth| = "
                            f"{max(abs(float(v)) for v in ols['t_vs_truth']):.3f}; "
                            f"alpha ann. true "
                            f"{sim['true_theta'][0] * PERIODS_PER_YEAR * 100.0:+.3f}% "
                            f"vs est. "
                            f"{ols['theta_hat'][0] * PERIODS_PER_YEAR * 100.0:+.3f}%"
                        ),
                        detail_zh=(
                            f"max |t（相对真实值）| = "
                            f"{max(abs(float(v)) for v in ols['t_vs_truth']):.3f}；"
                            f"年化 Alpha 真实值 "
                            f"{sim['true_theta'][0] * PERIODS_PER_YEAR * 100.0:+.3f}%"
                            f"，估计值 "
                            f"{ols['theta_hat'][0] * PERIODS_PER_YEAR * 100.0:+.3f}%"
                        ),
                    ),
                    VerificationCheck(
                        name_en="Residual orthogonality & attribution identity exact",
                        name_zh="残差正交性与逐期归因恒等式精确成立",
                        passed=bool(
                            attr["max_abs_err"] < ATTRIBUTION_TOL
                            and attr["mean_abs_err"] < ATTRIBUTION_TOL
                            and attr["cum_sum_err"] < ATTRIBUTION_TOL
                            and ols["orthog_err"] < ATTRIBUTION_TOL
                        ),
                        expected=0.0,
                        actual=float(
                            max(
                                attr["max_abs_err"],
                                attr["mean_abs_err"],
                                attr["cum_sum_err"],
                                ols["orthog_err"],
                            )
                        ),
                        tolerance=f"< {ATTRIBUTION_TOL:.0e} (all 4 rows)",
                        detail_en=(
                            f"max of the 4 errors shown; orthogonality "
                            f"max|X'e|/T = {ols['orthog_err']:.2e}"
                        ),
                        detail_zh=(
                            f"显示 4 项误差最大值；正交性 "
                            f"max|X'e|/T = {ols['orthog_err']:.2e}"
                        ),
                    ),
                    VerificationCheck(
                        name_en="R-squared equals explained variance share",
                        name_zh="R 方等于解释方差占比恒等式",
                        passed=bool(v3_pass),
                        expected=float(ols["r2"]),
                        actual=float(r2_dec["r2_var_ratio"]),
                        tolerance=f"< {R2_IDENTITY_TOL:.0e} (all 3 identities)",
                        detail_en=(
                            f"max identity error "
                            f"{max(r2_dec['err_r2_vs_var'], r2_dec['err_sum_vs_r2'], r2_dec['err_ss_identity']):.2e}"
                        ),
                        detail_zh=(
                            f"恒等式最大误差 "
                            f"{max(r2_dec['err_r2_vs_var'], r2_dec['err_sum_vs_r2'], r2_dec['err_ss_identity']):.2e}"
                        ),
                    ),
                    VerificationCheck(
                        name_en="Alpha estimate converges to 0 when true alpha = 0",
                        name_zh="真实 Alpha = 0 时估计 Alpha 收敛于 0",
                        passed=bool(conv["all_pass"]),
                        expected="0.000%",
                        actual=f"{conv['path_alphas_ann'][-1] * 100.0:+.4f}%",
                        tolerance=(
                            f"|t| <= {T_STAT_TRUTH_TOL:.1f} at T=6000, monotone "
                            "MC RMSE, SE-ratio err < 0.03"
                        ),
                        detail_en=(
                            f"MC RMSE {conv['mc_rmse_ann'][0] * 100.0:.2f}% -> "
                            f"{conv['mc_rmse_ann'][-1] * 100.0:.3f}%; SE ratio "
                            f"{conv['se_ratio_measured']:.4f} vs theory "
                            f"{conv['se_ratio_theory']:.4f}"
                        ),
                        detail_zh=(
                            f"蒙特卡洛 RMSE {conv['mc_rmse_ann'][0] * 100.0:.2f}% -> "
                            f"{conv['mc_rmse_ann'][-1] * 100.0:.3f}%；标准误比 "
                            f"{conv['se_ratio_measured']:.4f}，理论值 "
                            f"{conv['se_ratio_theory']:.4f}"
                        ),
                    ),
                ],
                lang=lang_choice,
                show_heading=False,
            )


if __name__ == "__main__":
    run_with_state_persistence(main, "lab32", PERSISTED_PARAMS)
