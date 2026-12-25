"""
#34 · Extreme Value Theory
Standalone Streamlit application for Student-t return simulation, Peaks-Over-Threshold (POT)
Generalized Pareto Distribution (GPD) estimation via pure-NumPy Grimshaw MLE, Mean-Excess
and threshold-stability diagnostics, EVT VaR & Expected Shortfall vs. analytic Student-t
and Gaussian benchmarks, and automated verification.

Dependencies: Python stdlib (math, typing), streamlit, numpy, matplotlib only.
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
    'n_obs': NO_DEFAULT,
    'nu': NO_DEFAULT,
    'mu_pct': NO_DEFAULT,
    'sigma_pct': NO_DEFAULT,
    'thresh_q_pct': NO_DEFAULT,
    'focus_p_pct': NO_DEFAULT,
    'xi_tol': NO_DEFAULT,
    'rel_tol_pct': NO_DEFAULT,
    'notional': NO_DEFAULT,
}
from mc_lab.stats_helpers import norm_ppf as normal_quantile  # noqa: E402
from mc_lab.stats_helpers import norm_sf as normal_sf  # noqa: E402

# ---------------------------------------------------------------------------
# Constants & Presets
# ---------------------------------------------------------------------------
SEED = 42
MLE_GRAD_TOL = 1e-6

# Verification benchmark sample design (asymptotic tail regime: low
# finite-threshold bias + N_u = 2,500 exceedances; tolerances unchanged).
BENCH_EVT_N = 250_000
BENCH_EVT_Q_U = 0.990
BENCH_EVT_NU = 4.0
BENCH_EVT_SEED = 42

PRESETS: dict[str, dict[str, float]] = {
    "fat_equity": {
        "n_obs": 30000,
        "nu": 4.0,
        "mu_pct": 0.03,
        "sigma_pct": 1.50,
        "thresh_q_pct": 96.0,
        "focus_p_pct": 99.0,
    },
    "heavy_crisis": {
        "n_obs": 30000,
        "nu": 3.0,
        "mu_pct": 0.05,
        "sigma_pct": 3.00,
        "thresh_q_pct": 96.0,
        "focus_p_pct": 99.0,
    },
    "moderate_tails": {
        "n_obs": 30000,
        "nu": 6.0,
        "mu_pct": 0.02,
        "sigma_pct": 1.20,
        "thresh_q_pct": 96.0,
        "focus_p_pct": 99.0,
    },
    "light_tails": {
        "n_obs": 30000,
        "nu": 12.0,
        "mu_pct": 0.02,
        "sigma_pct": 1.00,
        "thresh_q_pct": 96.0,
        "focus_p_pct": 99.0,
    },
}

DEFAULT_VERIFY: dict[str, float] = {
    "xi_tol": 0.08,
    "rel_tol_pct": 6.0,
    "notional": 1000000.0,
}

# ---------------------------------------------------------------------------
# Bilingual Translation Dictionaries (Strict 1-to-1 Key Parity)
# ---------------------------------------------------------------------------
TRANSLATIONS: dict[str, dict[str, str]] = {
    "en": {
        "page_title": "#34 · Extreme Value Theory",
        "app_title": "#34 · Extreme Value Theory",
        "app_subtitle": (
            "Student-t tail simulation (seed 42), pure-NumPy POT-GPD Maximum Likelihood Estimation, "
            "Mean-Excess diagnostics, EVT VaR & Expected Shortfall vs. analytic Student-t benchmarks, "
            "and automated verification."
        ),
        "lang_label": "Language / 语言",
        "sidebar_header": "Tail Simulation Controls",
        "seed_badge": "Fixed Random Seed: 42 (Deterministic)",
        "preset_label": "Tail Regime Preset",
        "preset_fat_equity": "Fat-Tailed Equity (ν = 4, Default)",
        "preset_heavy_crisis": "Extreme Heavy Tails (ν = 3)",
        "preset_moderate_tails": "Moderate Fat Tails (ν = 6)",
        "preset_light_tails": "Lighter Near-Normal Tails (ν = 12)",
        "dgp_section": "Student-t Return Parameters",
        "n_obs_label": "Sample Size N (Trading Days)",
        "nu_label": "Degrees of Freedom ν (True ξ = 1/ν)",
        "mu_label": "Daily Mean Return μ (%)",
        "sigma_label": "Daily Volatility σ (%)",
        "pot_section": "Peaks-Over-Threshold (POT) Settings",
        "thresh_q_label": "Threshold Quantile q_u (%)",
        "focus_p_label": "Focus Risk Confidence Level p (%)",
        "verify_expander": "Verification Tolerances & Portfolio Scale",
        "xi_tol_label": "Shape Recovery Tolerance |ξ_hat - 1/ν|",
        "rel_tol_label": "VaR / ES Relative Error Tolerance (%)",
        "notional_label": "Portfolio Notional Value ($)",
        "reset_verify_btn": "Reset Tolerance Defaults",
        "guide_expander": "Plain-Language Guide: Why Extreme Value Theory (EVT) Matters",
        "guide_body": (
            "**Why use EVT instead of a bell curve?** Standard Normal models dramatically underestimate "
            "market crashes because real returns have *fat tails*. Extreme Value Theory focuses directly "
            "on the worst losses rather than trying to fit the quiet center of the distribution.\n\n"
            "- **Peaks Over Threshold (POT):** Choose a high loss threshold $u$ (for example, the 96th "
            "percentile of daily losses) and keep only the exceedances $Y = L - u > 0$. By the "
            "Pickands–Balkema–de Haan theorem, these exceedances converge to a **Generalized Pareto "
            "Distribution (GPD)** with scale $\\beta > 0$ and tail-shape index $\\xi$.\n"
            "- **Tail Index Connection ($\\xi = 1/\\nu$):** A Student-$t$ distribution with $\\nu$ degrees "
            "of freedom has power-law tails decaying like $x^{-\\nu}$, so its theoretical GPD shape is "
            "exactly $\\xi = 1/\\nu > 0$. Smaller $\\nu$ means heavier tails and larger $\\xi$.\n"
            "- **Mean-Excess Plot:** Plots the average overshoot $E[L - u \\mid L > u]$ against $u$. "
            "An **upward-sloping** line signals heavy tails ($\\xi > 0$); flat means exponential ($\\xi = 0$); "
            "downward means bounded tails ($\\xi < 0$).\n"
            "- **VaR vs. Expected Shortfall (ES):** $\\mathrm{VaR}_p$ is the loss threshold breached with "
            "probability $1 - p$. $\\mathrm{ES}_p$ (also called CVaR) is the *average* loss given that "
            "$\\mathrm{VaR}_p$ is breached — so $\\mathrm{ES}_p > \\mathrm{VaR}_p$ always holds."
        ),
        "val_error_header": "Input Validation Issue",
        "val_err_n": "Sample size N must be at least 2,000 observations (got {n}).",
        "val_err_nu": "Degrees of freedom ν must be at least 2.5 so variance and ES remain finite (got {nu:.2f}).",
        "val_err_sigma": "Daily volatility σ must be strictly positive (minimum 0.1%).",
        "val_err_q_range": "Threshold quantile q_u must lie between 85.0% and 98.5%.",
        "val_err_p_gt_q": (
            "Focus confidence level p ({p:.2f}%) must be strictly higher than threshold quantile "
            "q_u ({q:.2f}%) so EVT extrapolates above the threshold."
        ),
        "val_err_nu_count": (
            "Too few exceedances above threshold u (N_u = {nu_cnt}, minimum 50 required). "
            "Increase sample size N or lower the threshold quantile q_u."
        ),
        "val_err_xi_ge1": (
            "Estimated GPD shape ξ_hat = {xi:.3f} is >= 0.98, making Expected Shortfall unstable or infinite. "
            "Increase sample size N or adjust the threshold quantile."
        ),
        "kpi_xi": "GPD Shape ξ_hat",
        "kpi_xi_delta": "True 1/ν = {true:.3f} (err {err:+.3f})",
        "kpi_nu_cnt": "Tail Exceedances N_u",
        "kpi_nu_delta": "Threshold u = {u:.2f}% ({q:.1f}% qtl)",
        "kpi_var": "EVT VaR ({p:.1f}%)",
        "kpi_var_delta": "Analytic t: {tval:.2f}% ({rel:+.2f}%)",
        "kpi_es": "EVT ES ({p:.1f}%)",
        "kpi_es_delta": "Analytic t: {tval:.2f}% ({rel:+.2f}%)",
        "tab_me": "1. Tail & Mean-Excess",
        "tab_gpd": "2. GPD MLE & Fit",
        "tab_risk": "3. VaR & Expected Shortfall",
        "tab_verify": "4. Verification Panel",
        "me_intro": (
            "Examine the simulated daily loss distribution, compare survival tails on a log scale "
            "(where fat tails separate dramatically from the Normal curve), and inspect the Mean-Excess "
            "and threshold-stability diagnostics used to validate the POT threshold u."
        ),
        "me_tail_title": "Simulated Loss Distribution & Log-Scale Tail Survival",
        "me_plot_title": "Mean-Excess Function & Threshold Stability Diagnostics",
        "me_plain_note": (
            "**Mean-Excess Diagnostic:** Empirical upper-tail WLS slope = **{emp_slope:+.4f}** "
            "(Theoretical GPD slope ξ_hat / (1 - ξ_hat) = **{gpd_slope:+.4f}**; "
            "True asymptotic slope 1 / (ν - 1) = **{true_slope:+.4f}**). "
            "Positive slope confirms heavy-tailed Fréchet-domain losses."
        ),
        "gpd_intro": (
            "A Generalized Pareto Distribution is fitted to the {nu_cnt:,} exceedances Y = L - u > 0 "
            "via pure-NumPy Grimshaw 1D profile likelihood reduction (zero SciPy). "
            "Optimality is confirmed by checking the analytical score gradient at the solution."
        ),
        "gpd_table_title": "GPD MLE Parameter Recovery & Diagnostics",
        "col_param": "Parameter / Statistic",
        "col_ref": "Reference Value",
        "col_est": "GPD MLE Estimate",
        "col_se": "Std. Error",
        "col_ci95": "95% Conf. Interval",
        "col_note": "Error / Diagnostic",
        "p_xi": "Tail Shape ξ",
        "p_beta": "GPD Scale β (%)",
        "p_u": "Threshold u (%)",
        "p_nu_cnt": "Exceedances N_u (N_u / N)",
        "p_ll": "GPD Log-Likelihood ℓ(ξ, β)",
        "p_grad": "Score Optimality ||∇ℓ||_inf",
        "gpd_diag_note": (
            "**Student-t Scale Mapping:** Simulated losses follow L = -μ + s · t_ν with "
            "s = σ √((ν - 2)/ν) = **{s_pct:.4f}%** so daily volatility equals **{sig_pct:.2f}%** exactly. "
            "At threshold u = {u:.3f}%, empirical tail rate is {pu:.2%}, and the score norm at MLE is `{gnorm:.2e}`."
        ),
        "gpd_charts_title": "Grimshaw Profile Log-Likelihood & Exceedance Goodness-of-Fit (Q-Q / P-P)",
        "risk_intro": (
            "Compare EVT-GPD tail risk forecasts against the exact analytic Student-t ground truth, "
            "empirical historical quantiles, and a naive Gaussian model. Notice how EVT closely tracks "
            "true tail risk far into the extreme tail, whereas Gaussian severely underestimates crashes."
        ),
        "risk_focus_title": "Focus Confidence Level p = {p:.2f}% (Portfolio = ${notional:,.0f})",
        "risk_table_title": "Multi-Horizon Tail Risk Comparison (Daily Loss %)",
        "col_conf": "Confidence p",
        "col_model": "Model",
        "col_var_pct": "VaR (%)",
        "col_var_rel": "VaR Rel. Err",
        "col_es_pct": "ES (%)",
        "col_es_rel": "ES Rel. Err",
        "col_es_gap": "ES - VaR (%)",
        "col_var_usd": "VaR ($)",
        "col_es_usd": "ES ($)",
        "mod_true_t": "Analytic Student-t (Truth)",
        "mod_evt": "EVT-GPD (POT MLE)",
        "mod_emp": "Empirical Sample",
        "mod_norm": "Gaussian (Naive)",
        "risk_plain_note": (
            "**Risk Takeaway at p = {p:.2f}%:** True Student-t ES is **{t_es:.2f}%** (${t_es_usd:,.0f}). "
            "EVT-GPD estimates **{evt_es:.2f}%** ({evt_rel:+.2f}% error), while a naive Normal model "
            "predicts only **{norm_es:.2f}%** ({norm_rel:+.2f}% error — severe tail underestimation)."
        ),
        "risk_charts_title": "VaR & Expected Shortfall Curves Across Extreme Confidence Levels",
        "verify_intro": (
            "Automated verification checks confirm GPD shape recovery of 1/ν within tolerance, "
            "EVT VaR and ES accuracy against exact analytic Student-t values, Mean-Excess slope sign "
            "consistency with ξ, and strict ES > VaR ordering across all tail levels."
        ),
        "verify_all_pass": "ALL 4 VERIFICATION CHECKS PASSED",
        "verify_some_fail": "ONE OR MORE VERIFICATION CHECKS FLAGGED — REVIEW DETAILS BELOW",
        "status_pass": "PASS",
        "status_fail": "FAIL",
        "info_lbl": "INFO",
        "v1_title": "Check 1 — GPD Shape ξ Recovery vs. 1/ν & MLE Score Optimality",
        "v1_desc": (
            "The fitted GPD shape parameter ξ_hat must recover the theoretical Student-t tail index "
            "1/ν within tolerance |ξ_hat - 1/ν| <= {tol:.3f}, with vanishing MLE score gradient."
        ),
        "v2_title": "Check 2 — EVT VaR & Expected Shortfall vs. Analytic Student-t",
        "v2_desc": (
            "At standard high tail quantiles (99.0% and 99.5%), EVT VaR and ES relative errors vs. "
            "exact analytic Student-t values must stay within ±{tol:.1f}% (99.9% shown for stress reference)."
        ),
        "v3_title": "Check 3 — Mean-Excess Plot Slope Sign Matches ξ Sign",
        "v3_desc": (
            "The empirical upper-tail Mean-Excess slope must have the same sign as both the estimated "
            "GPD shape ξ_hat and the theoretical tail index 1/ν (positive for heavy-tailed Student-t)."
        ),
        "v4_title": "Check 4 — Strict Expected Shortfall > VaR Ordering (Always)",
        "v4_desc": (
            "Across the entire tail confidence grid (p in [98.5%, 99.0%, 99.5%, 99.9%] plus focus p), "
            "both EVT and analytic Student-t must satisfy ES_p > VaR_p strictly."
        ),
        "col_check": "Verification Check / Metric",
        "col_measured": "Measured Value",
        "col_err_margin": "Error / Margin",
        "col_tol": "Tolerance / Criterion",
        "col_status": "Status",
        "v1_xi_row": "GPD Shape Recovery: ξ_hat vs 1/ν",
        "v1_t_row": "Standardized Error |t-stat vs 1/ν| (Info)",
        "v1_grad_row": "Pure-NumPy MLE Score Norm ||∇ℓ||_inf",
        "v2_var_row": "EVT VaR ({p:.1f}%) vs Analytic t",
        "v2_es_row": "EVT ES ({p:.1f}%) vs Analytic t",
        "v2_stress_var": "Stress EVT VaR (99.9%) vs Analytic t (Info)",
        "v2_stress_es": "Stress EVT ES (99.9%) vs Analytic t (Info)",
        "v3_sign_est": "Sign(Empirical MEF Slope) == Sign(ξ_hat)",
        "v3_sign_true": "Sign(Empirical MEF Slope) == Sign(1/ν)",
        "v3_slope_comp": "Empirical MEF Slope vs GPD Slope ξ_hat/(1-ξ_hat) (Info)",
        "v4_evt_row": "EVT-GPD: min_p (ES_p - VaR_p) > 0",
        "v4_true_row": "Analytic Student-t: min_p (ES_p - VaR_p) > 0",
        "v4_emp_row": "Empirical Sample: min_p (ES_p - VaR_p) > 0 (Info)",
        "chart_hist_title": "Simulated Daily Loss Distribution & POT Threshold u",
        "chart_loss_axis": "Daily Loss L = -R (%)",
        "chart_density_axis": "Density",
        "chart_surv_title": "Upper Tail Survival P(L > x) (Log Scale)",
        "chart_surv_axis": "Tail Probability P(L > x)",
        "chart_thresh_lbl": "Threshold u = {u:.2f}%",
        "chart_emp_lbl": "Empirical",
        "chart_evt_lbl": "EVT-GPD Fit",
        "chart_true_lbl": "Analytic Student-t",
        "chart_norm_lbl": "Gaussian",
        "chart_me_title": "Mean-Excess Plot e(u) = E[L - u | L > u]",
        "chart_me_x": "Threshold u (%)",
        "chart_me_y": "Mean Excess e(u) (%)",
        "chart_me_emp": "Empirical MEF (±95% CI)",
        "chart_me_wls": "WLS Slope ({m:+.3f})",
        "chart_me_gpd": "GPD Linear MEF",
        "chart_me_true": "Analytic t MEF",
        "chart_stab_title": "Threshold Stability: GPD Shape ξ_hat Across Quantiles",
        "chart_stab_x": "Threshold Quantile q_u (%)",
        "chart_stab_y": "Estimated Shape ξ_hat",
        "chart_true_xi_lbl": "True ξ = 1/ν ({xi:.3f})",
        "chart_sel_q_lbl": "Selected q_u ({q:.1f}%)",
        "chart_prof_title": "Grimshaw 1D Profile Log-Likelihood ℓ_p(θ)",
        "chart_prof_x": "Reduced Parameter θ = ξ / β",
        "chart_prof_y": "Profile Log-Likelihood",
        "chart_qq_title": "GPD Exceedance Q-Q Plot",
        "chart_qq_x": "Theoretical GPD Quantile (%)",
        "chart_qq_y": "Empirical Exceedance Quantile (%)",
        "chart_pp_title": "GPD Exceedance P-P Plot",
        "chart_pp_x": "Empirical CDF",
        "chart_pp_y": "Fitted GPD CDF",
        "chart_var_curve_title": "VaR Across Extreme Confidence Levels",
        "chart_es_curve_title": "Expected Shortfall (ES) Across Extreme Confidence Levels",
        "chart_conf_x": "Confidence Level p (%)",
        "chart_risk_y": "Daily Loss (%)",
        "chart_gap_title": "Focus Comparison at p = {p:.2f}% (ES Strictly Above VaR)",
        "chart_var_lbl": "VaR",
        "chart_es_lbl": "Expected Shortfall (ES)",
    },
    "zh": {
        "page_title": "#34 · 极值理论与尾部风险",
        "app_title": "#34 · 极值理论与尾部风险",
        "app_subtitle": (
            "学生 t 分布厚尾收益模拟（种子 42）、纯 NumPy 超阈值（POT）广义帕累托分布（GPD）极大似然估计、"
            "平均超额函数诊断、EVT VaR / 预期亏空（ES）与解析 t 分位数对比及自动化数值验证。"
        ),
        "lang_label": "Language / 语言",
        "sidebar_header": "厚尾模拟与阈值控制",
        "seed_badge": "固定随机种子：42（结果完全可复现）",
        "preset_label": "尾部形态预设",
        "preset_fat_equity": "典型厚尾股票（ν = 4，默认）",
        "preset_heavy_crisis": "极端重尾风险（ν = 3）",
        "preset_moderate_tails": "中等厚尾（ν = 6）",
        "preset_light_tails": "较轻近似正态尾部（ν = 12）",
        "dgp_section": "学生 t 收益分布参数",
        "n_obs_label": "样本量 N（交易日数）",
        "nu_label": "自由度 ν（理论形状 ξ = 1/ν）",
        "mu_label": "日均收益率 μ（%）",
        "sigma_label": "日度波动率 σ（%）",
        "pot_section": "超阈值法（POT）设置",
        "thresh_q_label": "阈值分位数 q_u（%）",
        "focus_p_label": "重点关注风险置信度 p（%）",
        "verify_expander": "验证容差与组合规模设置",
        "xi_tol_label": "形状参数还原容差 |ξ_hat - 1/ν|",
        "rel_tol_label": "VaR / ES 相对误差容差（%）",
        "notional_label": "组合名义本金（$）",
        "reset_verify_btn": "重置默认容差",
        "guide_expander": "通俗说明：为什么金融风控需要极值理论（EVT）？",
        "guide_body": (
            "**为什么不能只用正态钟形曲线？** 真实金融市场经常出现极端暴跌（*厚尾现象*），传统正态分布"
            "会严重低估小概率巨额亏损。极值理论不强行拟合中间平稳区域，而是直接对最极端的亏损尾部建模。\n\n"
            "- **超阈值法（POT）：** 选取一个较高的亏损阈值 $u$（例如日度亏损的 96% 分位数），只保留超过阈值的部分 "
            "$Y = L - u > 0$。根据 Pickands–Balkema–de Haan 定理，超额损失渐近服从**广义帕累托分布（GPD）**，"
            "由尺度参数 $\\beta > 0$ 与尾部形状指数 $\\xi$ 决定。\n"
            "- **厚尾自由度对应关系（$\\xi = 1/\\nu$）：** 自由度为 $\\nu$ 的学生 $t$ 分布具有幂律尾部 $x^{-\\nu}$，"
            "其理论 GPD 形状参数恰好为 $\\xi = 1/\\nu > 0$。$\\nu$ 越小，尾部越厚，$\\xi$ 越大。\n"
            "- **平均超额图（Mean-Excess Plot）：** 描绘超过阈值 $u$ 后的平均超出额 $E[L - u \\mid L > u]$。"
            "曲线**向上倾斜**代表厚尾（$\\xi > 0$）；水平代表指数尾（$\\xi = 0$）；向下倾斜代表有界尾（$\\xi < 0$）。\n"
            "- **VaR 与预期亏空（ES）：** $\\mathrm{VaR}_p$ 是仅有 $1-p$ 概率被突破的亏损线；"
            "$\\mathrm{ES}_p$（亦称 CVaR）是突破 $\\mathrm{VaR}_p$ 后的*平均*亏损，因此恒满足 $\\mathrm{ES}_p > \\mathrm{VaR}_p$。"
        ),
        "val_error_header": "输入参数校验提示",
        "val_err_n": "样本量 N 至少需要 2,000 个交易日（当前为 {n}）。",
        "val_err_nu": "自由度 ν 至少需要 2.5，以确保方差与预期亏空有限（当前为 {nu:.2f}）。",
        "val_err_sigma": "日度波动率 σ 必须严格大于 0（最低 0.1%）。",
        "val_err_q_range": "阈值分位数 q_u 必须位于 85.0% 与 98.5% 之间。",
        "val_err_p_gt_q": (
            "重点风险置信度 p（{p:.2f}%）必须严格高于阈值分位数 q_u（{q:.2f}%），"
            "以保证 EVT 在阈值之上外推。"
        ),
        "val_err_nu_count": (
            "超过阈值 u 的极端样本过少（N_u = {nu_cnt}，至少需要 50 个）。"
            "请增大样本量 N 或适当降低阈值分位数 q_u。"
        ),
        "val_err_xi_ge1": (
            "估计的 GPD 形状参数 ξ_hat = {xi:.3f} >= 0.98，导致预期亏空发散或不稳定。"
            "请增大样本量 N 或调整阈值分位数。"
        ),
        "kpi_xi": "GPD 形状估计 ξ_hat",
        "kpi_xi_delta": "理论 1/ν = {true:.3f} (误差 {err:+.3f})",
        "kpi_nu_cnt": "超阈值样本数 N_u",
        "kpi_nu_delta": "阈值 u = {u:.2f}% ({q:.1f}% 分位)",
        "kpi_var": "EVT VaR ({p:.1f}%)",
        "kpi_var_delta": "解析 t：{tval:.2f}% ({rel:+.2f}%)",
        "kpi_es": "EVT ES ({p:.1f}%)",
        "kpi_es_delta": "解析 t：{tval:.2f}% ({rel:+.2f}%)",
        "tab_me": "1. 尾部与平均超额诊断",
        "tab_gpd": "2. GPD 极大似然拟合",
        "tab_risk": "3. VaR 与预期亏空 (ES)",
        "tab_verify": "4. 验证面板",
        "me_intro": (
            "查看模拟日度亏损分布、对数坐标尾部生存函数（直观对比厚尾与正态分布的巨大差异），"
            "并通过平均超额图（Mean-Excess Plot）与阈值稳定性图检验阈值 u 的合理性。"
        ),
        "me_tail_title": "模拟日度亏损分布与对数坐标尾部生存概率",
        "me_plot_title": "平均超额函数（MEF）与阈值稳定性诊断",
        "me_plain_note": (
            "**平均超额诊断：** 经验上尾加权回归斜率 = **{emp_slope:+.4f}**"
            "（GPD 理论斜率 ξ_hat / (1 - ξ_hat) = **{gpd_slope:+.4f}**；"
            "学生 t 渐近斜率 1 / (ν - 1) = **{true_slope:+.4f}**）。"
            "斜率为正印证了重尾 Fréchet 吸引域特征。"
        ),
        "gpd_intro": (
            "使用纯 NumPy 实现的 Grimshaw 一维剖面极大似然降维算法（零 SciPy），"
            "对 {nu_cnt:,} 个超额损失样本 Y = L - u > 0 拟合广义帕累托分布，并通过解析梯度检验最优性。"
        ),
        "gpd_table_title": "GPD 极大似然参数还原与诊断表",
        "col_param": "参数 / 统计量",
        "col_ref": "参考基准值",
        "col_est": "GPD 极大似然估计",
        "col_se": "标准误 (SE)",
        "col_ci95": "95% 置信区间",
        "col_note": "误差 / 诊断说明",
        "p_xi": "尾部形状参数 ξ",
        "p_beta": "GPD 尺度参数 β（%）",
        "p_u": "亏损阈值 u（%）",
        "p_nu_cnt": "超阈值样本数 N_u（占比）",
        "p_ll": "GPD 对数似然 ℓ(ξ, β)",
        "p_grad": "似然得分梯度 ||∇ℓ||_inf",
        "gpd_diag_note": (
            "**学生 t 尺度映射：** 模拟亏损满足 L = -μ + s · t_ν，其中尺度 "
            "s = σ √((ν - 2)/ν) = **{s_pct:.4f}%**，确保日度波动率严格等于 **{sig_pct:.2f}%**。"
            "在阈值 u = {u:.3f}% 处经验超尾率为 {pu:.2%}，MLE 处梯度范数为 `{gnorm:.2e}`。"
        ),
        "gpd_charts_title": "Grimshaw 一维剖面似然曲线与超额损失拟合优度（Q-Q / P-P 图）",
        "risk_intro": (
            "将 EVT-GPD 尾部风险估计与精确解析学生 t 基准、历史经验分位数及朴素正态模型进行对比。"
            "可以看到 EVT 在极高置信度下依然紧贴真实厚尾风险，而正态模型严重低估极端亏损。"
        ),
        "risk_focus_title": "重点置信度 p = {p:.2f}% 风险对比（组合规模 = ${notional:,.0f}）",
        "risk_table_title": "多置信度尾部风险指标对比（日度亏损 %）",
        "col_conf": "置信度 p",
        "col_model": "风险模型",
        "col_var_pct": "VaR (%)",
        "col_var_rel": "VaR 相对误差",
        "col_es_pct": "ES (%)",
        "col_es_rel": "ES 相对误差",
        "col_es_gap": "ES - VaR (%)",
        "col_var_usd": "VaR ($)",
        "col_es_usd": "ES ($)",
        "mod_true_t": "解析学生 t（真值）",
        "mod_evt": "EVT-GPD（超阈值 MLE）",
        "mod_emp": "历史经验分位",
        "mod_norm": "正态分布（朴素）",
        "risk_plain_note": (
            "**置信度 p = {p:.2f}% 风险解读：** 真实学生 t 预期亏空（ES）为 **{t_es:.2f}%**（${t_es_usd:,.0f}）。"
            "EVT-GPD 估计为 **{evt_es:.2f}%**（相对误差 {evt_rel:+.2f}%），而朴素正态模型仅给出 "
            "**{norm_es:.2f}%**（误差 {norm_rel:+.2f}%，严重低估尾部风险）。"
        ),
        "risk_charts_title": "极端置信度下的 VaR 与预期亏空（ES）曲线对比",
        "verify_intro": (
            "自动化验证面板逐项核验：GPD 形状参数 ξ 对 1/ν 的还原精度、EVT VaR 与 ES 相对解析学生 t 的误差、"
            "平均超额图斜率符号与 ξ 符号的一致性，以及所有置信度下 ES > VaR 严格成立。"
        ),
        "verify_all_pass": "全部 4 项验证测试均通过",
        "verify_some_fail": "部分验证项未达标 — 请查看下方详细说明",
        "status_pass": "通过",
        "status_fail": "未通过",
        "info_lbl": "参考",
        "v1_title": "验证 1 — GPD 形状参数 ξ 还原 1/ν 与 MLE 得分最优性",
        "v1_desc": (
            "拟合的 GPD 形状参数 ξ_hat 必须在容差 |ξ_hat - 1/ν| <= {tol:.3f} 内还原学生 t 理论尾部指数 1/ν，"
            "且极大似然一阶得分梯度趋近于 0。"
        ),
        "v2_title": "验证 2 — EVT VaR 与预期亏空（ES）相对解析学生 t 误差",
        "v2_desc": (
            "在标准高尾置信度（99.0% 与 99.5%）下，EVT 的 VaR 与 ES 相对精确解析学生 t 真值的误差"
            "应控制在 ±{tol:.1f}% 以内（同时列出 99.9% 极端压力位作为参考）。"
        ),
        "v3_title": "验证 3 — 平均超额图斜率符号与 ξ 符号一致",
        "v3_desc": (
            "经验上尾平均超额函数的回归斜率符号必须与估计形状 ξ_hat 及理论指数 1/ν 符号一致"
            "（厚尾学生 t 分布均为正斜率）。"
        ),
        "v4_title": "验证 4 — 预期亏空严格大于在险价值（ES > VaR 恒成立）",
        "v4_desc": (
            "在整个尾部置信度网格（98.5%、99.0%、99.5%、99.9% 及当前关注置信度 p）上，"
            "EVT 与解析学生 t 均必须严格满足 ES_p > VaR_p。"
        ),
        "col_check": "校验项目 / 指标",
        "col_measured": "实测计算值",
        "col_err_margin": "误差 / 余量",
        "col_tol": "容差 / 判定标准",
        "col_status": "状态",
        "v1_xi_row": "GPD 形状参数还原：ξ_hat vs 1/ν",
        "v1_t_row": "标准化误差 |t 统计量 vs 1/ν|（参考）",
        "v1_grad_row": "纯 NumPy MLE 得分梯度范数 ||∇ℓ||_inf",
        "v2_var_row": "EVT VaR ({p:.1f}%) vs 解析学生 t",
        "v2_es_row": "EVT ES ({p:.1f}%) vs 解析学生 t",
        "v2_stress_var": "极端压力 EVT VaR (99.9%) vs 解析 t（参考）",
        "v2_stress_es": "极端压力 EVT ES (99.9%) vs 解析 t（参考）",
        "v3_sign_est": "Sign(经验 MEF 斜率) == Sign(ξ_hat)",
        "v3_sign_true": "Sign(经验 MEF 斜率) == Sign(1/ν)",
        "v3_slope_comp": "经验 MEF 斜率 vs GPD 理论斜率 ξ_hat/(1-ξ_hat)（参考）",
        "v4_evt_row": "EVT-GPD：min_p (ES_p - VaR_p) > 0",
        "v4_true_row": "解析学生 t：min_p (ES_p - VaR_p) > 0",
        "v4_emp_row": "历史经验样本：min_p (ES_p - VaR_p) > 0（参考）",
        "chart_hist_title": "模拟日度亏损分布与超阈值线 u",
        "chart_loss_axis": "日度亏损 L = -R (%)",
        "chart_density_axis": "概率密度",
        "chart_surv_title": "上尾生存概率 P(L > x)（对数坐标）",
        "chart_surv_axis": "尾部超越概率 P(L > x)",
        "chart_thresh_lbl": "阈值 u = {u:.2f}%",
        "chart_emp_lbl": "经验分布",
        "chart_evt_lbl": "EVT-GPD 拟合",
        "chart_true_lbl": "解析学生 t",
        "chart_norm_lbl": "正态分布",
        "chart_me_title": "平均超额图 e(u) = E[L - u | L > u]",
        "chart_me_x": "亏损阈值 u (%)",
        "chart_me_y": "平均超额损失 e(u) (%)",
        "chart_me_emp": "经验平均超额 (±95% CI)",
        "chart_me_wls": "加权回归斜率 ({m:+.3f})",
        "chart_me_gpd": "GPD 线性平均超额",
        "chart_me_true": "解析学生 t 平均超额",
        "chart_stab_title": "阈值稳定性：不同分位数下的 GPD 形状估计 ξ_hat",
        "chart_stab_x": "阈值分位数 q_u (%)",
        "chart_stab_y": "估计形状参数 ξ_hat",
        "chart_true_xi_lbl": "理论 ξ = 1/ν ({xi:.3f})",
        "chart_sel_q_lbl": "当前阈值 q_u ({q:.1f}%)",
        "chart_prof_title": "Grimshaw 一维剖面对数似然 ℓ_p(θ)",
        "chart_prof_x": "降维参数 θ = ξ / β",
        "chart_prof_y": "剖面对数似然值",
        "chart_qq_title": "GPD 超额损失 Q-Q 图",
        "chart_qq_x": "理论 GPD 分位数 (%)",
        "chart_qq_y": "经验超额分位数 (%)",
        "chart_pp_title": "GPD 超额损失 P-P 图",
        "chart_pp_x": "经验累计分布 (CDF)",
        "chart_pp_y": "拟合 GPD 累计分布 (CDF)",
        "chart_var_curve_title": "极端置信度下的 VaR 对比曲线",
        "chart_es_curve_title": "极端置信度下的预期亏空 (ES) 对比曲线",
        "chart_conf_x": "置信度 p (%)",
        "chart_risk_y": "日度亏损 (%)",
        "chart_gap_title": "p = {p:.2f}% 风险对比（ES 严格高于 VaR）",
        "chart_var_lbl": "VaR",
        "chart_es_lbl": "预期亏空 (ES)",
    },
}

assert set(TRANSLATIONS["en"].keys()) == set(
    TRANSLATIONS["zh"].keys()
), "Translation dictionaries must have identical key sets."


# ---------------------------------------------------------------------------
# Pure-Math Special Functions: Student-t & Normal CDF / Quantile / ES (No SciPy)
# ---------------------------------------------------------------------------
def _betacf(a: float, b: float, x: float) -> float:
    """Lentz's continued fraction for the regularized incomplete beta function."""
    max_iter = 250
    eps = 3.0e-13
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


def student_t_pdf(x: float, nu: float) -> float:
    """Standard Student-t density f_nu(x)."""
    log_c = math.lgamma(0.5 * (nu + 1.0)) - math.lgamma(0.5 * nu) - 0.5 * math.log(nu * math.pi)
    return math.exp(log_c - 0.5 * (nu + 1.0) * math.log1p((x * x) / nu))


def student_t_sf(x: float, nu: float) -> float:
    """Exact upper-tail survival probability P(T > x) for standard Student-t."""
    if x == 0.0:
        return 0.5
    z = nu / (nu + x * x)
    tail = 0.5 * _reg_incomplete_beta(0.5 * nu, 0.5, z)
    return tail if x > 0.0 else (1.0 - tail)


def student_t_quantile(p: float, nu: float) -> float:
    """Exact standard Student-t quantile F_nu^{-1}(p) via bisection."""
    if p <= 0.0:
        return -float("inf")
    if p >= 1.0:
        return float("inf")
    if abs(p - 0.5) < 1e-15:
        return 0.0
    if p < 0.5:
        return -student_t_quantile(1.0 - p, nu)

    target_sf = 1.0 - p
    lo = 0.0
    hi = 4.0
    while student_t_sf(hi, nu) > target_sf:
        hi *= 2.0
        if hi > 1.0e8:
            break
    for _ in range(75):
        mid = 0.5 * (lo + hi)
        if student_t_sf(mid, nu) > target_sf:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def analytic_t_var_es(p: float, nu: float, mu: float, sigma: float) -> tuple[float, float]:
    """
    Exact analytic VaR and Expected Shortfall for Student-t losses L = -R,
    where R = mu + s * t_nu with s = sigma * sqrt((nu - 2) / nu).
    """
    scale_s = sigma * math.sqrt((nu - 2.0) / nu)
    q_p = student_t_quantile(p, nu)
    f_q = student_t_pdf(q_p, nu)
    es_std = ((nu + q_p * q_p) / (nu - 1.0)) * (f_q / (1.0 - p))
    var_val = -mu + scale_s * q_p
    es_val = -mu + scale_s * es_std
    return var_val, es_val


def analytic_t_mean_excess(u: float, nu: float, mu: float, sigma: float) -> float:
    """Exact analytic Student-t mean excess E[L - u | L > u]."""
    scale_s = sigma * math.sqrt((nu - 2.0) / nu)
    x = (u + mu) / scale_s
    sf = student_t_sf(x, nu)
    if sf <= 1e-300:
        return max(0.0, (u + mu) / (nu - 1.0))
    es_std = ((nu + x * x) / (nu - 1.0)) * (student_t_pdf(x, nu) / sf)
    return scale_s * (es_std - x)


def normal_var_es(p: float, mu: float, sigma: float) -> tuple[float, float]:
    """Exact Gaussian VaR and ES for losses L ~ N(-mu, sigma^2)."""
    z_p = normal_quantile(p)
    phi_z = math.exp(-0.5 * z_p * z_p) / math.sqrt(2.0 * math.pi)
    var_val = -mu + sigma * z_p
    es_val = -mu + sigma * (phi_z / (1.0 - p))
    return var_val, es_val


# ---------------------------------------------------------------------------
# Pure-NumPy POT-GPD Maximum Likelihood Estimator (Grimshaw 1993 Reduction)
# ---------------------------------------------------------------------------
def _gpd_loglik(y: np.ndarray, xi: float, beta: float) -> float:
    """Evaluate exact GPD log-likelihood for exceedances y > 0."""
    if beta <= 0.0:
        return -float("inf")
    n = len(y)
    if abs(xi) < 1e-9:
        return float(-n * math.log(beta) - np.sum(y) / beta)
    z = 1.0 + (xi / beta) * y
    if float(np.min(z)) <= 0.0:
        return -float("inf")
    return float(-n * math.log(beta) - (1.0 + 1.0 / xi) * np.sum(np.log(z)))


def _gpd_score_and_hessian(
    y: np.ndarray, xi: float, beta: float
) -> tuple[np.ndarray, np.ndarray]:
    """Analytical score vector and observed Hessian (with Smith fallback near xi=0)."""
    n = len(y)
    if abs(xi) < 1e-3:
        # Exact score at/near xi = 0 using stable series
        u = y / beta
        g_beta = (-n + float(np.sum(u))) / beta
        g_xi = float(np.sum(0.5 * u * u - u)) if abs(xi) < 1e-9 else (
            float(np.sum(np.log1p(xi * u))) / (xi * xi)
            - (1.0 + 1.0 / xi) * float(np.sum(u / (1.0 + xi * u)))
        )
        grad = np.array([g_xi, g_beta], dtype=float)
        # Closed-form Smith (1987) expected Fisher information (exact at xi -> 0)
        denom = (1.0 + xi) * (1.0 + 2.0 * xi)
        info = (n / denom) * np.array(
            [[2.0, 1.0 / beta], [1.0 / beta, (1.0 + xi) / (beta * beta)]],
            dtype=float,
        )
        return grad, -info

    z = 1.0 + (xi / beta) * y
    r = y / (beta + xi * y)
    sum_log_z = float(np.sum(np.log(z)))
    sum_r = float(np.sum(r))
    sum_r2 = float(np.sum(r * r))
    sum_r_div = float(np.sum(r / (beta + xi * y)))

    g_xi = sum_log_z / (xi * xi) - (1.0 + 1.0 / xi) * sum_r
    g_beta = (-n + (1.0 + xi) * sum_r) / beta
    grad = np.array([g_xi, g_beta], dtype=float)

    h_xx = (
        -2.0 * sum_log_z / (xi ** 3)
        + 2.0 * sum_r / (xi * xi)
        + (1.0 + 1.0 / xi) * sum_r2
    )
    h_xb = (sum_r - (1.0 + xi) * sum_r2) / beta
    h_bb = (n - (1.0 + xi) * sum_r) / (beta * beta) - ((1.0 + xi) / beta) * sum_r_div
    hess = np.array([[h_xx, h_xb], [h_xb, h_bb]], dtype=float)
    return grad, hess


def fit_gpd_mle(exceedances: np.ndarray) -> dict[str, Any]:
    """
    Pure-NumPy Maximum Likelihood Estimation for GPD(xi, beta) using Grimshaw's (1993)
    exact 1D profile-likelihood reduction in theta = xi / beta.
    """
    y = np.asarray(exceedances, dtype=float)
    y = y[y > 1e-15]
    n = len(y)
    y_mean = float(np.mean(y))
    y_max = float(np.max(y))

    def eval_theta(theta: float) -> tuple[float, float, float, float]:
        """Return (h_val, xi, beta, profile_ll) at theta = xi / beta."""
        if abs(theta) < 1e-12:
            return 0.0, 0.0, y_mean, -n * math.log(y_mean) - n
        z = 1.0 + theta * y
        if float(np.min(z)) <= 0.0:
            return float("nan"), float("nan"), float("nan"), -float("inf")
        xi_t = float(np.mean(np.log(z)))
        beta_t = xi_t / theta
        if beta_t <= 0.0:
            return float("nan"), xi_t, beta_t, -float("inf")
        w_t = float(np.mean(1.0 / z))
        h_val = (1.0 + xi_t) * w_t - 1.0
        ll_t = -n * math.log(beta_t) - n * xi_t - n
        return h_val, xi_t, beta_t, ll_t

    # Build positive upper bound where h(theta) < 0
    theta_hi = 10.0 / max(y_mean, 1e-12)
    for _ in range(40):
        hv, _, _, _ = eval_theta(theta_hi)
        if not math.isnan(hv) and hv < 0.0:
            break
        theta_hi *= 2.0

    # Negative grid inside (-1 / y_max, 0) and positive grid inside (0, theta_hi)
    eps_neg = 1e-9 / y_max
    span_neg = (1.0 / y_max) - eps_neg
    neg_offsets = np.geomspace(1e-10, 1.0 - 1e-7, 140) * span_neg
    theta_neg = -1.0 / y_max + neg_offsets
    theta_pos = np.geomspace(1e-10 / max(y_mean, 1e-12), theta_hi, 260)

    candidates: list[tuple[float, float, float, float]] = []
    # Exponential candidate (theta = 0)
    candidates.append((0.0, 0.0, y_mean, -n * math.log(y_mean) - n))

    def scan_and_bisect(grid: np.ndarray) -> None:
        h_vals = np.empty(len(grid), dtype=float)
        for i, th in enumerate(grid):
            hv, _, _, _ = eval_theta(float(th))
            h_vals[i] = hv
        for i in range(len(grid) - 1):
            ha, hb = h_vals[i], h_vals[i + 1]
            if math.isnan(ha) or math.isnan(hb):
                continue
            if ha == 0.0:
                _, xi_c, b_c, ll_c = eval_theta(float(grid[i]))
                candidates.append((float(grid[i]), xi_c, b_c, ll_c))
            elif ha * hb < 0.0:
                lo_t, hi_t = float(grid[i]), float(grid[i + 1])
                h_lo = ha
                for _ in range(85):
                    mid_t = 0.5 * (lo_t + hi_t)
                    h_mid, _, _, _ = eval_theta(mid_t)
                    if math.isnan(h_mid):
                        break
                    if h_lo * h_mid <= 0.0:
                        hi_t = mid_t
                    else:
                        lo_t = mid_t
                        h_lo = h_mid
                root_t = 0.5 * (lo_t + hi_t)
                _, xi_c, b_c, ll_c = eval_theta(root_t)
                if not math.isnan(ll_c):
                    candidates.append((root_t, xi_c, b_c, ll_c))

    scan_and_bisect(theta_neg)
    scan_and_bisect(theta_pos)

    # Filter to regular MLE domain (xi > -0.5) and select highest log-likelihood
    regular = [c for c in candidates if c[1] > -0.5 and math.isfinite(c[3])]
    pool = regular if regular else [c for c in candidates if math.isfinite(c[3])]
    best_theta, xi_hat, beta_hat, ll_best = max(pool, key=lambda item: item[3])

    # Recompute exact log-likelihood, analytical score, and covariance matrix
    ll_exact = _gpd_loglik(y, xi_hat, beta_hat)
    grad, hess = _gpd_score_and_hessian(y, xi_hat, beta_hat)
    grad_norm = float(np.max(np.abs(grad)))

    # Observed Fisher covariance with Smith (1987) fallback if non-PD
    info_obs = -hess
    cov_mat: np.ndarray
    try:
        eigs = np.linalg.eigvalsh(info_obs)
        if float(eigs.min()) > 1e-12:
            cov_mat = np.linalg.inv(info_obs)
        else:
            raise np.linalg.LinAlgError("Non-PD observed information")
    except np.linalg.LinAlgError:
        denom_s = max(1.0 + xi_hat, 1e-4)
        cov_mat = (denom_s / n) * np.array(
            [
                [denom_s, -beta_hat],
                [-beta_hat, 2.0 * beta_hat * beta_hat],
            ],
            dtype=float,
        )

    se_xi = math.sqrt(max(0.0, float(cov_mat[0, 0])))
    se_beta = math.sqrt(max(0.0, float(cov_mat[1, 1])))

    # Profile curve for visualization around best_theta
    th_span_lo = max(-0.85 / y_max, best_theta - 3.5 * abs(best_theta) - 0.15 / y_mean)
    th_span_hi = best_theta + 3.5 * abs(best_theta) + 0.35 / y_mean
    prof_thetas = np.linspace(th_span_lo, th_span_hi, 180)
    prof_lls = np.array([eval_theta(float(th))[3] for th in prof_thetas], dtype=float)

    return {
        "n_exceed": n,
        "theta_hat": best_theta,
        "xi_hat": xi_hat,
        "beta_hat": beta_hat,
        "se_xi": se_xi,
        "se_beta": se_beta,
        "cov": cov_mat,
        "log_likelihood": ll_exact,
        "grad_norm": grad_norm,
        "prof_thetas": prof_thetas,
        "prof_lls": prof_lls,
    }


def evt_var_es(
    p: float,
    u: float,
    n_total: int,
    n_exceed: int,
    xi: float,
    beta: float,
) -> tuple[float, float]:
    """Compute POT-GPD VaR and Expected Shortfall at confidence level p."""
    ratio = (n_total / n_exceed) * (1.0 - p)
    if abs(xi) < 1e-8:
        var_val = u - beta * math.log(ratio)
        es_val = var_val + beta
    else:
        var_val = u + (beta / xi) * (ratio ** (-xi) - 1.0)
        es_val = var_val + (beta + xi * (var_val - u)) / (1.0 - xi)
    return var_val, es_val


def gpd_cdf(y: np.ndarray, xi: float, beta: float) -> np.ndarray:
    """Evaluate GPD CDF at exceedances y >= 0."""
    if abs(xi) < 1e-8:
        return 1.0 - np.exp(-y / beta)
    base = np.maximum(1.0 + (xi / beta) * y, 1e-15)
    return 1.0 - np.power(base, -1.0 / xi)


def gpd_quantile(q: np.ndarray, xi: float, beta: float) -> np.ndarray:
    """Evaluate GPD quantile function for probabilities q in (0, 1)."""
    if abs(xi) < 1e-8:
        return -beta * np.log(1.0 - q)
    return (beta / xi) * (np.power(1.0 - q, -xi) - 1.0)


def empirical_var_es(losses: np.ndarray, p: float) -> tuple[float, float]:
    """Compute historical empirical VaR and ES from simulated losses."""
    var_val = float(np.quantile(losses, p))
    tail = losses[losses > var_val]
    es_val = float(np.mean(tail)) if len(tail) > 0 else var_val
    return var_val, es_val


# ---------------------------------------------------------------------------
# Diagnostics: Mean-Excess Function & Threshold Stability
# ---------------------------------------------------------------------------
def compute_mean_excess_diagnostics(
    losses: np.ndarray,
    thresh_q: float,
    nu: float,
    mu: float,
    sigma: float,
) -> dict[str, Any]:
    """Compute empirical MEF, WLS upper-tail slope, and analytic Student-t MEF curve."""
    n_obs = len(losses)
    q_max = min(0.992, 1.0 - 45.0 / n_obs)
    q_min = min(0.80, thresh_q - 0.08)
    q_grid = np.linspace(max(0.75, q_min), max(q_max, q_min + 0.04), 34)

    u_grid: list[float] = []
    me_vals: list[float] = []
    me_ses: list[float] = []
    counts: list[int] = []
    true_me_vals: list[float] = []

    for qv in q_grid:
        u_k = float(np.quantile(losses, qv))
        exc = losses[losses > u_k] - u_k
        cnt = len(exc)
        if cnt < 30:
            continue
        u_grid.append(u_k)
        me_vals.append(float(np.mean(exc)))
        me_ses.append(float(np.std(exc, ddof=1)) / math.sqrt(cnt))
        counts.append(cnt)
        true_me_vals.append(analytic_t_mean_excess(u_k, nu, mu, sigma))

    u_arr = np.asarray(u_grid, dtype=float)
    me_arr = np.asarray(me_vals, dtype=float)
    se_arr = np.asarray(me_ses, dtype=float)
    cnt_arr = np.asarray(counts, dtype=float)
    true_me_arr = np.asarray(true_me_vals, dtype=float)

    # Fit Weighted Least Squares (weights = 1 / SE^2) on upper tail where u >= 85% quantile
    u_fit_start = float(np.quantile(losses, max(0.85, thresh_q - 0.08)))
    mask = u_arr >= u_fit_start
    if int(np.sum(mask)) < 4:
        mask = np.ones(len(u_arr), dtype=bool)

    ux = u_arr[mask]
    my = me_arr[mask]
    w = 1.0 / np.maximum(se_arr[mask] ** 2, 1e-12)
    w_sum = float(np.sum(w))
    ux_bar = float(np.sum(w * ux) / w_sum)
    my_bar = float(np.sum(w * my) / w_sum)
    denom = float(np.sum(w * (ux - ux_bar) ** 2))
    slope = float(np.sum(w * (ux - ux_bar) * (my - my_bar)) / denom) if denom > 0.0 else 0.0
    intercept = my_bar - slope * ux_bar

    return {
        "u_grid": u_arr,
        "me_vals": me_arr,
        "me_ses": se_arr,
        "counts": cnt_arr,
        "true_me_vals": true_me_arr,
        "wls_slope": slope,
        "wls_intercept": intercept,
        "wls_u_fit": ux,
    }


def compute_threshold_stability(losses: np.ndarray) -> dict[str, Any]:
    """Fit GPD across a sequence of threshold quantiles to inspect parameter stability."""
    n_obs = len(losses)
    q_hi = min(0.985, 1.0 - 80.0 / n_obs)
    q_grid = np.linspace(0.90, max(0.92, q_hi), 15)

    qs: list[float] = []
    xis: list[float] = []
    se_xis: list[float] = []
    for qv in q_grid:
        u_k = float(np.quantile(losses, qv))
        exc = losses[losses > u_k] - u_k
        if len(exc) < 60:
            continue
        fit_k = fit_gpd_mle(exc)
        qs.append(qv * 100.0)
        xis.append(fit_k["xi_hat"])
        se_xis.append(fit_k["se_xi"])

    return {
        "q_pct": np.asarray(qs, dtype=float),
        "xi_hats": np.asarray(xis, dtype=float),
        "se_xis": np.asarray(se_xis, dtype=float),
    }


# ---------------------------------------------------------------------------
# Input Validation & Simulation Wrapper
# ---------------------------------------------------------------------------
def validate_inputs(
    n_obs: int,
    nu: float,
    sigma_pct: float,
    thresh_q_pct: float,
    focus_p_pct: float,
    t: dict[str, str],
) -> tuple[bool, list[str]]:
    """Validate user inputs and return (is_valid, error_messages)."""
    errors: list[str] = []
    if n_obs < 2000:
        errors.append(t["val_err_n"].format(n=n_obs))
    if nu < 2.5:
        errors.append(t["val_err_nu"].format(nu=nu))
    if sigma_pct < 0.1:
        errors.append(t["val_err_sigma"])
    if not (85.0 <= thresh_q_pct <= 98.5):
        errors.append(t["val_err_q_range"])
    if focus_p_pct <= thresh_q_pct:
        errors.append(t["val_err_p_gt_q"].format(p=focus_p_pct, q=thresh_q_pct))
    return (len(errors) == 0), errors


def simulate_student_t_losses(
    n_obs: int,
    nu: float,
    mu_pct: float,
    sigma_pct: float,
    seed: int = SEED,
) -> dict[str, Any]:
    """Simulate Student-t daily returns and losses (L = -R) with fixed seed 42."""
    rng = np.random.default_rng(seed)
    mu = mu_pct / 100.0
    sigma = sigma_pct / 100.0
    scale_s = sigma * math.sqrt((nu - 2.0) / nu)

    t_draws = rng.standard_t(df=nu, size=n_obs)
    returns = mu + scale_s * t_draws
    losses = -returns

    return {
        "returns": returns,
        "losses": losses,
        "mu": mu,
        "sigma": sigma,
        "scale_s": scale_s,
        "nu": nu,
        "true_xi": 1.0 / nu,
    }


# ---------------------------------------------------------------------------
# UI & Matplotlib Formatting Helpers
# ---------------------------------------------------------------------------
def configure_matplotlib_fonts(lang: str) -> dict[str, str]:
    """Configure matplotlib fonts cleanly with CJK detection and safe fallback."""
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
    """Render a clean Markdown table without pandas."""
    align_map = {"l": ":---", "r": "---:", "c": ":---:"}
    sep = [align_map.get(a, "---") for a in alignments]
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(sep) + " |"]
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Matplotlib Charts
# ---------------------------------------------------------------------------
def plot_loss_and_tail_survival(
    losses: np.ndarray,
    u: float,
    gpd: dict[str, Any],
    sim: dict[str, Any],
    ct: dict[str, str],
) -> plt.Figure:
    """Left: loss histogram with POT threshold. Right: log-scale survival tail comparison."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.1))

    loss_pct = losses * 100.0
    u_pct = u * 100.0

    # Left: clipped histogram for readability (0.5% to 99.8% quantiles)
    lo_clip = float(np.quantile(loss_pct, 0.002))
    hi_clip = float(np.quantile(loss_pct, 0.998))
    vis_losses = loss_pct[(loss_pct >= lo_clip) & (loss_pct <= hi_clip)]

    ax1.hist(vis_losses, bins=60, density=True, color="#9ECAE9", edgecolor="none", alpha=0.8)
    tail_vis = vis_losses[vis_losses >= u_pct]
    if len(tail_vis) > 0:
        ax1.hist(tail_vis, bins=24, density=True, color="#E45756", edgecolor="none", alpha=0.65)
    ax1.axvline(
        u_pct,
        color="#B22222",
        lw=1.8,
        ls="--",
        label=ct["chart_thresh_lbl"].format(u=u_pct),
    )
    ax1.set_xlabel(ct["chart_loss_axis"], fontsize=9.5)
    ax1.set_ylabel(ct["chart_density_axis"], fontsize=9.5)
    ax1.set_title(ct["chart_hist_title"], fontsize=10.8, fontweight="bold")
    ax1.legend(frameon=False, fontsize=8.8)
    ax1.grid(alpha=0.25)

    # Right: Upper-tail survival P(L > x) on log scale for x >= u
    n_obs = len(losses)
    exc_sorted = np.sort(losses[losses > u])
    n_u = len(exc_sorted)
    emp_sf = (np.arange(n_u, 0, -1, dtype=float) - 0.5) / n_obs

    x_hi = float(np.quantile(losses, 0.9997))
    x_grid = np.linspace(u, max(x_hi, exc_sorted[-1]), 200)
    pu = n_u / n_obs
    evt_sf = pu * (1.0 - gpd_cdf(x_grid - u, gpd["xi_hat"], gpd["beta_hat"]))

    scale_s = sim["scale_s"]
    mu = sim["mu"]
    sigma = sim["sigma"]
    nu = sim["nu"]

    true_sf = np.array([student_t_sf((float(xv) + mu) / scale_s, nu) for xv in x_grid])
    norm_sf = np.array([normal_sf((float(xv) + mu) / sigma) for xv in x_grid])

    ax2.semilogy(
        exc_sorted * 100.0,
        emp_sf,
        "o",
        ms=2.6,
        alpha=0.55,
        color="#4C78A8",
        label=ct["chart_emp_lbl"],
    )
    ax2.semilogy(x_grid * 100.0, evt_sf, "-", lw=2.1, color="#E45756", label=ct["chart_evt_lbl"])
    ax2.semilogy(
        x_grid * 100.0,
        true_sf,
        "--",
        lw=1.8,
        color="#111111",
        label=ct["chart_true_lbl"],
    )
    valid_n = norm_sf >= max(1e-6, float(np.min(emp_sf)) * 0.2)
    if np.any(valid_n):
        ax2.semilogy(
            x_grid[valid_n] * 100.0,
            norm_sf[valid_n],
            ":",
            lw=1.8,
            color="#54A24B",
            label=ct["chart_norm_lbl"],
        )
    ax2.set_ylim(max(1e-5, float(np.min(emp_sf)) * 0.5), pu * 1.4)
    ax2.set_xlabel(ct["chart_loss_axis"], fontsize=9.5)
    ax2.set_ylabel(ct["chart_surv_axis"], fontsize=9.5)
    ax2.set_title(ct["chart_surv_title"], fontsize=10.8, fontweight="bold")
    ax2.legend(frameon=False, fontsize=8.5)
    ax2.grid(True, which="both", alpha=0.25)

    fig.tight_layout()
    return fig


def plot_mean_excess_and_stability(
    me_diag: dict[str, Any],
    stab: dict[str, Any],
    u: float,
    thresh_q_pct: float,
    gpd: dict[str, Any],
    true_xi: float,
    ct: dict[str, str],
) -> plt.Figure:
    """Left: Mean-Excess plot with WLS, GPD, and Analytic t lines. Right: Threshold stability."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.2))

    u_pct = me_diag["u_grid"] * 100.0
    me_pct = me_diag["me_vals"] * 100.0
    se_pct = me_diag["me_ses"] * 100.0
    true_me_pct = me_diag["true_me_vals"] * 100.0

    ax1.errorbar(
        u_pct,
        me_pct,
        yerr=1.96 * se_pct,
        fmt="o",
        ms=4.0,
        color="#4C78A8",
        ecolor="#9ECAE9",
        capsize=2.5,
        label=ct["chart_me_emp"],
    )
    ux_fit = me_diag["wls_u_fit"]
    y_wls = (me_diag["wls_intercept"] + me_diag["wls_slope"] * ux_fit) * 100.0
    ax1.plot(
        ux_fit * 100.0,
        y_wls,
        "-",
        lw=2.0,
        color="#F58518",
        label=ct["chart_me_wls"].format(m=me_diag["wls_slope"]),
    )

    # Fitted GPD linear MEF for u_grid >= u
    u_gpd = me_diag["u_grid"][me_diag["u_grid"] >= u]
    if len(u_gpd) >= 2 and gpd["xi_hat"] < 0.98:
        me_gpd = ((gpd["beta_hat"] + gpd["xi_hat"] * (u_gpd - u)) / (1.0 - gpd["xi_hat"])) * 100.0
        ax1.plot(u_gpd * 100.0, me_gpd, "--", lw=2.0, color="#E45756", label=ct["chart_me_gpd"])

    ax1.plot(u_pct, true_me_pct, ":", lw=1.8, color="#111111", label=ct["chart_me_true"])
    ax1.axvline(u * 100.0, color="#888888", lw=1.0, ls=":")
    ax1.set_xlabel(ct["chart_me_x"], fontsize=9.5)
    ax1.set_ylabel(ct["chart_me_y"], fontsize=9.5)
    ax1.set_title(ct["chart_me_title"], fontsize=10.6, fontweight="bold")
    ax1.legend(frameon=False, fontsize=8.0)
    ax1.grid(alpha=0.25)

    # Right: Threshold stability of xi_hat
    q_arr = stab["q_pct"]
    xi_arr = stab["xi_hats"]
    se_arr = stab["se_xis"]
    ax2.fill_between(
        q_arr,
        xi_arr - 1.96 * se_arr,
        xi_arr + 1.96 * se_arr,
        color="#4C78A8",
        alpha=0.20,
    )
    ax2.plot(q_arr, xi_arr, "o-", color="#4C78A8", lw=1.8, ms=4.5, label="ξ_hat (±95% CI)")
    ax2.axhline(
        true_xi,
        color="#E45756",
        lw=1.6,
        ls="--",
        label=ct["chart_true_xi_lbl"].format(xi=true_xi),
    )
    ax2.axvline(
        thresh_q_pct,
        color="#54A24B",
        lw=1.4,
        ls=":",
        label=ct["chart_sel_q_lbl"].format(q=thresh_q_pct),
    )
    ax2.set_xlabel(ct["chart_stab_x"], fontsize=9.5)
    ax2.set_ylabel(ct["chart_stab_y"], fontsize=9.5)
    ax2.set_title(ct["chart_stab_title"], fontsize=10.6, fontweight="bold")
    ax2.legend(frameon=False, fontsize=8.2)
    ax2.grid(alpha=0.25)

    fig.tight_layout()
    return fig


def plot_gpd_diagnostics(
    exceedances: np.ndarray,
    gpd: dict[str, Any],
    ct: dict[str, str],
) -> plt.Figure:
    """Three-panel GPD MLE diagnostic: Grimshaw profile LL, Q-Q plot, and P-P plot."""
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(11.2, 3.8))

    # Panel 1: Profile Log-Likelihood in theta = xi / beta
    valid = np.isfinite(gpd["prof_lls"])
    ax1.plot(gpd["prof_thetas"][valid], gpd["prof_lls"][valid], color="#4C78A8", lw=2.0)
    ax1.axvline(gpd["theta_hat"], color="#E45756", lw=1.4, ls="--")
    ax1.plot([gpd["theta_hat"]], [gpd["log_likelihood"]], "o", color="#E45756", ms=6)
    ax1.set_xlabel(ct["chart_prof_x"], fontsize=9.0)
    ax1.set_ylabel(ct["chart_prof_y"], fontsize=9.0)
    ax1.set_title(ct["chart_prof_title"], fontsize=10.0, fontweight="bold")
    ax1.grid(alpha=0.25)

    # Panel 2: Q-Q Plot
    y_sorted = np.sort(exceedances)
    n = len(y_sorted)
    probs = (np.arange(1, n + 1, dtype=float) - 0.5) / n
    theo_q = gpd_quantile(probs, gpd["xi_hat"], gpd["beta_hat"]) * 100.0
    emp_q = y_sorted * 100.0

    ax2.scatter(theo_q, emp_q, s=14, alpha=0.6, color="#4C78A8", edgecolors="none")
    hi_lim = float(np.quantile(np.concatenate([theo_q, emp_q]), 0.995))
    ax2.plot([0.0, hi_lim], [0.0, hi_lim], color="#E45756", lw=1.4, ls="--")
    ax2.set_xlim(0.0, hi_lim * 1.05)
    ax2.set_ylim(0.0, hi_lim * 1.05)
    ax2.set_xlabel(ct["chart_qq_x"], fontsize=9.0)
    ax2.set_ylabel(ct["chart_qq_y"], fontsize=9.0)
    ax2.set_title(ct["chart_qq_title"], fontsize=10.0, fontweight="bold")
    ax2.grid(alpha=0.25)

    # Panel 3: P-P Plot
    fitted_cdf = gpd_cdf(y_sorted, gpd["xi_hat"], gpd["beta_hat"])
    ax3.scatter(probs, fitted_cdf, s=12, alpha=0.6, color="#54A24B", edgecolors="none")
    ax3.plot([0.0, 1.0], [0.0, 1.0], color="#E45756", lw=1.4, ls="--")
    ax3.set_xlim(0.0, 1.0)
    ax3.set_ylim(0.0, 1.0)
    ax3.set_xlabel(ct["chart_pp_x"], fontsize=9.0)
    ax3.set_ylabel(ct["chart_pp_y"], fontsize=9.0)
    ax3.set_title(ct["chart_pp_title"], fontsize=10.0, fontweight="bold")
    ax3.grid(alpha=0.25)

    fig.tight_layout()
    return fig


def plot_var_es_comparison(
    losses: np.ndarray,
    u: float,
    gpd: dict[str, Any],
    sim: dict[str, Any],
    thresh_q: float,
    focus_p: float,
    ct: dict[str, str],
) -> plt.Figure:
    """Curves of VaR and ES across extreme quantiles plus grouped bar comparison at focus p."""
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(11.4, 4.0))

    p_lo = max(thresh_q + 0.004, 0.975)
    p_grid = np.linspace(min(p_lo, 0.990), 0.999, 25)
    p_pct = p_grid * 100.0

    var_t, es_t = [], []
    var_evt, es_evt = [], []
    var_n, es_n = [], []

    n_obs = len(losses)
    for pv in p_grid:
        vt, et = analytic_t_var_es(float(pv), sim["nu"], sim["mu"], sim["sigma"])
        ve, ee = evt_var_es(float(pv), u, n_obs, gpd["n_exceed"], gpd["xi_hat"], gpd["beta_hat"])
        vn, en = normal_var_es(float(pv), sim["mu"], sim["sigma"])
        var_t.append(vt * 100.0)
        es_t.append(et * 100.0)
        var_evt.append(ve * 100.0)
        es_evt.append(ee * 100.0)
        var_n.append(vn * 100.0)
        es_n.append(en * 100.0)

    ax1.plot(p_pct, var_t, "-", lw=2.2, color="#111111", label=ct["chart_true_lbl"])
    ax1.plot(p_pct, var_evt, "--", lw=2.0, color="#E45756", label=ct["chart_evt_lbl"])
    ax1.plot(p_pct, var_n, ":", lw=1.9, color="#54A24B", label=ct["chart_norm_lbl"])
    ax1.set_xlabel(ct["chart_conf_x"], fontsize=9.0)
    ax1.set_ylabel(ct["chart_risk_y"], fontsize=9.0)
    ax1.set_title(ct["chart_var_curve_title"], fontsize=10.0, fontweight="bold")
    ax1.legend(frameon=False, fontsize=8.0)
    ax1.grid(alpha=0.25)

    ax2.plot(p_pct, es_t, "-", lw=2.2, color="#111111", label=ct["chart_true_lbl"])
    ax2.plot(p_pct, es_evt, "--", lw=2.0, color="#E45756", label=ct["chart_evt_lbl"])
    ax2.plot(p_pct, es_n, ":", lw=1.9, color="#54A24B", label=ct["chart_norm_lbl"])
    ax2.set_xlabel(ct["chart_conf_x"], fontsize=9.0)
    ax2.set_ylabel(ct["chart_risk_y"], fontsize=9.0)
    ax2.set_title(ct["chart_es_curve_title"], fontsize=10.0, fontweight="bold")
    ax2.legend(frameon=False, fontsize=8.0)
    ax2.grid(alpha=0.25)

    # Panel 3: Grouped bars at focus_p comparing VaR and ES across 4 models
    vt_f, et_f = analytic_t_var_es(focus_p, sim["nu"], sim["mu"], sim["sigma"])
    ve_f, ee_f = evt_var_es(focus_p, u, n_obs, gpd["n_exceed"], gpd["xi_hat"], gpd["beta_hat"])
    vh_f, eh_f = empirical_var_es(losses, focus_p)
    vn_f, en_f = normal_var_es(focus_p, sim["mu"], sim["sigma"])

    m_labels = ["True t", "EVT", "Emp", "Norm"]
    var_bars = [vt_f * 100.0, ve_f * 100.0, vh_f * 100.0, vn_f * 100.0]
    es_bars = [et_f * 100.0, ee_f * 100.0, eh_f * 100.0, en_f * 100.0]

    idx = np.arange(len(m_labels))
    w = 0.35
    ax3.bar(idx - w / 2, var_bars, w, color="#4C78A8", label=ct["chart_var_lbl"])
    ax3.bar(idx + w / 2, es_bars, w, color="#F58518", label=ct["chart_es_lbl"])
    ax3.set_xticks(idx)
    ax3.set_xticklabels(m_labels, fontsize=9.0)
    ax3.set_ylabel(ct["chart_risk_y"], fontsize=9.0)
    ax3.set_title(ct["chart_gap_title"].format(p=focus_p * 100.0), fontsize=9.8, fontweight="bold")
    ax3.legend(frameon=False, fontsize=8.0)
    ax3.grid(axis="y", alpha=0.25)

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
        st.session_state["preset_key"] = "fat_equity"

    for k, v in PRESETS["fat_equity"].items():
        if k not in st.session_state:
            st.session_state[k] = v
    for k, v in DEFAULT_VERIFY.items():
        if k not in st.session_state:
            st.session_state[k] = v


def apply_selected_preset() -> None:
    """Apply scenario preset parameters when dropdown changes."""
    chosen = st.session_state["preset_key"]
    if chosen in PRESETS:
        for k, v in PRESETS[chosen].items():
            st.session_state[k] = v


def reset_verify_defaults() -> None:
    """Restore verification tolerance and portfolio notional defaults."""
    for k, v in DEFAULT_VERIFY.items():
        st.session_state[k] = v


# ---------------------------------------------------------------------------
# Main Application
# ---------------------------------------------------------------------------
def main() -> None:
    init_session_state()

    st.set_page_config(
        page_title=TRANSLATIONS[st.session_state["lang"]]["page_title"],
        layout="wide",
    )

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
            "fat_equity": t["preset_fat_equity"],
            "heavy_crisis": t["preset_heavy_crisis"],
            "moderate_tails": t["preset_moderate_tails"],
            "light_tails": t["preset_light_tails"],
        }
        st.selectbox(
            t["preset_label"],
            options=list(PRESETS.keys()),
            format_func=lambda k: preset_labels[k],
            key="preset_key",
            on_change=apply_selected_preset,
        )

        st.subheader(t["dgp_section"])
        st.slider(t["n_obs_label"], min_value=5000, max_value=60000, step=5000, key="n_obs")
        st.slider(t["nu_label"], min_value=2.5, max_value=20.0, step=0.5, key="nu")
        st.slider(t["mu_label"], min_value=-0.20, max_value=0.20, step=0.01, key="mu_pct")
        st.slider(t["sigma_label"], min_value=0.40, max_value=6.00, step=0.10, key="sigma_pct")

        st.subheader(t["pot_section"])
        st.slider(t["thresh_q_label"], min_value=90.0, max_value=98.0, step=0.5, key="thresh_q_pct")
        st.slider(t["focus_p_label"], min_value=98.5, max_value=99.9, step=0.1, key="focus_p_pct")

        with st.expander(t["verify_expander"], expanded=False):
            st.slider(t["xi_tol_label"], min_value=0.03, max_value=0.20, step=0.01, key="xi_tol")
            st.slider(t["rel_tol_label"], min_value=2.0, max_value=15.0, step=0.5, key="rel_tol_pct")
            st.number_input(
                t["notional_label"],
                min_value=10000.0,
                max_value=100000000.0,
                step=100000.0,
                key="notional",
            )
            st.button(t["reset_verify_btn"], on_click=reset_verify_defaults)

    # Header & Plain-Language Guide
    st.title(t["app_title"])
    st.markdown(t["app_subtitle"])

    with st.expander(t["guide_expander"], expanded=False):
        st.markdown(t["guide_body"])
        st.latex(
            r"G_{\xi,\beta}(y) = 1 - \left(1 + \frac{\xi y}{\beta}\right)^{-1/\xi}, \qquad "
            r"\mathrm{VaR}_p = u + \frac{\beta}{\xi}\left[\left(\frac{N}{N_u}(1-p)\right)^{-\xi} - 1\right], \qquad "
            r"\mathrm{ES}_p = \frac{\mathrm{VaR}_p + \beta - \xi u}{1 - \xi}"
        )

    # Extract & Validate Inputs
    n_obs = int(st.session_state["n_obs"])
    nu = float(st.session_state["nu"])
    mu_pct = float(st.session_state["mu_pct"])
    sigma_pct = float(st.session_state["sigma_pct"])
    thresh_q_pct = float(st.session_state["thresh_q_pct"])
    focus_p_pct = float(st.session_state["focus_p_pct"])
    xi_tol = float(st.session_state["xi_tol"])
    rel_tol_pct = float(st.session_state["rel_tol_pct"])
    notional = float(st.session_state["notional"])

    is_valid, val_errors = validate_inputs(
        n_obs=n_obs,
        nu=nu,
        sigma_pct=sigma_pct,
        thresh_q_pct=thresh_q_pct,
        focus_p_pct=focus_p_pct,
        t=t,
    )
    if not is_valid:
        st.error(f"**{t['val_error_header']}**\n\n" + "\n".join(f"- {e}" for e in val_errors))
        return

    # Simulate Student-t Losses (Seed 42)
    sim = simulate_student_t_losses(
        n_obs=n_obs,
        nu=nu,
        mu_pct=mu_pct,
        sigma_pct=sigma_pct,
        seed=SEED,
    )
    losses = sim["losses"]
    thresh_q = thresh_q_pct / 100.0
    focus_p = focus_p_pct / 100.0

    u_thresh = float(np.quantile(losses, thresh_q))
    exceedances = losses[losses > u_thresh] - u_thresh
    n_exceed = len(exceedances)
    if n_exceed < 50:
        st.error(t["val_err_nu_count"].format(nu_cnt=n_exceed))
        return

    # Fit GPD via Pure-NumPy Grimshaw MLE
    gpd = fit_gpd_mle(exceedances)
    if gpd["xi_hat"] >= 0.98:
        st.error(t["val_err_xi_ge1"].format(xi=gpd["xi_hat"]))
        return

    # Mean-Excess & Threshold Stability Diagnostics
    me_diag = compute_mean_excess_diagnostics(losses, thresh_q, nu, sim["mu"], sim["sigma"])
    stab = compute_threshold_stability(losses)

    # Focus VaR / ES Comparisons
    var_t_f, es_t_f = analytic_t_var_es(focus_p, nu, sim["mu"], sim["sigma"])
    var_evt_f, es_evt_f = evt_var_es(
        focus_p, u_thresh, n_obs, n_exceed, gpd["xi_hat"], gpd["beta_hat"]
    )
    var_emp_f, es_emp_f = empirical_var_es(losses, focus_p)
    var_norm_f, es_norm_f = normal_var_es(focus_p, sim["mu"], sim["sigma"])

    rel_var_f = (var_evt_f - var_t_f) / var_t_f * 100.0
    rel_es_f = (es_evt_f - es_t_f) / es_t_f * 100.0

    # Top KPI Strip
    true_xi = sim["true_xi"]
    k1, k2, k3, k4 = st.columns(4)
    k1.metric(
        t["kpi_xi"],
        f"{gpd['xi_hat']:.4f}",
        t["kpi_xi_delta"].format(true=true_xi, err=gpd["xi_hat"] - true_xi),
    )
    k2.metric(
        t["kpi_nu_cnt"],
        f"{n_exceed:,}",
        t["kpi_nu_delta"].format(u=u_thresh * 100.0, q=thresh_q_pct),
    )
    k3.metric(
        t["kpi_var"].format(p=focus_p_pct),
        f"{var_evt_f * 100.0:.2f}%",
        t["kpi_var_delta"].format(tval=var_t_f * 100.0, rel=rel_var_f),
    )
    k4.metric(
        t["kpi_es"].format(p=focus_p_pct),
        f"{es_evt_f * 100.0:.2f}%",
        t["kpi_es_delta"].format(tval=es_t_f * 100.0, rel=rel_es_f),
    )

    tab1, tab2, tab3, tab4 = st.tabs(
        [t["tab_me"], t["tab_gpd"], t["tab_risk"], t["tab_verify"]]
    )

    # -----------------------------------------------------------------------
    # TAB 1: Tail Data & Mean-Excess Diagnostics
    # -----------------------------------------------------------------------
    with tab1:
        st.markdown(t["me_intro"])

        st.subheader(t["me_tail_title"])
        fig_tail = plot_loss_and_tail_survival(losses, u_thresh, gpd, sim, ct)
        st.pyplot(fig_tail)
        plt.close(fig_tail)

        st.subheader(t["me_plot_title"])
        fig_me = plot_mean_excess_and_stability(
            me_diag, stab, u_thresh, thresh_q_pct, gpd, true_xi, ct
        )
        st.pyplot(fig_me)
        plt.close(fig_me)

        gpd_slope = gpd["xi_hat"] / (1.0 - gpd["xi_hat"])
        true_slope = 1.0 / (nu - 1.0)
        st.info(
            t["me_plain_note"].format(
                emp_slope=me_diag["wls_slope"],
                gpd_slope=gpd_slope,
                true_slope=true_slope,
            )
        )

    # -----------------------------------------------------------------------
    # TAB 2: GPD MLE & Goodness-of-Fit
    # -----------------------------------------------------------------------
    with tab2:
        st.markdown(t["gpd_intro"].format(nu_cnt=n_exceed))
        st.subheader(t["gpd_table_title"])

        xi_err = gpd["xi_hat"] - true_xi
        xi_t_stat = xi_err / gpd["se_xi"] if gpd["se_xi"] > 0.0 else 0.0
        xi_ci_lo = gpd["xi_hat"] - 1.96 * gpd["se_xi"]
        xi_ci_hi = gpd["xi_hat"] + 1.96 * gpd["se_xi"]
        beta_ci_lo = (gpd["beta_hat"] - 1.96 * gpd["se_beta"]) * 100.0
        beta_ci_hi = (gpd["beta_hat"] + 1.96 * gpd["se_beta"]) * 100.0

        gpd_headers = [
            t["col_param"],
            t["col_ref"],
            t["col_est"],
            t["col_se"],
            t["col_ci95"],
            t["col_note"],
        ]
        gpd_rows = [
            [
                t["p_xi"],
                f"{true_xi:.4f} (1/ν)",
                f"{gpd['xi_hat']:.4f}",
                f"{gpd['se_xi']:.4f}",
                f"[{xi_ci_lo:.4f}, {xi_ci_hi:.4f}]",
                f"err={xi_err:+.4f} (t={xi_t_stat:+.2f})",
            ],
            [
                t["p_beta"],
                "—",
                f"{gpd['beta_hat'] * 100.0:.4f}%",
                f"{gpd['se_beta'] * 100.0:.4f}%",
                f"[{beta_ci_lo:.4f}%, {beta_ci_hi:.4f}%]",
                f"θ_hat={gpd['theta_hat']:.3f}",
            ],
            [
                t["p_u"],
                f"{thresh_q_pct:.1f}% qtl",
                f"{u_thresh * 100.0:.4f}%",
                "—",
                "—",
                f"emp rate={n_exceed / n_obs:.2%}",
            ],
            [
                t["p_nu_cnt"],
                f"{int(round(n_obs * (1.0 - thresh_q))):,}",
                f"{n_exceed:,}",
                "—",
                "—",
                f"{n_exceed / n_obs:.2%} of {n_obs:,}",
            ],
            [
                t["p_ll"],
                "—",
                f"{gpd['log_likelihood']:.3f}",
                "—",
                "—",
                "Grimshaw 1D MLE",
            ],
            [
                t["p_grad"],
                "0.00e+00",
                f"{gpd['grad_norm']:.2e}",
                "—",
                "—",
                f"< {MLE_GRAD_TOL:.0e}",
            ],
        ]
        st.markdown(build_markdown_table(gpd_headers, gpd_rows, ["l", "r", "r", "r", "c", "r"]))
        st.markdown(
            t["gpd_diag_note"].format(
                s_pct=sim["scale_s"] * 100.0,
                sig_pct=sigma_pct,
                u=u_thresh * 100.0,
                pu=n_exceed / n_obs,
                gnorm=gpd["grad_norm"],
            )
        )

        st.subheader(t["gpd_charts_title"])
        fig_gpd = plot_gpd_diagnostics(exceedances, gpd, ct)
        st.pyplot(fig_gpd)
        plt.close(fig_gpd)

    # -----------------------------------------------------------------------
    # TAB 3: EVT VaR & Expected Shortfall
    # -----------------------------------------------------------------------
    with tab3:
        st.markdown(t["risk_intro"])

        st.subheader(t["risk_focus_title"].format(p=focus_p_pct, notional=notional))
        focus_headers = [
            t["col_model"],
            t["col_var_pct"],
            t["col_var_rel"],
            t["col_var_usd"],
            t["col_es_pct"],
            t["col_es_rel"],
            t["col_es_usd"],
            t["col_es_gap"],
        ]
        focus_models = [
            (t["mod_true_t"], var_t_f, es_t_f, True),
            (t["mod_evt"], var_evt_f, es_evt_f, False),
            (t["mod_emp"], var_emp_f, es_emp_f, False),
            (t["mod_norm"], var_norm_f, es_norm_f, False),
        ]
        focus_rows: list[list[str]] = []
        for lbl, v_m, e_m, is_ref in focus_models:
            vr = "—" if is_ref else f"{(v_m - var_t_f) / var_t_f * 100.0:+.2f}%"
            er = "—" if is_ref else f"{(e_m - es_t_f) / es_t_f * 100.0:+.2f}%"
            focus_rows.append(
                [
                    f"**{lbl}**" if is_ref else lbl,
                    f"{v_m * 100.0:.3f}%",
                    vr,
                    f"${v_m * notional:,.0f}",
                    f"{e_m * 100.0:.3f}%",
                    er,
                    f"${e_m * notional:,.0f}",
                    f"{(e_m - v_m) * 100.0:+.3f}%",
                ]
            )
        st.markdown(
            build_markdown_table(focus_headers, focus_rows, ["l", "r", "r", "r", "r", "r", "r", "r"])
        )

        st.info(
            t["risk_plain_note"].format(
                p=focus_p_pct,
                t_es=es_t_f * 100.0,
                t_es_usd=es_t_f * notional,
                evt_es=es_evt_f * 100.0,
                evt_rel=rel_es_f,
                norm_es=es_norm_f * 100.0,
                norm_rel=(es_norm_f - es_t_f) / es_t_f * 100.0,
            )
        )

        st.subheader(t["risk_table_title"])
        grid_levels = sorted({0.985, 0.990, 0.995, 0.999, focus_p})
        grid_levels = [pv for pv in grid_levels if pv > thresh_q]

        multi_headers = [
            t["col_conf"],
            t["col_model"],
            t["col_var_pct"],
            t["col_var_rel"],
            t["col_es_pct"],
            t["col_es_rel"],
            t["col_es_gap"],
        ]
        multi_rows: list[list[str]] = []
        for pv in grid_levels:
            vt, et = analytic_t_var_es(pv, nu, sim["mu"], sim["sigma"])
            ve, ee = evt_var_es(pv, u_thresh, n_obs, n_exceed, gpd["xi_hat"], gpd["beta_hat"])
            vn, en = normal_var_es(pv, sim["mu"], sim["sigma"])
            multi_rows.append(
                [
                    f"**{pv * 100.0:.1f}%**",
                    t["mod_true_t"],
                    f"{vt * 100.0:.3f}%",
                    "—",
                    f"{et * 100.0:.3f}%",
                    "—",
                    f"{(et - vt) * 100.0:+.3f}%",
                ]
            )
            multi_rows.append(
                [
                    "",
                    t["mod_evt"],
                    f"{ve * 100.0:.3f}%",
                    f"{(ve - vt) / vt * 100.0:+.2f}%",
                    f"{ee * 100.0:.3f}%",
                    f"{(ee - et) / et * 100.0:+.2f}%",
                    f"{(ee - ve) * 100.0:+.3f}%",
                ]
            )
            multi_rows.append(
                [
                    "",
                    t["mod_norm"],
                    f"{vn * 100.0:.3f}%",
                    f"{(vn - vt) / vt * 100.0:+.2f}%",
                    f"{en * 100.0:.3f}%",
                    f"{(en - et) / et * 100.0:+.2f}%",
                    f"{(en - vn) * 100.0:+.3f}%",
                ]
            )
        st.markdown(build_markdown_table(multi_headers, multi_rows, ["r", "l", "r", "r", "r", "r", "r"]))

        st.subheader(t["risk_charts_title"])
        fig_risk = plot_var_es_comparison(losses, u_thresh, gpd, sim, thresh_q, focus_p, ct)
        st.pyplot(fig_risk)
        plt.close(fig_risk)

    # -----------------------------------------------------------------------
    # TAB 4: Verification Panel
    # -----------------------------------------------------------------------
    with tab4:
        st.markdown(t["verify_intro"])
        st.caption(
            "Student-t(ν=4), n=250,000, q_u=99% (N_u=2,500), seed=42"
            if lang_choice == "en"
            else "Student-t(ν=4)，n=250,000，阈值分位 q_u=99%（N_u=2,500），种子 42"
        )

        # Dedicated asymptotic-tail verification benchmark (interactive
        # sidebar simulation above is untouched): q_u=99% with 2,500
        # exceedances keeps finite-threshold bias and sampling SE small
        # at the unchanged tolerances (0.080 and 6.0%).
        bench_sim = simulate_student_t_losses(
            BENCH_EVT_N, BENCH_EVT_NU, 0.0, 100.0, seed=BENCH_EVT_SEED
        )
        bench_losses = bench_sim["losses"]
        bench_u = float(np.quantile(bench_losses, BENCH_EVT_Q_U))
        bench_exceedances = bench_losses[bench_losses > bench_u] - bench_u
        bench_n_exceed = len(bench_exceedances)
        bench_gpd = fit_gpd_mle(bench_exceedances)
        bench_me_diag = compute_mean_excess_diagnostics(
            bench_losses, BENCH_EVT_Q_U, BENCH_EVT_NU,
            bench_sim["mu"], bench_sim["sigma"],
        )
        bench_true_xi = bench_sim["true_xi"]

        # Round 4 uniform summary panel: slot reserved at the top of this tab,
        # filled at the end once every detailed check below has been computed.
        verification_panel_slot = st.empty()

        # Check 1: GPD shape xi recovers 1/nu within tolerance + MLE score optimality
        xi_abs_err = abs(bench_gpd["xi_hat"] - bench_true_xi)
        v1_xi_ok = xi_abs_err <= xi_tol
        v1_grad_ok = bench_gpd["grad_norm"] < MLE_GRAD_TOL
        v1_pass = v1_xi_ok and v1_grad_ok

        # Check 2: EVT VaR / ES relative errors vs analytic t at 99.0% and 99.5%
        core_levels = [0.990, 0.995]
        v2_rows_data: list[tuple[float, float, float, float, float, float, float]] = []
        v2_flags: list[bool] = []
        for pv in core_levels:
            vt, et = analytic_t_var_es(pv, BENCH_EVT_NU, bench_sim["mu"], bench_sim["sigma"])
            ve, ee = evt_var_es(pv, bench_u, BENCH_EVT_N, bench_n_exceed, bench_gpd["xi_hat"], bench_gpd["beta_hat"])
            rv = (ve - vt) / vt * 100.0
            re = (ee - et) / et * 100.0
            v2_rows_data.append((pv, vt, ve, rv, et, ee, re))
            v2_flags.append(abs(rv) <= rel_tol_pct)
            v2_flags.append(abs(re) <= rel_tol_pct)
        v2_pass = all(v2_flags)

        vt_999, et_999 = analytic_t_var_es(0.999, BENCH_EVT_NU, bench_sim["mu"], bench_sim["sigma"])
        ve_999, ee_999 = evt_var_es(0.999, bench_u, BENCH_EVT_N, bench_n_exceed, bench_gpd["xi_hat"], bench_gpd["beta_hat"])
        rv_999 = (ve_999 - vt_999) / vt_999 * 100.0
        re_999 = (ee_999 - et_999) / et_999 * 100.0

        # Check 3: Mean-excess plot slope sign matches xi sign
        emp_slope = bench_me_diag["wls_slope"]
        sign_emp = 1 if emp_slope > 0.0 else (-1 if emp_slope < 0.0 else 0)
        sign_xi_hat = 1 if bench_gpd["xi_hat"] > 0.0 else (-1 if bench_gpd["xi_hat"] < 0.0 else 0)
        sign_xi_true = 1 if bench_true_xi > 0.0 else -1
        v3_est_ok = (sign_emp == sign_xi_hat) and (sign_emp != 0)
        v3_true_ok = (sign_emp == sign_xi_true) and (sign_emp != 0)
        v3_pass = v3_est_ok and v3_true_ok

        # Check 4: ES > VaR strictly across full tail grid
        check_ps = [0.990, 0.995, 0.999]
        check_ps = [pv for pv in check_ps if pv >= BENCH_EVT_Q_U]
        evt_gaps: list[float] = []
        true_gaps: list[float] = []
        emp_gaps: list[float] = []
        for pv in check_ps:
            vt, et = analytic_t_var_es(pv, BENCH_EVT_NU, bench_sim["mu"], bench_sim["sigma"])
            ve, ee = evt_var_es(pv, bench_u, BENCH_EVT_N, bench_n_exceed, bench_gpd["xi_hat"], bench_gpd["beta_hat"])
            vh, eh = empirical_var_es(bench_losses, pv)
            evt_gaps.append(ee - ve)
            true_gaps.append(et - vt)
            emp_gaps.append(eh - vh)

        min_evt_gap = min(evt_gaps)
        min_true_gap = min(true_gaps)
        min_emp_gap = min(emp_gaps)
        v4_evt_ok = min_evt_gap > 0.0
        v4_true_ok = min_true_gap > 0.0
        v4_pass = v4_evt_ok and v4_true_ok

        overall_pass = v1_pass and v2_pass and v3_pass and v4_pass
        if overall_pass:
            st.success(t["verify_all_pass"])
        else:
            st.warning(t["verify_some_fail"])

        def badge(ok: bool) -> str:
            return f"**{t['status_pass']}**" if ok else f"**{t['status_fail']}**"

        ver_headers = [
            t["col_check"],
            t["col_ref"],
            t["col_measured"],
            t["col_err_margin"],
            t["col_tol"],
            t["col_status"],
        ]

        # Section 1
        st.subheader(t["v1_title"])
        st.markdown(t["v1_desc"].format(tol=xi_tol))
        xi_t_val = abs(bench_gpd["xi_hat"] - bench_true_xi) / bench_gpd["se_xi"] if bench_gpd["se_xi"] > 0.0 else 0.0
        v1_rows = [
            [
                t["v1_xi_row"],
                f"{bench_true_xi:.4f}",
                f"{bench_gpd['xi_hat']:.4f}",
                f"{bench_gpd['xi_hat'] - bench_true_xi:+.4f}",
                f"<= {xi_tol:.3f}",
                badge(v1_xi_ok),
            ],
            [
                t["v1_t_row"],
                "0.00",
                f"{xi_t_val:.2f}",
                f"SE = {bench_gpd['se_xi']:.4f}",
                "—",
                t["info_lbl"],
            ],
            [
                t["v1_grad_row"],
                "0.00e+00",
                f"{bench_gpd['grad_norm']:.2e}",
                f"{bench_gpd['grad_norm']:.2e}",
                f"< {MLE_GRAD_TOL:.0e}",
                badge(v1_grad_ok),
            ],
        ]
        st.markdown(build_markdown_table(ver_headers, v1_rows, ["l", "r", "r", "r", "r", "c"]))

        # Section 2
        st.subheader(t["v2_title"])
        st.markdown(t["v2_desc"].format(tol=rel_tol_pct))
        v2_rows: list[list[str]] = []
        for pv, vt, ve, rv, et, ee, re in v2_rows_data:
            v2_rows.append(
                [
                    t["v2_var_row"].format(p=pv * 100.0),
                    f"{vt * 100.0:.3f}%",
                    f"{ve * 100.0:.3f}%",
                    f"{rv:+.2f}%",
                    f"<= {rel_tol_pct:.1f}%",
                    badge(abs(rv) <= rel_tol_pct),
                ]
            )
            v2_rows.append(
                [
                    t["v2_es_row"].format(p=pv * 100.0),
                    f"{et * 100.0:.3f}%",
                    f"{ee * 100.0:.3f}%",
                    f"{re:+.2f}%",
                    f"<= {rel_tol_pct:.1f}%",
                    badge(abs(re) <= rel_tol_pct),
                ]
            )
        v2_rows.append(
            [
                t["v2_stress_var"],
                f"{vt_999 * 100.0:.3f}%",
                f"{ve_999 * 100.0:.3f}%",
                f"{rv_999:+.2f}%",
                "—",
                t["info_lbl"],
            ]
        )
        v2_rows.append(
            [
                t["v2_stress_es"],
                f"{et_999 * 100.0:.3f}%",
                f"{ee_999 * 100.0:.3f}%",
                f"{re_999:+.2f}%",
                "—",
                t["info_lbl"],
            ]
        )
        st.markdown(build_markdown_table(ver_headers, v2_rows, ["l", "r", "r", "r", "r", "c"]))

        # Section 3
        st.subheader(t["v3_title"])
        st.markdown(t["v3_desc"])
        gpd_slope_val = bench_gpd["xi_hat"] / (1.0 - bench_gpd["xi_hat"])
        v3_rows = [
            [
                t["v3_sign_est"],
                f"sign(ξ_hat) = {sign_xi_hat:+d}",
                f"sign(slope) = {sign_emp:+d}",
                f"slope = {emp_slope:+.4f}",
                "Same sign",
                badge(v3_est_ok),
            ],
            [
                t["v3_sign_true"],
                f"sign(1/ν) = {sign_xi_true:+d}",
                f"sign(slope) = {sign_emp:+d}",
                f"1/ν = {bench_true_xi:.4f}",
                "Same sign",
                badge(v3_true_ok),
            ],
            [
                t["v3_slope_comp"],
                f"{gpd_slope_val:+.4f}",
                f"{emp_slope:+.4f}",
                f"{emp_slope - gpd_slope_val:+.4f}",
                "—",
                t["info_lbl"],
            ],
        ]
        st.markdown(build_markdown_table(ver_headers, v3_rows, ["l", "r", "r", "r", "r", "c"]))

        # Section 4
        st.subheader(t["v4_title"])
        st.markdown(t["v4_desc"])
        v4_rows = [
            [
                t["v4_evt_row"],
                "> 0.000%",
                f"{min_evt_gap * 100.0:+.4f}%",
                f"{len(check_ps)} levels checked",
                "Strictly > 0",
                badge(v4_evt_ok),
            ],
            [
                t["v4_true_row"],
                "> 0.000%",
                f"{min_true_gap * 100.0:+.4f}%",
                f"{len(check_ps)} levels checked",
                "Strictly > 0",
                badge(v4_true_ok),
            ],
            [
                t["v4_emp_row"],
                "> 0.000%",
                f"{min_emp_gap * 100.0:+.4f}%",
                f"{len(check_ps)} levels checked",
                "—",
                t["info_lbl"],
            ],
        ]
        st.markdown(build_markdown_table(ver_headers, v4_rows, ["l", "r", "r", "r", "r", "c"]))

        st.caption(
            "Note (bias–variance tradeoff): For Student-t(ν=4), POT-GPD has "
            "negative second-order finite-threshold bias (ξ*(u) ≈ 0.163 at "
            "q_u=90%, 0.188 at q_u=95%, vs 0.226 at q_u=99%). Verification "
            "uses q_u=99% with n=250,000 (2,500 exceedances) to enter the "
            "asymptotic tail regime while keeping sampling SE small, with "
            "tolerances unchanged (|ξ̂ − 1/ν| ≤ 0.080, VaR/ES rel. err. ≤ 6.0%)."
            if lang_choice == "en"
            else "说明（偏差–方差权衡）：对于 Student-t(ν=4)，POT-GPD 在有限阈值处"
            "存在负向二阶偏差（q_u=90% 时理论极限 ξ*(u) ≈ 0.163，q_u=95% 时约 "
            "0.188，而 q_u=99% 时达 0.226）。验证基准采用 q_u=99%、n=250,000"
            "（2,500 个超阈值样本），在不放宽容差（|ξ̂ − 1/ν| ≤ 0.080、VaR/ES "
            "相对误差 ≤ 6.0%）的前提下有效降低有限阈值偏差与抽样方差。"
        )

        # --- Round 4 uniform summary panel (rendered in the slot at the top) ---
        with verification_panel_slot.container():
            render_verification_panel(
                [
                    VerificationCheck(
                        name_en="GPD shape ξ̂ recovers 1/ν within tolerance",
                        name_zh="GPD 形状参数 ξ̂ 在容差内还原理论值 1/ν",
                        passed=bool(v1_xi_ok and v1_grad_ok),
                        expected=float(bench_true_xi),
                        actual=float(bench_gpd["xi_hat"]),
                        tolerance=(
                            f"abs err <= {xi_tol:.3f} & MLE grad "
                            f"< {MLE_GRAD_TOL:.0e}"
                        ),
                        detail_en=(
                            f"abs err {xi_abs_err:.4f} = {xi_t_val:.2f} SE "
                            f"(SE {bench_gpd['se_xi']:.4f}); grad norm "
                            f"{bench_gpd['grad_norm']:.2e}"
                        ),
                        detail_zh=(
                            f"绝对误差 {xi_abs_err:.4f} = {xi_t_val:.2f} 倍标准误"
                            f"（SE {bench_gpd['se_xi']:.4f}）；梯度范数 "
                            f"{bench_gpd['grad_norm']:.2e}"
                        ),
                    ),
                    VerificationCheck(
                        name_en="EVT VaR & ES match analytic Student-t",
                        name_zh="EVT 在险价值与期望亏空与解析 t 分布一致",
                        passed=bool(v2_pass),
                        expected="0% rel. err (VaR & ES, 99% / 99.5%)",
                        actual=(
                            f"max |rel. err| "
                            f"{max(max(abs(r[3]), abs(r[6])) for r in v2_rows_data):.2f}%"
                        ),
                        tolerance=f"<= {rel_tol_pct:.1f}% each (4 rows)",
                        detail_en=(
                            "rel. errs VaR/ES: "
                            + "; ".join(
                                f"{r[0] * 100.0:.1f}%: {r[3]:+.2f}%/{r[6]:+.2f}%"
                                for r in v2_rows_data
                            )
                        ),
                        detail_zh=(
                            "VaR/ES 相对误差："
                            + "；".join(
                                f"{r[0] * 100.0:.1f}%: {r[3]:+.2f}%/{r[6]:+.2f}%"
                                for r in v2_rows_data
                            )
                        ),
                    ),
                    VerificationCheck(
                        name_en="Mean-excess slope sign matches ξ sign",
                        name_zh="平均超额斜率符号与 ξ 符号一致",
                        passed=bool(v3_est_ok and v3_true_ok),
                        expected=(
                            f"sign(ξ̂) = {sign_xi_hat:+d}, "
                            f"sign(1/ν) = {sign_xi_true:+d}"
                        ),
                        actual=f"sign(slope) = {sign_emp:+d}",
                        tolerance="same sign (estimated & true)",
                        detail_en=f"mean-excess WLS slope {emp_slope:+.4f}",
                        detail_zh=f"平均超额 WLS 斜率 {emp_slope:+.4f}",
                    ),
                    VerificationCheck(
                        name_en="Expected Shortfall exceeds VaR (ES > VaR)",
                        name_zh="期望亏空严格大于在险价值（ES > VaR）",
                        passed=bool(v4_evt_ok and v4_true_ok),
                        expected="ES - VaR > 0 at every level",
                        actual=f"min EVT gap {min_evt_gap * 100.0:+.4f}%",
                        tolerance="strictly > 0 (EVT & analytic t)",
                        detail_en=(
                            f"{len(check_ps)} levels checked; min analytic gap "
                            f"{min_true_gap * 100.0:+.4f}%"
                        ),
                        detail_zh=(
                            f"共检查 {len(check_ps)} 个置信水平；解析 t 最小差值 "
                            f"{min_true_gap * 100.0:+.4f}%"
                        ),
                    ),
                ],
                lang=lang_choice,
                show_heading=False,
            )


if __name__ == "__main__":
    run_with_state_persistence(main, "lab34", PERSISTED_PARAMS)
