"""
#35 · VaR Backtesting
Standalone Streamlit application for generating Normal and fat-tailed (Student-t / GARCH)
return series, computing Historical, Parametric-Normal, and Filtered Historical Simulation
(FHS) Value-at-Risk, running Kupiec POF and Christoffersen IND/CC likelihood-ratio tests
with pure-NumPy/math incomplete-gamma chi-square p-values, classifying Basel traffic-light
zones, and executing automated verification.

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
    'regime': NO_DEFAULT,
    'n_test': NO_DEFAULT,
    'window': NO_DEFAULT,
    'alpha_pct': NO_DEFAULT,
    'daily_vol_pct': NO_DEFAULT,
    'nu': NO_DEFAULT,
    'garch_alpha': NO_DEFAULT,
    'garch_beta': NO_DEFAULT,
    'ewma_lambda': NO_DEFAULT,
    'sig_level_pct': NO_DEFAULT,
}
from mc_lab.stats_helpers import norm_ppf as normal_quantile  # noqa: E402

# ---------------------------------------------------------------------------
# Constants & Presets
# ---------------------------------------------------------------------------
SEED = 42
BENCH_HEAVY_T = 5000  # power-designed heavy-tail backtest horizon (Kupiec power 90.2%)
LR_MATCH_TOL = 1e-12
BASEL_DAYS = 250
BASEL_ALPHA = 0.99

PRESETS: dict[str, dict[str, Any]] = {
    "garch_t": {
        "regime": "garch_t",
        "n_test": 1000,
        "window": 250,
        "alpha_pct": 99.0,
        "daily_vol_pct": 1.20,
        "nu": 4.0,
        "garch_alpha": 0.10,
        "garch_beta": 0.87,
    },
    "iid_normal": {
        "regime": "iid_normal",
        "n_test": 1000,
        "window": 250,
        "alpha_pct": 99.0,
        "daily_vol_pct": 1.20,
        "nu": 5.0,
        "garch_alpha": 0.08,
        "garch_beta": 0.88,
    },
    "iid_t": {
        "regime": "iid_t",
        "n_test": 1500,
        "window": 250,
        "alpha_pct": 99.0,
        "daily_vol_pct": 1.40,
        "nu": 2.5,
        "garch_alpha": 0.08,
        "garch_beta": 0.88,
    },
    "vol_shock": {
        "regime": "vol_shock",
        "n_test": 1000,
        "window": 250,
        "alpha_pct": 99.0,
        "daily_vol_pct": 1.00,
        "nu": 4.5,
        "garch_alpha": 0.10,
        "garch_beta": 0.87,
    },
}

DEFAULT_ADVANCED: dict[str, float] = {
    "ewma_lambda": 0.94,
    "sig_level_pct": 5.0,
}

# Fixed 20-day binary exception sequence for hand-computed verification (Check 3)
FIXED_EXAMPLE_SEQ = [0, 0, 1, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0]
FIXED_EXAMPLE_P = 0.10

# ---------------------------------------------------------------------------
# Bilingual Translation Dictionaries (Strict 1-to-1 Key Parity)
# ---------------------------------------------------------------------------
TRANSLATIONS: dict[str, dict[str, str]] = {
    "en": {
        "page_title": "#35 · VaR Backtesting",
        "app_title": "#35 · VaR Backtesting",
        "app_subtitle": (
            "Normal & fat-tailed (Student-t / GARCH) return simulation (seed 42), Historical, "
            "Parametric-Normal, and Filtered Historical VaR, Kupiec & Christoffersen likelihood-ratio "
            "backtests, Basel traffic-light zones, and automated verification."
        ),
        "lang_label": "Language / 语言",
        "sidebar_header": "Backtesting Controls",
        "seed_badge": "Fixed Random Seed: 42 (Deterministic)",
        "preset_label": "Market Regime Preset",
        "preset_garch_t": "GARCH(1,1) + Student-t Fat Tails (Default)",
        "preset_iid_normal": "i.i.d. Normal (Gaussian Baseline)",
        "preset_iid_t": "i.i.d. Heavy Student-t Fat Tails (ν = 2.5)",
        "preset_vol_shock": "Volatility Regime Shift + Fat Tails",
        "dgp_section": "Return Process & VaR Window",
        "regime_label": "Return Generating Process",
        "reg_garch_t": "GARCH(1,1) + Student-t",
        "reg_iid_normal": "i.i.d. Normal",
        "reg_iid_t": "i.i.d. Student-t",
        "reg_vol_shock": "Volatility Shock + Student-t",
        "n_test_label": "Backtest Length T (Trading Days)",
        "window_label": "Rolling Estimation Window W (Days)",
        "alpha_label": "VaR Confidence Level α (%)",
        "vol_label": "Unconditional Daily Vol σ (%)",
        "nu_label": "Student-t Degrees of Freedom ν",
        "adv_expander": "GARCH, FHS & Hypothesis Test Settings",
        "garch_a_label": "GARCH Shock Weight α_g",
        "garch_b_label": "GARCH Persistence β_g",
        "ewma_lam_label": "FHS EWMA Decay λ",
        "sig_level_label": "Test Significance Level (%)",
        "reset_adv_btn": "Reset Advanced Defaults",
        "guide_expander": "Plain-Language Guide: How VaR Backtesting Works",
        "guide_body": (
            "**What is VaR backtesting?** Value-at-Risk ($\\mathrm{VaR}_\\alpha$) is a daily loss threshold "
            "that should be breached only $p = 1 - \\alpha$ of the time (e.g., 1% of trading days at 99% VaR). "
            "Whenever actual loss exceeds the forecast ($L_t > \\mathrm{VaR}_t$), we record an **exception** ($I_t = 1$).\n\n"
            "- **Three VaR Methods:**\n"
            "  1. **Parametric-Normal:** Estimates rolling mean and standard deviation and multiplies by the "
            "bell-curve quantile $z_\\alpha$. Fast, but breaks down under fat tails and volatility spikes.\n"
            "  2. **Historical Simulation (HS):** Uses the empirical rolling quantile of past losses. Handles "
            "fat tails without assuming normality, but reacts slowly when volatility suddenly surges.\n"
            "  3. **Filtered Historical Simulation (FHS):** Filters conditional volatility via EWMA ($\\hat{\\sigma}_t$), "
            "takes the empirical quantile of standardized residuals, and rescales by today's forecast volatility — "
            "capturing *both* volatility clustering and fat tails.\n"
            "- **Kupiec POF Test ($\\mathrm{LR}_{\\text{POF}} \\sim \\chi^2_1$):** Checks whether the overall exception "
            "frequency matches the promised rate $p$ (unconditional coverage).\n"
            "- **Christoffersen Independence ($\\mathrm{LR}_{\\text{IND}} \\sim \\chi^2_1$) & Conditional Coverage "
            "($\\mathrm{LR}_{\\text{CC}} = \\mathrm{LR}_{\\text{POF}} + \\mathrm{LR}_{\\text{IND}} \\sim \\chi^2_2$):** "
            "Checks whether exceptions occur independently rather than bunching into dangerous clusters.\n"
            "- **Basel Traffic-Light Zones:** Over 250 trading days at 99% VaR, regulators classify models as "
            "**Green** ($\\le 4$ exceptions), **Yellow** ($5\\text{--}9$ exceptions), or **Red** ($\\ge 10$ exceptions)."
        ),
        "val_error_header": "Input Validation Issue",
        "val_err_ntest": "Backtest length T must be at least 250 trading days (got {t}).",
        "val_err_win": "Rolling window W must be between 60 and 1,000 days (got {w}).",
        "val_err_vol": "Daily volatility σ must be strictly positive (minimum 0.1%).",
        "val_err_nu": "Student-t degrees of freedom ν must be at least 2.5 for finite variance (got {nu:.2f}).",
        "val_err_garch": (
            "GARCH stationarity violated: α_g + β_g = {s:.3f} must be strictly less than 0.995."
        ),
        "val_err_ewma": "EWMA decay λ must lie between 0.50 and 0.99 (got {lam:.2f}).",
        "kpi_expected": "Expected Exceptions",
        "kpi_expected_delta": "Nominal {p:.2f}% of {t} days",
        "kpi_norm": "Parametric-Normal",
        "kpi_hist": "Historical (HS)",
        "kpi_fhs": "Filtered Hist. (FHS)",
        "kpi_exc_val": "{x} ({rate:.2f}%)",
        "kpi_kupiec_ok": "Kupiec PASS (p={p:.3f})",
        "kpi_kupiec_fail": "Kupiec REJECT (p={p:.3f})",
        "tab_series": "1. VaR Series & Exceptions",
        "tab_tests": "2. Kupiec & Christoffersen Tests",
        "tab_basel": "3. Basel Traffic-Light Zones",
        "tab_verify": "4. Verification Panel",
        "series_intro": (
            "Compare daily simulated returns against the three rolling VaR envelopes (-VaR lines). "
            "Dots mark breach days where actual losses exceeded the model's one-step-ahead VaR forecast."
        ),
        "series_full_title": "Full Backtest: Daily Returns, VaR Envelopes & Exception Rug",
        "series_zoom_title": "Zoomed 250-Day VaR & Exception Inspector",
        "series_zoom_slider": "Select Starting Day for 250-Day Zoom Window",
        "tests_intro": (
            "Formal statistical backtesting evaluates two requirements: **Unconditional Coverage** "
            "(Kupiec POF: right total number of exceptions) and **Independence** (Christoffersen IND: "
            "no exception clustering), combined into **Conditional Coverage** (Christoffersen CC)."
        ),
        "tests_table_title": "Backtest Summary: Kupiec POF & Christoffersen IND / CC",
        "col_method": "VaR Method",
        "col_exc": "Exceptions x",
        "col_exp": "Expected pT",
        "col_rate": "Emp. Rate (%)",
        "col_lr_pof": "LR_POF",
        "col_p_pof": "p_POF",
        "col_lr_ind": "LR_IND",
        "col_p_ind": "p_IND",
        "col_lr_cc": "LR_CC",
        "col_p_cc": "p_CC",
        "col_verdict": "CC Verdict",
        "trans_table_title": "Exception Transition Matrix Counts & Clustering Diagnostics",
        "col_n00": "n00 (0->0)",
        "col_n01": "n01 (0->1)",
        "col_n10": "n10 (1->0)",
        "col_n11": "n11 (1->1)",
        "col_pi01": "π_01 = P(1|0)",
        "col_pi11": "π_11 = P(1|1)",
        "col_avg_var": "Mean VaR (%)",
        "col_avg_exc": "Mean Breach Excess (%)",
        "verdict_pass": "PASS",
        "verdict_reject": "REJECT",
        "tests_plain_note": (
            "**Plain-Language Takeaway ({sig:.0f}% level):** Expected exceptions = **{exp:.1f}** ({p:.2f}%). "
            "Parametric-Normal had **{xn}** breaches (CC p={pn:.4f}), Historical had **{xh}** (CC p={ph:.4f}), "
            "and Filtered Historical had **{xf}** (CC p={pf:.4f})."
        ),
        "tests_charts_title": "Likelihood-Ratio Statistics vs. Chi-Square Critical Thresholds",
        "basel_intro": (
            "Under the Basel Market Risk Framework (250 trading days at 99% VaR), exceptions are mapped "
            "into Green (<=4), Yellow (5–9), and Red (>=10) zones using exact binomial cumulative probabilities "
            "(<95% Green, 95%–99.99% Yellow, >=99.99% Red). For other confidence levels, exact binomial "
            "equivalents are computed automatically."
        ),
        "basel_table_title": "Basel Traffic-Light Assessment (Rolling 250-Day Windows & Full Sample)",
        "col_last250": "Latest 250d Exc.",
        "col_last_zone": "Latest 250d Zone",
        "col_max250": "Worst 250d Exc.",
        "col_max_zone": "Worst 250d Zone",
        "col_mult": "Basel Multiplier k",
        "col_pct_green": "% Windows Green",
        "col_full_zone": "Full-Sample Zone",
        "zone_green": "GREEN",
        "zone_yellow": "YELLOW",
        "zone_red": "RED",
        "basel_charts_title": "Rolling 250-Day Exception Counts & Exact Binomial Traffic-Light Zones",
        "verify_intro": (
            "Automated verification suite (seed 42) validates all four Lab AE criteria: "
            "(1) Normal returns match nominal rate & pass Kupiec, (2) Fat tails break Normal VaR while "
            "Historical VaR passes, (3) LR statistics & incomplete-gamma p-values match hand-computed "
            "fixed example to 1e-12, and (4) 250-day 99% boundaries match Basel exactly."
        ),
        "verify_all_pass": "ALL 4 VERIFICATION CHECKS PASSED",
        "verify_some_fail": "ONE OR MORE VERIFICATION CHECKS FLAGGED — REVIEW DETAILS BELOW",
        "status_pass": "PASS",
        "status_fail": "FAIL",
        "status_info": "INFO",
        "v1_title": "Check 1 — Correctly Specified Normal Returns (Seed 42, T=1000, W=250, 99% VaR)",
        "v1_desc": (
            "Under i.i.d. Normal returns, Parametric-Normal VaR's empirical exception rate must match "
            "the nominal 1.00% rate within ±2.5 binomial standard errors and Kupiec POF must not reject (p >= 0.05)."
        ),
        "v2_title": "Check 2 — Fat-Tailed Student-t Regime (Seed 42, ν=2.5, T=5,000, W=250, 99% VaR)",
        "v2_desc": (
            "Under heavy Student-t tails, Parametric-Normal VaR severely understates tail risk and fails "
            "Kupiec POF (p < 0.05), whereas non-parametric Historical VaR adapts and passes Kupiec (p >= 0.05)."
        ),
        "v3_title": "Check 3 — Hand-Computed Fixed Example: Exact LR & Chi-Square p-Values",
        "v3_desc": (
            "Evaluated on fixed 20-day sequence I = [0,0,1,1,0,0,0,0,1,0,0,0,0,0,0,1,1,0,0,0] at p = 0.10 "
            "(x=5, n00=11, n01=3, n10=3, n11=2). Computed LR statistics and pure-math incomplete-gamma "
            "p-values must match exact hand-derived closed forms within 1e-12."
        ),
        "v4_title": "Check 4 — Basel 250-Day 99% Traffic-Light Boundaries",
        "v4_desc": (
            "Exact binomial CDF traffic-light rules at N=250, α=99% (p=0.01) must reproduce official Basel "
            "thresholds exactly: Green <= 4, Yellow 5–9, Red >= 10 across all k in 0..15."
        ),
        "col_check": "Verification Check / Metric",
        "col_ref": "Reference Value",
        "col_measured": "Measured Value",
        "col_err": "Error / Margin",
        "col_tol": "Tolerance / Criterion",
        "col_status": "Status",
        "v1_rate_row": "Normal VaR Empirical Rate vs. Nominal 1.00%",
        "v1_pof_row": "Normal VaR Kupiec POF p-value",
        "v1_hist_row": "Historical VaR Kupiec POF p-value (Info)",
        "v1_fhs_row": "FHS VaR Kupiec POF p-value (Info)",
        "v2_norm_row": "Fat-Tailed Normal VaR Fails Kupiec (p < 0.05)",
        "v2_hist_row": "Fat-Tailed Historical VaR Passes Kupiec (p >= 0.05)",
        "v2_fhs_row": "Fat-Tailed FHS VaR Kupiec p-value (Info)",
        "v3_pof_lr": "Fixed Example LR_POF vs. Hand Formula",
        "v3_ind_lr": "Fixed Example LR_IND vs. Hand Formula",
        "v3_cc_lr": "Fixed Example LR_CC = LR_POF + LR_IND",
        "v3_p_pof": "chi2_sf(LR_POF, df=1) vs. erfc(sqrt(LR/2))",
        "v3_p_ind": "chi2_sf(LR_IND, df=1) vs. erfc(sqrt(LR/2))",
        "v3_p_cc": "chi2_sf(LR_CC, df=2) vs. exp(-LR/2)",
        "v4_green_row": "Max Green Exceptions at 250d / 99%",
        "v4_yellow_row": "Yellow Zone Range at 250d / 99%",
        "v4_red_row": "Min Red Exceptions at 250d / 99%",
        "v4_all16_row": "All k in 0..15 Match Official Basel Zones",
        "m_norm_short": "Parametric-Normal",
        "m_hist_short": "Historical (HS)",
        "m_fhs_short": "Filtered Hist. (FHS)",
        "chart_ret_title": "Daily Returns & One-Step-Ahead -VaR Forecasts ({alpha:.1f}%)",
        "chart_rug_title": "Exception Timing & Clustering Comparison Across Methods",
        "chart_zoom_title": "Zoomed 250-Day VaR Backtest (Days {s}–{e})",
        "chart_day_axis": "Backtest Day (t)",
        "chart_ret_axis": "Daily Return (%)",
        "chart_ret_lbl": "Daily Return",
        "chart_lr_title": "LR Statistics vs. Chi-Square Critical Values ({sig:.0f}%)",
        "chart_pval_title": "Backtest p-Values (Log Scale) vs. Significance Threshold",
        "chart_lr_axis": "Likelihood-Ratio Statistic",
        "chart_pval_axis": "p-Value (Log Scale)",
        "chart_crit1": "χ²(1) crit ({c:.2f})",
        "chart_crit2": "χ²(2) crit ({c:.2f})",
        "chart_sig_lbl": "Significance {sig:.0f}%",
        "chart_roll_title": "Rolling 250-Day Exception Counts & Basel Zones ({alpha:.1f}% VaR)",
        "chart_roll_y": "Exceptions in Trailing 250 Days",
        "chart_binom_title": "Exact Binomial Distribution at 250 Days (p = {p:.2f}%)",
        "chart_binom_x": "Number of Exceptions (k)",
        "chart_binom_y": "Probability P(X = k)",
        "chart_green_lbl": "Green (<= {g})",
        "chart_yellow_lbl": "Yellow ({y0}–{y1})",
        "chart_red_lbl": "Red (>= {r})",
    },
    "zh": {
        "page_title": "#35 · VaR 回测与巴塞尔检验",
        "app_title": "#35 · VaR 回测与巴塞尔检验",
        "app_subtitle": (
            "正态与厚尾（学生 t / GARCH）收益模拟（种子 42）、历史模拟法 / 参数正态法 / 滤波历史模拟法（FHS）VaR、"
            "Kupiec 与 Christoffersen 似然比检验（纯 NumPy 不完全伽马卡方 p 值）、巴塞尔红绿灯区间及自动化验证。"
        ),
        "lang_label": "Language / 语言",
        "sidebar_header": "VaR 回测参数控制",
        "seed_badge": "固定随机种子：42（结果完全可复现）",
        "preset_label": "市场情景预设",
        "preset_garch_t": "GARCH(1,1) + 学生 t 厚尾（默认）",
        "preset_iid_normal": "独立同分布正态基准（i.i.d. Normal）",
        "preset_iid_t": "独立同分布重厚尾学生 t（ν = 2.5）",
        "preset_vol_shock": "波动率突变 + 学生 t 厚尾",
        "dgp_section": "收益生成过程与 VaR 窗口",
        "regime_label": "收益生成机制",
        "reg_garch_t": "GARCH(1,1) + 学生 t",
        "reg_iid_normal": "i.i.d. 正态分布",
        "reg_iid_t": "i.i.d. 学生 t 分布",
        "reg_vol_shock": "波动率跳跃 + 学生 t",
        "n_test_label": "回测期长度 T（交易日数）",
        "window_label": "滚动估计窗口 W（交易日数）",
        "alpha_label": "VaR 置信水平 α（%）",
        "vol_label": "无条件日度波动率 σ（%）",
        "nu_label": "学生 t 自由度 ν",
        "adv_expander": "GARCH、FHS 与假设检验高级设置",
        "garch_a_label": "GARCH 冲击权重 α_g",
        "garch_b_label": "GARCH 持续性系数 β_g",
        "ewma_lam_label": "FHS EWMA 衰减因子 λ",
        "sig_level_label": "假设检验显著性水平（%）",
        "reset_adv_btn": "重置高级默认设置",
        "guide_expander": "通俗说明：什么是 VaR 回测与巴塞尔红绿灯？",
        "guide_body": (
            "**什么是 VaR 回测？** 风险价值（$\\mathrm{VaR}_\\alpha$）是每日亏损警戒线，理论上只应有 "
            "$p = 1 - \\alpha$ 的交易日发生突破（例如 99% VaR 对应 1% 的突破率）。当实际亏损超过预测值"
            "（$L_t > \\mathrm{VaR}_t$）时，记为一次**突破事件 / 例外（Exception）**（$I_t = 1$）。\n\n"
            "- **三种经典 VaR 计算方法：**\n"
            "  1. **参数正态法（Parametric-Normal）：** 估计滚动均值和标准差并乘以正态分位数 $z_\\alpha$。"
            "计算简单，但在厚尾暴跌或波动率聚集时会严重失效。\n"
            "  2. **历史模拟法（HS）：** 直接取滚动历史亏损的经验分位数。不依赖正态假设、能适应厚尾，但对波动率突发跃升反应滞后。\n"
            "  3. **滤波历史模拟法（FHS）：** 先用 EWMA 滤波估计条件波动率 $\\hat{\\sigma}_t$，对标准化残差取经验分位数，"
            "再乘以当日预测波动率——同时刻画*波动率聚集*与*厚尾特征*。\n"
            "- **Kupiec 失败比例检验（$\\mathrm{LR}_{\\text{POF}} \\sim \\chi^2_1$）：** 检验总体突破比例是否与名义水平 $p$ 一致（无条件覆盖）。\n"
            "- **Christoffersen 独立性（$\\mathrm{LR}_{\\text{IND}} \\sim \\chi^2_1$）与条件覆盖检验（$\\mathrm{LR}_{\\text{CC}} = \\mathrm{LR}_{\\text{POF}} + \\mathrm{LR}_{\\text{IND}} \\sim \\chi^2_2$）：** "
            "检验突破事件是否相互独立、没有在危机中连续扎堆出现。\n"
            "- **巴塞尔红绿灯区间：** 在 250 个交易日、99% VaR 标准下，监管划分为**绿区**（$\\le 4$ 次）、"
            "**黄区**（$5\\text{--}9$ 次）和**红区**（$\\ge 10$ 次）。"
        ),
        "val_error_header": "输入参数校验提示",
        "val_err_ntest": "回测期长度 T 至少需要 250 个交易日（当前为 {t}）。",
        "val_err_win": "滚动估计窗口 W 必须位于 60 至 1,000 天之间（当前为 {w}）。",
        "val_err_vol": "日度波动率 σ 必须严格大于 0（最低 0.1%）。",
        "val_err_nu": "学生 t 自由度 ν 至少需要 2.5 以保证有限方差（当前为 {nu:.2f}）。",
        "val_err_garch": (
            "不满足 GARCH 平稳性条件：α_g + β_g = {s:.3f} 必须严格小于 0.995。"
        ),
        "val_err_ewma": "EWMA 衰减因子 λ 必须位于 0.50 与 0.99 之间（当前为 {lam:.2f}）。",
        "kpi_expected": "理论预期突破次数",
        "kpi_expected_delta": "名义 {p:.2f}% × {t} 天",
        "kpi_norm": "参数正态法",
        "kpi_hist": "历史模拟法 (HS)",
        "kpi_fhs": "滤波历史法 (FHS)",
        "kpi_exc_val": "{x} 次 ({rate:.2f}%)",
        "kpi_kupiec_ok": "Kupiec 通过 (p={p:.3f})",
        "kpi_kupiec_fail": "Kupiec 拒绝 (p={p:.3f})",
        "tab_series": "1. VaR 曲线与突破事件",
        "tab_tests": "2. Kupiec 与 Christoffersen 检验",
        "tab_basel": "3. 巴塞尔红绿灯区间",
        "tab_verify": "4. 验证面板",
        "series_intro": (
            "对比每日模拟收益率与三种滚动 VaR 包络线（-VaR 曲线）。"
            "标记点表示实际亏损超出模型预测 VaR 的突破交易日。"
        ),
        "series_full_title": "全回测期：日度收益率、VaR 警戒线与突破时间分布",
        "series_zoom_title": "250 天局部 VaR 与突破细节检视器",
        "series_zoom_slider": "选择 250 天放大窗口的起始交易日",
        "tests_intro": (
            "统计回测检验两大核心属性：**无条件覆盖率**（Kupiec POF：总突破次数是否准确）"
            "与**突破独立性**（Christoffersen IND：是否出现聚集扎堆），二者相加构成**条件覆盖检验**（Christoffersen CC）。"
        ),
        "tests_table_title": "统计回测汇总：Kupiec POF 与 Christoffersen IND / CC",
        "col_method": "VaR 方法",
        "col_exc": "突破次数 x",
        "col_exp": "预期次数 pT",
        "col_rate": "实际突破率 (%)",
        "col_lr_pof": "LR_POF",
        "col_p_pof": "p_POF",
        "col_lr_ind": "LR_IND",
        "col_p_ind": "p_IND",
        "col_lr_cc": "LR_CC",
        "col_p_cc": "p_CC",
        "col_verdict": "CC 检验结论",
        "trans_table_title": "突破状态转移计数与聚集性诊断",
        "col_n00": "n00 (0->0)",
        "col_n01": "n01 (0->1)",
        "col_n10": "n10 (1->0)",
        "col_n11": "n11 (1->1)",
        "col_pi01": "π_01 = P(1|0)",
        "col_pi11": "π_11 = P(1|1)",
        "col_avg_var": "平均 VaR (%)",
        "col_avg_exc": "平均超额亏损 (%)",
        "verdict_pass": "通过",
        "verdict_reject": "拒绝",
        "tests_plain_note": (
            "**通俗解读（{sig:.0f}% 显著性水平）：** 理论预期突破 **{exp:.1f}** 次（{p:.2f}%）。"
            "参数正态法突破 **{xn}** 次（CC p={pn:.4f}），历史模拟法突破 **{xh}** 次（CC p={ph:.4f}），"
            "滤波历史法突破 **{xf}** 次（CC p={pf:.4f}）。"
        ),
        "tests_charts_title": "似然比统计量 vs. 卡方临界值与 p 值对比",
        "basel_intro": (
            "依据巴塞尔市场风险框架（250 交易日、99% VaR），利用精确二项累计概率将突破次数划分为"
            "绿区（<=4 次，累计概率 <95%）、黄区（5–9 次，95%–99.99%）与红区（>=10 次，>=99.99%）。"
            "对于其他置信水平，系统自动按同一精确二项分位规则计算对应边界。"
        ),
        "basel_table_title": "巴塞尔红绿灯评估（滚动 250 天窗口与全样本）",
        "col_last250": "最近 250 天突破",
        "col_last_zone": "最近 250 天区间",
        "col_max250": "最差 250 天突破",
        "col_max_zone": "最差 250 天区间",
        "col_mult": "巴塞尔资本乘数 k",
        "col_pct_green": "绿区窗口占比",
        "col_full_zone": "全样本区间",
        "zone_green": "绿区",
        "zone_yellow": "黄区",
        "zone_red": "红区",
        "basel_charts_title": "滚动 250 天突破次数轨迹与精确二项红绿灯分布",
        "verify_intro": (
            "自动化验证面板（固定种子 42）全面核验 Lab AE 四项核心基准："
            "（1）正态收益下突破率匹配名义水平且通过 Kupiec；（2）厚尾下正态 VaR 未通过 Kupiec 而历史 VaR 通过；"
            "（3）固定小样本手工公式精确对齐（< 1e-12）；（4）250 天 99% 边界与巴塞尔规定完全一致。"
        ),
        "verify_all_pass": "全部 4 项验证测试均通过",
        "verify_some_fail": "部分验证项未达标 — 请查看下方详细说明",
        "status_pass": "通过",
        "status_fail": "未通过",
        "status_info": "参考",
        "v1_title": "验证 1 — 正确设定的正态收益（种子 42，T=1000，W=250，99% VaR）",
        "v1_desc": (
            "在 i.i.d. 正态收益下，参数正态法 VaR 的经验突破率应落在名义 1.00% 的 ±2.5 倍二项标准误内，"
            "且 Kupiec POF 检验不拒绝原假设（p >= 0.05）。"
        ),
        "v2_title": "验证 2 — 厚尾学生 t 情景（种子 42，ν=2.5，T=5,000，W=250，99% VaR）",
        "v2_desc": (
            "在重厚尾学生 t 收益下，参数正态法 VaR 严重低估尾部风险并被 Kupiec POF 拒绝（p < 0.05），"
            "而历史模拟法 VaR 能够适应厚尾并通过 Kupiec 检验（p >= 0.05）。"
        ),
        "v3_title": "验证 3 — 固定小样本手工计算校验：精确 LR 与卡方 p 值",
        "v3_desc": (
            "在固定 20 天序列 I = [0,0,1,1,0,0,0,0,1,0,0,0,0,0,0,1,1,0,0,0]、p = 0.10 "
            "（x=5, n00=11, n01=3, n10=3, n11=2）上，程序计算的 LR 统计量与不完全伽马 p 值必须与手工解析公式对齐至 1e-12。"
        ),
        "v4_title": "验证 4 — 巴塞尔 250 天 99% 红绿灯边界校验",
        "v4_desc": (
            "在 N=250、α=99%（p=0.01）下，精确二项 CDF 红绿灯规则必须完全复现巴塞尔官方边界："
            "绿区 <= 4、黄区 5–9、红区 >= 10（遍历 k = 0..15 零误差）。"
        ),
        "col_check": "校验项目 / 指标",
        "col_ref": "参考基准值",
        "col_measured": "实测计算值",
        "col_err": "误差 / 余量",
        "col_tol": "容差 / 判定标准",
        "col_status": "状态",
        "v1_rate_row": "正态 VaR 经验突破率 vs. 名义 1.00%",
        "v1_pof_row": "正态 VaR Kupiec POF p 值",
        "v1_hist_row": "历史 VaR Kupiec POF p 值（参考）",
        "v1_fhs_row": "FHS VaR Kupiec POF p 值（参考）",
        "v2_norm_row": "厚尾下正态 VaR 被 Kupiec 拒绝 (p < 0.05)",
        "v2_hist_row": "厚尾下历史 VaR 通过 Kupiec (p >= 0.05)",
        "v2_fhs_row": "厚尾下 FHS VaR Kupiec p 值（参考）",
        "v3_pof_lr": "固定样本 LR_POF vs. 手工公式",
        "v3_ind_lr": "固定样本 LR_IND vs. 手工公式",
        "v3_cc_lr": "固定样本 LR_CC = LR_POF + LR_IND",
        "v3_p_pof": "chi2_sf(LR_POF, df=1) vs. erfc(sqrt(LR/2))",
        "v3_p_ind": "chi2_sf(LR_IND, df=1) vs. erfc(sqrt(LR/2))",
        "v3_p_cc": "chi2_sf(LR_CC, df=2) vs. exp(-LR/2)",
        "v4_green_row": "250 天 99% 绿区最大突破数",
        "v4_yellow_row": "250 天 99% 黄区突破范围",
        "v4_red_row": "250 天 99% 红区最小突破数",
        "v4_all16_row": "遍历 k = 0..15 全部匹配巴塞尔官方分区",
        "m_norm_short": "参数正态法",
        "m_hist_short": "历史模拟法 (HS)",
        "m_fhs_short": "滤波历史法 (FHS)",
        "chart_ret_title": "日度收益率与一步向前 -VaR 预测线（{alpha:.1f}%）",
        "chart_rug_title": "三种方法突破发生时间与聚集对比",
        "chart_zoom_title": "250 天局部 VaR 回测放大图（第 {s}–{e} 天）",
        "chart_day_axis": "回测交易日 (t)",
        "chart_ret_axis": "日度收益率 (%)",
        "chart_ret_lbl": "日度收益率",
        "chart_lr_title": "似然比统计量 vs. 卡方临界值（{sig:.0f}%）",
        "chart_pval_title": "回测 p 值对比（对数坐标）vs. 显著性水平",
        "chart_lr_axis": "似然比统计量 (LR)",
        "chart_pval_axis": "p 值（对数坐标）",
        "chart_crit1": "χ²(1) 临界值 ({c:.2f})",
        "chart_crit2": "χ²(2) 临界值 ({c:.2f})",
        "chart_sig_lbl": "显著性 {sig:.0f}%",
        "chart_roll_title": "滚动 250 天突破次数与巴塞尔红绿灯区（{alpha:.1f}% VaR）",
        "chart_roll_y": "过去 250 天累计突破次数",
        "chart_binom_title": "250 天精确二项分布与红绿灯划分（p = {p:.2f}%）",
        "chart_binom_x": "突破次数 (k)",
        "chart_binom_y": "概率 P(X = k)",
        "chart_green_lbl": "绿区 (<= {g})",
        "chart_yellow_lbl": "黄区 ({y0}–{y1})",
        "chart_red_lbl": "红区 (>= {r})",
    },
}

assert set(TRANSLATIONS["en"].keys()) == set(
    TRANSLATIONS["zh"].keys()
), "Translation dictionaries must have identical key sets."


# ---------------------------------------------------------------------------
# Pure-Math Special Functions: Incomplete Gamma, Chi-Square, Normal & Binomial
# ---------------------------------------------------------------------------
def _gamma_p_series(a: float, x: float) -> float:
    """Lower regularized incomplete gamma P(a, x) via power series (x < a + 1)."""
    if x <= 0.0:
        return 0.0
    ap = a
    term = 1.0 / a
    total = term
    for _ in range(300):
        ap += 1.0
        term *= x / ap
        total += term
        if abs(term) <= abs(total) * 1.0e-15:
            break
    val = total * math.exp(-x + a * math.log(x) - math.lgamma(a))
    return max(0.0, min(1.0, val))


def _gamma_q_cf(a: float, x: float) -> float:
    """Upper regularized incomplete gamma Q(a, x) via Lentz continued fraction (x >= a + 1)."""
    fpmin = 1.0e-300
    b = x + 1.0 - a
    c = 1.0 / fpmin
    d = 1.0 / b
    h = d
    for i in range(1, 300):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        if abs(d) < fpmin:
            d = fpmin
        c = b + an / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1.0e-15:
            break
    val = math.exp(-x + a * math.log(x) - math.lgamma(a)) * h
    return max(0.0, min(1.0, val))


def regularized_gamma_q(a: float, x: float) -> float:
    """Upper regularized incomplete gamma function Q(a, x) = Gamma(a, x) / Gamma(a)."""
    if x <= 0.0:
        return 1.0
    if x < a + 1.0:
        return max(0.0, min(1.0, 1.0 - _gamma_p_series(a, x)))
    return _gamma_q_cf(a, x)


def chi2_sf(x: float, df: int) -> float:
    """Chi-square survival function P(Chi2_df >= x) via incomplete gamma Q(df/2, x/2)."""
    if x <= 0.0:
        return 1.0
    return regularized_gamma_q(0.5 * float(df), 0.5 * float(x))


def chi2_crit(sig_level: float, df: int) -> float:
    """Upper chi-square critical value via bisection on chi2_sf."""
    lo = 0.0
    hi = max(10.0, float(df) * 4.0)
    while chi2_sf(hi, df) > sig_level:
        hi *= 2.0
        if hi > 1.0e6:
            break
    for _ in range(70):
        mid = 0.5 * (lo + hi)
        if chi2_sf(mid, df) > sig_level:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def binomial_pmf(k: int, n: int, p: float) -> float:
    """Exact binomial probability mass P(X = k) computed in log space."""
    if k < 0 or k > n:
        return 0.0
    if p <= 0.0:
        return 1.0 if k == 0 else 0.0
    if p >= 1.0:
        return 1.0 if k == n else 0.0
    log_val = (
        math.lgamma(n + 1)
        - math.lgamma(k + 1)
        - math.lgamma(n - k + 1)
        + k * math.log(p)
        + (n - k) * math.log1p(-p)
    )
    return math.exp(log_val)


def binomial_cdf(k: int, n: int, p: float) -> float:
    """Exact binomial cumulative probability P(X <= k)."""
    if k < 0:
        return 0.0
    if k >= n:
        return 1.0
    total = 0.0
    for j in range(0, k + 1):
        total += binomial_pmf(j, n, p)
    return max(0.0, min(1.0, total))


def weibull_quantile(arr: np.ndarray, q: float) -> float:
    """
    Order-statistic quantile using Weibull plotting position r = q * (n + 1).
    Yields unbiased out-of-sample exceedance rate E[P(X_new > q_hat)] = 1 - q for i.i.d. data.
    """
    s = np.sort(arr)
    n = len(s)
    pos = q * (n + 1.0) - 1.0
    if pos <= 0.0:
        return float(s[0])
    if pos >= n - 1:
        return float(s[-1])
    lo = int(math.floor(pos))
    hi = lo + 1
    frac = pos - lo
    return float(s[lo] + frac * (s[hi] - s[lo]))


# ---------------------------------------------------------------------------
# Quantitative Core: Return DGP, VaR Models, Backtests & Basel Zones
# ---------------------------------------------------------------------------
def validate_inputs(
    n_test: int,
    window: int,
    daily_vol_pct: float,
    nu: float,
    regime: str,
    garch_alpha: float,
    garch_beta: float,
    ewma_lambda: float,
    t: dict[str, str],
) -> tuple[bool, list[str]]:
    """Validate sidebar parameters and return (is_valid, error_messages)."""
    errors: list[str] = []
    if n_test < 250:
        errors.append(t["val_err_ntest"].format(t=n_test))
    if window < 60 or window > 1000:
        errors.append(t["val_err_win"].format(w=window))
    if daily_vol_pct < 0.1:
        errors.append(t["val_err_vol"])
    if regime != "iid_normal" and nu < 2.5:
        errors.append(t["val_err_nu"].format(nu=nu))
    if regime == "garch_t" and (garch_alpha + garch_beta >= 0.995):
        errors.append(t["val_err_garch"].format(s=garch_alpha + garch_beta))
    if not (0.50 <= ewma_lambda <= 0.99):
        errors.append(t["val_err_ewma"].format(lam=ewma_lambda))
    return (len(errors) == 0), errors


def generate_returns(
    regime: str,
    n_total: int,
    daily_vol: float,
    nu: float,
    garch_alpha: float = 0.10,
    garch_beta: float = 0.87,
    seed: int = SEED,
) -> dict[str, np.ndarray]:
    """Generate synthetic daily returns under Normal, Student-t, GARCH(1,1)-t, or Vol-Shock regimes."""
    rng = np.random.default_rng(seed)
    mu_daily = 0.0002

    if regime == "iid_normal":
        z = rng.standard_normal(n_total)
        sigma_true = np.full(n_total, daily_vol, dtype=float)
        returns = mu_daily + daily_vol * z
    elif regime == "iid_t":
        scale_unit = math.sqrt((nu - 2.0) / nu)
        z = rng.standard_t(df=nu, size=n_total) * scale_unit
        sigma_true = np.full(n_total, daily_vol, dtype=float)
        returns = mu_daily + daily_vol * z
    elif regime == "garch_t":
        scale_unit = math.sqrt((nu - 2.0) / nu)
        z = rng.standard_t(df=nu, size=n_total) * scale_unit
        omega = (daily_vol ** 2) * (1.0 - garch_alpha - garch_beta)
        var_arr = np.empty(n_total, dtype=float)
        ret_arr = np.empty(n_total, dtype=float)
        var_t = daily_vol ** 2
        for idx in range(n_total):
            var_arr[idx] = var_t
            sig_t = math.sqrt(var_t)
            eps_t = sig_t * float(z[idx])
            ret_arr[idx] = mu_daily + eps_t
            var_t = omega + garch_alpha * (eps_t * eps_t) + garch_beta * var_t
        sigma_true = np.sqrt(var_arr)
        returns = ret_arr
    else:
        # Volatility regime shift (calm -> high-vol crisis -> recovery) with Student-t innovations
        scale_unit = math.sqrt((nu - 2.0) / nu)
        z = rng.standard_t(df=nu, size=n_total) * scale_unit
        sigma_true = np.full(n_total, daily_vol, dtype=float)
        s1 = int(n_total * 0.48)
        s2 = int(n_total * 0.72)
        sigma_true[s1:s2] = daily_vol * 2.4
        sigma_true[s2:] = daily_vol * 1.15
        returns = mu_daily + sigma_true * z

    return {
        "returns": returns,
        "sigma_true": sigma_true,
    }


def compute_var_models(
    returns: np.ndarray,
    window: int,
    alpha: float,
    ewma_lambda: float = 0.94,
) -> dict[str, Any]:
    """
    Compute one-step-ahead VaR forecasts (strictly causal) for days t = window .. N-1:
      - Parametric-Normal VaR
      - Historical Simulation (HS) VaR (unbiased Weibull order-statistic quantile)
      - Filtered Historical Simulation (FHS) VaR (EWMA vol filter + Weibull quantile)
    """
    n_total = len(returns)
    n_test = n_total - window
    z_alpha = normal_quantile(alpha)

    # Strictly causal EWMA conditional volatility forecast sigma_hat[t] uses returns up to t-1
    init_n = min(30, window)
    init_var = max(float(np.var(returns[:init_n], ddof=1)), 1e-10)
    ewma_var = np.empty(n_total, dtype=float)
    ewma_var[0] = init_var
    for idx in range(1, n_total):
        prev_r = float(returns[idx - 1])
        ewma_var[idx] = ewma_lambda * ewma_var[idx - 1] + (1.0 - ewma_lambda) * (prev_r * prev_r)
    ewma_vol = np.sqrt(np.maximum(ewma_var, 1e-12))

    var_norm = np.empty(n_test, dtype=float)
    var_hist = np.empty(n_test, dtype=float)
    var_fhs = np.empty(n_test, dtype=float)

    for j in range(n_test):
        t_idx = window + j
        r_win = returns[t_idx - window : t_idx]
        s_win = ewma_vol[t_idx - window : t_idx]

        mu_hat = float(np.mean(r_win))
        sd_hat = float(np.std(r_win, ddof=1))

        # 1. Parametric-Normal VaR (positive loss threshold)
        var_norm[j] = -mu_hat + z_alpha * sd_hat

        # 2. Historical Simulation VaR (unbiased Weibull quantile of trailing losses)
        var_hist[j] = weibull_quantile(-r_win, alpha)

        # 3. Filtered Historical Simulation VaR
        std_losses = -(r_win - mu_hat) / s_win
        q_std = weibull_quantile(std_losses, alpha)
        var_fhs[j] = -mu_hat + float(ewma_vol[t_idx]) * q_std

    test_returns = returns[window:]
    test_losses = -test_returns

    exc_norm = (test_losses > var_norm).astype(int)
    exc_hist = (test_losses > var_hist).astype(int)
    exc_fhs = (test_losses > var_fhs).astype(int)

    return {
        "days": np.arange(1, n_test + 1, dtype=int),
        "test_returns": test_returns,
        "test_losses": test_losses,
        "ewma_vol_test": ewma_vol[window:],
        "models": {
            "norm": {"var": var_norm, "exc": exc_norm},
            "hist": {"var": var_hist, "exc": exc_hist},
            "fhs": {"var": var_fhs, "exc": exc_fhs},
        },
    }


def _xlogp(count: int, prob: float) -> float:
    """Safe count * log(prob) where 0 * log(0) = 0."""
    if count <= 0:
        return 0.0
    return float(count) * math.log(max(prob, 1e-300))


def run_backtest_statistics(
    exceptions: np.ndarray,
    alpha: float,
    var_series: np.ndarray = None,
    losses: np.ndarray = None,
) -> dict[str, Any]:
    """
    Compute Kupiec POF, Christoffersen Independence (IND), and Christoffersen
    Conditional Coverage (CC) likelihood-ratio tests with pure-math chi-square p-values.
    """
    exc = np.asarray(exceptions, dtype=int)
    n_obs = len(exc)
    p = 1.0 - alpha
    x = int(np.sum(exc))
    p_hat = x / n_obs if n_obs > 0 else 0.0

    # 1. Kupiec Proportion of Failures (POF), chi2(1)
    ll_null_pof = _xlogp(n_obs - x, 1.0 - p) + _xlogp(x, p)
    ll_alt_pof = _xlogp(n_obs - x, 1.0 - p_hat) + _xlogp(x, p_hat)
    lr_pof = max(0.0, 2.0 * (ll_alt_pof - ll_null_pof))
    p_pof = chi2_sf(lr_pof, df=1)

    # 2. Christoffersen Independence (IND), chi2(1)
    prev = exc[:-1]
    curr = exc[1:]
    n00 = int(np.sum((prev == 0) & (curr == 0)))
    n01 = int(np.sum((prev == 0) & (curr == 1)))
    n10 = int(np.sum((prev == 1) & (curr == 0)))
    n11 = int(np.sum((prev == 1) & (curr == 1)))

    n0 = n00 + n01
    n1 = n10 + n11
    n_trans = n0 + n1

    if n0 == 0 or n1 == 0 or n_trans == 0:
        pi01 = n01 / n0 if n0 > 0 else 0.0
        pi11 = n11 / n1 if n1 > 0 else 0.0
        pi2 = (n01 + n11) / n_trans if n_trans > 0 else 0.0
        lr_ind = 0.0
        p_ind = 1.0
    else:
        pi01 = n01 / n0
        pi11 = n11 / n1
        pi2 = (n01 + n11) / n_trans
        ll_null_ind = _xlogp(n00 + n10, 1.0 - pi2) + _xlogp(n01 + n11, pi2)
        ll_alt_ind = (
            _xlogp(n00, 1.0 - pi01)
            + _xlogp(n01, pi01)
            + _xlogp(n10, 1.0 - pi11)
            + _xlogp(n11, pi11)
        )
        lr_ind = max(0.0, 2.0 * (ll_alt_ind - ll_null_ind))
        p_ind = chi2_sf(lr_ind, df=1)

    # 3. Christoffersen Conditional Coverage (CC), chi2(2)
    lr_cc = lr_pof + lr_ind
    p_cc = chi2_sf(lr_cc, df=2)

    mean_var = float(np.mean(var_series)) if var_series is not None else 0.0
    if var_series is not None and losses is not None and x > 0:
        mean_breach_excess = float(np.mean(losses[exc == 1] - var_series[exc == 1]))
    else:
        mean_breach_excess = 0.0

    return {
        "n_obs": n_obs,
        "x": x,
        "expected": p * n_obs,
        "p_hat": p_hat,
        "p_nom": p,
        "lr_pof": lr_pof,
        "p_pof": p_pof,
        "n00": n00,
        "n01": n01,
        "n10": n10,
        "n11": n11,
        "pi01": pi01,
        "pi11": pi11,
        "pi2": pi2,
        "lr_ind": lr_ind,
        "p_ind": p_ind,
        "lr_cc": lr_cc,
        "p_cc": p_cc,
        "mean_var": mean_var,
        "mean_breach_excess": mean_breach_excess,
    }


def basel_zone(n_exceptions: int, n_days: int, alpha: float) -> tuple[str, float]:
    """
    Classify exception count into Basel traffic-light zone via exact binomial CDF:
      - green:  P(X <= k) < 0.95
      - yellow: 0.95 <= P(X <= k) < 0.9999
      - red:    P(X <= k) >= 0.9999
    At n_days=250, alpha=0.99: green <= 4, yellow 5-9, red >= 10 exactly.
    """
    cdf_val = binomial_cdf(n_exceptions, n_days, 1.0 - alpha)
    if cdf_val < 0.95:
        return "green", cdf_val
    if cdf_val < 0.9999:
        return "yellow", cdf_val
    return "red", cdf_val


def basel_boundaries(n_days: int, alpha: float) -> tuple[int, int]:
    """Return (max_green, min_red) exception thresholds for given n_days and alpha."""
    p = 1.0 - alpha
    max_green = -1
    min_red = n_days
    for k in range(0, n_days + 1):
        cdf_val = binomial_cdf(k, n_days, p)
        if cdf_val < 0.95:
            max_green = k
        if cdf_val >= 0.9999:
            min_red = k
            break
    return max_green, min_red


def basel_capital_multiplier(n_exceptions_250: int, alpha: float) -> float:
    """Official Basel 1996 multiplier schedule for 99% VaR (or scaled zone fallback)."""
    if abs(alpha - 0.99) < 1e-6:
        if n_exceptions_250 <= 4:
            return 3.00
        table = {5: 3.40, 6: 3.50, 7: 3.65, 8: 3.75, 9: 3.85}
        return table.get(n_exceptions_250, 4.00)
    z_name, _ = basel_zone(n_exceptions_250, BASEL_DAYS, alpha)
    if z_name == "green":
        return 3.00
    if z_name == "yellow":
        return 3.65
    return 4.00


def rolling_window_exceptions(exceptions: np.ndarray, win_len: int = BASEL_DAYS) -> np.ndarray:
    """Compute trailing sum of exceptions over rolling windows of length win_len."""
    exc = np.asarray(exceptions, dtype=int)
    if len(exc) < win_len:
        return np.array([int(np.sum(exc))], dtype=int)
    csum = np.concatenate([[0], np.cumsum(exc)])
    return (csum[win_len:] - csum[:-win_len]).astype(int)


# ---------------------------------------------------------------------------
# Automated Verification Suite (Deterministic, Seed 42)
# ---------------------------------------------------------------------------
def run_verification_suite() -> dict[str, Any]:
    """
    Run all four Lab AE verification checks deterministically with seed 42:
      1. Correctly specified i.i.d. Normal returns (T=1000, W=250, 99% VaR)
      2. Fat-tailed i.i.d. Student-t returns (nu=2.5, T=5000, W=250, 99% VaR)
      3. Hand-computed fixed 20-day exception sequence (LR & incomplete-gamma p-values)
      4. Basel 250-day 99% traffic-light boundaries (green <= 4, yellow 5-9, red >= 10)
    """
    # Check 1: Correctly specified Normal returns
    v1_w, v1_t, v1_alpha = 250, 1000, 0.99
    sim_norm = generate_returns("iid_normal", v1_w + v1_t, daily_vol=0.012, nu=5.0, seed=SEED)
    var_norm_run = compute_var_models(sim_norm["returns"], window=v1_w, alpha=v1_alpha)
    bt1_norm = run_backtest_statistics(var_norm_run["models"]["norm"]["exc"], v1_alpha)
    bt1_hist = run_backtest_statistics(var_norm_run["models"]["hist"]["exc"], v1_alpha)
    bt1_fhs = run_backtest_statistics(var_norm_run["models"]["fhs"]["exc"], v1_alpha)

    p1 = 1.0 - v1_alpha
    binom_se_1 = math.sqrt(p1 * (1.0 - p1) / v1_t)
    binom_tol_1 = 2.5 * binom_se_1
    v1_rate_ok = abs(bt1_norm["p_hat"] - p1) <= binom_tol_1
    v1_kupiec_ok = bt1_norm["p_pof"] >= 0.05
    v1_pass = v1_rate_ok and v1_kupiec_ok

    # Check 2: Fat-tailed Student-t returns (Normal VaR fails Kupiec; Historical VaR passes)
    v2_w, v2_t, v2_alpha, v2_nu = 250, BENCH_HEAVY_T, 0.99, 2.5
    sim_fat = generate_returns("iid_t", v2_w + v2_t, daily_vol=0.014, nu=v2_nu, seed=SEED)
    var_fat_run = compute_var_models(sim_fat["returns"], window=v2_w, alpha=v2_alpha)
    bt2_norm = run_backtest_statistics(var_fat_run["models"]["norm"]["exc"], v2_alpha)
    bt2_hist = run_backtest_statistics(var_fat_run["models"]["hist"]["exc"], v2_alpha)
    bt2_fhs = run_backtest_statistics(var_fat_run["models"]["fhs"]["exc"], v2_alpha)

    v2_norm_fails = bt2_norm["p_pof"] < 0.05
    v2_hist_passes = bt2_hist["p_pof"] >= 0.05
    v2_pass = v2_norm_fails and v2_hist_passes

    # Check 3: Hand-computed fixed example (T=20, p=0.10, x=5, n00=11, n01=3, n10=3, n11=2)
    bt3 = run_backtest_statistics(np.asarray(FIXED_EXAMPLE_SEQ, dtype=int), 1.0 - FIXED_EXAMPLE_P)
    ref_lr_pof = 2.0 * (5.0 * math.log(0.25 / 0.10) + 15.0 * math.log(0.75 / 0.90))
    ref_ll1_ind = (
        11.0 * math.log(11.0 / 14.0)
        + 3.0 * math.log(3.0 / 14.0)
        + 3.0 * math.log(3.0 / 5.0)
        + 2.0 * math.log(2.0 / 5.0)
    )
    ref_ll0_ind = 14.0 * math.log(14.0 / 19.0) + 5.0 * math.log(5.0 / 19.0)
    ref_lr_ind = 2.0 * (ref_ll1_ind - ref_ll0_ind)
    ref_lr_cc = ref_lr_pof + ref_lr_ind

    ref_p_pof = math.erfc(math.sqrt(ref_lr_pof / 2.0))
    ref_p_ind = math.erfc(math.sqrt(ref_lr_ind / 2.0))
    ref_p_cc = math.exp(-ref_lr_cc / 2.0)

    v3_errs = {
        "lr_pof": abs(bt3["lr_pof"] - ref_lr_pof),
        "lr_ind": abs(bt3["lr_ind"] - ref_lr_ind),
        "lr_cc": abs(bt3["lr_cc"] - ref_lr_cc),
        "p_pof": abs(bt3["p_pof"] - ref_p_pof),
        "p_ind": abs(bt3["p_ind"] - ref_p_ind),
        "p_cc": abs(bt3["p_cc"] - ref_p_cc),
    }
    v3_pass = all(err < LR_MATCH_TOL for err in v3_errs.values())

    # Check 4: Basel traffic-light boundaries at 250 days, 99% VaR
    max_g, min_r = basel_boundaries(BASEL_DAYS, BASEL_ALPHA)
    mismatches = 0
    for k in range(0, 16):
        z_calc, _ = basel_zone(k, BASEL_DAYS, BASEL_ALPHA)
        z_ref = "green" if k <= 4 else ("yellow" if k <= 9 else "red")
        if z_calc != z_ref:
            mismatches += 1
    cdf_4 = binomial_cdf(4, BASEL_DAYS, 0.01)
    cdf_5 = binomial_cdf(5, BASEL_DAYS, 0.01)
    cdf_9 = binomial_cdf(9, BASEL_DAYS, 0.01)
    cdf_10 = binomial_cdf(10, BASEL_DAYS, 0.01)

    v4_g_ok = max_g == 4
    v4_y_ok = (max_g + 1 == 5) and (min_r - 1 == 9)
    v4_r_ok = min_r == 10
    v4_all_ok = mismatches == 0
    v4_pass = v4_g_ok and v4_y_ok and v4_r_ok and v4_all_ok

    return {
        "v1": {
            "pass": v1_pass,
            "rate_ok": v1_rate_ok,
            "kupiec_ok": v1_kupiec_ok,
            "bt_norm": bt1_norm,
            "bt_hist": bt1_hist,
            "bt_fhs": bt1_fhs,
            "binom_tol": binom_tol_1,
        },
        "v2": {
            "pass": v2_pass,
            "norm_fails": v2_norm_fails,
            "hist_passes": v2_hist_passes,
            "bt_norm": bt2_norm,
            "bt_hist": bt2_hist,
            "bt_fhs": bt2_fhs,
        },
        "v3": {
            "pass": v3_pass,
            "bt": bt3,
            "ref_lr_pof": ref_lr_pof,
            "ref_lr_ind": ref_lr_ind,
            "ref_lr_cc": ref_lr_cc,
            "ref_p_pof": ref_p_pof,
            "ref_p_ind": ref_p_ind,
            "ref_p_cc": ref_p_cc,
            "errs": v3_errs,
        },
        "v4": {
            "pass": v4_pass,
            "max_green": max_g,
            "min_red": min_r,
            "mismatches": mismatches,
            "cdf_4": cdf_4,
            "cdf_5": cdf_5,
            "cdf_9": cdf_9,
            "cdf_10": cdf_10,
            "g_ok": v4_g_ok,
            "y_ok": v4_y_ok,
            "r_ok": v4_r_ok,
            "all_ok": v4_all_ok,
        },
        "overall_pass": v1_pass and v2_pass and v3_pass and v4_pass,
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


def localized_zone(zone_code: str, t: dict[str, str]) -> str:
    """Format localized Basel traffic-light zone label."""
    mapping = {
        "green": t["zone_green"],
        "yellow": t["zone_yellow"],
        "red": t["zone_red"],
    }
    return f"**{mapping[zone_code]}**"


# ---------------------------------------------------------------------------
# Matplotlib Charts
# ---------------------------------------------------------------------------
def plot_var_series_and_rug(
    res: dict[str, Any],
    alpha_pct: float,
    ct: dict[str, str],
) -> plt.Figure:
    """Top: returns & -VaR lines across full sample. Bottom: exception timing rug across 3 methods."""
    days = res["days"]
    ret_pct = res["test_returns"] * 100.0
    m = res["models"]

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(10.6, 5.8), sharex=True, gridspec_kw={"height_ratios": [2.4, 1.0]}
    )

    ax1.plot(days, ret_pct, color="#B0BEC5", lw=0.7, alpha=0.85, label=ct["chart_ret_lbl"])
    ax1.plot(days, -m["norm"]["var"] * 100.0, color="#E45756", lw=1.4, label=ct["m_norm_short"])
    ax1.plot(days, -m["hist"]["var"] * 100.0, color="#4C78A8", lw=1.4, ls="--", label=ct["m_hist_short"])
    ax1.plot(days, -m["fhs"]["var"] * 100.0, color="#54A24B", lw=1.5, label=ct["m_fhs_short"])

    # Mark FHS and Normal exceptions lightly on returns
    norm_idx = m["norm"]["exc"] == 1
    if np.any(norm_idx):
        ax1.scatter(days[norm_idx], ret_pct[norm_idx], color="#E45756", s=16, alpha=0.75, zorder=5)

    ax1.axhline(0.0, color="#666666", lw=0.7, ls=":")
    ax1.set_ylabel(ct["chart_ret_axis"], fontsize=9.5)
    ax1.set_title(ct["chart_ret_title"].format(alpha=alpha_pct), fontsize=11, fontweight="bold")
    ax1.legend(loc="lower left", ncol=4, frameon=False, fontsize=8.6)
    ax1.grid(alpha=0.25)

    # Bottom rug chart: vertical ticks at exception dates for each method
    y_specs = [
        ("norm", 2, "#E45756", ct["m_norm_short"]),
        ("hist", 1, "#4C78A8", ct["m_hist_short"]),
        ("fhs", 0, "#54A24B", ct["m_fhs_short"]),
    ]
    for key, y_pos, col, _lbl in y_specs:
        ex_days = days[m[key]["exc"] == 1]
        if len(ex_days) > 0:
            ax2.vlines(ex_days, y_pos - 0.34, y_pos + 0.34, color=col, lw=1.6, alpha=0.9)
    ax2.set_yticks([0, 1, 2])
    ax2.set_yticklabels([ct["m_fhs_short"], ct["m_hist_short"], ct["m_norm_short"]], fontsize=9.0)
    ax2.set_ylim(-0.6, 2.6)
    ax2.set_xlabel(ct["chart_day_axis"], fontsize=9.5)
    ax2.set_title(ct["chart_rug_title"], fontsize=10.5, fontweight="bold")
    ax2.grid(axis="x", alpha=0.25)

    fig.tight_layout()
    return fig


def plot_zoomed_var(
    res: dict[str, Any],
    start_idx: int,
    zoom_len: int,
    ct: dict[str, str],
) -> plt.Figure:
    """Zoomed 250-day inspection window showing returns, -VaR lines, and individual exceptions."""
    end_idx = min(len(res["days"]), start_idx + zoom_len)
    sl = slice(start_idx, end_idx)
    days = res["days"][sl]
    ret_pct = res["test_returns"][sl] * 100.0
    m = res["models"]

    fig, ax = plt.subplots(figsize=(10.6, 3.9))
    ax.bar(days, ret_pct, width=0.8, color="#CFD8DC", alpha=0.9, label=ct["chart_ret_lbl"])
    ax.plot(days, -m["norm"]["var"][sl] * 100.0, color="#E45756", lw=1.6, label=ct["m_norm_short"])
    ax.plot(days, -m["hist"]["var"][sl] * 100.0, color="#4C78A8", lw=1.6, ls="--", label=ct["m_hist_short"])
    ax.plot(days, -m["fhs"]["var"][sl] * 100.0, color="#54A24B", lw=1.8, label=ct["m_fhs_short"])

    for key, col, marker in [("norm", "#E45756", "o"), ("hist", "#4C78A8", "s"), ("fhs", "#54A24B", "^")]:
        ex_mask = m[key]["exc"][sl] == 1
        if np.any(ex_mask):
            ax.scatter(days[ex_mask], ret_pct[ex_mask], color=col, marker=marker, s=34, zorder=6)

    ax.axhline(0.0, color="#555555", lw=0.8)
    ax.set_xlabel(ct["chart_day_axis"], fontsize=9.5)
    ax.set_ylabel(ct["chart_ret_axis"], fontsize=9.5)
    ax.set_title(
        ct["chart_zoom_title"].format(s=int(days[0]), e=int(days[-1])),
        fontsize=10.8,
        fontweight="bold",
    )
    ax.legend(loc="lower left", ncol=4, frameon=False, fontsize=8.6)
    ax.grid(alpha=0.25)

    fig.tight_layout()
    return fig


def plot_lr_and_pvalues(
    bts: dict[str, dict[str, Any]],
    sig_level: float,
    ct: dict[str, str],
) -> plt.Figure:
    """Left: LR_POF, LR_IND, LR_CC bars vs chi2 critical thresholds. Right: p-values (log scale)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.1))

    keys = ["norm", "hist", "fhs"]
    labels = [ct["m_norm_short"], ct["m_hist_short"], ct["m_fhs_short"]]
    idx = np.arange(len(keys))
    w = 0.25

    lr_pof = [bts[k]["lr_pof"] for k in keys]
    lr_ind = [bts[k]["lr_ind"] for k in keys]
    lr_cc = [bts[k]["lr_cc"] for k in keys]

    ax1.bar(idx - w, lr_pof, w, color="#4C78A8", label="LR_POF (df=1)")
    ax1.bar(idx, lr_ind, w, color="#F58518", label="LR_IND (df=1)")
    ax1.bar(idx + w, lr_cc, w, color="#E45756", label="LR_CC (df=2)")

    c1 = chi2_crit(sig_level, df=1)
    c2 = chi2_crit(sig_level, df=2)
    ax1.axhline(c1, color="#4C78A8", lw=1.3, ls="--", label=ct["chart_crit1"].format(c=c1))
    ax1.axhline(c2, color="#E45756", lw=1.3, ls=":", label=ct["chart_crit2"].format(c=c2))
    ax1.set_xticks(idx)
    ax1.set_xticklabels(labels, fontsize=9.2)
    ax1.set_ylabel(ct["chart_lr_axis"], fontsize=9.5)
    ax1.set_title(ct["chart_lr_title"].format(sig=sig_level * 100.0), fontsize=10.5, fontweight="bold")
    ax1.legend(frameon=False, fontsize=8.0)
    ax1.grid(axis="y", alpha=0.25)

    p_pof = [max(bts[k]["p_pof"], 1e-6) for k in keys]
    p_ind = [max(bts[k]["p_ind"], 1e-6) for k in keys]
    p_cc = [max(bts[k]["p_cc"], 1e-6) for k in keys]

    ax2.bar(idx - w, p_pof, w, color="#4C78A8", label="p_POF")
    ax2.bar(idx, p_ind, w, color="#F58518", label="p_IND")
    ax2.bar(idx + w, p_cc, w, color="#E45756", label="p_CC")
    ax2.axhline(
        sig_level,
        color="#111111",
        lw=1.5,
        ls="--",
        label=ct["chart_sig_lbl"].format(sig=sig_level * 100.0),
    )
    ax2.set_yscale("log")
    ax2.set_ylim(1e-6, 1.4)
    ax2.set_xticks(idx)
    ax2.set_xticklabels(labels, fontsize=9.2)
    ax2.set_ylabel(ct["chart_pval_axis"], fontsize=9.5)
    ax2.set_title(ct["chart_pval_title"], fontsize=10.5, fontweight="bold")
    ax2.legend(frameon=False, fontsize=8.2)
    ax2.grid(True, which="both", axis="y", alpha=0.25)

    fig.tight_layout()
    return fig


def plot_basel_traffic_lights(
    res: dict[str, Any],
    alpha: float,
    ct: dict[str, str],
) -> plt.Figure:
    """Left: rolling 250-day exception counts with traffic-light bands. Right: 250-day binomial PMF."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.2))

    max_g, min_r = basel_boundaries(BASEL_DAYS, alpha)
    m = res["models"]

    r_norm = rolling_window_exceptions(m["norm"]["exc"], BASEL_DAYS)
    r_hist = rolling_window_exceptions(m["hist"]["exc"], BASEL_DAYS)
    r_fhs = rolling_window_exceptions(m["fhs"]["exc"], BASEL_DAYS)
    x_roll = np.arange(BASEL_DAYS, BASEL_DAYS + len(r_norm), dtype=int)

    y_top = max(int(np.max(r_norm)), int(np.max(r_hist)), int(np.max(r_fhs)), min_r + 3) + 1
    ax1.axhspan(0, max_g + 0.5, color="#54A24B", alpha=0.14)
    ax1.axhspan(max_g + 0.5, min_r - 0.5, color="#F2C94C", alpha=0.18)
    ax1.axhspan(min_r - 0.5, y_top, color="#E45756", alpha=0.14)

    ax1.plot(x_roll, r_norm, color="#E45756", lw=1.7, label=ct["m_norm_short"])
    ax1.plot(x_roll, r_hist, color="#4C78A8", lw=1.6, ls="--", label=ct["m_hist_short"])
    ax1.plot(x_roll, r_fhs, color="#2E7D32", lw=1.7, label=ct["m_fhs_short"])

    ax1.set_ylim(0, y_top)
    ax1.set_xlabel(ct["chart_day_axis"], fontsize=9.5)
    ax1.set_ylabel(ct["chart_roll_y"], fontsize=9.5)
    ax1.set_title(ct["chart_roll_title"].format(alpha=alpha * 100.0), fontsize=10.3, fontweight="bold")
    ax1.legend(loc="upper left", frameon=False, fontsize=8.3)
    ax1.grid(alpha=0.25)

    # Right: exact binomial PMF for 250 days colored by traffic-light zone
    p = 1.0 - alpha
    k_max = max(min_r + 4, int(round(BASEL_DAYS * p + 5.0 * math.sqrt(BASEL_DAYS * p * (1.0 - p)))))
    ks = np.arange(0, k_max + 1, dtype=int)
    pmfs = np.array([binomial_pmf(int(k), BASEL_DAYS, p) for k in ks], dtype=float)

    g_mask = ks <= max_g
    y_mask = (ks > max_g) & (ks < min_r)
    r_mask = ks >= min_r

    if np.any(g_mask):
        ax2.bar(
            ks[g_mask],
            pmfs[g_mask],
            color="#54A24B",
            alpha=0.88,
            label=ct["chart_green_lbl"].format(g=max_g),
        )
    if np.any(y_mask):
        ax2.bar(
            ks[y_mask],
            pmfs[y_mask],
            color="#F2B705",
            alpha=0.90,
            label=ct["chart_yellow_lbl"].format(y0=max_g + 1, y1=min_r - 1),
        )
    if np.any(r_mask):
        ax2.bar(
            ks[r_mask],
            pmfs[r_mask],
            color="#E45756",
            alpha=0.90,
            label=ct["chart_red_lbl"].format(r=min_r),
        )

    ax2.set_xlabel(ct["chart_binom_x"], fontsize=9.5)
    ax2.set_ylabel(ct["chart_binom_y"], fontsize=9.5)
    ax2.set_title(ct["chart_binom_title"].format(p=p * 100.0), fontsize=10.3, fontweight="bold")
    ax2.legend(frameon=False, fontsize=8.4)
    ax2.grid(axis="y", alpha=0.25)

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
        st.session_state["preset_key"] = "garch_t"

    for k, v in PRESETS["garch_t"].items():
        if k not in st.session_state:
            st.session_state[k] = v
    for k, v in DEFAULT_ADVANCED.items():
        if k not in st.session_state:
            st.session_state[k] = v


def apply_selected_preset() -> None:
    """Apply scenario preset parameters when dropdown changes."""
    chosen = st.session_state["preset_key"]
    if chosen in PRESETS:
        for k, v in PRESETS[chosen].items():
            st.session_state[k] = v


def reset_advanced_defaults() -> None:
    """Restore EWMA and hypothesis-test defaults."""
    for k, v in DEFAULT_ADVANCED.items():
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
            "garch_t": t["preset_garch_t"],
            "iid_normal": t["preset_iid_normal"],
            "iid_t": t["preset_iid_t"],
            "vol_shock": t["preset_vol_shock"],
        }
        st.selectbox(
            t["preset_label"],
            options=list(PRESETS.keys()),
            format_func=lambda k: preset_labels[k],
            key="preset_key",
            on_change=apply_selected_preset,
        )

        st.subheader(t["dgp_section"])
        regime_labels = {
            "garch_t": t["reg_garch_t"],
            "iid_normal": t["reg_iid_normal"],
            "iid_t": t["reg_iid_t"],
            "vol_shock": t["reg_vol_shock"],
        }
        st.selectbox(
            t["regime_label"],
            options=list(regime_labels.keys()),
            format_func=lambda k: regime_labels[k],
            key="regime",
        )
        st.slider(t["n_test_label"], min_value=250, max_value=2500, step=50, key="n_test")
        st.slider(t["window_label"], min_value=100, max_value=500, step=25, key="window")
        st.select_slider(
            t["alpha_label"],
            options=[95.0, 97.5, 99.0, 99.5],
            key="alpha_pct",
        )
        st.slider(t["vol_label"], min_value=0.40, max_value=4.00, step=0.10, key="daily_vol_pct")
        st.slider(t["nu_label"], min_value=2.5, max_value=20.0, step=0.5, key="nu")

        with st.expander(t["adv_expander"], expanded=False):
            st.slider(t["garch_a_label"], min_value=0.02, max_value=0.25, step=0.01, key="garch_alpha")
            st.slider(t["garch_b_label"], min_value=0.60, max_value=0.95, step=0.01, key="garch_beta")
            st.slider(t["ewma_lam_label"], min_value=0.80, max_value=0.98, step=0.01, key="ewma_lambda")
            st.select_slider(
                t["sig_level_label"],
                options=[1.0, 5.0, 10.0],
                key="sig_level_pct",
            )
            st.button(t["reset_adv_btn"], on_click=reset_advanced_defaults)

    # Header & Plain-Language Guide
    st.title(t["app_title"])
    st.markdown(t["app_subtitle"])

    with st.expander(t["guide_expander"], expanded=False):
        st.markdown(t["guide_body"])
        st.latex(
            r"\mathrm{LR}_{\mathrm{POF}} = -2\ln\left[\frac{(1-p)^{T-x}p^x}{(1-\hat{p})^{T-x}\hat{p}^x}\right] \sim \chi^2_1, \qquad "
            r"\mathrm{LR}_{\mathrm{IND}} = -2\ln\left[\frac{(1-\pi_2)^{n_{00}+n_{10}}\pi_2^{n_{01}+n_{11}}}{(1-\pi_{01})^{n_{00}}\pi_{01}^{n_{01}}(1-\pi_{11})^{n_{10}}\pi_{11}^{n_{11}}}\right] \sim \chi^2_1, \qquad "
            r"\mathrm{LR}_{\mathrm{CC}} = \mathrm{LR}_{\mathrm{POF}} + \mathrm{LR}_{\mathrm{IND}} \sim \chi^2_2"
        )

    # Extract & Validate Parameters
    regime = str(st.session_state["regime"])
    n_test = int(st.session_state["n_test"])
    window = int(st.session_state["window"])
    alpha_pct = float(st.session_state["alpha_pct"])
    daily_vol_pct = float(st.session_state["daily_vol_pct"])
    nu = float(st.session_state["nu"])
    garch_alpha = float(st.session_state["garch_alpha"])
    garch_beta = float(st.session_state["garch_beta"])
    ewma_lambda = float(st.session_state["ewma_lambda"])
    sig_level_pct = float(st.session_state["sig_level_pct"])

    is_valid, val_errors = validate_inputs(
        n_test=n_test,
        window=window,
        daily_vol_pct=daily_vol_pct,
        nu=nu,
        regime=regime,
        garch_alpha=garch_alpha,
        garch_beta=garch_beta,
        ewma_lambda=ewma_lambda,
        t=t,
    )
    if not is_valid:
        st.error(f"**{t['val_error_header']}**\n\n" + "\n".join(f"- {e}" for e in val_errors))
        return

    alpha = alpha_pct / 100.0
    sig_level = sig_level_pct / 100.0

    # Generate Returns & Compute Three VaR Models (Seed 42)
    sim = generate_returns(
        regime=regime,
        n_total=window + n_test,
        daily_vol=daily_vol_pct / 100.0,
        nu=nu,
        garch_alpha=garch_alpha,
        garch_beta=garch_beta,
        seed=SEED,
    )
    res = compute_var_models(
        returns=sim["returns"],
        window=window,
        alpha=alpha,
        ewma_lambda=ewma_lambda,
    )

    bts: dict[str, dict[str, Any]] = {}
    for key in ("norm", "hist", "fhs"):
        bts[key] = run_backtest_statistics(
            exceptions=res["models"][key]["exc"],
            alpha=alpha,
            var_series=res["models"][key]["var"],
            losses=res["test_losses"],
        )

    # Top KPI Strip
    k1, k2, k3, k4 = st.columns(4)
    p_nom = 1.0 - alpha
    k1.metric(
        t["kpi_expected"],
        f"{p_nom * n_test:.1f}",
        t["kpi_expected_delta"].format(p=p_nom * 100.0, t=n_test),
    )

    def _kpi_delta(bt_d: dict[str, Any]) -> str:
        if bt_d["p_pof"] >= sig_level:
            return t["kpi_kupiec_ok"].format(p=bt_d["p_pof"])
        return t["kpi_kupiec_fail"].format(p=bt_d["p_pof"])

    k2.metric(
        t["kpi_norm"],
        t["kpi_exc_val"].format(x=bts["norm"]["x"], rate=bts["norm"]["p_hat"] * 100.0),
        _kpi_delta(bts["norm"]),
    )
    k3.metric(
        t["kpi_hist"],
        t["kpi_exc_val"].format(x=bts["hist"]["x"], rate=bts["hist"]["p_hat"] * 100.0),
        _kpi_delta(bts["hist"]),
    )
    k4.metric(
        t["kpi_fhs"],
        t["kpi_exc_val"].format(x=bts["fhs"]["x"], rate=bts["fhs"]["p_hat"] * 100.0),
        _kpi_delta(bts["fhs"]),
    )

    tab1, tab2, tab3, tab4 = st.tabs(
        [t["tab_series"], t["tab_tests"], t["tab_basel"], t["tab_verify"]]
    )

    # -----------------------------------------------------------------------
    # TAB 1: VaR Series & Exceptions
    # -----------------------------------------------------------------------
    with tab1:
        st.markdown(t["series_intro"])

        st.subheader(t["series_full_title"])
        fig_series = plot_var_series_and_rug(res, alpha_pct, ct)
        st.pyplot(fig_series)
        plt.close(fig_series)

        st.subheader(t["series_zoom_title"])
        zoom_len = min(BASEL_DAYS, n_test)
        max_start = max(1, n_test - zoom_len + 1)
        if max_start > 1:
            zoom_start = st.slider(
                t["series_zoom_slider"],
                min_value=1,
                max_value=max_start,
                value=max_start, key="flab::w::lab35::zoom_start",
            )
        else:
            zoom_start = 1
        fig_zoom = plot_zoomed_var(res, zoom_start - 1, zoom_len, ct)
        st.pyplot(fig_zoom)
        plt.close(fig_zoom)

    # -----------------------------------------------------------------------
    # TAB 2: Kupiec & Christoffersen Backtests
    # -----------------------------------------------------------------------
    with tab2:
        st.markdown(t["tests_intro"])
        st.subheader(t["tests_table_title"])

        method_specs = [
            ("norm", t["m_norm_short"]),
            ("hist", t["m_hist_short"]),
            ("fhs", t["m_fhs_short"]),
        ]
        bt_headers = [
            t["col_method"],
            t["col_exc"],
            t["col_exp"],
            t["col_rate"],
            t["col_lr_pof"],
            t["col_p_pof"],
            t["col_lr_ind"],
            t["col_p_ind"],
            t["col_lr_cc"],
            t["col_p_cc"],
            t["col_verdict"],
        ]
        bt_rows: list[list[str]] = []
        for key, lbl in method_specs:
            b = bts[key]
            verdict = (
                f"**{t['verdict_pass']}**"
                if b["p_cc"] >= sig_level
                else f"**{t['verdict_reject']}**"
            )
            bt_rows.append(
                [
                    lbl,
                    str(b["x"]),
                    f"{b['expected']:.1f}",
                    f"{b['p_hat'] * 100.0:.2f}%",
                    f"{b['lr_pof']:.3f}",
                    f"{b['p_pof']:.4f}",
                    f"{b['lr_ind']:.3f}",
                    f"{b['p_ind']:.4f}",
                    f"{b['lr_cc']:.3f}",
                    f"{b['p_cc']:.4f}",
                    verdict,
                ]
            )
        st.markdown(
            build_markdown_table(
                bt_headers, bt_rows, ["l", "r", "r", "r", "r", "r", "r", "r", "r", "r", "c"]
            )
        )

        st.info(
            t["tests_plain_note"].format(
                sig=sig_level_pct,
                exp=p_nom * n_test,
                p=p_nom * 100.0,
                xn=bts["norm"]["x"],
                pn=bts["norm"]["p_cc"],
                xh=bts["hist"]["x"],
                ph=bts["hist"]["p_cc"],
                xf=bts["fhs"]["x"],
                pf=bts["fhs"]["p_cc"],
            )
        )

        st.subheader(t["trans_table_title"])
        tr_headers = [
            t["col_method"],
            t["col_n00"],
            t["col_n01"],
            t["col_n10"],
            t["col_n11"],
            t["col_pi01"],
            t["col_pi11"],
            t["col_avg_var"],
            t["col_avg_exc"],
        ]
        tr_rows: list[list[str]] = []
        for key, lbl in method_specs:
            b = bts[key]
            tr_rows.append(
                [
                    lbl,
                    str(b["n00"]),
                    str(b["n01"]),
                    str(b["n10"]),
                    str(b["n11"]),
                    f"{b['pi01'] * 100.0:.2f}%",
                    f"{b['pi11'] * 100.0:.2f}%",
                    f"{b['mean_var'] * 100.0:.3f}%",
                    f"{b['mean_breach_excess'] * 100.0:.3f}%",
                ]
            )
        st.markdown(
            build_markdown_table(tr_headers, tr_rows, ["l", "r", "r", "r", "r", "r", "r", "r", "r"])
        )

        st.subheader(t["tests_charts_title"])
        fig_lr = plot_lr_and_pvalues(bts, sig_level, ct)
        st.pyplot(fig_lr)
        plt.close(fig_lr)

    # -----------------------------------------------------------------------
    # TAB 3: Basel Traffic-Light Zones
    # -----------------------------------------------------------------------
    with tab3:
        st.markdown(t["basel_intro"])
        st.subheader(t["basel_table_title"])

        max_g_cur, _min_r_cur = basel_boundaries(BASEL_DAYS, alpha)
        basel_headers = [
            t["col_method"],
            t["col_last250"],
            t["col_last_zone"],
            t["col_max250"],
            t["col_max_zone"],
            t["col_mult"],
            t["col_pct_green"],
            t["col_full_zone"],
        ]
        basel_rows: list[list[str]] = []
        for key, lbl in method_specs:
            roll_arr = rolling_window_exceptions(res["models"][key]["exc"], BASEL_DAYS)
            last_x = int(roll_arr[-1])
            max_x = int(np.max(roll_arr))
            z_last, _ = basel_zone(last_x, BASEL_DAYS, alpha)
            z_max, _ = basel_zone(max_x, BASEL_DAYS, alpha)
            z_full, _ = basel_zone(bts[key]["x"], n_test, alpha)
            mult = basel_capital_multiplier(last_x, alpha)
            pct_g = float(np.mean(roll_arr <= max_g_cur)) * 100.0
            basel_rows.append(
                [
                    lbl,
                    str(last_x),
                    localized_zone(z_last, t),
                    str(max_x),
                    localized_zone(z_max, t),
                    f"{mult:.2f}",
                    f"{pct_g:.1f}%",
                    localized_zone(z_full, t),
                ]
            )
        st.markdown(
            build_markdown_table(basel_headers, basel_rows, ["l", "r", "c", "r", "c", "r", "r", "c"])
        )

        st.subheader(t["basel_charts_title"])
        fig_basel = plot_basel_traffic_lights(res, alpha, ct)
        st.pyplot(fig_basel)
        plt.close(fig_basel)

    # -----------------------------------------------------------------------
    # TAB 4: Automated Verification Panel
    # -----------------------------------------------------------------------
    with tab4:
        st.markdown(t["verify_intro"])

        # Round 4 uniform summary panel: slot reserved at the top of this tab,
        # filled at the end once every detailed check below has been computed.
        verification_panel_slot = st.empty()
        ver = run_verification_suite()

        if ver["overall_pass"]:
            st.success(t["verify_all_pass"])
        else:
            st.warning(t["verify_some_fail"])

        def badge(ok: bool) -> str:
            return f"**{t['status_pass']}**" if ok else f"**{t['status_fail']}**"

        ver_headers = [
            t["col_check"],
            t["col_ref"],
            t["col_measured"],
            t["col_err"],
            t["col_tol"],
            t["col_status"],
        ]

        # Check 1: Correctly Specified Normal Returns
        v1 = ver["v1"]
        st.subheader(t["v1_title"])
        st.markdown(t["v1_desc"])
        v1_rows = [
            [
                t["v1_rate_row"],
                "1.00%",
                f"{v1['bt_norm']['p_hat'] * 100.0:.2f}% ({v1['bt_norm']['x']}/1000)",
                f"{(v1['bt_norm']['p_hat'] - 0.01) * 100.0:+.2f}%",
                f"<= ±{v1['binom_tol'] * 100.0:.2f}%",
                badge(v1["rate_ok"]),
            ],
            [
                t["v1_pof_row"],
                ">= 0.0500",
                f"{v1['bt_norm']['p_pof']:.4f} (LR={v1['bt_norm']['lr_pof']:.3f})",
                f"{v1['bt_norm']['p_pof'] - 0.05:+.4f}",
                "Do not reject",
                badge(v1["kupiec_ok"]),
            ],
            [
                t["v1_hist_row"],
                ">= 0.0500",
                f"{v1['bt_hist']['p_pof']:.4f} ({v1['bt_hist']['x']}/1000)",
                f"LR={v1['bt_hist']['lr_pof']:.3f}",
                "—",
                t["status_info"],
            ],
            [
                t["v1_fhs_row"],
                ">= 0.0500",
                f"{v1['bt_fhs']['p_pof']:.4f} ({v1['bt_fhs']['x']}/1000)",
                f"LR={v1['bt_fhs']['lr_pof']:.3f}",
                "—",
                t["status_info"],
            ],
        ]
        st.markdown(build_markdown_table(ver_headers, v1_rows, ["l", "r", "r", "r", "r", "c"]))

        # Check 2: Fat-Tailed Regime Comparison
        v2 = ver["v2"]
        st.subheader(t["v2_title"])
        st.markdown(t["v2_desc"])
        v2_rows = [
            [
                t["v2_norm_row"],
                "< 0.0500",
                f"p={v2['bt_norm']['p_pof']:.2e} ({v2['bt_norm']['x']}/{BENCH_HEAVY_T})",
                f"LR={v2['bt_norm']['lr_pof']:.2f}",
                "Reject (< 0.05)",
                badge(v2["norm_fails"]),
            ],
            [
                t["v2_hist_row"],
                ">= 0.0500",
                f"p={v2['bt_hist']['p_pof']:.4f} ({v2['bt_hist']['x']}/{BENCH_HEAVY_T})",
                f"LR={v2['bt_hist']['lr_pof']:.2f}",
                "Pass (>= 0.05)",
                badge(v2["hist_passes"]),
            ],
            [
                t["v2_fhs_row"],
                ">= 0.0500",
                f"p={v2['bt_fhs']['p_pof']:.4f} ({v2['bt_fhs']['x']}/{BENCH_HEAVY_T})",
                f"LR={v2['bt_fhs']['lr_pof']:.2f}",
                "—",
                t["status_info"],
            ],
        ]
        st.markdown(build_markdown_table(ver_headers, v2_rows, ["l", "r", "r", "r", "r", "c"]))


        st.caption(
            "Note (statistical power): Under variance-matched Student-t(ν=4), "
            "99% Normal VaR has true breach rate 1.51% vs nominal 1.00%. At "
            "T=1,500 days Kupiec's 5% POF test has only 41.7% power "
            "(E[x]=22.7 vs rejection cutoff x≥24). Using T=5,000 evaluation "
            "days raises exact power to 90.2% while keeping the strict "
            "p < 0.05 significance level unchanged."
            if lang_choice == "en"
            else "说明（检验功效）：在方差匹配的 Student-t(ν=4) 分布下，正态 99% "
            "VaR 的真实突破率为 1.51%（名义水平 1.00%）。在 T=1,500 交易日下，"
            "5% 显著性水平的 Kupiec POF 检验功效仅为 41.7%（期望突破 22.7 次，"
            "低于拒绝阈值 24 次）。将验证样本扩展至 T=5,000 交易日可在保持严格 "
            "p < 0.05 阈值不变的前提下，将精确检验功效提升至 90.2%。"
        )

        # Check 3: Hand-Computed Fixed Example
        v3 = ver["v3"]
        st.subheader(t["v3_title"])
        st.markdown(t["v3_desc"])
        v3_rows = [
            [
                t["v3_pof_lr"],
                f"{v3['ref_lr_pof']:.10f}",
                f"{v3['bt']['lr_pof']:.10f}",
                f"{v3['errs']['lr_pof']:.2e}",
                f"< {LR_MATCH_TOL:.0e}",
                badge(v3["errs"]["lr_pof"] < LR_MATCH_TOL),
            ],
            [
                t["v3_ind_lr"],
                f"{v3['ref_lr_ind']:.10f}",
                f"{v3['bt']['lr_ind']:.10f}",
                f"{v3['errs']['lr_ind']:.2e}",
                f"< {LR_MATCH_TOL:.0e}",
                badge(v3["errs"]["lr_ind"] < LR_MATCH_TOL),
            ],
            [
                t["v3_cc_lr"],
                f"{v3['ref_lr_cc']:.10f}",
                f"{v3['bt']['lr_cc']:.10f}",
                f"{v3['errs']['lr_cc']:.2e}",
                f"< {LR_MATCH_TOL:.0e}",
                badge(v3["errs"]["lr_cc"] < LR_MATCH_TOL),
            ],
            [
                t["v3_p_pof"],
                f"{v3['ref_p_pof']:.10f}",
                f"{v3['bt']['p_pof']:.10f}",
                f"{v3['errs']['p_pof']:.2e}",
                f"< {LR_MATCH_TOL:.0e}",
                badge(v3["errs"]["p_pof"] < LR_MATCH_TOL),
            ],
            [
                t["v3_p_ind"],
                f"{v3['ref_p_ind']:.10f}",
                f"{v3['bt']['p_ind']:.10f}",
                f"{v3['errs']['p_ind']:.2e}",
                f"< {LR_MATCH_TOL:.0e}",
                badge(v3["errs"]["p_ind"] < LR_MATCH_TOL),
            ],
            [
                t["v3_p_cc"],
                f"{v3['ref_p_cc']:.10f}",
                f"{v3['bt']['p_cc']:.10f}",
                f"{v3['errs']['p_cc']:.2e}",
                f"< {LR_MATCH_TOL:.0e}",
                badge(v3["errs"]["p_cc"] < LR_MATCH_TOL),
            ],
        ]
        st.markdown(build_markdown_table(ver_headers, v3_rows, ["l", "r", "r", "r", "r", "c"]))

        # Check 4: Basel 250-Day 99% Traffic-Light Boundaries
        v4 = ver["v4"]
        st.subheader(t["v4_title"])
        st.markdown(t["v4_desc"])
        v4_rows = [
            [
                t["v4_green_row"],
                "<= 4",
                f"<= {v4['max_green']}",
                f"P(X<=4)={v4['cdf_4']:.5f}",
                "Exact match",
                badge(v4["g_ok"]),
            ],
            [
                t["v4_yellow_row"],
                "5–9",
                f"{v4['max_green'] + 1}–{v4['min_red'] - 1}",
                f"P(X<=5)={v4['cdf_5']:.5f}, P(X<=9)={v4['cdf_9']:.5f}",
                "Exact match",
                badge(v4["y_ok"]),
            ],
            [
                t["v4_red_row"],
                ">= 10",
                f">= {v4['min_red']}",
                f"P(X<=10)={v4['cdf_10']:.5f}",
                "Exact match",
                badge(v4["r_ok"]),
            ],
            [
                t["v4_all16_row"],
                "0 mismatches",
                f"{v4['mismatches']} mismatches",
                "16/16 exact",
                "0 mismatches",
                badge(v4["all_ok"]),
            ],
        ]
        st.markdown(build_markdown_table(ver_headers, v4_rows, ["l", "r", "r", "r", "r", "c"]))


        # --- Round 4 uniform summary panel (rendered in the slot at the top) ---
        with verification_panel_slot.container():
            render_verification_panel(
                [
                    VerificationCheck(
                        name_en="Normal VaR exception rate & Kupiec test pass",
                        name_zh="正态 VaR 例外率与 Kupiec 检验通过",
                        passed=bool(v1["rate_ok"] and v1["kupiec_ok"]),
                        expected="1.00% exceptions, Kupiec p >= 0.05",
                        actual=(
                            f"{v1['bt_norm']['p_hat'] * 100.0:.2f}% "
                            f"({v1['bt_norm']['x']}/1000), "
                            f"p = {v1['bt_norm']['p_pof']:.4f}"
                        ),
                        tolerance=(
                            f"rate within ±{v1['binom_tol'] * 100.0:.2f}% & "
                            "do not reject at 5%"
                        ),
                        detail_en=(
                            f"correctly specified Normal, seed 42; LR = "
                            f"{v1['bt_norm']['lr_pof']:.3f}"
                        ),
                        detail_zh=(
                            f"正确设定的正态收益，种子 42；LR = "
                            f"{v1['bt_norm']['lr_pof']:.3f}"
                        ),
                    ),
                    VerificationCheck(
                        name_en=(
                            "Fat-tailed t: Normal VaR rejected, "
                            "Historical VaR passes"
                        ),
                        name_zh="厚尾 t 情景：正态 VaR 被拒绝、历史 VaR 通过",
                        passed=bool(v2["norm_fails"] and v2["hist_passes"]),
                        expected="p_norm < 0.05 <= p_hist",
                        actual=(
                            f"p_norm = {v2['bt_norm']['p_pof']:.2e}, "
                            f"p_hist = {v2['bt_hist']['p_pof']:.4f}"
                        ),
                        tolerance="Kupiec 5% level (ν = 2.5, T = 5,000)",
                        detail_en=(
                            f"exceptions norm {v2['bt_norm']['x']}/{BENCH_HEAVY_T}, "
                            f"hist {v2['bt_hist']['x']}/{BENCH_HEAVY_T}"
                        ),
                        detail_zh=(
                            f"例外数：正态 {v2['bt_norm']['x']}/{BENCH_HEAVY_T}，"
                            f"历史 {v2['bt_hist']['x']}/{BENCH_HEAVY_T}"
                        ),
                    ),
                    VerificationCheck(
                        name_en=(
                            "Kupiec LR statistic & LR/p-values match "
                            "hand computation"
                        ),
                        name_zh="Kupiec 似然比统计量及 LR/p 值与解析手算精确一致",
                        passed=bool(
                            all(err < LR_MATCH_TOL for err in v3["errs"].values())
                        ),
                        expected=float(v3["ref_lr_pof"]),
                        actual=float(v3["bt"]["lr_pof"]),
                        tolerance=(
                            f"< {LR_MATCH_TOL:.0e} (all 6 LR & p-value errors)"
                        ),
                        detail_en=(
                            f"Kupiec LR_POF shown; max of 6 errors "
                            f"{max(v3['errs'].values()):.2e}"
                        ),
                        detail_zh=(
                            f"显示 Kupiec LR_POF；6 项误差最大值 "
                            f"{max(v3['errs'].values()):.2e}"
                        ),
                    ),
                    VerificationCheck(
                        name_en="Basel traffic-light 250-day boundaries (4, 10)",
                        name_zh="巴塞尔 250 日交通灯分区边界（4, 10）",
                        passed=bool(
                            v4["g_ok"] and v4["y_ok"] and v4["r_ok"] and v4["all_ok"]
                        ),
                        expected="(4, 10)",
                        actual=f"({v4['max_green']}, {v4['min_red']})",
                        tolerance="exact; 0 mismatches over k = 0..15",
                        detail_en=(
                            f"green <= {v4['max_green']}, yellow "
                            f"{v4['max_green'] + 1}–{v4['min_red'] - 1}, red "
                            f">= {v4['min_red']}; mismatches {v4['mismatches']}"
                        ),
                        detail_zh=(
                            f"绿区 <= {v4['max_green']}，黄区 "
                            f"{v4['max_green'] + 1}–{v4['min_red'] - 1}，红区 "
                            f">= {v4['min_red']}；不一致数 {v4['mismatches']}"
                        ),
                    ),
                ],
                lang=lang_choice,
                show_heading=False,
            )


if __name__ == "__main__":
    run_with_state_persistence(main, "lab35", PERSISTED_PARAMS)
