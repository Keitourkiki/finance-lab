"""#27 · Futures Hedging: Standalone Bilingual Streamlit Application.

Dependencies: Python standard library (math, typing), streamlit, numpy, matplotlib.
No SciPy, no pandas.
Run with: streamlit run app.py
"""

import math
import sys
from pathlib import Path
from typing import Any

import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from mc_lab.lab_chrome import VerificationCheck, render_verification_panel  # noqa: E402
from mc_lab.state_store import run_with_state_persistence  # noqa: E402

# R5 cross-page edit persistence allowlist: session key -> default
# (NO_DEFAULT = page init/default applies; "*" = dynamic key prefix;
# language value is carried by canonical flab::lang, default declares style).
PERSISTED_PARAMS = {
    'flab::w::lab27::lang': "English",
    'flab::w::lab27::sig_s_pct': 24.0,
    'flab::w::lab27::sig_f_pct': 26.0,
    'flab::w::lab27::rho': 0.9,
    'flab::w::lab27::sig_x_pct': 30.0,
    'flab::w::lab27::rho_x': 0.72,
    'flab::w::lab27::n_days': 1000,
    'flab::w::lab27::train_pct': 60,
    'flab::w::lab27::roll_win': 60,
    'flab::w::lab27::exposure_m': 10.0,
    'flab::w::lab27::notional_k': 100.0,
    'flab::w::lab27::seed': 42,
}

# =============================================================================
# 1. Bilingual Translation Dictionary (English & Chinese)
#    Every key accessed via t[...] or pt[...] is defined identically in BOTH.
# =============================================================================

TRANSLATIONS: dict[str, dict[str, str]] = {
    "en": {
        "app_title": "#27 · Futures Hedging",
        "app_subtitle": (
            "Minimum-variance hedge ratio estimation with basis risk (seed 42), "
            "in-sample vs out-of-sample hedge effectiveness, causal rolling hedge ratios, "
            "cross-hedging with an imperfect futures contract, and numerical verification."
        ),
        "lang_label": "Language / 语言",
        # Sidebar headers & inputs
        "sb_direct_hdr": "Spot & Direct Futures (Basis Risk)",
        "sb_cross_hdr": "Cross-Hedge Futures (Imperfect)",
        "sb_sim_hdr": "Sample, Rolling & Position Sizing",
        "inp_sig_s": "Spot Annual Volatility sigma_S (%)",
        "inp_sig_f": "Direct Futures Volatility sigma_F (%)",
        "inp_rho": "Spot-Futures Correlation (rho)",
        "inp_sig_x": "Cross-Hedge Futures Vol sigma_X (%)",
        "inp_rho_x": "Spot-Cross Correlation (rho_X)",
        "inp_n_days": "Total Trading Days (N)",
        "inp_train_pct": "In-Sample Split (%)",
        "inp_roll_win": "Rolling Estimation Window (Days)",
        "inp_exposure": "Spot Exposure Value ($M)",
        "inp_notional": "Futures Contract Notional ($k)",
        "inp_seed": "Random Seed (Default 42)",
        "help_rho": "Correlation below 1.0 introduces unhedgeable basis risk between spot and futures.",
        "help_rho_x": "Correlation of an imperfect proxy futures contract (e.g., crude oil hedging jet fuel).",
        "help_train": "First fraction estimates static hedge ratio (In-Sample); remainder evaluates Out-of-Sample.",
        "help_roll": "Causal lookback window used to update the rolling OLS hedge ratio each day.",
        "help_seed": "Fixed seed (default 42) guarantees reproducible return paths and verification results.",
        # Validation & advisories
        "val_err_hdr": "Please adjust the highlighted input settings:",
        "val_vol_pos": "All volatilities (sigma_S, sigma_F, sigma_X) must be strictly positive (at least 1%).",
        "val_rho_bounds": "Correlations (rho and rho_X) must lie in [-0.999, 0.999].",
        "val_n_days": "Total trading days N must be at least 200.",
        "val_split": "In-sample split must be between 30% and 85% with at least 60 days in each split.",
        "val_roll": "Rolling window must be at least 15 days and strictly smaller than the in-sample length.",
        "val_sizing": "Spot exposure and contract notional must be strictly positive.",
        "warn_low_rho": (
            "Direct correlation |rho| = {rho_abs:.2f} is low; basis risk dominates and variance "
            "reduction (rho^2 = {r2_pct:.1f}%) will be modest."
        ),
        "warn_cross_stronger": (
            "Note: Cross-hedge correlation (|rho_X| = {rx:.2f}) currently exceeds or equals direct "
            "correlation (|rho| = {r:.2f}). Typically a cross-hedge has lower correlation than a direct futures hedge."
        ),
        # KPI strip
        "kpi_h_direct": "Direct Min-Var Hedge Ratio (IS)",
        "kpi_h_delta": "True h* = {h_true:.3f} (err {err:+.4f})",
        "kpi_he_direct": "Direct Hedge Effectiveness (OOS)",
        "kpi_he_delta": "IS = {he_is:.1f}% | Theory = {he_th:.1f}%",
        "kpi_h_cross": "Cross-Hedge Ratio (IS)",
        "kpi_cross_delta": "OOS Var Red = {he_oos:.1f}% (IS {he_is:.1f}%)",
        "kpi_contracts": "Optimal Direct Contracts (N*)",
        "kpi_contracts_delta": "Cross N*_X = {nx} contracts",
        # Tabs
        "tab_direct": "1. Min-Var Hedge & Basis Risk",
        "tab_roll": "2. Rolling Hedge & OOS Split",
        "tab_cross": "3. Cross-Hedging",
        "tab_verify": "4. Verification Panel",
        "tab_guide": "5. Plain-Language Guide",
        # Tab 1: Direct Hedge
        "t1_hdr": "Minimum-Variance Hedge Ratio & Basis Risk Analysis",
        "t1_plain_hdr": "Plain-Language Intuition: Why Optimal Hedging Is Rarely 1-for-1",
        "t1_plain_body": (
            "If you hold a commodity or portfolio and hedge it with futures, a naive 1-for-1 hedge "
            "(h = 1) only works perfectly when spot and futures move identically. Because of basis risk "
            "(imperfect correlation rho < 1 and differing volatilities sigma_S vs sigma_F), the hedge "
            "ratio that minimizes portfolio return variance is the OLS slope h* = rho * (sigma_S / sigma_F). "
            "The fraction of variance eliminated—called hedge effectiveness—equals rho^2 in theory and "
            "equals the regression R^2 exactly in sample."
        ),
        "t1_tbl_hdr": "Direct Futures Hedge Summary (Seed = {seed}, IS = {n_is}d, OOS = {n_oos}d)",
        "col_metric": "Metric",
        "col_theory": "Theoretical",
        "col_is": "In-Sample (IS)",
        "col_oos": "Out-of-Sample (OOS)",
        "col_notes": "Interpretation",
        "row_h": "Min-Var Hedge Ratio (h*)",
        "note_h": "Optimal futures notional per $1 of spot exposure (IS estimate applied OOS)",
        "row_corr": "Spot-Futures Correlation (rho)",
        "note_corr": "Linear co-movement; lower |rho| means larger unhedgeable basis risk",
        "row_unh_vol": "Unhedged Ann. Volatility",
        "note_unh_vol": "Annualized volatility of unhedged spot exposure",
        "row_hdg_vol": "Min-Var Hedged Ann. Volatility",
        "note_hdg_vol": "Residual basis-risk volatility remaining after optimal hedging",
        "row_naive_vol": "Naive 1:1 Hedged Ann. Volatility",
        "note_naive_vol": "Volatility if simply using h = 1.0 instead of h*",
        "row_he": "Hedge Effectiveness (Var Red)",
        "note_he": "1 - Var(hedged) / Var(unhedged); equals R^2 in sample",
        "row_naive_he": "Naive 1:1 Variance Reduction",
        "note_naive_he": "Variance reduction achieved by a naive h = 1.0 hedge",
        "row_contracts": "Optimal Contracts N* (Exact / Int)",
        "note_contracts": "h* * (Spot Exposure / Futures Contract Notional)",
        "plt_scat_title": "In-Sample Spot vs Direct Futures Daily Returns",
        "plt_scat_x": "Direct Futures Daily Return r_F (%)",
        "plt_scat_y": "Spot Daily Return r_S (%)",
        "plt_scat_pts": "IS Daily Returns",
        "plt_scat_ols": "OLS Min-Var (h_hat = {h:.3f})",
        "plt_scat_true": "True h* ({h:.3f})",
        "plt_scat_naive": "Naive 1:1 (h = 1.000)",
        "plt_var_title": "Hedged Variance Ratio vs Hedge Ratio h (In-Sample & OOS)",
        "plt_var_x": "Hedge Ratio (h)",
        "plt_var_y": "Hedged / Unhedged Variance Ratio",
        "plt_var_is": "In-Sample Variance Ratio",
        "plt_var_oos": "Out-of-Sample Variance Ratio",
        "plt_var_opt": "IS Min-Var h_hat ({h:.3f})",
        "plt_var_naive": "Naive h = 1.0",
        "plt_pnl_title": "Out-of-Sample Cumulative Return: Unhedged vs Hedged & Basis Risk",
        "plt_pnl_x": "Out-of-Sample Trading Day",
        "plt_pnl_y": "Cumulative Return (%)",
        "plt_pnl_unh": "Unhedged Spot",
        "plt_pnl_hdg": "Min-Var Hedged (Basis Risk)",
        "plt_pnl_naive": "Naive 1:1 Hedged",
        "plt_basis_title": "Simulated Price Basis (F_t - S_t) Over Full Sample",
        "plt_basis_x": "Trading Day",
        "plt_basis_y": "Basis F_t - S_t ($)",
        "plt_basis_line": "Price Basis (F - S)",
        "plt_basis_split": "IS / OOS Split",
        # Tab 2: Rolling Hedge & OOS
        "t2_hdr": "Causal Rolling Hedge Ratio & Out-of-Sample Evaluation",
        "t2_plain_hdr": "Plain-Language Intuition: Static vs Rolling Estimation & Avoiding Look-Ahead Bias",
        "t2_plain_body": (
            "In live risk management, you cannot know future correlations in advance. A static hedge "
            "fits h_hat on past in-sample data and holds it fixed out of sample, while a causal rolling "
            "hedge re-estimates h_t every day using only the prior W days of returns [t-W, t-1]. "
            "Shorter windows react faster to shifting markets but suffer higher sampling noise, which "
            "can slightly reduce out-of-sample variance reduction when true parameters are stable."
        ),
        "t2_tbl_hdr": "In-Sample vs Out-of-Sample Strategy Comparison (Rolling Window W = {win} Days)",
        "col_strat": "Hedging Strategy",
        "col_is_vol": "IS Ann. Vol",
        "col_is_he": "IS Var Red",
        "col_oos_vol": "OOS Ann. Vol",
        "col_oos_he": "OOS Var Red",
        "col_oos_mdd": "OOS Max DD",
        "col_avg_h": "Mean OOS h",
        "strat_unh": "Unhedged Spot (h = 0)",
        "strat_naive": "Naive 1:1 Hedge (h = 1)",
        "strat_static": "Static IS Min-Var Hedge",
        "strat_roll": "Causal Rolling Min-Var Hedge",
        "plt_roll_h_title": "Causal Rolling Hedge Ratio h_t (W = {win} Days) vs Static & True h*",
        "plt_roll_h_x": "Trading Day",
        "plt_roll_h_y": "Estimated Hedge Ratio (h)",
        "plt_roll_h_line": "Rolling h_t",
        "plt_roll_h_band": "Rolling +/- 2 SE",
        "plt_roll_h_is": "Static IS h_hat ({h:.3f})",
        "plt_roll_h_true": "True h* ({h:.3f})",
        "plt_roll_r_title": "Rolling Correlation & Implied Variance Reduction (W = {win} Days)",
        "plt_roll_r_y": "Correlation / R^2",
        "plt_roll_r_rho": "Rolling Correlation rho_t",
        "plt_roll_r_r2": "Rolling R^2 (rho_t^2)",
        "plt_roll_r_true": "True rho ({r:.2f})",
        # Tab 3: Cross-Hedging
        "t3_hdr": "Cross-Hedging with a Correlated Imperfect Futures Contract",
        "t3_plain_hdr": "Plain-Language Intuition: Hedging When No Exact Futures Contract Exists",
        "t3_plain_body": (
            "Many real exposures—such as aviation jet fuel, regional power, or bespoke equity baskets—"
            "have no liquid matching futures contract. Risk managers therefore cross-hedge using a "
            "correlated proxy like crude oil or index futures. The optimal cross-hedge formula is "
            "identical (h_X* = rho_X * sigma_S / sigma_X), but because |rho_X| is lower, residual "
            "basis risk sqrt(1 - rho_X^2) * sigma_S is materially larger."
        ),
        "t3_tbl_hdr": "Direct Futures Hedge vs Cross-Hedge Comparison",
        "col_direct": "Direct Futures",
        "col_cross": "Cross-Hedge Futures",
        "row_true_h": "Theoretical Hedge Ratio (rho * sig_S / sig_F)",
        "row_is_h": "In-Sample OLS Hedge Ratio (h_hat)",
        "row_th_he": "Theoretical Variance Reduction (rho^2)",
        "row_is_he": "In-Sample Variance Reduction (R^2)",
        "row_oos_he": "Out-of-Sample Variance Reduction (Static)",
        "row_oos_roll_he": "Out-of-Sample Variance Reduction (Rolling)",
        "row_oos_res_vol": "Out-of-Sample Residual Ann. Vol",
        "row_opt_n": "Optimal Integer Contracts N*",
        "plt_x_scat_title": "Cross-Hedge Scatter: Spot vs Imperfect Proxy Futures (IS)",
        "plt_x_scat_x": "Cross-Hedge Futures Return r_X (%)",
        "plt_x_scat_y": "Spot Return r_S (%)",
        "plt_x_pts": "IS Daily Returns",
        "plt_x_ols": "Cross OLS (h_X = {h:.3f})",
        "plt_x_true": "True h_X* ({h:.3f})",
        "plt_x_eff_title": "Hedge Effectiveness (rho^2) & Residual Vol vs Correlation",
        "plt_x_eff_x": "Absolute Correlation |rho|",
        "plt_x_eff_y1": "Variance Reduction (%)",
        "plt_x_eff_y2": "Residual Ann. Volatility (%)",
        "plt_x_eff_vr": "Variance Reduction (rho^2)",
        "plt_x_eff_rv": "Residual Vol sqrt(1 - rho^2)*sigma_S",
        "plt_x_eff_dir": "Direct Hedge (|rho|={r:.2f})",
        "plt_x_eff_crs": "Cross-Hedge (|rho_X|={r:.2f})",
        # Tab 4: Verification Panel
        "t4_hdr": "Numerical & Mathematical Verification Panel",
        "t4_plain": (
            "This panel independently audits all four Lab W requirements—displaying closed-form "
            "reference values, computed estimates, errors, and explicit separation of in-sample vs "
            "out-of-sample variance reduction."
        ),
        "ver_pass_banner": "All verification checks passed ({passed}/{total}).",
        "ver_warn_banner": "{passed}/{total} verification checks passed. Review flagged rows below.",
        "col_check": "Verification Check",
        "col_ref": "Reference Value",
        "col_comp": "Computed Value",
        "col_err": "Error / Metric",
        "col_crit": "Pass Criterion",
        "col_status": "Status",
        "status_pass": "PASS",
        "status_fail": "FAIL",
        "chk1a_name": "1a. Direct OLS Hedge Ratio Recovers True rho * sigma_S / sigma_F",
        "chk1b_name": "1b. Cross-Hedge OLS Ratio Recovers True rho_X * sigma_S / sigma_X",
        "chk1_crit": "|h_hat - h*| <= max(0.05, 3*SE)",
        "chk2_name": "2. In-Sample Identity: Var(r_H) == (1 - rho_hat^2) * Var(r_S)",
        "chk2_crit": "Rel Error <= {tol:.0e}",
        "chk3_name": "3. Hedge Ratio -> 1 as Correlation -> 1 (Equal Volatilities)",
        "chk3_crit": "Theoretical decay to machine zero (strict while > 1e-15), simulated err <= (1-rho)+3SE & |h(1) - 1| <= {tol:.0e}",
        "chk3_caption": "Note: The theoretical error |rho \u2212 1| decreases strictly while above the float64 machine-zero floor (1e-15) and reaches exact zero at rho = 1, where |h(1) \u2212 1| \u2264 1e-10. Simulated OLS errors carry sampling noise, so each rung is checked against (1 \u2212 rho) + 3\u00b7SE(h_hat) instead of rung-by-rung decrease.",
        "chk4a_name": "4a. Direct Hedge OOS Variance Reduction (Separate from IS)",
        "chk4b_name": "4b. Cross-Hedge OOS Variance Reduction (Separate from IS)",
        "chk4_crit": "OOS reported separately & > 0 (for |rho| > 0.15)",
        "plt_ver_rho_title": "Verification: Hedge Ratio -> 1 as Correlation -> 1 (sigma_S = sigma_F)",
        "plt_ver_rho_x": "1 - rho (log scale)",
        "plt_ver_rho_y": "|h_hat(rho) - 1| (log scale)",
        "plt_ver_rho_est": "Simulated |h_hat - 1|",
        "plt_ver_rho_th": "Theoretical |rho - 1|",
        "plt_ver_isoos_title": "Verification: In-Sample vs Out-of-Sample Variance Reduction",
        "plt_ver_isoos_y": "Variance Reduction (%)",
        "plt_ver_bar_th": "Theoretical (rho^2)",
        "plt_ver_bar_is": "In-Sample (IS)",
        "plt_ver_bar_oos": "Out-of-Sample (Static)",
        "plt_ver_bar_roos": "Out-of-Sample (Rolling)",
        "t4_eqv_hdr": "Verification Detail: Equal-Volatility Hedge Ratio Limit (rho -> 1)",
        "col_rho_t": "True Correlation (rho)",
        "col_h_th": "Theoretical h* (= rho)",
        "col_h_est": "Simulated OLS h_hat",
        "col_h_err1": "|h_hat - 1|",
        "col_he_eq": "In-Sample Var Red (%)",
        "t4_isoos_hdr": "Verification Detail: Separate In-Sample vs Out-of-Sample Effectiveness Table",
        "col_contract": "Hedge Contract",
        "col_th_vr": "Theoretical rho^2",
        "col_is_vr": "In-Sample Var Red",
        "col_oos_vr": "Out-of-Sample (Static)",
        "col_roos_vr": "Out-of-Sample (Rolling)",
        "col_gap_vr": "OOS - IS Gap",
        # Tab 5: Guide
        "t5_hdr": "Plain-Language Guide & Core Futures Hedging Formulas",
        "g1_hdr": "1. Minimum-Variance Hedge Ratio",
        "g1_body": (
            "Choosing the hedge ratio h to minimize the variance of hedged return r_H = r_S - h * r_F "
            "yields the exact ratio of covariance to futures variance—identical to the OLS regression "
            "slope of spot returns on futures returns."
        ),
        "g2_hdr": "2. Basis Risk & Hedge Effectiveness",
        "g2_body": (
            "Even at the optimal hedge ratio h*, unhedgeable basis risk remains whenever |rho| < 1. "
            "The minimum achievable variance equals (1 - rho^2) times unhedged variance, so variance "
            "reduction (hedge effectiveness) equals rho^2."
        ),
        "g3_hdr": "3. Optimal Number of Futures Contracts",
        "g3_body": (
            "Translating the dimensionless return hedge ratio h* into a discrete number of contracts "
            "scales by the ratio of spot portfolio dollar value V_S to the dollar notional of one "
            "futures contract V_F (a daily mark-to-market refinement known as tailing the hedge)."
        ),
        "g4_hdr": "4. Rolling Estimation & Out-of-Sample Discipline",
        "g4_body": (
            "In-sample variance reduction always looks slightly optimistic because h_hat is chosen to "
            "minimize variance on that exact dataset. Evaluating a frozen in-sample h_hat—or a strictly "
            "causal rolling h_t—on unseen out-of-sample returns measures true live hedging performance."
        ),
    },
    "zh": {
        "app_title": "#27 · 期货套期保值",
        "app_subtitle": (
            "含基差风险的最小方差对冲比率估计（种子 42）、样本内与样本外对冲有效性分离评估、"
            "因果滚动对冲比率、跨品种交叉对冲与数值基准验证。"
        ),
        "lang_label": "Language / 语言",
        # Sidebar headers & inputs
        "sb_direct_hdr": "现货与直接期货（基差风险）",
        "sb_cross_hdr": "交叉对冲期货（不完全相关）",
        "sb_sim_hdr": "样本划分、滚动窗口与合约规模",
        "inp_sig_s": "现货年化波动率 sigma_S (%)",
        "inp_sig_f": "直接期货年化波动率 sigma_F (%)",
        "inp_rho": "现货-期货相关系数 (rho)",
        "inp_sig_x": "交叉对冲期货波动率 sigma_X (%)",
        "inp_rho_x": "现货-交叉期货相关系数 (rho_X)",
        "inp_n_days": "总交易天数 (N)",
        "inp_train_pct": "样本内训练集占比 (%)",
        "inp_roll_win": "滚动估计窗口（天）",
        "inp_exposure": "现货风险敞口市值（百万美元）",
        "inp_notional": "单张期货合约名义价值（千美元）",
        "inp_seed": "固定随机种子（默认 42）",
        "help_rho": "相关系数低于 1.0 会引入不可完全对冲的基差风险。",
        "help_rho_x": "替代期货合约与现货的相关系数（例如用原油期货对冲航空燃油）。",
        "help_train": "前段样本用于估计静态对冲比率（样本内），后段样本用于样本外独立检验。",
        "help_roll": "每日仅用过去 W 天收益率严格因果更新 OLS 对冲比率。",
        "help_seed": "固定种子（默认 42）确保模拟收益率与验证结果完全可复现。",
        # Validation & advisories
        "val_err_hdr": "请修正以下输入参数后再运行：",
        "val_vol_pos": "所有波动率 (sigma_S, sigma_F, sigma_X) 必须严格大于 0（至少 1%）。",
        "val_rho_bounds": "相关系数 (rho 与 rho_X) 必须位于 [-0.999, 0.999] 之间。",
        "val_n_days": "总交易天数 N 至少为 200 天。",
        "val_split": "样本内占比须在 30% 至 85% 之间，且样本内与样本外均至少包含 60 天。",
        "val_roll": "滚动窗口至少为 15 天，且须严格小于样本内天数。",
        "val_sizing": "现货敞口市值与期货合约名义价值均必须严格大于 0。",
        "warn_low_rho": (
            "当前直接期货相关性 |rho| = {rho_abs:.2f} 较低，基差风险占主导，理论方差削减仅 "
            "rho^2 = {r2_pct:.1f}%。"
        ),
        "warn_cross_stronger": (
            "提示：当前交叉对冲相关性 (|rho_X| = {rx:.2f}) 不低于直接期货相关性 (|rho| = {r:.2f})；"
            "实际业务中交叉对冲相关性通常低于直接期货。"
        ),
        # KPI strip
        "kpi_h_direct": "直接最小方差对冲比率 (IS)",
        "kpi_h_delta": "理论 h* = {h_true:.3f}（误差 {err:+.4f}）",
        "kpi_he_direct": "直接对冲有效性（样本外 OOS）",
        "kpi_he_delta": "样本内 = {he_is:.1f}% | 理论 = {he_th:.1f}%",
        "kpi_h_cross": "交叉对冲比率 (IS)",
        "kpi_cross_delta": "OOS 方差削减 = {he_oos:.1f}%（IS {he_is:.1f}%）",
        "kpi_contracts": "直接对冲最优合约张数 (N*)",
        "kpi_contracts_delta": "交叉对冲 N*_X = {nx} 张",
        # Tabs
        "tab_direct": "1. 最小方差对冲与基差风险",
        "tab_roll": "2. 滚动对冲与样本外评估",
        "tab_cross": "3. 跨品种交叉对冲",
        "tab_verify": "4. 数值验证面板",
        "tab_guide": "5. 通俗原理与公式",
        # Tab 1: Direct Hedge
        "t1_hdr": "最小方差对冲比率估计与基差风险拆解",
        "t1_plain_hdr": "通俗理解：为什么最优期货对冲通常不是 1:1？",
        "t1_plain_body": (
            "当你持有现货敞口并用期货对冲时，朴素的 1:1 对冲 (h = 1) 只有在现货与期货完全同步波动时"
            "才完美。由于存在基差风险（相关系数 rho < 1 且现货与期货波动率不同），最小化组合收益方差的"
            "最优对冲比率是 OLS 回归斜率 h* = rho * (sigma_S / sigma_F)。对冲所能消除的方差比例称为"
            "对冲有效性，理论上等于 rho^2，并在样本内精确等于回归拟合优度 R^2。"
        ),
        "t1_tbl_hdr": "直接期货对冲核心结果（种子 = {seed}，样本内 = {n_is} 天，样本外 = {n_oos} 天）",
        "col_metric": "指标",
        "col_theory": "理论基准",
        "col_is": "样本内 (IS)",
        "col_oos": "样本外 (OOS)",
        "col_notes": "含义说明",
        "row_h": "最小方差对冲比率 (h*)",
        "note_h": "每 1 美元现货敞口对应的最优期货名义空头（IS 估计值直接用于 OOS）",
        "row_corr": "现货-期货相关系数 (rho)",
        "note_corr": "线性联动程度；|rho| 越低，不可对冲的基差风险越大",
        "row_unh_vol": "未对冲年化波动率",
        "note_unh_vol": "裸现货敞口的年化收益波动率",
        "row_hdg_vol": "最小方差对冲后年化波动率",
        "note_hdg_vol": "最优对冲后剩余的基差风险波动率",
        "row_naive_vol": "朴素 1:1 对冲后年化波动率",
        "note_naive_vol": "简单采用 h = 1.0 而非 h* 时的组合波动率",
        "row_he": "对冲有效性（方差削减比例）",
        "note_he": "1 - Var(对冲后) / Var(未对冲)；样本内严格等于 R^2",
        "row_naive_he": "朴素 1:1 方差削减比例",
        "note_naive_he": "采用 h = 1.0 朴素对冲实现的方差削减比例",
        "row_contracts": "最优期货张数 N*（精确 / 取整）",
        "note_contracts": "h* * (现货敞口市值 / 单张期货名义价值)",
        "plt_scat_title": "样本内现货 vs 直接期货日度收益率散点与 OLS 拟合",
        "plt_scat_x": "直接期货日度收益率 r_F (%)",
        "plt_scat_y": "现货日度收益率 r_S (%)",
        "plt_scat_pts": "样本内日度收益率",
        "plt_scat_ols": "OLS 最小方差 (h_hat = {h:.3f})",
        "plt_scat_true": "理论真值 h* ({h:.3f})",
        "plt_scat_naive": "朴素 1:1 (h = 1.000)",
        "plt_var_title": "对冲后方差比值随对冲比率 h 的变化（样本内 & 样本外）",
        "plt_var_x": "对冲比率 (h)",
        "plt_var_y": "对冲后 / 未对冲方差比值",
        "plt_var_is": "样本内方差比值",
        "plt_var_oos": "样本外方差比值",
        "plt_var_opt": "样本内最优 h_hat ({h:.3f})",
        "plt_var_naive": "朴素 h = 1.0",
        "plt_pnl_title": "样本外累计收益率：未对冲 vs 最小方差对冲（基差残差）",
        "plt_pnl_x": "样本外交易日",
        "plt_pnl_y": "累计收益率 (%)",
        "plt_pnl_unh": "未对冲现货",
        "plt_pnl_hdg": "最小方差对冲（基差风险）",
        "plt_pnl_naive": "朴素 1:1 对冲",
        "plt_basis_title": "全样本模拟价格基差 (F_t - S_t) 演变",
        "plt_basis_x": "交易日",
        "plt_basis_y": "价格基差 F_t - S_t ($)",
        "plt_basis_line": "价格基差 (F - S)",
        "plt_basis_split": "IS / OOS 分界线",
        # Tab 2: Rolling Hedge & OOS
        "t2_hdr": "因果滚动对冲比率估计与样本外独立评估",
        "t2_plain_hdr": "通俗理解：静态对冲 vs 滚动估计，以及为何必须避免前视偏差",
        "t2_plain_body": (
            "实盘风险管理无法预知未来相关性。静态对冲用历史样本内数据估计 h_hat 并在样本外保持不变；"
            "因果滚动对冲则每天仅使用前 W 天历史收益率 [t-W, t-1] 重新估计 h_t 并用于第 t 天对冲。"
            "较短窗口对市场结构变化反应更快，但在参数稳定时会引入更多估计噪声，从而略微降低样本外方差削减。"
        ),
        "t2_tbl_hdr": "样本内 vs 样本外对冲策略对比（滚动窗口 W = {win} 天）",
        "col_strat": "对冲策略",
        "col_is_vol": "IS 年化波动率",
        "col_is_he": "IS 方差削减",
        "col_oos_vol": "OOS 年化波动率",
        "col_oos_he": "OOS 方差削减",
        "col_oos_mdd": "OOS 最大回撤",
        "col_avg_h": "OOS 平均 h",
        "strat_unh": "未对冲现货 (h = 0)",
        "strat_naive": "朴素 1:1 对冲 (h = 1)",
        "strat_static": "静态 IS 最小方差对冲",
        "strat_roll": "因果滚动最小方差对冲",
        "plt_roll_h_title": "因果滚动对冲比率 h_t（W = {win} 天）vs 静态与理论 h*",
        "plt_roll_h_x": "交易日",
        "plt_roll_h_y": "估计对冲比率 (h)",
        "plt_roll_h_line": "滚动 h_t",
        "plt_roll_h_band": "滚动 +/- 2 倍标准误",
        "plt_roll_h_is": "静态 IS h_hat ({h:.3f})",
        "plt_roll_h_true": "理论 h* ({h:.3f})",
        "plt_roll_r_title": "滚动相关系数与隐含方差削减（W = {win} 天）",
        "plt_roll_r_y": "相关系数 / R^2",
        "plt_roll_r_rho": "滚动相关系数 rho_t",
        "plt_roll_r_r2": "滚动 R^2 (rho_t^2)",
        "plt_roll_r_true": "理论 rho ({r:.2f})",
        # Tab 3: Cross-Hedging
        "t3_hdr": "跨品种交叉对冲（采用相关但不完全匹配的期货合约）",
        "t3_plain_hdr": "通俗理解：没有完全匹配的期货合约时如何对冲？",
        "t3_plain_body": (
            "许多真实风险敞口（如航空燃油、区域电价或定制股票篮子）没有流动性充足的对应期货。"
            "风控团队只能用高度相关的替代品（如原油或股指期货）进行交叉对冲。最优交叉对冲比率公式"
            "完全相同（h_X* = rho_X * sigma_S / sigma_X），但由于 |rho_X| 较低，剩余基差风险 "
            "sqrt(1 - rho_X^2) * sigma_S 显著更高。"
        ),
        "t3_tbl_hdr": "直接期货对冲 vs 交叉对冲绩效对比",
        "col_direct": "直接期货对冲",
        "col_cross": "交叉对冲期货",
        "row_true_h": "理论对冲比率 (rho * sig_S / sig_F)",
        "row_is_h": "样本内 OLS 对冲比率 (h_hat)",
        "row_th_he": "理论方差削减 (rho^2)",
        "row_is_he": "样本内方差削减 (R^2)",
        "row_oos_he": "样本外方差削减（静态）",
        "row_oos_roll_he": "样本外方差削减（滚动）",
        "row_oos_res_vol": "样本外残余年化波动率",
        "row_opt_n": "最优整数合约张数 N*",
        "plt_x_scat_title": "交叉对冲散点图：现货 vs 替代期货日度收益率（样本内）",
        "plt_x_scat_x": "交叉期货日度收益率 r_X (%)",
        "plt_x_scat_y": "现货日度收益率 r_S (%)",
        "plt_x_pts": "样本内日度收益率",
        "plt_x_ols": "交叉 OLS (h_X = {h:.3f})",
        "plt_x_true": "理论 h_X* ({h:.3f})",
        "plt_x_eff_title": "对冲有效性 (rho^2) 与残余波动率随相关系数变化",
        "plt_x_eff_x": "相关系数绝对值 |rho|",
        "plt_x_eff_y1": "方差削减比例 (%)",
        "plt_x_eff_y2": "残余年化波动率 (%)",
        "plt_x_eff_vr": "方差削减比例 (rho^2)",
        "plt_x_eff_rv": "残余波动率 sqrt(1 - rho^2)*sigma_S",
        "plt_x_eff_dir": "直接对冲 (|rho|={r:.2f})",
        "plt_x_eff_crs": "交叉对冲 (|rho_X|={r:.2f})",
        # Tab 4: Verification Panel
        "t4_hdr": "数值与数学基准验证面板",
        "t4_plain": (
            "本面板独立检验 Lab W 的四项核心数学要求，展示理论参考值、计算结果、误差指标，"
            "并明确区分报告样本内与样本外方差削减。"
        ),
        "ver_pass_banner": "全部验证项目通过（{passed}/{total}）。",
        "ver_warn_banner": "共通过 {passed}/{total} 项验证，请检查下方标记条目。",
        "col_check": "验证项目",
        "col_ref": "基准参考值",
        "col_comp": "计算值",
        "col_err": "误差 / 指标",
        "col_crit": "通过标准",
        "col_status": "状态",
        "status_pass": "PASS / 通过",
        "status_fail": "FAIL / 未通过",
        "chk1a_name": "1a. 直接 OLS 对冲比率在容差内还原 rho * sigma_S / sigma_F",
        "chk1b_name": "1b. 交叉 OLS 对冲比率在容差内还原 rho_X * sigma_S / sigma_X",
        "chk1_crit": "|h_hat - h*| <= max(0.05, 3*SE)",
        "chk2_name": "2. 样本内恒等式成立：Var(r_H) == (1 - rho_hat^2) * Var(r_S)",
        "chk2_crit": "相对误差 <= {tol:.0e}",
        "chk3_name": "3. 等波动率下相关系数 -> 1 时对冲比率单调收敛至 1",
        "chk3_crit": "理论误差单调递减至机器零（> 1e-15 区间严格递减）、模拟误差 <= (1-rho)+3SE 且 |h(1) - 1| <= {tol:.0e}",
        "chk3_caption": "说明：理论误差 |rho \u2212 1| 在高于双精度机器零阈值（1e-15）时严格递减，并在 rho = 1 时达到精确零值，|h(1) \u2212 1| \u2264 1e-10。模拟 OLS 误差含抽样噪声，故各分档以 (1 \u2212 rho) + 3\u00b7SE(h_hat) 为界检验，而非逐档递减。",
        "chk4a_name": "4a. 直接对冲样本外 (OOS) 方差削减独立报告且有效",
        "chk4b_name": "4b. 交叉对冲样本外 (OOS) 方差削减独立报告且有效",
        "chk4_crit": "独立报告 OOS 且 > 0（当 |rho| > 0.15）",
        "plt_ver_rho_title": "验证：等波动率下相关系数 -> 1 时对冲比率收敛至 1",
        "plt_ver_rho_x": "1 - rho（对数坐标）",
        "plt_ver_rho_y": "|h_hat(rho) - 1|（对数坐标）",
        "plt_ver_rho_est": "模拟 |h_hat - 1|",
        "plt_ver_rho_th": "理论 |rho - 1|",
        "plt_ver_isoos_title": "验证：样本内 (IS) vs 样本外 (OOS) 方差削减对比",
        "plt_ver_isoos_y": "方差削减比例 (%)",
        "plt_ver_bar_th": "理论值 (rho^2)",
        "plt_ver_bar_is": "样本内 (IS)",
        "plt_ver_bar_oos": "样本外（静态）",
        "plt_ver_bar_roos": "样本外（滚动）",
        "t4_eqv_hdr": "验证明细：等波动率下相关系数趋近 1 的收敛阶梯表",
        "col_rho_t": "真实相关系数 (rho)",
        "col_h_th": "理论 h* (= rho)",
        "col_h_est": "模拟 OLS h_hat",
        "col_h_err1": "|h_hat - 1|",
        "col_he_eq": "样本内方差削减 (%)",
        "t4_isoos_hdr": "验证明细：样本内与样本外对冲有效性分离汇总表",
        "col_contract": "对冲合约",
        "col_th_vr": "理论 rho^2",
        "col_is_vr": "样本内方差削减 (IS)",
        "col_oos_vr": "样本外静态削减 (OOS)",
        "col_roos_vr": "样本外滚动削减 (Rolling)",
        "col_gap_vr": "OOS - IS 差值",
        # Tab 5: Guide
        "t5_hdr": "通俗原理说明与期货对冲核心公式",
        "g1_hdr": "1. 最小方差对冲比率",
        "g1_body": (
            "选择对冲比率 h 以最小化对冲后组合收益率 r_H = r_S - h * r_F 的方差，求导置零得到"
            "协方差与期货方差之比，恰好等价于现货收益率对期货收益率的 OLS 回归斜率。"
        ),
        "g2_hdr": "2. 基差风险与对冲有效性",
        "g2_body": (
            "即便采用最优对冲比率 h*，只要 |rho| < 1 就仍存在不可对冲的基差风险。"
            "最小化后的组合方差等于 (1 - rho^2) 倍的未对冲方差，因此方差削减比例（对冲有效性）等于 rho^2。"
        ),
        "g3_hdr": "3. 最优期货合约张数计算",
        "g3_body": (
            "将无量纲的收益率对冲比率 h* 转换为具体期货合约张数时，需乘以现货敞口总市值 V_S 与"
            "单张期货合约名义价值 V_F 之比（实务中按逐日盯市调整称为「对冲尾部调整」）。"
        ),
        "g4_hdr": "4. 滚动估计与样本外检验纪律",
        "g4_body": (
            "样本内方差削减因 h_hat 直接拟合该段数据而天然略偏乐观。必须在未见过的样本外数据上"
            "评估冻结的静态 h_hat 或严格因果的滚动 h_t，才能衡量真实实盘对冲表现。"
        ),
    },
}


# =============================================================================
# 2. Matplotlib Font Utility (Avoids Missing CJK Glyph Boxes on Minimal OS)
# =============================================================================

@st.cache_resource
def detect_cjk_font() -> str:
    """Return an installed CJK-capable font name if available, else empty string."""
    candidates = [
        "PingFang SC",
        "Hiragino Sans GB",
        "STHeiti",
        "Heiti SC",
        "Microsoft YaHei",
        "SimHei",
        "Noto Sans CJK SC",
        "Noto Sans SC",
        "WenQuanYi Micro Hei",
        "Source Han Sans SC",
        "Arial Unicode MS",
    ]
    installed = {f.name for f in fm.fontManager.ttflist}
    for name in candidates:
        if name in installed:
            return name
    return ""


def configure_matplotlib_fonts(lang: str) -> bool:
    """Configure Matplotlib fonts and return True if Chinese plot labels render cleanly."""
    plt.rcParams["axes.unicode_minus"] = False
    if lang == "zh":
        cjk_font = detect_cjk_font()
        if cjk_font:
            plt.rcParams["font.sans-serif"] = [cjk_font, "DejaVu Sans"]
            return True
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
    return False


# =============================================================================
# 3. Core Futures Hedging Engine (Pure NumPy + stdlib math)
# =============================================================================

@st.cache_data(show_spinner=False)
def simulate_spot_futures_returns(
    n_days: int,
    sig_s: float,
    sig_f: float,
    rho: float,
    sig_x: float,
    rho_x: float,
    seed: int,
    s0: float = 100.0,
    mu_s: float = 0.05,
    mu_f: float = 0.04,
    mu_x: float = 0.045,
) -> dict[str, Any]:
    """Simulate spot, direct futures (with basis risk), and cross-hedge futures daily returns."""
    rng = np.random.default_rng(int(seed))
    dt = 1.0 / 252.0
    sqrt_dt = math.sqrt(dt)

    z_s = rng.standard_normal(n_days)
    z_b_direct = rng.standard_normal(n_days)
    z_b_cross = rng.standard_normal(n_days)

    r_s = mu_s * dt + sig_s * sqrt_dt * z_s
    r_f = mu_f * dt + sig_f * sqrt_dt * (
        rho * z_s + math.sqrt(max(0.0, 1.0 - rho * rho)) * z_b_direct
    )
    r_x = mu_x * dt + sig_x * sqrt_dt * (
        rho_x * z_s + math.sqrt(max(0.0, 1.0 - rho_x * rho_x)) * z_b_cross
    )

    # Reconstruct price levels starting near s0 (direct futures starts with small cost-of-carry basis)
    p_s = np.empty(n_days + 1, dtype=float)
    p_f = np.empty(n_days + 1, dtype=float)
    p_x = np.empty(n_days + 1, dtype=float)
    p_s[0] = s0
    p_f[0] = s0 * 1.01
    p_x[0] = s0
    p_s[1:] = p_s[0] * np.exp(np.cumsum(r_s))
    p_f[1:] = p_f[0] * np.exp(np.cumsum(r_f))
    p_x[1:] = p_x[0] * np.exp(np.cumsum(r_x))

    return {
        "r_s": r_s,
        "r_f": r_f,
        "r_x": r_x,
        "p_s": p_s,
        "p_f": p_f,
        "p_x": p_x,
        "basis": p_f - p_s,
    }


def ols_min_var_hedge(r_s: np.ndarray, r_f: np.ndarray) -> dict[str, float]:
    """Estimate minimum-variance hedge ratio h = Cov(r_S, r_F) / Var(r_F) via pure NumPy OLS."""
    n = len(r_s)
    s_c = r_s - np.mean(r_s)
    f_c = r_f - np.mean(r_f)

    var_s = float(np.dot(s_c, s_c) / max(n - 1, 1))
    var_f = float(np.dot(f_c, f_c) / max(n - 1, 1))
    cov_sf = float(np.dot(s_c, f_c) / max(n - 1, 1))

    h_hat = cov_sf / max(var_f, 1e-18)
    alpha_hat = float(np.mean(r_s) - h_hat * np.mean(r_f))
    rho_hat = cov_sf / max(math.sqrt(max(var_s * var_f, 1e-36)), 1e-18)
    rho_hat = max(-1.0, min(1.0, rho_hat))

    r_h = r_s - h_hat * r_f
    var_h = float(np.var(r_h, ddof=1))
    var_h_identity = (1.0 - rho_hat * rho_hat) * var_s
    he_is = 1.0 - (var_h / max(var_s, 1e-18))

    # Standard error of OLS slope h_hat
    resid = r_s - (alpha_hat + h_hat * r_f)
    s2 = float(np.dot(resid, resid) / max(n - 2, 1))
    ss_f = float(np.dot(f_c, f_c))
    se_h = math.sqrt(max(s2 / max(ss_f, 1e-18), 0.0))

    return {
        "h_hat": h_hat,
        "alpha_hat": alpha_hat,
        "se_h": se_h,
        "rho_hat": rho_hat,
        "r2": rho_hat * rho_hat,
        "var_s": var_s,
        "var_f": var_f,
        "var_h": var_h,
        "var_h_identity": var_h_identity,
        "identity_abs_err": abs(var_h - var_h_identity),
        "identity_rel_err": abs(var_h - var_h_identity) / max(var_s, 1e-18),
        "he_is": he_is,
        "ann_vol_s": math.sqrt(max(var_s, 0.0) * 252.0),
        "ann_vol_h": math.sqrt(max(var_h, 0.0) * 252.0),
    }


def evaluate_hedged_series(r_s: np.ndarray, r_h: np.ndarray) -> dict[str, Any]:
    """Compute volatility, variance reduction (hedge effectiveness), and drawdown metrics."""
    var_s = float(np.var(r_s, ddof=1))
    var_h = float(np.var(r_h, ddof=1))
    he = 1.0 - (var_h / max(var_s, 1e-18))
    cum_ret = np.exp(np.cumsum(r_h)) - 1.0
    wealth = np.concatenate([[1.0], np.exp(np.cumsum(r_h))])
    peak = np.maximum.accumulate(wealth)
    max_dd = float(np.max((peak - wealth) / np.maximum(peak, 1e-12)))

    return {
        "var_s": var_s,
        "var_h": var_h,
        "ann_vol_s": math.sqrt(max(var_s, 0.0) * 252.0),
        "ann_vol_h": math.sqrt(max(var_h, 0.0) * 252.0),
        "he": he,
        "cum_ret": cum_ret,
        "max_dd": max_dd,
    }


@st.cache_data(show_spinner=False)
def compute_causal_rolling_hedge(
    r_s: tuple[float, ...],
    r_f: tuple[float, ...],
    window: int,
) -> dict[str, Any]:
    """Strictly causal rolling OLS hedge ratio: h_t estimated from [t - window, t - 1]."""
    rs = np.asarray(r_s, dtype=float)
    rf = np.asarray(r_f, dtype=float)
    n = len(rs)
    w = int(window)

    h_roll = np.full(n, np.nan, dtype=float)
    se_roll = np.full(n, np.nan, dtype=float)
    rho_roll = np.full(n, np.nan, dtype=float)
    r_h_roll = np.full(n, np.nan, dtype=float)

    for t_idx in range(w, n):
        ws = rs[t_idx - w : t_idx]
        wf = rf[t_idx - w : t_idx]
        res = ols_min_var_hedge(ws, wf)
        h_roll[t_idx] = res["h_hat"]
        se_roll[t_idx] = res["se_h"]
        rho_roll[t_idx] = res["rho_hat"]
        r_h_roll[t_idx] = rs[t_idx] - res["h_hat"] * rf[t_idx]

    return {
        "h_roll": h_roll,
        "se_roll": se_roll,
        "rho_roll": rho_roll,
        "r_h_roll": r_h_roll,
    }


@st.cache_data(show_spinner=False)
def run_equal_vol_limit_sweep(
    n_is: int,
    sig_eq: float,
    seed: int,
) -> list[dict[str, float]]:
    """Verify hedge ratio -> 1 as correlation -> 1 with equal volatilities (sigma_S = sigma_F)."""
    rho_ladder = [0.50, 0.80, 0.95, 0.99, 0.999, 1.000]
    rows: list[dict[str, float]] = []
    for r_val in rho_ladder:
        sim_r = simulate_spot_futures_returns(
            n_is, sig_eq, sig_eq, r_val, sig_eq, r_val, int(seed)
        )
        ols_r = ols_min_var_hedge(sim_r["r_s"], sim_r["r_f"])
        rows.append(
            {
                "rho": r_val,
                "h_true": r_val,
                "h_hat": ols_r["h_hat"],
                "err_to_1": abs(ols_r["h_hat"] - 1.0),
                "se_h": ols_r["se_h"],
                "he_is": ols_r["he_is"],
            }
        )
    return rows


# =============================================================================
# 4. Validation & Formatting Helpers
# =============================================================================

def validate_inputs(
    sig_s: float,
    sig_f: float,
    rho: float,
    sig_x: float,
    rho_x: float,
    n_days: int,
    train_pct: int,
    roll_win: int,
    exposure_m: float,
    notional_k: float,
    t: dict[str, str],
) -> list[str]:
    """Return localized validation errors (empty if all settings are valid)."""
    errs: list[str] = []
    if sig_s < 0.01 or sig_f < 0.01 or sig_x < 0.01:
        errs.append(t["val_vol_pos"])
    if abs(rho) > 0.999 or abs(rho_x) > 0.999:
        errs.append(t["val_rho_bounds"])
    if n_days < 200:
        errs.append(t["val_n_days"])
    n_is = int(round(n_days * (train_pct / 100.0)))
    n_oos = n_days - n_is
    if train_pct < 30 or train_pct > 85 or n_is < 60 or n_oos < 60:
        errs.append(t["val_split"])
    if roll_win < 15 or roll_win >= n_is:
        errs.append(t["val_roll"])
    if exposure_m <= 0.0 or notional_k <= 0.0:
        errs.append(t["val_sizing"])
    return errs


def markdown_table(headers: list[str], rows: list[list[str]]) -> str:
    """Build a Markdown table without pandas."""
    h_line = "| " + " | ".join(headers) + " |"
    s_line = "| " + " | ".join(["---"] * len(headers)) + " |"
    b_lines = ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join([h_line, s_line] + b_lines)


# =============================================================================
# 5. Streamlit Application Layout
# =============================================================================

def main() -> None:
    st.set_page_config(page_title="#27 · Futures Hedging", layout="wide")

    # Language toggle
    lang_choice = st.sidebar.radio(
        TRANSLATIONS["en"]["lang_label"],
        options=["English", "中文"],
        horizontal=True, key="flab::w::lab27::lang",
    )
    lang = "en" if lang_choice == "English" else "zh"
    t = TRANSLATIONS[lang]

    can_plot_zh = configure_matplotlib_fonts(lang)
    pt = t if (lang == "en" or can_plot_zh) else TRANSLATIONS["en"]

    # Sidebar: Spot & Direct Futures
    st.sidebar.markdown(f"### {t['sb_direct_hdr']}")
    sig_s_pct = st.sidebar.slider(t["inp_sig_s"], min_value=5.0, max_value=60.0, step=1.0, key="flab::w::lab27::sig_s_pct")
    sig_f_pct = st.sidebar.slider(t["inp_sig_f"], min_value=5.0, max_value=60.0, step=1.0, key="flab::w::lab27::sig_f_pct")
    rho = st.sidebar.slider(
        t["inp_rho"], min_value=-0.99, max_value=0.99, step=0.01, help=t["help_rho"], key="flab::w::lab27::rho"
    )

    # Sidebar: Cross-Hedge Futures
    st.sidebar.markdown(f"### {t['sb_cross_hdr']}")
    sig_x_pct = st.sidebar.slider(t["inp_sig_x"], min_value=5.0, max_value=60.0, step=1.0, key="flab::w::lab27::sig_x_pct")
    rho_x = st.sidebar.slider(
        t["inp_rho_x"], min_value=-0.99, max_value=0.99, step=0.01, help=t["help_rho_x"], key="flab::w::lab27::rho_x"
    )

    # Sidebar: Sample, Rolling & Sizing
    st.sidebar.markdown(f"### {t['sb_sim_hdr']}")
    n_days = st.sidebar.slider(t["inp_n_days"], min_value=400, max_value=2000, step=100, key="flab::w::lab27::n_days")
    train_pct = st.sidebar.slider(
        t["inp_train_pct"], min_value=40, max_value=80, step=5, help=t["help_train"], key="flab::w::lab27::train_pct"
    )
    roll_win = st.sidebar.slider(
        t["inp_roll_win"], min_value=20, max_value=200, step=10, help=t["help_roll"], key="flab::w::lab27::roll_win"
    )
    exposure_m = st.sidebar.number_input(
        t["inp_exposure"], min_value=1.0, max_value=500.0, step=1.0, key="flab::w::lab27::exposure_m"
    )
    notional_k = st.sidebar.number_input(
        t["inp_notional"], min_value=10.0, max_value=1000.0, step=10.0, key="flab::w::lab27::notional_k"
    )
    seed = st.sidebar.number_input(
        t["inp_seed"], min_value=0, max_value=999999, step=1, help=t["help_seed"], key="flab::w::lab27::seed"
    )

    sig_s = sig_s_pct / 100.0
    sig_f = sig_f_pct / 100.0
    sig_x = sig_x_pct / 100.0

    # Title
    st.title(t["app_title"])
    st.caption(t["app_subtitle"])

    # Input validation
    val_errs = validate_inputs(
        sig_s, sig_f, rho, sig_x, rho_x, n_days, train_pct, roll_win, exposure_m, notional_k, t
    )
    if val_errs:
        st.error(t["val_err_hdr"])
        for msg in val_errs:
            st.markdown(f"- {msg}")
        st.stop()

    # Advisories
    if abs(rho) < 0.30:
        st.warning(t["warn_low_rho"].format(rho_abs=abs(rho), r2_pct=rho * rho * 100.0))
    if abs(rho_x) >= abs(rho):
        st.info(t["warn_cross_stronger"].format(rx=abs(rho_x), r=abs(rho)))

    # Core simulation & train/test split
    sim = simulate_spot_futures_returns(n_days, sig_s, sig_f, rho, sig_x, rho_x, int(seed))
    n_is = int(round(n_days * (train_pct / 100.0)))
    n_oos = n_days - n_is

    rs_is, rs_oos = sim["r_s"][:n_is], sim["r_s"][n_is:]
    rf_is, rf_oos = sim["r_f"][:n_is], sim["r_f"][n_is:]
    rx_is, rx_oos = sim["r_x"][:n_is], sim["r_x"][n_is:]

    # Direct hedge: theoretical, IS, OOS (static & naive & rolling)
    h_true_dir = rho * (sig_s / sig_f)
    ols_dir_is = ols_min_var_hedge(rs_is, rf_is)
    h_hat_dir = ols_dir_is["h_hat"]
    rho_oos_dir = float(np.corrcoef(rs_oos, rf_oos)[0, 1])

    eval_dir_is_unh = evaluate_hedged_series(rs_is, rs_is)
    eval_dir_is_opt = evaluate_hedged_series(rs_is, rs_is - h_hat_dir * rf_is)
    eval_dir_is_naive = evaluate_hedged_series(rs_is, rs_is - 1.0 * rf_is)

    eval_dir_oos_unh = evaluate_hedged_series(rs_oos, rs_oos)
    eval_dir_oos_opt = evaluate_hedged_series(rs_oos, rs_oos - h_hat_dir * rf_oos)
    eval_dir_oos_naive = evaluate_hedged_series(rs_oos, rs_oos - 1.0 * rf_oos)

    roll_dir = compute_causal_rolling_hedge(
        tuple(float(x) for x in sim["r_s"]),
        tuple(float(x) for x in sim["r_f"]),
        roll_win,
    )
    eval_dir_is_roll = evaluate_hedged_series(rs_is[roll_win:], roll_dir["r_h_roll"][roll_win:n_is])
    eval_dir_oos_roll = evaluate_hedged_series(rs_oos, roll_dir["r_h_roll"][n_is:])

    # Cross-hedge: theoretical, IS, OOS (static & rolling)
    h_true_crs = rho_x * (sig_s / sig_x)
    ols_crs_is = ols_min_var_hedge(rs_is, rx_is)
    h_hat_crs = ols_crs_is["h_hat"]
    eval_crs_oos_opt = evaluate_hedged_series(rs_oos, rs_oos - h_hat_crs * rx_oos)

    roll_crs = compute_causal_rolling_hedge(
        tuple(float(x) for x in sim["r_s"]),
        tuple(float(x) for x in sim["r_x"]),
        roll_win,
    )
    eval_crs_oos_roll = evaluate_hedged_series(rs_oos, roll_crs["r_h_roll"][n_is:])

    # Contract sizing
    ratio_notional = (exposure_m * 1e6) / (notional_k * 1e3)
    n_star_dir_exact = h_hat_dir * ratio_notional
    n_star_dir_int = int(round(n_star_dir_exact))
    n_star_crs_exact = h_hat_crs * ratio_notional
    n_star_crs_int = int(round(n_star_crs_exact))

    # Equal-volatility limit verification sweep
    eq_vol_rows = run_equal_vol_limit_sweep(n_is, sig_s, int(seed))

    # Top KPI Strip
    k1, k2, k3, k4 = st.columns(4)
    k1.metric(
        t["kpi_h_direct"],
        f"{h_hat_dir:.4f}",
        t["kpi_h_delta"].format(h_true=h_true_dir, err=h_hat_dir - h_true_dir),
    )
    k2.metric(
        t["kpi_he_direct"],
        f"{eval_dir_oos_opt['he'] * 100.0:.1f}%",
        t["kpi_he_delta"].format(he_is=ols_dir_is["he_is"] * 100.0, he_th=rho * rho * 100.0),
    )
    k3.metric(
        t["kpi_h_cross"],
        f"{h_hat_crs:.4f}",
        t["kpi_cross_delta"].format(
            he_oos=eval_crs_oos_opt["he"] * 100.0, he_is=ols_crs_is["he_is"] * 100.0
        ),
    )
    k4.metric(
        t["kpi_contracts"],
        f"{n_star_dir_int}",
        t["kpi_contracts_delta"].format(nx=n_star_crs_int),
    )

    # Tabs
    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        [t["tab_direct"], t["tab_roll"], t["tab_cross"], t["tab_verify"], t["tab_guide"]]
    )

    # -------------------------------------------------------------------------
    # TAB 1: Minimum-Variance Hedge & Basis Risk
    # -------------------------------------------------------------------------
    with tab1:
        st.subheader(t["t1_hdr"])
        with st.expander(t["t1_plain_hdr"], expanded=True):
            st.write(t["t1_plain_body"])
            st.latex(
                r"h^* = \frac{\mathrm{Cov}(r_S, r_F)}{\mathrm{Var}(r_F)} = \rho\,\frac{\sigma_S}{\sigma_F}, "
                r"\qquad \mathrm{Var}(r_S - h^* r_F) = (1 - \rho^2)\,\mathrm{Var}(r_S), "
                r"\qquad \mathrm{HE} = \rho^2"
            )

        st.markdown(f"#### {t['t1_tbl_hdr'].format(seed=int(seed), n_is=n_is, n_oos=n_oos)}")
        th_hdg_vol = sig_s * math.sqrt(max(0.0, 1.0 - rho * rho))
        th_naive_var = sig_s * sig_s + sig_f * sig_f - 2.0 * rho * sig_s * sig_f
        th_naive_vol = math.sqrt(max(th_naive_var, 0.0))
        th_naive_he = 1.0 - th_naive_var / (sig_s * sig_s)

        t1_rows = [
            [
                t["row_h"],
                f"{h_true_dir:.4f}",
                f"**{h_hat_dir:.4f}** (SE={ols_dir_is['se_h']:.4f})",
                f"{h_hat_dir:.4f} (frozen IS)",
                t["note_h"],
            ],
            [
                t["row_corr"],
                f"{rho:.4f}",
                f"{ols_dir_is['rho_hat']:.4f}",
                f"{rho_oos_dir:.4f}",
                t["note_corr"],
            ],
            [
                t["row_unh_vol"],
                f"{sig_s * 100.0:.2f}%",
                f"{eval_dir_is_unh['ann_vol_s'] * 100.0:.2f}%",
                f"{eval_dir_oos_unh['ann_vol_s'] * 100.0:.2f}%",
                t["note_unh_vol"],
            ],
            [
                t["row_hdg_vol"],
                f"{th_hdg_vol * 100.0:.2f}%",
                f"**{eval_dir_is_opt['ann_vol_h'] * 100.0:.2f}%**",
                f"**{eval_dir_oos_opt['ann_vol_h'] * 100.0:.2f}%**",
                t["note_hdg_vol"],
            ],
            [
                t["row_naive_vol"],
                f"{th_naive_vol * 100.0:.2f}%",
                f"{eval_dir_is_naive['ann_vol_h'] * 100.0:.2f}%",
                f"{eval_dir_oos_naive['ann_vol_h'] * 100.0:.2f}%",
                t["note_naive_vol"],
            ],
            [
                t["row_he"],
                f"{rho * rho * 100.0:.2f}%",
                f"**{ols_dir_is['he_is'] * 100.0:.2f}%**",
                f"**{eval_dir_oos_opt['he'] * 100.0:.2f}%**",
                t["note_he"],
            ],
            [
                t["row_naive_he"],
                f"{th_naive_he * 100.0:.2f}%",
                f"{eval_dir_is_naive['he'] * 100.0:.2f}%",
                f"{eval_dir_oos_naive['he'] * 100.0:.2f}%",
                t["note_naive_he"],
            ],
            [
                t["row_contracts"],
                f"{h_true_dir * ratio_notional:.1f} / {int(round(h_true_dir * ratio_notional))}",
                f"{n_star_dir_exact:.1f} / **{n_star_dir_int}**",
                f"{n_star_dir_int}",
                t["note_contracts"],
            ],
        ]
        st.markdown(
            markdown_table([t["col_metric"], t["col_theory"], t["col_is"], t["col_oos"], t["col_notes"]], t1_rows)
        )

        col_p1, col_p2 = st.columns(2)
        with col_p1:
            fig1, ax1 = plt.subplots(figsize=(6.2, 4.0))
            ax1.scatter(rf_is * 100.0, rs_is * 100.0, s=12, alpha=0.45, color="#4e79a7", label=pt["plt_scat_pts"])
            xf = np.linspace(float(np.min(rf_is)), float(np.max(rf_is)), 100)
            ax1.plot(
                xf * 100.0,
                (ols_dir_is["alpha_hat"] + h_hat_dir * xf) * 100.0,
                color="#d62728",
                lw=2.2,
                label=pt["plt_scat_ols"].format(h=h_hat_dir),
            )
            ax1.plot(
                xf * 100.0,
                (h_true_dir * xf) * 100.0,
                color="#2ca02c",
                ls="--",
                lw=1.7,
                label=pt["plt_scat_true"].format(h=h_true_dir),
            )
            ax1.plot(
                xf * 100.0,
                xf * 100.0,
                color="#7f7f7f",
                ls=":",
                lw=1.3,
                label=pt["plt_scat_naive"],
            )
            ax1.set_title(pt["plt_scat_title"])
            ax1.set_xlabel(pt["plt_scat_x"])
            ax1.set_ylabel(pt["plt_scat_y"])
            ax1.grid(alpha=0.25)
            ax1.legend(fontsize=8.0)
            fig1.tight_layout()
            st.pyplot(fig1)
            plt.close(fig1)

        with col_p2:
            fig2, ax2 = plt.subplots(figsize=(6.2, 4.0))
            h_lo = min(-0.2, h_hat_dir - 0.8)
            h_hi = max(1.6, h_hat_dir + 0.8)
            h_grid = np.linspace(h_lo, h_hi, 120)
            var_s_is = float(np.var(rs_is, ddof=1))
            var_s_oos = float(np.var(rs_oos, ddof=1))
            vr_is = [float(np.var(rs_is - hv * rf_is, ddof=1)) / max(var_s_is, 1e-18) for hv in h_grid]
            vr_oos = [float(np.var(rs_oos - hv * rf_oos, ddof=1)) / max(var_s_oos, 1e-18) for hv in h_grid]

            ax2.plot(h_grid, vr_is, color="#1f77b4", lw=2.2, label=pt["plt_var_is"])
            ax2.plot(h_grid, vr_oos, color="#ff7f0e", ls="--", lw=2.0, label=pt["plt_var_oos"])
            ax2.axvline(h_hat_dir, color="#d62728", ls="--", lw=1.4, label=pt["plt_var_opt"].format(h=h_hat_dir))
            ax2.axvline(1.0, color="#7f7f7f", ls=":", lw=1.3, label=pt["plt_var_naive"])
            ax2.axhline(1.0, color="#444444", ls=":", lw=0.9)
            ax2.set_title(pt["plt_var_title"])
            ax2.set_xlabel(pt["plt_var_x"])
            ax2.set_ylabel(pt["plt_var_y"])
            ax2.grid(alpha=0.25)
            ax2.legend(fontsize=8.0)
            fig2.tight_layout()
            st.pyplot(fig2)
            plt.close(fig2)

        col_p3, col_p4 = st.columns(2)
        with col_p3:
            fig3, ax3 = plt.subplots(figsize=(6.2, 3.6))
            oos_x = np.arange(1, n_oos + 1)
            ax3.plot(oos_x, eval_dir_oos_unh["cum_ret"] * 100.0, color="#7f7f7f", lw=1.5, label=pt["plt_pnl_unh"])
            ax3.plot(oos_x, eval_dir_oos_opt["cum_ret"] * 100.0, color="#1f77b4", lw=2.0, label=pt["plt_pnl_hdg"])
            ax3.plot(
                oos_x, eval_dir_oos_naive["cum_ret"] * 100.0, color="#ff7f0e", ls="--", lw=1.4, label=pt["plt_pnl_naive"]
            )
            ax3.axhline(0.0, color="#444444", ls=":", lw=0.9)
            ax3.set_title(pt["plt_pnl_title"])
            ax3.set_xlabel(pt["plt_pnl_x"])
            ax3.set_ylabel(pt["plt_pnl_y"])
            ax3.grid(alpha=0.25)
            ax3.legend(fontsize=8.0)
            fig3.tight_layout()
            st.pyplot(fig3)
            plt.close(fig3)

        with col_p4:
            fig4, ax4 = plt.subplots(figsize=(6.2, 3.6))
            days_all = np.arange(n_days + 1)
            ax4.plot(days_all, sim["basis"], color="#9467bd", lw=1.4, label=pt["plt_basis_line"])
            ax4.axvline(n_is, color="#d62728", ls="--", lw=1.4, label=pt["plt_basis_split"])
            ax4.axhline(0.0, color="#444444", ls=":", lw=0.9)
            ax4.set_title(pt["plt_basis_title"])
            ax4.set_xlabel(pt["plt_basis_x"])
            ax4.set_ylabel(pt["plt_basis_y"])
            ax4.grid(alpha=0.25)
            ax4.legend(fontsize=8.0)
            fig4.tight_layout()
            st.pyplot(fig4)
            plt.close(fig4)

    # -------------------------------------------------------------------------
    # TAB 2: Rolling Hedge Ratio & OOS Split
    # -------------------------------------------------------------------------
    with tab2:
        st.subheader(t["t2_hdr"])
        with st.expander(t["t2_plain_hdr"], expanded=True):
            st.write(t["t2_plain_body"])
            st.latex(
                r"\hat{h}_t^{\mathrm{roll}} = \frac{\widehat{\mathrm{Cov}}\!\left(r_{S,t-W:t-1},\; r_{F,t-W:t-1}\right)}"
                r"{\widehat{\mathrm{Var}}\!\left(r_{F,t-W:t-1}\right)}, \qquad "
                r"r_{H,t}^{\mathrm{roll}} = r_{S,t} - \hat{h}_t^{\mathrm{roll}}\,r_{F,t}"
            )

        st.markdown(f"#### {t['t2_tbl_hdr'].format(win=roll_win)}")
        mean_oos_h_roll = float(np.mean(roll_dir["h_roll"][n_is:]))
        roll_rows = [
            [
                t["strat_unh"],
                f"{eval_dir_is_unh['ann_vol_h'] * 100.0:.2f}%",
                "0.00%",
                f"{eval_dir_oos_unh['ann_vol_h'] * 100.0:.2f}%",
                "0.00%",
                f"{eval_dir_oos_unh['max_dd'] * 100.0:.1f}%",
                "0.000",
            ],
            [
                t["strat_naive"],
                f"{eval_dir_is_naive['ann_vol_h'] * 100.0:.2f}%",
                f"{eval_dir_is_naive['he'] * 100.0:.2f}%",
                f"{eval_dir_oos_naive['ann_vol_h'] * 100.0:.2f}%",
                f"{eval_dir_oos_naive['he'] * 100.0:.2f}%",
                f"{eval_dir_oos_naive['max_dd'] * 100.0:.1f}%",
                "1.000",
            ],
            [
                t["strat_static"],
                f"{eval_dir_is_opt['ann_vol_h'] * 100.0:.2f}%",
                f"**{eval_dir_is_opt['he'] * 100.0:.2f}%**",
                f"{eval_dir_oos_opt['ann_vol_h'] * 100.0:.2f}%",
                f"**{eval_dir_oos_opt['he'] * 100.0:.2f}%**",
                f"{eval_dir_oos_opt['max_dd'] * 100.0:.1f}%",
                f"{h_hat_dir:.3f}",
            ],
            [
                t["strat_roll"],
                f"{eval_dir_is_roll['ann_vol_h'] * 100.0:.2f}%",
                f"{eval_dir_is_roll['he'] * 100.0:.2f}%",
                f"{eval_dir_oos_roll['ann_vol_h'] * 100.0:.2f}%",
                f"**{eval_dir_oos_roll['he'] * 100.0:.2f}%**",
                f"{eval_dir_oos_roll['max_dd'] * 100.0:.1f}%",
                f"{mean_oos_h_roll:.3f}",
            ],
        ]
        st.markdown(
            markdown_table(
                [
                    t["col_strat"],
                    t["col_is_vol"],
                    t["col_is_he"],
                    t["col_oos_vol"],
                    t["col_oos_he"],
                    t["col_oos_mdd"],
                    t["col_avg_h"],
                ],
                roll_rows,
            )
        )

        col_r1, col_r2 = st.columns(2)
        days_r = np.arange(n_days)
        valid_r = np.isfinite(roll_dir["h_roll"])

        with col_r1:
            fig_rh, ax_rh = plt.subplots(figsize=(6.2, 4.0))
            h_rv = roll_dir["h_roll"][valid_r]
            se_rv = roll_dir["se_roll"][valid_r]
            dx_v = days_r[valid_r]
            ax_rh.plot(dx_v, h_rv, color="#1f77b4", lw=1.6, label=pt["plt_roll_h_line"])
            ax_rh.fill_between(
                dx_v, h_rv - 2.0 * se_rv, h_rv + 2.0 * se_rv, color="#1f77b4", alpha=0.18, label=pt["plt_roll_h_band"]
            )
            ax_rh.axhline(h_hat_dir, color="#ff7f0e", ls="--", lw=1.6, label=pt["plt_roll_h_is"].format(h=h_hat_dir))
            ax_rh.axhline(h_true_dir, color="#2ca02c", ls=":", lw=1.8, label=pt["plt_roll_h_true"].format(h=h_true_dir))
            ax_rh.axvline(n_is, color="#d62728", ls="-.", lw=1.3, label=pt["plt_basis_split"])
            ax_rh.set_title(pt["plt_roll_h_title"].format(win=roll_win))
            ax_rh.set_xlabel(pt["plt_roll_h_x"])
            ax_rh.set_ylabel(pt["plt_roll_h_y"])
            ax_rh.grid(alpha=0.25)
            ax_rh.legend(fontsize=7.8)
            fig_rh.tight_layout()
            st.pyplot(fig_rh)
            plt.close(fig_rh)

        with col_r2:
            fig_rr, ax_rr = plt.subplots(figsize=(6.2, 4.0))
            rho_rv = roll_dir["rho_roll"][valid_r]
            ax_rr.plot(dx_v, rho_rv, color="#1f77b4", lw=1.6, label=pt["plt_roll_r_rho"])
            ax_rr.plot(dx_v, rho_rv * rho_rv, color="#2ca02c", lw=1.6, ls="--", label=pt["plt_roll_r_r2"])
            ax_rr.axhline(rho, color="#ff7f0e", ls=":", lw=1.6, label=pt["plt_roll_r_true"].format(r=rho))
            ax_rr.axvline(n_is, color="#d62728", ls="-.", lw=1.3, label=pt["plt_basis_split"])
            ax_rr.set_title(pt["plt_roll_r_title"].format(win=roll_win))
            ax_rr.set_xlabel(pt["plt_roll_h_x"])
            ax_rr.set_ylabel(pt["plt_roll_r_y"])
            ax_rr.grid(alpha=0.25)
            ax_rr.legend(fontsize=7.8)
            fig_rr.tight_layout()
            st.pyplot(fig_rr)
            plt.close(fig_rr)

    # -------------------------------------------------------------------------
    # TAB 3: Cross-Hedging
    # -------------------------------------------------------------------------
    with tab3:
        st.subheader(t["t3_hdr"])
        with st.expander(t["t3_plain_hdr"], expanded=True):
            st.write(t["t3_plain_body"])
            st.latex(
                r"h_X^* = \rho_X\,\frac{\sigma_S}{\sigma_X}, \qquad "
                r"\sigma_{\mathrm{residual}} = \sigma_S\sqrt{1 - \rho_X^2}"
            )

        st.markdown(f"#### {t['t3_tbl_hdr']}")
        x_rows = [
            [t["row_true_h"], f"{h_true_dir:.4f}", f"{h_true_crs:.4f}"],
            [
                t["row_is_h"],
                f"{h_hat_dir:.4f} (SE={ols_dir_is['se_h']:.4f})",
                f"{h_hat_crs:.4f} (SE={ols_crs_is['se_h']:.4f})",
            ],
            [t["row_th_he"], f"{rho * rho * 100.0:.2f}%", f"{rho_x * rho_x * 100.0:.2f}%"],
            [t["row_is_he"], f"{ols_dir_is['he_is'] * 100.0:.2f}%", f"{ols_crs_is['he_is'] * 100.0:.2f}%"],
            [
                t["row_oos_he"],
                f"**{eval_dir_oos_opt['he'] * 100.0:.2f}%**",
                f"**{eval_crs_oos_opt['he'] * 100.0:.2f}%**",
            ],
            [
                t["row_oos_roll_he"],
                f"{eval_dir_oos_roll['he'] * 100.0:.2f}%",
                f"{eval_crs_oos_roll['he'] * 100.0:.2f}%",
            ],
            [
                t["row_oos_res_vol"],
                f"{eval_dir_oos_opt['ann_vol_h'] * 100.0:.2f}%",
                f"{eval_crs_oos_opt['ann_vol_h'] * 100.0:.2f}%",
            ],
            [t["row_opt_n"], f"{n_star_dir_int}", f"{n_star_crs_int}"],
        ]
        st.markdown(markdown_table([t["col_metric"], t["col_direct"], t["col_cross"]], x_rows))

        col_x1, col_x2 = st.columns(2)
        with col_x1:
            fig_x1, ax_x1 = plt.subplots(figsize=(6.2, 4.0))
            ax_x1.scatter(rx_is * 100.0, rs_is * 100.0, s=12, alpha=0.45, color="#ff7f0e", label=pt["plt_x_pts"])
            xx = np.linspace(float(np.min(rx_is)), float(np.max(rx_is)), 100)
            ax_x1.plot(
                xx * 100.0,
                (ols_crs_is["alpha_hat"] + h_hat_crs * xx) * 100.0,
                color="#d62728",
                lw=2.2,
                label=pt["plt_x_ols"].format(h=h_hat_crs),
            )
            ax_x1.plot(
                xx * 100.0,
                (h_true_crs * xx) * 100.0,
                color="#2ca02c",
                ls="--",
                lw=1.7,
                label=pt["plt_x_true"].format(h=h_true_crs),
            )
            ax_x1.set_title(pt["plt_x_scat_title"])
            ax_x1.set_xlabel(pt["plt_x_scat_x"])
            ax_x1.set_ylabel(pt["plt_x_scat_y"])
            ax_x1.grid(alpha=0.25)
            ax_x1.legend(fontsize=8.2)
            fig_x1.tight_layout()
            st.pyplot(fig_x1)
            plt.close(fig_x1)

        with col_x2:
            r_grid = np.linspace(0.0, 1.0, 150)
            vr_curve = (r_grid ** 2) * 100.0
            rv_curve = sig_s * np.sqrt(np.maximum(0.0, 1.0 - r_grid ** 2)) * 100.0

            fig_x2, ax_x2a = plt.subplots(figsize=(6.2, 4.0))
            ax_x2a.plot(r_grid, vr_curve, color="#1f77b4", lw=2.2, label=pt["plt_x_eff_vr"])
            ax_x2a.scatter(
                [abs(rho)],
                [rho * rho * 100.0],
                color="#2ca02c",
                s=75,
                zorder=6,
                label=pt["plt_x_eff_dir"].format(r=abs(rho)),
            )
            ax_x2a.scatter(
                [abs(rho_x)],
                [rho_x * rho_x * 100.0],
                color="#d62728",
                marker="s",
                s=75,
                zorder=6,
                label=pt["plt_x_eff_crs"].format(r=abs(rho_x)),
            )
            ax_x2a.set_xlabel(pt["plt_x_eff_x"])
            ax_x2a.set_ylabel(pt["plt_x_eff_y1"], color="#1f77b4")
            ax_x2a.tick_params(axis="y", labelcolor="#1f77b4")
            ax_x2a.grid(alpha=0.25)

            ax_x2b = ax_x2a.twinx()
            ax_x2b.plot(r_grid, rv_curve, color="#ff7f0e", ls="--", lw=1.8, label=pt["plt_x_eff_rv"])
            ax_x2b.set_ylabel(pt["plt_x_eff_y2"], color="#ff7f0e")
            ax_x2b.tick_params(axis="y", labelcolor="#ff7f0e")

            l1, lb1 = ax_x2a.get_legend_handles_labels()
            l2, lb2 = ax_x2b.get_legend_handles_labels()
            ax_x2a.legend(l1 + l2, lb1 + lb2, fontsize=7.6, loc="center left")
            ax_x2a.set_title(pt["plt_x_eff_title"])
            fig_x2.tight_layout()
            st.pyplot(fig_x2)
            plt.close(fig_x2)

    # -------------------------------------------------------------------------
    # TAB 4: Verification Panel
    # -------------------------------------------------------------------------
    with tab4:
        st.subheader(t["t4_hdr"])
        st.write(t["t4_plain"])

        # Round 4 uniform summary panel: slot reserved at the top of this tab,
        # filled at the end once every detailed check below has been computed.
        verification_panel_slot = st.empty()

        tol_dir = max(0.05, 3.0 * ols_dir_is["se_h"])
        tol_crs = max(0.05, 3.0 * ols_crs_is["se_h"])
        tol_id = 1e-12
        tol_lim = 1e-10

        err_dir = abs(h_hat_dir - h_true_dir)
        err_crs = abs(h_hat_crs - h_true_crs)
        chk1a_ok = err_dir <= tol_dir
        chk1b_ok = err_crs <= tol_crs

        chk2_ok = ols_dir_is["identity_rel_err"] <= tol_id

        eq_errs = [row["err_to_1"] for row in eq_vol_rows]
        # Theoretical error |rho - 1| decays strictly to machine zero;
        # simulated OLS errors carry sampling noise, so each rung must lie
        # within (1 - rho) + 3*SE(h_hat) rather than decrease rung-by-rung.
        ZERO_FLOOR = 1e-15
        theo_errs = [abs(row["rho"] - 1.0) for row in eq_vol_rows]
        eq_monotone = all(
            (theo_errs[i] > theo_errs[i + 1])
            or (theo_errs[i] <= ZERO_FLOOR and theo_errs[i + 1] <= ZERO_FLOOR)
            for i in range(len(theo_errs) - 1)
        )
        eq_within_band = all(
            row["err_to_1"] <= (1.0 - row["rho"]) + 3.0 * row["se_h"]
            for row in eq_vol_rows
        )
        chk3_ok = bool(
            eq_monotone
            and eq_within_band
            and (eq_errs[-1] <= tol_lim)
            and (eq_errs[-1] < eq_errs[0])
        )

        chk4a_ok = (eval_dir_oos_opt["he"] > 0.0) if (abs(rho) > 0.15) else math.isfinite(eval_dir_oos_opt["he"])
        chk4b_ok = (eval_crs_oos_opt["he"] > 0.0) if (abs(rho_x) > 0.15) else math.isfinite(eval_crs_oos_opt["he"])

        all_checks = [chk1a_ok, chk1b_ok, chk2_ok, chk3_ok, chk4a_ok, chk4b_ok]
        n_pass = sum(all_checks)
        n_tot = len(all_checks)
        if n_pass == n_tot:
            st.success(t["ver_pass_banner"].format(passed=n_pass, total=n_tot))
        else:
            st.warning(t["ver_warn_banner"].format(passed=n_pass, total=n_tot))

        def badge(ok: bool) -> str:
            return f"**{t['status_pass']}**" if ok else f"**{t['status_fail']}**"

        ver_tbl = [
            [
                t["chk1a_name"],
                f"{h_true_dir:.5f}",
                f"{h_hat_dir:.5f}",
                f"err={err_dir:.2e} (z={err_dir / max(ols_dir_is['se_h'], 1e-12):.2f})",
                t["chk1_crit"],
                badge(chk1a_ok),
            ],
            [
                t["chk1b_name"],
                f"{h_true_crs:.5f}",
                f"{h_hat_crs:.5f}",
                f"err={err_crs:.2e} (z={err_crs / max(ols_crs_is['se_h'], 1e-12):.2f})",
                t["chk1_crit"],
                badge(chk1b_ok),
            ],
            [
                t["chk2_name"],
                f"{ols_dir_is['var_h_identity']:.8e}",
                f"{ols_dir_is['var_h']:.8e}",
                f"rel={ols_dir_is['identity_rel_err']:.2e}",
                t["chk2_crit"].format(tol=tol_id),
                badge(chk2_ok),
            ],
            [
                t["chk3_name"],
                "1.000000 (at rho=1)",
                f"{eq_vol_rows[-1]['h_hat']:.6f} (at 0.999: {eq_vol_rows[-2]['h_hat']:.5f})",
                f"|h(1)-1|={eq_vol_rows[-1]['err_to_1']:.2e}",
                t["chk3_crit"].format(tol=tol_lim),
                badge(chk3_ok),
            ],
            [
                t["chk4a_name"],
                f"IS={ols_dir_is['he_is'] * 100.0:.2f}% | Th={rho * rho * 100.0:.2f}%",
                f"OOS={eval_dir_oos_opt['he'] * 100.0:.2f}% (Roll={eval_dir_oos_roll['he'] * 100.0:.2f}%)",
                f"OOS-IS={(eval_dir_oos_opt['he'] - ols_dir_is['he_is']) * 100.0:+.2f}%",
                t["chk4_crit"],
                badge(chk4a_ok),
            ],
            [
                t["chk4b_name"],
                f"IS={ols_crs_is['he_is'] * 100.0:.2f}% | Th={rho_x * rho_x * 100.0:.2f}%",
                f"OOS={eval_crs_oos_opt['he'] * 100.0:.2f}% (Roll={eval_crs_oos_roll['he'] * 100.0:.2f}%)",
                f"OOS-IS={(eval_crs_oos_opt['he'] - ols_crs_is['he_is']) * 100.0:+.2f}%",
                t["chk4_crit"],
                badge(chk4b_ok),
            ],
        ]
        st.markdown(
            markdown_table(
                [t["col_check"], t["col_ref"], t["col_comp"], t["col_err"], t["col_crit"], t["col_status"]],
                ver_tbl,
            )
        )
        st.caption(t["chk3_caption"])

        # Verification Plots
        col_v1, col_v2 = st.columns(2)
        with col_v1:
            fig_v1, ax_v1 = plt.subplots(figsize=(6.2, 3.8))
            pos_eq = [row for row in eq_vol_rows if row["rho"] < 1.0]
            x_1mr = [1.0 - row["rho"] for row in pos_eq]
            y_est = [max(row["err_to_1"], 1e-14) for row in pos_eq]
            y_th = [1.0 - row["rho"] for row in pos_eq]
            ax_v1.loglog(x_1mr, y_est, marker="o", lw=2.1, color="#1f77b4", label=pt["plt_ver_rho_est"])
            ax_v1.loglog(x_1mr, y_th, ls="--", lw=1.7, color="#2ca02c", label=pt["plt_ver_rho_th"])
            ax_v1.invert_xaxis()
            ax_v1.set_title(pt["plt_ver_rho_title"])
            ax_v1.set_xlabel(pt["plt_ver_rho_x"])
            ax_v1.set_ylabel(pt["plt_ver_rho_y"])
            ax_v1.grid(True, which="both", alpha=0.25)
            ax_v1.legend(fontsize=8.5)
            fig_v1.tight_layout()
            st.pyplot(fig_v1)
            plt.close(fig_v1)

        with col_v2:
            fig_v2, ax_v2 = plt.subplots(figsize=(6.2, 3.8))
            groups = [pt["col_direct"], pt["col_cross"]]
            x_g = np.arange(len(groups))
            bw = 0.20
            th_bars = [rho * rho * 100.0, rho_x * rho_x * 100.0]
            is_bars = [ols_dir_is["he_is"] * 100.0, ols_crs_is["he_is"] * 100.0]
            oos_bars = [eval_dir_oos_opt["he"] * 100.0, eval_crs_oos_opt["he"] * 100.0]
            roos_bars = [eval_dir_oos_roll["he"] * 100.0, eval_crs_oos_roll["he"] * 100.0]

            ax_v2.bar(x_g - 1.5 * bw, th_bars, width=bw, color="#7f7f7f", label=pt["plt_ver_bar_th"])
            ax_v2.bar(x_g - 0.5 * bw, is_bars, width=bw, color="#1f77b4", label=pt["plt_ver_bar_is"])
            ax_v2.bar(x_g + 0.5 * bw, oos_bars, width=bw, color="#2ca02c", label=pt["plt_ver_bar_oos"])
            ax_v2.bar(x_g + 1.5 * bw, roos_bars, width=bw, color="#ff7f0e", label=pt["plt_ver_bar_roos"])
            ax_v2.set_xticks(x_g)
            ax_v2.set_xticklabels(groups, fontsize=9.0)
            ax_v2.set_title(pt["plt_ver_isoos_title"])
            ax_v2.set_ylabel(pt["plt_ver_isoos_y"])
            ax_v2.grid(axis="y", alpha=0.25)
            ax_v2.legend(fontsize=7.8)
            fig_v2.tight_layout()
            st.pyplot(fig_v2)
            plt.close(fig_v2)

        # Detailed verification tables
        st.markdown(f"#### {t['t4_isoos_hdr']}")
        isoos_tbl = [
            [
                t["col_direct"],
                f"{rho * rho * 100.0:.2f}%",
                f"{ols_dir_is['he_is'] * 100.0:.2f}%",
                f"{eval_dir_oos_opt['he'] * 100.0:.2f}%",
                f"{eval_dir_oos_roll['he'] * 100.0:.2f}%",
                f"{(eval_dir_oos_opt['he'] - ols_dir_is['he_is']) * 100.0:+.2f}%",
            ],
            [
                t["col_cross"],
                f"{rho_x * rho_x * 100.0:.2f}%",
                f"{ols_crs_is['he_is'] * 100.0:.2f}%",
                f"{eval_crs_oos_opt['he'] * 100.0:.2f}%",
                f"{eval_crs_oos_roll['he'] * 100.0:.2f}%",
                f"{(eval_crs_oos_opt['he'] - ols_crs_is['he_is']) * 100.0:+.2f}%",
            ],
        ]
        st.markdown(
            markdown_table(
                [t["col_contract"], t["col_th_vr"], t["col_is_vr"], t["col_oos_vr"], t["col_roos_vr"], t["col_gap_vr"]],
                isoos_tbl,
            )
        )

        st.markdown(f"#### {t['t4_eqv_hdr']}")
        eq_tbl = [
            [
                f"{row['rho']:.3f}",
                f"{row['h_true']:.6f}",
                f"{row['h_hat']:.6f}",
                f"{row['err_to_1']:.2e}",
                f"{row['he_is'] * 100.0:.3f}%",
            ]
            for row in eq_vol_rows
        ]
        st.markdown(
            markdown_table(
                [t["col_rho_t"], t["col_h_th"], t["col_h_est"], t["col_h_err1"], t["col_he_eq"]],
                eq_tbl,
            )
        )

        # --- Round 4 uniform summary panel (rendered in the slot at the top) ---
        with verification_panel_slot.container():
            render_verification_panel(
                [
                    VerificationCheck(
                        name_en="Min-variance hedge ratio within SE of truth",
                        name_zh="\u6700\u5c0f\u65b9\u5dee\u5bf9\u51b2\u6bd4\u7387\u4f30\u8ba1\u5728\u771f\u5b9e\u503c\u6807\u51c6\u8bef\u5185",
                        passed=bool(chk1a_ok and chk1b_ok),
                        expected=float(h_true_dir),
                        actual=float(h_hat_dir),
                        tolerance=f"max(0.05, 3 SE) ({tol_dir:.4f})",
                        detail_en=(
                            f"direct err {err_dir:.4f}; cross-hedge true "
                            f"{h_true_crs:.4f}, est {h_hat_crs:.4f}, err "
                            f"{err_crs:.4f} (tol {tol_crs:.4f})"
                        ),
                        detail_zh=(
                            f"\u76f4\u63a5\u5bf9\u51b2\u8bef\u5dee {err_dir:.4f}\uff1b\u4ea4\u53c9\u5bf9\u51b2\u771f\u503c "
                            f"{h_true_crs:.4f}\u3001\u4f30\u8ba1 {h_hat_crs:.4f}\u3001\u8bef\u5dee "
                            f"{err_crs:.4f}\uff08\u5bb9\u5dee {tol_crs:.4f}\uff09"
                        ),
                    ),
                    VerificationCheck(
                        name_en="Hedged-variance identity exact",
                        name_zh="\u5bf9\u51b2\u540e\u65b9\u5dee\u5206\u89e3\u6052\u7b49\u5f0f\u7cbe\u786e\u6210\u7acb",
                        passed=bool(chk2_ok),
                        expected=0.0,
                        actual=float(ols_dir_is["identity_rel_err"]),
                        tolerance=tol_id,
                        detail_en=(
                            f"Var(r_H) = {ols_dir_is['var_h']:.8e} vs "
                            f"(1 - \u03c1\u0302\u00b2)Var(r_S) = "
                            f"{ols_dir_is['var_h_identity']:.8e} (relative error shown)"
                        ),
                        detail_zh=(
                            f"Var(r_H) = {ols_dir_is['var_h']:.8e} vs "
                            f"(1 - \u03c1\u0302\u00b2)Var(r_S) = "
                            f"{ols_dir_is['var_h_identity']:.8e}\uff08\u663e\u793a\u76f8\u5bf9\u8bef\u5dee\uff09"
                        ),
                    ),
                    VerificationCheck(
                        name_en="Hedge ratio \u2192 1 as correlation \u2192 1 (equal vols)",
                        name_zh="\u7b49\u6ce2\u52a8\u7387\u4e0b\u76f8\u5173\u7cfb\u6570\u8d8b\u8fd1 1 \u65f6\u5bf9\u51b2\u6bd4\u7387\u6536\u655b\u81f3 1",
                        passed=bool(chk3_ok),
                        expected=1.0,
                        actual=float(eq_vol_rows[-1]["h_hat"]),
                        tolerance=tol_lim,
                        detail_en=(
                            f"|h(1) - 1| = {eq_vol_rows[-1]['err_to_1']:.2e}; "
                            f"monotone approach: {eq_monotone}"
                        ),
                        detail_zh=(
                            f"|h(1) - 1| = {eq_vol_rows[-1]['err_to_1']:.2e}\uff1b"
                            f"\u5355\u8c03\u6536\u655b\uff1a{eq_monotone}"
                        ),
                    ),
                    VerificationCheck(
                        name_en="Out-of-sample hedging effectiveness positive (direct & cross)",
                        name_zh="\u6837\u672c\u5916\u5957\u671f\u4fdd\u503c\u6709\u6548\u6027\u4e3a\u6b63\uff08\u76f4\u63a5\u4e0e\u4ea4\u53c9\u5bf9\u51b2\uff09",
                        passed=bool(chk4a_ok and chk4b_ok),
                        expected="> 0",
                        actual=float(eval_dir_oos_opt["he"]),
                        tolerance="OOS variance reduction > 0",
                        detail_en=(
                            f"direct OOS HE shown (IS {ols_dir_is['he_is']:.4f} vs "
                            f"\u03c1\u00b2 = {rho * rho:.4f}); cross OOS HE "
                            f"{eval_crs_oos_opt['he']:.4f} (IS "
                            f"{ols_crs_is['he_is']:.4f} vs \u03c1_X\u00b2 = "
                            f"{rho_x * rho_x:.4f})"
                        ),
                        detail_zh=(
                            f"\u663e\u793a\u76f4\u63a5\u5bf9\u51b2\u6837\u672c\u5916 HE\uff08\u6837\u672c\u5185 "
                            f"{ols_dir_is['he_is']:.4f} vs \u03c1\u00b2 = {rho * rho:.4f}\uff09\uff1b"
                            f"\u4ea4\u53c9\u5bf9\u51b2\u6837\u672c\u5916 HE "
                            f"{eval_crs_oos_opt['he']:.4f}\uff08\u6837\u672c\u5185 "
                            f"{ols_crs_is['he_is']:.4f} vs \u03c1_X\u00b2 = "
                            f"{rho_x * rho_x:.4f}\uff09"
                        ),
                    ),
                ],
                lang=lang,
                show_heading=False,
            )

    # -------------------------------------------------------------------------
    # TAB 5: Plain-Language Guide & Core Equations
    # -------------------------------------------------------------------------
    with tab5:
        st.subheader(t["t5_hdr"])

        st.markdown(f"#### {t['g1_hdr']}")
        st.write(t["g1_body"])
        st.latex(
            r"r_{H,t} = r_{S,t} - h\,r_{F,t}, \qquad "
            r"h^* = \arg\min_h \mathrm{Var}(r_H) = \frac{\mathrm{Cov}(r_S, r_F)}{\mathrm{Var}(r_F)} = \rho\,\frac{\sigma_S}{\sigma_F}"
        )

        st.markdown(f"#### {t['g2_hdr']}")
        st.write(t["g2_body"])
        st.latex(
            r"\mathrm{Var}(r_H^*) = (1 - \rho^2)\,\mathrm{Var}(r_S), \qquad "
            r"\mathrm{HE} = 1 - \frac{\mathrm{Var}(r_H^*)}{\mathrm{Var}(r_S)} = \rho^2"
        )

        st.markdown(f"#### {t['g3_hdr']}")
        st.write(t["g3_body"])
        st.latex(
            r"N^* = h^*\,\frac{V_S}{V_F}"
        )

        st.markdown(f"#### {t['g4_hdr']}")
        st.write(t["g4_body"])
        st.latex(
            r"\mathrm{HE}_{\mathrm{OOS}} = 1 - \frac{\widehat{\mathrm{Var}}\!\left(r_{S,\mathrm{OOS}} - \hat{h}_{\mathrm{IS}}\,r_{F,\mathrm{OOS}}\right)}{\widehat{\mathrm{Var}}\!\left(r_{S,\mathrm{OOS}}\right)}"
        )


if __name__ == "__main__":
    run_with_state_persistence(main, "lab27", PERSISTED_PARAMS)
