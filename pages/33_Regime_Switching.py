"""
#33 · Regime Switching
Standalone Streamlit application for two-state Markov-switching return simulation,
pure-NumPy Expectation-Maximization (Hamilton forward-backward / Baum-Welch) estimation,
smoothed vs. filtered state inference, Markov chain dynamics, and automated verification.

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
    'n_periods': NO_DEFAULT,
    'mu_bull': NO_DEFAULT,
    'sigma_bull': NO_DEFAULT,
    'p00': NO_DEFAULT,
    'mu_bear': NO_DEFAULT,
    'sigma_bear': NO_DEFAULT,
    'p11': NO_DEFAULT,
    'max_iter': NO_DEFAULT,
    'tol_exp': NO_DEFAULT,
    'trans_tol': NO_DEFAULT,
    'flab::w::lab33::zoom_start': 1,
}

# ---------------------------------------------------------------------------
# Constants & Presets
# ---------------------------------------------------------------------------
SEED = 42
PERIODS_PER_YEAR = 12
STATIONARY_TOL = 1e-10
MONO_TOL = 1e-8
ACC_TARGET_PCT = 90.0

PRESETS: dict[str, dict[str, float]] = {
    "classic": {
        "n_periods": 800,
        "mu_bull": 1.50,
        "sigma_bull": 2.00,
        "mu_bear": -2.20,
        "sigma_bear": 6.00,
        "p00": 0.95,
        "p11": 0.90,
    },
    "persistent": {
        "n_periods": 900,
        "mu_bull": 1.30,
        "sigma_bull": 1.80,
        "mu_bear": -2.00,
        "sigma_bear": 5.50,
        "p00": 0.97,
        "p11": 0.93,
    },
    "vol_driven": {
        "n_periods": 900,
        "mu_bull": 0.90,
        "sigma_bull": 1.40,
        "mu_bear": -0.70,
        "sigma_bear": 6.00,
        "p00": 0.96,
        "p11": 0.92,
    },
    "overlapping": {
        "n_periods": 800,
        "mu_bull": 0.90,
        "sigma_bull": 3.00,
        "mu_bear": -0.70,
        "sigma_bear": 4.50,
        "p00": 0.90,
        "p11": 0.85,
    },
}

DEFAULT_SOLVER: dict[str, float] = {
    "max_iter": 250,
    "tol_exp": 7,
    "trans_tol": 0.06,
}

# ---------------------------------------------------------------------------
# Bilingual Translation Dictionaries (Strict 1-to-1 Key Parity)
# ---------------------------------------------------------------------------
TRANSLATIONS: dict[str, dict[str, str]] = {
    "en": {
        "page_title": "#33 · Regime Switching",
        "app_title": "#33 · Regime Switching",
        "app_subtitle": (
            "Two-state Bull/Bear Markov-switching simulation, pure-NumPy EM (forward-backward) "
            "estimation, smoothed state probability recovery, and automated verification."
        ),
        "lang_label": "Language / 语言",
        "sidebar_header": "Regime Simulation Controls",
        "seed_badge": "Fixed Random Seed: 42 (Deterministic)",
        "preset_label": "Scenario Preset",
        "preset_classic": "Well-Separated Bull/Bear (Default)",
        "preset_persistent": "High-Persistence Cycles",
        "preset_vol_driven": "Volatility-Driven Regimes",
        "preset_overlapping": "Overlapping / Noisy Regimes",
        "dgp_section": "True Markov-Switching Parameters",
        "n_periods_label": "Sample Length T (Months)",
        "mu_bull_label": "Bull Mean Return μ_Bull (%/mo)",
        "sigma_bull_label": "Bull Volatility σ_Bull (%/mo)",
        "p00_label": "Bull Persistence P(Bull -> Bull)",
        "mu_bear_label": "Bear Mean Return μ_Bear (%/mo)",
        "sigma_bear_label": "Bear Volatility σ_Bear (%/mo)",
        "p11_label": "Bear Persistence P(Bear -> Bear)",
        "solver_expander": "EM Solver & Verification Settings",
        "max_iter_label": "Max EM Iterations (per start)",
        "tol_exp_label": "Convergence Tolerance (10^-k)",
        "trans_tol_label": "Transition Recovery Tolerance",
        "reset_solver_btn": "Reset Solver Defaults",
        "guide_expander": "Plain-Language Guide: How Regime-Switching Models Work",
        "guide_body": (
            "**Why regime switching?** Financial markets do not stay in one permanent statistical weather "
            "pattern. They alternate between calm expansions (**Bull regime**: higher average returns, "
            "lower volatility) and turbulent drawdowns (**Bear regime**: lower or negative returns, "
            "sharply higher volatility).\n\n"
            "- **Hidden Markov Chain:** The true market state (Bull or Bear) is unobserved. Each month, "
            "the market either stays in its current regime with persistence probability $p_{00}$ (Bull) "
            "or $p_{11}$ (Bear), or switches to the other regime.\n"
            "- **Pure-NumPy EM (Forward-Backward / Baum-Welch):** Starting only from the raw return "
            "series (never seeing the true states), the EM algorithm alternates between estimating regime "
            "probabilities given current parameters (**E-step**) and updating means, volatilities, and "
            "transition probabilities (**M-step**) until log-likelihood converges.\n"
            "- **Filtered vs. Smoothed Probabilities:** *Filtered* probabilities use only past and current "
            "returns up to month $t$ (real-time view). *Smoothed* probabilities use the full history up "
            "to $T$ (hindsight view), which sharply reduces false alarms around regime turns.\n"
            "- **Stationary Distribution ($\\pi = \\pi P$):** The long-run fraction of time the market "
            "spends in Bull vs. Bear regimes regardless of where it started."
        ),
        "val_error_header": "Input Validation Issue",
        "val_err_periods": "Sample length T must be at least 60 months (got {t}).",
        "val_err_sigma": "Both Bull and Bear volatilities must be strictly positive (minimum 0.2%).",
        "val_err_prob": "Transition probabilities p00 and p11 must lie strictly between 0.05 and 0.995.",
        "val_err_order": (
            "Bull mean return ({mu_b:+.2f}%) must be strictly higher than Bear mean return "
            "({mu_r:+.2f}%) so Bull and Bear labels remain unambiguously identifiable."
        ),
        "val_err_single_state": (
            "The simulated sample visited only one regime ({counts}). Increase sample length T "
            "or reduce extreme persistence probabilities so both Bull and Bear states occur."
        ),
        "kpi_acc": "Smoothed Accuracy",
        "kpi_acc_delta": "Filtered: {filt:.1f}%",
        "kpi_p00": "Est. Bull Persistence p00",
        "kpi_p00_delta": "True: {true:.3f} (err {err:+.3f})",
        "kpi_p11": "Est. Bear Persistence p11",
        "kpi_p11_delta": "True: {true:.3f} (err {err:+.3f})",
        "kpi_ll": "Log-Likelihood Gain",
        "kpi_ll_delta": "EM {est:.1f} vs True {true:.1f}",
        "tab_states": "1. Regimes & Smoothed Probs",
        "tab_em": "2. EM Parameters & Fit",
        "tab_markov": "3. Markov Chain Dynamics",
        "tab_verify": "4. Verification Panel",
        "states_intro": (
            "Compare the hidden true Bear episodes (shaded) against EM-estimated smoothed and filtered "
            "Bear probabilities. Smoothed probabilities combine forward and backward passes to classify "
            "historical regimes with high accuracy."
        ),
        "states_full_title": "Full-Sample Returns & Regime Probabilities",
        "states_zoom_title": "Zoomed Regime Transition Inspector",
        "states_zoom_slider": "Select Starting Month for 120-Month Zoom Window",
        "states_metrics_title": "Classification Accuracy & Confusion Matrix",
        "col_metric": "Classification Metric",
        "col_smoothed": "Smoothed (Full Sample)",
        "col_filtered": "Filtered (Real-Time)",
        "col_viterbi": "Viterbi Path (MAP)",
        "m_accuracy": "Overall Accuracy (%)",
        "m_bull_recall": "Bull Recall / Specificity (%)",
        "m_bear_recall": "Bear Recall / Sensitivity (%)",
        "m_bear_prec": "Bear Precision (%)",
        "m_bear_f1": "Bear F1 Score (%)",
        "m_brier": "Brier Score (Lower is Better)",
        "cm_title": "Smoothed Probability Confusion Matrix (Threshold = 0.50)",
        "cm_col_actual": "True Regime \\ Predicted",
        "cm_pred_bull": "Predicted Bull",
        "cm_pred_bear": "Predicted Bear",
        "cm_row_total": "Total True",
        "cm_true_bull": "True Bull",
        "cm_true_bear": "True Bear",
        "em_intro": (
            "The pure-NumPy EM solver runs multiple deterministic initializations (seed 42) and selects "
            "the converged solution with highest log-likelihood. Labels are canonically aligned so "
            "State 0 (Bull) has the higher estimated mean return."
        ),
        "em_table_title": "True vs. EM-Estimated Model Parameters",
        "col_param": "Parameter",
        "col_true": "True Value",
        "col_est": "EM Estimate",
        "col_err": "Error (Est - True)",
        "col_abs_err": "Abs. Error",
        "p_mu_bull": "Bull Mean μ_Bull (%/mo)",
        "p_sigma_bull": "Bull Volatility σ_Bull (%/mo)",
        "p_mu_bear": "Bear Mean μ_Bear (%/mo)",
        "p_sigma_bear": "Bear Volatility σ_Bear (%/mo)",
        "p_p00": "Bull Persistence p00",
        "p_p01": "Bull -> Bear Switch p01",
        "p_p10": "Bear -> Bull Switch p10",
        "p_p11": "Bear Persistence p11",
        "p_pi0": "Stationary Bull Share π_0",
        "p_pi1": "Stationary Bear Share π_1",
        "p_dur0": "Expected Bull Duration (months)",
        "p_dur1": "Expected Bear Duration (months)",
        "em_diag_note": (
            "**EM Convergence Summary:** Best Start = `{start}` | Iterations = {iters} | "
            "Converged = {conv} | Final Log-Likelihood = {ll:.4f} | "
            "Log-Likelihood at True Params = {ll_true:.4f} | "
            "Min Iteration Step ΔLL = {min_step:.2e}"
        ),
        "em_charts_title": "Return Mixture Distribution & EM Log-Likelihood Convergence",
        "em_starts_title": "Multi-Start EM Candidate Comparison (Seed 42)",
        "col_start": "Initialization Strategy",
        "col_iters": "Iterations",
        "col_final_ll": "Final Log-Likelihood",
        "col_selected": "Selected",
        "start_quantile": "Quantile Split",
        "start_rollvol": "Rolling Volatility Split",
        "start_tertile": "Upper/Lower Tail Split",
        "start_rand": "Deterministic Seed-42 Random #{idx}",
        "yes_lbl": "Yes",
        "no_lbl": "No",
        "markov_intro": (
            "A two-state Markov chain is fully governed by its 2x2 transition matrix P. Its eigenvalues "
            "are 1 and λ_2 = p00 + p11 - 1; the second eigenvalue controls how quickly any initial "
            "state distribution decays toward the stationary equilibrium π."
        ),
        "markov_true_mat": "True Transition Matrix P",
        "markov_est_mat": "EM-Estimated Transition Matrix P_hat",
        "mat_from_to": "From \\ To",
        "state_bull": "Bull (State 0)",
        "state_bear": "Bear (State 1)",
        "markov_stat_title": "Stationary Distribution & Empirical State Frequencies",
        "col_regime": "Regime",
        "col_true_pi": "True Stationary π",
        "col_emp_freq": "Simulated Sample Freq.",
        "col_est_pi": "Est. Stationary π_hat",
        "col_est_dur": "Est. Avg Duration (mo)",
        "markov_plain_note": (
            "**Plain-Language Takeaway:** Under the estimated model, a Bull market lasts about "
            "**{d0:.1f} months** on average and a Bear market lasts about **{d1:.1f} months**. "
            "Long-run equilibrium spends **{pi0:.1f}%** of months in Bull and **{pi1:.1f}%** in Bear "
            "(second eigenvalue λ_2 = {lam2:.3f}; half-life of regime shocks ≈ {hl:.1f} months)."
        ),
        "markov_charts_title": "Transition Probabilities & Multi-Step Convergence to Equilibrium",
        "verify_intro": (
            "Automated verification checks confirm transition recovery within tolerance, exact "
            "stationary identity π = π P, smoothed classification accuracy against true states, "
            "and likelihood optimality ℓ(θ_hat) >= ℓ(θ_true)."
        ),
        "verify_all_pass": "ALL 4 VERIFICATION CHECKS PASSED",
        "verify_some_fail": "ONE OR MORE VERIFICATION CHECKS FLAGGED — REVIEW DETAILS BELOW",
        "status_pass": "PASS",
        "status_fail": "FAIL",
        "v1_title": "Check 1 — Transition Probability Recovery vs. Truth",
        "v1_desc": (
            "Estimated transition probabilities p00 and p11 (and switching probabilities p01, p10) "
            "must recover the known ground truth within tolerance |p_hat - p_true| <= {tol:.3f}."
        ),
        "v2_title": "Check 2 — Stationary Distribution Identity (π = π P)",
        "v2_desc": (
            "For both the estimated and true transition matrices, the stationary vector π must satisfy "
            "||π P - π||_inf < {tol:.0e} and sum to 1 within {tol:.0e}."
        ),
        "v3_title": "Check 3 — Smoothed-Probability Classification Accuracy vs. True States",
        "v3_desc": (
            "Classifying each period using smoothed Bear probability >= 0.50 is evaluated against "
            "the hidden true simulated states (target > {target:.0f}% for well-separated regimes; "
            "current separation index d' = {sep:.2f})."
        ),
        "v4_title": "Check 4 — Log-Likelihood Optimality & EM Monotonicity",
        "v4_desc": (
            "The MLE log-likelihood at EM estimates must satisfy ℓ(θ_hat) >= ℓ(θ_true), and every "
            "EM iteration must be non-decreasing within numerical precision."
        ),
        "col_check": "Verification Item / Identity",
        "col_ref": "Reference Value",
        "col_measured": "Measured Value",
        "col_err_col": "Error / Margin",
        "col_tol": "Tolerance / Target",
        "col_status": "Status",
        "v2_est_res": "Estimated ||π_hat P_hat - π_hat||_inf",
        "v2_est_sum": "Estimated |sum(π_hat) - 1|",
        "v2_true_res": "True ||π_true P_true - π_true||_inf",
        "v2_true_sum": "True |sum(π_true) - 1|",
        "v3_acc_row": "Smoothed State Classification Accuracy",
        "v3_filt_row": "Filtered State Classification Accuracy (Info)",
        "v3_brier_row": "Smoothed Probability Brier Score (Info)",
        "v4_ll_free": "Log-Likelihood: ℓ(θ_hat) >= ℓ(θ_true)",
        "v4_ll_stat": "Stationary-Init LL: ℓ_stat(θ_hat) >= ℓ_stat(θ_true)",
        "v4_mono": "EM Monotonicity: min_k (ℓ_k - ℓ_{k-1})",
        "info_lbl": "INFO",
        "chart_ret_title": "Simulated Monthly Returns with True Bear Regimes Shaded",
        "chart_prob_title": "Estimated Bear Probability: Smoothed vs. Filtered",
        "chart_zoom_ret": "Zoomed Returns (Months {s}–{e})",
        "chart_zoom_prob": "Zoomed Bear Probabilities (Months {s}–{e})",
        "chart_month_axis": "Month (t)",
        "chart_ret_axis": "Monthly Return (%)",
        "chart_prob_axis": "P(Bear)",
        "chart_true_bear_lbl": "True Bear Regime",
        "chart_smooth_lbl": "Smoothed P(Bear | r_1:T)",
        "chart_filt_lbl": "Filtered P(Bear | r_1:t)",
        "chart_thresh_lbl": "Threshold 0.50",
        "chart_mix_title": "Return Distribution & Fitted 2-Regime Mixture",
        "chart_density_axis": "Density",
        "chart_bull_comp": "Est. Bull Component",
        "chart_bear_comp": "Est. Bear Component",
        "chart_est_mix": "Est. Mixture",
        "chart_true_mix": "True Mixture",
        "chart_ll_title": "EM Log-Likelihood Trajectory (Best Start)",
        "chart_iter_axis": "EM Iteration",
        "chart_ll_axis": "Log-Likelihood",
        "chart_em_ll_lbl": "EM Log-Likelihood",
        "chart_true_ll_lbl": "LL at True Params",
        "chart_trans_title": "True vs. Estimated Markov Probabilities",
        "chart_true_lbl": "True",
        "chart_est_lbl": "EM Estimate",
        "chart_step_title": "Multi-Step Convergence of P(Bull) to Stationary π_0",
        "chart_horizon_axis": "Horizon k (Months Ahead)",
        "chart_pbull_axis": "P(S_{t+k} = Bull)",
        "chart_from_bull": "Starting in Bull (100%)",
        "chart_from_bear": "Starting in Bear (0%)",
        "chart_pi0_lbl": "Stationary π_0",
    },
    "zh": {
        "page_title": "#33 · 马尔可夫区制转换",
        "app_title": "#33 · 马尔可夫区制转换",
        "app_subtitle": (
            "两状态牛市/熊市马尔可夫切换收益模拟、纯 NumPy EM（前向-后向）参数估计、"
            "平滑状态概率识别及自动化数值验证。"
        ),
        "lang_label": "Language / 语言",
        "sidebar_header": "状态切换模拟控制",
        "seed_badge": "固定随机种子：42（结果完全可复现）",
        "preset_label": "预设情景",
        "preset_classic": "清晰分离的牛/熊周期（默认）",
        "preset_persistent": "高持续性长周期",
        "preset_vol_driven": "波动率主导型状态切换",
        "preset_overlapping": "高重叠 / 高噪声状态",
        "dgp_section": "真实马尔可夫切换参数",
        "n_periods_label": "样本长度 T（月数）",
        "mu_bull_label": "牛市月均收益 μ_Bull (%/月)",
        "sigma_bull_label": "牛市月度波动率 σ_Bull (%/月)",
        "p00_label": "牛市持续概率 P(牛 -> 牛)",
        "mu_bear_label": "熊市月均收益 μ_Bear (%/月)",
        "sigma_bear_label": "熊市月度波动率 σ_Bear (%/月)",
        "p11_label": "熊市持续概率 P(熊 -> 熊)",
        "solver_expander": "EM 求解器与验证容差设置",
        "max_iter_label": "单次启动最大 EM 迭代次数",
        "tol_exp_label": "收敛容差指数 (10^-k)",
        "trans_tol_label": "转移概率还原容差阈值",
        "reset_solver_btn": "重置求解器默认设置",
        "guide_expander": "通俗说明：什么是马尔可夫状态切换模型？",
        "guide_body": (
            "**为什么需要状态切换模型？** 真实金融市场并不会永远停留在单一的统计分布中，而是在平稳上涨期"
            "（**牛市状态**：较高平均收益、较低波动率）与剧烈动荡期（**熊市状态**：低收益或负收益、显著高波动率）"
            "之间交替切换。\n\n"
            "- **隐马尔可夫链（HMM）：** 市场当前处于牛市还是熊市无法直接观察。每个月，市场以持续概率 $p_{00}$（牛市）"
            "或 $p_{11}$（熊市）留在原状态，或以互补概率切换到另一状态。\n"
            "- **纯 NumPy EM（前向-后向 / Baum-Welch）算法：** 仅凭观测到的收益率序列（完全不看真实状态），"
            "算法在**E 步**（基于当前参数推断各期处于牛/熊市的概率）与**M 步**（更新均值、波动率和转移矩阵）之间交替迭代，"
            "直至对数似然函数收敛。\n"
            "- **滤波概率 vs. 平滑概率：** *滤波概率*只使用截至第 $t$ 期的数据（实时视角）；*平滑概率*综合整个样本 $1 \\dots T$ "
            "的前后信息（事后全局视角），能够大幅减少状态切换点附近的误判。\n"
            "- **平稳分布（$\\pi = \\pi P$）：** 无论起点如何，长期来看市场处于牛市和熊市的时间比例。"
        ),
        "val_error_header": "输入参数校验提示",
        "val_err_periods": "样本长度 T 至少需要 60 个月（当前为 {t}）。",
        "val_err_sigma": "牛市与熊市的波动率必须严格大于 0（最低 0.2%）。",
        "val_err_prob": "状态持续概率 p00 与 p11 必须严格位于 0.05 与 0.995 之间。",
        "val_err_order": (
            "牛市均值收益（{mu_b:+.2f}%）必须严格高于熊市均值收益（{mu_r:+.2f}%），"
            "以保证牛市与熊市标签可唯一识别。"
        ),
        "val_err_single_state": (
            "当前模拟路径只出现了一个市场状态（{counts}）。请增大样本长度 T 或调低极端持续概率，"
            "确保牛市与熊市在样本中均有出现。"
        ),
        "kpi_acc": "平滑状态识别准确率",
        "kpi_acc_delta": "实时滤波：{filt:.1f}%",
        "kpi_p00": "估计牛市持续概率 p00",
        "kpi_p00_delta": "真实值 {true:.3f} (误差 {err:+.3f})",
        "kpi_p11": "估计熊市持续概率 p11",
        "kpi_p11_delta": "真实值 {true:.3f} (误差 {err:+.3f})",
        "kpi_ll": "对数似然提升 Δℓ",
        "kpi_ll_delta": "EM {est:.1f} vs 真值 {true:.1f}",
        "tab_states": "1. 状态序列与平滑概率",
        "tab_em": "2. EM 参数估计与拟合",
        "tab_markov": "3. 马尔可夫链动态特性",
        "tab_verify": "4. 验证面板",
        "states_intro": (
            "将隐藏的真实熊市区间（阴影部分）与 EM 估计的平滑/滤波熊市概率进行对比。"
            "平滑概率结合前向与后向信息，能高精度还原历史状态切换。"
        ),
        "states_full_title": "全样本收益率与状态概率轨迹",
        "states_zoom_title": "局部状态切换细节放大镜",
        "states_zoom_slider": "选择 120 个月放大窗口的起始月份",
        "states_metrics_title": "状态分类准确率与混淆矩阵",
        "col_metric": "分类评估指标",
        "col_smoothed": "平滑概率（全样本）",
        "col_filtered": "滤波概率（实时因果）",
        "col_viterbi": "维特比路径（全局最优）",
        "m_accuracy": "总体分类准确率 (%)",
        "m_bull_recall": "牛市召回率 / 特异度 (%)",
        "m_bear_recall": "熊市召回率 / 灵敏度 (%)",
        "m_bear_prec": "熊市精确率 (%)",
        "m_bear_f1": "熊市 F1 分数 (%)",
        "m_brier": "Brier 分数（越低越好）",
        "cm_title": "平滑概率混淆矩阵（判定阈值 = 0.50）",
        "cm_col_actual": "真实状态 \\ 预测状态",
        "cm_pred_bull": "预测牛市",
        "cm_pred_bear": "预测熊市",
        "cm_row_total": "真实合计",
        "cm_true_bull": "真实牛市",
        "cm_true_bear": "真实熊市",
        "em_intro": (
            "纯 NumPy EM 求解器使用多组确定性初始值（种子 42）独立运行，并选取对数似然最高的收敛解。"
            "状态标签按均值降序规范对齐，确保状态 0（牛市）具有更高估计均值。"
        ),
        "em_table_title": "真实参数 vs. EM 估计参数对比",
        "col_param": "模型参数",
        "col_true": "真实值",
        "col_est": "EM 估计值",
        "col_err": "误差 (估计 - 真实)",
        "col_abs_err": "绝对误差",
        "p_mu_bull": "牛市均值 μ_Bull (%/月)",
        "p_sigma_bull": "牛市波动率 σ_Bull (%/月)",
        "p_mu_bear": "熊市均值 μ_Bear (%/月)",
        "p_sigma_bear": "熊市波动率 σ_Bear (%/月)",
        "p_p00": "牛市持续概率 p00",
        "p_p01": "牛 -> 熊切换概率 p01",
        "p_p10": "熊 -> 牛切换概率 p10",
        "p_p11": "熊市持续概率 p11",
        "p_pi0": "平稳牛市占比 π_0",
        "p_pi1": "平稳熊市占比 π_1",
        "p_dur0": "牛市期望持续期（月）",
        "p_dur1": "熊市期望持续期（月）",
        "em_diag_note": (
            "**EM 收敛诊断：** 最优初始化 = `{start}` | 迭代次数 = {iters} | "
            "是否收敛 = {conv} | 最终对数似然 = {ll:.4f} | "
            "真实参数处对数似然 = {ll_true:.4f} | "
            "最小单步增量 ΔLL = {min_step:.2e}"
        ),
        "em_charts_title": "收益率混合分布拟合与 EM 对数似然收敛曲线",
        "em_starts_title": "多起点 EM 候选解对比（种子 42）",
        "col_start": "初始化策略",
        "col_iters": "迭代次数",
        "col_final_ll": "最终对数似然",
        "col_selected": "是否选中",
        "start_quantile": "中位数分位切分",
        "start_rollvol": "滚动波动率切分",
        "start_tertile": "极端尾部切分",
        "start_rand": "种子 42 随机初始化 #{idx}",
        "yes_lbl": "是",
        "no_lbl": "否",
        "markov_intro": (
            "两状态马尔可夫链完全由 2x2 转移矩阵 P 决定。其特征值为 1 与 λ_2 = p00 + p11 - 1；"
            "第二特征值决定了任意初始状态概率向长期平稳分布 π 收敛的速度。"
        ),
        "markov_true_mat": "真实转移矩阵 P",
        "markov_est_mat": "EM 估计转移矩阵 P_hat",
        "mat_from_to": "从 \\ 到",
        "state_bull": "牛市 (状态 0)",
        "state_bear": "熊市 (状态 1)",
        "markov_stat_title": "平稳分布与样本实际状态频率对比",
        "col_regime": "市场状态",
        "col_true_pi": "真实平稳分布 π",
        "col_emp_freq": "模拟样本占比",
        "col_est_pi": "估计平稳分布 π_hat",
        "col_est_dur": "估计平均持续期（月）",
        "markov_plain_note": (
            "**通俗解读：** 根据估计模型，一次牛市平均持续约 **{d0:.1f} 个月**，熊市平均持续约 **{d1:.1f} 个月**。"
            "长期均衡状态下，约 **{pi0:.1f}%** 的月份处于牛市、**{pi1:.1f}%** 处于熊市"
            "（第二特征值 λ_2 = {lam2:.3f}；状态冲击半衰期约 {hl:.1f} 个月）。"
        ),
        "markov_charts_title": "转移概率对比与多步平稳分布收敛轨迹",
        "verify_intro": (
            "自动化验证面板逐项核验：转移概率参数还原误差、平稳分布恒等式 π = π P、"
            "平滑概率对真实状态的分类准确率，以及对数似然最优性 ℓ(θ_hat) >= ℓ(θ_true)。"
        ),
        "verify_all_pass": "全部 4 项验证测试均通过",
        "verify_some_fail": "部分验证项未达标 — 请查看下方详细说明",
        "status_pass": "通过",
        "status_fail": "未通过",
        "v1_title": "验证 1 — 转移概率参数还原真实值",
        "v1_desc": (
            "EM 估计的转移概率 p00、p11（以及切换概率 p01、p10）应在给定容差内还原真实值"
            "（判定标准：|p_hat - p_true| <= {tol:.3f}）。"
        ),
        "v2_title": "验证 2 — 平稳分布恒等式（π = π P）",
        "v2_desc": (
            "无论是估计转移矩阵还是真实转移矩阵，其平稳分布向量 π 必须满足 "
            "||π P - π||_inf < {tol:.0e} 且分量之和等于 1。"
        ),
        "v3_title": "验证 3 — 平滑概率对真实状态的分类准确率",
        "v3_desc": (
            "以平滑熊市概率 >= 0.50 作为分类规则，与隐藏的真实模拟状态比对"
            "（清晰分离状态下目标 > {target:.0f}%；当前状态分离度 d' = {sep:.2f}）。"
        ),
        "v4_title": "验证 4 — 对数似然最优性与 EM 单调递增性",
        "v4_desc": (
            "极大似然估计处的对数似然必须满足 ℓ(θ_hat) >= ℓ(θ_true)，且 EM 每次迭代均应单调非降。"
        ),
        "col_check": "校验项目 / 恒等式",
        "col_ref": "参考基准值",
        "col_measured": "实测计算值",
        "col_err_col": "误差 / 余量",
        "col_tol": "容差 / 目标",
        "col_status": "状态",
        "v2_est_res": "估计值 ||π_hat P_hat - π_hat||_inf",
        "v2_est_sum": "估计值 |sum(π_hat) - 1|",
        "v2_true_res": "真实值 ||π_true P_true - π_true||_inf",
        "v2_true_sum": "真实值 |sum(π_true) - 1|",
        "v3_acc_row": "平滑概率状态分类准确率",
        "v3_filt_row": "实时滤波状态分类准确率（参考）",
        "v3_brier_row": "平滑概率 Brier 分数（参考）",
        "v4_ll_free": "对数似然：ℓ(θ_hat) >= ℓ(θ_true)",
        "v4_ll_stat": "平稳初始对数似然：ℓ_stat(θ_hat) >= ℓ_stat(θ_true)",
        "v4_mono": "EM 单调性：min_k (ℓ_k - ℓ_{k-1})",
        "info_lbl": "参考",
        "chart_ret_title": "模拟月度收益率（阴影为真实熊市）",
        "chart_prob_title": "估计熊市概率：平滑概率 vs. 滤波概率",
        "chart_zoom_ret": "局部放大收益率（第 {s}–{e} 月）",
        "chart_zoom_prob": "局部放大熊市概率（第 {s}–{e} 月）",
        "chart_month_axis": "月份 (t)",
        "chart_ret_axis": "月度收益率 (%)",
        "chart_prob_axis": "P(熊市)",
        "chart_true_bear_lbl": "真实熊市区间",
        "chart_smooth_lbl": "平滑概率 P(熊 | r_1:T)",
        "chart_filt_lbl": "滤波概率 P(熊 | r_1:t)",
        "chart_thresh_lbl": "阈值 0.50",
        "chart_mix_title": "收益率直方图与两状态混合正态拟合",
        "chart_density_axis": "概率密度",
        "chart_bull_comp": "估计牛市分量",
        "chart_bear_comp": "估计熊市分量",
        "chart_est_mix": "估计混合分布",
        "chart_true_mix": "真实混合分布",
        "chart_ll_title": "EM 对数似然收敛轨迹（最优起点）",
        "chart_iter_axis": "EM 迭代轮次",
        "chart_ll_axis": "对数似然值",
        "chart_em_ll_lbl": "EM 对数似然",
        "chart_true_ll_lbl": "真实参数对数似然",
        "chart_trans_title": "真实 vs. 估计马尔可夫概率对比",
        "chart_true_lbl": "真实值",
        "chart_est_lbl": "EM 估计值",
        "chart_step_title": "多步预测 P(牛市) 向平稳分布 π_0 的收敛",
        "chart_horizon_axis": "预测步数 k（月）",
        "chart_pbull_axis": "P(S_{t+k} = 牛市)",
        "chart_from_bull": "从牛市出发 (100%)",
        "chart_from_bear": "从熊市出发 (0%)",
        "chart_pi0_lbl": "平稳分布 π_0",
    },
}

assert set(TRANSLATIONS["en"].keys()) == set(
    TRANSLATIONS["zh"].keys()
), "Translation dictionaries must have identical key sets."


# ---------------------------------------------------------------------------
# Quantitative Core: Markov Chain, Simulation, Forward-Backward & EM
# ---------------------------------------------------------------------------
def build_transition_matrix(p00: float, p11: float) -> np.ndarray:
    """Construct the 2x2 row-stochastic transition matrix P."""
    return np.array([[p00, 1.0 - p00], [1.0 - p11, p11]], dtype=float)


def compute_stationary_distribution(p_mat: np.ndarray) -> tuple[np.ndarray, float, float]:
    """
    Compute the analytical stationary distribution pi satisfying pi = pi @ P
    and return (pi, max_identity_error, sum_error).
    """
    p01 = float(p_mat[0, 1])
    p10 = float(p_mat[1, 0])
    denom = p01 + p10
    if denom <= 1e-15:
        pi = np.array([0.5, 0.5], dtype=float)
    else:
        pi = np.array([p10 / denom, p01 / denom], dtype=float)
    res_err = float(np.max(np.abs(pi @ p_mat - pi)))
    sum_err = float(abs(float(np.sum(pi)) - 1.0))
    return pi, res_err, sum_err


def regime_separation_index(
    mu0: float, sigma0: float, mu1: float, sigma1: float
) -> float:
    """
    Symmetric Gaussian divergence index (combining mean separation and volatility ratio).
    Higher values indicate easier statistical separation between Bull and Bear regimes.
    """
    mean_term = abs(mu0 - mu1) / math.sqrt(0.5 * (sigma0 * sigma0 + sigma1 * sigma1))
    vol_ratio = max(sigma0, sigma1) / max(min(sigma0, sigma1), 1e-12)
    vol_term = math.log(vol_ratio)
    return float(math.sqrt(mean_term * mean_term + 2.0 * vol_term * vol_term))


def validate_inputs(
    n_periods: int,
    mu_bull_pct: float,
    sigma_bull_pct: float,
    mu_bear_pct: float,
    sigma_bear_pct: float,
    p00: float,
    p11: float,
    t: dict[str, str],
) -> tuple[bool, list[str]]:
    """Validate user inputs and return (is_valid, error_messages)."""
    errors: list[str] = []
    if n_periods < 60:
        errors.append(t["val_err_periods"].format(t=n_periods))
    if sigma_bull_pct < 0.2 or sigma_bear_pct < 0.2:
        errors.append(t["val_err_sigma"])
    if not (0.05 <= p00 <= 0.995 and 0.05 <= p11 <= 0.995):
        errors.append(t["val_err_prob"])
    if mu_bull_pct <= mu_bear_pct:
        errors.append(t["val_err_order"].format(mu_b=mu_bull_pct, mu_r=mu_bear_pct))
    return (len(errors) == 0), errors


def simulate_markov_switching(
    n_periods: int,
    mu_bull: float,
    sigma_bull: float,
    mu_bear: float,
    sigma_bear: float,
    p00: float,
    p11: float,
    seed: int = SEED,
) -> dict[str, Any]:
    """Simulate two-state Bull (0) / Bear (1) Markov chain and Gaussian emissions."""
    rng = np.random.default_rng(seed)
    p_mat = build_transition_matrix(p00, p11)
    pi_true, pi_res_err, pi_sum_err = compute_stationary_distribution(p_mat)

    states = np.zeros(n_periods, dtype=int)
    u_draws = rng.random(n_periods)
    states[0] = 1 if u_draws[0] >= pi_true[0] else 0

    for idx in range(1, n_periods):
        prev = states[idx - 1]
        stay_prob = p00 if prev == 0 else p11
        states[idx] = prev if u_draws[idx] < stay_prob else (1 - prev)

    mus = np.array([mu_bull, mu_bear], dtype=float)
    sigmas = np.array([sigma_bull, sigma_bear], dtype=float)
    z = rng.standard_normal(n_periods)
    returns = mus[states] + sigmas[states] * z

    return {
        "periods": np.arange(1, n_periods + 1, dtype=int),
        "states": states,
        "returns": returns,
        "mus_true": mus,
        "sigmas_true": sigmas,
        "p_true": p_mat,
        "pi_true": pi_true,
        "pi_true_res_err": pi_res_err,
        "pi_true_sum_err": pi_sum_err,
    }


def forward_backward_2state(
    returns: np.ndarray,
    mus: np.ndarray,
    sigmas: np.ndarray,
    p_mat: np.ndarray,
    pi_init: np.ndarray,
) -> dict[str, Any]:
    """
    Numerically stable scaled forward-backward (Hamilton filter + Kim smoother)
    for a two-state Gaussian HMM in pure NumPy + Python math.
    """
    n_obs = len(returns)
    mu0, mu1 = float(mus[0]), float(mus[1])
    s0, s1 = max(float(sigmas[0]), 1e-6), max(float(sigmas[1]), 1e-6)
    p00, p01 = float(p_mat[0, 0]), float(p_mat[0, 1])
    p10, p11 = float(p_mat[1, 0]), float(p_mat[1, 1])
    pi0, pi1 = float(pi_init[0]), float(pi_init[1])

    half_log_2pi = 0.5 * math.log(2.0 * math.pi)
    log_b0 = -half_log_2pi - math.log(s0) - 0.5 * ((returns - mu0) / s0) ** 2
    log_b1 = -half_log_2pi - math.log(s1) - 0.5 * ((returns - mu1) / s1) ** 2
    m_vec = np.maximum(log_b0, log_b1)
    b0_arr = np.exp(log_b0 - m_vec)
    b1_arr = np.exp(log_b1 - m_vec)

    # Scalar lists keep the O(T) recursion ~10x faster than slicing tiny NumPy arrays
    b0 = b0_arr.tolist()
    b1 = b1_arr.tolist()

    a0 = [0.0] * n_obs
    a1 = [0.0] * n_obs
    c_scale = [1.0] * n_obs

    # Forward pass (Hamilton filter)
    u0 = pi0 * b0[0]
    u1 = pi1 * b1[0]
    c0 = u0 + u1
    if c0 <= 1e-300:
        c0 = 1e-300
        a0[0], a1[0] = 0.5, 0.5
    else:
        a0[0], a1[0] = u0 / c0, u1 / c0
    c_scale[0] = c0

    for t_idx in range(1, n_obs):
        prev0 = a0[t_idx - 1]
        prev1 = a1[t_idx - 1]
        pred0 = prev0 * p00 + prev1 * p10
        pred1 = prev0 * p01 + prev1 * p11
        u0 = pred0 * b0[t_idx]
        u1 = pred1 * b1[t_idx]
        ct = u0 + u1
        if ct <= 1e-300:
            ct = 1e-300
            a0[t_idx], a1[t_idx] = 0.5, 0.5
        else:
            a0[t_idx], a1[t_idx] = u0 / ct, u1 / ct
        c_scale[t_idx] = ct

    # Backward pass (scaled)
    bt0 = [1.0] * n_obs
    bt1 = [1.0] * n_obs
    for t_idx in range(n_obs - 2, -1, -1):
        inv_c = 1.0 / c_scale[t_idx + 1]
        v0 = b0[t_idx + 1] * bt0[t_idx + 1]
        v1 = b1[t_idx + 1] * bt1[t_idx + 1]
        bt0[t_idx] = (p00 * v0 + p01 * v1) * inv_c
        bt1[t_idx] = (p10 * v0 + p11 * v1) * inv_c

    a0_arr = np.asarray(a0, dtype=float)
    a1_arr = np.asarray(a1, dtype=float)
    bt0_arr = np.asarray(bt0, dtype=float)
    bt1_arr = np.asarray(bt1, dtype=float)
    c_arr = np.asarray(c_scale, dtype=float)

    log_likelihood = float(np.sum(np.log(c_arr) + m_vec))

    # Smoothed marginal probabilities gamma_t(k) = P(S_t = k | r_1:T)
    g0 = a0_arr * bt0_arr
    g1 = a1_arr * bt1_arr
    g_sum = np.maximum(g0 + g1, 1e-300)
    g0 = g0 / g_sum
    g1 = g1 / g_sum

    # Expected transition counts sum_t xi_t(i, j)
    inv_c_next = 1.0 / c_arr[1:]
    v0_next = b0_arr[1:] * bt0_arr[1:]
    v1_next = b1_arr[1:] * bt1_arr[1:]
    xi00 = float(np.sum(a0_arr[:-1] * p00 * v0_next * inv_c_next))
    xi01 = float(np.sum(a0_arr[:-1] * p01 * v1_next * inv_c_next))
    xi10 = float(np.sum(a1_arr[:-1] * p10 * v0_next * inv_c_next))
    xi11 = float(np.sum(a1_arr[:-1] * p11 * v1_next * inv_c_next))

    filtered = np.column_stack([a0_arr, a1_arr])
    smoothed = np.column_stack([g0, g1])
    xi_sum = np.array([[xi00, xi01], [xi10, xi11]], dtype=float)

    return {
        "log_likelihood": log_likelihood,
        "filtered": filtered,
        "smoothed": smoothed,
        "xi_sum": xi_sum,
    }


def viterbi_2state(
    returns: np.ndarray,
    mus: np.ndarray,
    sigmas: np.ndarray,
    p_mat: np.ndarray,
    pi_init: np.ndarray,
) -> np.ndarray:
    """Compute the globally most likely state path (MAP) via log-space Viterbi."""
    n_obs = len(returns)
    half_log_2pi = 0.5 * math.log(2.0 * math.pi)
    s0, s1 = max(float(sigmas[0]), 1e-6), max(float(sigmas[1]), 1e-6)

    lb0 = (-half_log_2pi - math.log(s0) - 0.5 * ((returns - float(mus[0])) / s0) ** 2).tolist()
    lb1 = (-half_log_2pi - math.log(s1) - 0.5 * ((returns - float(mus[1])) / s1) ** 2).tolist()

    lp00 = math.log(max(float(p_mat[0, 0]), 1e-300))
    lp01 = math.log(max(float(p_mat[0, 1]), 1e-300))
    lp10 = math.log(max(float(p_mat[1, 0]), 1e-300))
    lp11 = math.log(max(float(p_mat[1, 1]), 1e-300))

    d0 = math.log(max(float(pi_init[0]), 1e-300)) + lb0[0]
    d1 = math.log(max(float(pi_init[1]), 1e-300)) + lb1[0]

    psi0 = [0] * n_obs
    psi1 = [0] * n_obs

    for t_idx in range(1, n_obs):
        cand00 = d0 + lp00
        cand10 = d1 + lp10
        if cand00 >= cand10:
            new_d0 = cand00 + lb0[t_idx]
            psi0[t_idx] = 0
        else:
            new_d0 = cand10 + lb0[t_idx]
            psi0[t_idx] = 1

        cand01 = d0 + lp01
        cand11 = d1 + lp11
        if cand01 >= cand11:
            new_d1 = cand01 + lb1[t_idx]
            psi1[t_idx] = 0
        else:
            new_d1 = cand11 + lb1[t_idx]
            psi1[t_idx] = 1

        d0, d1 = new_d0, new_d1

    path = np.zeros(n_obs, dtype=int)
    path[n_obs - 1] = 0 if d0 >= d1 else 1
    for t_idx in range(n_obs - 2, -1, -1):
        nxt = path[t_idx + 1]
        path[t_idx] = psi0[t_idx + 1] if nxt == 0 else psi1[t_idx + 1]
    return path


def _run_single_em(
    returns: np.ndarray,
    init_mus: np.ndarray,
    init_sigmas: np.ndarray,
    init_p: np.ndarray,
    init_pi: np.ndarray,
    max_iter: int,
    tol: float,
) -> dict[str, Any]:
    """Run Baum-Welch EM from a single starting parameter set."""
    mus = init_mus.astype(float).copy()
    sigmas = np.maximum(init_sigmas.astype(float).copy(), 1e-4)
    p_mat = init_p.astype(float).copy()
    pi_init = init_pi.astype(float).copy()

    ll_history: list[float] = []
    converged = False
    fb = forward_backward_2state(returns, mus, sigmas, p_mat, pi_init)
    ll_history.append(fb["log_likelihood"])

    for _ in range(max_iter):
        gamma = fb["smoothed"]
        xi_sum = fb["xi_sum"]

        # M-step: initial state distribution
        pi_new = np.maximum(gamma[0], 1e-12)
        pi_new = pi_new / float(np.sum(pi_new))

        # M-step: transition matrix
        row_sums = np.maximum(np.sum(xi_sum, axis=1, keepdims=True), 1e-300)
        p_new = xi_sum / row_sums
        p_new = np.clip(p_new, 1e-9, 1.0 - 1e-9)
        p_new = p_new / np.sum(p_new, axis=1, keepdims=True)

        # M-step: state means & standard deviations
        weights = np.maximum(np.sum(gamma, axis=0), 1e-12)
        mu_new = (gamma.T @ returns) / weights
        diff_sq = (returns[:, np.newaxis] - mu_new[np.newaxis, :]) ** 2
        var_new = np.sum(gamma * diff_sq, axis=0) / weights
        sigma_new = np.sqrt(np.maximum(var_new, 1e-10))

        fb_next = forward_backward_2state(returns, mu_new, sigma_new, p_new, pi_new)
        ll_next = fb_next["log_likelihood"]
        ll_diff = ll_next - ll_history[-1]

        mus, sigmas, p_mat, pi_init = mu_new, sigma_new, p_new, pi_new
        fb = fb_next
        ll_history.append(ll_next)

        if abs(ll_diff) < tol:
            converged = True
            break

    # Canonical state ordering: State 0 (Bull) has higher mean (tie-break: lower sigma)
    if (mus[0] < mus[1]) or (abs(mus[0] - mus[1]) < 1e-10 and sigmas[0] > sigmas[1]):
        perm = [1, 0]
        mus = mus[perm]
        sigmas = sigmas[perm]
        p_mat = p_mat[np.ix_(perm, perm)]
        pi_init = pi_init[perm]
        fb = forward_backward_2state(returns, mus, sigmas, p_mat, pi_init)

    pi_stat, pi_res_err, pi_sum_err = compute_stationary_distribution(p_mat)
    ll_diffs = np.diff(np.asarray(ll_history, dtype=float))
    min_step = float(np.min(ll_diffs)) if len(ll_diffs) > 0 else 0.0

    return {
        "mus": mus,
        "sigmas": sigmas,
        "p_mat": p_mat,
        "pi_init": pi_init,
        "pi_stat": pi_stat,
        "pi_res_err": pi_res_err,
        "pi_sum_err": pi_sum_err,
        "log_likelihood": fb["log_likelihood"],
        "filtered": fb["filtered"],
        "smoothed": fb["smoothed"],
        "ll_history": ll_history,
        "iterations": len(ll_history) - 1,
        "converged": converged,
        "min_step": min_step,
    }


def fit_em_multistart(
    returns: np.ndarray,
    max_iter: int = 250,
    tol: float = 1e-7,
    seed: int = SEED,
) -> dict[str, Any]:
    """
    Fit two-state Markov-switching model using deterministic multi-start EM (seed 42).
    Uses data-driven heuristics plus deterministic random perturbations; never peeks at true labels.
    """
    rng = np.random.default_rng(seed)
    n_obs = len(returns)
    r_std = max(float(np.std(returns)), 1e-4)
    r_mean = float(np.mean(returns))

    candidates: list[tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []

    # Start 1: Median / Quantile split
    med = float(np.median(returns))
    hi = returns[returns >= med]
    lo = returns[returns < med]
    candidates.append(
        (
            "quantile",
            np.array([float(np.mean(hi)), float(np.mean(lo))], dtype=float),
            np.array(
                [max(float(np.std(hi)), 0.25 * r_std), max(float(np.std(lo)), 0.5 * r_std)],
                dtype=float,
            ),
            build_transition_matrix(0.92, 0.88),
            np.array([0.65, 0.35], dtype=float),
        )
    )

    # Start 2: Rolling volatility split (strong for volatility-driven regimes)
    win = min(12, max(4, n_obs // 20))
    sq_dev = (returns - r_mean) ** 2
    kernel = np.ones(win, dtype=float) / win
    roll_var = np.convolve(sq_dev, kernel, mode="same")
    vol_cut = float(np.quantile(roll_var, 0.65))
    calm = returns[roll_var <= vol_cut]
    turb = returns[roll_var > vol_cut]
    if len(calm) >= 5 and len(turb) >= 5:
        candidates.append(
            (
                "rollvol",
                np.array([float(np.mean(calm)), float(np.mean(turb))], dtype=float),
                np.array(
                    [max(float(np.std(calm)), 0.2 * r_std), max(float(np.std(turb)), 0.5 * r_std)],
                    dtype=float,
                ),
                build_transition_matrix(0.95, 0.90),
                np.array([0.70, 0.30], dtype=float),
            )
        )

    # Start 3: Upper / lower tertile split
    q33, q67 = float(np.quantile(returns, 0.33)), float(np.quantile(returns, 0.67))
    top = returns[returns >= q67]
    bot = returns[returns <= q33]
    candidates.append(
        (
            "tertile",
            np.array([float(np.mean(top)), float(np.mean(bot))], dtype=float),
            np.array(
                [max(float(np.std(top)), 0.25 * r_std), max(float(np.std(bot)), 0.6 * r_std)],
                dtype=float,
            ),
            build_transition_matrix(0.94, 0.86),
            np.array([0.60, 0.40], dtype=float),
        )
    )

    # Starts 4..6: Deterministic seed-42 random starts
    for r_idx in range(1, 4):
        mu_hi = r_mean + float(rng.uniform(0.15, 0.75)) * r_std
        mu_lo = r_mean - float(rng.uniform(0.25, 1.00)) * r_std
        sig_hi = float(rng.uniform(0.35, 0.85)) * r_std
        sig_lo = float(rng.uniform(1.05, 1.85)) * r_std
        p00_i = float(rng.uniform(0.82, 0.97))
        p11_i = float(rng.uniform(0.78, 0.95))
        candidates.append(
            (
                f"rand_{r_idx}",
                np.array([mu_hi, mu_lo], dtype=float),
                np.array([sig_hi, sig_lo], dtype=float),
                build_transition_matrix(p00_i, p11_i),
                np.array([0.60, 0.40], dtype=float),
            )
        )

    all_runs: list[dict[str, Any]] = []
    best_run: dict[str, Any] = {}
    best_idx = 0
    best_ll = -float("inf")

    for idx_c, (name, m_init, s_init, p_init, pi_i) in enumerate(candidates):
        res = _run_single_em(returns, m_init, s_init, p_init, pi_i, max_iter=max_iter, tol=tol)
        res["start_name"] = name
        all_runs.append(res)
        if res["log_likelihood"] > best_ll:
            best_ll = res["log_likelihood"]
            best_run = res
            best_idx = idx_c

    best_run["all_runs"] = all_runs
    best_run["best_idx"] = best_idx
    best_run["viterbi"] = viterbi_2state(
        returns, best_run["mus"], best_run["sigmas"], best_run["p_mat"], best_run["pi_init"]
    )
    return best_run


def evaluate_classification(
    true_states: np.ndarray,
    pred_states: np.ndarray,
    prob_bear: np.ndarray,
) -> dict[str, Any]:
    """Compute confusion matrix, accuracy, recall, precision, F1, and Brier score."""
    tp = int(np.sum((true_states == 1) & (pred_states == 1)))
    tn = int(np.sum((true_states == 0) & (pred_states == 0)))
    fp = int(np.sum((true_states == 0) & (pred_states == 1)))
    fn = int(np.sum((true_states == 1) & (pred_states == 0)))
    total = len(true_states)

    accuracy = (tp + tn) / total if total > 0 else 0.0
    bull_recall = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    bear_recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    bear_prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    bear_f1 = (
        2.0 * bear_prec * bear_recall / (bear_prec + bear_recall)
        if (bear_prec + bear_recall) > 0
        else 0.0
    )
    brier = float(np.mean((prob_bear - true_states.astype(float)) ** 2))

    return {
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "accuracy": accuracy,
        "bull_recall": bull_recall,
        "bear_recall": bear_recall,
        "bear_prec": bear_prec,
        "bear_f1": bear_f1,
        "brier": brier,
    }


# ---------------------------------------------------------------------------
# UI & Matplotlib Formatting Helpers
# ---------------------------------------------------------------------------
def configure_matplotlib_fonts(lang: str) -> dict[str, str]:
    """Configure clean matplotlib fonts with automatic CJK detection and fallback."""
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
    """Render a Markdown table without pandas."""
    align_map = {"l": ":---", "r": "---:", "c": ":---:"}
    sep = [align_map.get(a, "---") for a in alignments]
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(sep) + " |"]
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def _shade_bear_spans(
    ax: plt.Axes,
    periods: np.ndarray,
    states: np.ndarray,
    label: str,
) -> None:
    """Shade contiguous true Bear intervals cleanly with a single legend entry."""
    in_bear = False
    start_x = 0.0
    labeled = False
    for idx, st_val in enumerate(states):
        x_val = float(periods[idx])
        if st_val == 1 and not in_bear:
            start_x = x_val - 0.5
            in_bear = True
        elif st_val == 0 and in_bear:
            end_x = float(periods[idx - 1]) + 0.5
            ax.axvspan(
                start_x,
                end_x,
                color="#E45756",
                alpha=0.18,
                label=None if labeled else label,
            )
            labeled = True
            in_bear = False
    if in_bear:
        ax.axvspan(
            start_x,
            float(periods[-1]) + 0.5,
            color="#E45756",
            alpha=0.18,
            label=None if labeled else label,
        )


# ---------------------------------------------------------------------------
# Matplotlib Charts
# ---------------------------------------------------------------------------
def plot_regimes_and_probs(
    periods: np.ndarray,
    returns: np.ndarray,
    true_states: np.ndarray,
    smoothed_bear: np.ndarray,
    filtered_bear: np.ndarray,
    ct: dict[str, str],
    ret_title: str,
    prob_title: str,
) -> plt.Figure:
    """Two-panel chart: returns with true Bear shading + smoothed/filtered Bear probabilities."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10.6, 5.8), sharex=True)

    _shade_bear_spans(ax1, periods, true_states, ct["chart_true_bear_lbl"])
    ax1.plot(periods, returns * 100.0, color="#2B4C7E", lw=0.95)
    ax1.axhline(0.0, color="#555555", lw=0.8, ls="--")
    ax1.set_ylabel(ct["chart_ret_axis"], fontsize=9.5)
    ax1.set_title(ret_title, fontsize=11, fontweight="bold")
    ax1.legend(loc="upper right", frameon=False, fontsize=8.8)
    ax1.grid(alpha=0.25)

    _shade_bear_spans(ax2, periods, true_states, ct["chart_true_bear_lbl"])
    ax2.plot(
        periods,
        filtered_bear,
        color="#F58518",
        lw=1.1,
        ls="--",
        alpha=0.85,
        label=ct["chart_filt_lbl"],
    )
    ax2.plot(
        periods,
        smoothed_bear,
        color="#111111",
        lw=1.6,
        label=ct["chart_smooth_lbl"],
    )
    ax2.axhline(0.5, color="#4C78A8", lw=0.9, ls=":", label=ct["chart_thresh_lbl"])
    ax2.set_ylim(-0.04, 1.04)
    ax2.set_xlabel(ct["chart_month_axis"], fontsize=9.5)
    ax2.set_ylabel(ct["chart_prob_axis"], fontsize=9.5)
    ax2.set_title(prob_title, fontsize=11, fontweight="bold")
    ax2.legend(loc="upper right", ncol=2, frameon=False, fontsize=8.5)
    ax2.grid(alpha=0.25)

    fig.tight_layout()
    return fig


def plot_mixture_and_convergence(
    returns: np.ndarray,
    sim: dict[str, Any],
    em: dict[str, Any],
    ll_true: float,
    ct: dict[str, str],
) -> plt.Figure:
    """Side-by-side return mixture fit and EM log-likelihood convergence curve."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.1))

    ret_pct = returns * 100.0
    xs = np.linspace(float(np.min(ret_pct)) - 1.0, float(np.max(ret_pct)) + 1.0, 320)

    def norm_pdf(x_arr: np.ndarray, m: float, s: float) -> np.ndarray:
        return (1.0 / (s * math.sqrt(2.0 * math.pi))) * np.exp(-0.5 * ((x_arr - m) / s) ** 2)

    est_m = em["mus"] * 100.0
    est_s = em["sigmas"] * 100.0
    est_pi = em["pi_stat"]
    true_m = sim["mus_true"] * 100.0
    true_s = sim["sigmas_true"] * 100.0
    true_pi = sim["pi_true"]

    pdf_bull = est_pi[0] * norm_pdf(xs, float(est_m[0]), float(est_s[0]))
    pdf_bear = est_pi[1] * norm_pdf(xs, float(est_m[1]), float(est_s[1]))
    pdf_est_mix = pdf_bull + pdf_bear
    pdf_true_mix = true_pi[0] * norm_pdf(xs, float(true_m[0]), float(true_s[0])) + true_pi[
        1
    ] * norm_pdf(xs, float(true_m[1]), float(true_s[1]))

    bins = min(40, max(18, int(math.sqrt(len(ret_pct)) * 1.4)))
    ax1.hist(ret_pct, bins=bins, density=True, color="#D3DCE6", edgecolor="#FFFFFF", alpha=0.9)
    ax1.plot(xs, pdf_bull, color="#54A24B", lw=1.6, ls="--", label=ct["chart_bull_comp"])
    ax1.plot(xs, pdf_bear, color="#E45756", lw=1.6, ls="--", label=ct["chart_bear_comp"])
    ax1.plot(xs, pdf_est_mix, color="#111111", lw=2.0, label=ct["chart_est_mix"])
    ax1.plot(xs, pdf_true_mix, color="#4C78A8", lw=1.4, ls=":", label=ct["chart_true_mix"])
    ax1.set_xlabel(ct["chart_ret_axis"], fontsize=9.5)
    ax1.set_ylabel(ct["chart_density_axis"], fontsize=9.5)
    ax1.set_title(ct["chart_mix_title"], fontsize=10.8, fontweight="bold")
    ax1.legend(frameon=False, fontsize=8.3)
    ax1.grid(alpha=0.25)

    iters = np.arange(len(em["ll_history"]), dtype=int)
    ax2.plot(iters, em["ll_history"], color="#4C78A8", lw=2.0, label=ct["chart_em_ll_lbl"])
    ax2.axhline(ll_true, color="#E45756", lw=1.5, ls="--", label=ct["chart_true_ll_lbl"])
    ax2.set_xlabel(ct["chart_iter_axis"], fontsize=9.5)
    ax2.set_ylabel(ct["chart_ll_axis"], fontsize=9.5)
    ax2.set_title(ct["chart_ll_title"], fontsize=10.8, fontweight="bold")
    ax2.legend(frameon=False, fontsize=8.8)
    ax2.grid(alpha=0.25)

    fig.tight_layout()
    return fig


def plot_markov_dynamics(
    sim: dict[str, Any],
    em: dict[str, Any],
    ct: dict[str, str],
) -> plt.Figure:
    """Transition probability comparison and multi-step convergence P^k to stationary pi_0."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.1))

    # Left: grouped bars for p00, p01, p10, p11, pi0, pi1
    labels = ["p00", "p01", "p10", "p11", "π0", "π1"]
    true_vals = [
        sim["p_true"][0, 0],
        sim["p_true"][0, 1],
        sim["p_true"][1, 0],
        sim["p_true"][1, 1],
        sim["pi_true"][0],
        sim["pi_true"][1],
    ]
    est_vals = [
        em["p_mat"][0, 0],
        em["p_mat"][0, 1],
        em["p_mat"][1, 0],
        em["p_mat"][1, 1],
        em["pi_stat"][0],
        em["pi_stat"][1],
    ]
    idx = np.arange(len(labels))
    width = 0.35
    ax1.bar(idx - width / 2, true_vals, width, color="#4C78A8", label=ct["chart_true_lbl"])
    ax1.bar(idx + width / 2, est_vals, width, color="#F58518", label=ct["chart_est_lbl"])
    ax1.set_xticks(idx)
    ax1.set_xticklabels(labels, fontsize=9.5)
    ax1.set_ylim(0.0, 1.08)
    ax1.set_ylabel("Probability", fontsize=9.5)
    ax1.set_title(ct["chart_trans_title"], fontsize=10.8, fontweight="bold")
    ax1.legend(frameon=False, fontsize=8.8)
    ax1.grid(axis="y", alpha=0.25)

    # Right: k-step state probability convergence using estimated P_hat
    horizons = np.arange(0, 61, dtype=int)
    p_hat = em["p_mat"]
    v_bull = np.array([1.0, 0.0], dtype=float)
    v_bear = np.array([0.0, 1.0], dtype=float)
    pb_from_bull = np.zeros(len(horizons), dtype=float)
    pb_from_bear = np.zeros(len(horizons), dtype=float)

    for k in horizons:
        pb_from_bull[k] = v_bull[0]
        pb_from_bear[k] = v_bear[0]
        v_bull = v_bull @ p_hat
        v_bear = v_bear @ p_hat

    ax2.plot(horizons, pb_from_bull, color="#54A24B", lw=2.0, label=ct["chart_from_bull"])
    ax2.plot(horizons, pb_from_bear, color="#E45756", lw=2.0, label=ct["chart_from_bear"])
    ax2.axhline(
        float(em["pi_stat"][0]),
        color="#222222",
        lw=1.3,
        ls="--",
        label=f"{ct['chart_pi0_lbl']} = {em['pi_stat'][0]:.3f}",
    )
    ax2.set_ylim(-0.04, 1.04)
    ax2.set_xlabel(ct["chart_horizon_axis"], fontsize=9.5)
    ax2.set_ylabel(ct["chart_pbull_axis"], fontsize=9.5)
    ax2.set_title(ct["chart_step_title"], fontsize=10.8, fontweight="bold")
    ax2.legend(frameon=False, fontsize=8.6)
    ax2.grid(alpha=0.25)

    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Session State Management
# ---------------------------------------------------------------------------
def init_session_state() -> None:
    """Initialize sidebar widget keys once with sensible defaults."""
    if "lang" not in st.session_state:
        st.session_state["lang"] = "en"
    if "preset_key" not in st.session_state:
        st.session_state["preset_key"] = "classic"

    for k, v in PRESETS["classic"].items():
        if k not in st.session_state:
            st.session_state[k] = v
    for k, v in DEFAULT_SOLVER.items():
        if k not in st.session_state:
            st.session_state[k] = v


def apply_selected_preset() -> None:
    """Apply scenario preset parameters when dropdown changes."""
    chosen = st.session_state["preset_key"]
    if chosen in PRESETS:
        for k, v in PRESETS[chosen].items():
            st.session_state[k] = v


def reset_solver_defaults() -> None:
    """Restore EM solver and verification tolerance defaults."""
    for k, v in DEFAULT_SOLVER.items():
        st.session_state[k] = v


def format_start_label(raw_name: str, t: dict[str, str]) -> str:
    """Translate internal multi-start candidate name into localized label."""
    if raw_name == "quantile":
        return t["start_quantile"]
    if raw_name == "rollvol":
        return t["start_rollvol"]
    if raw_name == "tertile":
        return t["start_tertile"]
    if raw_name.startswith("rand_"):
        return t["start_rand"].format(idx=raw_name.split("_")[1])
    return raw_name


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
            "classic": t["preset_classic"],
            "persistent": t["preset_persistent"],
            "vol_driven": t["preset_vol_driven"],
            "overlapping": t["preset_overlapping"],
        }
        st.selectbox(
            t["preset_label"],
            options=list(PRESETS.keys()),
            format_func=lambda k: preset_labels[k],
            key="preset_key",
            on_change=apply_selected_preset,
        )

        st.subheader(t["dgp_section"])
        st.slider(t["n_periods_label"], min_value=120, max_value=2400, step=40, key="n_periods")
        st.slider(t["mu_bull_label"], min_value=-2.0, max_value=5.0, step=0.1, key="mu_bull")
        st.slider(t["sigma_bull_label"], min_value=0.4, max_value=8.0, step=0.1, key="sigma_bull")
        st.slider(t["p00_label"], min_value=0.50, max_value=0.99, step=0.01, key="p00")
        st.slider(t["mu_bear_label"], min_value=-6.0, max_value=3.0, step=0.1, key="mu_bear")
        st.slider(t["sigma_bear_label"], min_value=0.4, max_value=12.0, step=0.1, key="sigma_bear")
        st.slider(t["p11_label"], min_value=0.50, max_value=0.99, step=0.01, key="p11")

        with st.expander(t["solver_expander"], expanded=False):
            st.slider(t["max_iter_label"], min_value=50, max_value=500, step=25, key="max_iter")
            st.slider(t["tol_exp_label"], min_value=5, max_value=9, step=1, key="tol_exp")
            st.slider(t["trans_tol_label"], min_value=0.02, max_value=0.15, step=0.01, key="trans_tol")
            st.button(t["reset_solver_btn"], on_click=reset_solver_defaults)

    # Header & Plain-Language Guide
    st.title(t["app_title"])
    st.markdown(t["app_subtitle"])

    with st.expander(t["guide_expander"], expanded=False):
        st.markdown(t["guide_body"])
        st.latex(
            r"r_t \mid (S_t = k) \sim \mathcal{N}(\mu_k, \sigma_k^2), \qquad "
            r"P = \begin{pmatrix} p_{00} & 1-p_{00} \\ 1-p_{11} & p_{11} \end{pmatrix}, \qquad "
            r"\pi P = \pi"
        )

    # Extract & Validate Inputs
    n_periods = int(st.session_state["n_periods"])
    mu_bull_pct = float(st.session_state["mu_bull"])
    sigma_bull_pct = float(st.session_state["sigma_bull"])
    mu_bear_pct = float(st.session_state["mu_bear"])
    sigma_bear_pct = float(st.session_state["sigma_bear"])
    p00 = float(st.session_state["p00"])
    p11 = float(st.session_state["p11"])
    max_iter = int(st.session_state["max_iter"])
    tol = 10.0 ** (-int(st.session_state["tol_exp"]))
    trans_tol = float(st.session_state["trans_tol"])

    is_valid, val_errors = validate_inputs(
        n_periods=n_periods,
        mu_bull_pct=mu_bull_pct,
        sigma_bull_pct=sigma_bull_pct,
        mu_bear_pct=mu_bear_pct,
        sigma_bear_pct=sigma_bear_pct,
        p00=p00,
        p11=p11,
        t=t,
    )
    if not is_valid:
        st.error(f"**{t['val_error_header']}**\n\n" + "\n".join(f"- {e}" for e in val_errors))
        return

    # Simulate Two-State Markov-Switching Returns (Seed 42)
    sim = simulate_markov_switching(
        n_periods=n_periods,
        mu_bull=mu_bull_pct / 100.0,
        sigma_bull=sigma_bull_pct / 100.0,
        mu_bear=mu_bear_pct / 100.0,
        sigma_bear=sigma_bear_pct / 100.0,
        p00=p00,
        p11=p11,
        seed=SEED,
    )

    n_bull_sim = int(np.sum(sim["states"] == 0))
    n_bear_sim = int(np.sum(sim["states"] == 1))
    if n_bull_sim < 5 or n_bear_sim < 5:
        st.error(
            t["val_err_single_state"].format(
                counts=f"Bull={n_bull_sim}, Bear={n_bear_sim}"
            )
        )
        return

    # Fit Pure-NumPy EM & Evaluate Log-Likelihood at True Parameters
    em = fit_em_multistart(sim["returns"], max_iter=max_iter, tol=tol, seed=SEED)
    fb_true = forward_backward_2state(
        sim["returns"],
        sim["mus_true"],
        sim["sigmas_true"],
        sim["p_true"],
        sim["pi_true"],
    )
    ll_true = fb_true["log_likelihood"]

    fb_est_stat = forward_backward_2state(
        sim["returns"],
        em["mus"],
        em["sigmas"],
        em["p_mat"],
        em["pi_stat"],
    )
    ll_est_stat = fb_est_stat["log_likelihood"]

    # Classification Diagnostics
    smoothed_bear = em["smoothed"][:, 1]
    filtered_bear = em["filtered"][:, 1]
    pred_smooth = (smoothed_bear >= 0.5).astype(int)
    pred_filt = (filtered_bear >= 0.5).astype(int)
    pred_vit = em["viterbi"]

    cls_smooth = evaluate_classification(sim["states"], pred_smooth, smoothed_bear)
    cls_filt = evaluate_classification(sim["states"], pred_filt, filtered_bear)
    cls_vit = evaluate_classification(sim["states"], pred_vit, pred_vit.astype(float))

    # Top KPI Strip
    p00_est = float(em["p_mat"][0, 0])
    p11_est = float(em["p_mat"][1, 1])
    ll_gain = em["log_likelihood"] - ll_true

    k1, k2, k3, k4 = st.columns(4)
    k1.metric(
        t["kpi_acc"],
        f"{cls_smooth['accuracy'] * 100.0:.2f}%",
        t["kpi_acc_delta"].format(filt=cls_filt["accuracy"] * 100.0),
    )
    k2.metric(
        t["kpi_p00"],
        f"{p00_est:.4f}",
        t["kpi_p00_delta"].format(true=p00, err=p00_est - p00),
    )
    k3.metric(
        t["kpi_p11"],
        f"{p11_est:.4f}",
        t["kpi_p11_delta"].format(true=p11, err=p11_est - p11),
    )
    k4.metric(
        t["kpi_ll"],
        f"{ll_gain:+.3f}",
        t["kpi_ll_delta"].format(est=em["log_likelihood"], true=ll_true),
    )

    tab1, tab2, tab3, tab4 = st.tabs(
        [t["tab_states"], t["tab_em"], t["tab_markov"], t["tab_verify"]]
    )

    # -----------------------------------------------------------------------
    # TAB 1: Simulated Regimes & Smoothed Probabilities
    # -----------------------------------------------------------------------
    with tab1:
        st.markdown(t["states_intro"])

        st.subheader(t["states_full_title"])
        fig_full = plot_regimes_and_probs(
            sim["periods"],
            sim["returns"],
            sim["states"],
            smoothed_bear,
            filtered_bear,
            ct,
            ct["chart_ret_title"],
            ct["chart_prob_title"],
        )
        st.pyplot(fig_full)
        plt.close(fig_full)

        st.subheader(t["states_metrics_title"])
        cls_headers = [t["col_metric"], t["col_smoothed"], t["col_filtered"], t["col_viterbi"]]
        cls_rows = [
            [
                t["m_accuracy"],
                f"{cls_smooth['accuracy'] * 100.0:.2f}%",
                f"{cls_filt['accuracy'] * 100.0:.2f}%",
                f"{cls_vit['accuracy'] * 100.0:.2f}%",
            ],
            [
                t["m_bull_recall"],
                f"{cls_smooth['bull_recall'] * 100.0:.2f}%",
                f"{cls_filt['bull_recall'] * 100.0:.2f}%",
                f"{cls_vit['bull_recall'] * 100.0:.2f}%",
            ],
            [
                t["m_bear_recall"],
                f"{cls_smooth['bear_recall'] * 100.0:.2f}%",
                f"{cls_filt['bear_recall'] * 100.0:.2f}%",
                f"{cls_vit['bear_recall'] * 100.0:.2f}%",
            ],
            [
                t["m_bear_prec"],
                f"{cls_smooth['bear_prec'] * 100.0:.2f}%",
                f"{cls_filt['bear_prec'] * 100.0:.2f}%",
                f"{cls_vit['bear_prec'] * 100.0:.2f}%",
            ],
            [
                t["m_bear_f1"],
                f"{cls_smooth['bear_f1'] * 100.0:.2f}%",
                f"{cls_filt['bear_f1'] * 100.0:.2f}%",
                f"{cls_vit['bear_f1'] * 100.0:.2f}%",
            ],
            [
                t["m_brier"],
                f"{cls_smooth['brier']:.4f}",
                f"{cls_filt['brier']:.4f}",
                "—",
            ],
        ]
        st.markdown(build_markdown_table(cls_headers, cls_rows, ["l", "r", "r", "r"]))

        st.markdown(f"**{t['cm_title']}**")
        cm_headers = [t["cm_col_actual"], t["cm_pred_bull"], t["cm_pred_bear"], t["cm_row_total"]]
        cm_rows = [
            [
                t["cm_true_bull"],
                str(cls_smooth["tn"]),
                str(cls_smooth["fp"]),
                str(cls_smooth["tn"] + cls_smooth["fp"]),
            ],
            [
                t["cm_true_bear"],
                str(cls_smooth["fn"]),
                str(cls_smooth["tp"]),
                str(cls_smooth["fn"] + cls_smooth["tp"]),
            ],
        ]
        st.markdown(build_markdown_table(cm_headers, cm_rows, ["l", "r", "r", "r"]))

        st.subheader(t["states_zoom_title"])
        zoom_len = min(120, n_periods)
        max_start = max(1, n_periods - zoom_len + 1)
        if max_start > 1:
            zoom_start = st.slider(
                t["states_zoom_slider"],
                min_value=1,
                max_value=max_start, key="flab::w::lab33::zoom_start",
            )
        else:
            zoom_start = 1
        sl = slice(zoom_start - 1, zoom_start - 1 + zoom_len)
        fig_zoom = plot_regimes_and_probs(
            sim["periods"][sl],
            sim["returns"][sl],
            sim["states"][sl],
            smoothed_bear[sl],
            filtered_bear[sl],
            ct,
            ct["chart_zoom_ret"].format(s=zoom_start, e=zoom_start + zoom_len - 1),
            ct["chart_zoom_prob"].format(s=zoom_start, e=zoom_start + zoom_len - 1),
        )
        st.pyplot(fig_zoom)
        plt.close(fig_zoom)

    # -----------------------------------------------------------------------
    # TAB 2: EM Parameter Recovery & Mixture Fit
    # -----------------------------------------------------------------------
    with tab2:
        st.markdown(t["em_intro"])
        st.subheader(t["em_table_title"])

        dur0_true = 1.0 / (1.0 - p00)
        dur1_true = 1.0 / (1.0 - p11)
        dur0_est = 1.0 / max(1.0 - p00_est, 1e-12)
        dur1_est = 1.0 / max(1.0 - p11_est, 1e-12)

        em_headers = [t["col_param"], t["col_true"], t["col_est"], t["col_err"], t["col_abs_err"]]
        param_specs = [
            (t["p_mu_bull"], mu_bull_pct, float(em["mus"][0]) * 100.0, "{:+.3f}%"),
            (t["p_sigma_bull"], sigma_bull_pct, float(em["sigmas"][0]) * 100.0, "{:.3f}%"),
            (t["p_mu_bear"], mu_bear_pct, float(em["mus"][1]) * 100.0, "{:+.3f}%"),
            (t["p_sigma_bear"], sigma_bear_pct, float(em["sigmas"][1]) * 100.0, "{:.3f}%"),
            (t["p_p00"], p00, p00_est, "{:.4f}"),
            (t["p_p01"], 1.0 - p00, float(em["p_mat"][0, 1]), "{:.4f}"),
            (t["p_p10"], 1.0 - p11, float(em["p_mat"][1, 0]), "{:.4f}"),
            (t["p_p11"], p11, p11_est, "{:.4f}"),
            (t["p_pi0"], float(sim["pi_true"][0]), float(em["pi_stat"][0]), "{:.4f}"),
            (t["p_pi1"], float(sim["pi_true"][1]), float(em["pi_stat"][1]), "{:.4f}"),
            (t["p_dur0"], dur0_true, dur0_est, "{:.2f}"),
            (t["p_dur1"], dur1_true, dur1_est, "{:.2f}"),
        ]
        em_rows: list[list[str]] = []
        for lbl, tv, ev, fmt_s in param_specs:
            err = ev - tv
            is_pct = fmt_s.endswith("%")
            err_str = f"{err:+.3f}%" if is_pct else f"{err:+.4f}"
            abs_str = f"{abs(err):.3f}%" if is_pct else f"{abs(err):.4f}"
            em_rows.append([lbl, fmt_s.format(tv), fmt_s.format(ev), err_str, abs_str])

        st.markdown(build_markdown_table(em_headers, em_rows, ["l", "r", "r", "r", "r"]))
        st.markdown(
            t["em_diag_note"].format(
                start=format_start_label(em["start_name"], t),
                iters=em["iterations"],
                conv=t["yes_lbl"] if em["converged"] else t["no_lbl"],
                ll=em["log_likelihood"],
                ll_true=ll_true,
                min_step=em["min_step"],
            )
        )

        st.subheader(t["em_charts_title"])
        fig_mix = plot_mixture_and_convergence(sim["returns"], sim, em, ll_true, ct)
        st.pyplot(fig_mix)
        plt.close(fig_mix)

        st.subheader(t["em_starts_title"])
        st_headers = [t["col_start"], t["col_iters"], t["col_final_ll"], t["col_selected"]]
        st_rows: list[list[str]] = []
        for idx_r, run_r in enumerate(em["all_runs"]):
            selected = idx_r == em["best_idx"]
            st_rows.append(
                [
                    format_start_label(run_r["start_name"], t),
                    str(run_r["iterations"]),
                    f"{run_r['log_likelihood']:.4f}",
                    f"**{t['yes_lbl']}**" if selected else t["no_lbl"],
                ]
            )
        st.markdown(build_markdown_table(st_headers, st_rows, ["l", "r", "r", "c"]))

    # -----------------------------------------------------------------------
    # TAB 3: Markov Chain Dynamics & Transition Matrix
    # -----------------------------------------------------------------------
    with tab3:
        st.markdown(t["markov_intro"])

        c_left, c_right = st.columns(2)
        mat_headers = [t["mat_from_to"], t["state_bull"], t["state_bear"]]
        with c_left:
            st.subheader(t["markov_true_mat"])
            true_m_rows = [
                [t["state_bull"], f"{sim['p_true'][0, 0]:.4f}", f"{sim['p_true'][0, 1]:.4f}"],
                [t["state_bear"], f"{sim['p_true'][1, 0]:.4f}", f"{sim['p_true'][1, 1]:.4f}"],
            ]
            st.markdown(build_markdown_table(mat_headers, true_m_rows, ["l", "r", "r"]))

        with c_right:
            st.subheader(t["markov_est_mat"])
            est_m_rows = [
                [t["state_bull"], f"{em['p_mat'][0, 0]:.4f}", f"{em['p_mat'][0, 1]:.4f}"],
                [t["state_bear"], f"{em['p_mat'][1, 0]:.4f}", f"{em['p_mat'][1, 1]:.4f}"],
            ]
            st.markdown(build_markdown_table(mat_headers, est_m_rows, ["l", "r", "r"]))

        st.subheader(t["markov_stat_title"])
        emp_bull = n_bull_sim / n_periods
        emp_bear = n_bear_sim / n_periods
        stat_headers = [
            t["col_regime"],
            t["col_true_pi"],
            t["col_emp_freq"],
            t["col_est_pi"],
            t["col_est_dur"],
        ]
        stat_rows = [
            [
                t["state_bull"],
                f"{sim['pi_true'][0] * 100.0:.2f}%",
                f"{emp_bull * 100.0:.2f}%",
                f"{em['pi_stat'][0] * 100.0:.2f}%",
                f"{dur0_est:.2f}",
            ],
            [
                t["state_bear"],
                f"{sim['pi_true'][1] * 100.0:.2f}%",
                f"{emp_bear * 100.0:.2f}%",
                f"{em['pi_stat'][1] * 100.0:.2f}%",
                f"{dur1_est:.2f}",
            ],
        ]
        st.markdown(build_markdown_table(stat_headers, stat_rows, ["l", "r", "r", "r", "r"]))

        lam2 = p00_est + p11_est - 1.0
        half_life = (
            math.log(0.5) / math.log(abs(lam2))
            if 0.0 < abs(lam2) < 1.0
            else 0.0
        )
        st.info(
            t["markov_plain_note"].format(
                d0=dur0_est,
                d1=dur1_est,
                pi0=float(em["pi_stat"][0]) * 100.0,
                pi1=float(em["pi_stat"][1]) * 100.0,
                lam2=lam2,
                hl=half_life,
            )
        )

        st.subheader(t["markov_charts_title"])
        fig_mk = plot_markov_dynamics(sim, em, ct)
        st.pyplot(fig_mk)
        plt.close(fig_mk)

    # -----------------------------------------------------------------------
    # TAB 4: Verification Panel
    # -----------------------------------------------------------------------
    with tab4:
        st.markdown(t["verify_intro"])

        # Round 4 uniform summary panel: slot reserved at the top of this tab,
        # filled at the end once every detailed check below has been computed.
        verification_panel_slot = st.empty()

        err_p00 = abs(p00_est - p00)
        err_p11 = abs(p11_est - p11)
        err_p01 = abs(float(em["p_mat"][0, 1]) - (1.0 - p00))
        err_p10 = abs(float(em["p_mat"][1, 0]) - (1.0 - p11))

        v1_flags = [
            err_p00 <= trans_tol,
            err_p01 <= trans_tol,
            err_p10 <= trans_tol,
            err_p11 <= trans_tol,
        ]
        v1_pass = all(v1_flags)

        v2_flags = [
            em["pi_res_err"] < STATIONARY_TOL,
            em["pi_sum_err"] < STATIONARY_TOL,
            sim["pi_true_res_err"] < STATIONARY_TOL,
            sim["pi_true_sum_err"] < STATIONARY_TOL,
        ]
        v2_pass = all(v2_flags)

        acc_pct = cls_smooth["accuracy"] * 100.0
        sep_idx = regime_separation_index(
            mu_bull_pct / 100.0,
            sigma_bull_pct / 100.0,
            mu_bear_pct / 100.0,
            sigma_bear_pct / 100.0,
        )
        v3_pass = acc_pct > ACC_TARGET_PCT

        ll_diff_free = em["log_likelihood"] - ll_true
        ll_diff_stat = ll_est_stat - ll_true
        v4_ll_ok = ll_diff_free >= -1e-9
        v4_mono_ok = em["min_step"] >= -MONO_TOL
        v4_pass = v4_ll_ok and v4_mono_ok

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
            t["col_err_col"],
            t["col_tol"],
            t["col_status"],
        ]

        # Check 1: Transition Probability Recovery
        st.subheader(t["v1_title"])
        st.markdown(t["v1_desc"].format(tol=trans_tol))
        v1_rows = [
            [
                t["p_p00"],
                f"{p00:.4f}",
                f"{p00_est:.4f}",
                f"{p00_est - p00:+.4f}",
                f"<= {trans_tol:.3f}",
                badge(v1_flags[0]),
            ],
            [
                t["p_p01"],
                f"{1.0 - p00:.4f}",
                f"{float(em['p_mat'][0, 1]):.4f}",
                f"{float(em['p_mat'][0, 1]) - (1.0 - p00):+.4f}",
                f"<= {trans_tol:.3f}",
                badge(v1_flags[1]),
            ],
            [
                t["p_p10"],
                f"{1.0 - p11:.4f}",
                f"{float(em['p_mat'][1, 0]):.4f}",
                f"{float(em['p_mat'][1, 0]) - (1.0 - p11):+.4f}",
                f"<= {trans_tol:.3f}",
                badge(v1_flags[2]),
            ],
            [
                t["p_p11"],
                f"{p11:.4f}",
                f"{p11_est:.4f}",
                f"{p11_est - p11:+.4f}",
                f"<= {trans_tol:.3f}",
                badge(v1_flags[3]),
            ],
        ]
        st.markdown(build_markdown_table(ver_headers, v1_rows, ["l", "r", "r", "r", "r", "c"]))

        # Check 2: Stationary Distribution Identity pi = pi P
        st.subheader(t["v2_title"])
        st.markdown(t["v2_desc"].format(tol=STATIONARY_TOL))
        v2_rows = [
            [
                t["v2_est_res"],
                "0.00e+00",
                f"{em['pi_res_err']:.2e}",
                f"{em['pi_res_err']:.2e}",
                f"< {STATIONARY_TOL:.0e}",
                badge(v2_flags[0]),
            ],
            [
                t["v2_est_sum"],
                "0.00e+00",
                f"{em['pi_sum_err']:.2e}",
                f"{em['pi_sum_err']:.2e}",
                f"< {STATIONARY_TOL:.0e}",
                badge(v2_flags[1]),
            ],
            [
                t["v2_true_res"],
                "0.00e+00",
                f"{sim['pi_true_res_err']:.2e}",
                f"{sim['pi_true_res_err']:.2e}",
                f"< {STATIONARY_TOL:.0e}",
                badge(v2_flags[2]),
            ],
            [
                t["v2_true_sum"],
                "0.00e+00",
                f"{sim['pi_true_sum_err']:.2e}",
                f"{sim['pi_true_sum_err']:.2e}",
                f"< {STATIONARY_TOL:.0e}",
                badge(v2_flags[3]),
            ],
        ]
        st.markdown(build_markdown_table(ver_headers, v2_rows, ["l", "r", "r", "r", "r", "c"]))

        # Check 3: Smoothed Classification Accuracy vs True States
        st.subheader(t["v3_title"])
        st.markdown(t["v3_desc"].format(target=ACC_TARGET_PCT, sep=sep_idx))
        v3_rows = [
            [
                t["v3_acc_row"],
                f"> {ACC_TARGET_PCT:.1f}%",
                f"{acc_pct:.2f}%",
                f"{acc_pct - ACC_TARGET_PCT:+.2f}%",
                f"> {ACC_TARGET_PCT:.0f}%",
                badge(v3_pass),
            ],
            [
                t["v3_filt_row"],
                "—",
                f"{cls_filt['accuracy'] * 100.0:.2f}%",
                f"{(cls_smooth['accuracy'] - cls_filt['accuracy']) * 100.0:+.2f}% gain",
                "—",
                t["info_lbl"],
            ],
            [
                t["v3_brier_row"],
                "0.0000",
                f"{cls_smooth['brier']:.4f}",
                f"{cls_smooth['brier']:.4f}",
                "—",
                t["info_lbl"],
            ],
        ]
        st.markdown(build_markdown_table(ver_headers, v3_rows, ["l", "r", "r", "r", "r", "c"]))

        # Check 4: Log-Likelihood Optimality & EM Monotonicity
        st.subheader(t["v4_title"])
        st.markdown(t["v4_desc"])
        v4_rows = [
            [
                t["v4_ll_free"],
                f"{ll_true:.4f}",
                f"{em['log_likelihood']:.4f}",
                f"{ll_diff_free:+.4f}",
                ">= 0.0",
                badge(v4_ll_ok),
            ],
            [
                t["v4_ll_stat"],
                f"{ll_true:.4f}",
                f"{ll_est_stat:.4f}",
                f"{ll_diff_stat:+.4f}",
                "—",
                t["info_lbl"],
            ],
            [
                t["v4_mono"],
                ">= 0.0",
                f"{em['min_step']:.2e}",
                f"{em['min_step']:.2e}",
                f">= -{MONO_TOL:.0e}",
                badge(v4_mono_ok),
            ],
        ]
        st.markdown(build_markdown_table(ver_headers, v4_rows, ["l", "r", "r", "r", "r", "c"]))


        # --- Round 4 uniform summary panel (rendered in the slot at the top) ---
        with verification_panel_slot.container():
            render_verification_panel(
                [
                    VerificationCheck(
                        name_en="Transition matrix diagonals recover truth",
                        name_zh="状态转移矩阵对角线还原真实值",
                        passed=bool(v1_pass),
                        expected=f"{p00:.4f} / {p11:.4f}",
                        actual=f"{p00_est:.4f} / {p11_est:.4f}",
                        tolerance=f"<= {trans_tol:.3f} (all 4 entries)",
                        detail_en=(
                            f"max entry error "
                            f"{max(err_p00, err_p01, err_p10, err_p11):.4f}"
                        ),
                        detail_zh=(
                            f"转移矩阵元素最大误差 "
                            f"{max(err_p00, err_p01, err_p10, err_p11):.4f}"
                        ),
                    ),
                    VerificationCheck(
                        name_en="Stationary distribution identity exact (π = πP)",
                        name_zh="平稳分布恒等式精确成立（π = πP）",
                        passed=bool(v2_pass),
                        expected=0.0,
                        actual=float(
                            max(
                                em["pi_res_err"],
                                em["pi_sum_err"],
                                sim["pi_true_res_err"],
                                sim["pi_true_sum_err"],
                            )
                        ),
                        tolerance=f"< {STATIONARY_TOL:.0e} (est. & true, residual & sum)",
                        detail_en="max of the 4 stationary-distribution errors shown",
                        detail_zh="显示平稳分布 4 项误差的最大值",
                    ),
                    VerificationCheck(
                        name_en="State classification accuracy",
                        name_zh="隐含状态识别准确率",
                        passed=bool(v3_pass),
                        expected=f"> {ACC_TARGET_PCT:.1f}%",
                        actual=f"{acc_pct:.2f}%",
                        tolerance=f"> {ACC_TARGET_PCT:.0f}% (smoothed)",
                        detail_en=(
                            f"filtered accuracy "
                            f"{cls_filt['accuracy'] * 100.0:.2f}%; Brier "
                            f"{cls_smooth['brier']:.4f} (info rows)"
                        ),
                        detail_zh=(
                            f"滤波准确率 {cls_filt['accuracy'] * 100.0:.2f}%；"
                            f"Brier 分数 {cls_smooth['brier']:.4f}（信息行）"
                        ),
                    ),
                    VerificationCheck(
                        name_en=(
                            "Log-likelihood optimality (LL(θ̂) ≥ LL(θ_true)) "
                            "& EM monotonicity"
                        ),
                        name_zh="对数似然最优性（估计点 ≥ 真实参数点）与 EM 单调性",
                        passed=bool(v4_ll_ok and v4_mono_ok),
                        expected=f">= {ll_true:.4f}",
                        actual=float(em["log_likelihood"]),
                        tolerance=(
                            f"LL diff >= -1e-9 & EM min step >= -{MONO_TOL:.0e}"
                        ),
                        detail_en=(
                            f"LL diff {ll_diff_free:+.4f}; EM min step "
                            f"{em['min_step']:.2e}"
                        ),
                        detail_zh=(
                            f"对数似然差 {ll_diff_free:+.4f}；EM 最小步长增量 "
                            f"{em['min_step']:.2e}"
                        ),
                    ),
                ],
                lang=lang_choice,
                show_heading=False,
            )


if __name__ == "__main__":
    run_with_state_persistence(main, "lab33", PERSISTED_PARAMS)
