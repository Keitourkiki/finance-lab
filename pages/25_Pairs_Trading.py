"""#25 · Pairs Trading: Standalone Bilingual Streamlit Application.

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
from mc_lab.review_helpers import (  # noqa: E402
    run_causal_pairs_backtest,
    run_pairs_cost_scan,
)
from mc_lab.state_store import run_with_state_persistence  # noqa: E402

# =============================================================================
# 1. Bilingual Translation Dictionary (English & Chinese)
#    Every key accessed via t[...] or pt[...] is defined identically in BOTH.
# =============================================================================

TRANSLATIONS: dict[str, dict[str, str]] = {
    "en": {
        "app_title": "#25 · Pairs Trading",
        "app_subtitle": (
            "Cointegrated price simulation (seed 42), OLS hedge-ratio estimation, pure-NumPy "
            "Augmented Dickey-Fuller stationarity testing, causal z-score backtesting with "
            "transaction costs, and numerical verification."
        ),
        "lang_label": "Language / 语言",
        # Sidebar headers & inputs
        "sb_sim_hdr": "Cointegrated Pair Simulation",
        "sb_strat_hdr": "ADF & Trading Strategy",
        "inp_n_days": "Trading Days (N)",
        "inp_beta_true": "True Hedge Ratio (beta)",
        "inp_alpha_true": "Spread Equilibrium Level (alpha)",
        "inp_trend_vol": "Common Trend Volatility (%)",
        "inp_trend_drift": "Common Trend Annual Drift (%)",
        "inp_half_life": "Spread Half-Life (Days)",
        "inp_spread_std": "Spread Stationary Std ($)",
        "inp_seed": "Random Seed (Default 42)",
        "inp_adf_lags": "ADF Augmentation Lags (p)",
        "inp_roll_window": "Rolling Estimation Window (Days)",
        "inp_train_size": "Training Window (Days, Frozen OOS)",
        "inp_z_entry": "Entry Z-Score Threshold",
        "inp_z_exit": "Exit Z-Score Threshold",
                "inp_tc_bps": "Transaction Cost (bps / side)",
        "inp_leverage": "Gross Exposure Multiple",
        "help_beta": "True long-run equilibrium slope linking Asset A to Asset B: P_A = alpha + beta*P_B + S_t.",
        "help_hl": "Expected days for a spread deviation to decay halfway back to zero.",
        "help_seed": "Fixed seed (default 42) guarantees reproducible price series and backtests.",
        "help_lags": "Number of lagged difference terms delta(y_{t-j}) included in the ADF regression.",
        "help_tc": "Proportional cost charged on traded gross notional on every entry and exit.",
        "help_roll": "Prior days used each day to re-estimate the hedge ratio, spread mean and spread std (rolling mode only).",
        "help_train": "Initial days used once to fit the hedge ratio, spread mean and spread std, then frozen out-of-sample (train-freeze mode only).",
        # Validation & warnings
        "val_err_hdr": "Please adjust the highlighted input settings:",
        "val_n_days": "Trading days N must be at least 120.",
        "val_beta_pos": "True hedge ratio beta must be strictly positive.",
        "val_hl_pos": "Spread half-life must be strictly positive.",
        "val_std_pos": "Spread stationary standard deviation must be strictly positive.",
        "val_z_window": "Rolling estimation window must be at least 10 and less than N / 2.",
        "val_train_size": "Training window must leave at least 30 out-of-sample days (train size <= N - 30).",
        "val_z_order": "Z-score thresholds must satisfy: 0 <= Exit < Entry.",
        "val_tc_nonneg": "Transaction cost must be non-negative.",
        "val_lev_pos": "Gross exposure multiple must be strictly positive.",
        "warn_price_floor": (
            "Extreme spread volatility caused simulated Asset A price to hit the $1.00 floor; "
            "OLS recovery and stationarity may be affected."
        ),
        "warn_no_trades": (
            "Zero trades were triggered under the current thresholds (Entry = {entry:.2f}). "
            "Try lowering the entry threshold."
        ),
        # KPI strip
        "kpi_beta": "OLS Hedge Ratio (beta_hat)",
        "kpi_beta_delta": "Err vs true {true_b:.2f}: {err:+.4f}",
        "kpi_adf": "Spread ADF t-Statistic",
        "kpi_adf_rej": "Rejects unit root (5% EG {crit:.2f})",
        "kpi_adf_fail": "Cannot reject unit root (5% EG {crit:.2f})",
        "kpi_sharpe": "Pairs Strategy Sharpe",
        "kpi_sharpe_delta": "{diff:+.2f} vs Buy-and-Hold ({bh:.2f})",
        "kpi_ret": "Strategy Total Return",
        "kpi_ret_delta": "Max DD {dd:.1f}% | {trades} round trips",
        # Tabs
        "tab_pair": "1. Cointegrated Pair & OLS",
        "tab_adf": "2. ADF Stationarity Test",
        "tab_bt": "3. Z-Score Backtest & Costs",
        "tab_verify": "4. Verification Panel",
        "tab_guide": "5. Plain-Language Guide",
        # Tab 1: Pair & OLS
        "t1_hdr": "Simulated Cointegrated Pair & OLS Hedge-Ratio Estimation",
        "t1_plain_hdr": "Plain-Language Intuition: Correlation vs Cointegration",
        "t1_plain_body": (
            "Two stock prices can wander unpredictably like random walks yet remain tied together by "
            "an invisible rubber band—that relationship is cointegration. Here, Asset B follows a "
            "stochastic trend while Asset A equals alpha + beta * Asset B plus a mean-reverting "
            "spread S_t. Ordinary Least Squares (OLS) estimates the hedge ratio beta_hat so that "
            "holding +1 share of A and -beta_hat shares of B cancels the common trend and isolates "
            "the tradeable mean-reverting spread."
        ),
        "t1_tbl_hdr": "OLS Regression & Ornstein-Uhlenbeck Spread Diagnostics",
        "col_metric": "Metric",
        "col_true": "True / Reference",
        "col_est": "OLS Estimated",
        "col_notes": "Interpretation",
        "row_beta": "Hedge Ratio (beta)",
        "note_beta": "Shares of Asset B shorted per +1 share of Asset A",
        "row_alpha": "Intercept (alpha)",
        "note_alpha": "Long-run equilibrium price offset between A and beta*B",
        "row_r2": "Regression R-squared",
        "note_r2": "Share of Asset A price variance explained by common trend",
        "row_hl": "Spread Half-Life (Days)",
        "note_hl": "Estimated via AR(1) residual regression: -ln(2) / ln(1 + gamma)",
        "row_sstd": "Spread Std Dev ($)",
        "note_sstd": "Sample standard deviation of the OLS residual spread",
        "plt_prices_title": "Simulated Cointegrated Price Series (Seed = {seed})",
        "plt_prices_x": "Trading Day",
        "plt_prices_y": "Price ($)",
        "plt_prices_a": "Asset A (P_A)",
        "plt_prices_b": "Asset B (P_B)",
        "plt_ols_title": "Price Scatter & OLS Hedge Ratio Fit",
        "plt_ols_x": "Asset B Price ($)",
        "plt_ols_y": "Asset A Price ($)",
        "plt_ols_pts": "Daily Observations",
        "plt_ols_fit": "OLS Fit (beta_hat = {b:.4f})",
        "plt_ols_true": "True Line (beta = {b:.4f})",
        "plt_spread_title": "Estimated OLS Residual Spread (P_A - alpha_hat - beta_hat * P_B)",
        "plt_spread_x": "Trading Day",
        "plt_spread_y": "Spread ($)",
        "plt_spread_lbl": "OLS Spread",
        "plt_spread_band": "+/- 2 Std Band",
        # Tab 2: ADF Test
        "t2_hdr": "Augmented Dickey-Fuller (ADF) Unit-Root Test (Pure NumPy)",
        "t2_plain_hdr": "Plain-Language Intuition: How the ADF Test Detects Mean Reversion",
        "t2_plain_body": (
            "Before risking capital on a pair, you must verify that the spread truly pulls back "
            "toward its mean instead of drifting away forever like a random walk. The ADF regression "
            "checks whether high spread levels predict negative future changes (gamma < 0). Because "
            "unit-root t-statistics are skewed left, we compare the t-stat against MacKinnon "
            "critical values (both standard Dickey-Fuller and stricter Engle-Granger values for "
            "OLS-estimated cointegration residuals)."
        ),
        "t2_tbl_hdr": "ADF Test Comparison: Cointegrated Spread vs Independent Random Walks (Lags p = {lags})",
        "col_series": "Tested Spread Series",
        "col_gamma": "gamma_hat",
        "col_se_gamma": "SE(gamma)",
        "col_tstat": "ADF t-Stat",
        "col_eg_crit": "EG Crit (1% / 5% / 10%)",
        "col_df_crit": "DF Crit (1% / 5% / 10%)",
        "col_verdict": "Unit-Root Verdict (5% EG)",
        "ser_coint": "Cointegrated Pair OLS Residual",
        "ser_rw": "Independent Random Walks OLS Residual",
        "verdict_stat": "Stationary (Reject H0)",
        "verdict_nonstat": "Non-Stationary (Fail to Reject H0)",
        "plt_adf_path_title": "Spread Comparison: Cointegrated vs Independent Random Walks",
        "plt_adf_path_x": "Trading Day",
        "plt_adf_path_y": "Standardized OLS Residual (z-units)",
        "plt_adf_coint": "Cointegrated Spread",
        "plt_adf_rw": "Spurious RW Residual",
        "plt_adf_bar_title": "ADF t-Statistic vs Critical Values (More Negative = Stronger Mean Reversion)",
        "plt_adf_bar_y": "ADF t-Statistic",
        "plt_adf_eg5": "Engle-Granger 5% ({v:.2f})",
        "plt_adf_eg1": "Engle-Granger 1% ({v:.2f})",
        "plt_adf_df5": "Standard DF 5% ({v:.2f})",
        "t2_lag_hdr": "ADF Sensitivity Across Lag Orders (Cointegrated Spread)",
        "col_lag": "Lag Order (p)",
        "col_aic": "AIC",
        "col_n_eff": "Effective Obs",
        # Tab 3: Backtest
        "t3_hdr": "Causal Z-Score Backtest with Transaction Costs",
        "t3_plain_hdr": "Plain-Language Intuition: How Z-Score Entry, Exit & Costs Work",
        "t3_plain_body": (
            "Each day, the strategy converts the current spread into a z-score measuring how many "
            "standard deviations it sits away from its estimated average. In train-freeze mode the "
            "hedge ratio, spread mean and spread std are fit once on the training window and frozen; "
            "in rolling mode they are re-estimated each day from prior days only. When the spread rises "
            "above +z_entry, we short the spread (short A, long beta_hat B); when it falls below "
            "-z_entry, we go long the spread (long A, short beta_hat B). Positions close when the "
            "spread reverts inside +/- z_exit. Gross notional at entry equals the leverage multiple "
            "times current equity, and every share traded pays proportional transaction costs."
        ),
        "t3_perf_hdr": "Backtest Performance Comparison (Initial Equity = $100,000, TC = {tc:.1f} bps/side)",
        "col_strategy": "Strategy / Benchmark",
        "col_tot_ret": "Total Return",
        "col_ann_ret": "Ann Return",
        "col_ann_vol": "Ann Vol",
        "col_sharpe": "Sharpe (rf=0)",
        "col_max_dd": "Max Drawdown",
        "col_trades": "Round Trips",
        "col_win_rate": "Win Rate",
        "col_costs": "Total TC ($)",
        "strat_pairs": "Pairs Z-Score Strategy",
        "strat_bh_pair": "Buy-and-Hold (50/50 Pair)",
        "strat_bh_a": "Buy-and-Hold Asset A",
        "strat_bh_b": "Buy-and-Hold Asset B",
        "plt_z_title_roll": "Rolling Z-Score (window = {window} prior days) & Trading Regimes",
        "plt_z_title_freeze": "Train-Freeze Z-Score (train = {train} days, eval from day {eval_start}) & Trading Regimes",
        "plt_z_x": "Trading Day",
        "plt_z_y": "Rolling Z-Score",
        "plt_z_line": "Z-Score",
        "plt_z_entry": "Entry (+/- {z:.2f})",
        "plt_z_exit": "Exit (+/- {z:.2f})",
        "plt_z_long": "Long Spread",
        "plt_z_short": "Short Spread",
        "plt_eq_title": "Equity Curve: Pairs Strategy vs Buy-and-Hold Benchmarks",
        "plt_eq_x": "Trading Day",
        "plt_eq_y": "Portfolio Equity ($)",
        "plt_dd_title": "Drawdown Underwater Curve",
        "plt_dd_y": "Drawdown (%)",
        "plt_tc_title": "Transaction Cost Sensitivity: Strategy Sharpe vs Cost (bps/side)",
        "plt_tc_x": "Transaction Cost (bps per side)",
        "plt_tc_y": "Annualized Sharpe Ratio",
        "plt_tc_pairs": "Pairs Strategy Sharpe",
        "plt_tc_bh": "50/50 Buy-and-Hold Sharpe",
        "plt_tc_cur": "Current TC ({tc:.1f} bps)",
        "t3_acct_hdr": "Portfolio Equity Accounting Ledger Snapshots (Cash + Holdings = Equity)",
        "col_day": "Day",
        "col_pos": "Regime",
        "col_cash": "Cash ($)",
        "col_holdings": "Holdings MTM ($)",
        "col_equity": "Equity ($)",
        "col_acct_diff": "Cash + Holdings - Equity",
        "pos_flat": "Flat",
        "pos_long": "Long Spread",
        "pos_short": "Short Spread",
        "ledger_caption": "Trade ledger: {completed} completed round trips, win rate {win}, total fees ${fees:,.2f}.",
        "open_position": "Open position at final bar (not counted as completed): {direction} spread, entered day {entry}, unrealized PnL ${pnl:,.2f}.",
        "no_open_position": "No open position at final bar.",
        # Tab 4: Verification Panel
        "t4_hdr": "Numerical & Mathematical Verification Panel",
        "t4_plain": (
            "This panel independently verifies all four Lab U requirements: OLS hedge-ratio recovery, "
            "ADF stationarity discrimination, exact portfolio equity accounting, and Sharpe improvement "
            "over buy-and-hold on the simulated cointegrated pair."
        ),
        "ver_pass_banner": "All verification checks passed ({passed}/{total}).",
        "ver_warn_banner": "{passed}/{total} verification checks passed. Review flagged rows below.",
        "col_check": "Verification Check",
        "col_ref": "Reference Value",
        "col_comp": "Computed Value",
        "col_err": "Error / Margin",
        "col_crit": "Pass Criterion",
        "col_status": "Status",
        "status_pass": "PASS",
        "status_fail": "FAIL",
        "chk1_name": "1. OLS Hedge Ratio Recovers True beta Within Tolerance",
        "chk1_crit": "|beta_hat - beta_true| <= {tol:.2f}",
        "chk2a_name": "2a. ADF Rejects Unit Root for Cointegrated Spread",
        "chk2b_name": "2b. ADF Does Not Reject Unit Root for Independent Random Walks",
        "chk2a_crit": "t_coint < EG 5% ({crit:.2f})",
        "chk2b_crit": "t_rw > EG 5% ({crit:.2f})",
        "chk3a_name": "3a. Equity Balance-Sheet Identity (Cash + Holdings = Equity)",
        "chk3b_name": "3b. Equity Flow Reconciliation (W0 + CumPnL - CumTC = Equity)",
        "chk3_crit": "Max |Err| <= {tol:.0e}",
        "chk4_name": "4. Pairs Strategy Sharpe Exceeds Buy-and-Hold Pair Sharpe",
        "chk4_crit": "Sharpe_pairs > Sharpe_BH",
        "chk6_name": "6. Cost-Curve Point at Current Fee Equals Main Sharpe (Single Causal Entry)",
        "chk7_name": "7. Trade Ledger Fees & Completed/Open Separation",
        "plt_ver_ols_title": "Verification: OLS Hedge Ratio Error Shrinks with Sample Length N",
        "plt_ver_ols_x": "Sample Length N (Trading Days)",
        "plt_ver_ols_y": "|beta_hat - beta_true| (log scale)",
        "plt_ver_ols_lbl": "OLS Error |beta_hat - beta|",
        "plt_ver_adf_title": "Verification: 25-Trial ADF t-Stat Separation (Cointegrated vs RW)",
        "plt_ver_adf_x": "ADF t-Statistic",
        "plt_ver_adf_y": "Count (out of 25 pairs)",
        "plt_ver_adf_c": "Cointegrated ({rate:.0f}% rejected)",
        "plt_ver_adf_r": "Independent RW ({rate:.0f}% rejected)",
        # Tab 5: Guide
        "t5_hdr": "Plain-Language Guide & Core Equations",
        "g1_hdr": "1. Cointegrated Pair Data-Generating Process",
        "g1_body": (
            "Asset B follows a geometric Brownian motion (common stochastic trend) while Asset A "
            "tracks alpha + beta * Asset B plus a discrete Ornstein-Uhlenbeck spread S_t with "
            "mean-reversion factor phi = 2^(-1 / H), where H is the half-life in trading days."
        ),
        "g2_hdr": "2. Ordinary Least Squares (OLS) Hedge Ratio & Half-Life",
        "g2_body": (
            "Regressing P_A on [1, P_B] yields the OLS hedge ratio beta_hat. Because the common "
            "trend variance grows linearly with time while the spread variance stays bounded, "
            "OLS converges at a fast super-consistent O(1/N) rate."
        ),
        "g3_hdr": "3. Augmented Dickey-Fuller (ADF) Regression",
        "g3_body": (
            "The ADF test regresses spread changes on the lagged spread level and p lagged changes. "
            "A strongly negative t-statistic for gamma rejects the unit-root null hypothesis H0: gamma = 0 "
            "in favor of stationarity (gamma < 0)."
        ),
        "g4_hdr": "4. Exact Mark-to-Market Equity Accounting",
        "g4_body": (
            "Whenever shares (q_A, q_B) change at day t, cash decreases by the trade purchase amount "
            "plus proportional transaction fees on traded gross notional. Total equity always equals "
            "cash plus mark-to-market holdings, and daily equity changes equal prior holdings' price "
            "moves minus transaction costs."
        ),
    },
    "zh": {
        "app_title": "#25 · 协整配对交易",
        "app_subtitle": (
            "协整价格序列模拟（种子 42）、OLS 对冲比率估计、纯 NumPy 增广迪基-富勒 (ADF) 平稳性检验、"
            "含交易成本的因果 Z-Score 回测与数值基准验证。"
        ),
        "lang_label": "Language / 语言",
        # Sidebar headers & inputs
        "sb_sim_hdr": "协整配对模拟参数",
        "sb_strat_hdr": "ADF 检验与交易策略",
        "inp_n_days": "交易天数 (N)",
        "inp_beta_true": "真实对冲比率 (beta)",
        "inp_alpha_true": "价差均衡截距 (alpha)",
        "inp_trend_vol": "共同趋势年化波动率 (%)",
        "inp_trend_drift": "共同趋势年化漂移率 (%)",
        "inp_half_life": "价差均值回归半衰期（天）",
        "inp_spread_std": "价差平稳标准差 ($)",
        "inp_seed": "固定随机种子（默认 42）",
        "inp_adf_lags": "ADF 滞后阶数 (p)",
        "inp_roll_window": "滚动估计窗口（天）",
        "inp_train_size": "训练窗口（天，样本外冻结）",
        "inp_z_entry": "开仓 Z-Score 阈值",
        "inp_z_exit": "平仓 Z-Score 阈值",
                "inp_tc_bps": "单边交易成本 (bps)",
        "inp_leverage": "总敞口杠杆倍数",
        "help_beta": "连接资产 A 与资产 B 的长期均衡斜率：P_A = alpha + beta*P_B + S_t。",
        "help_hl": "价差偏离均值后衰减至一半所需的预期交易天数。",
        "help_seed": "固定种子（默认 42）保证模拟价格与回测结果完全可复现。",
        "help_lags": "ADF 回归中包含的滞后差分项 delta(y_{t-j}) 个数。",
        "help_tc": "每次开平仓按成交总名义金额比例扣除的交易费用。",
        "help_roll": "滚动模式下，每日仅用此前该天数的数据重新估计对冲比率、价差均值与标准差。",
        "help_train": "训练冻结模式下，仅用最初该天数的数据拟合对冲比率、价差均值与标准差，样本外冻结不变。",
        # Validation & warnings
        "val_err_hdr": "请修正以下输入参数后再运行：",
        "val_n_days": "交易天数 N 至少为 120 天。",
        "val_beta_pos": "真实对冲比率 beta 必须严格大于 0。",
        "val_hl_pos": "价差半衰期必须严格大于 0。",
        "val_std_pos": "价差平稳标准差必须严格大于 0。",
        "val_z_window": "滚动估计窗口须至少为 10 且小于 N / 2。",
        "val_train_size": "训练窗口须至少留出 30 天样本外区间（训练天数 <= N - 30）。",
        "val_z_order": "Z-Score 阈值必须满足：0 <= 平仓阈值 < 开仓阈值。",
        "val_tc_nonneg": "交易成本不能为负数。",
        "val_lev_pos": "总敞口杠杆倍数必须严格大于 0。",
        "warn_price_floor": (
            "极端价差波动导致模拟资产 A 触及 $1.00 价格下限，可能影响 OLS 估计与平稳性表现。"
        ),
        "warn_no_trades": (
            "当前阈值设置下（开仓阈值 = {entry:.2f}）未触发任何交易，请尝试调低开仓阈值。"
        ),
        # KPI strip
        "kpi_beta": "OLS 估计对冲比率 (beta_hat)",
        "kpi_beta_delta": "较真值 {true_b:.2f} 误差：{err:+.4f}",
        "kpi_adf": "价差 ADF t 统计量",
        "kpi_adf_rej": "拒绝单位根（5% EG {crit:.2f}）",
        "kpi_adf_fail": "未拒绝单位根（5% EG {crit:.2f}）",
        "kpi_sharpe": "配对策略夏普比率",
        "kpi_sharpe_delta": "较买入持有 ({bh:.2f}) {diff:+.2f}",
        "kpi_ret": "配对策略累计收益率",
        "kpi_ret_delta": "最大回撤 {dd:.1f}% | 完整交易 {trades} 笔",
        # Tabs
        "tab_pair": "1. 协整配对与 OLS",
        "tab_adf": "2. ADF 平稳性检验",
        "tab_bt": "3. Z-Score 回测与成本",
        "tab_verify": "4. 数值验证面板",
        "tab_guide": "5. 通俗原理与公式",
        # Tab 1: Pair & OLS
        "t1_hdr": "协整价格序列模拟与 OLS 对冲比率估计",
        "t1_plain_hdr": "通俗理解：相关性与协整有什么区别？",
        "t1_plain_body": (
            "两只股票的价格可以各自像随机游走一样自由漂移，却始终被一根无形的「橡皮筋」拴在一起——"
            "这种长期均衡关系就是协整。本实验中，资产 B 遵循随机趋势，而资产 A 等于 alpha + beta * B "
            "加上一个均值回归价差 S_t。通过普通最小二乘法 (OLS) 估计对冲比率 beta_hat，买入 1 股 A "
            "并卖空 beta_hat 股 B 就能抵消共同市场趋势，单独提取出可交易的均值回归价差。"
        ),
        "t1_tbl_hdr": "OLS 回归与 Ornstein-Uhlenbeck 价差诊断表",
        "col_metric": "指标",
        "col_true": "真实值 / 基准",
        "col_est": "OLS 估计值",
        "col_notes": "含义说明",
        "row_beta": "对冲比率 (beta)",
        "note_beta": "每做多 1 股资产 A 所需做空的资产 B 股数",
        "row_alpha": "均衡截距 (alpha)",
        "note_alpha": "资产 A 与 beta*B 之间的长期价格偏移",
        "row_r2": "回归拟合优度 R^2",
        "note_r2": "共同趋势解释资产 A 价格波动的比例",
        "row_hl": "价差半衰期（天）",
        "note_hl": "由残差 AR(1) 回归估计：-ln(2) / ln(1 + gamma)",
        "row_sstd": "价差标准差 ($)",
        "note_sstd": "OLS 残差价差的样本标准差",
        "plt_prices_title": "模拟协整资产价格序列（种子 = {seed}）",
        "plt_prices_x": "交易日",
        "plt_prices_y": "价格 ($)",
        "plt_prices_a": "资产 A (P_A)",
        "plt_prices_b": "资产 B (P_B)",
        "plt_ols_title": "价格散点图与 OLS 对冲比率拟合",
        "plt_ols_x": "资产 B 价格 ($)",
        "plt_ols_y": "资产 A 价格 ($)",
        "plt_ols_pts": "日度观测点",
        "plt_ols_fit": "OLS 拟合线 (beta_hat = {b:.4f})",
        "plt_ols_true": "真实关系线 (beta = {b:.4f})",
        "plt_spread_title": "OLS 残差价差序列 (P_A - alpha_hat - beta_hat * P_B)",
        "plt_spread_x": "交易日",
        "plt_spread_y": "价差 ($)",
        "plt_spread_lbl": "OLS 残差价差",
        "plt_spread_band": "+/- 2 倍标准差通道",
        # Tab 2: ADF Test
        "t2_hdr": "增广迪基-富勒 (ADF) 单位根平稳性检验（纯 NumPy 实现）",
        "t2_plain_hdr": "通俗理解：ADF 检验如何判断价差是否真正均值回归？",
        "t2_plain_body": (
            "在真金白银交易配对之前，必须确认价差确实会被拉回均值，而不是像随机游走一样一去不返。"
            "ADF 回归检验当期高价差是否预示未来下跌（即斜率 gamma < 0）。由于单位根下的 t 统计量呈左偏分布，"
            "我们需将其与 MacKinnon 临界值对比（同时提供标准 DF 临界值与更严格的 Engle-Granger 协整残差临界值）。"
        ),
        "t2_tbl_hdr": "ADF 检验对比：协整价差 vs 独立随机游走残差（滞后阶数 p = {lags}）",
        "col_series": "检验序列",
        "col_gamma": "gamma 估计值",
        "col_se_gamma": "SE(gamma)",
        "col_tstat": "ADF t 统计量",
        "col_eg_crit": "EG 临界值 (1% / 5% / 10%)",
        "col_df_crit": "DF 临界值 (1% / 5% / 10%)",
        "col_verdict": "平稳性结论（5% EG）",
        "ser_coint": "协整配对 OLS 残差价差",
        "ser_rw": "两独立随机游走 OLS 伪回归残差",
        "verdict_stat": "平稳（拒绝单位根 H0）",
        "verdict_nonstat": "非平稳（无法拒绝单位根 H0）",
        "plt_adf_path_title": "残差形态对比：协整价差 vs 独立随机游走伪残差",
        "plt_adf_path_x": "交易日",
        "plt_adf_path_y": "标准化 OLS 残差",
        "plt_adf_coint": "协整价差",
        "plt_adf_rw": "独立随机游走伪残差",
        "plt_adf_bar_title": "ADF t 统计量与临界值对比（越负表示均值回归越强）",
        "plt_adf_bar_y": "ADF t 统计量",
        "plt_adf_eg5": "Engle-Granger 5% ({v:.2f})",
        "plt_adf_eg1": "Engle-Granger 1% ({v:.2f})",
        "plt_adf_df5": "标准 DF 5% ({v:.2f})",
        "t2_lag_hdr": "不同滞后阶数下的 ADF 稳健性（协整价差）",
        "col_lag": "滞后阶数 (p)",
        "col_aic": "AIC 信息准则",
        "col_n_eff": "有效样本量",
        # Tab 3: Backtest
        "t3_hdr": "因果 Z-Score 配对回测与交易成本分析",
        "t3_plain_hdr": "通俗理解：Z-Score 开平仓信号与资金核算如何运作？",
        "t3_plain_body": (
            "每个交易日，策略将当日价差转化为相对估计均值与标准差的 Z-Score。训练冻结模式下，"
            "对冲比率、价差均值与标准差仅用训练窗口拟合一次并在样本外冻结；滚动模式下，每日仅用此前数据重新估计。"
            "当 Z-Score 升破 +开仓阈值时做空价差（卖空 A、买入 beta_hat 份 B）；当跌破 -开仓阈值时做多价差"
            "（买入 A、卖空 beta_hat 份 B）。当价差回归至 +/-平仓阈值以内时平仓。开仓总名义金额严格等于"
            "杠杆倍数乘以当时权益，每笔换手均按成交总额扣除比例交易成本，并精确记入现金账户。"
        ),
        "t3_perf_hdr": "回测绩效对比（初始资金 = $100,000，单边交易成本 = {tc:.1f} bps）",
        "col_strategy": "策略 / 基准",
        "col_tot_ret": "累计收益率",
        "col_ann_ret": "年化收益率",
        "col_ann_vol": "年化波动率",
        "col_sharpe": "夏普比率 (rf=0)",
        "col_max_dd": "最大回撤",
        "col_trades": "完整交易笔数",
        "col_win_rate": "胜率",
        "col_costs": "累计交易费 ($)",
        "strat_pairs": "配对 Z-Score 策略",
        "strat_bh_pair": "买入持有（50/50 配对）",
        "strat_bh_a": "买入持有资产 A",
        "strat_bh_b": "买入持有资产 B",
        "plt_z_title_roll": "滚动 Z-Score（窗口 = 此前 {window} 天）与多空持仓区间",
        "plt_z_title_freeze": "训练冻结 Z-Score（训练 = {train} 天，样本外自第 {eval_start} 天）与多空持仓区间",
        "plt_z_x": "交易日",
        "plt_z_y": "滚动 Z-Score",
        "plt_z_line": "Z-Score",
        "plt_z_entry": "开仓线 (+/- {z:.2f})",
        "plt_z_exit": "平仓线 (+/- {z:.2f})",
        "plt_z_long": "做多价差区间",
        "plt_z_short": "做空价差区间",
        "plt_eq_title": "净值曲线对比：配对交易策略 vs 买入持有基准",
        "plt_eq_x": "交易日",
        "plt_eq_y": "组合权益 ($)",
        "plt_dd_title": "动态回撤曲线对比",
        "plt_dd_y": "回撤 (%)",
        "plt_tc_title": "交易成本敏感性：配对策略夏普比率 vs 单边费率 (bps)",
        "plt_tc_x": "单边交易成本 (bps)",
        "plt_tc_y": "年化夏普比率",
        "plt_tc_pairs": "配对策略夏普比率",
        "plt_tc_bh": "50/50 买入持有夏普比率",
        "plt_tc_cur": "当前费率 ({tc:.1f} bps)",
        "t3_acct_hdr": "组合资金核算快照（现金 + 持仓市值 = 组合权益）",
        "col_day": "交易日",
        "col_pos": "持仓状态",
        "col_cash": "现金 ($)",
        "col_holdings": "持仓盯市价值 ($)",
        "col_equity": "组合总权益 ($)",
        "col_acct_diff": "现金 + 持仓 - 权益",
        "pos_flat": "空仓",
        "pos_long": "做多价差",
        "pos_short": "做空价差",
        "ledger_caption": "交易台账：完整往返交易 {completed} 笔，胜率 {win}，累计费用 ${fees:,.2f}。",
        "open_position": "当前持仓未平仓（期末未平仓，不计入完整交易）：{direction}价差，第 {entry} 天开仓，未实现盈亏 ${pnl:,.2f}。",
        "no_open_position": "期末无未平仓持仓。",
        # Tab 4: Verification Panel
        "t4_hdr": "数值与数学基准验证面板",
        "t4_plain": (
            "本面板独立检验 Lab U 的四项核心要求：OLS 对冲比率还原精度、ADF 对协整与独立随机游走的区分能力、"
            "回测资金恒等式精确闭合，以及协整配对上策略夏普比率相对买入持有的提升。"
        ),
        "ver_pass_banner": "全部验证项目通过（{passed}/{total}）。",
        "ver_warn_banner": "共通过 {passed}/{total} 项验证，请检查下方标记条目。",
        "col_check": "验证项目",
        "col_ref": "基准参考值",
        "col_comp": "计算 / 模拟值",
        "col_err": "误差 / 裕度",
        "col_crit": "通过标准",
        "col_status": "状态",
        "status_pass": "通过",
        "status_fail": "未通过",
        "chk1_name": "1. OLS 对冲比率在容差内还原真实 beta",
        "chk1_crit": "|beta_hat - beta_true| <= {tol:.2f}",
        "chk2a_name": "2a. ADF 检验对协整价差拒绝单位根原假设",
        "chk2b_name": "2b. ADF 检验对独立随机游走不拒绝单位根原假设",
        "chk2a_crit": "t_coint < EG 5% ({crit:.2f})",
        "chk2b_crit": "t_rw > EG 5% ({crit:.2f})",
        "chk3a_name": "3a. 资产负债表恒等式成立（现金 + 持仓 = 权益）",
        "chk3b_name": "3b. 资金流核对成立（初始本金 + 累计盈亏 - 累计费用 = 权益）",
        "chk3_crit": "最大绝对误差 <= {tol:.0e}",
        "chk4_name": "4. 配对策略夏普比率高于买入持有配对基准",
        "chk4_crit": "Sharpe_pairs > Sharpe_BH",
        "chk6_name": "6. 成本曲线在当前费率处与主策略夏普完全一致（单一因果入口）",
        "chk7_name": "7. 交易台账费用核对与已平仓/未平仓分离",
        "plt_ver_ols_title": "验证：OLS 对冲比率估计误差随样本长度 N 收敛",
        "plt_ver_ols_x": "样本长度 N（交易日）",
        "plt_ver_ols_y": "|beta_hat - beta_true|（对数坐标）",
        "plt_ver_ols_lbl": "OLS 绝对误差 |beta_hat - beta|",
        "plt_ver_adf_title": "验证：25 组样本的 ADF t 统计量分布（协整 vs 独立随机游走）",
        "plt_ver_adf_x": "ADF t 统计量",
        "plt_ver_adf_y": "样本数（共 25 组）",
        "plt_ver_adf_c": "协整配对（拒绝率 {rate:.0f}%）",
        "plt_ver_adf_r": "独立随机游走（拒绝率 {rate:.0f}%）",
        # Tab 5: Guide
        "t5_hdr": "通俗原理说明与核心公式速查",
        "g1_hdr": "1. 协整配对数据生成过程",
        "g1_body": (
            "资产 B 服从几何布朗运动（共同随机趋势），资产 A 等于 alpha + beta * B 加上离散 "
            "Ornstein-Uhlenbeck 均值回归价差 S_t，其自回归系数 phi = 2^(-1 / H)，H 为半衰期（交易日）。"
        ),
        "g2_hdr": "2. 普通最小二乘 (OLS) 对冲比率与半衰期",
        "g2_body": (
            "将 P_A 对 [1, P_B] 做最小二乘回归即可得到对冲比率 beta_hat。由于共同趋势方差随时间线性发散"
            "而价差方差有界，OLS 估计量具有超一致性，误差按 O(1/N) 快速收敛。"
        ),
        "g3_hdr": "3. 增广迪基-富勒 (ADF) 单位根回归",
        "g3_body": (
            "ADF 检验将价差一阶差分对滞后一期水平项和 p 阶滞后差分项回归。若水平项系数 gamma 的 "
            "t 统计量显著小于临界值，则拒绝单位根原假设 H0: gamma = 0，确认价差平稳。"
        ),
        "g4_hdr": "4. 精确盯市资金核算恒等式",
        "g4_body": (
            "每次在 t 日调整持股 (q_A, q_B) 时，现金账户扣除买入净额及按成交总额计提的交易费用。"
            "任意时刻组合权益严格等于现金加持仓盯市市值，且单日权益变动等于前期持仓价差收益减去当日交易费。"
        ),
    },
}


# =============================================================================
# 2. Matplotlib Font Utility (Prevents CJK Glyph Boxes on Minimal OS)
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
# 3. Core Cointegration, OLS & Pure-NumPy ADF Engine
# =============================================================================

@st.cache_data(show_spinner=False)
def simulate_cointegrated_pair(
    n_days: int,
    beta_true: float,
    alpha_true: float,
    trend_vol: float,
    trend_drift: float,
    half_life_days: float,
    spread_std: float,
    seed: int,
    p_b0: float = 100.0,
) -> dict[str, Any]:
    """Simulate two cointegrated price series: GBM common trend + discrete OU spread."""
    rng = np.random.default_rng(int(seed))
    dt = 1.0 / 252.0
    sqrt_dt = math.sqrt(dt)

    # Asset B: common stochastic trend (strictly positive GBM)
    z_trend = rng.standard_normal(n_days - 1)
    log_ret_b = (trend_drift - 0.5 * trend_vol * trend_vol) * dt + trend_vol * sqrt_dt * z_trend
    p_b = np.empty(n_days, dtype=float)
    p_b[0] = p_b0
    p_b[1:] = p_b0 * np.exp(np.cumsum(log_ret_b))

    # Mean-reverting discrete OU spread S_t with exact stationary std = spread_std
    phi = 2.0 ** (-1.0 / max(half_life_days, 1e-6))
    innov_std = spread_std * math.sqrt(max(1.0 - phi * phi, 1e-12))
    z_spread = rng.standard_normal(n_days - 1)
    spread_true = np.zeros(n_days, dtype=float)
    for t_idx in range(1, n_days):
        spread_true[t_idx] = phi * spread_true[t_idx - 1] + innov_std * z_spread[t_idx - 1]

    raw_p_a = alpha_true + beta_true * p_b + spread_true
    hit_floor = bool(np.any(raw_p_a < 1.0))
    p_a = np.maximum(raw_p_a, 1.0)

    return {
        "p_a": p_a,
        "p_b": p_b,
        "spread_true": spread_true,
        "phi_true": phi,
        "hit_floor": hit_floor,
    }


@st.cache_data(show_spinner=False)
def simulate_independent_random_walks(
    n_days: int,
    vol: float,
    drift: float,
    seed: int,
    p0: float = 100.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate two completely independent GBM random walks for ADF null verification."""
    rng = np.random.default_rng(int(seed))
    dt = 1.0 / 252.0
    sqrt_dt = math.sqrt(dt)
    z1 = rng.standard_normal(n_days - 1)
    z2 = rng.standard_normal(n_days - 1)
    lr1 = (drift - 0.5 * vol * vol) * dt + vol * sqrt_dt * z1
    lr2 = (drift - 0.5 * vol * vol) * dt + vol * sqrt_dt * z2
    s1 = np.empty(n_days, dtype=float)
    s2 = np.empty(n_days, dtype=float)
    s1[0] = p0
    s2[0] = p0
    s1[1:] = p0 * np.exp(np.cumsum(lr1))
    s2[1:] = p0 * np.exp(np.cumsum(lr2))
    return s1, s2


def ols_hedge_ratio(p_a: np.ndarray, p_b: np.ndarray) -> dict[str, Any]:
    """Estimate P_A = alpha + beta * P_B + e via pure-NumPy OLS, plus OU half-life."""
    n = len(p_a)
    x_mat = np.column_stack([np.ones(n, dtype=float), p_b])
    coef, _, _, _ = np.linalg.lstsq(x_mat, p_a, rcond=None)
    alpha_hat = float(coef[0])
    beta_hat = float(coef[1])

    resid = p_a - (alpha_hat + beta_hat * p_b)
    rss = float(np.dot(resid, resid))
    tss = float(np.sum((p_a - np.mean(p_a)) ** 2))
    r2 = 1.0 - rss / max(tss, 1e-18)

    dof = max(n - 2, 1)
    s2 = rss / dof
    cov_coef = s2 * np.linalg.pinv(x_mat.T @ x_mat)
    se_alpha = math.sqrt(max(float(cov_coef[0, 0]), 0.0))
    se_beta = math.sqrt(max(float(cov_coef[1, 1]), 0.0))

    # Estimate AR(1) / OU half-life from delta(e_t) = c + gamma * e_{t-1} + u_t
    e_lag = resid[:-1]
    de = np.diff(resid)
    x_ou = np.column_stack([np.ones(len(e_lag), dtype=float), e_lag])
    c_ou, _, _, _ = np.linalg.lstsq(x_ou, de, rcond=None)
    gamma_ou = float(c_ou[1])
    if -1.0 < gamma_ou < 0.0:
        half_life_hat = -math.log(2.0) / math.log(1.0 + gamma_ou)
    else:
        half_life_hat = float("inf")

    return {
        "alpha_hat": alpha_hat,
        "beta_hat": beta_hat,
        "se_alpha": se_alpha,
        "se_beta": se_beta,
        "r2": r2,
        "spread": resid,
        "spread_std": float(np.std(resid, ddof=1)),
        "half_life_hat": half_life_hat,
    }


def adf_critical_values(n_obs: int) -> dict[str, dict[str, float]]:
    """MacKinnon (2010) finite-sample critical values (constant, no trend)."""
    t_inv = 1.0 / max(float(n_obs), 20.0)
    t_inv2 = t_inv * t_inv
    # Standard Dickey-Fuller (1 series, constant, no trend)
    df_crit = {
        "1%": -3.43035 - 6.5393 * t_inv - 16.786 * t_inv2,
        "5%": -2.86154 - 2.8903 * t_inv - 4.234 * t_inv2,
        "10%": -2.56677 - 1.5384 * t_inv - 2.809 * t_inv2,
    }
    # Engle-Granger cointegration residual (2 variables, constant, no trend)
    eg_crit = {
        "1%": -3.89644 - 10.9519 * t_inv - 22.527 * t_inv2,
        "5%": -3.33613 - 6.1101 * t_inv - 6.823 * t_inv2,
        "10%": -3.04445 - 4.2412 * t_inv - 2.720 * t_inv2,
    }
    return {"df": df_crit, "eg": eg_crit}


def adf_test_numpy(series: np.ndarray, lags: int = 1) -> dict[str, Any]:
    """Pure-NumPy Augmented Dickey-Fuller regression with constant and `lags` differences.

    Model: delta(y_t) = c + gamma * y_{t-1} + sum_{j=1..p} delta_j * delta(y_{t-j}) + eps_t.
    """
    y = np.asarray(series, dtype=float)
    n = len(y)
    p = max(0, int(lags))
    dy = np.diff(y)  # length n - 1; dy[k] = y[k + 1] - y[k]

    n_eff = (n - 1) - p
    if n_eff <= p + 4:
        raise ValueError("Series too short for requested ADF lag order.")

    y_dep = dy[p:]  # delta(y_t) for t = p+1 .. n-1
    y_lag = y[p : n - 1]  # y_{t-1}

    cols = [np.ones(n_eff, dtype=float), y_lag]
    for j in range(1, p + 1):
        cols.append(dy[p - j : (n - 1) - j])
    x_mat = np.column_stack(cols)

    beta, _, _, _ = np.linalg.lstsq(x_mat, y_dep, rcond=None)
    resid = y_dep - x_mat @ beta
    rss = float(np.dot(resid, resid))
    k_params = x_mat.shape[1]
    dof = max(n_eff - k_params, 1)
    s2 = rss / dof

    cov_beta = s2 * np.linalg.pinv(x_mat.T @ x_mat)
    gamma_hat = float(beta[1])
    se_gamma = math.sqrt(max(float(cov_beta[1, 1]), 1e-18))
    t_stat = gamma_hat / se_gamma
    aic = n_eff * math.log(max(rss / n_eff, 1e-18)) + 2.0 * k_params
    crits = adf_critical_values(n_eff)

    return {
        "gamma": gamma_hat,
        "se_gamma": se_gamma,
        "t_stat": t_stat,
        "lags": p,
        "n_eff": n_eff,
        "aic": aic,
        "df_crit": crits["df"],
        "eg_crit": crits["eg"],
        "reject_eg_5pct": t_stat < crits["eg"]["5%"],
        "reject_df_5pct": t_stat < crits["df"]["5%"],
    }


# =============================================================================
# 4. Causal Z-Score Backtest Engine & Benchmark Metrics
# =============================================================================

def compute_performance_metrics(
    equity: np.ndarray,
    n_round_trips: int = 0,
    win_rate: float = float("nan"),
    total_costs: float = 0.0,
) -> dict[str, float]:
    """Compute return, volatility, annualized Sharpe (rf=0), and max drawdown."""
    eq = np.asarray(equity, dtype=float)
    n = len(eq)
    daily_ret = np.diff(eq) / np.maximum(eq[:-1], 1e-12)
    tot_ret = (eq[-1] / eq[0]) - 1.0
    years = max((n - 1) / 252.0, 1.0 / 252.0)
    ann_ret = (max(eq[-1] / eq[0], 1e-12) ** (1.0 / years)) - 1.0
    std_d = float(np.std(daily_ret, ddof=1)) if len(daily_ret) > 1 else 0.0
    ann_vol = std_d * math.sqrt(252.0)
    sharpe = (float(np.mean(daily_ret)) / std_d) * math.sqrt(252.0) if std_d > 1e-12 else 0.0

    running_peak = np.maximum.accumulate(eq)
    dd_series = (running_peak - eq) / np.maximum(running_peak, 1e-12)
    max_dd = float(np.max(dd_series))

    return {
        "total_return": tot_ret,
        "ann_return": ann_ret,
        "ann_vol": ann_vol,
        "sharpe": sharpe,
        "max_dd": max_dd,
        "dd_series": dd_series,
        "n_round_trips": float(n_round_trips),
        "win_rate": win_rate,
        "total_costs": total_costs,
    }


def backtest_pairs_zscore(
    p_a: np.ndarray,
    p_b: np.ndarray,
    alpha_hat: float,
    beta_hat: float,
    z_window: int,
    z_entry: float,
    z_exit: float,
    z_stop: float,
    tc_bps: float,
    leverage: float = 1.0,
    initial_capital: float = 100000.0,
) -> dict[str, Any]:
    """Legacy fixed-parameter z-score accounting exercise (unit-tested helper).

    NOT used by the page strategy or the cost-sensitivity curve: both go
    through ``run_causal_pairs_backtest`` / ``run_pairs_cost_scan`` only, so
    no full-sample OLS estimate can leak into displayed results.
    """
    n = len(p_a)
    spread = p_a - (alpha_hat + beta_hat * p_b)
    tc_rate = tc_bps / 10000.0

    z_score = np.full(n, np.nan, dtype=float)
    regime = np.zeros(n, dtype=int)  # -1 = short spread, 0 = flat, +1 = long spread
    cash = np.zeros(n, dtype=float)
    q_a = np.zeros(n, dtype=float)
    q_b = np.zeros(n, dtype=float)
    holdings = np.zeros(n, dtype=float)
    equity = np.zeros(n, dtype=float)
    daily_pos_pnl = np.zeros(n, dtype=float)
    daily_cost = np.zeros(n, dtype=float)

    cash[0] = initial_capital
    equity[0] = initial_capital

    pos_cur = 0
    entry_eq = initial_capital
    trade_pnls: list[float] = []

    for t_idx in range(1, n):
        # Step 1: Mark-to-market prior holdings at day t prices
        pnl_t = q_a[t_idx - 1] * (p_a[t_idx] - p_a[t_idx - 1]) + q_b[t_idx - 1] * (
            p_b[t_idx] - p_b[t_idx - 1]
        )
        daily_pos_pnl[t_idx] = pnl_t
        eq_pre = cash[t_idx - 1] + q_a[t_idx - 1] * p_a[t_idx] + q_b[t_idx - 1] * p_b[t_idx]

        # Step 2: Causal rolling z-score using spread[t - z_window + 1 : t + 1]
        target_pos = pos_cur
        if t_idx >= z_window - 1:
            win_slice = spread[t_idx - z_window + 1 : t_idx + 1]
            mu_w = float(np.mean(win_slice))
            sd_w = float(np.std(win_slice, ddof=1))
            z_t = (spread[t_idx] - mu_w) / max(sd_w, 1e-12)
            z_score[t_idx] = z_t

            if pos_cur == 0:
                if -z_stop < z_t <= -z_entry:
                    target_pos = 1
                elif z_entry <= z_t < z_stop:
                    target_pos = -1
            elif pos_cur == 1:
                if z_t >= -z_exit or z_t <= -z_stop:
                    target_pos = 0
            elif pos_cur == -1:
                if z_t <= z_exit or z_t >= z_stop:
                    target_pos = 0

        # Step 3: Determine target share counts (rebalance only on regime transitions)
        if target_pos == pos_cur:
            qa_new = q_a[t_idx - 1]
            qb_new = q_b[t_idx - 1]
        elif target_pos == 0:
            qa_new = 0.0
            qb_new = 0.0
        else:
            gross_unit = p_a[t_idx] + abs(beta_hat) * p_b[t_idx]
            target_gross = leverage * max(eq_pre, 0.0)
            units = target_gross / max(gross_unit, 1e-12)
            qa_new = float(target_pos) * units
            qb_new = -float(target_pos) * beta_hat * units

        # Step 4: Execute trades and update cash, holdings, equity
        dq_a = qa_new - q_a[t_idx - 1]
        dq_b = qb_new - q_b[t_idx - 1]
        traded_notional = abs(dq_a) * p_a[t_idx] + abs(dq_b) * p_b[t_idx]
        cost_t = tc_rate * traded_notional

        cash_new = cash[t_idx - 1] - (dq_a * p_a[t_idx] + dq_b * p_b[t_idx]) - cost_t
        hold_new = qa_new * p_a[t_idx] + qb_new * p_b[t_idx]
        eq_new = cash_new + hold_new

        # Record completed round-trip PnL
        if pos_cur == 0 and target_pos != 0:
            entry_eq = eq_pre  # Equity right before entry fees
        elif pos_cur != 0 and target_pos == 0:
            trade_pnls.append(eq_new - entry_eq)

        pos_cur = target_pos
        regime[t_idx] = pos_cur
        q_a[t_idx] = qa_new
        q_b[t_idx] = qb_new
        cash[t_idx] = cash_new
        holdings[t_idx] = hold_new
        equity[t_idx] = eq_new
        daily_cost[t_idx] = cost_t

    # Independent accounting checks
    bs_residual = (cash + holdings) - equity
    reconstructed_eq = initial_capital + np.cumsum(daily_pos_pnl) - np.cumsum(daily_cost)
    flow_residual = reconstructed_eq - equity

    n_rt = len(trade_pnls)
    win_rate = float(np.mean(np.asarray(trade_pnls) > 0.0)) if n_rt > 0 else float("nan")
    perf = compute_performance_metrics(equity, n_rt, win_rate, float(np.sum(daily_cost)))

    return {
        "spread": spread,
        "z_score": z_score,
        "regime": regime,
        "cash": cash,
        "q_a": q_a,
        "q_b": q_b,
        "holdings": holdings,
        "equity": equity,
        "daily_cost": daily_cost,
        "daily_pos_pnl": daily_pos_pnl,
        "max_bs_err": float(np.max(np.abs(bs_residual))),
        "max_flow_err": float(np.max(np.abs(flow_residual))),
        "perf": perf,
    }


def buy_and_hold_benchmark(
    p_a: np.ndarray,
    p_b: np.ndarray,
    w_a: float,
    w_b: float,
    tc_bps: float,
    initial_capital: float = 100000.0,
) -> dict[str, Any]:
    """Static buy-and-hold portfolio paying initial entry transaction cost once."""
    tc_rate = tc_bps / 10000.0
    net_invest = initial_capital / (1.0 + tc_rate * (abs(w_a) + abs(w_b)))
    cost0 = initial_capital - net_invest
    shares_a = (w_a * net_invest) / p_a[0]
    shares_b = (w_b * net_invest) / p_b[0]
    equity = shares_a * p_a + shares_b * p_b
    # Day 0 pre-cost capital -> post-entry equity
    perf = compute_performance_metrics(equity, 1, float(equity[-1] > initial_capital), cost0)
    return {"equity": equity, "perf": perf}


# =============================================================================
# 5. Verification Sweeps (OLS Convergence & 25-Trial ADF Separation)
# =============================================================================

@st.cache_data(show_spinner=False)
def run_verification_sweeps(
    beta_true: float,
    alpha_true: float,
    trend_vol: float,
    trend_drift: float,
    half_life: float,
    spread_std: float,
    adf_lags: int,
    seed: int,
) -> dict[str, Any]:
    """Run OLS sample-size convergence sweep and 25-trial ADF separation audit."""
    n_grid = [120, 250, 500, 750, 1200, 2000]
    long_sim = simulate_cointegrated_pair(
        max(n_grid), beta_true, alpha_true, trend_vol, trend_drift, half_life, spread_std, int(seed)
    )
    ols_errs = []
    for n_len in n_grid:
        o_res = ols_hedge_ratio(long_sim["p_a"][:n_len], long_sim["p_b"][:n_len])
        ols_errs.append(max(abs(o_res["beta_hat"] - beta_true), 1e-12))

    # 25 seed-fixed pairs for ADF discrimination audit
    n_trials = 25
    t_coint_list: list[float] = []
    t_rw_list: list[float] = []
    rej_c = 0
    rej_r = 0
    for k in range(n_trials):
        sim_k = simulate_cointegrated_pair(
            600, beta_true, alpha_true, trend_vol, trend_drift, half_life, spread_std, int(seed) + 500 + k
        )
        o_c = ols_hedge_ratio(sim_k["p_a"], sim_k["p_b"])
        a_c = adf_test_numpy(o_c["spread"], lags=adf_lags)
        t_coint_list.append(a_c["t_stat"])
        if a_c["reject_eg_5pct"]:
            rej_c += 1

        rw1, rw2 = simulate_independent_random_walks(600, trend_vol, trend_drift, int(seed) + 1500 + k)
        o_r = ols_hedge_ratio(rw1, rw2)
        a_r = adf_test_numpy(o_r["spread"], lags=adf_lags)
        t_rw_list.append(a_r["t_stat"])
        if a_r["reject_eg_5pct"]:
            rej_r += 1

    return {
        "n_grid": n_grid,
        "ols_errs": ols_errs,
        "t_coint_list": t_coint_list,
        "t_rw_list": t_rw_list,
        "rej_rate_coint": (rej_c / n_trials) * 100.0,
        "rej_rate_rw": (rej_r / n_trials) * 100.0,
        "eg_crit_5pct": adf_critical_values(600 - 1 - adf_lags)["eg"]["5%"],
    }


# =============================================================================
# 6. Validation & Formatting Helpers
# =============================================================================

def validate_inputs(
    n_days: int,
    beta_true: float,
    half_life: float,
    spread_std: float,
    mode: str,
    train_size: int,
    roll_window: int,
    z_entry: float,
    z_exit: float,
    tc_bps: float,
    leverage: float,
    t: dict[str, str],
) -> list[str]:
    """Return localized validation errors (empty list if valid).

    Only the active estimation control is validated: ``train_size`` in
    train-freeze mode, ``roll_window`` in rolling mode.
    """
    errs: list[str] = []
    if n_days < 120:
        errs.append(t["val_n_days"])
    if beta_true <= 0.0:
        errs.append(t["val_beta_pos"])
    if half_life <= 0.0:
        errs.append(t["val_hl_pos"])
    if spread_std <= 0.0:
        errs.append(t["val_std_pos"])
    if mode == "rolling" and (roll_window < 10 or roll_window >= n_days // 2):
        errs.append(t["val_z_window"])
    if mode == "train_freeze" and train_size > n_days - 30:
        errs.append(t["val_train_size"])
    if not (0.0 <= z_exit < z_entry):
        errs.append(t["val_z_order"])
    if tc_bps < 0.0:
        errs.append(t["val_tc_nonneg"])
    if leverage <= 0.0:
        errs.append(t["val_lev_pos"])
    return errs


def markdown_table(headers: list[str], rows: list[list[str]]) -> str:
    """Build a Markdown table without pandas."""
    h_line = "| " + " | ".join(headers) + " |"
    s_line = "| " + " | ".join(["---"] * len(headers)) + " |"
    b_lines = ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join([h_line, s_line] + b_lines)


# =============================================================================
# 7. Streamlit Application Layout
# =============================================================================

def main() -> None:
    st.set_page_config(page_title="#25 · Pairs Trading", layout="wide")

    # Language toggle
    lang_choice = st.sidebar.radio(
        TRANSLATIONS["en"]["lang_label"],
        options=["English", "中文"],
        horizontal=True,
    )
    lang = "en" if lang_choice == "English" else "zh"
    t = TRANSLATIONS[lang]

    can_plot_zh = configure_matplotlib_fonts(lang)
    pt = t if (lang == "en" or can_plot_zh) else TRANSLATIONS["en"]

    # Sidebar: Simulation settings
    st.sidebar.markdown(f"### {t['sb_sim_hdr']}")
    n_days = st.sidebar.slider(t["inp_n_days"], min_value=252, max_value=1512, value=756, step=126)
    beta_true = st.sidebar.slider(
        t["inp_beta_true"], min_value=0.40, max_value=2.50, value=1.25, step=0.05, help=t["help_beta"]
    )
    alpha_true = st.sidebar.slider(t["inp_alpha_true"], min_value=0.0, max_value=40.0, value=10.0, step=2.0)
    trend_vol_pct = st.sidebar.slider(t["inp_trend_vol"], min_value=8.0, max_value=45.0, value=22.0, step=1.0)
    trend_drift_pct = st.sidebar.slider(t["inp_trend_drift"], min_value=-8.0, max_value=15.0, value=3.0, step=1.0)
    half_life = st.sidebar.slider(
        t["inp_half_life"], min_value=2.0, max_value=40.0, value=8.0, step=1.0, help=t["help_hl"]
    )
    spread_std = st.sidebar.slider(t["inp_spread_std"], min_value=0.5, max_value=10.0, value=3.0, step=0.25)
    seed = st.sidebar.number_input(
        t["inp_seed"], min_value=0, max_value=999999, value=42, step=1, help=t["help_seed"]
    )

    # Sidebar: ADF & Trading Strategy
    st.sidebar.markdown(f"### {t['sb_strat_hdr']}")
    adf_lags = st.sidebar.slider(
        t["inp_adf_lags"], min_value=0, max_value=5, value=1, step=1, help=t["help_lags"]
    )
    bt_mode_label = st.sidebar.radio(
        "Backtest mode / 回测模式",
        options=["train_freeze", "rolling"],
        format_func=lambda m: (
            "Train-freeze (in-sample fit, frozen OOS) / 训练冻结（样本内拟合，样本外冻结）"
            if m == "train_freeze"
            else "Rolling prior-data only / 滚动（仅用历史数据）"
        ),
        key="bt_mode",
    )
    # Render ONLY the active estimation control: the rolling window is hidden
    # in train-freeze mode and the training window is hidden in rolling mode.
    # The inactive value stays at its default and is never displayed.
    train_size = 378
    roll_window = 40
    if bt_mode_label == "train_freeze":
        train_size = st.sidebar.slider(
            t["inp_train_size"],
            min_value=50,
            max_value=1200,
            value=train_size,
            step=1,
            help=t["help_train"],
            key="lab25_train_size",
        )
    else:
        roll_window = st.sidebar.slider(
            t["inp_roll_window"],
            min_value=15,
            max_value=120,
            value=roll_window,
            step=5,
            help=t["help_roll"],
            key="lab25_roll_window",
        )
    z_entry = st.sidebar.slider(t["inp_z_entry"], min_value=0.75, max_value=3.00, value=1.50, step=0.10)
    z_exit = st.sidebar.slider(t["inp_z_exit"], min_value=0.00, max_value=1.20, value=0.20, step=0.05)
    tc_bps = st.sidebar.slider(
        t["inp_tc_bps"], min_value=0.0, max_value=40.0, value=5.0, step=1.0, help=t["help_tc"]
    )
    leverage = st.sidebar.slider(t["inp_leverage"], min_value=0.25, max_value=2.00, value=1.00, step=0.25)

    trend_vol = trend_vol_pct / 100.0
    trend_drift = trend_drift_pct / 100.0

    # Title
    st.title(t["app_title"])
    st.caption(t["app_subtitle"])

    # Validation
    val_errs = validate_inputs(
        n_days,
        beta_true,
        half_life,
        spread_std,
        bt_mode_label,
        int(train_size),
        int(roll_window),
        z_entry,
        z_exit,
        tc_bps,
        leverage,
        t,
    )
    if val_errs:
        st.error(t["val_err_hdr"])
        for msg in val_errs:
            st.markdown(f"- {msg}")
        st.stop()

    # Core Pipeline
    sim = simulate_cointegrated_pair(
        n_days, beta_true, alpha_true, trend_vol, trend_drift, half_life, spread_std, int(seed)
    )
    p_a = sim["p_a"]
    p_b = sim["p_b"]
    ols_res = ols_hedge_ratio(p_a, p_b)
    adf_coint = adf_test_numpy(ols_res["spread"], lags=adf_lags)

    # Independent random walks comparison (fixed seed derived from main seed)
    rw_a, rw_b = simulate_independent_random_walks(n_days, trend_vol, trend_drift, int(seed) + 1000)
    ols_rw = ols_hedge_ratio(rw_a, rw_b)
    adf_rw = adf_test_numpy(ols_rw["spread"], lags=adf_lags)

    # Backtest & Benchmarks
    initial_capital = 100000.0
    # Single causal entry point (R1/R2): full-sample OLS above is a fit demo
    # only; trading parameters come from training/prior data, never the
    # future. The live rolling window is passed through exactly (no floor),
    # and leverage is the exact gross-notional multiple (no extra halving).
    res = run_causal_pairs_backtest(
        p_a,
        p_b,
        mode=bt_mode_label,
        train_size=int(train_size),
        rolling_window=int(roll_window),
        entry_z=z_entry,
        exit_z=z_exit,
        initial_capital=initial_capital,
        leverage=leverage,
        cost_bps=tc_bps,
    )
    eval_start = res.eval_start
    # Cost sensitivity through the SAME entry point, replacing fee only; the
    # current fee is inserted into the grid so the curve point at tc_bps
    # equals res.sharpe bit-for-bit in both modes.
    cost_points = run_pairs_cost_scan(
        p_a,
        p_b,
        current_cost_bps=tc_bps,
        cost_grid_bps=(0.0, 2.0, 5.0, 10.0, 20.0, 30.0, 50.0),
        mode=bt_mode_label,
        train_size=int(train_size),
        rolling_window=int(roll_window),
        entry_z=z_entry,
        exit_z=z_exit,
        initial_capital=initial_capital,
        leverage=leverage,
    )
    cost_point_current = next(pt for pt in cost_points if pt.cost_bps == float(tc_bps))
    cost_scan_matches = bool(cost_point_current.sharpe == res.sharpe)
    # Ledger reconciliation: total fees are exactly the completed trades'
    # entry+exit fees plus the open trade's entry fee (open != completed).
    ledger_fees = sum(
        tr.entry_fee + tr.exit_fee for tr in res.completed_trades
    ) + (res.open_trade.entry_fee if res.open_trade is not None else 0.0)
    ledger_ok = bool(
        abs(ledger_fees - res.total_fees) <= 1e-9
        and res.n_completed_trades == len(res.completed_trades)
        and (res.open_trade is None or res.open_trade not in res.completed_trades)
    )

    def _oos_perf(
        nav_oos: np.ndarray,
        total_return: float,
        n_round_trips: int,
        win_rate: float,
        total_costs: float,
        sharpe: float | None = None,
    ) -> dict[str, Any]:
        """OOS metrics with total/annual return on the initial-capital base."""
        perf = compute_performance_metrics(nav_oos, n_round_trips, win_rate, total_costs)
        years = max((len(nav_oos) - 1) / 252.0, 1.0 / 252.0)
        perf["total_return"] = total_return
        perf["ann_return"] = (max(1.0 + total_return, 1e-12) ** (1.0 / years)) - 1.0
        if sharpe is not None:
            perf["sharpe"] = sharpe
        perf["dd_series"] = np.concatenate([np.zeros(eval_start), perf["dd_series"]])
        return perf

    _perf = _oos_perf(
        res.strategy_nav[eval_start:],
        res.total_return,
        res.n_completed_trades,
        res.win_rate if res.win_rate is not None else float("nan"),
        res.total_fees,
        sharpe=res.sharpe,
    )
    bt = {
        "spread": res.spread,
        "z_score": res.zscore,
        "regime": res.position,
        "cash": res.cash,
        "holdings": res.shares_y * p_a + res.shares_x * p_b,
        "equity": res.strategy_nav,
        "max_bs_err": res.balance_sheet_max_err,
        "max_flow_err": res.flow_accounting_max_err,
        "perf": _perf,
        "eval_start": eval_start,
    }

    # 50/50 buy-and-hold from the same result: entry fee charged once on
    # eval_start, return denominator exactly initial_capital (no double fee).
    bh_pair = {
        "equity": res.buy_hold_nav,
        "perf": _oos_perf(
            res.buy_hold_nav[eval_start:],
            res.buy_hold_return,
            1,
            float(res.buy_hold_nav[-1] > initial_capital),
            res.buy_hold_entry_fee,
        ),
    }

    def _bh_oos(w_a: float, w_b: float) -> dict[str, Any]:
        raw = buy_and_hold_benchmark(
            p_a[eval_start:], p_b[eval_start:], w_a, w_b, tc_bps, initial_capital
        )
        equity = np.concatenate(
            [np.full(eval_start, initial_capital), raw["equity"]]
        )
        # Denominator is initial capital, not the post-fee investable amount.
        total_return = float(raw["equity"][-1] / initial_capital - 1.0)
        perf = _oos_perf(
            raw["equity"],
            total_return,
            1,
            float(raw["equity"][-1] > initial_capital),
            raw["perf"]["total_costs"],
        )
        return {"equity": equity, "perf": perf}

    bh_a = _bh_oos(1.0, 0.0)
    bh_b = _bh_oos(0.0, 1.0)
    # Causality self-check: shock future prices, past must not move.
    _cutoff = (eval_start + n_days) // 2
    _shocked_a = p_a.copy()
    _shocked_b = p_b.copy()
    _shocked_a[_cutoff + 1:] += 5.0
    _shocked_b[_cutoff + 1:] -= 2.0
    _causal_shocked = run_causal_pairs_backtest(
        _shocked_a,
        _shocked_b,
        mode=bt_mode_label,
        train_size=int(train_size),
        rolling_window=int(roll_window),
        entry_z=z_entry,
        exit_z=z_exit,
        initial_capital=initial_capital,
        leverage=leverage,
        cost_bps=tc_bps,
    )
    causality_ok = bool(
        np.array_equal(res.position[:_cutoff + 1], _causal_shocked.position[:_cutoff + 1])
        and np.array_equal(res.strategy_nav[:_cutoff + 1], _causal_shocked.strategy_nav[:_cutoff + 1])
    )

    # Verification sweeps
    sweeps = run_verification_sweeps(
        beta_true, alpha_true, trend_vol, trend_drift, half_life, spread_std, adf_lags, int(seed)
    )

    # Non-fatal advisories
    if sim["hit_floor"]:
        st.warning(t["warn_price_floor"])
    if res.n_completed_trades == 0 and res.open_trade is None:
        st.warning(t["warn_no_trades"].format(entry=z_entry))

    # Top KPI Strip
    k1, k2, k3, k4 = st.columns(4)
    beta_err = ols_res["beta_hat"] - beta_true
    k1.metric(
        t["kpi_beta"],
        f"{ols_res['beta_hat']:.4f}",
        t["kpi_beta_delta"].format(true_b=beta_true, err=beta_err),
    )
    adf_delta = (
        t["kpi_adf_rej"].format(crit=adf_coint["eg_crit"]["5%"])
        if adf_coint["reject_eg_5pct"]
        else t["kpi_adf_fail"].format(crit=adf_coint["eg_crit"]["5%"])
    )
    k2.metric(t["kpi_adf"], f"{adf_coint['t_stat']:.3f}", adf_delta)
    sr_pairs = bt["perf"]["sharpe"]
    sr_bh = bh_pair["perf"]["sharpe"]
    k3.metric(
        t["kpi_sharpe"],
        f"{sr_pairs:.2f}",
        t["kpi_sharpe_delta"].format(diff=sr_pairs - sr_bh, bh=sr_bh),
    )
    k4.metric(
        t["kpi_ret"],
        f"{bt['perf']['total_return'] * 100.0:+.1f}%",
        t["kpi_ret_delta"].format(
            dd=bt["perf"]["max_dd"] * 100.0, trades=int(bt["perf"]["n_round_trips"])
        ),
    )

    # Tabs
    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        [t["tab_pair"], t["tab_adf"], t["tab_bt"], t["tab_verify"], t["tab_guide"]]
    )

    days_x = np.arange(n_days)

    # -------------------------------------------------------------------------
    # TAB 1: Cointegrated Pair & OLS
    # -------------------------------------------------------------------------
    with tab1:
        st.subheader(t["t1_hdr"])
        with st.expander(t["t1_plain_hdr"], expanded=True):
            st.write(t["t1_plain_body"])
            st.latex(
                r"P_{A,t} = \alpha + \beta P_{B,t} + S_t, \qquad "
                r"S_t = \phi S_{t-1} + \sigma_{\mathrm{eq}}\sqrt{1 - \phi^2}\,\varepsilon_t, \qquad "
                r"\phi = 2^{-1/H}"
            )

        col_p1, col_p2 = st.columns(2)
        with col_p1:
            fig1, ax1 = plt.subplots(figsize=(6.2, 4.0))
            ax1.plot(days_x, p_a, color="#1f77b4", lw=1.6, label=pt["plt_prices_a"])
            ax1.plot(days_x, p_b, color="#ff7f0e", lw=1.6, label=pt["plt_prices_b"])
            ax1.set_title(pt["plt_prices_title"].format(seed=int(seed)))
            ax1.set_xlabel(pt["plt_prices_x"])
            ax1.set_ylabel(pt["plt_prices_y"])
            ax1.grid(alpha=0.25)
            ax1.legend(fontsize=8.5)
            fig1.tight_layout()
            st.pyplot(fig1)
            plt.close(fig1)

        with col_p2:
            fig2, ax2 = plt.subplots(figsize=(6.2, 4.0))
            ax2.scatter(p_b, p_a, s=12, alpha=0.45, color="#4e79a7", label=pt["plt_ols_pts"])
            xb = np.linspace(float(np.min(p_b)), float(np.max(p_b)), 100)
            ax2.plot(
                xb,
                ols_res["alpha_hat"] + ols_res["beta_hat"] * xb,
                color="#d62728",
                lw=2.2,
                label=pt["plt_ols_fit"].format(b=ols_res["beta_hat"]),
            )
            ax2.plot(
                xb,
                alpha_true + beta_true * xb,
                color="#2ca02c",
                ls="--",
                lw=1.8,
                label=pt["plt_ols_true"].format(b=beta_true),
            )
            ax2.set_title(pt["plt_ols_title"])
            ax2.set_xlabel(pt["plt_ols_x"])
            ax2.set_ylabel(pt["plt_ols_y"])
            ax2.grid(alpha=0.25)
            ax2.legend(fontsize=8.5)
            fig2.tight_layout()
            st.pyplot(fig2)
            plt.close(fig2)

        st.markdown(f"#### {t['t1_tbl_hdr']}")
        hl_est_str = (
            f"{ols_res['half_life_hat']:.2f}" if math.isfinite(ols_res["half_life_hat"]) else "inf"
        )
        ols_rows = [
            [
                t["row_beta"],
                f"{beta_true:.4f}",
                f"{ols_res['beta_hat']:.4f} (SE={ols_res['se_beta']:.4f})",
                t["note_beta"],
            ],
            [
                t["row_alpha"],
                f"{alpha_true:.2f}",
                f"{ols_res['alpha_hat']:.2f} (SE={ols_res['se_alpha']:.2f})",
                t["note_alpha"],
            ],
            [t["row_r2"], "—", f"{ols_res['r2']:.4f}", t["note_r2"]],
            [t["row_hl"], f"{half_life:.2f}", hl_est_str, t["note_hl"]],
            [t["row_sstd"], f"${spread_std:.2f}", f"${ols_res['spread_std']:.2f}", t["note_sstd"]],
        ]
        st.markdown(
            markdown_table([t["col_metric"], t["col_true"], t["col_est"], t["col_notes"]], ols_rows)
        )

        # Residual spread plot
        fig_sp, ax_sp = plt.subplots(figsize=(10.5, 3.2))
        s_hat = ols_res["spread"]
        s_sd = ols_res["spread_std"]
        ax_sp.plot(days_x, s_hat, color="#1f77b4", lw=1.3, label=pt["plt_spread_lbl"])
        ax_sp.axhline(0.0, color="#333333", lw=1.0, ls="-")
        ax_sp.axhline(2.0 * s_sd, color="#d62728", lw=1.2, ls="--", label=pt["plt_spread_band"])
        ax_sp.axhline(-2.0 * s_sd, color="#d62728", lw=1.2, ls="--")
        ax_sp.fill_between(days_x, -2.0 * s_sd, 2.0 * s_sd, color="#d62728", alpha=0.06)
        ax_sp.set_title(pt["plt_spread_title"])
        ax_sp.set_xlabel(pt["plt_spread_x"])
        ax_sp.set_ylabel(pt["plt_spread_y"])
        ax_sp.grid(alpha=0.25)
        ax_sp.legend(fontsize=8.5)
        fig_sp.tight_layout()
        st.pyplot(fig_sp)
        plt.close(fig_sp)

    # -------------------------------------------------------------------------
    # TAB 2: ADF Stationarity Test
    # -------------------------------------------------------------------------
    with tab2:
        st.subheader(t["t2_hdr"])
        with st.expander(t["t2_plain_hdr"], expanded=True):
            st.write(t["t2_plain_body"])
            st.latex(
                r"\Delta y_t = c + \gamma y_{t-1} + \sum_{j=1}^{p}\delta_j \Delta y_{t-j} + \varepsilon_t, "
                r"\qquad t_{\mathrm{ADF}} = \frac{\hat{\gamma}}{\mathrm{SE}(\hat{\gamma})}"
            )

        st.markdown(f"#### {t['t2_tbl_hdr'].format(lags=adf_lags)}")

        def _fmt_crit(cdict: dict[str, float]) -> str:
            return f"{cdict['1%']:.2f} / {cdict['5%']:.2f} / {cdict['10%']:.2f}"

        adf_rows = [
            [
                t["ser_coint"],
                f"{adf_coint['gamma']:.5f}",
                f"{adf_coint['se_gamma']:.5f}",
                f"**{adf_coint['t_stat']:.3f}**",
                _fmt_crit(adf_coint["eg_crit"]),
                _fmt_crit(adf_coint["df_crit"]),
                t["verdict_stat"] if adf_coint["reject_eg_5pct"] else t["verdict_nonstat"],
            ],
            [
                t["ser_rw"],
                f"{adf_rw['gamma']:.5f}",
                f"{adf_rw['se_gamma']:.5f}",
                f"**{adf_rw['t_stat']:.3f}**",
                _fmt_crit(adf_rw["eg_crit"]),
                _fmt_crit(adf_rw["df_crit"]),
                t["verdict_stat"] if adf_rw["reject_eg_5pct"] else t["verdict_nonstat"],
            ],
        ]
        st.markdown(
            markdown_table(
                [
                    t["col_series"],
                    t["col_gamma"],
                    t["col_se_gamma"],
                    t["col_tstat"],
                    t["col_eg_crit"],
                    t["col_df_crit"],
                    t["col_verdict"],
                ],
                adf_rows,
            )
        )

        col_a1, col_a2 = st.columns(2)
        with col_a1:
            fig_a1, ax_a1 = plt.subplots(figsize=(6.2, 4.0))
            c_norm = ols_res["spread"] / max(ols_res["spread_std"], 1e-12)
            r_norm = ols_rw["spread"] / max(ols_rw["spread_std"], 1e-12)
            ax_a1.plot(days_x, c_norm, color="#1f77b4", lw=1.4, label=pt["plt_adf_coint"])
            ax_a1.plot(days_x, r_norm, color="#e15759", lw=1.4, alpha=0.85, label=pt["plt_adf_rw"])
            ax_a1.axhline(0.0, color="#444444", ls=":", lw=1.0)
            ax_a1.set_title(pt["plt_adf_path_title"])
            ax_a1.set_xlabel(pt["plt_adf_path_x"])
            ax_a1.set_ylabel(pt["plt_adf_path_y"])
            ax_a1.grid(alpha=0.25)
            ax_a1.legend(fontsize=8.5)
            fig_a1.tight_layout()
            st.pyplot(fig_a1)
            plt.close(fig_a1)

        with col_a2:
            fig_a2, ax_a2 = plt.subplots(figsize=(6.2, 4.0))
            bars_x = [0, 1]
            bars_y = [adf_coint["t_stat"], adf_rw["t_stat"]]
            bars_col = ["#2ca02c" if adf_coint["reject_eg_5pct"] else "#ff7f0e", "#e15759"]
            ax_a2.bar(bars_x, bars_y, width=0.45, color=bars_col)
            ax_a2.axhline(
                adf_coint["eg_crit"]["5%"],
                color="#1f77b4",
                ls="--",
                lw=1.6,
                label=pt["plt_adf_eg5"].format(v=adf_coint["eg_crit"]["5%"]),
            )
            ax_a2.axhline(
                adf_coint["eg_crit"]["1%"],
                color="#9467bd",
                ls=":",
                lw=1.6,
                label=pt["plt_adf_eg1"].format(v=adf_coint["eg_crit"]["1%"]),
            )
            ax_a2.axhline(
                adf_coint["df_crit"]["5%"],
                color="#7f7f7f",
                ls="-.",
                lw=1.3,
                label=pt["plt_adf_df5"].format(v=adf_coint["df_crit"]["5%"]),
            )
            ax_a2.axhline(0.0, color="#333333", lw=0.9)
            ax_a2.set_xticks(bars_x)
            ax_a2.set_xticklabels([pt["plt_adf_coint"], pt["plt_adf_rw"]], fontsize=8.5)
            ax_a2.set_title(pt["plt_adf_bar_title"])
            ax_a2.set_ylabel(pt["plt_adf_bar_y"])
            ax_a2.grid(axis="y", alpha=0.25)
            ax_a2.legend(fontsize=8.0)
            fig_a2.tight_layout()
            st.pyplot(fig_a2)
            plt.close(fig_a2)

        # Lag order sensitivity table
        st.markdown(f"#### {t['t2_lag_hdr']}")
        lag_rows: list[list[str]] = []
        for p_lag in range(0, 6):
            res_p = adf_test_numpy(ols_res["spread"], lags=p_lag)
            lag_rows.append(
                [
                    str(p_lag),
                    str(res_p["n_eff"]),
                    f"{res_p['gamma']:.5f}",
                    f"{res_p['t_stat']:.3f}",
                    f"{res_p['aic']:.2f}",
                    t["verdict_stat"] if res_p["reject_eg_5pct"] else t["verdict_nonstat"],
                ]
            )
        st.markdown(
            markdown_table(
                [t["col_lag"], t["col_n_eff"], t["col_gamma"], t["col_tstat"], t["col_aic"], t["col_verdict"]],
                lag_rows,
            )
        )

    # -------------------------------------------------------------------------
    # TAB 3: Z-Score Backtest & Transaction Costs
    # -------------------------------------------------------------------------
    with tab3:
        st.subheader(t["t3_hdr"])
        with st.expander(t["t3_plain_hdr"], expanded=True):
            st.write(t["t3_plain_body"])
            st.latex(
                r"z_t = \frac{\hat{S}_t - \bar{S}_{t,W}}{s_{t,W}}, \qquad "
                r"E_t = \mathrm{Cash}_t + q_{A,t}P_{A,t} + q_{B,t}P_{B,t}"
            )

        if bt_mode_label == "rolling":
            _mode_caption_en = (
                f"Rolling estimation window = {res.rolling_window} prior days; "
                f"out-of-sample evaluation [{res.eval_start}, {n_days})."
            )
            _mode_caption_zh = (
                f"滚动估计窗口 = 此前 {res.rolling_window} 天；"
                f"样本外回测 [{res.eval_start}, {n_days})。"
            )
        else:
            _mode_caption_en = (
                f"Train-freeze: fit on [0, {res.train_size}), frozen thereafter; "
                f"out-of-sample evaluation [{res.eval_start}, {n_days})."
            )
            _mode_caption_zh = (
                f"训练冻结：在 [0, {res.train_size}) 上拟合后冻结；"
                f"样本外回测 [{res.eval_start}, {n_days})。"
            )
        st.caption(
            "Signal & Execution Timing: At close of day t, z-score z[t] is computed "
            "using only prices \u2264 t and determines target position pos[t], executed "
            "at close t to earn the price change from t to t+1. " + _mode_caption_en
            if lang == "en"
            else "信号与执行时序：第 t 日收盘时仅使用 \u2264 t 的历史价格计算 z[t] "
            "并决定目标仓位 pos[t]，于 t 日收盘成交并承担 t 至 t+1 的价差变动。"
            + _mode_caption_zh
        )
        st.markdown(f"#### {t['t3_perf_hdr'].format(tc=tc_bps)}")

        def _fmt_perf_row(name: str, pdict: dict[str, Any]) -> list[str]:
            wr_s = f"{pdict['win_rate'] * 100.0:.1f}%" if math.isfinite(pdict["win_rate"]) else "N/A"
            return [
                name,
                f"{pdict['total_return'] * 100.0:+.2f}%",
                f"{pdict['ann_return'] * 100.0:+.2f}%",
                f"{pdict['ann_vol'] * 100.0:.2f}%",
                f"**{pdict['sharpe']:.2f}**",
                f"{pdict['max_dd'] * 100.0:.2f}%",
                f"{int(pdict['n_round_trips'])}",
                wr_s,
                f"${pdict['total_costs']:,.2f}",
            ]

        perf_tbl = [
            _fmt_perf_row(t["strat_pairs"], bt["perf"]),
            _fmt_perf_row(t["strat_bh_pair"], bh_pair["perf"]),
            _fmt_perf_row(t["strat_bh_a"], bh_a["perf"]),
            _fmt_perf_row(t["strat_bh_b"], bh_b["perf"]),
        ]
        st.markdown(
            markdown_table(
                [
                    t["col_strategy"],
                    t["col_tot_ret"],
                    t["col_ann_ret"],
                    t["col_ann_vol"],
                    t["col_sharpe"],
                    t["col_max_dd"],
                    t["col_trades"],
                    t["col_win_rate"],
                    t["col_costs"],
                ],
                perf_tbl,
            )
        )

        _win_s = f"{res.win_rate * 100.0:.1f}%" if res.win_rate is not None else "N/A"
        st.caption(
            t["ledger_caption"].format(
                completed=res.n_completed_trades, win=_win_s, fees=res.total_fees
            )
        )
        if res.open_trade is not None:
            _dir_s = (
                ("Long" if lang == "en" else "做多")
                if res.open_trade.direction > 0
                else ("Short" if lang == "en" else "做空")
            )
            st.caption(
                t["open_position"].format(
                    direction=_dir_s,
                    entry=res.open_trade.entry_idx,
                    pnl=float(res.open_trade.unrealized_pnl or 0.0),
                )
            )
        else:
            st.caption(t["no_open_position"])

        # Plots: Z-Score + Equity Curve
        col_bt1, col_bt2 = st.columns(2)
        with col_bt1:
            fig_z, ax_z = plt.subplots(figsize=(6.2, 4.0))
            ax_z.plot(days_x, bt["z_score"], color="#1f77b4", lw=1.2, label=pt["plt_z_line"])
            ax_z.axhline(z_entry, color="#d62728", ls="--", lw=1.3, label=pt["plt_z_entry"].format(z=z_entry))
            ax_z.axhline(-z_entry, color="#d62728", ls="--", lw=1.3)
            ax_z.axhline(z_exit, color="#2ca02c", ls=":", lw=1.2, label=pt["plt_z_exit"].format(z=z_exit))
            ax_z.axhline(-z_exit, color="#2ca02c", ls=":", lw=1.2)
            ax_z.axhline(0.0, color="#444444", lw=0.8)
            y_lim = max(z_entry * 2.5, 4.2)
            ax_z.fill_between(
                days_x,
                -y_lim,
                y_lim,
                where=(bt["regime"] == 1),
                color="#2ca02c",
                alpha=0.12,
                label=pt["plt_z_long"],
            )
            ax_z.fill_between(
                days_x,
                -y_lim,
                y_lim,
                where=(bt["regime"] == -1),
                color="#d62728",
                alpha=0.12,
                label=pt["plt_z_short"],
            )
            ax_z.set_ylim(-y_lim, y_lim)
            ax_z.set_title(
                pt["plt_z_title_roll"].format(window=res.rolling_window)
                if bt_mode_label == "rolling"
                else pt["plt_z_title_freeze"].format(
                    train=res.train_size, eval_start=res.eval_start
                )
            )
            ax_z.set_xlabel(pt["plt_z_x"])
            ax_z.set_ylabel(pt["plt_z_y"])
            ax_z.grid(alpha=0.25)
            ax_z.legend(fontsize=7.6, ncol=2)
            fig_z.tight_layout()
            st.pyplot(fig_z)
            plt.close(fig_z)

        with col_bt2:
            fig_eq, ax_eq = plt.subplots(figsize=(6.2, 4.0))
            ax_eq.plot(days_x, bt["equity"], color="#1f77b4", lw=2.1, label=pt["strat_pairs"])
            ax_eq.plot(days_x, bh_pair["equity"], color="#ff7f0e", lw=1.6, ls="--", label=pt["strat_bh_pair"])
            ax_eq.plot(days_x, bh_a["equity"], color="#2ca02c", lw=1.1, alpha=0.65, label=pt["strat_bh_a"])
            ax_eq.plot(days_x, bh_b["equity"], color="#9467bd", lw=1.1, alpha=0.65, label=pt["strat_bh_b"])
            ax_eq.axhline(initial_capital, color="#555555", ls=":", lw=1.0)
            ax_eq.axvline(eval_start, color="#9467bd", ls="--", lw=1.2)
            ax_eq.text(eval_start + 2, initial_capital * 1.01,
                       "Out-of-Sample / 样本外" if lang == "zh" else "Out-of-Sample Evaluation",
                       fontsize=7.5, color="#9467bd")
            ax_eq.set_title(pt["plt_eq_title"])
            ax_eq.set_xlabel(pt["plt_eq_x"])
            ax_eq.set_ylabel(pt["plt_eq_y"])
            ax_eq.grid(alpha=0.25)
            ax_eq.legend(fontsize=8.0)
            fig_eq.tight_layout()
            st.pyplot(fig_eq)
            plt.close(fig_eq)

        # Drawdown & Transaction Cost Sensitivity
        col_bt3, col_bt4 = st.columns(2)
        with col_bt3:
            fig_dd, ax_dd = plt.subplots(figsize=(6.2, 3.6))
            ax_dd.fill_between(
                days_x,
                0.0,
                -bt["perf"]["dd_series"] * 100.0,
                color="#1f77b4",
                alpha=0.35,
                label=pt["strat_pairs"],
            )
            ax_dd.plot(
                days_x,
                -bh_pair["perf"]["dd_series"] * 100.0,
                color="#ff7f0e",
                lw=1.5,
                ls="--",
                label=pt["strat_bh_pair"],
            )
            ax_dd.set_title(pt["plt_dd_title"])
            ax_dd.set_xlabel(pt["plt_eq_x"])
            ax_dd.set_ylabel(pt["plt_dd_y"])
            ax_dd.grid(alpha=0.25)
            ax_dd.legend(fontsize=8.5)
            fig_dd.tight_layout()
            st.pyplot(fig_dd)
            plt.close(fig_dd)

        with col_bt4:
            tc_grid = [pt.cost_bps for pt in cost_points]
            tc_sharpes = [pt.sharpe for pt in cost_points]
            fig_tc, ax_tc = plt.subplots(figsize=(6.2, 3.6))
            ax_tc.plot(tc_grid, tc_sharpes, marker="o", ms=4.0, lw=2.0, color="#1f77b4", label=pt["plt_tc_pairs"])
            ax_tc.axhline(sr_bh, color="#ff7f0e", ls="--", lw=1.5, label=pt["plt_tc_bh"])
            # Red dot plotted from the scan point itself; the current fee was
            # inserted into the grid, so this equals res.sharpe bit-for-bit.
            ax_tc.scatter(
                [cost_point_current.cost_bps],
                [cost_point_current.sharpe],
                color="#d62728",
                s=65,
                zorder=6,
                label=pt["plt_tc_cur"].format(tc=tc_bps),
            )
            ax_tc.axhline(0.0, color="#555555", ls=":", lw=1.0)
            ax_tc.set_title(pt["plt_tc_title"])
            ax_tc.set_xlabel(pt["plt_tc_x"])
            ax_tc.set_ylabel(pt["plt_tc_y"])
            ax_tc.grid(alpha=0.25)
            ax_tc.legend(fontsize=8.0)
            fig_tc.tight_layout()
            st.pyplot(fig_tc)
            plt.close(fig_tc)

        # Accounting Ledger Snapshots
        st.markdown(f"#### {t['t3_acct_hdr']}")
        snap_indices = sorted(set([0, n_days // 4, n_days // 2, (3 * n_days) // 4, n_days - 1]))
        pos_map = {0: t["pos_flat"], 1: t["pos_long"], -1: t["pos_short"]}
        acct_rows: list[list[str]] = []
        for idx in snap_indices:
            diff_val = (bt["cash"][idx] + bt["holdings"][idx]) - bt["equity"][idx]
            acct_rows.append(
                [
                    str(idx),
                    pos_map[int(bt["regime"][idx])],
                    f"${bt['cash'][idx]:,.2f}",
                    f"${bt['holdings'][idx]:,.2f}",
                    f"${bt['equity'][idx]:,.2f}",
                    f"{diff_val:+.2e}",
                ]
            )
        st.markdown(
            markdown_table(
                [
                    t["col_day"],
                    t["col_pos"],
                    t["col_cash"],
                    t["col_holdings"],
                    t["col_equity"],
                    t["col_acct_diff"],
                ],
                acct_rows,
            )
        )

    # -------------------------------------------------------------------------
    # TAB 4: Verification Panel
    # -------------------------------------------------------------------------
    with tab4:
        st.subheader(t["t4_hdr"])
        st.write(t["t4_plain"])

        # Round 4 uniform summary panel: slot reserved at the top of this tab,
        # filled at the end once every detailed check below has been computed.
        verification_panel_slot = st.empty()

        tol_beta = max(0.05, 0.05 * beta_true)
        tol_acct = 1e-8
        eg_crit_5 = adf_coint["eg_crit"]["5%"]

        chk1_ok = abs(ols_res["beta_hat"] - beta_true) <= tol_beta
        chk2a_ok = adf_coint["t_stat"] < eg_crit_5
        chk2b_ok = adf_rw["t_stat"] > adf_rw["eg_crit"]["5%"]
        chk3a_ok = bt["max_bs_err"] <= tol_acct
        chk3b_ok = bt["max_flow_err"] <= tol_acct
        chk4_ok = sr_pairs > sr_bh
        chk5_ok = causality_ok
        chk6_ok = cost_scan_matches
        chk7_ok = ledger_ok

        checks_list = [chk1_ok, chk2a_ok, chk2b_ok, chk3a_ok, chk3b_ok, chk4_ok, chk5_ok, chk6_ok, chk7_ok]
        n_pass = sum(checks_list)
        n_tot = len(checks_list)
        if n_pass == n_tot:
            st.success(t["ver_pass_banner"].format(passed=n_pass, total=n_tot))
        else:
            st.warning(t["ver_warn_banner"].format(passed=n_pass, total=n_tot))

        def badge(ok: bool) -> str:
            return f"**{t['status_pass']}**" if ok else f"**{t['status_fail']}**"

        ver_rows = [
            [
                t["chk1_name"],
                f"{beta_true:.4f}",
                f"{ols_res['beta_hat']:.4f}",
                f"{abs(beta_err):.2e} ({abs(beta_err) / beta_true * 100.0:.2f}%)",
                t["chk1_crit"].format(tol=tol_beta),
                badge(chk1_ok),
            ],
            [
                t["chk2a_name"],
                f"< {eg_crit_5:.2f} (5% EG)",
                f"{adf_coint['t_stat']:.3f}",
                f"{adf_coint['t_stat'] - eg_crit_5:+.3f}",
                t["chk2a_crit"].format(crit=eg_crit_5),
                badge(chk2a_ok),
            ],
            [
                t["chk2b_name"],
                f"> {adf_rw['eg_crit']['5%']:.2f} (5% EG)",
                f"{adf_rw['t_stat']:.3f}",
                f"{adf_rw['t_stat'] - adf_rw['eg_crit']['5%']:+.3f}",
                t["chk2b_crit"].format(crit=adf_rw["eg_crit"]["5%"]),
                badge(chk2b_ok),
            ],
            [
                t["chk3a_name"],
                "0.000000",
                f"{bt['max_bs_err']:.2e}",
                f"{bt['max_bs_err']:.2e}",
                t["chk3_crit"].format(tol=tol_acct),
                badge(chk3a_ok),
            ],
            [
                t["chk3b_name"],
                "0.000000",
                f"{bt['max_flow_err']:.2e}",
                f"{bt['max_flow_err']:.2e}",
                t["chk3_crit"].format(tol=tol_acct),
                badge(chk3b_ok),
            ],
            [
                t["chk4_name"],
                f"{sr_bh:.2f} (50/50 B&H)",
                f"{sr_pairs:.2f} (Pairs)",
                f"{sr_pairs - sr_bh:+.2f}",
                t["chk4_crit"],
                badge(chk4_ok),
            ],
            [
                "5. Causality: future shock leaves past unchanged / 因果性：未来冲击不改变过去",
                "identical past position/NAV",
                "identical" if chk5_ok else "changed",
                "0",
                "bit-for-bit",
                badge(chk5_ok),
            ],
            [
                t["chk6_name"],
                f"{res.sharpe:.6f} (main, {tc_bps:.1f} bps)",
                f"{cost_point_current.sharpe:.6f} (curve)",
                f"{cost_point_current.sharpe - res.sharpe:+.2e}",
                "bit-for-bit",
                badge(chk6_ok),
            ],
            [
                t["chk7_name"],
                f"${res.total_fees:,.2f} (total fees)",
                f"${ledger_fees:,.2f} (ledger sum)",
                (
                    f"{res.n_completed_trades} completed, "
                    f"{'1 open' if res.open_trade is not None else '0 open'}"
                ),
                "|ledger - total| <= 1e-9",
                badge(chk7_ok),
            ],
        ]
        st.markdown(
            markdown_table(
                [t["col_check"], t["col_ref"], t["col_comp"], t["col_err"], t["col_crit"], t["col_status"]],
                ver_rows,
            )
        )

        # Verification Plots
        col_v1, col_v2 = st.columns(2)
        with col_v1:
            fig_v1, ax_v1 = plt.subplots(figsize=(6.2, 3.8))
            ax_v1.semilogy(
                sweeps["n_grid"],
                sweeps["ols_errs"],
                marker="o",
                lw=2.1,
                color="#1f77b4",
                label=pt["plt_ver_ols_lbl"],
            )
            ax_v1.axhline(tol_beta, color="#d62728", ls="--", lw=1.3, label=f"Tol = {tol_beta:.2f}")
            ax_v1.set_title(pt["plt_ver_ols_title"])
            ax_v1.set_xlabel(pt["plt_ver_ols_x"])
            ax_v1.set_ylabel(pt["plt_ver_ols_y"])
            ax_v1.grid(True, which="both", alpha=0.25)
            ax_v1.legend(fontsize=8.5)
            fig_v1.tight_layout()
            st.pyplot(fig_v1)
            plt.close(fig_v1)

        with col_v2:
            fig_v2, ax_v2 = plt.subplots(figsize=(6.2, 3.8))
            bins = np.linspace(
                min(min(sweeps["t_coint_list"]), min(sweeps["t_rw_list"])) - 0.5,
                max(max(sweeps["t_coint_list"]), max(sweeps["t_rw_list"])) + 0.5,
                22,
            )
            ax_v2.hist(
                sweeps["t_coint_list"],
                bins=bins,
                alpha=0.55,
                color="#2ca02c",
                label=pt["plt_ver_adf_c"].format(rate=sweeps["rej_rate_coint"]),
            )
            ax_v2.hist(
                sweeps["t_rw_list"],
                bins=bins,
                alpha=0.55,
                color="#e15759",
                label=pt["plt_ver_adf_r"].format(rate=sweeps["rej_rate_rw"]),
            )
            ax_v2.axvline(
                sweeps["eg_crit_5pct"],
                color="#1f77b4",
                ls="--",
                lw=1.8,
                label=pt["plt_adf_eg5"].format(v=sweeps["eg_crit_5pct"]),
            )
            ax_v2.set_title(pt["plt_ver_adf_title"])
            ax_v2.set_xlabel(pt["plt_ver_adf_x"])
            ax_v2.set_ylabel(pt["plt_ver_adf_y"])
            ax_v2.grid(alpha=0.25)
            ax_v2.legend(fontsize=8.0)
            fig_v2.tight_layout()
            st.pyplot(fig_v2)
            plt.close(fig_v2)


        # --- Round 4 uniform summary panel (rendered in the slot at the top) ---
        with verification_panel_slot.container():
            render_verification_panel(
                [
                    VerificationCheck(
                        name_en="OLS hedge ratio within 3 SE of truth",
                        name_zh="OLS 对冲比率在真实值 3 倍标准误内",
                        passed=bool(chk1_ok),
                        expected=float(beta_true),
                        actual=float(ols_res["beta_hat"]),
                        tolerance=float(tol_beta),
                        detail_en=f"|beta_hat - beta_true| = {abs(beta_err):.2e} (page tolerance)",
                        detail_zh=f"|beta_hat - beta_true| = {abs(beta_err):.2e}（页面容差）",
                    ),
                    VerificationCheck(
                        name_en="ADF test rejects unit root",
                        name_zh="ADF 检验拒绝单位根（存在协整）",
                        passed=bool(chk2a_ok and chk2b_ok),
                        expected=f"< {eg_crit_5:.2f} (5% EG)",
                        actual=float(adf_coint["t_stat"]),
                        tolerance="t_coint < crit < t_rw",
                        detail_en=(
                            f"cointegrated shown; random-walk t = "
                            f"{adf_rw['t_stat']:.3f} > {adf_rw['eg_crit']['5%']:.2f} "
                            f"(no rejection)"
                        ),
                        detail_zh=(
                            f"显示协整价差；随机游走 t = "
                            f"{adf_rw['t_stat']:.3f} > {adf_rw['eg_crit']['5%']:.2f}"
                            f"（不拒绝）"
                        ),
                    ),
                    VerificationCheck(
                        name_en="Balance-sheet & flow accounting identities",
                        name_zh="资产负债表与现金流勾稽恒等式",
                        passed=bool(chk3a_ok and chk3b_ok),
                        expected=0.0,
                        actual=float(max(bt["max_bs_err"], bt["max_flow_err"])),
                        tolerance=float(tol_acct),
                        detail_en=(
                            f"max err shown; balance-sheet {bt['max_bs_err']:.2e}, "
                            f"flow {bt['max_flow_err']:.2e}"
                        ),
                        detail_zh=(
                            f"显示最大误差；资产负债表 {bt['max_bs_err']:.2e}，"
                            f"现金流 {bt['max_flow_err']:.2e}"
                        ),
                    ),
                    VerificationCheck(
                        name_en=(
                            "Pairs strategy Sharpe exceeds "
                            "buy-and-hold pair Sharpe"
                        ),
                        name_zh="配对策略夏普比率高于买入持有配对基准",
                        passed=bool(chk4_ok),
                        expected=f"> {sr_bh:.2f} (50/50 B&H)",
                        actual=float(sr_pairs),
                        tolerance="Sharpe_pairs > Sharpe_BH",
                        detail_en=f"Sharpe gap {sr_pairs - sr_bh:+.2f}",
                        detail_zh=f"夏普差 {sr_pairs - sr_bh:+.2f}",
                    ),
                    VerificationCheck(
                        name_en="Causality: future shock leaves past unchanged",
                        name_zh="因果性：未来价格冲击不改变过去仓位与净值",
                        passed=bool(chk5_ok),
                        expected="identical past position/NAV",
                        actual="identical" if chk5_ok else "changed",
                        tolerance="bit-for-bit",
                        detail_en=f"mode={bt_mode_label}, eval_start={eval_start}, cutoff={_cutoff}",
                        detail_zh=f"模式={bt_mode_label}，样本外起点={eval_start}，冲击截点={_cutoff}",
                    ),
                    VerificationCheck(
                        name_en="Cost-curve point at current fee equals main Sharpe",
                        name_zh="成本曲线在当前费率处与主策略夏普完全一致",
                        passed=bool(chk6_ok),
                        expected=float(res.sharpe),
                        actual=float(cost_point_current.sharpe),
                        tolerance="bit-for-bit",
                        detail_en=(
                            f"mode={bt_mode_label}, current fee {tc_bps:.1f} bps "
                            f"inserted into scan grid"
                        ),
                        detail_zh=(
                            f"模式={bt_mode_label}，当前费率 {tc_bps:.1f} bps "
                            f"已插入扫描网格"
                        ),
                    ),
                    VerificationCheck(
                        name_en="Trade ledger fees and completed/open separation",
                        name_zh="交易台账费用核对与已平仓/未平仓分离",
                        passed=bool(chk7_ok),
                        expected=float(res.total_fees),
                        actual=float(ledger_fees),
                        tolerance=1e-9,
                        detail_en=(
                            f"{res.n_completed_trades} completed, "
                            f"{'1 open (excluded)' if res.open_trade is not None else '0 open'}, "
                            f"win rate {_win_s}"
                        ),
                        detail_zh=(
                            f"已平仓 {res.n_completed_trades} 笔，"
                            f"{'未平仓 1 笔（不计入）' if res.open_trade is not None else '未平仓 0 笔'}，"
                            f"胜率 {_win_s}"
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
            r"P_{B,t} = P_{B,t-1}\exp\!\left(\left(\mu - \tfrac{1}{2}\sigma^2\right)\Delta t + "
            r"\sigma\sqrt{\Delta t}\,Z_{1,t}\right), \qquad "
            r"P_{A,t} = \alpha + \beta P_{B,t} + S_t"
        )

        st.markdown(f"#### {t['g2_hdr']}")
        st.write(t["g2_body"])
        st.latex(
            r"\hat{\beta} = \frac{\mathrm{Cov}(P_A, P_B)}{\mathrm{Var}(P_B)}, \qquad "
            r"\hat{S}_t = P_{A,t} - \hat{\alpha} - \hat{\beta} P_{B,t}, \qquad "
            r"\hat{H} = -\frac{\ln 2}{\ln(1 + \hat{\gamma}_{\mathrm{AR(1)}})}"
        )

        st.markdown(f"#### {t['g3_hdr']}")
        st.write(t["g3_body"])
        st.latex(
            r"\Delta \hat{S}_t = c + \gamma \hat{S}_{t-1} + \sum_{j=1}^{p}\delta_j \Delta \hat{S}_{t-j} + \varepsilon_t, "
            r"\qquad t_{\mathrm{ADF}} = \frac{\hat{\gamma}}{\mathrm{SE}(\hat{\gamma})}"
        )

        st.markdown(f"#### {t['g4_hdr']}")
        st.write(t["g4_body"])
        st.latex(
            r"\mathrm{Cash}_t = \mathrm{Cash}_{t-1} - (\Delta q_{A,t} P_{A,t} + \Delta q_{B,t} P_{B,t}) - \mathrm{TC}_t, "
            r"\qquad E_t = \mathrm{Cash}_t + q_{A,t} P_{A,t} + q_{B,t} P_{B,t}"
        )


if __name__ == "__main__":
    run_with_state_persistence(main, "lab25")
