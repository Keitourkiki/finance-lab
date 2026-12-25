"""#22 · Variance Swaps — Standalone Bilingual Streamlit Application.

Dependencies: Python standard library (math, typing), streamlit, numpy, matplotlib.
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
    'flab::w::lab22::lang': "English",
    'flab::w::lab22::s0': 100.0,
    'flab::w::lab22::r_pct': 3.0,
    'flab::w::lab22::q_pct': 1.0,
    'flab::w::lab22::maturity': 1.0,
    'flab::w::lab22::atm_vol_pct': 20.0,
    'flab::w::lab22::vega_notional': 100000.0,
    'flab::w::lab22::skew': -0.15,
    'flab::w::lab22::convexity': 0.2,
    'flab::w::lab22::n_strikes': 400,
    'flab::w::lab22::grid_width_std': 6.0,
    'flab::w::lab22::v0_vol_pct': 20.0,
    'flab::w::lab22::theta_vol_pct': 22.0,
    'flab::w::lab22::kappa': 2.0,
    'flab::w::lab22::xi': 0.4,
    'flab::w::lab22::rho': -0.7,
    'flab::w::lab22::n_paths': 8000,
    'flab::w::lab22::n_steps': 252,
    'flab::w::lab22::seed': 42,
}
from mc_lab.stats_helpers import norm_cdf_array as norm_cdf  # noqa: E402

# =============================================================================
# 1. Bilingual Translation Dictionary (English & Chinese)
#    Every key used via t[...] is defined identically in BOTH "en" and "zh".
# =============================================================================

TRANSLATIONS: dict[str, dict[str, str]] = {
    "en": {
        "page_title": "#22 · Variance Swaps",
        "app_title": "#22 · Variance Swaps",
        "app_subtitle": (
            "Interactive pricing, replication, Monte Carlo simulation, convexity analysis, "
            "and numerical verification for variance and volatility swaps."
        ),
        "lang_label": "Language / 语言",
        "sidebar_market_hdr": "Market & Contract",
        "sidebar_smile_hdr": "Implied Volatility Smile (Replication)",
        "sidebar_heston_hdr": "Heston Stochastic Volatility",
        "sidebar_mc_hdr": "Monte Carlo Settings",
        "inp_s0": "Spot Price (S0)",
        "inp_r": "Risk-Free Rate r (%)",
        "inp_q": "Dividend Yield q (%)",
        "inp_t": "Maturity T (years)",
        "inp_atm_vol": "ATM Implied Vol (%)",
        "inp_vega_notional": "Vega Notional ($)",
        "inp_skew": "Smile Skew (s)",
        "inp_convexity": "Smile Convexity (c)",
        "inp_n_strikes": "Number of OTM Strikes",
        "inp_grid_width": "Strike Grid Half-Width (std devs)",
        "inp_v0_vol": "Initial Vol sqrt(v0) (%)",
        "inp_theta_vol": "Long-Run Vol sqrt(theta) (%)",
        "inp_kappa": "Mean Reversion Speed (kappa)",
        "inp_xi": "Vol-of-Vol (xi)",
        "inp_rho": "Spot-Vol Correlation (rho)",
        "inp_n_paths": "Simulation Paths",
        "inp_n_steps": "Monitoring Steps (M)",
        "inp_seed": "Random Seed (Fixed)",
        "help_skew": "Negative skew lifts OTM put vols above OTM call vols (typical equity smile).",
        "help_convexity": "Positive convexity raises both OTM wings relative to ATM implied vol.",
        "help_notional": "Variance notional N_var = N_vega / (2 * K_vol_eq) maps 1 vol pt near strike to ~$N_vega.",
        "help_rho": "Negative correlation links market drops with rising volatility (leverage effect).",
        # Validation & warnings
        "val_error_hdr": "Please adjust the highlighted input settings:",
        "val_s0_pos": "Spot price S0 must be strictly positive.",
        "val_t_pos": "Maturity T must be strictly positive (between 0.05 and 10 years).",
        "val_vol_range": "ATM implied volatility must be between 1% and 150%.",
        "val_heston_vol_pos": "Heston initial and long-run volatilities must be between 1% and 150%.",
        "val_kappa_pos": "Mean-reversion speed kappa must be strictly positive.",
        "val_xi_nonneg": "Vol-of-vol xi must be non-negative.",
        "val_rho_bounds": "Spot-vol correlation rho must lie in [-0.99, 0.99].",
        "val_n_strikes": "Number of OTM strikes must be at least 40.",
        "val_mc_params": "Monte Carlo paths must be >= 200 and monitoring steps >= 10.",
        "warn_feller": (
            "Feller condition (2*kappa*theta >= xi^2) is not met: "
            "2*kappa*theta = {lhs:.4f} < xi^2 = {rhs:.4f}. "
            "Variance paths can touch zero; Full Truncation Euler keeps variance non-negative."
        ),
        "warn_smile_clipped": (
            "Extreme skew/convexity caused wing implied volatilities to hit the numerical safety "
            "floor (1%) or cap (300%)."
        ),
        "warn_small_steps": (
            "Monitoring steps M = {steps} is relatively coarse; discrete-sampling drift and "
            "Euler discretization error may be more visible."
        ),
        # Top KPI strip
        "kpi_rep_strike": "Model-Free Fair Vol Strike",
        "kpi_gap_delta": "{gap_bps:+.1f} bps vs ATM IV",
        "kpi_bs_strike": "BS MC Fair Vol Strike",
        "kpi_bs_delta": "{diff_bps:+.1f} bps vs Analytic",
        "kpi_heston_strike": "Heston MC Fair Vol Strike",
        "kpi_heston_delta": "{diff_bps:+.1f} bps vs Analytic",
        "kpi_vol_swap": "Heston Vol Swap Strike",
        "kpi_conv_delta": "{adj_bps:+.1f} bps Convexity Adj",
        # Tabs
        "tab_rep": "1. Log-Contract Replication",
        "tab_mc": "2. Monte Carlo (BS vs Heston)",
        "tab_conv": "3. Volatility Convexity",
        "tab_verify": "4. Verification Panel",
        "tab_guide": "5. Plain-Language Guide",
        # Tab 1: Replication
        "rep_title": "Model-Free Pricing via Static OTM Option Replication",
        "rep_plain_title": "Plain-Language Intuition: Why a Strip of Options Prices Variance",
        "rep_plain_body": (
            "A variance swap pays the difference between realized variance and a fair strike set today. "
            "Remarkably, you do not need to assume a single volatility model to price it: a portfolio of "
            "out-of-the-money (OTM) puts below the forward price and OTM calls above the forward price, "
            "weighted by 1/K^2, has constant dollar gamma across all spot levels and replicates a log-contract. "
            "Because low-strike puts receive much larger 1/K^2 weights than high-strike calls, both negative "
            "equity skew and positive smile convexity push the fair variance strike above at-the-money (ATM) "
            "implied volatility."
        ),
        "rep_table_hdr": "Replication Results & ATM Volatility Gap",
        "col_metric": "Metric",
        "col_value": "Value",
        "col_notes": "Interpretation",
        "row_forward": "Forward Price (F)",
        "note_forward": "Boundary separating OTM puts (K < F) from OTM calls (K > F)",
        "row_atm_iv": "ATM Implied Volatility",
        "note_atm_iv": "Implied volatility at K = F (benchmark for the smile gap)",
        "row_kvar_rep": "Fair Variance Strike (K_var)",
        "note_kvar_rep": "Model-free fair strike in variance units (annualized)",
        "row_kvol_eq": "Fair Vol-Equivalent Strike sqrt(K_var)",
        "note_kvol_eq": "Quoted market strike of the variance swap in volatility points",
        "row_atm_gap": "Fair Strike vs ATM IV Gap",
        "note_atm_gap": "Positive gap reflects smile skew and convexity premium",
        "row_put_share": "OTM Put Wing Contribution",
        "note_put_share": "Share of total fair variance coming from K < F puts",
        "row_call_share": "OTM Call Wing Contribution",
        "note_call_share": "Share of total fair variance coming from K > F calls",
        "row_var_notional": "Variance Notional (N_var)",
        "note_var_notional": "Dollar payout per unit of annualized variance (N_vega / (2*sqrt(K_var)))",
        "rep_wing_note": (
            "Wing balance: OTM puts contribute {put_pct:.1f}% of fair variance while OTM calls "
            "contribute {call_pct:.1f}%."
        ),
        "plot_smile_title": "Implied Volatility Smile vs Fair Vol Strike",
        "plot_smile_x": "Strike Price (K)",
        "plot_smile_y": "Volatility (%)",
        "plot_smile_curve": "Implied Vol Smile",
        "plot_smile_fair": "Fair Vol Strike sqrt(K_var)",
        "plot_smile_atm": "ATM Implied Vol",
        "plot_smile_fwd": "Forward F",
        "plot_weight_title": "1/K^2 Weighted Option Integrand (Variance Density)",
        "plot_weight_x": "Log-Moneyness ln(K/F)",
        "plot_weight_y": "Annualized Variance Density",
        "plot_weight_puts": "OTM Puts (K < F)",
        "plot_weight_calls": "OTM Calls (K > F)",
        "rep_sens_hdr": "How Smile Convexity & Skew Drive the ATM Gap",
        "plot_sens_title": "Fair Vol Strike vs Smile Convexity (Across Skew Levels)",
        "plot_sens_x": "Smile Convexity (c)",
        "plot_sens_y": "Fair Vol Strike - ATM IV (bps)",
        "plot_sens_cur": "Current Setting",
        # Tab 2: Monte Carlo
        "mc_title": "Monte Carlo Simulation: Black-Scholes vs Heston Dynamics",
        "mc_plain_title": "Plain-Language Intuition: Constant Vol vs Random Vol",
        "mc_plain_body": (
            "Under Black-Scholes, volatility is frozen at a constant level, so simulated realized variance "
            "clusters tightly around sigma^2 and only fluctuates because we sample returns on discrete days. "
            "Under Heston, instantaneous variance itself fluctuates randomly, reverts toward a long-run mean "
            "theta, and typically spikes when the asset price falls (negative correlation rho). This produces "
            "a much wider, right-skewed distribution of realized variance while its average still converges "
            "to the closed-form Heston fair variance strike."
        ),
        "feller_ok": "Feller condition satisfied: 2*kappa*theta = {lhs:.4f} >= xi^2 = {rhs:.4f}.",
        "feller_fail": "Feller condition violated: 2*kappa*theta = {lhs:.4f} < xi^2 = {rhs:.4f} (handled via Full Truncation).",
        "mc_table_hdr": "Black-Scholes vs Heston Monte Carlo Comparison",
        "col_bs": "Black-Scholes",
        "col_heston": "Heston",
        "row_analytic_var": "Analytic Fair Variance Strike",
        "row_mc_var": "MC Mean Realized Variance",
        "row_mc_se": "MC Standard Error (Variance)",
        "row_analytic_vol": "Analytic Fair Vol-Eq Strike",
        "row_mc_vol_eq": "MC Fair Vol-Eq Strike sqrt(E[RV])",
        "row_mc_vol_swap": "MC Vol Swap Strike E[sqrt(RV)]",
        "row_rv_std": "Std Dev of Realized Variance",
        "row_p05_p50_p95": "Realized Vol (5th / 50th / 95th pct)",
        "plot_hist_title": "Distribution of Simulated Realized Volatility",
        "plot_hist_x": "Realized Volatility sqrt(RV) (%)",
        "plot_hist_y": "Probability Density",
        "plot_hist_bs": "Black-Scholes RV",
        "plot_hist_heston": "Heston RV",
        "plot_hist_h_kvar": "Heston sqrt(K_var)",
        "plot_hist_h_kvol": "Heston K_vol",
        "plot_paths_s_title": "Sample Heston Asset Price Paths",
        "plot_paths_v_title": "Sample Heston Instantaneous Vol Paths",
        "plot_paths_x": "Time (years)",
        "plot_paths_sy": "Spot S(t)",
        "plot_paths_vy": "Inst. Vol sqrt(v(t)) (%)",
        "plot_paths_theta": "Long-Run Vol sqrt(theta)",
        "payoff_hdr": "Variance Swap vs Volatility Swap Payoff Profile",
        "payoff_caption": (
            "A variance swap has a convex (curved upward) payoff in realized volatility, whereas a volatility "
            "swap is linear. Because the buyer of a variance swap gains extra convexity when volatility swings "
            "sharply, the fair strike sqrt(K_var) must sit above the volatility swap strike K_vol."
        ),
        "plot_payoff_title": "Payoff Comparison (Vega-Matched at Strike)",
        "plot_payoff_x": "Realized Volatility (%)",
        "plot_payoff_y": "Payoff ($ thousands)",
        "plot_payoff_var": "Variance Swap Payoff",
        "plot_payoff_vol": "Volatility Swap Payoff",
        # Tab 3: Convexity Adjustment
        "conv_title": "Volatility Swap Convexity Adjustment Approximation",
        "conv_plain_title": "Plain-Language Intuition: Why E[sqrt(RV)] < sqrt(E[RV])",
        "conv_plain_body": (
            "The square-root function bends downward (it is concave). By Jensen's inequality, the average of "
            "square roots is always less than or equal to the square root of the average. In markets, that gap "
            "is the convexity adjustment: the more uncertain future realized variance is (higher vol-of-vol xi), "
            "the larger the discount of a volatility swap strike below the variance swap strike sqrt(K_var)."
        ),
        "conv_table_hdr": "Convexity Adjustment Breakdown (Exact MC vs Second-Order Taylor Approximation)",
        "col_model": "Model / Method",
        "col_kvar_vol": "sqrt(K_var)",
        "col_kvol_mc": "Direct MC K_vol",
        "col_kvol_taylor": "Taylor Approx K_vol",
        "col_adj_bps": "Convexity Adj (bps)",
        "col_approx_err": "Taylor Error (bps)",
        "row_bs_emp": "Black-Scholes (MC Sample Var)",
        "row_heston_emp": "Heston (MC Sample Var)",
        "row_heston_ana": "Heston (Analytic Brockhaus-Long)",
        "plot_conv_title": "Heston Volatility Swap Convexity Adjustment vs Vol-of-Vol (xi)",
        "plot_conv_x": "Vol-of-Vol (xi)",
        "plot_conv_y": "Convexity Adjustment: sqrt(K_var) - K_vol (bps)",
        "plot_conv_ana": "Analytic Taylor Approximation",
        "plot_conv_mc_pt": "Current Heston MC (Direct)",
        "plot_conv_ana_pt": "Current Analytic Taylor",
        # Tab 4: Verification Panel
        "verify_title": "Numerical & Mathematical Verification Panel",
        "verify_plain": (
            "This panel independently tests the lab's core mathematical invariants against closed-form "
            "reference values and monotonicity theorems so you can trust every number on screen."
        ),
        "verify_banner_pass": "All verification checks passed ({passed}/{total}).",
        "verify_banner_warn": "{passed}/{total} verification checks passed. Review flagged rows below.",
        "col_check": "Verification Check",
        "col_ref": "Reference Value",
        "col_comp": "Computed Value",
        "col_err": "Absolute Error",
        "col_rel": "Relative / Standardized",
        "col_tol": "Pass Criterion",
        "col_status": "Status",
        "status_pass": "PASS",
        "status_fail": "FAIL",
        "chk1_name": "1. Flat-Vol Replication vs Analytic BS Variance",
        "chk1_tol": "Abs Err <= {tol:.1e}",
        "chk2_name": "2a. BS MC Realized Variance vs Analytic Strike",
        "chk3_name": "2b. Heston MC Realized Variance vs Analytic Strike",
        "chk_mc_tol": "|Error| / SE <= {z_tol:.1f}",
        "chk4_name": "3. Fair Strike Monotonicity in Smile Convexity",
        "chk4_ref": "Strictly increasing ({n_steps} steps)",
        "chk4_val": "Min step: {min_step:+.2e}",
        "chk4_tol": "Every delta K_var > 0",
        "chk5_name": "4. Jensen's Inequality (Heston K_vol <= sqrt(K_var))",
        "chk5_ref": "K_vol <= sqrt(K_var)",
        "chk5_val": "Gap: {diff_bps:+.2f} bps",
        "chk5_tol": "K_vol - sqrt(K_var) <= 0",
        "plot_convg_title": "Flat-Vol Replication Error vs Strike Grid Size",
        "plot_convg_x": "Number of OTM Strikes (N_K)",
        "plot_convg_y": "|K_var(rep) - sigma^2| (log scale)",
        "plot_mono_title": "Verification: Fair Variance Strike vs Smile Convexity",
        "plot_mono_x": "Smile Convexity (c)",
        "plot_mono_y": "Fair Variance Strike K_var",
        "verify_ladder_hdr": "Smile Convexity Verification Ladder",
        "col_conv_c": "Convexity (c)",
        "col_kvar_val": "Fair Variance K_var",
        "col_kvol_val": "Fair Vol-Eq sqrt(K_var)",
        "col_step_delta": "Step Change (delta K_var)",
        # Tab 5: Guide
        "guide_title": "Plain-Language Glossary & Formulas",
        "guide_sec1_hdr": "1. Variance Swap Payoff",
        "guide_sec1_body": (
            "At maturity T, the long side receives N_var * (RV - K_var), where RV is annualized realized "
            "variance of daily log-returns and K_var is the fair variance strike agreed at inception so "
            "the contract starts with zero value."
        ),
        "guide_sec2_hdr": "2. Model-Free Log-Contract Replication",
        "guide_sec2_body": (
            "Assuming continuous asset paths (no jumps), expected realized variance equals the risk-neutral "
            "price of a log-contract, which can be statically replicated by holding OTM puts (K < F) and "
            "OTM calls (K > F) weighted inversely by K^2."
        ),
        "guide_sec3_hdr": "3. Heston Stochastic Volatility Fair Variance",
        "guide_sec3_body": (
            "In Heston's model, instantaneous variance v(t) mean-reverts toward theta at speed kappa. "
            "Integrating E[v(t)] from 0 to T yields an exact closed-form fair variance strike that "
            "depends only on v0, theta, kappa, and T."
        ),
        "guide_sec4_hdr": "4. Volatility Swap Convexity Adjustment",
        "guide_sec4_body": (
            "Expanding sqrt(RV) to second order around K_var = E[RV] gives the Brockhaus-Long convexity "
            "approximation. Higher variance of realized variance (driven by vol-of-vol xi) widens the "
            "discount between K_vol and sqrt(K_var)."
        ),
        "guide_smile_hdr": "5. Arbitrage-Friendly Smile Parameterization Used in This Lab",
        "guide_smile_body": (
            "To keep extreme wings finite and well-behaved (respecting Roger Lee's wing bound) while "
            "preserving exact ATM slope s and curvature 2c, this lab uses damped log-moneyness "
            "u(k) = k / sqrt(1 + k^2) with sigma(k) = sigma_ATM + s*u(k) + c*u(k)^2."
        ),
    },
    "zh": {
        "page_title": "方差互换实验室",
        "app_title": "#22 · 方差互换与波动率凸性",
        "app_subtitle": (
            "集无模型对数合约复制、Black-Scholes 与 Heston 蒙特卡洛模拟、波动率凸性调整"
            "及数值基准验证于一体的交互式量化实验平台。"
        ),
        "lang_label": "Language / 语言",
        "sidebar_market_hdr": "市场与合约参数",
        "sidebar_smile_hdr": "隐含波动率微笑（复制定价）",
        "sidebar_heston_hdr": "Heston 随机波动率参数",
        "sidebar_mc_hdr": "蒙特卡洛模拟设置",
        "inp_s0": "标的现货价格 (S0)",
        "inp_r": "无风险利率 r (%)",
        "inp_q": "股息率 q (%)",
        "inp_t": "到期期限 T（年）",
        "inp_atm_vol": "平值隐含波动率 ATM IV (%)",
        "inp_vega_notional": "Vega 名义本金 ($)",
        "inp_skew": "微笑偏度 (Skew s)",
        "inp_convexity": "微笑凸度 (Convexity c)",
        "inp_n_strikes": "虚值期权行权价数量",
        "inp_grid_width": "行权价网格半宽（标准差倍数）",
        "inp_v0_vol": "初始波动率 sqrt(v0) (%)",
        "inp_theta_vol": "长期均值波动率 sqrt(theta) (%)",
        "inp_kappa": "均值回归速度 (kappa)",
        "inp_xi": "波动率的波动率 (xi)",
        "inp_rho": "现货-波动率相关性 (rho)",
        "inp_n_paths": "蒙特卡洛路径数",
        "inp_n_steps": "离散观测步数 (M)",
        "inp_seed": "固定随机种子 (Seed)",
        "help_skew": "负偏度会抬高虚值看跌期权的隐含波动率（典型股票市场特征）。",
        "help_convexity": "正凸度会同时抬高两侧虚值期权翼部的隐含波动率。",
        "help_notional": "方差名义本金 N_var = N_vega / (2 * K_vol_eq)，使行权价附近变动 1 个波动率点约对应 N_vega 盈亏。",
        "help_rho": "负相关性反映市场下跌时波动率飙升的杠杆效应。",
        # Validation & warnings
        "val_error_hdr": "请修正以下输入参数：",
        "val_s0_pos": "现货价格 S0 必须严格大于 0。",
        "val_t_pos": "到期期限 T 必须严格大于 0（建议 0.05 至 10 年）。",
        "val_vol_range": "平值隐含波动率必须在 1% 至 150% 之间。",
        "val_heston_vol_pos": "Heston 初始波动率与长期波动率均必须在 1% 至 150% 之间。",
        "val_kappa_pos": "均值回归速度 kappa 必须严格大于 0。",
        "val_xi_nonneg": "波动率的波动率 xi 不能为负数。",
        "val_rho_bounds": "相关系数 rho 必须位于 [-0.99, 0.99] 之间。",
        "val_n_strikes": "虚值期权行权价数量至少为 40。",
        "val_mc_params": "蒙特卡洛路径数需 >= 200，观测步数需 >= 10。",
        "warn_feller": (
            "当前不满足 Feller 条件 (2*kappa*theta >= xi^2)："
            "2*kappa*theta = {lhs:.4f} < xi^2 = {rhs:.4f}。"
            "方差路径可能触及零点，系统采用全截断欧拉法 (Full Truncation Euler) 保持方差非负。"
        ),
        "warn_smile_clipped": (
            "极端偏度或凸度导致翼部隐含波动率触及安全下限 (1%) 或上限 (300%)，已自动截断保护。"
        ),
        "warn_small_steps": (
            "离散观测步数 M = {steps} 较粗，离散采样漂移项与欧拉离散误差可能更明显。"
        ),
        # Top KPI strip
        "kpi_rep_strike": "无模型公允波动率行权价",
        "kpi_gap_delta": "较 ATM IV {gap_bps:+.1f} bps",
        "kpi_bs_strike": "BS 蒙特卡洛公允行权价",
        "kpi_bs_delta": "较解析值 {diff_bps:+.1f} bps",
        "kpi_heston_strike": "Heston 蒙特卡洛公允行权价",
        "kpi_heston_delta": "较解析值 {diff_bps:+.1f} bps",
        "kpi_vol_swap": "Heston 波动率互换行权价",
        "kpi_conv_delta": "凸性调整 {adj_bps:+.1f} bps",
        # Tabs
        "tab_rep": "1. 对数合约复制定价",
        "tab_mc": "2. 蒙特卡洛 (BS vs Heston)",
        "tab_conv": "3. 波动率凸性调整",
        "tab_verify": "4. 数值验证面板",
        "tab_guide": "5. 通俗原理与公式",
        # Tab 1: Replication
        "rep_title": "基于虚值期权组合的无模型静态复制定价",
        "rep_plain_title": "通俗理解：为什么一篮子虚值期权能给方差互换定价？",
        "rep_plain_body": (
            "方差互换到期支付的是「已实现方差」减去合约「公允方差行权价」的差额。神奇之处在于，"
            "只要价格连续变化，就不需要依赖特定波动率模型：将远期价格 F 下方的虚值看跌期权与上方的"
            "虚值看涨期权按 1/K^2 权重静态组合，就能在所有标的价格水平上保持恒定的金额 Gamma，精确复制"
            "对数合约。由于低行权价看跌期权的 1/K^2 权重远大于高行权价看涨期权，负偏度（下跌恐慌）和"
            "正凸度（肥尾翼部）都会把公允方差行权价推高至平值隐含波动率 (ATM IV) 之上。"
        ),
        "rep_table_hdr": "静态复制定价结果与 ATM 波动率溢价缺口",
        "col_metric": "指标",
        "col_value": "数值",
        "col_notes": "含义说明",
        "row_forward": "远期价格 (F)",
        "note_forward": "区分虚值看跌期权 (K < F) 与虚值看涨期权 (K > F) 的分界点",
        "row_atm_iv": "平值隐含波动率 (ATM IV)",
        "note_atm_iv": "K = F 处的隐含波动率（衡量缺口的基准）",
        "row_kvar_rep": "公允方差行权价 (K_var)",
        "note_kvar_rep": "无模型复制得到的年化方差公允行权价",
        "row_kvol_eq": "公允波动率等价行权价 sqrt(K_var)",
        "note_kvol_eq": "市场惯用报价口径（年化波动率百分比）",
        "row_atm_gap": "公允行权价 vs ATM IV 缺口",
        "note_atm_gap": "正缺口体现波动率微笑偏度与凸度带来的溢价",
        "row_put_share": "虚值看跌翼部贡献占比",
        "note_put_share": "来自 K < F 虚值看跌期权的方差权重贡献",
        "row_call_share": "虚值看涨翼部贡献占比",
        "note_call_share": "来自 K > F 虚值看涨期权的方差权重贡献",
        "row_var_notional": "方差名义本金 (N_var)",
        "note_var_notional": "每单位年化方差对应的美元盈亏 N_vega / (2*sqrt(K_var))",
        "rep_wing_note": (
            "翼部结构：虚值看跌期权贡献了公允方差的 {put_pct:.1f}%，虚值看涨期权贡献了 {call_pct:.1f}%。"
        ),
        "plot_smile_title": "隐含波动率微笑 vs 公允波动率行权价",
        "plot_smile_x": "行权价 (K)",
        "plot_smile_y": "波动率 (%)",
        "plot_smile_curve": "隐含波动率微笑",
        "plot_smile_fair": "公允行权价 sqrt(K_var)",
        "plot_smile_atm": "ATM 隐含波动率",
        "plot_smile_fwd": "远期价 F",
        "plot_weight_title": "1/K^2 加权期权被积密度（方差来源分布）",
        "plot_weight_x": "对数在值度 ln(K/F)",
        "plot_weight_y": "年化方差贡献密度",
        "plot_weight_puts": "虚值看跌 (K < F)",
        "plot_weight_calls": "虚值看涨 (K > F)",
        "rep_sens_hdr": "微笑凸度与偏度如何拉开 ATM 缺口",
        "plot_sens_title": "公允行权价溢价 vs 微笑凸度（不同偏度对比）",
        "plot_sens_x": "微笑凸度 (c)",
        "plot_sens_y": "公允行权价 - ATM IV (bps)",
        "plot_sens_cur": "当前参数位置",
        # Tab 2: Monte Carlo
        "mc_title": "蒙特卡洛模拟：Black-Scholes 与 Heston 动态模型对比",
        "mc_plain_title": "通俗理解：恒定波动率 vs 随机波动率",
        "mc_plain_body": (
            "在 Black-Scholes 模型中，波动率恒定不变，模拟出的已实现方差紧密聚集在 sigma^2 附近，仅因"
            "离散采样日产生小幅随机波动。而在 Heston 模型中，瞬时方差本身随机游走、向长期均值 theta 回归，"
            "并在市场下跌时往往骤升（负相关 rho）。因此已实现方差分布更宽且明显右偏，但其均值仍收敛于"
            "Heston 闭式解析公允方差行权价。"
        ),
        "feller_ok": "满足 Feller 条件：2*kappa*theta = {lhs:.4f} >= xi^2 = {rhs:.4f}。",
        "feller_fail": "未满足 Feller 条件：2*kappa*theta = {lhs:.4f} < xi^2 = {rhs:.4f}（采用全截断处理）。",
        "mc_table_hdr": "Black-Scholes 与 Heston 蒙特卡洛结果对比",
        "col_bs": "Black-Scholes",
        "col_heston": "Heston",
        "row_analytic_var": "解析公允方差行权价",
        "row_mc_var": "蒙特卡洛平均已实现方差",
        "row_mc_se": "蒙特卡洛标准误（方差口径）",
        "row_analytic_vol": "解析公允波动率等价行权价",
        "row_mc_vol_eq": "蒙特卡洛 sqrt(E[RV])",
        "row_mc_vol_swap": "蒙特卡洛波动率互换行权价 E[sqrt(RV)]",
        "row_rv_std": "已实现方差的标准差",
        "row_p05_p50_p95": "已实现波动率（5% / 50% / 95% 分位）",
        "plot_hist_title": "模拟已实现波动率分布直方图",
        "plot_hist_x": "已实现波动率 sqrt(RV) (%)",
        "plot_hist_y": "概率密度",
        "plot_hist_bs": "Black-Scholes 已实现波动率",
        "plot_hist_heston": "Heston 已实现波动率",
        "plot_hist_h_kvar": "Heston sqrt(K_var)",
        "plot_hist_h_kvol": "Heston K_vol",
        "plot_paths_s_title": "Heston 标的资产价格样本路径",
        "plot_paths_v_title": "Heston 瞬时波动率样本路径",
        "plot_paths_x": "时间（年）",
        "plot_paths_sy": "标的价格 S(t)",
        "plot_paths_vy": "瞬时波动率 sqrt(v(t)) (%)",
        "plot_paths_theta": "长期波动率 sqrt(theta)",
        "payoff_hdr": "方差互换 vs 波动率互换收益结构",
        "payoff_caption": (
            "方差互换对已实现波动率的收益曲线向上弯曲（凸性收益），而波动率互换是直线。由于方差互换多头"
            "在波动率剧烈摆动时享有额外凸性红利，其公允行权价 sqrt(K_var) 必然高于波动率互换行权价 K_vol。"
        ),
        "plot_payoff_title": "到期收益对比（行权价处 Vega 匹配）",
        "plot_payoff_x": "已实现波动率 (%)",
        "plot_payoff_y": "到期收益（千美元）",
        "plot_payoff_var": "方差互换收益",
        "plot_payoff_vol": "波动率互换收益",
        # Tab 3: Convexity Adjustment
        "conv_title": "波动率互换凸性调整近似分析",
        "conv_plain_title": "通俗理解：为什么 E[sqrt(RV)] 一定小于 sqrt(E[RV])？",
        "conv_plain_body": (
            "平方根函数是严格凹函数（向下弯曲）。根据琴生不等式 (Jensen's Inequality)，平方根的期望"
            "永远小于等于期望的平方根。在金融市场中，这个差值就是「凸性调整」：未来已实现方差的不确定性"
            "越大（波动率的波动率 xi 越高），波动率互换行权价相对方差互换 sqrt(K_var) 的折价就越深。"
        ),
        "conv_table_hdr": "凸性调整拆解（直接蒙特卡洛 vs 二阶泰勒近似）",
        "col_model": "模型 / 方法",
        "col_kvar_vol": "sqrt(K_var)",
        "col_kvol_mc": "直接 MC K_vol",
        "col_kvol_taylor": "泰勒近似 K_vol",
        "col_adj_bps": "凸性调整 (bps)",
        "col_approx_err": "泰勒近似误差 (bps)",
        "row_bs_emp": "Black-Scholes（MC 样本方差）",
        "row_heston_emp": "Heston（MC 样本方差）",
        "row_heston_ana": "Heston（Brockhaus-Long 解析近似）",
        "plot_conv_title": "Heston 波动率互换凸性调整随 Vol-of-Vol (xi) 的变化",
        "plot_conv_x": "波动率的波动率 (xi)",
        "plot_conv_y": "凸性调整：sqrt(K_var) - K_vol (bps)",
        "plot_conv_ana": "解析二阶泰勒近似曲线",
        "plot_conv_mc_pt": "当前 Heston 直接 MC 值",
        "plot_conv_ana_pt": "当前解析近似值",
        # Tab 4: Verification Panel
        "verify_title": "数值与数学基准验证面板",
        "verify_plain": (
            "本面板独立检验核心数学恒等式、解析基准值与单调性定理，并展示参考值、计算值与误差，"
            "确保实验室的每一项结果可审计、可复现。"
        ),
        "verify_banner_pass": "全部验证项目通过（{passed}/{total}）。",
        "verify_banner_warn": "共通过 {passed}/{total} 项验证，请检查下方标记条目。",
        "col_check": "验证项目",
        "col_ref": "基准参考值",
        "col_comp": "计算值",
        "col_err": "绝对误差",
        "col_rel": "相对 / 标准化指标",
        "col_tol": "通过标准",
        "col_status": "状态",
        "status_pass": "通过",
        "status_fail": "未通过",
        "chk1_name": "1. 平坦波动率下复制行权价 vs BS 解析方差",
        "chk1_tol": "绝对误差 <= {tol:.1e}",
        "chk2_name": "2a. BS 蒙特卡洛已实现方差 vs 解析行权价",
        "chk3_name": "2b. Heston 蒙特卡洛已实现方差 vs 解析行权价",
        "chk_mc_tol": "|误差| / SE <= {z_tol:.1f}",
        "chk4_name": "3. 公允行权价随微笑凸度严格递增",
        "chk4_ref": "严格递增（{n_steps} 步）",
        "chk4_val": "最小增量：{min_step:+.2e}",
        "chk4_tol": "每步 delta K_var > 0",
        "chk5_name": "4. 琴生不等式检验 (Heston K_vol <= sqrt(K_var))",
        "chk5_ref": "K_vol <= sqrt(K_var)",
        "chk5_val": "差值：{diff_bps:+.2f} bps",
        "chk5_tol": "K_vol - sqrt(K_var) <= 0",
        "plot_convg_title": "平坦波动率下复制误差随行权价数量收敛曲线",
        "plot_convg_x": "虚值期权行权价数量 (N_K)",
        "plot_convg_y": "|K_var(复制) - sigma^2|（对数坐标）",
        "plot_mono_title": "验证：公允方差行权价随微笑凸度单调上升",
        "plot_mono_x": "微笑凸度 (c)",
        "plot_mono_y": "公允方差行权价 K_var",
        "verify_ladder_hdr": "微笑凸度单调性验证阶梯表",
        "col_conv_c": "微笑凸度 (c)",
        "col_kvar_val": "公允方差 K_var",
        "col_kvol_val": "等价波动率 sqrt(K_var)",
        "col_step_delta": "步进增量 (delta K_var)",
        # Tab 5: Guide
        "guide_title": "通俗词汇与核心公式速查",
        "guide_sec1_hdr": "1. 方差互换到期收益",
        "guide_sec1_body": (
            "到期日 T，多头收到 N_var * (RV - K_var)，其中 RV 是按日对数收益率计算的年化已实现方差，"
            "K_var 为期初设定的公允方差行权价，使合约期初净现值为零。"
        ),
        "guide_sec2_hdr": "2. 无模型对数合约静态复制",
        "guide_sec2_body": (
            "在资产价格连续（无跳跃）的假设下，风险中性期望已实现方差等于对数合约价格，可通过按 1/K^2 "
            "加权持有全部虚值看跌期权 (K < F) 与虚值看涨期权 (K > F) 静态复制。"
        ),
        "guide_sec3_hdr": "3. Heston 随机波动率解析公允方差",
        "guide_sec3_body": (
            "在 Heston 模型中，瞬时方差 v(t) 以速度 kappa 向长期方差 theta 均值回归。对 E[v(t)] 在 [0, T] "
            "上积分即可得到精确的闭式公允方差行权价，仅取决于 v0、theta、kappa 与 T。"
        ),
        "guide_sec4_hdr": "4. 波动率互换凸性调整公式",
        "guide_sec4_body": (
            "将 sqrt(RV) 在 K_var = E[RV] 处做二阶泰勒展开即可得到 Brockhaus-Long 凸性调整近似。"
            "已实现方差的方差越大（由波动率的波动率 xi 驱动），K_vol 相对 sqrt(K_var) 的折价越显著。"
        ),
        "guide_smile_hdr": "5. 本实验室采用的无套利友好微笑参数化",
        "guide_smile_body": (
            "为确保远端翼部波动率有限且满足 Roger Lee 翼部边界，同时在平值点精确保持偏度斜率 s "
            "与曲率 2c，本实验室采用阻尼对数在值度 u(k) = k / sqrt(1 + k^2)，定义 "
            "sigma(k) = sigma_ATM + s*u(k) + c*u(k)^2。"
        ),
    },
}


# =============================================================================
# 2. Plotting Font Utility (Prevents Missing CJK Glyph Boxes on Minimal OS)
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
    """Configure matplotlib fonts; return True if Chinese plot text can render cleanly."""
    plt.rcParams["axes.unicode_minus"] = False
    if lang == "zh":
        cjk_font = detect_cjk_font()
        if cjk_font:
            plt.rcParams["font.sans-serif"] = [cjk_font, "DejaVu Sans"]
            return True
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
    return False


# =============================================================================
# 3. Core Quantitative Finance Engine (Pure NumPy + stdlib math)
# =============================================================================

def simpson_uniform(y: np.ndarray, dx: float) -> float:
    """Composite Simpson's rule on a uniform grid with an odd number of points."""
    if len(y) < 3 or len(y) % 2 == 0:
        raise ValueError("simpson_uniform requires an odd number of grid points >= 3.")
    return float(
        (dx / 3.0)
        * (y[0] + y[-1] + 4.0 * np.sum(y[1:-1:2]) + 2.0 * np.sum(y[2:-2:2]))
    )


def bs_option_price(
    forward: float,
    strikes: np.ndarray,
    maturity: float,
    rate: float,
    vols: np.ndarray,
    is_call: bool,
) -> np.ndarray:
    """Black-76 / Black-Scholes European option prices from forward and strike array."""
    disc = math.exp(-rate * maturity)
    sqrt_t = math.sqrt(maturity)
    vol_sqrt_t = np.maximum(vols * sqrt_t, 1e-12)
    log_fk = np.log(forward / strikes)
    d1 = (log_fk + 0.5 * vols * vols * maturity) / vol_sqrt_t
    d2 = d1 - vol_sqrt_t

    if is_call:
        prices = disc * (forward * norm_cdf(d1) - strikes * norm_cdf(d2))
    else:
        prices = disc * (strikes * norm_cdf(-d2) - forward * norm_cdf(-d1))
    return np.maximum(prices, 0.0)


def implied_vol_smile(
    strikes: np.ndarray,
    forward: float,
    atm_vol: float,
    skew: float,
    convexity: float,
    vol_floor: float = 0.01,
    vol_cap: float = 3.00,
) -> tuple[np.ndarray, bool]:
    """Smooth damped-moneyness implied vol smile with exact ATM slope s and curvature 2c."""
    k = np.log(strikes / forward)
    u = k / np.sqrt(1.0 + k * k)
    raw = atm_vol + skew * u + convexity * (u * u)
    clipped = bool(np.any((raw < vol_floor) | (raw > vol_cap)))
    return np.clip(raw, vol_floor, vol_cap), clipped


@st.cache_data(show_spinner=False)
def replicate_variance_swap(
    s0: float,
    r: float,
    q: float,
    maturity: float,
    atm_vol: float,
    skew: float,
    convexity: float,
    n_strikes: int,
    grid_width_std: float,
) -> dict[str, Any]:
    """Price a variance swap via static log-contract replication from OTM puts and calls."""
    forward = s0 * math.exp((r - q) * maturity)
    sqrt_t = math.sqrt(maturity)

    # Size log-moneyness span using the widest wing volatility so tail truncation is negligible
    wing_vol_est = min(3.0, max(atm_vol, atm_vol + abs(skew) + max(0.0, convexity)))
    k_half = min(8.0, grid_width_std * wing_vol_est * sqrt_t)
    k_half = max(k_half, 1.5 * atm_vol * sqrt_t)

    # Ensure even number of subintervals on each wing for composite Simpson integration
    n_half = max(10, n_strikes // 2)
    if n_half % 2 == 1:
        n_half += 1

    k_puts = np.linspace(-k_half, 0.0, n_half + 1)
    k_calls = np.linspace(0.0, k_half, n_half + 1)
    dk = k_half / n_half

    strikes_put = forward * np.exp(k_puts)
    strikes_call = forward * np.exp(k_calls)

    vols_put, clip_p = implied_vol_smile(strikes_put, forward, atm_vol, skew, convexity)
    vols_call, clip_c = implied_vol_smile(strikes_call, forward, atm_vol, skew, convexity)

    puts = bs_option_price(forward, strikes_put, maturity, r, vols_put, is_call=False)
    calls = bs_option_price(forward, strikes_call, maturity, r, vols_call, is_call=True)

    # Change of variables: dK / K^2 = dk / K, so integral Q(K)/K^2 dK = integral Q(F e^k)/(F e^k) dk
    scale = (2.0 * math.exp(r * maturity)) / maturity
    density_put = scale * (puts / strikes_put)
    density_call = scale * (calls / strikes_call)

    put_var = simpson_uniform(density_put, dk)
    call_var = simpson_uniform(density_call, dk)
    k_var = put_var + call_var
    k_vol_eq = math.sqrt(max(k_var, 0.0))

    return {
        "forward": forward,
        "k_var": k_var,
        "k_vol_eq": k_vol_eq,
        "atm_gap": k_vol_eq - atm_vol,
        "put_var": put_var,
        "call_var": call_var,
        "put_share": (put_var / k_var) if k_var > 0.0 else 0.5,
        "call_share": (call_var / k_var) if k_var > 0.0 else 0.5,
        "k_puts": k_puts,
        "k_calls": k_calls,
        "strikes_put": strikes_put,
        "strikes_call": strikes_call,
        "vols_put": vols_put,
        "vols_call": vols_call,
        "density_put": density_put,
        "density_call": density_call,
        "clipped": clip_p or clip_c,
        "k_half": k_half,
    }


def heston_analytic_fair_variance(
    v0: float, kappa: float, theta: float, maturity: float
) -> float:
    """Exact risk-neutral expected continuous realized variance under Heston dynamics."""
    kt = kappa * maturity
    if kt < 1e-6:
        factor = 1.0 - 0.5 * kt + (kt * kt) / 6.0
    else:
        factor = (1.0 - math.exp(-kt)) / kt
    return theta + (v0 - theta) * factor


def heston_analytic_variance_of_avg_var(
    v0: float, kappa: float, theta: float, xi: float, maturity: float
) -> float:
    """Exact variance of continuous time-averaged variance (1/T)*integral_0^T v_t dt in Heston."""
    if xi == 0.0:
        return 0.0
    kt = kappa * maturity
    if kt < 1e-4:
        # Smooth small-kappa Taylor expansion: Var(bar_v) -> (1/3) * xi^2 * v0 * T
        return (xi * xi * v0 * maturity) / 3.0

    exp_kt = math.exp(-kt)
    exp_2kt = exp_kt * exp_kt
    term_theta = maturity - (2.0 / kappa) * (1.0 - exp_kt) + (1.0 / (2.0 * kappa)) * (1.0 - exp_2kt)
    term_diff = ((1.0 - exp_2kt) / kappa) - 2.0 * maturity * exp_kt
    var_integral = (xi * xi / (kappa * kappa)) * (theta * term_theta + (v0 - theta) * term_diff)
    return max(0.0, var_integral / (maturity * maturity))


def vol_swap_taylor_approx(k_var: float, var_of_rv: float) -> float:
    """Second-order Taylor (Brockhaus-Long) volatility swap strike approximation."""
    if k_var <= 0.0:
        return 0.0
    adj = var_of_rv / (8.0 * (k_var ** 1.5))
    return max(0.0, math.sqrt(k_var) - adj)


@st.cache_data(show_spinner=False)
def simulate_bs_mc(
    s0: float,
    r: float,
    q: float,
    sigma: float,
    maturity: float,
    n_paths: int,
    n_steps: int,
    seed: int,
) -> dict[str, Any]:
    """Seed-fixed Black-Scholes Monte Carlo simulation for realized variance."""
    rng = np.random.default_rng(int(seed))
    dt = maturity / n_steps
    drift = (r - q - 0.5 * sigma * sigma) * dt
    vol_step = sigma * math.sqrt(dt)

    sum_r2 = np.zeros(n_paths, dtype=float)
    for _ in range(n_steps):
        z = rng.standard_normal(n_paths)
        log_ret = drift + vol_step * z
        sum_r2 += log_ret * log_ret

    rv_paths = sum_r2 / maturity
    rvol_paths = np.sqrt(rv_paths)

    mc_kvar = float(np.mean(rv_paths))
    mc_var_rv = float(np.var(rv_paths, ddof=1))
    mc_se = math.sqrt(mc_var_rv / n_paths)
    mc_kvol = float(np.mean(rvol_paths))
    kvol_taylor = vol_swap_taylor_approx(mc_kvar, mc_var_rv)

    analytic_kvar = sigma * sigma
    discrete_expected_kvar = analytic_kvar + ((r - q - 0.5 * analytic_kvar) ** 2) * dt

    return {
        "analytic_kvar": analytic_kvar,
        "discrete_expected_kvar": discrete_expected_kvar,
        "mc_kvar": mc_kvar,
        "mc_se": mc_se,
        "mc_kvol_eq": math.sqrt(max(mc_kvar, 0.0)),
        "mc_kvol": mc_kvol,
        "mc_var_rv": mc_var_rv,
        "mc_std_rv": math.sqrt(mc_var_rv),
        "kvol_taylor": kvol_taylor,
        "rvol_paths": rvol_paths,
        "percentiles_rvol": np.percentile(rvol_paths, [5.0, 50.0, 95.0]),
    }


@st.cache_data(show_spinner=False)
def simulate_heston_mc(
    s0: float,
    r: float,
    q: float,
    v0: float,
    kappa: float,
    theta: float,
    xi: float,
    rho: float,
    maturity: float,
    n_paths: int,
    n_steps: int,
    seed: int,
) -> dict[str, Any]:
    """Seed-fixed Heston Monte Carlo using Full Truncation Euler discretization."""
    rng = np.random.default_rng(int(seed))
    dt = maturity / n_steps
    sqrt_dt = math.sqrt(dt)
    rho_comp = math.sqrt(max(0.0, 1.0 - rho * rho))

    v = np.full(n_paths, v0, dtype=float)
    log_s = np.full(n_paths, math.log(s0), dtype=float)
    sum_r2 = np.zeros(n_paths, dtype=float)
    sum_v = np.zeros(n_paths, dtype=float)

    n_sample = min(10, n_paths)
    sample_s = np.empty((n_steps + 1, n_sample), dtype=float)
    sample_v = np.empty((n_steps + 1, n_sample), dtype=float)
    sample_s[0] = s0
    sample_v[0] = v0

    for step in range(n_steps):
        z1 = rng.standard_normal(n_paths)
        z2 = rng.standard_normal(n_paths)
        zw_s = z1
        zw_v = rho * z1 + rho_comp * z2

        v_pos = np.maximum(v, 0.0)
        sqrt_v = np.sqrt(v_pos)

        d_log_s = (r - q - 0.5 * v_pos) * dt + sqrt_v * sqrt_dt * zw_s
        log_s += d_log_s
        sum_r2 += d_log_s * d_log_s
        sum_v += v_pos

        v = v + kappa * (theta - v_pos) * dt + xi * sqrt_v * sqrt_dt * zw_v

        sample_s[step + 1] = np.exp(log_s[:n_sample])
        sample_v[step + 1] = np.maximum(v[:n_sample], 0.0)

    rv_paths = sum_r2 / maturity
    iv_paths = sum_v / n_steps
    rvol_paths = np.sqrt(rv_paths)

    mc_kvar = float(np.mean(rv_paths))
    mc_var_rv = float(np.var(rv_paths, ddof=1))
    mc_se = math.sqrt(mc_var_rv / n_paths)
    mc_kvol = float(np.mean(rvol_paths))

    analytic_kvar = heston_analytic_fair_variance(v0, kappa, theta, maturity)
    analytic_var_avgv = heston_analytic_variance_of_avg_var(v0, kappa, theta, xi, maturity)

    return {
        "analytic_kvar": analytic_kvar,
        "analytic_kvol_eq": math.sqrt(max(analytic_kvar, 0.0)),
        "analytic_var_avgv": analytic_var_avgv,
        "analytic_kvol_taylor": vol_swap_taylor_approx(analytic_kvar, analytic_var_avgv),
        "mc_kvar": mc_kvar,
        "mc_iv_mean": float(np.mean(iv_paths)),
        "mc_se": mc_se,
        "mc_kvol_eq": math.sqrt(max(mc_kvar, 0.0)),
        "mc_kvol": mc_kvol,
        "mc_var_rv": mc_var_rv,
        "mc_std_rv": math.sqrt(mc_var_rv),
        "mc_kvol_taylor": vol_swap_taylor_approx(mc_kvar, mc_var_rv),
        "rvol_paths": rvol_paths,
        "percentiles_rvol": np.percentile(rvol_paths, [5.0, 50.0, 95.0]),
        "sample_t": np.linspace(0.0, maturity, n_steps + 1),
        "sample_s": sample_s,
        "sample_v": sample_v,
    }


@st.cache_data(show_spinner=False)
def compute_verification_sweeps(
    s0: float,
    r: float,
    q: float,
    maturity: float,
    atm_vol: float,
    skew: float,
    n_strikes: int,
    grid_width_std: float,
) -> dict[str, Any]:
    """Compute flat-vol replication convergence and smile convexity monotonicity sweeps."""
    flat_rep = replicate_variance_swap(
        s0, r, q, maturity, atm_vol, 0.0, 0.0, n_strikes, grid_width_std
    )

    grid_sizes = [20, 40, 80, 160, 320, 480]
    conv_errors = []
    bs_var = atm_vol * atm_vol
    for nk in grid_sizes:
        res = replicate_variance_swap(s0, r, q, maturity, atm_vol, 0.0, 0.0, nk, grid_width_std)
        conv_errors.append(max(abs(res["k_var"] - bs_var), 1e-16))

    conv_ladder = [0.00, 0.15, 0.30, 0.50]
    ladder_kvar = []
    ladder_kvol = []
    for c_val in conv_ladder:
        res = replicate_variance_swap(
            s0, r, q, maturity, atm_vol, skew, c_val, n_strikes, grid_width_std
        )
        ladder_kvar.append(res["k_var"])
        ladder_kvol.append(res["k_vol_eq"])

    return {
        "flat_rep": flat_rep,
        "grid_sizes": grid_sizes,
        "conv_errors": conv_errors,
        "conv_ladder": conv_ladder,
        "ladder_kvar": ladder_kvar,
        "ladder_kvol": ladder_kvol,
    }


# =============================================================================
# 4. Input Validation & Formatting Helpers
# =============================================================================

def validate_inputs(
    s0: float,
    maturity: float,
    atm_vol: float,
    v0_vol: float,
    theta_vol: float,
    kappa: float,
    xi: float,
    rho: float,
    n_strikes: int,
    n_paths: int,
    n_steps: int,
    t: dict[str, str],
) -> list[str]:
    """Return a list of friendly localized validation errors (empty if valid)."""
    errors: list[str] = []
    if s0 <= 0.0:
        errors.append(t["val_s0_pos"])
    if maturity <= 0.0 or maturity > 10.0:
        errors.append(t["val_t_pos"])
    if atm_vol < 0.01 or atm_vol > 1.50:
        errors.append(t["val_vol_range"])
    if v0_vol < 0.01 or v0_vol > 1.50 or theta_vol < 0.01 or theta_vol > 1.50:
        errors.append(t["val_heston_vol_pos"])
    if kappa <= 0.0:
        errors.append(t["val_kappa_pos"])
    if xi < 0.0:
        errors.append(t["val_xi_nonneg"])
    if rho < -0.99 or rho > 0.99:
        errors.append(t["val_rho_bounds"])
    if n_strikes < 40:
        errors.append(t["val_n_strikes"])
    if n_paths < 200 or n_steps < 10:
        errors.append(t["val_mc_params"])
    return errors


def markdown_table(headers: list[str], rows: list[list[str]]) -> str:
    """Render a clean Markdown table without requiring pandas."""
    header_line = "| " + " | ".join(headers) + " |"
    sep_line = "| " + " | ".join(["---"] * len(headers)) + " |"
    body_lines = ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join([header_line, sep_line] + body_lines)


# =============================================================================
# 5. Streamlit Application Layout
# =============================================================================

def main() -> None:
    st.set_page_config(page_title="#22 · Variance Swaps", layout="wide")

    # Language toggle at the top of the sidebar
    lang_choice = st.sidebar.radio(
        TRANSLATIONS["en"]["lang_label"],
        options=["English", "中文"],
        horizontal=True, key="flab::w::lab22::lang",
    )
    lang = "en" if lang_choice == "English" else "zh"
    t = TRANSLATIONS[lang]

    # Plot dictionary falls back to English only if host OS lacks CJK fonts
    can_plot_zh = configure_matplotlib_fonts(lang)
    pt = t if (lang == "en" or can_plot_zh) else TRANSLATIONS["en"]

    # Sidebar Inputs
    st.sidebar.markdown(f"### {t['sidebar_market_hdr']}")
    s0 = st.sidebar.number_input(t["inp_s0"], min_value=1.0, max_value=10000.0, step=5.0, key="flab::w::lab22::s0")
    r_pct = st.sidebar.slider(t["inp_r"], min_value=-2.0, max_value=12.0, step=0.25, key="flab::w::lab22::r_pct")
    q_pct = st.sidebar.slider(t["inp_q"], min_value=0.0, max_value=10.0, step=0.25, key="flab::w::lab22::q_pct")
    maturity = st.sidebar.slider(t["inp_t"], min_value=0.10, max_value=5.00, step=0.05, key="flab::w::lab22::maturity")
    atm_vol_pct = st.sidebar.slider(t["inp_atm_vol"], min_value=5.0, max_value=80.0, step=0.5, key="flab::w::lab22::atm_vol_pct")
    vega_notional = st.sidebar.number_input(
        t["inp_vega_notional"],
        min_value=1000.0,
        max_value=10000000.0,
        step=10000.0,
        help=t["help_notional"], key="flab::w::lab22::vega_notional",
    )

    st.sidebar.markdown(f"### {t['sidebar_smile_hdr']}")
    skew = st.sidebar.slider(
        t["inp_skew"], min_value=-0.50, max_value=0.30, step=0.01, help=t["help_skew"], key="flab::w::lab22::skew"
    )
    convexity = st.sidebar.slider(
        t["inp_convexity"], min_value=0.00, max_value=0.80, step=0.02, help=t["help_convexity"], key="flab::w::lab22::convexity"
    )
    n_strikes = st.sidebar.slider(t["inp_n_strikes"], min_value=40, max_value=800, step=40, key="flab::w::lab22::n_strikes")
    grid_width_std = st.sidebar.slider(t["inp_grid_width"], min_value=3.0, max_value=8.0, step=0.5, key="flab::w::lab22::grid_width_std")

    st.sidebar.markdown(f"### {t['sidebar_heston_hdr']}")
    v0_vol_pct = st.sidebar.slider(t["inp_v0_vol"], min_value=5.0, max_value=80.0, step=0.5, key="flab::w::lab22::v0_vol_pct")
    theta_vol_pct = st.sidebar.slider(t["inp_theta_vol"], min_value=5.0, max_value=80.0, step=0.5, key="flab::w::lab22::theta_vol_pct")
    kappa = st.sidebar.slider(t["inp_kappa"], min_value=0.1, max_value=10.0, step=0.1, key="flab::w::lab22::kappa")
    xi = st.sidebar.slider(t["inp_xi"], min_value=0.00, max_value=1.00, step=0.02, key="flab::w::lab22::xi")
    rho = st.sidebar.slider(
        t["inp_rho"], min_value=-0.95, max_value=0.95, step=0.05, help=t["help_rho"], key="flab::w::lab22::rho"
    )

    st.sidebar.markdown(f"### {t['sidebar_mc_hdr']}")
    n_paths = st.sidebar.slider(t["inp_n_paths"], min_value=1000, max_value=20000, step=1000, key="flab::w::lab22::n_paths")
    n_steps = st.sidebar.slider(t["inp_n_steps"], min_value=21, max_value=504, step=21, key="flab::w::lab22::n_steps")
    seed = st.sidebar.number_input(t["inp_seed"], min_value=0, max_value=999999, step=1, key="flab::w::lab22::seed")

    # Convert percentage inputs to decimals
    r = r_pct / 100.0
    q = q_pct / 100.0
    atm_vol = atm_vol_pct / 100.0
    v0_vol = v0_vol_pct / 100.0
    theta_vol = theta_vol_pct / 100.0
    v0 = v0_vol * v0_vol
    theta = theta_vol * theta_vol

    # Title
    st.title(t["app_title"])
    st.caption(t["app_subtitle"])

    # Friendly input validation
    val_errors = validate_inputs(
        s0, maturity, atm_vol, v0_vol, theta_vol, kappa, xi, rho, n_strikes, n_paths, n_steps, t
    )
    if val_errors:
        st.error(t["val_error_hdr"])
        for msg in val_errors:
            st.markdown(f"- {msg}")
        st.stop()

    # Core calculations (cached for instant tab/language switching)
    rep = replicate_variance_swap(
        s0, r, q, maturity, atm_vol, skew, convexity, n_strikes, grid_width_std
    )
    bs_mc = simulate_bs_mc(s0, r, q, atm_vol, maturity, n_paths, n_steps, int(seed))
    heston_mc = simulate_heston_mc(
        s0, r, q, v0, kappa, theta, xi, rho, maturity, n_paths, n_steps, int(seed) + 1
    )
    verif = compute_verification_sweeps(
        s0, r, q, maturity, atm_vol, skew, n_strikes, grid_width_std
    )

    # Non-fatal advisory warnings
    feller_lhs = 2.0 * kappa * theta
    feller_rhs = xi * xi
    if feller_lhs < feller_rhs:
        st.warning(t["warn_feller"].format(lhs=feller_lhs, rhs=feller_rhs))
    if rep["clipped"]:
        st.warning(t["warn_smile_clipped"])
    if n_steps < 50:
        st.warning(t["warn_small_steps"].format(steps=n_steps))

    # Top KPI Strip
    c1, c2, c3, c4 = st.columns(4)
    gap_bps = rep["atm_gap"] * 10000.0
    bs_diff_bps = (bs_mc["mc_kvol_eq"] - atm_vol) * 10000.0
    heston_diff_bps = (heston_mc["mc_kvol_eq"] - heston_mc["analytic_kvol_eq"]) * 10000.0
    heston_conv_adj_bps = (heston_mc["mc_kvol_eq"] - heston_mc["mc_kvol"]) * 10000.0

    c1.metric(
        t["kpi_rep_strike"],
        f"{rep['k_vol_eq'] * 100.0:.2f}%",
        t["kpi_gap_delta"].format(gap_bps=gap_bps),
    )
    c2.metric(
        t["kpi_bs_strike"],
        f"{bs_mc['mc_kvol_eq'] * 100.0:.2f}%",
        t["kpi_bs_delta"].format(diff_bps=bs_diff_bps),
    )
    c3.metric(
        t["kpi_heston_strike"],
        f"{heston_mc['mc_kvol_eq'] * 100.0:.2f}%",
        t["kpi_heston_delta"].format(diff_bps=heston_diff_bps),
    )
    c4.metric(
        t["kpi_vol_swap"],
        f"{heston_mc['mc_kvol'] * 100.0:.2f}%",
        t["kpi_conv_delta"].format(adj_bps=-heston_conv_adj_bps),
    )

    # Tabs
    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        [t["tab_rep"], t["tab_mc"], t["tab_conv"], t["tab_verify"], t["tab_guide"]]
    )

    # -------------------------------------------------------------------------
    # TAB 1: Log-Contract Replication
    # -------------------------------------------------------------------------
    with tab1:
        st.subheader(t["rep_title"])
        with st.expander(t["rep_plain_title"], expanded=True):
            st.write(t["rep_plain_body"])
            st.latex(
                r"K_{\mathrm{var}} = \frac{2 e^{rT}}{T}\left("
                r"\int_0^F \frac{P(K)}{K^2}\,dK + \int_F^\infty \frac{C(K)}{K^2}\,dK"
                r"\right), \qquad K_{\mathrm{vol\text{-}eq}} = \sqrt{K_{\mathrm{var}}}"
            )

        var_notional = vega_notional / (2.0 * max(rep["k_vol_eq"], 1e-6))
        st.markdown(f"#### {t['rep_table_hdr']}")
        rep_rows = [
            [t["row_forward"], f"{rep['forward']:.2f}", t["note_forward"]],
            [t["row_atm_iv"], f"{atm_vol * 100.0:.2f}%", t["note_atm_iv"]],
            [t["row_kvar_rep"], f"{rep['k_var']:.6f}", t["note_kvar_rep"]],
            [t["row_kvol_eq"], f"{rep['k_vol_eq'] * 100.0:.2f}%", t["note_kvol_eq"]],
            [
                t["row_atm_gap"],
                f"{rep['atm_gap'] * 100.0:+.2f}% ({gap_bps:+.1f} bps)",
                t["note_atm_gap"],
            ],
            [t["row_put_share"], f"{rep['put_share'] * 100.0:.1f}%", t["note_put_share"]],
            [t["row_call_share"], f"{rep['call_share'] * 100.0:.1f}%", t["note_call_share"]],
            [t["row_var_notional"], f"${var_notional:,.0f}", t["note_var_notional"]],
        ]
        st.markdown(markdown_table([t["col_metric"], t["col_value"], t["col_notes"]], rep_rows))
        st.info(
            t["rep_wing_note"].format(
                put_pct=rep["put_share"] * 100.0,
                call_pct=rep["call_share"] * 100.0,
            )
        )

        # Plots: Smile + Replication Weighting Density
        col_p1, col_p2 = st.columns(2)

        with col_p1:
            fig1, ax1 = plt.subplots(figsize=(6.2, 4.0))
            k_zoom = np.linspace(-0.75, 0.75, 240)
            strikes_zoom = rep["forward"] * np.exp(k_zoom)
            vols_zoom, _ = implied_vol_smile(
                strikes_zoom, rep["forward"], atm_vol, skew, convexity
            )
            ax1.plot(strikes_zoom, vols_zoom * 100.0, color="#1f77b4", lw=2.2, label=pt["plot_smile_curve"])
            ax1.axhline(
                rep["k_vol_eq"] * 100.0,
                color="#d62728",
                ls="--",
                lw=1.8,
                label=f"{pt['plot_smile_fair']} ({rep['k_vol_eq']*100:.2f}%)",
            )
            ax1.axhline(
                atm_vol * 100.0,
                color="#2ca02c",
                ls=":",
                lw=1.8,
                label=f"{pt['plot_smile_atm']} ({atm_vol*100:.2f}%)",
            )
            ax1.axvline(rep["forward"], color="#7f7f7f", ls="-.", lw=1.2, label=pt["plot_smile_fwd"])
            ax1.set_title(pt["plot_smile_title"])
            ax1.set_xlabel(pt["plot_smile_x"])
            ax1.set_ylabel(pt["plot_smile_y"])
            ax1.grid(alpha=0.25)
            ax1.legend(fontsize=8.5)
            fig1.tight_layout()
            st.pyplot(fig1)
            plt.close(fig1)

        with col_p2:
            fig2, ax2 = plt.subplots(figsize=(6.2, 4.0))
            mask_p = rep["k_puts"] >= -1.25
            mask_c = rep["k_calls"] <= 1.25
            ax2.fill_between(
                rep["k_puts"][mask_p],
                0.0,
                rep["density_put"][mask_p],
                color="#e15759",
                alpha=0.45,
                label=pt["plot_weight_puts"],
            )
            ax2.plot(rep["k_puts"][mask_p], rep["density_put"][mask_p], color="#c0392b", lw=1.5)
            ax2.fill_between(
                rep["k_calls"][mask_c],
                0.0,
                rep["density_call"][mask_c],
                color="#4e79a7",
                alpha=0.45,
                label=pt["plot_weight_calls"],
            )
            ax2.plot(rep["k_calls"][mask_c], rep["density_call"][mask_c], color="#2c5aa0", lw=1.5)
            ax2.axvline(0.0, color="#333333", ls="--", lw=1.1)
            ax2.set_title(pt["plot_weight_title"])
            ax2.set_xlabel(pt["plot_weight_x"])
            ax2.set_ylabel(pt["plot_weight_y"])
            ax2.grid(alpha=0.25)
            ax2.legend(fontsize=8.5)
            fig2.tight_layout()
            st.pyplot(fig2)
            plt.close(fig2)

        # Sensitivity plot: ATM Gap vs Convexity across Skew regimes
        st.markdown(f"#### {t['rep_sens_hdr']}")
        c_grid = np.linspace(0.0, 0.70, 15)
        skew_levels = [-0.30, -0.15, 0.00, 0.15]
        fig3, ax3 = plt.subplots(figsize=(8.8, 3.6))
        colors = ["#d62728", "#ff7f0e", "#2ca02c", "#1f77b4"]
        for s_val, col in zip(skew_levels, colors, strict=True):
            gaps = []
            for c_val in c_grid:
                res_s = replicate_variance_swap(
                    s0, r, q, maturity, atm_vol, s_val, float(c_val), min(n_strikes, 240), grid_width_std
                )
                gaps.append(res_s["atm_gap"] * 10000.0)
            ax3.plot(c_grid, gaps, marker="o", ms=3.5, lw=1.8, color=col, label=f"s = {s_val:+.2f}")
        ax3.scatter([convexity], [gap_bps], color="black", s=65, zorder=6, label=pt["plot_sens_cur"])
        ax3.axhline(0.0, color="#666666", lw=1.0, ls=":")
        ax3.set_title(pt["plot_sens_title"])
        ax3.set_xlabel(pt["plot_sens_x"])
        ax3.set_ylabel(pt["plot_sens_y"])
        ax3.grid(alpha=0.25)
        ax3.legend(ncol=3, fontsize=8.5)
        fig3.tight_layout()
        st.pyplot(fig3)
        plt.close(fig3)

    # -------------------------------------------------------------------------
    # TAB 2: Monte Carlo (Black-Scholes vs Heston)
    # -------------------------------------------------------------------------
    with tab2:
        st.subheader(t["mc_title"])
        with st.expander(t["mc_plain_title"], expanded=True):
            st.write(t["mc_plain_body"])
            if feller_lhs >= feller_rhs:
                st.success(t["feller_ok"].format(lhs=feller_lhs, rhs=feller_rhs))
            else:
                st.warning(t["feller_fail"].format(lhs=feller_lhs, rhs=feller_rhs))

        st.markdown(f"#### {t['mc_table_hdr']}")
        bs_p = bs_mc["percentiles_rvol"] * 100.0
        he_p = heston_mc["percentiles_rvol"] * 100.0
        mc_rows = [
            [t["row_analytic_var"], f"{bs_mc['analytic_kvar']:.6f}", f"{heston_mc['analytic_kvar']:.6f}"],
            [t["row_mc_var"], f"{bs_mc['mc_kvar']:.6f}", f"{heston_mc['mc_kvar']:.6f}"],
            [t["row_mc_se"], f"{bs_mc['mc_se']:.6f}", f"{heston_mc['mc_se']:.6f}"],
            [t["row_analytic_vol"], f"{atm_vol * 100.0:.2f}%", f"{heston_mc['analytic_kvol_eq'] * 100.0:.2f}%"],
            [t["row_mc_vol_eq"], f"{bs_mc['mc_kvol_eq'] * 100.0:.2f}%", f"{heston_mc['mc_kvol_eq'] * 100.0:.2f}%"],
            [t["row_mc_vol_swap"], f"{bs_mc['mc_kvol'] * 100.0:.2f}%", f"{heston_mc['mc_kvol'] * 100.0:.2f}%"],
            [t["row_rv_std"], f"{bs_mc['mc_std_rv']:.6f}", f"{heston_mc['mc_std_rv']:.6f}"],
            [
                t["row_p05_p50_p95"],
                f"{bs_p[0]:.1f}% / {bs_p[1]:.1f}% / {bs_p[2]:.1f}%",
                f"{he_p[0]:.1f}% / {he_p[1]:.1f}% / {he_p[2]:.1f}%",
            ],
        ]
        st.markdown(markdown_table([t["col_metric"], t["col_bs"], t["col_heston"]], mc_rows))

        col_m1, col_m2 = st.columns(2)
        with col_m1:
            fig_h, ax_h = plt.subplots(figsize=(6.2, 4.2))
            ax_h.hist(
                bs_mc["rvol_paths"] * 100.0,
                bins=45,
                density=True,
                alpha=0.45,
                color="#1f77b4",
                label=pt["plot_hist_bs"],
            )
            ax_h.hist(
                heston_mc["rvol_paths"] * 100.0,
                bins=55,
                density=True,
                alpha=0.45,
                color="#ff7f0e",
                label=pt["plot_hist_heston"],
            )
            ax_h.axvline(
                heston_mc["mc_kvol_eq"] * 100.0,
                color="#d62728",
                ls="--",
                lw=1.8,
                label=f"{pt['plot_hist_h_kvar']} ({heston_mc['mc_kvol_eq']*100:.2f}%)",
            )
            ax_h.axvline(
                heston_mc["mc_kvol"] * 100.0,
                color="#2ca02c",
                ls=":",
                lw=1.8,
                label=f"{pt['plot_hist_h_kvol']} ({heston_mc['mc_kvol']*100:.2f}%)",
            )
            ax_h.set_title(pt["plot_hist_title"])
            ax_h.set_xlabel(pt["plot_hist_x"])
            ax_h.set_ylabel(pt["plot_hist_y"])
            ax_h.grid(alpha=0.25)
            ax_h.legend(fontsize=8.0)
            fig_h.tight_layout()
            st.pyplot(fig_h)
            plt.close(fig_h)

        with col_m2:
            fig_p, (ax_s, ax_v) = plt.subplots(2, 1, figsize=(6.2, 4.2), sharex=True)
            t_grid = heston_mc["sample_t"]
            for idx in range(heston_mc["sample_s"].shape[1]):
                ax_s.plot(t_grid, heston_mc["sample_s"][:, idx], lw=1.0, alpha=0.8)
                ax_v.plot(t_grid, np.sqrt(heston_mc["sample_v"][:, idx]) * 100.0, lw=1.0, alpha=0.8)
            ax_v.axhline(
                theta_vol * 100.0,
                color="black",
                ls="--",
                lw=1.3,
                label=f"{pt['plot_paths_theta']} ({theta_vol*100:.1f}%)",
            )
            ax_s.set_title(pt["plot_paths_s_title"])
            ax_s.set_ylabel(pt["plot_paths_sy"])
            ax_s.grid(alpha=0.25)
            ax_v.set_title(pt["plot_paths_v_title"])
            ax_v.set_xlabel(pt["plot_paths_x"])
            ax_v.set_ylabel(pt["plot_paths_vy"])
            ax_v.grid(alpha=0.25)
            ax_v.legend(fontsize=8.0)
            fig_p.tight_layout()
            st.pyplot(fig_p)
            plt.close(fig_p)

        # Payoff profile comparison (Variance Swap vs Volatility Swap)
        st.markdown(f"#### {t['payoff_hdr']}")
        st.write(t["payoff_caption"])
        rv_grid_vol = np.linspace(
            max(0.02, heston_mc["mc_kvol_eq"] * 0.35),
            heston_mc["mc_kvol_eq"] * 1.85,
            200,
        )
        k_var_h = heston_mc["mc_kvar"]
        k_vol_eq_h = heston_mc["mc_kvol_eq"]
        k_vol_h = heston_mc["mc_kvol"]
        n_var_h = vega_notional / (2.0 * max(k_vol_eq_h, 1e-6))

        payoff_var_k = (n_var_h * (rv_grid_vol ** 2 - k_var_h)) / 1000.0
        payoff_vol_k = (vega_notional * (rv_grid_vol - k_vol_h) * 100.0) / 1000.0
        # Note: vega_notional is $ per 1 vol point (0.01), so in decimal vol:
        # N_var = N_vega / (2 * K_vol_eq * 100)? Let's keep both consistently in decimal vol:
        # With N_vega ($ per 1.00 = 100 vol pts? Standard convention: N_vega is $ per 1 vol pt = 0.01).
        # Let's make both curves share exact slope N_vega per 1 vol point (0.01):
        # d/d(sigma_pct) [N_var_pct * (sigma_pct^2 - K_pct^2)] = 2 * N_var_pct * K_pct = N_vega
        n_var_pct = vega_notional / (2.0 * max(k_vol_eq_h * 100.0, 1e-6))
        payoff_var_k = (n_var_pct * ((rv_grid_vol * 100.0) ** 2 - (k_vol_eq_h * 100.0) ** 2)) / 1000.0
        payoff_vol_k = (vega_notional * ((rv_grid_vol - k_vol_h) * 100.0)) / 1000.0

        fig_pay, ax_pay = plt.subplots(figsize=(8.8, 3.4))
        ax_pay.plot(rv_grid_vol * 100.0, payoff_var_k, color="#d62728", lw=2.2, label=pt["plot_payoff_var"])
        ax_pay.plot(rv_grid_vol * 100.0, payoff_vol_k, color="#1f77b4", lw=2.0, ls="--", label=pt["plot_payoff_vol"])
        ax_pay.axhline(0.0, color="#555555", lw=1.0, ls=":")
        ax_pay.axvline(k_vol_eq_h * 100.0, color="#d62728", lw=1.0, ls=":")
        ax_pay.axvline(k_vol_h * 100.0, color="#1f77b4", lw=1.0, ls=":")
        ax_pay.set_title(pt["plot_payoff_title"])
        ax_pay.set_xlabel(pt["plot_payoff_x"])
        ax_pay.set_ylabel(pt["plot_payoff_y"])
        ax_pay.grid(alpha=0.25)
        ax_pay.legend(fontsize=8.5)
        fig_pay.tight_layout()
        st.pyplot(fig_pay)
        plt.close(fig_pay)

    # -------------------------------------------------------------------------
    # TAB 3: Volatility Swap Convexity Adjustment
    # -------------------------------------------------------------------------
    with tab3:
        st.subheader(t["conv_title"])
        with st.expander(t["conv_plain_title"], expanded=True):
            st.write(t["conv_plain_body"])
            st.latex(
                r"K_{\mathrm{vol}} = \mathbb{E}\!\left[\sqrt{RV}\right] \approx "
                r"\sqrt{K_{\mathrm{var}}} - \frac{\mathrm{Var}(RV)}{8\,K_{\mathrm{var}}^{3/2}}"
            )

        st.markdown(f"#### {t['conv_table_hdr']}")
        bs_adj_bps = (bs_mc["mc_kvol_eq"] - bs_mc["mc_kvol"]) * 10000.0
        bs_err_bps = (bs_mc["kvol_taylor"] - bs_mc["mc_kvol"]) * 10000.0

        he_emp_adj_bps = (heston_mc["mc_kvol_eq"] - heston_mc["mc_kvol"]) * 10000.0
        he_emp_err_bps = (heston_mc["mc_kvol_taylor"] - heston_mc["mc_kvol"]) * 10000.0

        he_ana_adj_bps = (heston_mc["analytic_kvol_eq"] - heston_mc["analytic_kvol_taylor"]) * 10000.0
        he_ana_err_bps = (heston_mc["analytic_kvol_taylor"] - heston_mc["mc_kvol"]) * 10000.0

        conv_rows = [
            [
                t["row_bs_emp"],
                f"{bs_mc['mc_kvol_eq'] * 100.0:.2f}%",
                f"{bs_mc['mc_kvol'] * 100.0:.2f}%",
                f"{bs_mc['kvol_taylor'] * 100.0:.2f}%",
                f"{bs_adj_bps:.2f}",
                f"{bs_err_bps:+.2f}",
            ],
            [
                t["row_heston_emp"],
                f"{heston_mc['mc_kvol_eq'] * 100.0:.2f}%",
                f"{heston_mc['mc_kvol'] * 100.0:.2f}%",
                f"{heston_mc['mc_kvol_taylor'] * 100.0:.2f}%",
                f"{he_emp_adj_bps:.2f}",
                f"{he_emp_err_bps:+.2f}",
            ],
            [
                t["row_heston_ana"],
                f"{heston_mc['analytic_kvol_eq'] * 100.0:.2f}%",
                f"{heston_mc['mc_kvol'] * 100.0:.2f}%",
                f"{heston_mc['analytic_kvol_taylor'] * 100.0:.2f}%",
                f"{he_ana_adj_bps:.2f}",
                f"{he_ana_err_bps:+.2f}",
            ],
        ]
        st.markdown(
            markdown_table(
                [
                    t["col_model"],
                    t["col_kvar_vol"],
                    t["col_kvol_mc"],
                    t["col_kvol_taylor"],
                    t["col_adj_bps"],
                    t["col_approx_err"],
                ],
                conv_rows,
            )
        )

        # Plot Convexity Adjustment vs Vol-of-Vol (xi)
        xi_grid = np.linspace(0.0, max(0.80, xi * 1.2), 60)
        kvar_h_ana = heston_mc["analytic_kvar"]
        kvol_eq_ana = heston_mc["analytic_kvol_eq"]
        ana_adj_curve = []
        for xi_val in xi_grid:
            var_v = heston_analytic_variance_of_avg_var(v0, kappa, theta, float(xi_val), maturity)
            kvol_approx = vol_swap_taylor_approx(kvar_h_ana, var_v)
            ana_adj_curve.append((kvol_eq_ana - kvol_approx) * 10000.0)

        fig_c, ax_c = plt.subplots(figsize=(8.8, 3.8))
        ax_c.plot(xi_grid, ana_adj_curve, color="#1f77b4", lw=2.2, label=pt["plot_conv_ana"])
        ax_c.scatter([xi], [he_emp_adj_bps], color="#d62728", s=75, zorder=6, label=pt["plot_conv_mc_pt"])
        ax_c.scatter(
            [xi],
            [he_ana_adj_bps],
            color="#2ca02c",
            marker="^",
            s=75,
            zorder=6,
            label=pt["plot_conv_ana_pt"],
        )
        ax_c.set_title(pt["plot_conv_title"])
        ax_c.set_xlabel(pt["plot_conv_x"])
        ax_c.set_ylabel(pt["plot_conv_y"])
        ax_c.grid(alpha=0.25)
        ax_c.legend(fontsize=8.5)
        fig_c.tight_layout()
        st.pyplot(fig_c)
        plt.close(fig_c)

    # -------------------------------------------------------------------------
    # TAB 4: Verification Panel
    # -------------------------------------------------------------------------
    with tab4:
        st.subheader(t["verify_title"])
        st.write(t["verify_plain"])

        # Round 4 uniform summary panel: slot reserved at the top of this tab,
        # filled at the end once every detailed check below has been computed.
        verification_panel_slot = st.empty()

        # Check 1: Flat-vol replication vs BS sigma^2
        flat_ref = atm_vol * atm_vol
        flat_comp = verif["flat_rep"]["k_var"]
        flat_err = abs(flat_comp - flat_ref)
        flat_rel_bps = abs(verif["flat_rep"]["k_vol_eq"] - atm_vol) * 10000.0
        flat_tol = 1e-4
        chk1_pass = flat_err <= flat_tol

        # Check 2a: BS MC RV vs Analytic BS sigma^2 within SE
        bs_err = abs(bs_mc["mc_kvar"] - bs_mc["analytic_kvar"])
        bs_z = bs_err / max(bs_mc["mc_se"], 1e-12)
        z_tol = 2.5
        chk2_pass = bs_z <= z_tol

        # Check 2b: Heston MC RV vs Analytic Heston K_var within SE
        he_err = abs(heston_mc["mc_kvar"] - heston_mc["analytic_kvar"])
        he_z = he_err / max(heston_mc["mc_se"], 1e-12)
        chk3_pass = he_z <= z_tol

        # Check 3: Smile convexity monotonicity
        ladder_vals = verif["ladder_kvar"]
        step_deltas = [ladder_vals[i + 1] - ladder_vals[i] for i in range(len(ladder_vals) - 1)]
        min_step = min(step_deltas)
        chk4_pass = all(d > 0.0 for d in step_deltas)

        # Check 4: Jensen's inequality (K_vol <= sqrt(K_var))
        jensen_diff = heston_mc["mc_kvol"] - heston_mc["mc_kvol_eq"]
        chk5_pass = jensen_diff <= 1e-12

        checks_passed = sum([chk1_pass, chk2_pass, chk3_pass, chk4_pass, chk5_pass])
        total_checks = 5
        if checks_passed == total_checks:
            st.success(t["verify_banner_pass"].format(passed=checks_passed, total=total_checks))
        else:
            st.warning(t["verify_banner_warn"].format(passed=checks_passed, total=total_checks))

        def badge(ok: bool) -> str:
            return f"**{t['status_pass']}**" if ok else f"**{t['status_fail']}**"

        verify_rows = [
            [
                t["chk1_name"],
                f"{flat_ref:.6f}",
                f"{flat_comp:.6f}",
                f"{flat_err:.2e}",
                f"{flat_rel_bps:.3f} bps",
                t["chk1_tol"].format(tol=flat_tol),
                badge(chk1_pass),
            ],
            [
                t["chk2_name"],
                f"{bs_mc['analytic_kvar']:.6f}",
                f"{bs_mc['mc_kvar']:.6f}",
                f"{bs_err:.2e}",
                f"z = {bs_z:.2f} (SE={bs_mc['mc_se']:.2e})",
                t["chk_mc_tol"].format(z_tol=z_tol),
                badge(chk2_pass),
            ],
            [
                t["chk3_name"],
                f"{heston_mc['analytic_kvar']:.6f}",
                f"{heston_mc['mc_kvar']:.6f}",
                f"{he_err:.2e}",
                f"z = {he_z:.2f} (SE={heston_mc['mc_se']:.2e})",
                t["chk_mc_tol"].format(z_tol=z_tol),
                badge(chk3_pass),
            ],
            [
                t["chk4_name"],
                t["chk4_ref"].format(n_steps=len(step_deltas)),
                t["chk4_val"].format(min_step=min_step),
                "—",
                f"c: {verif['conv_ladder'][0]:.2f} -> {verif['conv_ladder'][-1]:.2f}",
                t["chk4_tol"],
                badge(chk4_pass),
            ],
            [
                t["chk5_name"],
                t["chk5_ref"],
                t["chk5_val"].format(diff_bps=jensen_diff * 10000.0),
                f"{abs(jensen_diff):.2e}",
                f"{(jensen_diff / max(heston_mc['mc_kvol_eq'], 1e-9)) * 100.0:+.2f}%",
                t["chk5_tol"],
                badge(chk5_pass),
            ],
        ]
        st.markdown(
            markdown_table(
                [
                    t["col_check"],
                    t["col_ref"],
                    t["col_comp"],
                    t["col_err"],
                    t["col_rel"],
                    t["col_tol"],
                    t["col_status"],
                ],
                verify_rows,
            )
        )

        # Smile convexity ladder table
        st.markdown(f"#### {t['verify_ladder_hdr']}")
        ladder_rows = []
        for idx, (c_val, kv, kvol) in enumerate(
            zip(verif["conv_ladder"], verif["ladder_kvar"], verif["ladder_kvol"], strict=True)
        ):
            delta_str = "—" if idx == 0 else f"{(kv - verif['ladder_kvar'][idx - 1]):+.6f}"
            ladder_rows.append([f"{c_val:.2f}", f"{kv:.6f}", f"{kvol * 100.0:.2f}%", delta_str])
        st.markdown(
            markdown_table(
                [t["col_conv_c"], t["col_kvar_val"], t["col_kvol_val"], t["col_step_delta"]],
                ladder_rows,
            )
        )

        # Verification plots
        col_v1, col_v2 = st.columns(2)
        with col_v1:
            fig_v1, ax_v1 = plt.subplots(figsize=(6.2, 3.8))
            ax_v1.semilogy(verif["grid_sizes"], verif["conv_errors"], marker="o", lw=2.0, color="#1f77b4")
            ax_v1.axhline(flat_tol, color="#d62728", ls="--", lw=1.3, label=f"Tol = {flat_tol:.0e}")
            ax_v1.set_title(pt["plot_convg_title"])
            ax_v1.set_xlabel(pt["plot_convg_x"])
            ax_v1.set_ylabel(pt["plot_convg_y"])
            ax_v1.grid(True, which="both", alpha=0.25)
            ax_v1.legend(fontsize=8.5)
            fig_v1.tight_layout()
            st.pyplot(fig_v1)
            plt.close(fig_v1)

        with col_v2:
            fig_v2, ax_v2 = plt.subplots(figsize=(6.2, 3.8))
            ax_v2.plot(
                verif["conv_ladder"],
                verif["ladder_kvar"],
                marker="s",
                lw=2.2,
                color="#2ca02c",
            )
            ax_v2.set_title(pt["plot_mono_title"])
            ax_v2.set_xlabel(pt["plot_mono_x"])
            ax_v2.set_ylabel(pt["plot_mono_y"])
            ax_v2.grid(alpha=0.25)
            fig_v2.tight_layout()
            st.pyplot(fig_v2)
            plt.close(fig_v2)


        # --- Round 4 uniform summary panel (rendered in the slot at the top) ---
        with verification_panel_slot.container():
            render_verification_panel(
                [
                    VerificationCheck(
                        name_en="Flat-vol log-contract replication strike = \u03c3\u00b2",
                        name_zh="平波动率对数合约复制行权方差等于 \u03c3\u00b2",
                        passed=bool(chk1_pass),
                        expected=float(flat_ref),
                        actual=float(flat_comp),
                        tolerance=float(flat_tol),
                        detail_en=f"abs err {flat_err:.2e} ({flat_rel_bps:.3f} bps in vol)",
                        detail_zh=f"绝对误差 {flat_err:.2e}（波动率 {flat_rel_bps:.3f} bps）",
                    ),
                    VerificationCheck(
                        name_en="MC realized variance matches fair strike",
                        name_zh="蒙特卡洛已实现方差匹配公平方差行权价",
                        passed=bool(chk2_pass and chk3_pass),
                        expected=float(bs_mc["analytic_kvar"]),
                        actual=float(bs_mc["mc_kvar"]),
                        tolerance=f"{z_tol} SE ({z_tol * bs_mc['mc_se']:.2e})",
                        detail_en=(
                            f"BS shown (z = {bs_z:.2f}); Heston MC "
                            f"{heston_mc['mc_kvar']:.6f} vs {heston_mc['analytic_kvar']:.6f} "
                            f"(z = {he_z:.2f})"
                        ),
                        detail_zh=(
                            f"显示 BS（z = {bs_z:.2f}）；Heston MC "
                            f"{heston_mc['mc_kvar']:.6f} vs {heston_mc['analytic_kvar']:.6f}"
                            f"（z = {he_z:.2f}）"
                        ),
                    ),
                    VerificationCheck(
                        name_en="Smile convexity raises fair variance strike",
                        name_zh="波动率微笑凸性抬升公平方差行权价",
                        passed=bool(chk4_pass),
                        expected=f"> {ladder_vals[0]:.6f}",
                        actual=float(ladder_vals[-1]),
                        tolerance="every step > 0",
                        detail_en=f"min ladder step {min_step:+.2e} over {len(step_deltas)} steps",
                        detail_zh=f"{len(step_deltas)} 步中最小步长 {min_step:+.2e}",
                    ),
                    VerificationCheck(
                        name_en="Jensen's inequality (Heston K_vol \u2264 \u221aK_var)",
                        name_zh="琴生不等式检验（Heston K_vol \u2264 \u221aK_var）",
                        passed=bool(chk5_pass),
                        expected=f"<= {heston_mc['mc_kvol_eq']:.6f}",
                        actual=float(heston_mc["mc_kvol"]),
                        tolerance="diff <= 0",
                        detail_en=f"K_vol - sqrt(K_var) = {jensen_diff * 10000.0:+.2f} bps",
                        detail_zh=f"K_vol - sqrt(K_var) = {jensen_diff * 10000.0:+.2f} bps",
                    ),
                ],
                lang=lang,
                show_heading=False,
            )

    # -------------------------------------------------------------------------
    # TAB 5: Plain-Language Guide & Formulas
    # -------------------------------------------------------------------------
    with tab5:
        st.subheader(t["guide_title"])

        st.markdown(f"#### {t['guide_sec1_hdr']}")
        st.write(t["guide_sec1_body"])
        st.latex(
            r"\mathrm{Payoff} = N_{\mathrm{var}} \left(RV - K_{\mathrm{var}}\right), \qquad "
            r"RV = \frac{1}{T}\sum_{i=1}^{M}\left(\ln\frac{S_{t_i}}{S_{t_{i-1}}}\right)^2"
        )

        st.markdown(f"#### {t['guide_sec2_hdr']}")
        st.write(t["guide_sec2_body"])
        st.latex(
            r"K_{\mathrm{var}} = \frac{2e^{rT}}{T}\left("
            r"\int_0^F \frac{P(K)}{K^2}\,dK + \int_F^\infty \frac{C(K)}{K^2}\,dK\right)"
        )

        st.markdown(f"#### {t['guide_sec3_hdr']}")
        st.write(t["guide_sec3_body"])
        st.latex(
            r"dv_t = \kappa(\theta - v_t)\,dt + \xi\sqrt{v_t}\,dW_t^v, \qquad "
            r"K_{\mathrm{var}}^{\mathrm{Heston}} = \theta + (v_0 - \theta)\frac{1 - e^{-\kappa T}}{\kappa T}"
        )

        st.markdown(f"#### {t['guide_sec4_hdr']}")
        st.write(t["guide_sec4_body"])
        st.latex(
            r"K_{\mathrm{vol}} = \mathbb{E}\!\left[\sqrt{RV}\right] \approx "
            r"\sqrt{K_{\mathrm{var}}} - \frac{\mathrm{Var}(RV)}{8\,K_{\mathrm{var}}^{3/2}}"
        )

        st.markdown(f"#### {t['guide_smile_hdr']}")
        st.write(t["guide_smile_body"])
        st.latex(
            r"k = \ln\!\left(\frac{K}{F}\right), \quad u(k) = \frac{k}{\sqrt{1 + k^2}}, \quad "
            r"\sigma(k) = \sigma_{\mathrm{ATM}} + s\,u(k) + c\,u(k)^2"
        )


if __name__ == "__main__":
    run_with_state_persistence(main, "lab22", PERSISTED_PARAMS)
