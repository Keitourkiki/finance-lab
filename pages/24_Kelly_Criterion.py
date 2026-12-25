"""#24 · Kelly Criterion: Standalone Bilingual Streamlit Application.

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
from mc_lab.state_store import NO_DEFAULT, run_with_state_persistence  # noqa: E402

# R5 cross-page edit persistence allowlist: session key -> default
# (NO_DEFAULT = page init/default applies; "*" = dynamic key prefix;
# language value is carried by canonical flab::lang, default declares style).
PERSISTED_PARAMS = {
    'flab::w::lab24::lang': "English",
    'flab::w::lab24::p': 0.55,
    'flab::w::lab24::b': 1.0,
    'flab::w::lab24::mu_pct': 10.0,
    'flab::w::lab24::rf_pct': 3.0,
    'flab::w::lab24::sigma_pct': 20.0,
    'flab::w::lab24::horizon_bets': 300,
    'flab::w::lab24::horizon_yrs': 10.0,
    'flab::w::lab24::steps_per_yr': 52,
    'flab::w::lab24::n_paths': 2000,
    'flab::w::lab24::seed': 42,
    'flab::w::lab24::rho12': NO_DEFAULT,
    'flab::w::lab24::rho13': NO_DEFAULT,
    'flab::w::lab24::rho23': NO_DEFAULT,
    'flab::w::lab24::mu1': NO_DEFAULT,
    'flab::w::lab24::vol1': NO_DEFAULT,
    'flab::w::lab24::mu2': NO_DEFAULT,
    'flab::w::lab24::vol2': NO_DEFAULT,
    'flab::w::lab24::mu3': NO_DEFAULT,
    'flab::w::lab24::vol3': NO_DEFAULT,
}

# =============================================================================
# 1. Bilingual Translation Dictionary (English & Chinese)
#    Every key accessed via t[...] or pt[...] is defined in BOTH "en" and "zh".
# =============================================================================

TRANSLATIONS: dict[str, dict[str, str]] = {
    "en": {
        "app_title": "#24 · Kelly Criterion",
        "app_subtitle": (
            "Optimal bet sizing for binary wagers and normally distributed returns, "
            "full/half/quarter Kelly growth curves, seed-fixed wealth & drawdown simulations, "
            "closed-form multi-asset Kelly allocation, and numerical verification."
        ),
        "lang_label": "Language / 语言",
        # Sidebar headers & inputs
        "sb_bin_hdr": "Binary Bet Parameters",
        "sb_norm_hdr": "Normal Returns (Continuous Kelly)",
        "sb_sim_hdr": "Simulation Settings",
        "inp_p": "Win Probability (p)",
        "inp_b": "Net Odds on Win (b : 1)",
        "inp_mu": "Expected Annual Return mu (%)",
        "inp_rf": "Risk-Free Rate r_f (%)",
        "inp_sigma": "Annual Volatility sigma (%)",
        "inp_horizon_bets": "Binary Horizon (Number of Bets)",
        "inp_horizon_yrs": "Normal / Multi-Asset Horizon (Years)",
        "inp_steps_yr": "Rebalancing Steps per Year",
        "inp_n_paths": "Monte Carlo Paths",
        "inp_seed": "Random Seed (Default 42)",
        "help_p": "Probability of winning each independent binary bet (q = 1 - p).",
        "help_b": "Net profit per $1 risked on a win (b = 1.0 is an even-money coin flip).",
        "help_mu": "Expected annual return of the risky asset before subtracting risk-free rate.",
        "help_sigma": "Annualized standard deviation of the risky asset return.",
        "help_seed": "Fixed seed guarantees reproducible wealth paths and verification stats.",
        # Validation & advisories
        "val_err_hdr": "Please adjust the highlighted input settings:",
        "val_p_range": "Win probability p must lie strictly between 0.01 and 0.99.",
        "val_b_pos": "Net odds b must be strictly positive.",
        "val_sigma_pos": "Annual volatility sigma must be strictly positive (at least 1%).",
        "val_sim_min": "Simulations require at least 200 paths and at least 20 steps.",
        "warn_bin_no_edge": (
            "Binary bet edge is non-positive (p*b - q = {edge:+.4f} <= 0). "
            "Optimal Kelly fraction is 0%: betting any positive fraction loses compounding wealth."
        ),
        "warn_norm_no_edge": (
            "Risky asset excess return is non-positive (mu - r_f = {excess:+.2f}% <= 0). "
            "Optimal long Kelly fraction is 0% (or negative if shorting is allowed)."
        ),
        "warn_high_lev": (
            "Normal-return Full Kelly leverage f* = {f_star:.2f}x is high because the Sharpe ratio "
            "is large relative to volatility; practitioners typically scale to Half or Quarter Kelly."
        ),
        # KPI strip
        "kpi_bin_f": "Binary Full Kelly f*",
        "kpi_bin_delta": "Edge = {edge:+.4f} | g(f*) = {g_bps:+.1f} bps/bet",
        "kpi_norm_f": "Normal Returns Kelly f*",
        "kpi_norm_delta": "Sharpe = {sr:.2f} | g(f*) = {g_pct:.2f}%/yr",
        "kpi_half_dd": "Binary Half vs Full Max DD",
        "kpi_half_delta": "Full DD: {full_dd:.1f}% (Half cuts DD)",
        "kpi_multi_g": "Multi-Asset Kelly Growth",
        "kpi_multi_delta": "Gross Lev = {gross:.2f}x | SR = {sr:.2f}",
        # Tabs
        "tab_bin": "1. Binary Bet Kelly",
        "tab_norm": "2. Normal Returns Kelly",
        "tab_multi": "3. Multi-Asset Kelly",
        "tab_verify": "4. Verification Panel",
        "tab_guide": "5. Plain-Language Guide",
        # Strategy names
        "strat_q": "Quarter Kelly (0.25x)",
        "strat_h": "Half Kelly (0.50x)",
        "strat_f": "Full Kelly (1.00x)",
        "strat_o": "Over-Kelly ({mult:.2f}x)",
        "strat_eq": "Equal Weight (1/N)",
        "strat_naive": "Naive Uncorrelated Kelly",
        # Tab 1: Binary Bet
        "t1_hdr": "Binary Bet Sizing: Growth Curves, Wealth Paths & Drawdowns",
        "t1_plain_hdr": "Plain-Language Intuition: Why Full Kelly Maximizes Compounding (and Why Over-Betting Hurts)",
        "t1_plain_body": (
            "When you repeatedly reinvest a fraction f of your bankroll into a favorable bet, "
            "the Kelly fraction f* = p - q/b maximizes the long-run compound growth rate. "
            "Betting half of Kelly (0.5 f*) gives up only about 25% of the growth rate while cutting "
            "volatility in half and sharply reducing painful drawdowns. Betting beyond 2 f* turns "
            "expected compound growth negative even on a winning game."
        ),
        "t1_tbl_hdr": "Binary Bet Strategy Comparison (Seed = {seed}, {paths} Paths, {steps} Bets)",
        "col_strat": "Strategy",
        "col_frac": "Bet Fraction f",
        "col_g_ana": "Analytic g(f)",
        "col_g_sim": "Simulated g(f)",
        "col_g_pct_max": "% of Max Growth",
        "col_med_w": "Median Terminal W",
        "col_mean_dd": "Mean Max DD",
        "col_p95_dd": "95th Pct Max DD",
        "col_prob_dd50": "P(Max DD >= 50%)",
        "plt_bin_g_title": "Binary Bet Expected Log Growth Rate g(f)",
        "plt_bin_g_x": "Fraction of Bankroll Bet (f)",
        "plt_bin_g_y": "Expected Log Growth per Bet g(f) (%)",
        "plt_bin_g_curve": "Analytic g(f)",
        "plt_bin_g_zero": "Zero Growth",
        "plt_bin_dd_title": "Simulated Max Drawdown Distribution (Binary Bet)",
        "plt_bin_dd_x": "Maximum Drawdown (%)",
        "plt_bin_dd_y": "Density",
        "plt_bin_path_title": "Sample Wealth Paths (Seed = {seed}, Log Scale)",
        "plt_bin_path_x": "Bet Number",
        "plt_bin_path_y": "Wealth W(t) (Start = 1.0, log scale)",
        "plt_bin_med_title": "Median Wealth Trajectory by Kelly Fraction",
        "plt_bin_med_y": "Median Wealth (log scale)",
        # Tab 2: Normal Returns
        "t2_hdr": "Normally Distributed Returns: Continuous Kelly Leverage & Drawdowns",
        "t2_plain_hdr": "Plain-Language Intuition: Excess Return Divided by Variance",
        "t2_plain_body": (
            "For an asset with annual expected return mu, risk-free rate r_f, and volatility sigma, "
            "the continuous-time Kelly leverage is f* = (mu - r_f) / sigma^2. Because growth rate "
            "g(f) = r_f + f(mu - r_f) - 0.5 f^2 sigma^2 is an exact upside-down parabola, Half Kelly "
            "always captures exactly 75% of the excess growth rate with 25% of the variance (half the "
            "volatility), while 2x Full Kelly reduces excess compound growth all the way back to zero."
        ),
        "t2_tbl_hdr": "Normal Returns Strategy Comparison (Seed = {seed}, {paths} Paths, {yrs:.1f} Years)",
        "col_lev": "Leverage f",
        "col_ann_vol": "Portfolio Vol",
        "col_prob_dd30": "P(Max DD >= 30%)",
        "plt_norm_g_title": "Continuous Kelly Growth Rate g(f) vs Leverage",
        "plt_norm_g_x": "Leverage Fraction (f)",
        "plt_norm_g_y": "Annualized Log Growth Rate g(f) (%)",
        "plt_norm_g_curve": "g(f) = r_f + f(mu - r_f) - 0.5 f^2 sigma^2",
        "plt_norm_path_title": "Sample Normal-Return Wealth Paths (Seed = {seed})",
        "plt_norm_path_x": "Time (Years)",
        "plt_norm_path_y": "Wealth W(t) (log scale)",
        "plt_norm_dd_title": "Max Drawdown Comparison: Quarter vs Half vs Full vs Over-Kelly",
        "plt_norm_dd_y": "Drawdown (%)",
        "plt_norm_dd_mean": "Mean Max DD",
        "plt_norm_dd_p95": "95th Pct Max DD",
        # Tab 3: Multi-Asset Kelly
        "t3_hdr": "Multi-Asset Kelly Criterion (Mean-Variance Closed Form)",
        "t3_plain_hdr": "Plain-Language Intuition: Why Correlations Reshape Optimal Kelly Weights",
        "t3_plain_body": (
            "With multiple correlated assets, the Kelly vector is f* = Sigma^(-1) (mu - r_f 1). "
            "Multiplying by the inverse covariance matrix automatically down-weights assets that move "
            "together (avoiding hidden double-betting) and boosts diversifying or negatively correlated "
            "assets that cushion portfolio drawdowns."
        ),
        "t3_inputs_hdr": "Configure 3-Asset Universe (Expected Returns, Volatilities & Correlations)",
        "asset1_name": "Asset 1 (Equities)",
        "asset2_name": "Asset 2 (Bonds)",
        "asset3_name": "Asset 3 (Commodities)",
        "inp_a_mu": "{name} Return (%)",
        "inp_a_vol": "{name} Vol (%)",
        "inp_rho12": "Corr(Asset 1, Asset 2)",
        "inp_rho13": "Corr(Asset 1, Asset 3)",
        "inp_rho23": "Corr(Asset 2, Asset 3)",
        "err_cov_not_spd": (
            "The chosen pairwise correlations do not form a valid positive-definite correlation "
            "matrix (minimum eigenvalue = {min_eig:.4f} <= 0). Adjust one correlation closer to zero."
        ),
        "t3_weights_hdr": "Closed-Form Kelly Allocation Vector vs Benchmarks",
        "col_asset": "Asset",
        "col_excess": "Excess Return",
        "col_vol": "Volatility",
        "col_w_full": "Full Kelly f*",
        "col_w_half": "Half Kelly 0.5 f*",
        "col_w_naive": "Naive (e_i / sig_i^2)",
        "col_w_eq": "Equal Weight",
        "t3_perf_hdr": "Multi-Asset Portfolio Growth & Simulated Drawdowns (Seed = {seed})",
        "col_gross_lev": "Gross Exposure",
        "col_net_lev": "Net Exposure",
        "col_sharpe": "Sharpe Ratio",
        "plt_ma_w_title": "Optimal Multi-Asset Kelly Weights vs Naive Uncorrelated Weights",
        "plt_ma_w_y": "Portfolio Weight (x Capital)",
        "plt_ma_p_title": "Multi-Asset Simulated Median Wealth (Seed = {seed})",
        "plt_ma_p_x": "Time (Years)",
        "plt_ma_p_y": "Median Wealth (log scale)",
        # Tab 4: Verification Panel
        "t4_hdr": "Numerical & Mathematical Verification Panel",
        "t4_plain": (
            "This panel independently verifies the four core mathematical properties of the Kelly "
            "criterion against closed-form formulas, fixed-seed simulations, and edge-to-zero limits."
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
        "chk1_name": "1. Binary Optimal Fraction Matches Analytic f* = p - q/b",
        "chk1_crit": "|f_num - f*| <= {tol:.0e} & |g'(f*)| <= {tol:.0e}",
        "chk2a_name": "2a. Binary Simulated Long-Run Growth Matches Analytic g(f*)",
        "chk2b_name": "2b. Normal Simulated Long-Run Growth Matches Analytic g(f*)",
        "chk2_crit": "|Sim - Analytic| / SE <= {z_tol:.1f}",
        "chk3a_name": "3a. Full Kelly > Half Kelly Growth & Half Has Lower Variance (Binary)",
        "chk3b_name": "3b. Full Kelly > Half Kelly Growth & Half Has Lower Variance (Normal)",
        "chk3_ref": "g(f*) > g(0.5f*) & Var(0.5f*) < Var(f*)",
        "chk3_comp": "dg={dg:+.2e}, VarRatio={vr:.3f}",
        "chk3_err": "Sim dg={sdg:+.2e}, Sim VR={svr:.3f}",
        "chk3_crit": "dg > 0 & VarRatio < 1 (both Ana & Sim)",
        "chk4_name": "4. Kelly Fraction -> 0 as Edge -> 0 (Binary & Normal)",
        "chk4_ref": "Monotone decrease to 0.000000",
        "chk4_comp": "Bin(1e-4)={fb:.2e}, Norm(1e-4)={fn:.2e}",
        "chk4_err": "At edge=0: Bin={fb0:.1e}, Norm={fn0:.1e}",
        "chk4_crit": "Strictly decreases & equals 0 at edge=0",
        "ver_note_canon": (
            "Note: Current {kind} inputs have non-positive edge, so Checks 1–3 used canonical "
            "positive-edge parameters ({desc}) to verify interior optimality."
        ),
        "t4_edge_hdr": "Verification Detail: Kelly Fraction Convergence as Edge Shrinks to Zero",
        "col_edge": "Edge (p*b - q or mu - r_f)",
        "col_bin_p": "Implied Binary p",
        "col_bin_f": "Binary f* = edge / b",
        "col_norm_f": "Normal f* = edge / sigma^2",
        "plt_ver_e_title": "Verification: Kelly Fraction -> 0 as Edge -> 0",
        "plt_ver_e_x": "Edge (log scale)",
        "plt_ver_e_y": "Optimal Kelly Fraction f* (log scale)",
        "plt_ver_e_bin": "Binary Bet f*",
        "plt_ver_e_norm": "Normal Returns f*",
        "plt_ver_gv_title": "Verification: Full vs Half Kelly Growth-Variance Tradeoff",
        "plt_ver_gv_x": "Per-Period Log Growth Std Dev (%)",
        "plt_ver_gv_y": "Expected Log Growth Rate (%)",
        "plt_ver_gv_bin": "Binary g(f) Frontier (0 to 1.5 f*)",
        "plt_ver_gv_q": "Quarter Kelly",
        "plt_ver_gv_h": "Half Kelly",
        "plt_ver_gv_f": "Full Kelly",
        "plt_ver_gv_o": "Over-Kelly (1.5x)",
        # Tab 5: Guide
        "t5_hdr": "Plain-Language Guide & Core Kelly Formulas",
        "g1_hdr": "1. Binary Bet Kelly Criterion",
        "g1_body": (
            "If each bet risks a fraction f of current capital, paying net odds b on a win (prob p) "
            "and losing the stake on a loss (prob q = 1 - p), maximizing expected log-wealth gives "
            "f* = p - q/b whenever the edge pb - q is positive."
        ),
        "g2_hdr": "2. Normally Distributed Returns (Continuous Kelly)",
        "g2_body": (
            "Under geometric Brownian motion with mean return mu, risk-free rate r_f, and volatility "
            "sigma, expected annualized log growth is quadratic in leverage f. Setting its derivative "
            "to zero yields f* = (mu - r_f) / sigma^2."
        ),
        "g3_hdr": "3. Fractional Kelly: Why Half Kelly Is So Popular",
        "g3_body": (
            "Near the peak of a smooth curve, moving halfway back costs little height while slashing "
            "risk. Under normal returns, Half Kelly delivers 75% of the maximum excess compound growth "
            "with only 25% of the variance, and protects against parameter estimation error (since "
            "over-estimating your edge can accidentally push you past Full Kelly)."
        ),
        "g4_hdr": "4. Multi-Asset Mean-Variance Kelly",
        "g4_body": (
            "For a vector of excess returns e = mu - r_f 1 and covariance matrix Sigma, the "
            "growth-maximizing portfolio vector is f* = Sigma^(-1) e, which aligns directly with the "
            "maximum-Sharpe tangency portfolio scaled by Sharpe / portfolio volatility."
        ),
    },
    "zh": {
        "app_title": "#24 · 凯利准则与资金管理",
        "app_subtitle": (
            "涵盖二元赌局与正态收益资产的最优下注比例、全/半/四分之一凯利增长曲线、"
            "固定种子(42)财富路径与回撤统计、多资产闭式凯利配置及数值基准验证。"
        ),
        "lang_label": "Language / 语言",
        # Sidebar headers & inputs
        "sb_bin_hdr": "二元赌局参数 (Binary Bet)",
        "sb_norm_hdr": "正态收益资产（连续凯利）",
        "sb_sim_hdr": "蒙特卡洛模拟设置",
        "inp_p": "获胜概率 (p)",
        "inp_b": "净赔率 (b : 1)",
        "inp_mu": "预期年化收益率 mu (%)",
        "inp_rf": "无风险利率 r_f (%)",
        "inp_sigma": "年化波动率 sigma (%)",
        "inp_horizon_bets": "二元赌局模拟期数（下注次数）",
        "inp_horizon_yrs": "正态 / 多资产模拟期限（年）",
        "inp_steps_yr": "每年再平衡步数",
        "inp_n_paths": "蒙特卡洛模拟路径数",
        "inp_seed": "固定随机种子（默认 42）",
        "help_p": "每次独立二元下注获胜的概率（失败概率 q = 1 - p）。",
        "help_b": "每下注 1 元获胜时的净盈利（b = 1.0 即 1:1 抛硬币赌局）。",
        "help_mu": "风险资产的预期年化收益率（未扣除无风险利率）。",
        "help_sigma": "风险资产年化收益率标准差。",
        "help_seed": "固定种子确保每次运行的财富路径与验证指标完全可复现。",
        # Validation & advisories
        "val_err_hdr": "请修正以下输入参数后再运行：",
        "val_p_range": "获胜概率 p 必须严格位于 0.01 至 0.99 之间。",
        "val_b_pos": "净赔率 b 必须严格大于 0。",
        "val_sigma_pos": "年化波动率 sigma 必须严格大于 0（至少 1%）。",
        "val_sim_min": "模拟至少需要 200 条路径与 20 个时间步。",
        "warn_bin_no_edge": (
            "当前二元赌局优势非正（p*b - q = {edge:+.4f} <= 0）。"
            "最优凯利比例为 0%：下注任意正比例都会降低长期复利财富。"
        ),
        "warn_norm_no_edge": (
            "当前风险资产超额收益非正（mu - r_f = {excess:+.2f}% <= 0）。"
            "最优多头凯利杠杆为 0%（若允许做空则为负值）。"
        ),
        "warn_high_lev": (
            "当前正态收益全凯利杠杆 f* = {f_star:.2f}x 较高（夏普比率相对波动率较大）；"
            "实务中通常采用半凯利或四分之一凯利控制回撤。"
        ),
        # KPI strip
        "kpi_bin_f": "二元赌局全凯利 f*",
        "kpi_bin_delta": "优势 = {edge:+.4f} | g(f*) = {g_bps:+.1f} bps/次",
        "kpi_norm_f": "正态收益全凯利 f*",
        "kpi_norm_delta": "夏普 = {sr:.2f} | g(f*) = {g_pct:.2f}%/年",
        "kpi_half_dd": "二元半凯利 vs 全凯利最大回撤",
        "kpi_half_delta": "全凯利均值回撤：{full_dd:.1f}%",
        "kpi_multi_g": "多资产凯利年化增长率",
        "kpi_multi_delta": "总敞口 = {gross:.2f}x | 夏普 = {sr:.2f}",
        # Tabs
        "tab_bin": "1. 二元赌局凯利",
        "tab_norm": "2. 正态收益凯利",
        "tab_multi": "3. 多资产均值-方差凯利",
        "tab_verify": "4. 数值验证面板",
        "tab_guide": "5. 通俗原理与公式",
        # Strategy names
        "strat_q": "四分之一凯利 (0.25x)",
        "strat_h": "半凯利 (0.50x)",
        "strat_f": "全凯利 (1.00x)",
        "strat_o": "过度下注 ({mult:.2f}x)",
        "strat_eq": "等权重 (1/N)",
        "strat_naive": "朴素无相关凯利",
        # Tab 1: Binary Bet
        "t1_hdr": "二元赌局最优仓位：增长曲线、财富路径与回撤统计",
        "t1_plain_hdr": "通俗理解：为什么全凯利最大化复利，而过度下注反而亏钱？",
        "t1_plain_body": (
            "当你反复把当前资金的比例 f 投入一个有正期望优势的赌局时，凯利比例 f* = p - q/b "
            "能最大化长期几何复利增长率。只押注半凯利 (0.5 f*) 仅牺牲约 25% 的增长速度，"
            "却能将波动率减半并大幅压缩回撤；而一旦超过 2 f*，即使赌局本身有正优势，长期复利也会转负。"
        ),
        "t1_tbl_hdr": "二元赌局策略对比（种子 = {seed}，{paths} 条路径，{steps} 次下注）",
        "col_strat": "策略",
        "col_frac": "下注比例 f",
        "col_g_ana": "解析增长率 g(f)",
        "col_g_sim": "模拟增长率 g(f)",
        "col_g_pct_max": "占最大增长率比例",
        "col_med_w": "期末财富中位数",
        "col_mean_dd": "平均最大回撤",
        "col_p95_dd": "95% 分位最大回撤",
        "col_prob_dd50": "回撤 >= 50% 概率",
        "plt_bin_g_title": "二元赌局期望对数增长率曲线 g(f)",
        "plt_bin_g_x": "单次下注资金比例 (f)",
        "plt_bin_g_y": "单次期望对数增长率 g(f) (%)",
        "plt_bin_g_curve": "解析增长曲线 g(f)",
        "plt_bin_g_zero": "零增长线",
        "plt_bin_dd_title": "模拟最大回撤分布（二元赌局）",
        "plt_bin_dd_x": "最大回撤 (%)",
        "plt_bin_dd_y": "概率密度",
        "plt_bin_path_title": "财富样本路径（种子 = {seed}，对数纵轴）",
        "plt_bin_path_x": "下注次数",
        "plt_bin_path_y": "财富 W(t)（初始 = 1.0，对数坐标）",
        "plt_bin_med_title": "不同凯利倍数下的中位财富轨迹",
        "plt_bin_med_y": "中位财富（对数坐标）",
        # Tab 2: Normal Returns
        "t2_hdr": "正态分布收益：连续凯利杠杆与回撤对比",
        "t2_plain_hdr": "通俗理解：超额收益除以方差",
        "t2_plain_body": (
            "对于预期年化收益率为 mu、无风险利率为 r_f、年化波动率为 sigma 的风险资产，"
            "连续时间凯利最优杠杆为 f* = (mu - r_f) / sigma^2。由于对数增长率 "
            "g(f) = r_f + f(mu - r_f) - 0.5 f^2 sigma^2 是标准开口向下的抛物线，半凯利恰好保留 "
            "75% 的超额复利增长率，同时将方差降至 25%（波动率减半）；而 2 倍全凯利会把超额复利完全抹平至零。"
        ),
        "t2_tbl_hdr": "正态收益策略对比（种子 = {seed}，{paths} 条路径，{yrs:.1f} 年）",
        "col_lev": "杠杆倍数 f",
        "col_ann_vol": "组合年化波动率",
        "col_prob_dd30": "回撤 >= 30% 概率",
        "plt_norm_g_title": "连续凯利年化增长率 g(f) 随杠杆变化",
        "plt_norm_g_x": "杠杆倍数 (f)",
        "plt_norm_g_y": "年化对数增长率 g(f) (%)",
        "plt_norm_g_curve": "g(f) = r_f + f(mu - r_f) - 0.5 f^2 sigma^2",
        "plt_norm_path_title": "正态收益财富样本路径（种子 = {seed}）",
        "plt_norm_path_x": "时间（年）",
        "plt_norm_path_y": "财富 W(t)（对数坐标）",
        "plt_norm_dd_title": "最大回撤对比：四分之一 / 半 / 全 / 过度凯利",
        "plt_norm_dd_y": "最大回撤 (%)",
        "plt_norm_dd_mean": "平均最大回撤",
        "plt_norm_dd_p95": "95% 分位最大回撤",
        # Tab 3: Multi-Asset Kelly
        "t3_hdr": "多资产凯利准则（均值-方差闭式解）",
        "t3_plain_hdr": "通俗理解：为什么资产相关性会彻底改变凯利权重？",
        "t3_plain_body": (
            "当同时投资多个相关资产时，最优凯利权重向量为 f* = Sigma^(-1) (mu - r_f 1)。"
            "乘以协方差矩阵的逆会自动削减高度正相关资产的权重（避免隐性重复下注），"
            "并增配低相关或负相关资产以平滑组合波动、提升长期复利。"
        ),
        "t3_inputs_hdr": "配置三资产组合（预期收益、波动率与两两相关系数）",
        "asset1_name": "资产 1（股票）",
        "asset2_name": "资产 2（债券）",
        "asset3_name": "资产 3（商品）",
        "inp_a_mu": "{name} 收益率 (%)",
        "inp_a_vol": "{name} 波动率 (%)",
        "inp_rho12": "相关性 Corr(资产1, 资产2)",
        "inp_rho13": "相关性 Corr(资产1, 资产3)",
        "inp_rho23": "相关性 Corr(资产2, 资产3)",
        "err_cov_not_spd": (
            "当前输入的两两相关系数无法构成合法的正定相关矩阵（最小特征值 = {min_eig:.4f} <= 0）。"
            "请将其中一个相关系数调近零。"
        ),
        "t3_weights_hdr": "闭式多资产凯利权重 vs 基准配置",
        "col_asset": "资产",
        "col_excess": "超额收益率",
        "col_vol": "年化波动率",
        "col_w_full": "全凯利 f*",
        "col_w_half": "半凯利 0.5 f*",
        "col_w_naive": "朴素无相关 (e_i / sig_i^2)",
        "col_w_eq": "等权重",
        "t3_perf_hdr": "多资产组合增长率与模拟回撤表现（种子 = {seed}）",
        "col_gross_lev": "总杠杆敞口",
        "col_net_lev": "净敞口",
        "col_sharpe": "夏普比率",
        "plt_ma_w_title": "多资产凯利最优权重 vs 忽略相关性的朴素权重",
        "plt_ma_w_y": "组合权重（本金倍数）",
        "plt_ma_p_title": "多资产模拟中位财富曲线（种子 = {seed}）",
        "plt_ma_p_x": "时间（年）",
        "plt_ma_p_y": "中位财富（对数坐标）",
        # Tab 4: Verification Panel
        "t4_hdr": "数值与数学基准验证面板",
        "t4_plain": (
            "本面板独立检验凯利准则的四项核心数学性质，展示解析基准值、计算/模拟值、误差指标与通过状态。"
        ),
        "ver_pass_banner": "全部验证项目通过（{passed}/{total}）。",
        "ver_warn_banner": "共通过 {passed}/{total} 项验证，请检查下方标记条目。",
        "col_check": "验证项目",
        "col_ref": "基准参考值",
        "col_comp": "计算 / 模拟值",
        "col_err": "误差 / 指标",
        "col_crit": "通过标准",
        "col_status": "状态",
        "status_pass": "通过",
        "status_fail": "未通过",
        "chk1_name": "1. 抛硬币二元赌局最优比例精确等于 f* = p - q/b",
        "chk1_crit": "|f_num - f*| <= {tol:.0e} 且 |g'(f*)| <= {tol:.0e}",
        "chk2a_name": "2a. 二元赌局模拟长期增长率匹配解析 g(f*)",
        "chk2b_name": "2b. 正态收益模拟长期增长率匹配解析 g(f*)",
        "chk2_crit": "|模拟 - 解析| / SE <= {z_tol:.1f}",
        "chk3a_name": "3a. 全凯利期望增长 > 半凯利，且半凯利方差更低（二元）",
        "chk3b_name": "3b. 全凯利期望增长 > 半凯利，且半凯利方差更低（正态）",
        "chk3_ref": "g(f*) > g(0.5f*) 且 Var(0.5f*) < Var(f*)",
        "chk3_comp": "dg={dg:+.2e}, Var比={vr:.3f}",
        "chk3_err": "模拟dg={sdg:+.2e}, 模拟Var比={svr:.3f}",
        "chk3_crit": "解析与模拟均满足 dg > 0 且 Var比 < 1",
        "chk4_name": "4. 优势趋近 0 时凯利比例单调趋近 0（二元与正态）",
        "chk4_ref": "严格递减并收敛于 0.000000",
        "chk4_comp": "二元(1e-4)={fb:.2e}, 正态(1e-4)={fn:.2e}",
        "chk4_err": "优势=0 时：二元={fb0:.1e}, 正态={fn0:.1e}",
        "chk4_crit": "严格递减且 edge=0 时等于 0",
        "ver_note_canon": (
            "提示：当前{kind}输入优势非正，因此验证项 1–3 采用标准正优势基准参数（{desc}）"
            "以检验内点最优性。"
        ),
        "t4_edge_hdr": "验证明细：优势趋近零时凯利比例收敛阶梯表",
        "col_edge": "优势 (p*b - q 或 mu - r_f)",
        "col_bin_p": "对应二元胜率 p",
        "col_bin_f": "二元 f* = edge / b",
        "col_norm_f": "正态 f* = edge / sigma^2",
        "plt_ver_e_title": "验证：优势趋近零时凯利比例趋近零",
        "plt_ver_e_x": "优势 Edge（对数坐标）",
        "plt_ver_e_y": "最优凯利比例 f*（对数坐标）",
        "plt_ver_e_bin": "二元赌局 f*",
        "plt_ver_e_norm": "正态收益 f*",
        "plt_ver_gv_title": "验证：全凯利与半凯利的增长率-波动权衡",
        "plt_ver_gv_x": "单期对数增长标准差 (%)",
        "plt_ver_gv_y": "期望对数增长率 (%)",
        "plt_ver_gv_bin": "二元增长-波动轨迹 (0 至 1.5 f*)",
        "plt_ver_gv_q": "四分之一凯利",
        "plt_ver_gv_h": "半凯利",
        "plt_ver_gv_f": "全凯利",
        "plt_ver_gv_o": "过度下注 (1.5x)",
        # Tab 5: Guide
        "t5_hdr": "通俗原理说明与凯利准则核心公式",
        "g1_hdr": "1. 二元赌局凯利公式",
        "g1_body": (
            "若每次下注投入当前资金的比例 f，赢时获得净赔率 b（概率 p），输时损失本金（概率 q = 1 - p），"
            "最大化期望对数财富即可得到闭式解 f* = p - q/b（要求优势 pb - q > 0）。"
        ),
        "g2_hdr": "2. 正态分布收益（连续时间凯利）",
        "g2_body": (
            "在几何布朗运动假设下，资产年化均值为 mu、无风险利率为 r_f、波动率为 sigma，"
            "组合年化对数增长率是杠杆 f 的二次抛物线，求导置零得到 f* = (mu - r_f) / sigma^2。"
        ),
        "g3_hdr": "3. 分数凯利：为什么半凯利在实战中备受欢迎？",
        "g3_body": (
            "在光滑峰值附近回退一半，只损失很小的高度却能大幅压缩波动。在正态收益下，半凯利保留 75% 的"
            "最大超额复利增长率，方差却只有全凯利的 25%，同时提供防止高估胜率或收益率的安全垫。"
        ),
        "g4_hdr": "4. 多资产均值-方差凯利公式",
        "g4_body": (
            "给定多资产超额收益向量 e = mu - r_f 1 与协方差矩阵 Sigma，最大化组合长期复利增长率的"
            "权重向量为 f* = Sigma^(-1) e，其方向与最大夏普比率切点组合完全一致。"
        ),
    },
}


# =============================================================================
# 2. Matplotlib Font Utility (Prevents Missing CJK Glyph Boxes on Minimal OS)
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
    """Configure Matplotlib fonts and return True if Chinese plot text renders cleanly."""
    plt.rcParams["axes.unicode_minus"] = False
    if lang == "zh":
        cjk_font = detect_cjk_font()
        if cjk_font:
            plt.rcParams["font.sans-serif"] = [cjk_font, "DejaVu Sans"]
            return True
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
    return False


# =============================================================================
# 3. Core Kelly Criterion Quantitative Engine (Pure NumPy + stdlib math)
# =============================================================================

def binary_kelly_analytic(p: float, b: float) -> tuple[float, float]:
    """Return (clamped f* >= 0, raw p - q/b) for a binary bet with win prob p and net odds b."""
    q = 1.0 - p
    raw = p - q / b
    return max(0.0, raw), raw


def binary_growth_rate(f: np.ndarray, p: float, b: float) -> np.ndarray:
    """Expected per-bet log growth rate g(f) = p*ln(1 + b*f) + (1-p)*ln(1 - f)."""
    f_arr = np.asarray(f, dtype=float)
    q = 1.0 - p
    valid = (1.0 + b * f_arr > 0.0) & (1.0 - f_arr > 0.0)
    safe_win = np.where(valid, 1.0 + b * f_arr, 1.0)
    safe_loss = np.where(valid, 1.0 - f_arr, 1.0)
    res = np.where(valid, p * np.log(safe_win) + q * np.log(safe_loss), -np.inf)
    return float(res) if f_arr.ndim == 0 else res


def binary_growth_deriv(f: float, p: float, b: float) -> float:
    """Exact first derivative g'(f) = p*b/(1 + b*f) - (1-p)/(1 - f)."""
    q = 1.0 - p
    return (p * b) / (1.0 + b * f) - q / (1.0 - f)


def binary_log_return_var(f: float, p: float, b: float) -> float:
    """Exact variance of single-bet log return ln(W_{t+1}/W_t) for binary wager."""
    if f <= 0.0 or f >= 1.0:
        return 0.0
    q = 1.0 - p
    diff = math.log((1.0 + b * f) / (1.0 - f))
    return p * q * diff * diff


def binary_kelly_numeric(p: float, b: float, n_iter: int = 90) -> float:
    """Pure-Python golden-section search maximizing g(f) on [0, 1 - 1e-9]."""
    lo = 0.0
    hi = 1.0 - 1e-9
    phi = 0.5 * (math.sqrt(5.0) - 1.0)
    c = hi - phi * (hi - lo)
    d = lo + phi * (hi - lo)
    fc = float(binary_growth_rate(c, p, b))
    fd = float(binary_growth_rate(d, p, b))

    for _ in range(n_iter):
        if fc < fd:
            lo = c
            c = d
            fc = fd
            d = lo + phi * (hi - lo)
            fd = float(binary_growth_rate(d, p, b))
        else:
            hi = d
            d = c
            fd = fc
            c = hi - phi * (hi - lo)
            fc = float(binary_growth_rate(c, p, b))

    f_opt = 0.5 * (lo + hi)
    # Check boundary f = 0 explicitly for non-positive edge
    if float(binary_growth_rate(0.0, p, b)) >= float(binary_growth_rate(f_opt, p, b)):
        return 0.0
    return f_opt


def normal_kelly_analytic(mu: float, rf: float, sigma: float) -> float:
    """Continuous-time Kelly leverage f* = (mu - r_f) / sigma^2."""
    return (mu - rf) / (sigma * sigma)


def normal_growth_rate(f: np.ndarray, mu: float, rf: float, sigma: float) -> np.ndarray:
    """Continuous-time annualized log growth rate g(f) = r_f + f(mu - r_f) - 0.5*f^2*sigma^2."""
    f_arr = np.asarray(f, dtype=float)
    res = rf + f_arr * (mu - rf) - 0.5 * (f_arr * f_arr) * (sigma * sigma)
    return float(res) if f_arr.ndim == 0 else res


def build_cov_matrix(vols: np.ndarray, rho12: float, rho13: float, rho23: float) -> tuple[np.ndarray, np.ndarray, float]:
    """Construct 3x3 correlation and covariance matrices; return (corr, cov, min_eig)."""
    corr = np.array(
        [
            [1.0, rho12, rho13],
            [rho12, 1.0, rho23],
            [rho13, rho23, 1.0],
        ],
        dtype=float,
    )
    min_eig = float(np.min(np.linalg.eigvalsh(corr)))
    cov = np.outer(vols, vols) * corr
    return corr, cov, min_eig


def multi_asset_kelly(mu_vec: np.ndarray, rf: float, cov: np.ndarray) -> np.ndarray:
    """Closed-form mean-variance multi-asset Kelly vector f* = Sigma^(-1) (mu - r_f 1)."""
    excess = mu_vec - rf
    return np.linalg.solve(cov, excess)


def multi_asset_growth_rate(f_vec: np.ndarray, mu_vec: np.ndarray, rf: float, cov: np.ndarray) -> float:
    """Annualized continuous log growth rate g(f) = r_f + f^T(mu - r_f 1) - 0.5*f^T Sigma f."""
    excess = mu_vec - rf
    return float(rf + np.dot(f_vec, excess) - 0.5 * float(f_vec @ cov @ f_vec))


# =============================================================================
# 4. Seed-Fixed Wealth & Drawdown Simulators (Pure NumPy, O(N_paths) Memory)
# =============================================================================

@st.cache_data(show_spinner=False)
def simulate_binary_strategies(
    p: float,
    b: float,
    fractions: tuple[float, ...],
    n_paths: int,
    n_steps: int,
    seed: int,
) -> dict[str, Any]:
    """Simulate binary bet wealth paths and drawdown stats using shared Bernoulli draws."""
    rng = np.random.default_rng(int(seed))
    n_strat = len(fractions)
    n_sample = min(12, n_paths)

    log_w = np.zeros((n_strat, n_paths), dtype=float)
    peak_log_w = np.zeros((n_strat, n_paths), dtype=float)
    max_dd_log = np.zeros((n_strat, n_paths), dtype=float)

    sample_log_w = np.zeros((n_strat, n_steps + 1, n_sample), dtype=float)
    median_log_w = np.zeros((n_strat, n_steps + 1), dtype=float)

    win_logs = np.array([math.log(max(1.0 + b * f, 1e-12)) for f in fractions], dtype=float)
    loss_logs = np.array([math.log(max(1.0 - f, 1e-12)) for f in fractions], dtype=float)

    for step in range(n_steps):
        wins = rng.random(n_paths) < p
        for s_idx in range(n_strat):
            step_ret = np.where(wins, win_logs[s_idx], loss_logs[s_idx])
            log_w[s_idx] += step_ret
            peak_log_w[s_idx] = np.maximum(peak_log_w[s_idx], log_w[s_idx])
            max_dd_log[s_idx] = np.maximum(max_dd_log[s_idx], peak_log_w[s_idx] - log_w[s_idx])
            sample_log_w[s_idx, step + 1] = log_w[s_idx, :n_sample]
            median_log_w[s_idx, step + 1] = float(np.median(log_w[s_idx]))

    stats: list[dict[str, Any]] = []
    for s_idx, f_val in enumerate(fractions):
        g_paths = log_w[s_idx] / n_steps
        max_dd = 1.0 - np.exp(-max_dd_log[s_idx])
        term_log_p50 = float(np.median(log_w[s_idx]))
        # Guard exp against overflow on extreme positive growth
        med_w = math.exp(min(term_log_p50, 700.0))
        stats.append(
            {
                "f": f_val,
                "g_ana": float(binary_growth_rate(f_val, p, b)),
                "g_sim_mean": float(np.mean(g_paths)),
                "g_sim_se": float(np.std(g_paths, ddof=1) / math.sqrt(n_paths)),
                "g_sim_var": float(np.var(g_paths, ddof=1)),
                "step_var_ana": binary_log_return_var(f_val, p, b),
                "med_wealth": med_w,
                "med_log_w": term_log_p50,
                "max_dd_paths": max_dd,
                "mean_max_dd": float(np.mean(max_dd)),
                "med_max_dd": float(np.median(max_dd)),
                "p95_max_dd": float(np.percentile(max_dd, 95.0)),
                "prob_dd30": float(np.mean(max_dd >= 0.30)),
                "prob_dd50": float(np.mean(max_dd >= 0.50)),
            }
        )

    return {
        "stats": stats,
        "sample_log_w": sample_log_w,
        "median_log_w": median_log_w,
        "steps_grid": np.arange(n_steps + 1),
    }


@st.cache_data(show_spinner=False)
def simulate_normal_strategies(
    mu: float,
    rf: float,
    sigma: float,
    fractions: tuple[float, ...],
    horizon_yrs: float,
    steps_per_yr: int,
    n_paths: int,
    seed: int,
) -> dict[str, Any]:
    """Simulate continuous-time Kelly wealth paths under shared Gaussian shocks."""
    rng = np.random.default_rng(int(seed))
    n_steps = max(20, int(round(horizon_yrs * steps_per_yr)))
    dt = horizon_yrs / n_steps
    sqrt_dt = math.sqrt(dt)
    n_strat = len(fractions)
    n_sample = min(12, n_paths)

    log_w = np.zeros((n_strat, n_paths), dtype=float)
    peak_log_w = np.zeros((n_strat, n_paths), dtype=float)
    max_dd_log = np.zeros((n_strat, n_paths), dtype=float)

    sample_log_w = np.zeros((n_strat, n_steps + 1, n_sample), dtype=float)
    median_log_w = np.zeros((n_strat, n_steps + 1), dtype=float)

    drifts = np.array([float(normal_growth_rate(f, mu, rf, sigma)) * dt for f in fractions], dtype=float)
    vols_step = np.array([abs(f) * sigma * sqrt_dt for f in fractions], dtype=float)
    signs = np.array([1.0 if f >= 0.0 else -1.0 for f in fractions], dtype=float)

    for step in range(n_steps):
        z = rng.standard_normal(n_paths)
        for s_idx in range(n_strat):
            log_w[s_idx] += drifts[s_idx] + signs[s_idx] * vols_step[s_idx] * z
            peak_log_w[s_idx] = np.maximum(peak_log_w[s_idx], log_w[s_idx])
            max_dd_log[s_idx] = np.maximum(max_dd_log[s_idx], peak_log_w[s_idx] - log_w[s_idx])
            sample_log_w[s_idx, step + 1] = log_w[s_idx, :n_sample]
            median_log_w[s_idx, step + 1] = float(np.median(log_w[s_idx]))

    stats: list[dict[str, Any]] = []
    for s_idx, f_val in enumerate(fractions):
        g_paths = log_w[s_idx] / horizon_yrs
        max_dd = 1.0 - np.exp(-max_dd_log[s_idx])
        term_log_p50 = float(np.median(log_w[s_idx]))
        med_w = math.exp(min(term_log_p50, 700.0))
        stats.append(
            {
                "f": f_val,
                "g_ana": float(normal_growth_rate(f_val, mu, rf, sigma)),
                "g_sim_mean": float(np.mean(g_paths)),
                "g_sim_se": float(np.std(g_paths, ddof=1) / math.sqrt(n_paths)),
                "g_sim_var": float(np.var(g_paths, ddof=1)),
                "ann_vol": abs(f_val) * sigma,
                "med_wealth": med_w,
                "med_log_w": term_log_p50,
                "mean_max_dd": float(np.mean(max_dd)),
                "med_max_dd": float(np.median(max_dd)),
                "p95_max_dd": float(np.percentile(max_dd, 95.0)),
                "prob_dd30": float(np.mean(max_dd >= 0.30)),
                "prob_dd50": float(np.mean(max_dd >= 0.50)),
            }
        )

    return {
        "stats": stats,
        "sample_log_w": sample_log_w,
        "median_log_w": median_log_w,
        "time_grid": np.linspace(0.0, horizon_yrs, n_steps + 1),
    }


@st.cache_data(show_spinner=False)
def simulate_multi_asset_strategies(
    mu_tuple: tuple[float, ...],
    rf: float,
    cov_flat: tuple[float, ...],
    weight_vectors: tuple[tuple[float, ...], ...],
    horizon_yrs: float,
    steps_per_yr: int,
    n_paths: int,
    seed: int,
) -> dict[str, Any]:
    """Simulate multi-asset portfolios using Cholesky-correlated Gaussian shocks."""
    rng = np.random.default_rng(int(seed))
    mu_vec = np.asarray(mu_tuple, dtype=float)
    n_assets = len(mu_vec)
    cov = np.asarray(cov_flat, dtype=float).reshape((n_assets, n_assets))
    chol = np.linalg.cholesky(cov)
    w_mat = np.asarray(weight_vectors, dtype=float)  # (n_strat, n_assets)
    n_strat = w_mat.shape[0]

    n_steps = max(20, int(round(horizon_yrs * steps_per_yr)))
    dt = horizon_yrs / n_steps
    sqrt_dt = math.sqrt(dt)

    drifts = np.array(
        [multi_asset_growth_rate(w_mat[i], mu_vec, rf, cov) * dt for i in range(n_strat)],
        dtype=float,
    )
    # Effective loading matrix on independent standard normals: w_mat @ chol -> (n_strat, n_assets)
    loadings = w_mat @ chol

    log_w = np.zeros((n_strat, n_paths), dtype=float)
    peak_log_w = np.zeros((n_strat, n_paths), dtype=float)
    max_dd_log = np.zeros((n_strat, n_paths), dtype=float)
    median_log_w = np.zeros((n_strat, n_steps + 1), dtype=float)

    for step in range(n_steps):
        z = rng.standard_normal((n_assets, n_paths))
        # portfolio_shocks: (n_strat, n_paths)
        shocks = (loadings @ z) * sqrt_dt
        log_w += drifts[:, None] + shocks
        peak_log_w = np.maximum(peak_log_w, log_w)
        max_dd_log = np.maximum(max_dd_log, peak_log_w - log_w)
        median_log_w[:, step + 1] = np.median(log_w, axis=1)

    excess = mu_vec - rf
    stats: list[dict[str, Any]] = []
    for i in range(n_strat):
        w_vec = w_mat[i]
        port_var = float(w_vec @ cov @ w_vec)
        port_vol = math.sqrt(max(port_var, 0.0))
        port_ex = float(np.dot(w_vec, excess))
        sharpe = port_ex / port_vol if port_vol > 1e-12 else 0.0
        g_paths = log_w[i] / horizon_yrs
        max_dd = 1.0 - np.exp(-max_dd_log[i])
        term_log_p50 = float(np.median(log_w[i]))
        stats.append(
            {
                "g_ana": multi_asset_growth_rate(w_vec, mu_vec, rf, cov),
                "g_sim_mean": float(np.mean(g_paths)),
                "port_vol": port_vol,
                "sharpe": sharpe,
                "gross_lev": float(np.sum(np.abs(w_vec))),
                "net_lev": float(np.sum(w_vec)),
                "med_wealth": math.exp(min(term_log_p50, 700.0)),
                "mean_max_dd": float(np.mean(max_dd)),
                "p95_max_dd": float(np.percentile(max_dd, 95.0)),
            }
        )

    return {
        "stats": stats,
        "median_log_w": median_log_w,
        "time_grid": np.linspace(0.0, horizon_yrs, n_steps + 1),
    }


# =============================================================================
# 5. Independent Verification Suite
# =============================================================================

@st.cache_data(show_spinner=False)
def run_verification_suite(
    p: float,
    b: float,
    mu: float,
    rf: float,
    sigma: float,
    seed: int,
) -> dict[str, Any]:
    """Independently audit all four required Kelly Criterion verification tests."""
    # Use user parameters when edge is strictly positive; else canonical positive edge
    raw_bin_edge = p * b - (1.0 - p)
    used_canon_bin = raw_bin_edge <= 0.005
    p_v, b_v = (0.55, 1.0) if used_canon_bin else (p, b)

    raw_norm_edge = mu - rf
    used_canon_norm = raw_norm_edge <= 0.005
    mu_v, rf_v, sig_v = (0.10, 0.03, 0.20) if used_canon_norm else (mu, rf, sigma)

    # Check 1: Binary optimal fraction matches p - q/b exactly
    f_bin_ana, _ = binary_kelly_analytic(p_v, b_v)
    f_bin_num = binary_kelly_numeric(p_v, b_v)
    f_bin_err = abs(f_bin_num - f_bin_ana)
    foc_err = abs(binary_growth_deriv(f_bin_ana, p_v, b_v))

    # Check 2 & 3 (Binary): Long-run growth vs analytic g(f*) & Full vs Half Kelly
    bin_ver_sim = simulate_binary_strategies(
        p_v, b_v, (0.5 * f_bin_ana, f_bin_ana), n_paths=4000, n_steps=500, seed=int(seed)
    )
    b_half = bin_ver_sim["stats"][0]
    b_full = bin_ver_sim["stats"][1]
    b_g_err = abs(b_full["g_sim_mean"] - b_full["g_ana"])
    b_g_z = b_g_err / max(b_full["g_sim_se"], 1e-12)
    b_dg_ana = b_full["g_ana"] - b_half["g_ana"]
    b_dg_sim = b_full["g_sim_mean"] - b_half["g_sim_mean"]
    b_vr_ana = b_half["step_var_ana"] / max(b_full["step_var_ana"], 1e-18)
    b_vr_sim = b_half["g_sim_var"] / max(b_full["g_sim_var"], 1e-18)

    # Check 2 & 3 (Normal): Long-run growth vs analytic g(f*) & Full vs Half Kelly
    f_norm_ana = normal_kelly_analytic(mu_v, rf_v, sig_v)
    norm_ver_sim = simulate_normal_strategies(
        mu_v,
        rf_v,
        sig_v,
        (0.5 * f_norm_ana, f_norm_ana),
        horizon_yrs=10.0,
        steps_per_yr=52,
        n_paths=4000,
        seed=int(seed) + 1,
    )
    n_half = norm_ver_sim["stats"][0]
    n_full = norm_ver_sim["stats"][1]
    n_g_err = abs(n_full["g_sim_mean"] - n_full["g_ana"])
    n_g_z = n_g_err / max(n_full["g_sim_se"], 1e-12)
    n_dg_ana = n_full["g_ana"] - n_half["g_ana"]
    n_dg_sim = n_full["g_sim_mean"] - n_half["g_sim_mean"]
    n_vr_ana = (0.5 ** 2)  # Exact ratio = 0.25
    n_vr_sim = n_half["g_sim_var"] / max(n_full["g_sim_var"], 1e-18)

    # Check 4: Kelly fraction -> 0 as edge -> 0
    edge_ladder = [0.20, 0.10, 0.05, 0.01, 0.001, 0.0001, 0.0]
    edge_rows: list[dict[str, float]] = []
    for edge_val in edge_ladder:
        p_e = (1.0 + edge_val) / (1.0 + b_v)
        f_b_e, _ = binary_kelly_analytic(p_e, b_v)
        f_b_num_e = binary_kelly_numeric(p_e, b_v)
        f_n_e = normal_kelly_analytic(rf_v + edge_val, rf_v, sig_v)
        edge_rows.append(
            {
                "edge": edge_val,
                "p_bin": p_e,
                "f_bin": f_b_e,
                "f_bin_num": f_b_num_e,
                "f_norm": f_n_e,
            }
        )

    bin_monotone = all(
        edge_rows[i]["f_bin"] > edge_rows[i + 1]["f_bin"] for i in range(len(edge_rows) - 1)
    )
    norm_monotone = all(
        edge_rows[i]["f_norm"] > edge_rows[i + 1]["f_norm"] for i in range(len(edge_rows) - 1)
    )
    zero_ok = (abs(edge_rows[-1]["f_bin"]) <= 1e-12) and (abs(edge_rows[-1]["f_norm"]) <= 1e-12)
    zero_num_ok = abs(edge_rows[-1]["f_bin_num"]) <= 1e-7

    return {
        "used_canon_bin": used_canon_bin,
        "used_canon_norm": used_canon_norm,
        "p_v": p_v,
        "b_v": b_v,
        "mu_v": mu_v,
        "rf_v": rf_v,
        "sig_v": sig_v,
        "f_bin_ana": f_bin_ana,
        "f_bin_num": f_bin_num,
        "f_bin_err": f_bin_err,
        "foc_err": foc_err,
        "b_full": b_full,
        "b_half": b_half,
        "b_g_err": b_g_err,
        "b_g_z": b_g_z,
        "b_dg_ana": b_dg_ana,
        "b_dg_sim": b_dg_sim,
        "b_vr_ana": b_vr_ana,
        "b_vr_sim": b_vr_sim,
        "f_norm_ana": f_norm_ana,
        "n_full": n_full,
        "n_half": n_half,
        "n_g_err": n_g_err,
        "n_g_z": n_g_z,
        "n_dg_ana": n_dg_ana,
        "n_dg_sim": n_dg_sim,
        "n_vr_ana": n_vr_ana,
        "n_vr_sim": n_vr_sim,
        "edge_rows": edge_rows,
        "edge_check_ok": bin_monotone and norm_monotone and zero_ok and zero_num_ok,
    }


# =============================================================================
# 6. Validation & Formatting Helpers
# =============================================================================

def validate_inputs(
    p: float,
    b: float,
    sigma: float,
    n_paths: int,
    horizon_bets: int,
    t: dict[str, str],
) -> list[str]:
    """Return localized validation errors (empty if valid)."""
    errs: list[str] = []
    if p <= 0.01 or p >= 0.99:
        errs.append(t["val_p_range"])
    if b <= 0.0:
        errs.append(t["val_b_pos"])
    if sigma < 0.01:
        errs.append(t["val_sigma_pos"])
    if n_paths < 200 or horizon_bets < 20:
        errs.append(t["val_sim_min"])
    return errs


def markdown_table(headers: list[str], rows: list[list[str]]) -> str:
    """Build a clean Markdown table without pandas."""
    h_line = "| " + " | ".join(headers) + " |"
    s_line = "| " + " | ".join(["---"] * len(headers)) + " |"
    b_lines = ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join([h_line, s_line] + b_lines)


def fmt_wealth(w: float) -> str:
    """Format wealth nicely across orders of magnitude."""
    if w >= 1e6:
        return f"{w:.2e}"
    if w >= 100.0:
        return f"{w:,.1f}x"
    return f"{w:.2f}x"


# =============================================================================
# 7. Streamlit Application Layout
# =============================================================================

def main() -> None:
    st.set_page_config(page_title="#24 · Kelly Criterion", layout="wide")

    # Language toggle
    lang_choice = st.sidebar.radio(
        TRANSLATIONS["en"]["lang_label"],
        options=["English", "中文"],
        horizontal=True, key="flab::w::lab24::lang",
    )
    lang = "en" if lang_choice == "English" else "zh"
    t = TRANSLATIONS[lang]

    can_plot_zh = configure_matplotlib_fonts(lang)
    pt = t if (lang == "en" or can_plot_zh) else TRANSLATIONS["en"]

    # Sidebar: Binary Bet
    st.sidebar.markdown(f"### {t['sb_bin_hdr']}")
    p = st.sidebar.slider(
        t["inp_p"], min_value=0.05, max_value=0.95, step=0.01, help=t["help_p"], key="flab::w::lab24::p"
    )
    b = st.sidebar.slider(
        t["inp_b"], min_value=0.25, max_value=5.00, step=0.05, help=t["help_b"], key="flab::w::lab24::b"
    )

    # Sidebar: Normal Returns
    st.sidebar.markdown(f"### {t['sb_norm_hdr']}")
    mu_pct = st.sidebar.slider(
        t["inp_mu"], min_value=-5.0, max_value=30.0, step=0.5, help=t["help_mu"], key="flab::w::lab24::mu_pct"
    )
    rf_pct = st.sidebar.slider(t["inp_rf"], min_value=0.0, max_value=10.0, step=0.25, key="flab::w::lab24::rf_pct")
    sigma_pct = st.sidebar.slider(
        t["inp_sigma"], min_value=5.0, max_value=80.0, step=1.0, help=t["help_sigma"], key="flab::w::lab24::sigma_pct"
    )

    # Sidebar: Simulation settings (Default seed = 42)
    st.sidebar.markdown(f"### {t['sb_sim_hdr']}")
    horizon_bets = st.sidebar.slider(t["inp_horizon_bets"], min_value=50, max_value=1000, step=50, key="flab::w::lab24::horizon_bets")
    horizon_yrs = st.sidebar.slider(t["inp_horizon_yrs"], min_value=1.0, max_value=30.0, step=1.0, key="flab::w::lab24::horizon_yrs")
    steps_per_yr = st.sidebar.slider(t["inp_steps_yr"], min_value=12, max_value=252, step=12, key="flab::w::lab24::steps_per_yr")
    n_paths = st.sidebar.slider(t["inp_n_paths"], min_value=500, max_value=5000, step=500, key="flab::w::lab24::n_paths")
    seed = st.sidebar.number_input(
        t["inp_seed"], min_value=0, max_value=999999, step=1, help=t["help_seed"], key="flab::w::lab24::seed"
    )

    mu = mu_pct / 100.0
    rf = rf_pct / 100.0
    sigma = sigma_pct / 100.0

    # Title
    st.title(t["app_title"])
    st.caption(t["app_subtitle"])

    # Input validation
    val_errs = validate_inputs(p, b, sigma, n_paths, horizon_bets, t)
    if val_errs:
        st.error(t["val_err_hdr"])
        for msg in val_errs:
            st.markdown(f"- {msg}")
        st.stop()

    # Core binary & normal calculations
    f_bin_star, f_bin_raw = binary_kelly_analytic(p, b)
    bin_edge = p * b - (1.0 - p)
    g_bin_star = float(binary_growth_rate(f_bin_star, p, b))

    f_norm_raw = normal_kelly_analytic(mu, rf, sigma)
    f_norm_star = max(0.0, f_norm_raw)
    g_norm_star = float(normal_growth_rate(f_norm_star, mu, rf, sigma))
    norm_sharpe = (mu - rf) / sigma

    # Non-fatal advisories
    if bin_edge <= 0.0:
        st.warning(t["warn_bin_no_edge"].format(edge=bin_edge))
    if mu - rf <= 0.0:
        st.warning(t["warn_norm_no_edge"].format(excess=(mu - rf) * 100.0))
    elif f_norm_star > 2.5:
        st.info(t["warn_high_lev"].format(f_star=f_norm_star))

    # Build strategy fractions for Binary and Normal tabs
    if f_bin_star > 0.0:
        over_mult_bin = min(1.5, 0.92 / f_bin_star)
        over_mult_bin = max(over_mult_bin, 1.05) if f_bin_star < 0.85 else 1.0
        f_bin_over = min(0.95, f_bin_star * over_mult_bin)
        actual_over_mult_bin = f_bin_over / f_bin_star
        bin_fracs = (0.25 * f_bin_star, 0.50 * f_bin_star, f_bin_star, f_bin_over)
        bin_labels = [
            t["strat_q"],
            t["strat_h"],
            t["strat_f"],
            t["strat_o"].format(mult=actual_over_mult_bin),
        ]
        bin_plabels = [
            pt["strat_q"],
            pt["strat_h"],
            pt["strat_f"],
            pt["strat_o"].format(mult=actual_over_mult_bin),
        ]
    else:
        bin_fracs = (0.0, 0.05, 0.15, 0.30)
        bin_labels = ["f = 0.00 (Optimal)", "f = 0.05", "f = 0.15", "f = 0.30"]
        bin_plabels = list(bin_labels)

    if f_norm_star > 0.0:
        norm_fracs = (0.25 * f_norm_star, 0.50 * f_norm_star, f_norm_star, 1.50 * f_norm_star)
        norm_labels = [
            t["strat_q"],
            t["strat_h"],
            t["strat_f"],
            t["strat_o"].format(mult=1.50),
        ]
        norm_plabels = [
            pt["strat_q"],
            pt["strat_h"],
            pt["strat_f"],
            pt["strat_o"].format(mult=1.50),
        ]
    else:
        norm_fracs = (0.0, 0.50, 1.00, 1.50)
        norm_labels = ["f = 0.00x (Optimal)", "f = 0.50x", "f = 1.00x", "f = 1.50x"]
        norm_plabels = list(norm_labels)

    bin_sim = simulate_binary_strategies(p, b, bin_fracs, n_paths, horizon_bets, int(seed))
    norm_sim = simulate_normal_strategies(
        mu, rf, sigma, norm_fracs, horizon_yrs, steps_per_yr, n_paths, int(seed)
    )
    verif = run_verification_suite(p, b, mu, rf, sigma, int(seed))

    # Default multi-asset preview for top KPI (updated inside Tab 3 with interactive sliders)
    default_mu_ma = np.array([0.09, 0.05, 0.07], dtype=float)
    default_vol_ma = np.array([0.18, 0.07, 0.22], dtype=float)
    _, default_cov_ma, _ = build_cov_matrix(default_vol_ma, -0.20, 0.25, 0.05)
    default_f_ma = multi_asset_kelly(default_mu_ma, rf, default_cov_ma)
    default_g_ma = multi_asset_growth_rate(default_f_ma, default_mu_ma, rf, default_cov_ma)
    default_vol_port = math.sqrt(max(float(default_f_ma @ default_cov_ma @ default_f_ma), 1e-12))
    default_sr_ma = float(np.dot(default_f_ma, default_mu_ma - rf)) / default_vol_port

    # Top KPI Strip
    k1, k2, k3, k4 = st.columns(4)
    k1.metric(
        t["kpi_bin_f"],
        f"{f_bin_star * 100.0:.2f}%",
        t["kpi_bin_delta"].format(edge=bin_edge, g_bps=g_bin_star * 10000.0),
    )
    k2.metric(
        t["kpi_norm_f"],
        f"{f_norm_star:.2f}x",
        t["kpi_norm_delta"].format(sr=norm_sharpe, g_pct=g_norm_star * 100.0),
    )
    half_dd_pct = bin_sim["stats"][1]["mean_max_dd"] * 100.0
    full_dd_pct = bin_sim["stats"][2]["mean_max_dd"] * 100.0
    k3.metric(
        t["kpi_half_dd"],
        f"{half_dd_pct:.1f}%",
        t["kpi_half_delta"].format(full_dd=full_dd_pct),
    )
    k4.metric(
        t["kpi_multi_g"],
        f"{default_g_ma * 100.0:.2f}%",
        t["kpi_multi_delta"].format(gross=float(np.sum(np.abs(default_f_ma))), sr=default_sr_ma),
    )

    # Tabs
    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        [t["tab_bin"], t["tab_norm"], t["tab_multi"], t["tab_verify"], t["tab_guide"]]
    )

    # -------------------------------------------------------------------------
    # TAB 1: Binary Bet Kelly
    # -------------------------------------------------------------------------
    with tab1:
        st.subheader(t["t1_hdr"])
        with st.expander(t["t1_plain_hdr"], expanded=True):
            st.write(t["t1_plain_body"])
            st.latex(
                r"g(f) = p\ln(1 + bf) + q\ln(1 - f), \qquad "
                r"f^* = \max\!\left(0,\; p - \frac{q}{b}\right), \qquad q = 1 - p"
            )

        col_b1, col_b2 = st.columns(2)
        with col_b1:
            fig_bg, ax_bg = plt.subplots(figsize=(6.2, 4.0))
            f_max_plot = min(0.96, max(0.35, 2.3 * f_bin_star if f_bin_star > 0.0 else 0.50))
            f_grid = np.linspace(0.0, f_max_plot, 250)
            g_grid = binary_growth_rate(f_grid, p, b) * 100.0
            ax_bg.plot(f_grid, g_grid, color="#1f77b4", lw=2.2, label=pt["plt_bin_g_curve"])
            ax_bg.axhline(0.0, color="#666666", ls="--", lw=1.1, label=pt["plt_bin_g_zero"])
            marker_cols = ["#2ca02c", "#ff7f0e", "#d62728", "#9467bd"]
            for _s_idx, (fv, col, lbl) in enumerate(zip(bin_fracs, marker_cols, bin_plabels, strict=True)):
                if fv <= f_max_plot:
                    gv = float(binary_growth_rate(fv, p, b)) * 100.0
                    ax_bg.scatter([fv], [gv], color=col, s=58, zorder=6, label=f"{lbl} ({fv*100:.1f}%)")
            ax_bg.set_title(pt["plt_bin_g_title"])
            ax_bg.set_xlabel(pt["plt_bin_g_x"])
            ax_bg.set_ylabel(pt["plt_bin_g_y"])
            ax_bg.grid(alpha=0.25)
            ax_bg.legend(fontsize=7.8)
            fig_bg.tight_layout()
            st.pyplot(fig_bg)
            plt.close(fig_bg)

        with col_b2:
            fig_bd, ax_bd = plt.subplots(figsize=(6.2, 4.0))
            for s_idx, col in [(0, "#2ca02c"), (1, "#ff7f0e"), (2, "#d62728")]:
                dd_pct = bin_sim["stats"][s_idx]["max_dd_paths"] * 100.0
                ax_bd.hist(
                    dd_pct,
                    bins=35,
                    density=True,
                    alpha=0.40,
                    color=col,
                    label=f"{bin_plabels[s_idx]} (mean {np.mean(dd_pct):.1f}%)",
                )
            ax_bd.set_title(pt["plt_bin_dd_title"])
            ax_bd.set_xlabel(pt["plt_bin_dd_x"])
            ax_bd.set_ylabel(pt["plt_bin_dd_y"])
            ax_bd.grid(alpha=0.25)
            ax_bd.legend(fontsize=8.0)
            fig_bd.tight_layout()
            st.pyplot(fig_bd)
            plt.close(fig_bd)

        # Binary comparison table
        st.markdown(
            f"#### {t['t1_tbl_hdr'].format(seed=int(seed), paths=n_paths, steps=horizon_bets)}"
        )
        bin_rows: list[list[str]] = []
        for lbl, st_d in zip(bin_labels, bin_sim["stats"], strict=True):
            pct_max = (
                f"{(st_d['g_ana'] / g_bin_star) * 100.0:.1f}%"
                if g_bin_star > 1e-12
                else "—"
            )
            bin_rows.append(
                [
                    lbl,
                    f"{st_d['f'] * 100.0:.2f}%",
                    f"{st_d['g_ana'] * 100.0:+.4f}%",
                    f"{st_d['g_sim_mean'] * 100.0:+.4f}%",
                    pct_max,
                    fmt_wealth(st_d["med_wealth"]),
                    f"{st_d['mean_max_dd'] * 100.0:.1f}%",
                    f"{st_d['p95_max_dd'] * 100.0:.1f}%",
                    f"{st_d['prob_dd50'] * 100.0:.1f}%",
                ]
            )
        st.markdown(
            markdown_table(
                [
                    t["col_strat"],
                    t["col_frac"],
                    t["col_g_ana"],
                    t["col_g_sim"],
                    t["col_g_pct_max"],
                    t["col_med_w"],
                    t["col_mean_dd"],
                    t["col_p95_dd"],
                    t["col_prob_dd50"],
                ],
                bin_rows,
            )
        )

        # Sample wealth paths & median trajectories
        col_bp1, col_bp2 = st.columns(2)
        with col_bp1:
            fig_bp1, ax_bp1 = plt.subplots(figsize=(6.2, 3.8))
            steps_x = bin_sim["steps_grid"]
            # Show sample paths for Full Kelly (index 2) and Half Kelly (index 1)
            for idx_p in range(min(6, bin_sim["sample_log_w"].shape[2])):
                w_full = np.exp(np.clip(bin_sim["sample_log_w"][2, :, idx_p], -50.0, 50.0))
                w_half = np.exp(np.clip(bin_sim["sample_log_w"][1, :, idx_p], -50.0, 50.0))
                ax_bp1.semilogy(
                    steps_x, w_full, color="#d62728", lw=1.0, alpha=0.55,
                    label=bin_plabels[2] if idx_p == 0 else None,
                )
                ax_bp1.semilogy(
                    steps_x, w_half, color="#ff7f0e", lw=1.0, alpha=0.65,
                    label=bin_plabels[1] if idx_p == 0 else None,
                )
            ax_bp1.axhline(1.0, color="#555555", ls=":", lw=1.0)
            ax_bp1.set_title(pt["plt_bin_path_title"].format(seed=int(seed)))
            ax_bp1.set_xlabel(pt["plt_bin_path_x"])
            ax_bp1.set_ylabel(pt["plt_bin_path_y"])
            ax_bp1.grid(True, which="both", alpha=0.25)
            ax_bp1.legend(fontsize=8.5)
            fig_bp1.tight_layout()
            st.pyplot(fig_bp1)
            plt.close(fig_bp1)

        with col_bp2:
            fig_bp2, ax_bp2 = plt.subplots(figsize=(6.2, 3.8))
            cols_s = ["#2ca02c", "#ff7f0e", "#d62728", "#9467bd"]
            for s_idx, (col, lbl) in enumerate(zip(cols_s, bin_plabels, strict=True)):
                med_curve = np.exp(np.clip(bin_sim["median_log_w"][s_idx], -50.0, 50.0))
                ax_bp2.semilogy(steps_x, med_curve, color=col, lw=2.0, label=lbl)
            ax_bp2.axhline(1.0, color="#555555", ls=":", lw=1.0)
            ax_bp2.set_title(pt["plt_bin_med_title"])
            ax_bp2.set_xlabel(pt["plt_bin_path_x"])
            ax_bp2.set_ylabel(pt["plt_bin_med_y"])
            ax_bp2.grid(True, which="both", alpha=0.25)
            ax_bp2.legend(fontsize=8.0)
            fig_bp2.tight_layout()
            st.pyplot(fig_bp2)
            plt.close(fig_bp2)

    # -------------------------------------------------------------------------
    # TAB 2: Normal Returns Kelly
    # -------------------------------------------------------------------------
    with tab2:
        st.subheader(t["t2_hdr"])
        with st.expander(t["t2_plain_hdr"], expanded=True):
            st.write(t["t2_plain_body"])
            st.latex(
                r"g(f) = r_f + f(\mu - r_f) - \frac{1}{2}f^2\sigma^2, \qquad "
                r"f^* = \frac{\mu - r_f}{\sigma^2}, \qquad "
                r"g\!\left(\tfrac{1}{2}f^*\right) - r_f = \frac{3}{4}\left(g(f^*) - r_f\right)"
            )

        col_n1, col_n2 = st.columns(2)
        with col_n1:
            fig_ng, ax_ng = plt.subplots(figsize=(6.2, 4.0))
            f_hi = max(2.2, 2.3 * f_norm_star) if f_norm_star > 0.0 else 2.0
            f_n_grid = np.linspace(0.0, f_hi, 220)
            g_n_grid = normal_growth_rate(f_n_grid, mu, rf, sigma) * 100.0
            ax_ng.plot(f_n_grid, g_n_grid, color="#1f77b4", lw=2.2, label=pt["plt_norm_g_curve"])
            ax_ng.axhline(rf * 100.0, color="#666666", ls="--", lw=1.1, label=f"r_f ({rf*100:.2f}%)")
            cols_s = ["#2ca02c", "#ff7f0e", "#d62728", "#9467bd"]
            for fv, col, lbl in zip(norm_fracs, cols_s, norm_plabels, strict=True):
                gv = float(normal_growth_rate(fv, mu, rf, sigma)) * 100.0
                ax_ng.scatter([fv], [gv], color=col, s=58, zorder=6, label=f"{lbl} ({fv:.2f}x)")
            ax_ng.set_title(pt["plt_norm_g_title"])
            ax_ng.set_xlabel(pt["plt_norm_g_x"])
            ax_ng.set_ylabel(pt["plt_norm_g_y"])
            ax_ng.grid(alpha=0.25)
            ax_ng.legend(fontsize=7.6)
            fig_ng.tight_layout()
            st.pyplot(fig_ng)
            plt.close(fig_ng)

        with col_n2:
            fig_nd, ax_nd = plt.subplots(figsize=(6.2, 4.0))
            x_idx = np.arange(len(norm_plabels))
            width = 0.36
            mean_dds = [s["mean_max_dd"] * 100.0 for s in norm_sim["stats"]]
            p95_dds = [s["p95_max_dd"] * 100.0 for s in norm_sim["stats"]]
            ax_nd.bar(x_idx - width / 2.0, mean_dds, width=width, color="#4e79a7", label=pt["plt_norm_dd_mean"])
            ax_nd.bar(x_idx + width / 2.0, p95_dds, width=width, color="#e15759", label=pt["plt_norm_dd_p95"])
            ax_nd.set_xticks(x_idx)
            ax_nd.set_xticklabels(norm_plabels, rotation=12, fontsize=8.0)
            ax_nd.set_title(pt["plt_norm_dd_title"])
            ax_nd.set_ylabel(pt["plt_norm_dd_y"])
            ax_nd.grid(axis="y", alpha=0.25)
            ax_nd.legend(fontsize=8.5)
            fig_nd.tight_layout()
            st.pyplot(fig_nd)
            plt.close(fig_nd)

        st.markdown(
            f"#### {t['t2_tbl_hdr'].format(seed=int(seed), paths=n_paths, yrs=horizon_yrs)}"
        )
        ex_max = g_norm_star - rf
        norm_rows: list[list[str]] = []
        for lbl, st_d in zip(norm_labels, norm_sim["stats"], strict=True):
            pct_ex = (
                f"{((st_d['g_ana'] - rf) / ex_max) * 100.0:.1f}%"
                if ex_max > 1e-12
                else "—"
            )
            norm_rows.append(
                [
                    lbl,
                    f"{st_d['f']:.2f}x",
                    f"{st_d['ann_vol'] * 100.0:.1f}%",
                    f"{st_d['g_ana'] * 100.0:+.2f}%",
                    f"{st_d['g_sim_mean'] * 100.0:+.2f}%",
                    pct_ex,
                    fmt_wealth(st_d["med_wealth"]),
                    f"{st_d['mean_max_dd'] * 100.0:.1f}%",
                    f"{st_d['p95_max_dd'] * 100.0:.1f}%",
                    f"{st_d['prob_dd30'] * 100.0:.1f}%",
                ]
            )
        st.markdown(
            markdown_table(
                [
                    t["col_strat"],
                    t["col_lev"],
                    t["col_ann_vol"],
                    t["col_g_ana"],
                    t["col_g_sim"],
                    t["col_g_pct_max"],
                    t["col_med_w"],
                    t["col_mean_dd"],
                    t["col_p95_dd"],
                    t["col_prob_dd30"],
                ],
                norm_rows,
            )
        )

        # Normal sample paths + median curve
        fig_np, (ax_np1, ax_np2) = plt.subplots(1, 2, figsize=(12.2, 3.8))
        t_x = norm_sim["time_grid"]
        for idx_p in range(min(6, norm_sim["sample_log_w"].shape[2])):
            w_f = np.exp(np.clip(norm_sim["sample_log_w"][2, :, idx_p], -50.0, 50.0))
            w_h = np.exp(np.clip(norm_sim["sample_log_w"][1, :, idx_p], -50.0, 50.0))
            ax_np1.semilogy(
                t_x, w_f, color="#d62728", lw=1.0, alpha=0.55,
                label=norm_plabels[2] if idx_p == 0 else None,
            )
            ax_np1.semilogy(
                t_x, w_h, color="#ff7f0e", lw=1.0, alpha=0.65,
                label=norm_plabels[1] if idx_p == 0 else None,
            )
        ax_np1.axhline(1.0, color="#555555", ls=":", lw=1.0)
        ax_np1.set_title(pt["plt_norm_path_title"].format(seed=int(seed)))
        ax_np1.set_xlabel(pt["plt_norm_path_x"])
        ax_np1.set_ylabel(pt["plt_norm_path_y"])
        ax_np1.grid(True, which="both", alpha=0.25)
        ax_np1.legend(fontsize=8.5)

        for s_idx, (col, lbl) in enumerate(zip(cols_s, norm_plabels, strict=True)):
            med_c = np.exp(np.clip(norm_sim["median_log_w"][s_idx], -50.0, 50.0))
            ax_np2.semilogy(t_x, med_c, color=col, lw=2.0, label=lbl)
        ax_np2.axhline(1.0, color="#555555", ls=":", lw=1.0)
        ax_np2.set_title(pt["plt_bin_med_title"])
        ax_np2.set_xlabel(pt["plt_norm_path_x"])
        ax_np2.set_ylabel(pt["plt_bin_med_y"])
        ax_np2.grid(True, which="both", alpha=0.25)
        ax_np2.legend(fontsize=8.0)
        fig_np.tight_layout()
        st.pyplot(fig_np)
        plt.close(fig_np)

    # -------------------------------------------------------------------------
    # TAB 3: Multi-Asset Kelly (Mean-Variance Closed Form)
    # -------------------------------------------------------------------------
    with tab3:
        st.subheader(t["t3_hdr"])
        with st.expander(t["t3_plain_hdr"], expanded=True):
            st.write(t["t3_plain_body"])
            st.latex(
                r"\mathbf{f}^* = \Sigma^{-1}\left(\boldsymbol{\mu} - r_f\mathbf{1}\right), \qquad "
                r"g(\mathbf{f}) = r_f + \mathbf{f}^\top(\boldsymbol{\mu} - r_f\mathbf{1}) - "
                r"\frac{1}{2}\mathbf{f}^\top\Sigma\mathbf{f}"
            )

        st.markdown(f"#### {t['t3_inputs_hdr']}")
        a_names = [t["asset1_name"], t["asset2_name"], t["asset3_name"]]
        pa_names = [pt["asset1_name"], pt["asset2_name"], pt["asset3_name"]]

        mc1, mc2, mc3 = st.columns(3)
        with mc1:
            mu1 = st.slider(t["inp_a_mu"].format(name=a_names[0]), -2.0, 20.0, 9.0, 0.5, key="flab::w::lab24::mu1") / 100.0
            vol1 = st.slider(t["inp_a_vol"].format(name=a_names[0]), 3.0, 50.0, 18.0, 1.0, key="flab::w::lab24::vol1") / 100.0
            rho12 = st.slider(t["inp_rho12"], -0.90, 0.90, -0.20, 0.05, key="flab::w::lab24::rho12")
        with mc2:
            mu2 = st.slider(t["inp_a_mu"].format(name=a_names[1]), -2.0, 20.0, 5.0, 0.5, key="flab::w::lab24::mu2") / 100.0
            vol2 = st.slider(t["inp_a_vol"].format(name=a_names[1]), 3.0, 50.0, 7.0, 1.0, key="flab::w::lab24::vol2") / 100.0
            rho13 = st.slider(t["inp_rho13"], -0.90, 0.90, 0.25, 0.05, key="flab::w::lab24::rho13")
        with mc3:
            mu3 = st.slider(t["inp_a_mu"].format(name=a_names[2]), -2.0, 20.0, 7.0, 0.5, key="flab::w::lab24::mu3") / 100.0
            vol3 = st.slider(t["inp_a_vol"].format(name=a_names[2]), 3.0, 50.0, 22.0, 1.0, key="flab::w::lab24::vol3") / 100.0
            rho23 = st.slider(t["inp_rho23"], -0.90, 0.90, 0.05, 0.05, key="flab::w::lab24::rho23")

        mu_vec = np.array([mu1, mu2, mu3], dtype=float)
        vol_vec = np.array([vol1, vol2, vol3], dtype=float)
        _, cov_mat, min_eig = build_cov_matrix(vol_vec, rho12, rho13, rho23)

        if min_eig <= 1e-6:
            st.error(t["err_cov_not_spd"].format(min_eig=min_eig))
        else:
            f_ma_full = multi_asset_kelly(mu_vec, rf, cov_mat)
            f_ma_half = 0.5 * f_ma_full
            f_ma_qtr = 0.25 * f_ma_full
            f_ma_naive = (mu_vec - rf) / (vol_vec * vol_vec)
            f_ma_eq = np.full(3, 1.0 / 3.0, dtype=float)

            st.markdown(f"#### {t['t3_weights_hdr']}")
            w_rows: list[list[str]] = []
            for idx in range(3):
                w_rows.append(
                    [
                        a_names[idx],
                        f"{(mu_vec[idx] - rf) * 100.0:+.2f}%",
                        f"{vol_vec[idx] * 100.0:.1f}%",
                        f"{f_ma_full[idx]:+.3f}x",
                        f"{f_ma_half[idx]:+.3f}x",
                        f"{f_ma_naive[idx]:+.3f}x",
                        f"{f_ma_eq[idx]:+.3f}x",
                    ]
                )
            st.markdown(
                markdown_table(
                    [
                        t["col_asset"],
                        t["col_excess"],
                        t["col_vol"],
                        t["col_w_full"],
                        t["col_w_half"],
                        t["col_w_naive"],
                        t["col_w_eq"],
                    ],
                    w_rows,
                )
            )

            ma_weights_tup = (
                tuple(float(x) for x in f_ma_qtr),
                tuple(float(x) for x in f_ma_half),
                tuple(float(x) for x in f_ma_full),
                tuple(float(x) for x in f_ma_naive),
                tuple(float(x) for x in f_ma_eq),
            )
            ma_labels = [
                t["strat_q"],
                t["strat_h"],
                t["strat_f"],
                t["strat_naive"],
                t["strat_eq"],
            ]
            ma_plabels = [
                pt["strat_q"],
                pt["strat_h"],
                pt["strat_f"],
                pt["strat_naive"],
                pt["strat_eq"],
            ]

            ma_sim = simulate_multi_asset_strategies(
                tuple(float(x) for x in mu_vec),
                rf,
                tuple(float(x) for x in cov_mat.ravel()),
                ma_weights_tup,
                horizon_yrs,
                steps_per_yr,
                n_paths,
                int(seed),
            )

            st.markdown(f"#### {t['t3_perf_hdr'].format(seed=int(seed))}")
            perf_rows: list[list[str]] = []
            for lbl, st_d in zip(ma_labels, ma_sim["stats"], strict=True):
                perf_rows.append(
                    [
                        lbl,
                        f"{st_d['gross_lev']:.2f}x",
                        f"{st_d['net_lev']:+.2f}x",
                        f"{st_d['port_vol'] * 100.0:.1f}%",
                        f"{st_d['sharpe']:.2f}",
                        f"{st_d['g_ana'] * 100.0:+.2f}%",
                        f"{st_d['g_sim_mean'] * 100.0:+.2f}%",
                        fmt_wealth(st_d["med_wealth"]),
                        f"{st_d['mean_max_dd'] * 100.0:.1f}%",
                        f"{st_d['p95_max_dd'] * 100.0:.1f}%",
                    ]
                )
            st.markdown(
                markdown_table(
                    [
                        t["col_strat"],
                        t["col_gross_lev"],
                        t["col_net_lev"],
                        t["col_ann_vol"],
                        t["col_sharpe"],
                        t["col_g_ana"],
                        t["col_g_sim"],
                        t["col_med_w"],
                        t["col_mean_dd"],
                        t["col_p95_dd"],
                    ],
                    perf_rows,
                )
            )

            col_ma1, col_ma2 = st.columns(2)
            with col_ma1:
                fig_maw, ax_maw = plt.subplots(figsize=(6.2, 3.9))
                x_a = np.arange(3)
                bw = 0.25
                ax_maw.bar(x_a - bw, f_ma_full, width=bw, color="#d62728", label=pt["col_w_full"])
                ax_maw.bar(x_a, f_ma_half, width=bw, color="#ff7f0e", label=pt["col_w_half"])
                ax_maw.bar(x_a + bw, f_ma_naive, width=bw, color="#4e79a7", label=pt["col_w_naive"])
                ax_maw.axhline(0.0, color="#333333", lw=1.0)
                ax_maw.set_xticks(x_a)
                ax_maw.set_xticklabels(pa_names, fontsize=8.5)
                ax_maw.set_title(pt["plt_ma_w_title"])
                ax_maw.set_ylabel(pt["plt_ma_w_y"])
                ax_maw.grid(axis="y", alpha=0.25)
                ax_maw.legend(fontsize=8.0)
                fig_maw.tight_layout()
                st.pyplot(fig_maw)
                plt.close(fig_maw)

            with col_ma2:
                fig_map, ax_map = plt.subplots(figsize=(6.2, 3.9))
                t_ma = ma_sim["time_grid"]
                ma_cols = ["#2ca02c", "#ff7f0e", "#d62728", "#9467bd", "#1f77b4"]
                for i, (col, lbl) in enumerate(zip(ma_cols, ma_plabels, strict=True)):
                    curve = np.exp(np.clip(ma_sim["median_log_w"][i], -50.0, 50.0))
                    ax_map.semilogy(t_ma, curve, color=col, lw=2.0, label=lbl)
                ax_map.axhline(1.0, color="#555555", ls=":", lw=1.0)
                ax_map.set_title(pt["plt_ma_p_title"].format(seed=int(seed)))
                ax_map.set_xlabel(pt["plt_ma_p_x"])
                ax_map.set_ylabel(pt["plt_ma_p_y"])
                ax_map.grid(True, which="both", alpha=0.25)
                ax_map.legend(fontsize=7.8)
                fig_map.tight_layout()
                st.pyplot(fig_map)
                plt.close(fig_map)

    # -------------------------------------------------------------------------
    # TAB 4: Verification Panel
    # -------------------------------------------------------------------------
    with tab4:
        st.subheader(t["t4_hdr"])
        st.write(t["t4_plain"])

        # Round 4 uniform summary panel: slot reserved at the top of this tab,
        # filled at the end once every detailed check below has been computed.
        verification_panel_slot = st.empty()

        if verif["used_canon_bin"]:
            st.info(
                t["ver_note_canon"].format(
                    kind="binary", desc=f"p={verif['p_v']:.2f}, b={verif['b_v']:.2f}"
                )
            )
        if verif["used_canon_norm"]:
            st.info(
                t["ver_note_canon"].format(
                    kind="normal-return",
                    desc=f"mu={verif['mu_v']*100:.1f}%, r_f={verif['rf_v']*100:.1f}%, sigma={verif['sig_v']*100:.1f}%",
                )
            )

        tol_opt = 1e-6
        z_tol = 3.0

        chk1_ok = (verif["f_bin_err"] <= tol_opt) and (verif["foc_err"] <= tol_opt)
        chk2a_ok = verif["b_g_z"] <= z_tol
        chk2b_ok = verif["n_g_z"] <= z_tol
        chk3a_ok = (
            (verif["b_dg_ana"] > 0.0)
            and (verif["b_dg_sim"] > 0.0)
            and (verif["b_vr_ana"] < 1.0)
            and (verif["b_vr_sim"] < 1.0)
        )
        chk3b_ok = (
            (verif["n_dg_ana"] > 0.0)
            and (verif["n_dg_sim"] > 0.0)
            and (verif["n_vr_ana"] < 1.0)
            and (verif["n_vr_sim"] < 1.0)
        )
        chk4_ok = verif["edge_check_ok"]

        checks = [chk1_ok, chk2a_ok, chk2b_ok, chk3a_ok, chk3b_ok, chk4_ok]
        passed_n = sum(checks)
        total_n = len(checks)
        if passed_n == total_n:
            st.success(t["ver_pass_banner"].format(passed=passed_n, total=total_n))
        else:
            st.warning(t["ver_warn_banner"].format(passed=passed_n, total=total_n))

        def badge(ok: bool) -> str:
            return f"**{t['status_pass']}**" if ok else f"**{t['status_fail']}**"

        e_rows = verif["edge_rows"]
        ver_tbl = [
            [
                t["chk1_name"],
                f"{verif['f_bin_ana']:.8f}",
                f"{verif['f_bin_num']:.8f}",
                f"|df|={verif['f_bin_err']:.2e}, |g'|={verif['foc_err']:.2e}",
                t["chk1_crit"].format(tol=tol_opt),
                badge(chk1_ok),
            ],
            [
                t["chk2a_name"],
                f"{verif['b_full']['g_ana']:.6f}",
                f"{verif['b_full']['g_sim_mean']:.6f}",
                f"err={verif['b_g_err']:.2e}, z={verif['b_g_z']:.2f}",
                t["chk2_crit"].format(z_tol=z_tol),
                badge(chk2a_ok),
            ],
            [
                t["chk2b_name"],
                f"{verif['n_full']['g_ana']:.6f}",
                f"{verif['n_full']['g_sim_mean']:.6f}",
                f"err={verif['n_g_err']:.2e}, z={verif['n_g_z']:.2f}",
                t["chk2_crit"].format(z_tol=z_tol),
                badge(chk2b_ok),
            ],
            [
                t["chk3a_name"],
                t["chk3_ref"],
                t["chk3_comp"].format(dg=verif["b_dg_ana"], vr=verif["b_vr_ana"]),
                t["chk3_err"].format(sdg=verif["b_dg_sim"], svr=verif["b_vr_sim"]),
                t["chk3_crit"],
                badge(chk3a_ok),
            ],
            [
                t["chk3b_name"],
                t["chk3_ref"],
                t["chk3_comp"].format(dg=verif["n_dg_ana"], vr=verif["n_vr_ana"]),
                t["chk3_err"].format(sdg=verif["n_dg_sim"], svr=verif["n_vr_sim"]),
                t["chk3_crit"],
                badge(chk3b_ok),
            ],
            [
                t["chk4_name"],
                t["chk4_ref"],
                t["chk4_comp"].format(fb=e_rows[-2]["f_bin"], fn=e_rows[-2]["f_norm"]),
                t["chk4_err"].format(fb0=e_rows[-1]["f_bin"], fn0=e_rows[-1]["f_norm"]),
                t["chk4_crit"],
                badge(chk4_ok),
            ],
        ]
        st.markdown(
            markdown_table(
                [t["col_check"], t["col_ref"], t["col_comp"], t["col_err"], t["col_crit"], t["col_status"]],
                ver_tbl,
            )
        )

        # Verification plots
        col_v1, col_v2 = st.columns(2)
        with col_v1:
            fig_ve, ax_ve = plt.subplots(figsize=(6.2, 3.8))
            pos_rows = [row for row in e_rows if row["edge"] > 0.0]
            e_x = [row["edge"] for row in pos_rows]
            fb_y = [row["f_bin"] for row in pos_rows]
            fn_y = [row["f_norm"] for row in pos_rows]
            ax_ve.loglog(e_x, fb_y, marker="o", lw=2.0, color="#1f77b4", label=pt["plt_ver_e_bin"])
            ax_ve.loglog(e_x, fn_y, marker="s", lw=2.0, color="#d62728", label=pt["plt_ver_e_norm"])
            ax_ve.invert_xaxis()
            ax_ve.set_title(pt["plt_ver_e_title"])
            ax_ve.set_xlabel(pt["plt_ver_e_x"])
            ax_ve.set_ylabel(pt["plt_ver_e_y"])
            ax_ve.grid(True, which="both", alpha=0.25)
            ax_ve.legend(fontsize=8.5)
            fig_ve.tight_layout()
            st.pyplot(fig_ve)
            plt.close(fig_ve)

        with col_v2:
            fig_gv, ax_gv = plt.subplots(figsize=(6.2, 3.8))
            f_v_star = verif["f_bin_ana"]
            f_front = np.linspace(0.0, min(0.92, 1.5 * f_v_star), 120)
            g_front = binary_growth_rate(f_front, verif["p_v"], verif["b_v"]) * 100.0
            sd_front = np.array(
                [math.sqrt(binary_log_return_var(float(fv), verif["p_v"], verif["b_v"])) * 100.0 for fv in f_front]
            )
            ax_gv.plot(sd_front, g_front, color="#1f77b4", lw=2.2, label=pt["plt_ver_gv_bin"])
            pts_spec = [
                (0.25 * f_v_star, "#2ca02c", pt["plt_ver_gv_q"]),
                (0.50 * f_v_star, "#ff7f0e", pt["plt_ver_gv_h"]),
                (1.00 * f_v_star, "#d62728", pt["plt_ver_gv_f"]),
                (min(0.92, 1.50 * f_v_star), "#9467bd", pt["plt_ver_gv_o"]),
            ]
            for fv, col, lbl in pts_spec:
                sd_pt = math.sqrt(binary_log_return_var(fv, verif["p_v"], verif["b_v"])) * 100.0
                g_pt = float(binary_growth_rate(fv, verif["p_v"], verif["b_v"])) * 100.0
                ax_gv.scatter([sd_pt], [g_pt], color=col, s=62, zorder=6, label=lbl)
            ax_gv.set_title(pt["plt_ver_gv_title"])
            ax_gv.set_xlabel(pt["plt_ver_gv_x"])
            ax_gv.set_ylabel(pt["plt_ver_gv_y"])
            ax_gv.grid(alpha=0.25)
            ax_gv.legend(fontsize=8.0)
            fig_gv.tight_layout()
            st.pyplot(fig_gv)
            plt.close(fig_gv)

        # Edge-to-zero verification table
        st.markdown(f"#### {t['t4_edge_hdr']}")
        edge_tbl_rows = [
            [
                f"{row['edge']:.4f}",
                f"{row['p_bin']:.6f}",
                f"{row['f_bin']:.6f}",
                f"{row['f_norm']:.6f}",
            ]
            for row in e_rows
        ]
        st.markdown(
            markdown_table(
                [t["col_edge"], t["col_bin_p"], t["col_bin_f"], t["col_norm_f"]],
                edge_tbl_rows,
            )
        )


        # --- Round 4 uniform summary panel (rendered in the slot at the top) ---
        with verification_panel_slot.container():
            render_verification_panel(
                [
                    VerificationCheck(
                        name_en="Binary Kelly exact match (f* = p \u2212 q/b)",
                        name_zh="二元凯利解析解与数值解精确一致（f* = p \u2212 q/b）",
                        passed=bool(chk1_ok),
                        expected=float(verif["f_bin_ana"]),
                        actual=float(verif["f_bin_num"]),
                        tolerance=float(tol_opt),
                        detail_en=(
                            f"|df| = {verif['f_bin_err']:.2e}, "
                            f"|g'(f*)| = {verif['foc_err']:.2e}"
                        ),
                        detail_zh=(
                            f"|df| = {verif['f_bin_err']:.2e}，"
                            f"|g'(f*)| = {verif['foc_err']:.2e}"
                        ),
                    ),
                    VerificationCheck(
                        name_en="Normal Kelly matches (\u03bc \u2212 r_f) / \u03c3\u00b2",
                        name_zh="正态凯利比例等于 (\u03bc \u2212 r_f) / \u03c3\u00b2",
                        passed=bool(
                            abs(
                                verif["f_norm_ana"]
                                - (verif["mu_v"] - verif["rf_v"])
                                / (verif["sig_v"] * verif["sig_v"])
                            )
                            <= tol_opt
                        ),
                        expected=float(
                            (verif["mu_v"] - verif["rf_v"])
                            / (verif["sig_v"] * verif["sig_v"])
                        ),
                        actual=float(verif["f_norm_ana"]),
                        tolerance=float(tol_opt),
                        detail_en=(
                            f"mu={verif['mu_v'] * 100:.1f}%, r_f={verif['rf_v'] * 100:.1f}%, "
                            f"sigma={verif['sig_v'] * 100:.1f}%"
                        ),
                        detail_zh=(
                            f"mu={verif['mu_v'] * 100:.1f}%，r_f={verif['rf_v'] * 100:.1f}%，"
                            f"sigma={verif['sig_v'] * 100:.1f}%"
                        ),
                    ),
                    VerificationCheck(
                        name_en=(
                            "Simulated long-run growth matches analytic g(f*) "
                            "(binary & normal)"
                        ),
                        name_zh="模拟长期增长率匹配解析 g(f*)（二元与正态）",
                        passed=bool(chk2a_ok and chk2b_ok),
                        expected=float(verif["b_full"]["g_ana"]),
                        actual=float(verif["b_full"]["g_sim_mean"]),
                        tolerance=f"{z_tol} SE",
                        detail_en=(
                            f"binary shown (z = {verif['b_g_z']:.2f}); normal "
                            f"{verif['n_full']['g_sim_mean']:.6f} vs "
                            f"{verif['n_full']['g_ana']:.6f} (z = {verif['n_g_z']:.2f})"
                        ),
                        detail_zh=(
                            f"显示二元（z = {verif['b_g_z']:.2f}）；正态 "
                            f"{verif['n_full']['g_sim_mean']:.6f} vs "
                            f"{verif['n_full']['g_ana']:.6f}（z = {verif['n_g_z']:.2f}）"
                        ),
                    ),
                    VerificationCheck(
                        name_en="Growth rate ordering (g(full) > g(half) > 0)",
                        name_zh="对数增长率排序（全凯利 > 半凯利 > 0）",
                        passed=bool(chk3a_ok and chk3b_ok),
                        expected="g(full) > g(half), Var(half) < Var(full)",
                        actual=(
                            f"binary dg={verif['b_dg_ana']:+.2e}, "
                            f"normal dg={verif['n_dg_ana']:+.2e}"
                        ),
                        tolerance="dg > 0 & var ratio < 1 (analytic & simulated)",
                        detail_en=(
                            f"var ratios binary {verif['b_vr_ana']:.3f}, "
                            f"normal {verif['n_vr_ana']:.3f}; simulated dg "
                            f"{verif['b_dg_sim']:+.2e} / {verif['n_dg_sim']:+.2e}"
                        ),
                        detail_zh=(
                            f"方差比 二元 {verif['b_vr_ana']:.3f}，"
                            f"正态 {verif['n_vr_ana']:.3f}；模拟 dg "
                            f"{verif['b_dg_sim']:+.2e} / {verif['n_dg_sim']:+.2e}"
                        ),
                    ),
                    VerificationCheck(
                        name_en="Kelly fraction \u2192 0 as edge \u2192 0 (binary & normal)",
                        name_zh="优势趋近 0 时凯利比例单调趋近 0（二元与正态）",
                        passed=bool(chk4_ok),
                        expected="monotone decrease to 0",
                        actual=(
                            f"bin(1e-4)={e_rows[-2]['f_bin']:.2e}, "
                            f"norm(1e-4)={e_rows[-2]['f_norm']:.2e}"
                        ),
                        tolerance="strictly decreases; 0 at edge=0",
                        detail_en=(
                            f"at edge=0: bin={e_rows[-1]['f_bin']:.1e}, "
                            f"norm={e_rows[-1]['f_norm']:.1e}"
                        ),
                        detail_zh=(
                            f"优势=0 时：二元={e_rows[-1]['f_bin']:.1e}，"
                            f"正态={e_rows[-1]['f_norm']:.1e}"
                        ),
                    ),
                ],
                lang=lang,
                show_heading=False,
            )

    # -------------------------------------------------------------------------
    # TAB 5: Plain-Language Guide & Core Formulas
    # -------------------------------------------------------------------------
    with tab5:
        st.subheader(t["t5_hdr"])

        st.markdown(f"#### {t['g1_hdr']}")
        st.write(t["g1_body"])
        st.latex(
            r"g(f) = p\ln(1 + bf) + (1 - p)\ln(1 - f), \qquad "
            r"f^* = p - \frac{1 - p}{b} = \frac{pb - q}{b}"
        )

        st.markdown(f"#### {t['g2_hdr']}")
        st.write(t["g2_body"])
        st.latex(
            r"g(f) = r_f + f(\mu - r_f) - \frac{1}{2}f^2\sigma^2, \qquad "
            r"f^* = \frac{\mu - r_f}{\sigma^2}, \qquad "
            r"g(f^*) = r_f + \frac{(\mu - r_f)^2}{2\sigma^2}"
        )

        st.markdown(f"#### {t['g3_hdr']}")
        st.write(t["g3_body"])
        st.latex(
            r"f_{\lambda} = \lambda f^* \;\Longrightarrow\; "
            r"\frac{g(f_{\lambda}) - r_f}{g(f^*) - r_f} = 2\lambda - \lambda^2, \qquad "
            r"\frac{\mathrm{Var}(f_{\lambda})}{\mathrm{Var}(f^*)} = \lambda^2"
        )

        st.markdown(f"#### {t['g4_hdr']}")
        st.write(t["g4_body"])
        st.latex(
            r"\mathbf{f}^* = \Sigma^{-1}\left(\boldsymbol{\mu} - r_f\mathbf{1}\right), \qquad "
            r"g(\mathbf{f}^*) = r_f + \frac{1}{2}(\boldsymbol{\mu} - r_f\mathbf{1})^\top "
            r"\Sigma^{-1}(\boldsymbol{\mu} - r_f\mathbf{1})"
        )


if __name__ == "__main__":
    run_with_state_persistence(main, "lab24", PERSISTED_PARAMS)
