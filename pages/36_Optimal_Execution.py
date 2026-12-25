"""
#36 · Optimal Execution
Standalone Streamlit application for discrete-time Almgren-Chriss optimal liquidation,
expected shortfall vs. variance efficient frontier, TWAP and immediate liquidation benchmarks,
Monte Carlo realized implementation shortfall simulation (seed 42), and automated verification.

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
    'x_shares': NO_DEFAULT,
    's0': NO_DEFAULT,
    'horizon_t': NO_DEFAULT,
    'n_slices': NO_DEFAULT,
    'daily_vol_pct': NO_DEFAULT,
    'log10_lambda': NO_DEFAULT,
    'gamma_e7': NO_DEFAULT,
    'eta_e6': NO_DEFAULT,
    'eps_spread': NO_DEFAULT,
    'mc_paths': NO_DEFAULT,
}

# ---------------------------------------------------------------------------
# Constants & Presets
# ---------------------------------------------------------------------------
SEED = 42
CLOSED_FORM_TOL = 1e-10
TWAP_LIMIT_TOL = 1e-8
IMM_LIMIT_TOL = 1e-4
SUM_SHARES_TOL = 1e-10
PATHWISE_TOL = 1e-10

PRESETS: dict[str, dict[str, float]] = {
    "institutional": {
        "x_shares": 1000000,
        "s0": 50.0,
        "horizon_t": 5.0,
        "n_slices": 20,
        "daily_vol_pct": 2.0,
        "log10_lambda": -6.0,
        "gamma_e7": 2.5,
        "eta_e6": 2.5,
        "eps_spread": 0.05,
    },
    "urgent": {
        "x_shares": 1000000,
        "s0": 50.0,
        "horizon_t": 5.0,
        "n_slices": 20,
        "daily_vol_pct": 3.0,
        "log10_lambda": -5.0,
        "gamma_e7": 2.0,
        "eta_e6": 2.0,
        "eps_spread": 0.05,
    },
    "patient": {
        "x_shares": 500000,
        "s0": 80.0,
        "horizon_t": 5.0,
        "n_slices": 20,
        "daily_vol_pct": 1.5,
        "log10_lambda": -7.5,
        "gamma_e7": 3.0,
        "eta_e6": 3.0,
        "eps_spread": 0.04,
    },
    "illiquid": {
        "x_shares": 400000,
        "s0": 25.0,
        "horizon_t": 5.0,
        "n_slices": 20,
        "daily_vol_pct": 3.5,
        "log10_lambda": -5.7,
        "gamma_e7": 10.0,
        "eta_e6": 8.0,
        "eps_spread": 0.08,
    },
}

DEFAULT_MC_PATHS = 2000

# ---------------------------------------------------------------------------
# Bilingual Translation Dictionaries (Strict 1-to-1 Key Parity)
# ---------------------------------------------------------------------------
TRANSLATIONS: dict[str, dict[str, str]] = {
    "en": {
        "page_title": "#36 · Optimal Execution",
        "app_title": "#36 · Optimal Execution",
        "app_subtitle": (
            "Optimal liquidation minimizing Expected Shortfall + λ · Variance under linear permanent "
            "and temporary market impact, Efficient Frontier vs. TWAP & Immediate benchmarks, "
            "Monte Carlo realized costs (seed 42), and automated verification."
        ),
        "lang_label": "Language / 语言",
        "sidebar_header": "Execution Controls",
        "seed_badge": "Fixed Random Seed: 42 (Deterministic)",
        "preset_label": "Execution Scenario Preset",
        "preset_inst": "Institutional Block (Default)",
        "preset_urgent": "Risk-Averse Urgent Liquidation",
        "preset_patient": "Patient / Near-TWAP Execution",
        "preset_illiquid": "Illiquid Small-Cap Block",
        "dgp_section": "Order & Market Parameters",
        "x_label": "Initial Position X (Shares)",
        "s0_label": "Initial Stock Price S0 ($)",
        "t_label": "Execution Horizon T (Days)",
        "n_label": "Number of Trading Slices N",
        "vol_label": "Daily Price Volatility σ (%)",
        "log_lam_label": "Risk Aversion log10(λ) ($^-1)",
        "lam_readout": "Current risk aversion: **λ = {lam:.3e} $⁻¹** | Notional = **${notional:,.0f}**",
        "impact_expander": "Market Impact & Simulation Settings",
        "gamma_label": "Permanent Impact γ (×10⁻⁷ $/share²)",
        "eta_label": "Temporary Impact η (×10⁻⁶ $·day/share²)",
        "eps_label": "Fixed Half-Spread ε ($/share)",
        "mc_paths_label": "Monte Carlo Paths M (Seed 42)",
        "reset_impact_btn": "Reset Impact & MC Defaults",
        "guide_expander": "Plain-Language Guide: The Almgren-Chriss Execution Trade-Off",
        "guide_body": (
            "**The execution dilemma:** Imagine selling a large block of shares. If you dump the entire "
            "order immediately, you crush the order book and pay steep **market impact**. If you slice "
            "it slowly over several days (like TWAP), you reduce impact, but the stock price might fall "
            "against you while you wait (**timing / volatility risk**).\n\n"
            "- **Permanent Impact ($\\gamma$):** Each share sold permanently pushes the equilibrium price down "
            "for all remaining slices. Total permanent cost $\\frac{1}{2}\\gamma X^2$ is unavoidable regardless of schedule.\n"
            "- **Temporary Impact ($\\eta$, $\\epsilon$):** Selling faster within an interval costs extra liquidity "
            "premium proportional to trading speed $n_k / \\tau$, plus fixed half-spread $\\epsilon$ per share.\n"
            "- **Risk Aversion ($\\lambda$):** Controls your personal trade-off in minimizing "
            "$U(x) = E[\\text{IS}] + \\lambda V[\\text{IS}]$:\n"
            "  - $\\lambda \\to 0$ (risk-neutral): recovers **TWAP** (equal slices, minimum expected cost).\n"
            "  - $\\lambda \\to \\infty$ (extreme risk aversion): approaches **Immediate Liquidation** (zero timing risk, highest impact).\n"
            "  - Intermediate $\\lambda$: front-loads trading smoothly along a closed-form hyperbolic sine ($\\sinh$) curve."
        ),
        "val_error_header": "Input Validation Issue",
        "val_err_x": "Initial position X must be at least 1,000 shares (got {x}).",
        "val_err_s0": "Initial price S0 must be strictly positive (got {s0:.2f}).",
        "val_err_t": "Execution horizon T must be strictly positive (got {t:.2f}).",
        "val_err_n": "Number of slices N must be an integer >= 2 (got {n}).",
        "val_err_vol": "Daily volatility must be strictly positive (minimum 0.1%).",
        "val_err_eta": "Temporary impact η must be strictly positive.",
        "val_err_gamma": "Permanent impact γ must be non-negative.",
        "val_err_eps": "Fixed half-spread ε must be non-negative.",
        "val_err_eta_tilde": (
            "Convexity condition violated: η_tilde = η - 0.5 · γ · τ = {et:.3e} <= 0. "
            "Increase temporary impact η, reduce permanent impact γ, or increase slice count N."
        ),
        "val_err_mc": "Monte Carlo path count M must be between 200 and 10,000 (got {m}).",
        "kpi_es": "Optimal Expected Shortfall",
        "kpi_es_delta": "{bps:.1f} bps (vs TWAP {diff:+.1f} bps)",
        "kpi_std": "Optimal Shortfall Std Dev",
        "kpi_std_delta": "{bps:.1f} bps (vs TWAP {diff:+.1f} bps)",
        "kpi_obj": "Optimal Objective E + λV",
        "kpi_obj_delta": "Saves ${saved:,.0f} vs TWAP",
        "kpi_kappa": "Urgency κT / Half-Life",
        "kpi_kappa_delta": "Half-life: {hl:.2f} days (n1 = {n1:.1f}%)",
        "tab_traj": "1. Optimal Trajectory",
        "tab_frontier": "2. Efficient Frontier",
        "tab_mc": "3. Realized Cost Simulation",
        "tab_verify": "4. Verification Panel",
        "traj_intro": (
            "Compare the Almgren-Chriss optimal liquidation schedule against equal-rate TWAP and "
            "Immediate Liquidation. Front-loading reduces timing variance at the expense of modest "
            "additional temporary impact."
        ),
        "traj_charts_title": "Inventory Liquidation Trajectory & Slice-by-Slice Trade List",
        "traj_comp_title": "Strategy Cost & Risk Breakdown (Optimal AC vs. Benchmarks)",
        "traj_sched_title": "Slice-by-Slice Liquidation Schedule",
        "traj_sched_expander": "View Full Per-Slice Execution Table ({n} Slices)",
        "col_strategy": "Strategy",
        "col_perm": "Permanent ($)",
        "col_spread": "Spread ($)",
        "col_temp": "Temp. Adj. ($)",
        "col_exp_is": "Exp. IS ($)",
        "col_exp_bps": "Exp. IS (bps)",
        "col_std_is": "Std(IS) ($)",
        "col_std_bps": "Std(IS) (bps)",
        "col_obj": "Obj. E + λV ($)",
        "col_n1_pct": "Slice 1 (% X)",
        "strat_opt": "Optimal Almgren-Chriss",
        "strat_twap": "TWAP (Risk-Neutral)",
        "strat_imm": "Immediate Liquidation",
        "col_slice": "Slice k",
        "col_time": "Time t_k (d)",
        "col_opt_hold": "AC Remaining x_k",
        "col_opt_trade": "AC Trade n_k",
        "col_opt_pct": "AC % Sold",
        "col_twap_hold": "TWAP Remaining",
        "col_twap_trade": "TWAP Trade",
        "traj_plain_note": (
            "**Plain-Language Takeaway:** Compared to TWAP, the Optimal AC schedule pays **{extra_bps:+.1f} bps** "
            "more in expected temporary impact, but cuts shortfall volatility by **{red_vol:.1f}%** "
            "(from {twap_s:.1f} bps down to {opt_s:.1f} bps), reducing total risk-adjusted cost E + λV by **${saved:,.0f}**."
        ),
        "front_intro": (
            "Sweeping risk aversion λ from 0 (TWAP) to infinity (Immediate Liquidation) traces the "
            "Almgren-Chriss **Efficient Frontier** of minimum achievable Expected Shortfall for any "
            "level of execution volatility. The dashed parabola is the iso-utility tangent curve E + λV = const."
        ),
        "front_charts_title": "Almgren-Chriss Efficient Frontier & Sensitivity to Risk Aversion λ",
        "front_table_title": "Key Points Along the Efficient Frontier",
        "col_lam_mult": "Regime / Multiplier",
        "col_lam_val": "λ ($⁻¹)",
        "col_kappa_t": "κ · T",
        "col_halflife": "Half-Life (d)",
        "front_plain_note": (
            "**Frontier Geometry:** Every point above the solid curve is strictly dominated (higher cost "
            "and higher risk). At your selected λ = {lam:.2e}, the iso-utility curve kisses the frontier "
            "tangentially at ({opt_s:.1f} bps risk, {opt_e:.1f} bps expected shortfall)."
        ),
        "mc_intro": (
            "Simulate {m:,} common-random-number price paths (fixed seed 42) under Brownian volatility "
            "with linear permanent and temporary impact. All three strategies execute on the exact same "
            "market realizations for a fair apples-to-apples distribution comparison."
        ),
        "mc_charts_title": "Sample Execution Price Path & Realized Implementation Shortfall Distribution",
        "mc_table_title": "Simulated vs. Theoretical Implementation Shortfall ({m:,} Paths, Seed 42)",
        "col_theo_e": "Theory E[IS] (bps)",
        "col_sim_e": "Sim Mean (bps)",
        "col_theo_s": "Theory Std (bps)",
        "col_sim_s": "Sim Std (bps)",
        "col_var95": "Sim 95% Cost-VaR (bps)",
        "col_es95": "Sim 95% Cost-ES (bps)",
        "col_win_rate": "Beats TWAP (%)",
        "mc_plain_note": (
            "**Simulation Takeaway:** Across {m:,} simulated scenarios, Optimal AC achieves a 95% worst-case "
            "shortfall (Cost-VaR) of **{opt_v95:.1f} bps** versus **{twap_v95:.1f} bps** for TWAP "
            "(and Immediate Liquidation locks in **{imm_e:.1f} bps** with zero variance)."
        ),
        "verify_intro": (
            "Automated verification checks confirm: (1) closed-form sinh matches independent discrete QP "
            "linear solve to 1e-10, (2) λ -> 0 recovers TWAP, (3) λ -> large approaches Immediate Liquidation, "
            "(4) optimum beats TWAP, Immediate, and random perturbations in E + λV, and (5) exact share "
            "conservation and pathwise simulation identity."
        ),
        "verify_all_pass": "ALL 5 VERIFICATION CHECKS PASSED",
        "verify_some_fail": "ONE OR MORE VERIFICATION CHECKS FLAGGED — REVIEW DETAILS BELOW",
        "status_pass": "PASS",
        "status_fail": "FAIL",
        "status_info": "INFO",
        "col_check": "Verification Check / Identity",
        "col_ref": "Reference Value",
        "col_measured": "Measured Value",
        "col_err": "Error / Margin",
        "col_tol": "Tolerance / Criterion",
        "col_status": "Status",
        "v1_title": "Check 1 — Closed-Form sinh Solution vs. Direct Discrete QP Solve",
        "v1_desc": (
            "Compares the analytical discrete hyperbolic-sine trajectory against an independent "
            "tridiagonal Hessian solve (M x = b) and evaluates the discrete first-order optimality residual."
        ),
        "v1_x_row": "Normalized Inventory Error max|x_QP - x_sinh| / X",
        "v1_n_row": "Normalized Trade List Error max|n_QP - n_cosh| / X",
        "v1_foc_row": "Discrete FOC Residual ||M x_sinh - b||_inf / X",
        "v2_title": "Check 2 — Risk-Neutral Limit (λ -> 0 Recovers TWAP)",
        "v2_desc": (
            "Evaluates the closed-form sinh trajectory at tiny λ_tiny = 1e-14 · η_tilde / (σ² T²) "
            "and compares against exact equal-rate TWAP x_k = X(1 - k/N)."
        ),
        "v2_x_row": "Max Holdings Deviation from TWAP (normalized)",
        "v2_n_row": "Max Trade Deviation from X/N (normalized)",
        "v3_title": "Check 3 — High Risk-Aversion Limit (λ -> Large Approaches Immediate Liquidation)",
        "v3_desc": (
            "Evaluates the overflow-safe closed-form sinh trajectory at λ_large = 1e8 · N² · η_tilde / (σ² T²) "
            "and checks convergence to immediate liquidation (x_k -> 0 for k >= 1, n_1 -> X)."
        ),
        "v3_x_row": "Max Remaining Holdings max_{k>=1} |x_k| / X",
        "v3_n1_row": "First-Slice Liquidation Fraction n_1 / X",
        "v4_title": "Check 4 — Objective Optimality: U(x*) <= U(TWAP), U(Immediate) & Random Perturbations",
        "v4_desc": (
            "Verifies that the optimal Almgren-Chriss objective U(x*) = E[x*] + λ V[x*] is less than "
            "or equal to TWAP, Immediate Liquidation, and 200 random feasible liquidation paths (seed 42)."
        ),
        "v4_twap_row": "Objective Margin: U(TWAP) - U(Optimal) >= 0",
        "v4_imm_row": "Objective Margin: U(Immediate) - U(Optimal) >= 0",
        "v4_rand_row": "Objective Margin: min U(200 Random) - U(Optimal) >= 0",
        "v5_title": "Check 5 — Exact Position Conservation (Σ n_k = X) & Monte Carlo Consistency",
        "v5_desc": (
            "Verifies total shares sold equals initial position X exactly across all strategies, plus "
            "pathwise algebraic identity and sample mean accuracy of seed-42 Monte Carlo realizations."
        ),
        "v5_opt_sum": "Optimal AC Position Conservation |Σ n_k - X| / X",
        "v5_twap_sum": "TWAP Position Conservation |Σ n_k - X| / X",
        "v5_imm_sum": "Immediate Position Conservation |Σ n_k - X| / X",
        "v5_mc_path": "Pathwise IS Identity max|IS_step - IS_closed| / (X S0)",
        "v5_mc_mean": "MC Mean IS vs. Theory E[IS] (within 3 SE, Info)",
        "chart_hold_title": "Remaining Inventory Trajectory x_k / X (%)",
        "chart_trade_title": "Shares Sold Per Slice n_k (% of Initial X)",
        "chart_time_axis": "Time t (Days)",
        "chart_slice_axis": "Trading Slice (k)",
        "chart_hold_y": "Remaining Inventory (% of X)",
        "chart_trade_y": "Slice Trade Size (% of X)",
        "chart_opt_lbl": "Optimal AC (λ)",
        "chart_twap_lbl": "TWAP (λ = 0)",
        "chart_imm_lbl": "Immediate (λ → ∞)",
        "chart_low_lam_lbl": "Lower λ (0.1×)",
        "chart_high_lam_lbl": "Higher λ (10×)",
        "chart_ef_title": "Almgren-Chriss Efficient Frontier (bps of Notional)",
        "chart_ef_x": "Shortfall Volatility Std(IS) (bps)",
        "chart_ef_y": "Expected Shortfall E[IS] (bps)",
        "chart_ef_curve": "Efficient Frontier",
        "chart_iso_lbl": "Iso-Utility E + λV = U*",
        "chart_sens_title": "Risk-Cost Trade-Off vs. Risk Aversion log10(λ)",
        "chart_sens_x": "log10(λ)",
        "chart_sens_y1": "Cost / Risk (bps)",
        "chart_sens_y2": "Slice 1 Share (% of X)",
        "chart_sens_es": "Expected IS (bps)",
        "chart_sens_std": "Shortfall Std (bps)",
        "chart_sens_n1": "Front-Loading n1/X (%)",
        "chart_path_title": "Single Simulated Path (#1): Midpoint vs. Execution Prices",
        "chart_path_y": "Price ($ / Share)",
        "chart_unaff_lbl": "Unaffected Price",
        "chart_opt_exec_lbl": "Optimal AC Exec. Price",
        "chart_twap_exec_lbl": "TWAP Exec. Price",
        "chart_hist_title": "Realized Implementation Shortfall Distribution (Seed 42)",
        "chart_hist_x": "Realized Implementation Shortfall (bps)",
        "chart_hist_y": "Density",
        "chart_theo_mean_lbl": "Theory E[IS]",
    },
    "zh": {
        "page_title": "#36 · 最优算法执行（Almgren-Chriss）",
        "app_title": "#36 · 最优算法执行（Almgren-Chriss）",
        "app_subtitle": (
            "线性永久与临时市场冲击下最小化「预期执行缺口 + λ · 方差」的最优清仓轨迹、"
            "对比 TWAP 与立即清仓的有效前沿、蒙特卡洛实现成本模拟（种子 42）及自动化数值验证。"
        ),
        "lang_label": "Language / 语言",
        "sidebar_header": "最优执行参数控制",
        "seed_badge": "固定随机种子：42（结果完全可复现）",
        "preset_label": "执行情景预设",
        "preset_inst": "机构大单清仓（默认）",
        "preset_urgent": "高风险厌恶快速清仓",
        "preset_patient": "耐心执行（近似 TWAP）",
        "preset_illiquid": "低流动性小盘大单",
        "dgp_section": "订单规模与市场参数",
        "x_label": "初始持仓 X（股）",
        "s0_label": "初始股价 S0（$）",
        "t_label": "执行时间窗口 T（天）",
        "n_label": "交易切片数量 N",
        "vol_label": "日度价格波动率 σ（%）",
        "log_lam_label": "风险厌恶指数 log10(λ) ($^-1)",
        "lam_readout": "当前风险厌恶系数：**λ = {lam:.3e} $⁻¹** | 订单名义金额 = **${notional:,.0f}**",
        "impact_expander": "市场冲击与蒙特卡洛设置",
        "gamma_label": "永久冲击系数 γ（×10⁻⁷ $/股²）",
        "eta_label": "临时冲击系数 η（×10⁻⁶ $·天/股²）",
        "eps_label": "固定半价差 ε（$/股）",
        "mc_paths_label": "蒙特卡洛路径数 M（种子 42）",
        "reset_impact_btn": "重置冲击与模拟默认值",
        "guide_expander": "通俗说明：Almgren-Chriss 最优执行权衡原理",
        "guide_body": (
            "**大单执行的核心矛盾：** 假设你需要卖出巨额股票。如果一次性全部抛出，会瞬间砸穿盘口、"
            "付出高昂的**市场冲击成本**；如果分多天均匀慢卖（如 TWAP），冲击变小了，但等待期间股价可能大幅下跌，"
            "承担很高的**价格波动风险**。\n\n"
            "- **永久冲击（$\\gamma$）：** 每卖出一股都会永久压低后续所有切片的基准价格。总永久冲击成本 $\\frac{1}{2}\\gamma X^2$ 与卖出节奏无关。\n"
            "- **临时冲击（$\\eta, \\epsilon$）：** 单位时间内卖得越快，瞬时流动性溢价越高（正比于交易速率 $n_k/\\tau$），同时每笔需支付固定半价差 $\\epsilon$。\n"
            "- **风险厌恶系数（$\\lambda$）：** 衡量你在目标函数 $U(x) = E[\\text{IS}] + \\lambda V[\\text{IS}]$ 中对波动风险的厌恶程度：\n"
            "  - $\\lambda \\to 0$（风险中性）：退化为 **TWAP**（等量均匀卖出，期望成本最低）。\n"
            "  - $\\lambda \\to \\infty$（极度厌恶风险）：趋近于**立即清仓**（零波动风险，但冲击成本最高）。\n"
            "  - 中等 $\\lambda$：沿双曲正弦（$\\sinh$）解析曲线平滑前置卖出，实现成本与风险的最佳平衡。"
        ),
        "val_error_header": "输入参数校验提示",
        "val_err_x": "初始持仓 X 必须至少为 1,000 股（当前为 {x}）。",
        "val_err_s0": "初始股价 S0 必须严格大于 0（当前为 {s0:.2f}）。",
        "val_err_t": "执行窗口 T 必须严格大于 0（当前为 {t:.2f}）。",
        "val_err_n": "切片数量 N 必须为大于等于 2 的整数（当前为 {n}）。",
        "val_err_vol": "日度波动率必须严格大于 0（最低 0.1%）。",
        "val_err_eta": "临时冲击系数 η 必须严格大于 0。",
        "val_err_gamma": "永久冲击系数 γ 不能为负。",
        "val_err_eps": "固定半价差 ε 不能为负。",
        "val_err_eta_tilde": (
            "凸性条件不满足：η_tilde = η - 0.5 · γ · τ = {et:.3e} <= 0。"
            "请调大临时冲击 η、减小永久冲击 γ，或增加切片数量 N。"
        ),
        "val_err_mc": "蒙特卡洛路径数 M 必须位于 200 与 10,000 之间（当前为 {m}）。",
        "kpi_es": "最优预期执行缺口 E[IS]",
        "kpi_es_delta": "{bps:.1f} bps (对比 TWAP {diff:+.1f} bps)",
        "kpi_std": "最优缺口标准差 Std(IS)",
        "kpi_std_delta": "{bps:.1f} bps (对比 TWAP {diff:+.1f} bps)",
        "kpi_obj": "最优目标值 E + λV",
        "kpi_obj_delta": "较 TWAP 节省 ${saved:,.0f}",
        "kpi_kappa": "紧迫度 κT / 半衰期",
        "kpi_kappa_delta": "半衰期：{hl:.2f} 天（首片占比 {n1:.1f}%）",
        "tab_traj": "1. 最优执行轨迹",
        "tab_frontier": "2. 有效前沿",
        "tab_mc": "3. 实现成本模拟",
        "tab_verify": "4. 验证面板",
        "traj_intro": (
            "将 Almgren-Chriss 最优清仓路径与等速率 TWAP、立即清仓基准进行对比。"
            "适度前置卖出以极小的额外临时冲击，换取显著的时间波动方差下降。"
        ),
        "traj_charts_title": "剩余持仓轨迹与逐片卖出计划",
        "traj_comp_title": "各执行策略成本与风险分解对比（最优 AC vs. 基准）",
        "traj_sched_title": "逐片清仓执行明细",
        "traj_sched_expander": "展开查看全部 {n} 个交易切片明细表",
        "col_strategy": "执行策略",
        "col_perm": "永久冲击 ($)",
        "col_spread": "价差成本 ($)",
        "col_temp": "临时冲击调整 ($)",
        "col_exp_is": "预期缺口 ($)",
        "col_exp_bps": "预期缺口 (bps)",
        "col_std_is": "缺口标准差 ($)",
        "col_std_bps": "标准差 (bps)",
        "col_obj": "目标 E + λV ($)",
        "col_n1_pct": "首片卖出占比",
        "strat_opt": "最优 Almgren-Chriss",
        "strat_twap": "TWAP（风险中性）",
        "strat_imm": "立即清仓",
        "col_slice": "切片 k",
        "col_time": "时刻 t_k (天)",
        "col_opt_hold": "AC 剩余持仓 x_k",
        "col_opt_trade": "AC 卖出量 n_k",
        "col_opt_pct": "AC 卖出占比",
        "col_twap_hold": "TWAP 剩余持仓",
        "col_twap_trade": "TWAP 卖出量",
        "traj_plain_note": (
            "**通俗解读：** 相比 TWAP，最优 AC 策略仅多付出 **{extra_bps:+.1f} bps** 的预期冲击成本，"
            "却将执行波动标准差降低了 **{red_vol:.1f}%**（从 {twap_s:.1f} bps 降至 {opt_s:.1f} bps），"
            "总风险调整目标 E + λV 净节省 **${saved:,.0f}**。"
        ),
        "front_intro": (
            "将风险厌恶系数 λ 从 0（TWAP）扫描至极大值（立即清仓），即可绘出 Almgren-Chriss **有效前沿**——"
            "在任意给定波动风险下所能达到的最低预期执行缺口。虚线抛物线为等目标切线 E + λV = 常数。"
        ),
        "front_charts_title": "Almgren-Chriss 有效前沿与风险厌恶系数 λ 敏感性",
        "front_table_title": "有效前沿关键节点参数表",
        "col_lam_mult": "策略 / 倍数",
        "col_lam_val": "λ ($⁻¹)",
        "col_kappa_t": "κ · T",
        "col_halflife": "半衰期 (天)",
        "front_plain_note": (
            "**前沿几何意义：** 实线上方的任何策略均被严格占优（成本更高且风险更大）。"
            "在当前 λ = {lam:.2e} 下，等目标抛物线在（风险 {opt_s:.1f} bps，预期缺口 {opt_e:.1f} bps）处与前沿精确相切。"
        ),
        "mc_intro": (
            "在固定随机种子 42 下生成 {m:,} 条同源随机数股价路径，按线性永久与临时冲击逐片撮合。"
            "三种策略在完全相同的市场走势下同场竞技，直观比较实现执行缺口分布。"
        ),
        "mc_charts_title": "单条模拟成交价路径与实现执行缺口分布直方图",
        "mc_table_title": "模拟统计量 vs. 理论解析值（{m:,} 条路径，种子 42）",
        "col_theo_e": "理论均值 (bps)",
        "col_sim_e": "模拟均值 (bps)",
        "col_theo_s": "理论标准差 (bps)",
        "col_sim_s": "模拟标准差 (bps)",
        "col_var95": "模拟 95% 成本 VaR (bps)",
        "col_es95": "模拟 95% 成本 ES (bps)",
        "col_win_rate": "跑赢 TWAP 比例",
        "mc_plain_note": (
            "**模拟解读：** 在 {m:,} 条随机路径中，最优 AC 策略的 95% 极端成本（Cost-VaR）为 **{opt_v95:.1f} bps**，"
            "显著优于 TWAP 的 **{twap_v95:.1f} bps**（立即清仓则零波动锁定在 **{imm_e:.1f} bps**）。"
        ),
        "verify_intro": (
            "自动化验证面板逐项核验五大核心数学性质：（1）双曲正弦解析解与独立离散二次规划求解对齐至 1e-10；"
            "（2）λ -> 0 还原 TWAP；（3）λ -> 极大值逼近立即清仓；（4）最优解目标值不高于 TWAP、立即清仓及随机可行路径；"
            "（5）总卖出股数严格等于初始持仓且逐路径模拟恒等式成立。"
        ),
        "verify_all_pass": "全部 5 项验证测试均通过",
        "verify_some_fail": "部分验证项未达标 — 请查看下方详细诊断",
        "status_pass": "通过",
        "status_fail": "未通过",
        "status_info": "参考",
        "col_check": "校验项目 / 恒等式",
        "col_ref": "参考基准值",
        "col_measured": "实测计算值",
        "col_err": "误差 / 余量",
        "col_tol": "容差 / 判定标准",
        "col_status": "状态",
        "v1_title": "验证 1 — 双曲正弦（sinh）解析解 vs. 独立离散二次规划（QP）求解",
        "v1_desc": (
            "将离散双曲正弦解析轨迹与独立三对角海森线性方程组（M x = b）求解结果逐点对比，并检验离散一阶最优性残差。"
        ),
        "v1_x_row": "归一化持仓误差 max|x_QP - x_sinh| / X",
        "v1_n_row": "归一化交易量误差 max|n_QP - n_cosh| / X",
        "v1_foc_row": "离散一阶最优性残差 ||M x_sinh - b||_inf / X",
        "v2_title": "验证 2 — 风险中性极限（λ -> 0 还原 TWAP 轨迹）",
        "v2_desc": (
            "在极小风险厌恶 λ_tiny = 1e-14 · η_tilde / (σ² T²) 下计算 sinh 解析轨迹，"
            "检验其是否收敛至等速率 TWAP 轨迹 x_k = X(1 - k/N)。"
        ),
        "v2_x_row": "相对 TWAP 持仓最大归一化偏差",
        "v2_n_row": "相对等分交易量 X/N 最大归一化偏差",
        "v3_title": "验证 3 — 高风险厌恶极限（λ -> 极大值趋近立即清仓）",
        "v3_desc": (
            "在防溢出 sinh 解析公式下取 λ_large = 1e8 · N² · η_tilde / (σ² T²)，"
            "验证后续持仓 x_k (k >= 1) 趋近于 0 且首片卖出比例 n_1 / X 趋近于 1。"
        ),
        "v3_x_row": "后续最大剩余持仓 max_{k>=1} |x_k| / X",
        "v3_n1_row": "首片卖出股数占初始持仓比例 n_1 / X",
        "v4_title": "验证 4 — 目标函数最优性：U(x*) <= U(TWAP)、U(立即清仓) 及随机可行路径",
        "v4_desc": (
            "校验最优 Almgren-Chriss 目标值 U(x*) = E[x*] + λ V[x*] 严格不高于 TWAP、"
            "立即清仓以及 200 条随机可行清仓路径（种子 42）。"
        ),
        "v4_twap_row": "目标优势余量：U(TWAP) - U(最优) >= 0",
        "v4_imm_row": "目标优势余量：U(立即清仓) - U(最优) >= 0",
        "v4_rand_row": "目标优势余量：min U(200 条随机) - U(最优) >= 0",
        "v5_title": "验证 5 — 总卖出股数守恒（Σ n_k = X）与蒙特卡洛路径恒等式",
        "v5_desc": (
            "验证所有策略总卖出股数严格等于初始持仓 X，同时校验种子 42 逐路径撮合缺口与理论展开式的一致性及均值收敛。"
        ),
        "v5_opt_sum": "最优 AC 仓位守恒误差 |Σ n_k - X| / X",
        "v5_twap_sum": "TWAP 仓位守恒误差 |Σ n_k - X| / X",
        "v5_imm_sum": "立即清仓仓位守恒误差 |Σ n_k - X| / X",
        "v5_mc_path": "逐路径缺口恒等式误差 max|IS_逐片 - IS_解析| / (X S0)",
        "v5_mc_mean": "模拟均值 vs. 理论 E[IS]（3 倍标准误内，参考）",
        "chart_hold_title": "剩余持仓轨迹 x_k / X (%)",
        "chart_trade_title": "各切片卖出量 n_k（占初始持仓 %）",
        "chart_time_axis": "时间 t（天）",
        "chart_slice_axis": "交易切片 (k)",
        "chart_hold_y": "剩余持仓比例 (% of X)",
        "chart_trade_y": "单切片卖出比例 (% of X)",
        "chart_opt_lbl": "最优 AC (当前 λ)",
        "chart_twap_lbl": "TWAP (λ = 0)",
        "chart_imm_lbl": "立即清仓 (λ → ∞)",
        "chart_low_lam_lbl": "较低 λ (0.1×)",
        "chart_high_lam_lbl": "较高 λ (10×)",
        "chart_ef_title": "Almgren-Chriss 有效前沿（按名义金额 bps 计）",
        "chart_ef_x": "执行缺口波动率 Std(IS) (bps)",
        "chart_ef_y": "预期执行缺口 E[IS] (bps)",
        "chart_ef_curve": "有效前沿曲线",
        "chart_iso_lbl": "等目标切线 E + λV = U*",
        "chart_sens_title": "成本与风险随风险厌恶 log10(λ) 变化",
        "chart_sens_x": "log10(λ)",
        "chart_sens_y1": "成本 / 风险 (bps)",
        "chart_sens_y2": "首片卖出占比 (% of X)",
        "chart_sens_es": "预期缺口 E[IS] (bps)",
        "chart_sens_std": "缺口标准差 (bps)",
        "chart_sens_n1": "前置度 n1/X (%)",
        "chart_path_title": "单条模拟路径（#1）：无冲击中价 vs. 实际成交价",
        "chart_path_y": "股票价格（$/股）",
        "chart_unaff_lbl": "无冲击参考价",
        "chart_opt_exec_lbl": "最优 AC 成交价",
        "chart_twap_exec_lbl": "TWAP 成交价",
        "chart_hist_title": "实现执行缺口分布对比（种子 42）",
        "chart_hist_x": "实现执行缺口 (bps)",
        "chart_hist_y": "概率密度",
        "chart_theo_mean_lbl": "理论均值 E[IS]",
    },
}

assert set(TRANSLATIONS["en"].keys()) == set(
    TRANSLATIONS["zh"].keys()
), "Translation dictionaries must have identical key sets."


# ---------------------------------------------------------------------------
# Quantitative Core: Discrete-Time Almgren-Chriss (2001) Engine
# ---------------------------------------------------------------------------
def validate_inputs(
    x_shares: float,
    s0: float,
    horizon_t: float,
    n_slices: int,
    daily_vol_pct: float,
    gamma: float,
    eta: float,
    eps_spread: float,
    mc_paths: int,
    t: dict[str, str],
) -> tuple[bool, list[str]]:
    """Validate execution parameters and Almgren-Chriss strict convexity condition."""
    errors: list[str] = []
    if x_shares < 1000:
        errors.append(t["val_err_x"].format(x=int(x_shares)))
    if s0 <= 0.0:
        errors.append(t["val_err_s0"].format(s0=s0))
    if horizon_t <= 0.0:
        errors.append(t["val_err_t"].format(t=horizon_t))
    if n_slices < 2:
        errors.append(t["val_err_n"].format(n=n_slices))
    if daily_vol_pct < 0.1:
        errors.append(t["val_err_vol"])
    if eta <= 0.0:
        errors.append(t["val_err_eta"])
    if gamma < 0.0:
        errors.append(t["val_err_gamma"])
    if eps_spread < 0.0:
        errors.append(t["val_err_eps"])
    if mc_paths < 200 or mc_paths > 10000:
        errors.append(t["val_err_mc"].format(m=mc_paths))

    if horizon_t > 0.0 and n_slices >= 2 and eta > 0.0 and gamma >= 0.0:
        tau = horizon_t / float(n_slices)
        eta_tilde = eta - 0.5 * gamma * tau
        if eta_tilde <= 0.0:
            errors.append(t["val_err_eta_tilde"].format(et=eta_tilde))

    return (len(errors) == 0), errors


def compute_kappa(
    lam: float,
    sigma_dollar: float,
    eta_tilde: float,
    tau: float,
) -> tuple[float, float]:
    """
    Compute continuous kappa_tilde = sqrt(lambda * sigma^2 / eta_tilde) and
    exact discrete decay rate kappa = (2 / tau) * asinh(0.5 * kappa_tilde * tau).
    """
    if lam <= 0.0:
        return 0.0, 0.0
    kappa_tilde = math.sqrt((lam * sigma_dollar * sigma_dollar) / eta_tilde)
    kappa = (2.0 / tau) * math.asinh(0.5 * kappa_tilde * tau)
    return kappa_tilde, kappa


def closed_form_sinh_trajectory(
    x_shares: float,
    horizon_t: float,
    n_slices: int,
    lam: float,
    sigma_dollar: float,
    eta_tilde: float,
) -> dict[str, Any]:
    """
    Compute overflow-safe exact discrete-time Almgren-Chriss sinh trajectory x_0..x_N
    and analytical cosh trade list n_1..n_N.
    """
    tau = horizon_t / float(n_slices)
    times = np.linspace(0.0, horizon_t, n_slices + 1)
    kappa_tilde, kappa = compute_kappa(lam, sigma_dollar, eta_tilde, tau)
    kt = kappa * horizon_t

    frac = np.zeros(n_slices + 1, dtype=float)
    frac[0] = 1.0
    frac[n_slices] = 0.0

    if kt <= 1e-12:
        frac = 1.0 - np.arange(n_slices + 1, dtype=float) / float(n_slices)
        trades_cosh = np.full(n_slices, x_shares / float(n_slices), dtype=float)
    elif kt < 40.0:
        denom = math.sinh(kt)
        for k in range(1, n_slices):
            frac[k] = math.sinh(kappa * (horizon_t - times[k])) / denom
        trades_cosh = np.empty(n_slices, dtype=float)
        pref = (2.0 * math.sinh(0.5 * kappa * tau) / denom) * x_shares
        for k in range(1, n_slices + 1):
            t_mid = (k - 0.5) * tau
            trades_cosh[k - 1] = pref * math.cosh(kappa * (horizon_t - t_mid))
    else:
        # Overflow-safe exact algebraic form for arbitrarily large kappa * T
        denom_exp = -math.expm1(-2.0 * kt)
        for k in range(1, n_slices):
            tk = float(times[k])
            rem = horizon_t - tk
            frac[k] = math.exp(-kappa * tk) * (-math.expm1(-2.0 * kappa * rem)) / denom_exp
        # Exact analytical difference of consecutive overflow-safe sinh ratios
        trades_cosh = (frac[:-1] - frac[1:]) * x_shares

    holdings = frac * x_shares
    trades = holdings[:-1] - holdings[1:]

    return {
        "times": times,
        "tau": tau,
        "kappa_tilde": kappa_tilde,
        "kappa": kappa,
        "kappa_t": kt,
        "holdings": holdings,
        "trades": trades,
        "trades_cosh": trades_cosh,
    }


def solve_qp_trajectory(
    x_shares: float,
    horizon_t: float,
    n_slices: int,
    lam: float,
    sigma_dollar: float,
    eta_tilde: float,
) -> dict[str, Any]:
    """
    Independently solve the discrete quadratic program min E[x] + lambda * V[x]
    via the exact (N-1)x(N-1) symmetric positive-definite tridiagonal linear system M u = b.
    """
    tau = horizon_t / float(n_slices)
    m_size = n_slices - 1
    kappa_tilde_sq = (lam * sigma_dollar * sigma_dollar) / eta_tilde
    diag_val = 2.0 + kappa_tilde_sq * tau * tau

    mat = np.zeros((m_size, m_size), dtype=float)
    np.fill_diagonal(mat, diag_val)
    if m_size > 1:
        idx = np.arange(m_size - 1)
        mat[idx, idx + 1] = -1.0
        mat[idx + 1, idx] = -1.0

    rhs = np.zeros(m_size, dtype=float)
    rhs[0] = 1.0  # Solve in normalized position coordinates u = x / X

    u_int = np.linalg.solve(mat, rhs)
    u_full = np.concatenate([[1.0], u_int, [0.0]])
    holdings = u_full * x_shares
    trades = holdings[:-1] - holdings[1:]

    return {
        "matrix": mat,
        "rhs": rhs,
        "holdings": holdings,
        "trades": trades,
    }


def evaluate_strategy(
    holdings: np.ndarray,
    horizon_t: float,
    gamma: float,
    eta: float,
    eps_spread: float,
    sigma_dollar: float,
    lam: float,
    s0: float,
) -> dict[str, float]:
    """
    Evaluate exact discrete-time Almgren-Chriss Expected Shortfall, Variance,
    Std Dev, Objective U = E + lambda * V, and bps-of-notional metrics.
    """
    n_slices = len(holdings) - 1
    tau = horizon_t / float(n_slices)
    x_init = float(holdings[0])
    notional = x_init * s0
    trades = holdings[:-1] - holdings[1:]

    eta_tilde = eta - 0.5 * gamma * tau
    perm_cost = 0.5 * gamma * (x_init ** 2)
    spread_cost = eps_spread * float(np.sum(np.abs(trades)))
    temp_adj_cost = (eta_tilde / tau) * float(np.sum(trades ** 2))
    expected_is = perm_cost + spread_cost + temp_adj_cost

    variance_is = (sigma_dollar ** 2) * tau * float(np.sum(holdings[1:-1] ** 2))
    std_is = math.sqrt(max(0.0, variance_is))
    objective = expected_is + lam * variance_is

    bps_scale = 10000.0 / notional if notional > 0.0 else 0.0

    return {
        "perm_cost": perm_cost,
        "spread_cost": spread_cost,
        "temp_adj_cost": temp_adj_cost,
        "expected_is": expected_is,
        "expected_bps": expected_is * bps_scale,
        "variance_is": variance_is,
        "std_is": std_is,
        "std_bps": std_is * bps_scale,
        "objective": objective,
        "n1_pct": (float(trades[0]) / x_init * 100.0) if x_init > 0.0 else 0.0,
        "total_sold": float(np.sum(trades)),
    }


def build_benchmark_holdings(x_shares: float, n_slices: int) -> tuple[np.ndarray, np.ndarray]:
    """Construct exact TWAP and Immediate Liquidation remaining-inventory vectors."""
    twap = x_shares * (1.0 - np.arange(n_slices + 1, dtype=float) / float(n_slices))
    twap[-1] = 0.0
    imm = np.zeros(n_slices + 1, dtype=float)
    imm[0] = x_shares
    return twap, imm


def compute_efficient_frontier(
    x_shares: float,
    s0: float,
    horizon_t: float,
    n_slices: int,
    sigma_dollar: float,
    gamma: float,
    eta: float,
    eps_spread: float,
) -> dict[str, np.ndarray]:
    """Sweep lambda from 0 (TWAP) to extreme urgency to trace the efficient frontier."""
    tau = horizon_t / float(n_slices)
    eta_tilde = eta - 0.5 * gamma * tau
    lam_scale = eta_tilde / (sigma_dollar * sigma_dollar * horizon_t * horizon_t)

    # Dense logarithmic grid spanning kappa*T from ~1e-3 to ~400
    mults = np.geomspace(1e-6, 1e6, 95)
    lams = np.concatenate([[0.0], mults * lam_scale, [1e9 * lam_scale * n_slices * n_slices]])

    es_bps = np.empty(len(lams), dtype=float)
    std_bps = np.empty(len(lams), dtype=float)
    es_usd = np.empty(len(lams), dtype=float)
    var_usd = np.empty(len(lams), dtype=float)
    n1_pct = np.empty(len(lams), dtype=float)

    for idx, lv in enumerate(lams):
        sol = closed_form_sinh_trajectory(x_shares, horizon_t, n_slices, float(lv), sigma_dollar, eta_tilde)
        ev = evaluate_strategy(sol["holdings"], horizon_t, gamma, eta, eps_spread, sigma_dollar, float(lv), s0)
        es_bps[idx] = ev["expected_bps"]
        std_bps[idx] = ev["std_bps"]
        es_usd[idx] = ev["expected_is"]
        var_usd[idx] = ev["variance_is"]
        n1_pct[idx] = ev["n1_pct"]

    return {
        "lams": lams,
        "es_bps": es_bps,
        "std_bps": std_bps,
        "es_usd": es_usd,
        "var_usd": var_usd,
        "n1_pct": n1_pct,
    }


def simulate_realized_shortfall(
    holdings_map: dict[str, np.ndarray],
    s0: float,
    horizon_t: float,
    sigma_dollar: float,
    gamma: float,
    eta: float,
    eps_spread: float,
    n_paths: int,
    seed: int = SEED,
) -> dict[str, Any]:
    """
    Simulate M common-random-number price paths under Brownian volatility + linear impact
    (seed 42), recording realized implementation shortfall and Path #1 price trajectories.
    """
    rng = np.random.default_rng(seed)
    first_h = next(iter(holdings_map.values()))
    n_slices = len(first_h) - 1
    x_init = float(first_h[0])
    tau = horizon_t / float(n_slices)
    notional = x_init * s0

    xi = rng.standard_normal((n_paths, n_slices))
    vol_step = sigma_dollar * math.sqrt(tau)

    # Path #1 unaffected midpoint price
    unaff_path = np.empty(n_slices + 1, dtype=float)
    unaff_path[0] = s0
    unaff_path[1:] = s0 + np.cumsum(vol_step * xi[0])

    is_results: dict[str, np.ndarray] = {}
    exec_paths_1: dict[str, np.ndarray] = {}
    pathwise_max_err = 0.0

    for key, holdings in holdings_map.items():
        trades = holdings[:-1] - holdings[1:]
        s_curr = np.full(n_paths, s0, dtype=float)
        proceeds = np.zeros(n_paths, dtype=float)
        exec_p1 = np.empty(n_slices, dtype=float)

        for k in range(n_slices):
            nk = float(trades[k])
            sgn = 1.0 if nk > 0.0 else (-1.0 if nk < 0.0 else 0.0)
            s_exec = s_curr - eps_spread * sgn - eta * (nk / tau)
            proceeds += nk * s_exec
            exec_p1[k] = float(s_exec[0])
            s_curr = s_curr + vol_step * xi[:, k] - gamma * nk

        realized_is = x_init * s0 - proceeds
        is_results[key] = realized_is
        exec_paths_1[key] = exec_p1

        # Exact pathwise algebraic identity check for the optimal strategy
        if key == "opt":
            ev_opt = evaluate_strategy(holdings, horizon_t, gamma, eta, eps_spread, sigma_dollar, 0.0, s0)
            analytic_path_is = ev_opt["expected_is"] - vol_step * (xi[:, :-1] @ holdings[1:-1])
            err_norm = float(np.max(np.abs(realized_is - analytic_path_is))) / notional
            pathwise_max_err = err_norm

    return {
        "is_usd": is_results,
        "is_bps": {k: v * (10000.0 / notional) for k, v in is_results.items()},
        "unaff_path_1": unaff_path,
        "exec_paths_1": exec_paths_1,
        "pathwise_max_err": pathwise_max_err,
    }


def run_verification_suite(
    x_shares: float,
    s0: float,
    horizon_t: float,
    n_slices: int,
    sigma_dollar: float,
    gamma: float,
    eta: float,
    eps_spread: float,
    lam: float,
    sol_opt: dict[str, Any],
    ev_opt: dict[str, float],
    ev_twap: dict[str, float],
    ev_imm: dict[str, float],
    mc_res: dict[str, Any],
) -> dict[str, Any]:
    """Run all five Lab AF quantitative verification checks deterministically (seed 42)."""
    tau = horizon_t / float(n_slices)
    eta_tilde = eta - 0.5 * gamma * tau
    twap_h, _imm_h = build_benchmark_holdings(x_shares, n_slices)

    # Check 1: Closed-form sinh vs independent discrete QP solve + FOC residual
    qp_sol = solve_qp_trajectory(x_shares, horizon_t, n_slices, lam, sigma_dollar, eta_tilde)
    err_x_qp = float(np.max(np.abs(qp_sol["holdings"] - sol_opt["holdings"]))) / x_shares
    err_n_qp = float(np.max(np.abs(qp_sol["trades"] - sol_opt["trades_cosh"]))) / x_shares
    u_sinh_int = sol_opt["holdings"][1:-1] / x_shares
    foc_res = float(np.max(np.abs(qp_sol["matrix"] @ u_sinh_int - qp_sol["rhs"])))
    v1_pass = (err_x_qp < CLOSED_FORM_TOL) and (err_n_qp < CLOSED_FORM_TOL) and (foc_res < CLOSED_FORM_TOL)

    # Check 2: lambda -> 0 recovers risk-neutral TWAP trajectory
    lam_scale = eta_tilde / (sigma_dollar * sigma_dollar * horizon_t * horizon_t)
    lam_tiny = 1e-14 * lam_scale
    sol_tiny = closed_form_sinh_trajectory(x_shares, horizon_t, n_slices, lam_tiny, sigma_dollar, eta_tilde)
    twap_trades = np.full(n_slices, x_shares / float(n_slices), dtype=float)
    err_twap_x = float(np.max(np.abs(sol_tiny["holdings"] - twap_h))) / x_shares
    err_twap_n = float(np.max(np.abs(sol_tiny["trades"] - twap_trades))) / x_shares
    v2_pass = (err_twap_x < TWAP_LIMIT_TOL) and (err_twap_n < TWAP_LIMIT_TOL)

    # Check 3: lambda -> large approaches Immediate Liquidation
    lam_large = 1e8 * (n_slices ** 2) * lam_scale
    sol_large = closed_form_sinh_trajectory(x_shares, horizon_t, n_slices, lam_large, sigma_dollar, eta_tilde)
    max_rem_large = float(np.max(np.abs(sol_large["holdings"][1:]))) / x_shares
    n1_frac_large = float(sol_large["trades"][0]) / x_shares
    v3_pass = (max_rem_large < IMM_LIMIT_TOL) and (n1_frac_large > 1.0 - IMM_LIMIT_TOL)

    # Check 4: Objective optimality U(x*) <= U(TWAP), U(Immediate), and 200 random feasible paths
    margin_twap = ev_twap["objective"] - ev_opt["objective"]
    margin_imm = ev_imm["objective"] - ev_opt["objective"]
    obj_tol = 1e-10 * max(1.0, abs(ev_opt["objective"]))

    rng = np.random.default_rng(SEED)
    min_rand_obj = float("inf")
    for _ in range(200):
        weights = rng.exponential(scale=1.0, size=n_slices)
        rand_trades = x_shares * (weights / float(np.sum(weights)))
        rand_h = np.empty(n_slices + 1, dtype=float)
        rand_h[0] = x_shares
        rand_h[1:] = x_shares - np.cumsum(rand_trades)
        rand_h[-1] = 0.0
        ev_r = evaluate_strategy(rand_h, horizon_t, gamma, eta, eps_spread, sigma_dollar, lam, s0)
        if ev_r["objective"] < min_rand_obj:
            min_rand_obj = ev_r["objective"]
    margin_rand = min_rand_obj - ev_opt["objective"]
    v4_twap_ok = margin_twap >= -obj_tol
    v4_imm_ok = margin_imm >= -obj_tol
    v4_rand_ok = margin_rand >= -obj_tol
    v4_pass = v4_twap_ok and v4_imm_ok and v4_rand_ok

    # Check 5: Exact position conservation & Monte Carlo pathwise/mean consistency
    sum_err_opt = abs(ev_opt["total_sold"] - x_shares) / x_shares
    sum_err_twap = abs(ev_twap["total_sold"] - x_shares) / x_shares
    sum_err_imm = abs(ev_imm["total_sold"] - x_shares) / x_shares
    mc_path_err = mc_res["pathwise_max_err"]

    opt_mc_bps = mc_res["is_bps"]["opt"]
    mc_mean_bps = float(np.mean(opt_mc_bps))
    mc_se_bps = ev_opt["std_bps"] / math.sqrt(len(opt_mc_bps))
    mc_z = abs(mc_mean_bps - ev_opt["expected_bps"]) / max(mc_se_bps, 1e-12)

    v5_pass = (
        (sum_err_opt < SUM_SHARES_TOL)
        and (sum_err_twap < SUM_SHARES_TOL)
        and (sum_err_imm < SUM_SHARES_TOL)
        and (mc_path_err < PATHWISE_TOL)
    )

    return {
        "v1": {
            "pass": v1_pass,
            "err_x_qp": err_x_qp,
            "err_n_qp": err_n_qp,
            "foc_res": foc_res,
        },
        "v2": {
            "pass": v2_pass,
            "lam_tiny": lam_tiny,
            "err_twap_x": err_twap_x,
            "err_twap_n": err_twap_n,
        },
        "v3": {
            "pass": v3_pass,
            "lam_large": lam_large,
            "max_rem_large": max_rem_large,
            "n1_frac_large": n1_frac_large,
        },
        "v4": {
            "pass": v4_pass,
            "margin_twap": margin_twap,
            "margin_imm": margin_imm,
            "margin_rand": margin_rand,
            "twap_ok": v4_twap_ok,
            "imm_ok": v4_imm_ok,
            "rand_ok": v4_rand_ok,
            "min_rand_obj": min_rand_obj,
        },
        "v5": {
            "pass": v5_pass,
            "sum_err_opt": sum_err_opt,
            "sum_err_twap": sum_err_twap,
            "sum_err_imm": sum_err_imm,
            "mc_path_err": mc_path_err,
            "mc_mean_bps": mc_mean_bps,
            "mc_se_bps": mc_se_bps,
            "mc_z": mc_z,
        },
        "overall_pass": v1_pass and v2_pass and v3_pass and v4_pass and v5_pass,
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
def plot_trajectories_and_trades(
    sol_opt: dict[str, Any],
    twap_h: np.ndarray,
    imm_h: np.ndarray,
    sol_low: dict[str, Any],
    sol_high: dict[str, Any],
    x_shares: float,
    ct: dict[str, str],
) -> plt.Figure:
    """Left: remaining inventory trajectories. Right: per-slice trade schedule bars."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.2))
    times = sol_opt["times"]

    ax1.plot(times, (twap_h / x_shares) * 100.0, "--", lw=1.7, color="#4C78A8", label=ct["chart_twap_lbl"])
    ax1.plot(
        times,
        (sol_low["holdings"] / x_shares) * 100.0,
        ":",
        lw=1.4,
        color="#72B7B2",
        label=ct["chart_low_lam_lbl"],
    )
    ax1.plot(
        times,
        (sol_opt["holdings"] / x_shares) * 100.0,
        "o-",
        ms=4.0,
        lw=2.3,
        color="#E45756",
        label=ct["chart_opt_lbl"],
    )
    ax1.plot(
        times,
        (sol_high["holdings"] / x_shares) * 100.0,
        ":",
        lw=1.4,
        color="#F58518",
        label=ct["chart_high_lam_lbl"],
    )
    ax1.step(times, (imm_h / x_shares) * 100.0, where="post", lw=1.4, ls="-.", color="#555555", label=ct["chart_imm_lbl"])
    ax1.set_ylim(-3.0, 105.0)
    ax1.set_xlabel(ct["chart_time_axis"], fontsize=9.5)
    ax1.set_ylabel(ct["chart_hold_y"], fontsize=9.5)
    ax1.set_title(ct["chart_hold_title"], fontsize=10.6, fontweight="bold")
    ax1.legend(frameon=False, fontsize=8.2)
    ax1.grid(alpha=0.25)

    n_slices = len(sol_opt["trades"])
    slices = np.arange(1, n_slices + 1, dtype=int)
    opt_pct = (sol_opt["trades"] / x_shares) * 100.0
    twap_pct = np.full(n_slices, 100.0 / float(n_slices), dtype=float)

    ax2.bar(slices, opt_pct, width=0.72, color="#E45756", alpha=0.85, label=ct["chart_opt_lbl"])
    ax2.axhline(
        twap_pct[0],
        color="#4C78A8",
        lw=1.8,
        ls="--",
        label=ct["chart_twap_lbl"],
    )
    ax2.set_xlabel(ct["chart_slice_axis"], fontsize=9.5)
    ax2.set_ylabel(ct["chart_trade_y"], fontsize=9.5)
    ax2.set_title(ct["chart_trade_title"], fontsize=10.6, fontweight="bold")
    ax2.legend(frameon=False, fontsize=8.5)
    ax2.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    return fig


def plot_efficient_frontier_and_sensitivity(
    ef: dict[str, np.ndarray],
    ev_opt: dict[str, float],
    ev_twap: dict[str, float],
    ev_imm: dict[str, float],
    lam: float,
    notional: float,
    ct: dict[str, str],
) -> plt.Figure:
    """Left: Efficient Frontier with iso-utility tangent parabola. Right: log10(lambda) sensitivity."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.3))

    # Left: Efficient Frontier in bps of notional
    ax1.plot(ef["std_bps"], ef["es_bps"], "-", lw=2.3, color="#4C78A8", label=ct["chart_ef_curve"])

    # Iso-utility tangent parabola: E(s) = U* - lam * s^2 (converted to bps)
    s_span = np.linspace(0.0, max(ev_twap["std_bps"] * 1.05, 1.0), 160)
    s_usd = s_span * (notional / 10000.0)
    iso_e_bps = (ev_opt["objective"] - lam * (s_usd ** 2)) * (10000.0 / notional)
    y_max_vis = min(ev_imm["expected_bps"] * 1.12, max(ev_opt["expected_bps"] * 2.8, ev_twap["expected_bps"] * 2.5))
    y_min_vis = max(0.0, ev_twap["expected_bps"] * 0.65)
    mask_iso = (iso_e_bps >= y_min_vis) & (iso_e_bps <= y_max_vis)
    if np.any(mask_iso):
        ax1.plot(
            s_span[mask_iso],
            iso_e_bps[mask_iso],
            "--",
            lw=1.5,
            color="#F58518",
            label=ct["chart_iso_lbl"],
        )

    ax1.scatter([ev_twap["std_bps"]], [ev_twap["expected_bps"]], s=70, color="#54A24B", zorder=6, label=ct["chart_twap_lbl"])
    ax1.scatter([ev_opt["std_bps"]], [ev_opt["expected_bps"]], s=85, color="#E45756", marker="D", zorder=7, label=ct["chart_opt_lbl"])
    if ev_imm["expected_bps"] <= y_max_vis * 1.05:
        ax1.scatter([ev_imm["std_bps"]], [ev_imm["expected_bps"]], s=70, color="#222222", marker="s", zorder=6, label=ct["chart_imm_lbl"])

    ax1.set_xlim(-ev_twap["std_bps"] * 0.04, ev_twap["std_bps"] * 1.08)
    ax1.set_ylim(y_min_vis, y_max_vis)
    ax1.set_xlabel(ct["chart_ef_x"], fontsize=9.5)
    ax1.set_ylabel(ct["chart_ef_y"], fontsize=9.5)
    ax1.set_title(ct["chart_ef_title"], fontsize=10.5, fontweight="bold")
    ax1.legend(frameon=False, fontsize=8.0, loc="upper right")
    ax1.grid(alpha=0.25)

    # Right: Sensitivity across interior log10(lambda) values
    pos_mask = ef["lams"] > 0.0
    log_lams = np.log10(ef["lams"][pos_mask])
    es_s = ef["es_bps"][pos_mask]
    std_s = ef["std_bps"][pos_mask]
    n1_s = ef["n1_pct"][pos_mask]

    # Focus window around active lambda for readability
    cur_log = math.log10(max(lam, 1e-12))
    lo_x = min(cur_log - 3.0, float(np.min(log_lams)))
    hi_x = max(cur_log + 3.0, float(np.min(log_lams)) + 6.0)
    win = (log_lams >= lo_x) & (log_lams <= hi_x)
    if int(np.sum(win)) < 6:
        win = np.ones(len(log_lams), dtype=bool)

    l1 = ax2.plot(log_lams[win], es_s[win], color="#E45756", lw=2.0, label=ct["chart_sens_es"])
    l2 = ax2.plot(log_lams[win], std_s[win], color="#4C78A8", lw=2.0, label=ct["chart_sens_std"])
    ax2.axvline(cur_log, color="#333333", lw=1.2, ls=":")
    ax2.set_xlabel(ct["chart_sens_x"], fontsize=9.5)
    ax2.set_ylabel(ct["chart_sens_y1"], fontsize=9.5)
    ax2.set_title(ct["chart_sens_title"], fontsize=10.5, fontweight="bold")
    ax2.grid(alpha=0.25)

    ax2_r = ax2.twinx()
    l3 = ax2_r.plot(log_lams[win], n1_s[win], color="#54A24B", lw=1.6, ls="--", label=ct["chart_sens_n1"])
    ax2_r.set_ylabel(ct["chart_sens_y2"], fontsize=9.2, color="#2E7D32")
    ax2_r.set_ylim(0.0, 105.0)

    lines_all = l1 + l2 + l3
    labels_all = [ln.get_label() for ln in lines_all]
    ax2.legend(lines_all, labels_all, frameon=False, fontsize=7.8, loc="upper left")

    fig.tight_layout()
    return fig


def plot_mc_simulation(
    sol_opt: dict[str, Any],
    mc_res: dict[str, Any],
    ev_opt: dict[str, float],
    ev_twap: dict[str, float],
    ev_imm: dict[str, float],
    ct: dict[str, str],
) -> plt.Figure:
    """Left: single path midpoint vs execution prices. Right: realized shortfall distribution."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.2))

    times = sol_opt["times"]
    t_mid = times[:-1] + 0.5 * sol_opt["tau"]
    ax1.plot(times, mc_res["unaff_path_1"], color="#333333", lw=1.8, label=ct["chart_unaff_lbl"])
    ax1.plot(t_mid, mc_res["exec_paths_1"]["opt"], "o-", ms=3.5, lw=1.6, color="#E45756", label=ct["chart_opt_exec_lbl"])
    ax1.plot(t_mid, mc_res["exec_paths_1"]["twap"], "s--", ms=3.2, lw=1.4, color="#4C78A8", label=ct["chart_twap_exec_lbl"])
    ax1.set_xlabel(ct["chart_time_axis"], fontsize=9.5)
    ax1.set_ylabel(ct["chart_path_y"], fontsize=9.5)
    ax1.set_title(ct["chart_path_title"], fontsize=10.5, fontweight="bold")
    ax1.legend(frameon=False, fontsize=8.3)
    ax1.grid(alpha=0.25)

    opt_bps = mc_res["is_bps"]["opt"]
    twap_bps = mc_res["is_bps"]["twap"]
    lo_b = min(float(np.quantile(opt_bps, 0.005)), float(np.quantile(twap_bps, 0.005)))
    hi_b = max(float(np.quantile(opt_bps, 0.995)), float(np.quantile(twap_bps, 0.995)))
    bins = np.linspace(lo_b, hi_b, 42)

    ax2.hist(twap_bps, bins=bins, density=True, color="#4C78A8", alpha=0.45, label=ct["chart_twap_lbl"])
    ax2.hist(opt_bps, bins=bins, density=True, color="#E45756", alpha=0.58, label=ct["chart_opt_lbl"])
    ax2.axvline(ev_opt["expected_bps"], color="#B22222", lw=1.8, ls="--", label=f"{ct['chart_theo_mean_lbl']} (AC)")
    ax2.axvline(ev_twap["expected_bps"], color="#1F4E79", lw=1.5, ls=":", label=f"{ct['chart_theo_mean_lbl']} (TWAP)")
    if ev_imm["expected_bps"] <= hi_b * 1.15:
        ax2.axvline(ev_imm["expected_bps"], color="#222222", lw=1.8, ls="-.", label=ct["chart_imm_lbl"])

    ax2.set_xlabel(ct["chart_hist_x"], fontsize=9.5)
    ax2.set_ylabel(ct["chart_hist_y"], fontsize=9.5)
    ax2.set_title(ct["chart_hist_title"], fontsize=10.5, fontweight="bold")
    ax2.legend(frameon=False, fontsize=7.9)
    ax2.grid(alpha=0.25)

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
        st.session_state["preset_key"] = "institutional"

    for k, v in PRESETS["institutional"].items():
        if k not in st.session_state:
            st.session_state[k] = v
    if "mc_paths" not in st.session_state:
        st.session_state["mc_paths"] = DEFAULT_MC_PATHS


def apply_selected_preset() -> None:
    """Apply scenario preset parameters when dropdown changes."""
    chosen = st.session_state["preset_key"]
    if chosen in PRESETS:
        for k, v in PRESETS[chosen].items():
            st.session_state[k] = v


def reset_impact_defaults() -> None:
    """Restore default impact parameters and Monte Carlo path count."""
    base = PRESETS["institutional"]
    st.session_state["gamma_e7"] = base["gamma_e7"]
    st.session_state["eta_e6"] = base["eta_e6"]
    st.session_state["eps_spread"] = base["eps_spread"]
    st.session_state["mc_paths"] = DEFAULT_MC_PATHS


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
            "institutional": t["preset_inst"],
            "urgent": t["preset_urgent"],
            "patient": t["preset_patient"],
            "illiquid": t["preset_illiquid"],
        }
        st.selectbox(
            t["preset_label"],
            options=list(PRESETS.keys()),
            format_func=lambda k: preset_labels[k],
            key="preset_key",
            on_change=apply_selected_preset,
        )

        st.subheader(t["dgp_section"])
        st.slider(t["x_label"], min_value=50000, max_value=3000000, step=50000, key="x_shares")
        st.slider(t["s0_label"], min_value=5.0, max_value=250.0, step=5.0, key="s0")
        st.slider(t["t_label"], min_value=1.0, max_value=20.0, step=0.5, key="horizon_t")
        st.slider(t["n_label"], min_value=4, max_value=60, step=1, key="n_slices")
        st.slider(t["vol_label"], min_value=0.5, max_value=6.0, step=0.1, key="daily_vol_pct")
        st.slider(t["log_lam_label"], min_value=-9.0, max_value=-3.0, step=0.1, key="log10_lambda")

        cur_lam = 10.0 ** float(st.session_state["log10_lambda"])
        cur_notional = float(st.session_state["x_shares"]) * float(st.session_state["s0"])
        st.caption(t["lam_readout"].format(lam=cur_lam, notional=cur_notional))

        with st.expander(t["impact_expander"], expanded=False):
            st.slider(t["gamma_label"], min_value=0.0, max_value=25.0, step=0.5, key="gamma_e7")
            st.slider(t["eta_label"], min_value=0.5, max_value=25.0, step=0.5, key="eta_e6")
            st.slider(t["eps_label"], min_value=0.00, max_value=0.25, step=0.01, key="eps_spread")
            st.slider(t["mc_paths_label"], min_value=500, max_value=5000, step=500, key="mc_paths")
            st.button(t["reset_impact_btn"], on_click=reset_impact_defaults)

    # Header & Plain-Language Guide
    st.title(t["app_title"])
    st.markdown(t["app_subtitle"])

    with st.expander(t["guide_expander"], expanded=False):
        st.markdown(t["guide_body"])
        st.latex(
            r"U(x) = E[x] + \lambda V[x] = \frac{1}{2}\gamma X^2 + \epsilon X "
            r"+ \frac{\tilde{\eta}}{\tau}\sum_{k=1}^{N} n_k^2 + \lambda \sigma^2 \tau \sum_{k=1}^{N-1} x_k^2"
        )
        st.latex(
            r"x_k^* = \frac{\sinh\!\bigl(\kappa(T - t_k)\bigr)}{\sinh(\kappa T)}\,X, \qquad "
            r"\kappa = \frac{2}{\tau}\operatorname{arcsinh}\!\left(\frac{\tau}{2}\sqrt{\frac{\lambda\sigma^2}{\tilde{\eta}}}\right), \qquad "
            r"\tilde{\eta} = \eta - \frac{1}{2}\gamma\tau"
        )

    # Extract & Validate Parameters
    x_shares = float(st.session_state["x_shares"])
    s0 = float(st.session_state["s0"])
    horizon_t = float(st.session_state["horizon_t"])
    n_slices = int(st.session_state["n_slices"])
    daily_vol_pct = float(st.session_state["daily_vol_pct"])
    lam = 10.0 ** float(st.session_state["log10_lambda"])
    gamma = float(st.session_state["gamma_e7"]) * 1e-7
    eta = float(st.session_state["eta_e6"]) * 1e-6
    eps_spread = float(st.session_state["eps_spread"])
    mc_paths = int(st.session_state["mc_paths"])

    is_valid, val_errors = validate_inputs(
        x_shares=x_shares,
        s0=s0,
        horizon_t=horizon_t,
        n_slices=n_slices,
        daily_vol_pct=daily_vol_pct,
        gamma=gamma,
        eta=eta,
        eps_spread=eps_spread,
        mc_paths=mc_paths,
        t=t,
    )
    if not is_valid:
        st.error(f"**{t['val_error_header']}**\n\n" + "\n".join(f"- {e}" for e in val_errors))
        return

    tau = horizon_t / float(n_slices)
    eta_tilde = eta - 0.5 * gamma * tau
    sigma_dollar = s0 * (daily_vol_pct / 100.0)
    notional = x_shares * s0

    # Solve Optimal Trajectory, Benchmarks, Efficient Frontier & Monte Carlo
    sol_opt = closed_form_sinh_trajectory(x_shares, horizon_t, n_slices, lam, sigma_dollar, eta_tilde)
    sol_low = closed_form_sinh_trajectory(x_shares, horizon_t, n_slices, 0.1 * lam, sigma_dollar, eta_tilde)
    sol_high = closed_form_sinh_trajectory(x_shares, horizon_t, n_slices, 10.0 * lam, sigma_dollar, eta_tilde)
    twap_h, imm_h = build_benchmark_holdings(x_shares, n_slices)

    ev_opt = evaluate_strategy(sol_opt["holdings"], horizon_t, gamma, eta, eps_spread, sigma_dollar, lam, s0)
    ev_twap = evaluate_strategy(twap_h, horizon_t, gamma, eta, eps_spread, sigma_dollar, lam, s0)
    ev_imm = evaluate_strategy(imm_h, horizon_t, gamma, eta, eps_spread, sigma_dollar, lam, s0)

    ef = compute_efficient_frontier(x_shares, s0, horizon_t, n_slices, sigma_dollar, gamma, eta, eps_spread)
    mc_res = simulate_realized_shortfall(
        holdings_map={"opt": sol_opt["holdings"], "twap": twap_h, "imm": imm_h},
        s0=s0,
        horizon_t=horizon_t,
        sigma_dollar=sigma_dollar,
        gamma=gamma,
        eta=eta,
        eps_spread=eps_spread,
        n_paths=mc_paths,
        seed=SEED,
    )

    # Top KPI Strip
    half_life = (math.log(2.0) / sol_opt["kappa"]) if sol_opt["kappa"] > 1e-12 else float("inf")
    obj_saved = ev_twap["objective"] - ev_opt["objective"]

    k1, k2, k3, k4 = st.columns(4)
    k1.metric(
        t["kpi_es"],
        f"${ev_opt['expected_is']:,.0f}",
        t["kpi_es_delta"].format(
            bps=ev_opt["expected_bps"],
            diff=ev_opt["expected_bps"] - ev_twap["expected_bps"],
        ),
    )
    k2.metric(
        t["kpi_std"],
        f"${ev_opt['std_is']:,.0f}",
        t["kpi_std_delta"].format(
            bps=ev_opt["std_bps"],
            diff=ev_opt["std_bps"] - ev_twap["std_bps"],
        ),
    )
    k3.metric(
        t["kpi_obj"],
        f"${ev_opt['objective']:,.0f}",
        t["kpi_obj_delta"].format(saved=obj_saved),
    )
    k4.metric(
        t["kpi_kappa"],
        f"κT = {sol_opt['kappa_t']:.2f}",
        t["kpi_kappa_delta"].format(hl=min(half_life, 999.99), n1=ev_opt["n1_pct"]),
    )

    tab1, tab2, tab3, tab4 = st.tabs(
        [t["tab_traj"], t["tab_frontier"], t["tab_mc"], t["tab_verify"]]
    )

    # -----------------------------------------------------------------------
    # TAB 1: Optimal Trajectory & Benchmarks
    # -----------------------------------------------------------------------
    with tab1:
        st.markdown(t["traj_intro"])

        st.subheader(t["traj_charts_title"])
        fig_traj = plot_trajectories_and_trades(sol_opt, twap_h, imm_h, sol_low, sol_high, x_shares, ct)
        st.pyplot(fig_traj)
        plt.close(fig_traj)

        st.subheader(t["traj_comp_title"])
        comp_headers = [
            t["col_strategy"],
            t["col_perm"],
            t["col_spread"],
            t["col_temp"],
            t["col_exp_is"],
            t["col_exp_bps"],
            t["col_std_is"],
            t["col_std_bps"],
            t["col_obj"],
            t["col_n1_pct"],
        ]
        comp_rows: list[list[str]] = []
        for lbl, ev, bold in [
            (t["strat_opt"], ev_opt, True),
            (t["strat_twap"], ev_twap, False),
            (t["strat_imm"], ev_imm, False),
        ]:
            row = [
                f"**{lbl}**" if bold else lbl,
                f"${ev['perm_cost']:,.0f}",
                f"${ev['spread_cost']:,.0f}",
                f"${ev['temp_adj_cost']:,.0f}",
                f"${ev['expected_is']:,.0f}",
                f"{ev['expected_bps']:.2f}",
                f"${ev['std_is']:,.0f}",
                f"{ev['std_bps']:.2f}",
                f"**${ev['objective']:,.0f}**" if bold else f"${ev['objective']:,.0f}",
                f"{ev['n1_pct']:.1f}%",
            ]
            comp_rows.append(row)
        st.markdown(
            build_markdown_table(comp_headers, comp_rows, ["l", "r", "r", "r", "r", "r", "r", "r", "r", "r"])
        )

        vol_red_pct = (
            (1.0 - ev_opt["std_bps"] / ev_twap["std_bps"]) * 100.0
            if ev_twap["std_bps"] > 0.0
            else 0.0
        )
        st.info(
            t["traj_plain_note"].format(
                extra_bps=ev_opt["expected_bps"] - ev_twap["expected_bps"],
                red_vol=vol_red_pct,
                twap_s=ev_twap["std_bps"],
                opt_s=ev_opt["std_bps"],
                saved=obj_saved,
            )
        )

        st.subheader(t["traj_sched_title"])
        with st.expander(t["traj_sched_expander"].format(n=n_slices), expanded=(n_slices <= 20)):
            sched_headers = [
                t["col_slice"],
                t["col_time"],
                t["col_opt_hold"],
                t["col_opt_trade"],
                t["col_opt_pct"],
                t["col_twap_hold"],
                t["col_twap_trade"],
            ]
            sched_rows: list[list[str]] = []
            twap_trade = x_shares / float(n_slices)
            for k in range(1, n_slices + 1):
                sched_rows.append(
                    [
                        str(k),
                        f"{sol_opt['times'][k]:.3f}",
                        f"{sol_opt['holdings'][k]:,.1f}",
                        f"{sol_opt['trades'][k - 1]:,.1f}",
                        f"{sol_opt['trades'][k - 1] / x_shares * 100.0:.2f}%",
                        f"{twap_h[k]:,.1f}",
                        f"{twap_trade:,.1f}",
                    ]
                )
            st.markdown(build_markdown_table(sched_headers, sched_rows, ["r", "r", "r", "r", "r", "r", "r"]))

    # -----------------------------------------------------------------------
    # TAB 2: Efficient Frontier
    # -----------------------------------------------------------------------
    with tab2:
        st.markdown(t["front_intro"])

        st.subheader(t["front_charts_title"])
        fig_ef = plot_efficient_frontier_and_sensitivity(ef, ev_opt, ev_twap, ev_imm, lam, notional, ct)
        st.pyplot(fig_ef)
        plt.close(fig_ef)

        st.info(
            t["front_plain_note"].format(
                lam=lam,
                opt_s=ev_opt["std_bps"],
                opt_e=ev_opt["expected_bps"],
            )
        )

        st.subheader(t["front_table_title"])
        ef_headers = [
            t["col_lam_mult"],
            t["col_lam_val"],
            t["col_kappa_t"],
            t["col_halflife"],
            t["col_exp_bps"],
            t["col_std_bps"],
            t["col_n1_pct"],
            t["col_obj"],
        ]
        milestones: list[tuple[str, float, dict[str, Any], dict[str, float], bool]] = [
            (t["strat_twap"], 0.0, {"kappa_t": 0.0, "kappa": 0.0}, ev_twap, False),
            (
                "0.1 × λ",
                0.1 * lam,
                sol_low,
                evaluate_strategy(sol_low["holdings"], horizon_t, gamma, eta, eps_spread, sigma_dollar, lam, s0),
                False,
            ),
            (t["strat_opt"], lam, sol_opt, ev_opt, True),
            (
                "10 × λ",
                10.0 * lam,
                sol_high,
                evaluate_strategy(sol_high["holdings"], horizon_t, gamma, eta, eps_spread, sigma_dollar, lam, s0),
                False,
            ),
            (t["strat_imm"], float("inf"), {"kappa_t": float("inf"), "kappa": float("inf")}, ev_imm, False),
        ]
        ef_rows: list[list[str]] = []
        for lbl, lv, sol_m, ev_m, bold in milestones:
            lam_str = "0" if lv == 0.0 else ("∞" if math.isinf(lv) else f"{lv:.2e}")
            kt_str = "0.00" if sol_m["kappa_t"] == 0.0 else ("∞" if math.isinf(sol_m["kappa_t"]) else f"{sol_m['kappa_t']:.2f}")
            if sol_m["kappa"] == 0.0:
                hl_str = "∞"
            elif math.isinf(sol_m["kappa"]):
                hl_str = "0.00"
            else:
                hl_str = f"{math.log(2.0) / sol_m['kappa']:.2f}"
            ef_rows.append(
                [
                    f"**{lbl}**" if bold else lbl,
                    lam_str,
                    kt_str,
                    hl_str,
                    f"{ev_m['expected_bps']:.2f}",
                    f"{ev_m['std_bps']:.2f}",
                    f"{ev_m['n1_pct']:.1f}%",
                    f"**${ev_m['objective']:,.0f}**" if bold else f"${ev_m['objective']:,.0f}",
                ]
            )
        st.markdown(build_markdown_table(ef_headers, ef_rows, ["l", "r", "r", "r", "r", "r", "r", "r"]))

    # -----------------------------------------------------------------------
    # TAB 3: Realized Cost Simulation (Seed 42)
    # -----------------------------------------------------------------------
    with tab3:
        st.markdown(t["mc_intro"].format(m=mc_paths))

        st.subheader(t["mc_charts_title"])
        fig_mc = plot_mc_simulation(sol_opt, mc_res, ev_opt, ev_twap, ev_imm, ct)
        st.pyplot(fig_mc)
        plt.close(fig_mc)

        st.subheader(t["mc_table_title"].format(m=mc_paths))
        mc_headers = [
            t["col_strategy"],
            t["col_theo_e"],
            t["col_sim_e"],
            t["col_theo_s"],
            t["col_sim_s"],
            t["col_var95"],
            t["col_es95"],
            t["col_win_rate"],
        ]
        twap_bps_arr = mc_res["is_bps"]["twap"]
        mc_specs = [
            ("opt", t["strat_opt"], ev_opt, True),
            ("twap", t["strat_twap"], ev_twap, False),
            ("imm", t["strat_imm"], ev_imm, False),
        ]
        mc_rows: list[list[str]] = []
        v95_store: dict[str, float] = {}
        for key, lbl, ev_m, bold in mc_specs:
            arr = mc_res["is_bps"][key]
            s_mean = float(np.mean(arr))
            s_std = float(np.std(arr, ddof=1))
            v95 = float(np.quantile(arr, 0.95))
            tail = arr[arr >= v95]
            es95 = float(np.mean(tail)) if len(tail) > 0 else v95
            v95_store[key] = v95
            win_str = "—" if key == "twap" else f"{float(np.mean(arr < twap_bps_arr)) * 100.0:.1f}%"
            mc_rows.append(
                [
                    f"**{lbl}**" if bold else lbl,
                    f"{ev_m['expected_bps']:.2f}",
                    f"{s_mean:.2f}",
                    f"{ev_m['std_bps']:.2f}",
                    f"{s_std:.2f}",
                    f"{v95:.2f}",
                    f"{es95:.2f}",
                    win_str,
                ]
            )
        st.markdown(build_markdown_table(mc_headers, mc_rows, ["l", "r", "r", "r", "r", "r", "r", "r"]))

        st.info(
            t["mc_plain_note"].format(
                m=mc_paths,
                opt_v95=v95_store["opt"],
                twap_v95=v95_store["twap"],
                imm_e=ev_imm["expected_bps"],
            )
        )

    # -----------------------------------------------------------------------
    # TAB 4: Automated Verification Panel
    # -----------------------------------------------------------------------
    with tab4:
        st.markdown(t["verify_intro"])

        # Round 4 uniform summary panel: slot reserved at the top of this tab,
        # filled at the end once every detailed check below has been computed.
        verification_panel_slot = st.empty()

        ver = run_verification_suite(
            x_shares=x_shares,
            s0=s0,
            horizon_t=horizon_t,
            n_slices=n_slices,
            sigma_dollar=sigma_dollar,
            gamma=gamma,
            eta=eta,
            eps_spread=eps_spread,
            lam=lam,
            sol_opt=sol_opt,
            ev_opt=ev_opt,
            ev_twap=ev_twap,
            ev_imm=ev_imm,
            mc_res=mc_res,
        )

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

        # Check 1: Closed-form sinh vs QP solve
        v1 = ver["v1"]
        st.subheader(t["v1_title"])
        st.markdown(t["v1_desc"])
        v1_rows = [
            [
                t["v1_x_row"],
                "0.00e+00",
                f"{v1['err_x_qp']:.2e}",
                f"{v1['err_x_qp'] * x_shares:.2e} sh",
                f"< {CLOSED_FORM_TOL:.0e}",
                badge(v1["err_x_qp"] < CLOSED_FORM_TOL),
            ],
            [
                t["v1_n_row"],
                "0.00e+00",
                f"{v1['err_n_qp']:.2e}",
                f"{v1['err_n_qp'] * x_shares:.2e} sh",
                f"< {CLOSED_FORM_TOL:.0e}",
                badge(v1["err_n_qp"] < CLOSED_FORM_TOL),
            ],
            [
                t["v1_foc_row"],
                "0.00e+00",
                f"{v1['foc_res']:.2e}",
                f"{v1['foc_res']:.2e}",
                f"< {CLOSED_FORM_TOL:.0e}",
                badge(v1["foc_res"] < CLOSED_FORM_TOL),
            ],
        ]
        st.markdown(build_markdown_table(ver_headers, v1_rows, ["l", "r", "r", "r", "r", "c"]))

        # Check 2: lambda -> 0 recovers TWAP
        v2 = ver["v2"]
        st.subheader(t["v2_title"])
        st.markdown(t["v2_desc"])
        v2_rows = [
            [
                t["v2_x_row"],
                "0.00e+00",
                f"{v2['err_twap_x']:.2e}",
                f"λ={v2['lam_tiny']:.2e}",
                f"< {TWAP_LIMIT_TOL:.0e}",
                badge(v2["err_twap_x"] < TWAP_LIMIT_TOL),
            ],
            [
                t["v2_n_row"],
                "0.00e+00",
                f"{v2['err_twap_n']:.2e}",
                f"{v2['err_twap_n'] * x_shares:.2e} sh",
                f"< {TWAP_LIMIT_TOL:.0e}",
                badge(v2["err_twap_n"] < TWAP_LIMIT_TOL),
            ],
        ]
        st.markdown(build_markdown_table(ver_headers, v2_rows, ["l", "r", "r", "r", "r", "c"]))

        # Check 3: lambda -> large approaches Immediate Liquidation
        v3 = ver["v3"]
        st.subheader(t["v3_title"])
        st.markdown(t["v3_desc"])
        v3_rows = [
            [
                t["v3_x_row"],
                "0.00e+00",
                f"{v3['max_rem_large']:.2e}",
                f"λ={v3['lam_large']:.2e}",
                f"< {IMM_LIMIT_TOL:.0e}",
                badge(v3["max_rem_large"] < IMM_LIMIT_TOL),
            ],
            [
                t["v3_n1_row"],
                "1.000000",
                f"{v3['n1_frac_large']:.6f}",
                f"{1.0 - v3['n1_frac_large']:.2e}",
                f"> {1.0 - IMM_LIMIT_TOL:.4f}",
                badge(v3["n1_frac_large"] > 1.0 - IMM_LIMIT_TOL),
            ],
        ]
        st.markdown(build_markdown_table(ver_headers, v3_rows, ["l", "r", "r", "r", "r", "c"]))

        # Check 4: Objective optimality
        v4 = ver["v4"]
        st.subheader(t["v4_title"])
        st.markdown(t["v4_desc"])
        v4_rows = [
            [
                t["v4_twap_row"],
                f"${ev_twap['objective']:,.2f}",
                f"${ev_opt['objective']:,.2f}",
                f"+${v4['margin_twap']:,.2f}",
                ">= 0",
                badge(v4["twap_ok"]),
            ],
            [
                t["v4_imm_row"],
                f"${ev_imm['objective']:,.2f}",
                f"${ev_opt['objective']:,.2f}",
                f"+${v4['margin_imm']:,.2f}",
                ">= 0",
                badge(v4["imm_ok"]),
            ],
            [
                t["v4_rand_row"],
                f"${v4['min_rand_obj']:,.2f}",
                f"${ev_opt['objective']:,.2f}",
                f"+${v4['margin_rand']:,.2f}",
                ">= 0",
                badge(v4["rand_ok"]),
            ],
        ]
        st.markdown(build_markdown_table(ver_headers, v4_rows, ["l", "r", "r", "r", "r", "c"]))

        # Check 5: Total shares sold = X & MC consistency
        v5 = ver["v5"]
        st.subheader(t["v5_title"])
        st.markdown(t["v5_desc"])
        v5_rows = [
            [
                t["v5_opt_sum"],
                f"{x_shares:,.0f} sh",
                f"{ev_opt['total_sold']:,.6f} sh",
                f"{v5['sum_err_opt']:.2e}",
                f"< {SUM_SHARES_TOL:.0e}",
                badge(v5["sum_err_opt"] < SUM_SHARES_TOL),
            ],
            [
                t["v5_twap_sum"],
                f"{x_shares:,.0f} sh",
                f"{ev_twap['total_sold']:,.6f} sh",
                f"{v5['sum_err_twap']:.2e}",
                f"< {SUM_SHARES_TOL:.0e}",
                badge(v5["sum_err_twap"] < SUM_SHARES_TOL),
            ],
            [
                t["v5_imm_sum"],
                f"{x_shares:,.0f} sh",
                f"{ev_imm['total_sold']:,.6f} sh",
                f"{v5['sum_err_imm']:.2e}",
                f"< {SUM_SHARES_TOL:.0e}",
                badge(v5["sum_err_imm"] < SUM_SHARES_TOL),
            ],
            [
                t["v5_mc_path"],
                "0.00e+00",
                f"{v5['mc_path_err']:.2e}",
                f"{v5['mc_path_err']:.2e}",
                f"< {PATHWISE_TOL:.0e}",
                badge(v5["mc_path_err"] < PATHWISE_TOL),
            ],
            [
                t["v5_mc_mean"],
                f"{ev_opt['expected_bps']:.2f} bps",
                f"{v5['mc_mean_bps']:.2f} bps",
                f"z = {v5['mc_z']:.2f} (SE {v5['mc_se_bps']:.2f})",
                "|z| <= 3.0",
                t["status_info"],
            ],
        ]
        st.markdown(build_markdown_table(ver_headers, v5_rows, ["l", "r", "r", "r", "r", "c"]))

        # --- Round 4 uniform summary panel (rendered in the slot at the top) ---
        with verification_panel_slot.container():
            render_verification_panel(
                [
                    VerificationCheck(
                        name_en="Analytic sinh trajectory matches QP holdings",
                        name_zh="解析双曲正弦轨迹与二次规划持仓一致",
                        passed=bool(
                            v1["err_x_qp"] < CLOSED_FORM_TOL
                            and v1["err_n_qp"] < CLOSED_FORM_TOL
                            and v1["foc_res"] < CLOSED_FORM_TOL
                        ),
                        expected=0.0,
                        actual=float(
                            max(v1["err_x_qp"], v1["err_n_qp"], v1["foc_res"])
                        ),
                        tolerance=CLOSED_FORM_TOL,
                        detail_en=(
                            f"max rel. holdings err {v1['err_x_qp']:.2e}, trades err "
                            f"{v1['err_n_qp']:.2e}, FOC residual {v1['foc_res']:.2e}"
                        ),
                        detail_zh=(
                            f"持仓最大相对误差 {v1['err_x_qp']:.2e}，交易量误差 "
                            f"{v1['err_n_qp']:.2e}，一阶条件残差 {v1['foc_res']:.2e}"
                        ),
                    ),
                    VerificationCheck(
                        name_en="Risk-neutral limit λ → 0 recovers TWAP trajectory",
                        name_zh="风险中性极限 λ → 0 还原 TWAP 轨迹",
                        passed=bool(
                            v2["err_twap_x"] < TWAP_LIMIT_TOL
                            and v2["err_twap_n"] < TWAP_LIMIT_TOL
                        ),
                        expected=0.0,
                        actual=float(max(v2["err_twap_x"], v2["err_twap_n"])),
                        tolerance=TWAP_LIMIT_TOL,
                        detail_en=(
                            f"holdings err {v2['err_twap_x']:.2e}, trades err "
                            f"{v2['err_twap_n']:.2e} at λ={v2['lam_tiny']:.2e}"
                        ),
                        detail_zh=(
                            f"λ={v2['lam_tiny']:.2e} 时持仓误差 {v2['err_twap_x']:.2e}，"
                            f"交易量误差 {v2['err_twap_n']:.2e}"
                        ),
                    ),
                    VerificationCheck(
                        name_en=(
                            "High risk-aversion limit λ → large approaches "
                            "immediate liquidation"
                        ),
                        name_zh="高风险厌恶极限 λ → 极大值趋近立即清仓",
                        passed=bool(
                            v3["max_rem_large"] < IMM_LIMIT_TOL
                            and v3["n1_frac_large"] > 1.0 - IMM_LIMIT_TOL
                        ),
                        expected="remaining → 0, first trade → X",
                        actual=(
                            f"rem {v3['max_rem_large']:.2e}, "
                            f"n1/X {v3['n1_frac_large']:.6f}"
                        ),
                        tolerance=(
                            f"< {IMM_LIMIT_TOL:.0e} / > {1.0 - IMM_LIMIT_TOL:.4f}"
                        ),
                        detail_en=f"at λ={v3['lam_large']:.2e}",
                        detail_zh=f"λ={v3['lam_large']:.2e} 时",
                    ),
                    VerificationCheck(
                        name_en="Optimal objective strictly below TWAP",
                        name_zh="最优执行目标函数严格优于 TWAP",
                        passed=bool(
                            v4["twap_ok"] and v4["imm_ok"] and v4["rand_ok"]
                        ),
                        expected=f"< ${ev_twap['objective']:,.2f} (TWAP)",
                        actual=float(ev_opt["objective"]),
                        tolerance="page badges: margins >= -1e-10·max(1, |U*|)",
                        detail_en=(
                            f"margins vs TWAP ${v4['margin_twap']:,.2f}, vs immediate "
                            f"${v4['margin_imm']:,.2f}, vs best of 200 random "
                            f"${v4['margin_rand']:,.2f}"
                        ),
                        detail_zh=(
                            f"相对 TWAP 优势 ${v4['margin_twap']:,.2f}，相对立即清仓 "
                            f"${v4['margin_imm']:,.2f}，相对 200 条随机路径最优 "
                            f"${v4['margin_rand']:,.2f}"
                        ),
                    ),
                    VerificationCheck(
                        name_en="Total shares liquidated exact",
                        name_zh="总卖出股数精确守恒",
                        passed=bool(
                            v5["sum_err_opt"] < SUM_SHARES_TOL
                            and v5["sum_err_twap"] < SUM_SHARES_TOL
                            and v5["sum_err_imm"] < SUM_SHARES_TOL
                            and v5["mc_path_err"] < PATHWISE_TOL
                        ),
                        expected=float(x_shares),
                        actual=float(ev_opt["total_sold"]),
                        tolerance=(
                            f"rel. err < {SUM_SHARES_TOL:.0e}; "
                            f"MC path err < {PATHWISE_TOL:.0e}"
                        ),
                        detail_en=(
                            f"rel. sum errs opt {v5['sum_err_opt']:.2e} / TWAP "
                            f"{v5['sum_err_twap']:.2e} / immediate "
                            f"{v5['sum_err_imm']:.2e}; MC path err "
                            f"{v5['mc_path_err']:.2e} (MC mean z = {v5['mc_z']:.2f}, "
                            f"info row)"
                        ),
                        detail_zh=(
                            f"相对股数误差：最优 {v5['sum_err_opt']:.2e} / TWAP "
                            f"{v5['sum_err_twap']:.2e} / 立即清仓 "
                            f"{v5['sum_err_imm']:.2e}；MC 路径误差 "
                            f"{v5['mc_path_err']:.2e}（MC 均值 z = {v5['mc_z']:.2f}，"
                            f"信息行）"
                        ),
                    ),
                ],
                lang=lang_choice,
                show_heading=False,
            )


if __name__ == "__main__":
    run_with_state_persistence(main, "lab36", PERSISTED_PARAMS)
