"""#28 · Portfolio Insurance: Standalone Bilingual Streamlit Application.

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
    'flab::w::lab28::lang': "English",
    'flab::w::lab28::w0': 100.0,
    'flab::w::lab28::floor_pct': 90.0,
    'flab::w::lab28::r_pct': 3.0,
    'flab::w::lab28::mu_pct': 8.0,
    'flab::w::lab28::sigma_pct': 20.0,
    'flab::w::lab28::maturity': 1.0,
    'flab::w::lab28::multiplier': 5.0,
    'flab::w::lab28::use_cap': False,
    'flab::w::lab28::max_lev': 1.5,
    'flab::w::lab28::jump_lam': 0.8,
    'flab::w::lab28::jump_mu_pct': -22.0,
    'flab::w::lab28::jump_sig_pct': 8.0,
    'flab::w::lab28::n_paths': 2000,
    'flab::w::lab28::n_steps': 252,
    'flab::w::lab28::seed': 42,
}
from mc_lab.stats_helpers import norm_cdf as norm_cdf_scalar  # noqa: E402
from mc_lab.stats_helpers import norm_cdf_array  # noqa: E402

# =============================================================================
# 1. Bilingual Translation Dictionary (English & Chinese)
#    Every key accessed via t[...] or pt[...] is defined identically in BOTH.
# =============================================================================

TRANSLATIONS: dict[str, dict[str, str]] = {
    "en": {
        "app_title": "#28 · Portfolio Insurance",
        "app_subtitle": (
            "Protective Put (OBPI) vs Constant Proportion Portfolio Insurance (CPPI) over "
            "seed-fixed GBM paths (seed 42), floor protection and gap risk under sudden jumps, "
            "insurance cost across volatilities, and numerical verification."
        ),
        "lang_label": "Language / 语言",
        # Sidebar headers & inputs
        "sb_mkt_hdr": "Market & Floor Settings",
        "sb_cppi_hdr": "CPPI & Jump Stress Settings",
        "sb_sim_hdr": "Monte Carlo Settings",
        "inp_w0": "Initial Wealth W0 ($)",
        "inp_floor_pct": "Guaranteed Terminal Floor (% of W0)",
        "inp_r": "Risk-Free Rate r (%)",
        "inp_mu": "Risky Asset Expected Return mu (%)",
        "inp_sigma": "Risky Asset Volatility sigma (%)",
        "inp_t": "Horizon T (Years)",
        "inp_m": "CPPI Multiplier (m)",
        "inp_cap_toggle": "Apply CPPI Leverage Cap",
        "inp_max_lev": "CPPI Max Risky Exposure (x Wealth)",
        "inp_jump_lam": "Jump Intensity lambda (jumps/yr)",
        "inp_jump_mu": "Mean Log-Jump Size mu_J (%)",
        "inp_jump_sig": "Jump Size Volatility sigma_J (%)",
        "inp_n_paths": "Monte Carlo Paths",
        "inp_n_steps": "Rebalancing Steps (M)",
        "inp_seed": "Random Seed (Default 42)",
        "help_floor": "Terminal wealth floor F protected at horizon T (requires discounted floor F*e^(-rT) < W0).",
        "help_m": "CPPI allocates E_t = m * (W_t - F_t) to the risky asset. Single-step crash threshold is 1/m.",
        "help_cap": "Off = pure textbook CPPI (E_t = m * C_t exactly at every step). On = caps exposure at L_max * W_t.",
        "help_jump": "Poisson downward jumps test CPPI gap risk when the market drops more than 1/m before rebalancing.",
        "help_seed": "Fixed seed (default 42) guarantees reproducible GBM and jump-diffusion paths.",
        # Validation & advisories
        "val_err_hdr": "Please adjust the highlighted input settings:",
        "val_w0_pos": "Initial wealth W0 must be strictly positive.",
        "val_floor_feas": (
            "Discounted floor F*exp(-rT) = ${f0:.2f} must be strictly less than initial wealth "
            "W0 = ${w0:.2f}. Lower the floor percentage or raise the risk-free rate."
        ),
        "val_sigma_pos": "Volatility sigma must be at least 1%.",
        "val_t_pos": "Horizon T must be between 0.1 and 10.0 years.",
        "val_m_pos": "CPPI multiplier m must be at least 1.0.",
        "val_sim_min": "Simulation requires at least 200 paths and at least 20 rebalancing steps.",
        "warn_cap_active": (
            "CPPI leverage cap ({cap:.2f}x) is enabled for interactive exploration. "
            "The Verification Panel independently audits uncapped pure CPPI so E_t = m * C_t holds at every step."
        ),
        "warn_high_m": (
            "High CPPI multiplier m = {m:.1f} implies a single-step gap threshold of only {thresh:.1f}%. "
            "Expect elevated floor-breach risk under discrete rebalancing or jumps."
        ),
        # KPI strip
        "kpi_floor": "Terminal Floor (F)",
        "kpi_floor_delta": "PV Floor F0 = ${f0:.2f} | C0 = ${c0:.2f}",
        "kpi_obpi_cost": "Protective Put Upfront Cost",
        "kpi_obpi_delta": "Equity Participation: {part:.1f}%",
        "kpi_gbm_breach": "GBM Floor Breach (CPPI / Put)",
        "kpi_gbm_delta": "Min CPPI W_T = ${min_w:.2f}",
        "kpi_jmp_breach": "Jump Gap Breach (CPPI / Put)",
        "kpi_jmp_delta": "CPPI Gap Threshold: -{thr:.1f}%/step",
        # Tabs
        "tab_gbm": "1. Protective Put vs CPPI (GBM)",
        "tab_jump": "2. Floor & Jump Gap Risk",
        "tab_cost": "3. Cost of Insurance vs Vol",
        "tab_verify": "4. Verification Panel",
        "tab_guide": "5. Plain-Language Guide",
        # Strategy names
        "strat_unh": "Unhedged Risky Asset",
        "strat_obpi": "Protective Put (OBPI)",
        "strat_cppi": "CPPI (Dynamic Cushion)",
        "strat_rf": "Risk-Free Bond",
        # Tab 1: GBM Comparison
        "t1_hdr": "Protective Put (OBPI) vs CPPI on Continuous GBM Paths",
        "t1_plain_hdr": "Plain-Language Intuition: Static Option Insurance vs Dynamic Cushion Rebalancing",
        "t1_plain_body": (
            "Both Protective Put (OBPI) and CPPI aim to protect a terminal wealth floor F while keeping "
            "upside participation. A Protective Put buys put options upfront, paying a known option "
            "premium in exchange for a contractual floor that works regardless of the path. CPPI avoids "
            "buying options by dynamically shifting wealth between the risky asset and cash according "
            "to E_t = m * (W_t - F_t): it shines in trending markets, but loses ground to whipsaws in "
            "choppy markets and can become 'cash-locked' near the floor."
        ),
        "t1_tbl_hdr": "GBM Terminal Wealth Distribution Comparison (Seed = {seed}, {paths} Paths, {steps} Steps)",
        "col_strat": "Strategy",
        "col_mean_w": "Mean W_T ($)",
        "col_med_w": "Median W_T ($)",
        "col_std_w": "Std Dev ($)",
        "col_min_w": "Min W_T ($)",
        "col_p05_w": "5th Pct W_T ($)",
        "col_p95_w": "95th Pct W_T ($)",
        "col_breach": "P(W_T < F)",
        "col_upside": "Mean Upside Capture",
        "plt_payoff_title": "Terminal Wealth W_T vs Risky Asset S_T (GBM Paths)",
        "plt_payoff_x": "Terminal Risky Asset Price S_T ($)",
        "plt_payoff_y": "Terminal Portfolio Wealth W_T ($)",
        "plt_payoff_floor": "Guaranteed Floor F (${f:.0f})",
        "plt_hist_title": "Terminal Wealth Distribution: Protective Put vs CPPI vs Unhedged",
        "plt_hist_x": "Terminal Wealth W_T ($)",
        "plt_hist_y": "Probability Density",
        "plt_path_title": "Single Sample Path Comparison (Seed = {seed})",
        "plt_path_x": "Time t (Years)",
        "plt_path_y": "Portfolio Wealth W(t) ($)",
        "plt_path_fl": "Discounted Bond Floor F(t)",
        "plt_exp_title": "CPPI Risky Exposure E(t) = m * Cushion(t) Along Sample Path",
        "plt_exp_y": "Dollar Amount ($)",
        "plt_exp_e": "Risky Exposure E(t)",
        "plt_exp_c": "Cushion C(t) = W(t) - F(t)",
        "plt_exp_mc": "m * Cushion(t)",
        # Tab 2: Jump Gap Risk
        "t2_hdr": "Floor Protection & Gap Risk Under Sudden Market Jumps",
        "t2_plain_hdr": "Plain-Language Intuition: Why CPPI Can Break Its Floor During a Flash Crash",
        "t2_plain_body": (
            "In continuous markets, CPPI smoothly trims risky exposure toward zero as wealth nears the "
            "bond floor, so wealth never drops below F. In real markets with overnight gaps or crashes, "
            "if the risky asset falls by more than 1/m (for example, more than {thr:.1f}% when m = {m:.1f}) "
            "before you can rebalance, the loss exceeds the entire cushion and wealth pierces the floor! "
            "By contrast, a Protective Put is a legally binding option contract, so its floor holds even "
            "through an instantaneous 50% crash."
        ),
        "t2_tbl_hdr": "Jump-Diffusion Stress Test (lambda = {lam:.2f}/yr, mu_J = {muj:+.0f}%, sigma_J = {sigj:.0f}%)",
        "col_breach_pct": "Breach Rate P(W_T < F)",
        "col_cond_sf": "Avg Shortfall | Breach ($)",
        "col_max_sf": "Max Shortfall Below F ($)",
        "col_cvar05": "5% Tail Mean W_T ($)",
        "plt_jmp_scat_title": "Jump-Diffusion Terminal Wealth: CPPI Gap Breaches vs Put Protection",
        "plt_jmp_breach": "CPPI Floor Breaches (W_T < F)",
        "plt_jmp_safe": "CPPI Protected Paths",
        "plt_jmp_put": "Protective Put (OBPI)",
        "plt_gap_m_title": "CPPI Gap Risk vs Multiplier m Under Jump Stress",
        "plt_gap_m_x": "CPPI Multiplier (m)",
        "plt_gap_m_y1": "Floor Breach Probability (%)",
        "plt_gap_m_y2": "Mean Terminal Wealth ($)",
        "plt_gap_m_br": "CPPI Breach Prob (%)",
        "plt_gap_m_mw": "CPPI Mean W_T ($)",
        "plt_gap_m_cur": "Current m = {m:.1f}",
        "plt_worst_title": "Worst-Case CPPI Jump Path: Cushion Collapse Below Floor",
        "plt_worst_y": "Wealth / Floor ($)",
        # Tab 3: Cost of Insurance vs Volatility
        "t3_hdr": "Cost of Portfolio Insurance Across Volatility Regimes",
        "t3_plain_hdr": "Plain-Language Intuition: Paying Upfront (Put) vs Paying Dynamically (CPPI)",
        "t3_plain_body": (
            "Higher volatility makes downside protection more expensive. For a Protective Put, you see "
            "the higher price immediately as a larger Black-Scholes put premium (positive Vega) and "
            "lower initial equity participation n*. For CPPI, there is no upfront option ticket, but "
            "higher volatility increases dynamic rebalancing whipsaw and pushes more paths into low-"
            "exposure cash-lock, creating an implicit expected-return drag."
        ),
        "t3_tbl_hdr": "Insurance Cost & Expected Return Drag Across Volatilities (Floor = {fpct:.0f}%)",
        "col_vol": "Volatility sigma (%)",
        "col_bs_put": "Unit Put P(K)/S0 (%)",
        "col_obpi_spend": "OBPI Put Spend (% W0)",
        "col_obpi_part": "OBPI Participation (%)",
        "col_obpi_drag": "OBPI Mean Drag vs Unhedged ($)",
        "col_cppi_drag": "CPPI Mean Drag vs Unhedged ($)",
        "col_cppi_lock": "CPPI Cash-Lock Rate (%)",
        "plt_cost_title": "Explicit Insurance Cost Increases Strictly with Volatility",
        "plt_cost_x": "Risky Asset Volatility sigma (%)",
        "plt_cost_y": "Upfront Insurance Cost (%)",
        "plt_cost_unit": "BS Unit Put Premium P(K)/S0 (%)",
        "plt_cost_obpi": "Budget-Matched OBPI Put Spend (% W0)",
        "plt_cost_cur": "Current sigma ({s:.0f}%)",
        "plt_drag_title": "Mean Terminal Wealth Across Volatility: Unhedged vs OBPI vs CPPI",
        "plt_drag_y": "Mean Terminal Wealth W_T ($)",
        # Tab 4: Verification Panel
        "t4_hdr": "Numerical & Mathematical Verification Panel",
        "t4_plain": (
            "This panel independently audits all four Lab X mathematical requirements against "
            "closed-form identities, pure CPPI step invariants, and volatility monotonicity."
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
        "chk1_name": "1. CPPI Terminal Wealth >= Floor on Continuous GBM Paths",
        "chk1_crit": "Max shortfall <= {tol:.2f} (discretization tol)",
        "chk2a_name": "2a. Unit Protective Put Payoff Identity: S_T + max(K - S_T, 0) == max(S_T, K)",
        "chk2b_name": "2b. Budget-Matched OBPI Payoff Identity: W_T == max(n* S_T, F) & W_T >= F",
        "chk2_crit": "Max |Err| <= {tol:.0e}",
        "chk3_name": "3. CPPI Exposure Multiplier Identity (E_t == m * C_t) Holds Every Step",
        "chk3_crit": "Max |E_t - m*C_t| <= {tol:.0e}",
        "chk4_name": "4. Insurance Cost Strictly Increases with Volatility (Unit Put & OBPI)",
        "chk4_ref": "Strictly increasing ({n_steps} steps)",
        "chk4_comp": "Unit min d={du:+.4f}, OBPI min d={do:+.4f}",
        "chk4_err": "Vega > 0 across 10% -> 50% vol",
        "chk4_crit": "Every delta Cost > 0",
        "plt_ver_cost_title": "Verification: Put & OBPI Insurance Cost Strictly Rise with sigma",
        "plt_ver_cost_y": "Insurance Cost ($ per $100)",
        "plt_ver_cppi_title": "Verification: CPPI Floor Protection (Continuous GBM vs Jump Stress)",
        "plt_ver_cppi_x": "Terminal Cushion Above Floor: W_T - F ($)",
        "plt_ver_cppi_y": "Density",
        "plt_ver_cppi_gbm": "CPPI on Continuous GBM (Min={mn:+.2f})",
        "plt_ver_cppi_jmp": "CPPI Under Jumps (Min={mn:+.2f})",
        # Tab 5: Guide
        "t5_hdr": "Plain-Language Guide & Core Portfolio Insurance Equations",
        "g1_hdr": "1. Protective Put & Budget-Matched OBPI",
        "g1_body": (
            "Holding one share S_0 and one European put struck at K produces the exact hockey-stick "
            "payoff max(S_T, K) at maturity. To fund the strategy from exact initial wealth W_0 with "
            "guaranteed floor F, we solve for the unique participation n* such that n*(S_0 + P(F/n*)) = W_0."
        ),
        "g2_hdr": "2. Constant Proportion Portfolio Insurance (CPPI)",
        "g2_body": (
            "CPPI maintains a discounted bond floor F_t = F * exp(-r*(T - t)), computes the cushion "
            "C_t = max(W_t - F_t, 0), allocates E_t = m * C_t to the risky asset, and places W_t - E_t "
            "in the risk-free asset. In continuous time without jumps, wealth never breaches the floor."
        ),
        "g3_hdr": "3. Gap Risk Threshold Under Jumps",
        "g3_body": (
            "Over a discrete rebalancing interval, CPPI wealth drops below the bond floor if the "
            "risky asset's excess return falls below -1/m before rebalancing occurs. Higher multipliers "
            "m increase upside capture but shrink the crash buffer 1/m."
        ),
        "g4_hdr": "4. Black-Scholes Put Cost & Volatility (Vega)",
        "g4_body": (
            "Because European option Vega dP/dsigma = S_0 * sqrt(T) * phi(d_1) is strictly positive, "
            "both fixed-strike protective put premiums and budget-matched OBPI insurance costs rise "
            "monotonically with volatility."
        ),
    },
    "zh": {
        "app_title": "#28 · 投资组合保险（CPPI）",
        "app_subtitle": (
            "在固定种子 (42) 几何布朗运动路径上对比保护性看跌期权 (OBPI) 与固定比例组合保险 (CPPI)，"
            "分析跳跃行情下的底线保护与跳空缺口风险、不同波动率下的保险成本及数值基准验证。"
        ),
        "lang_label": "Language / 语言",
        # Sidebar headers & inputs
        "sb_mkt_hdr": "市场与保本底线设置",
        "sb_cppi_hdr": "CPPI 与跳跃压力参数",
        "sb_sim_hdr": "蒙特卡洛模拟设置",
        "inp_w0": "初始财富 W0 ($)",
        "inp_floor_pct": "到期保本底线（占 W0 %）",
        "inp_r": "无风险利率 r (%)",
        "inp_mu": "风险资产预期年化收益 mu (%)",
        "inp_sigma": "风险资产年化波动率 sigma (%)",
        "inp_t": "投资期限 T（年）",
        "inp_m": "CPPI 风险乘数 (m)",
        "inp_cap_toggle": "启用 CPPI 杠杆上限",
        "inp_max_lev": "CPPI 最大风险敞口倍数（x 财富）",
        "inp_jump_lam": "跳跃强度 lambda（次/年）",
        "inp_jump_mu": "平均对数跳跃幅度 mu_J (%)",
        "inp_jump_sig": "跳跃幅度波动率 sigma_J (%)",
        "inp_n_paths": "蒙特卡洛路径数",
        "inp_n_steps": "再平衡时间步数 (M)",
        "inp_seed": "固定随机种子（默认 42）",
        "help_floor": "到期日 T 保护的财富底线 F（要求贴现底线 F*e^(-rT) < W0）。",
        "help_m": "CPPI 将 E_t = m * (W_t - F_t) 投入风险资产；单步跌穿底线的临界跌幅为 1/m。",
        "help_cap": "关闭 = 标准理论 CPPI（每步严格满足 E_t = m * C_t）；开启 = 限制敞口不超过 L_max * W_t。",
        "help_jump": "泊松向下跳跃用于压力测试市场跌幅超过 1/m 时 CPPI 的跳空破底风险。",
        "help_seed": "固定种子（默认 42）确保 GBM 与跳跃扩散路径完全可复现。",
        # Validation & advisories
        "val_err_hdr": "请修正以下输入参数后再运行：",
        "val_w0_pos": "初始财富 W0 必须严格大于 0。",
        "val_floor_feas": (
            "贴现底线 F*exp(-rT) = ${f0:.2f} 必须严格小于初始财富 W0 = ${w0:.2f}。"
            "请调低保本比例或提高无风险利率。"
        ),
        "val_sigma_pos": "波动率 sigma 必须至少为 1%。",
        "val_t_pos": "投资期限 T 必须位于 0.1 至 10.0 年之间。",
        "val_m_pos": "CPPI 乘数 m 必须至少为 1.0。",
        "val_sim_min": "模拟至少需要 200 条路径与 20 个再平衡时间步。",
        "warn_cap_active": (
            "当前已开启 CPPI 杠杆上限（{cap:.2f}x）用于交互探索；"
            "「数值验证面板」仍独立检验标准无上限 CPPI，以验证每步严格满足 E_t = m * C_t。"
        ),
        "warn_high_m": (
            "当前 CPPI 乘数 m = {m:.1f} 较高，单步跳空破底阈值仅 {thresh:.1f}%；"
            "离散再平衡或市场跳空下破底风险将显著上升。"
        ),
        # KPI strip
        "kpi_floor": "到期保本底线 (F)",
        "kpi_floor_delta": "贴现底线 F0 = ${f0:.2f} | 初始安全垫 C0 = ${c0:.2f}",
        "kpi_obpi_cost": "保护性看跌期权前期保费",
        "kpi_obpi_delta": "风险资产参与率：{part:.1f}%",
        "kpi_gbm_breach": "GBM 破底率（CPPI / 看跌）",
        "kpi_gbm_delta": "CPPI 最低期末财富 = ${min_w:.2f}",
        "kpi_jmp_breach": "跳跃破底率（CPPI / 看跌）",
        "kpi_jmp_delta": "CPPI 单步缺口阈值：-{thr:.1f}%",
        # Tabs
        "tab_gbm": "1. 保护性看跌 vs CPPI (GBM)",
        "tab_jump": "2. 底线保护与跳跃缺口风险",
        "tab_cost": "3. 保险成本随波动率变化",
        "tab_verify": "4. 数值验证面板",
        "tab_guide": "5. 通俗原理与公式",
        # Strategy names
        "strat_unh": "未保险风险资产",
        "strat_obpi": "保护性看跌期权 (OBPI)",
        "strat_cppi": "CPPI 动态安全垫策略",
        "strat_rf": "无风险债券",
        # Tab 1: GBM Comparison
        "t1_hdr": "连续 GBM 路径下的保护性看跌期权 (OBPI) vs CPPI 对比",
        "t1_plain_hdr": "通俗理解：静态期权保险 vs 动态安全垫再平衡",
        "t1_plain_body": (
            "保护性看跌期权 (OBPI) 与 CPPI 都旨在守住到期底线 F 的同时保留上涨收益。"
            "OBPI 在期初直接购买看跌期权，支付确定保费换取不依赖路径的契约型保底；"
            "CPPI 则不买期权，而是按 E_t = m * (W_t - F_t) 动态调仓：在单边趋势行情中表现出色，"
            "但在震荡市中会因高买低卖产生磨损，且一旦贴近底线容易陷入「现金锁定」。"
        ),
        "t1_tbl_hdr": "GBM 期末财富分布对比（种子 = {seed}，{paths} 条路径，{steps} 步）",
        "col_strat": "策略",
        "col_mean_w": "期末均值 ($)",
        "col_med_w": "期末中位数 ($)",
        "col_std_w": "标准差 ($)",
        "col_min_w": "最低期末财富 ($)",
        "col_p05_w": "5% 分位 ($)",
        "col_p95_w": "95% 分位 ($)",
        "col_breach": "破底概率 P(W_T < F)",
        "col_upside": "平均上行捕获率",
        "plt_payoff_title": "期末财富 W_T vs 风险资产价格 S_T（GBM 路径）",
        "plt_payoff_x": "期末风险资产价格 S_T ($)",
        "plt_payoff_y": "期末组合财富 W_T ($)",
        "plt_payoff_floor": "保本底线 F (${f:.0f})",
        "plt_hist_title": "期末财富分布：保护性看跌 vs CPPI vs 未保险",
        "plt_hist_x": "期末财富 W_T ($)",
        "plt_hist_y": "概率密度",
        "plt_path_title": "单条样本路径动态演化对比（种子 = {seed}）",
        "plt_path_x": "时间 t（年）",
        "plt_path_y": "组合财富 W(t) ($)",
        "plt_path_fl": "贴现债券底线 F(t)",
        "plt_exp_title": "样本路径上的 CPPI 风险敞口 E(t) = m * 安全垫(t)",
        "plt_exp_y": "金额 ($)",
        "plt_exp_e": "风险资产敞口 E(t)",
        "plt_exp_c": "安全垫 C(t) = W(t) - F(t)",
        "plt_exp_mc": "m * 安全垫(t)",
        # Tab 2: Jump Gap Risk
        "t2_hdr": "市场突然跳跃下的底线保护与跳空缺口风险 (Gap Risk)",
        "t2_plain_hdr": "通俗理解：为什么市场闪崩时 CPPI 可能击穿保本底线？",
        "t2_plain_body": (
            "在连续行情中，财富靠近底线时 CPPI 会平滑把风险仓位减至零，因此不会破底。"
            "但在真实市场的隔夜跳空或闪崩中，只要在来得及调仓前跌幅超过 1/m"
            "（当 m = {m:.1f} 时即单步跌幅超过 {thr:.1f}%），亏损就会吃光全部安全垫并击穿底线！"
            "相比之下，保护性看跌期权由期权合约锁定行权价，即使瞬时暴跌 50% 依然严格保底。"
        ),
        "t2_tbl_hdr": "跳跃扩散压力测试（lambda = {lam:.2f}/年，mu_J = {muj:+.0f}%，sigma_J = {sigj:.0f}%）",
        "col_breach_pct": "破底概率 P(W_T < F)",
        "col_cond_sf": "破底时平均缺口 ($)",
        "col_max_sf": "最大破底缺口 ($)",
        "col_cvar05": "最差 5% 均值 W_T ($)",
        "plt_jmp_scat_title": "跳跃扩散期末财富：CPPI 破底点 vs 保护性看跌保底",
        "plt_jmp_breach": "CPPI 破底路径 (W_T < F)",
        "plt_jmp_safe": "CPPI 保底路径",
        "plt_jmp_put": "保护性看跌期权 (OBPI)",
        "plt_gap_m_title": "跳跃压力下 CPPI 缺口风险随乘数 m 的变化",
        "plt_gap_m_x": "CPPI 乘数 (m)",
        "plt_gap_m_y1": "破底概率 (%)",
        "plt_gap_m_y2": "平均期末财富 ($)",
        "plt_gap_m_br": "CPPI 破底概率 (%)",
        "plt_gap_m_mw": "CPPI 平均期末财富 ($)",
        "plt_gap_m_cur": "当前 m = {m:.1f}",
        "plt_worst_title": "最差 CPPI 跳跃路径：安全垫被瞬时击穿",
        "plt_worst_y": "财富 / 底线 ($)",
        # Tab 3: Cost of Insurance vs Volatility
        "t3_hdr": "不同波动率环境下的投资组合保险成本对比",
        "t3_plain_hdr": "通俗理解：前期显性保费（看跌期权）vs 动态调仓隐性成本（CPPI）",
        "t3_plain_body": (
            "市场波动率越高，下行保护就越昂贵。对于保护性看跌期权，成本直接体现为更高的 Black-Scholes "
            "看跌期权费（正 Vega）与更低的初始股票参与率 n*。对于 CPPI，虽无期初保费支出，但高波动会"
            "放大高买低卖的震荡损耗并提高陷入现金锁定的概率，形成隐性收益拖累。"
        ),
        "t3_tbl_hdr": "不同波动率下的保险成本与收益拖累（保本底线 = {fpct:.0f}%）",
        "col_vol": "波动率 sigma (%)",
        "col_bs_put": "单位看跌保费 P(K)/S0 (%)",
        "col_obpi_spend": "OBPI 期权支出（% W0）",
        "col_obpi_part": "OBPI 风险参与率 (%)",
        "col_obpi_drag": "OBPI 相对未保险均值差 ($)",
        "col_cppi_drag": "CPPI 相对未保险均值差 ($)",
        "col_cppi_lock": "CPPI 现金锁定比例 (%)",
        "plt_cost_title": "显性保险成本随波动率严格单调上升",
        "plt_cost_x": "风险资产年化波动率 sigma (%)",
        "plt_cost_y": "期初保险成本 (%)",
        "plt_cost_unit": "BS 单位看跌期权费 P(K)/S0 (%)",
        "plt_cost_obpi": "等预算 OBPI 期权支出 (% W0)",
        "plt_cost_cur": "当前波动率 ({s:.0f}%)",
        "plt_drag_title": "不同波动率下的平均期末财富：未保险 vs OBPI vs CPPI",
        "plt_drag_y": "平均期末财富 W_T ($)",
        # Tab 4: Verification Panel
        "t4_hdr": "数值与数学基准验证面板",
        "t4_plain": (
            "本面板独立检验 Lab X 的四项核心数学要求，展示基准参考值、计算值、误差指标与通过状态。"
        ),
        "ver_pass_banner": "全部验证项目通过（{passed}/{total}）。",
        "ver_warn_banner": "共通过 {passed}/{total} 项验证，请检查下方标记条目。",
        "col_check": "验证项目",
        "col_ref": "基准参考值",
        "col_comp": "计算值",
        "col_err": "误差 / 裕度",
        "col_crit": "通过标准",
        "col_status": "状态",
        "status_pass": "通过",
        "status_fail": "未通过",
        "chk1_name": "1. 连续 GBM 路径上 CPPI 期末财富 >= 底线（离散容差内）",
        "chk1_crit": "最大破底缺口 <= {tol:.2f}（离散容差）",
        "chk2a_name": "2a. 单位保护性看跌到期恒等式：S_T + max(K - S_T, 0) == max(S_T, K)",
        "chk2b_name": "2b. 等预算 OBPI 到期恒等式：W_T == max(n* S_T, F) 且 W_T >= F",
        "chk2_crit": "最大绝对误差 <= {tol:.0e}",
        "chk3_name": "3. CPPI 敞口乘数恒等式 (E_t == m * C_t) 在每一步严格成立",
        "chk3_crit": "最大 |E_t - m*C_t| <= {tol:.0e}",
        "chk4_name": "4. 保险成本随波动率严格递增（单位看跌期权与 OBPI）",
        "chk4_ref": "严格递增（{n_steps} 步）",
        "chk4_comp": "单位最小增量={du:+.4f}, OBPI={do:+.4f}",
        "chk4_err": "10% -> 50% 波动率区间 Vega 恒正",
        "chk4_crit": "每步成本增量 > 0",
        "plt_ver_cost_title": "验证：看跌期权与 OBPI 保险成本随波动率 sigma 严格递增",
        "plt_ver_cost_y": "保险成本（每 $100）",
        "plt_ver_cppi_title": "验证：CPPI 底线保护（连续 GBM vs 跳跃压力）",
        "plt_ver_cppi_x": "期末高于底线安全垫：W_T - F ($)",
        "plt_ver_cppi_y": "概率密度",
        "plt_ver_cppi_gbm": "连续 GBM 下 CPPI（最小={mn:+.2f}）",
        "plt_ver_cppi_jmp": "跳跃压力下 CPPI（最小={mn:+.2f}）",
        # Tab 5: Guide
        "t5_hdr": "通俗原理说明与投资组合保险核心公式",
        "g1_hdr": "1. 保护性看跌期权与等预算 OBPI",
        "g1_body": (
            "持有 1 份标的资产 S_0 与 1 份行权价为 K 的欧式看跌期权，到期收益严格等于 max(S_T, K)。"
            "为了从恰好 W_0 的本金出发锁定到期底线 F，需求解唯一参与份数 n* 使 n*(S_0 + P(F/n*)) = W_0。"
        ),
        "g2_hdr": "2. 固定比例投资组合保险 (CPPI)",
        "g2_body": (
            "CPPI 跟踪贴现债券底线 F_t = F * exp(-r*(T - t))，计算安全垫 C_t = max(W_t - F_t, 0)，"
            "将 E_t = m * C_t 配置于风险资产，其余 W_t - E_t 投入无风险资产。在无跳跃的连续时间下，财富不会击穿底线。"
        ),
        "g3_hdr": "3. 跳跃行情下的缺口风险阈值",
        "g3_body": (
            "在离散再平衡间隔内，若风险资产超额跌幅在调仓前超过 -1/m，则 CPPI 财富将跌穿债券底线。"
            "更高的乘数 m 可提高牛市收益，但会缩小单步抗跌缓冲 1/m。"
        ),
        "g4_hdr": "4. Black-Scholes 看跌保费与波动率 (Vega)",
        "g4_body": (
            "由于欧式期权 Vega dP/dsigma = S_0 * sqrt(T) * phi(d_1) 严格为正，"
            "无论是固定行权价看跌期权费还是等预算 OBPI 期权支出，均随波动率单调上升。"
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
# 3. Core Black-Scholes, OBPI & CPPI Engine (Pure NumPy + stdlib math)
# =============================================================================

def bs_call_put_scalar(
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    sigma: float,
) -> tuple[float, float]:
    """Exact Black-Scholes European (call, put) prices with zero dividends."""
    disc_k = strike * math.exp(-rate * maturity)
    if maturity <= 0.0 or sigma <= 1e-12:
        call_v = max(spot - disc_k, 0.0)
        put_v = max(disc_k - spot, 0.0)
        return call_v, put_v

    vol_sqrt_t = sigma * math.sqrt(maturity)
    d1 = (math.log(max(spot, 1e-15) / max(strike, 1e-15)) + (rate + 0.5 * sigma * sigma) * maturity) / vol_sqrt_t
    d2 = d1 - vol_sqrt_t
    call_v = spot * norm_cdf_scalar(d1) - disc_k * norm_cdf_scalar(d2)
    put_v = disc_k * norm_cdf_scalar(-d2) - spot * norm_cdf_scalar(-d1)
    return max(call_v, 0.0), max(put_v, 0.0)


def bs_put_array(
    spots: np.ndarray,
    strike: float,
    tau: float,
    rate: float,
    sigma: float,
) -> np.ndarray:
    """Vectorized Black-Scholes European put price for a 1D spot array."""
    s_arr = np.asarray(spots, dtype=float)
    disc_k = strike * math.exp(-rate * tau)
    if tau <= 1e-12 or sigma <= 1e-12:
        return np.maximum(disc_k - s_arr, 0.0)

    vol_sqrt_t = sigma * math.sqrt(tau)
    d1 = (np.log(np.maximum(s_arr, 1e-15) / max(strike, 1e-15)) + (rate + 0.5 * sigma * sigma) * tau) / vol_sqrt_t
    d2 = d1 - vol_sqrt_t
    nd2 = norm_cdf_array(-d2)
    nd1 = norm_cdf_array(-d1)
    return np.maximum(disc_k * nd2 - s_arr * nd1, 0.0)


def solve_obpi_structure(
    w0: float,
    s0: float,
    floor: float,
    maturity: float,
    rate: float,
    sigma: float,
) -> dict[str, float]:
    """Solve exact budget-matched Protective Put (OBPI): n*(S0 + P(F/n)) = W0.

    At maturity: W_T = n*S_T + n*max(K* - S_T, 0) = max(n*S_T, F) >= F identically.
    """
    f0 = floor * math.exp(-rate * maturity)
    lo = 1e-9
    hi = w0 / s0

    # Put-call parity identity: n*(S0 + P(F/n)) == F*e^(-rT) + n*C(S0, F/n) (strictly increasing in n)
    for _ in range(65):
        mid = 0.5 * (lo + hi)
        k_mid = floor / mid
        c_mid, _ = bs_call_put_scalar(s0, k_mid, maturity, rate, sigma)
        cost_mid = f0 + mid * c_mid
        if cost_mid < w0:
            lo = mid
        else:
            hi = mid

    n_units = 0.5 * (lo + hi)
    k_star = floor / n_units
    _, put_star = bs_call_put_scalar(s0, k_star, maturity, rate, sigma)
    unit_put_floor = bs_call_put_scalar(s0, floor * (s0 / w0), maturity, rate, sigma)[1]

    return {
        "n_units": n_units,
        "k_star": k_star,
        "put_star": put_star,
        "equity_alloc": n_units * s0,
        "put_spend": n_units * put_star,
        "participation": (n_units * s0) / w0,
        "put_spend_pct": (n_units * put_star) / w0,
        "unit_put_at_floor": unit_put_floor,
        "budget_err": abs(n_units * (s0 + put_star) - w0),
    }


@st.cache_data(show_spinner=False)
def simulate_asset_paths(
    s0: float,
    mu: float,
    sigma: float,
    maturity: float,
    n_paths: int,
    n_steps: int,
    seed: int,
    with_jumps: bool = False,
    jump_lam: float = 0.0,
    jump_mu: float = 0.0,
    jump_sig: float = 0.0,
) -> dict[str, Any]:
    """Simulate seed-fixed GBM or Merton jump-diffusion paths (returns array of shape (steps+1, paths))."""
    rng = np.random.default_rng(int(seed))
    dt = maturity / float(n_steps)
    sqrt_dt = math.sqrt(dt)

    if with_jumps and jump_lam > 0.0:
        kappa_j = math.exp(jump_mu + 0.5 * jump_sig * jump_sig) - 1.0
        drift = (mu - jump_lam * kappa_j - 0.5 * sigma * sigma) * dt
    else:
        drift = (mu - 0.5 * sigma * sigma) * dt

    z = rng.standard_normal((n_steps, n_paths))
    log_rets = drift + sigma * sqrt_dt * z

    if with_jumps and jump_lam > 0.0:
        n_jumps = rng.poisson(jump_lam * dt, size=(n_steps, n_paths))
        z_j = rng.standard_normal((n_steps, n_paths))
        jump_term = n_jumps * jump_mu + np.sqrt(n_jumps) * jump_sig * z_j
        log_rets = log_rets + jump_term

    s_paths = np.empty((n_steps + 1, n_paths), dtype=float)
    s_paths[0] = s0
    s_paths[1:] = s0 * np.exp(np.cumsum(log_rets, axis=0))
    t_grid = np.linspace(0.0, maturity, n_steps + 1)

    return {"t_grid": t_grid, "s_paths": s_paths}


def run_cppi_on_paths(
    s_paths: np.ndarray,
    w0: float,
    floor: float,
    rate: float,
    maturity: float,
    multiplier: float,
    use_cap: bool = False,
    max_leverage: float = 1.5,
) -> dict[str, Any]:
    """Simulate CPPI across asset paths; tracks exact exposure = m * cushion verification error."""
    n_steps = s_paths.shape[0] - 1
    n_paths = s_paths.shape[1]
    dt = maturity / float(n_steps)
    rf_growth = math.exp(rate * dt)

    t_grid = np.linspace(0.0, maturity, n_steps + 1)
    bond_floor = floor * np.exp(-rate * (maturity - t_grid))

    w_cur = np.full(n_paths, w0, dtype=float)
    w_hist = np.empty((n_steps + 1, n_paths), dtype=float)
    w_hist[0] = w0

    sample_e = np.empty(n_steps, dtype=float)
    sample_c = np.empty(n_steps, dtype=float)
    max_mult_err = 0.0

    for step in range(n_steps):
        f_t = bond_floor[step]
        cushion = np.maximum(w_cur - f_t, 0.0)
        raw_exp = multiplier * cushion
        if use_cap:
            exposure = np.minimum(raw_exp, max_leverage * np.maximum(w_cur, 0.0))
        else:
            exposure = raw_exp

        step_err = float(np.max(np.abs(exposure - multiplier * cushion)))
        if step_err > max_mult_err:
            max_mult_err = step_err

        sample_c[step] = float(cushion[0])
        sample_e[step] = float(exposure[0])

        safe_alloc = w_cur - exposure
        gross_ret = s_paths[step + 1] / np.maximum(s_paths[step], 1e-15)
        w_cur = exposure * gross_ret + safe_alloc * rf_growth
        w_hist[step + 1] = w_cur

    return {
        "w_hist": w_hist,
        "w_term": w_hist[-1],
        "bond_floor": bond_floor,
        "sample_e": sample_e,
        "sample_c": sample_c,
        "max_mult_err": max_mult_err,
    }


def evaluate_obpi_on_paths(
    s_paths: np.ndarray,
    obpi: dict[str, float],
    rate: float,
    maturity: float,
    sigma: float,
) -> dict[str, Any]:
    """Evaluate budget-matched Protective Put (OBPI) terminal wealth, unit payoff, and sample path."""
    n_units = obpi["n_units"]
    k_star = obpi["k_star"]
    s_term = s_paths[-1]

    # Exact terminal components: equity + put payoff
    put_payoff = np.maximum(k_star - s_term, 0.0)
    w_term = n_units * s_term + n_units * put_payoff
    w_term_max_form = np.maximum(n_units * s_term, n_units * k_star)
    obpi_id_err = float(np.max(np.abs(w_term - w_term_max_form)))

    # Mark-to-market trajectory for sample path 0
    n_steps = s_paths.shape[0] - 1
    t_grid = np.linspace(0.0, maturity, n_steps + 1)
    s0_path = s_paths[:, 0]
    w_sample = np.empty(n_steps + 1, dtype=float)
    for idx in range(n_steps + 1):
        tau = max(maturity - t_grid[idx], 0.0)
        _, p_t = bs_call_put_scalar(float(s0_path[idx]), k_star, tau, rate, sigma)
        w_sample[idx] = n_units * (float(s0_path[idx]) + p_t)

    return {
        "w_term": w_term,
        "w_sample": w_sample,
        "obpi_id_err": obpi_id_err,
    }


def summarize_terminal_wealth(
    w_term: np.ndarray,
    w_unh_term: np.ndarray,
    w0: float,
    floor: float,
) -> dict[str, float]:
    """Compute distribution, floor-breach, shortfall, and upside-capture statistics."""
    breaches = w_term < floor - 1e-9
    shortfalls = np.maximum(floor - w_term, 0.0)
    breach_rate = float(np.mean(breaches))
    cond_sf = float(np.mean(shortfalls[breaches])) if np.any(breaches) else 0.0
    max_sf = float(np.max(shortfalls))

    # Upside capture on paths where unhedged risky asset finished above W0
    up_mask = w_unh_term > w0
    if np.any(up_mask):
        num = float(np.mean(w_term[up_mask] - w0))
        den = float(np.mean(w_unh_term[up_mask] - w0))
        upside_cap = num / max(den, 1e-12)
    else:
        upside_cap = float("nan")

    p05 = float(np.percentile(w_term, 5.0))
    tail_mask = w_term <= p05
    cvar05 = float(np.mean(w_term[tail_mask])) if np.any(tail_mask) else p05

    return {
        "mean": float(np.mean(w_term)),
        "median": float(np.median(w_term)),
        "std": float(np.std(w_term, ddof=1)),
        "min": float(np.min(w_term)),
        "p05": p05,
        "p95": float(np.percentile(w_term, 95.0)),
        "breach_rate": breach_rate,
        "cond_shortfall": cond_sf,
        "max_shortfall": max_sf,
        "cvar05": cvar05,
        "upside_cap": upside_cap,
    }


# =============================================================================
# 4. Volatility Cost Sweep & Independent Verification Suite
# =============================================================================

@st.cache_data(show_spinner=False)
def compute_vol_cost_sweep(
    w0: float,
    floor: float,
    rate: float,
    mu: float,
    maturity: float,
    multiplier: float,
    use_cap: bool,
    max_lev: float,
    n_paths: int,
    n_steps: int,
    seed: int,
) -> list[dict[str, float]]:
    """Compare explicit put cost and simulated mean drag across volatility regimes."""
    vols = [0.10, 0.15, 0.20, 0.30, 0.40, 0.50]
    rows: list[dict[str, float]] = []
    n_p_sw = min(n_paths, 1500)
    for sig in vols:
        obpi_s = solve_obpi_structure(w0, w0, floor, maturity, rate, sig)
        sim_s = simulate_asset_paths(w0, mu, sig, maturity, n_p_sw, min(n_steps, 126), int(seed))
        s_paths = sim_s["s_paths"]
        w_unh = s_paths[-1]
        w_obpi = np.maximum(obpi_s["n_units"] * s_paths[-1], floor)
        cppi_s = run_cppi_on_paths(s_paths, w0, floor, rate, maturity, multiplier, use_cap, max_lev)
        w_cppi = cppi_s["w_term"]
        # Cash-locked proxy: terminal cushion < 1% of W0
        lock_rate = float(np.mean((w_cppi - floor) < 0.01 * w0))
        rows.append(
            {
                "sigma": sig,
                "unit_put_pct": (obpi_s["unit_put_at_floor"] / w0) * 100.0,
                "obpi_spend_pct": obpi_s["put_spend_pct"] * 100.0,
                "obpi_part_pct": obpi_s["participation"] * 100.0,
                "mean_unh": float(np.mean(w_unh)),
                "mean_obpi": float(np.mean(w_obpi)),
                "mean_cppi": float(np.mean(w_cppi)),
                "obpi_drag": float(np.mean(w_unh) - np.mean(w_obpi)),
                "cppi_drag": float(np.mean(w_unh) - np.mean(w_cppi)),
                "cppi_lock_pct": lock_rate * 100.0,
            }
        )
    return rows


@st.cache_data(show_spinner=False)
def compute_gap_multiplier_sweep(
    w0: float,
    floor: float,
    rate: float,
    mu: float,
    sigma: float,
    maturity: float,
    jump_lam: float,
    jump_mu: float,
    jump_sig: float,
    n_paths: int,
    n_steps: int,
    seed: int,
) -> list[dict[str, float]]:
    """Measure CPPI floor-breach probability and mean wealth across multipliers m under jumps."""
    m_vals = [2.0, 3.0, 4.0, 5.0, 6.0, 8.0]
    sim_j = simulate_asset_paths(
        w0, mu, sigma, maturity, min(n_paths, 1500), n_steps, int(seed) + 7, True, jump_lam, jump_mu, jump_sig
    )
    rows: list[dict[str, float]] = []
    for mv in m_vals:
        res_m = run_cppi_on_paths(sim_j["s_paths"], w0, floor, rate, maturity, mv, False, 1.5)
        w_t = res_m["w_term"]
        rows.append(
            {
                "m": mv,
                "breach_pct": float(np.mean(w_t < floor - 1e-9)) * 100.0,
                "mean_w": float(np.mean(w_t)),
            }
        )
    return rows


# =============================================================================
# 5. Validation & Formatting Helpers
# =============================================================================

def validate_inputs(
    w0: float,
    floor: float,
    rate: float,
    sigma: float,
    maturity: float,
    multiplier: float,
    n_paths: int,
    n_steps: int,
    t: dict[str, str],
) -> list[str]:
    """Return localized validation errors (empty if all settings are valid)."""
    errs: list[str] = []
    if w0 <= 0.0:
        errs.append(t["val_w0_pos"])
    f0 = floor * math.exp(-rate * maturity)
    if f0 >= w0 - 1e-4:
        errs.append(t["val_floor_feas"].format(f0=f0, w0=w0))
    if sigma < 0.01:
        errs.append(t["val_sigma_pos"])
    if maturity < 0.1 or maturity > 10.0:
        errs.append(t["val_t_pos"])
    if multiplier < 1.0:
        errs.append(t["val_m_pos"])
    if n_paths < 200 or n_steps < 20:
        errs.append(t["val_sim_min"])
    return errs


def markdown_table(headers: list[str], rows: list[list[str]]) -> str:
    """Build a Markdown table without pandas."""
    h_line = "| " + " | ".join(headers) + " |"
    s_line = "| " + " | ".join(["---"] * len(headers)) + " |"
    b_lines = ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join([h_line, s_line] + b_lines)


# =============================================================================
# 6. Streamlit Application Layout
# =============================================================================

def main() -> None:
    st.set_page_config(page_title="#28 · Portfolio Insurance", layout="wide")

    # Language toggle
    lang_choice = st.sidebar.radio(
        TRANSLATIONS["en"]["lang_label"],
        options=["English", "中文"],
        horizontal=True, key="flab::w::lab28::lang",
    )
    lang = "en" if lang_choice == "English" else "zh"
    t = TRANSLATIONS[lang]

    can_plot_zh = configure_matplotlib_fonts(lang)
    pt = t if (lang == "en" or can_plot_zh) else TRANSLATIONS["en"]

    # Sidebar: Market & Floor
    st.sidebar.markdown(f"### {t['sb_mkt_hdr']}")
    w0 = st.sidebar.number_input(t["inp_w0"], min_value=10.0, max_value=10000.0, step=10.0, key="flab::w::lab28::w0")
    floor_pct = st.sidebar.slider(
        t["inp_floor_pct"], min_value=60.0, max_value=98.0, step=1.0, help=t["help_floor"], key="flab::w::lab28::floor_pct"
    )
    r_pct = st.sidebar.slider(t["inp_r"], min_value=0.0, max_value=10.0, step=0.25, key="flab::w::lab28::r_pct")
    mu_pct = st.sidebar.slider(t["inp_mu"], min_value=-5.0, max_value=20.0, step=0.5, key="flab::w::lab28::mu_pct")
    sigma_pct = st.sidebar.slider(t["inp_sigma"], min_value=5.0, max_value=60.0, step=1.0, key="flab::w::lab28::sigma_pct")
    maturity = st.sidebar.slider(t["inp_t"], min_value=0.5, max_value=5.0, step=0.25, key="flab::w::lab28::maturity")

    # Sidebar: CPPI & Jumps
    st.sidebar.markdown(f"### {t['sb_cppi_hdr']}")
    multiplier = st.sidebar.slider(
        t["inp_m"], min_value=1.0, max_value=10.0, step=0.5, help=t["help_m"], key="flab::w::lab28::multiplier"
    )
    use_cap = st.sidebar.checkbox(t["inp_cap_toggle"], help=t["help_cap"], key="flab::w::lab28::use_cap")
    max_lev = st.sidebar.slider(
        t["inp_max_lev"], min_value=0.5, max_value=3.0, step=0.25, disabled=not use_cap, key="flab::w::lab28::max_lev"
    )
    jump_lam = st.sidebar.slider(
        t["inp_jump_lam"], min_value=0.1, max_value=3.0, step=0.1, help=t["help_jump"], key="flab::w::lab28::jump_lam"
    )
    jump_mu_pct = st.sidebar.slider(t["inp_jump_mu"], min_value=-45.0, max_value=-5.0, step=1.0, key="flab::w::lab28::jump_mu_pct")
    jump_sig_pct = st.sidebar.slider(t["inp_jump_sig"], min_value=1.0, max_value=25.0, step=1.0, key="flab::w::lab28::jump_sig_pct")

    # Sidebar: Simulation
    st.sidebar.markdown(f"### {t['sb_sim_hdr']}")
    n_paths = st.sidebar.slider(t["inp_n_paths"], min_value=500, max_value=5000, step=500, key="flab::w::lab28::n_paths")
    n_steps = st.sidebar.slider(t["inp_n_steps"], min_value=52, max_value=504, step=21, key="flab::w::lab28::n_steps")
    seed = st.sidebar.number_input(
        t["inp_seed"], min_value=0, max_value=999999, step=1, help=t["help_seed"], key="flab::w::lab28::seed"
    )

    r = r_pct / 100.0
    mu = mu_pct / 100.0
    sigma = sigma_pct / 100.0
    floor = w0 * (floor_pct / 100.0)
    jump_mu = jump_mu_pct / 100.0
    jump_sig = jump_sig_pct / 100.0

    # Title
    st.title(t["app_title"])
    st.caption(t["app_subtitle"])

    # Validation
    val_errs = validate_inputs(w0, floor, r, sigma, maturity, multiplier, n_paths, n_steps, t)
    if val_errs:
        st.error(t["val_err_hdr"])
        for msg in val_errs:
            st.markdown(f"- {msg}")
        st.stop()

    # Advisories
    if use_cap:
        st.info(t["warn_cap_active"].format(cap=max_lev))
    if multiplier >= 7.0:
        st.warning(t["warn_high_m"].format(m=multiplier, thresh=100.0 / multiplier))

    # Core Computations: GBM & Jump-Diffusion
    f0_disc = floor * math.exp(-r * maturity)
    c0_init = w0 - f0_disc
    obpi = solve_obpi_structure(w0, w0, floor, maturity, r, sigma)

    sim_gbm = simulate_asset_paths(w0, mu, sigma, maturity, n_paths, n_steps, int(seed), False)
    s_gbm = sim_gbm["s_paths"]
    t_grid = sim_gbm["t_grid"]

    obpi_gbm = evaluate_obpi_on_paths(s_gbm, obpi, r, maturity, sigma)
    cppi_gbm = run_cppi_on_paths(s_gbm, w0, floor, r, maturity, multiplier, use_cap, max_lev)
    # Pure uncapped CPPI run for exact E_t = m * C_t verification audit
    cppi_gbm_pure = (
        cppi_gbm
        if not use_cap
        else run_cppi_on_paths(s_gbm, w0, floor, r, maturity, multiplier, False, max_lev)
    )

    # Unit protective put payoff check at expiry (K = floor)
    s_term_gbm = s_gbm[-1]
    unit_put_term = s_term_gbm + np.maximum(floor - s_term_gbm, 0.0)
    unit_put_ref = np.maximum(s_term_gbm, floor)
    unit_payoff_err = float(np.max(np.abs(unit_put_term - unit_put_ref)))

    # Jump-Diffusion stress paths (fixed seed derived from main seed)
    sim_jmp = simulate_asset_paths(
        w0, mu, sigma, maturity, n_paths, n_steps, int(seed) + 7, True, jump_lam, jump_mu, jump_sig
    )
    s_jmp = sim_jmp["s_paths"]
    obpi_jmp = evaluate_obpi_on_paths(s_jmp, obpi, r, maturity, sigma)
    cppi_jmp = run_cppi_on_paths(s_jmp, w0, floor, r, maturity, multiplier, use_cap, max_lev)

    # Summaries
    w_rf_term = np.full(n_paths, w0 * math.exp(r * maturity), dtype=float)
    st_gbm_unh = summarize_terminal_wealth(s_gbm[-1], s_gbm[-1], w0, floor)
    st_gbm_obpi = summarize_terminal_wealth(obpi_gbm["w_term"], s_gbm[-1], w0, floor)
    st_gbm_cppi = summarize_terminal_wealth(cppi_gbm["w_term"], s_gbm[-1], w0, floor)
    st_gbm_rf = summarize_terminal_wealth(w_rf_term, s_gbm[-1], w0, floor)

    st_jmp_unh = summarize_terminal_wealth(s_jmp[-1], s_jmp[-1], w0, floor)
    st_jmp_obpi = summarize_terminal_wealth(obpi_jmp["w_term"], s_jmp[-1], w0, floor)
    st_jmp_cppi = summarize_terminal_wealth(cppi_jmp["w_term"], s_jmp[-1], w0, floor)

    # Sweeps
    vol_sweep = compute_vol_cost_sweep(
        w0, floor, r, mu, maturity, multiplier, use_cap, max_lev, n_paths, n_steps, int(seed)
    )
    gap_sweep = compute_gap_multiplier_sweep(
        w0, floor, r, mu, sigma, maturity, jump_lam, jump_mu, jump_sig, n_paths, n_steps, int(seed)
    )

    # Top KPI Strip
    k1, k2, k3, k4 = st.columns(4)
    k1.metric(
        t["kpi_floor"],
        f"${floor:.2f} ({floor_pct:.0f}%)",
        t["kpi_floor_delta"].format(f0=f0_disc, c0=c0_init),
    )
    k2.metric(
        t["kpi_obpi_cost"],
        f"{obpi['put_spend_pct'] * 100.0:.2f}% (${obpi['put_spend']:.2f})",
        t["kpi_obpi_delta"].format(part=obpi["participation"] * 100.0),
    )
    k3.metric(
        t["kpi_gbm_breach"],
        f"{st_gbm_cppi['breach_rate'] * 100.0:.2f}% / {st_gbm_obpi['breach_rate'] * 100.0:.2f}%",
        t["kpi_gbm_delta"].format(min_w=st_gbm_cppi["min"]),
    )
    k4.metric(
        t["kpi_jmp_breach"],
        f"{st_jmp_cppi['breach_rate'] * 100.0:.1f}% / {st_jmp_obpi['breach_rate'] * 100.0:.1f}%",
        t["kpi_jmp_delta"].format(thr=100.0 / multiplier),
    )

    # Tabs
    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        [t["tab_gbm"], t["tab_jump"], t["tab_cost"], t["tab_verify"], t["tab_guide"]]
    )

    # -------------------------------------------------------------------------
    # TAB 1: Protective Put vs CPPI on Continuous GBM Paths
    # -------------------------------------------------------------------------
    with tab1:
        st.subheader(t["t1_hdr"])
        with st.expander(t["t1_plain_hdr"], expanded=True):
            st.write(t["t1_plain_body"])
            st.latex(
                r"W_T^{\mathrm{OBPI}} = n^*\!\left(S_T + \max(K^* - S_T, 0)\right) = \max(n^* S_T, F), \qquad "
                r"E_t^{\mathrm{CPPI}} = m\,\max(W_t - F e^{-r(T - t)}, 0)"
            )

        st.markdown(f"#### {t['t1_tbl_hdr'].format(seed=int(seed), paths=n_paths, steps=n_steps)}")

        def _fmt_gbm_row(name: str, sdict: dict[str, float]) -> list[str]:
            up_s = f"{sdict['upside_cap'] * 100.0:.1f}%" if math.isfinite(sdict["upside_cap"]) else "—"
            return [
                name,
                f"${sdict['mean']:.2f}",
                f"${sdict['median']:.2f}",
                f"${sdict['std']:.2f}",
                f"${sdict['min']:.2f}",
                f"${sdict['p05']:.2f}",
                f"${sdict['p95']:.2f}",
                f"{sdict['breach_rate'] * 100.0:.2f}%",
                up_s,
            ]

        gbm_rows = [
            _fmt_gbm_row(t["strat_unh"], st_gbm_unh),
            _fmt_gbm_row(t["strat_obpi"], st_gbm_obpi),
            _fmt_gbm_row(t["strat_cppi"], st_gbm_cppi),
            _fmt_gbm_row(t["strat_rf"], st_gbm_rf),
        ]
        st.markdown(
            markdown_table(
                [
                    t["col_strat"],
                    t["col_mean_w"],
                    t["col_med_w"],
                    t["col_std_w"],
                    t["col_min_w"],
                    t["col_p05_w"],
                    t["col_p95_w"],
                    t["col_breach"],
                    t["col_upside"],
                ],
                gbm_rows,
            )
        )

        col_g1, col_g2 = st.columns(2)
        with col_g1:
            fig1, ax1 = plt.subplots(figsize=(6.2, 4.0))
            idx_sub = np.arange(min(600, n_paths))
            ax1.scatter(
                s_gbm[-1, idx_sub],
                cppi_gbm["w_term"][idx_sub],
                s=11,
                alpha=0.40,
                color="#ff7f0e",
                label=pt["strat_cppi"],
            )
            s_sort = np.sort(s_gbm[-1])
            ax1.plot(
                s_sort,
                np.maximum(obpi["n_units"] * s_sort, floor),
                color="#1f77b4",
                lw=2.2,
                label=pt["strat_obpi"],
            )
            ax1.plot(s_sort, s_sort, color="#7f7f7f", ls=":", lw=1.3, label=pt["strat_unh"])
            ax1.axhline(
                floor, color="#d62728", ls="--", lw=1.4, label=pt["plt_payoff_floor"].format(f=floor)
            )
            ax1.set_title(pt["plt_payoff_title"])
            ax1.set_xlabel(pt["plt_payoff_x"])
            ax1.set_ylabel(pt["plt_payoff_y"])
            ax1.grid(alpha=0.25)
            ax1.legend(fontsize=8.0)
            fig1.tight_layout()
            st.pyplot(fig1)
            plt.close(fig1)

        with col_g2:
            fig2, ax2 = plt.subplots(figsize=(6.2, 4.0))
            lo_h = min(float(np.percentile(s_gbm[-1], 1.0)), floor * 0.92)
            hi_h = float(np.percentile(s_gbm[-1], 99.0))
            bins_h = np.linspace(lo_h, hi_h, 42)
            ax2.hist(s_gbm[-1], bins=bins_h, density=True, alpha=0.30, color="#7f7f7f", label=pt["strat_unh"])
            ax2.hist(
                obpi_gbm["w_term"], bins=bins_h, density=True, alpha=0.45, color="#1f77b4", label=pt["strat_obpi"]
            )
            ax2.hist(
                cppi_gbm["w_term"], bins=bins_h, density=True, alpha=0.45, color="#ff7f0e", label=pt["strat_cppi"]
            )
            ax2.axvline(floor, color="#d62728", ls="--", lw=1.6, label=pt["plt_payoff_floor"].format(f=floor))
            ax2.set_title(pt["plt_hist_title"])
            ax2.set_xlabel(pt["plt_hist_x"])
            ax2.set_ylabel(pt["plt_hist_y"])
            ax2.grid(alpha=0.25)
            ax2.legend(fontsize=8.0)
            fig2.tight_layout()
            st.pyplot(fig2)
            plt.close(fig2)

        col_g3, col_g4 = st.columns(2)
        with col_g3:
            fig3, ax3 = plt.subplots(figsize=(6.2, 3.7))
            ax3.plot(t_grid, s_gbm[:, 0], color="#7f7f7f", lw=1.3, alpha=0.8, label=pt["strat_unh"])
            ax3.plot(t_grid, obpi_gbm["w_sample"], color="#1f77b4", lw=1.9, label=pt["strat_obpi"])
            ax3.plot(t_grid, cppi_gbm["w_hist"][:, 0], color="#ff7f0e", lw=1.9, label=pt["strat_cppi"])
            ax3.plot(t_grid, cppi_gbm["bond_floor"], color="#d62728", ls="--", lw=1.4, label=pt["plt_path_fl"])
            ax3.set_title(pt["plt_path_title"].format(seed=int(seed)))
            ax3.set_xlabel(pt["plt_path_x"])
            ax3.set_ylabel(pt["plt_path_y"])
            ax3.grid(alpha=0.25)
            ax3.legend(fontsize=8.0)
            fig3.tight_layout()
            st.pyplot(fig3)
            plt.close(fig3)

        with col_g4:
            fig4, ax4 = plt.subplots(figsize=(6.2, 3.7))
            t_step = t_grid[:-1]
            ax4.plot(t_step, cppi_gbm["sample_e"], color="#1f77b4", lw=2.0, label=pt["plt_exp_e"])
            ax4.plot(
                t_step,
                multiplier * cppi_gbm["sample_c"],
                color="#d62728",
                ls="--",
                lw=1.5,
                label=pt["plt_exp_mc"],
            )
            ax4.plot(t_step, cppi_gbm["sample_c"], color="#2ca02c", ls=":", lw=1.6, label=pt["plt_exp_c"])
            ax4.set_title(pt["plt_exp_title"])
            ax4.set_xlabel(pt["plt_path_x"])
            ax4.set_ylabel(pt["plt_exp_y"])
            ax4.grid(alpha=0.25)
            ax4.legend(fontsize=8.0)
            fig4.tight_layout()
            st.pyplot(fig4)
            plt.close(fig4)

    # -------------------------------------------------------------------------
    # TAB 2: Floor Protection & Jump Gap Risk
    # -------------------------------------------------------------------------
    with tab2:
        st.subheader(t["t2_hdr"])
        with st.expander(t["t2_plain_hdr"], expanded=True):
            st.write(t["t2_plain_body"].format(m=multiplier, thr=100.0 / multiplier))
            st.latex(
                r"\text{Single-Step CPPI Breach Condition: } \frac{S_{t+\Delta t}}{S_t} - e^{r\Delta t} < -\frac{1}{m}"
            )

        st.markdown(
            f"#### {t['t2_tbl_hdr'].format(lam=jump_lam, muj=jump_mu_pct, sigj=jump_sig_pct)}"
        )

        def _fmt_jmp_row(name: str, sdict: dict[str, float]) -> list[str]:
            return [
                name,
                f"${sdict['mean']:.2f}",
                f"${sdict['min']:.2f}",
                f"${sdict['cvar05']:.2f}",
                f"**{sdict['breach_rate'] * 100.0:.2f}%**",
                f"${sdict['cond_shortfall']:.2f}",
                f"${sdict['max_shortfall']:.2f}",
            ]

        jmp_rows = [
            _fmt_jmp_row(t["strat_unh"], st_jmp_unh),
            _fmt_jmp_row(t["strat_obpi"], st_jmp_obpi),
            _fmt_jmp_row(t["strat_cppi"], st_jmp_cppi),
        ]
        st.markdown(
            markdown_table(
                [
                    t["col_strat"],
                    t["col_mean_w"],
                    t["col_min_w"],
                    t["col_cvar05"],
                    t["col_breach_pct"],
                    t["col_cond_sf"],
                    t["col_max_sf"],
                ],
                jmp_rows,
            )
        )

        col_j1, col_j2 = st.columns(2)
        with col_j1:
            fig_j1, ax_j1 = plt.subplots(figsize=(6.2, 4.0))
            w_cj = cppi_jmp["w_term"]
            s_tj = s_jmp[-1]
            br_mask = w_cj < floor - 1e-9
            safe_mask = ~br_mask

            idx_safe = np.where(safe_mask)[0][:500]
            idx_br = np.where(br_mask)[0][:500]
            ax_j1.scatter(s_tj[idx_safe], w_cj[idx_safe], s=12, alpha=0.40, color="#2ca02c", label=pt["plt_jmp_safe"])
            if len(idx_br) > 0:
                ax_j1.scatter(s_tj[idx_br], w_cj[idx_br], s=18, alpha=0.75, color="#d62728", label=pt["plt_jmp_breach"])
            sj_sort = np.sort(s_tj)
            ax_j1.plot(
                sj_sort,
                np.maximum(obpi["n_units"] * sj_sort, floor),
                color="#1f77b4",
                lw=2.2,
                label=pt["plt_jmp_put"],
            )
            ax_j1.axhline(floor, color="#333333", ls="--", lw=1.3, label=pt["plt_payoff_floor"].format(f=floor))
            ax_j1.set_title(pt["plt_jmp_scat_title"])
            ax_j1.set_xlabel(pt["plt_payoff_x"])
            ax_j1.set_ylabel(pt["plt_payoff_y"])
            ax_j1.grid(alpha=0.25)
            ax_j1.legend(fontsize=7.8)
            fig_j1.tight_layout()
            st.pyplot(fig_j1)
            plt.close(fig_j1)

        with col_j2:
            fig_j2, ax_j2a = plt.subplots(figsize=(6.2, 4.0))
            ms = [row["m"] for row in gap_sweep]
            brs = [row["breach_pct"] for row in gap_sweep]
            mws = [row["mean_w"] for row in gap_sweep]
            ax_j2a.plot(ms, brs, marker="o", lw=2.2, color="#d62728", label=pt["plt_gap_m_br"])
            ax_j2a.axvline(multiplier, color="#555555", ls=":", lw=1.3, label=pt["plt_gap_m_cur"].format(m=multiplier))
            ax_j2a.set_xlabel(pt["plt_gap_m_x"])
            ax_j2a.set_ylabel(pt["plt_gap_m_y1"], color="#d62728")
            ax_j2a.tick_params(axis="y", labelcolor="#d62728")
            ax_j2a.grid(alpha=0.25)

            ax_j2b = ax_j2a.twinx()
            ax_j2b.plot(ms, mws, marker="s", ls="--", lw=1.9, color="#1f77b4", label=pt["plt_gap_m_mw"])
            ax_j2b.set_ylabel(pt["plt_gap_m_y2"], color="#1f77b4")
            ax_j2b.tick_params(axis="y", labelcolor="#1f77b4")

            l1, lb1 = ax_j2a.get_legend_handles_labels()
            l2, lb2 = ax_j2b.get_legend_handles_labels()
            ax_j2a.legend(l1 + l2, lb1 + lb2, fontsize=7.8, loc="upper left")
            ax_j2a.set_title(pt["plt_gap_m_title"])
            fig_j2.tight_layout()
            st.pyplot(fig_j2)
            plt.close(fig_j2)

        # Worst-case CPPI jump path vs Protective Put
        worst_idx = int(np.argmin(cppi_jmp["w_term"]))
        s_worst = s_jmp[:, worst_idx]
        w_cppi_worst = cppi_jmp["w_hist"][:, worst_idx]
        w_obpi_worst = np.empty(n_steps + 1, dtype=float)
        for idx_t in range(n_steps + 1):
            tau = max(maturity - t_grid[idx_t], 0.0)
            _, p_w = bs_call_put_scalar(float(s_worst[idx_t]), obpi["k_star"], tau, r, sigma)
            w_obpi_worst[idx_t] = obpi["n_units"] * (float(s_worst[idx_t]) + p_w)

        fig_jw, ax_jw = plt.subplots(figsize=(9.5, 3.4))
        ax_jw.plot(t_grid, s_worst, color="#7f7f7f", lw=1.3, alpha=0.8, label=pt["strat_unh"])
        ax_jw.plot(t_grid, w_obpi_worst, color="#1f77b4", lw=2.0, label=pt["strat_obpi"])
        ax_jw.plot(t_grid, w_cppi_worst, color="#d62728", lw=2.0, label=pt["strat_cppi"])
        ax_jw.plot(t_grid, cppi_jmp["bond_floor"], color="#2ca02c", ls="--", lw=1.5, label=pt["plt_path_fl"])
        ax_jw.set_title(pt["plt_worst_title"])
        ax_jw.set_xlabel(pt["plt_path_x"])
        ax_jw.set_ylabel(pt["plt_worst_y"])
        ax_jw.grid(alpha=0.25)
        ax_jw.legend(fontsize=8.3, ncol=2)
        fig_jw.tight_layout()
        st.pyplot(fig_jw)
        plt.close(fig_jw)

    # -------------------------------------------------------------------------
    # TAB 3: Cost of Insurance Across Volatilities
    # -------------------------------------------------------------------------
    with tab3:
        st.subheader(t["t3_hdr"])
        with st.expander(t["t3_plain_hdr"], expanded=True):
            st.write(t["t3_plain_body"])
            st.latex(
                r"\frac{\partial P_{\mathrm{BS}}}{\partial \sigma} = S_0\sqrt{T}\,\phi(d_1) > 0, \qquad "
                r"\text{OBPI Put Spend} = W_0 - n^*(\sigma)S_0 \;\uparrow\;\text{with }\sigma"
            )

        st.markdown(f"#### {t['t3_tbl_hdr'].format(fpct=floor_pct)}")
        vol_tbl_rows = [
            [
                f"{row['sigma'] * 100.0:.0f}%",
                f"{row['unit_put_pct']:.2f}%",
                f"**{row['obpi_spend_pct']:.2f}%**",
                f"{row['obpi_part_pct']:.2f}%",
                f"${row['obpi_drag']:+.2f}",
                f"${row['cppi_drag']:+.2f}",
                f"{row['cppi_lock_pct']:.1f}%",
            ]
            for row in vol_sweep
        ]
        st.markdown(
            markdown_table(
                [
                    t["col_vol"],
                    t["col_bs_put"],
                    t["col_obpi_spend"],
                    t["col_obpi_part"],
                    t["col_obpi_drag"],
                    t["col_cppi_drag"],
                    t["col_cppi_lock"],
                ],
                vol_tbl_rows,
            )
        )

        col_c1, col_c2 = st.columns(2)
        vs_x = [row["sigma"] * 100.0 for row in vol_sweep]

        with col_c1:
            fig_c1, ax_c1 = plt.subplots(figsize=(6.2, 4.0))
            ax_c1.plot(
                vs_x,
                [row["unit_put_pct"] for row in vol_sweep],
                marker="o",
                lw=2.1,
                color="#1f77b4",
                label=pt["plt_cost_unit"],
            )
            ax_c1.plot(
                vs_x,
                [row["obpi_spend_pct"] for row in vol_sweep],
                marker="s",
                ls="--",
                lw=2.1,
                color="#d62728",
                label=pt["plt_cost_obpi"],
            )
            ax_c1.axvline(
                sigma_pct, color="#2ca02c", ls=":", lw=1.5, label=pt["plt_cost_cur"].format(s=sigma_pct)
            )
            ax_c1.set_title(pt["plt_cost_title"])
            ax_c1.set_xlabel(pt["plt_cost_x"])
            ax_c1.set_ylabel(pt["plt_cost_y"])
            ax_c1.grid(alpha=0.25)
            ax_c1.legend(fontsize=8.0)
            fig_c1.tight_layout()
            st.pyplot(fig_c1)
            plt.close(fig_c1)

        with col_c2:
            fig_c2, ax_c2 = plt.subplots(figsize=(6.2, 4.0))
            ax_c2.plot(
                vs_x, [row["mean_unh"] for row in vol_sweep], marker="^", lw=1.8, color="#7f7f7f", label=pt["strat_unh"]
            )
            ax_c2.plot(
                vs_x, [row["mean_obpi"] for row in vol_sweep], marker="o", lw=2.1, color="#1f77b4", label=pt["strat_obpi"]
            )
            ax_c2.plot(
                vs_x, [row["mean_cppi"] for row in vol_sweep], marker="s", lw=2.1, color="#ff7f0e", label=pt["strat_cppi"]
            )
            ax_c2.axhline(floor, color="#d62728", ls="--", lw=1.2, label=pt["plt_payoff_floor"].format(f=floor))
            ax_c2.set_title(pt["plt_drag_title"])
            ax_c2.set_xlabel(pt["plt_cost_x"])
            ax_c2.set_ylabel(pt["plt_drag_y"])
            ax_c2.grid(alpha=0.25)
            ax_c2.legend(fontsize=8.0)
            fig_c2.tight_layout()
            st.pyplot(fig_c2)
            plt.close(fig_c2)

    # -------------------------------------------------------------------------
    # TAB 4: Verification Panel
    # -------------------------------------------------------------------------
    with tab4:
        st.subheader(t["t4_hdr"])
        st.write(t["t4_plain"])

        # Round 4 uniform summary panel: slot reserved at the top of this tab,
        # filled at the end once every detailed check below has been computed.
        verification_panel_slot = st.empty()

        tol_disc = 0.002 * floor  # 0.2% discretization tolerance for continuous GBM CPPI
        tol_id = 1e-10

        pure_min_w = float(np.min(cppi_gbm_pure["w_term"]))
        pure_max_sf = max(0.0, floor - pure_min_w)
        chk1_ok = pure_max_sf <= tol_disc

        chk2a_ok = unit_payoff_err <= tol_id
        obpi_min_w = float(np.min(obpi_gbm["w_term"]))
        chk2b_ok = (obpi_gbm["obpi_id_err"] <= tol_id) and (obpi_min_w >= floor - tol_id)

        chk3_ok = cppi_gbm_pure["max_mult_err"] <= tol_id

        unit_costs = [row["unit_put_pct"] for row in vol_sweep]
        obpi_costs = [row["obpi_spend_pct"] for row in vol_sweep]
        d_unit = [unit_costs[i + 1] - unit_costs[i] for i in range(len(unit_costs) - 1)]
        d_obpi = [obpi_costs[i + 1] - obpi_costs[i] for i in range(len(obpi_costs) - 1)]
        chk4_ok = all(d > 0.0 for d in d_unit) and all(d > 0.0 for d in d_obpi)

        checks_all = [chk1_ok, chk2a_ok, chk2b_ok, chk3_ok, chk4_ok]
        n_pass = sum(checks_all)
        n_tot = len(checks_all)
        if n_pass == n_tot:
            st.success(t["ver_pass_banner"].format(passed=n_pass, total=n_tot))
        else:
            st.warning(t["ver_warn_banner"].format(passed=n_pass, total=n_tot))

        def badge(ok: bool) -> str:
            return f"**{t['status_pass']}**" if ok else f"**{t['status_fail']}**"

        ver_rows = [
            [
                t["chk1_name"],
                f">= ${floor:.4f}",
                f"Min W_T = ${pure_min_w:.4f}",
                f"Max shortfall = ${pure_max_sf:.2e}",
                t["chk1_crit"].format(tol=tol_disc),
                badge(chk1_ok),
            ],
            [
                t["chk2a_name"],
                "max(S_T, K) exact",
                f"Max diff = {unit_payoff_err:.2e}",
                f"{unit_payoff_err:.2e}",
                t["chk2_crit"].format(tol=tol_id),
                badge(chk2a_ok),
            ],
            [
                t["chk2b_name"],
                f"max(n*S_T, F) >= ${floor:.2f}",
                f"Min W_T = ${obpi_min_w:.4f}",
                f"ID err = {obpi_gbm['obpi_id_err']:.2e}",
                t["chk2_crit"].format(tol=tol_id),
                badge(chk2b_ok),
            ],
            [
                t["chk3_name"],
                f"E_t == {multiplier:.1f} * C_t",
                f"Max |E - mC| = {cppi_gbm_pure['max_mult_err']:.2e}",
                f"{cppi_gbm_pure['max_mult_err']:.2e}",
                t["chk3_crit"].format(tol=tol_id),
                badge(chk3_ok),
            ],
            [
                t["chk4_name"],
                t["chk4_ref"].format(n_steps=len(d_unit)),
                t["chk4_comp"].format(du=min(d_unit), do=min(d_obpi)),
                t["chk4_err"],
                t["chk4_crit"],
                badge(chk4_ok),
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
            ax_v1.plot(vs_x, unit_costs, marker="o", lw=2.2, color="#1f77b4", label=pt["plt_cost_unit"])
            ax_v1.plot(vs_x, obpi_costs, marker="s", ls="--", lw=2.2, color="#d62728", label=pt["plt_cost_obpi"])
            ax_v1.set_title(pt["plt_ver_cost_title"])
            ax_v1.set_xlabel(pt["plt_cost_x"])
            ax_v1.set_ylabel(pt["plt_ver_cost_y"])
            ax_v1.grid(alpha=0.25)
            ax_v1.legend(fontsize=8.2)
            fig_v1.tight_layout()
            st.pyplot(fig_v1)
            plt.close(fig_v1)

        with col_v2:
            fig_v2, ax_v2 = plt.subplots(figsize=(6.2, 3.8))
            cush_gbm = cppi_gbm_pure["w_term"] - floor
            cush_jmp = cppi_jmp["w_term"] - floor
            lo_v = min(float(np.percentile(cush_jmp, 0.5)), -2.0)
            hi_v = float(np.percentile(cush_gbm, 98.0))
            bins_v = np.linspace(lo_v, hi_v, 42)
            ax_v2.hist(
                cush_gbm,
                bins=bins_v,
                density=True,
                alpha=0.50,
                color="#2ca02c",
                label=pt["plt_ver_cppi_gbm"].format(mn=float(np.min(cush_gbm))),
            )
            ax_v2.hist(
                cush_jmp,
                bins=bins_v,
                density=True,
                alpha=0.45,
                color="#d62728",
                label=pt["plt_ver_cppi_jmp"].format(mn=float(np.min(cush_jmp))),
            )
            ax_v2.axvline(0.0, color="black", ls="--", lw=1.6)
            ax_v2.set_title(pt["plt_ver_cppi_title"])
            ax_v2.set_xlabel(pt["plt_ver_cppi_x"])
            ax_v2.set_ylabel(pt["plt_ver_cppi_y"])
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
                        name_en="CPPI terminal wealth \u2265 floor on GBM paths",
                        name_zh="GBM \u8def\u5f84\u4e0b CPPI \u671f\u672b\u8d22\u5bcc\u4e0d\u4f4e\u4e8e\u4fdd\u672c\u5e95\u7ebf",
                        passed=bool(chk1_ok),
                        expected=f">= {floor:.2f}",
                        actual=float(pure_min_w),
                        tolerance=f"shortfall <= {tol_disc:.4f} (0.2% of floor)",
                        detail_en=f"max shortfall {pure_max_sf:.2e} (min terminal wealth shown)",
                        detail_zh=f"\u6700\u5927\u7f3a\u53e3 {pure_max_sf:.2e}\uff08\u663e\u793a\u671f\u672b\u8d22\u5bcc\u6700\u5c0f\u503c\uff09",
                    ),
                    VerificationCheck(
                        name_en="Protective-put & OBPI payoff identities exact",
                        name_zh="\u4fdd\u62a4\u6027\u770b\u8dcc\u4e0e OBPI \u5230\u671f\u6536\u76ca\u6052\u7b49\u5f0f\u7cbe\u786e\u6210\u7acb",
                        passed=bool(chk2a_ok and chk2b_ok),
                        expected=0.0,
                        actual=float(max(unit_payoff_err, obpi_gbm["obpi_id_err"])),
                        tolerance=tol_id,
                        detail_en=(
                            f"unit put err {unit_payoff_err:.2e}; OBPI identity err "
                            f"{obpi_gbm['obpi_id_err']:.2e}, OBPI min W_T "
                            f"{obpi_min_w:.4f} vs floor {floor:.2f}"
                        ),
                        detail_zh=(
                            f"\u5355\u4f4d\u770b\u8dcc\u8bef\u5dee {unit_payoff_err:.2e}\uff1bOBPI \u6052\u7b49\u5f0f\u8bef\u5dee "
                            f"{obpi_gbm['obpi_id_err']:.2e}\uff0cOBPI \u671f\u672b\u8d22\u5bcc\u6700\u5c0f\u503c "
                            f"{obpi_min_w:.4f} vs \u5e95\u7ebf {floor:.2f}"
                        ),
                    ),
                    VerificationCheck(
                        name_en="CPPI multiplier / cushion identity exact",
                        name_zh="CPPI \u4e58\u6570\u4e0e\u7f13\u51b2\u57ab\u6052\u7b49\u5f0f\u7cbe\u786e\u6210\u7acb",
                        passed=bool(chk3_ok),
                        expected=0.0,
                        actual=float(cppi_gbm_pure["max_mult_err"]),
                        tolerance=tol_id,
                        detail_en=f"max |E_t - {multiplier:.1f} * C_t| over all steps shown",
                        detail_zh=f"\u663e\u793a\u5168\u90e8\u6b65\u9aa4 max |E_t - {multiplier:.1f} * C_t|",
                    ),
                    VerificationCheck(
                        name_en="Insurance cost strictly increases with volatility",
                        name_zh="\u4fdd\u9669\u6210\u672c\u968f\u6ce2\u52a8\u7387\u4e25\u683c\u9012\u589e",
                        passed=bool(chk4_ok),
                        expected="strictly increasing (unit put & OBPI)",
                        actual=f"min step {min(min(d_unit), min(d_obpi)):+.2e}",
                        tolerance="every step > 0",
                        detail_en=(
                            f"min unit-put step {min(d_unit):+.2e}; min OBPI step "
                            f"{min(d_obpi):+.2e} over {len(d_unit)} vol steps"
                        ),
                        detail_zh=(
                            f"\u5355\u4f4d\u770b\u8dcc\u6700\u5c0f\u6b65\u8fdb {min(d_unit):+.2e}\uff1bOBPI \u6700\u5c0f\u6b65\u8fdb "
                            f"{min(d_obpi):+.2e}\uff08{len(d_unit)} \u4e2a\u6ce2\u52a8\u7387\u6b65\u9aa4\uff09"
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
            r"W_T^{\mathrm{unit}} = S_T + \max(K - S_T, 0) = \max(S_T, K), \qquad "
            r"n^*\!\left(S_0 + P_{\mathrm{BS}}(S_0, F/n^*, T, r, \sigma)\right) = W_0"
        )

        st.markdown(f"#### {t['g2_hdr']}")
        st.write(t["g2_body"])
        st.latex(
            r"F_t = F\,e^{-r(T - t)}, \qquad C_t = \max(W_t - F_t, 0), \qquad "
            r"E_t = m\,C_t, \qquad B_t = W_t - E_t"
        )

        st.markdown(f"#### {t['g3_hdr']}")
        st.write(t["g3_body"])
        st.latex(
            r"W_{t+\Delta t} - F_{t+\Delta t} = C_t\left[e^{r\Delta t} + m\left(\frac{S_{t+\Delta t}}{S_t} - e^{r\Delta t}\right)\right] "
            r"< 0 \iff \frac{S_{t+\Delta t}}{S_t} - e^{r\Delta t} < -\frac{1}{m}"
        )

        st.markdown(f"#### {t['g4_hdr']}")
        st.write(t["g4_body"])
        st.latex(
            r"P_{\mathrm{BS}}(S_0, K, T, r, \sigma) = K e^{-rT}\Phi(-d_2) - S_0\Phi(-d_1), \qquad "
            r"\mathcal{V} = \frac{\partial P_{\mathrm{BS}}}{\partial \sigma} = S_0\sqrt{T}\,\phi(d_1) > 0"
        )


if __name__ == "__main__":
    run_with_state_persistence(main, "lab28", PERSISTED_PARAMS)
