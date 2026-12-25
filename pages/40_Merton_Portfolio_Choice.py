from __future__ import annotations

import math
import sys
from pathlib import Path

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
    'flab::w::lab40::lang': "en",
    'flab::w::lab40::mu_pct': 8.0,
    'flab::w::lab40::r_pct': 3.0,
    'flab::w::lab40::sigma_pct': 20.0,
    'flab::w::lab40::gamma': 3.0,
    'flab::w::lab40::rho_pct': 4.0,
    'flab::w::lab40::w0': 100.0,
    'flab::w::lab40::horizon': 20,
    'flab::w::lab40::n_paths': 10000,
    'flab::w::lab40::log_scale': False,
}

# =============================================================================
# Configuration & Constants
# =============================================================================

SEED = 42
STEPS_PER_YEAR = 12
GAMMA_LOG_EPS = 1e-8
GAMMA_LIMIT_DELTA = 1e-6

POLICY_KEYS = ("optimal", "all_stock", "balanced_60_40", "all_cash")

POLICY_COLORS = {
    "optimal": "#0f766e",
    "all_stock": "#dc2626",
    "balanced_60_40": "#2563eb",
    "all_cash": "#6b7280",
}


# =============================================================================
# Bilingual Dictionary (English & Chinese)
# =============================================================================

TEXTS = {
    "en": {
        "app_title": "#40 · Merton Portfolio Choice",
        "app_subtitle": (
            "Explore Merton's continuous-time optimal consumption-investment problem under CRRA utility, "
            "simulate wealth and consumption paths (seed 42), and benchmark against All-Stock, 60/40, and All-Cash."
        ),
        "lang_label": "Language / 语言",
        "sidebar_header": "Model Parameters",
        "mu_label": "Risky Asset Expected Return mu (%)",
        "mu_help": "Annual expected drift of the geometric Brownian motion (GBM) risky asset.",
        "r_label": "Risk-Free Rate r (%)",
        "r_help": "Annual continuously compounded return on the risk-free bond/cash account.",
        "sigma_label": "Risky Asset Volatility sigma (%)",
        "sigma_help": "Annualized standard deviation of the risky asset return.",
        "gamma_label": "Relative Risk Aversion gamma",
        "gamma_help": (
            "CRRA curvature parameter. gamma = 1 corresponds to log utility (myopic Kelly weight); "
            "higher gamma means stronger risk aversion and lower risky allocation."
        ),
        "rho_label": "Subjective Discount Rate rho (%)",
        "rho_help": "Investor impatience rate for discounting future utility of consumption.",
        "w0_label": "Initial Wealth W0 ($k)",
        "w0_help": "Starting portfolio wealth in thousands of dollars.",
        "horizon_label": "Investment Horizon T (Years)",
        "horizon_help": "Simulation horizon in years (simulated on a monthly grid with exact GBM steps).",
        "n_paths_label": "Monte Carlo Paths",
        "n_paths_help": "Number of simulated Brownian paths using fixed seed 42 and common random numbers.",
        "seed_badge": "Deterministic RNG Seed: 42 (pure NumPy + math, no SciPy/pandas)",
        "val_sigma_error": "Risky asset volatility (sigma) must be strictly positive.",
        "val_gamma_error": "Relative risk aversion (gamma) must be strictly positive.",
        "val_rho_error": "Subjective discount rate (rho) must be strictly positive.",
        "val_w0_error": "Initial wealth (W0) must be strictly positive.",
        "val_horizon_error": "Investment horizon (T) must be at least 1 year.",
        "val_transversality_error": (
            "Transversality condition violated: optimal consumption rate kappa* = {kappa:.4%} <= 0. "
            "With gamma < 1, high expected growth can make infinite-horizon utility diverge. "
            "Increase gamma or rho (or lower the Sharpe ratio) so kappa* > 0."
        ),
        "val_nonpos_erp_warn": (
            "Heads-up: equity risk premium (mu - r = {erp:.2%}) is non-positive, so Merton's optimal "
            "risky weight is {pi:.1%} (zero or short exposure)."
        ),
        "val_leverage_info": (
            "Note: optimal risky weight pi* = {pi:.1%} exceeds 100%, implying continuous leveraged borrowing "
            "at the risk-free rate r = {r:.2%}."
        ),
        "kpi_pi_star": "Optimal Risky Weight (pi*)",
        "kpi_kappa_star": "Optimal Consumption (kappa*)",
        "kpi_sharpe": "Sharpe Ratio (mu - r)/sigma",
        "kpi_g_exact": "Analytic Log Growth (g*)",
        "kpi_ce_exact": "Analytic CE Growth (g_CE*)",
        "kpi_kelly": "Kelly Limit (gamma -> 1)",
        "tab_wealth": "Wealth & Policies",
        "tab_dist": "Distributions & Consumption",
        "tab_gamma": "Risk Aversion & Kelly",
        "tab_formulas": "Formulas & Sensitivity",
        "tab_verify": "Verification Panel",
        "policy_optimal": "Optimal Merton ({pi:.1%})",
        "policy_all_stock": "All-Stock (100/0)",
        "policy_balanced_60_40": "Balanced (60/40)",
        "policy_all_cash": "All-Cash (0/100)",
        "overview_explainer_title": "How Merton's Model Works (Plain-Language Guide)",
        "overview_explainer_body": (
            "1. **Constant Optimal Risky Share**: Under CRRA utility and GBM returns, the investor always holds "
            "a constant fraction `pi* = (mu - r) / (gamma * sigma^2)` in the risky asset and `1 - pi*` in cash, "
            "rebalancing continuously.\n"
            "2. **Proportional Consumption**: The investor consumes a constant fraction `kappa*` of current wealth "
            "each year: `c_t = kappa* * W_t`, where `kappa* = rho/gamma + (1 - 1/gamma) * (r + (mu-r)^2 / (2*gamma*sigma^2))`.\n"
            "3. **Why Certainty-Equivalent (CE) Growth Matters**: A riskier portfolio like All-Stock can have a higher "
            "*average* wealth yet leave a risk-averse investor worse off because crashes hurt disproportionately more "
            "than booms help. **CE Growth** converts uncertain terminal wealth into the risk-free compound growth rate "
            "that gives the exact same CRRA utility: `g_CE(pi) = r + pi*(mu - r) - kappa* - 0.5*gamma*pi^2*sigma^2`.\n"
            "4. **Fair Benchmark**: All four policies share the same proportional consumption rule `kappa*` and the "
            "exact same Brownian shocks (common random numbers, seed 42), isolating portfolio-choice efficiency."
        ),
        "log_scale_toggle": "Use logarithmic y-axis on wealth charts",
        "chart_fan_title": "Optimal Merton Wealth Paths (pi* = {pi:.1%}, kappa* = {kappa:.2%}/yr)",
        "chart_fan_xlabel": "Time (Years)",
        "chart_fan_ylabel": "Portfolio Wealth ($k)",
        "chart_fan_band_outer": "10th–90th Percentile",
        "chart_fan_band_inner": "25th–75th Percentile",
        "chart_fan_median": "Median Wealth",
        "chart_fan_mean": "Mean Wealth",
        "chart_comp_title": "Median Wealth Trajectory Across Policies",
        "chart_comp_xlabel": "Time (Years)",
        "chart_comp_ylabel": "Median Wealth ($k)",
        "comp_table_title": "Policy Performance Comparison (T = {T} Years, N = {n_paths:,} Paths)",
        "col_policy": "Policy",
        "col_weight": "Risky Weight (pi)",
        "col_cons_rate": "Cons. Rate (kappa*)",
        "col_g_ana": "Analytic Log Growth",
        "col_g_sim": "Simulated Log Growth",
        "col_ce_ana": "Analytic CE Growth",
        "col_ce_sim": "Simulated CE Growth",
        "col_w_med": "Median W_T ($k)",
        "col_w_mean": "Mean W_T ($k)",
        "col_w_p10": "10th Pct W_T ($k)",
        "col_w_min": "Min W_t ($k)",
        "dist_header": "Terminal Growth Distribution & Annual Consumption Flow",
        "dist_explainer": (
            "Left: distribution of annualized log-wealth growth `(1/T) * ln(W_T / W_0)` across policies. "
            "Right: median annual consumption flow `c_t = kappa* * W_t` over time. Because consumption scales "
            "directly with wealth, protecting the portfolio from excessive volatility drag sustains steadier long-run spending."
        ),
        "chart_hist_title": "Annualized Log-Wealth Growth Distribution Across Policies",
        "chart_hist_xlabel": "Annualized Log-Wealth Growth Rate (%)",
        "chart_hist_ylabel": "Density",
        "chart_hist_analytic_opt": "Analytic Optimal g* ({val:.2%})",
        "chart_cons_title": "Median Annual Consumption Flow c_t = kappa* * W_t",
        "chart_cons_xlabel": "Time (Years)",
        "chart_cons_ylabel": "Annual Consumption ($k/yr)",
        "dist_insight_title": "Why Higher Average Wealth Does Not Always Beat Merton",
        "dist_insight_body": (
            "Arithmetic mean wealth grows at `r + pi*(mu - r) - kappa*`, ignoring variance completely. "
            "However, compounding introduces an Itô volatility drag `-0.5 * pi^2 * sigma^2` into median wealth, "
            "and CRRA risk aversion multiplies that penalty by `gamma` to `-0.5 * gamma * pi^2 * sigma^2` in "
            "certainty-equivalent growth. Merton's weight `pi*` hits the exact peak of that trade-off."
        ),
        "gamma_header": "Risk Aversion (gamma), Optimality Parabola & Kelly Limit",
        "gamma_explainer": (
            "As relative risk aversion `gamma` approaches `1` (logarithmic utility `u(c) = ln(c)`), "
            "the Merton weight converges smoothly to the myopic Kelly-like growth-optimal weight "
            "`pi_Kelly = (mu - r) / sigma^2`, and the optimal consumption rate converges to the pure "
            "impatience rate `kappa* = rho` (income and substitution effects exactly cancel)."
        ),
        "chart_gamma_pi_title": "Optimal Risky Weight pi*(gamma) & Kelly Limit",
        "chart_gamma_pi_xlabel": "Relative Risk Aversion (gamma)",
        "chart_gamma_pi_ylabel": "Risky Asset Weight (%)",
        "chart_gamma_current": "Current gamma = {g:.2f}",
        "chart_gamma_kelly": "Kelly Limit (gamma = 1): {pi:.1%}",
        "chart_gamma_kc_title": "Optimal Consumption Rate & CE Growth vs. gamma",
        "chart_gamma_kc_xlabel": "Relative Risk Aversion (gamma)",
        "chart_gamma_kc_ylabel": "Annual Rate (%)",
        "chart_gamma_kappa_lbl": "Optimal Consumption kappa*(gamma)",
        "chart_gamma_ce_lbl": "Analytic CE Growth g_CE*(gamma)",
        "chart_gamma_rho_lbl": "Impatience Rate rho ({rho:.2%})",
        "chart_parabola_title": "Certainty-Equivalent Growth vs. Risky Weight pi (Peak at pi* = {pi:.1%})",
        "chart_parabola_xlabel": "Risky Asset Weight pi (%)",
        "chart_parabola_ylabel": "Annualized CE Growth Rate (%)",
        "chart_parabola_curve": "Analytic CE Growth g_CE(pi)",
        "chart_parabola_sim": "Simulated Policy CE Growth",
        "formulas_header": "Closed-Form Merton Formulas & Parameter Sensitivity",
        "formulas_table_title": "Summary of Closed-Form Expressions",
        "fcol_qty": "Quantity",
        "fcol_formula": "Closed-Form Expression",
        "fcol_current": "Current Value",
        "fcol_meaning": "Plain-Language Interpretation",
        "fq_pi": "Optimal Risky Weight (pi*)",
        "fq_pi_m": "Proportional to excess return; inversely proportional to risk aversion and variance.",
        "fq_kappa": "Optimal Consumption Rate (kappa*)",
        "fq_kappa_m": "Blends impatience (rho/gamma) with certainty-equivalent return via substitution/income effect.",
        "fq_g": "Analytic Mean Log Growth (g*)",
        "fq_g_m": "Expected annualized log-wealth growth; consumption savings cancel the Itô variance drag.",
        "fq_ce": "Analytic CE Growth (g_CE*)",
        "fq_ce_m": "Risk-free compound growth rate yielding the same CRRA utility as the optimal risky strategy.",
        "fq_kelly": "Log-Utility / Kelly Limit (gamma -> 1)",
        "fq_kelly_m": "Maximizes expected log-wealth growth rate; consumption rate simplifies to rho.",
        "chart_sens_left_title": "Optimal Weight pi* vs. Volatility sigma (by gamma)",
        "chart_sens_left_xlabel": "Risky Volatility sigma (%)",
        "chart_sens_left_ylabel": "Optimal Risky Weight pi* (%)",
        "chart_sens_right_title": "Optimal Consumption kappa* vs. Expected Return mu (by gamma)",
        "chart_sens_right_xlabel": "Risky Expected Return mu (%)",
        "chart_sens_right_ylabel": "Optimal Consumption Rate kappa* (%)",
        "verify_header": "Automated Quantitative Verification Panel",
        "verify_intro": (
            "Each check below benchmarks the deterministic simulation (seed 42) and closed-form solver "
            "against exact Merton analytical properties, reporting reference values, computed values, "
            "errors, tolerances, and PASS/FAIL status."
        ),
        "verify_all_pass": "All 5 verification checks PASSED within analytical and Monte Carlo tolerances.",
        "verify_some_fail": "One or more verification checks did not pass under the current settings. Inspect details below.",
        "vcol_check": "Verification Check",
        "vcol_ref": "Reference Value",
        "vcol_sim": "Simulated / Computed",
        "vcol_err": "Error / Diff",
        "vcol_tol": "Tolerance / Criterion",
        "vcol_status": "Status",
        "status_pass": "PASS",
        "status_fail": "FAIL",
        "chk1_name": "1. Mean Log-Wealth Growth Matches Analytic Rate",
        "chk1_detail": "Simulated mean (1/T)*ln(W_T/W_0) vs. exact g* (SE = {se:.4%})",
        "chk2_name": "2. Optimal Weight = (mu - r) / (gamma * sigma^2) Exactly",
        "chk2_detail": "Closed-form solver vs. analytic formula; FOC residual = {foc:.2e}",
        "chk3_name": "3. Optimal CE Growth >= Every Naive Policy (Simulation)",
        "chk3_detail": "Optimal vs. strongest naive benchmark ({best_name})",
        "chk4_name": "4. Wealth Stays Strictly Positive on All Paths",
        "chk4_detail": "Checked {total_pts:,} simulated points across all 4 policies ({bad_pts} non-positive)",
        "chk5_name": "5. gamma -> 1 Recovers Myopic Kelly-Like Weight",
        "chk5_detail": "pi*(1 + 1e-6) vs. (mu - r)/sigma^2; kappa*(1 + 1e-6) vs. rho (err {kerr:.2e})",
        "verify_ce_table_title": "Per-Policy Certainty-Equivalent Growth Breakdown",
        "vce_col_policy": "Policy",
        "vce_col_ana": "Analytic CE",
        "vce_col_sim": "Simulated CE",
        "vce_col_mcerr": "MC Error",
        "vce_col_gap": "Opt - Policy (Sim)",
        "vce_col_status": "Opt >= Policy",
        "verify_kelly_table_title": "Convergence as gamma -> 1 (Log Utility / Kelly Limit)",
        "vk_col_gamma": "gamma",
        "vk_col_pi": "pi*(gamma)",
        "vk_col_pi_err": "|pi* - pi_Kelly|",
        "vk_col_kappa": "kappa*(gamma)",
        "vk_col_k_err": "|kappa* - rho|",
        "verify_notes_title": "Verification Methodology & Tolerance Formulas",
        "verify_notes_body": (
            "- **Log-wealth growth tolerance**: Under exact GBM steps, `(1/T) * ln(W_T / W_0)` is normal with "
            "exact mean `g*` and standard deviation `|pi*| * sigma / sqrt(T)`. The 4-sigma Monte Carlo tolerance is "
            "`4 * |pi*| * sigma / sqrt(N * T)`.\n"
            "- **Exact weight check**: Verifies `|pi* - (mu - r) / (gamma * sigma^2)| <= 1e-12` and checks that "
            "the first-order condition `|(mu - r) - gamma * sigma^2 * pi*| <= 1e-12`.\n"
            "- **Certainty-equivalent growth**: Computed stably in log-space via log-sum-exp, "
            "`g_CE_sim = (1 / ((1 - gamma) * T)) * ln(mean(exp((1 - gamma) * ln(W_T / W_0))))`, "
            "smoothly reducing to `mean(ln(W_T / W_0)) / T` when `|gamma - 1| < 1e-8`.\n"
            "- **Positivity**: Exact exponential GBM updates ensure `W_t > 0` across all paths and steps.\n"
            "- **Kelly limit**: Evaluates `gamma = 1 + 1e-6` (and exact `gamma = 1`) against `pi_Kelly = (mu - r) / sigma^2`."
        ),
    },
    "zh": {
        "app_title": "#40 · 默顿最优消费与投资组合",
        "app_subtitle": (
            "探索 CRRA 效用下的默顿连续时间最优消费-投资模型，模拟最优策略财富与消费路径（种子 42），"
            "并与全股票（100/0）、股债平衡（60/40）及全现金（0/100）基准策略对比。"
        ),
        "lang_label": "Language / 语言",
        "sidebar_header": "模型参数设置",
        "mu_label": "风险资产预期收益率 mu（%）",
        "mu_help": "几何布朗运动（GBM）风险资产的年化预期漂移率。",
        "r_label": "无风险利率 r（%）",
        "r_help": "无风险债券/现金账户的年化连续复利收益率。",
        "sigma_label": "风险资产波动率 sigma（%）",
        "sigma_help": "风险资产收益率的年化标准差。",
        "gamma_label": "相对风险厌恶系数 gamma",
        "gamma_help": (
            "CRRA 效用曲率参数。gamma = 1 对应对数效用（近视凯利权重）；"
            "gamma 越大代表越厌恶风险，最优风险资产配置越低。"
        ),
        "rho_label": "主观时间贴现率 rho（%）",
        "rho_help": "投资者对未来消费效用的耐心/贴现率，rho 越大代表越偏好当下消费。",
        "w0_label": "初始财富 W0（千美元）",
        "w0_help": "期初投资组合总财富（单位：千美元）。",
        "horizon_label": "投资期限 T（年）",
        "horizon_help": "模拟投资期限（按月度网格与精确 GBM 步长演化）。",
        "n_paths_label": "蒙特卡洛模拟路径数",
        "n_paths_help": "使用固定随机种子 42 与公共随机数生成的布朗运动路径数量。",
        "seed_badge": "固定随机种子：42（纯 NumPy + math，无 SciPy/pandas 依赖）",
        "val_sigma_error": "风险资产波动率（sigma）必须严格大于 0。",
        "val_gamma_error": "相对风险厌恶系数（gamma）必须严格大于 0。",
        "val_rho_error": "主观贴现率（rho）必须严格大于 0。",
        "val_w0_error": "初始财富（W0）必须严格大于 0。",
        "val_horizon_error": "投资期限（T）必须至少为 1 年。",
        "val_transversality_error": (
            "违反横截条件（Transversality）：最优消费率 kappa* = {kappa:.4%} <= 0。"
            "当 gamma < 1 且预期收益过高时，无限期贴现效用会发散。请提高 gamma 或 rho（或降低夏普比率）使 kappa* > 0。"
        ),
        "val_nonpos_erp_warn": (
            "提示：风险溢价（mu - r = {erp:.2%}）非正，因此默顿最优风险权重为 {pi:.1%}（零仓位或做空风险资产）。"
        ),
        "val_leverage_info": (
            "提示：最优风险权重 pi* = {pi:.1%} 超过 100%，代表以无风险利率 r = {r:.2%} 连续融资加杠杆投资。"
        ),
        "kpi_pi_star": "最优风险权重（pi*）",
        "kpi_kappa_star": "最优消费率（kappa*）",
        "kpi_sharpe": "夏普比率 (mu - r)/sigma",
        "kpi_g_exact": "解析对数增长率（g*）",
        "kpi_ce_exact": "解析确定性等价增长（g_CE*）",
        "kpi_kelly": "凯利极限（gamma -> 1）",
        "tab_wealth": "财富路径与策略对比",
        "tab_dist": "收益分布与消费流",
        "tab_gamma": "风险厌恶与凯利极限",
        "tab_formulas": "闭式解公式与敏感性",
        "tab_verify": "模型验证面板",
        "policy_optimal": "默顿最优（{pi:.1%}）",
        "policy_all_stock": "全股票（100/0）",
        "policy_balanced_60_40": "股债平衡（60/40）",
        "policy_all_cash": "全现金（0/100）",
        "overview_explainer_title": "默顿组合选择模型核心原理（通俗解读）",
        "overview_explainer_body": (
            "1. **恒定最优风险仓位**：在 CRRA 效用与 GBM 资产假设下，投资者始终将财富的固定比例 "
            "`pi* = (mu - r) / (gamma * sigma^2)` 投入风险资产、其余 `1 - pi*` 投入无风险资产，并持续再平衡。\n"
            "2. **按比例动态消费**：投资者每年消费当前财富的固定比例 `c_t = kappa* * W_t`，其中最优消费率 "
            "`kappa* = rho/gamma + (1 - 1/gamma) * (r + (mu-r)^2 / (2*gamma*sigma^2))`。\n"
            "3. **为何以确定性等价（CE）增长率衡量优劣**：全股票策略往往拥有更高的*算术平均*财富，但大幅回撤对"
            "风险厌恶型投资者的效用伤害远大于上涨收益。**CE 增长率**把不确定的期末财富折算为能带来相同 CRRA 效用的"
            "无风险年化复利增速：`g_CE(pi) = r + pi*(mu - r) - kappa* - 0.5*gamma*pi^2*sigma^2`。\n"
            "4. **公平对照基准**：四种策略采用相同的最优消费比例 `kappa*` 与完全一致的布朗运动冲击（公共随机数，种子 42），"
            "纯粹对比资产配置效率。"
        ),
        "log_scale_toggle": "财富曲线使用对数纵轴",
        "chart_fan_title": "默顿最优策略财富扇形图（pi* = {pi:.1%}，kappa* = {kappa:.2%}/年）",
        "chart_fan_xlabel": "时间（年）",
        "chart_fan_ylabel": "组合财富（千美元）",
        "chart_fan_band_outer": "10%–90% 分位区间",
        "chart_fan_band_inner": "25%–75% 分位区间",
        "chart_fan_median": "中位数财富",
        "chart_fan_mean": "平均财富",
        "chart_comp_title": "四种策略中位数财富演化对比",
        "chart_comp_xlabel": "时间（年）",
        "chart_comp_ylabel": "中位数财富（千美元）",
        "comp_table_title": "各策略绩效综合对比（T = {T} 年，N = {n_paths:,} 条路径）",
        "col_policy": "策略",
        "col_weight": "风险权重 (pi)",
        "col_cons_rate": "消费率 (kappa*)",
        "col_g_ana": "解析对数增长",
        "col_g_sim": "模拟对数增长",
        "col_ce_ana": "解析 CE 增长",
        "col_ce_sim": "模拟 CE 增长",
        "col_w_med": "期末中位数 ($k)",
        "col_w_mean": "期末均值 ($k)",
        "col_w_p10": "期末 10% 分位 ($k)",
        "col_w_min": "路径最小财富 ($k)",
        "dist_header": "期末增长率分布与年度消费现金流",
        "dist_explainer": (
            "左图展示各策略年化对数财富增长率 `(1/T) * ln(W_T / W_0)` 的分布；"
            "右图展示各策略随时间演化的中位数年度消费流 `c_t = kappa* * W_t`。由于消费与财富成正比，"
            "避免过度波动拖累能带来更稳健的长期消费能力。"
        ),
        "chart_hist_title": "各策略年化对数财富增长率分布对比",
        "chart_hist_xlabel": "年化对数财富增长率（%）",
        "chart_hist_ylabel": "概率密度",
        "chart_hist_analytic_opt": "最优解析增长率 g*（{val:.2%}）",
        "chart_cons_title": "中位数年度消费流 c_t = kappa* * W_t",
        "chart_cons_xlabel": "时间（年）",
        "chart_cons_ylabel": "年度消费额（千美元/年）",
        "dist_insight_title": "为什么平均财富更高的策略不一定优于默顿最优？",
        "dist_insight_body": (
            "算术平均财富按 `r + pi*(mu - r) - kappa*` 增长，完全忽略波动风险。"
            "但在复利下，波动会带来 `-0.5 * pi^2 * sigma^2` 的伊藤波动率拖累；而 CRRA 风险厌恶进一步将该惩罚"
            "放大 `gamma` 倍，使确定性等价增长率扣减 `-0.5 * gamma * pi^2 * sigma^2`。默顿权重 `pi*` 正好位于该权衡的最高点。"
        ),
        "gamma_header": "风险厌恶（gamma）、最优性抛物线与凯利极限",
        "gamma_explainer": (
            "当相对风险厌恶系数 `gamma` 趋近于 `1`（对数效用 `u(c) = ln(c)`）时，"
            "默顿最优权重平滑收敛至近视凯利（Kelly）增长最优权重 `pi_Kelly = (mu - r) / sigma^2`，"
            "同时最优消费率收敛至纯粹的主观贴现率 `kappa* = rho`（收入效应与替代效应恰好抵消）。"
        ),
        "chart_gamma_pi_title": "最优风险权重 pi*(gamma) 与凯利极限",
        "chart_gamma_pi_xlabel": "相对风险厌恶系数（gamma）",
        "chart_gamma_pi_ylabel": "风险资产权重（%）",
        "chart_gamma_current": "当前 gamma = {g:.2f}",
        "chart_gamma_kelly": "凯利极限（gamma = 1）：{pi:.1%}",
        "chart_gamma_kc_title": "最优消费率与 CE 增长率随 gamma 的变化",
        "chart_gamma_kc_xlabel": "相对风险厌恶系数（gamma）",
        "chart_gamma_kc_ylabel": "年化比率（%）",
        "chart_gamma_kappa_lbl": "最优消费率 kappa*(gamma)",
        "chart_gamma_ce_lbl": "解析 CE 增长率 g_CE*(gamma)",
        "chart_gamma_rho_lbl": "主观贴现率 rho（{rho:.2%}）",
        "chart_parabola_title": "确定性等价增长率 vs. 风险权重 pi（顶点位于 pi* = {pi:.1%}）",
        "chart_parabola_xlabel": "风险资产权重 pi（%）",
        "chart_parabola_ylabel": "年化 CE 增长率（%）",
        "chart_parabola_curve": "解析 CE 增长曲线 g_CE(pi)",
        "chart_parabola_sim": "各策略模拟 CE 增长点",
        "formulas_header": "默顿闭式解公式与参数敏感性分析",
        "formulas_table_title": "核心闭式解公式汇总",
        "fcol_qty": "模型量",
        "fcol_formula": "闭式表达式",
        "fcol_current": "当前数值",
        "fcol_meaning": "通俗含义",
        "fq_pi": "最优风险权重（pi*）",
        "fq_pi_m": "与超额收益成正比，与风险厌恶系数和资产方差成反比。",
        "fq_kappa": "最优消费率（kappa*）",
        "fq_kappa_m": "融合耐心程度（rho/gamma）与风险调整后收益（体现收入与替代效应）。",
        "fq_g": "解析平均对数增长（g*）",
        "fq_g_m": "最优策略的期望年化对数财富增速；消费率调整恰好抵消伊藤方差拖累。",
        "fq_ce": "解析确定性等价增长（g_CE*）",
        "fq_ce_m": "与最优风险策略带来同等 CRRA 效用的无风险复利年化增速。",
        "fq_kelly": "对数效用 / 凯利极限（gamma -> 1）",
        "fq_kelly_m": "最大化期望对数财富增长率的权重；最优消费率退化为 rho。",
        "chart_sens_left_title": "最优权重 pi* 随波动率 sigma 的变化（不同 gamma）",
        "chart_sens_left_xlabel": "风险资产波动率 sigma（%）",
        "chart_sens_left_ylabel": "最优风险权重 pi*（%）",
        "chart_sens_right_title": "最优消费率 kappa* 随预期收益 mu 的变化（不同 gamma）",
        "chart_sens_right_xlabel": "风险资产预期收益 mu（%）",
        "chart_sens_right_ylabel": "最优消费率 kappa*（%）",
        "verify_header": "自动化定量验证面板",
        "verify_intro": (
            "以下 5 项检验将固定种子 42 的蒙特卡洛模拟结果及闭式解求解器与默顿理论解析基准进行严格对比，"
            "展示参考值、模拟/计算值、误差、容差与通过状态。"
        ),
        "verify_all_pass": "全部 5 项验证检验均在解析与蒙特卡洛统计容差范围内通过（PASS）。",
        "verify_some_fail": "当前参数下存在未通过的验证项，请查看下方明细。",
        "vcol_check": "验证项目",
        "vcol_ref": "参考值",
        "vcol_sim": "模拟 / 计算值",
        "vcol_err": "误差 / 差值",
        "vcol_tol": "容差 / 判据",
        "vcol_status": "状态",
        "status_pass": "PASS",
        "status_fail": "FAIL",
        "chk1_name": "1. 模拟平均对数财富增长与解析增长率一致",
        "chk1_detail": "模拟均值 (1/T)*ln(W_T/W_0) 对比解析 g*（标准误 SE = {se:.4%}）",
        "chk2_name": "2. 最优权重精确等于 (mu - r) / (gamma * sigma^2)",
        "chk2_detail": "闭式求解对比解析公式；一阶最优条件残差 = {foc:.2e}",
        "chk3_name": "3. 最优策略模拟 CE 增长 >= 全部朴素基准策略",
        "chk3_detail": "默顿最优对比最强朴素基准（{best_name}）",
        "chk4_name": "4. 所有模拟路径的财富始终严格为正",
        "chk4_detail": "共检验 4 种策略 {total_pts:,} 个时间节点（非正节点数：{bad_pts}）",
        "chk5_name": "5. gamma -> 1 恢复近视凯利权重",
        "chk5_detail": "pi*(1 + 1e-6) 对比 (mu - r)/sigma^2；kappa*(1 + 1e-6) 对比 rho（误差 {kerr:.2e}）",
        "verify_ce_table_title": "分策略确定性等价（CE）增长率验证明细",
        "vce_col_policy": "策略",
        "vce_col_ana": "解析 CE",
        "vce_col_sim": "模拟 CE",
        "vce_col_mcerr": "MC 误差",
        "vce_col_gap": "最优 - 该策略（模拟）",
        "vce_col_status": "最优 >= 该策略",
        "verify_kelly_table_title": "gamma -> 1（对数效用 / 凯利极限）收敛验证表",
        "vk_col_gamma": "gamma",
        "vk_col_pi": "pi*(gamma)",
        "vk_col_pi_err": "|pi* - pi_Kelly|",
        "vk_col_kappa": "kappa*(gamma)",
        "vk_col_k_err": "|kappa* - rho|",
        "verify_notes_title": "验证方法与容差公式说明",
        "verify_notes_body": (
            "- **对数增长率容差**：在精确 GBM 离散步长下，`(1/T) * ln(W_T / W_0)` 精确服从均值为 `g*`、"
            "标准差为 `|pi*| * sigma / sqrt(T)` 的正态分布；4 倍蒙特卡洛标准误容差为 `4 * |pi*| * sigma / sqrt(N * T)`。\n"
            "- **最优权重精确检验**：校验 `|pi* - (mu - r) / (gamma * sigma^2)| <= 1e-12`，同时检验一阶最优条件 "
            "`|(mu - r) - gamma * sigma^2 * pi*| <= 1e-12`。\n"
            "- **确定性等价增长率**：在对数空间通过 log-sum-exp 数值稳定计算 "
            "`g_CE_sim = (1 / ((1 - gamma) * T)) * ln(mean(exp((1 - gamma) * ln(W_T / W_0))))`，"
            "在 `|gamma - 1| < 1e-8` 时平滑切换为 `mean(ln(W_T / W_0)) / T`。\n"
            "- **财富严格正性**：指数形式精确 GBM 递推保证每条路径每个时点 `W_t > 0`。\n"
            "- **凯利极限检验**：在 `gamma = 1 + 1e-6`（及精确 `gamma = 1`）处检验权重收敛至 `pi_Kelly = (mu - r) / sigma^2`。"
        ),
    },
}


# =============================================================================
# Merton Analytical Formulas & Numerics (Pure Python + NumPy + math)
# =============================================================================

def merton_optimal_weight(mu: float, r: float, sigma: float, gamma: float) -> float:
    """Closed-form Merton optimal risky portfolio weight pi* = (mu - r) / (gamma * sigma^2)."""
    return (mu - r) / (gamma * sigma * sigma)


def kelly_weight(mu: float, r: float, sigma: float) -> float:
    """Continuous-time myopic Kelly-like growth-optimal weight (gamma = 1): (mu - r) / sigma^2."""
    return (mu - r) / (sigma * sigma)


def merton_optimal_consumption_rate(
    mu: float, r: float, sigma: float, gamma: float, rho: float
) -> float:
    """
    Infinite-horizon Merton optimal consumption-to-wealth ratio kappa*:
        kappa* = rho / gamma + (1 - 1 / gamma) * (r + (mu - r)^2 / (2 * gamma * sigma^2))
    Smoothly equals rho when gamma == 1 (log utility).
    """
    if abs(gamma - 1.0) < GAMMA_LOG_EPS:
        return rho
    sharpe_sq = ((mu - r) / sigma) ** 2
    ce_gross_return = r + sharpe_sq / (2.0 * gamma)
    return (rho / gamma) + (1.0 - 1.0 / gamma) * ce_gross_return


def analytic_log_growth_rate(
    mu: float, r: float, sigma: float, pi: float, kappa: float
) -> float:
    """Analytic mean annualized log-wealth growth rate: r + pi*(mu - r) - kappa - 0.5 * pi^2 * sigma^2."""
    return r + pi * (mu - r) - kappa - 0.5 * (pi * pi) * (sigma * sigma)


def analytic_ce_growth_rate(
    mu: float, r: float, sigma: float, gamma: float, pi: float, kappa: float
) -> float:
    """Analytic annualized CRRA certainty-equivalent growth rate: r + pi*(mu - r) - kappa - 0.5 * gamma * pi^2 * sigma^2."""
    return r + pi * (mu - r) - kappa - 0.5 * gamma * (pi * pi) * (sigma * sigma)


def compute_simulated_ce_growth(log_ratios: np.ndarray, gamma: float, horizon: float) -> float:
    """
    Compute simulated annualized CRRA certainty-equivalent wealth growth rate stably
    in log-space using log-sum-exp (avoiding overflow/underflow for any gamma > 0).
    """
    if abs(gamma - 1.0) < GAMMA_LOG_EPS:
        return float(np.mean(log_ratios)) / horizon
    a = 1.0 - gamma
    scaled = a * log_ratios
    m = float(np.max(scaled))
    log_mean_exp = m + math.log(float(np.mean(np.exp(scaled - m))))
    return log_mean_exp / (a * horizon)


def simulate_policy_paths(
    z_increments: np.ndarray,
    w0: float,
    mu: float,
    r: float,
    sigma: float,
    gamma: float,
    pi: float,
    kappa: float,
    horizon: int,
    steps_per_year: int,
) -> dict[str, object]:
    """
    Simulate exact GBM wealth paths for a constant-rebalanced policy (pi, kappa)
    using pre-drawn standard normal increments z_increments (common random numbers).
    """
    n_paths, n_steps = z_increments.shape
    dt = 1.0 / float(steps_per_year)
    sqrt_dt = math.sqrt(dt)
    horizon_f = float(horizon)

    drift_log = analytic_log_growth_rate(mu, r, sigma, pi, kappa)
    vol_log = pi * sigma

    log_w = np.empty((n_paths, n_steps + 1), dtype=np.float64)
    log_w0 = math.log(w0)
    log_w[:, 0] = log_w0
    np.cumsum(drift_log * dt + vol_log * sqrt_dt * z_increments, axis=1, out=log_w[:, 1:])
    log_w[:, 1:] += log_w0

    w_paths = np.exp(log_w)
    non_pos_count = int(np.sum(~np.isfinite(w_paths) | (w_paths <= 0.0)))
    min_wealth = float(np.min(w_paths))

    log_ratios = log_w[:, -1] - log_w0
    log_growth_paths = log_ratios / horizon_f

    quantiles = np.percentile(w_paths, [10.0, 25.0, 50.0, 75.0, 90.0], axis=0)
    mean_path = np.mean(w_paths, axis=0)
    n_sample = min(20, n_paths)
    sample_paths = w_paths[:n_sample, :].copy()

    g_ana = drift_log
    g_sim = float(np.mean(log_growth_paths))
    ce_ana = analytic_ce_growth_rate(mu, r, sigma, gamma, pi, kappa)
    ce_sim = compute_simulated_ce_growth(log_ratios, gamma, horizon_f)

    return {
        "pi": pi,
        "kappa": kappa,
        "g_ana": g_ana,
        "g_sim": g_sim,
        "ce_ana": ce_ana,
        "ce_sim": ce_sim,
        "quantiles": quantiles,  # shape (5, n_steps + 1) -> p10, p25, p50, p75, p90
        "mean_path": mean_path,
        "sample_paths": sample_paths,
        "log_growth_paths": log_growth_paths,
        "w_final_median": float(quantiles[2, -1]),
        "w_final_mean": float(mean_path[-1]),
        "w_final_p10": float(quantiles[0, -1]),
        "min_wealth": min_wealth,
        "non_pos_count": non_pos_count,
        "total_points": int(w_paths.size),
    }


@st.cache_data(show_spinner=False)
def run_merton_lab_engine(
    mu: float,
    r: float,
    sigma: float,
    gamma: float,
    rho: float,
    w0: float,
    horizon: int,
    n_paths: int,
) -> dict[str, object]:
    """
    Run the complete deterministic Merton portfolio choice simulation (seed 42),
    benchmark comparison against All-Stock, 60/40, and All-Cash, and verification suite.
    """
    pi_star = merton_optimal_weight(mu, r, sigma, gamma)
    kappa_star = merton_optimal_consumption_rate(mu, r, sigma, gamma, rho)
    pi_kelly = kelly_weight(mu, r, sigma)
    sharpe = (mu - r) / sigma

    n_steps = horizon * STEPS_PER_YEAR
    time_grid = np.linspace(0.0, float(horizon), n_steps + 1)

    # Common random numbers from fixed SEED = 42
    rng = np.random.default_rng(SEED)
    z_increments = rng.standard_normal((n_paths, n_steps))

    policy_weights = {
        "optimal": pi_star,
        "all_stock": 1.0,
        "balanced_60_40": 0.6,
        "all_cash": 0.0,
    }

    policies: dict[str, dict[str, object]] = {}
    for key in POLICY_KEYS:
        policies[key] = simulate_policy_paths(
            z_increments=z_increments,
            w0=w0,
            mu=mu,
            r=r,
            sigma=sigma,
            gamma=gamma,
            pi=policy_weights[key],
            kappa=kappa_star,
            horizon=horizon,
            steps_per_year=STEPS_PER_YEAR,
        )

    opt = policies["optimal"]

    # -------------------------------------------------------------------------
    # Verification Suite (5 Core Quantitative Checks)
    # -------------------------------------------------------------------------
    # Check 1: Simulated mean log-wealth growth matches analytic growth rate within MC tolerance
    g_ref = float(opt["g_ana"])
    g_sim = float(opt["g_sim"])
    g_err = abs(g_sim - g_ref)
    g_se = abs(pi_star) * sigma / math.sqrt(float(n_paths) * float(horizon))
    g_tol = 4.0 * g_se + 1e-12
    chk1_pass = bool(g_err <= g_tol)

    # Check 2: Optimal weight = (mu - r) / (gamma * sigma^2) exactly + FOC residual
    pi_ref_formula = (mu - r) / (gamma * (sigma ** 2))
    pi_err = abs(pi_star - pi_ref_formula)
    foc_residual = abs((mu - r) - gamma * (sigma ** 2) * pi_star)
    pi_tol = 1e-12 * max(1.0, abs(pi_ref_formula))
    chk2_pass = bool((pi_err <= pi_tol) and (foc_residual <= 1e-12 * max(1.0, abs(mu - r))))

    # Check 3: Simulated certainty-equivalent growth of optimal >= every naive policy
    naive_keys = ("all_stock", "balanced_60_40", "all_cash")
    ce_opt_sim = float(opt["ce_sim"])
    best_naive_key = max(naive_keys, key=lambda k: float(policies[k]["ce_sim"]))
    best_naive_ce = float(policies[best_naive_key]["ce_sim"])
    ce_advantage = ce_opt_sim - best_naive_ce
    chk3_per_policy = {
        k: bool(ce_opt_sim >= float(policies[k]["ce_sim"]) - 1e-12) for k in naive_keys
    }
    chk3_pass = bool(all(chk3_per_policy.values()))

    # Check 4: Wealth stays strictly positive on all paths across all policies
    min_wealth_all = min(float(policies[k]["min_wealth"]) for k in POLICY_KEYS)
    bad_points_all = sum(int(policies[k]["non_pos_count"]) for k in POLICY_KEYS)
    total_points_all = sum(int(policies[k]["total_points"]) for k in POLICY_KEYS)
    chk4_pass = bool((bad_points_all == 0) and math.isfinite(min_wealth_all) and (min_wealth_all > 0.0))

    # Check 5: gamma -> 1 (log utility) recovers myopic Kelly-like weight (and kappa* -> rho)
    gamma_near = 1.0 + GAMMA_LIMIT_DELTA
    pi_near_one = merton_optimal_weight(mu, r, sigma, gamma_near)
    pi_exact_one = merton_optimal_weight(mu, r, sigma, 1.0)
    kappa_near_one = merton_optimal_consumption_rate(mu, r, sigma, gamma_near, rho)
    kelly_err_near = abs(pi_near_one - pi_kelly)
    kelly_err_exact = abs(pi_exact_one - pi_kelly)
    kappa_err_near = abs(kappa_near_one - rho)
    kelly_tol = 1e-4 * max(1.0, abs(pi_kelly))
    chk5_pass = bool((kelly_err_near <= kelly_tol) and (kelly_err_exact <= 1e-12 * max(1.0, abs(pi_kelly))))

    kelly_grid_gammas = (2.0, 1.2, 1.05, 1.01, 1.001, 1.0 + GAMMA_LIMIT_DELTA, 1.0)
    kelly_convergence = []
    for g_val in kelly_grid_gammas:
        p_g = merton_optimal_weight(mu, r, sigma, g_val)
        k_g = merton_optimal_consumption_rate(mu, r, sigma, g_val, rho)
        kelly_convergence.append(
            {
                "gamma": g_val,
                "pi": p_g,
                "pi_err": abs(p_g - pi_kelly),
                "kappa": k_g,
                "kappa_err": abs(k_g - rho),
            }
        )

    verification = {
        "chk1": {
            "pass": chk1_pass,
            "ref": g_ref,
            "sim": g_sim,
            "err": g_err,
            "se": g_se,
            "tol": g_tol,
        },
        "chk2": {
            "pass": chk2_pass,
            "ref": pi_ref_formula,
            "sim": pi_star,
            "err": pi_err,
            "foc": foc_residual,
            "tol": pi_tol,
        },
        "chk3": {
            "pass": chk3_pass,
            "opt_ce": ce_opt_sim,
            "best_naive_key": best_naive_key,
            "best_naive_ce": best_naive_ce,
            "advantage": ce_advantage,
            "per_policy_pass": chk3_per_policy,
        },
        "chk4": {
            "pass": chk4_pass,
            "min_wealth": min_wealth_all,
            "bad_points": bad_points_all,
            "total_points": total_points_all,
        },
        "chk5": {
            "pass": chk5_pass,
            "ref_kelly": pi_kelly,
            "pi_near_one": pi_near_one,
            "pi_exact_one": pi_exact_one,
            "err_near": kelly_err_near,
            "kappa_err_near": kappa_err_near,
            "tol": kelly_tol,
            "convergence": kelly_convergence,
        },
    }

    return {
        "pi_star": pi_star,
        "kappa_star": kappa_star,
        "pi_kelly": pi_kelly,
        "sharpe": sharpe,
        "g_exact": g_ref,
        "ce_exact": float(opt["ce_ana"]),
        "time_grid": time_grid,
        "policies": policies,
        "verification": verification,
    }


# =============================================================================
# Rendering & Plotting Helpers (Pure Matplotlib + Markdown Tables)
# =============================================================================

def configure_matplotlib_fonts() -> None:
    """Configure fallback fonts so both English and Chinese labels render cleanly."""
    plt.rcParams["font.sans-serif"] = [
        "SimHei",
        "Microsoft YaHei",
        "PingFang SC",
        "Hiragino Sans GB",
        "Noto Sans CJK SC",
        "WenQuanYi Zen Hei",
        "Arial Unicode MS",
        "DejaVu Sans",
    ]
    plt.rcParams["axes.unicode_minus"] = False


def render_md_table(headers: list[str], rows: list[list[str]], align: list[str] | None = None) -> None:
    """Render a clean Markdown table without requiring pandas."""
    if align is None:
        align = ["left"] * len(headers)
    sep_map = {"left": ":---", "right": "---:", "center": ":---:"}
    header_line = "| " + " | ".join(headers) + " |"
    sep_line = "| " + " | ".join(sep_map.get(a, ":---") for a in align) + " |"
    body_lines = ["| " + " | ".join(row) + " |" for row in rows]
    st.markdown("\n".join([header_line, sep_line] + body_lines))


def policy_display_name(key: str, pi_star: float, t: dict[str, str]) -> str:
    """Return localized display name for a policy key."""
    if key == "optimal":
        return t["policy_optimal"].format(pi=pi_star)
    return t[f"policy_{key}"]


def plot_wealth_fan_and_comparison(
    time_grid: np.ndarray,
    policies: dict[str, dict[str, object]],
    pi_star: float,
    kappa_star: float,
    log_scale: bool,
    t: dict[str, str],
) -> plt.Figure:
    """Left: Optimal Merton wealth fan chart. Right: Median wealth comparison across policies."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.5))
    fig.patch.set_facecolor("white")

    opt = policies["optimal"]
    q = opt["quantiles"]
    sample_paths = opt["sample_paths"]

    # Faint individual sample paths
    for s_idx in range(min(15, sample_paths.shape[0])):
        ax1.plot(time_grid, sample_paths[s_idx], color="#94a3b8", linewidth=0.65, alpha=0.35)

    ax1.fill_between(time_grid, q[0], q[4], color="#0f766e", alpha=0.14, label=t["chart_fan_band_outer"])
    ax1.fill_between(time_grid, q[1], q[3], color="#0f766e", alpha=0.28, label=t["chart_fan_band_inner"])
    ax1.plot(time_grid, q[2], color="#0f766e", linewidth=2.3, label=t["chart_fan_median"])
    ax1.plot(time_grid, opt["mean_path"], color="#d97706", linestyle="--", linewidth=2.0, label=t["chart_fan_mean"])

    ax1.set_title(t["chart_fan_title"].format(pi=pi_star, kappa=kappa_star), fontsize=10.3, fontweight="bold")
    ax1.set_xlabel(t["chart_fan_xlabel"], fontsize=9.5)
    ax1.set_ylabel(t["chart_fan_ylabel"], fontsize=9.5)
    if log_scale:
        ax1.set_yscale("log")
    ax1.grid(True, linestyle=":", alpha=0.45)
    ax1.legend(fontsize=8.2, loc="upper left", framealpha=0.92)

    # Right: Median wealth trajectories for all 4 policies
    line_styles = {
        "optimal": ("-", 2.5),
        "all_stock": ("-.", 1.9),
        "balanced_60_40": ("--", 1.9),
        "all_cash": (":", 2.0),
    }
    for key in POLICY_KEYS:
        ls, lw = line_styles[key]
        ax2.plot(
            time_grid,
            policies[key]["quantiles"][2],
            color=POLICY_COLORS[key],
            linestyle=ls,
            linewidth=lw,
            label=policy_display_name(key, pi_star, t),
        )

    ax2.set_title(t["chart_comp_title"], fontsize=10.3, fontweight="bold")
    ax2.set_xlabel(t["chart_comp_xlabel"], fontsize=9.5)
    ax2.set_ylabel(t["chart_comp_ylabel"], fontsize=9.5)
    if log_scale:
        ax2.set_yscale("log")
    ax2.grid(True, linestyle=":", alpha=0.45)
    ax2.legend(fontsize=8.4, loc="upper left", framealpha=0.92)

    fig.tight_layout()
    return fig


def plot_growth_hist_and_consumption(
    time_grid: np.ndarray,
    policies: dict[str, dict[str, object]],
    pi_star: float,
    kappa_star: float,
    g_exact: float,
    t: dict[str, str],
) -> plt.Figure:
    """Left: Terminal annualized log-growth histogram overlay. Right: Median annual consumption paths."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.5))
    fig.patch.set_facecolor("white")

    # Gather range from non-degenerate risky policies
    risky_samples = [policies[k]["log_growth_paths"] * 100.0 for k in ("optimal", "all_stock", "balanced_60_40")]
    combined = np.concatenate(risky_samples)
    lo = float(np.quantile(combined, 0.005))
    hi = float(np.quantile(combined, 0.995))
    cash_val = float(policies["all_cash"]["g_ana"]) * 100.0
    lo = min(lo, cash_val - 1.0)
    hi = max(hi, cash_val + 1.0)
    if hi <= lo:
        hi = lo + 2.0
    bins = np.linspace(lo, hi, 55)

    for key in ("optimal", "balanced_60_40", "all_stock"):
        arr = policies[key]["log_growth_paths"] * 100.0
        if float(np.std(arr)) < 1e-10:
            ax1.axvline(
                float(arr[0]),
                color=POLICY_COLORS[key],
                linewidth=2.0,
                linestyle="-.",
                label=policy_display_name(key, pi_star, t),
            )
        else:
            counts, edges = np.histogram(arr, bins=bins, density=True)
            centers = 0.5 * (edges[:-1] + edges[1:])
            ax1.plot(centers, counts, color=POLICY_COLORS[key], linewidth=2.0, label=policy_display_name(key, pi_star, t))
            ax1.fill_between(centers, 0.0, counts, color=POLICY_COLORS[key], alpha=0.14)

    ax1.axvline(
        cash_val,
        color=POLICY_COLORS["all_cash"],
        linestyle=":",
        linewidth=2.2,
        label=policy_display_name("all_cash", pi_star, t),
    )
    ax1.axvline(
        g_exact * 100.0,
        color="#111827",
        linestyle="--",
        linewidth=1.6,
        label=t["chart_hist_analytic_opt"].format(val=g_exact),
    )
    ax1.set_title(t["chart_hist_title"], fontsize=10.3, fontweight="bold")
    ax1.set_xlabel(t["chart_hist_xlabel"], fontsize=9.5)
    ax1.set_ylabel(t["chart_hist_ylabel"], fontsize=9.5)
    ax1.grid(True, linestyle=":", alpha=0.45)
    ax1.legend(fontsize=8.0, loc="upper left", framealpha=0.92)

    # Right: Median annual consumption c_t = kappa* * W_t
    for key in POLICY_KEYS:
        med_cons = kappa_star * policies[key]["quantiles"][2]
        lw = 2.4 if key == "optimal" else 1.8
        ax2.plot(
            time_grid,
            med_cons,
            color=POLICY_COLORS[key],
            linewidth=lw,
            label=policy_display_name(key, pi_star, t),
        )

    ax2.set_title(t["chart_cons_title"], fontsize=10.3, fontweight="bold")
    ax2.set_xlabel(t["chart_cons_xlabel"], fontsize=9.5)
    ax2.set_ylabel(t["chart_cons_ylabel"], fontsize=9.5)
    ax2.grid(True, linestyle=":", alpha=0.45)
    ax2.legend(fontsize=8.3, loc="upper left", framealpha=0.92)

    fig.tight_layout()
    return fig


def plot_gamma_curves(
    mu: float,
    r: float,
    sigma: float,
    rho: float,
    current_gamma: float,
    pi_star: float,
    kappa_star: float,
    pi_kelly: float,
    t: dict[str, str],
) -> plt.Figure:
    """Plot optimal risky weight pi*(gamma) and consumption/CE curves across gamma."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.4))
    fig.patch.set_facecolor("white")

    g_min = max(0.5, min(0.8, current_gamma))
    g_max = max(10.0, current_gamma + 1.0)
    gamma_grid = np.linspace(g_min, g_max, 250)

    pi_grid = np.array([merton_optimal_weight(mu, r, sigma, float(g)) * 100.0 for g in gamma_grid])
    kappa_grid = np.array(
        [merton_optimal_consumption_rate(mu, r, sigma, float(g), rho) * 100.0 for g in gamma_grid]
    )
    ce_grid = np.array(
        [
            analytic_ce_growth_rate(
                mu,
                r,
                sigma,
                float(g),
                merton_optimal_weight(mu, r, sigma, float(g)),
                merton_optimal_consumption_rate(mu, r, sigma, float(g), rho),
            )
            * 100.0
            for g in gamma_grid
        ]
    )

    # Left: pi*(gamma)
    ax1.plot(gamma_grid, pi_grid, color="#0f766e", linewidth=2.3)
    ax1.axhline(100.0, color="#dc2626", linestyle=":", linewidth=1.2, alpha=0.75, label="100%")
    ax1.axhline(60.0, color="#2563eb", linestyle=":", linewidth=1.2, alpha=0.75, label="60%")
    ax1.scatter(
        [1.0],
        [pi_kelly * 100.0],
        color="#d97706",
        s=65,
        zorder=6,
        label=t["chart_gamma_kelly"].format(pi=pi_kelly),
    )
    ax1.scatter(
        [current_gamma],
        [pi_star * 100.0],
        color="#111827",
        s=75,
        marker="D",
        zorder=7,
        label=t["chart_gamma_current"].format(g=current_gamma),
    )
    ax1.set_title(t["chart_gamma_pi_title"], fontsize=10.3, fontweight="bold")
    ax1.set_xlabel(t["chart_gamma_pi_xlabel"], fontsize=9.5)
    ax1.set_ylabel(t["chart_gamma_pi_ylabel"], fontsize=9.5)
    ax1.grid(True, linestyle=":", alpha=0.45)
    ax1.legend(fontsize=8.2, loc="upper right", framealpha=0.92)

    # Right: kappa*(gamma) and g_CE*(gamma)
    valid_mask = kappa_grid > 0.0
    ax2.plot(
        gamma_grid[valid_mask],
        kappa_grid[valid_mask],
        color="#2563eb",
        linewidth=2.2,
        label=t["chart_gamma_kappa_lbl"],
    )
    ax2.plot(
        gamma_grid[valid_mask],
        ce_grid[valid_mask],
        color="#0f766e",
        linewidth=2.2,
        linestyle="--",
        label=t["chart_gamma_ce_lbl"],
    )
    ax2.axhline(
        rho * 100.0,
        color="#d97706",
        linestyle=":",
        linewidth=1.5,
        label=t["chart_gamma_rho_lbl"].format(rho=rho),
    )
    ax2.scatter([1.0], [rho * 100.0], color="#d97706", s=55, zorder=6)
    ax2.scatter([current_gamma], [kappa_star * 100.0], color="#111827", s=65, marker="D", zorder=7)

    ax2.set_title(t["chart_gamma_kc_title"], fontsize=10.3, fontweight="bold")
    ax2.set_xlabel(t["chart_gamma_kc_xlabel"], fontsize=9.5)
    ax2.set_ylabel(t["chart_gamma_kc_ylabel"], fontsize=9.5)
    ax2.grid(True, linestyle=":", alpha=0.45)
    ax2.legend(fontsize=8.2, loc="best", framealpha=0.92)

    fig.tight_layout()
    return fig


def plot_ce_parabola(
    mu: float,
    r: float,
    sigma: float,
    gamma: float,
    pi_star: float,
    kappa_star: float,
    policies: dict[str, dict[str, object]],
    t: dict[str, str],
) -> plt.Figure:
    """Plot quadratic CE growth curve vs. risky weight pi with simulated policy points overlaid."""
    fig, ax = plt.subplots(figsize=(10.8, 4.0))
    fig.patch.set_facecolor("white")

    lo_pi = min(-0.2, pi_star - 0.5)
    hi_pi = max(1.3, pi_star + 0.5)
    pi_grid = np.linspace(lo_pi, hi_pi, 300)
    ce_curve = np.array(
        [analytic_ce_growth_rate(mu, r, sigma, gamma, float(p), kappa_star) * 100.0 for p in pi_grid]
    )

    ax.plot(pi_grid * 100.0, ce_curve, color="#0f766e", linewidth=2.3, label=t["chart_parabola_curve"])
    ax.axvline(pi_star * 100.0, color="#0f766e", linestyle="--", linewidth=1.3, alpha=0.75)

    for key in POLICY_KEYS:
        p_val = float(policies[key]["pi"]) * 100.0
        ce_val = float(policies[key]["ce_sim"]) * 100.0
        marker = "*" if key == "optimal" else "o"
        size = 160 if key == "optimal" else 75
        ax.scatter(
            [p_val],
            [ce_val],
            color=POLICY_COLORS[key],
            s=size,
            marker=marker,
            zorder=7,
            edgecolor="#111827",
            linewidth=0.7,
            label=f"{policy_display_name(key, pi_star, t)} ({ce_val:.2f}%)",
        )

    ax.set_title(t["chart_parabola_title"].format(pi=pi_star), fontsize=10.5, fontweight="bold")
    ax.set_xlabel(t["chart_parabola_xlabel"], fontsize=9.5)
    ax.set_ylabel(t["chart_parabola_ylabel"], fontsize=9.5)
    ax.grid(True, linestyle=":", alpha=0.45)
    ax.legend(fontsize=8.2, loc="lower center", ncol=2, framealpha=0.92)

    fig.tight_layout()
    return fig


def plot_parameter_sensitivity(
    mu: float,
    r: float,
    sigma: float,
    rho: float,
    t: dict[str, str],
) -> plt.Figure:
    """Plot sensitivity of pi* to sigma and kappa* to mu across risk-aversion tiers."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.3))
    fig.patch.set_facecolor("white")

    gammas = (1.0, 2.0, 3.0, 5.0)
    colors = ("#d97706", "#2563eb", "#0f766e", "#7c3aed")

    sigma_grid = np.linspace(0.08, 0.50, 120)
    for g_val, col in zip(gammas, colors, strict=True):
        w_vals = np.array([merton_optimal_weight(mu, r, float(s), g_val) * 100.0 for s in sigma_grid])
        ax1.plot(sigma_grid * 100.0, w_vals, color=col, linewidth=2.0, label=f"gamma = {g_val:.0f}")
    ax1.axvline(sigma * 100.0, color="#111827", linestyle=":", linewidth=1.2, alpha=0.7)
    ax1.set_title(t["chart_sens_left_title"], fontsize=10.3, fontweight="bold")
    ax1.set_xlabel(t["chart_sens_left_xlabel"], fontsize=9.5)
    ax1.set_ylabel(t["chart_sens_left_ylabel"], fontsize=9.5)
    ax1.grid(True, linestyle=":", alpha=0.45)
    ax1.legend(fontsize=8.5)

    mu_grid = np.linspace(max(r, 0.01), 0.20, 120)
    for g_val, col in zip(gammas, colors, strict=True):
        k_vals = np.array(
            [merton_optimal_consumption_rate(float(m), r, sigma, g_val, rho) * 100.0 for m in mu_grid]
        )
        ax2.plot(mu_grid * 100.0, k_vals, color=col, linewidth=2.0, label=f"gamma = {g_val:.0f}")
    ax2.axvline(mu * 100.0, color="#111827", linestyle=":", linewidth=1.2, alpha=0.7)
    ax2.set_title(t["chart_sens_right_title"], fontsize=10.3, fontweight="bold")
    ax2.set_xlabel(t["chart_sens_right_xlabel"], fontsize=9.5)
    ax2.set_ylabel(t["chart_sens_right_ylabel"], fontsize=9.5)
    ax2.grid(True, linestyle=":", alpha=0.45)
    ax2.legend(fontsize=8.5)

    fig.tight_layout()
    return fig


# =============================================================================
# Main Streamlit Application
# =============================================================================

def main() -> None:
    st.set_page_config(
        page_title="#40 · Merton Portfolio Choice",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    configure_matplotlib_fonts()

    # Bilingual selector
    lang_choice = st.sidebar.radio(
        TEXTS["en"]["lang_label"],
        options=("en", "zh"),
        format_func=lambda x: "English" if x == "en" else "中文",
        horizontal=True, key="flab::w::lab40::lang",
    )
    t = TEXTS[lang_choice]

    st.title(t["app_title"])
    st.caption(t["app_subtitle"])

    # Sidebar parameter controls
    st.sidebar.header(t["sidebar_header"])

    mu_pct = float(
        st.sidebar.slider(
            t["mu_label"],
            min_value=-5.0,
            max_value=20.0,
            step=0.5,
            help=t["mu_help"], key="flab::w::lab40::mu_pct",
        )
    )
    r_pct = float(
        st.sidebar.slider(
            t["r_label"],
            min_value=0.0,
            max_value=12.0,
            step=0.25,
            help=t["r_help"], key="flab::w::lab40::r_pct",
        )
    )
    sigma_pct = float(
        st.sidebar.slider(
            t["sigma_label"],
            min_value=8.0,
            max_value=60.0,
            step=1.0,
            help=t["sigma_help"], key="flab::w::lab40::sigma_pct",
        )
    )
    gamma = float(
        st.sidebar.slider(
            t["gamma_label"],
            min_value=0.50,
            max_value=10.00,
            step=0.25,
            help=t["gamma_help"], key="flab::w::lab40::gamma",
        )
    )
    rho_pct = float(
        st.sidebar.slider(
            t["rho_label"],
            min_value=0.5,
            max_value=15.0,
            step=0.5,
            help=t["rho_help"], key="flab::w::lab40::rho_pct",
        )
    )
    w0 = float(
        st.sidebar.number_input(
            t["w0_label"],
            min_value=10.0,
            max_value=5000.0,
            step=10.0,
            help=t["w0_help"], key="flab::w::lab40::w0",
        )
    )
    horizon = int(
        st.sidebar.slider(
            t["horizon_label"],
            min_value=1,
            max_value=40,
            step=1,
            help=t["horizon_help"], key="flab::w::lab40::horizon",
        )
    )
    n_paths = int(
        st.sidebar.slider(
            t["n_paths_label"],
            min_value=2000,
            max_value=30000,
            step=2000,
            help=t["n_paths_help"], key="flab::w::lab40::n_paths",
        )
    )

    st.sidebar.info(t["seed_badge"])

    mu = mu_pct / 100.0
    r = r_pct / 100.0
    sigma = sigma_pct / 100.0
    rho = rho_pct / 100.0

    # Friendly input validation
    if sigma <= 0.0:
        st.error(t["val_sigma_error"])
        return
    if gamma <= 0.0:
        st.error(t["val_gamma_error"])
        return
    if rho <= 0.0:
        st.error(t["val_rho_error"])
        return
    if w0 <= 0.0:
        st.error(t["val_w0_error"])
        return
    if horizon < 1:
        st.error(t["val_horizon_error"])
        return

    kappa_preview = merton_optimal_consumption_rate(mu, r, sigma, gamma, rho)
    if kappa_preview <= 0.0:
        st.error(t["val_transversality_error"].format(kappa=kappa_preview))
        return

    pi_preview = merton_optimal_weight(mu, r, sigma, gamma)
    if mu <= r:
        st.warning(t["val_nonpos_erp_warn"].format(erp=(mu - r), pi=pi_preview))
    elif pi_preview > 1.0:
        st.info(t["val_leverage_info"].format(pi=pi_preview, r=r))

    # Execute deterministic Merton simulation engine (seed 42)
    engine = run_merton_lab_engine(
        mu=mu,
        r=r,
        sigma=sigma,
        gamma=gamma,
        rho=rho,
        w0=w0,
        horizon=horizon,
        n_paths=n_paths,
    )

    pi_star = float(engine["pi_star"])
    kappa_star = float(engine["kappa_star"])
    pi_kelly = float(engine["pi_kelly"])
    sharpe = float(engine["sharpe"])
    g_exact = float(engine["g_exact"])
    ce_exact = float(engine["ce_exact"])
    time_grid = engine["time_grid"]
    policies = engine["policies"]
    ver = engine["verification"]

    # Top KPI bar
    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric(t["kpi_pi_star"], f"{pi_star * 100.0:.2f}%")
    k2.metric(t["kpi_kappa_star"], f"{kappa_star * 100.0:.2f}%/yr")
    k3.metric(t["kpi_sharpe"], f"{sharpe:.3f}")
    k4.metric(t["kpi_g_exact"], f"{g_exact * 100.0:.2f}%/yr")
    k5.metric(t["kpi_ce_exact"], f"{ce_exact * 100.0:.2f}%/yr")
    k6.metric(t["kpi_kelly"], f"{pi_kelly * 100.0:.2f}%")

    # Tabs
    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        [
            t["tab_wealth"],
            t["tab_dist"],
            t["tab_gamma"],
            t["tab_formulas"],
            t["tab_verify"],
        ]
    )

    # -------------------------------------------------------------------------
    # Tab 1: Wealth Paths & Policy Comparison
    # -------------------------------------------------------------------------
    with tab1:
        with st.expander(t["overview_explainer_title"], expanded=True):
            st.markdown(t["overview_explainer_body"])

        log_scale = st.checkbox(t["log_scale_toggle"], key="flab::w::lab40::log_scale")
        fig_wealth = plot_wealth_fan_and_comparison(
            time_grid=time_grid,
            policies=policies,
            pi_star=pi_star,
            kappa_star=kappa_star,
            log_scale=log_scale,
            t=t,
        )
        st.pyplot(fig_wealth, width="stretch")
        plt.close(fig_wealth)

        st.subheader(t["comp_table_title"].format(T=horizon, n_paths=n_paths))
        comp_rows = []
        for key in POLICY_KEYS:
            p = policies[key]
            comp_rows.append(
                [
                    policy_display_name(key, pi_star, t),
                    f"{float(p['pi']) * 100.0:.2f}%",
                    f"{float(p['kappa']) * 100.0:.2f}%",
                    f"{float(p['g_ana']) * 100.0:.3f}%",
                    f"{float(p['g_sim']) * 100.0:.3f}%",
                    f"{float(p['ce_ana']) * 100.0:.3f}%",
                    f"{float(p['ce_sim']) * 100.0:.3f}%",
                    f"${float(p['w_final_median']):,.2f}k",
                    f"${float(p['w_final_mean']):,.2f}k",
                    f"${float(p['w_final_p10']):,.2f}k",
                    f"${float(p['min_wealth']):,.2f}k",
                ]
            )
        render_md_table(
            headers=[
                t["col_policy"],
                t["col_weight"],
                t["col_cons_rate"],
                t["col_g_ana"],
                t["col_g_sim"],
                t["col_ce_ana"],
                t["col_ce_sim"],
                t["col_w_med"],
                t["col_w_mean"],
                t["col_w_p10"],
                t["col_w_min"],
            ],
            rows=comp_rows,
            align=["left"] + ["right"] * 10,
        )

    # -------------------------------------------------------------------------
    # Tab 2: Terminal Growth Distribution & Consumption Flow
    # -------------------------------------------------------------------------
    with tab2:
        st.subheader(t["dist_header"])
        st.markdown(t["dist_explainer"])

        fig_dist = plot_growth_hist_and_consumption(
            time_grid=time_grid,
            policies=policies,
            pi_star=pi_star,
            kappa_star=kappa_star,
            g_exact=g_exact,
            t=t,
        )
        st.pyplot(fig_dist, width="stretch")
        plt.close(fig_dist)

        with st.expander(t["dist_insight_title"], expanded=True):
            st.markdown(t["dist_insight_body"])

    # -------------------------------------------------------------------------
    # Tab 3: Risk Aversion & Kelly Limit
    # -------------------------------------------------------------------------
    with tab3:
        st.subheader(t["gamma_header"])
        st.markdown(t["gamma_explainer"])

        fig_gamma = plot_gamma_curves(
            mu=mu,
            r=r,
            sigma=sigma,
            rho=rho,
            current_gamma=gamma,
            pi_star=pi_star,
            kappa_star=kappa_star,
            pi_kelly=pi_kelly,
            t=t,
        )
        st.pyplot(fig_gamma, width="stretch")
        plt.close(fig_gamma)

        st.markdown("---")
        fig_para = plot_ce_parabola(
            mu=mu,
            r=r,
            sigma=sigma,
            gamma=gamma,
            pi_star=pi_star,
            kappa_star=kappa_star,
            policies=policies,
            t=t,
        )
        st.pyplot(fig_para, width="stretch")
        plt.close(fig_para)

    # -------------------------------------------------------------------------
    # Tab 4: Formulas & Parameter Sensitivity
    # -------------------------------------------------------------------------
    with tab4:
        st.subheader(t["formulas_header"])
        fig_sens = plot_parameter_sensitivity(mu=mu, r=r, sigma=sigma, rho=rho, t=t)
        st.pyplot(fig_sens, width="stretch")
        plt.close(fig_sens)

        st.subheader(t["formulas_table_title"])
        formula_rows = [
            [t["fq_pi"], "`(mu - r) / (gamma * sigma^2)`", f"{pi_star * 100.0:.2f}%", t["fq_pi_m"]],
            [
                t["fq_kappa"],
                "`rho/gamma + (1 - 1/gamma) * (r + (mu - r)^2 / (2*gamma*sigma^2))`",
                f"{kappa_star * 100.0:.2f}%/yr",
                t["fq_kappa_m"],
            ],
            [
                t["fq_g"],
                "`(r - rho)/gamma + (mu - r)^2 / (2*gamma*sigma^2)`",
                f"{g_exact * 100.0:.3f}%/yr",
                t["fq_g_m"],
            ],
            [
                t["fq_ce"],
                "`(r - rho)/gamma + (mu - r)^2 / (2*gamma^2*sigma^2)`",
                f"{ce_exact * 100.0:.3f}%/yr",
                t["fq_ce_m"],
            ],
            [
                t["fq_kelly"],
                "`pi_Kelly = (mu - r) / sigma^2`, `kappa*(1) = rho`",
                f"{pi_kelly * 100.0:.2f}% / {rho * 100.0:.2f}%",
                t["fq_kelly_m"],
            ],
        ]
        render_md_table(
            headers=[t["fcol_qty"], t["fcol_formula"], t["fcol_current"], t["fcol_meaning"]],
            rows=formula_rows,
            align=["left", "left", "right", "left"],
        )

    # -------------------------------------------------------------------------
    # Tab 5: Automated Quantitative Verification Panel
    # -------------------------------------------------------------------------
    with tab5:
        st.subheader(t["verify_header"])
        st.markdown(t["verify_intro"])

        # Round 4 uniform summary panel: slot reserved at the top of this tab,
        # filled at the end once every detailed check below has been computed.
        verification_panel_slot = st.empty()

        c1 = ver["chk1"]
        c2 = ver["chk2"]
        c3 = ver["chk3"]
        c4 = ver["chk4"]
        c5 = ver["chk5"]

        all_passed = c1["pass"] and c2["pass"] and c3["pass"] and c4["pass"] and c5["pass"]
        if all_passed:
            st.success(t["verify_all_pass"])
        else:
            st.error(t["verify_some_fail"])

        def badge(flag: bool) -> str:
            return f"**{t['status_pass']}**" if flag else f"**{t['status_fail']}**"

        best_naive_label = policy_display_name(str(c3["best_naive_key"]), pi_star, t)

        verify_rows = [
            [
                f"{t['chk1_name']}<br>{t['chk1_detail'].format(se=c1['se'])}",
                f"{c1['ref']:.5%}",
                f"{c1['sim']:.5%}",
                f"{c1['err']:.5%}",
                f"<= {c1['tol']:.5%}",
                badge(bool(c1["pass"])),
            ],
            [
                f"{t['chk2_name']}<br>{t['chk2_detail'].format(foc=c2['foc'])}",
                f"{c2['ref']:.8f}",
                f"{c2['sim']:.8f}",
                f"{c2['err']:.2e}",
                f"<= {c2['tol']:.2e}",
                badge(bool(c2["pass"])),
            ],
            [
                f"{t['chk3_name']}<br>{t['chk3_detail'].format(best_name=best_naive_label)}",
                f"{c3['best_naive_ce']:.4%}",
                f"{c3['opt_ce']:.4%}",
                f"{c3['advantage']:+.4%}",
                ">= 0.0000%",
                badge(bool(c3["pass"])),
            ],
            [
                f"{t['chk4_name']}<br>{t['chk4_detail'].format(total_pts=c4['total_points'], bad_pts=c4['bad_points'])}",
                "> $0.00k",
                f"${c4['min_wealth']:.4f}k",
                f"{c4['bad_points']} bad",
                "min W_t > 0",
                badge(bool(c4["pass"])),
            ],
            [
                f"{t['chk5_name']}<br>{t['chk5_detail'].format(kerr=c5['kappa_err_near'])}",
                f"{c5['ref_kelly']:.6f}",
                f"{c5['pi_near_one']:.6f}",
                f"{c5['err_near']:.2e}",
                f"<= {c5['tol']:.2e}",
                badge(bool(c5["pass"])),
            ],
        ]

        render_md_table(
            headers=[
                t["vcol_check"],
                t["vcol_ref"],
                t["vcol_sim"],
                t["vcol_err"],
                t["vcol_tol"],
                t["vcol_status"],
            ],
            rows=verify_rows,
            align=["left", "right", "right", "right", "right", "center"],
        )

        st.markdown("---")
        col_left, col_right = st.columns([1.25, 1.0])

        with col_left:
            st.subheader(t["verify_ce_table_title"])
            ce_opt_sim = float(policies["optimal"]["ce_sim"])
            ce_rows = []
            for key in POLICY_KEYS:
                p = policies[key]
                ce_a = float(p["ce_ana"])
                ce_s = float(p["ce_sim"])
                gap = ce_opt_sim - ce_s
                ok = True if key == "optimal" else bool(c3["per_policy_pass"][key])
                ce_rows.append(
                    [
                        policy_display_name(key, pi_star, t),
                        f"{ce_a:.4%}",
                        f"{ce_s:.4%}",
                        f"{abs(ce_s - ce_a):.4%}",
                        f"{gap:+.4%}",
                        badge(ok),
                    ]
                )
            render_md_table(
                headers=[
                    t["vce_col_policy"],
                    t["vce_col_ana"],
                    t["vce_col_sim"],
                    t["vce_col_mcerr"],
                    t["vce_col_gap"],
                    t["vce_col_status"],
                ],
                rows=ce_rows,
                align=["left", "right", "right", "right", "right", "center"],
            )

        with col_right:
            st.subheader(t["verify_kelly_table_title"])
            kelly_rows = [
                [
                    f"{row['gamma']:.6f}",
                    f"{row['pi']:.6f}",
                    f"{row['pi_err']:.2e}",
                    f"{row['kappa']:.6f}",
                    f"{row['kappa_err']:.2e}",
                ]
                for row in c5["convergence"]
            ]
            render_md_table(
                headers=[
                    t["vk_col_gamma"],
                    t["vk_col_pi"],
                    t["vk_col_pi_err"],
                    t["vk_col_kappa"],
                    t["vk_col_k_err"],
                ],
                rows=kelly_rows,
                align=["right", "right", "right", "right", "right"],
            )

            with st.expander(t["verify_notes_title"], expanded=True):
                st.markdown(t["verify_notes_body"])

        # --- Round 4 uniform summary panel (rendered in the slot at the top) ---
        with verification_panel_slot.container():
            render_verification_panel(
                [
                    VerificationCheck(
                        name_en="Mean log-wealth growth matches analytic rate",
                        name_zh="模拟平均对数财富增长与解析增长率一致",
                        passed=bool(c1["pass"]),
                        expected=f"{c1['ref']:.5%}",
                        actual=f"{c1['sim']:.5%}",
                        tolerance=f"<= {c1['tol']:.5%} (4 SE)",
                        detail_en=(
                            f"abs err {c1['err']:.5%}, SE = {c1['se']:.4%}"
                        ),
                        detail_zh=f"绝对误差 {c1['err']:.5%}，标准误 SE = {c1['se']:.4%}",
                    ),
                    VerificationCheck(
                        name_en="Optimal weight π* matches closed form",
                        name_zh="最优风险权重 π* 匹配闭式解",
                        passed=bool(c2["pass"]),
                        expected=float(c2["ref"]),
                        actual=float(c2["sim"]),
                        tolerance=float(c2["tol"]),
                        detail_en=(
                            f"π* = (μ − r)/(γσ²); abs err {c2['err']:.2e}, "
                            f"FOC residual {c2['foc']:.2e}"
                        ),
                        detail_zh=(
                            f"π* = (μ − r)/(γσ²)；绝对误差 {c2['err']:.2e}，"
                            f"一阶条件残差 {c2['foc']:.2e}"
                        ),
                    ),
                    VerificationCheck(
                        name_en=(
                            "Optimal-policy CE growth at least every "
                            "naive policy"
                        ),
                        name_zh="最优策略 CE 增长不低于全部朴素基准策略",
                        passed=bool(
                            c3["pass"]
                            and all(
                                bool(x)
                                for x in c3["per_policy_pass"].values()
                            )
                        ),
                        expected=f">= {c3['best_naive_ce']:.4%} (best naive)",
                        actual=f"{c3['opt_ce']:.4%}",
                        tolerance=">= each naive CE − 1e-12 (page badge)",
                        detail_en=(
                            f"advantage {c3['advantage']:+.4%} vs strongest "
                            f"naive benchmark ({best_naive_label}); simulated CE"
                        ),
                        detail_zh=(
                            f"相对最强朴素基准（{best_naive_label}）优势 "
                            f"{c3['advantage']:+.4%}；模拟 CE"
                        ),
                    ),
                    VerificationCheck(
                        name_en="Wealth strictly positive on all simulated paths",
                        name_zh="所有模拟路径财富严格为正",
                        passed=bool(c4["pass"]),
                        expected="> $0.00k, 0 bad points",
                        actual=(
                            f"min ${c4['min_wealth']:.4f}k, "
                            f"{c4['bad_points']} bad"
                        ),
                        tolerance="min W_t > 0",
                        detail_en=(
                            f"{c4['total_points']:,} simulated points across "
                            f"all 4 policies"
                        ),
                        detail_zh=f"4 种策略共 {c4['total_points']:,} 个模拟时间节点",
                    ),
                    VerificationCheck(
                        name_en="γ → 1 recovers myopic Kelly-like weight",
                        name_zh="γ → 1 还原近视凯利权重",
                        passed=bool(c5["pass"]),
                        expected=float(c5["ref_kelly"]),
                        actual=float(c5["pi_near_one"]),
                        tolerance=float(c5["tol"]),
                        detail_en=(
                            f"π*(1 + 1e-6) vs (μ − r)/σ², abs err "
                            f"{c5['err_near']:.2e}; κ*(1 + 1e-6) vs ρ err "
                            f"{c5['kappa_err_near']:.2e} (detail row)"
                        ),
                        detail_zh=(
                            f"π*(1 + 1e-6) 对比 (μ − r)/σ²，绝对误差 "
                            f"{c5['err_near']:.2e}；κ*(1 + 1e-6) 对比 ρ 误差 "
                            f"{c5['kappa_err_near']:.2e}（明细行）"
                        ),
                    ),
                ],
                lang=lang_choice,
                show_heading=False,
            )


if __name__ == "__main__":
    run_with_state_persistence(main, "lab40", PERSISTED_PARAMS)
