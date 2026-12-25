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
from mc_lab.state_store import NO_DEFAULT, run_with_state_persistence  # noqa: E402

# R5 cross-page edit persistence allowlist: session key -> default
# (NO_DEFAULT = page init/default applies; "*" = dynamic key prefix;
# language value is carried by canonical flab::lang, default declares style).
PERSISTED_PARAMS = {
    'flab::w::lab37::lang': "en",
    'flab::w::lab37::selected_preset': NO_DEFAULT,
    'flab::w::lab37::a': 0.1,
    'flab::w::lab37::sigma': 0.012,
    'flab::w::lab37::swaption_type': 'payer',
    'flab::w::lab37::T0': 2.0,
    'flab::w::lab37::tenor': 5.0,
    'flab::w::lab37::freq': 2,
    'flab::w::lab37::use_atm': True,
    'flab::w::lab37::notional': 1000000.0,
    'flab::w::lab37::use_atm_bond': True,
    'flab::w::lab37::n_paths': 20000,
    'flab::w::lab37::n_steps': 40,
}
from mc_lab.stats_helpers import norm_cdf  # noqa: E402

SEED = 42

# Configure Matplotlib fonts with graceful CJK fallback
plt.rcParams["font.sans-serif"] = [
    "PingFang SC",
    "Hiragino Sans GB",
    "Microsoft YaHei",
    "SimHei",
    "Noto Sans CJK SC",
    "WenQuanYi Micro Hei",
    "DejaVu Sans",
]
plt.rcParams["axes.unicode_minus"] = False

# ==============================================================================
# Bilingual Translations (Every key exists in BOTH "en" and "zh")
# ==============================================================================
TRANSLATIONS: dict[str, dict[str, str]] = {
    "en": {
        "page_title": "#37 · Hull–White",
        "app_title": "#37 · Hull–White",
        "app_subtitle": (
            "Interactive 1-factor Hull-White short-rate workbench calibrated to a "
            "Nelson-Siegel yield curve, featuring closed-form bond pricing, "
            "Jamshidian swaption decomposition, exact Monte Carlo cross-checks "
            "(seed 42), and automated mathematical verification."
        ),
        "lang_label": "Language / 语言",
        "sidebar_controls": "Model & Contract Controls",
        "preset_label": "Nelson-Siegel Curve Preset",
        "preset_normal": "Normal Upward",
        "preset_inverted": "Inverted",
        "preset_flat": "Flat",
        "preset_humped": "Humped",
        "sec_ns": "1. Initial Curve (Nelson-Siegel)",
        "beta0_label": "Level β₀ (long-term rate)",
        "beta1_label": "Slope β₁ (short minus long)",
        "beta2_label": "Curvature β₂ (medium-term hump)",
        "tau_label": "Decay scale τ (years)",
        "sec_hw": "2. Hull-White Dynamics",
        "a_label": "Mean reversion a",
        "sigma_label": "Short-rate volatility σ",
        "sec_swaption": "3. European Swaption",
        "swaption_type_label": "Swaption Type",
        "type_payer": "Payer (pay fixed, receive floating)",
        "type_receiver": "Receiver (receive fixed, pay floating)",
        "expiry_label": "Option expiry T₀ (years)",
        "tenor_label": "Underlying swap tenor (years)",
        "freq_label": "Swap payment frequency",
        "freq_1": "Annual (1/yr)",
        "freq_2": "Semi-annual (2/yr)",
        "freq_4": "Quarterly (4/yr)",
        "use_atm_label": "Use ATM par swap rate as strike",
        "strike_label": "Fixed swap strike K_swap",
        "notional_label": "Swap notional N",
        "sec_zcb_opt": "4. Standalone ZCB Option (Parity Check)",
        "bond_mat_label": "Underlying bond maturity T_bond (years)",
        "use_atm_bond_label": "Use ATM forward bond price as strike",
        "bond_strike_label": "Bond option strike K_bond",
        "sec_mc": "5. Monte Carlo Settings",
        "mc_paths_label": "Antithetic paths M (even)",
        "mc_steps_label": "Time steps to T₀",
        "mc_seed_note": "Deterministic RNG fixed at seed = 42 (antithetic exact Gaussian transitions).",
        "sidebar_verif_header": "Verification Status",
        "verif_all_pass": "All {passed}/{total} verification checks PASSED",
        "verif_some_fail": "{passed}/{total} verification checks passed",
        "warn_negative_r0": (
            "Note: Initial short rate r₀ = {r0:.2f}% is negative. Hull-White is a "
            "Gaussian short-rate model and handles negative interest rates natively."
        ),
        "err_invalid_params": (
            "Please ensure τ > 0, a > 0, σ ≥ 0, T₀ > 0, swap tenor > 0, notional > 0, and K_bond > 0."
        ),
        "err_bond_mat": (
            "Standalone ZCB maturity T_bond must be strictly greater than option expiry T₀."
        ),
        "tab_curve": "1. Curve & θ(t) Calibration",
        "tab_paths": "2. Paths & Bond Options",
        "tab_swaption": "3. Swaption (Jamshidian vs MC)",
        "tab_regimes": "4. Limiting Regimes (σ→0, large a)",
        "tab_verify": "5. Verification Panel",
        "curve_intro": (
            "Plain-language view: Today's bond market gives us a full yield curve. "
            "Instead of letting the Hull-White model drift wherever it likes, we solve "
            "for a time-dependent drift target θ(t) directly from the Nelson-Siegel "
            "forward curve so the model's zero-coupon bond prices match today's curve "
            "exactly at every maturity."
        ),
        "curve_math_title": "Model Dynamics & Exact Calibration Equations",
        "kpi_r0": "Initial Short Rate r₀",
        "kpi_y10": "10Y Zero Yield y(10)",
        "kpi_p10": "10Y Discount Factor P(0,10)",
        "kpi_max_err": "Max Curve Repricing Error",
        "chart_yield_title": "Nelson-Siegel Curve & Hull-White Mean Path",
        "chart_theta_title": "Calibrated Drift θ(t) & Bond Curve Fit",
        "axis_maturity": "Maturity / Time t (years)",
        "axis_rate_pct": "Rate (%)",
        "axis_theta": "Drift θ(t) (%/yr)",
        "axis_price": "Zero-Coupon Bond Price P(0, T)",
        "lbl_zero_yield": "Zero yield y(t)",
        "lbl_inst_fwd": "Instantaneous forward f(0,t)",
        "lbl_psi": "HW mean E[r(t)] = ψ(t)",
        "lbl_theta": "Calibrated θ(t)",
        "lbl_market_p": "Market NS P(0,T)",
        "lbl_ode_p": "HW Riccati-ODE P(0,T)",
        "curve_table_title": "Initial Curve & Calibration Diagnostics Across Maturities",
        "col_T": "T (yr)",
        "col_zero_y": "Zero Yield",
        "col_fwd": "Inst. Fwd f(0,T)",
        "col_theta": "θ(T)",
        "col_p_mkt": "Market P(0,T)",
        "col_p_hw": "HW Closed-Form",
        "col_p_ode": "HW θ-Integral",
        "col_abs_err": "Max Abs Error",
        "paths_intro": (
            "Plain-language view: Under Hull-White, the short rate r(t) is pulled "
            "toward the calibrated mean ψ(t) at speed a while experiencing random "
            "Gaussian shocks of size σ. Because the joint transition of r(t) and its "
            "time integral ∫r(s)ds is exact bivariate Gaussian, our Monte Carlo "
            "simulation has zero time-discretization bias."
        ),
        "kpi_mean_rT0": "Analytical E[r(T₀)]",
        "kpi_std_rT0": "Analytical Std[r(T₀)]",
        "kpi_mc_pT0": "MC Discount Factor E[D(0,T₀)]",
        "kpi_mkt_pT0": "Exact Market P(0,T₀)",
        "chart_paths_title": "Simulated Short-Rate Paths (Seed 42) & 90% Band",
        "chart_dist_title": "Terminal Short Rate r(T₀): MC Histogram vs Exact Gaussian",
        "axis_time": "Time t (years)",
        "axis_short_rate_pct": "Short Rate r(t) (%)",
        "axis_density": "Probability Density",
        "lbl_sample_paths": "Sample paths (30 shown)",
        "lbl_band_90": "Exact 5%–95% band",
        "lbl_theo_mean": "Exact mean ψ(t)",
        "lbl_mc_mean": "MC sample mean",
        "lbl_mc_hist": "Simulated r(T₀)",
        "lbl_theo_pdf": "Exact Gaussian PDF",
        "zcb_opt_header": "Closed-Form Zero-Coupon Bond Option & Put-Call Parity",
        "zcb_opt_explain": (
            "A European option expiring at T₀ on a zero-coupon bond maturing at T_bond "
            "has a Black-Scholes-like closed form because ln P(T₀, T_bond) is Gaussian. "
            "By no-arbitrage, Call − Put must equal P(0, T_bond) − K·P(0, T₀)."
        ),
        "kpi_zbc": "Bond Call ZBC",
        "kpi_zbp": "Bond Put ZBP",
        "kpi_sigma_p": "Bond Price Vol σ_P",
        "kpi_parity_err": "Put-Call Parity Residual",
        "zcb_parity_detail": (
            "Put-Call Parity check: ZBC − ZBP = {lhs:.10f} vs "
            "P(0, T_bond) − K·P(0, T₀) = {rhs:.10f} (residual = {err:.2e})."
        ),
        "swaption_intro": (
            "Plain-language view: A European swaption is an option to enter a fixed-for-floating "
            "interest-rate swap at expiry T₀. Equivalent to an option on a coupon-bearing bond, "
            "it seems hard at first because many cash flows move together. Jamshidian's insight "
            "is that in a 1-factor model every bond price falls monotonically with r(T₀), so there "
            "is a single critical rate r* where the swap breaks even — splitting the swaption into "
            "an exact sum of zero-coupon bond options."
        ),
        "jamshidian_explain": "Jamshidian Decomposition Formula",
        "kpi_par_rate": "ATM Par Swap Rate",
        "kpi_r_star": "Critical Rate r*",
        "kpi_jam_price": "Jamshidian Price",
        "kpi_mc_price": "Monte Carlo Price (Seed 42)",
        "kpi_z_score": "MC vs Jamshidian |z|-score",
        "chart_jam_root_title": "Jamshidian Root Finding: Coupon Bond Value vs r(T₀)",
        "chart_decomp_title": "Jamshidian Component Contributions by Payment Date",
        "chart_conv_title": "Monte Carlo Convergence to Jamshidian (Seed 42)",
        "axis_r_T0": "Short Rate at Expiry r(T₀) (%)",
        "axis_coupon_bond": "Coupon Bond Value Σ cᵢ P(T₀, Tᵢ)",
        "axis_pay_date": "Swap Payment Date Tᵢ (years)",
        "axis_contrib": "Weighted Option Value",
        "axis_mc_paths": "Number of Antithetic Paths M",
        "axis_swaption_price": "Swaption Price",
        "lbl_coupon_bond_curve": "Coupon bond value g(r)",
        "lbl_strike_1": "Par strike = 1.0",
        "lbl_r_star": "Critical root r*",
        "lbl_exercise_zone": "In-the-money region",
        "lbl_jam_line": "Jamshidian exact",
        "lbl_mc_est": "MC running mean",
        "lbl_mc_ci": "MC ±1.96 SE (95% CI)",
        "decomp_table_title": "Jamshidian Zero-Coupon Bond Option Breakdown",
        "col_Ti": "Tᵢ (yr)",
        "col_tau_i": "Accrual τᵢ",
        "col_ci": "Cash Flow cᵢ",
        "col_Xi": "Strike Xᵢ = P(T₀,Tᵢ;r*)",
        "col_sigP": "Bond Vol σ_P",
        "col_zcb_opt": "Unit ZCB Option",
        "col_weighted": "Contribution (N·cᵢ·Opt)",
        "swaption_parity_note": (
            "Swaption Put-Call Parity: Payer ({payer:,.2f}) − Receiver ({receiver:,.2f}) = "
            "{lhs:,.2f} vs Forward Payer Swap = {rhs:,.2f} (residual = {err:.2e})."
        ),
        "regimes_intro": (
            "Plain-language view: Two physical limits reveal how Hull-White behaves. "
            "(1) As volatility σ → 0, randomness vanishes, convexity adjustments disappear, "
            "and bond prices converge to exp(−∫ f(0,u)du). "
            "(2) As mean reversion a becomes very large, any random shock is pulled back "
            "almost instantly, collapsing short-rate variance and reducing swaption prices "
            "to their deterministic intrinsic value."
        ),
        "chart_vol_sweep_title": "Zero-Volatility Limit (σ → 0)",
        "chart_a_sweep_title": "High Mean-Reversion Limit (a → large)",
        "axis_sigma_pct": "Volatility σ (%, log scale)",
        "axis_mean_rev_a": "Mean Reversion a (log scale)",
        "axis_fwd_bond_err": "|P(T₀,Tₙ) − exp(−∫f du)|",
        "axis_swaption_tv": "Swaption Time Value / N",
        "axis_std_rT0_bps": "Std[r(T₀)] (bps)",
        "lbl_bond_conv_err": "Forward bond convexity error",
        "lbl_swaption_tv": "Swaption time value / N",
        "lbl_std_rT0": "Terminal rate Std[r(T₀)] (bps)",
        "regimes_takeaways": (
            "Both diagnostic curves follow clean power-law scaling: forward bond convexity "
            "scales as O(σ²), while for large a the terminal rate standard deviation scales "
            "as σ / √(2a) and bond-option volatility decays even faster as O(a^(-3/2))."
        ),
        "verify_intro": (
            "Automated mathematical verification suite evaluated live on your current "
            "parameters (all Monte Carlo tests use deterministic seed = 42). Every test "
            "reports computed value, reference value, error metric, and pass/fail status."
        ),
        "verify_status_pass": "ALL VERIFICATION CHECKS PASSED",
        "verify_status_fail": "ONE OR MORE VERIFICATION CHECKS NEED ATTENTION",
        "col_check": "Verification Check",
        "col_computed": "Computed Value",
        "col_reference": "Reference Value",
        "col_error": "Error / Metric",
        "col_tol": "Pass Criterion",
        "col_status": "Status",
        "status_pass": "PASS",
        "status_fail": "FAIL",
        "chk_curve_closed": "1a. Curve repricing (closed-form P_HW vs P_M)",
        "chk_curve_ode": "1b. Curve repricing (θ(t) Riccati-integral vs P_M)",
        "chk_jam_mc": "2. Swaption: Jamshidian vs Monte Carlo (seed 42)",
        "chk_vol_zero_fwd": "3a. σ → 0 limit: P(T₀,Tₙ) vs exp(−∫_{T₀}^{Tₙ} f du)",
        "chk_vol_zero_ode": "3b. σ → 0 limit: P_θ(0,Tₙ) vs exp(−∫_0^{Tₙ} f du)",
        "chk_high_a_std": "4a. Large a (a=100): rate dispersion Std[r(T₀)]",
        "chk_high_a_tv": "4b. Large a (a=100): swaption time value / N",
        "chk_bond_parity": "5a. Put-call parity on ZCB options (max residual)",
        "chk_swaption_parity": "5b. Put-call parity on swaptions (Payer − Receiver)",
        "verify_notes_header": "How Each Verification Check Works",
        "verify_notes_body": (
            "- **Checks 1a & 1b**: Verifies both the closed-form affine bond formula and an "
            "independent composite Gauss-Legendre integration of the calibrated θ(t) Riccati "
            "ODE against the Nelson-Siegel market bond curve across maturities 0.5Y–20Y.\n"
            "- **Check 2**: Compares the exact Jamshidian swaption price against exact-transition "
            "antithetic Monte Carlo (seed 42) and checks that the discrepancy lies within "
            "Monte Carlo sampling uncertainty (≤ 2.5 SE; standard 95% CI is ±1.96 SE).\n"
            "- **Checks 3a & 3b**: Evaluates the model at σ = 1e−7 to confirm bond prices "
            "converge to exp(−∫ f(0,u)du) with convexity adjustments vanishing at O(σ²).\n"
            "- **Checks 4a & 4b**: Evaluates the model at a = 100 to verify short-rate standard "
            "deviation collapses and swaption prices converge to deterministic intrinsic value.\n"
            "- **Checks 5a & 5b**: Verifies no-arbitrage put-call parity across all Jamshidian "
            "constituent bond options, the standalone ZCB option, and payer vs receiver swaptions."
        ),
    },
    "zh": {
        "page_title": "#37 · Hull-White 利率模型",
        "app_title": "#37 · Hull-White 利率模型",
        "app_subtitle": (
            "基于 Nelson-Siegel 初始收益率曲线校准的单因子 Hull-White 短期利率交互式实验平台，"
            "涵盖零息债券闭式定价、Jamshidian 互换期权分解、精确蒙特卡洛交叉验证（种子 42）"
            "以及自动化数学验证面板。"
        ),
        "lang_label": "Language / 语言",
        "sidebar_controls": "模型与合约参数",
        "preset_label": "Nelson-Siegel 曲线预设",
        "preset_normal": "正常向上倾斜",
        "preset_inverted": "倒挂曲线",
        "preset_flat": "平坦曲线",
        "preset_humped": "驼峰曲线",
        "sec_ns": "1. 初始收益率曲线（Nelson-Siegel）",
        "beta0_label": "水平参数 β₀（长期利率）",
        "beta1_label": "斜率参数 β₁（短端减长端）",
        "beta2_label": "曲率参数 β₂（中期凸起）",
        "tau_label": "衰减尺度 τ（年）",
        "sec_hw": "2. Hull-White 模型参数",
        "a_label": "均值回归速度 a",
        "sigma_label": "短期利率波动率 σ",
        "sec_swaption": "3. 欧式互换期权（Swaption）",
        "swaption_type_label": "互换期权类型",
        "type_payer": "支付者（付固定、收浮动）",
        "type_receiver": "接收者（收固定、付浮动）",
        "expiry_label": "期权到期日 T₀（年）",
        "tenor_label": "标的互换期限（年）",
        "freq_label": "互换付息频率",
        "freq_1": "按年（1次/年）",
        "freq_2": "按半年（2次/年）",
        "freq_4": "按季度（4次/年）",
        "use_atm_label": "使用平值（ATM）平价互换利率作为执行利率",
        "strike_label": "固定执行利率 K_swap",
        "notional_label": "名义本金 N",
        "sec_zcb_opt": "4. 单只零息债券期权（平价检验）",
        "bond_mat_label": "标的零息债到期日 T_bond（年）",
        "use_atm_bond_label": "使用平值远期债券价格作为执行价",
        "bond_strike_label": "债券期权执行价 K_bond",
        "sec_mc": "5. 蒙特卡洛模拟设置",
        "mc_paths_label": "对偶抽样路径数 M（偶数）",
        "mc_steps_label": "至 T₀ 的时间步数",
        "mc_seed_note": "固定随机数种子 seed = 42（采用无离散误差的精确二维高斯转移与对偶变量）。",
        "sidebar_verif_header": "验证状态概览",
        "verif_all_pass": "全部 {passed}/{total} 项数学验证已通过",
        "verif_some_fail": "已通过 {passed}/{total} 项数学验证",
        "warn_negative_r0": (
            "提示：当前初始短期利率 r₀ = {r0:.2f}% 为负值。Hull-White 属于高斯短期利率模型，"
            "天然支持负利率环境。"
        ),
        "err_invalid_params": (
            "请确保 τ > 0、a > 0、σ ≥ 0、T₀ > 0、互换期限 > 0、名义本金 > 0 且 K_bond > 0。"
        ),
        "err_bond_mat": "单只零息债到期日 T_bond 必须严格大于期权到期日 T₀。",
        "tab_curve": "1. 曲线与 θ(t) 校准",
        "tab_paths": "2. 路径模拟与债券期权",
        "tab_swaption": "3. 互换期权（Jamshidian 与 MC）",
        "tab_regimes": "4. 极限情形（σ→0 与大 a）",
        "tab_verify": "5. 数学验证面板",
        "curve_intro": (
            "直观理解：今天的债券市场已经给出了完整的收益率曲线。为了不让模型价格偏离市场，"
            "Hull-White 模型根据 Nelson-Siegel 瞬时远期利率曲线反推出随时间变化的漂移项 θ(t)，"
            "从而保证模型在 t=0 时刻对任意期限零息债券的定价都精确匹配当前市场曲线。"
        ),
        "curve_math_title": "模型随机微分方程与精确校准公式",
        "kpi_r0": "初始短期利率 r₀",
        "kpi_y10": "10年期零息收益率 y(10)",
        "kpi_p10": "10年期折现因子 P(0,10)",
        "kpi_max_err": "曲线重定价最大误差",
        "chart_yield_title": "Nelson-Siegel 曲线与 Hull-White 均值路径",
        "chart_theta_title": "校准漂移项 θ(t) 与债券曲线拟合",
        "axis_maturity": "期限 / 时间 t（年）",
        "axis_rate_pct": "利率（%）",
        "axis_theta": "漂移项 θ(t)（%/年）",
        "axis_price": "零息债券价格 P(0, T)",
        "lbl_zero_yield": "零息收益率 y(t)",
        "lbl_inst_fwd": "瞬时远期利率 f(0,t)",
        "lbl_psi": "HW 期望路径 E[r(t)] = ψ(t)",
        "lbl_theta": "校准漂移项 θ(t)",
        "lbl_market_p": "市场 NS 曲线 P(0,T)",
        "lbl_ode_p": "HW Riccati 积分 P(0,T)",
        "curve_table_title": "各期限初始收益率曲线与校准精度诊断",
        "col_T": "期限 T（年）",
        "col_zero_y": "零息收益率",
        "col_fwd": "瞬时远期 f(0,T)",
        "col_theta": "θ(T)",
        "col_p_mkt": "市场 P(0,T)",
        "col_p_hw": "HW 闭式解",
        "col_p_ode": "HW θ 积分",
        "col_abs_err": "最大绝对误差",
        "paths_intro": (
            "直观理解：在 Hull-White 模型中，短期利率 r(t) 以速度 a 向校准均值路径 ψ(t) 回归，"
            "同时受到强度为 σ 的高斯随机扰动。由于 r(t) 与其时间积分 ∫r(s)ds 的联合分布是精确"
            "二维正态分布，我们的蒙特卡洛模拟完全没有时间离散化偏差。"
        ),
        "kpi_mean_rT0": "解析期望 E[r(T₀)]",
        "kpi_std_rT0": "解析标准差 Std[r(T₀)]",
        "kpi_mc_pT0": "MC 折现因子 E[D(0,T₀)]",
        "kpi_mkt_pT0": "市场精确 P(0,T₀)",
        "chart_paths_title": "模拟短期利率路径（种子 42）与 90% 置信带",
        "chart_dist_title": "到期短期利率 r(T₀)：MC 直方图与精确高斯密度",
        "axis_time": "时间 t（年）",
        "axis_short_rate_pct": "短期利率 r(t)（%）",
        "axis_density": "概率密度",
        "lbl_sample_paths": "样本路径（展示 30 条）",
        "lbl_band_90": "精确 5%–95% 分位带",
        "lbl_theo_mean": "理论均值 ψ(t)",
        "lbl_mc_mean": "MC 样本均值",
        "lbl_mc_hist": "模拟 r(T₀) 分布",
        "lbl_theo_pdf": "精确高斯密度曲线",
        "zcb_opt_header": "零息债券欧式期权闭式定价与看涨-看跌平价检验",
        "zcb_opt_explain": (
            "由于到期日 T₀ 时零息债对数价格 ln P(T₀, T_bond) 服从正态分布，零息债欧式期权具有"
            "类似 Black-Scholes 的精确闭式解。根据无套利原理，看涨减看跌必须严格等于 "
            "P(0, T_bond) − K·P(0, T₀)。"
        ),
        "kpi_zbc": "债券看涨期权 ZBC",
        "kpi_zbp": "债券看跌期权 ZBP",
        "kpi_sigma_p": "债券价格波动率 σ_P",
        "kpi_parity_err": "平价关系残差",
        "zcb_parity_detail": (
            "看涨-看跌平价核验：ZBC − ZBP = {lhs:.10f}，理论值 "
            "P(0, T_bond) − K·P(0, T₀) = {rhs:.10f}（残差 = {err:.2e}）。"
        ),
        "swaption_intro": (
            "直观理解：欧式互换期权是在到期日 T₀ 进入一份固定换浮动利率互换的权利，本质上是附息"
            "债券上的期权。Jamshidian 的巧妙之处在于：在单因子模型中，所有期限的零息债价格都随"
            "短期利率 r(T₀) 严格单调递减，因此存在唯一的临界利率 r* 使互换价值恰好为零，从而把"
            "整个互换期权精确拆解为一组零息债券期权之和。"
        ),
        "jamshidian_explain": "Jamshidian 精确分解公式",
        "kpi_par_rate": "平值（ATM）互换利率",
        "kpi_r_star": "临界短期利率 r*",
        "kpi_jam_price": "Jamshidian 精确价格",
        "kpi_mc_price": "蒙特卡洛价格（种子 42）",
        "kpi_z_score": "MC 与解析解 |z| 统计量",
        "chart_jam_root_title": "Jamshidian 求根：附息债券价值随 r(T₀) 变化",
        "chart_decomp_title": "各付息日零息债券期权贡献拆解",
        "chart_conv_title": "蒙特卡洛估计随路径数向 Jamshidian 收敛（种子 42）",
        "axis_r_T0": "期权到期时短期利率 r(T₀)（%）",
        "axis_coupon_bond": "附息债券价值 Σ cᵢ P(T₀, Tᵢ)",
        "axis_pay_date": "互换付息日 Tᵢ（年）",
        "axis_contrib": "加权期权价值贡献",
        "axis_mc_paths": "对偶路径总数 M",
        "axis_swaption_price": "互换期权价格",
        "lbl_coupon_bond_curve": "附息债券价值 g(r)",
        "lbl_strike_1": "面值执行线 = 1.0",
        "lbl_r_star": "临界根 r*",
        "lbl_exercise_zone": "实值行权区域",
        "lbl_jam_line": "Jamshidian 精确值",
        "lbl_mc_est": "MC 累计均值",
        "lbl_mc_ci": "MC ±1.96 标准误（95% 区间）",
        "decomp_table_title": "Jamshidian 零息债券期权逐期拆解明细",
        "col_Ti": "付息日 Tᵢ（年）",
        "col_tau_i": "计息期 τᵢ",
        "col_ci": "现金流 cᵢ",
        "col_Xi": "拆解执行价 Xᵢ",
        "col_sigP": "债券波动率 σ_P",
        "col_zcb_opt": "单位债券期权价",
        "col_weighted": "加权贡献 (N·cᵢ·Opt)",
        "swaption_parity_note": (
            "互换期权平价检验：支付者（{payer:,.2f}）− 接收者（{receiver:,.2f}）= "
            "{lhs:,.2f}，远期支付者互换价值 = {rhs:,.2f}（残差 = {err:.2e}）。"
        ),
        "regimes_intro": (
            "直观理解：两个极限情形最能揭示 Hull-White 模型的物理含义。"
            "（1）当波动率 σ → 0 时，随机性与凸性调整同时消失，债券价格收敛至确定性的 exp(−∫ f(0,u)du)。"
            "（2）当均值回归速度 a 很大时，随机扰动会被瞬间拉回均值路径，利率方差坍缩，"
            "互换期权价格退化为确定性内在价值。"
        ),
        "chart_vol_sweep_title": "零波动率极限（σ → 0）",
        "chart_a_sweep_title": "强均值回归极限（a → 很大）",
        "axis_sigma_pct": "波动率 σ（%，对数刻度）",
        "axis_mean_rev_a": "均值回归速度 a（对数刻度）",
        "axis_fwd_bond_err": "|P(T₀,Tₙ) − exp(−∫f du)|",
        "axis_swaption_tv": "互换期权时间价值 / N",
        "axis_std_rT0_bps": "Std[r(T₀)]（基点 bps）",
        "lbl_bond_conv_err": "远期债券凸性偏差",
        "lbl_swaption_tv": "互换期权时间价值 / N",
        "lbl_std_rT0": "到期利率标准差 Std[r(T₀)]（bps）",
        "regimes_takeaways": (
            "两条诊断曲线均呈现清晰的幂律标度：远期债券凸性偏差按 O(σ²) 收敛至零；"
            "在大 a 极限下，到期利率标准差按 σ/√(2a) 衰减，而债券期权波动率按更快的 O(a^(-3/2)) 衰减。"
        ),
        "verify_intro": (
            "以下自动化数学验证基于当前全部参数实时运行（所有蒙特卡洛测试固定使用随机种子 42），"
            "逐项展示计算值、理论参考值、误差指标及通过状态。"
        ),
        "verify_status_pass": "全部数学验证项通过",
        "verify_status_fail": "存在未通过的验证项，请检查参数",
        "col_check": "验证项目",
        "col_computed": "模型计算值",
        "col_reference": "参考理论值",
        "col_error": "误差 / 统计量",
        "col_tol": "通过标准",
        "col_status": "状态",
        "status_pass": "通过",
        "status_fail": "未通过",
        "chk_curve_closed": "1a. 曲线重定价（HW 闭式解 P_HW 对比 P_M）",
        "chk_curve_ode": "1b. 曲线重定价（θ(t) Riccati 积分对比 P_M）",
        "chk_jam_mc": "2. 互换期权：Jamshidian 对比蒙特卡洛（种子 42）",
        "chk_vol_zero_fwd": "3a. σ → 0 极限：P(T₀,Tₙ) 对比 exp(−∫_{T₀}^{Tₙ} f du)",
        "chk_vol_zero_ode": "3b. σ → 0 极限：P_θ(0,Tₙ) 对比 exp(−∫_0^{Tₙ} f du)",
        "chk_high_a_std": "4a. 大均值回归（a=100）：到期利率标准差 Std[r(T₀)]",
        "chk_high_a_tv": "4b. 大均值回归（a=100）：互换期权时间价值 / N",
        "chk_bond_parity": "5a. 零息债券期权看涨-看跌平价（最大残差）",
        "chk_swaption_parity": "5b. 互换期权平价（支付者 − 接收者）",
        "verify_notes_header": "各项数学验证原理说明",
        "verify_notes_body": (
            "- **检查 1a 与 1b**：同时验证闭式仿射债券公式以及独立对校准后 θ(t) 进行复合 "
            "Gauss-Legendre 积分求解 Riccati 方程的结果，在 0.5–20 年期限网格上与 Nelson-Siegel "
            "市场曲线的误差均小于 1e−10。\n"
            "- **检查 2**：将 Jamshidian 精确互换期权价格与固定种子 42 的精确转移对偶蒙特卡洛结果"
            "对比，验证偏差落在蒙特卡洛标准误合理区间内（≤ 2.5 SE；95% 置信区间为 ±1.96 SE）。\n"
            "- **检查 3a 与 3b**：令 σ = 1e−7，验证债券价格收敛至确定性远期积分 exp(−∫ f(0,u)du)，"
            "凸性调整按 O(σ²) 消失。\n"
            "- **检查 4a 与 4b**：令 a = 100，验证短期利率标准差显著坍缩，互换期权时间价值趋于零，"
            "恢复近确定性利率环境。\n"
            "- **检查 5a 与 5b**：对全部 Jamshidian 分解出的零息债期权、单只零息债期权以及"
            "支付者/接收者互换期权检验无套利看涨-看跌平价关系。"
        ),
    },
}

CURVE_PRESETS: dict[str, tuple[float, float, float, float]] = {
    "normal": (0.045, -0.020, 0.015, 2.0),
    "inverted": (0.032, 0.024, -0.012, 1.5),
    "flat": (0.040, 0.000, 0.000, 2.0),
    "humped": (0.038, -0.018, 0.042, 1.8),
}


# ==============================================================================
# Core Mathematics: Nelson-Siegel Initial Curve
# ==============================================================================
def ns_forward(t: np.ndarray, beta0: float, beta1: float, beta2: float, tau: float) -> np.ndarray:
    """Instantaneous forward rate f^M(0, t) for Nelson-Siegel curve."""
    t_arr = np.asarray(t, dtype=float)
    u = t_arr / tau
    e = np.exp(-u)
    return beta0 + beta1 * e + beta2 * u * e


def ns_forward_deriv(t: np.ndarray, beta0: float, beta1: float, beta2: float, tau: float) -> np.ndarray:
    """Exact time derivative df^M(0, t)/dt for Nelson-Siegel curve."""
    t_arr = np.asarray(t, dtype=float)
    u = t_arr / tau
    e = np.exp(-u)
    return (e / tau) * (beta2 - beta1 - beta2 * u)


def ns_cum_forward(t: np.ndarray, beta0: float, beta1: float, beta2: float, tau: float) -> np.ndarray:
    """Exact integral F(T) = int_0^T f^M(0, u) du."""
    t_arr = np.asarray(t, dtype=float)
    u = t_arr / tau
    one_minus_e = -np.expm1(-u)
    e = np.exp(-u)
    return beta0 * t_arr + beta1 * tau * one_minus_e + beta2 * tau * (one_minus_e - u * e)


def ns_zero_yield(t: np.ndarray, beta0: float, beta1: float, beta2: float, tau: float) -> np.ndarray:
    """Zero-coupon continuously compounded yield y(T) = F(T) / T."""
    t_arr = np.asarray(t, dtype=float)
    scalar = t_arr.ndim == 0
    t_1d = np.atleast_1d(t_arr)
    out = np.empty_like(t_1d, dtype=float)
    small = np.abs(t_1d) < 1e-10
    out[small] = beta0 + beta1
    if np.any(~small):
        ts = t_1d[~small]
        out[~small] = ns_cum_forward(ts, beta0, beta1, beta2, tau) / ts
    return float(out[0]) if scalar else out


def ns_bond_price(t: np.ndarray, beta0: float, beta1: float, beta2: float, tau: float) -> np.ndarray:
    """Market zero-coupon bond price P^M(0, T) = exp(-F(T))."""
    return np.exp(-ns_cum_forward(t, beta0, beta1, beta2, tau))


# ==============================================================================
# Core Mathematics: One-Factor Hull-White Model
# ==============================================================================
def hw_B(t: float, T: np.ndarray, a: float) -> np.ndarray:
    """Affine loading B(t, T) = (1 - exp(-a (T - t))) / a with small-a stability."""
    dt = np.asarray(T, dtype=float) - t
    u = a * dt
    scalar = dt.ndim == 0
    dt_1d = np.atleast_1d(dt)
    u_1d = np.atleast_1d(u)
    out = np.empty_like(dt_1d, dtype=float)
    small = np.abs(u_1d) < 1e-5
    if np.any(small):
        us = u_1d[small]
        out[small] = dt_1d[small] * (1.0 - 0.5 * us + (us ** 2) / 6.0 - (us ** 3) / 24.0)
    if np.any(~small):
        out[~small] = -np.expm1(-u_1d[~small]) / a
    return float(out[0]) if scalar else out


def hw_var_factor(t: np.ndarray, a: float) -> np.ndarray:
    """Compute (1 - exp(-2 a t)) / (2 a) with small-a stability."""
    t_arr = np.asarray(t, dtype=float)
    v = 2.0 * a * t_arr
    scalar = t_arr.ndim == 0
    t_1d = np.atleast_1d(t_arr)
    v_1d = np.atleast_1d(v)
    out = np.empty_like(t_1d, dtype=float)
    small = np.abs(v_1d) < 1e-5
    if np.any(small):
        vs = v_1d[small]
        out[small] = t_1d[small] * (1.0 - 0.5 * vs + (vs ** 2) / 6.0 - (vs ** 3) / 24.0)
    if np.any(~small):
        out[~small] = -np.expm1(-v_1d[~small]) / (2.0 * a)
    return float(out[0]) if scalar else out


def hw_int_B_sq(dt: float, a: float) -> float:
    """
    Exact integral int_0^{dt} B(0, s)^2 ds = (1/a^2) * [dt - 2(1-e^{-a dt})/a + (1-e^{-2a dt})/(2a)].
    Uses a convergent power series for |a*dt| < 0.1 to avoid catastrophic cancellation.
    """
    if dt <= 0.0:
        return 0.0
    u = a * dt
    if abs(u) < 0.1:
        # Series: dt^3 * sum_{k=3}^{14} (-1)^{k-1} * (2^k - 4) / (2 * k!) * u^{k-3}
        total = 0.0
        fact = 2.0  # 2!
        pow2 = 4.0  # 2^2
        u_pow = 1.0
        for k in range(3, 15):
            fact *= k
            pow2 *= 2.0
            sign = 1.0 if (k % 2 == 1) else -1.0
            total += sign * (pow2 - 4.0) / (2.0 * fact) * u_pow
            u_pow *= u
        return (dt ** 3) * total
    num = 2.0 * u - 4.0 * (-math.expm1(-u)) + (-math.expm1(-2.0 * u))
    return (dt ** 3) * num / (2.0 * (u ** 3))


def hw_theta(
    t: np.ndarray,
    a: float,
    sigma: float,
    beta0: float,
    beta1: float,
    beta2: float,
    tau: float,
) -> np.ndarray:
    """Calibrated Hull-White drift function theta(t) from the Nelson-Siegel forward curve."""
    f = ns_forward(t, beta0, beta1, beta2, tau)
    df = ns_forward_deriv(t, beta0, beta1, beta2, tau)
    return df + a * f + (sigma ** 2) * hw_var_factor(t, a)


def hw_psi(
    t: np.ndarray,
    a: float,
    sigma: float,
    beta0: float,
    beta1: float,
    beta2: float,
    tau: float,
) -> np.ndarray:
    """Deterministic short-rate shift psi(t) = E^Q[r_t] = f^M(0, t) + 0.5 * sigma^2 * B(0, t)^2."""
    f = ns_forward(t, beta0, beta1, beta2, tau)
    b0t = hw_B(0.0, t, a)
    return f + 0.5 * (sigma ** 2) * (b0t ** 2)


def hw_int_psi(
    T: float,
    a: float,
    sigma: float,
    beta0: float,
    beta1: float,
    beta2: float,
    tau: float,
) -> float:
    """Exact integral int_0^T psi(s) ds = F(T) + 0.5 * sigma^2 * int_0^T B(0, s)^2 ds."""
    F_T = float(ns_cum_forward(T, beta0, beta1, beta2, tau))
    return F_T + 0.5 * (sigma ** 2) * hw_int_B_sq(T, a)


def hw_log_A(
    t: float,
    T: np.ndarray,
    a: float,
    sigma: float,
    beta0: float,
    beta1: float,
    beta2: float,
    tau: float,
) -> np.ndarray:
    """Exact affine intercept ln A(t, T) for Hull-White zero-coupon bond prices."""
    F_t = float(ns_cum_forward(t, beta0, beta1, beta2, tau))
    F_T = ns_cum_forward(T, beta0, beta1, beta2, tau)
    f_t = float(ns_forward(t, beta0, beta1, beta2, tau))
    B_tT = hw_B(t, T, a)
    vf = float(hw_var_factor(t, a))
    return (F_t - F_T) + B_tT * f_t - 0.5 * (sigma ** 2) * vf * (B_tT ** 2)


def hw_bond_price(
    t: float,
    T: np.ndarray,
    r_t: np.ndarray,
    a: float,
    sigma: float,
    beta0: float,
    beta1: float,
    beta2: float,
    tau: float,
) -> np.ndarray:
    """Closed-form Hull-White zero-coupon bond price P(t, T) = A(t, T) * exp(-B(t, T) * r_t)."""
    log_A = hw_log_A(t, T, a, sigma, beta0, beta1, beta2, tau)
    B_tT = hw_B(t, T, a)
    return np.exp(log_A - B_tT * r_t)


def hw_bond_price_from_theta_ode(
    T: float,
    a: float,
    sigma: float,
    beta0: float,
    beta1: float,
    beta2: float,
    tau: float,
) -> float:
    """
    Independent verification of P(0, T) via composite Gauss-Legendre integration of the
    Riccati ODE using the calibrated theta(s) function directly:
        alpha(0, T) = int_0^T [0.5 * sigma^2 * B(s, T)^2 - theta(s) * B(s, T)] ds
        P_theta(0, T) = exp(alpha(0, T) - B(0, T) * r0).
    """
    if T <= 0.0:
        return 1.0
    n_panels = max(4, min(48, int(math.ceil(max(1.0, a) * T / 1.5))))
    nodes, weights = np.polynomial.legendre.leggauss(16)
    edges = np.linspace(0.0, T, n_panels + 1)
    mid = 0.5 * (edges[:-1] + edges[1:])
    half_h = 0.5 * (edges[1:] - edges[:-1])
    s_grid = mid[:, None] + half_h[:, None] * nodes[None, :]
    w_grid = half_h[:, None] * weights[None, :]

    B_sT = hw_B(0.0, T - s_grid, a)
    th_s = hw_theta(s_grid, a, sigma, beta0, beta1, beta2, tau)
    integrand = 0.5 * (sigma ** 2) * (B_sT ** 2) - th_s * B_sT
    alpha_0T = float(np.sum(w_grid * integrand))
    r0 = beta0 + beta1
    B_0T = float(hw_B(0.0, T, a))
    return math.exp(alpha_0T - B_0T * r0)


# ==============================================================================
# Zero-Coupon Bond Options & Jamshidian Swaption Decomposition
# ==============================================================================
def hw_zcb_option_vol(T0: float, Ti: float, a: float, sigma: float) -> float:
    """Volatility sigma_P(T0, Ti) of ln P(T0, Ti) under the T0-forward measure."""
    if T0 <= 0.0 or Ti <= T0 or sigma <= 0.0:
        return 0.0
    vf = float(hw_var_factor(T0, a))
    B_T0_Ti = float(hw_B(T0, Ti, a))
    return sigma * math.sqrt(max(0.0, vf)) * B_T0_Ti


def hw_zcb_option(
    T0: float,
    Ti: float,
    K: float,
    option_type: str,
    a: float,
    sigma: float,
    beta0: float,
    beta1: float,
    beta2: float,
    tau: float,
) -> tuple[float, float]:
    """
    Closed-form European option price at t=0 on a zero-coupon bond P(T0, Ti) with strike K.
    Returns (price, sigma_P).
    """
    P_T0 = float(ns_bond_price(T0, beta0, beta1, beta2, tau))
    P_Ti = float(ns_bond_price(Ti, beta0, beta1, beta2, tau))
    sig_p = hw_zcb_option_vol(T0, Ti, a, sigma)

    if sig_p < 1e-14 or K <= 0.0:
        if option_type == "call":
            return max(P_Ti - K * P_T0, 0.0), sig_p
        return max(K * P_T0 - P_Ti, 0.0), sig_p

    h = math.log(P_Ti / (P_T0 * K)) / sig_p + 0.5 * sig_p
    if option_type == "call":
        price = P_Ti * norm_cdf(h) - K * P_T0 * norm_cdf(h - sig_p)
    else:
        price = K * P_T0 * norm_cdf(-h + sig_p) - P_Ti * norm_cdf(-h)
    return max(0.0, price), sig_p


def swap_schedule(T0: float, tenor: float, freq: int) -> tuple[np.ndarray, np.ndarray]:
    """Build swap payment dates T_1..T_n and accrual fractions tau_1..tau_n."""
    n_pay = max(1, int(round(tenor * freq)))
    pay_dates = T0 + np.arange(1, n_pay + 1, dtype=float) / float(freq)
    accruals = np.full(n_pay, 1.0 / float(freq), dtype=float)
    return pay_dates, accruals


def par_swap_rate(
    T0: float,
    pay_dates: np.ndarray,
    accruals: np.ndarray,
    beta0: float,
    beta1: float,
    beta2: float,
    tau: float,
) -> float:
    """Forward ATM par swap rate S_par = (P(0, T0) - P(0, Tn)) / sum(tau_i P(0, Ti))."""
    P_T0 = float(ns_bond_price(T0, beta0, beta1, beta2, tau))
    P_pay = ns_bond_price(pay_dates, beta0, beta1, beta2, tau)
    annuity = float(np.sum(accruals * P_pay))
    return (P_T0 - float(P_pay[-1])) / annuity


def forward_payer_swap_value(
    T0: float,
    pay_dates: np.ndarray,
    accruals: np.ndarray,
    K_swap: float,
    notional: float,
    beta0: float,
    beta1: float,
    beta2: float,
    tau: float,
) -> float:
    """Present value of a forward-starting payer swap at t=0."""
    P_T0 = float(ns_bond_price(T0, beta0, beta1, beta2, tau))
    P_pay = ns_bond_price(pay_dates, beta0, beta1, beta2, tau)
    annuity = float(np.sum(accruals * P_pay))
    return notional * (P_T0 - float(P_pay[-1]) - K_swap * annuity)


def jamshidian_r_star(
    T0: float,
    pay_dates: np.ndarray,
    cash_flows: np.ndarray,
    a: float,
    sigma: float,
    beta0: float,
    beta1: float,
    beta2: float,
    tau: float,
) -> float:
    """
    Solve g(r*) = sum_i c_i * A(T0, Ti) * exp(-B(T0, Ti) * r*) = 1 using
    Newton-Raphson on the near-linear function h(r) = ln g(r) = 0.
    """
    log_A = hw_log_A(T0, pay_dates, a, sigma, beta0, beta1, beta2, tau)
    B_vec = hw_B(T0, pay_dates, a)
    log_cA = np.log(cash_flows) + log_A

    r = float(ns_forward(T0, beta0, beta1, beta2, tau))
    for _ in range(50):
        terms = log_cA - B_vec * r
        m = float(np.max(terms))
        w = np.exp(terms - m)
        sum_w = float(np.sum(w))
        h_val = m + math.log(sum_w)
        if abs(h_val) < 1e-14:
            break
        # h'(r) = - sum(w_i * B_i) / sum(w_i)
        h_prime = -float(np.sum(w * B_vec)) / sum_w
        step = h_val / h_prime
        step = max(-0.5, min(0.5, step))
        r -= step
    return r


def hw_swaption_jamshidian(
    T0: float,
    pay_dates: np.ndarray,
    accruals: np.ndarray,
    K_swap: float,
    notional: float,
    swaption_type: str,
    a: float,
    sigma: float,
    beta0: float,
    beta1: float,
    beta2: float,
    tau: float,
) -> dict[str, object]:
    """
    Exact European swaption price via Jamshidian decomposition.
    Payer swaption = N * sum c_i * ZBP(0; T0, Ti, Xi)
    Receiver swaption = N * sum c_i * ZBC(0; T0, Ti, Xi)
    """
    cash_flows = K_swap * accruals.copy()
    cash_flows[-1] += 1.0

    # Guard against negative cash flows if K_swap < 0 (rare edge case)
    if np.any(cash_flows <= 0.0):
        raise ValueError("All coupon-bond cash flows c_i must be strictly positive for Jamshidian.")

    r_star = jamshidian_r_star(T0, pay_dates, cash_flows, a, sigma, beta0, beta1, beta2, tau)
    strikes = hw_bond_price(T0, pay_dates, r_star, a, sigma, beta0, beta1, beta2, tau)

    zcb_type = "put" if swaption_type == "payer" else "call"
    zcb_prices = np.empty_like(pay_dates)
    zcb_vols = np.empty_like(pay_dates)
    zbc_prices = np.empty_like(pay_dates)
    zbp_prices = np.empty_like(pay_dates)

    for idx, (Ti, Xi) in enumerate(zip(pay_dates, strikes, strict=True)):
        c_px, sig_p = hw_zcb_option(T0, float(Ti), float(Xi), "call", a, sigma, beta0, beta1, beta2, tau)
        p_px, _ = hw_zcb_option(T0, float(Ti), float(Xi), "put", a, sigma, beta0, beta1, beta2, tau)
        zbc_prices[idx] = c_px
        zbp_prices[idx] = p_px
        zcb_vols[idx] = sig_p
        zcb_prices[idx] = p_px if zcb_type == "put" else c_px

    contributions = notional * cash_flows * zcb_prices
    total_price = float(np.sum(contributions))

    return {
        "price": total_price,
        "r_star": r_star,
        "cash_flows": cash_flows,
        "strikes": strikes,
        "zcb_vols": zcb_vols,
        "zcb_prices": zcb_prices,
        "zbc_prices": zbc_prices,
        "zbp_prices": zbp_prices,
        "contributions": contributions,
    }


# ==============================================================================
# Exact Bivariate Gaussian Monte Carlo Simulation (Seed 42, Zero Discretization Bias)
# ==============================================================================
def hw_monte_carlo(
    T0: float,
    pay_dates: np.ndarray,
    accruals: np.ndarray,
    K_swap: float,
    notional: float,
    swaption_type: str,
    a: float,
    sigma: float,
    beta0: float,
    beta1: float,
    beta2: float,
    tau: float,
    n_paths: int = 20000,
    n_steps: int = 40,
    seed: int = SEED,
) -> dict[str, object]:
    """
    Simulate Hull-White short rate paths r_t = x_t + psi(t) on [0, T0] using exact
    bivariate Gaussian transitions for (x_{k+1}, int_{t_k}^{t_{k+1}} x_s ds) with
    antithetic variates and deterministic seed = 42.
    """
    half = max(100, n_paths // 2)
    n_eff = 2 * half
    dt = T0 / float(n_steps)
    t_grid = np.linspace(0.0, T0, n_steps + 1)
    psi_grid = hw_psi(t_grid, a, sigma, beta0, beta1, beta2, tau)

    # Exact step transition parameters for (eta_k, xi_k)
    phi = math.exp(-a * dt)
    B_dt = float(hw_B(0.0, dt, a))
    var_eta = (sigma ** 2) * float(hw_var_factor(dt, a))
    var_xi = (sigma ** 2) * hw_int_B_sq(dt, a)
    cov_eta_xi = 0.5 * (sigma ** 2) * (B_dt ** 2)

    if var_eta > 0.0:
        L11 = math.sqrt(var_eta)
        L21 = cov_eta_xi / L11
        L22 = math.sqrt(max(0.0, var_xi - L21 * L21))
    else:
        L11 = 0.0
        L21 = 0.0
        L22 = 0.0

    rng = np.random.default_rng(seed)
    z1_half = rng.standard_normal((half, n_steps))
    z2_half = rng.standard_normal((half, n_steps))
    Z1 = np.vstack([z1_half, -z1_half])
    Z2 = np.vstack([z2_half, -z2_half])

    x = np.zeros(n_eff, dtype=float)
    int_x = np.zeros(n_eff, dtype=float)

    n_plot = min(30, n_eff)
    sample_paths = np.empty((n_plot, n_steps + 1), dtype=float)
    sample_paths[:, 0] = psi_grid[0]
    mc_mean_path = np.empty(n_steps + 1, dtype=float)
    mc_mean_path[0] = psi_grid[0]

    for k in range(n_steps):
        eta = L11 * Z1[:, k]
        xi = L21 * Z1[:, k] + L22 * Z2[:, k]
        int_x += B_dt * x + xi
        x = phi * x + eta
        r_k = x + psi_grid[k + 1]
        sample_paths[:, k + 1] = r_k[:n_plot]
        mc_mean_path[k + 1] = float(np.mean(r_k))

    r_T0 = x + psi_grid[-1]
    int_r = int_x + hw_int_psi(T0, a, sigma, beta0, beta1, beta2, tau)
    disc = np.exp(-int_r)

    # Evaluate coupon bond value at T0 on every path
    cash_flows = K_swap * accruals.copy()
    cash_flows[-1] += 1.0
    log_A = hw_log_A(T0, pay_dates, a, sigma, beta0, beta1, beta2, tau)
    B_vec = hw_B(T0, pay_dates, a)
    P_T0_Ti = np.exp(log_A[None, :] - r_T0[:, None] * B_vec[None, :])
    coupon_bond_val = P_T0_Ti @ cash_flows

    if swaption_type == "payer":
        payoff = notional * np.maximum(1.0 - coupon_bond_val, 0.0)
    else:
        payoff = notional * np.maximum(coupon_bond_val - 1.0, 0.0)

    pv = disc * payoff
    pair_pv = 0.5 * (pv[:half] + pv[half:])
    mc_price = float(np.mean(pair_pv))
    mc_se = float(np.std(pair_pv, ddof=1) / math.sqrt(half))

    # Discount factor cross-check E[D(0, T0)] vs P^M(0, T0)
    pair_disc = 0.5 * (disc[:half] + disc[half:])
    mc_p_T0 = float(np.mean(pair_disc))
    mc_p_T0_se = float(np.std(pair_disc, ddof=1) / math.sqrt(half))

    # Convergence checkpoints across antithetic pairs
    raw_pts = np.unique(np.geomspace(50, half, num=25).astype(int))
    conv_paths = 2 * raw_pts
    conv_means = np.empty(len(raw_pts), dtype=float)
    conv_ses = np.empty(len(raw_pts), dtype=float)
    for idx, m_pairs in enumerate(raw_pts):
        sub = pair_pv[:m_pairs]
        conv_means[idx] = float(np.mean(sub))
        conv_ses[idx] = float(np.std(sub, ddof=1) / math.sqrt(m_pairs))

    return {
        "price": mc_price,
        "se": mc_se,
        "mc_p_T0": mc_p_T0,
        "mc_p_T0_se": mc_p_T0_se,
        "t_grid": t_grid,
        "psi_grid": psi_grid,
        "sample_paths": sample_paths,
        "mc_mean_path": mc_mean_path,
        "r_T0": r_T0,
        "conv_paths": conv_paths,
        "conv_means": conv_means,
        "conv_ses": conv_ses,
        "n_eff": n_eff,
    }


# ==============================================================================
# Automated Verification Suite
# ==============================================================================
def run_verification_suite(
    a: float,
    sigma: float,
    beta0: float,
    beta1: float,
    beta2: float,
    tau: float,
    T0: float,
    pay_dates: np.ndarray,
    accruals: np.ndarray,
    K_swap: float,
    notional: float,
    swaption_type: str,
    T_bond: float,
    K_bond: float,
    jam_res: dict[str, object],
    mc_res: dict[str, object],
) -> list[dict[str, object]]:
    """Run all 5 required verification families (9 concrete quantitative assertions)."""
    checks: list[dict[str, object]] = []
    r0 = beta0 + beta1
    test_mats = np.array([0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 15.0, 20.0])

    # 1a. Initial curve repricing: closed-form P_HW(0, T) vs P^M(0, T)
    p_mkt = ns_bond_price(test_mats, beta0, beta1, beta2, tau)
    p_hw = hw_bond_price(0.0, test_mats, r0, a, sigma, beta0, beta1, beta2, tau)
    err_closed = float(np.max(np.abs(p_hw - p_mkt)))
    checks.append(
        {
            "key": "chk_curve_closed",
            "computed": f"{p_hw[4]:.10f} (5Y)",
            "reference": f"{p_mkt[4]:.10f} (5Y)",
            "error": f"{err_closed:.2e}",
            "tol": "< 1.0e-10",
            "passed": err_closed < 1e-10,
        }
    )

    # 1b. Initial curve repricing: independent theta(t) Riccati-ODE integral vs P^M(0, T)
    p_ode = np.array(
        [hw_bond_price_from_theta_ode(float(T), a, sigma, beta0, beta1, beta2, tau) for T in test_mats]
    )
    err_ode = float(np.max(np.abs(p_ode - p_mkt)))
    checks.append(
        {
            "key": "chk_curve_ode",
            "computed": f"{p_ode[4]:.10f} (5Y)",
            "reference": f"{p_mkt[4]:.10f} (5Y)",
            "error": f"{err_ode:.2e}",
            "tol": "< 1.0e-10",
            "passed": err_ode < 1e-10,
        }
    )

    # 2. Jamshidian vs Monte Carlo swaption price (seed 42)
    jam_px = float(jam_res["price"])
    mc_px = float(mc_res["price"])
    mc_se = float(mc_res["se"])
    diff_jam_mc = abs(mc_px - jam_px)
    if mc_se > 1e-12:
        z_stat = diff_jam_mc / mc_se
        mc_pass = z_stat <= 2.5
        err_str = f"{diff_jam_mc:,.2f} ({z_stat:.2f} SE)"
    else:
        z_stat = 0.0
        mc_pass = diff_jam_mc <= 1e-6 * notional
        err_str = f"{diff_jam_mc:.2e} (det.)"
    checks.append(
        {
            "key": "chk_jam_mc",
            "computed": f"{mc_px:,.2f} ± {mc_se:,.2f}",
            "reference": f"{jam_px:,.2f}",
            "error": err_str,
            "tol": "≤ 2.5 SE",
            "passed": mc_pass,
        }
    )

    # 3a & 3b. Volatility -> 0 limit: bond price -> exp(-integral of forwards)
    sig_tiny = 1e-7
    T_end = float(pay_dates[-1])
    psi_T0_tiny = float(hw_psi(T0, a, sig_tiny, beta0, beta1, beta2, tau))
    p_fwd_hw = float(hw_bond_price(T0, T_end, psi_T0_tiny, a, sig_tiny, beta0, beta1, beta2, tau))
    int_fwd_T0_Tn = float(
        ns_cum_forward(T_end, beta0, beta1, beta2, tau)
        - ns_cum_forward(T0, beta0, beta1, beta2, tau)
    )
    p_fwd_det = math.exp(-int_fwd_T0_Tn)
    err_vol_fwd = abs(p_fwd_hw - p_fwd_det)
    checks.append(
        {
            "key": "chk_vol_zero_fwd",
            "computed": f"{p_fwd_hw:.10f}",
            "reference": f"{p_fwd_det:.10f}",
            "error": f"{err_vol_fwd:.2e}",
            "tol": "< 1.0e-10",
            "passed": err_vol_fwd < 1e-10,
        }
    )

    p_ode_tiny = hw_bond_price_from_theta_ode(T_end, a, sig_tiny, beta0, beta1, beta2, tau)
    p_0_det = math.exp(-float(ns_cum_forward(T_end, beta0, beta1, beta2, tau)))
    err_vol_ode = abs(p_ode_tiny - p_0_det)
    checks.append(
        {
            "key": "chk_vol_zero_ode",
            "computed": f"{p_ode_tiny:.10f}",
            "reference": f"{p_0_det:.10f}",
            "error": f"{err_vol_ode:.2e}",
            "tol": "< 1.0e-10",
            "passed": err_vol_ode < 1e-10,
        }
    )

    # 4a & 4b. Large mean reversion a -> near-deterministic rates
    a_large = 100.0
    std_r_large_a = sigma * math.sqrt(float(hw_var_factor(T0, a_large)))
    std_r_base = sigma * math.sqrt(float(hw_var_factor(T0, a)))
    # Threshold allows large sigma up to 0.05 (at sigma=0.05, a=100 -> std = 0.00353 < 0.005)
    std_tol = max(1e-3, 0.1 * sigma)
    checks.append(
        {
            "key": "chk_high_a_std",
            "computed": f"{std_r_large_a * 1e4:.2f} bps",
            "reference": f"0.00 bps (base: {std_r_base * 1e4:.1f} bps)",
            "error": f"{std_r_large_a:.2e}",
            "tol": f"< {std_tol:.1e}",
            "passed": std_r_large_a < std_tol,
        }
    )

    jam_large_a = hw_swaption_jamshidian(
        T0, pay_dates, accruals, K_swap, notional, swaption_type, a_large, sigma, beta0, beta1, beta2, tau
    )
    fwd_payer = forward_payer_swap_value(T0, pay_dates, accruals, K_swap, notional, beta0, beta1, beta2, tau)
    intrinsic = max(fwd_payer, 0.0) if swaption_type == "payer" else max(-fwd_payer, 0.0)
    tv_large_a_norm = abs(float(jam_large_a["price"]) - intrinsic) / notional
    checks.append(
        {
            "key": "chk_high_a_tv",
            "computed": f"{float(jam_large_a['price']):,.2f}",
            "reference": f"{intrinsic:,.2f} (intrinsic)",
            "error": f"{tv_large_a_norm:.2e}",
            "tol": "< 1.0e-4",
            "passed": tv_large_a_norm < 1e-4,
        }
    )

    # 5a. Put-call parity on all Jamshidian ZCB options + standalone ZCB option
    P_T0 = float(ns_bond_price(T0, beta0, beta1, beta2, tau))
    P_pay = ns_bond_price(pay_dates, beta0, beta1, beta2, tau)
    zbc_arr = jam_res["zbc_prices"]
    zbp_arr = jam_res["zbp_prices"]
    strikes_arr = jam_res["strikes"]
    parity_res_jam = np.abs((zbc_arr - zbp_arr) - (P_pay - strikes_arr * P_T0))

    zbc_single, _ = hw_zcb_option(T0, T_bond, K_bond, "call", a, sigma, beta0, beta1, beta2, tau)
    zbp_single, _ = hw_zcb_option(T0, T_bond, K_bond, "put", a, sigma, beta0, beta1, beta2, tau)
    P_Tbond = float(ns_bond_price(T_bond, beta0, beta1, beta2, tau))
    parity_res_single = abs((zbc_single - zbp_single) - (P_Tbond - K_bond * P_T0))
    max_bond_parity_err = max(float(np.max(parity_res_jam)), parity_res_single)
    checks.append(
        {
            "key": "chk_bond_parity",
            "computed": f"{zbc_single - zbp_single:.10f}",
            "reference": f"{P_Tbond - K_bond * P_T0:.10f}",
            "error": f"{max_bond_parity_err:.2e}",
            "tol": "< 1.0e-12",
            "passed": max_bond_parity_err < 1e-12,
        }
    )

    # 5b. Put-call parity on European swaptions: Payer - Receiver == Forward Payer Swap
    other_type = "receiver" if swaption_type == "payer" else "payer"
    other_res = hw_swaption_jamshidian(
        T0, pay_dates, accruals, K_swap, notional, other_type, a, sigma, beta0, beta1, beta2, tau
    )
    payer_px = jam_px if swaption_type == "payer" else float(other_res["price"])
    recv_px = float(other_res["price"]) if swaption_type == "payer" else jam_px
    swaption_parity_err = abs((payer_px - recv_px) - fwd_payer) / notional
    checks.append(
        {
            "key": "chk_swaption_parity",
            "computed": f"{payer_px - recv_px:,.2f}",
            "reference": f"{fwd_payer:,.2f}",
            "error": f"{swaption_parity_err:.2e}",
            "tol": "< 1.0e-12",
            "passed": swaption_parity_err < 1e-12,
        }
    )

    return checks


# ==============================================================================
# Helper: Clean Markdown Table Renderer (Zero Pandas Dependency)
# ==============================================================================
def render_markdown_table(headers: list[str], rows: list[list[str]], alignments: list[str]) -> None:
    """Render a clean Markdown table in Streamlit without pandas."""
    sep_map = {"l": ":---", "c": ":---:", "r": "---:"}
    header_line = "| " + " | ".join(headers) + " |"
    sep_line = "| " + " | ".join(sep_map.get(al, "---") for al in alignments) + " |"
    body_lines = ["| " + " | ".join(row) + " |" for row in rows]
    st.markdown("\n".join([header_line, sep_line] + body_lines))


# ==============================================================================
# Streamlit Application
# ==============================================================================
def main() -> None:
    st.set_page_config(
        page_title="#37 · Hull–White",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    # Language toggle at the very top of the sidebar
    lang_choice = st.sidebar.radio(
        "Language / 语言",
        options=["en", "zh"],
        format_func=lambda code: "English" if code == "en" else "中文",
        horizontal=True, key="flab::w::lab37::lang",
    )
    t = TRANSLATIONS[lang_choice]

    st.title(t["app_title"])
    st.caption(t["app_subtitle"])

    # ------------------------------------------------------------------
    # Sidebar Controls
    # ------------------------------------------------------------------
    st.sidebar.header(t["sidebar_controls"])

    preset_keys = ["normal", "inverted", "flat", "humped"]
    preset_labels = {
        "normal": t["preset_normal"],
        "inverted": t["preset_inverted"],
        "flat": t["preset_flat"],
        "humped": t["preset_humped"],
    }
    selected_preset = st.sidebar.selectbox(
        t["preset_label"],
        options=preset_keys,
        format_func=lambda k: preset_labels[k], key="flab::w::lab37::selected_preset",
    )
    def_b0, def_b1, def_b2, def_tau = CURVE_PRESETS[selected_preset]

    st.sidebar.subheader(t["sec_ns"])
    beta0 = st.sidebar.slider(
        t["beta0_label"], min_value=-0.01, max_value=0.12, value=def_b0, step=0.001, format="%.3f", key="flab::w::lab37::beta0"
    )
    beta1 = st.sidebar.slider(
        t["beta1_label"], min_value=-0.08, max_value=0.08, value=def_b1, step=0.001, format="%.3f", key="flab::w::lab37::beta1"
    )
    beta2 = st.sidebar.slider(
        t["beta2_label"], min_value=-0.08, max_value=0.08, value=def_b2, step=0.001, format="%.3f", key="flab::w::lab37::beta2"
    )
    tau = st.sidebar.slider(
        t["tau_label"], min_value=0.25, max_value=8.0, value=def_tau, step=0.05, format="%.2f", key="flab::w::lab37::tau"
    )

    st.sidebar.subheader(t["sec_hw"])
    a = st.sidebar.slider(
        t["a_label"], min_value=0.005, max_value=2.0, step=0.005, format="%.3f", key="flab::w::lab37::a"
    )
    sigma = st.sidebar.slider(
        t["sigma_label"], min_value=0.0005, max_value=0.040, step=0.0005, format="%.4f", key="flab::w::lab37::sigma"
    )

    st.sidebar.subheader(t["sec_swaption"])
    swaption_type = st.sidebar.radio(
        t["swaption_type_label"],
        options=["payer", "receiver"],
        format_func=lambda k: t["type_payer"] if k == "payer" else t["type_receiver"], key="flab::w::lab37::swaption_type",
    )
    T0 = st.sidebar.slider(
        t["expiry_label"], min_value=0.5, max_value=10.0, step=0.5, format="%.1f", key="flab::w::lab37::T0"
    )
    tenor = st.sidebar.slider(
        t["tenor_label"], min_value=1.0, max_value=15.0, step=1.0, format="%.1f", key="flab::w::lab37::tenor"
    )
    freq = st.sidebar.selectbox(
        t["freq_label"],
        options=[1, 2, 4],
        format_func=lambda f: t[f"freq_{f}"], key="flab::w::lab37::freq",
    )
    pay_dates, accruals = swap_schedule(T0, tenor, freq)
    atm_par = par_swap_rate(T0, pay_dates, accruals, beta0, beta1, beta2, tau)

    use_atm = st.sidebar.checkbox(t["use_atm_label"], key="flab::w::lab37::use_atm")
    if use_atm:
        K_swap = max(0.0005, atm_par)
        st.sidebar.caption(f"K_swap = {K_swap * 100.0:.3f}%")
    else:
        K_swap = st.sidebar.slider(
            t["strike_label"],
            min_value=0.001,
            max_value=0.150,
            value=max(0.005, min(0.145, round(atm_par, 4))),
            step=0.0005,
            format="%.4f", key="flab::w::lab37::K_swap",
        )

    notional = st.sidebar.number_input(
        t["notional_label"], min_value=1000.0, max_value=1e9, step=100_000.0, key="flab::w::lab37::notional"
    )

    st.sidebar.subheader(t["sec_zcb_opt"])
    T_bond = st.sidebar.slider(
        t["bond_mat_label"],
        min_value=float(T0 + 0.5),
        max_value=float(T0 + 15.0),
        value=float(T0 + 3.0),
        step=0.5,
        format="%.1f", key="flab::w::lab37::T_bond",
    )
    fwd_bond_atm = float(
        ns_bond_price(T_bond, beta0, beta1, beta2, tau) / ns_bond_price(T0, beta0, beta1, beta2, tau)
    )
    use_atm_bond = st.sidebar.checkbox(t["use_atm_bond_label"], key="flab::w::lab37::use_atm_bond")
    if use_atm_bond:
        K_bond = fwd_bond_atm
        st.sidebar.caption(f"K_bond = {K_bond:.5f}")
    else:
        K_bond = st.sidebar.slider(
            t["bond_strike_label"],
            min_value=0.10,
            max_value=1.20,
            value=max(0.15, min(1.15, round(fwd_bond_atm, 4))),
            step=0.005,
            format="%.4f", key="flab::w::lab37::K_bond",
        )

    st.sidebar.subheader(t["sec_mc"])
    n_paths = st.sidebar.slider(t["mc_paths_label"], min_value=2000, max_value=40000, step=2000, key="flab::w::lab37::n_paths")
    n_steps = st.sidebar.slider(t["mc_steps_label"], min_value=10, max_value=120, step=10, key="flab::w::lab37::n_steps")
    st.sidebar.caption(t["mc_seed_note"])

    # ------------------------------------------------------------------
    # Friendly Input Validation
    # ------------------------------------------------------------------
    if tau <= 0.0 or a <= 0.0 or sigma < 0.0 or T0 <= 0.0 or tenor <= 0.0 or notional <= 0.0 or K_bond <= 0.0:
        st.error(t["err_invalid_params"])
        return
    if T_bond <= T0:
        st.error(t["err_bond_mat"])
        return

    r0 = beta0 + beta1
    if r0 < 0.0:
        st.info(t["warn_negative_r0"].format(r0=r0 * 100.0))

    # ------------------------------------------------------------------
    # Core Computations (Live)
    # ------------------------------------------------------------------
    jam_res = hw_swaption_jamshidian(
        T0, pay_dates, accruals, K_swap, notional, swaption_type, a, sigma, beta0, beta1, beta2, tau
    )
    mc_res = hw_monte_carlo(
        T0,
        pay_dates,
        accruals,
        K_swap,
        notional,
        swaption_type,
        a,
        sigma,
        beta0,
        beta1,
        beta2,
        tau,
        n_paths=n_paths,
        n_steps=n_steps,
        seed=SEED,
    )
    checks = run_verification_suite(
        a,
        sigma,
        beta0,
        beta1,
        beta2,
        tau,
        T0,
        pay_dates,
        accruals,
        K_swap,
        notional,
        swaption_type,
        T_bond,
        K_bond,
        jam_res,
        mc_res,
    )

    n_pass = sum(1 for c in checks if c["passed"])
    n_total = len(checks)
    st.sidebar.markdown("---")
    st.sidebar.subheader(t["sidebar_verif_header"])
    if n_pass == n_total:
        st.sidebar.success(t["verif_all_pass"].format(passed=n_pass, total=n_total))
    else:
        st.sidebar.warning(t["verif_some_fail"].format(passed=n_pass, total=n_total))

    # ------------------------------------------------------------------
    # Main Navigation Tabs
    # ------------------------------------------------------------------
    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        [t["tab_curve"], t["tab_paths"], t["tab_swaption"], t["tab_regimes"], t["tab_verify"]]
    )

    # ==================================================================
    # TAB 1: Initial Curve & theta(t) Calibration
    # ==================================================================
    with tab1:
        st.markdown(t["curve_intro"])
        with st.expander(t["curve_math_title"], expanded=False):
            st.latex(r"dr_t = (\theta(t) - a r_t)\,dt + \sigma\,dW_t")
            st.latex(
                r"f^M(0,t) = \beta_0 + \beta_1 e^{-t/\tau} + \beta_2 \frac{t}{\tau} e^{-t/\tau}, "
                r"\qquad P^M(0,T) = \exp\!\left(-\int_0^T f^M(0,u)\,du\right)"
            )
            st.latex(
                r"\theta(t) = \frac{\partial f^M(0,t)}{\partial t} + a f^M(0,t) "
                r"+ \frac{\sigma^2}{2a}\!\left(1 - e^{-2at}\right)"
            )
            st.latex(
                r"P(t,T) = A(t,T)\exp(-B(t,T)r_t), \qquad B(t,T) = \frac{1 - e^{-a(T-t)}}{a}"
            )

        diag_mats = np.array([0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 15.0, 20.0])
        p_mkt_d = ns_bond_price(diag_mats, beta0, beta1, beta2, tau)
        p_hw_d = hw_bond_price(0.0, diag_mats, r0, a, sigma, beta0, beta1, beta2, tau)
        p_ode_d = np.array(
            [hw_bond_price_from_theta_ode(float(T), a, sigma, beta0, beta1, beta2, tau) for T in diag_mats]
        )
        max_reprice_err = float(max(np.max(np.abs(p_hw_d - p_mkt_d)), np.max(np.abs(p_ode_d - p_mkt_d))))

        y10 = float(ns_zero_yield(10.0, beta0, beta1, beta2, tau))
        p10 = float(ns_bond_price(10.0, beta0, beta1, beta2, tau))

        c1, c2, c3, c4 = st.columns(4)
        c1.metric(t["kpi_r0"], f"{r0 * 100.0:.3f}%")
        c2.metric(t["kpi_y10"], f"{y10 * 100.0:.3f}%")
        c3.metric(t["kpi_p10"], f"{p10:.6f}")
        c4.metric(t["kpi_max_err"], f"{max_reprice_err:.2e}")

        t_plot = np.linspace(0.0, 20.0, 250)
        y_plot = ns_zero_yield(t_plot, beta0, beta1, beta2, tau) * 100.0
        f_plot = ns_forward(t_plot, beta0, beta1, beta2, tau) * 100.0
        psi_plot = hw_psi(t_plot, a, sigma, beta0, beta1, beta2, tau) * 100.0
        th_plot = hw_theta(t_plot, a, sigma, beta0, beta1, beta2, tau) * 100.0
        p_plot = ns_bond_price(t_plot, beta0, beta1, beta2, tau)

        fig1, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.4))
        ax1.plot(t_plot, y_plot, label=t["lbl_zero_yield"], linewidth=2.2, color="#1f77b4")
        ax1.plot(t_plot, f_plot, label=t["lbl_inst_fwd"], linewidth=2.0, linestyle="--", color="#ff7f0e")
        ax1.plot(t_plot, psi_plot, label=t["lbl_psi"], linewidth=1.8, linestyle=":", color="#2ca02c")
        ax1.set_title(t["chart_yield_title"], fontsize=11, fontweight="bold")
        ax1.set_xlabel(t["axis_maturity"])
        ax1.set_ylabel(t["axis_rate_pct"])
        ax1.grid(True, alpha=0.25)
        ax1.legend(frameon=False, fontsize=9)

        ax2_twin = ax2.twinx()
        l1 = ax2.plot(t_plot, th_plot, label=t["lbl_theta"], linewidth=2.2, color="#d62728")
        l2 = ax2_twin.plot(t_plot, p_plot, label=t["lbl_market_p"], linewidth=2.0, color="#1f77b4")
        l3 = ax2_twin.scatter(
            diag_mats, p_ode_d, label=t["lbl_ode_p"], color="#2ca02c", s=34, zorder=5, marker="o"
        )
        ax2.set_title(t["chart_theta_title"], fontsize=11, fontweight="bold")
        ax2.set_xlabel(t["axis_maturity"])
        ax2.set_ylabel(t["axis_theta"], color="#d62728")
        ax2_twin.set_ylabel(t["axis_price"], color="#1f77b4")
        ax2.grid(True, alpha=0.25)
        handles = l1 + l2 + [l3]
        labels = [h.get_label() for h in handles]
        ax2.legend(handles, labels, frameon=False, fontsize=8.5, loc="best")

        fig1.tight_layout()
        st.pyplot(fig1)
        plt.close(fig1)

        st.subheader(t["curve_table_title"])
        y_d = ns_zero_yield(diag_mats, beta0, beta1, beta2, tau)
        f_d = ns_forward(diag_mats, beta0, beta1, beta2, tau)
        th_d = hw_theta(diag_mats, a, sigma, beta0, beta1, beta2, tau)
        rows_curve = []
        for idx, T_val in enumerate(diag_mats):
            row_err = max(abs(p_hw_d[idx] - p_mkt_d[idx]), abs(p_ode_d[idx] - p_mkt_d[idx]))
            rows_curve.append(
                [
                    f"{T_val:.1f}",
                    f"{y_d[idx] * 100.0:.3f}%",
                    f"{f_d[idx] * 100.0:.3f}%",
                    f"{th_d[idx] * 100.0:.4f}%",
                    f"{p_mkt_d[idx]:.8f}",
                    f"{p_hw_d[idx]:.8f}",
                    f"{p_ode_d[idx]:.8f}",
                    f"{row_err:.2e}",
                ]
            )
        render_markdown_table(
            [
                t["col_T"],
                t["col_zero_y"],
                t["col_fwd"],
                t["col_theta"],
                t["col_p_mkt"],
                t["col_p_hw"],
                t["col_p_ode"],
                t["col_abs_err"],
            ],
            rows_curve,
            ["r", "r", "r", "r", "r", "r", "r", "r"],
        )

    # ==================================================================
    # TAB 2: Short-Rate Paths & Zero-Coupon Bond Options
    # ==================================================================
    with tab2:
        st.markdown(t["paths_intro"])
        t_grid = mc_res["t_grid"]
        psi_grid = mc_res["psi_grid"]
        std_grid = sigma * np.sqrt(hw_var_factor(t_grid, a))
        mean_rT0 = float(psi_grid[-1])
        std_rT0 = float(std_grid[-1])
        mkt_p_T0 = float(ns_bond_price(T0, beta0, beta1, beta2, tau))

        c1, c2, c3, c4 = st.columns(4)
        c1.metric(t["kpi_mean_rT0"], f"{mean_rT0 * 100.0:.3f}%")
        c2.metric(t["kpi_std_rT0"], f"{std_rT0 * 100.0:.3f}% ({std_rT0 * 1e4:.1f} bps)")
        c3.metric(
            t["kpi_mc_pT0"],
            f"{mc_res['mc_p_T0']:.6f}",
            delta=f"± {mc_res['mc_p_T0_se']:.2e} SE",
            delta_color="off",
        )
        c4.metric(t["kpi_mkt_pT0"], f"{mkt_p_T0:.6f}")

        fig2, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.4))
        sample_paths = mc_res["sample_paths"] * 100.0
        for idx in range(sample_paths.shape[0]):
            lbl = t["lbl_sample_paths"] if idx == 0 else None
            ax1.plot(t_grid, sample_paths[idx], color="#7f7f7f", alpha=0.28, linewidth=0.9, label=lbl)

        z95 = 1.6448536269514722
        upper = (psi_grid + z95 * std_grid) * 100.0
        lower = (psi_grid - z95 * std_grid) * 100.0
        ax1.fill_between(t_grid, lower, upper, color="#1f77b4", alpha=0.14, label=t["lbl_band_90"])
        ax1.plot(t_grid, psi_grid * 100.0, color="#1f77b4", linewidth=2.2, label=t["lbl_theo_mean"])
        ax1.plot(
            t_grid,
            mc_res["mc_mean_path"] * 100.0,
            color="#d62728",
            linestyle="--",
            linewidth=1.8,
            label=t["lbl_mc_mean"],
        )
        ax1.set_title(t["chart_paths_title"], fontsize=11, fontweight="bold")
        ax1.set_xlabel(t["axis_time"])
        ax1.set_ylabel(t["axis_short_rate_pct"])
        ax1.grid(True, alpha=0.25)
        ax1.legend(frameon=False, fontsize=8.5)

        r_T0_pct = mc_res["r_T0"] * 100.0
        ax2.hist(
            r_T0_pct,
            bins=50,
            density=True,
            alpha=0.55,
            color="#1f77b4",
            edgecolor="white",
            label=t["lbl_mc_hist"],
        )
        if std_rT0 > 1e-9:
            mu_p = mean_rT0 * 100.0
            sd_p = std_rT0 * 100.0
            x_pdf = np.linspace(mu_p - 4.0 * sd_p, mu_p + 4.0 * sd_p, 250)
            y_pdf = np.exp(-0.5 * ((x_pdf - mu_p) / sd_p) ** 2) / (sd_p * math.sqrt(2.0 * math.pi))
            ax2.plot(x_pdf, y_pdf, color="#d62728", linewidth=2.2, label=t["lbl_theo_pdf"])
        ax2.set_title(t["chart_dist_title"], fontsize=11, fontweight="bold")
        ax2.set_xlabel(t["axis_r_T0"])
        ax2.set_ylabel(t["axis_density"])
        ax2.grid(True, alpha=0.25)
        ax2.legend(frameon=False, fontsize=9)

        fig2.tight_layout()
        st.pyplot(fig2)
        plt.close(fig2)

        st.markdown("---")
        st.subheader(t["zcb_opt_header"])
        st.markdown(t["zcb_opt_explain"])

        zbc_val, sig_p_single = hw_zcb_option(
            T0, T_bond, K_bond, "call", a, sigma, beta0, beta1, beta2, tau
        )
        zbp_val, _ = hw_zcb_option(T0, T_bond, K_bond, "put", a, sigma, beta0, beta1, beta2, tau)
        P_Tbond = float(ns_bond_price(T_bond, beta0, beta1, beta2, tau))
        lhs_parity = zbc_val - zbp_val
        rhs_parity = P_Tbond - K_bond * mkt_p_T0
        err_parity = abs(lhs_parity - rhs_parity)

        c1, c2, c3, c4 = st.columns(4)
        c1.metric(t["kpi_zbc"], f"{zbc_val:.6f}")
        c2.metric(t["kpi_zbp"], f"{zbp_val:.6f}")
        c3.metric(t["kpi_sigma_p"], f"{sig_p_single * 100.0:.3f}%")
        c4.metric(t["kpi_parity_err"], f"{err_parity:.2e}")
        st.info(t["zcb_parity_detail"].format(lhs=lhs_parity, rhs=rhs_parity, err=err_parity))

    # ==================================================================
    # TAB 3: European Swaption (Jamshidian vs Monte Carlo)
    # ==================================================================
    with tab3:
        st.markdown(t["swaption_intro"])
        with st.expander(t["jamshidian_explain"], expanded=False):
            st.latex(
                r"\sum_{i=1}^n c_i P(T_0, T_i; r^*) = 1, \qquad X_i = P(T_0, T_i; r^*), "
                r"\qquad c_i = K_{\text{swap}}\tau_i + \mathbf{1}_{i=n}"
            )
            st.latex(
                r"\text{Payer}(0) = N \sum_{i=1}^n c_i\,\text{ZBP}(0; T_0, T_i, X_i), \qquad "
                r"\text{Receiver}(0) = N \sum_{i=1}^n c_i\,\text{ZBC}(0; T_0, T_i, X_i)"
            )

        jam_px = float(jam_res["price"])
        mc_px = float(mc_res["price"])
        mc_se = float(mc_res["se"])
        z_score = abs(mc_px - jam_px) / mc_se if mc_se > 1e-12 else 0.0

        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric(t["kpi_par_rate"], f"{atm_par * 100.0:.3f}%")
        c2.metric(t["kpi_r_star"], f"{float(jam_res['r_star']) * 100.0:.3f}%")
        c3.metric(t["kpi_jam_price"], f"{jam_px:,.2f}")
        c4.metric(t["kpi_mc_price"], f"{mc_px:,.2f}", delta=f"± {mc_se:,.2f} SE", delta_color="off")
        c5.metric(t["kpi_z_score"], f"{z_score:.2f} SE")

        # Swaption put-call parity banner
        other_type = "receiver" if swaption_type == "payer" else "payer"
        other_res = hw_swaption_jamshidian(
            T0, pay_dates, accruals, K_swap, notional, other_type, a, sigma, beta0, beta1, beta2, tau
        )
        payer_px = jam_px if swaption_type == "payer" else float(other_res["price"])
        recv_px = float(other_res["price"]) if swaption_type == "payer" else jam_px
        fwd_swap = forward_payer_swap_value(T0, pay_dates, accruals, K_swap, notional, beta0, beta1, beta2, tau)
        st.caption(
            t["swaption_parity_note"].format(
                payer=payer_px,
                receiver=recv_px,
                lhs=payer_px - recv_px,
                rhs=fwd_swap,
                err=abs((payer_px - recv_px) - fwd_swap),
            )
        )

        # Charts: Jamshidian root finding + Component breakdown
        fig3, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.3))
        r_star = float(jam_res["r_star"])
        spread = max(0.025, 3.0 * std_rT0)
        r_scan = np.linspace(r_star - spread, r_star + spread, 200)
        log_A_vec = hw_log_A(T0, pay_dates, a, sigma, beta0, beta1, beta2, tau)
        B_vec = hw_B(T0, pay_dates, a)
        g_vals = np.exp(log_A_vec[None, :] - r_scan[:, None] * B_vec[None, :]) @ jam_res["cash_flows"]

        ax1.plot(r_scan * 100.0, g_vals, color="#1f77b4", linewidth=2.2, label=t["lbl_coupon_bond_curve"])
        ax1.axhline(1.0, color="#333333", linestyle="--", linewidth=1.2, label=t["lbl_strike_1"])
        ax1.axvline(r_star * 100.0, color="#d62728", linestyle=":", linewidth=1.8, label=t["lbl_r_star"])
        if swaption_type == "payer":
            mask_itm = r_scan >= r_star
            ax1.fill_between(
                r_scan[mask_itm] * 100.0,
                g_vals[mask_itm],
                1.0,
                color="#2ca02c",
                alpha=0.18,
                label=t["lbl_exercise_zone"],
            )
        else:
            mask_itm = r_scan <= r_star
            ax1.fill_between(
                r_scan[mask_itm] * 100.0,
                1.0,
                g_vals[mask_itm],
                color="#2ca02c",
                alpha=0.18,
                label=t["lbl_exercise_zone"],
            )
        ax1.scatter([r_star * 100.0], [1.0], color="#d62728", s=45, zorder=5)
        ax1.set_title(t["chart_jam_root_title"], fontsize=11, fontweight="bold")
        ax1.set_xlabel(t["axis_r_T0"])
        ax1.set_ylabel(t["axis_coupon_bond"])
        ax1.grid(True, alpha=0.25)
        ax1.legend(frameon=False, fontsize=8.5)

        bar_width = max(0.12, 0.55 / float(freq))
        ax2.bar(pay_dates, jam_res["contributions"], width=bar_width, color="#1f77b4", alpha=0.82)
        ax2.set_title(t["chart_decomp_title"], fontsize=11, fontweight="bold")
        ax2.set_xlabel(t["axis_pay_date"])
        ax2.set_ylabel(t["axis_contrib"])
        ax2.grid(True, axis="y", alpha=0.25)

        fig3.tight_layout()
        st.pyplot(fig3)
        plt.close(fig3)

        # MC Convergence chart
        fig3b, axc = plt.subplots(figsize=(12.5, 3.3))
        conv_paths = mc_res["conv_paths"]
        conv_means = mc_res["conv_means"]
        conv_ses = mc_res["conv_ses"]
        axc.plot(conv_paths, conv_means, color="#1f77b4", linewidth=2.0, label=t["lbl_mc_est"])
        axc.fill_between(
            conv_paths,
            conv_means - 1.96 * conv_ses,
            conv_means + 1.96 * conv_ses,
            color="#1f77b4",
            alpha=0.18,
            label=t["lbl_mc_ci"],
        )
        axc.axhline(jam_px, color="#d62728", linestyle="--", linewidth=2.0, label=t["lbl_jam_line"])
        axc.set_xscale("log")
        axc.set_title(t["chart_conv_title"], fontsize=11, fontweight="bold")
        axc.set_xlabel(t["axis_mc_paths"])
        axc.set_ylabel(t["axis_swaption_price"])
        axc.grid(True, alpha=0.25)
        axc.legend(frameon=False, fontsize=9)
        fig3b.tight_layout()
        st.pyplot(fig3b)
        plt.close(fig3b)

        st.subheader(t["decomp_table_title"])
        rows_decomp = []
        for idx in range(len(pay_dates)):
            rows_decomp.append(
                [
                    f"{pay_dates[idx]:.2f}",
                    f"{accruals[idx]:.2f}",
                    f"{jam_res['cash_flows'][idx]:.5f}",
                    f"{jam_res['strikes'][idx]:.6f}",
                    f"{jam_res['zcb_vols'][idx] * 100.0:.3f}%",
                    f"{jam_res['zcb_prices'][idx]:.6f}",
                    f"{jam_res['contributions'][idx]:,.2f}",
                ]
            )
        render_markdown_table(
            [
                t["col_Ti"],
                t["col_tau_i"],
                t["col_ci"],
                t["col_Xi"],
                t["col_sigP"],
                t["col_zcb_opt"],
                t["col_weighted"],
            ],
            rows_decomp,
            ["r", "r", "r", "r", "r", "r", "r"],
        )

    # ==================================================================
    # TAB 4: Limiting Regimes (sigma -> 0 and a -> large)
    # ==================================================================
    with tab4:
        st.markdown(t["regimes_intro"])

        T_end = float(pay_dates[-1])
        p_fwd_det = math.exp(
            -float(
                ns_cum_forward(T_end, beta0, beta1, beta2, tau)
                - ns_cum_forward(T0, beta0, beta1, beta2, tau)
            )
        )
        fwd_payer = forward_payer_swap_value(T0, pay_dates, accruals, K_swap, notional, beta0, beta1, beta2, tau)
        intrinsic = max(fwd_payer, 0.0) if swaption_type == "payer" else max(-fwd_payer, 0.0)

        sig_grid = np.geomspace(1e-6, 0.04, 30)
        bond_conv_errs = np.empty_like(sig_grid)
        swaption_tv_sig = np.empty_like(sig_grid)
        for idx, s_val in enumerate(sig_grid):
            psi_s = float(hw_psi(T0, a, float(s_val), beta0, beta1, beta2, tau))
            p_hw_s = float(hw_bond_price(T0, T_end, psi_s, a, float(s_val), beta0, beta1, beta2, tau))
            bond_conv_errs[idx] = max(1e-16, abs(p_hw_s - p_fwd_det))
            res_s = hw_swaption_jamshidian(
                T0, pay_dates, accruals, K_swap, notional, swaption_type, a, float(s_val), beta0, beta1, beta2, tau
            )
            swaption_tv_sig[idx] = max(1e-16, abs(float(res_s["price"]) - intrinsic) / notional)

        a_grid = np.geomspace(0.01, 150.0, 30)
        std_r_grid = np.empty_like(a_grid)
        swaption_tv_a = np.empty_like(a_grid)
        for idx, a_val in enumerate(a_grid):
            std_r_grid[idx] = sigma * math.sqrt(float(hw_var_factor(T0, float(a_val)))) * 1e4
            res_a = hw_swaption_jamshidian(
                T0, pay_dates, accruals, K_swap, notional, swaption_type, float(a_val), sigma, beta0, beta1, beta2, tau
            )
            swaption_tv_a[idx] = max(1e-16, abs(float(res_a["price"]) - intrinsic) / notional)

        fig4, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.4))
        ax1.loglog(sig_grid * 100.0, bond_conv_errs, color="#1f77b4", linewidth=2.2, label=t["lbl_bond_conv_err"])
        ax1.loglog(
            sig_grid * 100.0,
            swaption_tv_sig,
            color="#d62728",
            linestyle="--",
            linewidth=2.0,
            label=t["lbl_swaption_tv"],
        )
        ax1.set_title(t["chart_vol_sweep_title"], fontsize=11, fontweight="bold")
        ax1.set_xlabel(t["axis_sigma_pct"])
        ax1.set_ylabel(f"{t['axis_fwd_bond_err']} / {t['axis_swaption_tv']}")
        ax1.grid(True, which="both", alpha=0.25)
        ax1.legend(frameon=False, fontsize=8.5)

        ax2_twin = ax2.twinx()
        l1 = ax2.loglog(a_grid, std_r_grid, color="#1f77b4", linewidth=2.2, label=t["lbl_std_rT0"])
        l2 = ax2_twin.loglog(
            a_grid, swaption_tv_a, color="#d62728", linestyle="--", linewidth=2.0, label=t["lbl_swaption_tv"]
        )
        ax2.set_title(t["chart_a_sweep_title"], fontsize=11, fontweight="bold")
        ax2.set_xlabel(t["axis_mean_rev_a"])
        ax2.set_ylabel(t["axis_std_rT0_bps"], color="#1f77b4")
        ax2_twin.set_ylabel(t["axis_swaption_tv"], color="#d62728")
        ax2.grid(True, which="both", alpha=0.25)
        handles = l1 + l2
        ax2.legend(handles, [h.get_label() for h in handles], frameon=False, fontsize=8.5, loc="lower left")

        fig4.tight_layout()
        st.pyplot(fig4)
        plt.close(fig4)

        st.info(t["regimes_takeaways"])

    # ==================================================================
    # TAB 5: Automated Mathematical Verification Panel
    # ==================================================================
    with tab5:
        st.markdown(t["verify_intro"])

        # Round 4 uniform summary panel: slot reserved at the top of this tab,
        # filled at the end once every detailed check below has been computed.
        verification_panel_slot = st.empty()

        if n_pass == n_total:
            st.success(f"{t['verify_status_pass']} ({n_pass}/{n_total})")
        else:
            st.error(f"{t['verify_status_fail']} ({n_pass}/{n_total})")

        verif_rows = []
        for chk in checks:
            badge = f"✅ {t['status_pass']}" if chk["passed"] else f"❌ {t['status_fail']}"
            verif_rows.append(
                [
                    t[chk["key"]],
                    chk["computed"],
                    chk["reference"],
                    chk["error"],
                    chk["tol"],
                    badge,
                ]
            )
        render_markdown_table(
            [
                t["col_check"],
                t["col_computed"],
                t["col_reference"],
                t["col_error"],
                t["col_tol"],
                t["col_status"],
            ],
            verif_rows,
            ["l", "r", "r", "r", "r", "c"],
        )

        st.markdown("---")
        st.subheader(t["verify_notes_header"])
        st.markdown(t["verify_notes_body"])

        # --- Round 4 uniform summary panel (rendered in the slot at the top) ---
        with verification_panel_slot.container():
            render_verification_panel(
                [
                    VerificationCheck(
                        name_en="Initial yield-curve repricing exact",
                        name_zh="初始收益率曲线精确重定价",
                        passed=bool(checks[0]["passed"] and checks[1]["passed"]),
                        expected=0.0,
                        actual=f"{checks[0]['error']} / {checks[1]['error']}",
                        tolerance="< 1.0e-10 each",
                        detail_en=(
                            "max errors: closed-form P_HW / θ(t) Riccati integral "
                            "vs market curve"
                        ),
                        detail_zh="最大误差：HW 闭式解 / θ(t) Riccati 积分对比市场曲线",
                    ),
                    VerificationCheck(
                        name_en="Jamshidian swaption vs Monte Carlo within SE",
                        name_zh="Jamshidian 互换期权解析解与蒙特卡洛误差在标准误内",
                        passed=bool(checks[2]["passed"]),
                        expected=str(checks[2]["reference"]),
                        actual=str(checks[2]["computed"]),
                        tolerance=str(checks[2]["tol"]),
                        detail_en=f"abs diff {checks[2]['error']} (seed 42)",
                        detail_zh=f"绝对差 {checks[2]['error']}（种子 42）",
                    ),
                    VerificationCheck(
                        name_en=(
                            "Volatility → 0 limit recovers deterministic "
                            "forward discounting"
                        ),
                        name_zh="波动率 → 0 极限还原确定性远期贴现",
                        passed=bool(checks[3]["passed"] and checks[4]["passed"]),
                        expected=0.0,
                        actual=f"{checks[3]['error']} / {checks[4]['error']}",
                        tolerance="< 1.0e-10 each",
                        detail_en=(
                            "errors: P(T₀,Tₙ) vs exp(−∫f) / P_θ(0,Tₙ) vs exp(−∫f)"
                        ),
                        detail_zh="误差：P(T₀,Tₙ) 对比 exp(−∫f) / P_θ(0,Tₙ) 对比 exp(−∫f)",
                    ),
                    VerificationCheck(
                        name_en=(
                            "Large mean reversion (a = 100) approaches "
                            "deterministic rates"
                        ),
                        name_zh="大均值回归（a = 100）趋近确定性利率",
                        passed=bool(checks[5]["passed"] and checks[6]["passed"]),
                        expected="Std[r(T₀)] → 0, time value / N → 0",
                        actual=f"{checks[5]['computed']} / {checks[6]['error']}",
                        tolerance=f"{checks[5]['tol']} / {checks[6]['tol']}",
                        detail_en=(
                            f"rate dispersion {checks[5]['computed']} "
                            f"({checks[5]['reference']}); swaption "
                            f"{checks[6]['computed']} vs {checks[6]['reference']}"
                        ),
                        detail_zh=(
                            f"利率离散度 {checks[5]['computed']}"
                            f"（{checks[5]['reference']}）；互换期权 "
                            f"{checks[6]['computed']} 对比 {checks[6]['reference']}"
                        ),
                    ),
                    VerificationCheck(
                        name_en="Put–call parity on ZCB and swaption options",
                        name_zh="零息债券期权与互换期权看涨–看跌平价",
                        passed=bool(checks[7]["passed"] and checks[8]["passed"]),
                        expected=0.0,
                        actual=f"{checks[7]['error']} / {checks[8]['error']}",
                        tolerance="< 1.0e-12 each",
                        detail_en=(
                            "max residuals: ZCB options / swaption payer − receiver"
                        ),
                        detail_zh="最大残差：零息债券期权 / 互换期权支付者 − 接收者",
                    ),
                ],
                lang=lang_choice,
                show_heading=False,
            )


if __name__ == "__main__":
    run_with_state_persistence(main, "lab37", PERSISTED_PARAMS)
