"""#31 · Interest Rate Caps & Floors: Standalone Bilingual Streamlit Application.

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
    'flab::w::lab31::lang': "English",
    'flab::w::lab31::b0_pct': 4.5,
    'flab::w::lab31::b1_pct': -1.2,
    'flab::w::lab31::b2_pct': 1.5,
    'flab::w::lab31::lam': 2.0,
    'flab::w::lab31::maturity': 5.0,
    'flab::w::lab31::freq': NO_DEFAULT,
    'flab::w::lab31::strike_pct': 4.25,
    'flab::w::lab31::notional_m': 10.0,
    'flab::w::lab31::vol_a': 0.02,
    'flab::w::lab31::vol_b': 0.22,
    'flab::w::lab31::vol_c': 0.65,
    'flab::w::lab31::vol_d': 0.14,
    'flab::w::lab31::flat_vol_pct': 20.0,
    'flab::w::lab31::target_source': NO_DEFAULT,
    'flab::w::lab31::mc_paths': 6000,
    'flab::w::lab31::seed': 42,
}
from mc_lab.stats_helpers import norm_cdf_array as norm_cdf  # noqa: E402
from mc_lab.stats_helpers import norm_pdf_array as norm_pdf  # noqa: E402

# =============================================================================
# 1. Bilingual Translation Dictionary (English & Chinese)
#    Every key accessed via t[...] or pt[...] is defined identically in BOTH.
# =============================================================================

TRANSLATIONS: dict[str, dict[str, str]] = {
    "en": {
        "app_title": "#31 · Interest Rate Caps & Floors",
        "app_subtitle": (
            "Black's model cap & floor pricing on forward rates from a Nelson-Siegel yield curve, "
            "caplet-by-caplet breakdown, parametric humped caplet volatility, flat cap-vol "
            "calibration, seed-fixed forward-measure MC sanity check, and numerical verification."
        ),
        "lang_label": "Language / 语言",
        # Sidebar headers & inputs
        "sb_ns_hdr": "Nelson-Siegel Yield Curve",
        "sb_cap_hdr": "Cap / Floor Contract Terms",
        "sb_vol_hdr": "Parametric Caplet Vol Hump & Calibration",
        "sb_mc_hdr": "Forward-Measure MC Check",
        "inp_b0": "Level beta_0 (%)",
        "inp_b1": "Slope beta_1 (%)",
        "inp_b2": "Curvature beta_2 (%)",
        "inp_lam": "Decay Scale lambda (Years)",
        "inp_mat": "Cap / Floor Maturity T (Years)",
        "inp_freq": "Reset / Payment Frequency",
        "freq_q": "Quarterly (4x / yr)",
        "freq_s": "Semi-Annual (2x / yr)",
        "inp_strike": "Strike Rate K (%)",
        "inp_notional": "Notional Principal ($M)",
        "inp_vol_a": "Vol Hump Intercept a",
        "inp_vol_b": "Vol Hump Slope b",
        "inp_vol_c": "Vol Hump Decay c",
        "inp_vol_d": "Long-Run Vol Floor d",
        "inp_flat_vol": "Reference Flat Vol (%)",
        "inp_cal_mode": "Calibration Target Source",
        "cal_mode_hump": "Price from Humped Caplet Vol Curve",
        "cal_mode_custom": "Custom Target Cap Price ($)",
        "inp_custom_px": "Custom Target Cap Price ($)",
        "inp_mc_paths": "MC Sample Paths",
        "inp_seed": "Random Seed (Default 42)",
        "help_ns": "Nelson-Siegel zero curve: y(t) = b0 + b1*L1(t/lam) + b2*L2(t/lam).",
        "help_hump": "Rebonato-style parametric caplet volatility: sigma(T) = (a + b*T)*exp(-c*T) + d.",
        "help_cal": "Solves for the single flat Black volatility that reproduces the target cap price.",
        "help_seed": "Fixed seed (default 42) guarantees reproducible forward-measure caplet checks.",
        "sb_par_hint": "Implied Forward Par Swap Rate: {par:.3f}%",
        # Validation & advisories
        "val_err_hdr": "Please adjust the highlighted input settings:",
        "val_lam_pos": "Nelson-Siegel decay parameter lambda must be strictly positive.",
        "val_mat_min": "Maturity T must cover at least two accrual periods (at least one live caplet).",
        "val_strike_pos": "Strike rate K must be strictly positive for Black's lognormal model.",
        "val_notional_pos": "Notional principal must be strictly positive.",
        "val_neg_fwd": (
            "Current Nelson-Siegel parameters produce a non-positive forward rate "
            "(min forward = {min_f:.3f}%). Black's lognormal model requires strictly positive forwards; "
            "raise beta_0 or moderate beta_1 / beta_2."
        ),
        "val_neg_vol": (
            "Parametric caplet volatility drops to {min_v:.2f}% <= 0.5%. "
            "Increase d or a so every caplet volatility stays strictly positive."
        ),
        "val_flat_vol": "Reference flat volatility must be between 1% and 200%.",
        "val_custom_arb": (
            "Custom target cap price (${tgt:,.2f}) lies outside no-arbitrage bounds "
            "(${lo:,.2f} < C < ${hi:,.2f}). Enter a target strictly between intrinsic and maximum cap value."
        ),
        "warn_deep_otm": (
            "Strike K ({k:.2f}%) is far above the forward curve (max forward = {mf:.2f}%), "
            "so the cap is deeply out-of-the-money and very sensitive to tail volatility."
        ),
        # KPI strip
        "kpi_cap_hump": "Cap Price (Humped Vol)",
        "kpi_cap_sub": "Flat-Vol Ref: ${ref:,.0f} ({pct:.3f}% N)",
        "kpi_floor_hump": "Floor Price (Humped Vol)",
        "kpi_floor_sub": "Payer Swap: ${swp:+,.0f}",
        "kpi_cal_vol": "Calibrated Flat Cap Vol",
        "kpi_cal_sub": "Reprice Err: {err:.2e} ({iters} iters)",
        "kpi_hump_peak": "Caplet Vol Hump Peak",
        "kpi_hump_sub": "{peak:.2f}% at T = {t_pk:.2f}Y",
        # Tabs
        "tab_curve": "1. Nelson-Siegel & Pricing",
        "tab_caplets": "2. Caplets & Vol Hump",
        "tab_calib": "3. Flat Vol Calibration",
        "tab_verify": "4. Verification Panel",
        "tab_guide": "5. Plain-Language Guide",
        # Tab 1: Curve & Pricing
        "t1_hdr": "Nelson-Siegel Yield Curve & Black's Model Cap / Floor Valuation",
        "t1_plain_hdr": "Plain-Language Intuition: How Caps, Floors, and Swaps Fit Together",
        "t1_plain_body": (
            "An interest rate cap is a portfolio of individual call options (caplets) on future "
            "floating rates—protecting a borrower whenever the reset rate rises above strike K. "
            "A floor is the matching portfolio of put options (floorlets) protecting a lender against "
            "falling rates. Going long a cap and short a floor at the same strike K locks in floating "
            "minus K on every reset date, which is identically a payer interest rate swap "
            "(Cap - Floor = Payer Swap)."
        ),
        "t1_tbl_hdr": "Cap, Floor & Payer Swap Summary (Notional = ${n:.1f}M, K = {k:.2f}%, T = {t_yr:.1f}Y)",
        "col_metric": "Metric",
        "col_value": "Value",
        "col_hump_col": "Humped Caplet Vol",
        "col_flat_col": "Reference Flat Vol ({v:.1f}%)",
        "col_notes": "Interpretation",
        "row_cap_px": "Cap Price ($)",
        "note_cap_px": "Sum of all live caplets over [T_1, T_n]",
        "row_floor_px": "Floor Price ($)",
        "note_floor_px": "Sum of all live floorlets over [T_1, T_n]",
        "row_swap_px": "Forward Payer Swap Value ($)",
        "note_swap_px": "N * sum(tau_i * P(0, T_i) * (L_i - K)); independent of volatility",
        "row_parity_gap": "Parity Residual (Cap - Floor - Swap)",
        "note_parity_gap": "Must equal zero identically under any positive caplet vol vector",
        "row_par_rate": "Forward Par Swap Rate",
        "note_par_rate": "Strike K where Cap == Floor and Payer Swap == 0",
        "row_cap_intr": "Cap Intrinsic Forward Value ($)",
        "note_cap_intr": "Discounted sum of max(L_i - K, 0) (exact limit as sigma -> 0)",
        "row_cap_time": "Cap Time / Optionality Value ($)",
        "note_cap_time": "Cap Price minus Intrinsic Forward Value",
        "row_cap_vega": "Total Cap Vega (per +1% parallel vol)",
        "note_cap_vega": "Dollar gain in cap price when all caplet volatilities rise by +1%",
        "plt_ns_title": "Nelson-Siegel Zero Curve & Implied Period Forward Rates",
        "plt_ns_x": "Maturity / Payment Date (Years)",
        "plt_ns_y": "Interest Rate (%)",
        "plt_ns_zero": "Zero-Coupon Yield y(t)",
        "plt_ns_fwd": "Forward Rate L(0; T_{i-1}, T_i)",
        "plt_ns_k": "Contract Strike K ({k:.2f}%)",
        "plt_ns_par": "Par Swap Rate ({p:.2f}%)",
        "plt_par_title": "Cap, Floor & Payer Swap Value Across Strike K",
        "plt_par_x": "Strike Rate K (%)",
        "plt_par_y": "Present Value ($ thousands)",
        "plt_par_cap": "Cap Value",
        "plt_par_flr": "Floor Value",
        "plt_par_swp": "Cap - Floor (= Payer Swap)",
        "plt_par_cur": "Current K ({k:.2f}%)",
        # Tab 2: Caplets & Vol Hump
        "t2_hdr": "Caplet-by-Caplet Breakdown & Parametric Volatility Hump",
        "t2_plain_hdr": "Plain-Language Intuition: Why Market Caplet Volatilities Form a Hump",
        "t2_plain_body": (
            "Short-term interest rates are pinned near central-bank policy expectations, while "
            "very long-term rates are dampened by mean reversion. Uncertainty peaks in the medium "
            "term (typically 1 to 3 years out), creating the classic caplet volatility hump "
            "sigma(T) = (a + b*T)*exp(-c*T) + d. Pricing each caplet individually reveals exactly "
            "which reset dates carry the highest option value and Vega."
        ),
        "plt_hump_title": "Parametric Caplet Volatility Hump vs Calibrated Flat Cap Vol",
        "plt_hump_x": "Caplet Reset Time T_{i-1} (Years)",
        "plt_hump_y": "Black Implied Volatility (%)",
        "plt_hump_curve": "Parametric Caplet Vol sigma(T)",
        "plt_hump_cal": "Calibrated Flat Cap Vol ({v:.2f}%)",
        "plt_hump_ref": "Reference Flat Vol ({v:.2f}%)",
        "plt_cplt_title": "Caplet-by-Caplet Present Value & Vega Breakdown",
        "plt_cplt_x": "Caplet Payment Date T_i (Years)",
        "plt_cplt_y1": "Caplet / Floorlet PV ($ thousands)",
        "plt_cplt_y2": "Caplet Vega per +1% Vol ($ thousands)",
        "plt_cplt_cap": "Caplet PV",
        "plt_cplt_flr": "Floorlet PV",
        "plt_cplt_vg": "Caplet Vega (+1%)",
        "t2_tbl_hdr": "Caplet-by-Caplet Valuation Schedule ({n_caplets} Live Caplets)",
        "col_idx": "#",
        "col_reset": "Reset T_{i-1}",
        "col_pay": "Pay T_i",
        "col_tau": "Accrual",
        "col_df": "DF P(0,T_i)",
        "col_fwd": "Fwd L_i (%)",
        "col_vol": "Caplet Vol (%)",
        "col_c_px": "Caplet ($)",
        "col_f_px": "Floorlet ($)",
        "col_c_intr": "Intrinsic ($)",
        "col_c_vega": "Vega (+1%, $)",
        "t2_mc_hdr": "Seed-Fixed T-Forward-Measure Monte Carlo Cross-Check ({paths} Paths, Seed = {seed})",
        "t2_mc_body": (
            "Each caplet i is independently checked by simulating its lognormal forward rate "
            "L_i(T_{{i-1}}) under its own T_i-forward measure with fixed seed {seed}."
        ),
        "col_mc_ana": "Analytic Black ($)",
        "col_mc_est": "MC Mean ($)",
        "col_mc_se": "MC Std Error ($)",
        "col_mc_z": "|Diff| / SE",
        "row_mc_cap": "Total Cap Price",
        "row_mc_flr": "Total Floor Price",
        # Tab 3: Flat Cap Vol Calibration
        "t3_hdr": "Flat Cap Volatility Calibration & Term Structure Comparison",
        "t3_plain_hdr": "Plain-Language Intuition: Spot Caplet Vol vs Market-Quoted Flat Cap Vol",
        "t3_plain_body": (
            "Brokers quote each cap maturity using a single 'flat volatility' plugged into every "
            "caplet of that cap. Because a longer-maturity cap averages all earlier caplets together, "
            "the calibrated flat cap volatility curve is smoother and peaks slightly later than the "
            "underlying spot caplet volatility hump. Our pure-NumPy safeguarded Newton-Bisection solver "
            "inverts Black's cap price to machine precision."
        ),
        "t3_tbl_hdr": "Flat Volatility Calibration Summary",
        "row_tgt_src": "Target Cap Price ($)",
        "note_tgt_src": "Target price matched by the flat-volatility calibrator",
        "row_arb_bds": "No-Arbitrage Bounds (Intrinsic / Max)",
        "note_arb_bds": "Valid cap prices must lie strictly inside (Intrinsic, sum A_i * L_i)",
        "row_cal_vol": "Calibrated Flat Volatility sigma_flat",
        "note_cal_vol": "Single constant Black vol applied to all caplets in the cap",
        "row_cal_rep": "Repriced Cap Value at sigma_flat ($)",
        "note_cal_rep": "Black cap value evaluated at the calibrated flat volatility",
        "row_cal_err": "Calibration Residual |Repriced - Target|",
        "note_cal_err": "Absolute dollar and per-$1-notional repricing accuracy",
        "row_cal_it": "Solver Iterations (Safeguarded Newton-Bisection)",
        "note_cal_it": "Pure-Python/NumPy solver without SciPy",
        "plt_ts_title": "Implied Flat Cap Volatility vs Underlying Caplet Volatility Hump (1Y–10Y)",
        "plt_ts_x": "Maturity T (Years)",
        "plt_ts_y": "Black Volatility (%)",
        "plt_ts_spot": "Spot Caplet Vol sigma(T)",
        "plt_ts_flat": "Calibrated Flat Cap Vol sigma_flat(T)",
        "plt_ts_cur": "Active Maturity T = {t_yr:.1f}Y",
        "plt_conv_title": "Calibration Solver Convergence (Safeguarded Newton-Bisection)",
        "plt_conv_x": "Iteration",
        "plt_conv_y": "|Cap(sigma) - Target| per $1 Notional (log scale)",
        "plt_conv_lbl": "Unit Repricing Error",
        "plt_diff_title": "Caplet Price Shift: Humped Vol vs Equivalent Flat Vol (Sums to Zero)",
        "plt_diff_x": "Caplet Payment Date T_i (Years)",
        "plt_diff_y": "Caplet(Humped) - Caplet(Flat) ($)",
        # Tab 4: Verification Panel
        "t4_hdr": "Numerical & Mathematical Verification Panel",
        "t4_plain": (
            "This panel independently verifies all four Lab AA mathematical requirements against "
            "exact parity identities, volatility monotonicity, deterministic zero-vol limits, "
            "and flat-vol calibration repricing accuracy."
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
        "chk1a_name": "1a. Cap-Floor Parity (Flat Vol): Cap - Floor == Payer Swap",
        "chk1b_name": "1b. Cap-Floor Parity (Humped Vol): Cap - Floor == Payer Swap",
        "chk1_crit": "|Err| <= 1e-10 (unit) & <= 1e-6 ($)",
        "chk2_name": "2. Cap Price Strictly Increases with Volatility (10% -> 50%)",
        "chk2_ref": "Strictly increasing ({n_steps} steps)",
        "chk2_comp": "${p0:,.0f} -> ${p1:,.0f}",
        "chk2_err": "Min step = +${min_d:,.2f}",
        "chk2_crit": "Every delta Cap > 0",
        "chk3a_name": "3a. Representative Caplet -> Discounted Intrinsic Payoff as Vol -> 0",
        "chk3b_name": "3b. Full Cap -> Sum of Intrinsic Forward Payoffs as Vol -> 0",
        "chk3_crit": "|Price(1e-6) - Intrinsic| <= {tol:.0e} (unit)",
        "chk4_name": "4. Calibrated Flat Vol Reprices Target Cap Price",
        "chk4_crit": "Unit err <= 1e-10 & Dollar err <= 1e-4",
        "plt_ver_v_title": "Verification: Cap Price Strictly Increases with Volatility",
        "plt_ver_v_x": "Flat Black Volatility sigma (%)",
        "plt_ver_v_y": "Cap Price ($ thousands)",
        "plt_ver_v_lbl": "Black Cap Price",
        "plt_ver_v_intr": "Intrinsic Forward Value",
        "plt_ver_z_title": "Verification: Caplet & Cap Converge to Intrinsic Value as Vol -> 0",
        "plt_ver_z_x": "Black Volatility sigma (%, log scale)",
        "plt_ver_z_y": "|Price(sigma) - Intrinsic| per $1 Notional (log scale)",
        "plt_ver_z_cplt": "Representative Caplet Error",
        "plt_ver_z_cap": "Full Cap Error",
        "t4_z_hdr": "Verification Detail: Zero-Volatility Convergence Table (Caplet #{idx}, T_reset = {tr:.2f}Y)",
        "col_sig_z": "Volatility sigma (%)",
        "col_cplt_u": "Caplet Unit Price",
        "col_cplt_i": "Caplet Intrinsic",
        "col_cplt_e": "|Caplet - Intrinsic|",
        "col_cap_e": "|Full Cap - Intrinsic|",
        # Tab 5: Guide
        "t5_hdr": "Plain-Language Guide & Core Equations",
        "g1_hdr": "1. Nelson-Siegel Zero Curve & Forward Rates",
        "g1_body": (
            "The Nelson-Siegel model captures level (beta_0), slope (beta_1), and curvature (beta_2) "
            "of the zero-coupon yield curve with just four parameters. Discount factors P(0, t) = exp(-y(t)*t) "
            "determine simply-compounded forward rates L_i across every reset period."
        ),
        "g2_hdr": "2. Black's Model (1976) for Caplets & Floorlets",
        "g2_body": (
            "Under the T_i-forward measure, the forward rate L_i is a driftless lognormal martingale "
            "with Black volatility sigma_i. Each caplet is priced as a discounted Black call on L_i "
            "with strike K and expiry at the reset date T_{i-1}."
        ),
        "g3_hdr": "3. Exact Cap-Floor Parity",
        "g3_body": (
            "For every individual period i, holding a caplet and selling a floorlet at the same strike K "
            "reproduces the linear swaplet payoff tau_i * (L_i - K) regardless of volatility. Summing "
            "over all caplets gives Cap - Floor = Payer Swap Value."
        ),
        "g4_hdr": "4. Parametric Caplet Vol Hump & Flat Vol Calibration",
        "g4_body": (
            "Market caplet volatilities typically follow Rebonato's humped curve "
            "sigma(T) = (a + b*T)*exp(-c*T) + d. Because Black's cap price increases strictly with "
            "volatility, a single flat cap volatility sigma_flat uniquely matches any arbitrage-free "
            "cap price."
        ),
    },
    "zh": {
        "app_title": "#31 · 利率上限与下限期权",
        "app_subtitle": (
            "基于 Nelson-Siegel 利率曲线远期利率的 Black 模型上限/下限定价、逐期 Caplet 拆解、"
            "参数化驼峰型 Caplet 波动率曲线、平坦波动率校准、固定种子远期测度 MC 核验与数值基准验证。"
        ),
        "lang_label": "Language / 语言",
        # Sidebar headers & inputs
        "sb_ns_hdr": "Nelson-Siegel 收益率曲线",
        "sb_cap_hdr": "利率上限 / 下限合约条款",
        "sb_vol_hdr": "参数化波动率驼峰与校准",
        "sb_mc_hdr": "远期测度蒙特卡洛核验",
        "inp_b0": "水平因子 beta_0 (%)",
        "inp_b1": "斜率因子 beta_1 (%)",
        "inp_b2": "曲率因子 beta_2 (%)",
        "inp_lam": "衰减尺度 lambda（年）",
        "inp_mat": "合约期限 T（年）",
        "inp_freq": "重置 / 付息频率",
        "freq_q": "按季（每年 4 次）",
        "freq_s": "按半年（每年 2 次）",
        "inp_strike": "执行利率 K (%)",
        "inp_notional": "名义本金（百万美元）",
        "inp_vol_a": "驼峰截距参数 a",
        "inp_vol_b": "驼峰斜率参数 b",
        "inp_vol_c": "驼峰衰减参数 c",
        "inp_vol_d": "长期波动率底线 d",
        "inp_flat_vol": "基准平坦波动率 (%)",
        "inp_cal_mode": "校准目标价格来源",
        "cal_mode_hump": "由驼峰型 Caplet 波动率曲线生成",
        "cal_mode_custom": "自定义目标 Cap 价格 ($)",
        "inp_custom_px": "自定义目标 Cap 价格 ($)",
        "inp_mc_paths": "蒙特卡洛模拟路径数",
        "inp_seed": "固定随机种子（默认 42）",
        "help_ns": "Nelson-Siegel 零息利率曲线：y(t) = b0 + b1*L1(t/lam) + b2*L2(t/lam)。",
        "help_hump": "Rebonato 风格参数化 Caplet 波动率：sigma(T) = (a + b*T)*exp(-c*T) + d。",
        "help_cal": "求解唯一平坦 Black 波动率，使 Cap 理论价格精确等于目标价格。",
        "help_seed": "固定种子（默认 42）确保远期测度 Caplet 蒙特卡洛核验完全可复现。",
        "sb_par_hint": "隐含远期平价互换利率：{par:.3f}%",
        # Validation & advisories
        "val_err_hdr": "请修正以下输入参数后再运行：",
        "val_lam_pos": "Nelson-Siegel 衰减参数 lambda 必须严格大于 0。",
        "val_mat_min": "合约期限 T 至少需覆盖两个计息周期（至少含 1 个活跃 Caplet）。",
        "val_strike_pos": "Black 对数正态模型要求执行利率 K 严格大于 0。",
        "val_notional_pos": "名义本金必须严格大于 0。",
        "val_neg_fwd": (
            "当前 Nelson-Siegel 参数生成了非正远期利率（最低远期利率 = {min_f:.3f}%）。"
            "Black 对数正态模型要求远期利率严格为正，请提高 beta_0 或减小 beta_1 / beta_2 负值。"
        ),
        "val_neg_vol": (
            "参数化 Caplet 波动率最低降至 {min_v:.2f}% <= 0.5%。"
            "请调高 d 或 a，确保每期 Caplet 波动率严格为正。"
        ),
        "val_flat_vol": "基准平坦波动率须位于 1% 至 200% 之间。",
        "val_custom_arb": (
            "自定义目标 Cap 价格 (${tgt:,.2f}) 超出无套利区间 (${lo:,.2f} < C < ${hi:,.2f})。"
            "请输入严格介于内在价值与最大上限价值之间的目标价格。"
        ),
        "warn_deep_otm": (
            "当前执行利率 K ({k:.2f}%) 远高于远期曲线（最高远期利率 = {mf:.2f}%），"
            "上限处于深度虚值状态，对尾部波动率高度敏感。"
        ),
        # KPI strip
        "kpi_cap_hump": "利率上限价格（驼峰波动率）",
        "kpi_cap_sub": "平坦波动率参考：${ref:,.0f}（占本金 {pct:.3f}%）",
        "kpi_floor_hump": "利率下限价格（驼峰波动率）",
        "kpi_floor_sub": "付固定互换现值：${swp:+,.0f}",
        "kpi_cal_vol": "校准平坦上限波动率",
        "kpi_cal_sub": "回代误差：{err:.2e}（{iters} 步收敛）",
        "kpi_hump_peak": "Caplet 波动率驼峰峰值",
        "kpi_hump_sub": "{peak:.2f}%（位于 T = {t_pk:.2f}年）",
        # Tabs
        "tab_curve": "1. Nelson-Siegel 曲线与定价",
        "tab_caplets": "2. 逐期 Caplet 与波动率驼峰",
        "tab_calib": "3. 平坦波动率校准",
        "tab_verify": "4. 数值验证面板",
        "tab_guide": "5. 通俗原理与公式",
        # Tab 1: Curve & Pricing
        "t1_hdr": "Nelson-Siegel 收益率曲线与 Black 模型利率上限 / 下限定价",
        "t1_plain_hdr": "通俗理解：利率上限、下限与利率互换之间的内在恒等关系",
        "t1_plain_body": (
            "利率上限 (Cap) 是由多个逐期利率看涨期权 (Caplet) 组成的篮子，当未来浮动利率超过执行利率 K "
            "时为借款人封顶利息支出；利率下限 (Floor) 则是对应的看跌期权篮子 (Floorlet)，为贷款人兜底。"
            "在相同执行利率 K 下「买入上限 + 卖出下限」在每个付息日锁定「浮动利率 - K」，"
            "精确等价于一份支付固定利率 K 的利率互换（Cap - Floor = Payer Swap）。"
        ),
        "t1_tbl_hdr": "利率上限、下限与付固定互换汇总（本金 = ${n:.1f}M，K = {k:.2f}%，T = {t_yr:.1f}年）",
        "col_metric": "指标",
        "col_value": "数值",
        "col_hump_col": "驼峰 Caplet 波动率",
        "col_flat_col": "参考平坦波动率 ({v:.1f}%)",
        "col_notes": "含义说明",
        "row_cap_px": "利率上限价格 Cap ($)",
        "note_cap_px": "全部活跃 Caplet 在 [T_1, T_n] 上的现值之和",
        "row_floor_px": "利率下限价格 Floor ($)",
        "note_floor_px": "全部活跃 Floorlet 在 [T_1, T_n] 上的现值之和",
        "row_swap_px": "远期付固定互换现值 ($)",
        "note_swap_px": "N * sum(tau_i * P(0, T_i) * (L_i - K))，与波动率无关",
        "row_parity_gap": "平价残差 (Cap - Floor - Swap)",
        "note_parity_gap": "对任意正 Caplet 波动率向量均恒等于零",
        "row_par_rate": "远期平价互换利率",
        "note_par_rate": "使 Cap == Floor 且互换净值为零的平价执行利率",
        "row_cap_intr": "上限远期内在价值 ($)",
        "note_cap_intr": "折现后的 sum(max(L_i - K, 0))（即 sigma -> 0 极限）",
        "row_cap_time": "上限时间 / 期权溢价 ($)",
        "note_cap_time": "上限总价格减去远期内在价值",
        "row_cap_vega": "上限总 Vega（全曲线波动率 +1%）",
        "note_cap_vega": "所有 Caplet 波动率同步上升 1 个百分点时的美元涨幅",
        "plt_ns_title": "Nelson-Siegel 零息收益率曲线与各期远期利率",
        "plt_ns_x": "期限 / 付息日（年）",
        "plt_ns_y": "利率 (%)",
        "plt_ns_zero": "零息收益率 y(t)",
        "plt_ns_fwd": "期间远期利率 L(0; T_{i-1}, T_i)",
        "plt_ns_k": "合约执行利率 K ({k:.2f}%)",
        "plt_ns_par": "平价互换利率 ({p:.2f}%)",
        "plt_par_title": "利率上限、下限与付固定互换随执行利率 K 的变化",
        "plt_par_x": "执行利率 K (%)",
        "plt_par_y": "现值（千美元）",
        "plt_par_cap": "利率上限 Cap",
        "plt_par_flr": "利率下限 Floor",
        "plt_par_swp": "Cap - Floor（= 付固定互换）",
        "plt_par_cur": "当前执行利率 K ({k:.2f}%)",
        # Tab 2: Caplets & Vol Hump
        "t2_hdr": "逐期 Caplet 明细拆解与参数化波动率驼峰",
        "t2_plain_hdr": "通俗理解：为什么利率市场的 Caplet 波动率呈「驼峰」形态？",
        "t2_plain_body": (
            "超短期利率紧跟央行近期政策指引，不确定性较低；超长期利率受均值回归压制，波动也趋于收敛；"
            "不确定性往往在中期（约 1 至 3 年）达到顶峰，形成经典的驼峰型波动率曲线 "
            "sigma(T) = (a + b*T)*exp(-c*T) + d。逐期拆解 Caplet 可清晰定位哪几个重置日贡献最多价值与 Vega。"
        ),
        "plt_hump_title": "参数化 Caplet 波动率驼峰 vs 校准平坦 Cap 波动率",
        "plt_hump_x": "Caplet 重置日 T_{i-1}（年）",
        "plt_hump_y": "Black 隐含波动率 (%)",
        "plt_hump_curve": "参数化 Caplet 波动率 sigma(T)",
        "plt_hump_cal": "校准平坦 Cap 波动率 ({v:.2f}%)",
        "plt_hump_ref": "参考平坦波动率 ({v:.2f}%)",
        "plt_cplt_title": "逐期 Caplet / Floorlet 现值与 Vega 分布",
        "plt_cplt_x": "Caplet 付息日 T_i（年）",
        "plt_cplt_y1": "Caplet / Floorlet 现值（千美元）",
        "plt_cplt_y2": "Caplet Vega（每 +1% 波动率，千美元）",
        "plt_cplt_cap": "Caplet 现值",
        "plt_cplt_flr": "Floorlet 现值",
        "plt_cplt_vg": "Caplet Vega (+1%)",
        "t2_tbl_hdr": "逐期 Caplet 估值明细表（共 {n_caplets} 个活跃 Caplet）",
        "col_idx": "期次",
        "col_reset": "重置日 T_{i-1}",
        "col_pay": "付息日 T_i",
        "col_tau": "计息期",
        "col_df": "折现因子",
        "col_fwd": "远期利率 (%)",
        "col_vol": "波动率 (%)",
        "col_c_px": "Caplet ($)",
        "col_f_px": "Floorlet ($)",
        "col_c_intr": "内在价值 ($)",
        "col_c_vega": "Vega (+1%, $)",
        "t2_mc_hdr": "固定种子 T-远期测度蒙特卡洛交叉核验（{paths} 条路径，种子 = {seed}）",
        "t2_mc_body": (
            "每个 Caplet i 在各自对应的 T_i-远期测度下按对数正态远期利率 L_i(T_{{i-1}}) "
            "独立抽样（固定种子 {seed}），用以交叉检验 Black 解析定价引擎。"
        ),
        "col_mc_ana": "Black 解析值 ($)",
        "col_mc_est": "蒙特卡洛均值 ($)",
        "col_mc_se": "MC 标准误 ($)",
        "col_mc_z": "|差值| / SE",
        "row_mc_cap": "利率上限总价 Cap",
        "row_mc_flr": "利率下限总价 Floor",
        # Tab 3: Flat Cap Vol Calibration
        "t3_hdr": "平坦上限波动率校准与期限结构对比",
        "t3_plain_hdr": "通俗理解：现货 Caplet 波动率 vs 市场报价的平坦 Cap 波动率",
        "t3_plain_body": (
            "经纪商对每个期限的 Cap 通常只报一个统一的「平坦波动率」，并将其代入该 Cap 的全部 Caplet 中。"
            "由于长期限 Cap 相当于把前端所有 Caplet 混在一起加权平均，校准得到的平坦 Cap 波动率曲线比"
            "底层 Caplet 驼峰更平滑，且峰值略微右移。本实验使用纯 NumPy 保护牛顿-二分混合求解器实现机器精度校准。"
        ),
        "t3_tbl_hdr": "平坦波动率校准结果汇总",
        "row_tgt_src": "目标 Cap 价格 ($)",
        "note_tgt_src": "平坦波动率校准器需要精确匹配的目标价格",
        "row_arb_bds": "无套利价格区间（内在价值 / 上界）",
        "note_arb_bds": "合法目标价必须严格位于 (内在价值, sum A_i * L_i) 之间",
        "row_cal_vol": "校准平坦波动率 sigma_flat",
        "note_cal_vol": "代入全部 Caplet 后可复现目标价的单一常数波动率",
        "row_cal_rep": "校准后回代 Cap 价格 ($)",
        "note_cal_rep": "用校准得到的 sigma_flat 重新计算的 Black 上限价格",
        "row_cal_err": "校准残差 |回代价 - 目标价|",
        "note_cal_err": "美元绝对误差与每 $1 本金回代误差",
        "row_cal_it": "求解器迭代次数（保护牛顿-二分法）",
        "note_cal_it": "纯 Python/NumPy 实现，不依赖 SciPy",
        "plt_ts_title": "1Y–10Y 隐含平坦 Cap 波动率 vs 底层 Caplet 波动率驼峰",
        "plt_ts_x": "到期期限 T（年）",
        "plt_ts_y": "Black 波动率 (%)",
        "plt_ts_spot": "逐期 Caplet 波动率 sigma(T)",
        "plt_ts_flat": "校准平坦 Cap 波动率 sigma_flat(T)",
        "plt_ts_cur": "当前合约期限 T = {t_yr:.1f}年",
        "plt_conv_title": "平坦波动率校准收敛曲线（保护牛顿-二分法）",
        "plt_conv_x": "迭代步数",
        "plt_conv_y": "每 $1 本金回代误差（对数坐标）",
        "plt_conv_lbl": "单位本金回代误差",
        "plt_diff_title": "逐期 Caplet 价格差异：驼峰波动率 vs 等价平坦波动率（净和为零）",
        "plt_diff_x": "Caplet 付息日 T_i（年）",
        "plt_diff_y": "Caplet(驼峰) - Caplet(平坦) ($)",
        # Tab 4: Verification Panel
        "t4_hdr": "数值与数学基准验证面板",
        "t4_plain": (
            "本面板独立检验 Lab AA 的四项核心数学要求，对照精确平价恒等式、波动率单调性、"
            "零波动率内在价值极限及平坦波动率校准精度，完整展示参考值与误差。"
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
        "chk1a_name": "1a. 上下限平价（平坦波动率）：Cap - Floor == 付固定互换",
        "chk1b_name": "1b. 上下限平价（驼峰波动率）：Cap - Floor == 付固定互换",
        "chk1_crit": "单位误差 <= 1e-10 且美元误差 <= 1e-6",
        "chk2_name": "2. 上限价格随波动率严格递增 (10% -> 50%)",
        "chk2_ref": "严格递增（{n_steps} 步）",
        "chk2_comp": "${p0:,.0f} -> ${p1:,.0f}",
        "chk2_err": "最小增量 = +${min_d:,.2f}",
        "chk2_crit": "每步 delta Cap > 0",
        "chk3a_name": "3a. 代表性 Caplet 在波动率 -> 0 时收敛于折现内在远期收益",
        "chk3b_name": "3b. 完整 Cap 在波动率 -> 0 时收敛于远期内在价值之和",
        "chk3_crit": "|价格(1e-6) - 内在价值| <= {tol:.0e}（单位本金）",
        "chk4_name": "4. 校准平坦波动率精确回代目标 Cap 价格",
        "chk4_crit": "单位误差 <= 1e-10 且美元误差 <= 1e-4",
        "plt_ver_v_title": "验证：利率上限价格随波动率严格递增",
        "plt_ver_v_x": "平坦 Black 波动率 sigma (%)",
        "plt_ver_v_y": "利率上限价格（千美元）",
        "plt_ver_v_lbl": "Black 上限价格",
        "plt_ver_v_intr": "远期内在价值",
        "plt_ver_z_title": "验证：波动率趋近零时 Caplet 与完整 Cap 收敛至内在价值",
        "plt_ver_z_x": "Black 波动率 sigma（%，对数坐标）",
        "plt_ver_z_y": "每 $1 本金 |价格(sigma) - 内在价值|（对数坐标）",
        "plt_ver_z_cplt": "代表性 Caplet 误差",
        "plt_ver_z_cap": "完整 Cap 误差",
        "t4_z_hdr": "验证明细：零波动率收敛阶梯表（Caplet #{idx}，重置日 T = {tr:.2f}年）",
        "col_sig_z": "波动率 sigma (%)",
        "col_cplt_u": "Caplet 单位价格",
        "col_cplt_i": "Caplet 内在价值",
        "col_cplt_e": "|Caplet - 内在价值|",
        "col_cap_e": "|完整 Cap - 内在价值|",
        # Tab 5: Guide
        "t5_hdr": "通俗原理说明与利率上限/下限核心公式",
        "g1_hdr": "1. Nelson-Siegel 零息收益率曲线与远期利率",
        "g1_body": (
            "Nelson-Siegel 模型仅用四个参数即可刻画收益率曲线的水平 (beta_0)、斜率 (beta_1) 与曲率 (beta_2)。"
            "由折现因子 P(0, t) = exp(-y(t)*t) 可直接推出每个计息周期的简单复利远期利率 L_i。"
        ),
        "g2_hdr": "2. Black (1976) Caplet 与 Floorlet 定价公式",
        "g2_body": (
            "在 T_i-远期测度下，远期利率 L_i 是无漂移对数正态鞅，波动率为 sigma_i。"
            "每个 Caplet 等价于以重置日 T_{i-1} 为到期日、执行利率为 K 的折现 Black 看涨期权。"
        ),
        "g3_hdr": "3. 精确上下限平价关系",
        "g3_body": (
            "对每一个独立付息周期 i，买入 Caplet 并卖出同执行价 Floorlet 恒等于线性互换现金流 "
            "tau_i * (L_i - K)，与波动率大小无关。逐期求和即得 Cap - Floor = 付固定互换现值。"
        ),
        "g4_hdr": "4. 参数化 Caplet 波动率驼峰与平坦波动率校准",
        "g4_body": (
            "市场 Caplet 波动率通常遵循 Rebonato 驼峰函数 sigma(T) = (a + b*T)*exp(-c*T) + d。"
            "由于 Black 上限价格关于波动率严格单调递增，任意无套利目标 Cap 价格都对应唯一的平坦波动率 sigma_flat。"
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
# 3. Core Nelson-Siegel, Black-76 Cap/Floor & Calibration Engine (Pure NumPy)
# =============================================================================

def nelson_siegel_zero_rate(
    t: np.ndarray,
    beta0: float,
    beta1: float,
    beta2: float,
    lam: float,
) -> np.ndarray:
    """Continuously compounded Nelson-Siegel zero yield y(t) with smooth t -> 0 limit."""
    t_arr = np.asarray(t, dtype=float)
    scalar = t_arr.ndim == 0
    t_1d = np.atleast_1d(t_arr)
    x = t_1d / max(lam, 1e-9)

    small = np.abs(x) < 1e-6
    x_safe = np.where(small, 1.0, x)
    ex = np.exp(-x_safe)
    l1 = np.where(small, 1.0 - 0.5 * x + (x * x) / 6.0, (1.0 - ex) / x_safe)
    l2 = l1 - np.where(small, 1.0 - x + 0.5 * x * x, ex)

    y = beta0 + beta1 * l1 + beta2 * l2
    return float(y[0]) if scalar else y


def nelson_siegel_df(
    t: np.ndarray,
    beta0: float,
    beta1: float,
    beta2: float,
    lam: float,
) -> np.ndarray:
    """Discount factor P(0, t) = exp(-y(t) * t) from Nelson-Siegel zero curve."""
    t_arr = np.asarray(t, dtype=float)
    y = nelson_siegel_zero_rate(t_arr, beta0, beta1, beta2, lam)
    return np.exp(-y * t_arr)


def build_cap_schedule(
    maturity: float,
    freq: int,
    beta0: float,
    beta1: float,
    beta2: float,
    lam: float,
) -> dict[str, Any]:
    """Build standard live caplet periods [T_{i-1}, T_i] for i = 2..n (first period already fixed)."""
    dt = 1.0 / float(freq)
    n_periods = int(round(maturity * freq))
    if n_periods < 2:
        return {"ok": False, "n_caplets": 0}

    grid = np.array([k * dt for k in range(n_periods + 1)], dtype=float)
    dfs = nelson_siegel_df(grid, beta0, beta1, beta2, lam)

    t_reset = grid[1:-1]
    t_pay = grid[2:]
    taus = t_pay - t_reset
    df_reset = dfs[1:-1]
    df_pay = dfs[2:]
    forwards = (df_reset / df_pay - 1.0) / taus
    annuities = taus * df_pay
    par_swap_rate = float((dfs[1] - dfs[-1]) / np.sum(annuities))

    return {
        "ok": True,
        "n_caplets": len(t_reset),
        "t_reset": t_reset,
        "t_pay": t_pay,
        "taus": taus,
        "df_reset": df_reset,
        "df_pay": df_pay,
        "forwards": forwards,
        "annuities": annuities,
        "par_swap_rate": par_swap_rate,
        "min_forward": float(np.min(forwards)),
        "max_forward": float(np.max(forwards)),
    }


def parametric_caplet_vol(
    t_reset: np.ndarray,
    a: float,
    b: float,
    c: float,
    d: float,
) -> np.ndarray:
    """Rebonato parametric humped caplet volatility: sigma(T) = (a + b*T)*exp(-c*T) + d."""
    t_arr = np.asarray(t_reset, dtype=float)
    return (a + b * t_arr) * np.exp(-c * t_arr) + d


def black_caplets_unit(
    t_reset: np.ndarray,
    annuities: np.ndarray,
    forwards: np.ndarray,
    strike: float,
    vols: np.ndarray,
) -> dict[str, Any]:
    """Price caplets, floorlets, payer swaplets, and Greeks per $1 notional under Black's model."""
    v_arr = np.broadcast_to(np.asarray(vols, dtype=float), forwards.shape).copy()
    sqrt_t = np.sqrt(np.maximum(t_reset, 0.0))
    vol_sqrt_t = v_arr * sqrt_t

    intr_cap = annuities * np.maximum(forwards - strike, 0.0)
    intr_flr = annuities * np.maximum(strike - forwards, 0.0)
    swaplets = annuities * (forwards - strike)

    small = vol_sqrt_t <= 1e-12
    vst_safe = np.where(small, 1.0, vol_sqrt_t)
    log_fk = np.log(np.maximum(forwards, 1e-15) / max(strike, 1e-15))
    d1 = (log_fk + 0.5 * vst_safe * vst_safe) / vst_safe
    d2 = d1 - vst_safe

    nd1 = norm_cdf(d1)
    nd2 = norm_cdf(d2)
    nmd1 = norm_cdf(-d1)
    nmd2 = norm_cdf(-d2)

    caplets = np.where(small, intr_cap, annuities * (forwards * nd1 - strike * nd2))
    floorlets = np.where(small, intr_flr, annuities * (strike * nmd2 - forwards * nmd1))
    vegas = np.where(small, 0.0, annuities * forwards * sqrt_t * norm_pdf(d1))
    cap_deltas = np.where(small, annuities * (forwards > strike).astype(float), annuities * nd1)

    cap_u = float(np.sum(caplets))
    flr_u = float(np.sum(floorlets))
    swp_u = float(np.sum(swaplets))
    parity_err_u = abs((cap_u - flr_u) - swp_u)

    return {
        "caplets": caplets,
        "floorlets": floorlets,
        "swaplets": swaplets,
        "intr_caplets": intr_cap,
        "vegas": vegas,
        "cap_deltas": cap_deltas,
        "cap_unit": cap_u,
        "floor_unit": flr_u,
        "swap_unit": swp_u,
        "intr_cap_unit": float(np.sum(intr_cap)),
        "max_cap_unit": float(np.sum(annuities * forwards)),
        "vega_unit": float(np.sum(vegas)),
        "parity_err_unit": parity_err_u,
    }


def calibrate_flat_cap_vol(
    t_reset: np.ndarray,
    annuities: np.ndarray,
    forwards: np.ndarray,
    strike: float,
    target_cap_unit: float,
    max_iter: int = 80,
) -> dict[str, Any]:
    """Calibrate flat Black cap volatility via pure-NumPy safeguarded Newton-Bisection."""
    intr_u = float(np.sum(annuities * np.maximum(forwards - strike, 0.0)))
    max_u = float(np.sum(annuities * forwards))
    if target_cap_unit <= intr_u + 1e-15 or target_cap_unit >= max_u - 1e-15:
        return {
            "ok": False,
            "intr_unit": intr_u,
            "max_unit": max_u,
        }

    lo = 1e-6
    hi = 0.50
    while black_caplets_unit(t_reset, annuities, forwards, strike, hi)["cap_unit"] < target_cap_unit and hi < 20.0:
        hi *= 2.0
    if black_caplets_unit(t_reset, annuities, forwards, strike, hi)["cap_unit"] < target_cap_unit:
        return {"ok": False, "intr_unit": intr_u, "max_unit": max_u}

    sig = 0.25 if (lo < 0.25 < hi) else 0.5 * (lo + hi)
    history_err: list[float] = []
    iters_done = 0

    for it in range(1, max_iter + 1):
        iters_done = it
        res = black_caplets_unit(t_reset, annuities, forwards, strike, sig)
        diff = res["cap_unit"] - target_cap_unit
        err = abs(diff)
        history_err.append(err)

        if diff < 0.0:
            lo = sig
        else:
            hi = sig

        if err <= 1e-14 or (hi - lo) <= 1e-14:
            break

        vega = res["vega_unit"]
        if vega > 1e-14:
            sig_new = sig - diff / vega
            if lo < sig_new < hi:
                sig = sig_new
            else:
                sig = 0.5 * (lo + hi)
        else:
            sig = 0.5 * (lo + hi)

    final_res = black_caplets_unit(t_reset, annuities, forwards, strike, sig)
    return {
        "ok": True,
        "flat_vol": sig,
        "repriced_unit": final_res["cap_unit"],
        "abs_err_unit": abs(final_res["cap_unit"] - target_cap_unit),
        "iterations": iters_done,
        "history_err": history_err,
        "intr_unit": intr_u,
        "max_unit": max_u,
        "caplets_flat": final_res["caplets"],
    }


@st.cache_data(show_spinner=False)
def simulate_caplets_mc(
    t_reset: tuple[float, ...],
    annuities: tuple[float, ...],
    forwards: tuple[float, ...],
    vols: tuple[float, ...],
    strike: float,
    notional: float,
    n_paths: int,
    seed: int,
) -> dict[str, float]:
    """Seed-fixed T_i-forward-measure lognormal MC cross-check (antithetic variates)."""
    rng = np.random.default_rng(int(seed))
    n_half = max(200, n_paths // 2)
    n_c = len(t_reset)

    tr = np.asarray(t_reset, dtype=float)
    ann = np.asarray(annuities, dtype=float)
    fwd = np.asarray(forwards, dtype=float)
    sig = np.asarray(vols, dtype=float)

    cap_mean = 0.0
    cap_var = 0.0
    flr_mean = 0.0
    flr_var = 0.0

    for i in range(n_c):
        z = rng.standard_normal(n_half)
        drift = -0.5 * sig[i] * sig[i] * tr[i]
        vol_s = sig[i] * math.sqrt(tr[i])
        f_a = fwd[i] * np.exp(drift + vol_s * z)
        f_b = fwd[i] * np.exp(drift - vol_s * z)

        c_pair = notional * ann[i] * 0.5 * (np.maximum(f_a - strike, 0.0) + np.maximum(f_b - strike, 0.0))
        fl_pair = notional * ann[i] * 0.5 * (np.maximum(strike - f_a, 0.0) + np.maximum(strike - f_b, 0.0))

        cap_mean += float(np.mean(c_pair))
        cap_var += float(np.var(c_pair, ddof=1) / n_half)
        flr_mean += float(np.mean(fl_pair))
        flr_var += float(np.var(fl_pair, ddof=1) / n_half)

    return {
        "cap_mean": cap_mean,
        "cap_se": math.sqrt(cap_var),
        "flr_mean": flr_mean,
        "flr_se": math.sqrt(flr_var),
    }


# =============================================================================
# 4. Cached Sweeps & Independent Verification Suite
# =============================================================================

@st.cache_data(show_spinner=False)
def compute_flat_vol_term_structure(
    freq: int,
    beta0: float,
    beta1: float,
    beta2: float,
    lam: float,
    strike: float,
    vol_a: float,
    vol_b: float,
    vol_c: float,
    vol_d: float,
) -> dict[str, Any]:
    """Calibrate implied flat cap volatility across maturities 1Y..10Y from humped caplet vol."""
    mats = [1.0, 2.0, 3.0, 4.0, 5.0, 7.0, 10.0]
    flat_vols = []
    valid_mats = []
    for mt in mats:
        sch = build_cap_schedule(mt, freq, beta0, beta1, beta2, lam)
        if not sch["ok"] or sch["min_forward"] <= 1e-6:
            continue
        cv = parametric_caplet_vol(sch["t_reset"], vol_a, vol_b, vol_c, vol_d)
        if float(np.min(cv)) <= 0.005:
            continue
        res_h = black_caplets_unit(sch["t_reset"], sch["annuities"], sch["forwards"], strike, cv)
        cal_m = calibrate_flat_cap_vol(
            sch["t_reset"], sch["annuities"], sch["forwards"], strike, res_h["cap_unit"]
        )
        if cal_m["ok"]:
            valid_mats.append(mt)
            flat_vols.append(cal_m["flat_vol"])
    return {"mats": valid_mats, "flat_vols": flat_vols}


@st.cache_data(show_spinner=False)
def run_verification_suite(
    t_reset: tuple[float, ...],
    annuities: tuple[float, ...],
    forwards: tuple[float, ...],
    strike: float,
    notional: float,
    flat_vol: float,
    hump_vols: tuple[float, ...],
    target_cap_unit: float,
) -> dict[str, Any]:
    """Independently run all four Lab AA verification checks."""
    tr = np.asarray(t_reset, dtype=float)
    ann = np.asarray(annuities, dtype=float)
    fwd = np.asarray(forwards, dtype=float)
    hv = np.asarray(hump_vols, dtype=float)

    # Check 1: Cap-Floor Parity under both Flat Vol and Humped Vol
    res_flat = black_caplets_unit(tr, ann, fwd, strike, flat_vol)
    res_hump = black_caplets_unit(tr, ann, fwd, strike, hv)

    # Check 2: Cap price strictly increases with volatility
    vol_ladder = [0.10, 0.20, 0.30, 0.40, 0.50]
    vol_cap_dlr = [
        notional * black_caplets_unit(tr, ann, fwd, strike, vv)["cap_unit"] for vv in vol_ladder
    ]
    vol_deltas = [vol_cap_dlr[i + 1] - vol_cap_dlr[i] for i in range(len(vol_cap_dlr) - 1)]

    # Check 3: Representative caplet & full cap -> intrinsic forward payoff as vol -> 0
    # Pick an ITM caplet if one exists, otherwise the middle caplet
    itm_idx = np.where(fwd > strike)[0]
    rep_idx = int(itm_idx[len(itm_idx) // 2]) if len(itm_idx) > 0 else len(fwd) // 2
    zero_vols = [0.30, 0.10, 0.02, 0.005, 0.0005, 1e-6]
    zero_rows: list[dict[str, float]] = []
    for zv in zero_vols:
        rz = black_caplets_unit(tr, ann, fwd, strike, zv)
        cplt_p = float(rz["caplets"][rep_idx])
        cplt_i = float(rz["intr_caplets"][rep_idx])
        zero_rows.append(
            {
                "sigma": zv,
                "cplt_price": cplt_p,
                "cplt_intr": cplt_i,
                "cplt_err": abs(cplt_p - cplt_i),
                "cap_price": rz["cap_unit"],
                "cap_intr": rz["intr_cap_unit"],
                "cap_err": abs(rz["cap_unit"] - rz["intr_cap_unit"]),
            }
        )

    # Check 4: Calibrated flat vol reprices target cap
    cal = calibrate_flat_cap_vol(tr, ann, fwd, strike, target_cap_unit)

    return {
        "res_flat": res_flat,
        "res_hump": res_hump,
        "vol_ladder": vol_ladder,
        "vol_cap_dlr": vol_cap_dlr,
        "vol_deltas": vol_deltas,
        "rep_idx": rep_idx,
        "rep_t_reset": float(tr[rep_idx]),
        "zero_rows": zero_rows,
        "cal": cal,
    }


# =============================================================================
# 5. Validation & Formatting Helpers
# =============================================================================

def validate_inputs(
    lam: float,
    maturity: float,
    freq: int,
    strike: float,
    notional_m: float,
    flat_vol_pct: float,
    sch: dict[str, Any],
    hump_vols: np.ndarray,
    t: dict[str, str],
) -> list[str]:
    """Return localized input validation errors (empty if all inputs are valid)."""
    errs: list[str] = []
    if lam <= 0.0:
        errs.append(t["val_lam_pos"])
    if not sch["ok"] or sch["n_caplets"] < 1:
        errs.append(t["val_mat_min"])
    if strike <= 0.0:
        errs.append(t["val_strike_pos"])
    if notional_m <= 0.0:
        errs.append(t["val_notional_pos"])
    if flat_vol_pct < 1.0 or flat_vol_pct > 200.0:
        errs.append(t["val_flat_vol"])
    if sch["ok"] and sch["min_forward"] <= 1e-6:
        errs.append(t["val_neg_fwd"].format(min_f=sch["min_forward"] * 100.0))
    if len(hump_vols) > 0 and float(np.min(hump_vols)) <= 0.005:
        errs.append(t["val_neg_vol"].format(min_v=float(np.min(hump_vols)) * 100.0))
    return errs


def markdown_table(headers: list[str], rows: list[list[str]]) -> str:
    """Render a clean Markdown table without pandas."""
    h_line = "| " + " | ".join(headers) + " |"
    s_line = "| " + " | ".join(["---"] * len(headers)) + " |"
    b_lines = ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join([h_line, s_line] + b_lines)


# =============================================================================
# 6. Streamlit Application Layout
# =============================================================================

def main() -> None:
    st.set_page_config(page_title="#31 · Interest Rate Caps & Floors", layout="wide")

    # Language toggle
    lang_choice = st.sidebar.radio(
        TRANSLATIONS["en"]["lang_label"],
        options=["English", "中文"],
        horizontal=True, key="flab::w::lab31::lang",
    )
    lang = "en" if lang_choice == "English" else "zh"
    t = TRANSLATIONS[lang]

    can_plot_zh = configure_matplotlib_fonts(lang)
    pt = t if (lang == "en" or can_plot_zh) else TRANSLATIONS["en"]

    # Sidebar: Nelson-Siegel Curve
    st.sidebar.markdown(f"### {t['sb_ns_hdr']}")
    b0_pct = st.sidebar.slider(
        t["inp_b0"], min_value=1.0, max_value=10.0, step=0.25, help=t["help_ns"], key="flab::w::lab31::b0_pct"
    )
    b1_pct = st.sidebar.slider(t["inp_b1"], min_value=-4.0, max_value=4.0, step=0.20, key="flab::w::lab31::b1_pct")
    b2_pct = st.sidebar.slider(t["inp_b2"], min_value=-4.0, max_value=4.0, step=0.20, key="flab::w::lab31::b2_pct")
    lam = st.sidebar.slider(t["inp_lam"], min_value=0.5, max_value=5.0, step=0.25, key="flab::w::lab31::lam")

    # Sidebar: Cap / Floor Contract
    st.sidebar.markdown(f"### {t['sb_cap_hdr']}")
    maturity = st.sidebar.slider(t["inp_mat"], min_value=1.0, max_value=10.0, step=0.5, key="flab::w::lab31::maturity")
    freq = st.sidebar.selectbox(
        t["inp_freq"], options=[4, 2],
        format_func=lambda f: t["freq_q"] if f == 4 else t["freq_s"],
        key="flab::w::lab31::freq",
    )
    strike_pct = st.sidebar.slider(t["inp_strike"], min_value=0.50, max_value=10.00, step=0.25, key="flab::w::lab31::strike_pct")
    notional_m = st.sidebar.number_input(
        t["inp_notional"], min_value=1.0, max_value=500.0, step=1.0, key="flab::w::lab31::notional_m"
    )

    beta0 = b0_pct / 100.0
    beta1 = b1_pct / 100.0
    beta2 = b2_pct / 100.0
    strike = strike_pct / 100.0
    notional = notional_m * 1e6

    # Preview forward par swap rate in sidebar
    sch = build_cap_schedule(maturity, freq, beta0, beta1, beta2, lam)
    if sch["ok"]:
        st.sidebar.caption(t["sb_par_hint"].format(par=sch["par_swap_rate"] * 100.0))

    # Sidebar: Parametric Volatility Hump & Calibration
    st.sidebar.markdown(f"### {t['sb_vol_hdr']}")
    vol_a = st.sidebar.slider(
        t["inp_vol_a"], min_value=-0.05, max_value=0.20, step=0.01, help=t["help_hump"], key="flab::w::lab31::vol_a"
    )
    vol_b = st.sidebar.slider(t["inp_vol_b"], min_value=0.00, max_value=0.50, step=0.02, key="flab::w::lab31::vol_b")
    vol_c = st.sidebar.slider(t["inp_vol_c"], min_value=0.10, max_value=2.00, step=0.05, key="flab::w::lab31::vol_c")
    vol_d = st.sidebar.slider(t["inp_vol_d"], min_value=0.05, max_value=0.40, step=0.01, key="flab::w::lab31::vol_d")
    flat_vol_pct = st.sidebar.slider(t["inp_flat_vol"], min_value=5.0, max_value=80.0, step=1.0, key="flab::w::lab31::flat_vol_pct")
    cal_mode = st.sidebar.radio(
        t["inp_cal_mode"], options=["cal_mode_hump", "cal_mode_custom"],
        format_func=t.__getitem__, help=t["help_cal"], key="flab::w::lab31::target_source",
    )

    # Default custom target price near the humped cap price
    hump_vols_pre = (
        parametric_caplet_vol(sch["t_reset"], vol_a, vol_b, vol_c, vol_d) if sch["ok"] else np.array([])
    )
    default_custom_px = 250000.0
    if sch["ok"] and sch["min_forward"] > 1e-6 and len(hump_vols_pre) > 0 and float(np.min(hump_vols_pre)) > 0.005:
        pre_res = black_caplets_unit(sch["t_reset"], sch["annuities"], sch["forwards"], strike, hump_vols_pre)
        default_custom_px = round(notional * pre_res["cap_unit"], 2)

    custom_px_dlr = st.sidebar.number_input(
        t["inp_custom_px"],
        min_value=1.0,
        max_value=500000000.0,
        value=float(max(1.0, default_custom_px)),
        step=5000.0,
        disabled=(cal_mode == "cal_mode_hump"), key="flab::w::lab31::custom_px_dlr",
    )

    # Sidebar: Forward-Measure MC Cross-Check
    st.sidebar.markdown(f"### {t['sb_mc_hdr']}")
    mc_paths = st.sidebar.slider(t["inp_mc_paths"], min_value=1000, max_value=20000, step=1000, key="flab::w::lab31::mc_paths")
    seed = st.sidebar.number_input(
        t["inp_seed"], min_value=0, max_value=999999, step=1, help=t["help_seed"], key="flab::w::lab31::seed"
    )

    # Title
    st.title(t["app_title"])
    st.caption(t["app_subtitle"])

    # Input validation
    val_errs = validate_inputs(
        lam, maturity, freq, strike, notional_m, flat_vol_pct, sch, hump_vols_pre, t
    )
    if val_errs:
        st.error(t["val_err_hdr"])
        for msg in val_errs:
            st.markdown(f"- {msg}")
        st.stop()

    flat_vol = flat_vol_pct / 100.0
    t_reset = sch["t_reset"]
    t_pay = sch["t_pay"]
    taus = sch["taus"]
    df_pay = sch["df_pay"]
    forwards = sch["forwards"]
    annuities = sch["annuities"]
    hump_vols = hump_vols_pre

    # Price under Humped Caplet Vol and Reference Flat Vol
    res_hump = black_caplets_unit(t_reset, annuities, forwards, strike, hump_vols)
    res_flat = black_caplets_unit(t_reset, annuities, forwards, strike, flat_vol)

    # Calibration target
    if cal_mode == "cal_mode_hump":
        target_cap_unit = res_hump["cap_unit"]
    else:
        target_cap_unit = custom_px_dlr / notional

    cal_res = calibrate_flat_cap_vol(t_reset, annuities, forwards, strike, target_cap_unit)
    if not cal_res["ok"]:
        st.error(t["val_err_hdr"])
        st.markdown(
            "- "
            + t["val_custom_arb"].format(
                tgt=target_cap_unit * notional,
                lo=cal_res["intr_unit"] * notional,
                hi=cal_res["max_unit"] * notional,
            )
        )
        st.stop()

    # Advisory if strike is deeply OTM
    if strike > sch["max_forward"] + 0.025:
        st.info(t["warn_deep_otm"].format(k=strike_pct, mf=sch["max_forward"] * 100.0))

    # Term structure of calibrated flat cap vols, MC check & verification suite
    ts_flat = compute_flat_vol_term_structure(
        freq, beta0, beta1, beta2, lam, strike, vol_a, vol_b, vol_c, vol_d
    )
    mc_check = simulate_caplets_mc(
        tuple(float(x) for x in t_reset),
        tuple(float(x) for x in annuities),
        tuple(float(x) for x in forwards),
        tuple(float(x) for x in hump_vols),
        strike,
        notional,
        mc_paths,
        int(seed),
    )
    verif = run_verification_suite(
        tuple(float(x) for x in t_reset),
        tuple(float(x) for x in annuities),
        tuple(float(x) for x in forwards),
        strike,
        notional,
        flat_vol,
        tuple(float(x) for x in hump_vols),
        target_cap_unit,
    )

    # Peak of parametric caplet vol curve on [0, 10Y]
    t_pk_grid = np.linspace(0.0, max(10.0, maturity), 400)
    v_pk_grid = parametric_caplet_vol(t_pk_grid, vol_a, vol_b, vol_c, vol_d)
    idx_pk = int(np.argmax(v_pk_grid))
    peak_vol_pct = float(v_pk_grid[idx_pk]) * 100.0
    peak_t = float(t_pk_grid[idx_pk])

    # Top KPI Strip
    cap_hump_dlr = notional * res_hump["cap_unit"]
    flr_hump_dlr = notional * res_hump["floor_unit"]
    cap_flat_dlr = notional * res_flat["cap_unit"]
    swap_dlr = notional * res_hump["swap_unit"]

    k1, k2, k3, k4 = st.columns(4)
    k1.metric(
        t["kpi_cap_hump"],
        f"${cap_hump_dlr:,.0f}",
        t["kpi_cap_sub"].format(ref=cap_flat_dlr, pct=res_hump["cap_unit"] * 100.0),
    )
    k2.metric(
        t["kpi_floor_hump"],
        f"${flr_hump_dlr:,.0f}",
        t["kpi_floor_sub"].format(swp=swap_dlr),
    )
    k3.metric(
        t["kpi_cal_vol"],
        f"{cal_res['flat_vol'] * 100.0:.3f}%",
        t["kpi_cal_sub"].format(err=cal_res["abs_err_unit"], iters=cal_res["iterations"]),
    )
    k4.metric(
        t["kpi_hump_peak"],
        f"{peak_vol_pct:.2f}%",
        t["kpi_hump_sub"].format(peak=peak_vol_pct, t_pk=peak_t),
    )

    # Tabs
    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        [t["tab_curve"], t["tab_caplets"], t["tab_calib"], t["tab_verify"], t["tab_guide"]]
    )

    # -------------------------------------------------------------------------
    # TAB 1: Nelson-Siegel Curve & Cap/Floor Pricing
    # -------------------------------------------------------------------------
    with tab1:
        st.subheader(t["t1_hdr"])
        with st.expander(t["t1_plain_hdr"], expanded=True):
            st.write(t["t1_plain_body"])
            st.latex(
                r"\mathrm{Cap}(K) - \mathrm{Floor}(K) = N \sum_{i=2}^{n} \tau_i P(0, T_i)(L_i - K) = V_{\mathrm{Payer\ Swap}}(K)"
            )

        st.markdown(f"#### {t['t1_tbl_hdr'].format(n=notional_m, k=strike_pct, t_yr=maturity)}")
        t1_rows = [
            [
                t["row_cap_px"],
                f"**${cap_hump_dlr:,.2f}**",
                f"${cap_flat_dlr:,.2f}",
                t["note_cap_px"],
            ],
            [
                t["row_floor_px"],
                f"**${flr_hump_dlr:,.2f}**",
                f"${notional * res_flat['floor_unit']:,.2f}",
                t["note_floor_px"],
            ],
            [
                t["row_swap_px"],
                f"${swap_dlr:+,.2f}",
                f"${notional * res_flat['swap_unit']:+,.2f}",
                t["note_swap_px"],
            ],
            [
                t["row_parity_gap"],
                f"{res_hump['parity_err_unit']:.2e} (unit) / ${res_hump['parity_err_unit'] * notional:.2e}",
                f"{res_flat['parity_err_unit']:.2e} (unit) / ${res_flat['parity_err_unit'] * notional:.2e}",
                t["note_parity_gap"],
            ],
            [
                t["row_par_rate"],
                f"{sch['par_swap_rate'] * 100.0:.3f}%",
                f"{sch['par_swap_rate'] * 100.0:.3f}%",
                t["note_par_rate"],
            ],
            [
                t["row_cap_intr"],
                f"${notional * res_hump['intr_cap_unit']:,.2f}",
                f"${notional * res_flat['intr_cap_unit']:,.2f}",
                t["note_cap_intr"],
            ],
            [
                t["row_cap_time"],
                f"${notional * (res_hump['cap_unit'] - res_hump['intr_cap_unit']):,.2f}",
                f"${notional * (res_flat['cap_unit'] - res_flat['intr_cap_unit']):,.2f}",
                t["note_cap_time"],
            ],
            [
                t["row_cap_vega"],
                f"${notional * res_hump['vega_unit'] * 0.01:,.2f}",
                f"${notional * res_flat['vega_unit'] * 0.01:,.2f}",
                t["note_cap_vega"],
            ],
        ]
        st.markdown(
            markdown_table(
                [
                    t["col_metric"],
                    t["col_hump_col"],
                    t["col_flat_col"].format(v=flat_vol_pct),
                    t["col_notes"],
                ],
                t1_rows,
            )
        )

        col_c1, col_c2 = st.columns(2)
        with col_c1:
            fig1, ax1 = plt.subplots(figsize=(6.2, 4.0))
            t_ns = np.linspace(0.0, max(10.0, maturity), 180)
            y_ns = nelson_siegel_zero_rate(t_ns, beta0, beta1, beta2, lam) * 100.0
            ax1.plot(t_ns, y_ns, color="#1f77b4", lw=2.2, label=pt["plt_ns_zero"])
            ax1.plot(t_pay, forwards * 100.0, marker="o", ms=4.0, lw=1.8, color="#ff7f0e", label=pt["plt_ns_fwd"])
            ax1.axhline(strike_pct, color="#d62728", ls="--", lw=1.4, label=pt["plt_ns_k"].format(k=strike_pct))
            ax1.axhline(
                sch["par_swap_rate"] * 100.0,
                color="#2ca02c",
                ls=":",
                lw=1.5,
                label=pt["plt_ns_par"].format(p=sch["par_swap_rate"] * 100.0),
            )
            ax1.set_title(pt["plt_ns_title"])
            ax1.set_xlabel(pt["plt_ns_x"])
            ax1.set_ylabel(pt["plt_ns_y"])
            ax1.grid(alpha=0.25)
            ax1.legend(fontsize=7.8)
            fig1.tight_layout()
            st.pyplot(fig1)
            plt.close(fig1)

        with col_c2:
            k_lo = max(0.005, min(strike, sch["min_forward"]) * 0.55)
            k_hi = max(strike, sch["max_forward"]) * 1.55
            k_grid = np.linspace(k_lo, k_hi, 35)
            caps_k, flrs_k, swps_k = [], [], []
            for kv in k_grid:
                rk = black_caplets_unit(t_reset, annuities, forwards, float(kv), hump_vols)
                caps_k.append(notional * rk["cap_unit"] / 1000.0)
                flrs_k.append(notional * rk["floor_unit"] / 1000.0)
                swps_k.append(notional * rk["swap_unit"] / 1000.0)

            fig2, ax2 = plt.subplots(figsize=(6.2, 4.0))
            ax2.plot(k_grid * 100.0, caps_k, color="#1f77b4", lw=2.2, label=pt["plt_par_cap"])
            ax2.plot(k_grid * 100.0, flrs_k, color="#d62728", lw=2.2, label=pt["plt_par_flr"])
            ax2.plot(k_grid * 100.0, swps_k, color="#2ca02c", ls="--", lw=1.8, label=pt["plt_par_swp"])
            ax2.axhline(0.0, color="#555555", lw=0.9, ls=":")
            ax2.axvline(strike_pct, color="#7f7f7f", ls="-.", lw=1.2, label=pt["plt_par_cur"].format(k=strike_pct))
            ax2.set_title(pt["plt_par_title"])
            ax2.set_xlabel(pt["plt_par_x"])
            ax2.set_ylabel(pt["plt_par_y"])
            ax2.grid(alpha=0.25)
            ax2.legend(fontsize=8.0)
            fig2.tight_layout()
            st.pyplot(fig2)
            plt.close(fig2)

    # -------------------------------------------------------------------------
    # TAB 2: Caplet Breakdown & Parametric Volatility Hump
    # -------------------------------------------------------------------------
    with tab2:
        st.subheader(t["t2_hdr"])
        with st.expander(t["t2_plain_hdr"], expanded=True):
            st.write(t["t2_plain_body"])
            st.latex(
                r"\sigma_{\mathrm{caplet}}(T) = (a + b T)e^{-c T} + d, \qquad "
                r"\mathrm{Caplet}_i = N\,\tau_i P(0, T_i)\left[L_i\Phi(d_{1,i}) - K\Phi(d_{2,i})\right]"
            )

        col_h1, col_h2 = st.columns(2)
        with col_h1:
            fig_h1, ax_h1 = plt.subplots(figsize=(6.2, 4.0))
            t_sm = np.linspace(0.0, max(maturity, 5.0), 160)
            v_sm = parametric_caplet_vol(t_sm, vol_a, vol_b, vol_c, vol_d) * 100.0
            ax_h1.plot(t_sm, v_sm, color="#1f77b4", lw=2.2, label=pt["plt_hump_curve"])
            ax_h1.scatter(t_reset, hump_vols * 100.0, color="#1f77b4", s=28, zorder=5)
            ax_h1.axhline(
                cal_res["flat_vol"] * 100.0,
                color="#d62728",
                ls="--",
                lw=1.7,
                label=pt["plt_hump_cal"].format(v=cal_res["flat_vol"] * 100.0),
            )
            ax_h1.axhline(
                flat_vol_pct,
                color="#2ca02c",
                ls=":",
                lw=1.5,
                label=pt["plt_hump_ref"].format(v=flat_vol_pct),
            )
            ax_h1.set_title(pt["plt_hump_title"])
            ax_h1.set_xlabel(pt["plt_hump_x"])
            ax_h1.set_ylabel(pt["plt_hump_y"])
            ax_h1.grid(alpha=0.25)
            ax_h1.legend(fontsize=8.0)
            fig_h1.tight_layout()
            st.pyplot(fig_h1)
            plt.close(fig_h1)

        with col_h2:
            fig_h2, ax_h2a = plt.subplots(figsize=(6.2, 4.0))
            bar_w = 0.35 / float(freq)
            cap_k_bar = (notional * res_hump["caplets"]) / 1000.0
            flr_k_bar = (notional * res_hump["floorlets"]) / 1000.0
            vg_k_line = (notional * res_hump["vegas"] * 0.01) / 1000.0

            ax_h2a.bar(t_pay - 0.5 * bar_w, cap_k_bar, width=bar_w, color="#1f77b4", alpha=0.80, label=pt["plt_cplt_cap"])
            ax_h2a.bar(t_pay + 0.5 * bar_w, flr_k_bar, width=bar_w, color="#ff7f0e", alpha=0.70, label=pt["plt_cplt_flr"])
            ax_h2a.set_xlabel(pt["plt_cplt_x"])
            ax_h2a.set_ylabel(pt["plt_cplt_y1"], color="#1f77b4")
            ax_h2a.tick_params(axis="y", labelcolor="#1f77b4")
            ax_h2a.grid(axis="y", alpha=0.25)

            ax_h2b = ax_h2a.twinx()
            ax_h2b.plot(t_pay, vg_k_line, color="#d62728", marker="o", ms=3.5, lw=1.7, label=pt["plt_cplt_vg"])
            ax_h2b.set_ylabel(pt["plt_cplt_y2"], color="#d62728")
            ax_h2b.tick_params(axis="y", labelcolor="#d62728")

            l1, lb1 = ax_h2a.get_legend_handles_labels()
            l2, lb2 = ax_h2b.get_legend_handles_labels()
            ax_h2a.legend(l1 + l2, lb1 + lb2, fontsize=7.6, loc="upper left")
            ax_h2a.set_title(pt["plt_cplt_title"])
            fig_h2.tight_layout()
            st.pyplot(fig_h2)
            plt.close(fig_h2)

        # Caplet-by-caplet table
        st.markdown(f"#### {t['t2_tbl_hdr'].format(n_caplets=sch['n_caplets'])}")
        cplt_rows: list[list[str]] = []
        for i in range(sch["n_caplets"]):
            cplt_rows.append(
                [
                    str(i + 1),
                    f"{t_reset[i]:.2f}Y",
                    f"{t_pay[i]:.2f}Y",
                    f"{taus[i]:.2f}",
                    f"{df_pay[i]:.5f}",
                    f"{forwards[i] * 100.0:.3f}%",
                    f"{hump_vols[i] * 100.0:.2f}%",
                    f"${notional * res_hump['caplets'][i]:,.2f}",
                    f"${notional * res_hump['floorlets'][i]:,.2f}",
                    f"${notional * res_hump['intr_caplets'][i]:,.2f}",
                    f"${notional * res_hump['vegas'][i] * 0.01:,.2f}",
                ]
            )
        st.markdown(
            markdown_table(
                [
                    t["col_idx"],
                    t["col_reset"],
                    t["col_pay"],
                    t["col_tau"],
                    t["col_df"],
                    t["col_fwd"],
                    t["col_vol"],
                    t["col_c_px"],
                    t["col_f_px"],
                    t["col_c_intr"],
                    t["col_c_vega"],
                ],
                cplt_rows,
            )
        )

        # Seed-fixed Forward-Measure MC Cross-Check
        st.markdown(f"#### {t['t2_mc_hdr'].format(paths=mc_paths, seed=int(seed))}")
        st.caption(t["t2_mc_body"].format(seed=int(seed)))
        mc_rows = [
            [
                t["row_mc_cap"],
                f"${cap_hump_dlr:,.2f}",
                f"${mc_check['cap_mean']:,.2f}",
                f"${mc_check['cap_se']:,.2f}",
                f"{abs(mc_check['cap_mean'] - cap_hump_dlr) / max(mc_check['cap_se'], 1e-12):.2f}",
            ],
            [
                t["row_mc_flr"],
                f"${flr_hump_dlr:,.2f}",
                f"${mc_check['flr_mean']:,.2f}",
                f"${mc_check['flr_se']:,.2f}",
                f"{abs(mc_check['flr_mean'] - flr_hump_dlr) / max(mc_check['flr_se'], 1e-12):.2f}",
            ],
        ]
        st.markdown(
            markdown_table(
                [t["col_metric"], t["col_mc_ana"], t["col_mc_est"], t["col_mc_se"], t["col_mc_z"]],
                mc_rows,
            )
        )

    # -------------------------------------------------------------------------
    # TAB 3: Flat Cap Vol Calibration
    # -------------------------------------------------------------------------
    with tab3:
        st.subheader(t["t3_hdr"])
        with st.expander(t["t3_plain_hdr"], expanded=True):
            st.write(t["t3_plain_body"])
            st.latex(
                r"\sum_{i=2}^{n}\mathrm{Caplet}_i^{\mathrm{Black}}\!\left(L_i, K, T_{i-1}, \sigma_{\mathrm{flat}}\right) = C_{\mathrm{target}}"
            )

        st.markdown(f"#### {t['t3_tbl_hdr']}")
        cal_tbl = [
            [t["row_tgt_src"], f"**${target_cap_unit * notional:,.2f}**", t["note_tgt_src"]],
            [
                t["row_arb_bds"],
                f"${cal_res['intr_unit'] * notional:,.2f} / ${cal_res['max_unit'] * notional:,.2f}",
                t["note_arb_bds"],
            ],
            [t["row_cal_vol"], f"**{cal_res['flat_vol'] * 100.0:.4f}%**", t["note_cal_vol"]],
            [t["row_cal_rep"], f"${cal_res['repriced_unit'] * notional:,.2f}", t["note_cal_rep"]],
            [
                t["row_cal_err"],
                f"${cal_res['abs_err_unit'] * notional:.2e} ({cal_res['abs_err_unit']:.2e} unit)",
                t["note_cal_err"],
            ],
            [t["row_cal_it"], f"{cal_res['iterations']}", t["note_cal_it"]],
        ]
        st.markdown(markdown_table([t["col_metric"], t["col_value"], t["col_notes"]], cal_tbl))

        col_k1, col_k2 = st.columns(2)
        with col_k1:
            fig_ts, ax_ts = plt.subplots(figsize=(6.2, 4.0))
            t_dense = np.linspace(0.0, 10.0, 180)
            v_spot_d = parametric_caplet_vol(t_dense, vol_a, vol_b, vol_c, vol_d) * 100.0
            ax_ts.plot(t_dense, v_spot_d, color="#1f77b4", lw=2.2, label=pt["plt_ts_spot"])
            if len(ts_flat["mats"]) > 0:
                ax_ts.plot(
                    ts_flat["mats"],
                    [fv * 100.0 for fv in ts_flat["flat_vols"]],
                    marker="s",
                    ms=5.0,
                    lw=2.1,
                    ls="--",
                    color="#d62728",
                    label=pt["plt_ts_flat"],
                )
            ax_ts.axvline(
                maturity, color="#2ca02c", ls=":", lw=1.5, label=pt["plt_ts_cur"].format(t_yr=maturity)
            )
            ax_ts.set_title(pt["plt_ts_title"])
            ax_ts.set_xlabel(pt["plt_ts_x"])
            ax_ts.set_ylabel(pt["plt_ts_y"])
            ax_ts.grid(alpha=0.25)
            ax_ts.legend(fontsize=8.0)
            fig_ts.tight_layout()
            st.pyplot(fig_ts)
            plt.close(fig_ts)

        with col_k2:
            fig_cv, ax_cv = plt.subplots(figsize=(6.2, 4.0))
            hist_e = np.maximum(np.asarray(cal_res["history_err"], dtype=float), 1e-16)
            ax_cv.semilogy(
                np.arange(1, len(hist_e) + 1),
                hist_e,
                marker="o",
                ms=4.5,
                lw=2.0,
                color="#2ca02c",
                label=pt["plt_conv_lbl"],
            )
            ax_cv.set_title(pt["plt_conv_title"])
            ax_cv.set_xlabel(pt["plt_conv_x"])
            ax_cv.set_ylabel(pt["plt_conv_y"])
            ax_cv.grid(True, which="both", alpha=0.25)
            ax_cv.legend(fontsize=8.5)
            fig_cv.tight_layout()
            st.pyplot(fig_cv)
            plt.close(fig_cv)

        # Caplet-by-caplet difference: Humped Vol vs Equivalent Calibrated Flat Vol
        if cal_mode == "cal_mode_hump":
            fig_df, ax_df = plt.subplots(figsize=(9.5, 3.2))
            diffs_dlr = notional * (res_hump["caplets"] - cal_res["caplets_flat"])
            bar_cols = ["#1f77b4" if v >= 0.0 else "#d62728" for v in diffs_dlr]
            ax_df.bar(t_pay, diffs_dlr, width=0.55 / float(freq), color=bar_cols, alpha=0.80)
            ax_df.axhline(0.0, color="#333333", lw=1.0)
            ax_df.set_title(pt["plt_diff_title"])
            ax_df.set_xlabel(pt["plt_diff_x"])
            ax_df.set_ylabel(pt["plt_diff_y"])
            ax_df.grid(axis="y", alpha=0.25)
            fig_df.tight_layout()
            st.pyplot(fig_df)
            plt.close(fig_df)

    # -------------------------------------------------------------------------
    # TAB 4: Verification Panel
    # -------------------------------------------------------------------------
    with tab4:
        st.subheader(t["t4_hdr"])
        st.write(t["t4_plain"])

        # Round 4 uniform summary panel: slot reserved at the top of this tab,
        # filled at the end once every detailed check below has been computed.
        verification_panel_slot = st.empty()

        tol_par_u = 1e-10
        tol_par_d = 1e-6
        tol_zero_u = 1e-6
        tol_cal_u = 1e-10
        tol_cal_d = 1e-4

        v_flat = verif["res_flat"]
        v_hump = verif["res_hump"]
        v_cal = verif["cal"]
        z_rows = verif["zero_rows"]

        chk1a_ok = (v_flat["parity_err_unit"] <= tol_par_u) and (v_flat["parity_err_unit"] * notional <= tol_par_d)
        chk1b_ok = (v_hump["parity_err_unit"] <= tol_par_u) and (v_hump["parity_err_unit"] * notional <= tol_par_d)
        chk2_ok = all(d > 0.0 for d in verif["vol_deltas"])
        chk3a_ok = z_rows[-1]["cplt_err"] <= tol_zero_u
        chk3b_ok = z_rows[-1]["cap_err"] <= tol_zero_u
        chk4_ok = (
            v_cal["ok"]
            and (v_cal["abs_err_unit"] <= tol_cal_u)
            and (v_cal["abs_err_unit"] * notional <= tol_cal_d)
        )

        checks_all = [chk1a_ok, chk1b_ok, chk2_ok, chk3a_ok, chk3b_ok, chk4_ok]
        n_pass = sum(checks_all)
        n_tot = len(checks_all)
        if n_pass == n_tot:
            st.success(t["ver_pass_banner"].format(passed=n_pass, total=n_tot))
        else:
            st.warning(t["ver_warn_banner"].format(passed=n_pass, total=n_tot))

        def badge(ok: bool) -> str:
            return f"**{t['status_pass']}**" if ok else f"**{t['status_fail']}**"

        ver_tbl = [
            [
                t["chk1a_name"],
                f"{v_flat['swap_unit']:+.10f} (unit)",
                f"{v_flat['cap_unit'] - v_flat['floor_unit']:+.10f} (unit)",
                f"{v_flat['parity_err_unit']:.2e} (${v_flat['parity_err_unit'] * notional:.2e})",
                t["chk1_crit"],
                badge(chk1a_ok),
            ],
            [
                t["chk1b_name"],
                f"{v_hump['swap_unit']:+.10f} (unit)",
                f"{v_hump['cap_unit'] - v_hump['floor_unit']:+.10f} (unit)",
                f"{v_hump['parity_err_unit']:.2e} (${v_hump['parity_err_unit'] * notional:.2e})",
                t["chk1_crit"],
                badge(chk1b_ok),
            ],
            [
                t["chk2_name"],
                t["chk2_ref"].format(n_steps=len(verif["vol_deltas"])),
                t["chk2_comp"].format(p0=verif["vol_cap_dlr"][0], p1=verif["vol_cap_dlr"][-1]),
                t["chk2_err"].format(min_d=min(verif["vol_deltas"])),
                t["chk2_crit"],
                badge(chk2_ok),
            ],
            [
                t["chk3a_name"],
                f"{z_rows[-1]['cplt_intr']:.8f} (unit)",
                f"{z_rows[-1]['cplt_price']:.8f} (unit)",
                f"{z_rows[-1]['cplt_err']:.2e}",
                t["chk3_crit"].format(tol=tol_zero_u),
                badge(chk3a_ok),
            ],
            [
                t["chk3b_name"],
                f"{z_rows[-1]['cap_intr']:.8f} (unit)",
                f"{z_rows[-1]['cap_price']:.8f} (unit)",
                f"{z_rows[-1]['cap_err']:.2e}",
                t["chk3_crit"].format(tol=tol_zero_u),
                badge(chk3b_ok),
            ],
            [
                t["chk4_name"],
                f"${target_cap_unit * notional:,.4f}",
                f"${v_cal['repriced_unit'] * notional:,.4f} (vol={v_cal['flat_vol'] * 100.0:.3f}%)",
                f"{v_cal['abs_err_unit']:.2e} (${v_cal['abs_err_unit'] * notional:.2e})",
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

        # Verification Plots
        col_v1, col_v2 = st.columns(2)
        with col_v1:
            fig_vv, ax_vv = plt.subplots(figsize=(6.2, 3.8))
            ax_vv.plot(
                [v * 100.0 for v in verif["vol_ladder"]],
                [p / 1000.0 for p in verif["vol_cap_dlr"]],
                marker="o",
                lw=2.2,
                color="#1f77b4",
                label=pt["plt_ver_v_lbl"],
            )
            ax_vv.axhline(
                (notional * v_flat["intr_cap_unit"]) / 1000.0,
                color="#2ca02c",
                ls="--",
                lw=1.5,
                label=pt["plt_ver_v_intr"],
            )
            ax_vv.set_title(pt["plt_ver_v_title"])
            ax_vv.set_xlabel(pt["plt_ver_v_x"])
            ax_vv.set_ylabel(pt["plt_ver_v_y"])
            ax_vv.grid(alpha=0.25)
            ax_vv.legend(fontsize=8.3)
            fig_vv.tight_layout()
            st.pyplot(fig_vv)
            plt.close(fig_vv)

        with col_v2:
            fig_vz, ax_vz = plt.subplots(figsize=(6.2, 3.8))
            zx = [row["sigma"] * 100.0 for row in z_rows]
            zy_cplt = [max(row["cplt_err"], 1e-16) for row in z_rows]
            zy_cap = [max(row["cap_err"], 1e-16) for row in z_rows]
            ax_vz.loglog(zx, zy_cplt, marker="o", lw=2.1, color="#1f77b4", label=pt["plt_ver_z_cplt"])
            ax_vz.loglog(zx, zy_cap, marker="s", ls="--", lw=2.1, color="#d62728", label=pt["plt_ver_z_cap"])
            ax_vz.invert_xaxis()
            ax_vz.set_title(pt["plt_ver_z_title"])
            ax_vz.set_xlabel(pt["plt_ver_z_x"])
            ax_vz.set_ylabel(pt["plt_ver_z_y"])
            ax_vz.grid(True, which="both", alpha=0.25)
            ax_vz.legend(fontsize=8.2)
            fig_vz.tight_layout()
            st.pyplot(fig_vz)
            plt.close(fig_vz)

        # Zero-volatility convergence table
        st.markdown(
            f"#### {t['t4_z_hdr'].format(idx=verif['rep_idx'] + 1, tr=verif['rep_t_reset'])}"
        )
        z_tbl = [
            [
                f"{row['sigma'] * 100.0:.4f}%",
                f"{row['cplt_price']:.8f}",
                f"{row['cplt_intr']:.8f}",
                f"{row['cplt_err']:.2e}",
                f"{row['cap_err']:.2e}",
            ]
            for row in z_rows
        ]
        st.markdown(
            markdown_table(
                [t["col_sig_z"], t["col_cplt_u"], t["col_cplt_i"], t["col_cplt_e"], t["col_cap_e"]],
                z_tbl,
            )
        )


        # --- Round 4 uniform summary panel (rendered in the slot at the top) ---
        with verification_panel_slot.container():
            render_verification_panel(
                [
                    VerificationCheck(
                        name_en="Cap–floor parity exact",
                        name_zh="利率上限–下限平价精确成立",
                        passed=bool(chk1a_ok and chk1b_ok),
                        expected=0.0,
                        actual=float(
                            max(v_flat["parity_err_unit"], v_hump["parity_err_unit"])
                        ),
                        tolerance=(
                            f"<= {tol_par_u:.0e} (unit) & <= {tol_par_d:.0e} ($), "
                            "flat & humped vol"
                        ),
                        detail_en=(
                            f"max parity error shown; flat "
                            f"{v_flat['parity_err_unit']:.2e}, humped "
                            f"{v_hump['parity_err_unit']:.2e} (unit notional)"
                        ),
                        detail_zh=(
                            f"显示最大平价误差；平坦波动率 "
                            f"{v_flat['parity_err_unit']:.2e}，驼峰波动率 "
                            f"{v_hump['parity_err_unit']:.2e}（单位本金）"
                        ),
                    ),
                    VerificationCheck(
                        name_en="Cap price strictly increases with volatility",
                        name_zh="上限价格随波动率严格递增",
                        passed=bool(chk2_ok),
                        expected="strictly increasing (10% -> 50%)",
                        actual=f"min step +${min(verif['vol_deltas']):,.2f}",
                        tolerance="every delta Cap > 0",
                        detail_en=(
                            f"${verif['vol_cap_dlr'][0]:,.0f} -> "
                            f"${verif['vol_cap_dlr'][-1]:,.0f} over "
                            f"{len(verif['vol_deltas'])} steps"
                        ),
                        detail_zh=(
                            f"{len(verif['vol_deltas'])} 步内由 "
                            f"${verif['vol_cap_dlr'][0]:,.0f} 增至 "
                            f"${verif['vol_cap_dlr'][-1]:,.0f}"
                        ),
                    ),
                    VerificationCheck(
                        name_en="Caplet & cap converge to intrinsic value as vol -> 0",
                        name_zh="波动率 -> 0 时 Caplet 与 Cap 收敛于内在价值",
                        passed=bool(chk3a_ok and chk3b_ok),
                        expected=0.0,
                        actual=float(max(z_rows[-1]["cplt_err"], z_rows[-1]["cap_err"])),
                        tolerance=f"<= {tol_zero_u:.0e} (unit), caplet & full cap",
                        detail_en=(
                            f"max error at sigma=1e-6 shown; caplet "
                            f"{z_rows[-1]['cplt_err']:.2e}, cap "
                            f"{z_rows[-1]['cap_err']:.2e}"
                        ),
                        detail_zh=(
                            f"显示 sigma=1e-6 时最大误差；Caplet "
                            f"{z_rows[-1]['cplt_err']:.2e}，Cap "
                            f"{z_rows[-1]['cap_err']:.2e}"
                        ),
                    ),
                    VerificationCheck(
                        name_en="Calibrated flat vol reprices target cap price",
                        name_zh="校准平波动率精确回代目标 Cap 价格",
                        passed=bool(chk4_ok),
                        expected=f"${target_cap_unit * notional:,.4f}",
                        actual=f"${v_cal['repriced_unit'] * notional:,.4f}",
                        tolerance=(
                            f"unit err <= {tol_cal_u:.0e} & dollar err "
                            f"<= {tol_cal_d:.0e}"
                        ),
                        detail_en=(
                            f"calibrated flat vol {v_cal['flat_vol'] * 100.0:.3f}%; "
                            f"unit err {v_cal['abs_err_unit']:.2e}"
                        ),
                        detail_zh=(
                            f"校准平波动率 {v_cal['flat_vol'] * 100.0:.3f}%；"
                            f"单位误差 {v_cal['abs_err_unit']:.2e}"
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
            r"y(t) = \beta_0 + \beta_1\frac{1 - e^{-t/\lambda}}{t/\lambda} + "
            r"\beta_2\left(\frac{1 - e^{-t/\lambda}}{t/\lambda} - e^{-t/\lambda}\right), \qquad "
            r"L_i = \frac{1}{\tau_i}\left(\frac{P(0, T_{i-1})}{P(0, T_i)} - 1\right)"
        )

        st.markdown(f"#### {t['g2_hdr']}")
        st.write(t["g2_body"])
        st.latex(
            r"\mathrm{Caplet}_i = N\,\tau_i P(0, T_i)\left[L_i\Phi(d_{1,i}) - K\Phi(d_{2,i})\right], \qquad "
            r"\mathrm{Floorlet}_i = N\,\tau_i P(0, T_i)\left[K\Phi(-d_{2,i}) - L_i\Phi(-d_{1,i})\right]"
        )
        st.latex(
            r"d_{1,i} = \frac{\ln(L_i / K) + \frac{1}{2}\sigma_i^2 T_{i-1}}{\sigma_i\sqrt{T_{i-1}}}, \qquad "
            r"d_{2,i} = d_{1,i} - \sigma_i\sqrt{T_{i-1}}"
        )

        st.markdown(f"#### {t['g3_hdr']}")
        st.write(t["g3_body"])
        st.latex(
            r"\mathrm{Cap}(K) - \mathrm{Floor}(K) = N\sum_{i=2}^{n}\tau_i P(0, T_i)(L_i - K) = "
            r"N\left[P(0, T_1) - P(0, T_n) - K\sum_{i=2}^{n}\tau_i P(0, T_i)\right]"
        )

        st.markdown(f"#### {t['g4_hdr']}")
        st.write(t["g4_body"])
        st.latex(
            r"\sigma_{\mathrm{caplet}}(T) = (a + b T)e^{-c T} + d, \qquad "
            r"\mathrm{Cap}_{\mathrm{flat}}(\sigma_{\mathrm{flat}}) = C_{\mathrm{target}}"
        )


if __name__ == "__main__":
    run_with_state_persistence(main, "lab31", PERSISTED_PARAMS)
