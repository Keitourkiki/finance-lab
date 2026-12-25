"""#23 · SABR Model: Standalone Bilingual Streamlit Application.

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
    'flab::w::lab23::lang': "English",
    'flab::w::lab23::f0': 1.0,
    'flab::w::lab23::r_pct': 3.0,
    'flab::w::lab23::maturity': 1.0,
    'flab::w::lab23::beta': 0.5,
    'flab::w::lab23::alpha': 0.2,
    'flab::w::lab23::rho': -0.35,
    'flab::w::lab23::nu': 0.45,
    'flab::w::lab23::n_strikes': 13,
    'flab::w::lab23::smile_width': 1.5,
    'flab::w::lab23::noise_bps': 0.0,
    'flab::w::lab23::noise_seed': 101,
    'flab::w::lab23::mc_paths': 12000,
    'flab::w::lab23::mc_steps': 120,
    'flab::w::lab23::mc_seed': 42,
}
from mc_lab.stats_helpers import norm_cdf_array as norm_cdf  # noqa: E402
from mc_lab.stats_helpers import norm_pdf_array as norm_pdf  # noqa: E402

# =============================================================================
# 1. Bilingual Translation Dictionary (English & Chinese)
#    Every key accessed via t[...] or pt[...] is defined in BOTH "en" and "zh".
# =============================================================================

TRANSLATIONS: dict[str, dict[str, str]] = {
    "en": {
        "app_title": "#23 · SABR Model",
        "app_subtitle": (
            "Interactive Hagan SABR implied-volatility pricing, NumPy-only least-squares smile "
            "calibration, Euler Monte Carlo simulation with absorbing zero boundary, and "
            "numerical verification."
        ),
        "lang_label": "Language / 语言",
        # Sidebar headers & inputs
        "sb_model_hdr": "Market & SABR Parameters",
        "sb_calib_hdr": "Synthetic Smile Calibration",
        "sb_mc_hdr": "Monte Carlo Settings",
        "inp_f0": "Forward Price (F0)",
        "inp_r": "Discount Rate r (%)",
        "inp_t": "Maturity T (years)",
        "inp_beta": "Backbone Exponent (beta)",
        "inp_alpha": "Initial Vol Parameter (alpha)",
        "inp_rho": "Spot-Vol Correlation (rho)",
        "inp_nu": "Vol-of-Vol (nu)",
        "inp_n_strikes": "Market Smile Strikes",
        "inp_smile_width": "Smile Half-Width (std devs)",
        "inp_noise_bps": "Market Quote Noise (bps)",
        "inp_noise_seed": "Calibration Noise Seed",
        "inp_mc_paths": "MC Simulation Paths",
        "inp_mc_steps": "Euler Time Steps (M)",
        "inp_mc_seed": "MC Random Seed (Fixed)",
        "help_beta": "0 = Normal SABR, 0.5 = CIR-like backbone, 1 = Lognormal SABR.",
        "help_alpha": "Sets initial volatility level; approx ATM vol is alpha / F0^(1 - beta).",
        "help_rho": "Negative rho tilts the smile downward (equity/rates skew); positive rho tilts upward.",
        "help_nu": "Higher vol-of-vol bends both smile wings upward (stronger curvature).",
        "help_noise": "Set to 0 bps for exact noiseless recovery, or add noise to test robustness.",
        "sb_atm_hint": "Approx initial ATM vol scale: {atm_pct:.2f}%",
        # Validation & advisories
        "val_err_hdr": "Please fix the following input settings before running:",
        "val_f0_pos": "Forward price F0 must be strictly positive.",
        "val_t_range": "Maturity T must be between 0.02 and 10.0 years.",
        "val_alpha_pos": "Initial volatility parameter alpha must be strictly positive.",
        "val_beta_range": "Backbone exponent beta must lie in [0.0, 1.0].",
        "val_rho_range": "Correlation rho must lie in [-0.95, 0.95].",
        "val_nu_range": "Vol-of-vol nu must be between 0.05 and 2.00 for identifiable calibration.",
        "val_strikes_min": "Number of calibration strikes must be at least 5.",
        "val_mc_min": "Monte Carlo requires at least 400 paths and 20 Euler steps.",
        "warn_atm_extreme": (
            "The implied initial ATM volatility scale (alpha / F0^(1-beta) = {atm_pct:.1f}%) "
            "is outside the typical 2% to 120% range. Consider rescaling alpha to match F0."
        ),
        "warn_hagan_regime": (
            "Dimensionless expansion parameter nu^2 * T = {nu2t:.2f} is large; Hagan's asymptotic "
            "approximation becomes less accurate in the wings compared with Monte Carlo."
        ),
        "warn_noise_active": (
            "Synthetic market noise is set to {noise:.1f} bps: live calibrated parameters will "
            "reflect observation noise, while the Verification Panel independently tests noiseless recovery."
        ),
        # KPI strip
        "kpi_atm_vol": "Hagan ATM Implied Vol",
        "kpi_atm_delta": "{corr_bps:+.1f} bps time correction",
        "kpi_skew": "ATM Smile Skew (dVol / dlnK)",
        "kpi_skew_delta": "rho = {rho:+.2f}, beta = {beta:.2f}",
        "kpi_calib_rmse": "Calibration Smile RMSE",
        "kpi_calib_delta": "LM converged in {iters} iters",
        "kpi_mc_diff": "MC vs Hagan ATM Price Diff",
        "kpi_mc_delta": "z = {z_val:.2f} (SE = {se:.2e})",
        # Tabs
        "tab_hagan": "1. Hagan SABR Pricing",
        "tab_calib": "2. Smile Calibration",
        "tab_mc": "3. Monte Carlo Check",
        "tab_verify": "4. Verification Panel",
        "tab_guide": "5. Plain-Language Guide",
        # Tab 1: Hagan Pricing
        "t1_hdr": "Hagan SABR Implied Volatility & Black-76 Option Pricing",
        "t1_plain_hdr": "Plain-Language Intuition: What the Four SABR Parameters Do",
        "t1_plain_body": (
            "The SABR model describes a forward price whose volatility itself wanders randomly. "
            "Rather than running slow simulations for every quote, Hagan et al. (2002) derived a fast "
            "closed-form approximation for the Black-76 implied volatility at any strike. "
            "Here alpha sets the overall volatility height, beta governs how ATM volatility shifts when "
            "the forward moves (the backbone), rho tilts the smile left or right (skew), and nu bends "
            "both wings upward (smile curvature)."
        ),
        "t1_table_hdr": "Option Strip Priced via Hagan SABR Implied Volatility",
        "col_strike": "Strike K",
        "col_moneyness": "K / F0",
        "col_type": "OTM Type",
        "col_hagan_iv": "Hagan IV (%)",
        "col_price": "Black-76 Price",
        "col_delta": "Delta",
        "col_vega": "Vega (per 1% vol)",
        "type_put": "Put",
        "type_call": "Call",
        "plt_smile_title": "Hagan SABR Implied Volatility Smile",
        "plt_smile_x": "Strike Price (K)",
        "plt_smile_y": "Black Implied Volatility (%)",
        "plt_smile_lbl": "Hagan SABR Smile",
        "plt_smile_atm": "Analytic ATM Vol",
        "plt_smile_fwd": "Forward F0",
        "plt_sens_title": "Parameter Roles: Skew (rho) & Curvature (nu)",
        "plt_sens_x": "Log-Moneyness ln(K / F0)",
        "plt_sens_y": "Black Implied Volatility (%)",
        "plt_sens_base": "Current (rho={rho:+.2f}, nu={nu:.2f})",
        "plt_sens_neg": "More Negative rho ({rho:+.2f})",
        "plt_sens_pos": "Positive rho ({rho:+.2f})",
        "plt_sens_hi_nu": "Higher Vol-of-Vol (nu={nu:.2f})",
        "t1_backbone_hdr": "Backbone Effect: How ATM Vol Moves with Forward Price Across beta",
        "plt_bb_title": "SABR ATM Volatility Backbone Across Forward Levels",
        "plt_bb_x": "Forward Price F",
        "plt_bb_y": "ATM Implied Volatility (%)",
        "plt_bb_cur": "Current F0",
        # Tab 2: Calibration
        "t2_hdr": "Least-Squares SABR Calibration (Pure NumPy Levenberg-Marquardt)",
        "t2_plain_hdr": "Plain-Language Intuition: Fitting a Smile Without SciPy",
        "t2_plain_body": (
            "Traders typically fix beta from historical backbone behavior or desk convention (such as "
            "beta = 0.5 or beta = 1.0) and solve for (alpha, rho, nu) so the Hagan smile matches market "
            "option quotes as closely as possible in least squares. This lab runs a pure-NumPy "
            "multi-start Levenberg-Marquardt optimizer using smooth unconstrained transforms "
            "(alpha = exp(u0), rho = 0.995*tanh(u1), nu = exp(u2)) so parameters always stay valid "
            "and converge reliably in milliseconds."
        ),
        "t2_table_hdr": "Synthetic Truth vs Calibrated SABR Parameters (Fixed beta = {beta:.2f})",
        "col_param": "Parameter",
        "col_truth": "Synthetic Truth",
        "col_calib": "Calibrated Value",
        "col_abs_err": "Absolute Error",
        "col_rel_err": "Relative Error",
        "row_alpha": "alpha (Initial Vol Param)",
        "row_rho": "rho (Correlation)",
        "row_nu": "nu (Vol-of-Vol)",
        "t2_diag_note": (
            "Optimization diagnostics: Best of 3 multi-starts converged in {iters} iterations | "
            "Smile RMSE = {rmse_bps:.4f} bps | Sum of Squared Errors = {sse:.3e} | "
            "Quote Noise = {noise:.1f} bps."
        ),
        "plt_cal_title": "Synthetic Market Smile vs Calibrated Hagan Fit",
        "plt_cal_x": "Strike Price (K)",
        "plt_cal_y": "Implied Volatility (%)",
        "plt_cal_mkt": "Synthetic Market Quotes",
        "plt_cal_fit": "Calibrated SABR Curve",
        "plt_conv_title": "Levenberg-Marquardt Convergence (Pure NumPy)",
        "plt_conv_x": "Iteration",
        "plt_conv_y": "Smile RMSE (bps, log scale)",
        "plt_conv_lbl": "Best Multi-Start RMSE",
        # Tab 3: Monte Carlo
        "t3_hdr": "SABR Monte Carlo Check (Euler-Maruyama with Absorbing Zero Boundary)",
        "t3_plain_hdr": "Plain-Language Intuition: Why Check Hagan Against Monte Carlo?",
        "t3_plain_body": (
            "Hagan's formula is a small-time, small-vol-of-vol expansion—it is wonderfully fast, "
            "but at long maturities or high nu it can drift away from true SABR prices, especially "
            "in the low-strike wing where the forward can hit zero. Simulating thousands of paths "
            "directly via Euler discretization with an absorbing boundary at F = 0 (and paired "
            "antithetic variates to cut sampling noise) lets us measure Hagan's real approximation error."
        ),
        "t3_absorb_note": (
            "Absorbing boundary monitor: {abs_pct:.2f}% of simulated paths hit F = 0 before maturity "
            "(T = {t_yr:.2f}y, beta = {beta:.2f}, seed = {seed})."
        ),
        "t3_table_hdr": "Monte Carlo vs Hagan-Implied Black-76 Comparison Across Strikes",
        "col_mc_price": "MC Price",
        "col_mc_se": "MC SE",
        "col_price_diff": "MC - Hagan",
        "col_zscore": "|Diff| / SE",
        "col_mc_iv": "MC Implied IV (%)",
        "col_iv_diff": "IV Diff (bps)",
        "plt_mc_title": "Hagan Approximation vs Monte Carlo Implied Volatility (95% CI)",
        "plt_mc_x": "Strike Price (K)",
        "plt_mc_y": "Black Implied Volatility (%)",
        "plt_mc_hagan": "Hagan SABR IV",
        "plt_mc_pts": "MC Implied IV (95% CI)",
        "plt_path_f_title": "Sample SABR Forward Paths F(t) (Absorbing at 0)",
        "plt_path_v_title": "Sample SABR Stochastic Volatility Paths sigma(t)",
        "plt_path_x": "Time (years)",
        "plt_path_fy": "Forward F(t)",
        "plt_path_vy": "Volatility sigma(t)",
        # Tab 4: Verification Panel
        "t4_hdr": "Numerical & Mathematical Verification Panel",
        "t4_plain": (
            "Every check below independently audits a core requirement of the SABR engine against "
            "closed-form references, synthetic ground truth, or asymptotic theorems."
        ),
        "ver_pass_banner": "All verification checks passed ({passed}/{total}).",
        "ver_warn_banner": "{passed}/{total} verification checks passed. Review flagged rows below.",
        "col_check": "Verification Check",
        "col_ref": "Reference Value",
        "col_comp": "Computed Value",
        "col_err": "Error",
        "col_crit": "Pass Criterion",
        "col_status": "Status",
        "status_pass": "PASS",
        "status_fail": "FAIL",
        "chk1_name": "1. Noiseless Calibration Recovers Synthetic Truth (alpha, rho, nu)",
        "chk1_ref": "a={a:.4f}, r={r:+.3f}, v={v:.4f}",
        "chk1_comp": "a={a:.4f}, r={r:+.3f}, v={v:.4f}",
        "chk1_crit": "Max norm err <= {tol:.0e}",
        "chk2_name": "2. Hagan General Formula (K -> F) Matches Analytic ATM Formula",
        "chk2_crit": "Limit err <= {tol:.0e}",
        "chk3_name": "3. MC vs Hagan Price Agreement Improves as Maturity Shrinks",
        "chk3_ref": "MAE(T={t_s:.2f}) < MAE(T={t_m:.2f}) < MAE(T={t_l:.2f})",
        "chk3_comp": "{e_s:.2e} < {e_m:.2e} < {e_l:.2e}",
        "chk3_err": "Ratio S/L = {ratio:.3f}",
        "chk3_crit": "Strictly smaller at short T",
        "chk4_name": "4. Smile Skew Sign Follows rho (beta=1 Pure & Current beta Adjusted)",
        "chk4_ref": "sign(Skew) == sign(rho)",
        "chk4_comp": "(-): {sn:+.3f}, (0): {s0:+.4f}, (+): {sp:+.3f}",
        "chk4_err": "Adj(-): {an:+.3f}, Adj(+): {ap:+.3f}",
        "chk4_crit": "Negative for rho<0, Positive for rho>0",
        "t4_mat_hdr": "Verification Detail: MC vs Hagan Error Across Maturities",
        "col_mat": "Maturity T (yr)",
        "col_price_mae": "Price MAE",
        "col_rel_pmae": "Price MAE / ATM Price (%)",
        "col_iv_mae": "Implied Vol MAE (bps)",
        "col_abs_rate": "Zero-Absorption Rate (%)",
        "t4_skew_hdr": "Verification Detail: Smile Skew vs Correlation rho",
        "col_rho_val": "rho",
        "col_skew_b1": "Pure Skew (beta = 1.0)",
        "col_skew_bcur": "Total Skew (beta = {beta:.2f})",
        "col_skew_adj": "Backbone-Adjusted Skew (beta = {beta:.2f})",
        "plt_ver_t_title": "Verification: MC vs Hagan Price Error Shrinks with Maturity T",
        "plt_ver_t_x": "Maturity T (years)",
        "plt_ver_t_y": "Mean Absolute Price Error (log scale)",
        "plt_ver_t_p": "Price MAE (MC vs Hagan)",
        "plt_ver_s_title": "Verification: ATM Smile Skew Follows Correlation rho",
        "plt_ver_s_x": "Correlation (rho)",
        "plt_ver_s_y": "ATM Skew d(IV) / d(ln K)",
        "plt_ver_s_b1": "Pure Correlation Skew (beta = 1.0)",
        "plt_ver_s_bc": "Total Skew (beta = {beta:.2f})",
        "plt_ver_s_adj": "Backbone-Adjusted Skew (beta = {beta:.2f})",
        # Tab 5: Guide
        "t5_hdr": "Plain-Language Guide & Exact SABR Equations",
        "g1_hdr": "1. The SABR Stochastic Differential Equations",
        "g1_body": (
            "Under the forward measure, the forward asset price F_t and its stochastic volatility "
            "sigma_t evolve together with correlation rho. When beta < 1, F_t can reach zero, so "
            "an absorbing boundary at F = 0 stops the forward from turning negative."
        ),
        "g2_hdr": "2. Hagan et al. (2002) Implied-Volatility Approximation",
        "g2_body": (
            "Hagan's formula maps SABR parameters directly into a Black-76 implied volatility "
            "sigma_B(K, F). At the money (K = F), the ratio z / x(z) equals 1 cleanly, leaving "
            "the analytic ATM formula shown below."
        ),
        "g3_hdr": "3. Why Skew Depends on Both rho and beta",
        "g3_body": (
            "Near the forward, the slope of the smile has two pieces: a CEV backbone term "
            "-(1 - beta) * alpha / (2 * F^(1 - beta)) (always negative when beta < 1) and a "
            "correlation term +(rho * nu) / 2. At beta = 1 the backbone term vanishes and the "
            "skew sign matches rho identically; at beta < 1 subtracting the rho = 0 backbone "
            "isolates the pure correlation skew."
        ),
        "g4_hdr": "4. Least-Squares Calibration & Monte Carlo Cross-Check",
        "g4_body": (
            "Because beta and rho both influence skew, practitioners usually fix beta and calibrate "
            "(alpha, rho, nu) by minimizing squared implied-volatility residuals across market strikes. "
            "Always cross-check long-maturity or high-nu Hagan smiles against Monte Carlo, since "
            "Hagan's expansion is most accurate when nu^2 * T is small."
        ),
    },
    "zh": {
        "app_title": "#23 · SABR 波动率模型",
        "app_subtitle": (
            "集 Hagan SABR 隐含波动率近似定价、纯 NumPy 最小二乘微笑校准、"
            "含零点吸收边界的欧拉蒙特卡洛验证与数值基准检验于一体的交互式量化实验平台。"
        ),
        "lang_label": "Language / 语言",
        # Sidebar headers & inputs
        "sb_model_hdr": "市场与 SABR 模型参数",
        "sb_calib_hdr": "合成微笑最小二乘校准",
        "sb_mc_hdr": "蒙特卡洛模拟设置",
        "inp_f0": "远期价格 (F0)",
        "inp_r": "贴现利率 r (%)",
        "inp_t": "到期期限 T（年）",
        "inp_beta": "骨干指数 (beta)",
        "inp_alpha": "初始波动率参数 (alpha)",
        "inp_rho": "现货-波动率相关性 (rho)",
        "inp_nu": "波动率的波动率 (nu)",
        "inp_n_strikes": "市场微笑行权价数量",
        "inp_smile_width": "微笑半宽（标准差倍数）",
        "inp_noise_bps": "合成市场报价噪声 (bps)",
        "inp_noise_seed": "校准噪声随机种子",
        "inp_mc_paths": "蒙特卡洛模拟路径数",
        "inp_mc_steps": "欧拉离散步数 (M)",
        "inp_mc_seed": "蒙特卡洛固定种子 (Seed)",
        "help_beta": "0 = 正态 SABR，0.5 = 类 CIR 骨干，1 = 对数正态 SABR。",
        "help_alpha": "决定初始波动率水平；近似平值波动率约为 alpha / F0^(1 - beta)。",
        "help_rho": "负 rho 使微笑向左上方倾斜（典型股票/利率偏度）；正 rho 使微笑向右上方倾斜。",
        "help_nu": "更高的波动率的波动率 nu 会抬升两侧翼部（微笑曲率更强）。",
        "help_noise": "设为 0 bps 可检验无噪精确还原；加入噪声可测试校准稳健性。",
        "sb_atm_hint": "近似初始平值波动率量级：{atm_pct:.2f}%",
        # Validation & advisories
        "val_err_hdr": "请修正以下输入参数后再运行：",
        "val_f0_pos": "远期价格 F0 必须严格大于 0。",
        "val_t_range": "到期期限 T 必须位于 0.02 至 10.0 年之间。",
        "val_alpha_pos": "初始波动率参数 alpha 必须严格大于 0。",
        "val_beta_range": "骨干指数 beta 必须位于 [0.0, 1.0] 之间。",
        "val_rho_range": "相关系数 rho 必须位于 [-0.95, 0.95] 之间。",
        "val_nu_range": "为保证校准可识别，波动率的波动率 nu 需位于 0.05 至 2.00 之间。",
        "val_strikes_min": "校准行权价数量至少为 5。",
        "val_mc_min": "蒙特卡洛模拟至少需要 400 条路径与 20 个欧拉时间步。",
        "warn_atm_extreme": (
            "当前初始平值波动率量级 (alpha / F0^(1-beta) = {atm_pct:.1f}%) 超出常见的 2%–120% 范围，"
            "建议按 F0 缩放 alpha。"
        ),
        "warn_hagan_regime": (
            "无量纲展开项 nu^2 * T = {nu2t:.2f} 偏大，Hagan 渐近近似在远端翼部相对蒙特卡洛的误差会更明显。"
        ),
        "warn_noise_active": (
            "当前合成报价噪声为 {noise:.1f} bps：实时校准结果会受观测噪声影响；"
            "「数值验证面板」仍会独立检验无噪情形下的参数还原精度。"
        ),
        # KPI strip
        "kpi_atm_vol": "Hagan 平值隐含波动率",
        "kpi_atm_delta": "时间修正项 {corr_bps:+.1f} bps",
        "kpi_skew": "平值微笑偏度 (dVol / dlnK)",
        "kpi_skew_delta": "rho = {rho:+.2f}, beta = {beta:.2f}",
        "kpi_calib_rmse": "校准微笑均方根误差 (RMSE)",
        "kpi_calib_delta": "LM 迭代 {iters} 步收敛",
        "kpi_mc_diff": "MC 与 Hagan 平值价格差",
        "kpi_mc_delta": "z = {z_val:.2f} (SE = {se:.2e})",
        # Tabs
        "tab_hagan": "1. Hagan SABR 定价",
        "tab_calib": "2. 最小二乘微笑校准",
        "tab_mc": "3. 蒙特卡洛精度检验",
        "tab_verify": "4. 数值验证面板",
        "tab_guide": "5. 通俗原理与公式",
        # Tab 1: Hagan Pricing
        "t1_hdr": "Hagan SABR 隐含波动率近似与 Black-76 期权定价",
        "t1_plain_hdr": "通俗理解：SABR 四个参数分别控制什么？",
        "t1_plain_body": (
            "SABR 模型刻画了「远期价格与自身波动率同时随机游走」的动态过程。为避免每次报价都耗时模拟，"
            "Hagan 等人 (2002) 推导出了闭式 Black-76 隐含波动率近似公式。其中 alpha 决定波动率整体高度，"
            "beta 决定远期价格变动时平值波动率如何联动（骨干效应），rho 控制微笑左右倾斜（偏度），"
            "而 nu 决定两侧虚值翼部向上弯曲的程度（曲率/凸度）。"
        ),
        "t1_table_hdr": "基于 Hagan SABR 隐含波动率的期权组合定价表",
        "col_strike": "行权价 K",
        "col_moneyness": "在值度 K / F0",
        "col_type": "虚值类型",
        "col_hagan_iv": "Hagan IV (%)",
        "col_price": "Black-76 价格",
        "col_delta": "Delta",
        "col_vega": "Vega（每 1% 波动率）",
        "type_put": "看跌 (Put)",
        "type_call": "看涨 (Call)",
        "plt_smile_title": "Hagan SABR 隐含波动率微笑曲线",
        "plt_smile_x": "行权价 (K)",
        "plt_smile_y": "Black 隐含波动率 (%)",
        "plt_smile_lbl": "Hagan SABR 微笑",
        "plt_smile_atm": "解析平值波动率",
        "plt_smile_fwd": "远期价 F0",
        "plt_sens_title": "参数直观作用：相关性偏度 (rho) 与翼部曲率 (nu)",
        "plt_sens_x": "对数在值度 ln(K / F0)",
        "plt_sens_y": "Black 隐含波动率 (%)",
        "plt_sens_base": "当前设置 (rho={rho:+.2f}, nu={nu:.2f})",
        "plt_sens_neg": "更负相关 (rho={rho:+.2f})",
        "plt_sens_pos": "正相关 (rho={rho:+.2f})",
        "plt_sens_hi_nu": "更高 Vol-of-Vol (nu={nu:.2f})",
        "t1_backbone_hdr": "骨干效应：不同 beta 下平值波动率随远期价格的移动轨迹",
        "plt_bb_title": "不同 beta 下的 SABR 平值波动率骨干曲线",
        "plt_bb_x": "远期价格 F",
        "plt_bb_y": "平值隐含波动率 (%)",
        "plt_bb_cur": "当前远期 F0",
        # Tab 2: Calibration
        "t2_hdr": "最小二乘 SABR 参数校准（纯 NumPy Levenberg-Marquardt 算法）",
        "t2_plain_hdr": "通俗理解：不用 SciPy 如何快速精准拟合波动率微笑？",
        "t2_plain_body": (
            "市场实践中通常先根据历史骨干规律固定 beta（例如 beta = 0.5 或 1.0），再通过最小二乘法反推 "
            "(alpha, rho, nu) 以最佳贴合市场期权隐含波动率。本实验室使用纯 NumPy 编写了多起点 "
            "Levenberg-Marquardt 非线性最小二乘求解器，并通过平滑无约束映射 "
            "(alpha = exp(u0), rho = 0.995*tanh(u1), nu = exp(u2)) 保证参数始终合法且毫秒级收敛。"
        ),
        "t2_table_hdr": "合成真值 vs 校准所得 SABR 参数（固定 beta = {beta:.2f}）",
        "col_param": "参数",
        "col_truth": "合成真值",
        "col_calib": "校准估计值",
        "col_abs_err": "绝对误差",
        "col_rel_err": "相对误差",
        "row_alpha": "alpha（初始波动率参数）",
        "row_rho": "rho（相关系数）",
        "row_nu": "nu（波动率的波动率）",
        "t2_diag_note": (
            "优化诊断：3 组多起点最优解经 {iters} 次迭代收敛 | "
            "微笑 RMSE = {rmse_bps:.4f} bps | 残差平方和 SSE = {sse:.3e} | "
            "报价噪声 = {noise:.1f} bps。"
        ),
        "plt_cal_title": "合成市场报价 vs 校准后 Hagan 微笑拟合",
        "plt_cal_x": "行权价 (K)",
        "plt_cal_y": "隐含波动率 (%)",
        "plt_cal_mkt": "合成市场报价",
        "plt_cal_fit": "校准 SABR 曲线",
        "plt_conv_title": "Levenberg-Marquardt 迭代收敛曲线（纯 NumPy）",
        "plt_conv_x": "迭代次数",
        "plt_conv_y": "微笑 RMSE（bps，对数坐标）",
        "plt_conv_lbl": "最优起点 RMSE",
        # Tab 3: Monte Carlo
        "t3_hdr": "SABR 蒙特卡洛模拟检验（含零点吸收边界的欧拉离散）",
        "t3_plain_hdr": "通俗理解：为什么要用蒙特卡洛检验 Hagan 公式？",
        "t3_plain_body": (
            "Hagan 近似公式本质上是小期限、小 nu 下的渐近展开：计算极快，但在长到期或高 nu 情形下，"
            "尤其是低行权价翼部（远期价格可能触及零点），解析近似会偏离真实模型价格。通过在零点设置"
            "吸收边界直接欧拉模拟成千上万条路径（并采用对偶变量降低抽样方差），我们可以定量衡量 Hagan 近似误差。"
        ),
        "t3_absorb_note": (
            "零点吸收边界监测：共有 {abs_pct:.2f}% 的模拟路径在到期前触及 F = 0 并被吸收 "
            "（T = {t_yr:.2f} 年，beta = {beta:.2f}，种子 = {seed}）。"
        ),
        "t3_table_hdr": "各行权价下蒙特卡洛与 Hagan-Black-76 定价对比",
        "col_mc_price": "MC 价格",
        "col_mc_se": "MC 标准误",
        "col_price_diff": "MC - Hagan",
        "col_zscore": "|差值| / SE",
        "col_mc_iv": "MC 隐含 IV (%)",
        "col_iv_diff": "IV 差值 (bps)",
        "plt_mc_title": "Hagan 近似微笑 vs 蒙特卡洛隐含波动率（95% 置信区间）",
        "plt_mc_x": "行权价 (K)",
        "plt_mc_y": "Black 隐含波动率 (%)",
        "plt_mc_hagan": "Hagan SABR IV",
        "plt_mc_pts": "MC 隐含 IV（95% 置信带）",
        "plt_path_f_title": "SABR 远期价格样本路径 F(t)（零点吸收）",
        "plt_path_v_title": "SABR 随机波动率样本路径 sigma(t)",
        "plt_path_x": "时间（年）",
        "plt_path_fy": "远期价格 F(t)",
        "plt_path_vy": "瞬时波动率 sigma(t)",
        # Tab 4: Verification Panel
        "t4_hdr": "数值与数学基准验证面板",
        "t4_plain": (
            "以下四项核心检验独立对照闭式解析基准、合成真值与渐近收敛定理，展示参考值、计算值与误差。"
        ),
        "ver_pass_banner": "全部验证项目通过（{passed}/{total}）。",
        "ver_warn_banner": "共通过 {passed}/{total} 项验证，请检查下方标记条目。",
        "col_check": "验证项目",
        "col_ref": "基准参考值",
        "col_comp": "计算值",
        "col_err": "误差指标",
        "col_crit": "通过标准",
        "col_status": "状态",
        "status_pass": "通过",
        "status_fail": "未通过",
        "chk1_name": "1. 无噪校准在容差内还原合成真值 (alpha, rho, nu)",
        "chk1_ref": "a={a:.4f}, r={r:+.3f}, v={v:.4f}",
        "chk1_comp": "a={a:.4f}, r={r:+.3f}, v={v:.4f}",
        "chk1_crit": "最大归一化误差 <= {tol:.0e}",
        "chk2_name": "2. Hagan 通用公式 (K -> F) 与解析 ATM 公式一致",
        "chk2_crit": "极限误差 <= {tol:.0e}",
        "chk3_name": "3. MC 价格与 Hagan-Black 价格一致性随期限缩短而改善",
        "chk3_ref": "MAE(T={t_s:.2f}) < MAE(T={t_m:.2f}) < MAE(T={t_l:.2f})",
        "chk3_comp": "{e_s:.2e} < {e_m:.2e} < {e_l:.2e}",
        "chk3_err": "短/长比值 = {ratio:.3f}",
        "chk3_crit": "短期限误差严格更小",
        "chk4_name": "4. 微笑偏度符号跟随 rho（beta=1 纯偏度 & 当前 beta 扣骨干）",
        "chk4_ref": "sign(Skew) == sign(rho)",
        "chk4_comp": "(-): {sn:+.3f}, (0): {s0:+.4f}, (+): {sp:+.3f}",
        "chk4_err": "扣骨干(-): {an:+.3f}, (+): {ap:+.3f}",
        "chk4_crit": "rho<0 为负，rho>0 为正",
        "t4_mat_hdr": "验证明细：不同到期期限下的 MC 与 Hagan 误差阶梯",
        "col_mat": "到期期限 T（年）",
        "col_price_mae": "平均绝对价格误差 (MAE)",
        "col_rel_pmae": "相对平值价格误差 (%)",
        "col_iv_mae": "隐含波动率 MAE (bps)",
        "col_abs_rate": "零点吸收比例 (%)",
        "t4_skew_hdr": "验证明细：平值微笑偏度随相关性 rho 的变化",
        "col_rho_val": "相关系数 rho",
        "col_skew_b1": "纯相关偏度 (beta = 1.0)",
        "col_skew_bcur": "总偏度 (beta = {beta:.2f})",
        "col_skew_adj": "扣除骨干偏度 (beta = {beta:.2f})",
        "plt_ver_t_title": "验证：MC 与 Hagan 价格误差随到期期限缩短而减小",
        "plt_ver_t_x": "到期期限 T（年）",
        "plt_ver_t_y": "平均绝对价格误差（对数坐标）",
        "plt_ver_t_p": "价格 MAE（MC vs Hagan）",
        "plt_ver_s_title": "验证：平值微笑偏度符号跟随相关性 rho",
        "plt_ver_s_x": "相关系数 (rho)",
        "plt_ver_s_y": "平值偏度 d(IV) / d(ln K)",
        "plt_ver_s_b1": "纯相关偏度 (beta = 1.0)",
        "plt_ver_s_bc": "总偏度 (beta = {beta:.2f})",
        "plt_ver_s_adj": "扣除骨干偏度 (beta = {beta:.2f})",
        # Tab 5: Guide
        "t5_hdr": "通俗原理说明与 SABR 核心公式",
        "g1_hdr": "1. SABR 随机微分方程",
        "g1_body": (
            "在远期测度下，远期价格 F_t 与随机波动率 sigma_t 以相关系数 rho 共同演化。"
            "当 beta < 1 时，F_t 有概率触及零点，因此在 F = 0 处设置吸收边界以防止价格变为负值。"
        ),
        "g2_hdr": "2. Hagan 等人 (2002) 隐含波动率近似公式",
        "g2_body": (
            "Hagan 公式将 SABR 参数直接映射为 Black-76 隐含波动率 sigma_B(K, F)。"
            "在平值点 (K = F) 处，比值 z / x(z) 光滑收敛于 1，简化为下方解析 ATM 公式。"
        ),
        "g3_hdr": "3. 为什么微笑偏度同时受 rho 与 beta 影响？",
        "g3_body": (
            "平值附近的微笑斜率由两部分构成：CEV 骨干项 -(1 - beta) * alpha / (2 * F^(1 - beta)) "
            "（当 beta < 1 时恒为负）以及相关性项 +(rho * nu) / 2。当 beta = 1 时骨干项消失，"
            "微笑偏度符号严格等同于 rho；当 beta < 1 时，减去 rho = 0 处的骨干偏度即可清晰分离纯相关偏度。"
        ),
        "g4_hdr": "4. 最小二乘校准与蒙特卡洛交叉验证",
        "g4_body": (
            "由于 beta 与 rho 都会产生偏度，实务中通常先固定 beta，再用最小二乘法校准 (alpha, rho, nu)。"
            "当期限较长或 nu 较大时，nu^2 * T 增大，应使用含零点吸收边界的蒙特卡洛交叉检验 Hagan 近似误差。"
        ),
    },
}


# =============================================================================
# 2. Matplotlib Font Helper (Avoids CJK Glyph Boxes on Minimal OS)
# =============================================================================

@st.cache_resource
def detect_cjk_font() -> str:
    """Return an installed CJK-capable font name if found, else empty string."""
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
    """Configure Matplotlib fonts and return True if Chinese plot text is supported."""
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

def black76_price(
    forward: float,
    strike: np.ndarray,
    maturity: float,
    rate: float,
    vol: np.ndarray,
    is_call: np.ndarray,
) -> np.ndarray:
    """Vectorized Black-76 option pricing for calls and puts."""
    k = np.asarray(strike, dtype=float)
    v = np.asarray(vol, dtype=float)
    call_mask = np.asarray(is_call, dtype=bool)

    disc = math.exp(-rate * maturity)
    intrinsic = np.where(call_mask, np.maximum(forward - k, 0.0), np.maximum(k - forward, 0.0))
    if maturity <= 0.0:
        return disc * intrinsic

    vol_sqrt_t = np.maximum(v * math.sqrt(maturity), 1e-12)
    log_fk = np.log(np.maximum(forward, 1e-15) / np.maximum(k, 1e-15))
    d1 = (log_fk + 0.5 * v * v * maturity) / vol_sqrt_t
    d2 = d1 - vol_sqrt_t

    call_p = disc * (forward * norm_cdf(d1) - k * norm_cdf(d2))
    put_p = disc * (k * norm_cdf(-d2) - forward * norm_cdf(-d1))
    prices = np.where(call_mask, call_p, put_p)
    return np.maximum(prices, disc * intrinsic)


def black76_greeks(
    forward: float,
    strike: np.ndarray,
    maturity: float,
    rate: float,
    vol: np.ndarray,
    is_call: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return Black-76 forward Delta and Vega (per 1% = 0.01 vol point)."""
    k = np.asarray(strike, dtype=float)
    v = np.asarray(vol, dtype=float)
    call_mask = np.asarray(is_call, dtype=bool)
    disc = math.exp(-rate * maturity)
    sqrt_t = math.sqrt(max(maturity, 1e-12))
    vol_sqrt_t = np.maximum(v * sqrt_t, 1e-12)
    d1 = (np.log(forward / k) + 0.5 * v * v * maturity) / vol_sqrt_t
    delta = np.where(call_mask, disc * norm_cdf(d1), -disc * norm_cdf(-d1))
    vega_1pct = disc * forward * sqrt_t * norm_pdf(d1) * 0.01
    return delta, vega_1pct


def black76_implied_vol_scalar(
    price: float,
    forward: float,
    strike: float,
    maturity: float,
    rate: float,
    is_call: bool,
) -> float:
    """Invert Black-76 price for implied volatility using pure-Python/NumPy bisection."""
    if not math.isfinite(price) or maturity <= 0.0 or forward <= 0.0 or strike <= 0.0:
        return float("nan")
    disc = math.exp(-rate * maturity)
    intrinsic = disc * (max(forward - strike, 0.0) if is_call else max(strike - forward, 0.0))
    upper = disc * (forward if is_call else strike)
    if price <= intrinsic + 1e-14 or price >= upper - 1e-14:
        return float("nan")

    lo, hi = 1e-5, 5.0
    p_hi = float(black76_price(forward, np.array([strike]), maturity, rate, np.array([hi]), np.array([is_call]))[0])
    while p_hi < price and hi < 20.0:
        hi *= 2.0
        p_hi = float(black76_price(forward, np.array([strike]), maturity, rate, np.array([hi]), np.array([is_call]))[0])
    if p_hi < price:
        return float("nan")

    for _ in range(60):
        mid = 0.5 * (lo + hi)
        p_mid = float(
            black76_price(forward, np.array([strike]), maturity, rate, np.array([mid]), np.array([is_call]))[0]
        )
        if p_mid < price:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def hagan_atm_vol(
    forward: float,
    maturity: float,
    alpha: float,
    beta: float,
    rho: float,
    nu: float,
) -> float:
    """Analytic Hagan et al. (2002) SABR ATM implied volatility formula (K = F)."""
    one_m_b = 1.0 - beta
    f_pow = forward ** one_m_b
    term1 = ((one_m_b ** 2) / 24.0) * (alpha * alpha) / (f_pow * f_pow)
    term2 = 0.25 * (rho * beta * nu * alpha) / f_pow
    term3 = ((2.0 - 3.0 * rho * rho) / 24.0) * (nu * nu)
    return max((alpha / f_pow) * (1.0 + (term1 + term2 + term3) * maturity), 1e-6)


def hagan_implied_vol(
    strikes: np.ndarray,
    forward: float,
    maturity: float,
    alpha: float,
    beta: float,
    rho: float,
    nu: float,
) -> np.ndarray:
    """Vectorized Hagan et al. (2002) SABR implied volatility with smooth K -> F limit."""
    k = np.asarray(strikes, dtype=float)
    scalar_in = k.ndim == 0
    k_arr = np.atleast_1d(k)

    one_m_b = 1.0 - beta
    fk = np.maximum(forward * k_arr, 1e-18)
    fk_half = np.power(fk, 0.5 * one_m_b)
    fk_full = fk_half * fk_half
    log_fk = np.log(forward / np.maximum(k_arr, 1e-18))

    denom = fk_half * (
        1.0
        + ((one_m_b ** 2) / 24.0) * (log_fk ** 2)
        + ((one_m_b ** 4) / 1920.0) * (log_fk ** 4)
    )

    z = (nu / max(alpha, 1e-12)) * fk_half * log_fk

    # Smooth Taylor series for z / x(z) near z = 0 prevents 0/0 cancellation
    small_z = np.abs(z) < 1e-5
    z_safe = np.where(small_z, 1.0, z)
    rad = np.maximum(1.0 - 2.0 * rho * z_safe + z_safe * z_safe, 1e-16)
    arg = np.maximum((np.sqrt(rad) + z_safe - rho) / max(1.0 - rho, 1e-12), 1e-16)
    x_z = np.log(arg)
    ratio_exact = z_safe / np.where(np.abs(x_z) < 1e-15, 1.0, x_z)
    ratio_taylor = 1.0 - 0.5 * rho * z + ((2.0 - 3.0 * rho * rho) / 12.0) * (z * z)
    z_over_xz = np.where(small_z, ratio_taylor, ratio_exact)

    corr_t = 1.0 + (
        ((one_m_b ** 2) / 24.0) * (alpha * alpha) / np.maximum(fk_full, 1e-18)
        + 0.25 * (rho * beta * nu * alpha) / np.maximum(fk_half, 1e-18)
        + ((2.0 - 3.0 * rho * rho) / 24.0) * (nu * nu)
    ) * maturity

    vols = np.maximum((alpha / np.maximum(denom, 1e-18)) * z_over_xz * corr_t, 1e-6)
    return float(vols[0]) if scalar_in else vols


def sabr_atm_skew(
    forward: float,
    maturity: float,
    alpha: float,
    beta: float,
    rho: float,
    nu: float,
    delta: float = 0.05,
) -> float:
    """Central finite-difference ATM smile skew d(IV)/d(ln K) evaluated at K = F."""
    k_lo = forward * math.exp(-delta)
    k_hi = forward * math.exp(delta)
    v_lo, v_hi = hagan_implied_vol(
        np.array([k_lo, k_hi]), forward, maturity, alpha, beta, rho, nu
    )
    return float((v_hi - v_lo) / (2.0 * delta))


# =============================================================================
# 4. Pure-NumPy Levenberg-Marquardt SABR Calibrator (Fixed beta)
# =============================================================================

def _u_to_params(u: np.ndarray) -> tuple[float, float, float]:
    """Map unconstrained vector u -> valid (alpha > 0, rho in (-0.995, 0.995), nu > 0)."""
    u0 = float(np.clip(u[0], -10.0, 10.0))
    u1 = float(np.clip(u[1], -4.5, 4.5))
    u2 = float(np.clip(u[2], -10.0, 2.5))
    return math.exp(u0), 0.995 * math.tanh(u1), math.exp(u2)


def _params_to_u(alpha: float, rho: float, nu: float) -> np.ndarray:
    """Inverse map from (alpha, rho, nu) -> unconstrained u."""
    a_c = max(alpha, 1e-6)
    r_c = max(-0.99, min(0.99, rho)) / 0.995
    n_c = max(nu, 1e-4)
    return np.array([math.log(a_c), math.atanh(r_c), math.log(n_c)], dtype=float)


def _lm_single_run(
    strikes: np.ndarray,
    market_vols: np.ndarray,
    forward: float,
    maturity: float,
    beta: float,
    u_init: np.ndarray,
    max_iter: int = 120,
) -> dict[str, Any]:
    """Single Levenberg-Marquardt optimization run in unconstrained parameter space."""
    u = u_init.copy()
    alpha, rho, nu = _u_to_params(u)
    res = hagan_implied_vol(strikes, forward, maturity, alpha, beta, rho, nu) - market_vols
    sse = float(np.dot(res, res))
    n_obs = len(strikes)
    history_rmse = [math.sqrt(sse / n_obs)]

    lam = 1e-3
    eps = 1e-6
    converged = False
    iters_done = 0

    for it in range(1, max_iter + 1):
        iters_done = it
        # Central finite-difference Jacobian J (n_obs x 3)
        jac = np.empty((n_obs, 3), dtype=float)
        for j in range(3):
            u_p = u.copy()
            u_m = u.copy()
            u_p[j] += eps
            u_m[j] -= eps
            ap, rp, np_ = _u_to_params(u_p)
            am, rm, nm = _u_to_params(u_m)
            vp = hagan_implied_vol(strikes, forward, maturity, ap, beta, rp, np_)
            vm = hagan_implied_vol(strikes, forward, maturity, am, beta, rm, nm)
            jac[:, j] = (vp - vm) / (2.0 * eps)

        jtj = jac.T @ jac
        jtr = jac.T @ res
        diag_scale = np.maximum(np.diag(jtj), 1e-8)

        accepted = False
        for _ in range(15):
            lhs = jtj + lam * np.diag(diag_scale)
            try:
                step = np.linalg.solve(lhs, -jtr)
            except np.linalg.LinAlgError:
                step, _, _, _ = np.linalg.lstsq(lhs, -jtr, rcond=None)

            u_try = u + step
            a_t, r_t, n_t = _u_to_params(u_try)
            res_try = hagan_implied_vol(strikes, forward, maturity, a_t, beta, r_t, n_t) - market_vols
            sse_try = float(np.dot(res_try, res_try))

            if sse_try < sse:
                rel_imp = (sse - sse_try) / max(sse, 1e-18)
                u = u_try
                res = res_try
                sse = sse_try
                history_rmse.append(math.sqrt(sse / n_obs))
                lam = max(lam / 3.0, 1e-12)
                accepted = True
                if np.max(np.abs(step)) < 1e-10 or rel_imp < 1e-14:
                    converged = True
                break
            lam = min(lam * 5.0, 1e10)

        if converged or not accepted:
            if not accepted and float(np.max(np.abs(jtr))) < 1e-9:
                converged = True
            break

    alpha_f, rho_f, nu_f = _u_to_params(u)
    fitted = hagan_implied_vol(strikes, forward, maturity, alpha_f, beta, rho_f, nu_f)
    return {
        "alpha": alpha_f,
        "rho": rho_f,
        "nu": nu_f,
        "fitted_vols": fitted,
        "residuals": fitted - market_vols,
        "sse": sse,
        "rmse": math.sqrt(sse / n_obs),
        "iterations": iters_done,
        "history_rmse": history_rmse,
        "converged": converged,
    }


@st.cache_data(show_spinner=False)
def calibrate_sabr_least_squares(
    strikes: tuple[float, ...],
    market_vols: tuple[float, ...],
    forward: float,
    maturity: float,
    beta: float,
) -> dict[str, Any]:
    """Multi-start pure-NumPy Levenberg-Marquardt SABR calibration at fixed beta."""
    k_arr = np.asarray(strikes, dtype=float)
    v_arr = np.asarray(market_vols, dtype=float)

    # Initial alpha estimate from nearest-to-ATM market quote
    atm_idx = int(np.argmin(np.abs(k_arr - forward)))
    alpha_guess = max(v_arr[atm_idx] * (forward ** (1.0 - beta)), 1e-4)

    starts = [
        _params_to_u(alpha_guess, -0.35, 0.35),
        _params_to_u(alpha_guess, 0.00, 0.55),
        _params_to_u(alpha_guess, 0.35, 0.35),
    ]

    best: dict[str, Any] = {}
    for u0 in starts:
        run = _lm_single_run(k_arr, v_arr, forward, maturity, beta, u0)
        if not best or run["sse"] < best["sse"]:
            best = run
    return best


# =============================================================================
# 5. SABR Monte Carlo Simulator (Euler + Absorbing Boundary at Zero)
# =============================================================================

@st.cache_data(show_spinner=False)
def simulate_sabr_mc(
    f0: float,
    maturity: float,
    rate: float,
    alpha: float,
    beta: float,
    rho: float,
    nu: float,
    strikes: tuple[float, ...],
    n_paths: int,
    n_steps: int,
    seed: int,
) -> dict[str, Any]:
    """Seed-fixed antithetic SABR Monte Carlo: Euler on F with absorbing boundary at 0."""
    rng = np.random.default_rng(int(seed))
    n_half = max(200, n_paths // 2)
    dt = maturity / n_steps
    sqrt_dt = math.sqrt(dt)
    rho_comp = math.sqrt(max(0.0, 1.0 - rho * rho))
    half_nu2_dt = 0.5 * nu * nu * dt
    nu_sqrt_dt = nu * sqrt_dt

    # Paired antithetic arrays: A uses (+Z1, +Z2), B uses (-Z1, -Z2)
    f_a = np.full(n_half, f0, dtype=float)
    f_b = np.full(n_half, f0, dtype=float)
    s_a = np.full(n_half, alpha, dtype=float)
    s_b = np.full(n_half, alpha, dtype=float)

    n_sample = min(10, n_half)
    sample_f = np.empty((n_steps + 1, n_sample), dtype=float)
    sample_s = np.empty((n_steps + 1, n_sample), dtype=float)
    sample_f[0] = f0
    sample_s[0] = alpha

    for step in range(n_steps):
        z1 = rng.standard_normal(n_half)
        z2 = rng.standard_normal(n_half)
        dw_f = z1
        dw_s = rho * z1 + rho_comp * z2

        # Forward Euler step with explicit absorbing boundary at F = 0
        alive_a = f_a > 0.0
        alive_b = f_b > 0.0
        if beta == 0.0:
            pow_a = np.where(alive_a, 1.0, 0.0)
            pow_b = np.where(alive_b, 1.0, 0.0)
        elif beta == 1.0:
            pow_a = np.where(alive_a, f_a, 0.0)
            pow_b = np.where(alive_b, f_b, 0.0)
        else:
            pow_a = np.where(alive_a, np.power(np.maximum(f_a, 0.0), beta), 0.0)
            pow_b = np.where(alive_b, np.power(np.maximum(f_b, 0.0), beta), 0.0)

        f_a = np.where(alive_a, f_a + s_a * pow_a * sqrt_dt * dw_f, 0.0)
        f_b = np.where(alive_b, f_b - s_b * pow_b * sqrt_dt * dw_f, 0.0)
        f_a = np.where(f_a <= 0.0, 0.0, f_a)
        f_b = np.where(f_b <= 0.0, 0.0, f_b)

        # Exact log-normal step for geometric Brownian volatility process sigma_t
        s_a = s_a * np.exp(-half_nu2_dt + nu_sqrt_dt * dw_s)
        s_b = s_b * np.exp(-half_nu2_dt - nu_sqrt_dt * dw_s)

        sample_f[step + 1] = f_a[:n_sample]
        sample_s[step + 1] = s_a[:n_sample]

    absorbed_rate = 0.5 * (float(np.mean(f_a <= 0.0)) + float(np.mean(f_b <= 0.0)))
    k_arr = np.asarray(strikes, dtype=float)
    is_call = k_arr >= f0
    disc = math.exp(-rate * maturity)

    hagan_iv = hagan_implied_vol(k_arr, f0, maturity, alpha, beta, rho, nu)
    hagan_price = black76_price(f0, k_arr, maturity, rate, hagan_iv, is_call)

    mc_price = np.empty(len(k_arr), dtype=float)
    mc_se = np.empty(len(k_arr), dtype=float)
    mc_iv = np.empty(len(k_arr), dtype=float)
    mc_iv_lo = np.empty(len(k_arr), dtype=float)
    mc_iv_hi = np.empty(len(k_arr), dtype=float)

    for idx, (k_val, call_flag) in enumerate(zip(k_arr, is_call, strict=True)):
        if call_flag:
            pay_a = np.maximum(f_a - k_val, 0.0)
            pay_b = np.maximum(f_b - k_val, 0.0)
        else:
            pay_a = np.maximum(k_val - f_a, 0.0)
            pay_b = np.maximum(k_val - f_b, 0.0)
        paired = disc * 0.5 * (pay_a + pay_b)
        p_mean = float(np.mean(paired))
        p_se = float(np.std(paired, ddof=1) / math.sqrt(n_half))
        mc_price[idx] = p_mean
        mc_se[idx] = p_se
        mc_iv[idx] = black76_implied_vol_scalar(p_mean, f0, float(k_val), maturity, rate, bool(call_flag))
        mc_iv_lo[idx] = black76_implied_vol_scalar(
            p_mean - 1.96 * p_se, f0, float(k_val), maturity, rate, bool(call_flag)
        )
        mc_iv_hi[idx] = black76_implied_vol_scalar(
            p_mean + 1.96 * p_se, f0, float(k_val), maturity, rate, bool(call_flag)
        )

    return {
        "strikes": k_arr,
        "is_call": is_call,
        "hagan_iv": hagan_iv,
        "hagan_price": hagan_price,
        "mc_price": mc_price,
        "mc_se": mc_se,
        "mc_iv": mc_iv,
        "mc_iv_lo": mc_iv_lo,
        "mc_iv_hi": mc_iv_hi,
        "absorbed_rate": absorbed_rate,
        "sample_t": np.linspace(0.0, maturity, n_steps + 1),
        "sample_f": sample_f,
        "sample_s": sample_s,
    }


# =============================================================================
# 6. Independent Verification Suite
# =============================================================================

@st.cache_data(show_spinner=False)
def run_verification_suite(
    f0: float,
    rate: float,
    maturity: float,
    alpha: float,
    beta: float,
    rho: float,
    nu: float,
    n_strikes: int,
    smile_width: float,
    seed: int,
) -> dict[str, Any]:
    """Run all four required SABR verification tests independently."""
    atm_v = hagan_atm_vol(f0, maturity, alpha, beta, rho, nu)
    half_k = min(1.8, smile_width * atm_v * math.sqrt(maturity))
    half_k = max(half_k, 0.15)
    k_grid = f0 * np.exp(np.linspace(-half_k, half_k, max(9, n_strikes)))

    # 1. Noiseless calibration recovery test
    clean_mkt = hagan_implied_vol(k_grid, f0, maturity, alpha, beta, rho, nu)
    clean_cal = calibrate_sabr_least_squares(
        tuple(float(x) for x in k_grid),
        tuple(float(x) for x in clean_mkt),
        f0,
        maturity,
        beta,
    )
    err_a = abs(clean_cal["alpha"] - alpha) / max(alpha, 1e-9)
    err_r = abs(clean_cal["rho"] - rho)
    err_n = abs(clean_cal["nu"] - nu) / max(nu, 1e-9)
    max_param_err = max(err_a, err_r, err_n)

    # 2. Hagan general formula (K -> F) vs analytic ATM formula
    eps_rel = 1e-8
    v_atm_analytic = hagan_atm_vol(f0, maturity, alpha, beta, rho, nu)
    v_exact_k = float(hagan_implied_vol(np.array([f0]), f0, maturity, alpha, beta, rho, nu)[0])
    v_plus = float(
        hagan_implied_vol(np.array([f0 * (1.0 + eps_rel)]), f0, maturity, alpha, beta, rho, nu)[0]
    )
    v_minus = float(
        hagan_implied_vol(np.array([f0 * (1.0 - eps_rel)]), f0, maturity, alpha, beta, rho, nu)[0]
    )
    atm_exact_err = abs(v_exact_k - v_atm_analytic)
    atm_limit_err = max(abs(v_plus - v_atm_analytic), abs(v_minus - v_atm_analytic))

    # 3. MC price vs Hagan-implied Black price agreement improves as maturity shrinks
    t_ladder = [0.10, 0.50, 1.50, 3.50]
    m_nodes = np.array([-1.0, -0.5, 0.0, 0.5, 1.0], dtype=float)
    mat_rows: list[dict[str, float]] = []
    for idx, t_val in enumerate(t_ladder):
        atm_t = hagan_atm_vol(f0, t_val, alpha, beta, rho, nu)
        span_t = min(1.2, max(0.08, atm_t * math.sqrt(t_val)))
        ks_t = tuple(float(f0 * math.exp(m * span_t)) for m in m_nodes)
        steps_t = max(60, int(100 * t_val))
        mc_t = simulate_sabr_mc(
            f0, t_val, rate, alpha, beta, rho, nu, ks_t, 12000, steps_t, int(seed) + 100 + idx
        )
        p_mae = float(np.mean(np.abs(mc_t["mc_price"] - mc_t["hagan_price"])))
        atm_p = float(mc_t["hagan_price"][2])
        rel_pmae = (p_mae / max(atm_p, 1e-12)) * 100.0
        iv_diffs = np.abs(mc_t["mc_iv"] - mc_t["hagan_iv"]) * 10000.0
        valid_iv = iv_diffs[np.isfinite(iv_diffs)]
        iv_mae = float(np.mean(valid_iv)) if len(valid_iv) > 0 else float("nan")
        mat_rows.append(
            {
                "T": t_val,
                "price_mae": p_mae,
                "rel_pmae": rel_pmae,
                "iv_mae_bps": iv_mae,
                "absorbed_pct": mc_t["absorbed_rate"] * 100.0,
            }
        )

    # 4. Smile skew sign follows rho
    rho_grid = [-0.60, -0.30, 0.00, 0.30, 0.60]
    alpha_b1 = atm_v  # Same ATM vol level at beta = 1.0
    skew_b1 = [sabr_atm_skew(f0, maturity, alpha_b1, 1.0, rv, nu) for rv in rho_grid]
    skew_bcur = [sabr_atm_skew(f0, maturity, alpha, beta, rv, nu) for rv in rho_grid]
    base_bcur = skew_bcur[2]  # rho = 0 backbone skew
    skew_adj = [sv - base_bcur for sv in skew_bcur]

    return {
        "clean_cal": clean_cal,
        "max_param_err": max_param_err,
        "atm_analytic": v_atm_analytic,
        "atm_exact_k": v_exact_k,
        "atm_exact_err": atm_exact_err,
        "atm_limit_err": atm_limit_err,
        "mat_rows": mat_rows,
        "rho_grid": rho_grid,
        "skew_b1": skew_b1,
        "skew_bcur": skew_bcur,
        "skew_adj": skew_adj,
    }


# =============================================================================
# 7. Validation & Formatting Helpers
# =============================================================================

def validate_inputs(
    f0: float,
    maturity: float,
    alpha: float,
    beta: float,
    rho: float,
    nu: float,
    n_strikes: int,
    n_paths: int,
    n_steps: int,
    t: dict[str, str],
) -> list[str]:
    """Return localized validation errors (empty list if all inputs are valid)."""
    errs: list[str] = []
    if f0 <= 0.0:
        errs.append(t["val_f0_pos"])
    if maturity < 0.02 or maturity > 10.0:
        errs.append(t["val_t_range"])
    if alpha <= 0.0:
        errs.append(t["val_alpha_pos"])
    if beta < 0.0 or beta > 1.0:
        errs.append(t["val_beta_range"])
    if rho < -0.95 or rho > 0.95:
        errs.append(t["val_rho_range"])
    if nu < 0.05 or nu > 2.00:
        errs.append(t["val_nu_range"])
    if n_strikes < 5:
        errs.append(t["val_strikes_min"])
    if n_paths < 400 or n_steps < 20:
        errs.append(t["val_mc_min"])
    return errs


def markdown_table(headers: list[str], rows: list[list[str]]) -> str:
    """Build a Markdown table string without pandas."""
    h_line = "| " + " | ".join(headers) + " |"
    s_line = "| " + " | ".join(["---"] * len(headers)) + " |"
    b_lines = ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join([h_line, s_line] + b_lines)


# =============================================================================
# 8. Streamlit Application Layout
# =============================================================================

def main() -> None:
    st.set_page_config(page_title="#23 · SABR Model", layout="wide")

    # Language toggle
    lang_choice = st.sidebar.radio(
        TRANSLATIONS["en"]["lang_label"],
        options=["English", "中文"],
        horizontal=True, key="flab::w::lab23::lang",
    )
    lang = "en" if lang_choice == "English" else "zh"
    t = TRANSLATIONS[lang]

    can_plot_zh = configure_matplotlib_fonts(lang)
    pt = t if (lang == "en" or can_plot_zh) else TRANSLATIONS["en"]

    # Sidebar: Market & SABR Parameters
    st.sidebar.markdown(f"### {t['sb_model_hdr']}")
    f0 = st.sidebar.number_input(
        t["inp_f0"], min_value=0.01, max_value=500.0, step=0.25, format="%.2f", key="flab::w::lab23::f0"
    )
    r_pct = st.sidebar.slider(t["inp_r"], min_value=0.0, max_value=10.0, step=0.25, key="flab::w::lab23::r_pct")
    maturity = st.sidebar.slider(t["inp_t"], min_value=0.10, max_value=5.00, step=0.05, key="flab::w::lab23::maturity")
    beta = st.sidebar.slider(
        t["inp_beta"], min_value=0.00, max_value=1.00, step=0.05, help=t["help_beta"], key="flab::w::lab23::beta"
    )
    alpha = st.sidebar.number_input(
        t["inp_alpha"],
        min_value=0.005,
        max_value=50.0,
        step=0.01,
        format="%.4f",
        help=t["help_alpha"], key="flab::w::lab23::alpha",
    )
    approx_atm_pct = (alpha / (max(f0, 1e-6) ** (1.0 - beta))) * 100.0
    st.sidebar.caption(t["sb_atm_hint"].format(atm_pct=approx_atm_pct))

    rho = st.sidebar.slider(
        t["inp_rho"], min_value=-0.90, max_value=0.90, step=0.05, help=t["help_rho"], key="flab::w::lab23::rho"
    )
    nu = st.sidebar.slider(
        t["inp_nu"], min_value=0.05, max_value=1.50, step=0.05, help=t["help_nu"], key="flab::w::lab23::nu"
    )

    # Sidebar: Calibration settings
    st.sidebar.markdown(f"### {t['sb_calib_hdr']}")
    n_strikes = st.sidebar.slider(t["inp_n_strikes"], min_value=7, max_value=25, step=2, key="flab::w::lab23::n_strikes")
    smile_width = st.sidebar.slider(
        t["inp_smile_width"], min_value=0.75, max_value=2.50, step=0.25, key="flab::w::lab23::smile_width"
    )
    noise_bps = st.sidebar.slider(
        t["inp_noise_bps"], min_value=0.0, max_value=25.0, step=1.0, help=t["help_noise"], key="flab::w::lab23::noise_bps"
    )
    noise_seed = st.sidebar.number_input(
        t["inp_noise_seed"], min_value=0, max_value=999999, step=1, key="flab::w::lab23::noise_seed"
    )

    # Sidebar: Monte Carlo settings
    st.sidebar.markdown(f"### {t['sb_mc_hdr']}")
    mc_paths = st.sidebar.slider(
        t["inp_mc_paths"], min_value=2000, max_value=30000, step=2000, key="flab::w::lab23::mc_paths"
    )
    mc_steps = st.sidebar.slider(t["inp_mc_steps"], min_value=40, max_value=400, step=20, key="flab::w::lab23::mc_steps")
    mc_seed = st.sidebar.number_input(
        t["inp_mc_seed"], min_value=0, max_value=999999, step=1, key="flab::w::lab23::mc_seed"
    )

    r = r_pct / 100.0

    # Title
    st.title(t["app_title"])
    st.caption(t["app_subtitle"])

    # Input validation
    val_errs = validate_inputs(f0, maturity, alpha, beta, rho, nu, n_strikes, mc_paths, mc_steps, t)
    if val_errs:
        st.error(t["val_err_hdr"])
        for msg in val_errs:
            st.markdown(f"- {msg}")
        st.stop()

    # Non-fatal advisories
    if approx_atm_pct < 2.0 or approx_atm_pct > 120.0:
        st.warning(t["warn_atm_extreme"].format(atm_pct=approx_atm_pct))
    nu2t = nu * nu * maturity
    if nu2t > 0.60:
        st.warning(t["warn_hagan_regime"].format(nu2t=nu2t))
    if noise_bps > 0.0:
        st.info(t["warn_noise_active"].format(noise=noise_bps))

    # Build strike strip centered on F0
    atm_vol_analytic = hagan_atm_vol(f0, maturity, alpha, beta, rho, nu)
    half_log_k = min(1.6, max(0.12, smile_width * atm_vol_analytic * math.sqrt(maturity)))
    strikes_arr = f0 * np.exp(np.linspace(-half_log_k, half_log_k, n_strikes))
    strikes_tup = tuple(float(x) for x in strikes_arr)

    # 1. Hagan prices & Greeks on strip
    hagan_vols = hagan_implied_vol(strikes_arr, f0, maturity, alpha, beta, rho, nu)
    is_call_arr = strikes_arr >= f0
    hagan_prices = black76_price(f0, strikes_arr, maturity, r, hagan_vols, is_call_arr)
    deltas, vegas = black76_greeks(f0, strikes_arr, maturity, r, hagan_vols, is_call_arr)
    atm_skew_val = sabr_atm_skew(f0, maturity, alpha, beta, rho, nu)

    # 2. Synthetic market smile & live NumPy LM calibration
    rng_noise = np.random.default_rng(int(noise_seed))
    noise_vec = rng_noise.normal(0.0, noise_bps / 10000.0, size=n_strikes) if noise_bps > 0.0 else np.zeros(n_strikes)
    market_vols = np.maximum(hagan_vols + noise_vec, 1e-4)
    calib = calibrate_sabr_least_squares(
        strikes_tup, tuple(float(x) for x in market_vols), f0, maturity, beta
    )

    # 3. Monte Carlo check on strip
    mc_res = simulate_sabr_mc(
        f0, maturity, r, alpha, beta, rho, nu, strikes_tup, mc_paths, mc_steps, int(mc_seed)
    )

    # 4. Verification suite
    verif = run_verification_suite(
        f0, r, maturity, alpha, beta, rho, nu, n_strikes, smile_width, int(mc_seed)
    )

    # Top KPI Strip
    c1, c2, c3, c4 = st.columns(4)
    atm_base = alpha / (f0 ** (1.0 - beta))
    atm_corr_bps = (atm_vol_analytic - atm_base) * 10000.0
    atm_idx = int(np.argmin(np.abs(strikes_arr - f0)))
    mc_atm_diff = mc_res["mc_price"][atm_idx] - mc_res["hagan_price"][atm_idx]
    mc_atm_se = mc_res["mc_se"][atm_idx]
    mc_atm_z = abs(mc_atm_diff) / max(mc_atm_se, 1e-12)

    c1.metric(
        t["kpi_atm_vol"],
        f"{atm_vol_analytic * 100.0:.2f}%",
        t["kpi_atm_delta"].format(corr_bps=atm_corr_bps),
    )
    c2.metric(
        t["kpi_skew"],
        f"{atm_skew_val * 100.0:+.2f}%",
        t["kpi_skew_delta"].format(rho=rho, beta=beta),
    )
    c3.metric(
        t["kpi_calib_rmse"],
        f"{calib['rmse'] * 10000.0:.3f} bps",
        t["kpi_calib_delta"].format(iters=calib["iterations"]),
    )
    c4.metric(
        t["kpi_mc_diff"],
        f"{mc_atm_diff:+.2e}",
        t["kpi_mc_delta"].format(z_val=mc_atm_z, se=mc_atm_se),
    )

    # Tabs
    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        [t["tab_hagan"], t["tab_calib"], t["tab_mc"], t["tab_verify"], t["tab_guide"]]
    )

    # -------------------------------------------------------------------------
    # TAB 1: Hagan SABR Pricing & Smile Dynamics
    # -------------------------------------------------------------------------
    with tab1:
        st.subheader(t["t1_hdr"])
        with st.expander(t["t1_plain_hdr"], expanded=True):
            st.write(t["t1_plain_body"])
            st.latex(
                r"\sigma_{\mathrm{ATM}} = \frac{\alpha}{F^{1-\beta}}\left[1 + \left("
                r"\frac{(1-\beta)^2}{24}\frac{\alpha^2}{F^{2-2\beta}} + "
                r"\frac{1}{4}\frac{\rho\beta\nu\alpha}{F^{1-\beta}} + "
                r"\frac{2 - 3\rho^2}{24}\nu^2\right)T\right]"
            )

        col_p1, col_p2 = st.columns(2)
        with col_p1:
            fig1, ax1 = plt.subplots(figsize=(6.2, 4.0))
            k_dense = f0 * np.exp(np.linspace(-half_log_k, half_log_k, 200))
            v_dense = hagan_implied_vol(k_dense, f0, maturity, alpha, beta, rho, nu)
            ax1.plot(k_dense, v_dense * 100.0, color="#1f77b4", lw=2.2, label=pt["plt_smile_lbl"])
            ax1.scatter(strikes_arr, hagan_vols * 100.0, color="#1f77b4", s=26, zorder=5)
            ax1.axhline(
                atm_vol_analytic * 100.0,
                color="#2ca02c",
                ls="--",
                lw=1.5,
                label=f"{pt['plt_smile_atm']} ({atm_vol_analytic * 100.0:.2f}%)",
            )
            ax1.axvline(f0, color="#7f7f7f", ls=":", lw=1.3, label=pt["plt_smile_fwd"])
            ax1.set_title(pt["plt_smile_title"])
            ax1.set_xlabel(pt["plt_smile_x"])
            ax1.set_ylabel(pt["plt_smile_y"])
            ax1.grid(alpha=0.25)
            ax1.legend(fontsize=8.5)
            fig1.tight_layout()
            st.pyplot(fig1)
            plt.close(fig1)

        with col_p2:
            fig2, ax2 = plt.subplots(figsize=(6.2, 4.0))
            log_m = np.linspace(-half_log_k, half_log_k, 180)
            k_sens = f0 * np.exp(log_m)
            rho_neg = max(-0.90, rho - 0.35)
            rho_pos = min(0.90, max(0.35, rho + 0.55))
            nu_hi = min(1.50, nu * 1.5 + 0.10)

            v_base = hagan_implied_vol(k_sens, f0, maturity, alpha, beta, rho, nu)
            v_neg = hagan_implied_vol(k_sens, f0, maturity, alpha, beta, rho_neg, nu)
            v_pos = hagan_implied_vol(k_sens, f0, maturity, alpha, beta, rho_pos, nu)
            v_hi_nu = hagan_implied_vol(k_sens, f0, maturity, alpha, beta, rho, nu_hi)

            ax2.plot(log_m, v_base * 100.0, color="#1f77b4", lw=2.2, label=pt["plt_sens_base"].format(rho=rho, nu=nu))
            ax2.plot(log_m, v_neg * 100.0, color="#d62728", ls="--", lw=1.7, label=pt["plt_sens_neg"].format(rho=rho_neg))
            ax2.plot(log_m, v_pos * 100.0, color="#2ca02c", ls="-.", lw=1.7, label=pt["plt_sens_pos"].format(rho=rho_pos))
            ax2.plot(log_m, v_hi_nu * 100.0, color="#ff7f0e", ls=":", lw=2.0, label=pt["plt_sens_hi_nu"].format(nu=nu_hi))
            ax2.axvline(0.0, color="#7f7f7f", lw=1.0, ls=":")
            ax2.set_title(pt["plt_sens_title"])
            ax2.set_xlabel(pt["plt_sens_x"])
            ax2.set_ylabel(pt["plt_sens_y"])
            ax2.grid(alpha=0.25)
            ax2.legend(fontsize=8.0)
            fig2.tight_layout()
            st.pyplot(fig2)
            plt.close(fig2)

        # Option strip table
        st.markdown(f"#### {t['t1_table_hdr']}")
        strip_rows: list[list[str]] = []
        for idx in range(n_strikes):
            opt_type = t["type_call"] if is_call_arr[idx] else t["type_put"]
            strip_rows.append(
                [
                    f"{strikes_arr[idx]:.4f}",
                    f"{strikes_arr[idx] / f0:.3f}",
                    opt_type,
                    f"{hagan_vols[idx] * 100.0:.2f}%",
                    f"{hagan_prices[idx]:.6f}",
                    f"{deltas[idx]:+.4f}",
                    f"{vegas[idx]:.6f}",
                ]
            )
        st.markdown(
            markdown_table(
                [
                    t["col_strike"],
                    t["col_moneyness"],
                    t["col_type"],
                    t["col_hagan_iv"],
                    t["col_price"],
                    t["col_delta"],
                    t["col_vega"],
                ],
                strip_rows,
            )
        )

        # Backbone plot across beta values
        st.markdown(f"#### {t['t1_backbone_hdr']}")
        f_grid = np.linspace(0.65 * f0, 1.45 * f0, 120)
        fig_bb, ax_bb = plt.subplots(figsize=(8.8, 3.4))
        for b_val, col in [(0.0, "#d62728"), (0.5, "#ff7f0e"), (1.0, "#2ca02c")]:
            a_match = atm_base * (f0 ** (1.0 - b_val))
            bb_vols = [hagan_atm_vol(float(fv), maturity, a_match, b_val, rho, nu) * 100.0 for fv in f_grid]
            ax_bb.plot(f_grid, bb_vols, lw=2.0, color=col, label=f"beta = {b_val:.1f}")
        ax_bb.axvline(f0, color="#333333", ls="--", lw=1.2, label=pt["plt_bb_cur"])
        ax_bb.set_title(pt["plt_bb_title"])
        ax_bb.set_xlabel(pt["plt_bb_x"])
        ax_bb.set_ylabel(pt["plt_bb_y"])
        ax_bb.grid(alpha=0.25)
        ax_bb.legend(fontsize=8.5)
        fig_bb.tight_layout()
        st.pyplot(fig_bb)
        plt.close(fig_bb)

    # -------------------------------------------------------------------------
    # TAB 2: Least-Squares Calibration (Pure NumPy)
    # -------------------------------------------------------------------------
    with tab2:
        st.subheader(t["t2_hdr"])
        with st.expander(t["t2_plain_hdr"], expanded=True):
            st.write(t["t2_plain_body"])
            st.latex(
                r"\min_{\alpha > 0,\; \rho \in (-1, 1),\; \nu > 0} "
                r"\sum_{i=1}^{N} \left[\sigma_{\mathrm{Hagan}}(K_i;\,\alpha, \beta, \rho, \nu) "
                r"- \sigma_i^{\mathrm{mkt}}\right]^2"
            )

        st.markdown(f"#### {t['t2_table_hdr'].format(beta=beta)}")
        cal_rows = [
            [
                t["row_alpha"],
                f"{alpha:.6f}",
                f"{calib['alpha']:.6f}",
                f"{abs(calib['alpha'] - alpha):.2e}",
                f"{abs(calib['alpha'] - alpha) / max(alpha, 1e-12) * 100.0:.4f}%",
            ],
            [
                t["row_rho"],
                f"{rho:+.6f}",
                f"{calib['rho']:+.6f}",
                f"{abs(calib['rho'] - rho):.2e}",
                f"{abs(calib['rho'] - rho) / max(abs(rho), 1e-6) * 100.0:.4f}%" if abs(rho) > 1e-6 else "—",
            ],
            [
                t["row_nu"],
                f"{nu:.6f}",
                f"{calib['nu']:.6f}",
                f"{abs(calib['nu'] - nu):.2e}",
                f"{abs(calib['nu'] - nu) / max(nu, 1e-12) * 100.0:.4f}%",
            ],
        ]
        st.markdown(
            markdown_table(
                [t["col_param"], t["col_truth"], t["col_calib"], t["col_abs_err"], t["col_rel_err"]],
                cal_rows,
            )
        )
        st.info(
            t["t2_diag_note"].format(
                iters=calib["iterations"],
                rmse_bps=calib["rmse"] * 10000.0,
                sse=calib["sse"],
                noise=noise_bps,
            )
        )

        col_c1, col_c2 = st.columns(2)
        with col_c1:
            fig_c1, ax_c1 = plt.subplots(figsize=(6.2, 4.0))
            k_dense = f0 * np.exp(np.linspace(-half_log_k, half_log_k, 180))
            v_fit_dense = hagan_implied_vol(
                k_dense, f0, maturity, calib["alpha"], beta, calib["rho"], calib["nu"]
            )
            ax_c1.scatter(
                strikes_arr,
                market_vols * 100.0,
                color="#d62728",
                s=44,
                zorder=5,
                label=pt["plt_cal_mkt"],
            )
            ax_c1.plot(
                k_dense,
                v_fit_dense * 100.0,
                color="#1f77b4",
                lw=2.2,
                label=pt["plt_cal_fit"],
            )
            ax_c1.set_title(pt["plt_cal_title"])
            ax_c1.set_xlabel(pt["plt_cal_x"])
            ax_c1.set_ylabel(pt["plt_cal_y"])
            ax_c1.grid(alpha=0.25)
            ax_c1.legend(fontsize=8.5)
            fig_c1.tight_layout()
            st.pyplot(fig_c1)
            plt.close(fig_c1)

        with col_c2:
            fig_c2, ax_c2 = plt.subplots(figsize=(6.2, 4.0))
            hist_bps = np.maximum(np.asarray(calib["history_rmse"]) * 10000.0, 1e-12)
            ax_c2.semilogy(
                np.arange(len(hist_bps)),
                hist_bps,
                marker="o",
                ms=4.0,
                lw=2.0,
                color="#2ca02c",
                label=pt["plt_conv_lbl"],
            )
            ax_c2.set_title(pt["plt_conv_title"])
            ax_c2.set_xlabel(pt["plt_conv_x"])
            ax_c2.set_ylabel(pt["plt_conv_y"])
            ax_c2.grid(True, which="both", alpha=0.25)
            ax_c2.legend(fontsize=8.5)
            fig_c2.tight_layout()
            st.pyplot(fig_c2)
            plt.close(fig_c2)

    # -------------------------------------------------------------------------
    # TAB 3: Monte Carlo Validation (Euler + Absorbing Zero Boundary)
    # -------------------------------------------------------------------------
    with tab3:
        st.subheader(t["t3_hdr"])
        with st.expander(t["t3_plain_hdr"], expanded=True):
            st.write(t["t3_plain_body"])
            st.latex(
                r"F_{t+\Delta t} = \max\!\left(0,\; F_t + \sigma_t F_t^{\beta}\sqrt{\Delta t}\,Z_1\right) "
                r"\;\text{(absorbed at } 0\text{)}, \qquad "
                r"\sigma_{t+\Delta t} = \sigma_t \exp\!\left(-\tfrac{1}{2}\nu^2\Delta t + \nu\sqrt{\Delta t}\,Z_2\right)"
            )

        st.info(
            t["t3_absorb_note"].format(
                abs_pct=mc_res["absorbed_rate"] * 100.0,
                t_yr=maturity,
                beta=beta,
                seed=int(mc_seed),
            )
        )

        col_m1, col_m2 = st.columns(2)
        with col_m1:
            fig_m1, ax_m1 = plt.subplots(figsize=(6.2, 4.2))
            ax_m1.plot(
                mc_res["strikes"],
                mc_res["hagan_iv"] * 100.0,
                color="#1f77b4",
                lw=2.2,
                label=pt["plt_mc_hagan"],
            )
            valid = np.isfinite(mc_res["mc_iv"])
            if np.any(valid):
                y_mc = mc_res["mc_iv"][valid] * 100.0
                lo_err = np.where(
                    np.isfinite(mc_res["mc_iv_lo"][valid]),
                    np.maximum(0.0, y_mc - mc_res["mc_iv_lo"][valid] * 100.0),
                    0.0,
                )
                hi_err = np.where(
                    np.isfinite(mc_res["mc_iv_hi"][valid]),
                    np.maximum(0.0, mc_res["mc_iv_hi"][valid] * 100.0 - y_mc),
                    0.0,
                )
                ax_m1.errorbar(
                    mc_res["strikes"][valid],
                    y_mc,
                    yerr=[lo_err, hi_err],
                    fmt="o",
                    color="#d62728",
                    ms=4.5,
                    capsize=3.0,
                    lw=1.3,
                    label=pt["plt_mc_pts"],
                )
            ax_m1.set_title(pt["plt_mc_title"])
            ax_m1.set_xlabel(pt["plt_mc_x"])
            ax_m1.set_ylabel(pt["plt_mc_y"])
            ax_m1.grid(alpha=0.25)
            ax_m1.legend(fontsize=8.5)
            fig_m1.tight_layout()
            st.pyplot(fig_m1)
            plt.close(fig_m1)

        with col_m2:
            fig_m2, (ax_f, ax_v) = plt.subplots(2, 1, figsize=(6.2, 4.2), sharex=True)
            t_grid = mc_res["sample_t"]
            for idx in range(mc_res["sample_f"].shape[1]):
                ax_f.plot(t_grid, mc_res["sample_f"][:, idx], lw=1.0, alpha=0.85)
                ax_v.plot(t_grid, mc_res["sample_s"][:, idx], lw=1.0, alpha=0.85)
            ax_f.axhline(0.0, color="black", ls="--", lw=1.0)
            ax_f.set_title(pt["plt_path_f_title"])
            ax_f.set_ylabel(pt["plt_path_fy"])
            ax_f.grid(alpha=0.25)
            ax_v.set_title(pt["plt_path_v_title"])
            ax_v.set_xlabel(pt["plt_path_x"])
            ax_v.set_ylabel(pt["plt_path_vy"])
            ax_v.grid(alpha=0.25)
            fig_m2.tight_layout()
            st.pyplot(fig_m2)
            plt.close(fig_m2)

        st.markdown(f"#### {t['t3_table_hdr']}")
        mc_rows: list[list[str]] = []
        for idx in range(len(mc_res["strikes"])):
            p_diff = mc_res["mc_price"][idx] - mc_res["hagan_price"][idx]
            z_sc = abs(p_diff) / max(mc_res["mc_se"][idx], 1e-12)
            iv_mc_s = f"{mc_res['mc_iv'][idx] * 100.0:.2f}%" if math.isfinite(mc_res["mc_iv"][idx]) else "—"
            iv_diff_s = (
                f"{(mc_res['mc_iv'][idx] - mc_res['hagan_iv'][idx]) * 10000.0:+.1f}"
                if math.isfinite(mc_res["mc_iv"][idx])
                else "—"
            )
            mc_rows.append(
                [
                    f"{mc_res['strikes'][idx]:.4f}",
                    t["type_call"] if mc_res["is_call"][idx] else t["type_put"],
                    f"{mc_res['hagan_price'][idx]:.6f}",
                    f"{mc_res['mc_price'][idx]:.6f}",
                    f"{mc_res['mc_se'][idx]:.2e}",
                    f"{p_diff:+.2e}",
                    f"{z_sc:.2f}",
                    f"{mc_res['hagan_iv'][idx] * 100.0:.2f}%",
                    iv_mc_s,
                    iv_diff_s,
                ]
            )
        st.markdown(
            markdown_table(
                [
                    t["col_strike"],
                    t["col_type"],
                    t["col_price"],
                    t["col_mc_price"],
                    t["col_mc_se"],
                    t["col_price_diff"],
                    t["col_zscore"],
                    t["col_hagan_iv"],
                    t["col_mc_iv"],
                    t["col_iv_diff"],
                ],
                mc_rows,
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

        # Check 1: Calibrated parameters recover synthetic truth
        tol_cal = 1e-3
        chk1_ok = verif["max_param_err"] <= tol_cal

        # Check 2: Hagan general formula (K -> F) matches analytic ATM formula
        tol_atm = 1e-5
        chk2_ok = (verif["atm_exact_err"] <= 1e-12) and (verif["atm_limit_err"] <= tol_atm)

        # Check 3: MC price vs Hagan price agreement improves as maturity shrinks
        m_rows = verif["mat_rows"]
        e_short = m_rows[0]["price_mae"]
        e_mid = m_rows[2]["price_mae"]
        e_long = m_rows[3]["price_mae"]
        chk3_ok = (e_short < e_mid) and (e_mid < e_long)
        ratio_sl = e_short / max(e_long, 1e-18)

        # Check 4: Smile skew sign follows rho (beta=1 pure & current beta adjusted)
        sb1 = verif["skew_b1"]
        sadj = verif["skew_adj"]
        chk4_b1 = (sb1[0] < 0.0) and (sb1[1] < 0.0) and (abs(sb1[2]) < 1e-3) and (sb1[3] > 0.0) and (sb1[4] > 0.0)
        chk4_adj = (sadj[0] < 0.0) and (sadj[1] < 0.0) and (sadj[3] > 0.0) and (sadj[4] > 0.0)
        chk4_ok = chk4_b1 and chk4_adj

        passed_cnt = sum([chk1_ok, chk2_ok, chk3_ok, chk4_ok])
        total_cnt = 4
        if passed_cnt == total_cnt:
            st.success(t["ver_pass_banner"].format(passed=passed_cnt, total=total_cnt))
        else:
            st.warning(t["ver_warn_banner"].format(passed=passed_cnt, total=total_cnt))

        def badge(ok: bool) -> str:
            return f"**{t['status_pass']}**" if ok else f"**{t['status_fail']}**"

        cc = verif["clean_cal"]
        ver_summary = [
            [
                t["chk1_name"],
                t["chk1_ref"].format(a=alpha, r=rho, v=nu),
                t["chk1_comp"].format(a=cc["alpha"], r=cc["rho"], v=cc["nu"]),
                f"{verif['max_param_err']:.2e}",
                t["chk1_crit"].format(tol=tol_cal),
                badge(chk1_ok),
            ],
            [
                t["chk2_name"],
                f"{verif['atm_analytic'] * 100.0:.6f}%",
                f"{verif['atm_exact_k'] * 100.0:.6f}%",
                f"{verif['atm_limit_err']:.2e}",
                t["chk2_crit"].format(tol=tol_atm),
                badge(chk2_ok),
            ],
            [
                t["chk3_name"],
                t["chk3_ref"].format(t_s=m_rows[0]["T"], t_m=m_rows[2]["T"], t_l=m_rows[3]["T"]),
                t["chk3_comp"].format(e_s=e_short, e_m=e_mid, e_l=e_long),
                t["chk3_err"].format(ratio=ratio_sl),
                t["chk3_crit"],
                badge(chk3_ok),
            ],
            [
                t["chk4_name"],
                t["chk4_ref"],
                t["chk4_comp"].format(sn=sb1[0], s0=sb1[2], sp=sb1[4]),
                t["chk4_err"].format(an=sadj[0], ap=sadj[4]),
                t["chk4_crit"],
                badge(chk4_ok),
            ],
        ]
        st.markdown(
            markdown_table(
                [t["col_check"], t["col_ref"], t["col_comp"], t["col_err"], t["col_crit"], t["col_status"]],
                ver_summary,
            )
        )

        # Detailed verification plots
        col_v1, col_v2 = st.columns(2)
        with col_v1:
            fig_v1, ax_v1 = plt.subplots(figsize=(6.2, 3.8))
            t_vals = [row["T"] for row in m_rows]
            p_maes = [max(row["price_mae"], 1e-12) for row in m_rows]
            ax_v1.semilogy(t_vals, p_maes, marker="o", lw=2.2, color="#1f77b4", label=pt["plt_ver_t_p"])
            ax_v1.set_title(pt["plt_ver_t_title"])
            ax_v1.set_xlabel(pt["plt_ver_t_x"])
            ax_v1.set_ylabel(pt["plt_ver_t_y"])
            ax_v1.grid(True, which="both", alpha=0.25)
            ax_v1.legend(fontsize=8.5)
            fig_v1.tight_layout()
            st.pyplot(fig_v1)
            plt.close(fig_v1)

        with col_v2:
            fig_v2, ax_v2 = plt.subplots(figsize=(6.2, 3.8))
            r_vals = verif["rho_grid"]
            ax_v2.plot(r_vals, sb1, marker="o", lw=2.2, color="#1f77b4", label=pt["plt_ver_s_b1"])
            ax_v2.plot(
                r_vals,
                verif["skew_bcur"],
                marker="s",
                ls="--",
                lw=1.8,
                color="#ff7f0e",
                label=pt["plt_ver_s_bc"].format(beta=beta),
            )
            ax_v2.plot(
                r_vals,
                sadj,
                marker="^",
                ls=":",
                lw=1.8,
                color="#2ca02c",
                label=pt["plt_ver_s_adj"].format(beta=beta),
            )
            ax_v2.axhline(0.0, color="#555555", lw=1.0, ls="-")
            ax_v2.axvline(0.0, color="#555555", lw=1.0, ls="-")
            ax_v2.set_title(pt["plt_ver_s_title"])
            ax_v2.set_xlabel(pt["plt_ver_s_x"])
            ax_v2.set_ylabel(pt["plt_ver_s_y"])
            ax_v2.grid(alpha=0.25)
            ax_v2.legend(fontsize=8.0)
            fig_v2.tight_layout()
            st.pyplot(fig_v2)
            plt.close(fig_v2)

        # Supporting verification tables
        st.markdown(f"#### {t['t4_mat_hdr']}")
        mat_tbl_rows = [
            [
                f"{row['T']:.2f}",
                f"{row['price_mae']:.2e}",
                f"{row['rel_pmae']:.3f}%",
                f"{row['iv_mae_bps']:.2f}" if math.isfinite(row["iv_mae_bps"]) else "—",
                f"{row['absorbed_pct']:.2f}%",
            ]
            for row in m_rows
        ]
        st.markdown(
            markdown_table(
                [t["col_mat"], t["col_price_mae"], t["col_rel_pmae"], t["col_iv_mae"], t["col_abs_rate"]],
                mat_tbl_rows,
            )
        )

        st.markdown(f"#### {t['t4_skew_hdr']}")
        skew_tbl_rows = [
            [f"{rv:+.2f}", f"{b1:+.4f}", f"{bc:+.4f}", f"{adj:+.4f}"]
            for rv, b1, bc, adj in zip(verif["rho_grid"], sb1, verif["skew_bcur"], sadj, strict=True)
        ]
        st.markdown(
            markdown_table(
                [
                    t["col_rho_val"],
                    t["col_skew_b1"],
                    t["col_skew_bcur"].format(beta=beta),
                    t["col_skew_adj"].format(beta=beta),
                ],
                skew_tbl_rows,
            )
        )


        # --- Round 4 uniform summary panel (rendered in the slot at the top) ---
        with verification_panel_slot.container():
            render_verification_panel(
                [
                    VerificationCheck(
                        name_en="Calibration recovers synthetic (\u03b1, \u03c1, \u03bd)",
                        name_zh="校准还原合成微笑的真实参数（\u03b1, \u03c1, \u03bd）",
                        passed=bool(chk1_ok),
                        expected=0.0,
                        actual=float(verif["max_param_err"]),
                        tolerance=float(tol_cal),
                        detail_en=(
                            f"max normalized param err; recovered "
                            f"a={cc['alpha']:.4f}, r={cc['rho']:+.3f}, v={cc['nu']:.4f}"
                        ),
                        detail_zh=(
                            f"最大归一化参数误差；还原 "
                            f"a={cc['alpha']:.4f}, r={cc['rho']:+.3f}, v={cc['nu']:.4f}"
                        ),
                    ),
                    VerificationCheck(
                        name_en="Hagan ATM vol matches analytic ATM formula",
                        name_zh="Hagan 平值波动率与解析平值公式一致",
                        passed=bool(chk2_ok),
                        expected=float(verif["atm_analytic"]),
                        actual=float(verif["atm_exact_k"]),
                        tolerance=f"exact <= 1e-12; K->F limit <= {tol_atm:.0e}",
                        detail_en=(
                            f"exact err {verif['atm_exact_err']:.2e}, "
                            f"limit err {verif['atm_limit_err']:.2e}"
                        ),
                        detail_zh=(
                            f"精确误差 {verif['atm_exact_err']:.2e}，"
                            f"极限误差 {verif['atm_limit_err']:.2e}"
                        ),
                    ),
                    VerificationCheck(
                        name_en=(
                            "MC vs Hagan price agreement improves "
                            "as maturity shrinks"
                        ),
                        name_zh="MC 价格与 Hagan-Black 价格一致性随期限缩短而改善",
                        passed=bool(chk3_ok),
                        expected=(
                            f"MAE(T={m_rows[0]['T']:.2f}) < MAE(T={m_rows[2]['T']:.2f})"
                            f" < MAE(T={m_rows[3]['T']:.2f})"
                        ),
                        actual=f"{e_short:.2e} < {e_mid:.2e} < {e_long:.2e}",
                        tolerance="strictly smaller at short T",
                        detail_en=f"short/long MAE ratio {ratio_sl:.3f}",
                        detail_zh=f"短/长 MAE 比值 {ratio_sl:.3f}",
                    ),
                    VerificationCheck(
                        name_en="Smile skew sign follows \u03c1",
                        name_zh="微笑偏度符号跟随 \u03c1",
                        passed=bool(chk4_ok),
                        expected="sign(skew) == sign(\u03c1)",
                        actual=f"(-): {sb1[0]:+.3f}, (0): {sb1[2]:+.4f}, (+): {sb1[4]:+.3f}",
                        tolerance="negative for \u03c1<0, positive for \u03c1>0",
                        detail_en=(
                            f"beta-adjusted (-): {sadj[0]:+.3f}, (+): {sadj[4]:+.3f}"
                        ),
                        detail_zh=(
                            f"扣骨干 (-): {sadj[0]:+.3f}，(+): {sadj[4]:+.3f}"
                        ),
                    ),
                ],
                lang=lang,
                show_heading=False,
            )

    # -------------------------------------------------------------------------
    # TAB 5: Plain-Language Guide & Formulas
    # -------------------------------------------------------------------------
    with tab5:
        st.subheader(t["t5_hdr"])

        st.markdown(f"#### {t['g1_hdr']}")
        st.write(t["g1_body"])
        st.latex(
            r"dF_t = \sigma_t F_t^{\beta}\,dW_t^{(1)}, \qquad "
            r"d\sigma_t = \nu\,\sigma_t\,dW_t^{(2)}, \qquad "
            r"d\langle W^{(1)}, W^{(2)}\rangle_t = \rho\,dt"
        )

        st.markdown(f"#### {t['g2_hdr']}")
        st.write(t["g2_body"])
        st.latex(
            r"\sigma_B(K, F) = \frac{\alpha}{(FK)^{(1-\beta)/2}\left[1 + "
            r"\frac{(1-\beta)^2}{24}\ln^2\!\frac{F}{K} + \frac{(1-\beta)^4}{1920}\ln^4\!\frac{F}{K}\right]}"
            r"\cdot \frac{z}{x(z)} \cdot \left[1 + \left("
            r"\frac{(1-\beta)^2}{24}\frac{\alpha^2}{(FK)^{1-\beta}} + "
            r"\frac{1}{4}\frac{\rho\beta\nu\alpha}{(FK)^{(1-\beta)/2}} + "
            r"\frac{2 - 3\rho^2}{24}\nu^2\right)T\right]"
        )
        st.latex(
            r"z = \frac{\nu}{\alpha}(FK)^{(1-\beta)/2}\ln\!\left(\frac{F}{K}\right), \qquad "
            r"x(z) = \ln\!\left(\frac{\sqrt{1 - 2\rho z + z^2} + z - \rho}{1 - \rho}\right)"
        )

        st.markdown(f"#### {t['g3_hdr']}")
        st.write(t["g3_body"])
        st.latex(
            r"\left.\frac{\partial \sigma_B}{\partial \ln K}\right|_{K=F} \approx "
            r"-\frac{(1-\beta)\alpha}{2\,F^{1-\beta}} + \frac{\rho\nu}{2}"
        )

        st.markdown(f"#### {t['g4_hdr']}")
        st.write(t["g4_body"])


if __name__ == "__main__":
    run_with_state_persistence(main, "lab23", PERSISTED_PARAMS)
