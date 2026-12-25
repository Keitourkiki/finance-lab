import math
import sys
from pathlib import Path

import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
from mc_lab.lab_chrome import VerificationCheck, render_verification_panel  # noqa: E402
from mc_lab.state_store import NO_DEFAULT, run_with_state_persistence  # noqa: E402

# R5 cross-page edit persistence allowlist: session key -> default
# (NO_DEFAULT = page init/default applies; "*" = dynamic key prefix;
# language value is carried by canonical flab::lang, default declares style).
PERSISTED_PARAMS = {
    'lang': "en",
    'inp_lam_mode': NO_DEFAULT,
    'inp_verif_noise_bps': NO_DEFAULT,
    'inp_lam_min': NO_DEFAULT,
    'inp_lam_max': NO_DEFAULT,
    'inp_lam_fixed': NO_DEFAULT,
    'tenor_t_*': NO_DEFAULT,
    'tenor_y_*': NO_DEFAULT,
    'active_preset': NO_DEFAULT,
    'tenors_initialized': NO_DEFAULT,
}

# =============================================================================
# 1. Mathematical Core: Nelson-Siegel Model & Pure-NumPy Variable Projection Fit
# =============================================================================

STANDARD_TENORS = [0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 20.0, 30.0]
STANDARD_TENOR_LABELS = ["3M", "6M", "1Y", "2Y", "3Y", "5Y", "7Y", "10Y", "20Y", "30Y"]

SYNTHETIC_SEED = 42
SYNTHETIC_NOISE_BPS = 2.0
SYNTHETIC_TRUE_PARAMS = {
    "beta0": 0.0480,  # 4.80% long-term level
    "beta1": -0.0180,  # -1.80% slope (short rate = 3.00%)
    "beta2": 0.0250,  # +2.50% medium-term curvature
    "lam": 0.6000,  # decay speed (curvature peak ~ 1.793 / lam = 2.99 yr)
}

PRESET_YIELDS_PCT = {
    "normal": [3.65, 3.72, 3.85, 4.02, 4.16, 4.35, 4.48, 4.62, 4.82, 4.88],
    "inverted": [5.35, 5.28, 5.05, 4.65, 4.40, 4.18, 4.12, 4.08, 4.22, 4.15],
    "humped": [3.20, 3.60, 4.15, 4.68, 4.85, 4.78, 4.62, 4.45, 4.32, 4.28],
    "flat": [4.25, 4.26, 4.24, 4.25, 4.26, 4.25, 4.24, 4.25, 4.26, 4.25],
}


def nelson_siegel_loadings(t, lam):
    """
    Compute Nelson-Siegel factor loadings [1, L1(t, lam), L2(t, lam)].

    L1(t, lam) = (1 - exp(-lam * t)) / (lam * t)
    L2(t, lam) = L1(t, lam) - exp(-lam * t)
    Uses Taylor expansion for lam * t < 1e-8 to remain exact at t -> 0+.
    """
    t_arr = np.asarray(t, dtype=np.float64)
    x = lam * t_arr

    small = x < 1e-8
    x_safe = np.where(small, 1.0, x)

    exp_neg_x = np.exp(-x_safe)
    l1_exact = (1.0 - exp_neg_x) / x_safe
    l2_exact = l1_exact - exp_neg_x

    l1_taylor = 1.0 - 0.5 * x + (x * x) / 6.0
    l2_taylor = 0.5 * x - (x * x) / 3.0

    l0 = np.ones_like(t_arr, dtype=np.float64)
    l1 = np.where(small, l1_taylor, l1_exact)
    l2 = np.where(small, l2_taylor, l2_exact)
    return l0, l1, l2


def nelson_siegel_yield(t, beta0, beta1, beta2, lam):
    """Continuously compounded Nelson-Siegel zero-coupon yield y(t) (in decimals)."""
    l0, l1, l2 = nelson_siegel_loadings(t, lam)
    return beta0 * l0 + beta1 * l1 + beta2 * l2


def nelson_siegel_forward(t, beta0, beta1, beta2, lam):
    """
    Implied instantaneous forward rate f(t) = d/dt [t * y(t)] (in decimals).

    f(t) = beta0 + beta1 * exp(-lam * t) + beta2 * (lam * t) * exp(-lam * t)
    """
    t_arr = np.asarray(t, dtype=np.float64)
    x = lam * t_arr
    exp_neg_x = np.exp(-x)
    return beta0 + beta1 * exp_neg_x + beta2 * x * exp_neg_x


def nelson_siegel_discount(t, beta0, beta1, beta2, lam):
    """Zero-coupon discount factor P(t) = exp(-y(t) * t)."""
    t_arr = np.asarray(t, dtype=np.float64)
    y = nelson_siegel_yield(t_arr, beta0, beta1, beta2, lam)
    return np.exp(-y * t_arr)


def solve_betas_for_lambda(tenors, yields_dec, lam):
    """Solve linear least squares for (beta0, beta1, beta2) at a fixed lambda via numpy."""
    l0, l1, l2 = nelson_siegel_loadings(tenors, lam)
    design = np.column_stack([l0, l1, l2])
    betas, _, _, _ = np.linalg.lstsq(design, yields_dec, rcond=None)
    fitted = design @ betas
    residuals = yields_dec - fitted
    sse = float(np.dot(residuals, residuals))
    return betas, fitted, residuals, sse


def fit_nelson_siegel(tenors, yields_dec, lam_min=0.05, lam_max=3.0, fixed_lam=None):
    """
    Fit Nelson-Siegel parameters via pure-NumPy separable nonlinear least squares
    (Variable Projection):
      - For any candidate lambda, solve (beta0, beta1, beta2) analytically via np.linalg.lstsq.
      - Optimize lambda globally over [lam_min, lam_max] via log-spaced grid search
        followed by golden-section refinement.
    """
    t_arr = np.asarray(tenors, dtype=np.float64)
    y_arr = np.asarray(yields_dec, dtype=np.float64)

    # Always compute profile SSE curve for visualization
    lam_grid = np.geomspace(lam_min, lam_max, 220)
    sse_grid = np.empty_like(lam_grid)
    for idx, lam_val in enumerate(lam_grid):
        _, _, _, sse_val = solve_betas_for_lambda(t_arr, y_arr, float(lam_val))
        sse_grid[idx] = sse_val

    if fixed_lam is not None:
        best_lam = float(fixed_lam)
    else:
        best_idx = int(np.argmin(sse_grid))
        left = float(lam_grid[max(0, best_idx - 1)])
        right = float(lam_grid[min(len(lam_grid) - 1, best_idx + 1)])

        # Golden-section search on [left, right]
        phi_inv = (math.sqrt(5.0) - 1.0) / 2.0
        c = right - phi_inv * (right - left)
        d = left + phi_inv * (right - left)
        fc = solve_betas_for_lambda(t_arr, y_arr, c)[3]
        fd = solve_betas_for_lambda(t_arr, y_arr, d)[3]

        for _ in range(75):
            if abs(right - left) < 1e-13 * max(1.0, abs(left) + abs(right)):
                break
            if fc < fd:
                right = d
                d = c
                fd = fc
                c = right - phi_inv * (right - left)
                fc = solve_betas_for_lambda(t_arr, y_arr, c)[3]
            else:
                left = c
                c = d
                fc = fd
                d = left + phi_inv * (right - left)
                fd = solve_betas_for_lambda(t_arr, y_arr, d)[3]

        cand_lam = 0.5 * (left + right)
        cand_sse = solve_betas_for_lambda(t_arr, y_arr, cand_lam)[3]

        # Compare interior optimum against grid endpoints
        best_lam = cand_lam
        best_sse = cand_sse
        for edge_lam in (lam_min, lam_max):
            edge_sse = solve_betas_for_lambda(t_arr, y_arr, float(edge_lam))[3]
            if edge_sse < best_sse:
                best_lam = float(edge_lam)
                best_sse = edge_sse

    betas, fitted, residuals, sse = solve_betas_for_lambda(t_arr, y_arr, best_lam)
    n_obs = len(y_arr)
    rmse = math.sqrt(sse / n_obs) if n_obs > 0 else 0.0
    mae = float(np.mean(np.abs(residuals))) if n_obs > 0 else 0.0
    max_abs_err = float(np.max(np.abs(residuals))) if n_obs > 0 else 0.0
    ss_tot = float(np.sum((y_arr - np.mean(y_arr)) ** 2))
    r_squared = 1.0 - (sse / ss_tot) if ss_tot > 1e-16 else 1.0

    return {
        "beta0": float(betas[0]),
        "beta1": float(betas[1]),
        "beta2": float(betas[2]),
        "lam": float(best_lam),
        "fitted": fitted,
        "residuals": residuals,
        "sse": sse,
        "rmse": rmse,
        "mae": mae,
        "max_abs_err": max_abs_err,
        "r_squared": r_squared,
        "lam_grid": lam_grid,
        "sse_grid": sse_grid,
    }


def generate_synthetic_yields(tenors=None, true_params=None, noise_bps=SYNTHETIC_NOISE_BPS, seed=SYNTHETIC_SEED):
    """Generate reproducible synthetic Nelson-Siegel yields using numpy.random.default_rng(seed)."""
    if tenors is None:
        tenors = STANDARD_TENORS
    if true_params is None:
        true_params = SYNTHETIC_TRUE_PARAMS

    t_arr = np.asarray(tenors, dtype=np.float64)
    clean_yields = nelson_siegel_yield(
        t_arr,
        true_params["beta0"],
        true_params["beta1"],
        true_params["beta2"],
        true_params["lam"],
    )
    if noise_bps <= 0.0:
        noise = np.zeros_like(clean_yields)
    else:
        rng = np.random.default_rng(seed)
        noise = rng.normal(0.0, noise_bps * 1e-4, size=len(t_arr))
    return t_arr, clean_yields, clean_yields + noise, noise


def check_discount_monotonicity(beta0, beta1, beta2, lam, t_max=30.0, num_points=600):
    """
    Verify that the implied discount factor P(t) = exp(-y(t)*t) is monotonically
    non-increasing over [0, t_max], which is equivalent to f(t) >= 0 everywhere.
    """
    t_grid = np.linspace(0.0, float(t_max), int(num_points))
    df_grid = nelson_siegel_discount(t_grid, beta0, beta1, beta2, lam)
    fwd_grid = nelson_siegel_forward(t_grid, beta0, beta1, beta2, lam)

    diffs = np.diff(df_grid)
    max_step_increase = float(np.max(diffs))
    num_violations = int(np.sum(diffs > 1e-12))
    min_fwd = float(np.min(fwd_grid))
    min_fwd_t = float(t_grid[int(np.argmin(fwd_grid))])
    min_df = float(np.min(df_grid))
    max_df = float(np.max(df_grid))
    df_at_zero = float(df_grid[0])

    is_monotone = (num_violations == 0) and (abs(df_at_zero - 1.0) < 1e-12) and (min_df > 0.0)
    return {
        "is_monotone": is_monotone,
        "num_violations": num_violations,
        "max_step_increase": max_step_increase,
        "min_fwd": min_fwd,
        "min_fwd_t": min_fwd_t,
        "min_df": min_df,
        "max_df": max_df,
        "df_at_zero": df_at_zero,
        "t_grid": t_grid,
        "df_grid": df_grid,
        "fwd_grid": fwd_grid,
    }


# =============================================================================
# 2. Bilingual Copy Dictionary (English & Simplified Chinese)
# =============================================================================

TEXT = {
    "en": {
        "page_title": "#07 · Yield Curve Fitting",
        "title": "#07 · Yield Curve Fitting",
        "subtitle": (
            "Fit a parametric Nelson-Siegel yield curve to editable market tenors using pure NumPy "
            "least squares, inspect implied forward rates and discount factors, and verify fit accuracy, "
            "seed-42 parameter recovery, and discount-factor monotonicity."
        ),
        "lang_label": "Language / 语言",
        "intro_expander": "Plain-Language Guide: What Is the Nelson-Siegel Yield Curve?",
        "intro_body": (
            "A **yield curve** shows the interest rate earned on zero-coupon bonds across different maturities "
            "(from 3 months out to 30 years). Because we only observe yields at a handful of discrete maturities, "
            "bond desks fit a smooth curve through them to price arbitrary maturities and extract forward rates.\n\n"
            "The **Nelson-Siegel (1987)** model summarizes the entire yield curve using just **four intuitive parameters**:\n"
            "- **$\\beta_0$ (Level)**: The long-term yield asymptote as maturity $t \\to \\infty$.\n"
            "- **$\\beta_1$ (Slope)**: Controls the short-end tilt; the instantaneous short rate is $\\beta_0 + \\beta_1$ "
            "(so negative $\\beta_1$ gives a normal upward-sloping curve, while positive $\\beta_1$ gives an inverted curve).\n"
            "- **$\\beta_2$ (Curvature)**: Adds a medium-term hump (positive) or trough (negative).\n"
            "- **$\\lambda$ (Decay Speed)**: Controls where the medium-term hump peaks (around $t \\approx 1.793 / \\lambda$ years).\n\n"
            "Once fitted, two key financial quantities follow immediately:\n"
            "1. **Implied Instantaneous Forward Rate $f(t)$**: The marginal interest rate locked in for an infinitesimal future loan at time $t$.\n"
            "2. **Discount Factor $P(t) = e^{-y(t)\\cdot t}$**: Today's fair price of receiving \\$1 at maturity $t$. "
            "In a no-arbitrage world with non-negative forward rates ($f(t) \\ge 0$), $P(t)$ must decrease smoothly from $P(0)=1$."
        ),
        "sidebar_header": "Fitting & Model Controls",
        "presets_label": "Quick Yield Curve Presets",
        "preset_normal": "Normal Upward-Sloping",
        "preset_inverted": "Inverted Curve",
        "preset_humped": "Humped Curve",
        "preset_flat": "Flat Curve",
        "preset_synth": "Synthetic Curve (Seed 42)",
        "lam_mode_label": "Decay Parameter λ Mode",
        "lam_auto": "Auto-Optimize λ (NumPy Profile LS)",
        "lam_fixed": "Fix λ Manually (Pure Linear OLS)",
        "lam_bounds_label": "Search Range for λ",
        "lam_min": "Min λ",
        "lam_max": "Max λ",
        "lam_fixed_slider": "Manual λ Value",
        "verif_noise_slider": "Synthetic Verification Noise (bps, Seed 42)",
        "synth_preset_note": (
            "Loaded synthetic yields generated from true parameters "
            "(β₀=4.80%, β₁=-1.80%, β₂=2.50%, λ=0.60) with reproducible Gaussian noise (seed=42, σ=2.0 bps)."
        ),
        "sec1_header": "1. Editable Market Yields at Standard Tenors",
        "input_help": "Edit any maturity (years) or continuously compounded zero yield (%) below. The Nelson-Siegel fit updates immediately.",
        "col_tenor_lbl": "Tenor",
        "col_mat": "Maturity (yr)",
        "col_yield": "Yield (%)",
        "err_min_points": "Please provide at least {req} distinct positive maturities to fit the Nelson-Siegel curve.",
        "err_lam_range": "Min λ must be strictly positive and strictly smaller than Max λ.",
        "warn_extreme_yield": "One or more entered yields are negative or extreme; verify whether this is intentional (negative forward rates will break discount-factor monotonicity).",
        "sec2_header": "2. Fitted Nelson-Siegel Parameters & Curve Diagnostics",
        "metric_b0": "Level β₀ (Long Rate)",
        "metric_b1": "Slope β₁",
        "metric_b2": "Curvature β₂",
        "metric_lam": "Decay λ",
        "metric_short": "Implied Short Rate (β₀+β₁)",
        "metric_rmse": "Fit RMSE (bps)",
        "hump_caption": (
            "Curvature loading peaks at maturity t ≈ {t_peak:.2f} yr | "
            "Fit R² = {r2:.6f} | MAE = {mae_bps:.2f} bps | Max |Residual| = {max_bps:.2f} bps"
        ),
        "sec3_header": "3. Fitted Yield Curve, Implied Forward Curve & Discount Factors",
        "sec3_note": (
            "Left: Observed market yields vs. fitted Nelson-Siegel spot curve $y(t)$ and implied instantaneous forward curve $f(t)$. "
            "Right: Implied discount factor curve $P(t) = e^{-y(t)t}$ vs. discrete market discount factors $e^{-y_i t_i}$."
        ),
        "extra_charts_expander": "Explore Factor Loadings & Profile Least-Squares SSE(λ) Objective",
        "extra_charts_caption": (
            "Because Nelson-Siegel is linear in (β₀, β₁, β₂) for any fixed λ, pure NumPy linear least squares solves "
            "the betas exactly at every λ, reducing nonlinear fitting to a smooth 1D optimization over λ."
        ),
        "sec4_header": "4. Verification Panel — Reference Values & Error Checks",
        "verif_intro": (
            "This panel runs three automated verification checks: "
            "(1) per-tenor refit residuals and summary error metrics, "
            "(2) recovery of known Nelson-Siegel parameters from synthetic yields generated with fixed seed=42, and "
            "(3) strict discount-factor monotonicity check over [0, T_max]."
        ),
        "badge_pass": "PASS",
        "badge_fail": "CHECK / FAIL",
        "badge_info": "INFO",
        "check1_title": "Check 1 — Refit Residuals at Input Tenors",
        "check1_desc": "Differences between observed market yields and fitted Nelson-Siegel yields (1 bp = 0.01%).",
        "tbl_tenor": "Tenor",
        "tbl_mat": "Maturity (yr)",
        "tbl_obs_y": "Observed Yield (%)",
        "tbl_fit_y": "Fitted Yield (%)",
        "tbl_res_pct": "Residual (%)",
        "tbl_res_bps": "Residual (bps)",
        "tbl_obs_df": "Observed P(t)",
        "tbl_fit_df": "Fitted P(t)",
        "tbl_fwd": "Implied f(t) (%)",
        "summary_metric": "Summary Error Metric",
        "summary_val": "Value",
        "lbl_rmse": "Root Mean Squared Error (RMSE)",
        "lbl_mae": "Mean Absolute Error (MAE)",
        "lbl_max_res": "Maximum Absolute Residual",
        "lbl_r2": "Coefficient of Determination (R²)",
        "check2_title": "Check 2 — Parameter Recovery from Synthetic Yields (Seed = 42)",
        "check2_desc": (
            "Synthetic yields are generated at the 10 standard tenors from known parameters "
            "(β₀ = 4.80%, β₁ = -1.80%, β₂ = 2.50%, λ = 0.60) using numpy.random.default_rng(42) "
            "with σ = {noise_bps:.1f} bps Gaussian noise, then refitted from scratch using pure NumPy."
        ),
        "col_param": "Parameter",
        "col_true": "True Reference",
        "col_rec_noisy": "Recovered (Seed 42 Noisy)",
        "col_err_noisy": "Abs Error (Noisy)",
        "col_rec_clean": "Recovered (Noiseless Check)",
        "col_err_clean": "Abs Error (Clean)",
        "col_status": "Status",
        "synth_rmse_note": (
            "Synthetic Seed-42 Refit Summary: Injected noise σ = {noise_bps:.2f} bps | "
            "Observed sample noise RMSE = {true_noise_bps:.2f} bps | "
            "Nelson-Siegel refit RMSE = {fit_rmse_bps:.2f} bps | "
            "Noiseless refit RMSE = {clean_rmse_bps:.2e} bps."
        ),
        "check3_title": "Check 3 — Discount-Factor Monotonicity Check",
        "check3_desc": (
            "Evaluates P(t) = exp(-y(t)·t) on a 600-point grid from t = 0 to t = {t_max:.1f} yr. "
            "A valid no-arbitrage curve with non-negative forward rates must satisfy P(0) = 1, P(t) > 0, "
            "and P(t₂) <= P(t₁) whenever t₂ > t₁."
        ),
        "verif_metric": "Verification Check",
        "verif_ref": "Target / Condition",
        "verif_computed": "Computed Value",
        "verif_error": "Margin / Violations",
        "verif_status": "Status",
        "lbl_c3_p0": "Initial Discount Factor P(0)",
        "lbl_c3_mono": "Grid Monotonicity ΔP(t) <= 0 (600 pts)",
        "lbl_c3_tenors": "Input-Tenor Fitted P(t) Monotonicity",
        "lbl_c3_fwd": "Minimum Implied Forward Rate f(t)",
        "lbl_c3_pos": "Strict Positivity P(t) > 0",
        "mono_ok_msg": "0 violations",
        "mono_fail_msg": "{n} violation(s) (max ΔP = +{max_inc:.2e})",
        "cjk_font_fallback_note": "Note: Plot axes use English/symbolic labels because no CJK font was detected on this system.",
    },
    "zh": {
        "page_title": "#07 · 收益率曲线拟合",
        "title": "#07 · 收益率曲线拟合",
        "subtitle": (
            "基于纯 NumPy 最小二乘法为可编辑的标准期限市场收益率拟合 Nelson-Siegel 曲线，"
            "展示隐含远期利率与贴现因子曲线，并实时检验拟合残差、固定种子（seed=42）参数还原与贴现因子单调性。"
        ),
        "lang_label": "Language / 语言",
        "intro_expander": "通俗导读：什么是 Nelson-Siegel 收益率曲线模型？",
        "intro_body": (
            "**收益率曲线（Yield Curve）**刻画了零息债券在不同到期期限（从 3 个月到 30 年）上的利率水平。"
            "由于市场上只能观测到若干离散期限的报价，固定收益交易台通常会拟合一条平滑曲线，用于为任意期限债券定价并推算远期利率。\n\n"
            "**Nelson-Siegel (1987)** 模型仅用**四个直观参数**就能灵活刻画上升、倒挂、驼峰等各类收益率曲线形态：\n"
            "- **$\\beta_0$（水平因子 Level）**：期限趋于无穷大（$t \\to \\infty$）时的长期利率水平。\n"
            "- **$\\beta_1$（斜率因子 Slope）**：控制短端倾斜方向；瞬时短端利率为 $\\beta_0 + \\beta_1$"
            "（$\\beta_1 < 0$ 对应正常的向上倾斜曲线，$\\beta_1 > 0$ 对应倒挂曲线）。\n"
            "- **$\\beta_2$（曲率因子 Curvature）**：控制中期凸起（正值）或凹陷（负值）的幅度。\n"
            "- **$\\lambda$（衰减速度 Decay）**：决定中期曲率峰值的出现位置（峰值大约位于 $t \\approx 1.793 / \\lambda$ 年）。\n\n"
            "拟合出即期收益率 $y(t)$ 后，可直接导出两个核心金融量：\n"
            "1. **隐含瞬时远期利率 $f(t)$**：市场隐含的未来 $t$ 时刻极短期限的边际借贷利率。\n"
            "2. **贴现因子 $P(t) = e^{-y(t)\\cdot t}$**：在到期日 $t$ 获得 1 元现金流在今天的现值。"
            "在远期利率非负（$f(t) \\ge 0$）的无套利条件下，$P(t)$ 必须从 $P(0)=1$ 开始严格单调递减。"
        ),
        "sidebar_header": "拟合算法与参数设置",
        "presets_label": "一键载入典型收益率曲线情景",
        "preset_normal": "正常向上倾斜曲线",
        "preset_inverted": "倒挂收益率曲线",
        "preset_humped": "中期驼峰曲线",
        "preset_flat": "平坦曲线",
        "preset_synth": "合成测试曲线 (Seed 42)",
        "lam_mode_label": "衰减参数 λ 求解方式",
        "lam_auto": "自动寻优 λ（NumPy 剖面最小二乘）",
        "lam_fixed": "手动固定 λ（纯线性 OLS）",
        "lam_bounds_label": "λ 搜索区间",
        "lam_min": "最小 λ",
        "lam_max": "最大 λ",
        "lam_fixed_slider": "手动设定 λ 值",
        "verif_noise_slider": "合成数据验证噪声水平（bps，Seed 42）",
        "synth_preset_note": (
            "已载入由真实参数（β₀=4.80%, β₁=-1.80%, β₂=2.50%, λ=0.60）叠加固定种子高斯噪声"
            "（seed=42, σ=2.0 bps）生成的合成收益率数据。"
        ),
        "sec1_header": "1. 标准期限市场收益率（可自由编辑）",
        "input_help": "可直接修改下方任意期限（年）或连续复利零息收益率（%），Nelson-Siegel 曲线与验证面板将实时重算。",
        "col_tenor_lbl": "期限",
        "col_mat": "到期年数 (yr)",
        "col_yield": "收益率 (%)",
        "err_min_points": "至少需要 {req} 个互不相同的正到期期限才能拟合 Nelson-Siegel 曲线。",
        "err_lam_range": "最小 λ 必须严格大于 0 且严格小于最大 λ。",
        "warn_extreme_yield": "检测到负收益率或极端利率输入，请确认是否为预期情景（若导致负远期利率，贴现因子单调性检验将提示异常）。",
        "sec2_header": "2. Nelson-Siegel 拟合参数与误差概览",
        "metric_b0": "水平 β₀（长期利率）",
        "metric_b1": "斜率 β₁",
        "metric_b2": "曲率 β₂",
        "metric_lam": "衰减速度 λ",
        "metric_short": "隐含短端利率 (β₀+β₁)",
        "metric_rmse": "拟合 RMSE (bps)",
        "hump_caption": (
            "曲率因子载荷峰值位于 t ≈ {t_peak:.2f} 年 | "
            "拟合优度 R² = {r2:.6f} | 平均绝对误差 MAE = {mae_bps:.2f} bps | 最大绝对残差 = {max_bps:.2f} bps"
        ),
        "sec3_header": "3. 拟合即期收益率曲线、隐含远期利率与贴现因子",
        "sec3_note": (
            "左图：观测市场收益率散点 vs. 拟合 Nelson-Siegel 即期曲线 $y(t)$ 与隐含瞬时远期曲线 $f(t)$；"
            "右图：模型贴现因子曲线 $P(t) = e^{-y(t)t}$ 与市场离散期限贴现因子 $e^{-y_i t_i}$。"
        ),
        "extra_charts_expander": "展开查看三因子载荷曲线与 SSE(λ) 剖面目标函数",
        "extra_charts_caption": (
            "给定任意 λ 后，Nelson-Siegel 关于 (β₀, β₁, β₂) 是严格线性的；使用纯 NumPy 线性最小二乘精确求解 β 向量后，"
            "原本的四维非线性拟合就等价降维为关于 λ 的平滑一维寻优问题。"
        ),
        "sec4_header": "4. 数值验证面板 — 参考值与误差校验",
        "verif_intro": (
            "本面板实时执行三项核心检验：(1) 各标准期限重拟合残差与误差指标；"
            "(2) 基于固定随机种子（seed=42）合成收益率还原已知 Nelson-Siegel 参数；"
            "(3) 贴现因子 $P(t)$ 在 $[0, T_{\\max}]$ 上的单调性检验。"
        ),
        "badge_pass": "通过 PASS",
        "badge_fail": "异常 / 未通过",
        "badge_info": "参考 INFO",
        "check1_title": "校验 1 — 各期限重拟合残差明细",
        "check1_desc": "展示每个输入期限的观测收益率与拟合收益率之差（1 bp = 0.01%）。",
        "tbl_tenor": "期限",
        "tbl_mat": "到期年数",
        "tbl_obs_y": "观测收益率 (%)",
        "tbl_fit_y": "拟合收益率 (%)",
        "tbl_res_pct": "残差 (%)",
        "tbl_res_bps": "残差 (bps)",
        "tbl_obs_df": "观测 P(t)",
        "tbl_fit_df": "拟合 P(t)",
        "tbl_fwd": "隐含远期 f(t) (%)",
        "summary_metric": "汇总误差指标",
        "summary_val": "数值",
        "lbl_rmse": "均方根误差 (RMSE)",
        "lbl_mae": "平均绝对误差 (MAE)",
        "lbl_max_res": "最大绝对残差",
        "lbl_r2": "决定系数 (R²)",
        "check2_title": "校验 2 — 合成收益率参数还原测试（Seed = 42）",
        "check2_desc": (
            "使用已知真实参数（β₀ = 4.80%, β₁ = -1.80%, β₂ = 2.50%, λ = 0.60）在 10 个标准期限上生成理论收益率，"
            "并通过 numpy.random.default_rng(42) 叠加 σ = {noise_bps:.1f} bps 的高斯噪声，再以纯 NumPy 最小二乘从头还原参数。"
        ),
        "col_param": "参数",
        "col_true": "真实参考值",
        "col_rec_noisy": "带噪还原值 (Seed 42)",
        "col_err_noisy": "带噪绝对误差",
        "col_rec_clean": "无噪自检还原值",
        "col_err_clean": "无噪绝对误差",
        "col_status": "状态",
        "synth_rmse_note": (
            "Seed-42 合成数据检验摘要：注入噪声 σ = {noise_bps:.2f} bps | "
            "样本实际噪声 RMSE = {true_noise_bps:.2f} bps | "
            "Nelson-Siegel 拟合 RMSE = {fit_rmse_bps:.2f} bps | "
            "无噪数据拟合 RMSE = {clean_rmse_bps:.2e} bps。"
        ),
        "check3_title": "校验 3 — 贴现因子单调性检验",
        "check3_desc": (
            "在 t ∈ [0, {t_max:.1f}] 年的 600 个均匀网格点上检验 P(t) = exp(-y(t)·t)。"
            "满足非负远期利率的无套利曲线必须满足 P(0) = 1、P(t) > 0，且任意 t₂ > t₁ 时 P(t₂) <= P(t₁)。"
        ),
        "verif_metric": "校验项 / 指标",
        "verif_ref": "目标 / 理论条件",
        "verif_computed": "计算结果",
        "verif_error": "余量 / 违例数",
        "verif_status": "状态",
        "lbl_c3_p0": "零期限贴现因子 P(0)",
        "lbl_c3_mono": "细网格单调性 ΔP(t) <= 0（600 点）",
        "lbl_c3_tenors": "输入期限拟合 P(t) 单调性",
        "lbl_c3_fwd": "最小隐含瞬时远期利率 f(t)",
        "lbl_c3_pos": "严格正定性 P(t) > 0",
        "mono_ok_msg": "0 处违例",
        "mono_fail_msg": "{n} 处违例（最大上升 ΔP = +{max_inc:.2e}）",
        "cjk_font_fallback_note": "提示：当前运行环境未检测到中文字体，图表坐标轴自动采用英文与数学符号以避免乱码。",
    },
}


# =============================================================================
# 3. Matplotlib Font Configuration & Plotting Helpers
# =============================================================================

CJK_FONT_CANDIDATES = [
    "PingFang SC",
    "Hiragino Sans GB",
    "Microsoft YaHei",
    "SimHei",
    "Noto Sans CJK SC",
    "Noto Sans SC",
    "WenQuanYi Micro Hei",
    "Source Han Sans SC",
    "STHeiti",
]


def configure_matplotlib_fonts(lang):
    """Configure Matplotlib fonts cleanly and detect whether CJK glyphs are available."""
    plt.rcParams["axes.unicode_minus"] = False
    if lang != "zh":
        plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Helvetica"]
        return False

    available_fonts = {f.name for f in fm.fontManager.ttflist}
    for candidate in CJK_FONT_CANDIDATES:
        if candidate in available_fonts:
            plt.rcParams["font.sans-serif"] = [candidate, "DejaVu Sans"]
            return True

    plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
    return False


def plot_curves_and_discounts(tenors, yields_dec, fit_res, use_zh_labels):
    """Plot fitted spot curve, observed yields, implied forward curve, and discount factors."""
    t_max = max(30.0, float(np.max(tenors)) * 1.05)
    t_dense = np.linspace(0.0, t_max, 400)

    b0 = fit_res["beta0"]
    b1 = fit_res["beta1"]
    b2 = fit_res["beta2"]
    lam = fit_res["lam"]

    y_dense_pct = nelson_siegel_yield(t_dense, b0, b1, b2, lam) * 100.0
    f_dense_pct = nelson_siegel_forward(t_dense, b0, b1, b2, lam) * 100.0
    df_dense = nelson_siegel_discount(t_dense, b0, b1, b2, lam)
    df_obs = np.exp(-yields_dec * tenors)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.4), dpi=120)

    # Left subplot: Spot yield curve & Implied forward curve
    ax1.scatter(
        tenors,
        yields_dec * 100.0,
        color="#111827",
        s=52,
        zorder=5,
        label=("观测市场收益率" if use_zh_labels else "Observed Market Yields"),
    )
    ax1.plot(
        t_dense,
        y_dense_pct,
        color="#2563EB",
        linewidth=2.4,
        label=("Nelson-Siegel 拟合即期 y(t)" if use_zh_labels else "Fitted Spot Curve y(t)"),
    )
    ax1.plot(
        t_dense,
        f_dense_pct,
        color="#DC2626",
        linewidth=2.0,
        linestyle="--",
        label=("隐含瞬时远期 f(t)" if use_zh_labels else "Implied Forward Curve f(t)"),
    )
    ax1.axhline(
        b0 * 100.0,
        color="#6B7280",
        linestyle=":",
        linewidth=1.3,
        label=(f"长期渐近水平 β₀ = {b0 * 100.0:.2f}%" if use_zh_labels else f"Long-Term Level β₀ = {b0 * 100.0:.2f}%"),
    )

    ax1.set_title(
        "即期收益率曲线与隐含远期曲线" if use_zh_labels else "Fitted Spot Curve vs. Implied Forward Curve",
        fontsize=11.5,
        fontweight="bold",
    )
    ax1.set_xlabel("到期期限（年）" if use_zh_labels else "Maturity (Years)")
    ax1.set_ylabel("年化利率 (%)" if use_zh_labels else "Annualized Rate (%)")
    ax1.grid(True, linestyle=":", alpha=0.55)
    ax1.legend(frameon=True, fontsize=8.5)

    # Right subplot: Discount factor curve
    ax2.plot(
        t_dense,
        df_dense,
        color="#059669",
        linewidth=2.4,
        label=("拟合贴现因子 P(t) = exp(-y(t)·t)" if use_zh_labels else "Fitted Discount Factor P(t)"),
    )
    ax2.scatter(
        tenors,
        df_obs,
        color="#0F172A",
        s=46,
        zorder=5,
        label=("市场离散贴现因子" if use_zh_labels else "Market Discrete P(t)"),
    )
    ax2.set_title(
        "零息债券贴现因子曲线 P(t)" if use_zh_labels else "Zero-Coupon Discount Factor Curve P(t)",
        fontsize=11.5,
        fontweight="bold",
    )
    ax2.set_xlabel("到期期限（年）" if use_zh_labels else "Maturity (Years)")
    ax2.set_ylabel("贴现因子 P(t)" if use_zh_labels else "Discount Factor P(t)")
    ax2.set_ylim(0.0, max(1.05, float(np.max(df_dense)) * 1.05))
    ax2.grid(True, linestyle=":", alpha=0.55)
    ax2.legend(frameon=True, fontsize=8.5)

    fig.tight_layout()
    return fig


def plot_residuals_and_loadings(tenors, fit_res, use_zh_labels):
    """Plot bar chart of refit residuals (bps) alongside factor loadings & SSE(lambda)."""
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(12.6, 3.6), dpi=120)

    # Panel 1: Refit residuals in bps
    res_bps = fit_res["residuals"] * 1e4
    x_pos = np.arange(len(tenors))
    colors = ["#2563EB" if r >= 0.0 else "#DC2626" for r in res_bps]
    ax1.bar(x_pos, res_bps, color=colors, width=0.65, alpha=0.88)
    ax1.axhline(0.0, color="#374151", linewidth=1.0)
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels([f"{t:g}Y" for t in tenors], rotation=45, fontsize=8)
    ax1.set_title(
        "各期限重拟合残差 (bps)" if use_zh_labels else "Refit Residuals by Tenor (bps)",
        fontsize=10.5,
        fontweight="bold",
    )
    ax1.set_ylabel("观测 - 拟合 (bps)" if use_zh_labels else "Observed - Fitted (bps)")
    ax1.grid(True, axis="y", linestyle=":", alpha=0.55)

    # Panel 2: Nelson-Siegel factor loadings at fitted lambda
    t_grid = np.linspace(0.0, max(30.0, float(np.max(tenors))), 300)
    l0, l1, l2 = nelson_siegel_loadings(t_grid, fit_res["lam"])
    ax2.plot(t_grid, l0, color="#374151", linewidth=1.8, linestyle=":", label=("水平 Level (1)" if use_zh_labels else "Level (1)"))
    ax2.plot(t_grid, l1, color="#2563EB", linewidth=2.0, label=("斜率 Slope L₁(t)" if use_zh_labels else "Slope L₁(t)"))
    ax2.plot(t_grid, l2, color="#D97706", linewidth=2.0, label=("曲率 Curvature L₂(t)" if use_zh_labels else "Curvature L₂(t)"))
    ax2.set_title(
        f"因子载荷函数 (λ = {fit_res['lam']:.3f})" if use_zh_labels else f"Factor Loadings (λ = {fit_res['lam']:.3f})",
        fontsize=10.5,
        fontweight="bold",
    )
    ax2.set_xlabel("到期期限（年）" if use_zh_labels else "Maturity (Years)")
    ax2.set_ylabel("载荷权重" if use_zh_labels else "Loading Weight")
    ax2.grid(True, linestyle=":", alpha=0.55)
    ax2.legend(frameon=True, fontsize=8)

    # Panel 3: Profile least-squares SSE(lambda)
    lam_grid = fit_res["lam_grid"]
    rmse_grid_bps = np.sqrt(fit_res["sse_grid"] / len(tenors)) * 1e4
    ax3.plot(lam_grid, rmse_grid_bps, color="#7C3AED", linewidth=2.1)
    ax3.axvline(
        fit_res["lam"],
        color="#DC2626",
        linestyle="--",
        linewidth=1.5,
        label=f"λ* = {fit_res['lam']:.3f}",
    )
    ax3.scatter([fit_res["lam"]], [fit_res["rmse"] * 1e4], color="#DC2626", s=45, zorder=5)
    ax3.set_title(
        "剖面最小二乘 RMSE(λ)" if use_zh_labels else "Profile Least-Squares RMSE(λ)",
        fontsize=10.5,
        fontweight="bold",
    )
    ax3.set_xlabel("衰减参数 λ" if use_zh_labels else "Decay Parameter λ")
    ax3.set_ylabel("RMSE (bps)")
    ax3.grid(True, linestyle=":", alpha=0.55)
    ax3.legend(frameon=True, fontsize=8.5)

    fig.tight_layout()
    return fig


# =============================================================================
# 4. Pure-Markdown Table Helper (Zero pandas Dependency)
# =============================================================================

def render_markdown_table(headers, rows, alignments=None):
    """Render a Markdown table without pandas."""
    if alignments is None:
        alignments = ["left"] * len(headers)

    align_tokens = []
    for align in alignments:
        if align == "right":
            align_tokens.append("---:")
        elif align == "center":
            align_tokens.append(":---:")
        else:
            align_tokens.append(":---")

    lines = [
        "| " + " | ".join(str(h) for h in headers) + " |",
        "| " + " | ".join(align_tokens) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(cell) for cell in row) + " |")

    st.markdown("\n".join(lines))


# =============================================================================
# 5. Session State Initialization & Preset Callbacks
# =============================================================================

def init_session_state():
    """Initialize all persistent widget state with sensible defaults."""
    defaults = {
        "lang": "en",
        "inp_lam_mode": "auto",
        "inp_lam_min": 0.05,
        "inp_lam_max": 3.00,
        "inp_lam_fixed": 0.60,
        "inp_verif_noise_bps": SYNTHETIC_NOISE_BPS,
        "active_preset": "normal",
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val

    if "tenors_initialized" not in st.session_state:
        for idx, (mat, y_pct) in enumerate(zip(STANDARD_TENORS, PRESET_YIELDS_PCT["normal"], strict=True)):
            st.session_state[f"tenor_t_{idx}"] = float(mat)
            st.session_state[f"tenor_y_{idx}"] = float(y_pct)
        st.session_state["tenors_initialized"] = True


def cb_apply_preset(preset_key):
    """Populate editable maturities and yields from a named market curve preset."""
    if preset_key == "synthetic":
        _, _, noisy_dec, _ = generate_synthetic_yields(
            tenors=STANDARD_TENORS,
            true_params=SYNTHETIC_TRUE_PARAMS,
            noise_bps=SYNTHETIC_NOISE_BPS,
            seed=SYNTHETIC_SEED,
        )
        yields_pct = [round(float(val) * 100.0, 4) for val in noisy_dec]
    else:
        yields_pct = PRESET_YIELDS_PCT[preset_key]

    for idx, (mat, y_pct) in enumerate(zip(STANDARD_TENORS, yields_pct, strict=True)):
        st.session_state[f"tenor_t_{idx}"] = float(mat)
        st.session_state[f"tenor_y_{idx}"] = float(y_pct)
    st.session_state["active_preset"] = preset_key


# =============================================================================
# 6. Main Streamlit Application
# =============================================================================

def main():
    st.set_page_config(
        page_title="#07 · Yield Curve Fitting",
        page_icon="📉",
        layout="wide",
    )
    init_session_state()

    header_col, lang_col = st.columns([4.2, 1.3])
    with lang_col:
        st.radio(
            TEXT[st.session_state["lang"]]["lang_label"],
            options=["en", "zh"],
            format_func=lambda x: "English" if x == "en" else "中文",
            horizontal=True,
            key="lang",
        )

    lang = st.session_state["lang"]
    t = TEXT[lang]
    use_zh_plot = configure_matplotlib_fonts(lang)

    with header_col:
        st.title(t["title"])
        st.caption(t["subtitle"])

    with st.expander(t["intro_expander"], expanded=False):
        st.markdown(t["intro_body"])

    # -------------------------------------------------------------------------
    # Sidebar Controls
    # -------------------------------------------------------------------------
    with st.sidebar:
        st.header(t["sidebar_header"])

        st.markdown(f"**{t['presets_label']}**")
        st.button(t["preset_normal"], on_click=cb_apply_preset, args=("normal",))
        st.button(t["preset_inverted"], on_click=cb_apply_preset, args=("inverted",))
        st.button(t["preset_humped"], on_click=cb_apply_preset, args=("humped",))
        st.button(t["preset_flat"], on_click=cb_apply_preset, args=("flat",))
        st.button(t["preset_synth"], on_click=cb_apply_preset, args=("synthetic",))

        st.divider()

        st.radio(
            t["lam_mode_label"],
            options=["auto", "fixed"],
            format_func=lambda m: t["lam_auto"] if m == "auto" else t["lam_fixed"],
            key="inp_lam_mode",
        )

        if st.session_state["inp_lam_mode"] == "auto":
            st.markdown(f"**{t['lam_bounds_label']}**")
            st.number_input(
                t["lam_min"],
                min_value=0.01,
                max_value=5.00,
                step=0.05,
                format="%.2f",
                key="inp_lam_min",
            )
            st.number_input(
                t["lam_max"],
                min_value=0.10,
                max_value=10.00,
                step=0.10,
                format="%.2f",
                key="inp_lam_max",
            )
        else:
            st.slider(
                t["lam_fixed_slider"],
                min_value=0.05,
                max_value=3.00,
                step=0.05,
                key="inp_lam_fixed",
            )

        st.divider()
        st.slider(
            t["verif_noise_slider"],
            min_value=0.0,
            max_value=10.0,
            step=0.5,
            key="inp_verif_noise_bps",
        )

    lam_mode = st.session_state["inp_lam_mode"]
    lam_min = float(st.session_state["inp_lam_min"])
    lam_max = float(st.session_state["inp_lam_max"])
    lam_fixed = float(st.session_state["inp_lam_fixed"])
    verif_noise_bps = float(st.session_state["inp_verif_noise_bps"])

    # -------------------------------------------------------------------------
    # Section 1: Editable Market Yields at Standard Tenors
    # -------------------------------------------------------------------------
    st.header(t["sec1_header"])
    st.caption(t["input_help"])

    if st.session_state.get("active_preset") == "synthetic":
        st.info(t["synth_preset_note"])

    left_panel, right_panel = st.columns(2)
    raw_tenors = []
    raw_yields_pct = []

    for panel_idx, panel in enumerate((left_panel, right_panel)):
        start_i = panel_idx * 5
        end_i = start_i + 5
        with panel:
            hdr = st.columns([0.65, 1.2, 1.3])
            hdr[0].markdown(f"**{t['col_tenor_lbl']}**")
            hdr[1].markdown(f"**{t['col_mat']}**")
            hdr[2].markdown(f"**{t['col_yield']}**")

            for idx in range(start_i, end_i):
                row_cols = st.columns([0.65, 1.2, 1.3])
                row_cols[0].markdown(f"**{STANDARD_TENOR_LABELS[idx]}**")
                t_val = row_cols[1].number_input(
                    f"T_{idx}",
                    min_value=0.01,
                    max_value=100.0,
                    step=0.25,
                    format="%.2f",
                    key=f"tenor_t_{idx}",
                    label_visibility="collapsed",
                )
                y_val = row_cols[2].number_input(
                    f"Y_{idx}",
                    min_value=-10.0,
                    max_value=50.0,
                    step=0.05,
                    format="%.4f",
                    key=f"tenor_y_{idx}",
                    label_visibility="collapsed",
                )
                raw_tenors.append(float(t_val))
                raw_yields_pct.append(float(y_val))

    # Friendly Input Validation
    if lam_mode == "auto" and (lam_min <= 0.0 or lam_min >= lam_max):
        st.error(t["err_lam_range"])
        return

    # Sort by maturity for clean plots and tables; count distinct positive tenors
    paired = sorted(
        [(m, y, STANDARD_TENOR_LABELS[i]) for i, (m, y) in enumerate(zip(raw_tenors, raw_yields_pct, strict=True))],
        key=lambda item: item[0],
    )
    distinct_positive = {round(m, 6) for m, _, _ in paired if m > 0.0}
    min_req = 4 if lam_mode == "auto" else 3
    if len(distinct_positive) < min_req:
        st.error(t["err_min_points"].format(req=min_req))
        return

    tenors_arr = np.array([item[0] for item in paired], dtype=np.float64)
    yields_pct_arr = np.array([item[1] for item in paired], dtype=np.float64)
    yields_dec_arr = yields_pct_arr / 100.0
    sorted_labels = [item[2] for item in paired]

    if np.any(yields_pct_arr < 0.0) or np.any(yields_pct_arr > 25.0):
        st.warning(t["warn_extreme_yield"])

    # Fit Nelson-Siegel curve via pure NumPy least squares
    fit_res = fit_nelson_siegel(
        tenors_arr,
        yields_dec_arr,
        lam_min=lam_min if lam_mode == "auto" else 0.05,
        lam_max=lam_max if lam_mode == "auto" else 3.00,
        fixed_lam=None if lam_mode == "auto" else lam_fixed,
    )

    st.divider()

    # -------------------------------------------------------------------------
    # Section 2: Fitted Parameters & Diagnostics
    # -------------------------------------------------------------------------
    st.header(t["sec2_header"])

    short_rate_pct = (fit_res["beta0"] + fit_res["beta1"]) * 100.0
    t_peak = 1.793282 / fit_res["lam"]

    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric(t["metric_b0"], f"{fit_res['beta0'] * 100.0:.4f}%")
    c2.metric(t["metric_b1"], f"{fit_res['beta1'] * 100.0:.4f}%")
    c3.metric(t["metric_b2"], f"{fit_res['beta2'] * 100.0:.4f}%")
    c4.metric(t["metric_lam"], f"{fit_res['lam']:.4f}")
    c5.metric(t["metric_short"], f"{short_rate_pct:.4f}%")
    c6.metric(t["metric_rmse"], f"{fit_res['rmse'] * 1e4:.2f}")

    st.caption(
        t["hump_caption"].format(
            t_peak=t_peak,
            r2=fit_res["r_squared"],
            mae_bps=fit_res["mae"] * 1e4,
            max_bps=fit_res["max_abs_err"] * 1e4,
        )
    )

    st.divider()

    # -------------------------------------------------------------------------
    # Section 3: Fitted Yield Curve, Implied Forward Curve & Discount Factors
    # -------------------------------------------------------------------------
    st.header(t["sec3_header"])
    st.markdown(t["sec3_note"])

    fig_main = plot_curves_and_discounts(tenors_arr, yields_dec_arr, fit_res, use_zh_plot)
    st.pyplot(fig_main)
    plt.close(fig_main)

    with st.expander(t["extra_charts_expander"], expanded=True):
        st.caption(t["extra_charts_caption"])
        fig_diag = plot_residuals_and_loadings(tenors_arr, fit_res, use_zh_plot)
        st.pyplot(fig_diag)
        plt.close(fig_diag)

    if lang == "zh" and not use_zh_plot:
        st.caption(t["cjk_font_fallback_note"])

    st.divider()

    # -------------------------------------------------------------------------
    # Section 4: Verification Panel (Residuals, Seed-42 Recovery, Monotonicity)
    # -------------------------------------------------------------------------
    st.header(t["sec4_header"])
    st.markdown(t["verif_intro"])

    # Round 4 uniform summary panel: slot reserved at the top of this section,
    # filled at the end once every detailed check below has been computed.
    verification_panel_slot = st.empty()

    # --- Check 1: Refit Residuals ---
    st.subheader(t["check1_title"])
    st.caption(t["check1_desc"])

    obs_dfs = np.exp(-yields_dec_arr * tenors_arr)
    fit_dfs = nelson_siegel_discount(
        tenors_arr, fit_res["beta0"], fit_res["beta1"], fit_res["beta2"], fit_res["lam"]
    )
    fit_fwds = nelson_siegel_forward(
        tenors_arr, fit_res["beta0"], fit_res["beta1"], fit_res["beta2"], fit_res["lam"]
    )

    res_table_rows = []
    for idx in range(len(tenors_arr)):
        res_pct = fit_res["residuals"][idx] * 100.0
        res_bps = fit_res["residuals"][idx] * 1e4
        res_table_rows.append(
            [
                sorted_labels[idx],
                f"{tenors_arr[idx]:.2f}",
                f"{yields_pct_arr[idx]:.4f}",
                f"{fit_res['fitted'][idx] * 100.0:.4f}",
                f"{res_pct:+.4f}",
                f"{res_bps:+.2f}",
                f"{fit_fwds[idx] * 100.0:.4f}",
                f"{obs_dfs[idx]:.6f}",
                f"{fit_dfs[idx]:.6f}",
            ]
        )

    render_markdown_table(
        [
            t["tbl_tenor"],
            t["tbl_mat"],
            t["tbl_obs_y"],
            t["tbl_fit_y"],
            t["tbl_res_pct"],
            t["tbl_res_bps"],
            t["tbl_fwd"],
            t["tbl_obs_df"],
            t["tbl_fit_df"],
        ],
        res_table_rows,
        alignments=["center", "right", "right", "right", "right", "right", "right", "right", "right"],
    )

    summary_rows = [
        [t["lbl_rmse"], f"{fit_res['rmse'] * 100.0:.5f}% ({fit_res['rmse'] * 1e4:.2f} bps)"],
        [t["lbl_mae"], f"{fit_res['mae'] * 100.0:.5f}% ({fit_res['mae'] * 1e4:.2f} bps)"],
        [t["lbl_max_res"], f"{fit_res['max_abs_err'] * 100.0:.5f}% ({fit_res['max_abs_err'] * 1e4:.2f} bps)"],
        [t["lbl_r2"], f"{fit_res['r_squared']:.6f}"],
    ]
    render_markdown_table(
        [t["summary_metric"], t["summary_val"]],
        summary_rows,
        alignments=["left", "right"],
    )

    # --- Check 2: Parameter Recovery from Synthetic Yields (Seed = 42) ---
    st.subheader(t["check2_title"])
    st.caption(t["check2_desc"].format(noise_bps=verif_noise_bps))

    synth_t, synth_clean, synth_noisy, synth_noise = generate_synthetic_yields(
        tenors=STANDARD_TENORS,
        true_params=SYNTHETIC_TRUE_PARAMS,
        noise_bps=verif_noise_bps,
        seed=SYNTHETIC_SEED,
    )
    fit_synth_noisy = fit_nelson_siegel(synth_t, synth_noisy, lam_min=0.05, lam_max=3.0)
    fit_synth_clean = fit_nelson_siegel(synth_t, synth_clean, lam_min=0.05, lam_max=3.0)

    # Tolerance scales cleanly with injected noise level while strictly testing exact noiseless recovery
    noise_scale = max(1.0, verif_noise_bps / 2.0)
    param_specs = [
        ("β₀ (Level)", "beta0", True, 0.0020 * noise_scale, 1e-6),
        ("β₁ (Slope)", "beta1", True, 0.0030 * noise_scale, 1e-6),
        ("β₂ (Curvature)", "beta2", True, 0.0045 * noise_scale, 1e-6),
        ("λ (Decay)", "lam", False, 0.1500 * noise_scale, 1e-5),
    ]

    rec_rows = []
    for disp_name, key, is_pct, noisy_tol, clean_tol in param_specs:
        true_v = SYNTHETIC_TRUE_PARAMS[key]
        rec_n = fit_synth_noisy[key]
        rec_c = fit_synth_clean[key]
        err_n = abs(rec_n - true_v)
        err_c = abs(rec_c - true_v)
        passed = (err_n <= noisy_tol) and (err_c <= clean_tol)

        if is_pct:
            true_str = f"{true_v * 100.0:.4f}%"
            rec_n_str = f"{rec_n * 100.0:.4f}%"
            err_n_str = f"{err_n * 1e4:.2f} bps"
            rec_c_str = f"{rec_c * 100.0:.6f}%"
            err_c_str = f"{err_c * 1e4:.2e} bps"
        else:
            true_str = f"{true_v:.4f}"
            rec_n_str = f"{rec_n:.4f}"
            err_n_str = f"{err_n:.4f}"
            rec_c_str = f"{rec_c:.6f}"
            err_c_str = f"{err_c:.2e}"

        rec_rows.append(
            [
                disp_name,
                true_str,
                rec_n_str,
                err_n_str,
                rec_c_str,
                err_c_str,
                t["badge_pass"] if passed else t["badge_fail"],
            ]
        )

    render_markdown_table(
        [
            t["col_param"],
            t["col_true"],
            t["col_rec_noisy"],
            t["col_err_noisy"],
            t["col_rec_clean"],
            t["col_err_clean"],
            t["col_status"],
        ],
        rec_rows,
        alignments=["left", "right", "right", "right", "right", "right", "center"],
    )

    true_noise_rmse_bps = float(np.sqrt(np.mean(synth_noise ** 2))) * 1e4
    st.info(
        t["synth_rmse_note"].format(
            noise_bps=verif_noise_bps,
            true_noise_bps=true_noise_rmse_bps,
            fit_rmse_bps=fit_synth_noisy["rmse"] * 1e4,
            clean_rmse_bps=fit_synth_clean["rmse"] * 1e4,
        )
    )

    # --- Check 3: Discount-Factor Monotonicity Check ---
    t_check_max = max(30.0, float(np.max(tenors_arr)))
    st.subheader(t["check3_title"])
    st.caption(t["check3_desc"].format(t_max=t_check_max))

    mono = check_discount_monotonicity(
        fit_res["beta0"],
        fit_res["beta1"],
        fit_res["beta2"],
        fit_res["lam"],
        t_max=t_check_max,
        num_points=600,
    )

    tenor_df_diffs = np.diff(fit_dfs)
    tenor_violations = int(np.sum(tenor_df_diffs > 1e-12))
    tenor_max_inc = float(np.max(tenor_df_diffs)) if len(tenor_df_diffs) > 0 else 0.0
    p0_err = abs(mono["df_at_zero"] - 1.0)

    c3_rows = [
        [
            t["lbl_c3_p0"],
            "1.00000000",
            f"{mono['df_at_zero']:.8f}",
            f"{p0_err:.2e}",
            t["badge_pass"] if p0_err < 1e-12 else t["badge_fail"],
        ],
        [
            t["lbl_c3_mono"],
            "ΔP(t) <= 0 everywhere",
            f"max ΔP = {mono['max_step_increase']:+.2e}",
            (
                t["mono_ok_msg"]
                if mono["num_violations"] == 0
                else t["mono_fail_msg"].format(
                    n=mono["num_violations"], max_inc=mono["max_step_increase"]
                )
            ),
            t["badge_pass"] if mono["num_violations"] == 0 else t["badge_fail"],
        ],
        [
            t["lbl_c3_tenors"],
            "P(t_{i+1}) <= P(t_i)",
            f"{fit_dfs[0]:.4f} -> {fit_dfs[-1]:.4f}",
            (
                t["mono_ok_msg"]
                if tenor_violations == 0
                else t["mono_fail_msg"].format(n=tenor_violations, max_inc=tenor_max_inc)
            ),
            t["badge_pass"] if tenor_violations == 0 else t["badge_fail"],
        ],
        [
            t["lbl_c3_fwd"],
            ">= 0.0000%",
            f"{mono['min_fwd'] * 100.0:.4f}% (at t={mono['min_fwd_t']:.2f} yr)",
            f"{mono['min_fwd'] * 100.0:+.4f}%",
            t["badge_pass"] if mono["min_fwd"] >= -1e-10 else t["badge_fail"],
        ],
        [
            t["lbl_c3_pos"],
            "0 < P(t) <= 1",
            f"[{mono['min_df']:.6f}, {mono['max_df']:.6f}]",
            f"min P(t) = {mono['min_df']:.6f}",
            t["badge_pass"] if (mono["min_df"] > 0.0 and mono["max_df"] <= 1.0 + 1e-12) else t["badge_fail"],
        ],
    ]

    render_markdown_table(
        [t["verif_metric"], t["verif_ref"], t["verif_computed"], t["verif_error"], t["verif_status"]],
        c3_rows,
        alignments=["left", "right", "right", "right", "center"],
    )


    # --- Round 4 uniform summary panel (rendered in the slot at the top) ---
    max_clean_param_err = max(
        abs(fit_synth_clean[key] - SYNTHETIC_TRUE_PARAMS[key])
        for _disp_name, key, _is_pct, _noisy_tol, _clean_tol in param_specs
    )
    recovery_ok = all(
        abs(fit_synth_noisy[key] - SYNTHETIC_TRUE_PARAMS[key]) <= noisy_tol
        and abs(fit_synth_clean[key] - SYNTHETIC_TRUE_PARAMS[key]) <= clean_tol
        for _disp_name, key, _is_pct, noisy_tol, clean_tol in param_specs
    )
    with verification_panel_slot.container():
        render_verification_panel(
            [
                VerificationCheck(
                    name_en="Yield curve refit residuals",
                    name_zh="收益率曲线拟合残差检验",
                    passed=bool(fit_res["max_abs_err"] <= 0.0025),
                    detail_en="max |residual| across input tenors (25 bps panel threshold)",
                    detail_zh="各输入期限最大绝对残差（面板阈值 25 bps）",
                    expected=0.0,
                    actual=float(fit_res["max_abs_err"]),
                    tolerance=0.0025,
                ),
                VerificationCheck(
                    name_en="Noiseless Nelson–Siegel parameter recovery",
                    name_zh="无噪声 Nelson–Siegel 参数还原",
                    passed=bool(recovery_ok),
                    detail_en="all 4 parameters, noiseless and seed-42 noisy refits",
                    detail_zh="全部 4 个参数，无噪声与 seed-42 含噪重拟合",
                    expected=0.0,
                    actual=float(max_clean_param_err),
                    tolerance="clean 1e-6 (beta) / 1e-5 (lambda), noisy per-parameter",
                ),
                VerificationCheck(
                    name_en="Discount-factor monotonicity",
                    name_zh="折现因子单调递减性",
                    passed=bool(
                        p0_err < 1e-12
                        and mono["num_violations"] == 0
                        and tenor_violations == 0
                        and mono["min_fwd"] >= -1e-10
                        and mono["min_df"] > 0.0
                        and mono["max_df"] <= 1.0 + 1e-12
                    ),
                    detail_en="600-point grid and input tenors, P(0)=1, forwards >= 0",
                    detail_zh="600 点网格与输入期限，P(0)=1，远期利率非负",
                    expected="monotone decreasing",
                    actual=f"max dP={mono['max_step_increase']:+.2e}",
                    tolerance="dP <= 0",
                ),
            ],
            lang=lang,
            show_heading=False,
        )


if __name__ == "__main__":
    run_with_state_persistence(main, "lab07", PERSISTED_PARAMS)
