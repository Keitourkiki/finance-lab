import sys
from pathlib import Path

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
    'flab::w::lab04::lang': "English",
    'face': NO_DEFAULT,
    'coupon_pct': NO_DEFAULT,
    'maturity': NO_DEFAULT,
    'ytm_pct': NO_DEFAULT,
    'freq': NO_DEFAULT,
    'shock_bps': NO_DEFAULT,
    'target_price': NO_DEFAULT,
    'yc_*': NO_DEFAULT,
}

# ---------------------------------------------------------------------------
# Page Configuration (must be the first Streamlit call)
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Bond Pricing & Yield Lab | 债券定价与收益率实验室",
    page_icon="🏛️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
YC_TENORS = np.array([1.0, 2.0, 5.0, 10.0, 30.0], dtype=np.float64)
DEFAULT_YC_YIELDS_PCT = [3.60, 3.85, 4.15, 4.50, 4.85]
STRESS_SEED = 42
STRESS_NUM_TRIALS = 200


# ---------------------------------------------------------------------------
# Core Bond Pricing, Closed-Form Checks, Bisection YTM & Risk Metrics
# ---------------------------------------------------------------------------
def bond_cash_flows(face, coupon_rate, maturity_years, freq):
    """
    Generate payment times (years) and cash flow amounts for a fixed-rate bond.
    maturity_years is an integer so N = maturity_years * freq is an exact integer.
    """
    n_periods = int(round(maturity_years * freq))
    periods = np.arange(1, n_periods + 1, dtype=np.float64)
    times = periods / float(freq)
    coupon_pmt = face * (coupon_rate / float(freq))
    cfs = np.full(n_periods, coupon_pmt, dtype=np.float64)
    cfs[-1] += face
    return periods, times, cfs


def bond_price(face, coupon_rate, maturity_years, ytm, freq):
    """Exact bond present value from periodic yield-to-maturity via cash-flow DCF."""
    periods, _, cfs = bond_cash_flows(face, coupon_rate, maturity_years, freq)
    r_per = ytm / float(freq)
    if r_per <= -1.0:
        raise ValueError("Periodic yield ytm/freq must be strictly greater than -1.")
    discounts = (1.0 + r_per) ** (-periods)
    return float(np.sum(cfs * discounts))


def bond_price_annuity(face, coupon_rate, maturity_years, ytm, freq):
    """Closed-form geometric-series (annuity + lump sum) bond price formula."""
    n_periods = int(round(maturity_years * freq))
    c_pmt = face * (coupon_rate / float(freq))
    r_per = ytm / float(freq)
    if abs(r_per) < 1e-12:
        return float(n_periods * c_pmt + face)
    df_n = (1.0 + r_per) ** (-n_periods)
    pv_coupons = c_pmt * (1.0 - df_n) / r_per
    pv_face = face * df_n
    return float(pv_coupons + pv_face)


def bond_risk_metrics(face, coupon_rate, maturity_years, ytm, freq):
    """
    Closed-form price, Macaulay Duration, Modified Duration, DV01, and Convexity
    for a fixed-rate bond with periodic compounding frequency `freq`.
    """
    periods, times, cfs = bond_cash_flows(face, coupon_rate, maturity_years, freq)
    r_per = ytm / float(freq)
    discounts = (1.0 + r_per) ** (-periods)
    pvs = cfs * discounts
    price = float(np.sum(pvs))

    mac_dur = float(np.sum(times * pvs) / price)
    mod_dur = mac_dur / (1.0 + r_per)
    dv01 = mod_dur * price * 1e-4

    # Exact second derivative wrt nominal yield y: d^2P/dy^2 / P
    conv_weights = times * (times + 1.0 / float(freq))
    convexity = float(np.sum(conv_weights * pvs) / (price * (1.0 + r_per) ** 2))

    return {
        "periods": periods,
        "times": times,
        "cfs": cfs,
        "pvs": pvs,
        "price": price,
        "mac_dur": mac_dur,
        "mod_dur": mod_dur,
        "dv01": dv01,
        "convexity": convexity,
    }


def bond_risk_finite_diff(face, coupon_rate, maturity_years, ytm, freq, h=1e-5):
    """
    Central finite-difference verification of Modified Duration and Convexity
    using only the pricing function `bond_price`.
    """
    p0 = bond_price(face, coupon_rate, maturity_years, ytm, freq)
    p_up = bond_price(face, coupon_rate, maturity_years, ytm + h, freq)
    p_dn = bond_price(face, coupon_rate, maturity_years, ytm - h, freq)

    mod_dur_fd = -((p_up - p_dn) / (2.0 * h)) / p0
    conv_fd = ((p_up - 2.0 * p0 + p_dn) / (h * h)) / p0
    dv01_exact_1bp = (
        bond_price(face, coupon_rate, maturity_years, ytm - 0.5e-4, freq)
        - bond_price(face, coupon_rate, maturity_years, ytm + 0.5e-4, freq)
    )
    return {
        "mod_dur_fd": mod_dur_fd,
        "conv_fd": conv_fd,
        "dv01_1bp_bump": dv01_exact_1bp,
        "h": h,
    }


def ytm_from_price_bisection(
    target_price,
    face,
    coupon_rate,
    maturity_years,
    freq,
    tol_y=1e-13,
    max_iter=120,
):
    """
    Solve Yield-to-Maturity (YTM) from a given bond price using pure bisection.
    Since P(y) is strictly monotonically decreasing for y > -freq, bisection is
    guaranteed to converge whenever target_price lies inside [P(y_hi), P(y_lo)].
    Returns (ytm_est, iterations, trace_list, converged).
    """
    if target_price <= 0.0:
        raise ValueError("Target bond price must be strictly positive.")

    y_lo = -0.25
    y_hi = 0.50

    # Expand lower bound toward -freq if target_price is very high
    while bond_price(face, coupon_rate, maturity_years, y_lo, freq) < target_price:
        y_lo = 0.5 * (y_lo - float(freq))
        if y_lo < -0.999 * float(freq):
            break

    # Expand upper bound if target_price is very low
    while bond_price(face, coupon_rate, maturity_years, y_hi, freq) > target_price:
        y_hi *= 2.0
        if y_hi > 16.0:
            break

    p_lo = bond_price(face, coupon_rate, maturity_years, y_lo, freq)
    p_hi = bond_price(face, coupon_rate, maturity_years, y_hi, freq)
    if not (p_hi <= target_price <= p_lo):
        return float("nan"), 0, [], False

    trace = []
    y_mid = 0.5 * (y_lo + y_hi)
    converged = False

    for it in range(1, max_iter + 1):
        y_mid = 0.5 * (y_lo + y_hi)
        p_mid = bond_price(face, coupon_rate, maturity_years, y_mid, freq)
        err = p_mid - target_price
        width = y_hi - y_lo

        trace.append(
            {
                "iter": it,
                "y_lo": y_lo,
                "y_hi": y_hi,
                "y_mid": y_mid,
                "p_mid": p_mid,
                "p_err": err,
                "width": width,
            }
        )

        if abs(err) <= 1e-12 * max(1.0, face) and width <= 1e-11:
            converged = True
            break
        if width <= tol_y:
            converged = True
            break

        # P(y) decreases as y increases
        if p_mid > target_price:
            y_lo = y_mid
        else:
            y_hi = y_mid

    return float(y_mid), len(trace), trace, converged


def linear_interp_yield(t_query, tenors, yields):
    """
    Explicit piecewise-linear yield curve interpolation on sorted benchmark knots.
    Supports both scalar floats and NumPy arrays.
    """
    t_arr = np.asarray(t_query, dtype=np.float64)
    res = np.interp(t_arr, tenors, yields)
    return float(res) if np.ndim(t_query) == 0 else res


def rate_shock_comparison(face, coupon_rate, maturity_years, ytm, freq, shock_bps):
    """
    Compare exact full repricing against 1st-order Duration and
    2nd-order Duration + Convexity approximations for a yield shock (in bps).
    """
    dy = shock_bps / 10_000.0
    m = bond_risk_metrics(face, coupon_rate, maturity_years, ytm, freq)
    p0 = m["price"]
    p_exact = bond_price(face, coupon_rate, maturity_years, ytm + dy, freq)
    dp_exact = p_exact - p0

    dp_dur = -m["mod_dur"] * p0 * dy
    dp_conv_term = 0.5 * m["convexity"] * p0 * (dy * dy)
    dp_dur_conv = dp_dur + dp_conv_term

    p_dur = p0 + dp_dur
    p_dur_conv = p0 + dp_dur_conv

    err_dur = dp_dur - dp_exact
    err_dur_conv = dp_dur_conv - dp_exact

    return {
        "dy": dy,
        "p0": p0,
        "p_exact": p_exact,
        "dp_exact": dp_exact,
        "p_dur": p_dur,
        "dp_dur": dp_dur,
        "dp_conv_term": dp_conv_term,
        "p_dur_conv": p_dur_conv,
        "dp_dur_conv": dp_dur_conv,
        "err_dur": err_dur,
        "err_dur_conv": err_dur_conv,
    }


@st.cache_data(show_spinner=False)
def run_seeded_stress_verification(face, coupon_rate, maturity_years, ytm, freq, seed=STRESS_SEED, n_trials=STRESS_NUM_TRIALS):
    """
    Seed-fixed stress verification across N random yield levels and rate shocks:
      1) Checks Price -> Bisection YTM -> Price round-trip max error.
      2) Checks that 2nd-order Duration+Convexity improves over 1st-order Duration.
    Fully reproducible for a fixed seed.
    """
    rng = np.random.default_rng(int(seed))
    y_samples = rng.uniform(0.005, 0.14, size=n_trials)

    max_rt_price_err = 0.0
    max_rt_yield_err = 0.0
    max_iters = 0

    for y_s in y_samples:
        p_s = bond_price(face, coupon_rate, maturity_years, float(y_s), freq)
        y_rec, iters, _, _ = ytm_from_price_bisection(p_s, face, coupon_rate, maturity_years, freq)
        p_rec = bond_price(face, coupon_rate, maturity_years, y_rec, freq)
        max_rt_price_err = max(max_rt_price_err, abs(p_rec - p_s))
        max_rt_yield_err = max(max_rt_yield_err, abs(y_rec - float(y_s)))
        max_iters = max(max_iters, iters)

    # Random rate shocks in [-250 bps, +250 bps] around current YTM
    shock_bps = rng.uniform(-250.0, 250.0, size=n_trials)
    dur_abs_errs = []
    dc_abs_errs = []
    dc_better_count = 0

    for sb in shock_bps:
        # Ensure shocked yield stays comfortably above -freq
        if ytm + sb / 10_000.0 <= -0.5 * float(freq):
            continue
        res = rate_shock_comparison(face, coupon_rate, maturity_years, ytm, freq, float(sb))
        e1 = abs(res["err_dur"])
        e2 = abs(res["err_dur_conv"])
        dur_abs_errs.append(e1)
        dc_abs_errs.append(e2)
        if e2 <= e1 + 1e-12:
            dc_better_count += 1

    return {
        "n_trials": n_trials,
        "seed": seed,
        "max_rt_price_err": max_rt_price_err,
        "max_rt_yield_err": max_rt_yield_err,
        "max_iters": max_iters,
        "mean_dur_err": float(np.mean(dur_abs_errs)),
        "mean_dc_err": float(np.mean(dc_abs_errs)),
        "max_dur_err": float(np.max(dur_abs_errs)),
        "max_dc_err": float(np.max(dc_abs_errs)),
        "dc_win_rate": dc_better_count / max(1, len(dur_abs_errs)),
    }


# ---------------------------------------------------------------------------
# Matplotlib CJK Font Detection (graceful fallback if no CJK font installed)
# ---------------------------------------------------------------------------
@st.cache_resource
def detect_cjk_font():
    preferred = [
        "PingFang SC",
        "Hiragino Sans GB",
        "Heiti SC",
        "Microsoft YaHei",
        "SimHei",
        "Noto Sans CJK SC",
        "Noto Sans CJK JP",
        "WenQuanYi Micro Hei",
        "Source Han Sans SC",
        "Arial Unicode MS",
    ]
    available = {f.name for f in fm.fontManager.ttflist}
    for font_name in preferred:
        if font_name in available:
            return font_name
    return None


def configure_matplotlib(lang):
    cjk_font = detect_cjk_font()
    plt.rcParams["axes.unicode_minus"] = False
    if lang == "zh" and cjk_font:
        plt.rcParams["font.sans-serif"] = [cjk_font, "DejaVu Sans"]
        return True
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
    return False


# ---------------------------------------------------------------------------
# Bilingual Text Dictionary (English & Simplified Chinese)
# ---------------------------------------------------------------------------
TEXT = {
    "en": {
        "title": "#04 · Bond Pricing & Yield",
        "subtitle": (
            "Interactive fixed-income learning lab: compute bond prices from yield, invert "
            "yield from price via bisection, visualize Duration & Convexity against exact "
            "rate-shock repricing, interpolate a live yield curve, and verify every calculation."
        ),
        "sidebar_header": "Bond Parameters",
        "presets_label": "Quick Bond Scenarios",
        "preset_par": "10Y Par Bond",
        "preset_disc": "10Y Discount",
        "preset_zero": "10Y Zero-Coupon",
        "preset_long": "30Y Long Bond",
        "face_label": "Face / Par Value F ($)",
        "coupon_label": "Annual Coupon Rate c (%)",
        "maturity_label": "Time to Maturity T (years)",
        "ytm_label": "Yield to Maturity y (%)",
        "freq_label": "Compounding Frequency (m)",
        "freq_1": "Annual (1/yr)",
        "freq_2": "Semi-Annual (2/yr)",
        "freq_4": "Quarterly (4/yr)",
        "shock_sidebar_header": "Rate Shock Scenario",
        "shock_label": "Parallel Yield Shock Δy (bps)",
        "sync_yc_btn": "Sync Bond YTM to Yield Curve ({y:.2f}%)",
        "status_par": "Trading at Par",
        "status_prem": "Trading at Premium",
        "status_disc": "Trading at Discount",
        "verif_badge_pass": (
            "Verified: Price → Bisection YTM → Price Round-Trip Error = ${err:.2e} "
            "({iters} bisection steps) | Annuity Match = ${ann:.2e} (PASS)"
        ),
        "verif_badge_warn": (
            "Check Precision: Round-Trip Error = ${err:.2e} ({iters} steps)"
        ),
        "kpi_price": "Bond Price (P)",
        "kpi_ytm": "Yield to Maturity (y)",
        "kpi_mac": "Macaulay Duration",
        "kpi_mod": "Modified Duration",
        "kpi_conv": "Convexity",
        "kpi_dv01": "DV01 (per 1 bp)",
        "kpi_rt_err": "P → y → P Round-Trip Err",
        "kpi_yc_spread": "Spread vs. Yield Curve",
        "tab_pricing": "Pricing & Bisection YTM",
        "tab_dur": "Duration, Convexity & Shocks",
        "tab_yc": "Yield Curve & Interpolation",
        "tab_verify": "Verification Panel",
        "pricing_intro": (
            "A bond's price equals the sum of all future coupon and principal cash flows "
            "discounted at its yield to maturity (YTM). Below, compare each period's "
            "nominal cash flow against its present value — Macaulay Duration is literally "
            "the horizontal balance point (center of mass) of the discounted blue bars."
        ),
        "bisect_header": "Interactive Yield-from-Price Solver (Bisection Method)",
        "bisect_intro": (
            "Enter any market price below to solve for the implied Yield to Maturity using "
            "pure bisection (no derivatives required). Because bond price strictly decreases "
            "as yield rises, halving the bracket guarantees convergence to machine precision."
        ),
        "target_price_label": "Target Market Price ($)",
        "bisect_ytm_out": "Solved YTM (Bisection)",
        "bisect_reprice_out": "Repriced P(ŷ)",
        "bisect_rt_out": "Round-Trip |P(ŷ) − P_target|",
        "bisect_iters_out": "Bisection Iterations",
        "bisect_trace_caption": "Selected bisection iterations showing the bracket [y_low, y_high] halving every step:",
        "dur_intro": (
            "Modified Duration draws a straight tangent line to the Price-Yield curve at your "
            "current YTM. Because the true bond price curve bends upward (positive Convexity), "
            "the straight-line Duration approximation always understates gains when yields fall "
            "and overstates losses when yields rise."
        ),
        "shock_header": "Rate Shock Comparison: Full Repricing vs. Duration & Convexity",
        "shock_live_header": "Plain-Language Reading (With Your Current Shock)",
        "shock_live_body": (
            "For a **{shock:+d} bps ({dy:+.2%})** shift in yield from **{y0:.2%}** to **{y1:.2%}**:\n"
            "- **Exact Full Repricing**: Price moves from **${p0:,.2f}** to **${p_ex:,.2f}** "
            "(exact change = **${dp_ex:+,.2f}**, or **{pct_ex:+.2%}**).\n"
            "- **1st-Order Duration Only**: Predicts **${dp_dur:+,.2f}** — an error of **${err_dur:+,.2f}** "
            "because it ignores the curvature of the price-yield relationship.\n"
            "- **2nd-Order Duration + Convexity**: Adds **+${conv_term:,.2f}** of positive convexity "
            "adjustment to predict **${dp_dc:+,.2f}**, cutting the error to **${err_dc:+,.2f}**."
        ),
        "multi_shock_header": "Shock Ladder: How Approximation Errors Grow with Shock Size",
        "plain_concepts_header": "Plain-Language Guide: Duration, Convexity & DV01",
        "plain_concepts_md": (
            "- **Macaulay Duration ({mac:.2f} yrs)**: The present-value weighted average time "
            "until you receive the bond's cash flows. A zero-coupon bond always has Macaulay "
            "Duration equal to its exact maturity; higher coupons bring cash in sooner and lower Duration.\n"
            "- **Modified Duration ({mod:.2f})**: Measures approximate percentage price sensitivity: "
            "a **+1.00% (+100 bps)** rise in yield cuts bond price by roughly **-{mod:.2f}%**.\n"
            "- **DV01 (${dv01:.4f})**: Dollar price change for a **1 basis point (0.01%)** drop in yield "
            "— the everyday risk ruler bond traders use to hedge rate exposure.\n"
            "- **Convexity ({conv:.2f})**: Measures how fast Duration changes as yields move. "
            "Positive convexity is always a friend to the bondholder: gains accelerate when yields "
            "fall and losses cushion when yields rise."
        ),
        "yc_intro": (
            "Adjust the five benchmark Treasury-style maturities (1Y, 2Y, 5Y, 10Y, 30Y) or "
            "pick a classic yield curve shape. Yields between benchmark knots are computed "
            "using piecewise-linear interpolation, and the implied discount factor curve is "
            "shown on the right."
        ),
        "yc_presets_label": "Yield Curve Shape Presets",
        "yc_normal": "Normal (Upward)",
        "yc_inverted": "Inverted",
        "yc_flat": "Flat",
        "yc_humped": "Humped",
        "yc_knots_header": "Benchmark Maturities & Yields (%)",
        "yc_interp_summary": (
            "At your current bond maturity **T = {T} yr(s)**, the linearly interpolated curve "
            "yield is **{y_int:.3f}%** (bracketing knots: **{t_lo:.0f}Y @ {y_lo:.2f}%** and "
            "**{t_hi:.0f}Y @ {y_hi:.2f}%**). Your bond's current YTM (**{y_bond:.3f}%**) sits "
            "**{spread:+.1f} bps** relative to the interpolated curve."
        ),
        "yc_table_header": "Linear Interpolation Verification (Knots & Midpoints)",
        "verify_header": "Verification Panel: Round-Trip, Finite-Difference & Reference Benchmarks",
        "verify_intro": (
            "Every number in this lab is verified across four layers: (1) Price → Bisection YTM → Price "
            "round-trip error, (2) closed-form Annuity vs. cash-flow DCF and analytic vs. finite-difference "
            "Duration & Convexity, (3) hand-verified textbook benchmarks, and (4) a seed-fixed (seed=42) "
            "200-trial stress test across randomized yields and rate shocks."
        ),
        "v_rt_price": "Round-Trip Price Error",
        "v_rt_yield": "Round-Trip Yield Error",
        "v_fd_max": "Analytic vs. FD Max Rel Err",
        "v_table1_header": "1. Current Bond Verification (Round-Trip, Annuity & Finite Differences)",
        "v_table2_header": "2. Rate Shock Verification (Duration vs. Full Repricing at Δy = {shock:+d} bps)",
        "v_table3_header": "3. Fixed Textbook Reference Benchmarks (Hand-Verified Exact Values)",
        "v_table3_intro": (
            "Checked automatically on every run across three classic textbook bonds: a 2Y 6% "
            "discount bond at 10% annual YTM, a 10Y 5% semi-annual par bond, and a 10Y 5% "
            "semi-annual zero-coupon bond."
        ),
        "v_table4_header": "4. Seed-Fixed Stress Test (200 Random Yields & Shocks, Seed = 42)",
        "v_table4_intro": (
            "Draws 200 reproducible yields in [0.5%, 14.0%] and 200 rate shocks in [−250, +250] bps "
            "using NumPy's fixed-seed RNG (`seed=42`) to verify solver stability and convexity accuracy."
        ),
        "col_check": "Verification Check",
        "col_ref": "Reference / Analytic",
        "col_comp": "Computed / Test Value",
        "col_abs_err": "Abs Error",
        "col_rel_err": "Rel Error",
        "col_status": "Status",
        "status_pass": "PASS",
        "status_check": "CHECK",
        "font_fallback_note": "",
        "chart": {
            "cf_title": "Bond Cash Flows: Nominal vs. Present Value (Balance Point = Macaulay Duration)",
            "cf_x": "Payment Time (Years)",
            "cf_y": "Amount ($)",
            "cf_nom": "Nominal Cash Flow",
            "cf_pv": "Present Value (PV)",
            "cf_mac": "Macaulay Dur = {mac:.2f} yrs",
            "py_title": "Price-Yield Curve: Exact Repricing vs. Duration & Convexity",
            "py_x": "Yield to Maturity (%)",
            "py_y": "Bond Price ($)",
            "py_exact": "Exact Bond Price P(y)",
            "py_dur": "1st-Order Duration Tangent",
            "py_dc": "2nd-Order Duration + Convexity",
            "py_curr": "Current YTM",
            "py_shock": "Shocked YTM ({shock:+d} bps)",
            "err_title": "Approximation Error Across Rate Shocks (Approx − Exact)",
            "err_x": "Yield Shock Δy (bps)",
            "err_y": "Price Error ($)",
            "err_dur": "Duration-Only Error",
            "err_dc": "Duration + Convexity Error",
            "yc_title": "Interpolated Yield Curve (Piecewise Linear)",
            "yc_x": "Maturity (Years)",
            "yc_y": "Yield (%)",
            "yc_line": "Linear Interpolation",
            "yc_knots": "Benchmark Knots",
            "yc_interp_pt": "Curve @ T={T}Y ({y:.2f}%)",
            "yc_bond_pt": "Current Bond YTM ({y:.2f}%)",
            "df_title": "Implied Discount Factor Curve DF(t)",
            "df_y": "Discount Factor (PV of $1)",
        },
    },
    "zh": {
        "title": "#04 · 债券定价与到期收益率",
        "subtitle": (
            "交互式固定收益学习实验：由到期收益率计算债券价格、用二分法由市场价格反推到期收益率、"
            "对比久期/凸性近似与利率冲击下的精确重定价、绘制分段线性插值收益率曲线，并对每项结果进行多维数值校验。"
        ),
        "sidebar_header": "债券核心参数",
        "presets_label": "快捷债券情景",
        "preset_par": "10年平价债",
        "preset_disc": "10年折价债",
        "preset_zero": "10年零息债",
        "preset_long": "30年超长债",
        "face_label": "票面面值 F ($)",
        "coupon_label": "年票面利率 c (%)",
        "maturity_label": "剩余到期期限 T（年）",
        "ytm_label": "到期收益率 YTM y (%)",
        "freq_label": "付息与复利频率 (m)",
        "freq_1": "按年付息 (1次/年)",
        "freq_2": "半年付息 (2次/年)",
        "freq_4": "季度付息 (4次/年)",
        "shock_sidebar_header": "利率冲击情景",
        "shock_label": "平行利率冲击 Δy（基点 bps）",
        "sync_yc_btn": "同步收益率曲线插值 ({y:.2f}%)",
        "status_par": "平价交易 (Par)",
        "status_prem": "溢价交易 (Premium)",
        "status_disc": "折价交易 (Discount)",
        "verif_badge_pass": (
            "校验通过：价格 → 二分法收益率 → 价格 往返误差 = ${err:.2e}"
            "（迭代 {iters} 次）| 年金闭式公式误差 = ${ann:.2e}（PASS）"
        ),
        "verif_badge_warn": (
            "请关注精度：价格往返误差 = ${err:.2e}（迭代 {iters} 次）"
        ),
        "kpi_price": "债券理论价格 (P)",
        "kpi_ytm": "到期收益率 (y)",
        "kpi_mac": "麦考利久期",
        "kpi_mod": "修正久期",
        "kpi_conv": "凸性 (Convexity)",
        "kpi_dv01": "基点价值 DV01",
        "kpi_rt_err": "P → y → P 往返误差",
        "kpi_yc_spread": "相对曲线利差",
        "tab_pricing": "债券定价与二分法反推 YTM",
        "tab_dur": "久期、凸性与利率冲击",
        "tab_yc": "收益率曲线与线性插值",
        "tab_verify": "数值校验面板",
        "pricing_intro": (
            "债券价格等于未来所有息票与到期本金按到期收益率（YTM）折现后的现值之和。"
            "下图对比每一期的名义现金流与折现现值——麦考利久期在几何上正是这些蓝色现值柱体的“重心平衡点”。"
        ),
        "bisect_header": "交互式价格反推收益率求解器（二分法 Bisection）",
        "bisect_intro": (
            "在下方输入任意市场价格，程序将使用纯二分法（无需导数）反推隐含到期收益率。"
            "由于债券价格严格随收益率单调递减，每一步将搜索区间减半即可保证收敛至机器精度。"
        ),
        "target_price_label": "目标市场价格 ($)",
        "bisect_ytm_out": "二分法求得 YTM",
        "bisect_reprice_out": "回代重算价格 P(ŷ)",
        "bisect_rt_out": "往返误差 |P(ŷ) − P_target|",
        "bisect_iters_out": "二分法迭代次数",
        "bisect_trace_caption": "二分法关键迭代记录（直观展示搜索区间 [y_low, y_high] 逐次减半）：",
        "dur_intro": (
            "修正久期在当前收益率点位为“价格-收益率”曲线画一条直线切线。"
            "由于真实债券价格曲线向上弯曲（正凸性），单纯的久期直线近似在利率下跌时总是低估涨幅，在利率上涨时总是高估跌幅。"
        ),
        "shock_header": "利率冲击对比：精确重定价 vs. 久期与凸性近似",
        "shock_live_header": "当前利率冲击的通俗解读",
        "shock_live_body": (
            "当收益率发生 **{shock:+d} bps（{dy:+.2%}）** 的平行变动（从 **{y0:.2%}** 变至 **{y1:.2%}**）：\n"
            "- **精确全量重定价**：债券价格从 **${p0:,.2f}** 变为 **${p_ex:,.2f}**"
            "（精确变动 **${dp_ex:+,.2f}**，幅度 **{pct_ex:+.2%}**）。\n"
            "- **一阶久期近似**：预测变动 **${dp_dur:+,.2f}** —— 误差为 **${err_dur:+,.2f}**，"
            "因为它忽略了价格-收益率曲线的弯曲度。\n"
            "- **二阶久期 + 凸性近似**：叠加 **+${conv_term:,.2f}** 的正凸性修正项后，预测变动 **${dp_dc:+,.2f}**，"
            "误差大幅收敛至 **${err_dc:+,.2f}**。"
        ),
        "multi_shock_header": "多档利率冲击阶梯表：冲击越大，凸性修正越关键",
        "plain_concepts_header": "通俗概念指南：久期、凸性与 DV01",
        "plain_concepts_md": (
            "- **麦考利久期（{mac:.2f} 年）**：收回债券全部现金流的现值加权平均时间。"
            "零息债的麦考利久期恒等于其到期期限；票面利率越高、越早收回现金，久期越短。\n"
            "- **修正久期（{mod:.2f}）**：衡量债券价格对收益率变动的近似百分比敏感度："
            "收益率上升 **+1.00% (+100 bps)** 时，债价大约下跌 **-{mod:.2f}%**。\n"
            "- **基点价值 DV01（${dv01:.4f}）**：收益率每变动 **1 个基点（0.01%）** 对应的美元价格变动，"
            "是固收交易员日常对冲利率风险最常用的标尺。\n"
            "- **凸性（{conv:.2f}）**：衡量久期本身随收益率变化的速度。"
            "正凸性对持债人永远有利：利率下行时涨幅加速放大，利率上行时跌幅有所缓冲。"
        ),
        "yc_intro": (
            "调节 5 个基准关键期限（1Y、2Y、5Y、10Y、30Y）的收益率，或一键切换经典曲线形态。"
            "基准节点之间的任意期限均通过分段线性插值计算，右图同步展示隐含折现因子曲线。"
        ),
        "yc_presets_label": "收益率曲线形态预设",
        "yc_normal": "正常（向上倾斜）",
        "yc_inverted": "倒挂（短高长低）",
        "yc_flat": "平坦曲线",
        "yc_humped": "驼峰形态",
        "yc_knots_header": "关键期限基准收益率 (%)",
        "yc_interp_summary": (
            "在当前债券期限 **T = {T} 年** 处，收益率曲线线性插值结果为 **{y_int:.3f}%**"
            "（相邻基准节点：**{t_lo:.0f}Y @ {y_lo:.2f}%** 与 **{t_hi:.0f}Y @ {y_hi:.2f}%**）。"
            "您当前设置的债券 YTM（**{y_bond:.3f}%**）相对曲线利差为 **{spread:+.1f} bps**。"
        ),
        "yc_table_header": "线性插值校验表（基准节点与区间中点）",
        "verify_header": "数值校验面板：往返误差、有限差分与经典基准",
        "verify_intro": (
            "本实验通过四层校验保证每个数字精确可信：(1) 价格 → 二分法 YTM → 价格 往返误差，"
            "(2) 年金闭式公式 vs. 逐期现金流贴现，以及解析久期/凸性 vs. 中心有限差分，"
            "(3) 手工验证的经典教材标准债券，(4) 固定随机种子（seed=42）的 200 次随机收益率与冲击压力测试。"
        ),
        "v_rt_price": "价格往返误差",
        "v_rt_yield": "收益率往返误差",
        "v_fd_max": "解析 vs. 有限差分最大相对误差",
        "v_table1_header": "1. 当前债券核心校验（往返误差、年金公式与有限差分）",
        "v_table2_header": "2. 利率冲击校验（Δy = {shock:+d} bps 下久期近似 vs. 全量重定价）",
        "v_table3_header": "3. 固定教材标准基准测试（精确解析真值）",
        "v_table3_intro": (
            "每次运行都会自动核对三只经典标准债券：2年期6%票息折价债（年付10% YTM）、"
            "10年期5%半年付息平价债，以及10年期5%半年复利零息债。"
        ),
        "v_table4_header": "4. 固定种子压力测试（200 组随机收益率与冲击，Seed = 42）",
        "v_table4_intro": (
            "使用固定种子 NumPy 随机数生成器（`seed=42`）在 [0.5%, 14.0%] 内随机抽取 200 个收益率"
            "及 [−250, +250] bps 冲击，验证二分法求解器稳健性与凸性改进效果。"
        ),
        "col_check": "校验项目",
        "col_ref": "理论 / 解析参考值",
        "col_comp": "程序计算 / 检验值",
        "col_abs_err": "绝对误差",
        "col_rel_err": "相对误差",
        "col_status": "状态",
        "status_pass": "通过",
        "status_check": "检查",
        "font_fallback_note": (
            "提示：当前运行环境未检测到中文字体，图表坐标轴自动采用英文与数学符号显示以避免乱码。"
        ),
        "chart": {
            "cf_title": "债券现金流：名义金额 vs. 折现现值（重心 = 麦考利久期）",
            "cf_x": "现金流时间（年）",
            "cf_y": "金额 ($)",
            "cf_nom": "名义现金流",
            "cf_pv": "折现现值 (PV)",
            "cf_mac": "麦考利久期 = {mac:.2f} 年",
            "py_title": "价格-收益率曲线：精确重定价 vs. 久期与凸性近似",
            "py_x": "到期收益率 (%)",
            "py_y": "债券价格 ($)",
            "py_exact": "精确债券价格 P(y)",
            "py_dur": "一阶久期切线",
            "py_dc": "二阶久期 + 凸性曲线",
            "py_curr": "当前 YTM",
            "py_shock": "冲击后 YTM ({shock:+d} bps)",
            "err_title": "不同利率冲击下的近似误差（近似值 − 精确值）",
            "err_x": "收益率冲击 Δy（基点 bps）",
            "err_y": "价格近似误差 ($)",
            "err_dur": "纯久期近似误差",
            "err_dc": "久期 + 凸性近似误差",
            "yc_title": "分段线性插值收益率曲线",
            "yc_x": "到期期限（年）",
            "yc_y": "收益率 (%)",
            "yc_line": "线性插值曲线",
            "yc_knots": "关键期限基准点",
            "yc_interp_pt": "曲线插值 @ T={T}Y ({y:.2f}%)",
            "yc_bond_pt": "当前债券 YTM ({y:.2f}%)",
            "df_title": "隐含折现因子曲线 DF(t)",
            "df_y": "折现因子（$1 的现值）",
        },
    },
}


# ---------------------------------------------------------------------------
# Plotting Functions (Matplotlib only)
# ---------------------------------------------------------------------------
def plot_cash_flows(metrics, lang, cjk_ready):
    """Bar chart comparing nominal cash flows vs. discounted present values."""
    plot_lang = "zh" if (lang == "zh" and cjk_ready) else "en"
    ch = TEXT[plot_lang]["chart"]

    times = metrics["times"]
    cfs = metrics["cfs"]
    pvs = metrics["pvs"]
    n = len(times)
    bar_w = max(0.08, min(0.32, (times[-1] / max(n, 1)) * 0.38))

    fig, ax = plt.subplots(figsize=(11.4, 4.1), dpi=120)
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#fafbfd")

    ax.bar(times - bar_w / 2.0, cfs, width=bar_w, color="#aed6f1", edgecolor="#5dade2", linewidth=0.6, label=ch["cf_nom"])
    ax.bar(times + bar_w / 2.0, pvs, width=bar_w, color="#1f4e79", alpha=0.90, label=ch["cf_pv"])

    ax.axvline(
        metrics["mac_dur"],
        color="#d63031",
        linestyle="--",
        linewidth=1.9,
        label=ch["cf_mac"].format(mac=metrics["mac_dur"]),
    )

    ax.set_title(ch["cf_title"], fontsize=11.5, fontweight="bold", color="#1b2631")
    ax.set_xlabel(ch["cf_x"], fontsize=9.5, color="#34495e")
    ax.set_ylabel(ch["cf_y"], fontsize=9.5, color="#34495e")
    ax.grid(True, axis="y", linestyle="-", linewidth=0.5, color="#e1e7ed")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(fontsize=8.8, frameon=True, facecolor="white", loc="upper left")

    fig.tight_layout(pad=1.3)
    return fig


def plot_price_yield_and_errors(face, coupon_rate, maturity_years, ytm, freq, shock_bps, metrics, shock_res, lang, cjk_ready):
    """Side-by-side Price-Yield Convexity curve and Rate-Shock Approximation Error chart."""
    plot_lang = "zh" if (lang == "zh" and cjk_ready) else "en"
    ch = TEXT[plot_lang]["chart"]

    dy_curr = shock_bps / 10_000.0
    half_span = max(0.035, abs(dy_curr) * 1.45)
    y_min = max(0.0005, ytm - half_span)
    y_max = ytm + half_span
    y_grid = np.linspace(y_min, y_max, 220)

    p_exact_grid = np.array([bond_price(face, coupon_rate, maturity_years, float(y), freq) for y in y_grid])
    p0 = metrics["price"]
    dy_grid = y_grid - ytm
    p_dur_grid = p0 * (1.0 - metrics["mod_dur"] * dy_grid)
    p_dc_grid = p0 * (1.0 - metrics["mod_dur"] * dy_grid + 0.5 * metrics["convexity"] * (dy_grid ** 2))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.6), dpi=120)
    fig.patch.set_facecolor("#ffffff")

    # Left: Price-Yield Curve vs Tangent & Quadratic Approx
    ax1.set_facecolor("#fafbfd")
    ax1.plot(y_grid * 100.0, p_exact_grid, color="#1f4e79", linewidth=2.4, label=ch["py_exact"])
    ax1.plot(y_grid * 100.0, p_dur_grid, color="#e67e22", linestyle="--", linewidth=1.8, label=ch["py_dur"])
    ax1.plot(y_grid * 100.0, p_dc_grid, color="#27ae60", linestyle=":", linewidth=2.1, label=ch["py_dc"])

    ax1.scatter([ytm * 100.0], [p0], color="#1b2631", s=55, zorder=6, label=ch["py_curr"])

    y_shocked = ytm + dy_curr
    ax1.axvline(y_shocked * 100.0, color="#c0392b", linestyle="-.", linewidth=1.1, alpha=0.7)
    ax1.scatter(
        [y_shocked * 100.0],
        [shock_res["p_exact"]],
        color="#c0392b",
        s=62,
        zorder=7,
        edgecolors="white",
        linewidths=0.9,
        label=ch["py_shock"].format(shock=shock_bps),
    )
    ax1.scatter([y_shocked * 100.0], [shock_res["p_dur"]], color="#e67e22", marker="x", s=65, zorder=7)

    ax1.set_title(ch["py_title"], fontsize=10.6, fontweight="bold", color="#1b2631")
    ax1.set_xlabel(ch["py_x"], fontsize=9.2, color="#34495e")
    ax1.set_ylabel(ch["py_y"], fontsize=9.2, color="#34495e")
    ax1.grid(True, linestyle="-", linewidth=0.5, color="#e1e7ed")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(fontsize=7.9, frameon=True, facecolor="white", loc="upper right")

    # Right: Approximation Errors (Approx - Exact) vs Shock Size in bps
    ax2.set_facecolor("#fafbfd")
    shock_grid_bps = np.linspace(-300.0, 300.0, 121)
    valid_mask = (ytm + shock_grid_bps / 10_000.0) > 0.0005
    sg = shock_grid_bps[valid_mask]
    err_dur_arr = []
    err_dc_arr = []
    for sb in sg:
        r_s = rate_shock_comparison(face, coupon_rate, maturity_years, ytm, freq, float(sb))
        err_dur_arr.append(r_s["err_dur"])
        err_dc_arr.append(r_s["err_dur_conv"])

    ax2.plot(sg, err_dur_arr, color="#e67e22", linewidth=2.1, linestyle="--", label=ch["err_dur"])
    ax2.plot(sg, err_dc_arr, color="#27ae60", linewidth=2.2, label=ch["err_dc"])
    ax2.axhline(0.0, color="#2c3e50", linewidth=0.8)
    ax2.axvline(shock_bps, color="#c0392b", linestyle="-.", linewidth=1.1, alpha=0.75)
    ax2.scatter([shock_bps], [shock_res["err_dur"]], color="#e67e22", s=48, zorder=6)
    ax2.scatter([shock_bps], [shock_res["err_dur_conv"]], color="#27ae60", s=48, zorder=6)

    ax2.set_title(ch["err_title"], fontsize=10.6, fontweight="bold", color="#1b2631")
    ax2.set_xlabel(ch["err_x"], fontsize=9.2, color="#34495e")
    ax2.set_ylabel(ch["err_y"], fontsize=9.2, color="#34495e")
    ax2.grid(True, linestyle="-", linewidth=0.5, color="#e1e7ed")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(fontsize=8.2, frameon=True, facecolor="white", loc="lower left")

    fig.tight_layout(pad=1.5)
    return fig


def plot_yield_curve_and_discounts(tenors, knot_yields_pct, bond_T, bond_ytm_pct, freq, lang, cjk_ready):
    """Side-by-side Linearly Interpolated Yield Curve and Implied Discount Factor Curve."""
    plot_lang = "zh" if (lang == "zh" and cjk_ready) else "en"
    ch = TEXT[plot_lang]["chart"]

    t_dense = np.linspace(tenors[0], tenors[-1], 291)
    y_dense_pct = linear_interp_yield(t_dense, tenors, knot_yields_pct)
    y_at_T_pct = linear_interp_yield(float(bond_T), tenors, knot_yields_pct)

    df_dense = (1.0 + (y_dense_pct / 100.0) / float(freq)) ** (-t_dense * float(freq))
    df_knots = (1.0 + (knot_yields_pct / 100.0) / float(freq)) ** (-tenors * float(freq))
    df_at_T = (1.0 + (y_at_T_pct / 100.0) / float(freq)) ** (-float(bond_T) * float(freq))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.4), dpi=120)
    fig.patch.set_facecolor("#ffffff")

    # Left: Interpolated Yield Curve
    ax1.set_facecolor("#fafbfd")
    ax1.plot(t_dense, y_dense_pct, color="#1f4e79", linewidth=2.3, label=ch["yc_line"])
    ax1.scatter(tenors, knot_yields_pct, color="#1f4e79", s=64, zorder=5, edgecolors="white", linewidths=1.0, label=ch["yc_knots"])

    for t_k, y_k in zip(tenors, knot_yields_pct, strict=True):
        ax1.annotate(
            f"{t_k:.0f}Y\n{y_k:.2f}%",
            xy=(t_k, y_k),
            xytext=(0, 9),
            textcoords="offset points",
            ha="center",
            fontsize=7.8,
            color="#2c3e50",
        )

    ax1.scatter(
        [bond_T],
        [y_at_T_pct],
        color="#27ae60",
        marker="D",
        s=68,
        zorder=6,
        edgecolors="white",
        linewidths=0.9,
        label=ch["yc_interp_pt"].format(T=bond_T, y=y_at_T_pct),
    )
    ax1.scatter(
        [bond_T],
        [bond_ytm_pct],
        color="#d63031",
        marker="*",
        s=145,
        zorder=7,
        label=ch["yc_bond_pt"].format(y=bond_ytm_pct),
    )

    y_lo = min(float(np.min(knot_yields_pct)), bond_ytm_pct) - 0.65
    y_hi = max(float(np.max(knot_yields_pct)), bond_ytm_pct) + 0.85
    ax1.set_ylim(max(0.0, y_lo), y_hi)
    ax1.set_title(ch["yc_title"], fontsize=10.8, fontweight="bold", color="#1b2631")
    ax1.set_xlabel(ch["yc_x"], fontsize=9.2, color="#34495e")
    ax1.set_ylabel(ch["yc_y"], fontsize=9.2, color="#34495e")
    ax1.grid(True, linestyle="-", linewidth=0.5, color="#e1e7ed")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(fontsize=8.0, frameon=True, facecolor="white", loc="best")

    # Right: Implied Discount Factor Curve
    ax2.set_facecolor("#fafbfd")
    ax2.plot(t_dense, df_dense, color="#2e86c1", linewidth=2.2)
    ax2.scatter(tenors, df_knots, color="#1f4e79", s=50, zorder=5)
    ax2.scatter([bond_T], [df_at_T], color="#27ae60", marker="D", s=68, zorder=6, edgecolors="white", linewidths=0.9)
    ax2.axvline(bond_T, color="#27ae60", linestyle=":", linewidth=1.2, alpha=0.8)

    ax2.set_title(ch["df_title"], fontsize=10.8, fontweight="bold", color="#1b2631")
    ax2.set_xlabel(ch["yc_x"], fontsize=9.2, color="#34495e")
    ax2.set_ylabel(ch["df_y"], fontsize=9.2, color="#34495e")
    ax2.set_ylim(0.0, 1.05)
    ax2.grid(True, linestyle="-", linewidth=0.5, color="#e1e7ed")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.tight_layout(pad=1.5)
    return fig


# ---------------------------------------------------------------------------
# Session State Initialization & Presets
# ---------------------------------------------------------------------------
def init_state():
    defaults = {
        "face": 1000.0,
        "coupon_pct": 5.0,
        "maturity": 10,
        "ytm_pct": 6.0,
        "freq": 2,
        "shock_bps": 100,
        "target_price": 925.61,
    }
    for i, yv in enumerate(DEFAULT_YC_YIELDS_PCT):
        defaults[f"yc_{i}"] = float(yv)

    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def apply_bond_preset(face, coupon_pct, maturity, ytm_pct, freq):
    st.session_state["face"] = float(face)
    st.session_state["coupon_pct"] = float(coupon_pct)
    st.session_state["maturity"] = int(maturity)
    st.session_state["ytm_pct"] = float(ytm_pct)
    st.session_state["freq"] = int(freq)
    p = bond_price(float(face), float(coupon_pct) / 100.0, int(maturity), float(ytm_pct) / 100.0, int(freq))
    st.session_state["target_price"] = round(p, 2)


def apply_yc_preset(yields_pct):
    for i, yv in enumerate(yields_pct):
        st.session_state[f"yc_{i}"] = float(yv)


def sync_ytm_to_curve(interp_y_pct):
    st.session_state["ytm_pct"] = round(float(interp_y_pct), 2)


# ---------------------------------------------------------------------------
# Main Application
# ---------------------------------------------------------------------------
def main():
    init_state()

    # Sidebar: Language Toggle
    lang_choice = st.sidebar.radio(
        "Language / 语言",
        options=["English", "中文"],
        horizontal=True, key="flab::w::lab04::lang",
    )
    lang = "en" if lang_choice == "English" else "zh"
    t = TEXT[lang]
    cjk_ready = configure_matplotlib(lang)

    st.sidebar.markdown(f"### {t['sidebar_header']}")

    # Quick Bond Presets
    st.sidebar.caption(t["presets_label"])
    bp1, bp2 = st.sidebar.columns(2)
    bp1.button(t["preset_par"], on_click=apply_bond_preset, args=(1000.0, 5.0, 10, 5.0, 2), width="stretch")
    bp2.button(t["preset_disc"], on_click=apply_bond_preset, args=(1000.0, 5.0, 10, 6.0, 2), width="stretch")
    bp3, bp4 = st.sidebar.columns(2)
    bp3.button(t["preset_zero"], on_click=apply_bond_preset, args=(1000.0, 0.0, 10, 5.0, 2), width="stretch")
    bp4.button(t["preset_long"], on_click=apply_bond_preset, args=(1000.0, 4.5, 30, 5.5, 2), width="stretch")

    st.sidebar.divider()

    face = float(
        st.sidebar.number_input(
            t["face_label"],
            min_value=100.0,
            max_value=100_000.0,
            step=100.0,
            key="face",
        )
    )
    coupon_pct = float(st.sidebar.slider(t["coupon_label"], min_value=0.0, max_value=15.0, step=0.25, key="coupon_pct"))
    maturity = int(st.sidebar.slider(t["maturity_label"], min_value=1, max_value=30, step=1, key="maturity"))
    ytm_pct = float(st.sidebar.slider(t["ytm_label"], min_value=0.25, max_value=15.0, step=0.05, key="ytm_pct"))

    freq_labels = {1: t["freq_1"], 2: t["freq_2"], 4: t["freq_4"]}
    freq = int(
        st.sidebar.radio(
            t["freq_label"],
            options=[1, 2, 4],
            format_func=lambda m: freq_labels[m],
            key="freq",
        )
    )

    st.sidebar.divider()
    st.sidebar.markdown(f"**{t['shock_sidebar_header']}**")
    shock_bps = int(st.sidebar.slider(t["shock_label"], min_value=-300, max_value=300, step=25, key="shock_bps"))

    # Read current yield curve knots from session state to compute live spread & sync button
    knot_yields_pct = np.array([float(st.session_state[f"yc_{i}"]) for i in range(len(YC_TENORS))], dtype=np.float64)
    interp_y_pct = linear_interp_yield(float(maturity), YC_TENORS, knot_yields_pct)

    st.sidebar.button(
        t["sync_yc_btn"].format(y=interp_y_pct),
        on_click=sync_ytm_to_curve,
        args=(interp_y_pct,),
        width="stretch",
    )

    # Core Computations
    coupon_rate = coupon_pct / 100.0
    ytm = ytm_pct / 100.0

    metrics = bond_risk_metrics(face, coupon_rate, maturity, ytm, freq)
    price = metrics["price"]
    price_ann = bond_price_annuity(face, coupon_rate, maturity, ytm, freq)
    ann_err = abs(price - price_ann)

    # Round-trip Price -> Bisection YTM -> Price verification on current bond
    ytm_rt, rt_iters, _, rt_conv = ytm_from_price_bisection(price, face, coupon_rate, maturity, freq)
    price_rt = bond_price(face, coupon_rate, maturity, ytm_rt, freq)
    rt_price_err = abs(price_rt - price)
    rt_yield_err = abs(ytm_rt - ytm)

    # Analytic vs. Finite-Difference Verification of Duration & Convexity
    fd = bond_risk_finite_diff(face, coupon_rate, maturity, ytm, freq)
    mod_fd_abs_err = abs(metrics["mod_dur"] - fd["mod_dur_fd"])
    mod_fd_rel_err = mod_fd_abs_err / max(abs(metrics["mod_dur"]), 1e-12)
    conv_fd_abs_err = abs(metrics["convexity"] - fd["conv_fd"])
    conv_fd_rel_err = conv_fd_abs_err / max(abs(metrics["convexity"]), 1e-12)
    max_fd_rel_err = max(mod_fd_rel_err, conv_fd_rel_err)

    # Rate shock comparison
    shock_res = rate_shock_comparison(face, coupon_rate, maturity, ytm, freq, shock_bps)

    # Par / Premium / Discount badge
    if abs(price - face) < 0.01:
        price_status = t["status_par"]
    elif price > face:
        price_status = t["status_prem"]
    else:
        price_status = t["status_disc"]

    spread_bps = (ytm_pct - interp_y_pct) * 100.0
    all_pass = rt_conv and (rt_price_err < 1e-8) and (ann_err < 1e-9) and (max_fd_rel_err < 1e-5)

    # Header
    st.title(t["title"])
    st.caption(t["subtitle"])

    if all_pass:
        st.success(t["verif_badge_pass"].format(err=rt_price_err, iters=rt_iters, ann=ann_err))
    else:
        st.warning(t["verif_badge_warn"].format(err=rt_price_err, iters=rt_iters))

    # KPI Rows
    r1 = st.columns(4)
    r1[0].metric(t["kpi_price"], f"${price:,.4f}", price_status)
    r1[1].metric(t["kpi_ytm"], f"{ytm_pct:.2f}%", f"{spread_bps:+.1f} bps vs curve")
    r1[2].metric(t["kpi_mac"], f"{metrics['mac_dur']:.4f} yrs")
    r1[3].metric(t["kpi_mod"], f"{metrics['mod_dur']:.4f}")

    r2 = st.columns(4)
    r2[0].metric(t["kpi_conv"], f"{metrics['convexity']:.4f}")
    r2[1].metric(t["kpi_dv01"], f"${metrics['dv01']:.4f}")
    r2[2].metric(t["kpi_rt_err"], f"${rt_price_err:.2e}", f"{rt_iters} iters")
    r2[3].metric(t["kpi_yc_spread"], f"{spread_bps:+.1f} bps", f"Curve @ {maturity}Y: {interp_y_pct:.2f}%")

    st.divider()

    # Main Workspace Tabs
    tab_pricing, tab_dur, tab_yc, tab_verify = st.tabs(
        [t["tab_pricing"], t["tab_dur"], t["tab_yc"], t["tab_verify"]]
    )

    # -----------------------------------------------------------------------
    # Tab 1: Bond Pricing & Interactive Bisection YTM Solver
    # -----------------------------------------------------------------------
    with tab_pricing:
        st.write(t["pricing_intro"])
        if lang == "zh" and not cjk_ready:
            st.caption(t["font_fallback_note"])

        fig_cf = plot_cash_flows(metrics, lang, cjk_ready)
        st.pyplot(fig_cf)
        plt.close(fig_cf)

        st.divider()

        st.subheader(t["bisect_header"])
        st.caption(t["bisect_intro"])

        b_in, b_out1, b_out2, b_out3, b_out4 = st.columns([1.2, 1.0, 1.0, 1.0, 0.9])
        target_p = float(
            b_in.number_input(
                t["target_price_label"],
                min_value=max(1.0, 0.05 * face),
                max_value=2.5 * face,
                step=5.0,
                key="target_price",
            )
        )

        solved_y, solved_iters, trace, solved_ok = ytm_from_price_bisection(
            target_p, face, coupon_rate, maturity, freq
        )
        repriced_p = bond_price(face, coupon_rate, maturity, solved_y, freq) if solved_ok else float("nan")
        user_rt_err = abs(repriced_p - target_p) if solved_ok else float("nan")

        b_out1.metric(t["bisect_ytm_out"], f"{solved_y * 100.0:.6f}%" if solved_ok else "N/A")
        b_out2.metric(t["bisect_reprice_out"], f"${repriced_p:,.6f}" if solved_ok else "N/A")
        b_out3.metric(t["bisect_rt_out"], f"${user_rt_err:.2e}" if solved_ok else "N/A")
        b_out4.metric(t["bisect_iters_out"], f"{solved_iters}")

        if solved_ok and trace:
            st.caption(t["bisect_trace_caption"])
            # Pick a readable subset of iterations (first 5, middle milestones, last 4)
            n_tr = len(trace)
            indices = sorted(
                set(
                    list(range(min(5, n_tr)))
                    + [n_tr // 4, n_tr // 2, (3 * n_tr) // 4]
                    + list(range(max(0, n_tr - 4), n_tr))
                )
            )
            trace_rows = [
                {
                    "Iter": str(trace[idx]["iter"]),
                    "y_low (%)": f"{trace[idx]['y_lo'] * 100.0:.8f}%",
                    "y_high (%)": f"{trace[idx]['y_hi'] * 100.0:.8f}%",
                    "y_mid (%)": f"{trace[idx]['y_mid'] * 100.0:.8f}%",
                    "P(y_mid) ($)": f"${trace[idx]['p_mid']:,.6f}",
                    "P(y_mid) − P_target": f"${trace[idx]['p_err']:+.3e}",
                    "Bracket Width": f"{trace[idx]['width']:.2e}",
                }
                for idx in indices
            ]
            st.table(trace_rows)

    # -----------------------------------------------------------------------
    # Tab 2: Duration, Convexity & Rate Shock Comparison
    # -----------------------------------------------------------------------
    with tab_dur:
        st.write(t["dur_intro"])
        if lang == "zh" and not cjk_ready:
            st.caption(t["font_fallback_note"])

        fig_py = plot_price_yield_and_errors(
            face, coupon_rate, maturity, ytm, freq, shock_bps, metrics, shock_res, lang, cjk_ready
        )
        st.pyplot(fig_py)
        plt.close(fig_py)

        st.subheader(t["shock_header"])
        sc = st.columns(5)
        sc[0].metric("Exact Full Repricing ΔP", f"${shock_res['dp_exact']:+,.4f}", f"P = ${shock_res['p_exact']:,.2f}")
        sc[1].metric("1st-Order Duration ΔP", f"${shock_res['dp_dur']:+,.4f}", f"Err: ${shock_res['err_dur']:+,.4f}")
        sc[2].metric("Convexity Term (+½CΔy²P)", f"${shock_res['dp_conv_term']:+,.4f}")
        sc[3].metric("2nd-Order Dur + Conv ΔP", f"${shock_res['dp_dur_conv']:+,.4f}", f"Err: ${shock_res['err_dur_conv']:+,.4f}")
        err_reduction = (
            (1.0 - abs(shock_res["err_dur_conv"]) / abs(shock_res["err_dur"])) * 100.0
            if abs(shock_res["err_dur"]) > 1e-10
            else 100.0
        )
        sc[4].metric("Error Reduction via Conv.", f"{err_reduction:.2f}%")

        st.subheader(t["shock_live_header"])
        st.info(
            t["shock_live_body"].format(
                shock=shock_bps,
                dy=shock_res["dy"],
                y0=ytm,
                y1=ytm + shock_res["dy"],
                p0=shock_res["p0"],
                p_ex=shock_res["p_exact"],
                dp_ex=shock_res["dp_exact"],
                pct_ex=shock_res["dp_exact"] / shock_res["p0"],
                dp_dur=shock_res["dp_dur"],
                err_dur=shock_res["err_dur"],
                conv_term=shock_res["dp_conv_term"],
                dp_dc=shock_res["dp_dur_conv"],
                err_dc=shock_res["err_dur_conv"],
            )
        )

        # Multi-Shock Ladder Table
        st.subheader(t["multi_shock_header"])
        ladder_bps = [-200, -100, -50, -10, +10, +50, +100, +200]
        ladder_rows = []
        for sb in ladder_bps:
            if ytm + sb / 10_000.0 <= -0.5 * float(freq):
                continue
            r_s = rate_shock_comparison(face, coupon_rate, maturity, ytm, freq, sb)
            ladder_rows.append(
                {
                    "Shock Δy (bps)": f"{sb:+d} bps",
                    "Exact P_new ($)": f"${r_s['p_exact']:,.4f}",
                    "Exact ΔP ($)": f"${r_s['dp_exact']:+,.4f}",
                    "Duration ΔP ($)": f"${r_s['dp_dur']:+,.4f}",
                    "Dur Error ($)": f"${r_s['err_dur']:+,.4f}",
                    "Dur+Conv ΔP ($)": f"${r_s['dp_dur_conv']:+,.4f}",
                    "Dur+Conv Error ($)": f"${r_s['err_dur_conv']:+,.4f}",
                }
            )
        st.table(ladder_rows)

        st.divider()
        st.subheader(t["plain_concepts_header"])
        st.markdown(
            t["plain_concepts_md"].format(
                mac=metrics["mac_dur"],
                mod=metrics["mod_dur"],
                dv01=metrics["dv01"],
                conv=metrics["convexity"],
            )
        )

    # -----------------------------------------------------------------------
    # Tab 3: Yield Curve & Linear Interpolation
    # -----------------------------------------------------------------------
    with tab_yc:
        st.write(t["yc_intro"])
        if lang == "zh" and not cjk_ready:
            st.caption(t["font_fallback_note"])

        st.caption(t["yc_presets_label"])
        ycp = st.columns(4)
        ycp[0].button(t["yc_normal"], on_click=apply_yc_preset, args=([3.60, 3.85, 4.15, 4.50, 4.85],), width="stretch")
        ycp[1].button(t["yc_inverted"], on_click=apply_yc_preset, args=([5.15, 4.75, 4.20, 4.05, 4.25],), width="stretch")
        ycp[2].button(t["yc_flat"], on_click=apply_yc_preset, args=([4.25, 4.25, 4.25, 4.25, 4.25],), width="stretch")
        ycp[3].button(t["yc_humped"], on_click=apply_yc_preset, args=([3.80, 4.65, 4.90, 4.45, 4.30],), width="stretch")

        st.markdown(f"**{t['yc_knots_header']}**")
        kcols = st.columns(len(YC_TENORS))
        updated_knots = []
        for i, (col, ten) in enumerate(zip(kcols, YC_TENORS, strict=True)):
            val = float(
                col.slider(
                    f"{int(ten)}Y (%)",
                    min_value=0.25,
                    max_value=12.0,
                    step=0.05,
                    key=f"yc_{i}",
                )
            )
            updated_knots.append(val)
        knot_yields_pct = np.asarray(updated_knots, dtype=np.float64)
        interp_y_pct = linear_interp_yield(float(maturity), YC_TENORS, knot_yields_pct)

        fig_yc = plot_yield_curve_and_discounts(
            YC_TENORS, knot_yields_pct, maturity, ytm_pct, freq, lang, cjk_ready
        )
        st.pyplot(fig_yc)
        plt.close(fig_yc)

        # Find bracketing knots for current bond maturity T
        hi_idx = int(np.searchsorted(YC_TENORS, float(maturity), side="left"))
        if hi_idx == 0:
            lo_idx, hi_idx = 0, 1
        elif hi_idx >= len(YC_TENORS):
            lo_idx, hi_idx = len(YC_TENORS) - 2, len(YC_TENORS) - 1
        elif YC_TENORS[hi_idx] == float(maturity):
            lo_idx = hi_idx
        else:
            lo_idx = hi_idx - 1

        st.info(
            t["yc_interp_summary"].format(
                T=maturity,
                y_int=interp_y_pct,
                t_lo=YC_TENORS[lo_idx],
                y_lo=knot_yields_pct[lo_idx],
                t_hi=YC_TENORS[hi_idx],
                y_hi=knot_yields_pct[hi_idx],
                y_bond=ytm_pct,
                spread=(ytm_pct - interp_y_pct) * 100.0,
            )
        )

        # Linear Interpolation Verification Table (Knots + Segment Midpoints)
        st.subheader(t["yc_table_header"])
        yc_verif_rows = []
        for i in range(len(YC_TENORS)):
            tk = YC_TENORS[i]
            yk = knot_yields_pct[i]
            yi = linear_interp_yield(tk, YC_TENORS, knot_yields_pct)
            yc_verif_rows.append(
                {
                    "Maturity": f"{tk:.1f}Y (Knot)",
                    "Expected Formula": f"{yk:.6f}%",
                    "Interpolated": f"{yi:.6f}%",
                    "Abs Error": f"{abs(yi - yk):.2e}",
                    "Implied DF": f"{(1.0 + (yi / 100.0) / freq) ** (-tk * freq):.6f}",
                }
            )
            if i < len(YC_TENORS) - 1:
                tm = 0.5 * (YC_TENORS[i] + YC_TENORS[i + 1])
                ym_exact = 0.5 * (knot_yields_pct[i] + knot_yields_pct[i + 1])
                ym_interp = linear_interp_yield(tm, YC_TENORS, knot_yields_pct)
                yc_verif_rows.append(
                    {
                        "Maturity": f"{tm:.1f}Y (Midpoint)",
                        "Expected Formula": f"{ym_exact:.6f}%",
                        "Interpolated": f"{ym_interp:.6f}%",
                        "Abs Error": f"{abs(ym_interp - ym_exact):.2e}",
                        "Implied DF": f"{(1.0 + (ym_interp / 100.0) / freq) ** (-tm * freq):.6f}",
                    }
                )
        st.table(yc_verif_rows)

    # -----------------------------------------------------------------------
    # Tab 4: Verification Panel
    # -----------------------------------------------------------------------
    with tab_verify:
        # Round 4 uniform verification summary (details remain below).
        _b_disc = bond_risk_metrics(1000.0, 0.06, 2, 0.10, 1)
        _b_disc_y, _, _, _ = ytm_from_price_bisection(
            _b_disc["price"], 1000.0, 0.06, 2, 1
        )
        _b_par = bond_risk_metrics(1000.0, 0.05, 10, 0.05, 2)
        _b_zero = bond_risk_metrics(1000.0, 0.00, 10, 0.05, 2)
        _bench_max_err = max(
            abs(_b_disc["price"] - 930.5785123967),
            abs(_b_disc_y - 0.1000000000),
            abs(_b_disc["mac_dur"] - 1.9413854352),
            abs(_b_disc["mod_dur"] - 1.7648958502),
            abs(_b_disc["convexity"] - 4.7649105295),
            abs(_b_disc["dv01"] - 0.1642374155),
            abs(_b_par["price"] - 1000.0000000000),
            abs(_b_zero["mac_dur"] - 10.0000000000),
            abs(_b_zero["mod_dur"] - 9.7560975610),
            abs(_b_zero["convexity"] - 99.9405116002),
        )
        render_verification_panel(
            [
                VerificationCheck(
                    name_en="Price → YTM → price round-trip",
                    name_zh="价格 → 到期收益率 → 价格往返误差",
                    passed=bool(rt_conv and rt_price_err < 1e-8),
                    expected=0.0,
                    actual=rt_price_err,
                    tolerance=1e-8,
                    detail_en=f"{rt_iters} bisection steps",
                    detail_zh=f"{rt_iters} 步二分迭代",
                ),
                VerificationCheck(
                    name_en="Annuity vs cash-flow DCF identity",
                    name_zh="年金公式与现金流折现一致性",
                    passed=bool(ann_err < 1e-9),
                    expected=price,
                    actual=price_ann,
                    tolerance=1e-9,
                ),
                VerificationCheck(
                    name_en="Textbook bond benchmarks",
                    name_zh="教材债券定价基准",
                    passed=bool(_bench_max_err < 1e-8),
                    expected=0.0,
                    actual=_bench_max_err,
                    tolerance=1e-8,
                    detail_en="max err across textbook benchmarks below",
                    detail_zh="下方教材基准的最大误差",
                ),
                VerificationCheck(
                    name_en="Analytic vs finite-difference duration/convexity",
                    name_zh="解析久期/凸性与有限差分对比",
                    passed=bool(max_fd_rel_err < 1e-5),
                    expected=0.0,
                    actual=max_fd_rel_err,
                    tolerance=1e-5,
                    detail_en="max relative error",
                    detail_zh="最大相对误差",
                ),
            ],
            lang=lang,
            show_heading=False,
        )
        st.subheader(t["verify_header"])
        st.write(t["verify_intro"])

        vm = st.columns(3)
        vm[0].metric(t["v_rt_price"], f"${rt_price_err:.3e}", f"{rt_iters} bisection steps")
        vm[1].metric(t["v_rt_yield"], f"{rt_yield_err:.3e}")
        vm[2].metric(t["v_fd_max"], f"{max_fd_rel_err:.3e}")

        # Table 1: Current Bond Verification
        st.subheader(t["v_table1_header"])
        checks_1 = [
            ("Price → Bisection YTM → Price (Round-Trip $)", price, price_rt, 1e-8),
            ("Yield → Price → Bisection YTM (Round-Trip y)", ytm, ytm_rt, 1e-10),
            ("Cash-Flow DCF vs. Closed-Form Annuity Formula ($)", price, price_ann, 1e-9),
            ("Modified Duration: Analytic vs. Central FD", metrics["mod_dur"], fd["mod_dur_fd"], 1e-5 * max(1.0, metrics["mod_dur"])),
            ("Convexity: Analytic vs. Central FD", metrics["convexity"], fd["conv_fd"], 1e-4 * max(1.0, metrics["convexity"])),
            ("DV01: Analytic vs. Exact 1-bp Central Bump ($)", metrics["dv01"], fd["dv01_1bp_bump"], 1e-5 * max(1.0, metrics["dv01"])),
        ]
        rows_1 = []
        for label, ref_v, comp_v, tol in checks_1:
            ae = abs(comp_v - ref_v)
            re_str = f"{(ae / abs(ref_v)):.3e}" if abs(ref_v) > 1e-12 else "N/A"
            rows_1.append(
                {
                    t["col_check"]: label,
                    t["col_ref"]: f"{ref_v:.10f}",
                    t["col_comp"]: f"{comp_v:.10f}",
                    t["col_abs_err"]: f"{ae:.3e}",
                    t["col_rel_err"]: re_str,
                    t["col_status"]: t["status_pass"] if ae <= tol else t["status_check"],
                }
            )
        st.table(rows_1)

        # Table 2: Current Rate Shock Verification
        st.subheader(t["v_table2_header"].format(shock=shock_bps))
        rows_2 = [
            {
                t["col_check"]: "1st-Order Duration Approx P_new ($)",
                t["col_ref"]: f"${shock_res['p_exact']:,.6f} (Exact)",
                t["col_comp"]: f"${shock_res['p_dur']:,.6f}",
                t["col_abs_err"]: f"${abs(shock_res['err_dur']):,.6f}",
                t["col_rel_err"]: f"{(abs(shock_res['err_dur']) / shock_res['p_exact']):.4%}",
            },
            {
                t["col_check"]: "2nd-Order Duration + Convexity Approx P_new ($)",
                t["col_ref"]: f"${shock_res['p_exact']:,.6f} (Exact)",
                t["col_comp"]: f"${shock_res['p_dur_conv']:,.6f}",
                t["col_abs_err"]: f"${abs(shock_res['err_dur_conv']):,.6f}",
                t["col_rel_err"]: f"{(abs(shock_res['err_dur_conv']) / shock_res['p_exact']):.4%}",
            },
        ]
        st.table(rows_2)

        # Table 3: Hand-Verified Fixed Textbook Reference Benchmarks
        st.subheader(t["v_table3_header"])
        st.caption(t["v_table3_intro"])

        b_disc = bond_risk_metrics(1000.0, 0.06, 2, 0.10, 1)
        b_disc_y, _, _, _ = ytm_from_price_bisection(b_disc["price"], 1000.0, 0.06, 2, 1)
        b_par = bond_risk_metrics(1000.0, 0.05, 10, 0.05, 2)
        b_zero = bond_risk_metrics(1000.0, 0.00, 10, 0.05, 2)

        # Exact rational closed-form references:
        # 2Y 6% @ 10% annual: P = 112600/121, D_Mac = 1093/563, D_Mod = 10930/6193, C = 324600/68123, DV01 = 218.6/1331
        # 10Y 5% @ 5% semi-annual par bond: P = 1000.0
        # 10Y 0% @ 5% semi-annual zero: D_Mac = 10.0, D_Mod = 400/41, C = 168000/1681
        benchmarks = [
            ("2Y 6% Bond @ 10% Annual: Price ($)", b_disc["price"], 930.5785123967),
            ("2Y 6% Bond @ 10% Annual: Bisection YTM", b_disc_y, 0.1000000000),
            ("2Y 6% Bond @ 10% Annual: Macaulay Duration", b_disc["mac_dur"], 1.9413854352),
            ("2Y 6% Bond @ 10% Annual: Modified Duration", b_disc["mod_dur"], 1.7648958502),
            ("2Y 6% Bond @ 10% Annual: Convexity", b_disc["convexity"], 4.7649105295),
            ("2Y 6% Bond @ 10% Annual: DV01 ($)", b_disc["dv01"], 0.1642374155),
            ("10Y 5% Par Bond @ 5% Semi-Annual: Price ($)", b_par["price"], 1000.0000000000),
            ("10Y Zero-Coupon @ 5% Semi-Annual: Macaulay Dur", b_zero["mac_dur"], 10.0000000000),
            ("10Y Zero-Coupon @ 5% Semi-Annual: Modified Dur", b_zero["mod_dur"], 9.7560975610),
            ("10Y Zero-Coupon @ 5% Semi-Annual: Convexity", b_zero["convexity"], 99.9405116002),
        ]
        rows_3 = []
        for label, comp_v, ref_v in benchmarks:
            ae = abs(comp_v - ref_v)
            rows_3.append(
                {
                    t["col_check"]: label,
                    t["col_ref"]: f"{ref_v:.10f}",
                    t["col_comp"]: f"{comp_v:.10f}",
                    t["col_abs_err"]: f"{ae:.3e}",
                    t["col_status"]: t["status_pass"] if ae < 1e-8 else t["status_check"],
                }
            )
        st.table(rows_3)

        # Table 4: Reproducible Seed-Fixed Stress Test
        st.subheader(t["v_table4_header"])
        st.caption(t["v_table4_intro"])
        stress = run_seeded_stress_verification(face, coupon_rate, maturity, ytm, freq, STRESS_SEED, STRESS_NUM_TRIALS)
        rows_4 = [
            {
                t["col_check"]: f"Max P → y → P Round-Trip Price Error ({stress['n_trials']} random yields)",
                t["col_comp"]: f"${stress['max_rt_price_err']:.3e}",
                t["col_status"]: t["status_pass"] if stress["max_rt_price_err"] < 1e-8 else t["status_check"],
            },
            {
                t["col_check"]: f"Max y → P → y Round-Trip Yield Error ({stress['n_trials']} random yields)",
                t["col_comp"]: f"{stress['max_rt_yield_err']:.3e}",
                t["col_status"]: t["status_pass"] if stress["max_rt_yield_err"] < 1e-10 else t["status_check"],
            },
            {
                t["col_check"]: "Max Bisection Iterations Across All Trials",
                t["col_comp"]: f"{stress['max_iters']}",
                t["col_status"]: t["status_pass"] if stress["max_iters"] <= 70 else t["status_check"],
            },
            {
                t["col_check"]: "Mean |Error| Across ±250 bps Shocks: Duration Only vs. Dur+Conv",
                t["col_comp"]: f"${stress['mean_dur_err']:.4f}  →  ${stress['mean_dc_err']:.4f}",
                t["col_status"]: t["status_pass"] if stress["mean_dc_err"] < stress["mean_dur_err"] else t["status_check"],
            },
            {
                t["col_check"]: "Share of Random Shocks Where Dur+Conv Beats Duration Only",
                t["col_comp"]: f"{stress['dc_win_rate']:.1%}",
                t["col_status"]: t["status_pass"] if stress["dc_win_rate"] >= 0.99 else t["status_check"],
            },
        ]
        st.table(rows_4)


if __name__ == "__main__":
    run_with_state_persistence(main, "lab04", PERSISTED_PARAMS)
