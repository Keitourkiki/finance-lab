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
    'lang': "en",
    'inp_curve_mode': NO_DEFAULT,
    'inp_direction': NO_DEFAULT,
    'inp_notional': NO_DEFAULT,
    'inp_maturity': NO_DEFAULT,
    'inp_freq': NO_DEFAULT,
    'inp_fixed_rate_pct': NO_DEFAULT,
    'inp_fra_t1': NO_DEFAULT,
    'inp_fra_t2': NO_DEFAULT,
    'inp_fra_rate_pct': NO_DEFAULT,
    'inp_shock_vol': NO_DEFAULT,
    'curve_r_*': NO_DEFAULT,
    'curve_initialized': NO_DEFAULT,
}

# =============================================================================
# 1. Mathematical Core: Yield Curve Bootstrapping, IRS Valuation, DV01 & FRA
# =============================================================================

CURVE_TENORS = [0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 20.0]
CURVE_LABELS = ["6M", "1Y", "2Y", "3Y", "5Y", "7Y", "10Y", "20Y"]
SHOCK_SEED = 42
SHOCK_PATHS = 5000

CURVE_PRESETS_PCT = {
    "normal": [3.80, 3.95, 4.15, 4.30, 4.50, 4.65, 4.80, 4.95],
    "inverted": [5.30, 5.10, 4.70, 4.45, 4.20, 4.15, 4.10, 4.20],
    "flat": [4.25, 4.25, 4.25, 4.25, 4.25, 4.25, 4.25, 4.25],
}


def build_curve(pillar_tenors, pillar_rates_dec, mode="par_bootstrap", freq=2):
    """
    Construct a yield-curve object supporting discount_factor(t) and zero_rate(t).

    Modes:
      - "par_bootstrap": Sequentially bootstrap discount factors on a regular
        1/freq-year schedule from linearly interpolated par swap/deposit rates,
        then use log-linear DF interpolation (piecewise-constant forward rates).
      - "zero_rates": Treat inputs directly as continuously compounded zero rates
        with linear zero-rate interpolation (flat extrapolation at ends).
    """
    p_t = np.asarray(pillar_tenors, dtype=np.float64)
    p_r = np.asarray(pillar_rates_dec, dtype=np.float64)
    max_t = float(p_t[-1])

    if mode == "zero_rates":
        knot_t = np.concatenate([[0.0], p_t])
        knot_z = np.concatenate([[p_r[0]], p_r])
        knot_df = np.exp(-knot_z * knot_t)
        if np.any(knot_df <= 0.0) or not np.all(np.isfinite(knot_df)):
            return {"valid": False, "reason": "non_positive_df"}
        return {
            "valid": True,
            "mode": mode,
            "freq": int(freq),
            "pillar_tenors": p_t,
            "pillar_rates": p_r,
            "knot_t": knot_t,
            "knot_df": knot_df,
            "knot_z": knot_z,
        }

    # Par-rate bootstrapping on regular payment grid
    freq_int = int(freq)
    alpha = 1.0 / float(freq_int)
    n_steps = int(round(max_t * freq_int))
    sched_t = np.arange(1, n_steps + 1, dtype=np.float64) * alpha
    par_interp = np.interp(sched_t, p_t, p_r)

    dfs = np.empty(n_steps, dtype=np.float64)
    cum_annuity = 0.0
    for k in range(n_steps):
        c_k = float(par_interp[k])
        denom = 1.0 + alpha * c_k
        numer = 1.0 - c_k * cum_annuity
        if denom <= 1e-10 or numer <= 1e-10:
            return {"valid": False, "reason": "bootstrap_non_positive_df"}
        df_k = numer / denom
        dfs[k] = df_k
        cum_annuity += alpha * df_k

    # If annual schedule (alpha = 1.0), also include exact 6M deposit DF from first pillar
    if freq_int == 1 and float(p_t[0]) < 1.0:
        t0 = float(p_t[0])
        c0 = float(p_r[0])
        if 1.0 + t0 * c0 <= 1e-10:
            return {"valid": False, "reason": "bootstrap_non_positive_df"}
        df0 = 1.0 / (1.0 + t0 * c0)
        knot_t = np.concatenate([[0.0, t0], sched_t])
        knot_df = np.concatenate([[1.0, df0], dfs])
    else:
        knot_t = np.concatenate([[0.0], sched_t])
        knot_df = np.concatenate([[1.0], dfs])

    knot_neg_log_df = -np.log(knot_df)
    knot_z = np.empty_like(knot_t)
    knot_z[1:] = knot_neg_log_df[1:] / knot_t[1:]
    knot_z[0] = knot_z[1]

    return {
        "valid": True,
        "mode": mode,
        "freq": freq_int,
        "pillar_tenors": p_t,
        "pillar_rates": p_r,
        "knot_t": knot_t,
        "knot_df": knot_df,
        "knot_z": knot_z,
        "knot_neg_log_df": knot_neg_log_df,
    }


def curve_discount_factor(curve, t):
    """Evaluate discount factor P(t) for scalar or NumPy array t >= 0."""
    is_scalar = np.ndim(t) == 0
    t_arr = np.array([float(t)], dtype=np.float64) if is_scalar else np.asarray(t, dtype=np.float64)

    if curve["mode"] == "zero_rates":
        z_arr = np.interp(t_arr, curve["pillar_tenors"], curve["pillar_rates"])
        df_arr = np.exp(-z_arr * t_arr)
    else:
        neg_log_df = np.interp(t_arr, curve["knot_t"], curve["knot_neg_log_df"])
        # Flat forward extrapolation beyond the last pillar if requested
        t_max = float(curve["knot_t"][-1])
        if np.any(t_arr > t_max):
            tail_fwd = (
                (curve["knot_neg_log_df"][-1] - curve["knot_neg_log_df"][-2])
                / (curve["knot_t"][-1] - curve["knot_t"][-2])
            )
            neg_log_df = np.where(
                t_arr > t_max,
                curve["knot_neg_log_df"][-1] + tail_fwd * (t_arr - t_max),
                neg_log_df,
            )
        df_arr = np.exp(-neg_log_df)

    df_arr = np.where(t_arr <= 0.0, 1.0, df_arr)
    return float(df_arr[0]) if is_scalar else df_arr


def curve_zero_rate(curve, t):
    """Continuously compounded zero rate z(t) = -ln(P(t)) / t."""
    is_scalar = np.ndim(t) == 0
    t_arr = np.array([float(t)], dtype=np.float64) if is_scalar else np.asarray(t, dtype=np.float64)
    df_arr = curve_discount_factor(curve, t_arr)

    small = t_arr <= 1e-10
    t_safe = np.where(small, 1.0, t_arr)
    z_arr = np.where(small, float(curve["knot_z"][0]), -np.log(np.maximum(df_arr, 1e-300)) / t_safe)
    return float(z_arr[0]) if is_scalar else z_arr


def curve_instantaneous_forward(curve, t_grid):
    """Numerical instantaneous forward rate f(t) = -d/dt ln P(t) on a dense grid."""
    t_arr = np.asarray(t_grid, dtype=np.float64)
    dt_eps = 1e-4
    t_hi = t_arr + dt_eps
    t_lo = np.maximum(0.0, t_arr - dt_eps)
    df_hi = curve_discount_factor(curve, t_hi)
    df_lo = curve_discount_factor(curve, t_lo)
    span = t_hi - t_lo
    return -(np.log(np.maximum(df_hi, 1e-300)) - np.log(np.maximum(df_lo, 1e-300))) / span


def price_vanilla_swap(curve, notional, fixed_rate_dec, maturity_yr, freq=2, direction="payer"):
    """
    Value a plain-vanilla spot-starting interest rate swap on payment schedule
    t_i = i / freq (i = 1, ..., n).

    Computes:
      - Fixed leg PV = N * K * sum(alpha_i * P(t_i))
      - Floating leg PV explicitly from forward rates: N * sum(alpha_i * L_i * P(t_i))
      - Floating leg identity PV = N * (1 - P(T_n))
      - Par swap rate S_par = (1 - P(T_n)) / Annuity
      - Net swap PV (Payer = Flt - Fix; Receiver = Fix - Flt)
      - Analytical parallel continuous zero-rate DV01 (+1 bp shift)
    """
    n_periods = int(round(float(maturity_yr) * int(freq)))
    alpha = 1.0 / float(freq)
    pay_dates = np.arange(1, n_periods + 1, dtype=np.float64) * alpha
    dfs = curve_discount_factor(curve, pay_dates)

    prev_dfs = np.concatenate([[1.0], dfs[:-1]])
    fwd_rates = (prev_dfs / dfs - 1.0) / alpha

    annuity = float(np.sum(alpha * dfs))
    df_tn = float(dfs[-1])

    fix_cfs = notional * fixed_rate_dec * alpha * np.ones(n_periods, dtype=np.float64)
    flt_cfs = notional * fwd_rates * alpha

    fix_pvs = fix_cfs * dfs
    flt_pvs = flt_cfs * dfs

    pv_fix = float(np.sum(fix_pvs))
    pv_flt_cf = float(np.sum(flt_pvs))
    pv_flt_identity = float(notional * (1.0 - df_tn))

    par_rate = (1.0 - df_tn) / annuity if annuity > 0.0 else 0.0
    sign = 1.0 if direction == "payer" else -1.0

    npv = sign * (pv_flt_cf - pv_fix)
    net_cf_pvs = sign * (flt_pvs - fix_pvs)

    # Fixed-coupon PV01 (dollar change per +1 bp change in fixed coupon K)
    coupon_pv01 = float(notional * annuity * 1e-4)

    # Exact analytical DV01 for a +1 bp (+1e-4) parallel shift in continuous zero rates
    # d/dz [N*(1 - P(T_n) - K*sum(alpha*P(t_i)))] = N*(T_n*P(T_n) + K*sum(alpha*t_i*P(t_i)))
    d_payer_dz = float(
        notional * (float(pay_dates[-1]) * df_tn + fixed_rate_dec * np.sum(alpha * pay_dates * dfs))
    )
    dv01_zero_analytic = sign * d_payer_dz * 1e-4

    return {
        "n_periods": n_periods,
        "alpha": alpha,
        "pay_dates": pay_dates,
        "dfs": dfs,
        "fwd_rates": fwd_rates,
        "fix_cfs": fix_cfs,
        "flt_cfs": flt_cfs,
        "fix_pvs": fix_pvs,
        "flt_pvs": flt_pvs,
        "net_cf_pvs": net_cf_pvs,
        "annuity": annuity,
        "df_tn": df_tn,
        "pv_fix": pv_fix,
        "pv_flt_cf": pv_flt_cf,
        "pv_flt_identity": pv_flt_identity,
        "par_rate": par_rate,
        "npv": npv,
        "coupon_pv01": coupon_pv01,
        "dv01_zero_analytic": dv01_zero_analytic,
    }


def compute_swap_dv01_by_bump(
    pillar_tenors,
    pillar_rates_dec,
    mode,
    freq,
    notional,
    fixed_rate_dec,
    maturity_yr,
    direction="payer",
    bump_bp=1.0,
):
    """
    Compute signed Swap DV01 (dollar change per +1 bp parallel upward curve shift)
    via central, forward, and fine-step finite-difference bumps on the input curve,
    plus Key-Rate DV01 (KR01) for every individual pillar.
    """
    p_r = np.asarray(pillar_rates_dec, dtype=np.float64)
    delta = float(bump_bp) * 1e-4

    base_curve = build_curve(pillar_tenors, p_r, mode=mode, freq=freq)
    up_curve = build_curve(pillar_tenors, p_r + delta, mode=mode, freq=freq)
    dn_curve = build_curve(pillar_tenors, p_r - delta, mode=mode, freq=freq)

    base_swap = price_vanilla_swap(base_curve, notional, fixed_rate_dec, maturity_yr, freq, direction)
    up_swap = price_vanilla_swap(up_curve, notional, fixed_rate_dec, maturity_yr, freq, direction)
    dn_swap = price_vanilla_swap(dn_curve, notional, fixed_rate_dec, maturity_yr, freq, direction)

    dv01_central = (up_swap["npv"] - dn_swap["npv"]) / (2.0 * float(bump_bp))
    dv01_forward = (up_swap["npv"] - base_swap["npv"]) / float(bump_bp)
    dv01_backward = (base_swap["npv"] - dn_swap["npv"]) / float(bump_bp)

    # Fine-step finite difference (0.01 bp) scaled to 1 bp for high-precision derivative reference
    fine_bp = 0.01
    fine_delta = fine_bp * 1e-4
    up_fine = build_curve(pillar_tenors, p_r + fine_delta, mode=mode, freq=freq)
    dn_fine = build_curve(pillar_tenors, p_r - fine_delta, mode=mode, freq=freq)
    v_up_fine = price_vanilla_swap(up_fine, notional, fixed_rate_dec, maturity_yr, freq, direction)["npv"]
    v_dn_fine = price_vanilla_swap(dn_fine, notional, fixed_rate_dec, maturity_yr, freq, direction)["npv"]
    dv01_fine = (v_up_fine - v_dn_fine) / (2.0 * fine_bp)

    # Zero-rate parallel bump (directly bumping continuous zero rates of base_curve at payment dates)
    pay_dates = base_swap["pay_dates"]
    base_zeros = curve_zero_rate(base_curve, pay_dates)
    dfs_z_up = np.exp(-(base_zeros + delta) * pay_dates)
    dfs_z_dn = np.exp(-(base_zeros - delta) * pay_dates)
    sign = 1.0 if direction == "payer" else -1.0
    alpha = base_swap["alpha"]

    v_z_up = sign * notional * ((1.0 - float(dfs_z_up[-1])) - fixed_rate_dec * float(np.sum(alpha * dfs_z_up)))
    v_z_dn = sign * notional * ((1.0 - float(dfs_z_dn[-1])) - fixed_rate_dec * float(np.sum(alpha * dfs_z_dn)))
    dv01_zero_fd = (v_z_up - v_z_dn) / (2.0 * float(bump_bp))

    # Key-Rate DV01 (KR01) by bumping each pillar individually by +/- 1 bp
    kr01 = np.empty(len(p_r), dtype=np.float64)
    for idx in range(len(p_r)):
        r_up = p_r.copy()
        r_dn = p_r.copy()
        r_up[idx] += delta
        r_dn[idx] -= delta
        c_up = build_curve(pillar_tenors, r_up, mode=mode, freq=freq)
        c_dn = build_curve(pillar_tenors, r_dn, mode=mode, freq=freq)
        v_u = price_vanilla_swap(c_up, notional, fixed_rate_dec, maturity_yr, freq, direction)["npv"]
        v_d = price_vanilla_swap(c_dn, notional, fixed_rate_dec, maturity_yr, freq, direction)["npv"]
        kr01[idx] = (v_u - v_d) / (2.0 * float(bump_bp))

    return {
        "dv01_central": float(dv01_central),
        "dv01_forward": float(dv01_forward),
        "dv01_backward": float(dv01_backward),
        "dv01_fine": float(dv01_fine),
        "dv01_zero_fd": float(dv01_zero_fd),
        "dv01_zero_analytic": float(base_swap["dv01_zero_analytic"]),
        "kr01": kr01,
        "kr01_sum": float(np.sum(kr01)),
    }


def price_fra(curve, notional, fra_rate_dec, t1, t2, direction="payer"):
    """
    Price a Forward Rate Agreement (FRA T1 x T2) both via the standard FRA formula
    and explicitly as a 1-period forward-starting interest rate swap.
    """
    tau = float(t2) - float(t1)
    df1 = curve_discount_factor(curve, float(t1))
    df2 = curve_discount_factor(curve, float(t2))
    fwd_rate = (df1 / df2 - 1.0) / tau
    sign = 1.0 if direction == "payer" else -1.0

    # Standard FRA formula (settled in advance at T1, discounted by P(T1), equals arrears at T2)
    pv_fra_formula = sign * notional * ((tau * (fwd_rate - fra_rate_dec)) / (1.0 + tau * fwd_rate)) * df1

    # Explicit 1-period forward-starting swap decomposition
    pv_1p_fix = notional * fra_rate_dec * tau * df2
    pv_1p_flt_cf = notional * fwd_rate * tau * df2
    pv_1p_flt_id = notional * (df1 - df2)
    pv_1p_swap = sign * (pv_1p_flt_cf - pv_1p_fix)

    return {
        "t1": float(t1),
        "t2": float(t2),
        "tau": tau,
        "df1": df1,
        "df2": df2,
        "fwd_rate": fwd_rate,
        "pv_fra_formula": float(pv_fra_formula),
        "pv_1p_fix": float(pv_1p_fix),
        "pv_1p_flt_cf": float(pv_1p_flt_cf),
        "pv_1p_flt_id": float(pv_1p_flt_id),
        "pv_1p_swap": float(pv_1p_swap),
        "equiv_err": abs(float(pv_fra_formula) - float(pv_1p_swap)),
    }


def compute_fra_dv01(pillar_tenors, pillar_rates_dec, mode, freq, notional, fra_rate_dec, t1, t2, direction):
    """Central +/- 1 bp parallel curve bump DV01 for a FRA."""
    p_r = np.asarray(pillar_rates_dec, dtype=np.float64)
    delta = 1e-4
    c_up = build_curve(pillar_tenors, p_r + delta, mode=mode, freq=freq)
    c_dn = build_curve(pillar_tenors, p_r - delta, mode=mode, freq=freq)
    v_up = price_fra(c_up, notional, fra_rate_dec, t1, t2, direction)["pv_fra_formula"]
    v_dn = price_fra(c_dn, notional, fra_rate_dec, t1, t2, direction)["pv_fra_formula"]
    return 0.5 * (v_up - v_dn)


def simulate_rate_shocks_seed42(
    base_swap,
    base_curve,
    notional,
    fixed_rate_dec,
    direction,
    shock_vol_bps=75.0,
    n_paths=SHOCK_PATHS,
    seed=SHOCK_SEED,
):
    """
    Seed-fixed simulation of parallel zero-rate shocks to compare exact full-revaluation
    swap P&L against the linear DV01 approximation (illustrating swap convexity).
    """
    rng = np.random.default_rng(int(seed))
    shocks_bp = rng.normal(0.0, float(shock_vol_bps), size=int(n_paths))
    shocks_dec = shocks_bp * 1e-4

    pay_dates = base_swap["pay_dates"]
    base_zeros = curve_zero_rate(base_curve, pay_dates)
    alpha = base_swap["alpha"]
    sign = 1.0 if direction == "payer" else -1.0

    # Vectorized exact revaluation across all n_paths parallel shocks
    shifted_dfs = np.exp(-(base_zeros[None, :] + shocks_dec[:, None]) * pay_dates[None, :])
    flt_vals = notional * (1.0 - shifted_dfs[:, -1])
    fix_vals = notional * fixed_rate_dec * alpha * np.sum(shifted_dfs, axis=1)
    reval_npvs = sign * (flt_vals - fix_vals)
    exact_pnl = reval_npvs - base_swap["npv"]

    linear_pnl = base_swap["dv01_zero_analytic"] * shocks_bp
    convexity_diff = exact_pnl - linear_pnl
    return {
        "shocks_bp": shocks_bp,
        "exact_pnl": exact_pnl,
        "linear_pnl": linear_pnl,
        "convexity_diff": convexity_diff,
        "var_95": float(-np.percentile(exact_pnl, 5.0)),
        "mean_conv": float(np.mean(convexity_diff)),
    }


# =============================================================================
# 2. Bilingual Copy Dictionary (English & Simplified Chinese — Strictly Symmetric)
# =============================================================================

TEXT = {
    "en": {
        "page_title": "#12 · Interest Rate Swaps",
        "title": "#12 · Interest Rate Swaps",
        "subtitle": (
            "Bootstrap discount factors from par swap rates or specify zero rates directly, "
            "value plain-vanilla interest rate swaps and FRAs, compute parallel and key-rate DV01, "
            "and audit live mathematical verification checks."
        ),
        "lang_label": "Language / 语言",
        "intro_expander": "Plain-Language Guide: How Interest Rate Swaps, DV01 & FRAs Work",
        "intro_body": (
            "A **plain-vanilla interest rate swap (IRS)** exchanges a stream of **fixed-rate** coupon payments "
            "for a stream of **floating-rate** payments tied to a benchmark rate on the same notional principal $N$:\n\n"
            "- **Payer Swap**: You *pay* the fixed rate $K$ and *receive* the floating rate. You benefit when interest rates rise.\n"
            "- **Receiver Swap**: You *receive* the fixed rate $K$ and *pay* the floating rate. You benefit when interest rates fall.\n"
            "- **Why Floating Leg PV = $N(1 - DF(T_n))$**: Under single-curve discounting, each projected forward cash flow "
            "discounts back to $P(t_{i-1}) - P(t_i)$. Summing across all periods telescopes cleanly to $1 - P(T_n)$.\n"
            "- **Par Swap Rate**: The unique fixed rate $S_{\\text{par}} = \\frac{1 - P(T_n)}{\\sum \\alpha_i P(t_i)}$ that makes the swap "
            "worth exactly zero at inception.\n"
            "- **DV01**: The dollar change in swap value when the yield curve shifts upward by **1 basis point (+0.01%)**.\n"
            "- **FRA (Forward Rate Agreement)**: Simply a **1-period forward-starting swap** locking in a rate over a single future window $[T_1, T_2]$."
        ),
        "sidebar_header": "Curve, Swap & FRA Controls",
        "presets_label": "Quick Yield Curve Presets",
        "preset_normal": "Normal Upward Curve",
        "preset_inverted": "Inverted Curve",
        "preset_flat": "Flat Curve (4.25%)",
        "curve_mode_label": "Yield Curve Input Mode",
        "mode_bootstrap": "Bootstrap from Par Rates",
        "mode_zero": "Direct Zero Rates (Cont.)",
        "swap_params_header": "Plain-Vanilla Swap Terms",
        "swap_direction": "Swap Position",
        "dir_payer": "Payer (Pay Fixed / Rec Float)",
        "dir_receiver": "Receiver (Rec Fixed / Pay Float)",
        "notional_label": "Notional Principal (N)",
        "maturity_label": "Swap Maturity T_n (years)",
        "freq_label": "Payment Frequency",
        "freq_annual": "Annual (1x / yr)",
        "freq_semi": "Semi-Annual (2x / yr)",
        "freq_quart": "Quarterly (4x / yr)",
        "fixed_rate_label": "Contract Fixed Rate K (%)",
        "btn_set_par": "Set Fixed Rate = Par Rate",
        "btn_set_par_help": "Sets K equal to the current par swap rate so Swap NPV becomes 0.",
        "fra_sidebar_header": "FRA Special-Case Terms",
        "fra_t1_label": "FRA Start T₁ (years)",
        "fra_t2_label": "FRA End T₂ (years)",
        "fra_rate_label": "FRA Contract Rate K_FRA (%)",
        "btn_set_fra_par": "Set FRA Rate = Fair Forward",
        "shock_vol_label": "Rate Shock Vol (bps, Seed 42)",
        "sec1_header": "1. Editable Yield Curve & Bootstrapped Discount Factors",
        "sec1_help_bootstrap": (
            "Enter market deposit/par swap rates (%) at standard pillars below. "
            "Discount factors P(t) and implied continuous zero rates are bootstrapped sequentially on the swap schedule."
        ),
        "sec1_help_zero": (
            "Enter continuously compounded zero-coupon rates (%) at standard pillars below. "
            "Discount factors P(t) = exp(-z(t)·t) are evaluated directly."
        ),
        "col_pillar": "Pillar",
        "col_tenor": "Tenor (yr)",
        "col_input_par": "Par Rate (%)",
        "col_input_zero": "Zero Rate (%)",
        "col_boot_df": "Discount Factor P(t)",
        "col_boot_zero": "Implied Zero (%)",
        "err_notional": "Notional principal must be strictly positive (N > 0).",
        "err_curve_invalid": (
            "Bootstrapping produced a non-positive discount factor (extreme par rates). "
            "Lower the long-end rates or load a preset curve."
        ),
        "err_fra_tenors": "FRA end time T₂ must be strictly greater than FRA start time T₁ (0 <= T₁ < T₂ <= 20).",
        "sec2_header": "2. Interest Rate Swap Valuation & Sensitivity Snapshot",
        "metric_npv": "Swap Net PV",
        "metric_par_rate": "Par Swap Rate",
        "metric_pv_fix": "Fixed Leg PV",
        "metric_pv_flt": "Floating Leg PV",
        "metric_dv01": "Swap DV01 (+1 bp)",
        "metric_pv01": "Annuity PV01 (1 bp K)",
        "swap_summary_caption": (
            "Position: {direction} | Notional = {notional:,.0f} | Maturity = {mat}Y ({n_per} periods, α = {alpha:.2f} yr) | "
            "DF(T_n) = {df_tn:.6f} | Annuity A = {ann:.6f} | Spread (Par - K) = {spread:+.2f} bps"
        ),
        "cf_expander": "Inspect Period-by-Period Cash Flow & Discount Schedule",
        "cf_col_period": "#",
        "cf_col_date": "Pay Date (yr)",
        "cf_col_df": "DF P(t_i)",
        "cf_col_fwd": "Forward Rate (%)",
        "cf_col_fix_cf": "Fixed CF",
        "cf_col_flt_cf": "Projected Flt CF",
        "cf_col_net_pv": "Net Period PV",
        "sec3_header": "3. Yield Curve, Discount Factors & Key-Rate DV01 Profile",
        "sec3_desc": (
            "Left: Bootstrapped/input zero curve, par curve, and implied instantaneous forward curve. "
            "Right: Discount factor curve P(t) showing smooth decay from P(0) = 1."
        ),
        "kr01_sub": "Key-Rate DV01 (Pillar-by-Pillar +1 bp Sensitivities) & Net Cash Flow PVs",
        "kr01_caption": (
            "Parallel Curve Bump DV01 = {par_dv01:+,.2f} | Sum of Pillar Key-Rate DV01s = {sum_kr01:+,.2f} | "
            "Most risk concentrates at maturity pillar {mat}Y where the floating-leg principal 1 - DF(T_n) resets."
        ),
        "shock_expander": "Seed-42 Parallel Rate Shock Stress Test (Exact Revaluation vs. Linear DV01)",
        "shock_caption": (
            "5,000 normal parallel zero-rate shocks (seed=42, σ = {vol:.0f} bps): "
            "95% 1-Horizon VaR = {var95:,.2f} | Mean Convexity P&L (Exact - Linear DV01) = {conv:+,.2f}"
        ),
        "sec4_header": "4. Forward Rate Agreement (FRA) Pricing — Single-Period Swap Special Case",
        "sec4_desc": (
            "A {t1:g}Y × {t2:g}Y FRA locks in rate K_FRA = {k_fra:.2f}% over accrual τ = {tau:.2f} yr. "
            "It is mathematically identical to a 1-period forward-starting interest rate swap on [{t1:g}, {t2:g}]."
        ),
        "metric_fra_fwd": "Implied Forward Rate",
        "metric_fra_pv": "FRA Present Value",
        "metric_fra_1p_swap": "1-Period Swap PV",
        "metric_fra_dv01": "FRA DV01 (+1 bp)",
        "fra_tbl_item": "FRA Component / Equivalence Check",
        "fra_tbl_val": "Value",
        "fra_lbl_period": "Accrual Window [T₁, T₂] (τ)",
        "fra_lbl_dfs": "Discount Factors P(T₁) / P(T₂)",
        "fra_lbl_fwd": "Implied Fair Forward Rate F(T₁, T₂)",
        "fra_lbl_contract": "Contract FRA Rate K_FRA",
        "fra_lbl_pv_formula": "Standard FRA Formula PV (Settled in Advance)",
        "fra_lbl_1p_fix": "1-Period Forward Swap Fixed Leg PV",
        "fra_lbl_1p_flt": "1-Period Forward Swap Floating Leg PV = N·(P(T₁) - P(T₂))",
        "fra_lbl_1p_net": "1-Period Forward Swap Net PV",
        "fra_lbl_equiv_err": "|FRA Formula PV - 1-Period Swap PV|",
        "sec5_header": "5. Verification Panel — Reference Values & Error Checks",
        "verif_intro": (
            "This panel continuously audits three core fixed-income identities: "
            "(1) par swap value equals 0 at the par swap rate, "
            "(2) floating leg PV equals N·(1 - DF(T_n)) (unit notional: 1 - DF(T_n)), and "
            "(3) swap DV01 agrees closely with finite-difference curve bumps."
        ),
        "badge_pass": "PASS",
        "badge_fail": "CHECK / FAIL",
        "verif_metric": "Verification Check",
        "verif_ref": "Reference / Target",
        "verif_computed": "Computed Value",
        "verif_error": "Absolute Error",
        "verif_status": "Status",
        "check1_title": "Check 1 — Par Swap Value = 0 at the Par Swap Rate",
        "check1_desc": (
            "Re-prices both Payer and Receiver swaps at K = S_par ({par:.4f}%) and the FRA at K_FRA = F(T₁, T₂), "
            "confirming zero initial value to machine precision."
        ),
        "lbl_c1_payer": "Payer Swap NPV at Par Rate (K = S_par)",
        "lbl_c1_receiver": "Receiver Swap NPV at Par Rate (K = S_par)",
        "lbl_c1_fra": "FRA Present Value at Fair Forward Rate (K_FRA = F)",
        "lbl_c1_boot_reprice": "Max Pillar Par-Rate Bootstrap Re-Pricing Error",
        "check2_title": "Check 2 — Floating Leg = 1 - DF(T_n) Identity Check",
        "check2_desc": (
            "Compares explicit summation of discounted projected forward cash flows Σ α_i·L_i·P(t_i) "
            "against the exact telescoping identity 1 - DF(T_n) (both per unit notional and scaled by N)."
        ),
        "lbl_c2_unit": "Unit-Notional Floating Leg: Σ α_i·L_i·P(t_i) vs 1 - DF(T_n)",
        "lbl_c2_notional": "Notional-Scaled Floating Leg PV vs N·(1 - DF(T_n))",
        "lbl_c2_fra_flt": "FRA Single-Period Floating Leg vs N·(P(T₁) - P(T₂))",
        "check3_title": "Check 3 — Swap DV01 vs. Finite-Difference Bump Agreement",
        "check3_desc": (
            "Cross-checks analytical zero-rate DV01 against central ±1 bp finite-difference bumps, compares "
            "input-curve ±1 bp bumps against fine-step ±0.01 bp and one-sided +1 bp bumps, and verifies KR01 additivity."
        ),
        "lbl_c3_zero_analytic": "Analytical Zero-Shift DV01 vs. Central ±1 bp Zero Bump",
        "lbl_c3_input_fine": "Input-Curve Central ±1 bp Bump vs. Fine ±0.01 bp Bump",
        "lbl_c3_input_onesided": "Input-Curve Central ±1 bp Bump vs. Forward +1 bp Bump",
        "lbl_c3_kr01_sum": "Parallel Curve Bump DV01 vs. Sum of Key-Rate DV01s (Σ KR01)",
        "lbl_c3_coupon_pv01": "Fixed-Coupon Annuity PV01 vs. +1 bp Fixed-Rate Bump",
        "cjk_font_fallback_note": "Note: Plot axes use English/symbolic labels because no CJK font was detected on this system.",
    },
    "zh": {
        "page_title": "#12 · 利率互换定价",
        "title": "#12 · 利率互换定价",
        "subtitle": (
            "支持由平价利率自举（Bootstrap）贴现因子或直接输入零息利率，对标准利率互换与远期利率协议（FRA）定价，"
            "计算平行与关键期限 DV01，并实时核验三大固定收益理论恒等式。"
        ),
        "lang_label": "Language / 语言",
        "intro_expander": "通俗导读：利率互换、DV01 与 FRA 是如何定价的？",
        "intro_body": (
            "**标准利率互换（Plain-Vanilla IRS）**是在相同名义本金 $N$ 上，用一连串**固定利率**利息现金流交换一连串**浮动利率**利息现金流的合约：\n\n"
            "- **支付固定方（Payer Swap）**：支付固定利率 $K$、收取浮动利率。当市场利率上升时盈利。\n"
            "- **收取固定方（Receiver Swap）**：收取固定利率 $K$、支付浮动利率。当市场利率下降时盈利。\n"
            "- **为什么浮动端现值恒等于 $N(1 - DF(T_n))$**：在单曲线贴现框架下，每一期远期浮动利息贴现后恰好化简为 $P(t_{i-1}) - P(t_i)$，"
            "各期首尾相消后严格等于 $1 - P(T_n)$。\n"
            "- **平价互换利率（Par Swap Rate）**：令互换初始净现值为 0 的固定利率 $S_{\\text{par}} = \\frac{1 - P(T_n)}{\\sum \\alpha_i P(t_i)}$。\n"
            "- **DV01（基点价值）**：收益率曲线整体平行上移 **1 个基点（+0.01%）**时，互换净现值的变化金额。\n"
            "- **远期利率协议（FRA）**：本质上是一个仅包含单期 $[T_1, T_2]$ 的**单期远期起息利率互换**。"
        ),
        "sidebar_header": "收益率曲线、互换与 FRA 设置",
        "presets_label": "一键载入收益率曲线情景",
        "preset_normal": "正常向上曲线",
        "preset_inverted": "倒挂曲线",
        "preset_flat": "平坦曲线 (4.25%)",
        "curve_mode_label": "收益率曲线输入模式",
        "mode_bootstrap": "由平价利率自举贴现因子",
        "mode_zero": "直接输入连续复利零息利率",
        "swap_params_header": "标准利率互换合约条款",
        "swap_direction": "互换头寸方向",
        "dir_payer": "支付固定 / 收取浮动 (Payer)",
        "dir_receiver": "收取固定 / 支付浮动 (Receiver)",
        "notional_label": "名义本金 (N)",
        "maturity_label": "互换期限 T_n（年）",
        "freq_label": "付息频率",
        "freq_annual": "按年付息（1 次/年）",
        "freq_semi": "按半年付息（2 次/年）",
        "freq_quart": "按季付息（4 次/年）",
        "fixed_rate_label": "合约固定利率 K (%)",
        "btn_set_par": "将固定利率设为平价利率",
        "btn_set_par_help": "自动将 K 设为当前平价互换利率，使互换净现值归零。",
        "fra_sidebar_header": "FRA 特例合约条款",
        "fra_t1_label": "FRA 起息日 T₁（年）",
        "fra_t2_label": "FRA 到期日 T₂（年）",
        "fra_rate_label": "FRA 合约利率 K_FRA (%)",
        "btn_set_fra_par": "将 FRA 利率设为公平远期利率",
        "shock_vol_label": "利率冲击波动率（bps，Seed 42）",
        "sec1_header": "1. 可编辑收益率曲线与自举贴现因子",
        "sec1_help_bootstrap": "在下方输入各标准期限的市场平价利率（%），系统沿互换付息网格顺序自举贴现因子 P(t) 与隐含零息利率。",
        "sec1_help_zero": "在下方直接输入各标准期限的连续复利零息利率（%），系统直接计算贴现因子 P(t) = exp(-z(t)·t)。",
        "col_pillar": "期限节点",
        "col_tenor": "年数 (yr)",
        "col_input_par": "平价利率 (%)",
        "col_input_zero": "零息利率 (%)",
        "col_boot_df": "贴现因子 P(t)",
        "col_boot_zero": "隐含零息 (%)",
        "err_notional": "名义本金必须严格大于 0（N > 0）。",
        "err_curve_invalid": "自举过程出现非正贴现因子（输入利率过于极端），请调低长端利率或载入预设曲线。",
        "err_fra_tenors": "FRA 到期日 T₂ 必须严格大于起息日 T₁（0 <= T₁ < T₂ <= 20）。",
        "sec2_header": "2. 利率互换估值与风险敏感度概览",
        "metric_npv": "互换净现值 (NPV)",
        "metric_par_rate": "平价互换利率",
        "metric_pv_fix": "固定端现值",
        "metric_pv_flt": "浮动端现值",
        "metric_dv01": "互换 DV01 (+1 bp)",
        "metric_pv01": "年金 PV01 (1 bp 票息)",
        "swap_summary_caption": (
            "头寸：{direction} | 名义本金 = {notional:,.0f} | 期限 = {mat} 年（共 {n_per} 期，α = {alpha:.2f} 年）| "
            "DF(T_n) = {df_tn:.6f} | 年金因子 A = {ann:.6f} | 利差 (平价 - K) = {spread:+.2f} bps"
        ),
        "cf_expander": "展开查看逐期现金流与贴现明细表",
        "cf_col_period": "期数",
        "cf_col_date": "支付日 (年)",
        "cf_col_df": "贴现因子 P(t_i)",
        "cf_col_fwd": "远期利率 (%)",
        "cf_col_fix_cf": "固定现金流",
        "cf_col_flt_cf": "预期浮动现金流",
        "cf_col_net_pv": "当期净现值",
        "sec3_header": "3. 收益率曲线、贴现因子与关键期限 DV01 分布",
        "sec3_desc": (
            "左图：自举/输入零息曲线、平价利率节点与隐含瞬时远期利率曲线；"
            "右图：从 P(0) = 1 平滑衰减的贴现因子曲线 P(t)。"
        ),
        "kr01_sub": "关键期限 DV01（各节点单点 +1 bp 敏感度）与逐期净现值",
        "kr01_caption": (
            "曲线平行移动 DV01 = {par_dv01:+,.2f} | 各节点关键期限 DV01 之和 = {sum_kr01:+,.2f} | "
            "风险主要集中在到期节点 {mat} 年附近（对应浮动端 1 - DF(T_n) 本金重定价）。"
        ),
        "shock_expander": "Seed-42 平行利率冲击压力测试（精确重估 vs. 线性 DV01 近似）",
        "shock_caption": (
            "5,000 次正态平行零息利率冲击（seed=42, σ = {vol:.0f} bps）："
            "95% 风险价值 VaR = {var95:,.2f} | 平均凸性损益（精确重估 - 线性 DV01）= {conv:+,.2f}"
        ),
        "sec4_header": "4. 远期利率协议（FRA）定价 — 单期利率互换特例",
        "sec4_desc": (
            "{t1:g}Y × {t2:g}Y FRA 在计息区间 [{t1:g}, {t2:g}]（τ = {tau:.2f} 年）上锁定利率 K_FRA = {k_fra:.2f}%，"
            "在数学上完全等价于一份在 [{t1:g}, {t2:g}] 上运行的单期远期起息利率互换。"
        ),
        "metric_fra_fwd": "隐含公平远期利率",
        "metric_fra_pv": "FRA 现值",
        "metric_fra_1p_swap": "单期互换现值",
        "metric_fra_dv01": "FRA DV01 (+1 bp)",
        "fra_tbl_item": "FRA 要素 / 等价性核验",
        "fra_tbl_val": "数值",
        "fra_lbl_period": "计息区间 [T₁, T₂] (计息因子 τ)",
        "fra_lbl_dfs": "贴现因子 P(T₁) / P(T₂)",
        "fra_lbl_fwd": "隐含公平远期利率 F(T₁, T₂)",
        "fra_lbl_contract": "合约锁定利率 K_FRA",
        "fra_lbl_pv_formula": "标准 FRA 公式现值（前置结算）",
        "fra_lbl_1p_fix": "单期远期互换固定端现值",
        "fra_lbl_1p_flt": "单期远期互换浮动端现值 = N·(P(T₁) - P(T₂))",
        "fra_lbl_1p_net": "单期远期互换净现值",
        "fra_lbl_equiv_err": "|标准 FRA 现值 - 单期互换现值|",
        "sec5_header": "5. 数值验证面板 — 参考值与误差校验",
        "verif_intro": (
            "本面板实时检验利率互换定价的三项核心数学恒等式："
            "(1) 平价利率下互换净现值严格等于 0；"
            "(2) 浮动端现值恒等于 N·(1 - DF(T_n))（单位本金为 1 - DF(T_n)）；"
            "(3) 互换解析 DV01 与曲线有限差分扰动高度一致。"
        ),
        "badge_pass": "通过 PASS",
        "badge_fail": "异常 / 未通过",
        "verif_metric": "校验项 / 指标",
        "verif_ref": "参考值 / 理论目标",
        "verif_computed": "计算结果",
        "verif_error": "绝对误差",
        "verif_status": "状态",
        "check1_title": "校验 1 — 平价利率下互换价值 = 0",
        "check1_desc": "在平价互换利率 K = S_par（{par:.4f}%）下重算支付方与收取方互换，并在公平远期利率下重算 FRA，检验初始价值归零。",
        "lbl_c1_payer": "平价利率下支付固定方互换 NPV (K = S_par)",
        "lbl_c1_receiver": "平价利率下收取固定方互换 NPV (K = S_par)",
        "lbl_c1_fra": "公平远期利率下 FRA 现值 (K_FRA = F)",
        "lbl_c1_boot_reprice": "全部自举节点平价利率最大回代误差",
        "check2_title": "校验 2 — 浮动端现值 = 1 - DF(T_n) 恒等式检验",
        "check2_desc": "对比逐期远期浮动现金流贴现求和 Σ α_i·L_i·P(t_i) 与首尾相消解析恒等式 1 - DF(T_n)（单位本金与名义本金口径）。",
        "lbl_c2_unit": "单位本金浮动端：Σ α_i·L_i·P(t_i) vs 1 - DF(T_n)",
        "lbl_c2_notional": "名义本金浮动端现值 vs N·(1 - DF(T_n))",
        "lbl_c2_fra_flt": "FRA 单期浮动端现值 vs N·(P(T₁) - P(T₂))",
        "check3_title": "校验 3 — 互换 DV01 与有限差分曲线扰动一致性检验",
        "check3_desc": "交叉核验解析零息 DV01 与 ±1 bp 中心差分扰动、输入曲线 ±1 bp 与 ±0.01 bp 精细差分、单边 +1 bp 扰动及关键期限 DV01 可加性。",
        "lbl_c3_zero_analytic": "解析零息移位 DV01 vs. ±1 bp 中心零息差分",
        "lbl_c3_input_fine": "输入曲线 ±1 bp 中心差分 vs. ±0.01 bp 精细差分",
        "lbl_c3_input_onesided": "输入曲线 ±1 bp 中心差分 vs. +1 bp 单边前向差分",
        "lbl_c3_kr01_sum": "平行曲线扰动 DV01 vs. 关键期限 DV01 之和 (Σ KR01)",
        "lbl_c3_coupon_pv01": "固定票息年金 PV01 vs. 固定利率 +1 bp 差分",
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


def plot_curve_and_discounts(curve, swap_res, maturity_yr, use_zh_labels):
    """Dual-panel chart: (Left) Zero, Forward & Par rates; (Right) Discount factors P(t)."""
    t_dense = np.linspace(0.05, 20.0, 320)
    z_dense = curve_zero_rate(curve, t_dense) * 100.0
    f_dense = curve_instantaneous_forward(curve, t_dense) * 100.0
    df_dense = curve_discount_factor(curve, t_dense)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.4), dpi=120)

    # Left: Rates
    ax1.plot(
        t_dense,
        z_dense,
        color="#2563EB",
        linewidth=2.3,
        label=("连续复利零息曲线 z(t)" if use_zh_labels else "Continuous Zero Curve z(t)"),
    )
    ax1.plot(
        t_dense,
        f_dense,
        color="#DC2626",
        linewidth=1.8,
        linestyle="--",
        alpha=0.88,
        label=("隐含瞬时远期利率 f(t)" if use_zh_labels else "Implied Forward Curve f(t)"),
    )
    lbl_pts = (
        ("输入平价利率节点" if curve["mode"] == "par_bootstrap" else "输入零息利率节点")
        if use_zh_labels
        else ("Input Par Rate Pillars" if curve["mode"] == "par_bootstrap" else "Input Zero Rate Pillars")
    )
    ax1.scatter(
        curve["pillar_tenors"],
        curve["pillar_rates"] * 100.0,
        color="#111827",
        s=50,
        zorder=5,
        label=lbl_pts,
    )
    ax1.scatter(
        [maturity_yr],
        [swap_res["par_rate"] * 100.0],
        marker="*",
        s=190,
        color="#059669",
        edgecolors="#064E3B",
        zorder=6,
        label=(
            f"{maturity_yr:g}Y 平价互换利率 = {swap_res['par_rate'] * 100.0:.2f}%"
            if use_zh_labels
            else f"{maturity_yr:g}Y Par Swap Rate = {swap_res['par_rate'] * 100.0:.2f}%"
        ),
    )

    ax1.set_title(
        "收益率曲线：零息利率、输入节点与隐含远期"
        if use_zh_labels
        else "Yield Curve: Zero Rates, Input Pillars & Implied Forwards",
        fontsize=11,
        fontweight="bold",
    )
    ax1.set_xlabel("期限（年）" if use_zh_labels else "Maturity (Years)")
    ax1.set_ylabel("年化利率 (%)" if use_zh_labels else "Annualized Rate (%)")
    ax1.grid(True, linestyle=":", alpha=0.55)
    ax1.legend(frameon=True, fontsize=8.0)

    # Right: Discount factors
    ax2.plot(
        t_dense,
        df_dense,
        color="#059669",
        linewidth=2.3,
        label=("贴现因子曲线 P(t)" if use_zh_labels else "Discount Factor Curve P(t)"),
    )
    ax2.scatter(
        swap_res["pay_dates"],
        swap_res["dfs"],
        color="#2563EB",
        s=28,
        zorder=5,
        label=("互换付息日 DF" if use_zh_labels else "Swap Payment Date DFs"),
    )
    ax2.scatter(
        [maturity_yr],
        [swap_res["df_tn"]],
        color="#DC2626",
        s=70,
        zorder=6,
        label=f"DF({maturity_yr:g}Y) = {swap_res['df_tn']:.4f}",
    )
    ax2.set_title(
        "自举 / 零息贴现因子曲线 P(t)" if use_zh_labels else "Discount Factor Curve P(t)",
        fontsize=11,
        fontweight="bold",
    )
    ax2.set_xlabel("期限（年）" if use_zh_labels else "Maturity (Years)")
    ax2.set_ylabel("贴现因子 P(t)" if use_zh_labels else "Discount Factor P(t)")
    ax2.set_ylim(0.0, 1.05)
    ax2.grid(True, linestyle=":", alpha=0.55)
    ax2.legend(frameon=True, fontsize=8.2)

    fig.tight_layout()
    return fig


def plot_kr01_and_cashflows(kr01, swap_res, use_zh_labels):
    """Dual-panel chart: (Left) Key-Rate DV01 by pillar; (Right) Period net cash flow PVs."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.1), dpi=120)

    # Left: Key-Rate DV01 bar chart
    x_p = np.arange(len(CURVE_LABELS))
    colors_kr = ["#2563EB" if v >= 0.0 else "#DC2626" for v in kr01]
    ax1.bar(x_p, kr01, color=colors_kr, width=0.62, alpha=0.90)
    ax1.axhline(0.0, color="#374151", linewidth=1.0)
    ax1.set_xticks(x_p)
    ax1.set_xticklabels(CURVE_LABELS, fontsize=8.8)
    ax1.set_title(
        "关键期限 DV01 分布（各节点 +1 bp 变动）"
        if use_zh_labels
        else "Key-Rate DV01 by Curve Pillar (+1 bp Bump)",
        fontsize=10.8,
        fontweight="bold",
    )
    ax1.set_xlabel("曲线期限节点" if use_zh_labels else "Curve Pillar")
    ax1.set_ylabel("ΔNPV (+1 bp)")
    ax1.grid(True, axis="y", linestyle=":", alpha=0.55)

    # Right: Period-by-period Net Cash Flow PVs
    dates = swap_res["pay_dates"]
    net_pvs = swap_res["net_cf_pvs"]
    bar_w = max(0.08, 0.55 * swap_res["alpha"])
    colors_cf = ["#059669" if v >= 0.0 else "#EF4444" for v in net_pvs]
    ax2.bar(dates, net_pvs, width=bar_w, color=colors_cf, alpha=0.88)
    ax2.axhline(0.0, color="#374151", linewidth=1.0)
    ax2.set_title(
        "各付息期净现金流现值" if use_zh_labels else "Net Cash Flow Present Value by Payment Date",
        fontsize=10.8,
        fontweight="bold",
    )
    ax2.set_xlabel("支付时间（年）" if use_zh_labels else "Payment Date (Years)")
    ax2.set_ylabel("当期净现值" if use_zh_labels else "Net Period PV")
    ax2.grid(True, axis="y", linestyle=":", alpha=0.55)

    fig.tight_layout()
    return fig


def plot_shock_stress(shock_res, use_zh_labels):
    """Compare Seed-42 exact swap revaluation P&L against linear DV01 approximation."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 3.7), dpi=120)

    order = np.argsort(shock_res["shocks_bp"])
    sx = shock_res["shocks_bp"][order]
    sy_exact = shock_res["exact_pnl"][order]
    sy_lin = shock_res["linear_pnl"][order]

    ax1.plot(
        sx,
        sy_exact,
        color="#2563EB",
        linewidth=2.3,
        label=("精确重估 P&L" if use_zh_labels else "Exact Revaluation P&L"),
    )
    ax1.plot(
        sx,
        sy_lin,
        color="#DC2626",
        linewidth=1.8,
        linestyle="--",
        label=("线性 DV01 近似" if use_zh_labels else "Linear DV01 Approximation"),
    )
    ax1.axhline(0.0, color="#6B7280", linewidth=0.9)
    ax1.axvline(0.0, color="#6B7280", linewidth=0.9)
    ax1.set_title(
        "平行利率冲击：精确重估 vs. 线性 DV01（凸性效应）"
        if use_zh_labels
        else "Parallel Rate Shock: Exact Revaluation vs. Linear DV01",
        fontsize=10.4,
        fontweight="bold",
    )
    ax1.set_xlabel("平行利率冲击 Δr (bps)" if use_zh_labels else "Parallel Rate Shock Δr (bps)")
    ax1.set_ylabel("互换损益 (P&L)" if use_zh_labels else "Swap P&L")
    ax1.grid(True, linestyle=":", alpha=0.55)
    ax1.legend(frameon=True, fontsize=8.2)

    ax2.hist(shock_res["exact_pnl"], bins=45, color="#2563EB", alpha=0.65, edgecolor="#FFFFFF")
    ax2.axvline(
        -shock_res["var_95"],
        color="#DC2626",
        linestyle="--",
        linewidth=1.8,
        label=f"95% VaR = {shock_res['var_95']:,.0f}",
    )
    ax2.set_title(
        "Seed-42 模拟互换损益分布（5,000 次冲击）"
        if use_zh_labels
        else "Simulated Swap P&L Distribution (Seed 42, N=5,000)",
        fontsize=10.4,
        fontweight="bold",
    )
    ax2.set_xlabel("互换损益 (P&L)" if use_zh_labels else "Swap P&L")
    ax2.set_ylabel("频数" if use_zh_labels else "Frequency")
    ax2.grid(True, linestyle=":", alpha=0.55)
    ax2.legend(frameon=True, fontsize=8.2)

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
# 5. Session State Initialization & Callbacks
# =============================================================================

def build_curve_from_state():
    """Helper to construct the active yield curve from current Streamlit session_state."""
    rates_dec = [float(st.session_state[f"curve_r_{i}"]) / 100.0 for i in range(len(CURVE_TENORS))]
    mode = st.session_state["inp_curve_mode"]
    freq = int(st.session_state["inp_freq"])
    return build_curve(CURVE_TENORS, rates_dec, mode=mode, freq=freq)


def init_session_state():
    """Initialize all persistent widget defaults cleanly."""
    defaults = {
        "lang": "en",
        "inp_curve_mode": "par_bootstrap",
        "inp_direction": "payer",
        "inp_notional": 1000000.0,
        "inp_maturity": 5,
        "inp_freq": 2,
        "inp_fixed_rate_pct": 4.25,
        "inp_fra_t1": 0.5,
        "inp_fra_t2": 1.0,
        "inp_fra_rate_pct": 4.00,
        "inp_shock_vol": 75.0,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val

    if "curve_initialized" not in st.session_state:
        for idx, r_pct in enumerate(CURVE_PRESETS_PCT["normal"]):
            st.session_state[f"curve_r_{idx}"] = float(r_pct)
        st.session_state["curve_initialized"] = True


def cb_load_curve_preset(preset_key):
    for idx, r_pct in enumerate(CURVE_PRESETS_PCT[preset_key]):
        st.session_state[f"curve_r_{idx}"] = float(r_pct)


def cb_set_par_rate():
    curve = build_curve_from_state()
    if not curve["valid"]:
        return
    swap = price_vanilla_swap(
        curve,
        float(st.session_state["inp_notional"]),
        float(st.session_state["inp_fixed_rate_pct"]) / 100.0,
        int(st.session_state["inp_maturity"]),
        int(st.session_state["inp_freq"]),
        st.session_state["inp_direction"],
    )
    st.session_state["inp_fixed_rate_pct"] = round(swap["par_rate"] * 100.0, 6)


def cb_set_fra_par():
    curve = build_curve_from_state()
    if not curve["valid"]:
        return
    t1 = float(st.session_state["inp_fra_t1"])
    t2 = float(st.session_state["inp_fra_t2"])
    if t2 <= t1:
        return
    fra = price_fra(
        curve,
        float(st.session_state["inp_notional"]),
        float(st.session_state["inp_fra_rate_pct"]) / 100.0,
        t1,
        t2,
        st.session_state["inp_direction"],
    )
    st.session_state["inp_fra_rate_pct"] = round(fra["fwd_rate"] * 100.0, 6)


# =============================================================================
# 6. Main Streamlit Application
# =============================================================================

def main():
    st.set_page_config(
        page_title="#12 · Interest Rate Swaps",
        page_icon="💱",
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
    freq_labels = {
        1: t["freq_annual"],
        2: t["freq_semi"],
        4: t["freq_quart"],
    }

    with st.sidebar:
        st.header(t["sidebar_header"])

        st.markdown(f"**{t['presets_label']}**")
        st.button(t["preset_normal"], on_click=cb_load_curve_preset, args=("normal",))
        st.button(t["preset_inverted"], on_click=cb_load_curve_preset, args=("inverted",))
        st.button(t["preset_flat"], on_click=cb_load_curve_preset, args=("flat",))

        st.divider()
        st.radio(
            t["curve_mode_label"],
            options=["par_bootstrap", "zero_rates"],
            format_func=lambda m: t["mode_bootstrap"] if m == "par_bootstrap" else t["mode_zero"],
            key="inp_curve_mode",
        )

        st.divider()
        st.subheader(t["swap_params_header"])
        st.selectbox(
            t["swap_direction"],
            options=["payer", "receiver"],
            format_func=lambda d: t["dir_payer"] if d == "payer" else t["dir_receiver"],
            key="inp_direction",
        )
        st.number_input(
            t["notional_label"],
            min_value=1000.0,
            max_value=1000000000.0,
            step=100000.0,
            format="%.0f",
            key="inp_notional",
        )
        st.select_slider(
            t["maturity_label"],
            options=[1, 2, 3, 5, 7, 10, 15, 20],
            key="inp_maturity",
        )
        st.selectbox(
            t["freq_label"],
            options=[1, 2, 4],
            format_func=lambda f: freq_labels[f],
            key="inp_freq",
        )
        st.number_input(
            t["fixed_rate_label"],
            min_value=-5.0,
            max_value=25.0,
            step=0.05,
            format="%.4f",
            key="inp_fixed_rate_pct",
        )
        st.button(
            t["btn_set_par"],
            on_click=cb_set_par_rate,
            help=t["btn_set_par_help"],
        )

        st.divider()
        st.subheader(t["fra_sidebar_header"])
        st.number_input(
            t["fra_t1_label"],
            min_value=0.0,
            max_value=19.5,
            step=0.25,
            format="%.2f",
            key="inp_fra_t1",
        )
        st.number_input(
            t["fra_t2_label"],
            min_value=0.25,
            max_value=20.0,
            step=0.25,
            format="%.2f",
            key="inp_fra_t2",
        )
        st.number_input(
            t["fra_rate_label"],
            min_value=-5.0,
            max_value=25.0,
            step=0.05,
            format="%.4f",
            key="inp_fra_rate_pct",
        )
        st.button(t["btn_set_fra_par"], on_click=cb_set_fra_par)

        st.divider()
        st.slider(t["shock_vol_label"], min_value=10.0, max_value=200.0, step=5.0, key="inp_shock_vol")

    curve_mode = st.session_state["inp_curve_mode"]
    direction = st.session_state["inp_direction"]
    notional = float(st.session_state["inp_notional"])
    maturity_yr = int(st.session_state["inp_maturity"])
    freq = int(st.session_state["inp_freq"])
    fixed_rate_dec = float(st.session_state["inp_fixed_rate_pct"]) / 100.0
    fra_t1 = float(st.session_state["inp_fra_t1"])
    fra_t2 = float(st.session_state["inp_fra_t2"])
    fra_rate_dec = float(st.session_state["inp_fra_rate_pct"]) / 100.0
    shock_vol = float(st.session_state["inp_shock_vol"])

    if notional <= 0.0:
        st.error(t["err_notional"])
        return

    # -------------------------------------------------------------------------
    # Section 1: Editable Yield Curve Inputs & Bootstrapped Discount Factors
    # -------------------------------------------------------------------------
    st.header(t["sec1_header"])
    st.caption(t["sec1_help_bootstrap"] if curve_mode == "par_bootstrap" else t["sec1_help_zero"])

    left_p, right_p = st.columns(2)
    input_rates_pct = []
    rate_col_hdr = t["col_input_par"] if curve_mode == "par_bootstrap" else t["col_input_zero"]

    for panel_idx, panel in enumerate((left_p, right_p)):
        start_i = panel_idx * 4
        end_i = start_i + 4
        with panel:
            hdr = st.columns([0.7, 0.8, 1.35])
            hdr[0].markdown(f"**{t['col_pillar']}**")
            hdr[1].markdown(f"**{t['col_tenor']}**")
            hdr[2].markdown(f"**{rate_col_hdr}**")
            for idx in range(start_i, end_i):
                rc = st.columns([0.7, 0.8, 1.35])
                rc[0].markdown(f"**{CURVE_LABELS[idx]}**")
                rc[1].markdown(f"`{CURVE_TENORS[idx]:g}`")
                val_pct = rc[2].number_input(
                    f"rate_{idx}",
                    min_value=-3.0,
                    max_value=20.0,
                    step=0.05,
                    format="%.3f",
                    key=f"curve_r_{idx}",
                    label_visibility="collapsed",
                )
                input_rates_pct.append(float(val_pct))

    pillar_rates_dec = np.array(input_rates_pct, dtype=np.float64) / 100.0
    curve = build_curve(CURVE_TENORS, pillar_rates_dec, mode=curve_mode, freq=freq)

    if not curve["valid"]:
        st.error(t["err_curve_invalid"])
        return

    # Display compact summary table of bootstrapped DFs and implied zero rates at pillars
    pillar_dfs = curve_discount_factor(curve, CURVE_TENORS)
    pillar_zeros = curve_zero_rate(curve, CURVE_TENORS)
    pillar_rows = [
        [
            CURVE_LABELS[i],
            f"{CURVE_TENORS[i]:g}",
            f"{input_rates_pct[i]:.3f}%",
            f"{float(pillar_dfs[i]):.6f}",
            f"{float(pillar_zeros[i]) * 100.0:.4f}%",
        ]
        for i in range(len(CURVE_TENORS))
    ]
    render_markdown_table(
        [t["col_pillar"], t["col_tenor"], rate_col_hdr, t["col_boot_df"], t["col_boot_zero"]],
        pillar_rows,
        alignments=["center", "right", "right", "right", "right"],
    )

    st.divider()

    # -------------------------------------------------------------------------
    # Section 2: Plain-Vanilla Swap Valuation & DV01 Snapshot
    # -------------------------------------------------------------------------
    st.header(t["sec2_header"])

    swap_res = price_vanilla_swap(
        curve, notional, fixed_rate_dec, maturity_yr, freq=freq, direction=direction
    )
    dv01_res = compute_swap_dv01_by_bump(
        CURVE_TENORS,
        pillar_rates_dec,
        curve_mode,
        freq,
        notional,
        fixed_rate_dec,
        maturity_yr,
        direction=direction,
        bump_bp=1.0,
    )

    m1, m2, m3, m4, m5, m6 = st.columns(6)
    m1.metric(t["metric_npv"], f"{swap_res['npv']:+,.2f}")
    m2.metric(t["metric_par_rate"], f"{swap_res['par_rate'] * 100.0:.4f}%")
    m3.metric(t["metric_pv_fix"], f"{swap_res['pv_fix']:,.2f}")
    m4.metric(t["metric_pv_flt"], f"{swap_res['pv_flt_cf']:,.2f}")
    m5.metric(t["metric_dv01"], f"{dv01_res['dv01_central']:+,.2f}")
    m6.metric(t["metric_pv01"], f"{swap_res['coupon_pv01']:,.2f}")

    dir_text = t["dir_payer"] if direction == "payer" else t["dir_receiver"]
    spread_bps = (swap_res["par_rate"] - fixed_rate_dec) * 1e4
    st.caption(
        t["swap_summary_caption"].format(
            direction=dir_text,
            notional=notional,
            mat=maturity_yr,
            n_per=swap_res["n_periods"],
            alpha=swap_res["alpha"],
            df_tn=swap_res["df_tn"],
            ann=swap_res["annuity"],
            spread=spread_bps,
        )
    )

    with st.expander(t["cf_expander"], expanded=False):
        cf_rows = []
        for idx in range(swap_res["n_periods"]):
            cf_rows.append(
                [
                    idx + 1,
                    f"{swap_res['pay_dates'][idx]:.2f}",
                    f"{swap_res['dfs'][idx]:.6f}",
                    f"{swap_res['fwd_rates'][idx] * 100.0:.4f}",
                    f"{swap_res['fix_cfs'][idx]:,.2f}",
                    f"{swap_res['flt_cfs'][idx]:,.2f}",
                    f"{swap_res['net_cf_pvs'][idx]:+,.2f}",
                ]
            )
        render_markdown_table(
            [
                t["cf_col_period"],
                t["cf_col_date"],
                t["cf_col_df"],
                t["cf_col_fwd"],
                t["cf_col_fix_cf"],
                t["cf_col_flt_cf"],
                t["cf_col_net_pv"],
            ],
            cf_rows,
            alignments=["right", "right", "right", "right", "right", "right", "right"],
        )

    st.divider()

    # -------------------------------------------------------------------------
    # Section 3: Yield Curve, Discount Factors, Key-Rate DV01 & Rate Shocks
    # -------------------------------------------------------------------------
    st.header(t["sec3_header"])
    st.markdown(t["sec3_desc"])

    fig_curve = plot_curve_and_discounts(curve, swap_res, maturity_yr, use_zh_plot)
    st.pyplot(fig_curve)
    plt.close(fig_curve)

    st.subheader(t["kr01_sub"])
    fig_kr = plot_kr01_and_cashflows(dv01_res["kr01"], swap_res, use_zh_plot)
    st.pyplot(fig_kr)
    plt.close(fig_kr)

    st.caption(
        t["kr01_caption"].format(
            par_dv01=dv01_res["dv01_central"],
            sum_kr01=dv01_res["kr01_sum"],
            mat=maturity_yr,
        )
    )

    with st.expander(t["shock_expander"], expanded=False):
        shock_res = simulate_rate_shocks_seed42(
            swap_res,
            curve,
            notional,
            fixed_rate_dec,
            direction,
            shock_vol_bps=shock_vol,
            n_paths=SHOCK_PATHS,
            seed=SHOCK_SEED,
        )
        st.caption(
            t["shock_caption"].format(
                vol=shock_vol,
                var95=shock_res["var_95"],
                conv=shock_res["mean_conv"],
            )
        )
        fig_shock = plot_shock_stress(shock_res, use_zh_plot)
        st.pyplot(fig_shock)
        plt.close(fig_shock)

    if lang == "zh" and not use_zh_plot:
        st.caption(t["cjk_font_fallback_note"])

    st.divider()

    # -------------------------------------------------------------------------
    # Section 4: FRA Pricing as a Special Case (1-Period Forward Swap)
    # -------------------------------------------------------------------------
    st.header(t["sec4_header"])

    fra_valid = (0.0 <= fra_t1 < fra_t2 <= 20.0)
    fra_res = None
    if not fra_valid:
        st.error(t["err_fra_tenors"])
    else:
        fra_res = price_fra(curve, notional, fra_rate_dec, fra_t1, fra_t2, direction=direction)
        fra_dv01 = compute_fra_dv01(
            CURVE_TENORS,
            pillar_rates_dec,
            curve_mode,
            freq,
            notional,
            fra_rate_dec,
            fra_t1,
            fra_t2,
            direction=direction,
        )

        st.markdown(
            t["sec4_desc"].format(
                t1=fra_t1,
                t2=fra_t2,
                k_fra=fra_rate_dec * 100.0,
                tau=fra_res["tau"],
            )
        )

        f1, f2, f3, f4 = st.columns(4)
        f1.metric(t["metric_fra_fwd"], f"{fra_res['fwd_rate'] * 100.0:.4f}%")
        f2.metric(t["metric_fra_pv"], f"{fra_res['pv_fra_formula']:+,.2f}")
        f3.metric(t["metric_fra_1p_swap"], f"{fra_res['pv_1p_swap']:+,.2f}")
        f4.metric(t["metric_fra_dv01"], f"{fra_dv01:+,.2f}")

        render_markdown_table(
            [t["fra_tbl_item"], t["fra_tbl_val"]],
            [
                [t["fra_lbl_period"], f"[{fra_t1:.2f}Y, {fra_t2:.2f}Y] (τ = {fra_res['tau']:.2f} yr)"],
                [t["fra_lbl_dfs"], f"{fra_res['df1']:.6f} / {fra_res['df2']:.6f}"],
                [t["fra_lbl_fwd"], f"{fra_res['fwd_rate'] * 100.0:.6f}%"],
                [t["fra_lbl_contract"], f"{fra_rate_dec * 100.0:.6f}%"],
                [t["fra_lbl_pv_formula"], f"{fra_res['pv_fra_formula']:+,.6f}"],
                [t["fra_lbl_1p_fix"], f"{fra_res['pv_1p_fix']:,.6f}"],
                [t["fra_lbl_1p_flt"], f"{fra_res['pv_1p_flt_cf']:,.6f}"],
                [t["fra_lbl_1p_net"], f"{fra_res['pv_1p_swap']:+,.6f}"],
                [t["fra_lbl_equiv_err"], f"{fra_res['equiv_err']:.2e}"],
            ],
            alignments=["left", "right"],
        )

    st.divider()

    # -------------------------------------------------------------------------
    # Section 5: Verification Panel (3 Required Checks)
    # -------------------------------------------------------------------------
    st.header(t["sec5_header"])
    st.markdown(t["verif_intro"])

    # Round 4 uniform summary panel: slot reserved at the top of this section,
    # filled at the end once every detailed check below has been computed.
    verification_panel_slot = st.empty()

    # --- Check 1: Par Swap Value = 0 at the Par Rate ---
    st.subheader(t["check1_title"])
    st.caption(t["check1_desc"].format(par=swap_res["par_rate"] * 100.0))

    par_payer = price_vanilla_swap(
        curve, notional, swap_res["par_rate"], maturity_yr, freq=freq, direction="payer"
    )
    par_receiver = price_vanilla_swap(
        curve, notional, swap_res["par_rate"], maturity_yr, freq=freq, direction="receiver"
    )

    tol_zero_val = max(1e-8 * notional, 1e-6)
    c1_rows = [
        [
            t["lbl_c1_payer"],
            "0.000000",
            f"{par_payer['npv']:+.8f}",
            f"{abs(par_payer['npv']):.2e}",
            t["badge_pass"] if abs(par_payer["npv"]) < tol_zero_val else t["badge_fail"],
        ],
        [
            t["lbl_c1_receiver"],
            "0.000000",
            f"{par_receiver['npv']:+.8f}",
            f"{abs(par_receiver['npv']):.2e}",
            t["badge_pass"] if abs(par_receiver["npv"]) < tol_zero_val else t["badge_fail"],
        ],
    ]

    if fra_res is not None:
        par_fra = price_fra(curve, notional, fra_res["fwd_rate"], fra_t1, fra_t2, direction=direction)
        c1_rows.append(
            [
                t["lbl_c1_fra"],
                "0.000000",
                f"{par_fra['pv_fra_formula']:+.8f}",
                f"{abs(par_fra['pv_fra_formula']):.2e}",
                t["badge_pass"] if abs(par_fra["pv_fra_formula"]) < tol_zero_val else t["badge_fail"],
            ]
        )

    if curve_mode == "par_bootstrap":
        # Check exact re-pricing of every integer swap pillar (1Y, 2Y, 3Y, 5Y, 7Y, 10Y, 20Y)
        reprice_errs = []
        for idx, tenor in enumerate(CURVE_TENORS):
            if tenor >= 1.0:
                sp = price_vanilla_swap(curve, 1.0, pillar_rates_dec[idx], int(tenor), freq=freq, direction="payer")
                reprice_errs.append(abs(sp["par_rate"] - pillar_rates_dec[idx]))
        max_boot_err = max(reprice_errs) if reprice_errs else 0.0
        c1_rows.append(
            [
                t["lbl_c1_boot_reprice"],
                "0.00000000%",
                f"{max_boot_err * 100.0:.2e}%",
                f"{max_boot_err:.2e}",
                t["badge_pass"] if max_boot_err < 1e-12 else t["badge_fail"],
            ]
        )

    render_markdown_table(
        [t["verif_metric"], t["verif_ref"], t["verif_computed"], t["verif_error"], t["verif_status"]],
        c1_rows,
        alignments=["left", "right", "right", "right", "center"],
    )

    # --- Check 2: Floating Leg = 1 - DF(T_n) Identity Check ---
    st.subheader(t["check2_title"])
    st.caption(t["check2_desc"])

    unit_flt_cf = swap_res["pv_flt_cf"] / notional
    unit_flt_id = 1.0 - swap_res["df_tn"]
    err_unit_flt = abs(unit_flt_cf - unit_flt_id)
    err_notional_flt = abs(swap_res["pv_flt_cf"] - swap_res["pv_flt_identity"])

    c2_rows = [
        [
            t["lbl_c2_unit"],
            f"{unit_flt_id:.10f}",
            f"{unit_flt_cf:.10f}",
            f"{err_unit_flt:.2e}",
            t["badge_pass"] if err_unit_flt < 1e-12 else t["badge_fail"],
        ],
        [
            t["lbl_c2_notional"],
            f"{swap_res['pv_flt_identity']:,.6f}",
            f"{swap_res['pv_flt_cf']:,.6f}",
            f"{err_notional_flt:.2e}",
            t["badge_pass"] if err_notional_flt < max(1e-8 * notional, 1e-6) else t["badge_fail"],
        ],
    ]

    if fra_res is not None:
        err_fra_flt = abs(fra_res["pv_1p_flt_cf"] - fra_res["pv_1p_flt_id"])
        c2_rows.append(
            [
                t["lbl_c2_fra_flt"],
                f"{fra_res['pv_1p_flt_id']:,.6f}",
                f"{fra_res['pv_1p_flt_cf']:,.6f}",
                f"{err_fra_flt:.2e}",
                t["badge_pass"] if err_fra_flt < max(1e-8 * notional, 1e-6) else t["badge_fail"],
            ]
        )

    render_markdown_table(
        [t["verif_metric"], t["verif_ref"], t["verif_computed"], t["verif_error"], t["verif_status"]],
        c2_rows,
        alignments=["left", "right", "right", "right", "center"],
    )

    # --- Check 3: Swap DV01 vs. Finite-Difference Bump Agreement ---
    st.subheader(t["check3_title"])
    st.caption(t["check3_desc"])

    err_z_an = abs(dv01_res["dv01_zero_analytic"] - dv01_res["dv01_zero_fd"])
    tol_z_an = max(1e-4, 1e-4 * abs(dv01_res["dv01_zero_analytic"]))

    err_in_fine = abs(dv01_res["dv01_central"] - dv01_res["dv01_fine"])
    tol_in_fine = max(1e-4, 2e-4 * abs(dv01_res["dv01_fine"]))

    err_in_one = abs(dv01_res["dv01_central"] - dv01_res["dv01_forward"])
    tol_in_one = max(0.05, 0.015 * abs(dv01_res["dv01_central"]))

    err_kr_sum = abs(dv01_res["dv01_central"] - dv01_res["kr01_sum"])
    tol_kr_sum = max(0.05, 0.005 * abs(dv01_res["dv01_central"]))

    # Fixed-coupon PV01 vs +1 bp bump in fixed rate K
    swap_k_up = price_vanilla_swap(
        curve, notional, fixed_rate_dec + 1e-4, maturity_yr, freq=freq, direction=direction
    )
    coupon_pv01_fd = abs(swap_k_up["npv"] - swap_res["npv"])
    err_coupon_pv01 = abs(swap_res["coupon_pv01"] - coupon_pv01_fd)

    c3_rows = [
        [
            t["lbl_c3_zero_analytic"],
            f"{dv01_res['dv01_zero_analytic']:+,.6f}",
            f"{dv01_res['dv01_zero_fd']:+,.6f}",
            f"{err_z_an:.2e}",
            t["badge_pass"] if err_z_an <= tol_z_an else t["badge_fail"],
        ],
        [
            t["lbl_c3_input_fine"],
            f"{dv01_res['dv01_fine']:+,.6f}",
            f"{dv01_res['dv01_central']:+,.6f}",
            f"{err_in_fine:.2e}",
            t["badge_pass"] if err_in_fine <= tol_in_fine else t["badge_fail"],
        ],
        [
            t["lbl_c3_input_onesided"],
            f"{dv01_res['dv01_central']:+,.4f}",
            f"{dv01_res['dv01_forward']:+,.4f}",
            f"{err_in_one:.4f}",
            t["badge_pass"] if err_in_one <= tol_in_one else t["badge_fail"],
        ],
        [
            t["lbl_c3_kr01_sum"],
            f"{dv01_res['dv01_central']:+,.4f}",
            f"{dv01_res['kr01_sum']:+,.4f}",
            f"{err_kr_sum:.4f}",
            t["badge_pass"] if err_kr_sum <= tol_kr_sum else t["badge_fail"],
        ],
        [
            t["lbl_c3_coupon_pv01"],
            f"{swap_res['coupon_pv01']:,.6f}",
            f"{coupon_pv01_fd:,.6f}",
            f"{err_coupon_pv01:.2e}",
            t["badge_pass"] if err_coupon_pv01 < max(1e-7 * notional, 1e-6) else t["badge_fail"],
        ],
    ]

    render_markdown_table(
        [t["verif_metric"], t["verif_ref"], t["verif_computed"], t["verif_error"], t["verif_status"]],
        c3_rows,
        alignments=["left", "right", "right", "right", "center"],
    )


    # --- Round 4 uniform summary panel (rendered in the slot at the top) ---
    with verification_panel_slot.container():
        render_verification_panel(
            [
                VerificationCheck(
                    name_en="Par swap NPV = 0",
                    name_zh="平价互换净现值为零",
                    passed=bool(
                        abs(par_payer["npv"]) < tol_zero_val
                        and abs(par_receiver["npv"]) < tol_zero_val
                        and (
                            fra_res is None
                            or abs(par_fra["pv_fra_formula"]) < tol_zero_val
                        )
                        and (
                            curve_mode != "par_bootstrap" or max_boot_err < 1e-12
                        )
                    ),
                    expected=0.0,
                    actual=par_payer["npv"],
                    tolerance=tol_zero_val,
                    detail_en=(
                        f"receiver NPV {par_receiver['npv']:+.2e}"
                        + (
                            f"; par FRA {par_fra['pv_fra_formula']:+.2e}"
                            if fra_res is not None
                            else ""
                        )
                        + (
                            f"; max bootstrap reprice err {max_boot_err:.2e} "
                            "(tol 1e-12)"
                            if curve_mode == "par_bootstrap"
                            else ""
                        )
                    ),
                    detail_zh=(
                        f"收款方 NPV {par_receiver['npv']:+.2e}"
                        + (
                            f"；平价 FRA {par_fra['pv_fra_formula']:+.2e}"
                            if fra_res is not None
                            else ""
                        )
                        + (
                            f"；拔靴重定价最大误差 {max_boot_err:.2e}"
                            "（容差 1e-12）"
                            if curve_mode == "par_bootstrap"
                            else ""
                        )
                    ),
                ),
                VerificationCheck(
                    name_en="Floating leg = 1 − DF(Tₙ) identity",
                    name_zh="浮动端价值等于 1 − DF(Tₙ) 恒等式",
                    passed=bool(
                        err_unit_flt < 1e-12
                        and err_notional_flt < max(1e-8 * notional, 1e-6)
                        and (
                            fra_res is None
                            or err_fra_flt < max(1e-8 * notional, 1e-6)
                        )
                    ),
                    expected=unit_flt_id,
                    actual=unit_flt_cf,
                    tolerance=1e-12,
                    detail_en=(
                        f"notional-scale err {err_notional_flt:.2e}"
                        + (
                            f"; FRA floating-leg err {err_fra_flt:.2e}"
                            if fra_res is not None
                            else ""
                        )
                    ),
                    detail_zh=(
                        f"名义本金尺度误差 {err_notional_flt:.2e}"
                        + (
                            f"；FRA 浮动端误差 {err_fra_flt:.2e}"
                            if fra_res is not None
                            else ""
                        )
                    ),
                ),
                VerificationCheck(
                    name_en="DV01 vs bump-and-reprice",
                    name_zh="DV01 与利率微扰重定价对比",
                    passed=bool(
                        err_z_an <= tol_z_an
                        and err_in_fine <= tol_in_fine
                        and err_in_one <= tol_in_one
                        and err_kr_sum <= tol_kr_sum
                        and err_coupon_pv01 < max(1e-7 * notional, 1e-6)
                    ),
                    expected=dv01_res["dv01_zero_analytic"],
                    actual=dv01_res["dv01_zero_fd"],
                    tolerance=tol_z_an,
                    detail_en=(
                        f"input-curve fine err {err_in_fine:.2e} "
                        f"(tol {tol_in_fine:.2e}); one-sided err "
                        f"{err_in_one:.4f} (tol {tol_in_one:.4f}); KR01-sum "
                        f"err {err_kr_sum:.4f} (tol {tol_kr_sum:.4f}); "
                        f"coupon PV01 err {err_coupon_pv01:.2e}"
                    ),
                    detail_zh=(
                        f"输入曲线精细微扰误差 {err_in_fine:.2e}"
                        f"（容差 {tol_in_fine:.2e}）；单边微扰误差 "
                        f"{err_in_one:.4f}（容差 {tol_in_one:.4f}）；KR01 "
                        f"加总误差 {err_kr_sum:.4f}（容差 {tol_kr_sum:.4f}）；"
                        f"票息 PV01 误差 {err_coupon_pv01:.2e}"
                    ),
                ),
            ],
            lang=lang,
            show_heading=False,
        )


if __name__ == "__main__":
    run_with_state_persistence(main, "lab12", PERSISTED_PARAMS)
