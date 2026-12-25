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
    'inp_num_legs': NO_DEFAULT,
    'lang': "en",
    'inp_preset': NO_DEFAULT,
    'inp_S': NO_DEFAULT,
    'inp_T': NO_DEFAULT,
    'inp_r_pct': NO_DEFAULT,
    'inp_sigma_pct': NO_DEFAULT,
    'inp_spot_range_pct': NO_DEFAULT,
    'inp_show_legs': NO_DEFAULT,
    'inp_show_mid': NO_DEFAULT,
    'leg_type_*': NO_DEFAULT,
    'leg_strike_*': NO_DEFAULT,
    'leg_prem_*': NO_DEFAULT,
    'leg_qty_*': NO_DEFAULT,
    'legs_initialized': NO_DEFAULT,
}
from mc_lab.stats_helpers import (  # noqa: E402
    norm_cdf_array,
    norm_pdf_array,
)

# =============================================================================
# 1. Mathematical Core: Black-Scholes, Multi-Leg Portfolio & Piecewise Analytics
# =============================================================================

SQRT_2 = math.sqrt(2.0)
SQRT_2PI = math.sqrt(2.0 * math.pi)
MC_SEED = 42
MC_PATHS = 20000
MAX_LEGS = 6


def bs_price(S, K, T, r, sigma, option_type="call"):
    """
    Black-Scholes-Merton price for a non-dividend-paying European option.
    Accepts scalar S or a 1D/ND NumPy array S.
    """
    is_scalar = np.ndim(S) == 0
    s_arr = np.asarray(S, dtype=np.float64)
    if is_scalar:
        s_arr = np.array([float(S)], dtype=np.float64)

    if T <= 0.0:
        out = np.maximum(s_arr - K, 0.0) if option_type == "call" else np.maximum(K - s_arr, 0.0)
        return float(out[0]) if is_scalar else out

    disc_k = K * math.exp(-r * T)
    if sigma <= 0.0:
        out = np.maximum(s_arr - disc_k, 0.0) if option_type == "call" else np.maximum(disc_k - s_arr, 0.0)
        return float(out[0]) if is_scalar else out

    sqrt_t = math.sqrt(T)
    vol_sqrt_t = sigma * sqrt_t

    positive_mask = s_arr > 0.0
    s_safe = np.where(positive_mask, s_arr, 1.0)
    d1 = (np.log(s_safe / K) + (r + 0.5 * sigma * sigma) * T) / vol_sqrt_t
    d2 = d1 - vol_sqrt_t

    if option_type == "call":
        val = s_safe * norm_cdf_array(d1) - disc_k * norm_cdf_array(d2)
        val = np.where(positive_mask, val, 0.0)
    else:
        val = disc_k * norm_cdf_array(-d2) - s_safe * norm_cdf_array(-d1)
        val = np.where(positive_mask, val, disc_k)

    return float(val[0]) if is_scalar else val


def bs_greeks(S, K, T, r, sigma, option_type="call"):
    """
    Black-Scholes Greeks for a European option.
    Returns dict of delta, gamma, vega (per +1.00 vol), theta (annual), rho (per +1.00 rate).
    Accepts scalar S or NumPy array S.
    """
    is_scalar = np.ndim(S) == 0
    s_arr = np.asarray(S, dtype=np.float64)
    if is_scalar:
        s_arr = np.array([float(S)], dtype=np.float64)

    sqrt_t = math.sqrt(T)
    vol_sqrt_t = sigma * sqrt_t
    disc_k = K * math.exp(-r * T)

    positive_mask = s_arr > 0.0
    s_safe = np.where(positive_mask, s_arr, 1.0)
    d1 = (np.log(s_safe / K) + (r + 0.5 * sigma * sigma) * T) / vol_sqrt_t
    d2 = d1 - vol_sqrt_t
    pdf_d1 = norm_pdf_array(d1)
    cdf_d1 = norm_cdf_array(d1)
    cdf_d2 = norm_cdf_array(d2)

    gamma = np.where(positive_mask, pdf_d1 / (s_safe * vol_sqrt_t), 0.0)
    vega = np.where(positive_mask, s_safe * sqrt_t * pdf_d1, 0.0)

    if option_type == "call":
        delta = np.where(positive_mask, cdf_d1, 0.0)
        theta = np.where(
            positive_mask,
            -(s_safe * pdf_d1 * sigma) / (2.0 * sqrt_t) - r * disc_k * cdf_d2,
            0.0,
        )
        rho = np.where(positive_mask, K * T * math.exp(-r * T) * cdf_d2, 0.0)
    else:
        delta = np.where(positive_mask, cdf_d1 - 1.0, -1.0)
        theta = np.where(
            positive_mask,
            -(s_safe * pdf_d1 * sigma) / (2.0 * sqrt_t) + r * disc_k * (1.0 - cdf_d2),
            r * disc_k,
        )
        rho = np.where(
            positive_mask,
            -K * T * math.exp(-r * T) * (1.0 - cdf_d2),
            -K * T * math.exp(-r * T),
        )

    if is_scalar:
        return {
            "delta": float(delta[0]),
            "gamma": float(gamma[0]),
            "vega": float(vega[0]),
            "theta": float(theta[0]),
            "rho": float(rho[0]),
        }
    return {
        "delta": delta,
        "gamma": gamma,
        "vega": vega,
        "theta": theta,
        "rho": rho,
    }


def leg_expiry_payoff(S, leg):
    """Gross expiry payoff of a single option leg (before subtracting premium)."""
    s_arr = np.asarray(S, dtype=np.float64)
    k = float(leg["strike"])
    q = float(leg["quantity"])
    if leg["option_type"] == "call":
        intrinsic = np.maximum(s_arr - k, 0.0)
    else:
        intrinsic = np.maximum(k - s_arr, 0.0)
    res = q * intrinsic
    return float(res) if np.ndim(S) == 0 else res


def strategy_net_cost(legs):
    """Upfront net cost of entering the strategy (+ = debit paid, - = credit received)."""
    return float(sum(float(leg["quantity"]) * float(leg["premium"]) for leg in legs))


def strategy_expiry_payoff(S, legs):
    """Gross payoff at expiration across all active legs."""
    is_scalar = np.ndim(S) == 0
    s_arr = np.array([float(S)], dtype=np.float64) if is_scalar else np.asarray(S, dtype=np.float64)
    total = np.zeros_like(s_arr, dtype=np.float64)
    for leg in legs:
        total += leg_expiry_payoff(s_arr, leg)
    return float(total[0]) if is_scalar else total


def strategy_expiry_pnl(S, legs):
    """Net P&L at expiration = gross payoff - net upfront cost."""
    return strategy_expiry_payoff(S, legs) - strategy_net_cost(legs)


def strategy_bs_value(S, legs, T, r, sigma):
    """Current portfolio value evaluated via Black-Scholes across all active legs."""
    is_scalar = np.ndim(S) == 0
    s_arr = np.array([float(S)], dtype=np.float64) if is_scalar else np.asarray(S, dtype=np.float64)
    total = np.zeros_like(s_arr, dtype=np.float64)
    for leg in legs:
        q = float(leg["quantity"])
        if q == 0.0:
            continue
        total += q * bs_price(s_arr, float(leg["strike"]), T, r, sigma, option_type=leg["option_type"])
    return float(total[0]) if is_scalar else total


def strategy_bs_pnl(S, legs, T, r, sigma):
    """Current unrealized P&L = Black-Scholes portfolio value - net upfront cost."""
    return strategy_bs_value(S, legs, T, r, sigma) - strategy_net_cost(legs)


def strategy_bs_greeks(S, legs, T, r, sigma):
    """Combined Black-Scholes Greeks summed across all active legs."""
    is_scalar = np.ndim(S) == 0
    s_arr = np.array([float(S)], dtype=np.float64) if is_scalar else np.asarray(S, dtype=np.float64)
    totals = {
        "delta": np.zeros_like(s_arr, dtype=np.float64),
        "gamma": np.zeros_like(s_arr, dtype=np.float64),
        "vega": np.zeros_like(s_arr, dtype=np.float64),
        "theta": np.zeros_like(s_arr, dtype=np.float64),
        "rho": np.zeros_like(s_arr, dtype=np.float64),
    }
    for leg in legs:
        q = float(leg["quantity"])
        if q == 0.0:
            continue
        g = bs_greeks(s_arr, float(leg["strike"]), T, r, sigma, option_type=leg["option_type"])
        for key in totals:
            totals[key] += q * g[key]

    if is_scalar:
        return {key: float(val[0]) for key, val in totals.items()}
    return totals


def build_analytic_piecewise_payoff(legs):
    """
    Construct the exact analytic piecewise-linear representation of gross expiry payoff
    and net expiry P&L from first principles:
      - Intercept at S = 0: sum(q_i * K_i for puts)
      - Initial slope on (0, K_1): -sum(q_i for puts)
      - At each unique strike knot K_j: slope jumps by +sum(q_i at K_j) for BOTH calls and puts.
    """
    net_cost = strategy_net_cost(legs)
    unique_strikes = sorted({float(leg["strike"]) for leg in legs if float(leg["quantity"]) != 0.0})
    knots = [0.0] + unique_strikes

    # Intercept and initial slope at S = 0
    y0_gross = sum(
        float(leg["quantity"]) * float(leg["strike"])
        for leg in legs
        if leg["option_type"] == "put"
    )
    slope = -sum(
        float(leg["quantity"])
        for leg in legs
        if leg["option_type"] == "put"
    )

    slopes = [slope]
    gross_knot_vals = [y0_gross]

    for idx in range(1, len(knots)):
        k_prev = knots[idx - 1]
        k_curr = knots[idx]
        y_curr = gross_knot_vals[-1] + slope * (k_curr - k_prev)
        gross_knot_vals.append(y_curr)

        # Crossing K_curr changes slope by +q for every call or put struck at K_curr
        slope_jump = sum(
            float(leg["quantity"])
            for leg in legs
            if abs(float(leg["strike"]) - k_curr) < 1e-12
        )
        slope += slope_jump
        slopes.append(slope)

    pnl_knot_vals = [y - net_cost for y in gross_knot_vals]
    terminal_slope = slopes[-1]

    # Exact Max Profit & Max Loss on S in [0, +inf)
    if terminal_slope > 1e-12:
        max_profit = math.inf
    else:
        max_profit = max(pnl_knot_vals)

    if terminal_slope < -1e-12:
        min_pnl = -math.inf
        max_loss = math.inf
    else:
        min_pnl = min(pnl_knot_vals)
        max_loss = -min_pnl

    # Exact Breakeven roots where P&L(S) = 0 on [0, +inf)
    breakevens = []
    eps = 1e-10

    for idx in range(len(knots) - 1):
        xa, xb = knots[idx], knots[idx + 1]
        ya, yb = pnl_knot_vals[idx], pnl_knot_vals[idx + 1]
        m = slopes[idx]
        if abs(ya) <= eps and abs(yb) <= eps:
            # Flat zero segment
            continue
        if abs(ya) <= eps:
            breakevens.append(xa)
        if abs(yb) <= eps:
            breakevens.append(xb)
        if ya * yb < -eps * eps and abs(m) > eps:
            root = xa - ya / m
            if xa - 1e-9 <= root <= xb + 1e-9:
                breakevens.append(max(xa, min(xb, root)))

    # Unbounded ray [K_last, +inf)
    x_last = knots[-1]
    y_last = pnl_knot_vals[-1]
    if abs(y_last) <= eps and abs(terminal_slope) > eps:
        breakevens.append(x_last)
    elif y_last * terminal_slope < -eps * eps:
        root = x_last - y_last / terminal_slope
        if root > x_last:
            breakevens.append(root)

    # Deduplicate sorted roots
    breakevens.sort()
    unique_be = []
    for root in breakevens:
        if not unique_be or abs(root - unique_be[-1]) > 1e-5:
            unique_be.append(root)

    return {
        "knots": knots,
        "slopes": slopes,
        "gross_knot_vals": gross_knot_vals,
        "pnl_knot_vals": pnl_knot_vals,
        "terminal_slope": terminal_slope,
        "net_cost": net_cost,
        "max_profit": max_profit,
        "min_pnl": min_pnl,
        "max_loss": max_loss,
        "breakevens": unique_be,
    }


def evaluate_piecewise(S, pw_data, gross=True):
    """Evaluate the analytic piecewise-linear representation at any spot S >= 0."""
    knots = pw_data["knots"]
    slopes = pw_data["slopes"]
    vals = pw_data["gross_knot_vals"] if gross else pw_data["pnl_knot_vals"]

    s_val = float(S)
    # Find rightmost knot <= s_val
    seg_idx = 0
    for idx in range(len(knots)):
        if s_val >= knots[idx]:
            seg_idx = idx
        else:
            break

    return vals[seg_idx] + slopes[seg_idx] * (s_val - knots[seg_idx])


def monte_carlo_strategy_metrics(S, T, r, sigma, legs, num_paths=MC_PATHS, seed=MC_SEED):
    """
    Seed-fixed risk-neutral GBM simulation for Probability of Profit,
    Expected Expiry P&L, and Discounted Expected Payoff.
    """
    rng = np.random.default_rng(seed)
    z = rng.standard_normal(num_paths)
    s_t = S * np.exp((r - 0.5 * sigma * sigma) * T + sigma * math.sqrt(T) * z)
    gross_payoffs = strategy_expiry_payoff(s_t, legs)
    net_cost = strategy_net_cost(legs)
    pnls = gross_payoffs - net_cost

    disc = math.exp(-r * T)
    disc_payoffs = disc * gross_payoffs
    pop = float(np.mean(pnls > 0.0))
    exp_pnl = float(np.mean(pnls))
    mc_pv = float(np.mean(disc_payoffs))
    mc_se = float(np.std(disc_payoffs, ddof=1) / math.sqrt(num_paths))

    return {
        "pop": pop,
        "exp_pnl": exp_pnl,
        "mc_pv": mc_pv,
        "mc_se": mc_se,
        "s_t": s_t,
    }


# =============================================================================
# 2. Strategy Preset Builder
# =============================================================================

PRESET_KEYS = [
    "iron_condor",
    "long_call",
    "short_call",
    "long_put",
    "short_put",
    "bull_call",
    "bear_put",
    "straddle",
    "strangle",
    "butterfly",
    "synth_fwd",
]


def build_strategy_preset(preset_key, S, T, r, sigma):
    """Build leg definitions (type, strike, BS premium, quantity) for a named strategy."""
    def k_at(mult):
        return round(float(S) * mult, 2)

    specs = {
        "long_call": [("call", k_at(1.00), 1)],
        "short_call": [("call", k_at(1.00), -1)],
        "long_put": [("put", k_at(1.00), 1)],
        "short_put": [("put", k_at(1.00), -1)],
        "bull_call": [("call", k_at(0.95), 1), ("call", k_at(1.05), -1)],
        "bear_put": [("put", k_at(1.05), 1), ("put", k_at(0.95), -1)],
        "straddle": [("call", k_at(1.00), 1), ("put", k_at(1.00), 1)],
        "strangle": [("put", k_at(0.95), 1), ("call", k_at(1.05), 1)],
        "iron_condor": [
            ("put", k_at(0.85), 1),
            ("put", k_at(0.95), -1),
            ("call", k_at(1.05), -1),
            ("call", k_at(1.15), 1),
        ],
        "butterfly": [
            ("call", k_at(0.90), 1),
            ("call", k_at(1.00), -2),
            ("call", k_at(1.10), 1),
        ],
        "synth_fwd": [("call", k_at(1.00), 1), ("put", k_at(1.00), -1)],
    }

    chosen = specs.get(preset_key, specs["iron_condor"])
    legs = []
    for otype, strike, qty in chosen:
        prem = round(bs_price(S, strike, T, r, sigma, option_type=otype), 4)
        legs.append(
            {
                "option_type": otype,
                "strike": float(strike),
                "premium": float(prem),
                "quantity": int(qty),
            }
        )
    return legs


# =============================================================================
# 3. Bilingual Copy Dictionary (English & Simplified Chinese — Strictly Symmetric)
# =============================================================================

TEXT = {
    "en": {
        "page_title": "#08 · Option Strategies",
        "title": "#08 · Option Strategies",
        "subtitle": (
            "Construct multi-leg European option strategies, compare expiry payoffs against current "
            "Black-Scholes values, analyze combined Greeks, breakevens, and max profit/loss, "
            "and inspect live mathematical verification checks."
        ),
        "lang_label": "Language / 语言",
        "intro_expander": "Plain-Language Guide: How Multi-Leg Option Strategies Work",
        "intro_body": (
            "Instead of just buying a single call or put, option traders combine multiple contracts "
            "(**legs**) with different strikes and directions (+quantity = **Long**, -quantity = **Short**) "
            "to shape their exact risk-reward profile:\n\n"
            "- **Directional Spreads (Bull Call / Bear Put)**: Buy one option and sell another at a different strike "
            "to lower upfront cost in exchange for capping maximum profit.\n"
            "- **Volatility Plays (Straddle / Strangle)**: Combine a Call and a Put to profit from large moves in *either* direction.\n"
            "- **Range-Bound Income (Iron Condor / Butterfly)**: Sell options near the current price and buy outer wings "
            "as insurance, earning maximum profit if the stock finishes near the center.\n\n"
            "**Expiry Payoff vs. Current Value**: At expiration ($T = 0$), the payoff is a sharp piecewise-linear bent line. "
            "Before expiration ($T > 0$), time value smooths out the sharp corners according to the **Black-Scholes** formula, "
            "and the portfolio's **combined Greeks** tell you how sensitive your position is to price moves ($\\Delta, \\Gamma$), "
            "volatility shifts ($\\mathcal{V}$), and passing time ($\\Theta$)."
        ),
        "sidebar_header": "Strategy & Market Controls",
        "presets_label": "Strategy Presets",
        "preset_select_label": "Choose a Classic Strategy",
        "apply_preset_btn": "Load Selected Strategy",
        "sync_prem_btn": "Sync All Leg Premiums to BS Price",
        "sync_prem_help": "Replaces every leg's entry premium with its current Black-Scholes theoretical price.",
        "preset_long_call": "Long Call",
        "preset_short_call": "Short Call",
        "preset_long_put": "Long Put",
        "preset_short_put": "Short Put",
        "preset_bull_call": "Bull Call Spread",
        "preset_bear_put": "Bear Put Spread",
        "preset_straddle": "Long Straddle",
        "preset_strangle": "Long Strangle",
        "preset_iron_condor": "Iron Condor",
        "preset_butterfly": "Long Call Butterfly",
        "preset_synth_fwd": "Synthetic Forward (+1C -1P)",
        "market_params_header": "Market Parameters (Black-Scholes)",
        "spot": "Current Spot Price (S₀)",
        "maturity": "Time to Expiry T (years)",
        "rate": "Risk-Free Rate r (%)",
        "vol": "Volatility σ (%)",
        "spot_range_pct": "Chart Spot Window (± % around S₀)",
        "show_leg_payoffs": "Overlay Individual Leg Expiry Payoffs",
        "show_mid_curve": "Show Mid-Life Curve (T/2 Remaining)",
        "sec1_header": "1. Multi-Leg Strategy Builder",
        "sec1_help": (
            "Configure up to 6 legs below. Use positive Quantity for Long positions and negative Quantity for Short positions "
            "(set Quantity = 0 to mute a leg without deleting it)."
        ),
        "num_legs_label": "Number of Legs",
        "col_leg_idx": "Leg",
        "col_leg_type": "Type",
        "col_leg_strike": "Strike (K)",
        "col_leg_prem": "Entry Premium",
        "col_leg_qty": "Quantity (+L / -S)",
        "col_leg_bs": "BS Value (1x)",
        "type_call": "Call",
        "type_put": "Put",
        "err_market_params": "Spot price (S₀), time to expiry (T), and volatility (σ) must all be strictly positive.",
        "err_no_active_legs": "At least one leg must have a non-zero quantity to build a strategy.",
        "err_invalid_strike": "Every active leg must have a strictly positive strike price (K > 0).",
        "err_invalid_premium": "Leg premiums must be non-negative (premium >= 0).",
        "sec2_header": "2. Strategy Risk-Reward Summary",
        "metric_net_cost": "Net Entry Cost",
        "metric_curr_val": "Current BS Value",
        "metric_curr_pnl": "Current Unrealized P&L",
        "metric_max_profit": "Max Profit (Expiry)",
        "metric_max_loss": "Max Loss (Expiry)",
        "metric_breakevens": "Breakeven Spot(s)",
        "debit_tag": "Debit",
        "credit_tag": "Credit",
        "zero_cost_tag": "Zero Cost",
        "unlimited_txt": "Unlimited",
        "none_txt": "None",
        "locked_profit_txt": "0 (Locked Profit)",
        "mc_caption": (
            "Risk-Neutral GBM Estimate (seed=42, N=20,000): "
            "Probability of Profit = {pop:.1f}% | Expected Expiry P&L = {exp_pnl:+.4f} | "
            "Discounted Expected Payoff = {mc_pv:.4f} ± {mc_se:.4f} (1 SE)"
        ),
        "sec3_header": "3. Payoff-at-Expiry & Current Black-Scholes Value Charts",
        "sec3_desc": (
            "Left: Net Profit/Loss at expiry (solid) compared with current Black-Scholes P&L (dashed). "
            "Right: Gross expiry payoff vs. current theoretical Black-Scholes portfolio value."
        ),
        "sec4_header": "4. Combined Portfolio Greeks",
        "sec4_desc": (
            "Net Greeks at current spot S₀ = {spot:.2f} (plus curves across spot prices). "
            "Vega is shown per +1% volatility change (Vega/100) and Theta per calendar day (Theta/365) alongside raw annual figures."
        ),
        "greeks_col_name": "Greek",
        "greeks_col_total": "Raw Black-Scholes",
        "greeks_col_per_unit": "Trading Desk Convention",
        "greeks_delta": "Delta (Δ)",
        "greeks_gamma": "Gamma (Γ)",
        "greeks_vega": "Vega (ν)",
        "greeks_theta": "Theta (Θ)",
        "greeks_rho": "Rho (ρ)",
        "greeks_leg_expander": "Inspect Per-Leg Breakdown of Value & Greeks",
        "greeks_leg_hdr_leg": "Leg Description",
        "sec5_header": "5. Verification Panel — Reference Values & Error Checks",
        "verif_intro": (
            "This panel automatically checks three core properties: "
            "(1) expiry payoff vs. independent analytic piecewise-linear payoff across sample spots, "
            "(2) put-call parity for a synthetic forward (+1 Call, -1 Put) built from legs, and "
            "(3) portfolio Black-Scholes value vs. sum of individual leg Black-Scholes prices."
        ),
        "badge_pass": "PASS",
        "badge_fail": "CHECK / FAIL",
        "verif_metric": "Verification Check",
        "verif_ref": "Reference / Target",
        "verif_computed": "Computed Value",
        "verif_error": "Absolute Error",
        "verif_status": "Status",
        "check1_title": "Check 1 — Payoff at Expiry vs. Analytic Piecewise-Linear Payoff",
        "check1_desc": (
            "Compares direct leg-by-leg intrinsic summation against the independent analytic piecewise-linear "
            "representation (S=0 intercept + slope jumps at each unique strike) at sample spots."
        ),
        "c1_col_spot": "Sample Spot S_T",
        "c1_col_analytic": "Analytic Piecewise Payoff",
        "c1_col_legsum": "Leg-Sum Payoff",
        "c1_max_err_lbl": "Max Absolute Error Across Sample Spots",
        "check2_title": "Check 2 — Put-Call Parity for a Synthetic Forward Built from Legs",
        "check2_desc": (
            "Constructs a 2-leg synthetic forward (+1 Call, -1 Put at the same strike K) using the strategy engine "
            "and checks C - P = S₀ - K·exp(-rT), expiry payoff = S_T - K, and combined Delta = 1."
        ),
        "lbl_c2_atm_val": "Synthetic Forward BS Value (ATM K = {k:.2f})",
        "lbl_c2_otm_val": "Synthetic Forward BS Value (Off-ATM K = {k:.2f})",
        "lbl_c2_expiry": "Synthetic Forward Max Expiry Error vs (S_T - K)",
        "lbl_c2_delta": "Synthetic Forward Combined Delta (Δ)",
        "lbl_c2_gamma_vega": "Synthetic Forward |Gamma| + |Vega|",
        "check3_title": "Check 3 — Strategy Value vs. Sum of Leg Black-Scholes Prices",
        "check3_desc": (
            "Verifies portfolio additivity V_strategy(S) = Σ q_i·BS_i(S) at current spot and across a 5-point spot grid, "
            "checks analytical Delta against central finite differences, and compares with seed-42 Monte Carlo PV."
        ),
        "lbl_c3_spot_val": "Current Strategy BS Value at S₀ = {spot:.2f}",
        "lbl_c3_grid_max": "Max Value Additivity Error on 5-Spot Grid",
        "lbl_c3_delta_fd": "Combined Delta vs. Central Finite-Diff Δ",
        "lbl_c3_mc_check": "Seed-42 MC Discounted Payoff vs. BS Value (4 SE tol)",
        "cjk_font_fallback_note": "Note: Plot axes use English/symbolic labels because no CJK font was detected on this system.",
    },
    "zh": {
        "page_title": "#08 · 多腿期权策略",
        "title": "#08 · 多腿期权策略",
        "subtitle": (
            "自由构建多腿欧式期权组合策略，对比到期收益与当前 Black-Scholes 理论价值，"
            "分析组合希腊字母、盈亏平衡点与最大盈亏，并实时核验三大数值检验。"
        ),
        "lang_label": "Language / 语言",
        "intro_expander": "通俗导读：多腿期权组合策略是如何运作的？",
        "intro_body": (
            "期权交易者常常不局限于单一的买入看涨或看跌，而是将多份不同行权价、不同方向的合约"
            "（称为**期权腿 / Legs**，正数量为**多头 Long**，负数量为**空头 Short**）组合在一起，定制精准的风险收益形态：\n\n"
            "- **方向性价差（牛市看涨 / 熊市看跌价差）**：买近卖远降低权利金成本，同时封顶最大收益。\n"
            "- **波动率策略（跨式 Straddle / 宽跨式 Strangle）**：同时买入看涨与看跌期权，只要标的向任一方向大幅波动即可获利。\n"
            "- **区间收益策略（铁鹰 Iron Condor / 蝶式 Butterfly）**：卖出中间行权价期权收取时间价值，并在外侧买入保护翼锁定最大亏损。\n\n"
            "**到期收益 vs. 当前价值**：到期时（$T = 0$），组合收益是带折点的分段线性折线；"
            "未到期时（$T > 0$），时间价值通过 **Black-Scholes** 公式将折角平滑为曲线。"
            "组合的**合并希腊字母**直观反映了持仓对标的涨跌（$\\Delta, \\Gamma$）、波动率变化（$\\mathcal{V}$）与时间流逝（$\\Theta$）的综合敏感度。"
        ),
        "sidebar_header": "策略预设与市场参数",
        "presets_label": "经典策略预设",
        "preset_select_label": "选择经典期权组合",
        "apply_preset_btn": "载入所选策略",
        "sync_prem_btn": "将全部期权腿权利金同步为 BS 理论价",
        "sync_prem_help": "将每一腿的入场权利金更新为当前参数下的 Black-Scholes 理论价格。",
        "preset_long_call": "买入看涨 (Long Call)",
        "preset_short_call": "卖出看涨 (Short Call)",
        "preset_long_put": "买入看跌 (Long Put)",
        "preset_short_put": "卖出看跌 (Short Put)",
        "preset_bull_call": "牛市看涨价差 (Bull Call Spread)",
        "preset_bear_put": "熊市看跌价差 (Bear Put Spread)",
        "preset_straddle": "买入跨式 (Long Straddle)",
        "preset_strangle": "买入宽跨式 (Long Strangle)",
        "preset_iron_condor": "铁鹰组合 (Iron Condor)",
        "preset_butterfly": "买入看涨蝶式 (Long Call Butterfly)",
        "preset_synth_fwd": "合成远期 (+1 Call, -1 Put)",
        "market_params_header": "市场参数（Black-Scholes）",
        "spot": "标的现价 (S₀)",
        "maturity": "剩余到期时间 T（年）",
        "rate": "无风险利率 r (%)",
        "vol": "波动率 σ (%)",
        "spot_range_pct": "绘图股价区间（相对 S₀ ±%）",
        "show_leg_payoffs": "叠加显示各单腿到期收益曲线",
        "show_mid_curve": "显示半程时间衰减曲线（剩余 T/2）",
        "sec1_header": "1. 多腿期权策略构建器",
        "sec1_help": (
            "下方可自由配置最多 6 条期权腿。正数量表示多头（买入），负数量表示空头（卖出）；"
            "将数量设为 0 可临时屏蔽该腿而不删除参数。"
        ),
        "num_legs_label": "期权腿数量",
        "col_leg_idx": "编号",
        "col_leg_type": "类型",
        "col_leg_strike": "行权价 (K)",
        "col_leg_prem": "入场权利金",
        "col_leg_qty": "数量 (+买 / -卖)",
        "col_leg_bs": "BS 理论价 (1份)",
        "type_call": "看涨 Call",
        "type_put": "看跌 Put",
        "err_market_params": "标的现价 (S₀)、剩余到期时间 (T) 和波动率 (σ) 必须全部大于 0。",
        "err_no_active_legs": "至少需要一条数量非零的有效期权腿才能构建策略。",
        "err_invalid_strike": "每条有效期权腿的行权价必须严格大于 0（K > 0）。",
        "err_invalid_premium": "期权腿的入场权利金不能为负数（权利金 >= 0）。",
        "sec2_header": "2. 策略风险收益概览",
        "metric_net_cost": "净入场成本",
        "metric_curr_val": "当前 BS 理论价值",
        "metric_curr_pnl": "当前理论浮盈/浮亏",
        "metric_max_profit": "到期最大盈利",
        "metric_max_loss": "到期最大亏损",
        "metric_breakevens": "到期盈亏平衡点",
        "debit_tag": "净支出 Debit",
        "credit_tag": "净收入 Credit",
        "zero_cost_tag": "零成本",
        "unlimited_txt": "无上限",
        "none_txt": "无",
        "locked_profit_txt": "0（锁定盈利）",
        "mc_caption": (
            "风险中性几何布朗运动模拟（seed=42, N=20,000）："
            "盈利概率 = {pop:.1f}% | 预期到期盈亏 = {exp_pnl:+.4f} | "
            "贴现预期收益 = {mc_pv:.4f} ± {mc_se:.4f}（1 倍标准误）"
        ),
        "sec3_header": "3. 到期收益图与当前 Black-Scholes 价值图",
        "sec3_desc": (
            "左图：到期净盈亏（实线）与当前 Black-Scholes 理论盈亏（虚线）对比；"
            "右图：到期总收益（未扣成本）与当前 Black-Scholes 组合理论价值对比。"
        ),
        "sec4_header": "4. 组合合并希腊字母（Combined Greeks）",
        "sec4_desc": (
            "当前标的现价 S₀ = {spot:.2f} 处的净希腊字母及随股价变化的曲线。"
            "右侧交易台口径列示每 +1% 波动率对应的 Vega（Vega/100）及每日时间衰减 Theta（Theta/365）。"
        ),
        "greeks_col_name": "希腊字母",
        "greeks_col_total": "BS 原始口径",
        "greeks_col_per_unit": "交易台常用口径",
        "greeks_delta": "Delta (Δ)",
        "greeks_gamma": "Gamma (Γ)",
        "greeks_vega": "Vega (ν)",
        "greeks_theta": "Theta (Θ)",
        "greeks_rho": "Rho (ρ)",
        "greeks_leg_expander": "展开查看各单腿价值与希腊字母明细",
        "greeks_leg_hdr_leg": "期权腿描述",
        "sec5_header": "5. 数值验证面板 — 参考值与误差校验",
        "verif_intro": (
            "本面板实时执行三项核心数学检验：(1) 样本股价处的到期收益与解析分段线性函数对比；"
            "(2) 由多腿构建的合成远期（+1 看涨, -1 看跌）的看涨-看跌平价检验；"
            "(3) 组合 Black-Scholes 总价值与各单腿 Black-Scholes 价格之和的一致性检验。"
        ),
        "badge_pass": "通过 PASS",
        "badge_fail": "异常 / 未通过",
        "verif_metric": "校验项 / 指标",
        "verif_ref": "参考值 / 理论目标",
        "verif_computed": "计算结果",
        "verif_error": "绝对误差",
        "verif_status": "状态",
        "check1_title": "校验 1 — 到期收益 vs. 解析分段线性收益（样本股价检验）",
        "check1_desc": (
            "在多个关键样本股价上，对比逐腿内在价值求和与独立构建的解析分段线性公式"
            "（由 S=0 截距与各唯一行权价处的斜率跳变推导）是否完全一致。"
        ),
        "c1_col_spot": "样本到期价 S_T",
        "c1_col_analytic": "解析分段线性收益",
        "c1_col_legsum": "逐腿求和收益",
        "c1_max_err_lbl": "全部样本点最大绝对误差",
        "check2_title": "校验 2 — 多腿合成远期的看涨-看跌平价检验（Put-Call Parity）",
        "check2_desc": (
            "通过策略引擎构建两腿合成远期（同期限同行权价 +1 Call, -1 Put），"
            "检验 C - P = S₀ - K·exp(-rT)、到期收益恒等于 S_T - K，以及组合 Delta 恒等于 1。"
        ),
        "lbl_c2_atm_val": "合成远期 BS 价值（平值 K = {k:.2f}）",
        "lbl_c2_otm_val": "合成远期 BS 价值（非平值 K = {k:.2f}）",
        "lbl_c2_expiry": "合成远期到期收益最大误差 vs (S_T - K)",
        "lbl_c2_delta": "合成远期组合 Delta (Δ)",
        "lbl_c2_gamma_vega": "合成远期 |Gamma| + |Vega|",
        "check3_title": "校验 3 — 组合策略价值 vs. 单腿 Black-Scholes 价格之和",
        "check3_desc": (
            "在当前现价及 5 个测试股价网格上检验组合价值可加性 V_strategy(S) = Σ q_i·BS_i(S)，"
            "并以中心差分检验组合解析 Delta，同时附带固定种子（seed=42）蒙特卡洛现值交叉核验。"
        ),
        "lbl_c3_spot_val": "当前现价 S₀ = {spot:.2f} 处策略 BS 价值",
        "lbl_c3_grid_max": "5 点股价网格最大价值可加性误差",
        "lbl_c3_delta_fd": "组合解析 Delta vs. 中心差分 Δ",
        "lbl_c3_mc_check": "Seed-42 蒙特卡洛贴现收益 vs. BS 价值（4 SE 容差）",
        "cjk_font_fallback_note": "提示：当前运行环境未检测到中文字体，图表坐标轴自动采用英文与数学符号以避免乱码。",
    },
}


# =============================================================================
# 4. Matplotlib Font Configuration & Plotting Helpers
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


def plot_payoff_and_value(
    spot_grid,
    legs,
    S0,
    T,
    r,
    sigma,
    pw_data,
    show_leg_payoffs,
    show_mid_curve,
    use_zh_labels,
):
    """Dual-panel chart: (Left) Net P&L at expiry vs current BS; (Right) Gross payoff vs current BS value."""
    exp_payoff = strategy_expiry_payoff(spot_grid, legs)
    exp_pnl = exp_payoff - pw_data["net_cost"]
    curr_val = strategy_bs_value(spot_grid, legs, T, r, sigma)
    curr_pnl = curr_val - pw_data["net_cost"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6), dpi=120)

    # --- Left Panel: Net P&L ---
    ax1.axhline(0.0, color="#374151", linewidth=1.1)
    ax1.axvline(
        S0,
        color="#6B7280",
        linestyle=":",
        linewidth=1.4,
        label=(f"当前现价 S₀ = {S0:.2f}" if use_zh_labels else f"Current Spot S₀ = {S0:.2f}"),
    )
    ax1.fill_between(
        spot_grid, exp_pnl, 0.0, where=(exp_pnl >= 0.0), interpolate=True, color="#10B981", alpha=0.14
    )
    ax1.fill_between(
        spot_grid, exp_pnl, 0.0, where=(exp_pnl < 0.0), interpolate=True, color="#EF4444", alpha=0.14
    )
    ax1.plot(
        spot_grid,
        exp_pnl,
        color="#111827",
        linewidth=2.3,
        label=("到期净盈亏 (T=0)" if use_zh_labels else "Expiry P&L (T=0)"),
    )
    if show_mid_curve and T > 0.02:
        mid_pnl = strategy_bs_pnl(spot_grid, legs, 0.5 * T, r, sigma)
        ax1.plot(
            spot_grid,
            mid_pnl,
            color="#D97706",
            linewidth=1.7,
            linestyle="-.",
            label=("半程 BS 盈亏 (T/2)" if use_zh_labels else "Mid-Life BS P&L (T/2)"),
        )
    ax1.plot(
        spot_grid,
        curr_pnl,
        color="#2563EB",
        linewidth=2.2,
        linestyle="--",
        label=(f"当前 BS 盈亏 (T={T:.2f}y)" if use_zh_labels else f"Current BS P&L (T={T:.2f}y)"),
    )

    # Mark breakeven points that fall within plotted range
    s_min, s_max = float(spot_grid[0]), float(spot_grid[-1])
    visible_be = [be for be in pw_data["breakevens"] if s_min <= be <= s_max]
    if visible_be:
        ax1.scatter(
            visible_be,
            [0.0] * len(visible_be),
            color="#7C3AED",
            s=65,
            zorder=6,
            label=("盈亏平衡点" if use_zh_labels else "Breakeven(s)"),
        )
        for be in visible_be:
            ax1.annotate(
                f"{be:.2f}",
                xy=(be, 0.0),
                xytext=(0, 10),
                textcoords="offset points",
                ha="center",
                fontsize=8.2,
                fontweight="bold",
                color="#5B21B6",
            )

    ax1.set_title(
        "净盈亏曲线：到期 vs. 当前 Black-Scholes"
        if use_zh_labels
        else "Net Profit / Loss: Expiry vs. Current Black-Scholes",
        fontsize=11,
        fontweight="bold",
    )
    ax1.set_xlabel("标的股价 S" if use_zh_labels else "Underlying Spot Price (S)")
    ax1.set_ylabel("净盈亏 (P&L)" if use_zh_labels else "Net Profit / Loss")
    ax1.grid(True, linestyle=":", alpha=0.55)
    ax1.legend(frameon=True, fontsize=8.3)

    # --- Right Panel: Gross Payoff vs. Current BS Value ---
    ax2.axhline(0.0, color="#374151", linewidth=1.0)
    ax2.axvline(S0, color="#6B7280", linestyle=":", linewidth=1.4)

    if show_leg_payoffs:
        leg_colors = ["#0EA5E9", "#F59E0B", "#10B981", "#EC4899", "#8B5CF6", "#64748B"]
        for idx, leg in enumerate(legs):
            if leg["quantity"] == 0:
                continue
            lp = leg_expiry_payoff(spot_grid, leg)
            lbl = f"{leg['quantity']:+d} {'C' if leg['option_type'] == 'call' else 'P'}@{leg['strike']:g}"
            ax2.plot(
                spot_grid,
                lp,
                color=leg_colors[idx % len(leg_colors)],
                linewidth=1.2,
                linestyle=":",
                alpha=0.80,
                label=lbl,
            )

    ax2.plot(
        spot_grid,
        exp_payoff,
        color="#111827",
        linewidth=2.3,
        label=("组合到期总收益" if use_zh_labels else "Portfolio Expiry Payoff"),
    )
    ax2.plot(
        spot_grid,
        curr_val,
        color="#059669",
        linewidth=2.3,
        linestyle="--",
        label=("当前 BS 组合价值" if use_zh_labels else "Current BS Portfolio Value"),
    )

    val_at_s0 = strategy_bs_value(S0, legs, T, r, sigma)
    ax2.scatter([S0], [val_at_s0], color="#059669", s=55, zorder=6)

    ax2.set_title(
        "组合价值曲线：到期总收益 vs. 当前 BS 价值"
        if use_zh_labels
        else "Portfolio Value: Expiry Payoff vs. Current BS Value",
        fontsize=11,
        fontweight="bold",
    )
    ax2.set_xlabel("标的股价 S" if use_zh_labels else "Underlying Spot Price (S)")
    ax2.set_ylabel("组合价值 / 收益" if use_zh_labels else "Portfolio Value / Payoff")
    ax2.grid(True, linestyle=":", alpha=0.55)
    ax2.legend(frameon=True, fontsize=8.0, ncol=2 if show_leg_payoffs else 1)

    fig.tight_layout()
    return fig


def plot_greeks_vs_spot(spot_grid, legs, S0, T, r, sigma, use_zh_labels):
    """2x2 panel showing combined Delta, Gamma, Vega (per 1% vol), and Theta (per day) vs spot."""
    g_grid = strategy_bs_greeks(spot_grid, legs, T, r, sigma)
    fig, axes = plt.subplots(2, 2, figsize=(11.8, 5.8), dpi=120)

    specs = [
        (
            axes[0, 0],
            g_grid["delta"],
            "#2563EB",
            "组合 Delta (Δ)" if use_zh_labels else "Combined Delta (Δ)",
            "Δ",
        ),
        (
            axes[0, 1],
            g_grid["gamma"],
            "#7C3AED",
            "组合 Gamma (Γ)" if use_zh_labels else "Combined Gamma (Γ)",
            "Γ",
        ),
        (
            axes[1, 0],
            g_grid["vega"] / 100.0,
            "#059669",
            "组合 Vega（每 +1% 波动率）" if use_zh_labels else "Combined Vega (per +1% Vol)",
            "Vega / 100",
        ),
        (
            axes[1, 1],
            g_grid["theta"] / 365.0,
            "#DC2626",
            "组合 Theta（每日时间衰减）" if use_zh_labels else "Combined Theta (per Day)",
            "Theta / 365",
        ),
    ]

    for ax, y_vals, color, title, ylabel in specs:
        ax.plot(spot_grid, y_vals, color=color, linewidth=2.1)
        ax.axhline(0.0, color="#6B7280", linewidth=0.9)
        ax.axvline(S0, color="#9CA3AF", linestyle="--", linewidth=1.2)
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.set_xlabel("标的股价 S" if use_zh_labels else "Spot Price (S)")
        ax.set_ylabel(ylabel)
        ax.grid(True, linestyle=":", alpha=0.55)

    fig.tight_layout()
    return fig


# =============================================================================
# 5. Pure-Markdown Table Helper (Zero pandas Dependency)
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
# 6. Session State Initialization & Callbacks
# =============================================================================

def init_session_state():
    """Initialize all widget defaults cleanly on first load."""
    defaults = {
        "lang": "en",
        "inp_preset": "iron_condor",
        "inp_S": 100.0,
        "inp_T": 0.50,
        "inp_r_pct": 5.0,
        "inp_sigma_pct": 25.0,
        "inp_spot_range_pct": 35,
        "inp_show_legs": False,
        "inp_show_mid": True,
        "inp_num_legs": 4,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val

    if "legs_initialized" not in st.session_state:
        S = float(st.session_state["inp_S"])
        T = float(st.session_state["inp_T"])
        r = float(st.session_state["inp_r_pct"]) / 100.0
        sigma = float(st.session_state["inp_sigma_pct"]) / 100.0
        preset_legs = build_strategy_preset("iron_condor", S, T, r, sigma)
        st.session_state["inp_num_legs"] = len(preset_legs)
        for idx in range(MAX_LEGS):
            if idx < len(preset_legs):
                leg = preset_legs[idx]
                st.session_state[f"leg_type_{idx}"] = leg["option_type"]
                st.session_state[f"leg_strike_{idx}"] = float(leg["strike"])
                st.session_state[f"leg_prem_{idx}"] = float(leg["premium"])
                st.session_state[f"leg_qty_{idx}"] = int(leg["quantity"])
            else:
                st.session_state[f"leg_type_{idx}"] = "call"
                st.session_state[f"leg_strike_{idx}"] = float(S)
                st.session_state[f"leg_prem_{idx}"] = round(bs_price(S, S, T, r, sigma, "call"), 4)
                st.session_state[f"leg_qty_{idx}"] = 1
        st.session_state["legs_initialized"] = True


def cb_apply_preset():
    """Load the chosen strategy preset using current market parameters."""
    preset_key = st.session_state["inp_preset"]
    S = float(st.session_state["inp_S"])
    T = float(st.session_state["inp_T"])
    r = float(st.session_state["inp_r_pct"]) / 100.0
    sigma = float(st.session_state["inp_sigma_pct"]) / 100.0

    preset_legs = build_strategy_preset(preset_key, S, T, r, sigma)
    st.session_state["inp_num_legs"] = len(preset_legs)
    for idx, leg in enumerate(preset_legs):
        st.session_state[f"leg_type_{idx}"] = leg["option_type"]
        st.session_state[f"leg_strike_{idx}"] = float(leg["strike"])
        st.session_state[f"leg_prem_{idx}"] = float(leg["premium"])
        st.session_state[f"leg_qty_{idx}"] = int(leg["quantity"])


def cb_sync_premiums_to_bs():
    """Set every active leg's entry premium to its theoretical Black-Scholes price."""
    S = float(st.session_state["inp_S"])
    T = float(st.session_state["inp_T"])
    r = float(st.session_state["inp_r_pct"]) / 100.0
    sigma = float(st.session_state["inp_sigma_pct"]) / 100.0
    num_legs = int(st.session_state["inp_num_legs"])

    if S <= 0.0 or T <= 0.0 or sigma <= 0.0:
        return

    for idx in range(num_legs):
        otype = st.session_state[f"leg_type_{idx}"]
        strike = float(st.session_state[f"leg_strike_{idx}"])
        if strike > 0.0:
            st.session_state[f"leg_prem_{idx}"] = round(
                bs_price(S, strike, T, r, sigma, option_type=otype), 4
            )


# =============================================================================
# 7. Main Streamlit Application
# =============================================================================

def main():
    st.set_page_config(
        page_title="#08 · Option Strategies",
        page_icon="🎯",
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
    preset_label_map = {
        "long_call": t["preset_long_call"],
        "short_call": t["preset_short_call"],
        "long_put": t["preset_long_put"],
        "short_put": t["preset_short_put"],
        "bull_call": t["preset_bull_call"],
        "bear_put": t["preset_bear_put"],
        "straddle": t["preset_straddle"],
        "strangle": t["preset_strangle"],
        "iron_condor": t["preset_iron_condor"],
        "butterfly": t["preset_butterfly"],
        "synth_fwd": t["preset_synth_fwd"],
    }

    with st.sidebar:
        st.header(t["sidebar_header"])

        st.markdown(f"**{t['presets_label']}**")
        st.selectbox(
            t["preset_select_label"],
            options=PRESET_KEYS,
            format_func=lambda k: preset_label_map[k],
            key="inp_preset",
        )
        st.button(t["apply_preset_btn"], on_click=cb_apply_preset)
        st.button(
            t["sync_prem_btn"],
            on_click=cb_sync_premiums_to_bs,
            help=t["sync_prem_help"],
        )

        st.divider()
        st.subheader(t["market_params_header"])
        st.number_input(
            t["spot"],
            min_value=0.01,
            max_value=100000.0,
            step=1.0,
            format="%.2f",
            key="inp_S",
        )
        st.number_input(
            t["maturity"],
            min_value=0.01,
            max_value=30.0,
            step=0.05,
            format="%.4f",
            key="inp_T",
        )
        st.number_input(
            t["rate"],
            min_value=-10.0,
            max_value=40.0,
            step=0.25,
            format="%.2f",
            key="inp_r_pct",
        )
        st.number_input(
            t["vol"],
            min_value=0.5,
            max_value=300.0,
            step=1.0,
            format="%.2f",
            key="inp_sigma_pct",
        )

        st.divider()
        st.slider(t["spot_range_pct"], min_value=15, max_value=80, step=5, key="inp_spot_range_pct")
        st.checkbox(t["show_leg_payoffs"], key="inp_show_legs")
        st.checkbox(t["show_mid_curve"], key="inp_show_mid")

    S0 = float(st.session_state["inp_S"])
    T = float(st.session_state["inp_T"])
    r = float(st.session_state["inp_r_pct"]) / 100.0
    sigma = float(st.session_state["inp_sigma_pct"]) / 100.0
    spot_range_pct = int(st.session_state["inp_spot_range_pct"])
    show_leg_payoffs = bool(st.session_state["inp_show_legs"])
    show_mid_curve = bool(st.session_state["inp_show_mid"])

    if S0 <= 0.0 or T <= 0.0 or sigma <= 0.0:
        st.error(t["err_market_params"])
        return

    # -------------------------------------------------------------------------
    # Section 1: Editable Multi-Leg Builder
    # -------------------------------------------------------------------------
    st.header(t["sec1_header"])
    st.caption(t["sec1_help"])

    num_legs = st.slider(
        t["num_legs_label"], min_value=1, max_value=MAX_LEGS, step=1, key="inp_num_legs"
    )

    hdr = st.columns([0.5, 1.3, 1.2, 1.3, 1.2, 1.1])
    hdr[0].markdown(f"**{t['col_leg_idx']}**")
    hdr[1].markdown(f"**{t['col_leg_type']}**")
    hdr[2].markdown(f"**{t['col_leg_strike']}**")
    hdr[3].markdown(f"**{t['col_leg_prem']}**")
    hdr[4].markdown(f"**{t['col_leg_qty']}**")
    hdr[5].markdown(f"**{t['col_leg_bs']}**")

    legs = []
    for idx in range(num_legs):
        row = st.columns([0.5, 1.3, 1.2, 1.3, 1.2, 1.1])
        row[0].markdown(f"**#{idx + 1}**")
        otype = row[1].selectbox(
            f"type_{idx}",
            options=["call", "put"],
            format_func=lambda x: t["type_call"] if x == "call" else t["type_put"],
            key=f"leg_type_{idx}",
            label_visibility="collapsed",
        )
        strike = row[2].number_input(
            f"strike_{idx}",
            min_value=0.01,
            max_value=100000.0,
            step=1.0,
            format="%.2f",
            key=f"leg_strike_{idx}",
            label_visibility="collapsed",
        )
        prem = row[3].number_input(
            f"prem_{idx}",
            min_value=0.0,
            max_value=100000.0,
            step=0.10,
            format="%.4f",
            key=f"leg_prem_{idx}",
            label_visibility="collapsed",
        )
        qty = row[4].number_input(
            f"qty_{idx}",
            min_value=-20,
            max_value=20,
            step=1,
            key=f"leg_qty_{idx}",
            label_visibility="collapsed",
        )
        unit_bs = bs_price(S0, float(strike), T, r, sigma, option_type=otype)
        row[5].markdown(f"`{unit_bs:.4f}`")

        legs.append(
            {
                "option_type": otype,
                "strike": float(strike),
                "premium": float(prem),
                "quantity": int(qty),
            }
        )

    active_legs = [leg for leg in legs if leg["quantity"] != 0]
    if not active_legs:
        st.error(t["err_no_active_legs"])
        return
    if any(leg["strike"] <= 0.0 for leg in active_legs):
        st.error(t["err_invalid_strike"])
        return
    if any(leg["premium"] < 0.0 for leg in active_legs):
        st.error(t["err_invalid_premium"])
        return

    # Core strategy analytics
    pw = build_analytic_piecewise_payoff(active_legs)
    net_cost = pw["net_cost"]
    curr_val_s0 = strategy_bs_value(S0, active_legs, T, r, sigma)
    curr_pnl_s0 = curr_val_s0 - net_cost
    comb_greeks = strategy_bs_greeks(S0, active_legs, T, r, sigma)
    mc = monte_carlo_strategy_metrics(S0, T, r, sigma, active_legs, num_paths=MC_PATHS, seed=MC_SEED)

    st.divider()

    # -------------------------------------------------------------------------
    # Section 2: Risk-Reward Summary Metrics
    # -------------------------------------------------------------------------
    st.header(t["sec2_header"])

    if net_cost > 1e-9:
        cost_str = f"{net_cost:.4f} ({t['debit_tag']})"
    elif net_cost < -1e-9:
        cost_str = f"{abs(net_cost):.4f} ({t['credit_tag']})"
    else:
        cost_str = f"0.0000 ({t['zero_cost_tag']})"

    max_prof_str = t["unlimited_txt"] if math.isinf(pw["max_profit"]) else f"{pw['max_profit']:+.4f}"

    if math.isinf(pw["max_loss"]):
        max_loss_str = t["unlimited_txt"]
    elif pw["max_loss"] <= 1e-10:
        max_loss_str = t["locked_profit_txt"]
    else:
        max_loss_str = f"{pw['max_loss']:.4f}"

    if pw["breakevens"]:
        be_str = ", ".join(f"{b:.2f}" for b in pw["breakevens"])
    else:
        be_str = t["none_txt"]

    m1, m2, m3, m4, m5, m6 = st.columns(6)
    m1.metric(t["metric_net_cost"], cost_str)
    m2.metric(t["metric_curr_val"], f"{curr_val_s0:.4f}")
    m3.metric(t["metric_curr_pnl"], f"{curr_pnl_s0:+.4f}")
    m4.metric(t["metric_max_profit"], max_prof_str)
    m5.metric(t["metric_max_loss"], max_loss_str)
    m6.metric(t["metric_breakevens"], be_str)

    st.caption(
        t["mc_caption"].format(
            pop=mc["pop"] * 100.0,
            exp_pnl=mc["exp_pnl"],
            mc_pv=mc["mc_pv"],
            mc_se=mc["mc_se"],
        )
    )

    st.divider()

    # -------------------------------------------------------------------------
    # Section 3: Payoff-at-Expiry & Current Black-Scholes Value Charts
    # -------------------------------------------------------------------------
    st.header(t["sec3_header"])
    st.markdown(t["sec3_desc"])

    # Determine a clean spot plotting window that spans S0 and all active strikes
    strikes_list = [leg["strike"] for leg in active_legs]
    half_span = S0 * (spot_range_pct / 100.0)
    s_low = max(0.01, min(S0 - half_span, min(strikes_list) * 0.85))
    s_high = max(S0 + half_span, max(strikes_list) * 1.15)
    spot_grid = np.linspace(s_low, s_high, 320)

    fig_main = plot_payoff_and_value(
        spot_grid,
        active_legs,
        S0,
        T,
        r,
        sigma,
        pw,
        show_leg_payoffs,
        show_mid_curve,
        use_zh_plot,
    )
    st.pyplot(fig_main)
    plt.close(fig_main)

    st.divider()

    # -------------------------------------------------------------------------
    # Section 4: Combined Greeks Table & Spot Curves
    # -------------------------------------------------------------------------
    st.header(t["sec4_header"])
    st.caption(t["sec4_desc"].format(spot=S0))

    render_markdown_table(
        [t["greeks_col_name"], t["greeks_col_total"], t["greeks_col_per_unit"]],
        [
            [t["greeks_delta"], f"{comb_greeks['delta']:+.6f}", f"{comb_greeks['delta']:+.4f} / +1 S"],
            [t["greeks_gamma"], f"{comb_greeks['gamma']:+.6f}", f"{comb_greeks['gamma']:+.5f} / +1 S"],
            [t["greeks_vega"], f"{comb_greeks['vega']:+.6f}", f"{comb_greeks['vega'] / 100.0:+.4f} / +1% σ"],
            [t["greeks_theta"], f"{comb_greeks['theta']:+.6f}", f"{comb_greeks['theta'] / 365.0:+.4f} / day"],
            [t["greeks_rho"], f"{comb_greeks['rho']:+.6f}", f"{comb_greeks['rho'] / 100.0:+.4f} / +1% r"],
        ],
        alignments=["left", "right", "right"],
    )

    fig_greeks = plot_greeks_vs_spot(spot_grid, active_legs, S0, T, r, sigma, use_zh_plot)
    st.pyplot(fig_greeks)
    plt.close(fig_greeks)

    with st.expander(t["greeks_leg_expander"], expanded=False):
        leg_rows = []
        for idx, leg in enumerate(active_legs, start=1):
            q = leg["quantity"]
            otype = leg["option_type"]
            k = leg["strike"]
            val_leg = q * bs_price(S0, k, T, r, sigma, option_type=otype)
            g_leg = bs_greeks(S0, k, T, r, sigma, option_type=otype)
            desc = f"#{idx}: {q:+d} {'Call' if otype == 'call' else 'Put'} @ K={k:.2f}"
            leg_rows.append(
                [
                    desc,
                    f"{val_leg:+.4f}",
                    f"{q * g_leg['delta']:+.4f}",
                    f"{q * g_leg['gamma']:+.5f}",
                    f"{q * g_leg['vega'] / 100.0:+.4f}",
                    f"{q * g_leg['theta'] / 365.0:+.4f}",
                ]
            )
        render_markdown_table(
            [t["greeks_leg_hdr_leg"], "BS Value", "Δ", "Γ", "Vega/100", "Theta/365"],
            leg_rows,
            alignments=["left", "right", "right", "right", "right", "right"],
        )

    if lang == "zh" and not use_zh_plot:
        st.caption(t["cjk_font_fallback_note"])

    st.divider()

    # -------------------------------------------------------------------------
    # Section 5: Verification Panel (Reference Values & Error Checks)
    # -------------------------------------------------------------------------
    st.header(t["sec5_header"])
    st.markdown(t["verif_intro"])

    # Round 4 uniform summary panel: slot reserved at the top of this section,
    # filled at the end once every detailed check below has been computed.
    verification_panel_slot = st.empty()

    # --- Check 1: Payoff at Expiry vs. Analytic Piecewise-Linear Payoff ---
    st.subheader(t["check1_title"])
    st.caption(t["check1_desc"])

    sample_spots_raw = [
        0.0,
        round(0.75 * S0, 2),
        round(min(strikes_list), 2),
        round(S0, 2),
        round(max(strikes_list), 2),
        round(1.25 * S0, 2),
    ]
    sample_spots = sorted({s for s in sample_spots_raw if s >= 0.0})

    c1_rows = []
    max_c1_err = 0.0
    for sp in sample_spots:
        analytic_payoff = evaluate_piecewise(sp, pw, gross=True)
        legsum_payoff = strategy_expiry_payoff(sp, active_legs)
        err = abs(legsum_payoff - analytic_payoff)
        if err > max_c1_err:
            max_c1_err = err
        c1_rows.append(
            [
                f"{sp:.2f}",
                f"{analytic_payoff:+.6f}",
                f"{legsum_payoff:+.6f}",
                f"{err:.2e}",
                t["badge_pass"] if err < 1e-10 else t["badge_fail"],
            ]
        )

    c1_rows.append(
        [
            f"**{t['c1_max_err_lbl']}**",
            "—",
            "—",
            f"**{max_c1_err:.2e}**",
            t["badge_pass"] if max_c1_err < 1e-10 else t["badge_fail"],
        ]
    )

    render_markdown_table(
        [t["c1_col_spot"], t["c1_col_analytic"], t["c1_col_legsum"], t["verif_error"], t["verif_status"]],
        c1_rows,
        alignments=["right", "right", "right", "right", "center"],
    )

    # --- Check 2: Put-Call Parity for a Synthetic Forward Built from Legs ---
    st.subheader(t["check2_title"])
    st.caption(t["check2_desc"])

    k_atm = S0
    k_otm = round(S0 * 1.05, 2)
    synth_atm_legs = [
        {"option_type": "call", "strike": k_atm, "premium": 0.0, "quantity": 1},
        {"option_type": "put", "strike": k_atm, "premium": 0.0, "quantity": -1},
    ]
    synth_otm_legs = [
        {"option_type": "call", "strike": k_otm, "premium": 0.0, "quantity": 1},
        {"option_type": "put", "strike": k_otm, "premium": 0.0, "quantity": -1},
    ]

    synth_atm_val = strategy_bs_value(S0, synth_atm_legs, T, r, sigma)
    fwd_pv_atm = S0 - k_atm * math.exp(-r * T)
    err_atm = abs(synth_atm_val - fwd_pv_atm)

    synth_otm_val = strategy_bs_value(S0, synth_otm_legs, T, r, sigma)
    fwd_pv_otm = S0 - k_otm * math.exp(-r * T)
    err_otm = abs(synth_otm_val - fwd_pv_otm)

    synth_test_spots = np.array([0.0, 0.5 * S0, S0, 1.5 * S0, 2.0 * S0], dtype=np.float64)
    synth_exp_err = float(
        np.max(np.abs(strategy_expiry_payoff(synth_test_spots, synth_atm_legs) - (synth_test_spots - k_atm)))
    )

    synth_greeks = strategy_bs_greeks(S0, synth_atm_legs, T, r, sigma)
    err_synth_delta = abs(synth_greeks["delta"] - 1.0)
    err_synth_gv = abs(synth_greeks["gamma"]) + abs(synth_greeks["vega"])

    c2_rows = [
        [
            t["lbl_c2_atm_val"].format(k=k_atm),
            f"{fwd_pv_atm:+.8f}",
            f"{synth_atm_val:+.8f}",
            f"{err_atm:.2e}",
            t["badge_pass"] if err_atm < 1e-10 else t["badge_fail"],
        ],
        [
            t["lbl_c2_otm_val"].format(k=k_otm),
            f"{fwd_pv_otm:+.8f}",
            f"{synth_otm_val:+.8f}",
            f"{err_otm:.2e}",
            t["badge_pass"] if err_otm < 1e-10 else t["badge_fail"],
        ],
        [
            t["lbl_c2_expiry"],
            "0.00000000",
            f"{synth_exp_err:.2e}",
            f"{synth_exp_err:.2e}",
            t["badge_pass"] if synth_exp_err < 1e-10 else t["badge_fail"],
        ],
        [
            t["lbl_c2_delta"],
            "1.00000000",
            f"{synth_greeks['delta']:.8f}",
            f"{err_synth_delta:.2e}",
            t["badge_pass"] if err_synth_delta < 1e-10 else t["badge_fail"],
        ],
        [
            t["lbl_c2_gamma_vega"],
            "0.00000000",
            f"{err_synth_gv:.2e}",
            f"{err_synth_gv:.2e}",
            t["badge_pass"] if err_synth_gv < 1e-10 else t["badge_fail"],
        ],
    ]

    render_markdown_table(
        [t["verif_metric"], t["verif_ref"], t["verif_computed"], t["verif_error"], t["verif_status"]],
        c2_rows,
        alignments=["left", "right", "right", "right", "center"],
    )

    # --- Check 3: Strategy Value vs. Sum of Leg Black-Scholes Prices ---
    st.subheader(t["check3_title"])
    st.caption(t["check3_desc"])

    explicit_leg_sum_s0 = sum(
        leg["quantity"] * bs_price(S0, leg["strike"], T, r, sigma, option_type=leg["option_type"])
        for leg in active_legs
    )
    err_add_s0 = abs(curr_val_s0 - explicit_leg_sum_s0)

    test_grid = np.array([0.8 * S0, 0.9 * S0, S0, 1.1 * S0, 1.2 * S0], dtype=np.float64)
    strat_grid_vals = strategy_bs_value(test_grid, active_legs, T, r, sigma)
    explicit_grid_vals = np.array(
        [
            sum(
                leg["quantity"] * bs_price(float(sp), leg["strike"], T, r, sigma, option_type=leg["option_type"])
                for leg in active_legs
            )
            for sp in test_grid
        ],
        dtype=np.float64,
    )
    max_grid_add_err = float(np.max(np.abs(strat_grid_vals - explicit_grid_vals)))

    # Central finite-difference check of portfolio analytical Delta
    h = max(1e-4 * S0, 1e-5)
    v_up = strategy_bs_value(S0 + h, active_legs, T, r, sigma)
    v_dn = strategy_bs_value(S0 - h, active_legs, T, r, sigma)
    fd_delta = (v_up - v_dn) / (2.0 * h)
    err_delta_fd = abs(comb_greeks["delta"] - fd_delta)

    # Seed-42 Monte Carlo discounted payoff check (within 4 standard errors)
    mc_err = abs(mc["mc_pv"] - curr_val_s0)
    mc_tol = max(4.0 * mc["mc_se"], 1e-6)

    c3_rows = [
        [
            t["lbl_c3_spot_val"].format(spot=S0),
            f"{explicit_leg_sum_s0:+.8f}",
            f"{curr_val_s0:+.8f}",
            f"{err_add_s0:.2e}",
            t["badge_pass"] if err_add_s0 < 1e-10 else t["badge_fail"],
        ],
        [
            t["lbl_c3_grid_max"],
            "0.00000000",
            f"{max_grid_add_err:.2e}",
            f"{max_grid_add_err:.2e}",
            t["badge_pass"] if max_grid_add_err < 1e-10 else t["badge_fail"],
        ],
        [
            t["lbl_c3_delta_fd"],
            f"{fd_delta:+.6f}",
            f"{comb_greeks['delta']:+.6f}",
            f"{err_delta_fd:.2e}",
            t["badge_pass"] if err_delta_fd < 1e-5 else t["badge_fail"],
        ],
        [
            t["lbl_c3_mc_check"],
            f"{curr_val_s0:+.4f} (±{mc_tol:.4f})",
            f"{mc['mc_pv']:+.4f}",
            f"{mc_err:.4f}",
            t["badge_pass"] if mc_err <= mc_tol else t["badge_fail"],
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
                    name_en="Expiry payoff vs piecewise-linear identity",
                    name_zh="到期损益与解析分段线性公式对比",
                    passed=bool(max_c1_err < 1e-10),
                    detail_en="max error across sampled expiry spots",
                    detail_zh="各采样到期价格点的最大误差",
                    expected=0.0,
                    actual=float(max_c1_err),
                    tolerance=1e-10,
                ),
                VerificationCheck(
                    name_en="Synthetic-forward put–call parity from legs",
                    name_zh="合成远期组合的看涨–看跌平价",
                    passed=bool(
                        err_atm < 1e-10
                        and err_otm < 1e-10
                        and synth_exp_err < 1e-10
                        and err_synth_delta < 1e-10
                        and err_synth_gv < 1e-10
                    ),
                    detail_en="ATM/OTM value, expiry payoff, delta=1, gamma=vega=0",
                    detail_zh="ATM/OTM 价值、到期损益、delta=1、gamma=vega=0",
                    expected=fwd_pv_atm,
                    actual=synth_atm_val,
                    tolerance=1e-10,
                ),
                VerificationCheck(
                    name_en="Strategy value vs sum of leg BS prices",
                    name_zh="组合价值与各腿 Black–Scholes 价格加总",
                    passed=bool(
                        err_add_s0 < 1e-10
                        and max_grid_add_err < 1e-10
                        and err_delta_fd < 1e-5
                        and mc_err <= mc_tol
                    ),
                    detail_en=(
                        "spot and grid additivity, finite-difference delta, "
                        f"seed-42 MC within 4 SE ({mc_tol:.4f})"
                    ),
                    detail_zh=(
                        "当前价与网格加总一致性、有限差分 delta、"
                        f"seed-42 蒙特卡洛在 4 倍标准误内（{mc_tol:.4f}）"
                    ),
                    expected=explicit_leg_sum_s0,
                    actual=curr_val_s0,
                    tolerance=1e-10,
                ),
            ],
            lang=lang,
            show_heading=False,
        )


if __name__ == "__main__":
    run_with_state_persistence(main, "lab08", PERSISTED_PARAMS)
