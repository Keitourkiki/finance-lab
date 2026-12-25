import math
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
    'flab::w::lab02::lang': "English",
    'opt_type': NO_DEFAULT,
    'flab::w::lab02::unit_mode': 'practitioner',
    'S': NO_DEFAULT,
    'K': NO_DEFAULT,
    'T': NO_DEFAULT,
    'r_pct': NO_DEFAULT,
    'sigma_pct': NO_DEFAULT,
    'flab::w::lab02::selected_greek': NO_DEFAULT,
    'flab::w::lab02::dS': 5.0,
    'flab::w::lab02::dSig_pct': 0.0,
}
from mc_lab.stats_helpers import norm_cdf as _norm_cdf_scalar  # noqa: E402
from mc_lab.stats_helpers import norm_cdf_array, norm_pdf_array  # noqa: E402
from mc_lab.stats_helpers import norm_pdf as _norm_pdf_scalar  # noqa: E402

# ---------------------------------------------------------------------------
# Page Configuration (must be the first Streamlit call)
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Greeks Sensitivity Lab | 期权希腊字母敏感度实验室",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Constants & Pure-Python / NumPy Normal Distribution (no SciPy required)
# ---------------------------------------------------------------------------
SQRT_2 = math.sqrt(2.0)
INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)
DAYS_PER_YEAR = 365.0
MC_SEED = 42
MC_NUM_PATHS = 50_000  # Even number for antithetic variates

GREEK_KEYS = ["delta", "gamma", "vega", "theta", "rho"]


def norm_cdf(x):
    """Polymorphic delegator: scalar -> stats_helpers, array -> array variant."""
    return norm_cdf_array(x) if isinstance(x, np.ndarray) else _norm_cdf_scalar(x)


# ---------------------------------------------------------------------------
# Black-Scholes Pricing, Analytic Greeks & Finite-Difference Verification
# ---------------------------------------------------------------------------
def bs_d1_d2(S, K, T, r, sigma):
    """Compute d1 and d2 for non-dividend-paying European options."""
    sqrt_T = np.sqrt(T)
    vol_sqrt_T = sigma * sqrt_T
    d1 = (np.log(S / K) + (r + 0.5 * sigma * sigma) * T) / vol_sqrt_T
    d2 = d1 - vol_sqrt_T
    return d1, d2


def bs_price(S, K, T, r, sigma, opt_type="call"):
    """Closed-form Black-Scholes price for a European call or put."""
    d1, d2 = bs_d1_d2(S, K, T, r, sigma)
    disc_K = K * np.exp(-r * T)
    if opt_type == "call":
        return S * norm_cdf(d1) - disc_K * norm_cdf(d2)
    return disc_K * norm_cdf(-d2) - S * norm_cdf(-d1)


def bs_greeks_raw(S, K, T, r, sigma, opt_type="call"):
    """
    Closed-form Black-Scholes Greeks as exact mathematical partial derivatives:
      - delta:  dV / dS
      - gamma:  d^2V / dS^2
      - vega:   dV / dsigma           (per +1.00 vol unit)
      - theta: -dV / dT = dV / dt     (per +1 year of elapsed calendar time)
      - rho:    dV / dr               (per +1.00 rate unit)
    Supports both scalars and NumPy arrays.
    """
    d1, d2 = bs_d1_d2(S, K, T, r, sigma)
    sqrt_T = np.sqrt(T)
    pdf_d1 = norm_pdf_array(d1) if isinstance(d1, np.ndarray) else _norm_pdf_scalar(d1)
    disc_K = K * np.exp(-r * T)

    gamma = pdf_d1 / (S * sigma * sqrt_T)
    vega = S * pdf_d1 * sqrt_T
    theta_common = -(S * pdf_d1 * sigma) / (2.0 * sqrt_T)

    if opt_type == "call":
        delta = norm_cdf(d1)
        theta = theta_common - r * disc_K * norm_cdf(d2)
        rho = K * T * np.exp(-r * T) * norm_cdf(d2)
    else:
        delta = norm_cdf(d1) - 1.0
        theta = theta_common + r * disc_K * norm_cdf(-d2)
        rho = -K * T * np.exp(-r * T) * norm_cdf(-d2)

    return {
        "delta": delta,
        "gamma": gamma,
        "vega": vega,
        "theta": theta,
        "rho": rho,
    }


def greek_unit_factors(unit_mode):
    """Scaling factors from raw partial derivatives to display units."""
    if unit_mode == "practitioner":
        return {
            "delta": 1.0,
            "gamma": 1.0,
            "vega": 0.01,
            "theta": 1.0 / DAYS_PER_YEAR,
            "rho": 0.01,
        }
    return {k: 1.0 for k in GREEK_KEYS}


def scale_greeks(raw_greeks, unit_mode):
    factors = greek_unit_factors(unit_mode)
    return {k: raw_greeks[k] * factors[k] for k in GREEK_KEYS}


def finite_diff_greeks_raw(S, K, T, r, sigma, opt_type="call"):
    """
    Central finite-difference approximations of all 5 Black-Scholes Greeks
    using only the pricing function bs_price. Returns (greeks_dict, steps_dict).
    """
    h_delta = max(1e-5 * S, 1e-6)
    h_gamma = max(1e-4 * S, 1e-5)
    h_vega = min(1e-5, 0.1 * sigma)
    h_theta = min(1e-5, 0.1 * T)
    h_rho = 1e-5

    v0 = float(bs_price(S, K, T, r, sigma, opt_type))

    delta_fd = (
        float(bs_price(S + h_delta, K, T, r, sigma, opt_type))
        - float(bs_price(S - h_delta, K, T, r, sigma, opt_type))
    ) / (2.0 * h_delta)

    gamma_fd = (
        float(bs_price(S + h_gamma, K, T, r, sigma, opt_type))
        - 2.0 * v0
        + float(bs_price(S - h_gamma, K, T, r, sigma, opt_type))
    ) / (h_gamma * h_gamma)

    vega_fd = (
        float(bs_price(S, K, T, r, sigma + h_vega, opt_type))
        - float(bs_price(S, K, T, r, sigma - h_vega, opt_type))
    ) / (2.0 * h_vega)

    # Theta = dV/dt = -dV/dT
    theta_fd = -(
        float(bs_price(S, K, T + h_theta, r, sigma, opt_type))
        - float(bs_price(S, K, T - h_theta, r, sigma, opt_type))
    ) / (2.0 * h_theta)

    rho_fd = (
        float(bs_price(S, K, T, r + h_rho, sigma, opt_type))
        - float(bs_price(S, K, T, r - h_rho, sigma, opt_type))
    ) / (2.0 * h_rho)

    fd_greeks = {
        "delta": delta_fd,
        "gamma": gamma_fd,
        "vega": vega_fd,
        "theta": theta_fd,
        "rho": rho_fd,
    }
    steps = {
        "delta": h_delta,
        "gamma": h_gamma,
        "vega": h_vega,
        "theta": h_theta,
        "rho": h_rho,
    }
    return fd_greeks, steps


def mc_crosscheck(S, K, T, r, sigma, opt_type="call", n_paths=MC_NUM_PATHS, seed=MC_SEED):
    """
    Seed-fixed Monte Carlo cross-check with antithetic variates for
    option price and pathwise Delta. Fully reproducible.
    """
    n_half = n_paths // 2
    rng = np.random.default_rng(seed)
    z = rng.standard_normal(n_half)
    z_all = np.concatenate([z, -z])

    drift = (r - 0.5 * sigma * sigma) * T
    diffusion = sigma * math.sqrt(T) * z_all
    s_t = S * np.exp(drift + diffusion)
    disc = math.exp(-r * T)

    if opt_type == "call":
        payoffs = disc * np.maximum(s_t - K, 0.0)
        pw_delta = disc * (s_t > K).astype(np.float64) * (s_t / S)
    else:
        payoffs = disc * np.maximum(K - s_t, 0.0)
        pw_delta = -disc * (s_t < K).astype(np.float64) * (s_t / S)

    price_pairs = 0.5 * (payoffs[:n_half] + payoffs[n_half:])
    delta_pairs = 0.5 * (pw_delta[:n_half] + pw_delta[n_half:])

    mc_price = float(np.mean(price_pairs))
    mc_price_se = float(np.std(price_pairs, ddof=1) / math.sqrt(n_half))
    mc_delta = float(np.mean(delta_pairs))
    mc_delta_se = float(np.std(delta_pairs, ddof=1) / math.sqrt(n_half))

    return {
        "price": mc_price,
        "price_se": mc_price_se,
        "delta": mc_delta,
        "delta_se": mc_delta_se,
        "n_paths": n_half * 2,
        "seed": seed,
    }


def compute_greek_drivers(greek_key, S, K, T, r, sigma, opt_type, unit_mode):
    """
    Measure how the selected Greek responds to realistic 1-unit shocks in each
    model input around the current slider values.
    """
    base = float(scale_greeks(bs_greeks_raw(S, K, T, r, sigma, opt_type), unit_mode)[greek_key])

    def eval_g(s_v, k_v, t_v, r_v, sig_v):
        return float(
            scale_greeks(bs_greeks_raw(s_v, k_v, t_v, r_v, sig_v, opt_type), unit_mode)[greek_key]
        )

    dt_week = min(7.0 / DAYS_PER_YEAR, 0.5 * T)
    return [
        ("spot", eval_g(S + 1.0, K, T, r, sigma) - base, 1.0),
        ("strike", eval_g(S, K + 1.0, T, r, sigma) - base, 1.0),
        ("time_pass", eval_g(S, K, T - dt_week, r, sigma) - base, dt_week * DAYS_PER_YEAR),
        ("vol", eval_g(S, K, T, r, sigma + 0.01) - base, 1.0),
        ("rate", eval_g(S, K, T, r + 0.01, sigma) - base, 1.0),
    ]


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
        "title": "#02 · Greeks Sensitivity",
        "subtitle": (
            "Interactive Black-Scholes learning lab: explore how Delta, Gamma, Vega, "
            "Theta, and Rho move with spot price and time, understand what drives each "
            "number, and verify every closed-form Greek against finite differences."
        ),
        "lang_label": "Language / 语言",
        "sidebar_header": "Model Parameters",
        "presets_label": "Quick Scenarios",
        "preset_atm": "ATM Benchmark",
        "preset_near": "Near Expiry",
        "preset_itm": "Deep ITM",
        "preset_highvol": "High-Vol OTM",
        "opt_type": "Option Type",
        "call": "Call",
        "put": "Put",
        "unit_mode": "Greek Unit Convention",
        "unit_practitioner": "Practitioner (per 1% / per day)",
        "unit_calculus": "Calculus (raw partial derivative)",
        "slider_S": "Spot Price (S)",
        "slider_K": "Strike Price (K)",
        "slider_T": "Time to Maturity (T, years)",
        "slider_r": "Risk-Free Rate (r, %)",
        "slider_sigma": "Volatility (σ, %)",
        "moneyness_itm": "In-the-Money (ITM)",
        "moneyness_atm": "At-the-Money (ATM)",
        "moneyness_otm": "Out-of-the-Money (OTM)",
        "price_label": "Option Price",
        "intrinsic_label": "Intrinsic Value",
        "time_val_label": "Time Value",
        "verif_badge_pass": "Verified: Analytic vs. Finite-Diff Max Abs Error = {err:.2e} (PASS)",
        "verif_badge_warn": "Check Sensitivity: Max Abs Error = {err:.2e}",
        "tab_spot": "Greeks vs. Spot (S)",
        "tab_time": "Greeks vs. Time (T)",
        "tab_explainer": "What Moves This Number?",
        "tab_verify": "Verification Panel",
        "spot_intro": (
            "Each curve holds K, T, r, and σ fixed while varying the underlying spot "
            "price S. The red marker shows your current spot S; the amber dashed line "
            "marks the strike price K."
        ),
        "time_intro": (
            "Each curve holds S, K, r, and σ fixed while varying time to maturity T. "
            "Moving from right to left simulates calendar time passing toward expiration "
            "(T → 0). When S ≠ K, a faint gray curve shows an ATM option (S = K) for comparison."
        ),
        "font_fallback_note": "",
        "explainer_select": "Select a Greek to inspect",
        "plain_meaning": "Plain-Language Meaning",
        "right_now_header": "Right Now (With Your Sliders)",
        "drivers_header": "What Moves This Number? (Live Local Sensitivities)",
        "drivers_intro": (
            "The table below shocks one input at a time around your current settings "
            "and shows how much the selected Greek moves, alongside the finance intuition."
        ),
        "driver_col_input": "Input Shock",
        "driver_col_change": "Live Change in Greek",
        "driver_col_second": "2nd-Order Name",
        "driver_col_why": "Why It Moves",
        "shock_spot": "Spot S +$1.00",
        "shock_strike": "Strike K +$1.00",
        "shock_time": "Time Passes ({days:.1f} days)",
        "shock_vol": "Volatility σ +1.0%",
        "shock_rate": "Interest Rate r +1.0%",
        "taylor_header": "Interactive Sanity Test: Greek Approximation vs. Exact Repricing",
        "taylor_intro": (
            "Test a combined market move to see how closely Delta + Vega + Theta "
            "(1st order) and adding ½·Gamma·(ΔS)² (2nd order) predict the exact Black-Scholes P&L."
        ),
        "shock_dS": "Spot Move ΔS ($)",
        "shock_dSig": "Vol Move Δσ (percentage pts)",
        "shock_dDays": "Calendar Days Elapsed (Δt)",
        "exact_pnl": "Exact BS P&L",
        "linear_pnl": "1st-Order Approx (Δ, V, Θ)",
        "quad_pnl": "2nd-Order Approx (+½ΓΔS²)",
        "linear_err": "1st-Order Error",
        "quad_err": "2nd-Order Error",
        "verify_header": "Analytic vs. Central Finite-Difference Verification",
        "verify_intro": (
            "Every analytic Greek formula is checked against a central finite-difference "
            "approximation computed purely from the Black-Scholes pricing function. "
            "Agreement to ~1e-8 or better confirms the closed-form formulas are exact."
        ),
        "max_abs_err": "Max Absolute Error",
        "max_rel_err": "Max Relative Error",
        "pcp_err": "Put-Call Parity Residual",
        "col_greek": "Greek",
        "col_unit": "Unit",
        "col_analytic": "Analytic Value",
        "col_fd": "Finite-Diff Value",
        "col_step": "Step Size (h)",
        "col_abs_err": "Abs Error",
        "col_rel_err": "Rel Error",
        "col_status": "Status",
        "status_pass": "PASS",
        "status_check": "CHECK",
        "parity_header": "Exact Put-Call & Greek Parity Identities",
        "parity_col_id": "Identity",
        "parity_col_lhs": "Left-Hand Side",
        "parity_col_rhs": "Right-Hand Side (Theoretical)",
        "parity_col_err": "Abs Residual",
        "bench_header": "Reference Benchmark Values (S=100, K=100, T=1.0, r=5%, σ=20%)",
        "bench_intro": (
            "Standard textbook Black-Scholes benchmark checked independently on every run "
            "so you always have a known ground-truth anchor."
        ),
        "bench_col_metric": "Benchmark Quantity",
        "bench_col_computed": "Computed",
        "bench_col_ref": "Reference",
        "bench_col_err": "Abs Error",
        "mc_header": "Seed-Fixed Monte Carlo Cross-Check (Reproducible, Seed = 42)",
        "mc_intro": (
            "Uses 50,000 antithetic geometric Brownian motion paths with a fixed NumPy "
            "seed (42) to independently confirm the closed-form price and pathwise Delta."
        ),
        "mc_col_qty": "Quantity",
        "mc_col_analytic": "Black-Scholes Analytic",
        "mc_col_mc": "Monte Carlo Estimate",
        "mc_col_se": "Std Error (SE)",
        "mc_col_z": "|z-score|",
        "greek_names": {
            "delta": "Delta (Δ)",
            "gamma": "Gamma (Γ)",
            "vega": "Vega (ν)",
            "theta": "Theta (Θ)",
            "rho": "Rho (ρ)",
        },
        "units_practitioner": {
            "delta": "$ per +$1 S",
            "gamma": "Δ per +$1 S",
            "vega": "$ per +1% σ",
            "theta": "$ per +1 day",
            "rho": "$ per +1% r",
        },
        "units_calculus": {
            "delta": "∂V / ∂S",
            "gamma": "∂²V / ∂S²",
            "vega": "∂V / ∂σ (per 1.00)",
            "theta": "-∂V / ∂T (per year)",
            "rho": "∂V / ∂r (per 1.00)",
        },
        "chart_labels": {
            "price": "Option Price (V)",
            "spot_x": "Spot Price S ($)",
            "time_x": "Time to Maturity T (years)",
            "current": "Current",
            "strike": "Strike K",
            "atm_ref": "ATM ref (S=K)",
        },
        "explainers": {
            "delta": {
                "plain": (
                    "Delta measures how much the option price changes when the underlying "
                    "stock moves up by $1. For a call, Delta sits between 0 and +1; for a put, "
                    "between -1 and 0. Traders also read |Delta| as a rough proxy for the "
                    "probability that the option finishes in-the-money, and as the hedge ratio "
                    "(shares of stock needed to offset small price moves)."
                ),
                "drivers": {
                    "spot": ("Gamma", "Higher spot pushes calls deeper ITM (toward +1) and puts toward 0."),
                    "strike": ("Strike sensitivity", "Raising the strike makes a call harder to finish ITM (lower Δ) and a put more ITM (more negative Δ)."),
                    "time_pass": ("Charm", "As expiry nears, ITM options converge toward ±1 while OTM options collapse toward 0."),
                    "vol": ("Vanna", "Higher volatility spreads out terminal prices, pulling extreme Deltas back toward 0.5 / -0.5."),
                    "rate": ("Rate drift", "Higher rates raise forward stock prices slightly, nudging Delta upward."),
                },
            },
            "gamma": {
                "plain": (
                    "Gamma measures how fast Delta itself changes when the stock moves by $1 "
                    "(the curvature of the option price). It is identical for calls and puts "
                    "with the same strike and maturity, and is always positive for long options. "
                    "High Gamma means your Delta hedge goes stale quickly and large spot moves "
                    "boost option value more than a straight-line Delta estimate predicts."
                ),
                "drivers": {
                    "spot": ("Speed", "Gamma peaks near the strike (ATM) where finish-ITM uncertainty is highest, and fades deep ITM or OTM."),
                    "strike": ("Strike shift", "Moving K closer to S increases Gamma; moving K away from S reduces it."),
                    "time_pass": ("Color", "Near expiry, ATM Gamma spikes sharply ('gamma pin risk'), while OTM/ITM Gamma drops toward 0."),
                    "vol": ("Zomma", "Lower volatility concentrates uncertainty right at the strike (higher ATM Gamma); higher vol flattens the peak."),
                    "rate": ("Rate drift", "Changes in r shift the forward moneyness slightly, modestly tilting Gamma."),
                },
            },
            "vega": {
                "plain": (
                    "Vega measures how much the option price changes when implied volatility "
                    "rises by 1 percentage point (or 1.00 in raw calculus units). Identical for "
                    "calls and puts, Vega is always positive for long options because extra "
                    "volatility widens the upside while downside loss is capped at the premium."
                ),
                "drivers": {
                    "spot": ("Vanna", "Vega peaks near at-the-money (where volatility has the biggest impact on ending ITM) and falls away deep ITM/OTM."),
                    "strike": ("Strike shift", "Moving the strike closer to spot increases Vega; moving it further away decreases Vega."),
                    "time_pass": ("Vega decay", "Less time remaining leaves less room for volatility to act, so Vega shrinks roughly with √T."),
                    "vol": ("Volga / Vomma", "ATM Vega is nearly flat with respect to σ, while OTM/ITM Vega rises when higher vol brings the strike within reach."),
                    "rate": ("Rate drift", "Higher rates shift the forward price slightly, nudging Vega depending on moneyness."),
                },
            },
            "theta": {
                "plain": (
                    "Theta measures time decay: how much value the option loses simply because "
                    "time passes (holding spot and volatility constant). For most long options "
                    "Theta is negative, and decay accelerates sharply in the final weeks for "
                    "at-the-money options. Exception: a deep ITM European put can have positive "
                    "Theta when r > 0 because waiting delays collecting the cash strike K."
                ),
                "drivers": {
                    "spot": ("Spot sensitivity", "Time decay is most severe at-the-money where time value is largest, and smaller deep ITM/OTM."),
                    "strike": ("Strike shift", "Shifting K closer to S concentrates time value and deepens negative Theta."),
                    "time_pass": ("Theta acceleration", "ATM time decay accelerates as expiry approaches (proportional to 1/√T), while far OTM decay slows once value is nearly gone."),
                    "vol": ("Vol impact", "Higher volatility creates more time value that must decay before expiry, making Theta more negative."),
                    "rate": ("Rate impact", "Higher rates increase the financing advantage of calls (more negative call Theta) and offset decay on puts."),
                },
            },
            "rho": {
                "plain": (
                    "Rho measures sensitivity to the risk-free interest rate. Buying a call lets "
                    "you defer paying the strike price K until maturity, so higher interest rates "
                    "make calls more valuable (positive Rho). Buying a put defers receiving K, "
                    "so higher rates make puts less valuable (negative Rho)."
                ),
                "drivers": {
                    "spot": ("Spot sensitivity", "Higher spot increases the chance of exercising a call (larger positive call Rho) and lowers put exercise odds (smaller |put Rho|)."),
                    "strike": ("Strike shift", "A larger strike K represents more deferred cash, affecting discounted K·T·e^(-rT)."),
                    "time_pass": ("Time decay of Rho", "Shorter maturity means less time for interest to compound on the strike, pulling Rho linearly toward 0."),
                    "vol": ("Vol impact", "Higher volatility shifts exercise probabilities N(d2), nudging Rho especially for OTM options."),
                    "rate": ("Rate convexity", "Higher rates increase the discount factor e^(-rT) slightly while also lifting forward moneyness."),
                },
            },
        },
    },
    "zh": {
        "title": "#02 · 希腊字母敏感度分析",
        "subtitle": (
            "交互式 Black-Scholes 金融学习实验：动态观察 Delta、Gamma、Vega、Theta 和 Rho "
            "随标的现价与剩余到期时间的变化，理解每个指标背后的驱动因素，并将每个解析公式与有限差分数值解逐一验证。"
        ),
        "lang_label": "Language / 语言",
        "sidebar_header": "模型参数设置",
        "presets_label": "快捷情景预设",
        "preset_atm": "平值基准 (ATM)",
        "preset_near": "临近到期",
        "preset_itm": "深度实值 (ITM)",
        "preset_highvol": "高波虚值 (OTM)",
        "opt_type": "期权类型",
        "call": "看涨期权 (Call)",
        "put": "看跌期权 (Put)",
        "unit_mode": "希腊字母单位口径",
        "unit_practitioner": "实务口径（每 1% / 每自然日）",
        "unit_calculus": "微积分口径（原始偏导数）",
        "slider_S": "标的现价 (S)",
        "slider_K": "执行价格 (K)",
        "slider_T": "剩余到期时间 (T，年)",
        "slider_r": "无风险利率 (r，%)",
        "slider_sigma": "波动率 (σ，%)",
        "moneyness_itm": "实值 (ITM)",
        "moneyness_atm": "平值 (ATM)",
        "moneyness_otm": "虚值 (OTM)",
        "price_label": "期权理论价格",
        "intrinsic_label": "内在价值",
        "time_val_label": "时间价值",
        "verif_badge_pass": "校验通过：解析解 vs. 有限差分最大绝对误差 = {err:.2e} (PASS)",
        "verif_badge_warn": "请关注精度：最大绝对误差 = {err:.2e}",
        "tab_spot": "希腊字母 vs. 现价 (S)",
        "tab_time": "希腊字母 vs. 到期时间 (T)",
        "tab_explainer": "是什么在推动这个数字？",
        "tab_verify": "数值校验面板",
        "spot_intro": (
            "各图保持 K、T、r、σ 不变，仅改变标的现价 S。红色圆点与虚线标记当前现价 S，"
            "琥珀色点线标记执行价 K（平值位置）。"
        ),
        "time_intro": (
            "各图保持 S、K、r、σ 不变，仅改变剩余到期时间 T。从右向左阅读代表日历时间流逝、"
            "期权逼近到期（T → 0）。当 S ≠ K 时，浅灰色虚线给出平值期权（S = K）作为参照。"
        ),
        "font_fallback_note": (
            "提示：当前运行环境未检测到中文字体，图表坐标轴自动采用英文与数学符号显示以避免乱码。"
        ),
        "explainer_select": "选择要深入解读的希腊字母",
        "plain_meaning": "通俗金融含义",
        "right_now_header": "当前参数下的直观读数",
        "drivers_header": "是什么在推动这个数字？（当前点位实时敏感度）",
        "drivers_intro": (
            "下表在您当前滑块参数附近，每次仅微调一个输入变量，实时计算所选希腊字母的变化幅度，并说明背后的直觉。"
        ),
        "driver_col_input": "输入微调",
        "driver_col_change": "希腊字母实时变化",
        "driver_col_second": "二阶指标名称",
        "driver_col_why": "变动原因（金融直觉）",
        "shock_spot": "标的现价 S +$1.00",
        "shock_strike": "执行价 K +$1.00",
        "shock_time": "时间流逝（{days:.1f} 天）",
        "shock_vol": "波动率 σ +1.0%",
        "shock_rate": "无风险利率 r +1.0%",
        "taylor_header": "交互式验证：希腊字母泰勒近似 vs. Black-Scholes 精确重定价",
        "taylor_intro": (
            "设定一个组合市场冲击，直观对比一阶近似（Delta + Vega + Theta）与加入 "
            "½·Gamma·(ΔS)² 后的二阶近似，看看 Gamma 为什么在大行情中至关重要。"
        ),
        "shock_dS": "现价变动 ΔS ($)",
        "shock_dSig": "波动率变动 Δσ (百分点)",
        "shock_dDays": "经过的自然日 (Δt)",
        "exact_pnl": "BS 精确盈亏",
        "linear_pnl": "一阶近似 (Δ, V, Θ)",
        "quad_pnl": "二阶近似 (+½ΓΔS²)",
        "linear_err": "一阶近似误差",
        "quad_err": "二阶近似误差",
        "verify_header": "解析解 vs. 中心有限差分校验",
        "verify_intro": (
            "所有解析公式均与仅基于定价函数计算的中心有限差分数值解逐一比对。"
            "两者误差通常在 1e-8 量级或更低，验证闭式公式与代码实现完全一致。"
        ),
        "max_abs_err": "最大绝对误差",
        "max_rel_err": "最大相对误差",
        "pcp_err": "看涨-看跌平价残差",
        "col_greek": "希腊字母",
        "col_unit": "单位",
        "col_analytic": "解析解",
        "col_fd": "有限差分值",
        "col_step": "差分步长 (h)",
        "col_abs_err": "绝对误差",
        "col_rel_err": "相对误差",
        "col_status": "状态",
        "status_pass": "通过",
        "status_check": "检查",
        "parity_header": "看涨-看跌平价与希腊字母恒等式校验",
        "parity_col_id": "恒等式",
        "parity_col_lhs": "等式左边 (LHS)",
        "parity_col_rhs": "等式右边 (理论值)",
        "parity_col_err": "绝对残差",
        "bench_header": "经典基准测试值（S=100, K=100, T=1.0, r=5%, σ=20%）",
        "bench_intro": (
            "每次运行都会自动核对这组经典教材基准参数，为整个实验提供可复现的真值锚点。"
        ),
        "bench_col_metric": "基准指标",
        "bench_col_computed": "程序计算值",
        "bench_col_ref": "标准参考值",
        "bench_col_err": "绝对误差",
        "mc_header": "固定随机种子蒙特卡洛交叉验证（Seed = 42，完全可复现）",
        "mc_intro": (
            "采用固定随机种子（42）生成 50,000 条对偶变量（antithetic）几何布朗运动路径，"
            "独立交叉验证 Black-Scholes 理论价格与路径微分法（Pathwise）Delta。"
        ),
        "mc_col_qty": "验证项目",
        "mc_col_analytic": "Black-Scholes 解析解",
        "mc_col_mc": "蒙特卡洛估计值",
        "mc_col_se": "标准误 (SE)",
        "mc_col_z": "|z 统计量|",
        "greek_names": {
            "delta": "Delta (Δ)",
            "gamma": "Gamma (Γ)",
            "vega": "Vega (ν)",
            "theta": "Theta (Θ)",
            "rho": "Rho (ρ)",
        },
        "units_practitioner": {
            "delta": "每涨 $1 现价 ($)",
            "gamma": "每涨 $1 现价 (Δ)",
            "vega": "每涨 1% 波动率 ($)",
            "theta": "每过 1 天 ($)",
            "rho": "每涨 1% 利率 ($)",
        },
        "units_calculus": {
            "delta": "∂V / ∂S",
            "gamma": "∂²V / ∂S²",
            "vega": "∂V / ∂σ (每 1.00)",
            "theta": "-∂V / ∂T (每年)",
            "rho": "∂V / ∂r (每 1.00)",
        },
        "chart_labels": {
            "price": "期权价格 (V)",
            "spot_x": "标的现价 S ($)",
            "time_x": "剩余到期时间 T (年)",
            "current": "当前点",
            "strike": "执行价 K",
            "atm_ref": "平值参照 (S=K)",
        },
        "explainers": {
            "delta": {
                "plain": (
                    "Delta 衡量标的现价上涨 $1 时，期权价格预计变动多少美元。看涨期权的 Delta "
                    "介于 0 与 +1 之间，看跌期权介于 -1 与 0 之间。交易员常把 |Delta| 近似理解为"
                    "到期时处于实值的概率，也把它当作对冲比率（需要多少股现货来对冲小幅波动）。"
                ),
                "drivers": {
                    "spot": ("Gamma", "现价上涨把看涨期权推向深度实值（逼近 +1），把看跌期权推向虚值（逼近 0）。"),
                    "strike": ("执行价敏感度", "提高执行价 K 会降低看涨期权成为实值的概率（Δ 下降），提高看跌期权实值概率（Δ 更负）。"),
                    "time_pass": ("Charm (时间漂移)", "越接近到期，实值期权 Δ 越向 ±1 靠拢，虚值期权 Δ 越向 0 衰减。"),
                    "vol": ("Vanna", "波动率上升会拉宽到期价格分布，把原本极端的 Delta 拉回 0.5 / -0.5 附近。"),
                    "rate": ("利率漂移", "利率上升略微推高标的远期价格，从而小幅抬升 Delta。"),
                },
            },
            "gamma": {
                "plain": (
                    "Gamma 衡量标的现价每上涨 $1 时，Delta 本身的变化速度（即期权价格曲线的弯曲度）。"
                    "同执行价同到期日的看涨和看跌期权拥有完全相同的 Gamma，且多头期权 Gamma 恒为正。"
                    "Gamma 越大，Delta 对冲越容易迅速失效，大行情下期权真实涨幅也会明显高于单纯用 Delta 的线性预测。"
                ),
                "drivers": {
                    "spot": ("Speed", "Gamma 在平值（S ≈ K）处达到峰值——此时实值/虚值最不确定；进入深度实值或虚值后迅速趋零。"),
                    "strike": ("执行价移动", "执行价 K 越靠近现价 S，Gamma 越高；离得越远，Gamma 越低。"),
                    "time_pass": ("Color", "临近到期时，平值期权的 Gamma 会急剧飙升（钉住风险），而虚值/实值 Gamma 则趋于 0。"),
                    "vol": ("Zomma", "低波动率把不确定性集中在执行价附近（抬高平值 Gamma）；高波动率会把峰值压平、拉宽。"),
                    "rate": ("利率漂移", "利率变动轻微改变远期平值位置，对 Gamma 影响相对温和。"),
                },
            },
            "vega": {
                "plain": (
                    "Vega 衡量隐含波动率上升 1 个百分点（或微积分口径下上升 1.00）时，期权价格的变动。"
                    "看涨和看跌期权的 Vega 完全相同，且多头恒为正：波动越大，潜在收益空间越大，而最大亏损始终锁定在权利金。"
                ),
                "drivers": {
                    "spot": ("Vanna", "Vega 在平值附近最高（波动率对最终能否行权影响最大），在深度实值或虚值处逐渐减小。"),
                    "strike": ("执行价移动", "执行价 K 越靠近现价 S，Vega 越高；越远离现价，Vega 越低。"),
                    "time_pass": ("Vega 衰减", "剩余时间越短，波动率发挥作用的空间越小，Vega 大致按 √T 比例缩小。"),
                    "vol": ("Volga / Vomma", "平值期权 Vega 对波动率几乎不敏感；但虚值/实值期权在波动率升高时 Vega 会明显上升。"),
                    "rate": ("利率漂移", "利率变化微调远期实值程度，从而轻度影响 Vega。"),
                },
            },
            "theta": {
                "plain": (
                    "Theta 衡量时间衰减：当现价和波动率保持不变时，仅仅因为时间流逝，期权每天损失多少价值。"
                    "绝大多数多头期权的 Theta 为负，且平值期权在到期前最后几周衰减最快。"
                    "一个经典例外：当无风险利率 r > 0 时，深度实值的欧式看跌期权 Theta 可能为正，因为等待推迟了收到行权现金 K 的时间。"
                ),
                "drivers": {
                    "spot": ("现价影响", "平值期权的时间价值最大，因此时间衰减（负 Theta）最剧烈；深度实值或虚值衰减较缓。"),
                    "strike": ("执行价移动", "执行价 K 越接近现价 S，时间价值越集中，负 Theta 越深。"),
                    "time_pass": ("衰减加速", "平值期权越临近到期衰减越快（按 1/√T 放大）；深度虚值在价格接近归零后衰减反而变慢。"),
                    "vol": ("波动率影响", "波动率越高，期权包含的时间价值越厚，到期前需要消耗的价值越多，Theta 通常更负。"),
                    "rate": ("利率影响", "更高利率扩大看涨期权延迟支付 K 的融资收益（使看涨 Theta 更负），同时抵消部分看跌期权的时间损耗。"),
                },
            },
            "rho": {
                "plain": (
                    "Rho 衡量期权价格对无风险利率的敏感度。买入看涨期权相当于推迟到到期日再支付现金 K，"
                    "利率越高延迟付款越划算，因此看涨期权 Rho 为正；买入看跌期权则推迟了收到现金 K 的时间，"
                    "利率越高折现损失越大，因此看跌期权 Rho 为负。"
                ),
                "drivers": {
                    "spot": ("现价影响", "现价越高，看涨期权行权概率越大（正 Rho 更大），看跌期权行权概率越小（负 Rho 绝对值更小）。"),
                    "strike": ("执行价移动", "执行价 K 越大，涉及的延迟交割现金流越多，直接影响折现项 K·T·e^(-rT)。"),
                    "time_pass": ("到期衰减", "剩余期限越短，利率复利作用的时间越短，Rho 近似线性地向 0 收敛。"),
                    "vol": ("波动率影响", "波动率上升会改变风险中性行权概率 N(d2)，尤其影响虚值期权的 Rho。"),
                    "rate": ("利率凸性", "利率升高会略微压低折现因子 e^(-rT)，同时也抬高远期平值程度。"),
                },
            },
        },
    },
}


def live_reading_sentence(lang, greek_key, value, opt_type, unit_mode):
    """Build a plain-language live sentence plugging in the current Greek value."""
    opt_word_en = "call" if opt_type == "call" else "put"
    opt_word_zh = "看涨期权" if opt_type == "call" else "看跌期权"

    if lang == "en":
        if greek_key == "delta":
            verb = "gain" if value >= 0 else "lose"
            return (
                f"Right now, **Delta = {value:+.4f}**: if the underlying stock rises by **$1.00**, "
                f"this {opt_word_en} is expected to **{verb} about ${abs(value):.4f}** "
                f"(holding T, r, and σ constant)."
            )
        if greek_key == "gamma":
            return (
                f"Right now, **Gamma = {value:+.5f}**: if the stock rises by **$1.00**, "
                f"the option's Delta is expected to shift by **{value:+.5f}** "
                f"(and the ½·Γ·(ΔS)² curvature boost for a $5 move is **+${0.5 * value * 25:.4f}**)."
            )
        if greek_key == "vega":
            step_txt = "+1 percentage point (+1%)" if unit_mode == "practitioner" else "+1.00 (100 percentage points)"
            return (
                f"Right now, **Vega = {value:+.4f}**: if implied volatility increases by **{step_txt}**, "
                f"this {opt_word_en} is expected to gain **${value:.4f}**."
            )
        if greek_key == "theta":
            period = "1 calendar day" if unit_mode == "practitioner" else "1 full year (linearized)"
            verb = "lose" if value < 0 else "gain"
            return (
                f"Right now, **Theta = {value:+.5f}**: if **{period}** passes with no change in S, r, or σ, "
                f"this {opt_word_en} is expected to **{verb} ${abs(value):.5f}**."
            )
        step_txt = "+1 percentage point (+1%)" if unit_mode == "practitioner" else "+1.00 (100 percentage points)"
        verb = "gain" if value >= 0 else "lose"
        return (
            f"Right now, **Rho = {value:+.4f}**: if the risk-free rate rises by **{step_txt}**, "
            f"this {opt_word_en} is expected to **{verb} ${abs(value):.4f}**."
        )

    # Simplified Chinese
    if greek_key == "delta":
        verb = "上涨" if value >= 0 else "下跌"
        return (
            f"当前 **Delta = {value:+.4f}**：若标的现价上涨 **$1.00**（其余参数不变），"
            f"该{opt_word_zh}理论价格预计**{verb}约 ${abs(value):.4f}**。"
        )
    if greek_key == "gamma":
        return (
            f"当前 **Gamma = {value:+.5f}**：若标的现价上涨 **$1.00**，"
            f"该期权的 Delta 预计变化 **{value:+.5f}**"
            f"（若现价剧烈波动 $5，二阶凸性项 ½·Γ·(ΔS)² 将额外贡献 **+${0.5 * value * 25:.4f}**）。"
        )
    if greek_key == "vega":
        step_txt = "+1 个百分点 (+1%)" if unit_mode == "practitioner" else "+1.00（100 个百分点）"
        return (
            f"当前 **Vega = {value:+.4f}**：若隐含波动率上升 **{step_txt}**，"
            f"该{opt_word_zh}理论价格预计上涨 **${value:.4f}**。"
        )
    if greek_key == "theta":
        period = "1 个自然日" if unit_mode == "practitioner" else "1 整年（线性外推）"
        verb = "损失" if value < 0 else "增加"
        return (
            f"当前 **Theta = {value:+.5f}**：若现价与波动率不变，仅仅经过 **{period}**，"
            f"该{opt_word_zh}预计**{verb} ${abs(value):.5f}** 的时间价值。"
        )
    step_txt = "+1 个百分点 (+1%)" if unit_mode == "practitioner" else "+1.00（100 个百分点）"
    verb = "上涨" if value >= 0 else "下跌"
    return (
        f"当前 **Rho = {value:+.4f}**：若无风险利率上升 **{step_txt}**，"
        f"该{opt_word_zh}理论价格预计**{verb} ${abs(value):.4f}**。"
    )


# ---------------------------------------------------------------------------
# Plotting Functions (Matplotlib only)
# ---------------------------------------------------------------------------
def plot_greeks_grid(
    x_grid,
    current_x,
    price_curve,
    greeks_curves,
    current_price,
    current_greeks,
    mode,
    lang,
    unit_mode,
    cjk_ready,
    strike_k=None,
    atm_price_curve=None,
    atm_greeks_curves=None,
):
    """Render a 2x3 grid of Option Price + all 5 Greeks vs Spot (S) or Time (T)."""
    plot_lang = "zh" if (lang == "zh" and cjk_ready) else "en"
    t = TEXT[plot_lang]
    units = t["units_practitioner"] if unit_mode == "practitioner" else t["units_calculus"]
    cl = t["chart_labels"]

    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.6), dpi=120)
    fig.patch.set_facecolor("#ffffff")

    panels = [
        ("price", cl["price"], "$", price_curve, current_price, atm_price_curve),
        ("delta", t["greek_names"]["delta"], units["delta"], greeks_curves["delta"], current_greeks["delta"], None if atm_greeks_curves is None else atm_greeks_curves["delta"]),
        ("gamma", t["greek_names"]["gamma"], units["gamma"], greeks_curves["gamma"], current_greeks["gamma"], None if atm_greeks_curves is None else atm_greeks_curves["gamma"]),
        ("vega", t["greek_names"]["vega"], units["vega"], greeks_curves["vega"], current_greeks["vega"], None if atm_greeks_curves is None else atm_greeks_curves["vega"]),
        ("theta", t["greek_names"]["theta"], units["theta"], greeks_curves["theta"], current_greeks["theta"], None if atm_greeks_curves is None else atm_greeks_curves["theta"]),
        ("rho", t["greek_names"]["rho"], units["rho"], greeks_curves["rho"], current_greeks["rho"], None if atm_greeks_curves is None else atm_greeks_curves["rho"]),
    ]

    x_label = cl["spot_x"] if mode == "spot" else cl["time_x"]
    line_color = "#1f4e79"
    marker_color = "#d63031"
    strike_color = "#e67e22"
    atm_color = "#95a5a6"

    for idx, (ax, (_key, title, y_unit, y_vals, curr_y, atm_vals)) in enumerate(zip(axes.ravel(), panels, strict=True)):
        ax.set_facecolor("#fafbfd")
        if atm_vals is not None:
            ax.plot(
                x_grid,
                atm_vals,
                color=atm_color,
                linestyle="--",
                linewidth=1.3,
                alpha=0.85,
                label=cl["atm_ref"] if idx == 0 else None,
            )

        ax.plot(
            x_grid,
            y_vals,
            color=line_color,
            linewidth=2.2,
            label=cl["current"] if idx == 0 else None,
        )

        # Zero reference line when curve spans 0
        if np.min(y_vals) < 0.0 < np.max(y_vals):
            ax.axhline(0.0, color="#7f8c8d", linewidth=0.8, linestyle=":")

        if mode == "spot" and strike_k is not None:
            ax.axvline(
                strike_k,
                color=strike_color,
                linestyle=":",
                linewidth=1.4,
                label=cl["strike"] if idx == 0 else None,
            )

        ax.axvline(current_x, color=marker_color, linestyle="--", linewidth=1.1, alpha=0.75)
        ax.scatter([current_x], [curr_y], color=marker_color, s=48, zorder=5, edgecolors="white", linewidths=0.9)

        ax.set_title(title, fontsize=11.5, fontweight="bold", color="#1b2631", pad=7)
        ax.set_xlabel(x_label, fontsize=9.2, color="#34495e")
        ax.set_ylabel(y_unit, fontsize=9.0, color="#34495e")
        ax.grid(True, linestyle="-", linewidth=0.5, color="#e1e7ed")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(labelsize=8.5, colors="#2c3e50")

        if idx == 0:
            ax.legend(fontsize=8.2, frameon=True, facecolor="white", framealpha=0.9, loc="best")

    fig.tight_layout(pad=1.7)
    return fig


def plot_driver_bars(drivers, selected_greek, lang, unit_mode, cjk_ready):
    """Horizontal bar chart showing local sensitivities of the selected Greek."""
    plot_lang = "zh" if (lang == "zh" and cjk_ready) else "en"
    t = TEXT[plot_lang]
    units = t["units_practitioner"] if unit_mode == "practitioner" else t["units_calculus"]

    labels = []
    values = []
    for key, delta_val, meta in drivers:
        if key == "spot":
            labels.append(t["shock_spot"])
        elif key == "strike":
            labels.append(t["shock_strike"])
        elif key == "time_pass":
            labels.append(t["shock_time"].format(days=meta))
        elif key == "vol":
            labels.append(t["shock_vol"])
        else:
            labels.append(t["shock_rate"])
        values.append(delta_val)

    fig, ax = plt.subplots(figsize=(7.6, 3.2), dpi=120)
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#fafbfd")

    y_pos = np.arange(len(labels))
    colors = ["#27ae60" if v >= 0 else "#c0392b" for v in values]
    ax.barh(y_pos, values, color=colors, height=0.55, alpha=0.88)
    ax.axvline(0.0, color="#2c3e50", linewidth=0.9)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=9.2)
    ax.invert_yaxis()
    ax.set_xlabel(f"Δ {t['greek_names'][selected_greek]} ({units[selected_greek]})", fontsize=9.2)
    ax.grid(True, axis="x", linestyle="-", linewidth=0.5, color="#e1e7ed")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    max_abs = max((abs(v) for v in values), default=1e-6)
    pad = max_abs * 0.22 if max_abs > 0 else 1e-4
    ax.set_xlim(-max_abs - pad, max_abs + pad)

    for i, v in enumerate(values):
        offset = pad * 0.14 if v >= 0 else -pad * 0.14
        ha = "left" if v >= 0 else "right"
        ax.text(v + offset, i, f"{v:+.5f}", va="center", ha=ha, fontsize=8.5, color="#1b2631")

    fig.tight_layout(pad=1.1)
    return fig


# ---------------------------------------------------------------------------
# Session State Initialization & Scenario Presets
# ---------------------------------------------------------------------------
def init_state():
    defaults = {
        "opt_type": "call",
        "S": 100.0,
        "K": 100.0,
        "T": 1.00,
        "r_pct": 5.0,
        "sigma_pct": 20.0,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def apply_preset(opt_type, S, K, T, r_pct, sigma_pct):
    st.session_state["opt_type"] = opt_type
    st.session_state["S"] = float(S)
    st.session_state["K"] = float(K)
    st.session_state["T"] = float(T)
    st.session_state["r_pct"] = float(r_pct)
    st.session_state["sigma_pct"] = float(sigma_pct)


# ---------------------------------------------------------------------------
# Main Application
# ---------------------------------------------------------------------------
def main():
    init_state()

    # Sidebar: Language & Controls
    lang_choice = st.sidebar.radio(
        "Language / 语言",
        options=["English", "中文"],
        horizontal=True, key="flab::w::lab02::lang",
    )
    lang = "en" if lang_choice == "English" else "zh"
    t = TEXT[lang]
    cjk_ready = configure_matplotlib(lang)

    st.sidebar.markdown(f"### {t['sidebar_header']}")

    # Quick scenario buttons
    st.sidebar.caption(t["presets_label"])
    pcol1, pcol2 = st.sidebar.columns(2)
    pcol1.button(
        t["preset_atm"],
        on_click=apply_preset,
        args=("call", 100.0, 100.0, 1.00, 5.0, 20.0),
        width="stretch",
    )
    pcol2.button(
        t["preset_near"],
        on_click=apply_preset,
        args=("call", 100.0, 100.0, 0.05, 5.0, 20.0),
        width="stretch",
    )
    pcol3, pcol4 = st.sidebar.columns(2)
    pcol3.button(
        t["preset_itm"],
        on_click=apply_preset,
        args=("put", 80.0, 110.0, 1.00, 5.0, 20.0),
        width="stretch",
    )
    pcol4.button(
        t["preset_highvol"],
        on_click=apply_preset,
        args=("call", 85.0, 105.0, 0.50, 4.0, 55.0),
        width="stretch",
    )

    st.sidebar.divider()

    opt_type = st.sidebar.radio(
        t["opt_type"],
        options=["call", "put"],
        format_func=lambda x: t[x],
        horizontal=True,
        key="opt_type",
    )

    unit_mode = st.sidebar.radio(
        t["unit_mode"],
        options=["practitioner", "calculus"],
        format_func=lambda x: t["unit_practitioner"] if x == "practitioner" else t["unit_calculus"], key="flab::w::lab02::unit_mode",
    )

    S = st.sidebar.slider(t["slider_S"], min_value=10.0, max_value=250.0, step=1.0, key="S")
    K = st.sidebar.slider(t["slider_K"], min_value=10.0, max_value=250.0, step=1.0, key="K")
    T = st.sidebar.slider(t["slider_T"], min_value=0.02, max_value=3.00, step=0.01, key="T")
    r_pct = st.sidebar.slider(t["slider_r"], min_value=0.0, max_value=15.0, step=0.25, key="r_pct")
    sigma_pct = st.sidebar.slider(t["slider_sigma"], min_value=5.0, max_value=100.0, step=1.0, key="sigma_pct")

    r = r_pct / 100.0
    sigma = sigma_pct / 100.0

    # Core calculations at current sliders
    price = float(bs_price(S, K, T, r, sigma, opt_type))
    intrinsic = max(S - K, 0.0) if opt_type == "call" else max(K - S, 0.0)
    time_value = price - intrinsic

    analytic_raw = bs_greeks_raw(S, K, T, r, sigma, opt_type)
    analytic_disp = scale_greeks(analytic_raw, unit_mode)

    fd_raw, fd_steps = finite_diff_greeks_raw(S, K, T, r, sigma, opt_type)
    fd_disp = scale_greeks(fd_raw, unit_mode)

    # Compute verification errors (in displayed units AND raw units)
    abs_errors_disp = {k: abs(analytic_disp[k] - fd_disp[k]) for k in GREEK_KEYS}
    max_abs_err = max(abs_errors_disp.values())

    rel_errors = {}
    for k in GREEK_KEYS:
        if abs(analytic_disp[k]) >= 1e-8:
            rel_errors[k] = abs_errors_disp[k] / abs(analytic_disp[k])
        else:
            rel_errors[k] = None
    valid_rel = [v for v in rel_errors.values() if v is not None]
    max_rel_err = max(valid_rel) if valid_rel else 0.0
    all_pass = all(
        (abs_errors_disp[k] < 1e-5) or (rel_errors[k] is not None and rel_errors[k] < 1e-4)
        for k in GREEK_KEYS
    )

    # Moneyness label
    ratio = S / K
    if abs(ratio - 1.0) <= 0.02:
        moneyness = t["moneyness_atm"]
    elif (opt_type == "call" and S > K) or (opt_type == "put" and S < K):
        moneyness = t["moneyness_itm"]
    else:
        moneyness = t["moneyness_otm"]

    # Header
    st.title(t["title"])
    st.caption(t["subtitle"])

    # Status Banner
    if all_pass:
        st.success(t["verif_badge_pass"].format(err=max_abs_err))
    else:
        st.warning(t["verif_badge_warn"].format(err=max_abs_err))

    # Top KPI Row: Price + Value Breakdown + All 5 Greeks
    units = t["units_practitioner"] if unit_mode == "practitioner" else t["units_calculus"]
    kpi_top = st.columns(4)
    kpi_top[0].metric(f"{t['price_label']} ({t[opt_type]})", f"${price:.4f}", moneyness)
    kpi_top[1].metric(t["intrinsic_label"], f"${intrinsic:.4f}")
    kpi_top[2].metric(t["time_val_label"], f"${time_value:.4f}")
    kpi_top[3].metric(t["max_abs_err"], f"{max_abs_err:.2e}")

    kpi_greeks = st.columns(5)
    for col, gk in zip(kpi_greeks, GREEK_KEYS, strict=True):
        fmt = f"{analytic_disp[gk]:+.5f}" if gk in ("gamma", "theta") else f"{analytic_disp[gk]:+.4f}"
        col.metric(t["greek_names"][gk], fmt, units[gk])

    st.divider()

    # Main Workspace Tabs
    tab_spot, tab_time, tab_explainer, tab_verify = st.tabs(
        [t["tab_spot"], t["tab_time"], t["tab_explainer"], t["tab_verify"]]
    )

    # -----------------------------------------------------------------------
    # Tab 1: Greeks vs. Spot Price (S)
    # -----------------------------------------------------------------------
    with tab_spot:
        st.write(t["spot_intro"])
        if lang == "zh" and not cjk_ready:
            st.caption(t["font_fallback_note"])

        s_min = max(1.0, min(0.45 * K, 0.70 * S))
        s_max = max(1.55 * K, 1.30 * S)
        s_grid = np.linspace(s_min, s_max, 260)

        p_vs_s = bs_price(s_grid, K, T, r, sigma, opt_type)
        g_vs_s = scale_greeks(bs_greeks_raw(s_grid, K, T, r, sigma, opt_type), unit_mode)

        fig_spot = plot_greeks_grid(
            x_grid=s_grid,
            current_x=S,
            price_curve=p_vs_s,
            greeks_curves=g_vs_s,
            current_price=price,
            current_greeks=analytic_disp,
            mode="spot",
            lang=lang,
            unit_mode=unit_mode,
            cjk_ready=cjk_ready,
            strike_k=K,
        )
        st.pyplot(fig_spot)
        plt.close(fig_spot)

    # -----------------------------------------------------------------------
    # Tab 2: Greeks vs. Time to Maturity (T)
    # -----------------------------------------------------------------------
    with tab_time:
        st.write(t["time_intro"])
        if lang == "zh" and not cjk_ready:
            st.caption(t["font_fallback_note"])

        t_max = max(2.0, T * 1.25)
        t_grid = np.linspace(0.01, t_max, 260)

        p_vs_t = bs_price(S, K, t_grid, r, sigma, opt_type)
        g_vs_t = scale_greeks(bs_greeks_raw(S, K, t_grid, r, sigma, opt_type), unit_mode)

        show_atm_ref = abs(S - K) / K > 0.02
        atm_p_vs_t = bs_price(K, K, t_grid, r, sigma, opt_type) if show_atm_ref else None
        atm_g_vs_t = (
            scale_greeks(bs_greeks_raw(K, K, t_grid, r, sigma, opt_type), unit_mode)
            if show_atm_ref
            else None
        )

        fig_time = plot_greeks_grid(
            x_grid=t_grid,
            current_x=T,
            price_curve=p_vs_t,
            greeks_curves=g_vs_t,
            current_price=price,
            current_greeks=analytic_disp,
            mode="time",
            lang=lang,
            unit_mode=unit_mode,
            cjk_ready=cjk_ready,
            atm_price_curve=atm_p_vs_t,
            atm_greeks_curves=atm_g_vs_t,
        )
        st.pyplot(fig_time)
        plt.close(fig_time)

    # -----------------------------------------------------------------------
    # Tab 3: "What Moves This Number?" Explainer Panel
    # -----------------------------------------------------------------------
    with tab_explainer:
        selected_greek = st.selectbox(
            t["explainer_select"],
            options=GREEK_KEYS,
            format_func=lambda k: f"{t['greek_names'][k]}  —  {analytic_disp[k]:+.5f} ({units[k]})", key="flab::w::lab02::selected_greek",
        )

        exp_info = t["explainers"][selected_greek]

        col_left, col_right = st.columns([1.05, 1.15], gap="large")
        with col_left:
            st.subheader(t["plain_meaning"])
            st.write(exp_info["plain"])

            st.subheader(t["right_now_header"])
            st.info(live_reading_sentence(lang, selected_greek, analytic_disp[selected_greek], opt_type, unit_mode))

        with col_right:
            st.subheader(t["drivers_header"])
            st.caption(t["drivers_intro"])
            drivers = compute_greek_drivers(selected_greek, S, K, T, r, sigma, opt_type, unit_mode)
            fig_drv = plot_driver_bars(drivers, selected_greek, lang, unit_mode, cjk_ready)
            st.pyplot(fig_drv)
            plt.close(fig_drv)

        # Structured driver breakdown table
        driver_rows = []
        for d_key, d_val, meta in drivers:
            if d_key == "spot":
                shock_str = t["shock_spot"]
            elif d_key == "strike":
                shock_str = t["shock_strike"]
            elif d_key == "time_pass":
                shock_str = t["shock_time"].format(days=meta)
            elif d_key == "vol":
                shock_str = t["shock_vol"]
            else:
                shock_str = t["shock_rate"]

            second_name, why_text = exp_info["drivers"][d_key]
            driver_rows.append(
                {
                    t["driver_col_input"]: shock_str,
                    t["driver_col_change"]: f"{d_val:+.6f}",
                    t["driver_col_second"]: second_name,
                    t["driver_col_why"]: why_text,
                }
            )
        st.table(driver_rows)

        st.divider()

        # Interactive Taylor Approximation vs Exact Repricing
        st.subheader(t["taylor_header"])
        st.caption(t["taylor_intro"])

        sc1, sc2, sc3 = st.columns(3)
        max_days_shock = max(1, int(T * DAYS_PER_YEAR) - 1)
        dS = sc1.slider(t["shock_dS"], min_value=-20.0, max_value=20.0, step=0.5, key="flab::w::lab02::dS")
        dSig_pct = sc2.slider(t["shock_dSig"], min_value=-10.0, max_value=10.0, step=0.5, key="flab::w::lab02::dSig_pct")
        dDays = sc3.slider(
            t["shock_dDays"],
            min_value=0,
            max_value=min(60, max_days_shock),
            value=min(5, max_days_shock),
            step=1, key="flab::w::lab02::dDays",
        )

        new_S = max(0.5, S + dS)
        new_sigma = max(0.01, sigma + dSig_pct / 100.0)
        dt_years = dDays / DAYS_PER_YEAR
        new_T = max(1e-4, T - dt_years)

        actual_dS = new_S - S
        actual_dSig = new_sigma - sigma
        actual_dt = T - new_T

        exact_new_price = float(bs_price(new_S, K, new_T, r, new_sigma, opt_type))
        exact_pnl = exact_new_price - price

        # Always compute Taylor expansion in raw calculus units to stay exact
        linear_pnl = (
            analytic_raw["delta"] * actual_dS
            + analytic_raw["vega"] * actual_dSig
            + analytic_raw["theta"] * actual_dt
        )
        quad_pnl = linear_pnl + 0.5 * analytic_raw["gamma"] * (actual_dS ** 2)

        tc = st.columns(5)
        tc[0].metric(t["exact_pnl"], f"${exact_pnl:+.4f}")
        tc[1].metric(t["linear_pnl"], f"${linear_pnl:+.4f}")
        tc[2].metric(t["quad_pnl"], f"${quad_pnl:+.4f}")
        tc[3].metric(t["linear_err"], f"${(linear_pnl - exact_pnl):+.4f}")
        tc[4].metric(t["quad_err"], f"${(quad_pnl - exact_pnl):+.4f}")

    # -----------------------------------------------------------------------
    # Tab 4: Verification Panel (Finite-Diff, Parity, Benchmarks, Seeded MC)
    # -----------------------------------------------------------------------
    with tab_verify:
        # Round 4 uniform verification summary (details remain below).
        _bench_call_greeks = bs_greeks_raw(100.0, 100.0, 1.0, 0.05, 0.20, "call")
        _bench_max_err = max(
            abs(float(bs_price(100.0, 100.0, 1.0, 0.05, 0.20, "call")) - 10.4505835722),
            abs(float(bs_price(100.0, 100.0, 1.0, 0.05, 0.20, "put")) - 5.5735260223),
            abs(_bench_call_greeks["delta"] - 0.6368306512),
            abs(_bench_call_greeks["gamma"] - 0.0187620173),
            abs(_bench_call_greeks["vega"] - 37.5240346917),
            abs(_bench_call_greeks["theta"] - (-6.4140275464)),
            abs(_bench_call_greeks["rho"] - 53.2324815454),
        )
        _pcp_lhs = float(bs_price(S, K, T, r, sigma, "call")) - float(
            bs_price(S, K, T, r, sigma, "put")
        )
        _pcp_rhs = S - K * math.exp(-r * T)
        render_verification_panel(
            [
                VerificationCheck(
                    name_en="Analytic vs finite-difference Greeks",
                    name_zh="解析希腊字母与中心有限差分对比",
                    passed=bool(all_pass),
                    expected=0.0,
                    actual=max_abs_err,
                    tolerance="abs < 1e-5 or rel < 1e-4",
                    detail_en=f"max rel err {max_rel_err:.2e}",
                    detail_zh=f"最大相对误差 {max_rel_err:.2e}",
                ),
                VerificationCheck(
                    name_en="Hull textbook benchmark",
                    name_zh="Hull 教材基准校验",
                    passed=bool(_bench_max_err <= 1e-8),
                    expected=0.0,
                    actual=_bench_max_err,
                    tolerance=1e-8,
                    detail_en="max err across price/Greeks benchmarks below",
                    detail_zh="下方价格/希腊字母基准的最大误差",
                ),
                VerificationCheck(
                    name_en="Put–call parity",
                    name_zh="看涨–看跌平价检验",
                    passed=bool(abs(_pcp_lhs - _pcp_rhs) <= 1e-10),
                    expected=_pcp_rhs,
                    actual=_pcp_lhs,
                    tolerance=1e-10,
                ),
            ],
            lang=lang,
            show_heading=False,
        )
        st.subheader(t["verify_header"])
        st.write(t["verify_intro"])

        call_price = float(bs_price(S, K, T, r, sigma, "call"))
        put_price = float(bs_price(S, K, T, r, sigma, "put"))
        pcp_rhs = S - K * math.exp(-r * T)
        pcp_residual = abs((call_price - put_price) - pcp_rhs)

        vm = st.columns(3)
        vm[0].metric(t["max_abs_err"], f"{max_abs_err:.3e}")
        vm[1].metric(t["max_rel_err"], f"{max_rel_err:.3e}")
        vm[2].metric(t["pcp_err"], f"{pcp_residual:.3e}")

        verif_rows = []
        for gk in GREEK_KEYS:
            ae = abs_errors_disp[gk]
            re = rel_errors[gk]
            row_pass = (ae < 1e-5) or (re is not None and re < 1e-4)
            verif_rows.append(
                {
                    t["col_greek"]: t["greek_names"][gk],
                    t["col_unit"]: units[gk],
                    t["col_analytic"]: f"{analytic_disp[gk]:+.10f}",
                    t["col_fd"]: f"{fd_disp[gk]:+.10f}",
                    t["col_step"]: f"{fd_steps[gk]:.2e}",
                    t["col_abs_err"]: f"{ae:.3e}",
                    t["col_rel_err"]: f"{re:.3e}" if re is not None else "N/A (~0)",
                    t["col_status"]: t["status_pass"] if row_pass else t["status_check"],
                }
            )
        st.table(verif_rows)

        # Put-Call Parity & Greek Parity Identities
        st.subheader(t["parity_header"])
        call_g_raw = bs_greeks_raw(S, K, T, r, sigma, "call")
        put_g_raw = bs_greeks_raw(S, K, T, r, sigma, "put")
        disc_K = K * math.exp(-r * T)

        parity_checks = [
            ("C − P = S − K·e^(-rT)", call_price - put_price, S - disc_K),
            ("Δ_call − Δ_put = 1", call_g_raw["delta"] - put_g_raw["delta"], 1.0),
            ("Γ_call − Γ_put = 0", call_g_raw["gamma"] - put_g_raw["gamma"], 0.0),
            ("ν_call − ν_put = 0", call_g_raw["vega"] - put_g_raw["vega"], 0.0),
            ("Θ_call − Θ_put = −r·K·e^(-rT)  (annual)", call_g_raw["theta"] - put_g_raw["theta"], -r * disc_K),
            ("ρ_call − ρ_put = K·T·e^(-rT)  (raw)", call_g_raw["rho"] - put_g_raw["rho"], disc_K * T),
        ]
        parity_rows = [
            {
                t["parity_col_id"]: label,
                t["parity_col_lhs"]: f"{lhs:+.12f}",
                t["parity_col_rhs"]: f"{rhs:+.12f}",
                t["parity_col_err"]: f"{abs(lhs - rhs):.3e}",
            }
            for label, lhs, rhs in parity_checks
        ]
        st.table(parity_rows)

        # Textbook Benchmark Reference Table (fixed ATM case)
        st.subheader(t["bench_header"])
        st.caption(t["bench_intro"])

        b_call = float(bs_price(100.0, 100.0, 1.0, 0.05, 0.20, "call"))
        b_put = float(bs_price(100.0, 100.0, 1.0, 0.05, 0.20, "put"))
        b_cg = bs_greeks_raw(100.0, 100.0, 1.0, 0.05, 0.20, "call")

        benchmarks = [
            ("Call Price (C)", b_call, 10.4505835722),
            ("Put Price (P)", b_put, 5.5735260223),
            ("Call Delta (Δ)", b_cg["delta"], 0.6368306512),
            ("Call/Put Gamma (Γ)", b_cg["gamma"], 0.0187620173),
            ("Call/Put Vega (raw ∂V/∂σ)", b_cg["vega"], 37.5240346917),
            ("Call Theta (annual −∂V/∂T)", b_cg["theta"], -6.4140275464),
            ("Call Rho (raw ∂V/∂r)", b_cg["rho"], 53.2324815454),
        ]
        bench_rows = [
            {
                t["bench_col_metric"]: name,
                t["bench_col_computed"]: f"{comp:+.10f}",
                t["bench_col_ref"]: f"{ref:+.10f}",
                t["bench_col_err"]: f"{abs(comp - ref):.3e}",
            }
            for name, comp, ref in benchmarks
        ]
        st.table(bench_rows)

        # Reproducible Seed-Fixed Monte Carlo Cross-Check
        st.subheader(t["mc_header"])
        st.caption(t["mc_intro"])
        mc = mc_crosscheck(S, K, T, r, sigma, opt_type)
        z_price = abs(mc["price"] - price) / mc["price_se"] if mc["price_se"] > 0 else 0.0
        z_delta = abs(mc["delta"] - analytic_raw["delta"]) / mc["delta_se"] if mc["delta_se"] > 0 else 0.0

        mc_rows = [
            {
                t["mc_col_qty"]: t["price_label"],
                t["mc_col_analytic"]: f"{price:+.6f}",
                t["mc_col_mc"]: f"{mc['price']:+.6f}",
                t["mc_col_se"]: f"{mc['price_se']:.6f}",
                t["mc_col_z"]: f"{z_price:.2f}",
            },
            {
                t["mc_col_qty"]: f"{t['greek_names']['delta']} (Pathwise)",
                t["mc_col_analytic"]: f"{analytic_raw['delta']:+.6f}",
                t["mc_col_mc"]: f"{mc['delta']:+.6f}",
                t["mc_col_se"]: f"{mc['delta_se']:.6f}",
                t["mc_col_z"]: f"{z_delta:.2f}",
            },
        ]
        st.table(mc_rows)


if __name__ == "__main__":
    run_with_state_persistence(main, "lab02", PERSISTED_PARAMS)
