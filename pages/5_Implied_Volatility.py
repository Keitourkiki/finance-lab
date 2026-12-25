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
    'lang': "en",
    'inp_option_type': NO_DEFAULT,
    'inp_S': NO_DEFAULT,
    'inp_K': NO_DEFAULT,
    'inp_T': NO_DEFAULT,
    'inp_r_pct': NO_DEFAULT,
    'inp_price': NO_DEFAULT,
    'inp_tol_exp': NO_DEFAULT,
    'inp_max_iter': NO_DEFAULT,
    'inp_nr_guess_pct': NO_DEFAULT,
    'smile_k_*': NO_DEFAULT,
    'smile_p_*': NO_DEFAULT,
    'active_smile_preset': NO_DEFAULT,
    'smile_initialized': NO_DEFAULT,
}
from mc_lab.stats_helpers import norm_cdf, norm_pdf  # noqa: E402

# =============================================================================
# 1. Mathematical Core: Black-Scholes & Implied Volatility Solvers
# =============================================================================

SQRT_2 = math.sqrt(2.0)
SQRT_2PI = math.sqrt(2.0 * math.pi)


def no_arbitrage_bounds(S, K, T, r, option_type="call"):
    """Return theoretical (lower, upper) no-arbitrage price bounds for a European option."""
    disc_k = K * math.exp(-r * T)
    if option_type == "call":
        lower = max(0.0, S - disc_k)
        upper = S
    else:
        lower = max(0.0, disc_k - S)
        upper = disc_k
    return lower, upper


def bs_price(S, K, T, r, sigma, option_type="call"):
    """Black-Scholes-Merton price for a non-dividend-paying European option."""
    if T <= 0.0:
        if option_type == "call":
            return max(0.0, S - K)
        return max(0.0, K - S)

    disc_k = K * math.exp(-r * T)
    if sigma <= 0.0:
        if option_type == "call":
            return max(0.0, S - disc_k)
        return max(0.0, disc_k - S)

    sqrt_t = math.sqrt(T)
    vol_sqrt_t = sigma * sqrt_t
    d1 = (math.log(S / K) + (r + 0.5 * sigma * sigma) * T) / vol_sqrt_t
    d2 = d1 - vol_sqrt_t

    if option_type == "call":
        return S * norm_cdf(d1) - disc_k * norm_cdf(d2)
    return disc_k * norm_cdf(-d2) - S * norm_cdf(-d1)


def bs_vega(S, K, T, r, sigma):
    """Black-Scholes Vega (dPrice / dSigma) per 1.00 change in volatility."""
    if T <= 0.0 or sigma <= 0.0 or S <= 0.0 or K <= 0.0:
        return 0.0
    sqrt_t = math.sqrt(T)
    vol_sqrt_t = sigma * sqrt_t
    d1 = (math.log(S / K) + (r + 0.5 * sigma * sigma) * T) / vol_sqrt_t
    return S * sqrt_t * norm_pdf(d1)


def bs_greeks(S, K, T, r, sigma, option_type="call"):
    """Compute core Black-Scholes Greeks at a given volatility."""
    sqrt_t = math.sqrt(T)
    vol_sqrt_t = sigma * sqrt_t
    disc_k = K * math.exp(-r * T)
    d1 = (math.log(S / K) + (r + 0.5 * sigma * sigma) * T) / vol_sqrt_t
    d2 = d1 - vol_sqrt_t
    pdf_d1 = norm_pdf(d1)

    gamma = pdf_d1 / (S * vol_sqrt_t)
    vega = S * sqrt_t * pdf_d1

    if option_type == "call":
        delta = norm_cdf(d1)
        theta = -(S * pdf_d1 * sigma) / (2.0 * sqrt_t) - r * disc_k * norm_cdf(d2)
        rho = K * T * math.exp(-r * T) * norm_cdf(d2)
    else:
        delta = norm_cdf(d1) - 1.0
        theta = -(S * pdf_d1 * sigma) / (2.0 * sqrt_t) + r * disc_k * norm_cdf(-d2)
        rho = -K * T * math.exp(-r * T) * norm_cdf(-d2)

    return {
        "delta": delta,
        "gamma": gamma,
        "vega": vega,
        "theta": theta,
        "rho": rho,
    }


def solve_iv_bisection(
    market_price,
    S,
    K,
    T,
    r,
    option_type="call",
    tol=1e-8,
    max_iter=200,
    low=1e-6,
    high=5.0,
    max_high=50.0,
):
    """Solve implied volatility via the bisection method."""
    lower_bound, upper_bound = no_arbitrage_bounds(S, K, T, r, option_type)
    if market_price <= lower_bound or market_price >= upper_bound:
        return {
            "converged": False,
            "iv": None,
            "iterations": 0,
            "price_at_iv": None,
            "round_trip_error": None,
            "history": [],
            "status": "out_of_bounds",
        }

    f_low = bs_price(S, K, T, r, low, option_type) - market_price
    if f_low > 0.0:
        return {
            "converged": False,
            "iv": None,
            "iterations": 0,
            "price_at_iv": None,
            "round_trip_error": None,
            "history": [],
            "status": "below_min_sigma",
        }

    f_high = bs_price(S, K, T, r, high, option_type) - market_price
    while f_high < 0.0 and high < max_high:
        high = min(high * 2.0, max_high)
        f_high = bs_price(S, K, T, r, high, option_type) - market_price

    if f_high < 0.0:
        return {
            "converged": False,
            "iv": None,
            "iterations": 0,
            "price_at_iv": None,
            "round_trip_error": None,
            "history": [],
            "status": "above_max_sigma",
        }

    history = []
    converged = False

    for step in range(1, max_iter + 1):
        mid = 0.5 * (low + high)
        price_mid = bs_price(S, K, T, r, mid, option_type)
        diff = price_mid - market_price
        abs_err = abs(diff)
        history.append(
            {
                "iter": step,
                "sigma": mid,
                "price": price_mid,
                "abs_error": abs_err,
                "bracket_width": high - low,
            }
        )

        if abs_err <= tol:
            converged = True
            break

        if diff < 0.0:
            low = mid
        else:
            high = mid

    return {
        "converged": converged,
        "iv": mid if converged else None,
        "iterations": len(history),
        "price_at_iv": price_mid if converged else None,
        "round_trip_error": abs_err if converged else None,
        "history": history,
        "status": "ok" if converged else "max_iter_reached",
    }


def solve_iv_newton(
    market_price,
    S,
    K,
    T,
    r,
    option_type="call",
    initial_guess=0.30,
    tol=1e-8,
    max_iter=100,
    min_sigma=1e-6,
    max_sigma=50.0,
    vega_floor=1e-12,
):
    """Solve implied volatility via Newton-Raphson with positivity and vega safeguards."""
    lower_bound, upper_bound = no_arbitrage_bounds(S, K, T, r, option_type)
    if market_price <= lower_bound or market_price >= upper_bound:
        return {
            "converged": False,
            "iv": None,
            "iterations": 0,
            "price_at_iv": None,
            "round_trip_error": None,
            "history": [],
            "status": "out_of_bounds",
        }

    sigma = max(min_sigma, min(max_sigma, float(initial_guess)))
    history = []
    converged = False
    status = "max_iter_reached"

    for step in range(1, max_iter + 1):
        price = bs_price(S, K, T, r, sigma, option_type)
        diff = price - market_price
        abs_err = abs(diff)
        vega = bs_vega(S, K, T, r, sigma)

        history.append(
            {
                "iter": step,
                "sigma": sigma,
                "price": price,
                "abs_error": abs_err,
                "vega": vega,
            }
        )

        if abs_err <= tol:
            converged = True
            status = "ok"
            break

        if vega < vega_floor:
            status = "zero_vega"
            break

        step_delta = diff / vega
        next_sigma = sigma - step_delta

        # Keep volatility strictly positive and bounded inside a valid numeric domain
        if next_sigma <= min_sigma:
            next_sigma = max(min_sigma, 0.5 * sigma)
        elif next_sigma > max_sigma:
            next_sigma = max_sigma

        sigma = next_sigma

    return {
        "converged": converged,
        "iv": sigma if converged else None,
        "iterations": len(history),
        "price_at_iv": price if converged else None,
        "round_trip_error": abs_err if converged else None,
        "history": history,
        "status": status,
    }


# =============================================================================
# 2. Volatility Smile Presets (Seed-Fixed Where Randomness Is Used)
# =============================================================================

DEFAULT_STRIKE_RATIOS = [0.80, 0.90, 0.95, 1.00, 1.05, 1.10, 1.20]
SMILE_NOISE_SEED = 42


def build_smile_preset(preset_key, S, T, r, option_type="call"):
    """Build a list of (strike, market_price) pairs for the chosen volatility smile preset."""
    strikes = [round(S * ratio, 2) for ratio in DEFAULT_STRIKE_RATIOS]

    if preset_key == "symmetric_smile":
        true_vols = [0.28, 0.23, 0.21, 0.20, 0.21, 0.23, 0.28]
    elif preset_key == "flat_vol":
        true_vols = [0.20, 0.20, 0.20, 0.20, 0.20, 0.20, 0.20]
    else:
        # "equity_skew" or "noisy_skew"
        true_vols = [0.31, 0.255, 0.225, 0.20, 0.185, 0.18, 0.19]

    prices = [
        bs_price(S, K, T, r, vol, option_type) for K, vol in zip(strikes, true_vols, strict=True)
    ]

    if preset_key == "noisy_skew":
        rng = np.random.default_rng(SMILE_NOISE_SEED)
        noisy_prices = []
        for K, base_price in zip(strikes, prices, strict=True):
            low_b, high_b = no_arbitrage_bounds(S, K, T, r, option_type)
            # Small realistic tick noise scaled to spot price, clamped inside no-arbitrage bounds
            noise = float(rng.normal(0.0, 0.0008 * S))
            candidate = base_price + noise
            margin = min(0.02, 0.05 * max(high_b - low_b, 1e-4))
            candidate = max(low_b + margin, min(high_b - margin, candidate))
            noisy_prices.append(round(candidate, 4))
        prices = noisy_prices
    else:
        prices = [round(p, 4) for p in prices]

    return strikes, prices


# =============================================================================
# 3. Bilingual Copy Dictionary (English & Simplified Chinese)
# =============================================================================

TEXT = {
    "en": {
        "page_title": "#05 · Implied Volatility",
        "title": "#05 · Implied Volatility",
        "subtitle": (
            "Invert the Black-Scholes formula from market option prices, compare Bisection "
            "vs. Newton-Raphson convergence, explore the volatility smile, and inspect "
            "live numerical verification checks."
        ),
        "lang_label": "Language / 语言",
        "intro_expander": "Plain-Language Guide: What Is Implied Volatility?",
        "intro_body": (
            "**Implied Volatility (IV)** is the market's consensus forecast of future price swings "
            "baked into an option's market price. In the Black-Scholes model, we normally feed in "
            "volatility $\\sigma$ to compute a fair option price. In real trading, we observe the "
            "market price first and solve *backwards* for the $\\sigma$ that matches it.\n\n"
            "Because there is no simple closed-form formula to isolate $\\sigma$, we use numerical root-finders:\n"
            "- **Bisection**: Starts with a safe low/high volatility bracket and cuts it in half every step. "
            "It is rock-solid and guaranteed to converge whenever a valid solution lies inside the bracket, "
            "but it needs more iterations.\n"
            "- **Newton-Raphson**: Uses the slope of the option price with respect to volatility (**Vega**) "
            "to jump straight toward the root. It typically converges in just 3–6 steps, though it can struggle "
            "in deep wings where Vega is tiny or when given an extreme starting guess."
        ),
        "sidebar_header": "Option & Solver Controls",
        "option_type": "Option Type",
        "call": "European Call",
        "put": "European Put",
        "spot": "Spot Price (S)",
        "strike": "Strike Price (K)",
        "maturity": "Time to Maturity T (years)",
        "rate": "Risk-Free Rate r (%)",
        "market_price": "Observed Market Price",
        "solver_settings": "Solver Settings",
        "tolerance": "Absolute Price Tolerance",
        "max_iter": "Max Iterations",
        "nr_guess": "Newton-Raphson Initial Guess σ₀ (%)",
        "load_benchmark_btn": "Load Worked Example (C = 10.4506)",
        "load_benchmark_help": "Sets S=100, K=100, T=1.0, r=5%, Call, Price=10.4506 (true σ=20%).",
        "valid_range_caption": "Valid no-arbitrage price range: ({low:.4f}, {high:.4f})",
        "sec1_header": "1. Single-Option Implied Volatility Solver & Method Comparison",
        "err_positive_params": "Spot price (S), strike price (K), and maturity (T) must all be strictly positive.",
        "err_below_lower": (
            "Market price ({price:.4f}) is at or below the discounted intrinsic lower bound ({low:.4f}). "
            "No positive implied volatility can match this price. Try a price strictly between "
            "{low:.4f} and {high:.4f}."
        ),
        "err_above_upper": (
            "Market price ({price:.4f}) meets or exceeds the no-arbitrage upper bound ({high:.4f}). "
            "An option cannot trade at or above this ceiling. Try a price strictly between "
            "{low:.4f} and {high:.4f}."
        ),
        "err_solver_bracket": (
            "The implied volatility exceeds the solver's practical numeric range (0.0001% to 5000%). "
            "Check whether the market price is extremely close to the no-arbitrage boundary."
        ),
        "err_bis_iterations": (
            "Bisection did not meet the price tolerance in {n} steps. "
            "Increase the iteration limit or check the tolerance."
        ),
        "metric_bis_iv": "Bisection IV",
        "metric_nr_iv": "Newton-Raphson IV",
        "metric_bis_iter": "Bisection Iterations",
        "metric_nr_iter": "Newton-Raphson Iterations",
        "metric_speedup": "Iteration Ratio (Bis / NR)",
        "metric_vega": "Vega at Solved IV",
        "nr_failed_note": (
            "Newton-Raphson did not converge from σ₀ = {guess:.1f}% (reason: {reason}). "
            "Notice how Bisection still reliably finds the root!"
        ),
        "reason_zero_vega": "Vega became nearly zero (flat slope)",
        "reason_max_iter": "maximum iterations reached",
        "reason_other": "numerical boundary reached",
        "greeks_title": "Black-Scholes Greeks at Solved Implied Volatility",
        "greeks_caption": (
            "Delta = price sensitivity to spot; Gamma = curvature of Delta; "
            "Vega = price change per +100% vol (+0.01 per +1% vol is Vega/100); "
            "Theta = annual time decay; Rho = price sensitivity to rate."
        ),
        "iter_table_expander": "Inspect Iteration-by-Iteration Convergence Log",
        "col_iter": "Iter",
        "col_sigma": "σ (%)",
        "col_price": "BS Price",
        "col_err": "|Price Error|",
        "col_width": "Bracket Width",
        "col_vega": "Vega",
        "bis_log_title": "Bisection Trace",
        "nr_log_title": "Newton-Raphson Trace",
        "sec2_header": "2. Volatility Smile Explorer (Editable Strikes & Prices)",
        "smile_explain": (
            "If Black-Scholes assumptions held perfectly, every strike for the same expiry would share the "
            "exact same implied volatility (a flat line). In real markets, implied volatility varies across "
            "strikes, forming a **volatility skew** (common in equities, where downside puts are expensive) "
            "or a **volatility smile** (common in FX or ahead of major events). Edit any strike or price below "
            "to see how the smile responds."
        ),
        "preset_label": "Quick Market Presets (synced to current S, T, r, and option type):",
        "preset_skew": "Equity Skew",
        "preset_smile": "Symmetric Smile",
        "preset_flat": "Flat Vol (20%)",
        "preset_noisy": "Noisy Skew (Seed 42)",
        "noisy_note": (
            "Noisy Skew uses a fixed NumPy random seed (`seed=42`) to add small realistic quote noise. "
            "Notice how modest price ticks produce bigger IV swings at far OTM/ITM strikes where Vega is smaller."
        ),
        "col_row": "#",
        "col_strike": "Strike (K)",
        "col_mkt_price": "Market Price",
        "col_moneyness": "K / S",
        "col_bis_iv": "IV Bisection (%)",
        "col_nr_iv": "IV Newton (%)",
        "col_iters": "Iters (Bis / NR)",
        "col_rt_err": "Round-Trip Err",
        "col_status": "Status",
        "status_ok": "Valid",
        "status_nr_warn": "Bisection OK (NR stalled)",
        "status_invalid": "Out of bounds",
        "status_range": "Outside volatility range",
        "status_limit": "Iteration limit reached",
        "status_failed": "Not converged",
        "smile_warning_count": "Omitted {n} strike(s) from the smile. See the status column below.",
        "smile_no_valid": "No IVs to plot. Check the status column below for each strike.",
        "sec3_header": "3. Verification Panel — Reference Values & Error Checks",
        "verif_intro": (
            "This panel automatically audits solver accuracy using three independent tests: "
            "(1) price → IV → price round-trip consistency, (2) Bisection vs. Newton-Raphson agreement, "
            "and (3) recovery of a known textbook volatility benchmark."
        ),
        "badge_pass": "PASS",
        "badge_fail": "CHECK / FAIL",
        "badge_na": "N/A",
        "check1_title": "Check 1 — Price → IV → Price Round-Trip Error",
        "check1_desc": "Plugging the solved IV back into Black-Scholes should reproduce the input market price within tolerance.",
        "check2_title": "Check 2 — Cross-Check Between Bisection & Newton-Raphson",
        "check2_desc": "Both root-finding algorithms should agree on the same implied volatility.",
        "check3_title": "Check 3 — Worked Benchmark Recovery (σ = 20% from C = 10.4506)",
        "check3_desc": (
            "Benchmark setup: European Call with S = 100, K = 100, T = 1.0, r = 5%, observed price C = 10.4506 "
            "(exact BS price at σ = 20% is 10.45058357)."
        ),
        "check3_rounding_note": (
            "Why is recovered σ = {rec_pct:.6f}% instead of exactly 20.000000%? Because 10.4506 is rounded "
            "to 4 decimal places (+0.00001643 above exact 10.45058357). Dividing that tiny rounding difference "
            "by Vega (≈ 37.524) explains the exact ~0.000044% offset. Using the full-precision price recovers "
            "σ = {exact_pct:.8f}% (error {exact_err:.2e})."
        ),
        "verif_metric": "Metric / Quantity",
        "verif_ref": "Reference / Target",
        "verif_computed": "Computed Value",
        "verif_error": "Absolute Error",
        "verif_status": "Status",
        "lbl_input_price": "Current Input Market Price",
        "lbl_bis_reprice": "Bisection Re-Priced BS Value",
        "lbl_nr_reprice": "Newton-Raphson Re-Priced BS Value",
        "lbl_smile_max_err": "Smile Max Round-Trip Error (valid strikes)",
        "lbl_iv_agreement": "IV Difference |σ_Bis - σ_NR|",
        "lbl_iter_compare": "Iteration Count (Bisection vs. NR)",
        "lbl_bench_bis": "Benchmark σ Recovery (Bisection, C=10.4506)",
        "lbl_bench_nr": "Benchmark σ Recovery (Newton-Raphson, C=10.4506)",
        "lbl_bench_rt_bis": "Benchmark Round-Trip Price (Bisection)",
        "lbl_bench_rt_nr": "Benchmark Round-Trip Price (Newton-Raphson)",
        "lbl_bench_exact": "Full-Precision Sanity Check (C=10.45058357)",
        "cjk_font_fallback_note": "Note: Plot axes use English/symbolic labels because no CJK font was detected on this system.",
    },
    "zh": {
        "page_title": "#05 · 隐含波动率与微笑",
        "title": "#05 · 隐含波动率与微笑",
        "subtitle": (
            "根据期权市场价格反推 Black-Scholes 隐含波动率，对比二分法与牛顿-拉夫逊法的收敛速度，"
            "交互式探索波动率微笑，并实时查看数值校验面板。"
        ),
        "lang_label": "Language / 语言",
        "intro_expander": "通俗导读：什么是隐含波动率？",
        "intro_body": (
            "**隐含波动率（Implied Volatility, IV）** 是市场通过期权价格表达出的对未来价格波动幅度的预期。"
            "在 Black-Scholes 公式中，通常是已知波动率 $\\sigma$ 来计算理论价格；而在真实市场中，"
            "我们看到的是交易价格，需要**反向求解**能使理论价等于市场价的那个 $\\sigma$。\n\n"
            "由于 Black-Scholes 公式无法直接写出 $\\sigma$ 的显式解析解，我们需要使用数值求根算法：\n"
            "- **二分法（Bisection）**：先设定包含真实解的上下界区间，每一步将区间对半缩小。"
            "只要解在区间内就**一定收敛**，非常稳健，但需要的迭代次数较多。\n"
            "- **牛顿-拉夫逊法（Newton-Raphson）**：利用期权价格对波动率的导数（即 **Vega**）沿切线快速逼近根。"
            "通常只需 3–6 次迭代即可达到高精度，但在深度虚值/实值（Vega 极小）或初值选得过差时可能收敛困难。"
        ),
        "sidebar_header": "期权参数与求解器设置",
        "option_type": "期权类型",
        "call": "欧式看涨期权 (Call)",
        "put": "欧式看跌期权 (Put)",
        "spot": "标的现价 (S)",
        "strike": "行权价 (K)",
        "maturity": "到期时间 T（年）",
        "rate": "无风险利率 r (%)",
        "market_price": "观测到的市场价格",
        "solver_settings": "数值求解器设置",
        "tolerance": "定价绝对误差容限",
        "max_iter": "最大迭代次数",
        "nr_guess": "牛顿法初始猜测 σ₀ (%)",
        "load_benchmark_btn": "载入标准算例 (C = 10.4506)",
        "load_benchmark_help": "自动设置 S=100, K=100, T=1.0, r=5%, 看涨期权, 市场价=10.4506（对应真实 σ=20%）。",
        "valid_range_caption": "无套利有效价格区间：({low:.4f}, {high:.4f})",
        "sec1_header": "1. 单期权隐含波动率求解与算法对比",
        "err_positive_params": "标的现价 (S)、行权价 (K) 和到期时间 (T) 必须全部大于 0。",
        "err_below_lower": (
            "市场价格 ({price:.4f}) 小于或等于贴现内在价值下界 ({low:.4f})。"
            "不存在正的隐含波动率能够匹配该价格。请输入严格位于 ({low:.4f}, {high:.4f}) 之间的价格。"
        ),
        "err_above_upper": (
            "市场价格 ({price:.4f}) 大于或等于无套利价格上界 ({high:.4f})。"
            "期权价格不可能达到或超过该上限。请输入严格位于 ({low:.4f}, {high:.4f}) 之间的价格。"
        ),
        "err_solver_bracket": (
            "隐含波动率超出了求解器的实用数值范围（0.0001% 至 5000%）。"
            "请检查输入的市场价格是否过于贴近无套利边界。"
        ),
        "err_bis_iterations": (
            "二分法在 {n} 次迭代内未达到定价误差要求。请增加迭代次数上限或检查容差设置。"
        ),
        "metric_bis_iv": "二分法求解 IV",
        "metric_nr_iv": "牛顿法求解 IV",
        "metric_bis_iter": "二分法迭代次数",
        "metric_nr_iter": "牛顿法迭代次数",
        "metric_speedup": "迭代次数比（二分 / 牛顿）",
        "metric_vega": "求解处的 Vega",
        "nr_failed_note": (
            "牛顿法从初始猜测 σ₀ = {guess:.1f}% 出发未能收敛（原因：{reason}）。"
            "对比之下，二分法依然稳定找到了精确解。"
        ),
        "reason_zero_vega": "Vega 趋近于零（切线过于平缓）",
        "reason_max_iter": "达到最大迭代次数上限",
        "reason_other": "触及数值边界",
        "greeks_title": "隐含波动率对应的 Black-Scholes 希腊字母",
        "greeks_caption": (
            "Delta = 标的现价敏感度；Gamma = Delta 变化率；"
            "Vega = 波动率变化 +100% 时的价格变化（每 +1% 波动率约为 Vega/100）；"
            "Theta = 年化时间价值衰减；Rho = 利率敏感度。"
        ),
        "iter_table_expander": "查看逐次迭代收敛明细表",
        "col_iter": "迭代步",
        "col_sigma": "σ (%)",
        "col_price": "BS 理论价",
        "col_err": "|价格误差|",
        "col_width": "区间宽度",
        "col_vega": "Vega",
        "bis_log_title": "二分法迭代轨迹",
        "nr_log_title": "牛顿-拉夫逊法迭代轨迹",
        "sec2_header": "2. 波动率微笑曲线（可编辑行权价与市场价格）",
        "smile_explain": (
            "如果现实完全符合 Black-Scholes 的恒定波动率假设，同一到期日下所有行权价的隐含波动率应当是一条水平直线。"
            "但在真实市场中，不同行权价的隐含波动率往往呈现**波动率偏斜（Skew）**（股票市场常见，低行权价看跌保护更贵）"
            "或**波动率微笑（Smile）**（外汇市场或重大事件前常见）。你可以直接修改下方各行权价的市场价格，观察曲线变化。"
        ),
        "preset_label": "一键载入市场情景预设（自动匹配当前的 S、T、r 与期权类型）：",
        "preset_skew": "股票偏斜 (Skew)",
        "preset_smile": "对称微笑 (Smile)",
        "preset_flat": "平坦波动率 (20%)",
        "preset_noisy": "带噪声偏斜 (Seed 42)",
        "noisy_note": (
            "“带噪声偏斜”模式使用固定随机种子（`seed=42`）在理论价上加入微小的市场报价噪声。"
            "可以看到，在 Vega 较小的深度实值/虚值翼部，极小的价格扰动就会被放大成明显的隐含波动率抖动。"
        ),
        "col_row": "序号",
        "col_strike": "行权价 (K)",
        "col_mkt_price": "市场价格",
        "col_moneyness": "价值状态 K/S",
        "col_bis_iv": "二分法 IV (%)",
        "col_nr_iv": "牛顿法 IV (%)",
        "col_iters": "迭代 (二分/牛顿)",
        "col_rt_err": "回代价格误差",
        "col_status": "状态",
        "status_ok": "有效",
        "status_nr_warn": "二分有效（牛顿停滞）",
        "status_invalid": "超出无套利区间",
        "status_range": "超出波动率搜索范围",
        "status_limit": "达到迭代上限",
        "status_failed": "未收敛",
        "smile_warning_count": "微笑曲线已排除 {n} 个行权价，原因见下表的状态栏。",
        "smile_no_valid": "没有可绘制的隐含波动率，各行权价的原因见下表的状态栏。",
        "sec3_header": "3. 数值验证面板 — 参考值与误差校验",
        "verif_intro": (
            "本面板实时执行三项核心数值检验：(1) 价格 → IV → 价格回代误差检查；"
            "(2) 二分法与牛顿法结果交叉核验；(3) 经典教科书算例（σ = 20%）的精确还原测试。"
        ),
        "badge_pass": "通过 PASS",
        "badge_fail": "异常 / 未通过",
        "badge_na": "不适用",
        "check1_title": "校验 1 — 价格 → IV → 价格回代误差",
        "check1_desc": "将求得的隐含波动率重新代入 Black-Scholes 公式，计算出的理论价应与输入市场价高度一致。",
        "check2_title": "校验 2 — 二分法与牛顿法交叉核验",
        "check2_desc": "两种独立的求根方法应当收敛到相同的隐含波动率数值。",
        "check3_title": "校验 3 — 标准算例还原（从 C = 10.4506 还原 σ = 20%）",
        "check3_desc": (
            "标准算例条件：欧式看涨期权，S = 100, K = 100, T = 1.0, r = 5%，市场价格 C = 10.4506"
            "（σ = 20% 时的精确 BS 理论价为 10.45058357）。"
        ),
        "check3_rounding_note": (
            "为什么还原出的 σ 为 {rec_pct:.6f}% 而不是精确的 20.000000%？因为 10.4506 是四舍五入到 4 位小数的报价"
            "（比精确理论价 10.45058357 高出 0.00001643）。将该微小舍入差除以 Vega（约 37.524），恰好对应约 0.000044% 的波动率偏移。"
            "若输入全精度理论价，则可还原出 σ = {exact_pct:.8f}%（误差 {exact_err:.2e}）。"
        ),
        "verif_metric": "校验项 / 指标",
        "verif_ref": "参考值 / 目标值",
        "verif_computed": "计算结果",
        "verif_error": "绝对误差",
        "verif_status": "状态",
        "lbl_input_price": "当前输入市场价格",
        "lbl_bis_reprice": "二分法回代 BS 价格",
        "lbl_nr_reprice": "牛顿法回代 BS 价格",
        "lbl_smile_max_err": "微笑曲线最大回代价格误差（有效点）",
        "lbl_iv_agreement": "两种方法 IV 差值 |σ_二分 - σ_牛顿|",
        "lbl_iter_compare": "迭代次数对比（二分法 vs 牛顿法）",
        "lbl_bench_bis": "标准算例 σ 还原（二分法，C=10.4506）",
        "lbl_bench_nr": "标准算例 σ 还原（牛顿法，C=10.4506）",
        "lbl_bench_rt_bis": "标准算例回代价格（二分法）",
        "lbl_bench_rt_nr": "标准算例回代价格（牛顿法）",
        "lbl_bench_exact": "全精度理论价自检（C=10.45058357）",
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
    """Configure Matplotlib fonts cleanly and detect whether CJK labels can render."""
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


def plot_convergence(bis_res, nr_res, tol, use_zh_labels):
    """Plot log price error vs iteration and IV trajectory for both solvers."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.0), dpi=120)

    bis_iters = [row["iter"] for row in bis_res["history"]]
    bis_errs = [max(row["abs_error"], 1e-16) for row in bis_res["history"]]
    bis_sigs = [row["sigma"] * 100.0 for row in bis_res["history"]]

    nr_iters = [row["iter"] for row in nr_res["history"]]
    nr_errs = [max(row["abs_error"], 1e-16) for row in nr_res["history"]]
    nr_sigs = [row["sigma"] * 100.0 for row in nr_res["history"]]

    lbl_bis = "二分法 (Bisection)" if use_zh_labels else "Bisection"
    lbl_nr = "牛顿法 (Newton-Raphson)" if use_zh_labels else "Newton-Raphson"
    lbl_tol = "收敛容差" if use_zh_labels else "Tolerance"

    # Left subplot: absolute price error on log scale
    if bis_iters:
        ax1.semilogy(
            bis_iters, bis_errs, "o-", color="#2563EB", linewidth=2.0, markersize=4, label=lbl_bis
        )
    if nr_iters:
        ax1.semilogy(
            nr_iters, nr_errs, "s-", color="#DC2626", linewidth=2.2, markersize=5, label=lbl_nr
        )
    ax1.axhline(tol, color="#6B7280", linestyle="--", linewidth=1.2, label=lbl_tol)
    ax1.set_title(
        "价格误差收敛曲线（对数坐标）" if use_zh_labels else "Price Error Convergence (Log Scale)",
        fontsize=11,
        fontweight="bold",
    )
    ax1.set_xlabel("迭代次数" if use_zh_labels else "Iteration")
    ax1.set_ylabel("|BS(σ) - P_mkt|" if not use_zh_labels else "|BS 理论价 - 市场价|")
    ax1.grid(True, which="both", linestyle=":", alpha=0.55)
    ax1.legend(frameon=True, fontsize=9)

    # Right subplot: volatility path
    if bis_iters:
        ax2.plot(
            bis_iters, bis_sigs, "o-", color="#2563EB", linewidth=2.0, markersize=4, label=lbl_bis
        )
    if nr_iters:
        ax2.plot(
            nr_iters, nr_sigs, "s-", color="#DC2626", linewidth=2.2, markersize=5, label=lbl_nr
        )
    if bis_res["converged"]:
        ax2.axhline(
            bis_res["iv"] * 100.0,
            color="#059669",
            linestyle=":",
            linewidth=1.5,
            label=("收敛解" if use_zh_labels else "Converged IV"),
        )
    ax2.set_title(
        "隐含波动率估计轨迹" if use_zh_labels else "Implied Volatility Estimate Trajectory",
        fontsize=11,
        fontweight="bold",
    )
    ax2.set_xlabel("迭代次数" if use_zh_labels else "Iteration")
    ax2.set_ylabel("σ (%)")
    ax2.grid(True, linestyle=":", alpha=0.55)
    ax2.legend(frameon=True, fontsize=9)

    fig.tight_layout()
    return fig


def plot_price_vs_vol(S, K, T, r, option_type, market_price, solved_iv, use_zh_labels):
    """Plot Black-Scholes price as a function of volatility with the root highlighted."""
    fig, ax = plt.subplots(figsize=(6.2, 3.8), dpi=120)

    vol_max = max(0.60, solved_iv * 2.2)
    vol_max = min(vol_max, 5.0)
    vols = np.linspace(0.005, vol_max, 250)
    prices = [bs_price(S, K, T, r, float(v), option_type) for v in vols]

    ax.plot(
        vols * 100.0,
        prices,
        color="#1D4ED8",
        linewidth=2.3,
        label=("BS 价格曲线 V(σ)" if use_zh_labels else "BS Price Curve V(σ)"),
    )
    ax.axhline(
        market_price,
        color="#DC2626",
        linestyle="--",
        linewidth=1.5,
        label=(f"市场价 = {market_price:.4f}" if use_zh_labels else f"Market Price = {market_price:.4f}"),
    )
    ax.axvline(
        solved_iv * 100.0,
        color="#059669",
        linestyle="--",
        linewidth=1.5,
        label=(f"隐含波动率 = {solved_iv * 100.0:.2f}%" if use_zh_labels else f"Implied Vol = {solved_iv * 100.0:.2f}%"),
    )

    # Local Vega tangent line around solved_iv
    vega = bs_vega(S, K, T, r, solved_iv)
    span = min(0.08, 0.35 * solved_iv)
    tangent_vols = np.array([max(0.005, solved_iv - span), min(vol_max, solved_iv + span)])
    tangent_prices = market_price + vega * (tangent_vols - solved_iv)
    ax.plot(
        tangent_vols * 100.0,
        tangent_prices,
        color="#D97706",
        linewidth=1.8,
        linestyle="-.",
        label=("局部切线 (斜率 = Vega)" if use_zh_labels else "Local Tangent (Slope = Vega)"),
    )

    ax.scatter([solved_iv * 100.0], [market_price], color="#059669", s=65, zorder=5)
    ax.set_title(
        "期权价格与波动率关系（求根几何意义）" if use_zh_labels else "Option Price vs. Volatility (Root Geometry)",
        fontsize=11,
        fontweight="bold",
    )
    ax.set_xlabel("波动率 σ (%)" if use_zh_labels else "Volatility σ (%)")
    ax.set_ylabel("期权价格" if use_zh_labels else "Option Price")
    ax.grid(True, linestyle=":", alpha=0.55)
    ax.legend(frameon=True, fontsize=8.5)
    fig.tight_layout()
    return fig


def plot_volatility_smile(valid_rows, S, use_zh_labels):
    """Plot implied volatility smile across strikes."""
    fig, ax = plt.subplots(figsize=(7.6, 4.1), dpi=120)

    sorted_rows = sorted(valid_rows, key=lambda item: item["strike"])
    ks = [item["strike"] for item in sorted_rows]
    ivs = [item["iv_bis"] * 100.0 for item in sorted_rows]

    ax.plot(
        ks,
        ivs,
        "o-",
        color="#7C3AED",
        linewidth=2.4,
        markersize=7,
        markerfacecolor="#FFFFFF",
        markeredgewidth=2.2,
        label=("隐含波动率微笑" if use_zh_labels else "Implied Volatility Smile"),
    )
    ax.axvline(
        S,
        color="#6B7280",
        linestyle="--",
        linewidth=1.4,
        label=(f"平值参考 S = {S:.2f}" if use_zh_labels else f"ATM Spot S = {S:.2f}"),
    )

    y_min, y_max = min(ivs), max(ivs)
    pad = max(1.0, 0.25 * (y_max - y_min))
    ax.set_ylim(max(0.0, y_min - pad), y_max + pad)

    for k_val, iv_val in zip(ks, ivs, strict=True):
        ax.annotate(
            f"{iv_val:.1f}%",
            xy=(k_val, iv_val),
            xytext=(0, 8),
            textcoords="offset points",
            ha="center",
            fontsize=8.5,
            color="#374151",
        )

    ax.set_title(
        "不同行权价的隐含波动率微笑 / 偏斜" if use_zh_labels else "Implied Volatility Smile / Skew Across Strikes",
        fontsize=11.5,
        fontweight="bold",
    )
    ax.set_xlabel("行权价 K" if use_zh_labels else "Strike Price (K)")
    ax.set_ylabel("隐含波动率 IV (%)" if use_zh_labels else "Implied Volatility (%)")
    ax.grid(True, linestyle=":", alpha=0.55)
    ax.legend(frameon=True, fontsize=9)
    fig.tight_layout()
    return fig


# =============================================================================
# 5. Pure-Markdown Table Helper (Zero pandas dependency)
# =============================================================================

def render_markdown_table(headers, rows, alignments=None):
    """Render a clean Markdown pipe table without pandas."""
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
    """Initialize all persistent widget state with sensible defaults."""
    if "lang" not in st.session_state:
        st.session_state["lang"] = "en"
    if "inp_option_type" not in st.session_state:
        st.session_state["inp_option_type"] = "call"
    if "inp_S" not in st.session_state:
        st.session_state["inp_S"] = 100.0
    if "inp_K" not in st.session_state:
        st.session_state["inp_K"] = 100.0
    if "inp_T" not in st.session_state:
        st.session_state["inp_T"] = 1.0
    if "inp_r_pct" not in st.session_state:
        st.session_state["inp_r_pct"] = 5.0
    if "inp_price" not in st.session_state:
        st.session_state["inp_price"] = 10.4506
    if "inp_tol_exp" not in st.session_state:
        st.session_state["inp_tol_exp"] = -8
    if "inp_max_iter" not in st.session_state:
        st.session_state["inp_max_iter"] = 100
    if "inp_nr_guess_pct" not in st.session_state:
        st.session_state["inp_nr_guess_pct"] = 50.0
    if "active_smile_preset" not in st.session_state:
        st.session_state["active_smile_preset"] = "equity_skew"

    if "smile_initialized" not in st.session_state:
        strikes, prices = build_smile_preset(
            "equity_skew",
            st.session_state["inp_S"],
            st.session_state["inp_T"],
            st.session_state["inp_r_pct"] / 100.0,
            st.session_state["inp_option_type"],
        )
        for idx, (k_val, p_val) in enumerate(zip(strikes, prices, strict=True)):
            st.session_state[f"smile_k_{idx}"] = float(k_val)
            st.session_state[f"smile_p_{idx}"] = float(p_val)
        st.session_state["smile_initialized"] = True


def cb_load_worked_example():
    """Callback to populate the exact worked benchmark example."""
    st.session_state["inp_option_type"] = "call"
    st.session_state["inp_S"] = 100.0
    st.session_state["inp_K"] = 100.0
    st.session_state["inp_T"] = 1.0
    st.session_state["inp_r_pct"] = 5.0
    st.session_state["inp_price"] = 10.4506
    st.session_state["inp_tol_exp"] = -8
    st.session_state["inp_max_iter"] = 100
    st.session_state["inp_nr_guess_pct"] = 50.0


def cb_apply_smile_preset(preset_key):
    """Callback to populate editable smile strikes & prices from a preset."""
    S = float(st.session_state["inp_S"])
    T = float(st.session_state["inp_T"])
    r = float(st.session_state["inp_r_pct"]) / 100.0
    opt_type = st.session_state["inp_option_type"]
    strikes, prices = build_smile_preset(preset_key, S, T, r, opt_type)
    for idx, (k_val, p_val) in enumerate(zip(strikes, prices, strict=True)):
        st.session_state[f"smile_k_{idx}"] = float(k_val)
        st.session_state[f"smile_p_{idx}"] = float(p_val)
    st.session_state["active_smile_preset"] = preset_key


# =============================================================================
# 7. Main Streamlit Application
# =============================================================================

def main():
    st.set_page_config(
        page_title="#05 · Implied Volatility",
        page_icon="📈",
        layout="wide",
    )
    init_session_state()

    # Top header bar with bilingual toggle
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

        st.selectbox(
            t["option_type"],
            options=["call", "put"],
            format_func=lambda x: t["call"] if x == "call" else t["put"],
            key="inp_option_type",
        )
        st.number_input(
            t["spot"],
            min_value=0.01,
            max_value=100000.0,
            step=1.0,
            format="%.2f",
            key="inp_S",
        )
        st.number_input(
            t["strike"],
            min_value=0.01,
            max_value=100000.0,
            step=1.0,
            format="%.2f",
            key="inp_K",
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
            max_value=50.0,
            step=0.25,
            format="%.2f",
            key="inp_r_pct",
        )

        S = float(st.session_state["inp_S"])
        K = float(st.session_state["inp_K"])
        T = float(st.session_state["inp_T"])
        r = float(st.session_state["inp_r_pct"]) / 100.0
        option_type = st.session_state["inp_option_type"]

        low_bound, high_bound = no_arbitrage_bounds(S, K, T, r, option_type)

        st.number_input(
            t["market_price"],
            min_value=0.0,
            max_value=100000.0,
            step=0.1,
            format="%.4f",
            key="inp_price",
        )
        st.caption(t["valid_range_caption"].format(low=low_bound, high=high_bound))

        st.divider()
        st.subheader(t["solver_settings"])
        st.select_slider(
            t["tolerance"],
            options=[-4, -5, -6, -7, -8, -9, -10, -11, -12],
            format_func=lambda e: f"1e{e}",
            key="inp_tol_exp",
        )
        st.number_input(
            t["max_iter"],
            min_value=10,
            max_value=500,
            step=10,
            key="inp_max_iter",
        )
        st.slider(
            t["nr_guess"],
            min_value=1.0,
            max_value=200.0,
            step=1.0,
            key="inp_nr_guess_pct",
        )

        st.divider()
        st.button(
            t["load_benchmark_btn"],
            on_click=cb_load_worked_example,
            help=t["load_benchmark_help"],
        )

    market_price = float(st.session_state["inp_price"])
    tol = 10.0 ** int(st.session_state["inp_tol_exp"])
    max_iter = int(st.session_state["inp_max_iter"])
    nr_guess = float(st.session_state["inp_nr_guess_pct"]) / 100.0

    # -------------------------------------------------------------------------
    # Section 1: Single-Option IV Solver & Method Comparison
    # -------------------------------------------------------------------------
    st.header(t["sec1_header"])

    bis_res = None
    nr_res = None
    input_valid = True

    if S <= 0.0 or K <= 0.0 or T <= 0.0:
        st.error(t["err_positive_params"])
        input_valid = False
    elif market_price <= low_bound:
        st.error(
            t["err_below_lower"].format(price=market_price, low=low_bound, high=high_bound)
        )
        input_valid = False
    elif market_price >= high_bound:
        st.error(
            t["err_above_upper"].format(price=market_price, low=low_bound, high=high_bound)
        )
        input_valid = False

    if input_valid:
        bis_res = solve_iv_bisection(
            market_price, S, K, T, r, option_type, tol=tol, max_iter=max_iter
        )
        nr_res = solve_iv_newton(
            market_price,
            S,
            K,
            T,
            r,
            option_type,
            initial_guess=nr_guess,
            tol=tol,
            max_iter=max_iter,
        )

        if not bis_res["converged"]:
            if bis_res["status"] == "max_iter_reached":
                st.warning(t["err_bis_iterations"].format(n=bis_res["iterations"]))
            else:
                st.warning(t["err_solver_bracket"])
        else:
            c1, c2, c3, c4, c5, c6 = st.columns(6)
            c1.metric(t["metric_bis_iv"], f"{bis_res['iv'] * 100.0:.4f}%")
            if nr_res["converged"]:
                c2.metric(t["metric_nr_iv"], f"{nr_res['iv'] * 100.0:.4f}%")
            else:
                c2.metric(t["metric_nr_iv"], "—")
            c3.metric(t["metric_bis_iter"], f"{bis_res['iterations']}")
            c4.metric(
                t["metric_nr_iter"],
                f"{nr_res['iterations']}" if nr_res["converged"] else f"{nr_res['iterations']}*",
            )
            if nr_res["converged"] and nr_res["iterations"] > 0:
                ratio = bis_res["iterations"] / nr_res["iterations"]
                c5.metric(t["metric_speedup"], f"{ratio:.1f}x")
            else:
                c5.metric(t["metric_speedup"], "—")

            vega_val = bs_vega(S, K, T, r, bis_res["iv"])
            c6.metric(t["metric_vega"], f"{vega_val:.4f}")

            if not nr_res["converged"]:
                if nr_res["status"] == "zero_vega":
                    reason_text = t["reason_zero_vega"]
                elif nr_res["status"] == "max_iter_reached":
                    reason_text = t["reason_max_iter"]
                else:
                    reason_text = t["reason_other"]
                st.warning(
                    t["nr_failed_note"].format(
                        guess=nr_guess * 100.0, reason=reason_text
                    )
                )

            # Convergence & root-geometry plots
            fig_conv = plot_convergence(bis_res, nr_res, tol, use_zh_plot)
            st.pyplot(fig_conv)
            plt.close(fig_conv)

            chart_col, greeks_col = st.columns([1.35, 1.0])
            with chart_col:
                fig_pv = plot_price_vs_vol(
                    S, K, T, r, option_type, market_price, bis_res["iv"], use_zh_plot
                )
                st.pyplot(fig_pv)
                plt.close(fig_pv)

            with greeks_col:
                st.subheader(t["greeks_title"])
                greeks = bs_greeks(S, K, T, r, bis_res["iv"], option_type)
                render_markdown_table(
                    ["Greek", "Value"],
                    [
                        ["Delta (Δ)", f"{greeks['delta']:.6f}"],
                        ["Gamma (Γ)", f"{greeks['gamma']:.6f}"],
                        ["Vega (ν)", f"{greeks['vega']:.6f}"],
                        ["Theta (Θ / yr)", f"{greeks['theta']:.6f}"],
                        ["Rho (ρ)", f"{greeks['rho']:.6f}"],
                    ],
                    alignments=["left", "right"],
                )
                st.caption(t["greeks_caption"])

            if lang == "zh" and not use_zh_plot:
                st.caption(t["cjk_font_fallback_note"])

            with st.expander(t["iter_table_expander"], expanded=False):
                log_c1, log_c2 = st.columns(2)
                with log_c1:
                    st.markdown(f"**{t['bis_log_title']}**")
                    bis_rows = [
                        [
                            row["iter"],
                            f"{row['sigma'] * 100.0:.6f}",
                            f"{row['price']:.6f}",
                            f"{row['abs_error']:.2e}",
                            f"{row['bracket_width']:.2e}",
                        ]
                        for row in bis_res["history"]
                    ]
                    render_markdown_table(
                        [t["col_iter"], t["col_sigma"], t["col_price"], t["col_err"], t["col_width"]],
                        bis_rows,
                        alignments=["right", "right", "right", "right", "right"],
                    )

                with log_c2:
                    st.markdown(f"**{t['nr_log_title']}**")
                    nr_rows = [
                        [
                            row["iter"],
                            f"{row['sigma'] * 100.0:.6f}",
                            f"{row['price']:.6f}",
                            f"{row['abs_error']:.2e}",
                            f"{row['vega']:.4f}",
                        ]
                        for row in nr_res["history"]
                    ]
                    render_markdown_table(
                        [t["col_iter"], t["col_sigma"], t["col_price"], t["col_err"], t["col_vega"]],
                        nr_rows,
                        alignments=["right", "right", "right", "right", "right"],
                    )

    st.divider()

    # -------------------------------------------------------------------------
    # Section 2: Volatility Smile Builder (User-Editable Strikes & Prices)
    # -------------------------------------------------------------------------
    st.header(t["sec2_header"])
    st.markdown(t["smile_explain"])

    st.markdown(f"**{t['preset_label']}**")
    pcol1, pcol2, pcol3, pcol4 = st.columns(4)
    pcol1.button(
        t["preset_skew"],
        on_click=cb_apply_smile_preset,
        args=("equity_skew",),
    )
    pcol2.button(
        t["preset_smile"],
        on_click=cb_apply_smile_preset,
        args=("symmetric_smile",),
    )
    pcol3.button(
        t["preset_flat"],
        on_click=cb_apply_smile_preset,
        args=("flat_vol",),
    )
    pcol4.button(
        t["preset_noisy"],
        on_click=cb_apply_smile_preset,
        args=("noisy_skew",),
    )

    if st.session_state.get("active_smile_preset") == "noisy_skew":
        st.info(t["noisy_note"])

    edit_col, plot_col = st.columns([1.05, 1.35])

    smile_results = []
    with edit_col:
        h_cols = st.columns([0.5, 1.2, 1.3])
        h_cols[0].markdown(f"**{t['col_row']}**")
        h_cols[1].markdown(f"**{t['col_strike']}**")
        h_cols[2].markdown(f"**{t['col_mkt_price']}**")

        for idx in range(len(DEFAULT_STRIKE_RATIOS)):
            r_cols = st.columns([0.5, 1.2, 1.3])
            r_cols[0].markdown(f"**{idx + 1}**")
            k_val = r_cols[1].number_input(
                f"K_{idx + 1}",
                min_value=0.01,
                max_value=100000.0,
                step=1.0,
                format="%.2f",
                key=f"smile_k_{idx}",
                label_visibility="collapsed",
            )
            p_val = r_cols[2].number_input(
                f"P_{idx + 1}",
                min_value=0.0,
                max_value=100000.0,
                step=0.05,
                format="%.4f",
                key=f"smile_p_{idx}",
                label_visibility="collapsed",
            )

            row_bis = solve_iv_bisection(
                float(p_val), S, float(k_val), T, r, option_type, tol=tol, max_iter=max_iter
            )
            row_nr = solve_iv_newton(
                float(p_val),
                S,
                float(k_val),
                T,
                r,
                option_type,
                initial_guess=nr_guess,
                tol=tol,
                max_iter=max_iter,
            )
            smile_results.append(
                {
                    "idx": idx + 1,
                    "strike": float(k_val),
                    "price": float(p_val),
                    "moneyness": float(k_val) / S if S > 0 else 0.0,
                    "valid": row_bis["converged"],
                    "status": row_bis["status"],
                    "iv_bis": row_bis["iv"],
                    "iv_nr": row_nr["iv"] if row_nr["converged"] else None,
                    "iter_bis": row_bis["iterations"],
                    "iter_nr": row_nr["iterations"] if row_nr["converged"] else None,
                    "rt_err": row_bis["round_trip_error"],
                }
            )

    valid_smile = [row for row in smile_results if row["valid"]]
    invalid_count = len(smile_results) - len(valid_smile)

    with plot_col:
        if valid_smile:
            fig_smile = plot_volatility_smile(valid_smile, S, use_zh_plot)
            st.pyplot(fig_smile)
            plt.close(fig_smile)
            if invalid_count > 0:
                st.warning(t["smile_warning_count"].format(n=invalid_count))
        else:
            st.error(t["smile_no_valid"])

    # Summary table for smile strikes
    smile_table_rows = []
    for row in smile_results:
        if row["valid"]:
            iv_bis_str = f"{row['iv_bis'] * 100.0:.4f}"
            iv_nr_str = f"{row['iv_nr'] * 100.0:.4f}" if row["iv_nr"] is not None else "—"
            iter_str = (
                f"{row['iter_bis']} / {row['iter_nr']}"
                if row["iter_nr"] is not None
                else f"{row['iter_bis']} / —"
            )
            err_str = f"{row['rt_err']:.2e}"
            status_str = t["status_ok"] if row["iv_nr"] is not None else t["status_nr_warn"]
        else:
            iv_bis_str = "—"
            iv_nr_str = "—"
            iter_str = "—"
            err_str = "—"
            if row["status"] == "out_of_bounds":
                status_str = t["status_invalid"]
            elif row["status"] == "max_iter_reached":
                status_str = t["status_limit"]
            else:
                status_str = t["status_range"]

        smile_table_rows.append(
            [
                row["idx"],
                f"{row['strike']:.2f}",
                f"{row['moneyness']:.2f}x",
                f"{row['price']:.4f}",
                iv_bis_str,
                iv_nr_str,
                iter_str,
                err_str,
                status_str,
            ]
        )

    render_markdown_table(
        [
            t["col_row"],
            t["col_strike"],
            t["col_moneyness"],
            t["col_mkt_price"],
            t["col_bis_iv"],
            t["col_nr_iv"],
            t["col_iters"],
            t["col_rt_err"],
            t["col_status"],
        ],
        smile_table_rows,
        alignments=["right", "right", "right", "right", "right", "right", "center", "right", "left"],
    )

    st.divider()

    # -------------------------------------------------------------------------
    # Section 3: Verification Panel (Reference Values & Error Checks)
    # -------------------------------------------------------------------------
    st.header(t["sec3_header"])
    st.markdown(t["verif_intro"])

    # Round 4 uniform verification summary (details remain below).
    _agree_tol = max(tol * 100.0, 1e-6)
    _solvers_ok = bool(
        input_valid
        and bis_res is not None
        and nr_res is not None
        and bis_res["converged"]
        and nr_res["converged"]
    )
    if _solvers_ok:
        _max_rt_err = max(
            bis_res["round_trip_error"], nr_res["round_trip_error"]
        )
        _iv_diff = abs(bis_res["iv"] - nr_res["iv"])
    else:
        _max_rt_err = None
        _iv_diff = None
    _bench_bis = solve_iv_bisection(
        10.4506, 100.0, 100.0, 1.0, 0.05, "call", tol=1e-10, max_iter=200
    )
    _bench_nr = solve_iv_newton(
        10.4506,
        100.0,
        100.0,
        1.0,
        0.05,
        "call",
        initial_guess=0.50,
        tol=1e-10,
        max_iter=100,
    )
    _bench_max_err = max(
        abs(_bench_bis["iv"] - 0.20), abs(_bench_nr["iv"] - 0.20)
    )
    render_verification_panel(
        [
            VerificationCheck(
                name_en="Price → IV → price round-trip",
                name_zh="价格 → 隐含波动率 → 价格往返误差",
                passed=bool(_solvers_ok and _max_rt_err <= tol),
                expected=0.0,
                actual=_max_rt_err if _max_rt_err is not None else t["status_failed"],
                tolerance=tol,
                detail_en="max round-trip error (bisection, Newton)",
                detail_zh="最大往返误差（二分法、牛顿法）",
            ),
            VerificationCheck(
                name_en="Bisection vs Newton–Raphson agreement",
                name_zh="二分法与牛顿法求解一致性",
                passed=bool(_solvers_ok and _iv_diff <= _agree_tol),
                expected=bis_res["iv"] if _solvers_ok else None,
                actual=nr_res["iv"] if _solvers_ok else t["status_failed"],
                tolerance=_agree_tol,
            ),
            VerificationCheck(
                name_en="Benchmark σ = 20% recovery (10.4506)",
                name_zh="10.4506 基准价反推 20% 波动率",
                passed=bool(_bench_max_err < 1e-5),
                expected=0.20,
                actual=_bench_nr["iv"],
                tolerance=1e-5,
                detail_en=f"max err (both solvers) {_bench_max_err:.2e}",
                detail_zh=f"两种求解器的最大误差 {_bench_max_err:.2e}",
            ),
        ],
        lang=lang,
        show_heading=False,
    )

    # Check 1: Price -> IV -> Price round-trip error
    st.subheader(t["check1_title"])
    st.caption(t["check1_desc"])

    rt_rows = []
    if input_valid and bis_res is not None and bis_res["converged"]:
        bis_rt_ok = bis_res["round_trip_error"] <= tol
        rt_rows.append(
            [
                t["lbl_bis_reprice"],
                f"{market_price:.8f}",
                f"{bis_res['price_at_iv']:.8f}",
                f"{bis_res['round_trip_error']:.2e}",
                t["badge_pass"] if bis_rt_ok else t["badge_fail"],
            ]
        )
    else:
        rt_rows.append([t["lbl_bis_reprice"], f"{market_price:.4f}", "—", "—", t["badge_na"]])

    if input_valid and nr_res is not None and nr_res["converged"]:
        nr_rt_ok = nr_res["round_trip_error"] <= tol
        rt_rows.append(
            [
                t["lbl_nr_reprice"],
                f"{market_price:.8f}",
                f"{nr_res['price_at_iv']:.8f}",
                f"{nr_res['round_trip_error']:.2e}",
                t["badge_pass"] if nr_rt_ok else t["badge_fail"],
            ]
        )
    else:
        rt_rows.append([t["lbl_nr_reprice"], f"{market_price:.4f}", "—", "—", t["badge_na"]])

    if valid_smile:
        max_smile_rt = max(row["rt_err"] for row in valid_smile)
        smile_rt_ok = max_smile_rt <= tol
        rt_rows.append(
            [
                t["lbl_smile_max_err"],
                f"<= {tol:.1e}",
                f"{max_smile_rt:.2e}",
                f"{max_smile_rt:.2e}",
                t["badge_pass"] if smile_rt_ok else t["badge_fail"],
            ]
        )

    render_markdown_table(
        [t["verif_metric"], t["verif_ref"], t["verif_computed"], t["verif_error"], t["verif_status"]],
        rt_rows,
        alignments=["left", "right", "right", "right", "center"],
    )

    # Check 2: Cross-check between Bisection and Newton-Raphson
    st.subheader(t["check2_title"])
    st.caption(t["check2_desc"])

    cross_rows = []
    if (
        input_valid
        and bis_res is not None
        and nr_res is not None
        and bis_res["converged"]
        and nr_res["converged"]
    ):
        iv_diff = abs(bis_res["iv"] - nr_res["iv"])
        agree_tol = max(tol * 100.0, 1e-6)
        cross_ok = iv_diff <= agree_tol
        cross_rows.append(
            [
                t["lbl_iv_agreement"],
                f"<= {agree_tol:.1e}",
                f"{bis_res['iv'] * 100.0:.6f}% vs {nr_res['iv'] * 100.0:.6f}%",
                f"{iv_diff:.2e}",
                t["badge_pass"] if cross_ok else t["badge_fail"],
            ]
        )
        cross_rows.append(
            [
                t["lbl_iter_compare"],
                "—",
                f"{bis_res['iterations']} vs {nr_res['iterations']}",
                f"{bis_res['iterations'] - nr_res['iterations']} iters",
                t["badge_pass"],
            ]
        )
    else:
        cross_rows.append([t["lbl_iv_agreement"], "—", "—", "—", t["badge_na"]])

    render_markdown_table(
        [t["verif_metric"], t["verif_ref"], t["verif_computed"], t["verif_error"], t["verif_status"]],
        cross_rows,
        alignments=["left", "right", "right", "right", "center"],
    )

    # Check 3: Worked Benchmark Example (recover sigma=20% from BS price 10.4506)
    st.subheader(t["check3_title"])
    st.caption(t["check3_desc"])

    bench_S = 100.0
    bench_K = 100.0
    bench_T = 1.0
    bench_r = 0.05
    bench_price = 10.4506
    bench_true_sigma = 0.20
    bench_exact_price = bs_price(bench_S, bench_K, bench_T, bench_r, bench_true_sigma, "call")

    bench_bis = solve_iv_bisection(
        bench_price, bench_S, bench_K, bench_T, bench_r, "call", tol=1e-10, max_iter=200
    )
    bench_nr = solve_iv_newton(
        bench_price,
        bench_S,
        bench_K,
        bench_T,
        bench_r,
        "call",
        initial_guess=0.50,
        tol=1e-10,
        max_iter=100,
    )
    bench_exact_nr = solve_iv_newton(
        bench_exact_price,
        bench_S,
        bench_K,
        bench_T,
        bench_r,
        "call",
        initial_guess=0.50,
        tol=1e-12,
        max_iter=100,
    )

    err_bis_vs_20 = abs(bench_bis["iv"] - bench_true_sigma)
    err_nr_vs_20 = abs(bench_nr["iv"] - bench_true_sigma)
    err_exact_vs_20 = abs(bench_exact_nr["iv"] - bench_true_sigma)

    # Tolerance 1e-5 comfortably covers the ~4.4e-7 rounding error of 10.4506 vs 10.45058357
    bench_rows = [
        [
            t["lbl_bench_bis"],
            "20.000000%",
            f"{bench_bis['iv'] * 100.0:.6f}% ({bench_bis['iterations']} iters)",
            f"{err_bis_vs_20:.2e}",
            t["badge_pass"] if err_bis_vs_20 < 1e-5 else t["badge_fail"],
        ],
        [
            t["lbl_bench_nr"],
            "20.000000%",
            f"{bench_nr['iv'] * 100.0:.6f}% ({bench_nr['iterations']} iters)",
            f"{err_nr_vs_20:.2e}",
            t["badge_pass"] if err_nr_vs_20 < 1e-5 else t["badge_fail"],
        ],
        [
            t["lbl_bench_rt_bis"],
            f"{bench_price:.8f}",
            f"{bench_bis['price_at_iv']:.8f}",
            f"{bench_bis['round_trip_error']:.2e}",
            t["badge_pass"] if bench_bis["round_trip_error"] < 1e-8 else t["badge_fail"],
        ],
        [
            t["lbl_bench_rt_nr"],
            f"{bench_price:.8f}",
            f"{bench_nr['price_at_iv']:.8f}",
            f"{bench_nr['round_trip_error']:.2e}",
            t["badge_pass"] if bench_nr["round_trip_error"] < 1e-8 else t["badge_fail"],
        ],
        [
            t["lbl_bench_exact"],
            "20.00000000%",
            f"{bench_exact_nr['iv'] * 100.0:.8f}% ({bench_exact_nr['iterations']} iters)",
            f"{err_exact_vs_20:.2e}",
            t["badge_pass"] if err_exact_vs_20 < 1e-10 else t["badge_fail"],
        ],
    ]

    render_markdown_table(
        [t["verif_metric"], t["verif_ref"], t["verif_computed"], t["verif_error"], t["verif_status"]],
        bench_rows,
        alignments=["left", "right", "right", "right", "center"],
    )

    st.info(
        t["check3_rounding_note"].format(
            rec_pct=bench_nr["iv"] * 100.0,
            exact_pct=bench_exact_nr["iv"] * 100.0,
            exact_err=err_exact_vs_20,
        )
    )


if __name__ == "__main__":
    run_with_state_persistence(main, "lab05", PERSISTED_PARAMS)
