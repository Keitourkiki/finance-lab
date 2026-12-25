"""Pricing Agent core — pure math and Monte Carlo engine (zero UI dependency).

Published benchmark compatibility:
At S0=K=100, T=1, r=5%, sigma=20%, n_paths=100_000, seed=42:
  - simulate_terminal(..., option_type="call") reproduces MC = 10.4205
  - simulate_paths_full(..., n_steps=252, option_type="call") reproduces MC = 10.4829
  - black_scholes_call(...) reproduces BS = 10.4506
At sigma=40%, endpoint MC = 18.0072 vs BS = 18.0230.
"""

from __future__ import annotations

from math import erf, exp, isfinite, log, sqrt
from time import perf_counter
from typing import Any

import numpy as np


def norm_cdf(x: float) -> float:
    """Standard normal cumulative distribution function."""
    return 0.5 * (1.0 + erf(x / sqrt(2.0)))


def norm_pdf(x: float) -> float:
    """Standard normal probability density function."""
    return exp(-0.5 * x * x) / sqrt(2.0 * np.pi)


def _as_int(value: Any, name: str, minimum: int) -> int:
    """Validate an integer-valued argument (reject bools, fractions and strings)."""
    if isinstance(value, bool):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    if isinstance(value, (int, np.integer)):
        out = int(value)
    elif isinstance(value, float) and isfinite(value) and value.is_integer():
        out = int(value)
    else:
        raise ValueError(f"{name} must be an integer, got {value!r}")
    if out < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {out}")
    return out


def _validate_inputs(
    S0: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    option_type: str = "call",
    n_paths: int | None = None,
) -> str:
    opt = option_type.lower().strip()
    if opt not in ("call", "put"):
        raise ValueError(f"option_type must be 'call' or 'put', got {option_type!r}")
    for name, val in (("S0", S0), ("K", K), ("T", T), ("sigma", sigma)):
        if not isfinite(val) or val <= 0.0:
            raise ValueError(f"{name} must be finite and > 0, got {val}")
    if not isfinite(r):
        raise ValueError(f"r must be finite, got {r}")
    if n_paths is not None:
        _as_int(n_paths, "n_paths", 2)
    return opt


def black_scholes_greeks(
    S0: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    option_type: str = "call",
) -> dict[str, float]:
    """Return analytic Black-Scholes price and all 5 first/second-order Greeks.

    Units:
      - vega: per +1.00 (+100pp) change in volatility (divide by 100 for +1pp)
      - theta: per year (theta_daily = theta / 365.0)
      - rho: per +1.00 (+100pp) change in rate (divide by 100 for +1pp)
    """
    opt = _validate_inputs(S0, K, T, r, sigma, option_type)
    sqrt_t = sqrt(T)
    d1 = (log(S0 / K) + (r + 0.5 * sigma**2) * T) / (sigma * sqrt_t)
    d2 = d1 - sigma * sqrt_t
    discount = exp(-r * T)
    pdf_d1 = norm_pdf(d1)

    gamma = pdf_d1 / (S0 * sigma * sqrt_t)
    vega = S0 * pdf_d1 * sqrt_t

    if opt == "call":
        nd1 = norm_cdf(d1)
        nd2 = norm_cdf(d2)
        price = S0 * nd1 - K * discount * nd2
        delta = nd1
        theta = -(S0 * pdf_d1 * sigma) / (2.0 * sqrt_t) - r * K * discount * nd2
        rho = K * T * discount * nd2
    else:
        n_neg_d1 = norm_cdf(-d1)
        n_neg_d2 = norm_cdf(-d2)
        price = K * discount * n_neg_d2 - S0 * n_neg_d1
        delta = norm_cdf(d1) - 1.0
        theta = -(S0 * pdf_d1 * sigma) / (2.0 * sqrt_t) + r * K * discount * n_neg_d2
        rho = -K * T * discount * n_neg_d2

    return {
        "price": price,
        "delta": delta,
        "gamma": gamma,
        "vega": vega,
        "theta": theta,
        "theta_daily": theta / 365.0,
        "rho": rho,
        "d1": d1,
        "d2": d2,
    }


def black_scholes_call(
    S0: float, K: float, T: float, r: float, sigma: float
) -> tuple[float, float, float]:
    """Return (price, delta, vega) for a European call. Vega is per +1.00 vol.

    Delegates to :func:`black_scholes_greeks` so the call goes through the same
    input validation (finite, positive S0/K/T/sigma) as every other pricer,
    instead of dividing by zero or raising a bare math-domain error.
    """
    g = black_scholes_greeks(S0, K, T, r, sigma, option_type="call")
    return g["price"], g["delta"], g["vega"]


def black_scholes_put(
    S0: float, K: float, T: float, r: float, sigma: float
) -> tuple[float, float, float]:
    """Return (price, delta, vega) for a European put. Vega is per +1.00 vol."""
    g = black_scholes_greeks(S0, K, T, r, sigma, option_type="put")
    return g["price"], g["delta"], g["vega"]


def _payoff_from_terminal(
    s_terminal: np.ndarray, K: float, option_type: str
) -> np.ndarray:
    if option_type == "call":
        return np.maximum(s_terminal - K, 0.0)
    return np.maximum(K - s_terminal, 0.0)


def simulate_terminal(
    S0: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    n_paths: int,
    seed: int,
    option_type: str = "call",
) -> tuple[np.ndarray, np.ndarray]:
    """One-step (endpoint) sampling of the expiry price under GBM.

    A European payoff only depends on S_T, so sampling S_T directly from its
    lognormal distribution is statistically equivalent to stepping day by
    day — and ~250x faster. Preserves the exact random stream for seed 42.
    """
    opt = _validate_inputs(S0, K, T, r, sigma, option_type, n_paths)
    n_paths = int(n_paths)
    rng = np.random.default_rng(seed)
    z = rng.standard_normal(n_paths)
    s_terminal = S0 * np.exp((r - 0.5 * sigma**2) * T + sigma * sqrt(T) * z)
    payoffs = _payoff_from_terminal(s_terminal, K, opt)
    return s_terminal, payoffs


def simulate_terminal_antithetic(
    S0: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    n_paths: int,
    seed: int,
    option_type: str = "call",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Antithetic variates endpoint sampling using an equal path budget.

    Generates m = n_paths // 2 draws Z and pairs each with -Z (2m total
    evaluations). Returns (s_terminal, raw_payoffs, pair_payoffs) where
    pair_payoffs[i] = 0.5 * (payoff(Z_i) + payoff(-Z_i)) must be used to
    compute the true paired standard error.

    Requires at least 4 paths (2 pairs): a single pair has no sample variance,
    so any standard error computed from it would silently be zero.
    """
    opt = _validate_inputs(S0, K, T, r, sigma, option_type, n_paths)
    n_paths = int(n_paths)
    if n_paths < 4:
        raise ValueError(
            f"antithetic sampling needs at least 4 paths (2 pairs), got {n_paths}"
        )
    n_pairs = max(n_paths // 2, 1)
    rng = np.random.default_rng(seed)
    z_half = rng.standard_normal(n_pairs)
    drift = (r - 0.5 * sigma**2) * T
    vol_sqrt_t = sigma * sqrt(T)

    s_pos = S0 * np.exp(drift + vol_sqrt_t * z_half)
    s_neg = S0 * np.exp(drift - vol_sqrt_t * z_half)
    payoff_pos = _payoff_from_terminal(s_pos, K, opt)
    payoff_neg = _payoff_from_terminal(s_neg, K, opt)

    pair_payoffs = 0.5 * (payoff_pos + payoff_neg)
    s_terminal = np.concatenate([s_pos, s_neg])
    raw_payoffs = np.concatenate([payoff_pos, payoff_neg])
    return s_terminal, raw_payoffs, pair_payoffs


def simulate_paths_full(
    S0: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    n_paths: int,
    n_steps: int,
    seed: int,
    option_type: str = "call",
) -> tuple[np.ndarray, np.ndarray]:
    """Full day-by-day GBM paths. Used by verify.py as an independent cross-check."""
    opt = _validate_inputs(S0, K, T, r, sigma, option_type, n_paths)
    n_paths = int(n_paths)
    n_steps = _as_int(n_steps, "n_steps", 1)
    rng = np.random.default_rng(seed)
    dt = T / n_steps
    z = rng.standard_normal((n_paths, n_steps))
    increments = (r - 0.5 * sigma**2) * dt + sigma * sqrt(dt) * z
    log_paths = np.cumsum(increments, axis=1)
    paths = S0 * np.exp(np.concatenate([np.zeros((n_paths, 1)), log_paths], axis=1))
    payoffs = _payoff_from_terminal(paths[:, -1], K, opt)
    return paths, payoffs


def price_option(
    S0: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    n_paths: int,
    seed: int,
    option_type: str = "call",
    antithetic: bool = False,
) -> dict[str, Any]:
    """Run the Pricing Agent and return all metrics, Greeks, and parity checks."""
    opt = _validate_inputs(S0, K, T, r, sigma, option_type, n_paths)
    t0 = perf_counter()
    discount = exp(-r * T)

    std_mc_price: float | None = None
    std_mc_se: float | None = None
    std_payoffs: np.ndarray | None = None
    pair_payoffs: np.ndarray | None = None
    variance_reduction_ratio: float | None = None

    if antithetic:
        s_terminal, payoffs, pair_payoffs = simulate_terminal_antithetic(
            S0, K, T, r, sigma, n_paths, seed, option_type=opt
        )
        mc_price = discount * float(pair_payoffs.mean())
        mc_se = (
            discount * float(pair_payoffs.std(ddof=1)) / sqrt(len(pair_payoffs))
            if len(pair_payoffs) > 1
            else 0.0
        )
        # Fair apples-to-apples standard MC benchmark at identical path budget
        _, std_payoffs = simulate_terminal(
            S0, K, T, r, sigma, len(s_terminal), seed, option_type=opt
        )
        std_mc_price = discount * float(std_payoffs.mean())
        std_mc_se = discount * float(std_payoffs.std(ddof=1)) / sqrt(len(std_payoffs))
        if mc_se > 0.0:
            variance_reduction_ratio = (std_mc_se / mc_se) ** 2
    else:
        s_terminal, payoffs = simulate_terminal(
            S0, K, T, r, sigma, n_paths, seed, option_type=opt
        )
        mc_price = discount * float(payoffs.mean())
        mc_se = discount * float(payoffs.std(ddof=1)) / sqrt(len(payoffs))

    greeks = black_scholes_greeks(S0, K, T, r, sigma, option_type=opt)
    bs_price = greeks["price"]
    error = abs(mc_price - bs_price)

    # Companion option on the exact same simulated terminal prices -> Put-Call Parity
    companion_type = "put" if opt == "call" else "call"
    companion_bs_price = black_scholes_greeks(
        S0, K, T, r, sigma, option_type=companion_type
    )["price"]
    companion_payoffs = _payoff_from_terminal(s_terminal, K, companion_type)
    companion_mc_price = discount * float(companion_payoffs.mean())

    if opt == "call":
        call_mc, put_mc = mc_price, companion_mc_price
        call_bs, put_bs = bs_price, companion_bs_price
        prob_itm = float((s_terminal > K).mean())
        intrinsic_value = max(S0 - K, 0.0)
    else:
        call_mc, put_mc = companion_mc_price, mc_price
        call_bs, put_bs = companion_bs_price, bs_price
        prob_itm = float((s_terminal < K).mean())
        intrinsic_value = max(K - S0, 0.0)

    # Parity SE: D_i = discounted (call payoff - put payoff) per path.
    # Antithetic paths are stored [z, -z] halves, so independent units are
    # pair means, not individual paths.
    parity_diffs = discount * (
        _payoff_from_terminal(s_terminal, K, "call")
        - _payoff_from_terminal(s_terminal, K, "put")
    )
    if antithetic and len(parity_diffs) >= 4:
        half = len(parity_diffs) // 2
        parity_units = 0.5 * (parity_diffs[:half] + parity_diffs[half : 2 * half])
    else:
        parity_units = parity_diffs
    parity_se = (
        float(parity_units.std(ddof=1)) / sqrt(len(parity_units))
        if len(parity_units) > 1
        else 0.0
    )
    parity_n_eff = int(len(parity_units))

    parity_mc_lhs = call_mc - put_mc
    parity_bs_lhs = call_bs - put_bs
    parity_rhs = S0 - K * discount
    parity_mc_gap = abs(parity_mc_lhs - parity_rhs)
    elapsed_ms = (perf_counter() - t0) * 1000.0

    return {
        "option_type": opt,
        "antithetic": bool(antithetic),
        "n_paths_used": int(len(s_terminal)),
        "s_terminal": s_terminal,
        "payoffs": payoffs,
        "pair_payoffs": pair_payoffs,
        "std_payoffs": std_payoffs,
        "mc_price": mc_price,
        "mc_se": mc_se,
        "bs_price": bs_price,
        "delta": greeks["delta"],
        "gamma": greeks["gamma"],
        "vega": greeks["vega"],
        "theta": greeks["theta"],
        "theta_daily": greeks["theta_daily"],
        "rho": greeks["rho"],
        "error": error,
        "error_in_se": error / mc_se if mc_se > 0 else None,
        "ci_low": mc_price - 1.96 * mc_se,
        "ci_high": mc_price + 1.96 * mc_se,
        "prob_itm": prob_itm,
        "mean_payoff": float(payoffs.mean()),
        "intrinsic_value": intrinsic_value,
        "time_value": bs_price - intrinsic_value,
        "std_mc_price": std_mc_price,
        "std_mc_se": std_mc_se,
        "variance_reduction_ratio": variance_reduction_ratio,
        "companion_type": companion_type,
        "companion_bs_price": companion_bs_price,
        "companion_mc_price": companion_mc_price,
        "parity_mc_lhs": parity_mc_lhs,
        "parity_bs_lhs": parity_bs_lhs,
        "parity_rhs": parity_rhs,
        "parity_mc_gap": parity_mc_gap,
        "parity_se": parity_se,
        "parity_n_eff": parity_n_eff,
        "elapsed_ms": elapsed_ms,
    }


def implied_volatility(
    market_price: float,
    S0: float,
    K: float,
    T: float,
    r: float,
    option_type: str = "call",
    tol: float = 1e-7,
    max_iter: int = 100,
) -> float:
    """Solve for Black-Scholes implied volatility using safeguarded Newton-Raphson.

    Raises ValueError if market_price violates European no-arbitrage bounds.
    """
    opt = _validate_inputs(S0, K, T, r, 0.20, option_type)
    if not isfinite(market_price) or market_price <= 0.0:
        raise ValueError("market_price must be finite and > 0")
    if not isfinite(tol) or tol <= 0.0:
        raise ValueError(f"tol must be finite and > 0, got {tol}")
    if isinstance(max_iter, bool) or not isinstance(max_iter, (int, np.integer)) or max_iter < 1:
        raise ValueError(f"max_iter must be an integer >= 1, got {max_iter!r}")

    discount = exp(-r * T)
    if opt == "call":
        lower = max(S0 - K * discount, 0.0)
        upper = S0
    else:
        lower = max(K * discount - S0, 0.0)
        upper = K * discount

    if market_price <= lower + 1e-12 or market_price >= upper - 1e-12:
        raise ValueError(
            f"market_price={market_price:.4f} is outside European no-arbitrage "
            f"bounds ({lower:.4f}, {upper:.4f}) for {opt}."
        )

    # Dynamic upper-bracket expansion to max_vol = 100.0 (R4): never silently
    # cap at 500% (S=K=100, T=1/365, r=0, price=12 -> 576.85%).
    low, high = 1e-6, 5.0
    while black_scholes_greeks(S0, K, T, r, high, opt)["price"] < market_price:
        if high >= 100.0:
            raise ValueError("Implied volatility exceeds 10000%; check inputs.")
        low = high
        high = min(high * 2.0, 100.0)

    # Brenner-Subrahmanyam / Manaster-Koehler initial guess clamped inside bracket
    guess = sqrt(2.0 * abs(log(S0 / (K * discount))) / T)
    sigma = min(max(guess, 0.05), min(1.5, high * 0.5))
    if not low < sigma < high:  # bracket was expanded past the usual guess
        sigma = 0.5 * (low + high)

    for _ in range(max_iter):
        g = black_scholes_greeks(S0, K, T, r, sigma, opt)
        diff = g["price"] - market_price
        if abs(diff) < tol:
            return sigma
        if diff > 0.0:
            high = sigma
        else:
            low = sigma

        vega = g["vega"]
        if vega > 1e-10:
            candidate = sigma - diff / vega
        else:
            candidate = -1.0

        if low < candidate < high:
            sigma = candidate
        else:
            sigma = 0.5 * (low + high)

        if high - low < tol:
            # Mandatory pricing-residual verification before returning (R4).
            mid = 0.5 * (low + high)
            residual = abs(
                black_scholes_greeks(S0, K, T, r, mid, opt)["price"] - market_price
            )
            if residual <= max(tol * 100.0, 1e-5):
                return mid
            sigma = mid

    raise ValueError(
        f"implied volatility did not converge within {max_iter} iterations "
        f"(bracket [{low:.6f}, {high:.6f}], tol={tol}); raise max_iter or widen tol"
    )


def build_pricing_handoff(
    res: dict[str, Any],
    S0: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    n_paths: int,
    seed: int,
) -> dict[str, Any]:
    """Return a clean JSON-serializable Agent-to-Agent handoff payload.

    This structured message is what the Pricing Agent hands to the Tutor Agent
    and Chart Agent (and defines the schema for a future Fetch.ai uAgent wrapper).
    """
    return {
        "schema": "monte-carlo-lab/pricing-handoff/v1",
        "agent": "pricing-agent",
        "inputs": {
            "option_type": res["option_type"],
            "S0": S0,
            "K": K,
            "T": T,
            "r": r,
            "sigma": sigma,
            "n_paths": int(n_paths),
            "seed": int(seed),
            "antithetic": res["antithetic"],
        },
        "outputs": {
            "mc_price": round(res["mc_price"], 6),
            "mc_se": round(res["mc_se"], 6),
            "ci_95": [round(res["ci_low"], 6), round(res["ci_high"], 6)],
            "bs_price": round(res["bs_price"], 6),
            "gap_abs": round(res["error"], 6),
            "gap_in_se": (
                round(res["error_in_se"], 3) if res["error_in_se"] is not None else None
            ),
            "z_score": (
                round(res["error_in_se"], 3) if res["error_in_se"] is not None else None
            ),
            "z_estimable": res["error_in_se"] is not None,
            "prob_itm": round(res["prob_itm"], 4),
            "greeks": {
                "delta": round(res["delta"], 5),
                "gamma": round(res["gamma"], 6),
                "vega_per_1pct": round(res["vega"] / 100.0, 5),
                "theta_per_day": round(res["theta_daily"], 5),
                "rho_per_1pct": round(res["rho"] / 100.0, 5),
            },
            "put_call_parity": {
                "mc_c_minus_p": round(res["parity_mc_lhs"], 6),
                "theoretical_s0_minus_pv_k": round(res["parity_rhs"], 6),
                "mc_parity_gap": round(res["parity_mc_gap"], 6),
            },
            "variance_reduction_ratio": (
                round(res["variance_reduction_ratio"], 2)
                if res["variance_reduction_ratio"] is not None
                else None
            ),
        },
        "diagnostics": {
            "ci_contains_bs": bool(res["ci_low"] <= res["bs_price"] <= res["ci_high"]),
            "elapsed_ms": round(res["elapsed_ms"], 2),
        },
    }
