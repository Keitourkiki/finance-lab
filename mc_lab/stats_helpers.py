"""Canonical standard-normal and Black-Scholes reference helpers (stdlib-first).

Designed as a shared replacement for duplicated scalar and array normal
PDF/CDF/SF/PPF and Black-Scholes helpers across Finance Lab pages.

- All scalar functions (``norm_pdf``, ``norm_cdf``, ``norm_sf``, ``norm_ppf``,
  ``bs_d1_d2``, ``bs_price``, ``bs_call_price``, ``bs_put_price``,
  ``bs_greeks``) rely strictly on the Python standard library (``math.erf``,
  ``math.erfc``, ``math.exp``, ``statistics.NormalDist``) with zero required
  third-party dependencies.
- ``norm_sf`` uses ``0.5 * math.erfc(x / sqrt(2))`` directly to preserve full
  right-tail accuracy without catastrophic cancellation in ``1 - norm_cdf(x)``.
- ``norm_ppf`` uses Python's stdlib Wichura AS241 implementation
  (``statistics.NormalDist().inv_cdf``) for full IEEE 754 float64 precision
  (matching Acklam to ``<= 1e-8`` and SciPy ``norm.ppf`` to ``<= 3e-15``) with
  standard endpoint semantics ``0.0 -> -inf``, ``1.0 -> +inf``, ``nan -> nan``.
- Array variants (``norm_pdf_array``, ``norm_cdf_array``, ``norm_sf_array``,
  ``norm_ppf_array``) use NumPy when available (returning shape-preserving
  ``np.ndarray`` of ``float64``) and degrade cleanly to nested Python
  ``list[float]`` when NumPy is absent.

Reference benchmark (``S=100, K=100, T=1.0, r=0.05, sigma=0.20, q=0.0``):
- European Call price: ``10.4506`` (``10.450583572185565``)
- Call Delta: ``0.6368`` (``0.6368306511756191``)
- Gamma: ``0.0188`` (``0.018762017345846895``)
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from statistics import NormalDist
from typing import Any

try:
    import numpy as np
except ModuleNotFoundError:  # Keeps mc_lab.stats_helpers stdlib-only at import time
    np = None  # type: ignore[assignment]

_SQRT_2 = math.sqrt(2.0)
_INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)
_STD_NORMAL = NormalDist(0.0, 1.0)


@dataclass(frozen=True)
class BSGreeks:
    """Analytic Black-Scholes price and first/second-order Greeks.

    Units follow standard continuous-time partial derivatives:
    - ``delta``: dV / dS
    - ``gamma``: d²V / dS²
    - ``vega``:  dV / d(sigma) (per 1.00 volatility unit; divide by 100 for 1% vol)
    - ``theta``: -dV / dT (per year; divide by 365 for calendar-day decay)
    - ``rho``:   dV / dr (per 1.00 rate unit; divide by 100 for 1% rate)
    """

    price: float
    delta: float
    gamma: float
    vega: float
    theta: float
    rho: float


def norm_pdf(x: float) -> float:
    """Standard normal probability density function ``phi(x)`` (scalar float)."""
    xf = float(x)
    return _INV_SQRT_2PI * math.exp(-0.5 * xf * xf)


def norm_cdf(x: float) -> float:
    """Standard normal cumulative distribution function ``Phi(x)`` via ``math.erf``."""
    return 0.5 * (1.0 + math.erf(float(x) / _SQRT_2))


def norm_sf(x: float) -> float:
    """Standard normal survival function ``1 - Phi(x) = 0.5 * erfc(x / sqrt(2))``.

    Uses ``math.erfc`` directly so deep right-tail probabilities (e.g. ``x > 8``)
    avoid catastrophic cancellation and remain accurate down to ``~1e-308``.
    """
    return 0.5 * math.erfc(float(x) / _SQRT_2)


def norm_ppf(p: float) -> float:
    """Standard normal inverse CDF (quantile function) ``Phi^{-1}(p)``.

    Uses Python stdlib ``statistics.NormalDist().inv_cdf`` (Wichura AS241) for
    full float64 precision across ``(0, 1)``, returning ``-inf`` at ``0.0``,
    ``+inf`` at ``1.0``, and ``nan`` for ``nan``. Raises ``ValueError`` for
    probabilities outside ``[0, 1]``.
    """
    pf = float(p)
    if math.isnan(pf):
        return math.nan
    if pf == 0.0:
        return -math.inf
    if pf == 1.0:
        return math.inf
    if pf < 0.0 or pf > 1.0:
        raise ValueError(f"p must be in [0, 1] (got {pf!r}).")
    return _STD_NORMAL.inv_cdf(pf)


def _map_nested_stdlib(fn: Callable[[float], float], x: Any) -> Any:
    """Apply scalar ``fn`` over nested sequences when NumPy is unavailable."""
    if isinstance(x, (list, tuple)):
        return [_map_nested_stdlib(fn, item) for item in x]
    if isinstance(x, Iterable) and not isinstance(x, (str, bytes)):
        return [fn(float(item)) for item in x]
    return fn(float(x))


def norm_pdf_array(x: Any) -> Any:
    """Element-wise standard normal PDF preserving input shape.

    Returns a ``float64`` :class:`numpy.ndarray` when NumPy is installed, or a
    nested Python ``list[float]`` in a pure-stdlib environment.
    """
    if np is None:
        return _map_nested_stdlib(norm_pdf, x)
    arr = np.asarray(x, dtype=float)
    return _INV_SQRT_2PI * np.exp(-0.5 * arr * arr)


def norm_cdf_array(x: Any) -> Any:
    """Element-wise standard normal CDF via ``math.erf``, preserving input shape.

    Uses the exact same ``0.5 * (1.0 + math.erf(v / sqrt(2)))`` formula as
    :func:`norm_cdf` so scalar and array values agree bit-for-bit without
    requiring SciPy. Returns a ``float64`` :class:`numpy.ndarray` when NumPy
    is installed, or a nested Python ``list[float]`` in a pure-stdlib
    environment.
    """
    if np is None:
        return _map_nested_stdlib(norm_cdf, x)
    arr = np.asarray(x, dtype=float)
    if arr.size == 0:
        return np.empty(arr.shape, dtype=float)
    erf = math.erf
    sqrt2 = _SQRT_2
    out = np.fromiter(
        (0.5 * (1.0 + erf(v / sqrt2)) for v in arr.ravel().tolist()),
        dtype=float,
        count=arr.size,
    )
    return out.reshape(arr.shape)


def norm_sf_array(x: Any) -> Any:
    """Element-wise standard normal survival function via ``math.erfc``.

    Matches :func:`norm_sf` bit-for-bit while preserving input shape. Returns a
    ``float64`` :class:`numpy.ndarray` when NumPy is installed, or a nested
    Python ``list[float]`` in a pure-stdlib environment.
    """
    if np is None:
        return _map_nested_stdlib(norm_sf, x)
    arr = np.asarray(x, dtype=float)
    if arr.size == 0:
        return np.empty(arr.shape, dtype=float)
    erfc = math.erfc
    sqrt2 = _SQRT_2
    out = np.fromiter(
        (0.5 * erfc(v / sqrt2) for v in arr.ravel().tolist()),
        dtype=float,
        count=arr.size,
    )
    return out.reshape(arr.shape)


def norm_ppf_array(p: Any) -> Any:
    """Element-wise standard normal inverse CDF preserving input shape.

    Matches :func:`norm_ppf` bit-for-bit (including ``0.0 -> -inf``,
    ``1.0 -> +inf``, ``nan -> nan``, and ``ValueError`` outside ``[0, 1]``).
    Returns a ``float64`` :class:`numpy.ndarray` when NumPy is installed, or a
    nested Python ``list[float]`` in a pure-stdlib environment.
    """
    if np is None:
        return _map_nested_stdlib(norm_ppf, p)
    arr = np.asarray(p, dtype=float)
    if arr.size == 0:
        return np.empty(arr.shape, dtype=float)
    out = np.fromiter(
        (norm_ppf(v) for v in arr.ravel().tolist()),
        dtype=float,
        count=arr.size,
    )
    return out.reshape(arr.shape)


def _check_option_type(option_type: str) -> str:
    opt = option_type.strip().lower()
    if opt not in {"call", "put"}:
        raise ValueError(f"option_type must be 'call' or 'put' (got {option_type!r}).")
    return opt


def _check_bs_domain(
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    sigma: float,
    dividend_yield: float,
) -> tuple[float, float, float, float, float, float]:
    s = float(spot)
    k = float(strike)
    t = float(maturity)
    r = float(rate)
    vol = float(sigma)
    q = float(dividend_yield)
    if not all(math.isfinite(v) for v in (s, k, t, r, vol, q)):
        raise ValueError("All Black-Scholes parameters must be finite numbers.")
    if s <= 0.0:
        raise ValueError(f"spot must be > 0 (got {s:g}).")
    if k <= 0.0:
        raise ValueError(f"strike must be > 0 (got {k:g}).")
    if t < 0.0:
        raise ValueError(f"maturity must be >= 0 (got {t:g}).")
    if vol < 0.0:
        raise ValueError(f"sigma must be >= 0 (got {vol:g}).")
    return s, k, t, r, vol, q


def bs_d1_d2(
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    sigma: float,
    dividend_yield: float = 0.0,
) -> tuple[float, float]:
    """Compute Black-Scholes ``(d1, d2)`` for ``maturity > 0`` and ``sigma > 0``."""
    s, k, t, r, vol, q = _check_bs_domain(spot, strike, maturity, rate, sigma, dividend_yield)
    if t <= 0.0:
        raise ValueError("maturity must be > 0 to compute d1 and d2.")
    if vol <= 0.0:
        raise ValueError("sigma must be > 0 to compute d1 and d2.")
    sqrt_t = math.sqrt(t)
    vol_sqrt_t = vol * sqrt_t
    d1 = (math.log(s / k) + (r - q + 0.5 * vol * vol) * t) / vol_sqrt_t
    d2 = d1 - vol_sqrt_t
    return d1, d2


def bs_price(
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    sigma: float,
    option_type: str = "call",
    dividend_yield: float = 0.0,
) -> float:
    """Closed-form Black-Scholes-Merton price for a European call or put."""
    opt = _check_option_type(option_type)
    s, k, t, r, vol, q = _check_bs_domain(spot, strike, maturity, rate, sigma, dividend_yield)

    if t == 0.0:
        return max(s - k, 0.0) if opt == "call" else max(k - s, 0.0)

    disc_q = math.exp(-q * t)
    disc_r = math.exp(-r * t)

    if vol == 0.0:
        fwd_diff = s * disc_q - k * disc_r
        return max(fwd_diff, 0.0) if opt == "call" else max(-fwd_diff, 0.0)

    # Phi(x) = SF(-x). Direct erfc evaluation retains both probabilities
    # when erf would round to -1 for a deeply out-of-the-money option.
    d1, d2 = bs_d1_d2(s, k, t, r, vol, q)
    if opt == "call":
        return s * disc_q * norm_sf(-d1) - k * disc_r * norm_sf(-d2)
    return k * disc_r * norm_sf(d2) - s * disc_q * norm_sf(d1)


def bs_call_price(
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    sigma: float,
    dividend_yield: float = 0.0,
) -> float:
    """Convenience wrapper for a European call price."""
    return bs_price(spot, strike, maturity, rate, sigma, "call", dividend_yield)


def bs_put_price(
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    sigma: float,
    dividend_yield: float = 0.0,
) -> float:
    """Convenience wrapper for a European put price."""
    return bs_price(spot, strike, maturity, rate, sigma, "put", dividend_yield)


def bs_greeks(
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    sigma: float,
    option_type: str = "call",
    dividend_yield: float = 0.0,
) -> BSGreeks:
    """Compute closed-form Black-Scholes price and Greeks (Delta, Gamma, Vega, Theta, Rho)."""
    opt = _check_option_type(option_type)
    s, k, t, r, vol, q = _check_bs_domain(spot, strike, maturity, rate, sigma, dividend_yield)

    if t == 0.0 or vol == 0.0:
        price = bs_price(s, k, t, r, vol, opt, q)
        disc_q = math.exp(-q * t)
        disc_r = math.exp(-r * t)
        itm = (s * disc_q > k * disc_r) if opt == "call" else (k * disc_r > s * disc_q)
        if opt == "call":
            delta = disc_q if itm else 0.0
            rho = k * t * disc_r if itm else 0.0
        else:
            delta = -disc_q if itm else 0.0
            rho = -k * t * disc_r if itm else 0.0
        return BSGreeks(price=price, delta=delta, gamma=0.0, vega=0.0, theta=0.0, rho=rho)

    sqrt_t = math.sqrt(t)
    disc_q = math.exp(-q * t)
    disc_r = math.exp(-r * t)
    d1, d2 = bs_d1_d2(s, k, t, r, vol, q)

    pdf_d1 = norm_pdf(d1)

    gamma = disc_q * pdf_d1 / (s * vol * sqrt_t)
    vega = s * disc_q * pdf_d1 * sqrt_t
    common_theta = -(s * disc_q * pdf_d1 * vol) / (2.0 * sqrt_t)

    if opt == "call":
        cdf_d1 = norm_sf(-d1)
        cdf_d2 = norm_sf(-d2)
        price = s * disc_q * cdf_d1 - k * disc_r * cdf_d2
        delta = disc_q * cdf_d1
        theta = common_theta - r * k * disc_r * cdf_d2 + q * s * disc_q * cdf_d1
        rho = k * t * disc_r * cdf_d2
    else:
        cdf_neg_d1 = norm_sf(d1)
        cdf_neg_d2 = norm_sf(d2)
        price = k * disc_r * cdf_neg_d2 - s * disc_q * cdf_neg_d1
        delta = -disc_q * cdf_neg_d1
        theta = common_theta + r * k * disc_r * cdf_neg_d2 - q * s * disc_q * cdf_neg_d1
        rho = -k * t * disc_r * cdf_neg_d2

    return BSGreeks(
        price=price,
        delta=delta,
        gamma=gamma,
        vega=vega,
        theta=theta,
        rho=rho,
    )
