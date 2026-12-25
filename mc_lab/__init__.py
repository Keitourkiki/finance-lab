"""Monte Carlo Lab — core package for option pricing, tutoring, and charts.

Pricing re-exports are loaded lazily (PEP 562) so stdlib-only submodules
such as ``mc_lab.stats_helpers`` import cleanly without NumPy installed.
"""

from typing import Any

__version__ = "0.3.0"

_PRICING_EXPORTS = frozenset(
    {
        "black_scholes_call",
        "black_scholes_greeks",
        "black_scholes_put",
        "build_pricing_handoff",
        "implied_volatility",
        "norm_cdf",
        "norm_pdf",
        "price_option",
        "simulate_paths_full",
        "simulate_terminal",
        "simulate_terminal_antithetic",
    }
)

__all__ = [
    "__version__",
    "norm_cdf",
    "norm_pdf",
    "black_scholes_call",
    "black_scholes_put",
    "black_scholes_greeks",
    "simulate_terminal",
    "simulate_terminal_antithetic",
    "simulate_paths_full",
    "price_option",
    "implied_volatility",
    "build_pricing_handoff",
]


def __getattr__(name: str) -> Any:
    if name in _PRICING_EXPORTS:
        from mc_lab import pricing

        return getattr(pricing, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(__all__)
