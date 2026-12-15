"""Monte Carlo Lab — core package for option pricing, tutoring, and charts."""

__version__ = "0.3.0"

from mc_lab.pricing import (
    black_scholes_call,
    black_scholes_greeks,
    black_scholes_put,
    build_pricing_handoff,
    implied_volatility,
    norm_cdf,
    norm_pdf,
    price_option,
    simulate_paths_full,
    simulate_terminal,
    simulate_terminal_antithetic,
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
