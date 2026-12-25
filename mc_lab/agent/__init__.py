"""Bilingual option-pricing agent merged from Monte Carlo Lab.

``core`` is the pure-stdlib pricing/tutoring engine (unit-tested);
``hosted`` is the single-file Fetch.ai Agentverse / ASI:One variant,
pasteable into the Agentverse editor (requires the optional ``uagents``
package only when actually hosted).
"""

from mc_lab.agent.core import (
    OptionParams,
    SessionStore,
    black_scholes,
    detect_language,
    implied_vol,
    monte_carlo,
    parse_request,
    price_report,
    price_with_state,
    solve_implied_volatility,
    tutor_note,
)

__all__ = [
    "OptionParams",
    "SessionStore",
    "black_scholes",
    "detect_language",
    "implied_vol",
    "monte_carlo",
    "parse_request",
    "price_report",
    "price_with_state",
    "solve_implied_volatility",
    "tutor_note",
]
