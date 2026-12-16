"""Finance Lab — a collection of interactive, self-verifying finance learning labs.

Run locally:
  pip install -r requirements.txt
  streamlit run app.py
"""

import streamlit as st

st.set_page_config(page_title="Finance Lab", page_icon="🧪", layout="wide")

st.title("🧪 Finance Lab")
st.markdown(
    """
Interactive finance learning labs where **every number is verified against a
closed-form or reference value** — Monte Carlo vs Black–Scholes, analytic vs
finite-difference Greeks, simulated vs analytic portfolio volatility, and
price → yield → price round-trips.

Use the sidebar to open a lab:

1. **Monte Carlo Pricing** — option pricing by simulation, with Greeks,
   convergence charts, and a bilingual tutor.
2. **Greeks Sensitivity** — how Delta, Gamma, Vega, Theta, and Rho move with
   spot and time, verified against finite differences.
3. **Portfolio Risk** — Monte Carlo portfolio simulation with VaR and
   Expected Shortfall, verified against the analytic variance formula.
4. **Bond Pricing & Yield** — bond prices, YTM by bisection, duration and
   convexity, and a yield-curve tool, verified by round-trip repricing.
5. **Implied Volatility** — recover volatility from a market price by
   bisection and Newton–Raphson, with a volatility-smile chart.
6. **Binomial Tree** — Cox–Ross–Rubinstein pricing for European and American
   options, with convergence to Black–Scholes.
7. **Yield Curve Fitting** — fit a Nelson–Siegel curve by least squares, with
   forward rates, discount factors, and parameter recovery checks.
8. **Option Strategies** — multi-leg strategies (spreads, straddles, iron
   condors) with payoff charts, combined Greeks, and breakevens.
9. **Efficient Frontier** — Markowitz mean–variance optimization with the
   minimum-variance and tangency portfolios.
10. **Finite Difference PDE** — solve the Black–Scholes PDE with explicit and
    Crank–Nicolson schemes, with grid-convergence checks.
11. **Exotic Options** — Asian and barrier options by Monte Carlo with
    control variates and Brownian-bridge crossing corrections.
12. **Interest Rate Swaps** — swap valuation from a bootstrapped curve, par
    rates, DV01, and FRAs.
13. **Merton Credit Risk** — structural credit model with calibration from
    equity value and volatility, distance-to-default, and credit spreads.
14. **Heston Stochastic Volatility** — semi-analytic and Monte Carlo pricing
    under stochastic volatility, with the implied-volatility smile.
15. **Black-Litterman** — equilibrium implied returns and investor views
    blended into posterior expected returns and weights.
16. **Longstaff-Schwartz** — American put pricing by least-squares Monte
    Carlo, benchmarked against a fine binomial tree.
17. **Short-Rate Models** — Vasicek and CIR bond prices, yield curves, and
    bond options, analytic vs Monte Carlo.
18. **GARCH Volatility** — GARCH(1,1) simulation, maximum-likelihood
    estimation, and volatility forecast term structure.
19. **Risk-Neutral Density** — Breeden–Litzenberger density extraction from
    a SABR/SVI-smoothed call smile.
20. **Merton Jump-Diffusion** — series and Monte Carlo pricing under
    jump-diffusion, with the implied-volatility smile.
21. **Gaussian Copula CDO** — tranche expected losses by Monte Carlo and
    semi-analytic integration, with implied correlation.
22. **Variance Swaps** — log-contract replication pricing vs Monte Carlo
    under Black–Scholes and Heston dynamics.
23. **SABR Model** — Hagan implied-volatility approximation, smile
    calibration, and Monte Carlo error check.
24. **Kelly Criterion** — optimal bet sizing, growth-rate curves, and
    wealth-path simulation.
25. **Pairs Trading** — cointegration testing and a z-score backtest with
    transaction costs.
26. **Real Options** — deferral, expansion, and abandonment options on a
    binomial lattice vs the static NPV rule.
27. **Futures Hedging** — minimum-variance hedge ratios, basis risk, and
    rolling out-of-sample evaluation.
28. **Portfolio Insurance** — protective puts vs CPPI, floor protection,
    and gap risk under jumps.
29. **Convertible Bonds** — Tsiveriotis–Fernandes tree pricing with bond
    floor, conversion value, and call/put features.
30. **CDS Hazard Rate** — hazard-curve bootstrapping from par spreads,
    off-market pricing, and CS01.
31. **Interest Rate Caps & Floors** — Black-model caplets, cap–floor
    parity, and flat-vol calibration.
32. **Factor Attribution** — Fama–French three-factor OLS recovery and
    per-period return attribution.
33. **Regime Switching** — two-state Markov-switching returns estimated
    by EM, with smoothed state probabilities.
34. **Extreme Value Theory** — peaks-over-threshold GPD fitting and EVT
    VaR/ES vs analytic Student-t benchmarks.
35. **VaR Backtesting** — Kupiec and Christoffersen tests, Basel
    traffic-light zones, three VaR methods.
36. **Optimal Execution** — Almgren–Chriss liquidation trajectories and
    the execution efficient frontier.
37. **Hull–White** — curve-calibrated short-rate model, Jamshidian
    swaptions vs Monte Carlo.
38. **PCA Yield Curve** — level/slope/curvature factor recovery and
    PC hedging of a bond portfolio.
39. **Portfolio Credit Risk** — CreditMetrics rating migration,
    Gaussian-copula loss distribution, VaR/ES.
40. **Merton Portfolio Choice** — CRRA optimal weight and consumption
    vs naive policies.

All labs are bilingual (English / 中文), seed-fixed for reproducibility, and
run with no API keys.
"""
)

st.info(
    "Each lab shows its own verification panel with reference values and "
    "errors, so you can see exactly how much to trust every number."
)
