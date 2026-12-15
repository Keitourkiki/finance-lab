# Finance Lab

A collection of interactive, self-verifying finance learning labs built with
Streamlit. Every number in every lab is checked against a closed-form or
reference value, with the error shown on screen.

## Labs

| Lab | What it teaches | Verification |
|---|---|---|
| **Monte Carlo Pricing** | European option pricing by GBM simulation, Greeks, convergence | Monte Carlo vs Black–Scholes (10.4205 vs 10.4506, seed 42, 100k paths); put–call parity |
| **Greeks Sensitivity** | Delta, Gamma, Vega, Theta, Rho vs spot and time; higher-order sensitivities | Analytic Greeks vs central finite differences (relative errors ~1e-8–1e-10); Hull textbook benchmark |
| **Portfolio Risk** | 2–4 asset portfolios, Monte Carlo paths, VaR / Expected Shortfall, risk contributions | Simulated volatility vs analytic $w^\top\Sigma w$; Euler risk-contribution identity; diversification benchmarks |
| **Bond Pricing & Yield** | Bond price ↔ YTM (bisection), duration & convexity, yield curve | Price → yield → price round-trip error ~1e-11; annuity vs cash-flow DCF; textbook benchmarks |
| **Implied Volatility** | IV from market prices (bisection vs Newton–Raphson), volatility smile | Price → IV → price round-trip; both solvers agree; recovers σ = 20% from the 10.4506 benchmark price |
| **Binomial Tree** | Cox–Ross–Rubinstein trees, European & American exercise | Tree price converges to Black–Scholes; American put premium ≥ 0; put–call parity on the tree |
| **Yield Curve Fitting** | Nelson–Siegel least-squares fit, forward curve, discount factors | Noiseless parameter recovery to ~1e-14; refit residuals; discount-factor monotonicity |
| **Option Strategies** | Multi-leg strategies, payoff & value charts, combined Greeks, breakevens | Expiry payoff vs analytic piecewise-linear payoff; strategy value vs sum of leg Black–Scholes prices |
| **Efficient Frontier** | Markowitz optimization, minimum-variance & tangency portfolios, capital allocation line | Analytic frontier vs KKT solution (~1e-16); two-asset closed form; weights sum to 1 |
| **Finite Difference PDE** | Black–Scholes PDE by explicit & Crank–Nicolson schemes, price surfaces | PDE price vs closed form with 2nd-order grid convergence; American put ≥ European put |
| **Exotic Options** | Asian & barrier options by Monte Carlo, control variates, Brownian-bridge correction | Geometric Asian MC vs Kemna–Vorst closed form within standard error; barrier → vanilla as barrier → ∞ |
| **Interest Rate Swaps** | Swap valuation from a bootstrapped curve, par rate, DV01, FRAs | Par swap NPV = 0; floating leg = 1 − DF(Tₙ) identity; DV01 vs bump repricing |
| **Merton Credit Risk** | Structural credit model, calibration from equity value/volatility, credit spreads | Calibrated parameters reproduce input equity value/volatility (~1e-12); equity + debt = asset value |
| **Heston Stochastic Volatility** | Semi-analytic (Lewis & Gil-Pelaez) and Monte Carlo pricing, IV smile, Feller condition | Lewis vs Gil-Pelaez agree to ~2e-9; both → Black–Scholes as vol-of-vol → 0; MC within standard error |
| **Black-Litterman** | Equilibrium implied returns, absolute/relative views, posterior weights | Implied returns reproduce market weights (~1e-16); posterior → prior at zero confidence, → view at full confidence |
| **Longstaff-Schwartz** | American puts by least-squares Monte Carlo, exercise-boundary visualization | LSM vs 2,000-step binomial tree within standard error (4.481 vs 4.487 on the LS2001 benchmark); LSM ≥ European |

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

Or install the package (adds the `mc-lab` command and the optional UI extras):

```bash
pip install -e ".[ui]"
streamlit run app.py
```

Then pick a lab from the sidebar. All labs are bilingual (English / 中文),
seed-fixed for reproducibility, and need no API keys.

## Headless CLI

The Monte Carlo pricing engine (and its implied-volatility solver) runs from a
terminal without Streamlit, so you can script it or pipe JSON into other tools:

```bash
# Reproduce the published ATM benchmark (MC 10.4205 vs Black-Scholes 10.4506)
python -m mc_lab price --spot 100 --strike 100 --maturity 1 --vol 0.20

# Put with antithetic variates, machine-readable handoff payload
python -m mc_lab price --type put --strike 130 --maturity 0.5 \
    --rate 0.04 --vol 0.35 --spot 100 --antithetic --json

# Recover implied volatility from an observed price
python -m mc_lab iv --price 10.4506 --spot 100 --strike 100 --maturity 1

# List the guided classroom presets
python -m mc_lab presets --json
```

`--rate` and `--vol` are decimals (`0.05` = 5%, `0.20` = 20%). Invalid inputs
print a single `error: ...` line on stderr and exit with status 2. After
`pip install -e .`, the same commands work as `mc-lab price ...`.

## Tests

```bash
python -m pytest tests/
```

The test suite checks each lab's core formulas against independent reference
values (Black–Scholes prices and Greeks, the analytic portfolio variance
formula, textbook bond prices, and YTM round-trips). The `mc_lab` package also
has its own unit tests for the pricing engine, CLI, tutor, bilingual catalog,
and chart helpers. Linting: `ruff check mc_lab tests`.

## License

MIT
