# Finance Lab

> **Status: no longer maintained.** This project was thrown together casually
> as a learning exercise and has no practical value. It is not financial
> advice, not a trading or valuation tool, and should not be used for any
> real decision. The code stays up as-is; no fixes or updates are planned.
>
> **状态：已停止维护。** 这个项目只是随便做着玩的学习练习，没有任何实际
> 价值：不是投资建议，不是交易或估值工具，不要用于任何真实决策。代码
> 就这样留着，不再修复或更新。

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
| **Short-Rate Models** | Vasicek & CIR bond prices, yield curves, bond options | MC bond price vs analytic (Vasicek diff ~4e-6); CIR paths stay non-negative; long-run yield asymptote |
| **GARCH Volatility** | GARCH(1,1) simulation, NumPy MLE (grid + Nelder–Mead), forecast term structure | Estimates recover true parameters (α 0.0801 vs 0.08); log-likelihood at estimates ≥ at true parameters; forecast → unconditional variance |
| **Risk-Neutral Density** | SABR smile, SVI smoothing, Breeden–Litzenberger density, tail probabilities | Density integrates to 1 (0.9986 on the test grid); density mean ≈ forward; repricing reproduces input calls |
| **Merton Jump-Diffusion** | Poisson-series and Monte Carlo pricing, IV smile | Series → Black–Scholes as λ → 0 (exact); series vs MC within standard error (13.358 vs 13.334 ± 0.068) |
| **Gaussian Copula CDO** | One-factor copula tranche expected losses, implied correlation | Tranche ELs sum to portfolio EL (PD × LGD); MC vs semi-analytic agree; senior EL ↑ / equity EL ↓ with correlation |
| **Variance Swaps** | Log-contract replication, BS/Heston Monte Carlo, vol-swap convexity adjustment | Flat-vol replication strike = σ² to ~1e-8; MC realized variance matches strike; smile convexity raises the strike |
| **SABR Model** | Hagan approximation, least-squares smile calibration, SABR Monte Carlo | Calibration recovers true (α, ρ, ν) to ~1e-17 RMSE on synthetic smile; Hagan ATM matches analytic ATM vol |
| **Kelly Criterion** | Binary/normal/multi-asset Kelly, growth curves, wealth simulation | f\* = p − q/b exactly (analytic = numeric); normal Kelly = (μ−rf)/σ²; g(full) > g(half) > 0 |
| **Pairs Trading** | Cointegrated-pair simulation, OLS hedge ratio, ADF test, z-score backtest | Hedge ratio within 3 SE of truth; ADF t = −5.21 rejects unit root; balance-sheet & flow accounting errors < 1e-6 |
| **Real Options** | Deferral/expansion/abandonment lattices, investment triggers | Perpetual trigger matches Dixit–Pindyck closed form exactly (385.08); finite-horizon trigger below it; option value ≥ NPV |
| **Futures Hedging** | Min-variance hedge ratio, basis risk, causal rolling hedge, cross-hedge | ĥ = 0.629 vs true 0.640 (within SE); hedged-variance identity exact (~1e-19); effectiveness = R² |
| **Portfolio Insurance** | Protective put vs CPPI, gap risk, insurance cost sweeps | CPPI terminal wealth ≥ floor on GBM paths (min 90.79 vs floor 90); multiplier identity exact |
| **Convertible Bonds** | Tsiveriotis–Fernandes tree, bond floor/conversion value, call & put features | Price → bond floor as S → 0 (exact); price > conversion value deep ITM; price ≥ max(floor, conversion) |
| **CDS Hazard Rate** | Piecewise hazard bootstrap, off-market CDS & upfronts, CS01 | Bootstrapped curve reprices all input par spreads (max err ~1e-16); survival curve monotone decreasing |
| **Interest Rate Caps & Floors** | Nelson–Siegel forwards, Black caplets, flat-vol calibration, vol hump | Cap–floor parity error ~1e-18; calibrated flat vol recovers 20% target; MC cross-check |
| **Factor Attribution** | Synthetic FF3, OLS alpha/beta recovery, R² decomposition, attribution | Betas recover truth (1.149/0.508/−0.313 vs 1.1/0.5/−0.3); orthogonality error ~1e-18 |
| **Regime Switching** | Two-state Markov-switching EM, smoothed probabilities, classification | Transition diagonals recover 0.95/0.98; state classification accuracy 95.5%; LL at estimates ≥ LL at truth |
| **Extreme Value Theory** | Student-t simulation, POT-GPD MLE, EVT VaR/ES | ξ̂ within ~1.3 SE of 1/ν; EVT VaR within 3% of analytic t VaR; ES > VaR |
| **VaR Backtesting** | Historical/parametric/filtered VaR, Kupiec & Christoffersen LR tests, Basel zones | Kupiec LR matches hand computation exactly (12.9555); Basel 250d boundaries (4, 10) |
| **Optimal Execution** | Almgren–Chriss sinh trajectory, QP cross-check, efficient frontier, MC costs | Sinh vs QP holdings agree to 2e-9; optimal objective below TWAP; shares sold exact |
| **Hull–White** | NS-curve calibration, closed-form bonds, Jamshidian swaptions, MC check | Curve repricing error 0; Jamshidian vs MC within 0.6 SE |
| **PCA Yield Curve** | Three-factor yield simulation, NumPy PCA, PC hedging | Loading correlations > 0.9998; eigenvalue sum = trace; hedge cuts variance 98.9% |
| **Portfolio Credit Risk** | CreditMetrics migration, one-factor Gaussian copula, VaR/ES | EL additivity exact; rho=0 recovers independent sd; VaR monotone in rho |
| **Merton Portfolio Choice** | CRRA optimal weight/consumption, CE growth vs naive policies | pi* and kappa* match closed forms; CE growth maximized at pi* |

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
