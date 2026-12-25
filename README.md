# Finance Lab · 金融实验室

**Live demo / 在线演示**：[keitour-finance-lab.streamlit.app](https://keitour-finance-lab.streamlit.app/)

> **Project Status / 项目状态**：Actively maintained open-source **learning project** featuring **40 interactive bilingual (English / 中文) Streamlit finance labs** plus a headless `mc_lab` CLI. Every simulation uses fixed random seeds for reproducibility and runs completely locally with **no API keys** required.
>
> **Educational Notice / 免责声明**：This repository is intended strictly for quantitative finance education, interactive intuition-building, and reproducible numerical verification. It is **not financial advice**, investment advice, or production trading software.
>
> 本项目仅用于量化金融学习、交互式概念理解与可复现数值验证，**不构成任何金融、投资或交易建议**，亦非生产级交易系统。

## Highlights · 项目特点

* **40 Bilingual Interactive Labs / 40 个中英双语实验**：All 40 labs under `pages/` support English and 中文 presentation with self-contained Streamlit interfaces.
* **Categorized & Searchable Home Catalog / 分类与检索导航**：`app.py` organizes the 40 existing labs into six finance domains with instant search, category filtering, a `#01–#40` numeric index view, and bilingual switching.
* **Bilingual Pricing Agent / 双语定价 Agent**：`mc_lab/agent/` is a pure-standard-library English/中文 option-pricing tutor (merged from Monte Carlo Lab), runnable locally or hosted on Fetch.ai Agentverse / ASI:One; see `DEPLOY.md`.
* **Headless CLI (`mc_lab` / `mc-lab`) / 命令行接口**：Run European option pricing, implied volatility inversion, and preset listings directly from the terminal with JSON output support.
* **Deterministic & Seed-Fixed / 固定种子可复现**：Monte Carlo and stochastic experiments use fixed seeds so every benchmark can be independently verified.
* **Zero API Keys / 零外部密钥**：No external LLM keys, paid market-data tokens, or cloud accounts are needed to run the app, CLI, or test suite.
* **Automated Verification / 自动化测试校验**：Tests cover financial formulas, numerical benchmarks, the bilingual lab pages, and cross-page state persistence.

## 40-Lab Catalog · 40 个实验总览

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
| **Longstaff-Schwartz** | American puts by least-squares Monte Carlo, exercise-boundary visualization | LSM vs 500-step binomial tree within standard error (4.470 vs 4.486 on the LS2001 benchmark); LSM ≥ European |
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

## Local Setup & Usage · 本地安装与运行

### 1. Install dependencies

Standard installation from `requirements.txt`:

```bash
python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows (PowerShell):
# .venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

Optional editable package install (installs the UI extras and registers the `mc-lab` console command):

```bash
pip install -e ".[ui,dev]"
```

### 2. Run the Streamlit app

```bash
streamlit run app.py
```

Open the local URL printed by Streamlit (typically `http://localhost:8501`) to browse all 40 labs by category, `#01–#40` numeric index, or keyword search.

## Headless CLI (`mc_lab`) · 命令行工具

You can invoke the pricing and implied-volatility CLI via `python -m mc_lab` (or `mc-lab` after `pip install -e ".[ui]"`):

```bash
# Price a European call (Monte Carlo vs Black–Scholes)
python -m mc_lab price --spot 100 --strike 100 --maturity 1 --vol 0.20

# Price a European put with antithetic variates and JSON output
python -m mc_lab price --type put --strike 130 --maturity 0.5 --rate 0.04 --vol 0.35 --spot 100 --antithetic --json

# Recover implied volatility from the 10.4506 benchmark call price
python -m mc_lab iv --price 10.4506 --spot 100 --strike 100 --maturity 1

# List built-in presets as JSON
python -m mc_lab presets --json
```

**CLI conventions:**

* Interest rates and volatilities are passed as **decimals** (for example, `0.05` for 5% and `0.20` for 20%).
* For `iv`, `--tol` sets the maximum absolute repricing error in price units. `--max-iter` limits bisection steps after the initial bracket search. JSON reports the actual step count in `iterations` and preserves the full precision of the IV and repriced price.
* When input validation fails or the solver cannot meet the requested tolerance, the CLI prints a single `error: ...` line to `stderr` and exits with status code `2`.

反推隐含波动率时，`--tol` 指定回代价格与市价之差的绝对值上限。`--max-iter` 限制确定搜索区间后的二分次数。JSON 中的 `iterations` 记录实际二分次数，隐含波动率和回代价格保留完整浮点精度。参数校验失败或求解未达到指定精度时，命令返回退出码 `2`。

## Testing & Linting · 测试与代码检查

Run the test groups in separate processes, as in CI. This isolates the page cache in Streamlit 1.50.
与 CI 一致，分进程执行各组测试，以隔离 Streamlit 1.50 的页面缓存。

```bash
python -m pip install -e ".[ui,dev]"
python verify.py
python -m pytest -m "not apptest and not revisit" tests/
python -m pytest -m "apptest and not revisit" tests/
python -m pytest -m "revisit" tests/
ruff check .
```

## Maintenance & Polish Notes · 维护与打磨说明

* **Round 1 Polish (Navigation, Clarity & Consistency)**：
  * Replaced the flat 40-item home listing in `app.py` with a categorized, searchable bilingual catalog using canonical bilingual titles and only Streamlit plus the Python standard library.
  * Updated `README.md` with an honest maintained-learning-project status, an explicit educational / not-financial-advice notice, and complete setup, CLI, test, and lint documentation.
  * Added lightweight catalog and README verification tests (`tests/test_catalog_and_readme.py`).
  * **No financial formulas, lab page files, benchmarks (`10.4205` vs `10.4506`), or dependencies were changed.**

## License · 许可证

This project is licensed under the **MIT License**.