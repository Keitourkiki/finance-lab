# Round 3 CDF/PDF Deduplication — Batch 2 Patch Specification (#03, #06, #10, #11, #13, #14, #16, #17)

Exact, mechanical, behavior-preserving migration specification for Batch 2 of the Round 3 standard-normal CDF/PDF deduplication plan.

**Hard invariants:**
- **Zero changes to `mc_lab/stats_helpers.py`:** Scalar (`norm_cdf`, `norm_pdf`) and optional-NumPy array (`norm_cdf_array`, `norm_pdf_array`) variants already landed in Batch 1.
- **Zero formula, seed, tolerance, or benchmark changes:**
  - `#03`: analytic volatility $\sqrt{w^\top \Sigma w}$, Euler risk-contribution identity, diversification benchmarks
  - `#06`: CRR convergence to Black–Scholes (`10.4506`), American put premium $\ge 0$, tree put–call parity
  - `#10`: CN `M=320, N=260` (`err < 0.005`), Explicit `M=160, N=260` (`err < 0.01`), convergence order `~2.0142`, American put $\ge$ European put
  - `#11`: Geometric Asian MC vs Kemna–Vorst closed form within SE, barrier $\to$ vanilla limit
  - `#13`: Merton calibration equity value/vol residual (`~1e-12`), balance-sheet identity $E + D = V$
  - `#14`: Lewis vs Gil-Pelaez (`~2e-9`), small-$\xi$ asymptotic BS-limit check ($\xi \le 0.05$, `err(0) < 1e-6`), MC within SE
  - `#16`: LSM vs 2,000-step binomial tree (`4.481` vs `4.487` LS2001), LSM $\ge$ European put
  - `#17`: Vasicek MC diff `~4e-6`, exact CIR transition (`0.796240`, `<= 3.5 SE`), non-negative CIR paths, long-run yield asymptote
- **Preserve all non-univariate / non-standard helpers locally:** Do **not** remove or rewrite any bivariate normal CDF (`bivnorm_cdf` / `bivariate_norm_cdf` / Owen's T), inverse normal CDF (`norm_ppf` / `norm_inv` / Acklam), or noncentral chi-square CDF (`ncx2_cdf`). Migrate **only** standard univariate normal CDF $\Phi(x)$ and PDF $\phi(x)$.
- **Scope:** Only the 8 Batch 2 pages (`#03`, `#06`, `#10`, `#11`, `#13`, `#14`, `#16`, `#17`) and `tests/test_cdf_pdf_dedup_batch2.py`. No push; no other pages touched.

---

## Pre-Flight Audit Command (Run Before Editing)

Inspect every local normal helper name and call site across the 8 Batch 2 pages:

```bash
rg -n "def _?.*norm|math\.erf|norm_cdf|norm_pdf" \
  pages/3_Portfolio_Risk.py \
  pages/6_Binomial_Tree.py \
  pages/10_Finite_Difference_PDE.py \
  pages/11_Exotic_Options.py \
  pages/13_Merton_Credit_Risk.py \
  pages/14_Heston_Stochastic_Vol.py \
  pages/16_Longstaff_Schwartz.py \
  pages/17_Short_Rate_Models.py
```

---

## Standard Migration Patterns (Choose by Call-Site Signature)

### Pattern A — Pure Scalar Call Sites
Use when every call site in the page passes scalar `float` / `int` / `np.float64`:
```python
from mc_lab.stats_helpers import norm_cdf, norm_pdf  # import only what the page uses
```
Delete the local `def norm_cdf(...)` / `def norm_pdf(...)` (or `_norm_cdf` / `_norm_pdf`, using `as _norm_cdf` if the page calls the underscored name).

### Pattern B — Explicit Array (or Split Scalar/Array) Call Sites
Use when the page has dedicated array helper(s) or all calls pass `np.ndarray`:
```python
from mc_lab.stats_helpers import (
    norm_cdf,        # or norm_cdf as norm_cdf_scalar
    norm_cdf_array,
    norm_pdf,        # if scalar PDF is also used
    norm_pdf_array,
)
```
Delete the local array/scalar univariate normal definitions.

### Pattern C — Polymorphic Scalar + Array Under One Name (Same Pattern as Page `#02`)
Use when a single local `norm_cdf(x)` (or `norm_pdf(x)`) is called with **both** scalars and `np.ndarray` in the same file, to avoid call-site churn:
```python
from mc_lab.stats_helpers import norm_cdf as _norm_cdf_scalar
from mc_lab.stats_helpers import norm_cdf_array


def norm_cdf(x):
    return norm_cdf_array(x) if isinstance(x, np.ndarray) else _norm_cdf_scalar(x)
```
*(Same 2-line delegator for `norm_pdf` if and only if `norm_pdf` is also called polymorphically with both scalars and `np.ndarray`. Note: `isinstance(np.float64(1.0), np.ndarray)` is `False`, so NumPy scalars route cleanly to the fast scalar helper.)*

---

## Per-Page Mechanical Patch Specification

### 1. `#03 Portfolio Risk` (`pages/3_Portfolio_Risk.py`)
- **Expected local helpers:** Standard normal PDF/CDF used for parametric Normal VaR / Expected Shortfall ($\phi(z_\alpha)$) and/or normal density curve overlay on the simulated P&L histogram.
- **Keep local (do NOT migrate):** Any inverse-normal quantile helper (`norm_ppf`, `norm_inv`, Acklam rational approximation) or non-Gaussian ($t$-distribution) helper.
- **Exact patch:**
  1. Check all call sites of local `norm_pdf` / `norm_cdf` (scalar `z_alpha` vs `np.ndarray` histogram $x$-grid).
  2. Apply **Pattern A** (if pure scalar), **Pattern B** (if separate array helper), or **Pattern C** (if one helper serves both scalar `z_alpha` and array $x$-grid).
  3. Delete only the replaced univariate `def norm_pdf` / `def norm_cdf` body (keeping any `norm_ppf` / `norm_inv` untouched).
  4. Remove `import math` only if no other `math.*` call remains in the file.
- **Invariant check:** Analytic volatility $\sqrt{w^\top \Sigma w}$, Euler risk contributions, parametric VaR/ES numbers, and diversification benchmark stay identical.

---

### 2. `#06 Binomial Tree` (`pages/6_Binomial_Tree.py`)
- **Expected local helpers:** Local `norm_cdf` (and `norm_pdf` if present) inside the Black–Scholes closed-form reference pricer used to verify CRR convergence.
- **Exact patch:**
  1. Inspect `norm_cdf` / `norm_pdf` call sites (typically pure scalar inside BS reference).
  2. Apply **Pattern A** (direct import from `mc_lab.stats_helpers`; use **Pattern C** only if a spot-grid array call exists).
  3. Delete the local univariate `norm_cdf` / `norm_pdf` definition(s).
  4. Remove `import math` only if unused elsewhere.
- **Invariant check:** CRR convergence to `10.4506`, American put early-exercise premium $\ge 0$, and tree put–call parity stay identical.

---

### 3. `#10 Finite Difference PDE` (`pages/10_Finite_Difference_PDE.py`)
- **Expected local helpers:** Local `norm_cdf` (and `norm_pdf` if present) inside the closed-form Black–Scholes comparison helper.
- **Exact patch:**
  1. Check whether the closed-form BS helper is called with scalar `S0` only (**Pattern A**) or also with the PDE spot grid `S_grid: np.ndarray` (**Pattern B** or **Pattern C**).
  2. Replace the local univariate normal helper with `mc_lab.stats_helpers` using the matching pattern; delete the old `math.erf` body.
  3. **AST test compatibility guard:** Keep the `from mc_lab.stats_helpers import ...` statement at module top level so `tests/test_pde10_benchmark.py`'s `_load_solve_bs_pde_from_page` continues to load cleanly.
  4. **Do not touch** `solve_bs_pde`, `BENCH_CN_M = 320`, `BENCH_CN_N = 260`, `0.005` / `0.01` tolerances, or the convergence-order grid.
- **Invariant check:** CN call err `~0.001978 < 0.005`, CN put err `< 0.005`, Explicit err `< 0.01`, convergence order `~2.0142`, and `3/3` panel pass in EN/ZH stay identical.

---

### 4. `#11 Exotic Options` (`pages/11_Exotic_Options.py`)
- **Expected local helpers:** Univariate `norm_cdf` (and possibly `norm_pdf`) in the Kemna–Vorst geometric Asian closed-form formula, vanilla Black–Scholes limit, and analytical barrier formulas.
- **Keep local (do NOT migrate):** Any bivariate normal CDF (`bivnorm_cdf` / `bivariate_norm_cdf` / Genz / Drezner–Wesolowsky) if present.
- **Exact patch:**
  1. Inspect call sites of univariate `norm_cdf` / `norm_pdf` (scalar vs barrier/strike sweep arrays).
  2. Apply **Pattern A**, **Pattern B**, or **Pattern C** strictly for standard univariate `norm_cdf` / `norm_pdf`; delete the replaced local univariate definition(s).
  3. Leave any bivariate CDF, Monte Carlo control variate, and Brownian-bridge code untouched.
- **Invariant check:** Geometric Asian MC vs Kemna–Vorst closed form within SE and barrier $\to$ vanilla limit remain bit-for-bit identical.

---

### 5. `#13 Merton Credit Risk` (`pages/13_Merton_Credit_Risk.py`)
- **Expected local helpers:** Univariate `norm_cdf` (and `norm_pdf` if used in Newton Jacobian / sensitivities) for $E = V\Phi(d_1) - D e^{-rT}\Phi(d_2)$, default probability $\Phi(-d_2)$, and $\sigma_E = \frac{V}{E}\Phi(d_1)\sigma_V$.
- **Exact patch:**
  1. Inspect scalar calibration calls vs any array sensitivity curves (leverage / maturity / asset-vol sweeps).
  2. Apply **Pattern A** (if all calls are scalar or inside list comprehensions) or **Pattern C** (if any call passes an `np.ndarray`).
  3. Delete the local univariate `norm_cdf` / `norm_pdf` definition(s).
  4. Keep the calibration loop, tolerances, and Jacobian unchanged (exact `math.erf` equivalence guarantees `~1e-12` calibration residuals are preserved with 0 ULP drift).
- **Invariant check:** Calibrated equity value/volatility residuals (`~1e-12`) and $E + D = V$ balance-sheet identity remain identical.

---

### 6. `#14 Heston Stochastic Volatility` (`pages/14_Heston_Stochastic_Vol.py`)
- **Expected local helpers:** Local univariate `norm_cdf` and `norm_pdf` used in the Black–Scholes limit reference and Black–Scholes Vega inside implied-volatility smile inversion.
- **Exact patch:**
  1. Confirm scalar vs array call sites (IV inversion and BS limit checks are typically pure scalar → **Pattern A**; use **Pattern C** if any array call exists).
  2. Import from `mc_lab.stats_helpers` and delete the local univariate `norm_cdf` / `norm_pdf` definitions.
  3. **Do not touch** Lewis/Gil-Pelaez integration, Heston MC, Feller condition, or the Batch 2 small-$\xi$ monotonicity fix ($\xi \le 0.05$).
- **Invariant check:** Lewis vs Gil-Pelaez (`~2e-9`), `err(xi=1e-4) = 5.59e-05`, `err(xi=0) = 9.48e-10`, IV smile, and all-pass summary panel stay identical.

---

### 7. `#16 Longstaff-Schwartz` (`pages/16_Longstaff_Schwartz.py`)
- **Expected local helpers:** Local univariate `norm_cdf` (and `norm_pdf` if present) for the European Black–Scholes put reference price.
- **Exact patch:**
  1. Confirm scalar vs array call sites (typically pure scalar → **Pattern A**; use **Pattern C** only if an array call exists).
  2. Import from `mc_lab.stats_helpers` and delete the local univariate definition(s).
  3. **Do not touch** LSM regression, 2,000-step binomial tree (`4.487`), or LS2001 benchmark (`4.481`).
- **Invariant check:** LSM vs binomial tree (`4.481` vs `4.487`) and `LSM >= European` remain identical.

---

### 8. `#17 Short-Rate Models` (`pages/17_Short_Rate_Models.py`)
- **Expected local helpers:** Univariate `norm_cdf` (and `norm_pdf` if present) in Vasicek / Jamshidian zero-coupon bond option pricing.
- **Keep local (do NOT migrate):** Any noncentral chi-square CDF (`ncx2_cdf` / CIR bond-option series) or bivariate CDF if present.
- **Exact patch:**
  1. Inspect univariate `norm_cdf` / `norm_pdf` call sites (typically scalar → **Pattern A**; use **Pattern C** if strike/maturity array calls exist).
  2. Replace only the univariate standard normal helper(s) with `mc_lab.stats_helpers` and delete the replaced local definition(s).
  3. **Do not touch** Vasicek MC (`~4e-6`), exact CIR noncentral chi-square transition (`0.796240`, `<= 3.5 SE`), or long-run yield asymptote.
- **Invariant check:** Vasicek analytic vs MC, exact CIR ZCB (`0.796399` vs `0.796240`), CIR non-negativity, bond option prices, and all-pass panel remain identical.

---

## Verification Gates for Muse

Run all four gates locally after applying the patches:

```bash
# 1. Confirm no local univariate math.erf / duplicated norm_cdf / norm_pdf bodies remain
#    (Only intentional 2-line Pattern C delegators or non-univariate helpers like norm_ppf / bivnorm / ncx2_cdf are allowed.)
rg -n "def _?.*norm|math\.erf" \
  pages/3_Portfolio_Risk.py \
  pages/6_Binomial_Tree.py \
  pages/10_Finite_Difference_PDE.py \
  pages/11_Exotic_Options.py \
  pages/13_Merton_Credit_Risk.py \
  pages/14_Heston_Stochastic_Vol.py \
  pages/16_Longstaff_Schwartz.py \
  pages/17_Short_Rate_Models.py

# 2. Run Batch 2 equivalence, static AST audit, and dual-language AppTest suite
python -m pytest -v tests/test_cdf_pdf_dedup_batch2.py tests/test_pde10_benchmark.py tests/test_batch2_fixes.py

# 3. Run full repository test suite
python -m pytest tests/

# 4. Lint check
ruff check mc_lab tests
```

### Pass Criteria
1. **Static AST gate:** Every Batch 2 page imports from `mc_lab.stats_helpers`; zero local univariate `norm_cdf` / `norm_pdf` implementations contain `math.erf` or `math.exp` (only clean imports or 2-line Pattern C delegators); any local `norm_ppf`, bivariate CDF, or noncentral chi-square CDF remains intact.
2. **Equivalence gate:** All Batch 2 numerical formulas (normal ES density, BS scalar/grid, Kemna–Vorst geometric Asian, Merton structural credit, Heston BS limit, Jamshidian Vasicek bond option) match legacy `math.erf` implementations to `0.0` (CDF) / `<= 1e-15` (PDF).
3. **Dual-language `AppTest` gate:** All 8 pages (`#03`, `#06`, `#10`, `#11`, `#13`, `#14`, `#16`, `#17`) render cleanly in English and 中文 with zero exceptions and zero `st.error` banners.
4. **Diff hygiene:** `git diff --stat` touches only the 8 Batch 2 page files and `tests/test_cdf_pdf_dedup_batch2.py` (`mc_lab/stats_helpers.py` untouched; remaining Batch 3+ pages untouched). No push.
