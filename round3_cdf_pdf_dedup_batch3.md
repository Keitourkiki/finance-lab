# Round 3 CDF/PDF Deduplication — Batch 3 (Final) Patch Specification (#19, #20, #21, #22, #23, #28, #31, #37, #39)

Exact, mechanical, behavior-preserving migration specification for **Batch 3 (final batch)** of the Round 3 standard-normal CDF/PDF deduplication plan. Once Batch 3 lands, every duplicated scalar and array univariate standard-normal CDF/PDF helper across all 40 Finance Lab pages is consolidated into `mc_lab/stats_helpers.py`.

**Hard invariants:**
- **Zero changes to `mc_lab/stats_helpers.py`:** Scalar (`norm_cdf`, `norm_pdf`) and optional-NumPy array (`norm_cdf_array`, `norm_pdf_array`) variants already landed in Batch 1.
- **Zero formula, seed, tolerance, or benchmark changes:**
  - `#19`: Risk-neutral density integrates to `1` (`0.9986` on test grid), density mean $\approx$ forward, repricing reproduces input calls
  - `#20`: Merton Jump-Diffusion series $\to$ Black–Scholes as $\lambda \to 0$ (exact), series vs MC within SE (`13.358` vs `13.334 ± 0.068`)
  - `#21`: Gaussian Copula CDO tranche ELs sum to portfolio EL ($PD \times LGD$), MC vs semi-analytic agree, senior EL $\uparrow$ / equity EL $\downarrow$ with correlation
  - `#22`: Variance Swaps flat-vol replication strike $= \sigma^2$ (`~1e-8`), MC realized variance matches strike, smile convexity raises the strike
  - `#23`: SABR calibration recovers true $(\alpha, \rho, \nu)$ to `~1e-17` RMSE on synthetic smile, Hagan ATM matches analytic ATM vol
  - `#28`: Portfolio Insurance CPPI terminal wealth $\ge$ floor on GBM paths (min `90.79` vs floor `90`), multiplier identity exact
  - `#31`: Interest Rate Caps & Floors cap–floor parity error `~1e-18`, calibrated flat vol recovers `20%` target, MC cross-check
  - `#37`: Hull–White curve repricing error `0`, Jamshidian swaptions vs MC within `0.6 SE`
  - `#39`: Portfolio Credit Risk EL additivity exact, $\rho = 0$ recovers independent sd, VaR monotone in $\rho$
- **Preserve all bivariate and non-standard helpers strictly locally:** Do **not** remove, wrap, or alter any bivariate normal CDF (`bivnorm_cdf` / `bivariate_norm_cdf` / Drezner–Wesolowsky / Genz / Owen's T), inverse normal CDF (`norm_ppf` / `norm_inv` / Acklam / Beasley–Springer–Moro), multivariate normal sampler, or $t$-distribution / chi-square helper. Migrate **only** standard univariate normal CDF $\Phi(x)$ and PDF $\phi(x)$.
- **Scope:** Only the 9 Batch 3 pages (`#19`, `#20`, `#21`, `#22`, `#23`, `#28`, `#31`, `#37`, `#39`) and `tests/test_cdf_pdf_dedup_batch3.py`. No push; no other pages touched.

---

## Pre-Flight Audit Command (Run Before Editing)

Inspect every local normal helper name and call site across the 9 Batch 3 pages:

```bash
rg -n "def _?.*norm|math\.erf|norm_cdf|norm_pdf" \
  pages/19_Risk_Neutral_Density.py \
  pages/20_Merton_Jump_Diffusion.py \
  pages/21_Gaussian_Copula_CDO.py \
  pages/22_Variance_Swaps.py \
  pages/23_SABR_Model.py \
  pages/28_Portfolio_Insurance.py \
  pages/31_Interest_Rate_Caps.py \
  pages/37_Hull_White.py \
  pages/39_Portfolio_Credit_Risk.py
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

### 1. `#19 Risk-Neutral Density` (`pages/19_Risk_Neutral_Density.py`)
- **Expected local helpers:** Univariate `norm_cdf` (and possibly `norm_pdf`) used to convert SABR / SVI implied volatility smiles into Black–Scholes call prices over the strike grid prior to Breeden–Litzenberger finite-difference extraction ($\partial^2 C / \partial K^2$).
- **Exact patch:**
  1. Check whether `norm_cdf` / `norm_pdf` is called with scalar strikes (loop) → **Pattern A**, strike arrays `K_grid: np.ndarray` → **Pattern B**, or both → **Pattern C**.
  2. Replace only the univariate standard normal helper(s) with `mc_lab.stats_helpers` and delete the local `math.erf` / `math.exp` body.
  3. Remove `import math` only if unused elsewhere.
- **Invariant check:** Density integral (`0.9986` on test grid), density mean $\approx$ forward, and call repricing residuals remain bit-for-bit identical (0 ULP drift on `norm_cdf`).

---

### 2. `#20 Merton Jump-Diffusion` (`pages/20_Merton_Jump_Diffusion.py`)
- **Expected local helpers:** Univariate `norm_cdf` (and `norm_pdf` if used in IV smile inversion) inside the Black–Scholes kernel summed across Poisson jump counts $n = 0, 1, 2, \dots$.
- **Exact patch:**
  1. Inspect scalar Poisson-series calls vs any strike-grid array calls; apply **Pattern A** (scalar) or **Pattern C** (if polymorphic).
  2. Delete the local univariate `norm_cdf` / `norm_pdf` definition(s).
  3. **Do not touch** Poisson weight recursion, jump-size parameters, MC path generator, or IV smile solver.
- **Invariant check:** Exact $\lambda \to 0$ Black–Scholes limit and series vs MC (`13.358` vs `13.334 ± 0.068`) remain identical.

---

### 3. `#21 Gaussian Copula CDO` (`pages/21_Gaussian_Copula_CDO.py`)
- **Expected local helpers:** Univariate `norm_cdf` (scalar or array over Gauss–Hermite / market-factor quadrature nodes $Z$) evaluating conditional default probability $p(Z) = \Phi\!\left(\frac{\Phi^{-1}(PD) - \sqrt{\rho}\,Z}{\sqrt{1 - \rho}}\right)$, plus possibly `norm_pdf` for standard-normal quadrature weights.
- **Keep local (do NOT migrate):** Any **bivariate normal CDF** (`bivnorm_cdf` / `bivariate_norm_cdf` / joint default probability $\Phi_2$) and any **inverse normal CDF** (`norm_ppf` / `norm_inv` / Acklam).
- **Exact patch:**
  1. Inspect univariate `norm_cdf` / `norm_pdf` call sites (array over factor grid $Z$ vs scalar defaults).
  2. Apply **Pattern A**, **Pattern B**, or **Pattern C** strictly for standard univariate `norm_cdf` / `norm_pdf`; delete only the replaced univariate definition(s).
  3. Keep all bivariate structures, inverse-normal helpers, Gauss–Hermite recursion, and tranche recursion untouched.
- **Invariant check:** Tranche EL sum $= PD \times LGD$, MC vs semi-analytic agreement, and correlation monotonicity (senior EL $\uparrow$ / equity EL $\downarrow$) remain identical.

---

### 4. `#22 Variance Swaps` (`pages/22_Variance_Swaps.py`)
- **Expected local helpers:** Univariate `norm_cdf` (and `norm_pdf` if present) inside the Black–Scholes OTM put/call pricer used for log-contract static replication ($K_{\text{var}}^2 = \frac{2 e^{rT}}{T}\!\left[\int_0^F \frac{P(K)}{K^2}\,dK + \int_F^\infty \frac{C(K)}{K^2}\,dK\right]$).
- **Exact patch:**
  1. Inspect strike-quadrature calls (scalar per strike vs vectorized strike array); apply **Pattern A**, **Pattern B**, or **Pattern C**.
  2. Delete the local univariate `norm_cdf` / `norm_pdf` definition(s).
  3. **Do not touch** quadrature weights, Heston/BS MC realized variance, or vol-swap convexity adjustment.
- **Invariant check:** Flat-vol replication strike $= \sigma^2$ (`~1e-8`), MC realized variance match, and smile convexity lift remain identical.

---

### 5. `#23 SABR Model` (`pages/23_SABR_Model.py`)
- **Expected local helpers:** Univariate `norm_cdf` (and `norm_pdf` if present) inside Black-76 option pricing / Vega calculations driven by Hagan implied volatilities.
- **Exact patch:**
  1. Inspect call sites (scalar strike vs smile array); apply **Pattern A**, **Pattern B**, or **Pattern C**.
  2. Delete the local univariate `norm_cdf` / `norm_pdf` definition(s).
  3. **Do not touch** Hagan approximation formula, least-squares smile calibration (`~1e-17` RMSE), or SABR Monte Carlo.
- **Invariant check:** Calibration recovery (`~1e-17` RMSE) and Hagan ATM match remain identical.

---

### 6. `#28 Portfolio Insurance` (`pages/28_Portfolio_Insurance.py`)
- **Expected local helpers:** Univariate `norm_cdf` (and `norm_pdf` if present) for Black–Scholes protective-put pricing and delta/hedge comparisons alongside CPPI paths.
- **Exact patch:**
  1. Inspect call sites (scalar put price vs spot/strike sweep arrays); apply **Pattern A**, **Pattern B**, or **Pattern C**.
  2. Delete the local univariate `norm_cdf` / `norm_pdf` definition(s).
  3. **Do not touch** CPPI simulation, floor/multiplier logic, or gap-risk sweeps.
- **Invariant check:** CPPI terminal wealth $\ge$ floor (min `90.79` vs floor `90`) and exact multiplier identity remain identical.

---

### 7. `#31 Interest Rate Caps & Floors` (`pages/31_Interest_Rate_Caps.py`)
- **Expected local helpers:** Univariate `norm_cdf` (and `norm_pdf` for Black-76 caplet Vega during flat-vol calibration) inside Black-76 caplet/floorlet pricing.
- **Exact patch:**
  1. Inspect call sites (scalar caplet per reset date vs vectorized forward-rate array); apply **Pattern A**, **Pattern B**, or **Pattern C**.
  2. Delete the local univariate `norm_cdf` / `norm_pdf` definition(s).
  3. **Do not touch** Nelson–Siegel forwards, flat-vol solver, or MC cross-check.
- **Invariant check:** Cap–floor parity error (`~1e-18`), calibrated flat vol recovery (`20%`), and MC cross-check remain identical.

---

### 8. `#37 Hull–White` (`pages/37_Hull_White.py`)
- **Expected local helpers:** Univariate `norm_cdf` (and `norm_pdf` if present) in closed-form Hull–White zero-coupon bond options and Jamshidian swaption decomposition.
- **Exact patch:**
  1. Inspect call sites (scalar bond-option prices per Jamshidian cashflow vs strike/expiry arrays); apply **Pattern A**, **Pattern B**, or **Pattern C**.
  2. Delete the local univariate `norm_cdf` / `norm_pdf` definition(s).
  3. **Do not touch** Nelson–Siegel curve calibration (`error = 0`), $\theta(t)$ fitting, Jamshidian $r^*$ root-finding, or MC cross-check (`within 0.6 SE`).
- **Invariant check:** Curve repricing error `0` and Jamshidian vs MC (`<= 0.6 SE`) remain identical.

---

### 9. `#39 Portfolio Credit Risk` (`pages/39_Portfolio_Credit_Risk.py`)
- **Expected local helpers:** Univariate `norm_cdf` (and `norm_pdf` if present) for CreditMetrics migration thresholds and one-factor Gaussian copula conditional migration / default probabilities.
- **Keep local (do NOT migrate):** Any **bivariate normal CDF** (`bivnorm_cdf` / `bivariate_norm_cdf` / pairwise asset-correlation default covariance) and any **inverse normal CDF** (`norm_ppf` / `norm_inv` used to invert transition-matrix probabilities into $z$-thresholds).
- **Exact patch:**
  1. Inspect univariate `norm_cdf` / `norm_pdf` call sites (scalar vs matrix/vector thresholds).
  2. Apply **Pattern A**, **Pattern B**, or **Pattern C** strictly for standard univariate `norm_cdf` / `norm_pdf`; delete only the replaced univariate definition(s).
  3. Keep all bivariate CDFs, `norm_ppf` / `norm_inv`, migration matrix logic, and copula VaR/ES untouched.
- **Invariant check:** EL additivity exact, $\rho = 0$ independent standard deviation recovery, and VaR monotonicity in $\rho$ remain identical.

---

## Verification Gates for Muse (Batch 3 + Final Repo-Wide Sweep)

Run all five gates locally after applying the patches:

```bash
# 1. Confirm no local univariate math.erf / duplicated norm_cdf / norm_pdf bodies remain in Batch 3
#    (Only intentional 2-line Pattern C delegators or non-univariate/inverse helpers like norm_ppf / bivnorm_cdf are allowed.)
rg -n "def _?.*norm|math\.erf" \
  pages/19_Risk_Neutral_Density.py \
  pages/20_Merton_Jump_Diffusion.py \
  pages/21_Gaussian_Copula_CDO.py \
  pages/22_Variance_Swaps.py \
  pages/23_SABR_Model.py \
  pages/28_Portfolio_Insurance.py \
  pages/31_Interest_Rate_Caps.py \
  pages/37_Hull_White.py \
  pages/39_Portfolio_Credit_Risk.py

# 2. Final repo-wide dedup sweep across ALL 40 pages (confirm zero unmigrated univariate norm_cdf/norm_pdf remain)
rg -n "def _?(?:std_)?norm(?:al)?_(?:cdf|pdf)" pages/

# 3. Run Batch 3 equivalence, AST audit, and dual-language AppTest suite (plus Batches 1 & 2)
python -m pytest -v \
  tests/test_cdf_pdf_dedup_batch3.py \
  tests/test_cdf_pdf_dedup_batch2.py \
  tests/test_cdf_pdf_dedup_batch1.py

# 4. Full repository test suite
python -m pytest tests/

# 5. Lint check
ruff check mc_lab tests
```

### Pass Criteria
1. **Batch 3 static AST gate:** All 9 Batch 3 pages import from `mc_lab.stats_helpers`; zero local univariate `norm_cdf` / `norm_pdf` functions contain `math.erf`, `math.erfc`, `math.exp`, or `np.exp` (only clean imports or 2-line Pattern C delegators); any local bivariate normal CDF or `norm_ppf`/`norm_inv` remains intact.
2. **Repo-wide sweep gate:** Across all 40 pages in `pages/`, zero unmigrated local univariate `norm_cdf` / `norm_pdf` implementations remain.
3. **Equivalence gate:** All 9 Batch 3 domain formulas (RND call grid, Merton jump-diffusion series + $\lambda \to 0$ limit, one-factor Gaussian copula conditional PD, variance-swap log-contract replication, Black-76 SABR & caplet/floorlet parity `~1e-18`, protective put, Hull–White Jamshidian bond option, CreditMetrics conditional migration probabilities) agree with legacy `math.erf`/`math.exp` to `0.0` (CDF) / `<= 1e-15` (PDF).
4. **Dual-language `AppTest` gate:** All 9 pages (`#19`, `#20`, `#21`, `#22`, `#23`, `#28`, `#31`, `#37`, `#39`) render cleanly in English and 中文 with zero exceptions and zero `st.error` banners.
5. **Diff hygiene:** `git diff --stat` touches only the 9 Batch 3 page files and `tests/test_cdf_pdf_dedup_batch3.py` (`mc_lab/stats_helpers.py` untouched). No push.
