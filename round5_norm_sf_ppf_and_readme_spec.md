# `norm_sf` / `norm_ppf` Deduplication & README Line 37 Fix Specification

Exact, mechanical, behavior-preserving patch specification to:
1. Extend `mc_lab/stats_helpers.py` with `norm_sf`, `norm_sf_array`, `norm_ppf`, and `norm_ppf_array` (stdlib-first, optional NumPy).
2. Migrate all 5 pages duplicating normal survival/quantile helpers (`#03`, `#21`, `#34`, `#35`, `#39`).
3. Correct `README.md` line 37 (`Longstaff-Schwartz`) from `2,000-step` to `500-step` with verified numbers.

**Hard invariants:**
- Zero new dependencies (`mc_lab/stats_helpers.py` remains 100% stdlib-importable without NumPy or SciPy).
- Zero changes to financial math, random seeds, tolerances, or benchmarks (`10.4205` / `10.4506`, `delta = 0.6368`, `gamma = 0.0188`, Batch 1–4 verification panel results).
- All bivariate normal CDFs (`#21`, `#39`) and Student-$t$ / GPD / $\chi^2$ helpers (`#34`, `#35`) stay strictly local.
- Scope: `mc_lab/stats_helpers.py`, `pages/3_Portfolio_Risk.py`, `pages/21_Gaussian_Copula_CDO.py`, `pages/34_Extreme_Value_Theory.py`, `pages/35_VaR_Backtesting.py`, `pages/39_Portfolio_Credit_Risk.py`, `README.md`, and `tests/test_norm_sf_ppf_dedup.py`.

---

## 1. Design of `norm_sf` & `norm_ppf` in `mc_lab/stats_helpers.py`

### Why Both Scalar and Array Variants
Mirroring `norm_pdf`/`norm_pdf_array` and `norm_cdf`/`norm_cdf_array`:
- **Scalar helpers (`norm_sf`, `norm_ppf`)** stay fast, pure-stdlib `float -> float` functions with zero NumPy conversion overhead inside scalar loops (e.g. Kupiec/Christoffersen p-values in `#35`, single VaR quantiles in `#03`/`#34`).
- **Array helpers (`norm_sf_array`, `norm_ppf_array`)** use optional NumPy (`np.fromiter(...).reshape(arr.shape)`) to match scalar values bit-for-bit over `0D`/`1D`/`2D`/`ND` inputs (e.g. CreditMetrics migration-threshold vectors in `#39`, factor/tranche vectors in `#21`), degrading to pure-stdlib nested `list[float]` when NumPy is absent.

### Tail-Accuracy & Algorithm Guarantees
1. **`norm_sf(x)` via `0.5 * math.erfc(float(x) / _SQRT_2)`:**
   - Avoids catastrophic cancellation in `1.0 - norm_cdf(x)` (which loses precision past `x = 6` and collapses to `0.0` at `x >= 8.3`).
   - Maintains relative accuracy `<= 2e-13` vs `scipy.stats.norm.sf` all the way to `x = 30.0` (`4.91e-198`), so deep-tail $\chi^2_1$ p-values (`2 * norm_sf(sqrt(LR))`) stay accurate even for large LR statistics.
2. **`norm_ppf(p)` via Python stdlib `statistics.NormalDist().inv_cdf` (Wichura AS241):**
   - Full IEEE 754 float64 precision (`<= 2.7e-15` max absolute error vs `scipy.stats.norm.ppf` across `[1e-15, 1 - 1e-15]`, exact down to `p = 1e-300`), and **~5× faster** than pure-Python rational-approximation loops.
   - Agrees with Acklam's (2003) rational approximation to `<= 8e-9` across `[1e-15, 1 - 1e-15]` and with Beasley–Springer–Moro to `<= 1e-7` (well below any numerical tolerance in `#03`, `#21`, `#34`, `#35`, `#39`).
   - **Boundary & error semantics:** `p == 0.0 -> -math.inf`, `p == 1.0 -> +math.inf` (required by CreditMetrics cumulative transition boundaries in `#39` and matching `scipy.stats.norm.ppf`), `math.isnan(p) -> math.nan`, and `p < 0.0 or p > 1.0 -> ValueError`.

---

## 2. Per-Page Mechanical Migration Spec (5 Pages)

### Pre-Flight Audit Command (Run Before Editing)

```bash
rg -n "def _?(norm_ppf|normal_sf|normal_quantile)|norm_ppf|normal_sf|normal_quantile" \
  pages/3_Portfolio_Risk.py \
  pages/21_Gaussian_Copula_CDO.py \
  pages/34_Extreme_Value_Theory.py \
  pages/35_VaR_Backtesting.py \
  pages/39_Portfolio_Credit_Risk.py
```

### Standard Patterns (Consistent with Round 3 Batches 1–3)
- **Pattern A (pure scalar call sites):** Direct import (`from mc_lab.stats_helpers import norm_ppf` or `norm_ppf as normal_quantile, norm_sf as normal_sf`).
- **Pattern B (array-only call sites):** Direct import of `norm_ppf_array` / `norm_sf_array`.
- **Pattern C (polymorphic scalar + `np.ndarray` under one name):**
  ```python
  from mc_lab.stats_helpers import norm_ppf as _norm_ppf_scalar
  from mc_lab.stats_helpers import norm_ppf_array

  def norm_ppf(p):
      return norm_ppf_array(p) if isinstance(p, np.ndarray) else _norm_ppf_scalar(p)
  ```

### Page-by-Page Patch Table

| Page | File | Local Helper(s) to Remove | Exact Replacement | Keep Local / Invariant Guard |
| --- | --- | --- | --- | --- |
| **#03 Portfolio Risk** | `pages/3_Portfolio_Risk.py` | Local `def norm_ppf(...)` (Acklam / Beasley–Springer–Moro / bisection) | Add `norm_ppf` to the existing `from mc_lab.stats_helpers import ...` line (**Pattern A**, or **Pattern C** if any call passes an `np.ndarray`); delete local `def norm_ppf`. | Keep analytic $\sqrt{w^\top \Sigma w}$, Euler risk contributions, and parametric Normal VaR/ES untouched. |
| **#21 Gaussian Copula CDO** | `pages/21_Gaussian_Copula_CDO.py` | Local `def norm_ppf(...)` | Add `norm_ppf` (and `norm_ppf_array` if called on PD arrays) to the existing `from mc_lab.stats_helpers import ...` line (**Pattern A** / **Pattern C**); delete local `def norm_ppf`. | **Keep any bivariate normal CDF strictly local.** Keep tranche EL sum $= PD \times LGD$ and correlation checks untouched. |
| **#34 Extreme Value Theory** | `pages/34_Extreme_Value_Theory.py` | Local `def normal_sf(...)` and `def normal_quantile(...)` | Import `from mc_lab.stats_helpers import norm_ppf as normal_quantile, norm_sf as normal_sf` (**Pattern A**; use **Pattern C** if either is called with `np.ndarray`); delete both local defs. | Keep Student-$t$ CDF/PDF/PPF, POT-GPD MLE, and Batch 4 verification sample design (`BENCH_EVT_N = 250_000, BENCH_EVT_Q_U = 0.990`, `4/4` pass) untouched. |
| **#35 VaR Backtesting** | `pages/35_VaR_Backtesting.py` | Local `def normal_sf(...)` and `def normal_quantile(...)` | Import `from mc_lab.stats_helpers import norm_ppf as normal_quantile, norm_sf as normal_sf` (**Pattern A**; use **Pattern C** if either is called with `np.ndarray`); delete both local defs. | Keep Kupiec (`LR = 12.9555`), Christoffersen LR tests, Basel 250-day boundaries (`4, 10`), and Batch 4 `T = 5,000` heavy-tail check (`4/4` pass) untouched. |
| **#39 Portfolio Credit Risk** | `pages/39_Portfolio_Credit_Risk.py` | Local `def norm_ppf(...)` | Add `norm_ppf` (and `norm_ppf_array` if called on cumulative-probability arrays) to the existing `from mc_lab.stats_helpers import ...` line (**Pattern A** / **Pattern C**); delete local `def norm_ppf`. | **Keep any bivariate normal CDF strictly local.** Note: `norm_ppf(0.0) == -inf` and `norm_ppf(1.0) == +inf` preserve CreditMetrics rating-threshold boundaries. |

*(After removing local defs, run `ruff check pages/...` to remove any now-unused imports such as `math` if no longer referenced in that file.)*

---

## 3. Exact `README.md` Line 37 Fix (`Longstaff-Schwartz`)

### Verified 500-Step CRR Binomial Tree Benchmark (LS2001 American Put)
For the canonical Longstaff–Schwartz (2001) Table 1 benchmark ($S_0 = 36, K = 40, T = 1.0, r = 0.06, \sigma = 0.20$):
- `N = 500` steps CRR American put: **`4.486375`** → **`4.486`** (3 decimal places)
- `N = 2,000` steps CRR American put: `4.486687` → `4.487`
- Page `#16` runs `500` steps, so the README verification cell overstated both the step count (`2,000-step` vs actual `500-step`) and the rounded 3-decimal reference (`4.487` vs `4.486`).

### Exact Line Replacement in `README.md` (Line 37)

**Old:**
```markdown
| **Longstaff-Schwartz** | American puts by least-squares Monte Carlo, exercise-boundary visualization | LSM vs 2,000-step binomial tree within standard error (4.481 vs 4.487 on the LS2001 benchmark); LSM ≥ European |
```

**New:**
```markdown
| **Longstaff-Schwartz** | American puts by least-squares Monte Carlo, exercise-boundary visualization | LSM vs 500-step binomial tree within standard error (4.481 vs 4.486 on the LS2001 benchmark); LSM ≥ European |
```

**Muse verification step before committing `README.md`:** Run page `#16` locally (`AppTest` or `python -c`) to confirm that page `#16`'s exact 500-step binomial tree number prints `4.486` (`4.4864`) and its LSM number prints `4.481` under default parameters; if page `#16` uses a different rounding/step variant, confirm against `test_ls2001_500step_binomial_benchmark` in `tests/test_norm_sf_ppf_dedup.py`. Also verify `tests/test_catalog_and_readme.py` remains green (no change needed to `app.py` or page `#16` math).

---

## 4. Verification Gates for Muse

```bash
# Gate 1 — Confirm zero local normal_sf / normal_quantile / norm_ppf reimplementations remain
rg -n "def _?(norm_ppf|normal_sf|normal_quantile)" \
  pages/3_Portfolio_Risk.py \
  pages/21_Gaussian_Copula_CDO.py \
  pages/34_Extreme_Value_Theory.py \
  pages/35_VaR_Backtesting.py \
  pages/39_Portfolio_Credit_Risk.py

# Gate 2 — Confirm README no longer claims 2,000-step binomial for Longstaff-Schwartz
rg -n "Longstaff-Schwartz|2,000-step|500-step" README.md

# Gate 3 — Targeted equivalence, tail-accuracy, stdlib-only, AST audit, README & AppTest suite
python -m pytest -v \
  tests/test_norm_sf_ppf_dedup.py \
  tests/test_validation_and_stats.py \
  tests/test_catalog_and_readme.py \
  tests/test_batch4_fixes.py

# Gate 4 — Full repository test suite & Ruff lint (entire repo including pages/)
python -m pytest tests/
ruff check mc_lab tests app.py pages
```

### Pass Criteria
1. **Tail accuracy & equivalence:** `norm_sf(x)` preserves right-tail precision out to `x = 30.0` (no underflow at `x >= 8.3`); `norm_ppf` agrees with Acklam (`<= 1e-8`) and inverse-CDF/SF round-trips (`<= 1e-11`); `norm_sf_array` & `norm_ppf_array` match scalars bit-for-bit across `0D`/`1D`/`2D`/empty/`±inf`/`nan` inputs.
2. **Stdlib-only contract:** `mc_lab.stats_helpers` imports and evaluates `norm_sf`, `norm_ppf`, `norm_sf_array`, `norm_ppf_array`, and `bs_greeks` cleanly in an isolated subprocess with `numpy` blocked.
3. **Static AST dedup audit:** All 5 pages (`#03`, `#21`, `#34`, `#35`, `#39`) import `norm_ppf` (and `norm_sf` on `#34`/`#35`) from `mc_lab.stats_helpers` with zero duplicated rational-approximation or `math.erfc` bodies inside local `norm_ppf`/`normal_sf`/`normal_quantile` defs.
4. **README accuracy:** `README.md` Longstaff–Schwartz row states `500-step binomial tree` and verified `4.481 vs 4.486` (matching exact CRR 500-step `4.486375`), with zero `2,000-step` references remaining and exactly 40 lab table rows intact.
5. **Dual-language `AppTest` & Ruff:** Pages `#03`, `#16`, `#21`, `#34`, `#35`, `#39` pass `AppTest` in English and 中文 with zero exceptions, zero `st.error` banners, and all-pass verification panels; `ruff check mc_lab tests app.py pages` exits `0`.
