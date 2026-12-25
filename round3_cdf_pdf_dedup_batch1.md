# Round 3 CDF/PDF Deduplication — Batch 1 Patch Specification (#01, #02, #05, #08)

Exact, mechanical, behavior-preserving migration specification for Batch 1 of the Round 3 normal CDF/PDF deduplication plan.

**Hard invariants:**
- **Zero formula, seed, or benchmark changes:** Monte Carlo `10.4205` vs Black–Scholes `10.4506`, call `delta = 0.6368`, `gamma = 0.0188`, `#05` IV recovery `σ = 20%`, `#02` analytic vs finite-difference Greeks (`~1e-8–1e-10`), and `#08` leg-sum & payoff identities remain bit-for-bit unchanged.
- **Greeks unit scaling preserved:** Do **not** replace page-level Greeks functions in `#02` or `#08` with `stats_helpers.bs_greeks` during this batch—replace **only** the duplicated `norm_pdf` / `norm_cdf` helpers so per-1% Vega/Rho, per-day Theta, and higher-order Greeks stay untouched.
- **Stdlib-only import contract for `mc_lab`:** `mc_lab/stats_helpers.py` adds numpy-optional `norm_pdf_array` and `norm_cdf_array` via `try: import numpy as np except ModuleNotFoundError: np = None`. All scalar helpers remain 100% pure stdlib, and array helpers work with NumPy (exact `float64` `ndarray` preserving shape) or degrade to pure-stdlib nested `list[float]` when NumPy is absent.
- **Scope:** Only `mc_lab/stats_helpers.py`, `pages/2_Greeks_Sensitivity.py`, `pages/5_Implied_Volatility.py`, `pages/8_Option_Strategies.py`, and `tests/test_cdf_pdf_dedup_batch1.py`. Do not modify any other pages or push.

---

## Architecture Decision: Optional-NumPy Array Variants in `mc_lab/stats_helpers.py`

**Why array variants in `stats_helpers.py` instead of per-page array wrappers:**
- Pages `#02` and `#08` (plus ~10+ pages in Batches 2–4) evaluate normal CDF/PDF over 1D curves and 2D surfaces. Duplicating `np.fromiter(...)` wrappers across pages would leave the duplication problem half-solved.
- Keeping `norm_pdf(x: float) -> float` and `norm_cdf(x: float) -> float` strictly scalar avoids array-conversion overhead inside hot scalar loops (such as `#05`'s bisection/Newton IV solvers).
- `norm_cdf_array` executes the exact same `0.5 * (1.0 + math.erf(v / sqrt(2)))` expression on `arr.ravel().tolist()` via `np.fromiter(..., dtype=float, count=arr.size).reshape(arr.shape)`, achieving **0 ULP difference** vs scalar `norm_cdf` and existing `math.erf` generators with **zero SciPy dependency**.
- `norm_pdf_array` evaluates `_INV_SQRT_2PI * np.exp(-0.5 * arr * arr)`, preserving exact `0D`/`1D`/`2D`/`ND` shapes and `±inf`/`nan` semantics.

---

## Per-Page Mechanical Patch Spec

### 1. `#01 Monte Carlo Pricing` (`pages/1_Monte_Carlo_Pricing.py`) — **No-Op (Verify Only)**
- **Audit finding:** Already imports `mc_lab.pricing` and defines no local `norm_cdf` / `norm_pdf` helper.
- **Action:** **Do not edit `pages/1_Monte_Carlo_Pricing.py`.** Verify via grep that zero local `def norm_cdf` / `def norm_pdf` definitions exist.

---

### 2. `#02 Greeks Sensitivity` (`pages/2_Greeks_Sensitivity.py`)
- **Audit finding:** Defines local scalar `norm_pdf` and polymorphic scalar/array `norm_cdf` via a `math.erf` generator.
- **Exact patch:**
  1. Add import at top (alongside existing `mc_lab` imports):
     ```python
     from mc_lab.stats_helpers import norm_cdf as _norm_cdf_scalar
     from mc_lab.stats_helpers import norm_cdf_array, norm_pdf
     ```
  2. Delete the local `def norm_pdf(...)` definition completely (now imported directly from `mc_lab.stats_helpers`).
     - *Guard:* Before deleting, check `rg -n "norm_pdf\(" pages/2_Greeks_Sensitivity.py` to confirm every call passes a scalar. If any call passes an `np.ndarray`, import `norm_pdf_array` as well and either call `norm_pdf_array` at array sites or dispatch identically to `norm_cdf` below.
  3. Replace the local `def norm_cdf(x): ...` body (removing the `math.erf` generator) with a 2-line polymorphic delegator so mixed scalar/array call sites in `#02` require zero call-site churn:
     ```python
     def norm_cdf(x):
         return norm_cdf_array(x) if isinstance(x, np.ndarray) else _norm_cdf_scalar(x)
     ```
     *(Note: `isinstance(np.float64(1.0), np.ndarray)` is `False`, so scalar NumPy floats and Python floats both route to `_norm_cdf_scalar` and return `float`, while `np.ndarray` of any dimension routes to `norm_cdf_array` and returns a shape-preserving `np.ndarray`.)*
  4. Remove `math` import only if unused elsewhere in the file (check `ruff check pages/2_Greeks_Sensitivity.py` or `rg -n "\bmath\." pages/2_Greeks_Sensitivity.py`).
  5. **Leave all Greeks formulas, finite-difference checks, Hull textbook benchmark, and display unit scaling (`/ 100`, `/ 365`, higher-order Greeks) untouched.**

---

### 3. `#05 Implied Volatility` (`pages/5_Implied_Volatility.py`)
- **Audit finding:** Defines local scalar `norm_cdf` and `norm_pdf`.
- **Exact patch:**
  1. Add import at top (alongside existing `mc_lab` imports):
     ```python
     from mc_lab.stats_helpers import norm_cdf, norm_pdf
     ```
  2. Delete the local `def norm_cdf(...)` and `def norm_pdf(...)` definitions completely.
  3. Remove `math` import only if unused elsewhere in the file.
  4. **Leave bisection, Newton–Raphson, smile plotting, and the `10.4506` → `σ = 20%` verification benchmark completely untouched.**

---

### 4. `#08 Option Strategies` (`pages/8_Option_Strategies.py`)
- **Audit finding:** Defines local `norm_cdf_scalar`, `norm_cdf_array`, and `norm_pdf_array`.
- **Exact patch:**
  1. Add import at top (alongside existing `mc_lab` imports):
     ```python
     from mc_lab.stats_helpers import (
         norm_cdf as norm_cdf_scalar,
         norm_cdf_array,
         norm_pdf_array,
     )
     ```
  2. Delete the local `def norm_cdf_scalar(...)`, `def norm_cdf_array(...)`, and `def norm_pdf_array(...)` definitions completely.
  3. Remove `math` import only if unused elsewhere in the file.
  4. **Leave all multi-leg pricing, expiry payoff curves, combined Greeks, unit scaling, and breakeven calculations completely untouched.**

---

## Verification Gates for Muse

Run all four gates locally after applying the patches:

```bash
# 1. Confirm no duplicated math.erf / local scalar/array norm helpers remain in Batch 1 pages
rg -n "def _?norm_(cdf|pdf)|math\.erf" \
  pages/1_Monte_Carlo_Pricing.py \
  pages/2_Greeks_Sensitivity.py \
  pages/5_Implied_Volatility.py \
  pages/8_Option_Strategies.py

# 2. Run new Batch 1 equivalence, stdlib-only, static-audit & AppTest suite
python -m pytest -v tests/test_cdf_pdf_dedup_batch1.py tests/test_validation_and_stats.py

# 3. Run full test suite (all existing tests must remain green)
python -m pytest tests/

# 4. Lint check
ruff check mc_lab tests
```

### Pass Criteria
- **Grep gate:** Zero `math.erf` occurrences across `#01`, `#02`, `#05`, `#08`; zero local `def norm_pdf` / `def norm_cdf_scalar` / `def norm_cdf_array` / `def norm_pdf_array` definitions; only `#02`'s 2-line `norm_cdf` delegator (if polymorphic) allowed.
- **Equivalence gate:** `norm_cdf_array` matches scalar `norm_cdf` and legacy `math.erf` generator bit-for-bit (`0.0` max diff); `norm_pdf_array` matches scalar `norm_pdf` within `1e-15`; `mc_lab.stats_helpers` imports cleanly with NumPy blocked.
- **Benchmark & unit-scaling gate:** Call `10.4506`, delta `0.6368`, gamma `0.0188`, `#01` MC `10.4205`, `#02` analytic vs FD Greeks (`~1e-8–1e-10`) & Hull benchmark, `#05` `10.4506 → σ = 20%`, and `#08` leg-sum & combined Greeks all unchanged.
- **Dual-language `AppTest` gate:** Pages `#01`, `#02`, `#05`, `#08` render cleanly in both English and 中文 with zero exceptions and zero `st.error` banners.
- **Diff hygiene:** `git diff --stat` touches only `mc_lab/stats_helpers.py`, `pages/2_Greeks_Sensitivity.py`, `pages/5_Implied_Volatility.py`, `pages/8_Option_Strategies.py`, and `tests/test_cdf_pdf_dedup_batch1.py`. No push.
