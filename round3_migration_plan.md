# Round 3 Code-Quality Migration Plan

Mechanical, behavior-preserving rollout guide for Finance Lab Round 3.  
**Hard invariants throughout:** no new labs or features, no formula or seed changes, benchmarks unchanged (`10.4205` Monte Carlo vs `10.4506` Black–Scholes; `delta = 0.6368`, `gamma = 0.0188`), no new dependencies, bilingual EN/ZH preserved.

---

## (a) Deprecated Streamlit `use_container_width` → `width` Migration

**Audit scope:** 30 occurrences across 7 files (`app.py`, `pages/1_Monte_Carlo_Pricing.py`, `pages/2_Greeks_Sensitivity.py`, `pages/3_Portfolio_Risk.py`, `pages/4_Bond_Pricing_Yield.py`, `pages/39_Portfolio_Credit_Risk.py`, `pages/40_Merton_Portfolio_Choice.py`).

### Mechanical replacement rules

1. `use_container_width=True` → `width="stretch"`
2. `use_container_width=False` → `width="content"`
3. Restrict edits to keyword arguments inside `st.*(...)` calls; never rewrite comments, docstrings, or string literals.
4. Never leave both `width=...` and `use_container_width=...` on the same widget call (causes `TypeError` or conflicting layout).

### Exceptions & version checks before landing

- **Check installed Streamlit version first** (`python -c "import streamlit; print(streamlit.__version__)"`). Streamlit introduced `width="stretch"` / `width="content"` incrementally across 1.48–1.50 ahead of the post-`2025-12-31` removal window:
  - **`st.plotly_chart`**: accepts `width="stretch"` / `"content"` in Streamlit ≥ 1.50; if `fig.update_layout(width=...)` is hard-coded on a Plotly figure, prefer `autosize=True` so stretch works cleanly.
  - **`st.pyplot`**: verify `st.pyplot(fig, width="stretch")` against the pinned Streamlit version; on older 1.48–1.49 builds where `st.pyplot` had not yet adopted `width`, keep an explicit exception comment on that single call until upgraded.
  - **`st.page_link` (in `app.py`)**: verify `st.page_link(..., width="stretch")` via `AppTest` on `app.py` (supported in Streamlit ≥ 1.50).
  - **`st.image`**: replace `use_container_width=True` with `width="stretch"`, unless an explicit pixel integer `width=400` is already intended.
  - **Dynamic boolean variables** (e.g., `use_container_width=flag`): replace with `width="stretch" if flag else "content"` rather than passing a boolean to `width`.

### Verification commands

```bash
rg -n "use_container_width" app.py pages/ mc_lab/
python -m pytest tests/
```

Expected: zero remaining `use_container_width` matches in `app.py` and `pages/` (except any explicitly version-pinned exception), and all 7 touched files render cleanly under Streamlit `AppTest` with zero deprecation warnings.

---

## (b) Ruff Rollout & `pyproject.toml` Ruff Section

### Step 1: Clean existing `mc_lab/` + `tests/` errors first (9 errors)

| Rule | Count | Action |
| --- | ---: | --- |
| `I001` (unsorted imports) | 3 | Safe auto-fix: `ruff check --select I001 --fix mc_lab tests` |
| `UP035` (deprecated `typing` import) | 1 | Safe auto-fix |
| `UP037` (quoted type annotation) | 1 | Safe auto-fix (verify `from __future__ import annotations` is present if forward ref) |
| `W292` (missing trailing newline) | 1 | Safe auto-fix |
| `F401` (unused import) | 1 | Manual glance to confirm not a package re-export (`__all__`), then remove |
| `B905` (`zip()` without `strict=`) | 2 | **Manual review:** add `strict=True` only when equal length is guaranteed; otherwise `strict=False` |

### Step 2: Classify the 743 `pages/` errors (Auto-Fix vs Manual Review)

| Rule | Count | Rollout Tier | Classification & Notes |
| --- | ---: | --- | --- |
| `B023` (loop-variable capture in closure) | 3 | **Enable immediately (Phase 1)** | **Manual review ONLY.** Never blind-fix. Inspect each closure/lambda inside a loop; bind loop variable via default argument (`lambda x, k=k: ...`) only after confirming intended semantics and re-running page tests/benchmarks. |
| `F401` (unused import) | 4 | **Enable immediately (Phase 1)** | Quick manual check (ensure no side-effect import), then delete. |
| `F841` (unused local variable) | 1 | **Enable immediately (Phase 1)** | Manual check: confirm it is not an omitted display value or side-effecting call; prefix `_` or remove. |
| `B007` (unused loop control variable) | 3 | **Enable immediately (Phase 1)** | Manual rename to `_` or `_name`. |
| `W292` (missing trailing newline) | 38 | **Enable immediately (Phase 1)** | 100% safe auto-fix (`ruff check --select W292 --fix pages`). |
| `UP006` (non-PEP585 generics `List`/`Dict`/`Tuple`) | 564 | **Phase 2 (safe batch auto-fix)** | Safe auto-fix **provided** `from __future__ import annotations` is present or Python ≥ 3.9 runtime types are used. Run `ruff check --select UP006 --fix pages` in one dedicated mechanical commit. |
| `UP035` (deprecated `typing` imports) | 51 | **Phase 2 (safe batch auto-fix)** | Run immediately after `UP006`: `ruff check --select UP035 --fix pages`. |
| `I001` (unsorted imports) | 32 | **Phase 2 (guarded auto-fix)** | Mostly safe auto-fix, **except** on pages that mutate `sys.path.insert(0, ...)` before importing `mc_lab`. On those pages, keep `# noqa: E402` or place `sys.path` setup cleanly before local imports, then verify every page imports without error. |
| `B905` (`zip()` without `strict=`) | 47 | **Phase 3 (manual review by batch)** | **Do NOT use `--unsafe-fixes` blindly.** `strict=True` raises `ValueError` on unequal lengths, whereas plain `zip()` silently truncates. For each of the 47 calls: (1) if equal length is a mathematical invariant (e.g., `maturities` vs `yields`, `legs` vs `weights`), add `strict=True`; (2) if intentional truncation occurs (e.g., `grid[:-1]` vs `grid`, or padded labels), add `strict=False`. |

### Step 3: Updated `pyproject.toml` Ruff Section Snippet (Snippet Only)

Remove `pages` from `extend-exclude` immediately while using `[tool.ruff.lint.per-file-ignores]` as a shrinking ratchet so CI runs `ruff check .` across the entire repo from day 1:

```toml
[tool.ruff]
target-version = "py310"
line-length = 100
# Removed "pages" from extend-exclude so pages/ is linted continuously.
extend-exclude = [".venv", "build", "dist"]

[tool.ruff.lint]
select = ["E", "F", "I", "B", "UP", "W"]

[tool.ruff.lint.per-file-ignores]
# Phase 1: B023, F401, F841, B007, and W292 are ALREADY enforced on pages/.
# Remove each remaining code below as its migration phase lands:
# - Remove UP006, UP035, I001 after Phase 2 mechanical cleanup commit.
# - Remove B905 after Phase 3 manual zip(..., strict=...) review.
"pages/*.py" = ["UP006", "UP035", "I001", "B905"]
```

Once Phase 2 and Phase 3 land, delete the `"pages/*.py"` entry completely (or retain only `"E402"` if any page intentionally adjusts `sys.path` before local imports), and run:

```bash
ruff check mc_lab tests app.py pages
```

---

## (c) Duplication Migration Order for Normal CDF/PDF & BS Helpers

Approximately 20 pages currently define local scalar `norm_cdf` / `norm_pdf` (and occasional Black–Scholes) helpers. Migrate them incrementally to `mc_lab.stats_helpers` (`norm_cdf`, `norm_pdf`, `bs_price`, `bs_call_price`, `bs_put_price`, `bs_greeks`) in four low-risk batches.

### Pre-migration guard (run before each batch)

```bash
rg -n "def _?norm_(cdf|pdf)|math\.erf" pages/
```

- **Scalar vs vectorized check:** `mc_lab.stats_helpers.norm_cdf` and `norm_pdf` are pure-stdlib scalar `float` functions (`math.erf` based).
  - If a page's local helper only accepts scalar `float`, replace it directly with `from mc_lab.stats_helpers import norm_cdf, norm_pdf`.
  - If a page passes `np.ndarray` directly into a vectorized helper (e.g., `scipy.special.erf` / `np.vectorize`), **do not** force a slow scalar loop; keep the vectorized array path for large grids and import `stats_helpers` for scalar reference/benchmark checks.
- **Units check for Greeks:** `stats_helpers.bs_greeks` returns continuous partial derivatives (`vega` per 1.00 vol, `theta` per year, `rho` per 1.00 rate). If a page displays per-1% Vega/Rho or per-calendar-day Theta, preserve the page's exact `/ 100` or `/ 365` display scaling so displayed numbers do not change by a single digit.

### Recommended batch order

1. **Batch 1 — Vanilla Options & Core Benchmarks (highest visibility, tightly tested):**
   - `pages/1_Monte_Carlo_Pricing.py`, `pages/2_Greeks_Sensitivity.py`, `pages/5_Implied_Volatility.py`, `pages/8_Option_Strategies.py`
   - Gate: `python -m pytest tests/` confirms `10.4205` vs `10.4506`, `delta = 0.6368`, `gamma = 0.0188`, and analytic vs finite-difference Greeks (`~1e-8–1e-10`).
2. **Batch 2 — Option Extensions, Trees, PDE & Volatility Surfaces:**
   - `pages/6_Binomial_Tree.py`, `pages/10_Finite_Difference_PDE.py`, `pages/11_Exotic_Options.py`, `pages/14_Heston_Stochastic_Vol.py`, `pages/16_Longstaff_Schwartz.py`, `pages/19_Risk_Neutral_Density.py`, `pages/20_Merton_Jump_Diffusion.py`, `pages/22_Variance_Swaps.py`, `pages/23_SABR_Model.py`
   - Gate: verify Black–Scholes comparison benchmarks and parity checks on each page via `AppTest` + full `pytest`.
3. **Batch 3 — Credit, Fixed-Income Options & Corporate Valuation:**
   - `pages/13_Merton_Credit_Risk.py`, `pages/17_Short_Rate_Models.py`, `pages/21_Gaussian_Copula_CDO.py`, `pages/26_Real_Options.py`, `pages/29_Convertible_Bonds.py`, `pages/31_Interest_Rate_Caps.py`, `pages/37_Hull_White.py`, `pages/39_Portfolio_Credit_Risk.py`
   - Gate: confirm structural calibration residuals (`~1e-12`), CDO EL sum, cap–floor parity (`~1e-18`), and Jamshidian swaption checks remain identical.
4. **Batch 4 — Risk, Backtesting & Portfolio Analytics:**
   - `pages/3_Portfolio_Risk.py`, `pages/24_Kelly_Criterion.py`, `pages/28_Portfolio_Insurance.py`, `pages/34_Extreme_Value_Theory.py`, `pages/35_VaR_Backtesting.py`, `pages/40_Merton_Portfolio_Choice.py`
   - Gate: confirm VaR/ES, Kupiec LR (`12.9555`), CPPI floor (`90.79` vs `90`), and Merton `pi*`/`kappa*` remain bit-for-bit consistent.

*(Skip any page in a batch that does not define a local scalar normal/BS helper—the pre-migration grep determines the exact subset.)*

---

## (d) Caching Guidance (`@st.cache_data` Across 56 Existing Decorators)

### What SHOULD be cached with `@st.cache_data`

- **Expensive deterministic simulations:** Monte Carlo engines (especially `>= 10,000` paths), Longstaff–Schwartz regressions, CDO/CreditMetrics copula runs, GARCH/regime-switching EM fits, SABR/Heston/Nelson–Siegel nonlinear optimizations, deep binomial trees (`>= 500` steps), and 2D PDE grids.
- **Pure numeric outputs:** Functions returning floats, dicts, tuples, NumPy arrays, or pandas DataFrames with no side effects.

### What SHOULD NOT be cached

- **O(1) closed-form formulas:** Single Black–Scholes prices/Greeks, single bond YTM/duration calculations, simple payoff legs, or small analytical identities (cache hashing overhead exceeds compute time).
- **UI-rendering functions:** Anything calling `st.write`, `st.metric`, `st.plotly_chart`, or sidebar widgets inside the cached function body.
- **Unseeded / stateful RNG functions:** Never cache a function that calls `np.random.default_rng()` without an explicit `seed` parameter or accepts a live `np.random.Generator` object.
- **In-place mutators:** Never mutate cached NumPy arrays or DataFrames after retrieval; copy first if downstream code edits them.

### Hashability & memory hygiene rules

1. **Prefer immutable primitive keys:** Pass `int`, `float`, `str`, `bool`, and `tuple[float, ...]` instead of `list` or nested `dict` arguments so Streamlit hashes keys cheaply and deterministically.
2. **Always include `seed` in stochastic cache keys:** Keeps cached Monte Carlo benchmarks reproducible (`seed=42`, `100_000` paths → `10.4205`).
3. **Avoid `_`-prefixed parameters unless truly invariant:** Prefixing an argument with `_` tells Streamlit to exclude it from the cache key; using `_` on a parameter that changes results causes stale numerical outputs.
4. **Bound cache memory on heavy path arrays:** Add `max_entries=32` (or `64`) on functions returning large path matrices (`(n_paths, n_steps)`) to avoid memory growth on Streamlit Community Cloud, and use `show_spinner=False` on fast (`< 200 ms`) cached helpers to prevent UI flicker.
5. **Audit all 56 existing decorators incrementally:** Standardize legacy `@st.cache` (if any remain) to `@st.cache_data`, remove decorators from trivial closed-form functions, and verify no cached function accepts an unseeded RNG or mutates returned data.
