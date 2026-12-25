# Finance Lab Review Round 2 (`8b0d60e`) Implementation Specification

Exact, mechanical, priority-ordered specification resolving all six Round 2 review findings (`R1`–`R6`).

**Hard invariants:**
- **Priority order:** (1) `#25 Pairs Trading` (`R1` + `R2`) → (2) `#01` legal inputs & Agent core/hosted (`R3` + `R4`) → (3) Cross-page state persistence & CI / Streamlit floor / README (`R5` + `R6`).
- **Zero benchmark or tolerance weakening:** `10.4205` Monte Carlo vs `10.4506` Black–Scholes, `delta = 0.6368`, `gamma = 0.0188`, LS2001 `500`-step `4.486`, and all Batch 1–4 tolerances remain unchanged.
- **Zero new dependencies**; bilingual EN / 中文 preserved; **do not push**.

---

# PRIORITY 1 — `#25 Pairs Trading` (`R1` + `R2`)

## R1 — Cost Sensitivity Curve Uses Single Causal Entry Point (`pages/25_Pairs_Trading.py`)

### Defect
The cost sensitivity curve called a legacy full-sample OLS helper while the highlighted red dot used the causal strategy, causing a direct contradiction at `5 bp` (`red dot 2.638546` vs `curve 1.983609`) and reintroducing lookahead bias into the scan.

### Exact Mechanical Patch
1. **Single strategy entry point:** Route BOTH the main backtest AND the cost sensitivity curve through `mc_lab.review_helpers.run_causal_pairs_backtest` (and `run_pairs_cost_scan` which delegates exclusively to `run_causal_pairs_backtest`). Delete any separate full-sample cost-scan helper in `pages/25_Pairs_Trading.py`.
2. **Replace fee ONLY during scan + insert current fee into grid:**
   ```python
   from mc_lab.review_helpers import run_causal_pairs_backtest, run_pairs_cost_scan

   res = run_causal_pairs_backtest(
       price_y,
       price_x,
       mode=est_mode,              # "train_freeze" or "rolling"
       train_size=train_size,
       rolling_window=roll_window, # live widget value, NEVER hardcoded 60
       entry_z=entry_z,
       exit_z=exit_z,
       initial_capital=initial_capital,
       leverage=leverage,          # exact gross notional multiplier
       cost_bps=cost_bps,
   )

   cost_points = run_pairs_cost_scan(
       price_y,
       price_x,
       current_cost_bps=cost_bps,
       cost_grid_bps=(0.0, 2.0, 5.0, 10.0, 20.0, 30.0, 50.0),
       mode=est_mode,
       train_size=train_size,
       rolling_window=roll_window,
       entry_z=entry_z,
       exit_z=exit_z,
       initial_capital=initial_capital,
       leverage=leverage,
   )
   ```
3. **Plot the red dot directly from `cost_points` / `res`:** Because `current_cost_bps` is inserted into the sorted scan grid, the curve value at `cost_bps` equals `res.sharpe` bit-for-bit in **both** `train_freeze` and `rolling` modes.
4. **Verification check:** Assert `pt_cur.sharpe == res.sharpe` and verify future-perturbation causality at every scanned cost point (`tests/test_review_round2_acceptance.py::test_r1_cost_scan_uses_single_causal_entry_and_matches_current_sharpe_both_modes`).

---

## R2 — `#25` Stats, Trade Ledger, Leverage, Controls & B&H Denominator (`pages/25_Pairs_Trading.py`)

### Defects Fixed
1. **Total fees (`466.17` shown as `0`):** Read `res.total_fees` directly from the single trade ledger (`sum(entry_fee + exit_fee)` across `completed_trades` plus `open_trade.entry_fee` if open).
2. **Win rate blank & open position counted as completed:**
   - Completed trades count = `res.n_completed_trades` (`len(res.completed_trades)`).
   - Open position at final bar is held separately in `res.open_trade` (`is_open=True`, `unrealized_pnl`) and **never** counted as a completed trade.
   - Win rate = `f"{res.win_rate * 100:.1f}%"` when `res.win_rate is not None` (`res.n_completed_trades > 0`), else `"N/A"`.
   - Display open-position status explicitly when `res.open_trade is not None` (`"Open position"` / `"当前持仓未平仓"`).
3. **Leverage `0.5` silently halving notional:**
   - `run_causal_pairs_backtest(..., leverage=leverage)` sizes gross exposure as `|shares_y * y[t]| + |shares_x * x[t]| == leverage * mtm_nav` directly (remove any legacy extra `0.5 *` multiplier). At `initial_capital = 100,000`: `leverage = 0.5` → `$50,000` gross notional; `leverage = 1.0` → `$100,000` gross notional.
4. **Rolling window `40` shown vs `60` actual:**
   - Pass the live widget `roll_window` directly into `run_causal_pairs_backtest(..., rolling_window=roll_window)` and `run_pairs_cost_scan(..., rolling_window=roll_window)`.
   - Render all captions, annotations, and chart titles dynamically from `res.rolling_window` and `res.eval_start` (delete every hardcoded `60`).
5. **Freeze mode showing dead rolling-window slider:**
   - Conditionally render ONLY the active parameter control (`train_size` only in `train_freeze`; `roll_window` only in `rolling`).
6. **Buy & Hold first-day fee denominator (no double fee):**
   - On `eval_start`, `bh_investable = initial_capital / (1.0 + cost_rate)` and `bh_entry_fee = initial_capital - bh_investable` (charged **once**; `bh_investable + bh_entry_fee == initial_capital`).
   - `buy_hold_return = res.buy_hold_nav[-1] / initial_capital - 1.0` — exact `initial_capital` denominator, never deducting entry fee twice.

---

# PRIORITY 2 — `#01` Legal Inputs & Agent Core/Hosted (`R3` + `R4`)

## R3 — `#01` Legal Input Crashes (`pages/1_Monte_Carlo_Pricing.py`, `mc_lab/state_store.py`, `mc_lab/review_helpers.py`)

### Defects Fixed
1. **IV input `min_value=0.01` crashing on default `0.0048` (`StreamlitValueBelowMinError`):**
   - Lower the IV market-quote `st.number_input` floor to `min_value=0.0` (or `1e-6`), `step=0.0001`, `format="%.4f"` so sub-cent quotes like `0.0048` are completely valid.
   - Compute exact theoretical bounds via `lb, ub = bs_no_arbitrage_bounds(spot, strike, maturity, rate, option_type)` and display them bilingually beneath the manual quote input (`Valid no-arbitrage range` / `无套利价格区间`). If a manual input violates `(lb, ub)`, display a clean bilingual `st.warning` without crashing.
2. **`S0=NaN` (and `Inf` / `-Inf`) crash:**
   - Validate all numeric inputs (URL query params, widgets, CLI) via `state_store.validate_finite_float` (`math.isfinite`), returning a clean bilingual warning / single-line CLI `error: ...` (exit 2).
3. **Seed superscript-2 (`"²"`) `isdigit()` crash:**
   - Python's `"²".isdigit()` is `True` while `int("²")` raises `ValueError`.
   - `state_store.parse_strict_ascii_int` and `sanitize_seed` enforce `digits.isascii() and digits.isdigit()` wrapped in `try/except ValueError`. Route all page/URL/CLI seed parsing through `sanitize_seed`.

---

## R4 — Agent Core & Hosted Errors (`mc_lab/pricing.py`, `mc_lab/agents.py` / tutor & CLI)

### Defects Fixed
1. **IV upper bracket silently capping at `500%` (`S=K=100, T=1/365, r=0, price=12` returns `500%` vs true `576.85%`):**
   - Replace fixed `hi = 5.0` bisection with `mc_lab.review_helpers.solve_implied_volatility` (dynamic bracket expansion `hi *= 2.0` up to `max_vol = 100.0`, plus mandatory pricing residual verification `abs(BS(iv) - target_price) <= max(tol * 100, 1e-5)`).
   - Verified: `S=K=100, T=1/365, r=0.0, price=12.0` → **`576.85%`** (`residual < 1e-7`); benchmark `10.4506` still recovers exact `20.00%`.
2. **Zero-variance `"0.00 SE"` wording in agent/tutor/CLI:**
   - Reuse `mc_lab.review_helpers.evaluate_mc_vs_analytic(mc_price, analytic_price, mc_se)` across UI, CLI, and agents so zero-variance cases emit `"Not estimable (SE = 0)"` / `"不可估计（标准误为 0）"` + `abs_diff` + JSON `"z_score": null` (never `"0.00 SE"`).
3. **Chinese Put explanation errors (intrinsic/time sign, delta direction, bounded payoff):**
   - Use `mc_lab.review_helpers.explain_option_payoff_and_greeks(option_type, spot, strike, price, delta)` with strictly separate Call and Put templates:
     - **Call (看涨):** `内在价值 = max(S − K, 0)`，`Delta >= 0`（标的上涨时看涨期权价值上升），上行收益理论无上限。
     - **Put (看跌):** `内在价值 = max(K − S, 0)`（非 `S − K`），`Delta <= 0`（标的上涨时看跌期权价值下降、下跌时上升），到期收益 `max(K − S_T, 0)` **存在上限**（最高不超过行权价 $K$，并非无上限），并在 `time_value < 0` 时说明正利率下深度实值欧式看跌期权可出现负时间价值。

---

# PRIORITY 3 — State Persistence & CI / Streamlit Floor / README (`R5` + `R6`)

## R5 — Cross-Page User-Edit Persistence & Shared Language (`mc_lab/state_store.py`, `app.py`, Pages)

### Defects Fixed
1. **User edit `spot = 123` resets to `100` on revisit:**
   - Upgraded `mc_lab/state_store.py` uses **dual-barrier persistence** over an explicit per-page **allowlist** (`PERSISTED_PARAMS`):
     1. Pre-render `restore_param`: **`unapplied share-link > live widget_key > saved_key > default`** (tracking applied URL tokens under `flab::q_applied::<ns>::<param>` so subsequent edits win over a static address-bar query).
     2. Stable, language-independent widget key `key=widget_key(ns, param)` + `on_change=make_sync_callback(st.session_state, ns, param)` (eliminates Streamlit 1.50 label-hash resets on language toggle).
     3. Explicit post-render copy via `persist_param(st.session_state, ns, param, val)` / `persist_allowlisted(st.session_state, ns, PERSISTED_PARAMS)`.
2. **`Home (中文) -> #01 (EN)` language drop:**
   - Both `app.py` and all 40 pages synchronize their language toggle via `sync_language_widget_state(st.session_state, ns, query_params=st.query_params)` and `set_persisted_lang(st.session_state, selected)` backed by the single canonical key `flab::lang`.
   - Verified by `test_continuous_edit_cross_page_return_and_language_carry` in `tests/test_revisit.py`.

---

## R6 — CI Floor `1.50` Failures, `PagesManager` Cache, Fast Marker Leakage & README Count

### Root Causes & Exact Fixes
1. **93 CI failures on `streamlit==1.50.0` (`PagesManager` process cache):**
   - Split CI into **three distinct OS processes** in `.github/workflows/ci.yml`:
     ```yaml
     - name: 1. Fast pure unit & integration tests (no Streamlit)
       run: python -m pytest -m "not apptest and not revisit" tests/
     - name: 2. Single-page AppTest suite (isolated process)
       run: python -m pytest -m "apptest and not revisit" tests/
     - name: 3. Multipage revisit suite (isolated process)
       run: python -m pytest -m "revisit" tests/
     ```
   - Drop in `tests/conftest.py` resetting `PagesManager` caches around `apptest`/`revisit` tests as defense-in-depth.
2. **Language-switch widget reset on Streamlit `1.50` — Floor Decision Gate:**
   - Apply R5's stable `key=widget_key(ns, param)` + post-render `persist_param` copy and run the 3-process CI suite on `streamlit==1.50.0`.
   - **If all 3 processes pass on `1.50.0`:** keep `streamlit>=1.50.0`.
   - **If upstream `1.50.0` still exhibits an unfixable `AppTest` bug:** raise the floor to the lowest passing `1.5X.0` and sync ALL four files (`requirements.txt`, `pyproject.toml`, `.github/workflows/ci.yml`, `tests/test_review_pack_acceptance.py`).
3. **Fast command collecting revisit fallback:**
   - Drop in updated `tests/test_revisit.py` (`pytestmark = pytest.mark.revisit` + unittest fallback skipped under `pytest`).
   - Add `@pytest.mark.apptest` to every `Test*AppTest` class across `tests/test_*.py` so `pytest --collect-only -q -m "not apptest and not revisit" tests/` collects **zero** `revisit` or `AppTest` tests.
4. **`README.md` test count (`201` vs `252`):**
   - Run `python -m pytest --collect-only -q tests/` after Round 2 lands and update every stale `104` / `201` test-count reference in `README.md` to the exact verified passing count (`252+`).

---

## Master Verification Gates for Muse (No Push)

```bash
# 1. Priority 1 (#25 R1 + R2)
python -m pytest -v tests/test_review_round2_acceptance.py -k "Priority1"

# 2. Priority 2 (#01 + Agent R3 + R4)
python -m pytest -v tests/test_review_round2_acceptance.py -k "Priority2"
python -m mc_lab iv --price 12 --spot 100 --strike 100 --maturity 0.002739726 --rate 0.0
python -m mc_lab price --spot 100 --strike 100 --maturity 1 --vol 0.20

# 3. Priority 3 (R5 + R6: verify fast collection has ZERO revisit/apptest items, then 3 isolated processes)
python -m pytest --collect-only -q -m "not apptest and not revisit" tests/
python -m pytest -m "not apptest and not revisit" tests/
python -m pytest -m "apptest and not revisit" tests/
python -m pytest -m "revisit" tests/

# 4. Lint across entire repo
ruff check mc_lab tests app.py pages
```
