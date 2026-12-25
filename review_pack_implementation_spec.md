# Finance Lab Review Pack Implementation Specification

Exact, priority-batched implementation specification for the post-`0c71de5` review pack (6 audit findings + UX items).

**Hard invariants across all batches:**
- No benchmark or tolerance weakening (`10.4205` Monte Carlo vs `10.4506` Black–Scholes, `delta = 0.6368`, `gamma = 0.0188`, Batch 1–4 verification panel tolerances, and LS2001 `500`-step `4.486` remain unchanged).
- Zero new third-party dependencies.
- Bilingual EN / 中文 preserved throughout.
- Do not push; Muse applies mechanically and verifies locally.

---

## Execution Priority Batches

| Batch | Items | Risk / Impact | New / Updated Shared Modules |
| --- | --- | --- | --- |
| **Batch 1 (Execute First)** | **Item 1** (`#01` feedback privacy & links), **Item 2** (`#25` pairs lookahead), **Item 3** (`#39` ES off-by-one), **Item 5** (cross-page state reset, language carry & `seed=-1`) | Data privacy bug, quantitative lookahead bias, tail-risk math error, 15/40 broken page revisits | `mc_lab/review_helpers.py`, `mc_lab/tail_risk.py`, `mc_lab/state_store.py` |
| **Batch 2** | **Item 4** (`#01` zero-variance SE & antithetic pair-mean parity SE), **Item 6** (Streamlit `>=1.50.0` floor, `requirements.txt`, `pyproject.toml`, CI matrix, README install) | Misleading statistical output & broken clean installs on Streamlit `1.40` | `mc_lab/review_helpers.py`, `requirements.txt`, `pyproject.toml`, `.github/workflows/ci.yml`, `README.md` |
| **Batch 3** | **UX & Maintenance** (home verifiable questions, 3-lab guided path `#01->#02->#05`, precision search `VaR != Variance` / exact number / EN+ZH keywords, single metadata source `app.py -> lab_chrome`, pytest layering + `tests/test_revisit.py`) | Learner discoverability, single source of truth, fast/layered CI | `mc_lab/lab_chrome.py`, `app.py`, `pyproject.toml`, `tests/test_review_pack_acceptance.py`, `tests/test_revisit.py` |

---

# PRIORITY BATCH 1 — Items 1, 2, 3, and 5 (State)

## Item 1 — `#01` Feedback Preview Privacy & Repository Links (`pages/1_Monte_Carlo_Pricing.py`)

### Defect
The `#01` feedback section states feedback cannot be saved server-side, yet appends rows to a local `feedback.csv` file on disk. Several feedback/issue links still point to `monte-carlo-lab` instead of `finance-lab`.

### Exact Code Patch
1. **Remove all server-side file writes:** Delete every `open(... "feedback.csv" ...)`, `Path("feedback.csv").write_text(...)`, `csv.writer` to file handle, or `DataFrame.to_csv("feedback.csv", ...)` in `pages/1_Monte_Carlo_Pricing.py` (and `mc_lab/` if any feedback helper lives there).
2. **Use session-only preview + user CSV download** via `mc_lab/review_helpers.py`:
   ```python
   from mc_lab.review_helpers import (
       append_session_feedback,
       feedback_entries_to_csv_bytes,
       rewrite_legacy_repo_url,
   )

   entries = st.session_state.setdefault("flab::feedback_preview", [])
   if submitted:
       append_session_feedback(
           entries,
           {
               "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
               "lab": "#01",
               "rating": rating,
               "category": category,
               "message": message,
           },
       )
   if entries:
       st.dataframe(entries, width="stretch")
       st.download_button(
           label="Download feedback CSV" if not is_zh else "下载反馈 CSV",
           data=feedback_entries_to_csv_bytes(entries),
           file_name="finance_lab_feedback.csv",
           mime="text/csv",
       )
   ```
3. **Update all legacy links:** Run `rg -n "monte-carlo-lab" app.py pages/ mc_lab/ README.md` and replace every remaining `monte-carlo-lab` repository/issue URL with `finance-lab`.
4. **Update bilingual notice text** to state accurately: *"Preview is stored only in your current browser session (never written to the server); click Download CSV to save a local copy."* / *"反馈预览仅保存在当前浏览器会话中（不会写入服务器文件）；如需留存请点击下载 CSV。"*

### Acceptance Criteria (Test 1)
- Submitting feedback preview in a writable directory creates **zero** `feedback.csv` files on disk.
- `st.download_button` emits valid UTF-8 CSV containing the submitted row(s).
- A brand-new session sees zero entries from prior sessions.
- Zero `monte-carlo-lab` links remain in `pages/1_Monte_Carlo_Pricing.py` (or `mc_lab/`).

---

## Item 2 — `#25` Pairs Trading Lookahead Fix (`pages/25_Pairs_Trading.py`)

### Defect
Computing a full-sample OLS hedge ratio and full-sample spread mean/std introduces lookahead bias: perturbing future prices after day $t_0$ alters 53 past position days. Strategy and buy-and-hold comparisons also need an identical out-of-sample evaluation window.

### Exact Code Patch
1. **Replace full-sample backtest logic** with `mc_lab.review_helpers.run_causal_pairs_backtest` (drop-in module included in this pack), exposing a bilingual mode toggle:
   - **Default (`"train_freeze"`):** Fit OLS `(alpha, beta)` and spread `(mean, std)` strictly on in-sample days `[0, train_size - 1]` (e.g., first 50% or `train_size = 120`), then **freeze** those parameters across the out-of-sample window `[train_size, T - 1]`.
   - **Optional (`"rolling"` — mirrors `#27` causal rolling hedge):** At each out-of-sample day `t >= rolling_window`, fit OLS and spread moments strictly on prior days `[t - rolling_window, t - 1]` (never including `t` or `> t`).
2. **Explicit signal & execution timing (state bilingually in UI):**
   - **EN:** *"Signal & Execution Timing: At close of day t, z-score z[t] is computed using only prices ≤ t and determines target position pos[t], executed at close t to earn the price change from t to t+1."*
   - **ZH:** *"信号与执行时序：第 t 日收盘时仅使用 ≤ t 的历史价格计算 z[t] 并决定目标仓位 pos[t]，于 t 日收盘成交并承担 t 至 t+1 的价差变动。"*
3. **Matched evaluation window & explicit in/out-of-sample labeling:**
   - Both strategy NAV and 50/50 buy-and-hold NAV initialize at `initial_capital` on `eval_start` and are compared strictly on `[eval_start, T - 1]`.
   - Add a vertical split line (`add_vline(x=eval_start)`) and explicit bilingual annotations (`In-Sample Training` / `样本内拟合` vs `Out-of-Sample Evaluation` / `样本外回测`).
4. **Preserve verification checks:** Keep ADF unit-root check (`t = -5.21` on synthetic default), hedge-ratio recovery check (evaluated on the in-sample training fit), and balance-sheet / flow accounting checks (`res.balance_sheet_max_err < 1e-6`, `res.flow_accounting_max_err < 1e-6`), and add a **causality check** (verifying zero past position/NAV drift under a future-only shock) to the verification panel.

### Acceptance Criteria (Test 2)
- Modifying prices strictly for `t > cutoff` leaves `position[:cutoff+1]`, `hedge_ratio[eval_start:cutoff+1]`, and `strategy_nav[:cutoff+1]` bit-for-bit identical in both `"train_freeze"` and `"rolling"` modes.
- Strategy and buy-and-hold start at identical `initial_capital` on `eval_start` over the exact same OOS window.
- `balance_sheet_max_err < 1e-6` and `flow_accounting_max_err < 1e-6`.

---

## Item 3 — `#39` Exact Tail-Mass Expected Shortfall (`pages/39_Portfolio_Credit_Risk.py`)

### Defect
The empirical ES tail slice included an extra boundary scenario (`100` losses `1..100` at `99%` returned `99.5` instead of `100.0`), miscomputed fractional tail boundaries, and depended on tie-breaking sort order for per-name ES contributions.

### Exact Code Patch
1. Drop in `mc_lab/tail_risk.py` (`compute_var_es`, `TailRiskResult`).
2. In `pages/39_Portfolio_Credit_Risk.py`, replace the local empirical VaR / ES / component-ES slicing block with:
   ```python
   from mc_lab.tail_risk import compute_var_es

   tr = compute_var_es(portfolio_losses, alpha=alpha, component_losses=name_losses)
   var_alpha = tr.var
   es_alpha = tr.es
   name_es_contrib = tr.component_es  # guaranteed sum(name_es_contrib) == es_alpha
   ```
3. **Mathematical properties guaranteed by `compute_var_es`:**
   - Exact tail count $k = N(1 - \alpha)$: for `losses = 1..100, alpha = 0.99`, $k = 1.0 \implies \text{ES}_{0.99} = 100.0$ (never `99.5`).
   - Fractional boundary: for `losses = 1..10, alpha = 0.85`, $k = 1.5 \implies \text{ES}_{0.85} = (1.0 \cdot 10 + 0.5 \cdot 9) / 1.5 = 9.666667$ (matches Acerbi–Tasche 2002 integral definition).
   - Tied-loss boundary weight sharing: uses `np.unique(..., return_inverse=True, return_counts=True)` so every scenario in a tied boundary group receives equal weight `(remaining / group_count) / k` → **strictly permutation-invariant** for both portfolio ES and per-name ES contributions.
   - Exact additivity: `np.sum(tr.component_es) == tr.es` to machine precision (`~1e-12`).
4. **Preserve all existing `#39` checks:** EL additivity, $\rho = 0$ independent sd recovery, and VaR monotonicity in $\rho$ remain intact; add per-name ES additivity check to the verification panel if not already present.

### Acceptance Criteria (Test 3)
- `1..100` at `99%` → `ES == 100.0`.
- `1..10` at `85%` → `ES == 14.5 / 1.5`.
- Tied boundary scenarios share weight equally; `sum(component_es) == es`; 25 random scenario permutations yield bit-for-bit identical `es` and `component_es`.

---

## Item 5 — Cross-Page State Reset, Language Carry & Seed Validation (`mc_lab/state_store.py` + `app.py` + Pages)

### Root Cause
In Streamlit multi-page apps, when a user navigates `home -> lab -> home -> lab`, Streamlit garbage-collects any `st.session_state[key]` bound to an unrendered widget. Pages that stored parameters directly under widget keys—or initialized widget keys conditionally via `if key not in st.session_state` while relying on mismatched widget defaults (such as `#01` resetting `spot`/`strike` from `100` to `10` because of a fallback `min_value=10` or uninitialized widget default)—reset parameters on `15/40` pages and crashed/errored on `7/40` pages. Additionally, language toggles used per-page keys (not carried across pages) and negative seeds (`seed=-1` via URL or widget) triggered unhandled `ValueError`.

### Exact Code Patch
1. **Drop in `mc_lab/state_store.py`** providing:
   - `saved_key(namespace, param)` (`"flab::saved::<ns>::<param>"`) — **never** passed as a Streamlit widget `key=`, so Streamlit never garbage-collects it during page switches.
   - `widget_key(namespace, param)` (`"flab::w::<ns>::<param>"`) — passed to widget `key=` with `on_change=make_sync_callback(st.session_state, ns, param)`.
   - `restore_param(st.session_state, ns, param, default, query_params=st.query_params, ...)` — enforces **`share-link > saved > default`** precedence and re-seeds the ephemeral widget key from `saved_key` whenever Streamlit GC cleared it!
   - `get_persisted_lang` / `set_persisted_lang` — stores shared `"flab::lang"` (`"en"` or `"zh"`) across `app.py` and all 40 pages.
   - `sanitize_seed(raw, default=42)` — validates integer bounds `[0, 2**32 - 1]` for both widget and URL inputs without throwing `ValueError`.
2. **Standard widget wiring pattern (for `#01` and every stateful/failing page among the 15 affected pages):**
   ```python
   from mc_lab.state_store import (
       get_persisted_lang,
       make_sync_callback,
       restore_param,
       sanitize_seed,
       set_persisted_lang,
       widget_key,
   )

   # 1. Shared language toggle synced to flab::lang
   cur_lang = get_persisted_lang(st.session_state, query_params=st.query_params, default="en")
   lang_wkey = widget_key("lab01", "lang")
   if lang_wkey not in st.session_state:
       st.session_state[lang_wkey] = "中文" if cur_lang == "zh" else "English"
   selected_lang = st.sidebar.radio(
       "Language / 语言",
       ("English", "中文"),
       key=lang_wkey,
       horizontal=True,
       on_change=lambda: set_persisted_lang(st.session_state, st.session_state[lang_wkey]),
   )
   is_zh = selected_lang == "中文"

   # 2. Persistent numeric parameter (e.g. #01 spot=100.0, strike=100.0)
   spot_val, _, spot_warn = restore_param(
       st.session_state,
       "lab01",
       "spot",
       100.0,
       query_params=st.query_params,
       min_value=1.0,
       max_value=10_000.0,
   )
   if spot_warn:
       st.sidebar.warning(spot_warn)
   spot = st.sidebar.number_input(
       "Spot S₀",
       min_value=1.0,
       max_value=10_000.0,
       step=1.0,
       key=widget_key("lab01", "spot"),
       on_change=make_sync_callback(st.session_state, "lab01", "spot"),
   )

   # 3. Safe seed parameter (widget min_value=0 + URL sanitization — never crashes on seed=-1)
   seed_outcome = sanitize_seed(
       st.query_params.get("seed", st.session_state.get(saved_key("lab01", "seed"), 42)),
       default=42,
   )
   if not seed_outcome.valid:
       st.sidebar.warning(seed_outcome.warning_zh if is_zh else seed_outcome.warning_en)
   restore_param(
       st.session_state,
       "lab01",
       "seed",
       seed_outcome.value,
       min_value=0,
       max_value=2**32 - 1,
   )
   seed = int(
       st.sidebar.number_input(
           "Seed / 随机种子",
           min_value=0,
           max_value=2**32 - 1,
           step=1,
           key=widget_key("lab01", "seed"),
           on_change=make_sync_callback(st.session_state, "lab01", "seed"),
       )
   )
   ```
3. **Important Streamlit anti-pattern to eliminate on all 15 affected pages:**
   - Never pass **both** a `value=` argument AND pre-populate `st.session_state[key]` with a conflicting value (Streamlit warns and can reset to `min_value` on revisit). Always initialize `st.session_state[widget_key]` via `restore_param(...)` before constructing the widget, and omit `value=` (or ensure `value` equals the restored value only when key is absent).
   - Never reuse identical bare widget keys (`key="spot"`, `key="seed"`, `key="lang"`, `key="sigma"`) across different pages without a page namespace prefix (`"lab01"`, `"lab02"`, ..., `"lab40"`).
4. **Update `mc_lab/lab_chrome.py` / `app.py` language toggle** to read/write `flab::lang` so toggling 中文 on Home carries into every lab page and back.

### Acceptance Criteria (Tests 5 & 8)
- `tests/test_revisit.py` passes `home -> lab -> home -> lab` on **all 40 pages** with zero exceptions, zero `st.error` banners, and identical parameter snapshots before and after revisit.
- `#01` keeps `spot = 100.0`, `strike = 100.0` across revisits (never `10`).
- `seed = -1` (via widget or `?seed=-1` URL) shows a clean bilingual warning and uses default `42` with zero unhandled `ValueError`.
- Language preference carries from Home to Lab and back.

---

# PRIORITY BATCH 2 — Items 4 and 6

## Item 4 — `#01` Zero-Variance SE & Antithetic Pair-Mean Parity SE (`pages/1_Monte_Carlo_Pricing.py` & `mc_lab/pricing.py` / `cli.py`)

### Defects
1. On deep-OTM simulations where all simulated payoffs are `0.0` (`mc_price = 0.0`, `mc_se = 0.0`) vs analytic price `0.0048`, the UI/CLI displays `"0.00 SE"`, falsely implying perfect agreement.
2. Put–call parity verification with antithetic variates (`500` pairs = `1,000` paths) computed SE across `1,000` individual paths (`3 SE ≈ 1.7184`) instead of `500` independent pair means (`3 SE ≈ 0.3245`), inflating the parity tolerance band by `~5.3×`.

### Exact Code Patch
1. **Zero-variance SE reporting** via `mc_lab.review_helpers.evaluate_mc_vs_analytic(mc_price, bs_price, mc_se)`:
   - Always display `abs_diff = abs(mc_price - bs_price)` (e.g. `0.0048`).
   - When `not comp.estimable` (`mc_se <= 0.0`):
     - UI displays `comp.z_label_zh if is_zh else comp.z_label_en` (`"Not estimable (SE = 0)"` / `"不可估计（标准误为 0）"`) and shows `st.info(comp.hint_zh if is_zh else comp.hint_en)`.
     - JSON CLI output emits `"z_score": null` (via `comp.to_dict()`), **never** `0.0` or `"0.00 SE"`.
     - Verification check `passed` must **not** auto-pass when `mc_se == 0.0` and `abs_diff > 0`: require `abs_diff <= 1e-8` if `mc_se == 0.0`, else `abs_diff <= 3.0 * mc_se`.
2. **Antithetic pair-mean parity SE** via `mc_lab.review_helpers.antithetic_pair_se(parity_diffs, antithetic=use_antithetic, paired_layout="halves")`:
   - For each simulated terminal price $S_T^{(i)}$, compute discounted call-minus-put payoff $D_i = e^{-rT}(\max(S_T^{(i)} - K, 0) - \max(K - S_T^{(i)}, 0))$.
   - When `antithetic=True`, combine antithetic pairs into $n_{\text{pairs}} = N / 2$ i.i.d. pair means $\bar D_j = \tfrac{1}{2}(D_j + D_{j + n_{\text{pairs}}})$ (or interleaved `D[0::2], D[1::2]` matching the page's exact RNG pairing layout) and compute `se = np.std(pair_means, ddof=1) / math.sqrt(n_pairs)`.
   - **Check the RNG layout in `mc_lab/pricing.py`:** confirm whether antithetic paths are stored as `[z, -z]` (`paired_layout="halves"`) or interleaved (`paired_layout="interleaved"`).
   - **Benchmarks preserved:** Standard call benchmark (`S=K=100, T=1, r=5%, sigma=20%, seed=42, 100k paths`) remains `10.4205` vs `10.4506`.

### Acceptance Criteria (Test 4)
- Zero-variance `MC=0` vs analytic `0.0048` never shows `"0.00 SE"`; shows `abs_diff = 0.0048`, bilingual `"Not estimable"` / `"不可估计"`, and JSON `"z_score": null`.
- Antithetic parity `3 SE` on `500` pairs uses pair means (`~0.3245`, strictly `< 0.50`, not `~1.7184`).
- `10.4205` / `10.4506` benchmarks unchanged.

---

## Item 6 — Streamlit Floor Alignment (`>=1.50.0`), Packaging & CI Matrix

### Defect
`requirements.txt` allows older Streamlit (e.g. `1.40`), where `st.page_link(..., width="stretch")` raises a `TypeError`.

### Exact Snippets to Apply

1. **`requirements.txt`** (sync floor to `>=1.50.0`):
   ```text
   numpy>=1.24.0
   pandas>=2.0.0
   plotly>=5.18.0
   streamlit>=1.50.0
   ```
   *(Preserve any other existing runtime packages in `requirements.txt` untouched; bump only the `streamlit` floor to `>=1.50.0`.)*

2. **`pyproject.toml`** (`[project.optional-dependencies]` + pytest markers for Batch 3):
   ```toml
   [project.optional-dependencies]
   ui = [
       "streamlit>=1.50.0",
       "plotly>=5.18.0",
       "pandas>=2.0.0",
   ]
   dev = [
       "pytest>=8.0.0",
       "ruff>=0.6.0",
   ]

   [tool.pytest.ini_options]
   testpaths = ["tests"]
   markers = [
       "unit: fast pure-Python/NumPy unit tests (no Streamlit)",
       "integration: multi-module CLI and math integration tests",
       "apptest: Streamlit AppTest rendering and verification-panel tests",
       "revisit: cross-page home -> lab -> home -> lab state-persistence tests",
       "slow: long-running full-matrix tests",
   ]
   ```

3. **`README.md` install snippet:**
   Update local developer install instruction to:
   ```bash
   pip install -e ".[ui,dev]"
   ```

4. **CI workflow snippet (`.github/workflows/ci.yml`) — floor + current Streamlit matrix:**
   ```yaml
   jobs:
     test:
       runs-on: ubuntu-latest
       strategy:
         fail-fast: false
         matrix:
           python-version: ["3.10", "3.12"]
           streamlit-spec: ["streamlit==1.50.0", "streamlit>=1.50.0"]
       steps:
         - uses: actions/checkout@v4
         - uses: actions/setup-python@v5
           with:
             python-version: ${{ matrix.python-version }}
         - name: Install package + dev deps + target Streamlit version
           run: |
             python -m pip install --upgrade pip
             pip install -e ".[ui,dev]"
             pip install "${{ matrix.streamlit-spec }}"
         - name: Lint
           run: ruff check mc_lab tests app.py pages
         - name: Fast unit & integration suite
           run: python -m pytest -m "not apptest and not revisit" tests/
         - name: Full suite (incl. AppTest & revisit)
           run: python -m pytest tests/
   ```

### Acceptance Criteria (Test 6)
- Both `requirements.txt` and `pyproject.toml` specify `streamlit>=1.50.0`.
- `README.md` documents `pip install -e ".[ui,dev]"`.
- CI matrix validates both `streamlit==1.50.0` (floor) and current latest `streamlit>=1.50.0`.

---

# PRIORITY BATCH 3 — UX Polish, Single Metadata Source & Test Layering

## UX 1 — Single Metadata Source (`app.py` → `mc_lab/lab_chrome.py`)
1. Drop in the upgraded `mc_lab/lab_chrome.py` included in this pack (100% backward-compatible with Round 2 and Round 4 tests).
2. Remove the duplicate 40-lab title/category dictionary from `app.py` and import directly:
   ```python
   from mc_lab.lab_chrome import (
       CATEGORIES,
       CATEGORY_BY_KEY,
       GUIDED_PATH_CONTRACT,
       LAB_REGISTRY,
       get_guided_path_labs,
       search_labs,
   )
   ```
   Keep runtime check verifying all 40 `pages/*.py` files exist on disk (`discover_labs(pages_dir)` returns the matching `LAB_REGISTRY` entries verified against `pages_dir`, keeping `tests/test_catalog_and_readme.py` and `tests/test_lab_chrome.py` 100% green).

## UX 2 — Verifiable Question on Every Home Card
In `app.py`'s `_render_lab_card(lab, lang)`:
- Render `st.page_link(lab.rel_path, label=..., icon=..., width="stretch")`
- Directly beneath the link, render `st.caption(lab.card_question(lang))` displaying the concrete, verifiable EN/ZH question for that lab (every lab `#01`–`#40` is populated in `LAB_REGISTRY`).

## UX 3 — 3-Lab Guided Learning Path (`#01 -> #02 -> #05`)
Add a compact collapsible/bordered strip near the top of `app.py` above the catalog grid:
- **Title:** `Start Here: 3-Lab Guided Path (Same Contract: S=K=100, T=1, r=5%, σ=20%)` / `推荐入门路径：三步贯通同一期权合约（S=K=100, T=1, r=5%, σ=20%）`
- **3 side-by-side columns** using `get_guided_path_labs()`:
  1. **Step 1 — `#01 Monte Carlo Pricing`:** Simulate 100k paths → verify `10.4205` MC vs `10.4506` BS.
  2. **Step 2 — `#02 Greeks Sensitivity`:** Measure sensitivities of the same call → `Delta = 0.6368`, `Gamma = 0.0188`.
  3. **Step 3 — `#05 Implied Volatility`:** Feed `10.4506` back into bisection / Newton → recover `σ = 20.0%`.
- Each card links directly via `st.page_link(lab.rel_path, ..., width="stretch")` (no new pages, no new features).

## UX 4 — Precision EN/ZH Search (`mc_lab.lab_chrome.search_labs`)
Wire `app.py`'s search input directly to `search_labs(query, labs=labs, category_key=selected_category)`:
- **Exact numeric matching:** `"1"`, `"01"`, `"#1"`, `"#01"` match **only** `#01` (not `#10`–`#19` or `#21`).
- **Whole-word acronym matching:** `"VaR"` uses regex boundary `(?<![a-z0-9])var(?![a-z0-9])`, matching `#03`, `#34`, `#35`, `#39` and **never** matching `#22 Variance Swaps`.
- **Rich EN/ZH keywords:** `"Delta"` → `#02`, `"YTM"` → `#04`, `"久期"` → `#04`/`#12`/`#38`, `"Copula"` → `#21`/`#39`, `"CPPI"` → `#28`, etc.

## UX 5 — Test Layering & `tests/test_revisit.py`
- Add `[tool.pytest.ini_options]` markers (`unit`, `integration`, `apptest`, `revisit`, `slow`) as shown in Item 6.
- Drop in `tests/test_review_pack_acceptance.py` (all 8 review-pack acceptance tests) and `tests/test_revisit.py` (parametrized across all 40 pages with `@pytest.mark.revisit`).

---

## Master Verification Gates for Muse (Per Batch & Final)

```bash
# Batch 1 gate (Items 1, 2, 3, 5)
python -m pytest -v tests/test_review_pack_acceptance.py -k "01 or 02 or 03 or 05"
python -m pytest -v tests/test_revisit.py

# Batch 2 gate (Items 4, 6)
python -m pytest -v tests/test_review_pack_acceptance.py -k "04 or 06"
python -m mc_lab price --spot 100 --strike 100 --maturity 1 --vol 0.20
python -m mc_lab iv --price 10.4506 --spot 100 --strike 100 --maturity 1

# Batch 3 & Final Full Gate (All 8 acceptance tests + all 40 revisits + full suite + Ruff)
python -m pytest -v tests/test_review_pack_acceptance.py tests/test_revisit.py
python -m pytest tests/
ruff check mc_lab tests app.py pages
```
