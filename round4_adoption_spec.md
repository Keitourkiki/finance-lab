# Round 4 Verification Panel Adoption Specification

Integration guide for adding the uniform `mc_lab.lab_chrome.render_verification_panel` summary panel to Finance Lab pages, starting with Batch 1 (pages `#01`–`#10`).

**Core invariants:**
- **Additive summary only:** Place the uniform panel at the **top** of each page's existing verification tab/section. Do **not** delete or alter existing detailed tables, plots, formulas, tolerances, or seeds.
- **Real computed values only:** Every `passed`, `expected`, `actual`, and `tolerance` field must come directly from the page's live computation. **Never** hard-code `passed=True` or static benchmark text disconnected from the current run.
- **Zero math or benchmark changes:** Monte Carlo benchmark `10.4205` vs Black–Scholes `10.4506` (`seed=42`, `100_000` paths), Greeks (`delta=0.6368`, `gamma=0.0188`), and all 104+ existing tests must remain bit-for-bit unchanged.
- **No new dependencies:** Uses only `mc_lab.lab_chrome` (Python stdlib + existing Streamlit).

---

## 1. Placement Rule (Tabs, Sections, and Expanders)

Place `render_verification_panel(...)` immediately after the verification computation finishes, at the very top of the existing verification view, directly above the page's existing detailed table/chart breakdown:

- **Inside an existing verification tab (`with tab_verify:`):**
  ```python
  with tab_verify:
      render_verification_panel(
          checks,
          lang=panel_lang,
          show_heading=False,  # Tab label already says Verification / 验证
      )
      # Existing detailed tables, charts, and explanatory notes remain below unchanged.
  ```
  *(Alternatively, pass `container=tab_verify` without opening a new `with` block.)*

- **Inside a standalone verification section (no tab):**
  ```python
  render_verification_panel(
      checks,
      lang=panel_lang,
      show_heading=True,  # Renders uniform "Verification · 验证" / "Verification" / "验证" subheader
  )
  # Existing detailed verification breakdown remains below unchanged.
  ```

- **When a page uses a collapsed/expanded verification box:**
  ```python
  render_verification_panel(
      checks,
      lang=panel_lang,
      use_expander=True,
      expanded=True,
  )
  ```

---

## 2. Wiring Each Page's Existing Language Toggle

Do **not** replace or relocate a page's existing language toggle in Round 4 unless already migrated. Simply map the page's existing language state into `panel_lang`:

| Existing page pattern | Recommended `panel_lang` expression |
| --- | --- |
| Boolean flag `is_zh` (or `lang == "中文"`) | `panel_lang = "zh" if is_zh else "en"` |
| String code `"en"` / `"zh"` | `panel_lang = lang` |
| Radio label `"English"` / `"中文"` | `panel_lang = lang` (`normalize_lang` accepts `"English"` / `"中文"` directly) |
| Page displaying bilingual headings simultaneously | `panel_lang = "bilingual"` |

`render_verification_panel` formats the summary banner, `[PASS]`/`[通过]` badges, check names, and `expected`/`actual`/`tol` labels automatically for `"en"`, `"zh"`, and `"bilingual"`.

---

## 3. Mapping Computed Metrics to `VerificationCheck`

Import `VerificationCheck` and `render_verification_panel` from `mc_lab.lab_chrome`:

```python
from mc_lab.lab_chrome import VerificationCheck, render_verification_panel
```

For each verification check already computed by the page:

| Field | Mapping rule |
| --- | --- |
| `name_en` | Short canonical English check name (see `round4_batch1_checklist.md`). |
| `name_zh` | Matching canonical Chinese check name. |
| `passed` | Exact boolean expression already evaluated by the page (e.g. `abs(err) <= tol` or `american_put >= european_put - 1e-12`). Never hard-code `True`. |
| `expected` | Real reference value or bound (numeric `float`/`int` or formatted string such as `">= 0"`, `f"{bs_price:.4f}"`, `"0"`). |
| `actual` | Real computed value from the current run (numeric `float`/`int` or formatted string such as `f"{mc_price:.4f}"`, `f"{max_rel_err:.2e}"`). |
| `tolerance` | Real tolerance used by the assertion (numeric `1e-8` → rendered as `±1e-08`, or string such as `f"3 SE ({3 * se:.4f})"`). |
| `detail_en` / `detail_zh` | Optional brief context only when helpful (e.g., `"seed=42, N=100k"` / `"种子 42，10 万条路径"`). Keep concise so the panel stays scannable. |

### Reference example (Page `#01 Monte Carlo Pricing`)

```python
checks = [
    VerificationCheck(
        name_en="MC vs Black–Scholes benchmark",
        name_zh="蒙特卡洛与 Black–Scholes 基准",
        passed=bool(abs(mc_price - bs_price) <= 3.0 * std_err),
        expected=bs_price,
        actual=mc_price,
        tolerance=f"3 SE ({3.0 * std_err:.4f})",
    ),
    VerificationCheck(
        name_en="Put–call parity",
        name_zh="看涨–看跌平价检验",
        passed=bool(abs(parity_diff) <= parity_tol),
        expected=parity_rhs,
        actual=parity_lhs,
        tolerance=parity_tol,
    ),
]
all_passed = render_verification_panel(checks, lang=panel_lang, show_heading=False)
```

*Note:* If the page computes a scalar error metric directly (e.g., `round_trip_err = abs(p_recomputed - p_orig)`), pass `expected=0.0`, `actual=round_trip_err`, `tolerance=tol`.

---

## 4. Per-Page Verification Gate (Required Before Landing Each Page)

After wiring `render_verification_panel` into a page, Muse verifies all four checks:

1. **Streamlit `AppTest` in both languages (EN and 中文):**
   - Run `AppTest.from_file("pages/<page>.py").run(timeout=30)` with default English and toggled 中文.
   - Confirm zero exceptions, zero deprecation warnings introduced, and the verification summary banner renders (`checks passed` in EN; `项验证通过` in ZH) with non-zero check count matching the page's checks.
2. **Numerical invariance check:**
   - Confirm displayed benchmark numbers are unchanged (e.g., `#01` still prints `10.4205` vs `10.4506` under default seed 42 / 100k paths; `#02` Greeks still match `0.6368` / `0.0188` and `~1e-8–1e-10` finite-difference errors).
   - Confirm flipping a parameter to an extreme/failing case (or testing a failing `VerificationCheck`) flips the banner to `error` rather than staying green.
3. **Full test suite:**
   ```bash
   python -m pytest tests/
   ```
   All existing tests plus `tests/test_lab_chrome.py` and `tests/test_verification_panel.py` must pass.
4. **Lint check:**
   ```bash
   ruff check mc_lab tests
   ```
   Zero errors in `mc_lab/` and `tests/` (and zero newly introduced warnings on modified pages).
