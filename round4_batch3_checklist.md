# Round 4 Batch 3 Adoption Checklist (Pages #21–#30)

Canonical check names (EN / ZH), computed-variable wiring notes, and honest-failure rules for Batch 3 (`#21`–`#30`), aligned with the `README.md` verification column and `round4_adoption_spec.md`.

**Baseline entering Batch 3:** Batches 1–2 (`#01`–`#20`) landed, `#10`/`#14`/`#17`/`#18` fixed, CDF/PDF dedup Batch 1 complete, and **151 passing tests**.

---

## Placement, Wiring & Honest-Failure Rules

1. **Placement & language wiring (same as Batches 1–2):**
   - Place `render_verification_panel(checks, lang=panel_lang, show_heading=False)` at the **top** of each page's existing verification tab (or `show_heading=True` if the verification block is a standalone section without a tab).
   - Keep all existing detailed tables, plots, formulas, seeds, and explanatory copy intact below the panel.
   - Wire `panel_lang` directly from the page's existing language toggle (`"zh" if is_zh else "en"`, or pass `"English"` / `"中文"` directly).
2. **Honest-failure discipline (mandatory):**
   - **Never hard-code `passed=True`**, never relax an existing badge/assertion tolerance to make a check turn green, and never cherry-pick or drop a failing sub-check from the summary panel.
   - Map `passed` directly to the exact boolean condition already evaluated by the page's detailed verification table/badges.
   - If any page's existing detailed check fails under default inputs/seeds (as happened on `#10`, `#14`, `#17`, `#18` before their root-cause fixes), **let the summary panel honestly render the failure (`st.error` with the true `k/n` pass count and `❌ [FAIL]`)** and **report the measured numbers, solver settings, and tolerance to KT** for a root-cause fix rather than papering over it.
   - Skip a suggested sub-check only if the page genuinely does not compute that quantity today (do not invent new math in Round 4).

---

## Checklist Table (Pages #21–#30)

| Page | File | Suggested Canonical Checks (EN / ZH) | Computed Wiring Notes | Gate |
| --- | --- | --- | --- | --- |
| **#21 Gaussian Copula CDO** (`高斯 Copula 与 CDO 定价`) | `pages/21_Gaussian_Copula_CDO.py` | 1. `Tranche ELs sum to portfolio EL (PD × LGD)` / `分层预期损失之和等于组合预期损失（PD × LGD）`<br>2. `Monte Carlo vs semi-analytic agreement` / `蒙特卡洛与半解析解一致性`<br>3. `Correlation monotonicity (senior EL ↑, equity EL ↓)` / `相关性单调性（优先层 EL 上升、股权层 EL 下降）` | 1. `expected=portfolio_el`, `actual=sum_tranche_el` (or `expected=0.0`, `actual=abs(sum_tranche_el - portfolio_el)`), `tolerance=page_tol`.<br>2. `expected=semi_analytic_el`, `actual=mc_el`, `tolerance=f"{k_se} SE ({k_se*se:.4f})"` (or page's exact max-tranche error & tolerance).<br>3. `passed=bool(senior_el_monotone_up and equity_el_monotone_down)` (wire directly to the page's live correlation sweep booleans). | `[ ]` EN AppTest<br>`[ ]` ZH AppTest<br>`[ ]` Numbers unchanged |
| **#22 Variance Swaps** (`方差互换与波动率凸性`) | `pages/22_Variance_Swaps.py` | 1. `Flat-vol log-contract replication strike = σ²` / `平波动率对数合约复制行权方差等于 σ²`<br>2. `MC realized variance matches fair strike` / `蒙特卡洛已实现方差匹配公平方差行权价`<br>3. `Smile convexity raises fair variance strike` / `波动率微笑凸性抬升公平方差行权价` | 1. `expected=sigma**2`, `actual=replicated_var_strike` (`~1e-8` error benchmark), `tolerance=page_tol`.<br>2. `expected=fair_var_strike`, `actual=mc_realized_var`, `tolerance=f"{k_se} SE ({k_se*se:.4f})"`.<br>3. `expected=f"> {flat_var_strike:.6f}"`, `actual=smile_var_strike`, `passed=bool(smile_var_strike > flat_var_strike)`. | `[ ]` EN AppTest<br>`[ ]` ZH AppTest<br>`[ ]` Numbers unchanged |
| **#23 SABR Model** (`SABR 波动率模型`) | `pages/23_SABR_Model.py` | 1. `Calibration recovers synthetic (α, ρ, ν)` / `校准还原合成微笑的真实参数（α, ρ, ν）`<br>2. `Hagan ATM vol matches analytic ATM formula` / `Hagan 平值波动率与解析平值公式一致` | 1. `expected=0.0`, `actual=calib_rmse` (`~1e-17` RMSE on synthetic smile; or max param error if badged that way), `tolerance=page_tol`.<br>2. `expected=analytic_atm_vol`, `actual=hagan_atm_vol` (or `expected=0.0`, `actual=abs(hagan_atm_vol - analytic_atm_vol)`), `tolerance=page_tol`. | `[ ]` EN AppTest<br>`[ ]` ZH AppTest<br>`[ ]` Numbers unchanged |
| **#24 Kelly Criterion** (`凯利准则与资金管理`) | `pages/24_Kelly_Criterion.py` | 1. `Binary Kelly exact match (f* = p − q/b)` / `二元凯利解析解与数值解精确一致（f* = p − q/b）`<br>2. `Normal Kelly matches (μ − r_f) / σ²` / `正态凯利比例等于 (μ − r_f) / σ²`<br>3. `Growth rate ordering (g(full) > g(half) > 0)` / `对数增长率排序（全凯利 > 半凯利 > 0）` | 1. `expected=f_star_analytic`, `actual=f_star_numeric`, `tolerance=page_tol`.<br>2. `expected=(mu - rf) / (sigma**2)`, `actual=normal_kelly_est`, `tolerance=page_tol`.<br>3. `expected="g(full) > g(half) > 0"`, `actual=f"{g_full:.6f} > {g_half:.6f} > 0"`, `passed=bool(g_full > g_half > 0.0)`. | `[ ]` EN AppTest<br>`[ ]` ZH AppTest<br>`[ ]` Numbers unchanged |
| **#25 Pairs Trading** (`协整配对交易`) | `pages/25_Pairs_Trading.py` | 1. `OLS hedge ratio within 3 SE of truth` / `OLS 对冲比率在真实值 3 倍标准误内`<br>2. `ADF test rejects unit root` / `ADF 检验拒绝单位根（存在协整）`<br>3. `Balance-sheet & flow accounting identities` / `资产负债表与现金流勾稽恒等式` | 1. `expected=true_beta`, `actual=est_beta`, `tolerance=f"3 SE ({3*se_beta:.4f})"` (use the page's exact SE multiple).<br>2. `expected=f"< {adf_crit:.2f}"`, `actual=adf_t_stat` (`-5.21` benchmark), `passed=bool(adf_t_stat < adf_crit)`.<br>3. `expected=0.0`, `actual=max_accounting_err` (`< 1e-6` benchmark), `tolerance=page_tol`. | `[ ]` EN AppTest<br>`[ ]` ZH AppTest<br>`[ ]` Numbers unchanged |
| **#26 Real Options** (`实物期权与投资决策`) | `pages/26_Real_Options.py` | 1. `Perpetual trigger matches Dixit–Pindyck closed form` / `永续投资临界值与 Dixit–Pindyck 闭式解精确一致`<br>2. `Finite-horizon trigger below perpetual trigger` / `有限期限投资临界值低于永续临界值`<br>3. `Real option value ≥ static NPV` / `实物期权价值不低于静态净现值（NPV）` | 1. `expected=dp_trigger` (`385.08` benchmark), `actual=lattice_or_num_trigger`, `tolerance=page_tol`.<br>2. `expected=f"< {dp_trigger:.2f}"`, `actual=finite_trigger`, `passed=bool(finite_trigger < dp_trigger)`.<br>3. `expected=f">= {static_npv:.4f}"`, `actual=option_value`, `passed=bool(option_value >= static_npv - tol)`. | `[ ]` EN AppTest<br>`[ ]` ZH AppTest<br>`[ ]` Numbers unchanged |
| **#27 Futures Hedging** (`期货套期保值`) | `pages/27_Futures_Hedging.py` | 1. `Min-variance hedge ratio within SE of truth` / `最小方差对冲比率估计在真实值标准误内`<br>2. `Hedged-variance identity exact` / `对冲后方差分解恒等式精确成立`<br>3. `Hedging effectiveness equals R²` / `套期保值有效性等于回归 R²` | 1. `expected=true_h` (`0.640` benchmark), `actual=h_hat` (`0.629` benchmark), `tolerance=f"{k_se} SE ({k_se*se_h:.4f})"`.<br>2. `expected=0.0`, `actual=var_identity_err` (`~1e-19`), `tolerance=page_tol`.<br>3. `expected=r_squared`, `actual=hedge_effectiveness`, `tolerance=page_tol`. | `[ ]` EN AppTest<br>`[ ]` ZH AppTest<br>`[ ]` Numbers unchanged |
| **#28 Portfolio Insurance** (`投资组合保险（CPPI）`) | `pages/28_Portfolio_Insurance.py` | 1. `CPPI terminal wealth ≥ floor on GBM paths` / `GBM 路径下 CPPI 期末财富不低于保本底线`<br>2. `CPPI multiplier / cushion identity exact` / `CPPI 乘数与缓冲垫恒等式精确成立` | 1. `expected=f">= {floor:.2f}"` (`90` benchmark), `actual=min_terminal_wealth` (`90.79` benchmark), `passed=bool(min_terminal_wealth >= floor - tol)`.<br>2. `expected=0.0`, `actual=multiplier_identity_err`, `tolerance=page_tol`. | `[ ]` EN AppTest<br>`[ ]` ZH AppTest<br>`[ ]` Numbers unchanged |
| **#29 Convertible Bonds** (`可转换债券定价`) | `pages/29_Convertible_Bonds.py` | 1. `Price → bond floor as S → 0` / `股价趋零时可转债价格收敛至纯债底线`<br>2. `Price > conversion value deep ITM` / `深度实值时价格高于转换价值`<br>3. `Price ≥ max(bond floor, conversion value)` / `可转债价格不低于纯债底线与转换价值之大者` | 1. `expected=bond_floor`, `actual=price_s_zero`, `tolerance=page_tol`.<br>2. `expected=f"> {conv_val_itm:.4f}"`, `actual=price_deep_itm`, `passed=bool(price_deep_itm > conv_val_itm)`.<br>3. `expected=">= 0"`, `actual=min_excess_over_lower_bound`, `passed=bool(min_excess_over_lower_bound >= -tol)`. | `[ ]` EN AppTest<br>`[ ]` ZH AppTest<br>`[ ]` Numbers unchanged |
| **#30 CDS Hazard Rate** (`CDS 违约强度与曲线拔靴`) | `pages/30_CDS_Hazard_Rate.py` | 1. `Bootstrapped curve reprices all input par spreads` / `拔靴违约强度曲线精确重定价所有输入平价利差`<br>2. `Survival probability curve monotone decreasing` / `生存概率曲线严格单调递减` | 1. `expected=0.0`, `actual=max_spread_reprice_err` (`~1e-16` benchmark), `tolerance=page_tol`.<br>2. `expected="monotone decreasing"`, `actual=max_step_increase`, `passed=bool(is_monotone_decreasing)`. | `[ ]` EN AppTest<br>`[ ]` ZH AppTest<br>`[ ]` Numbers unchanged |

---

## Per-Page Verification Gate & Escalation Protocol

For **every** page `#21`–`#30`:

1. **Dual-language `AppTest` smoke check:**
   - Run `AppTest.from_file("pages/<page>.py").run(timeout=30)` in English and toggled 中文.
   - Confirm zero exceptions, zero new deprecation warnings, and the summary panel renders with the exact count of live checks (`k/n checks passed` in EN; `k/n 项验证通过` in ZH).
2. **Numerical invariance check:**
   - Confirm all displayed benchmark numbers, seeds, and detailed verification tables remain bit-for-bit unchanged.
3. **Failure escalation (if any default check fails):**
   - Do **not** loosen tolerances or hide the failing check.
   - Record the exact failing check name, computed `actual`, `expected`, `tolerance`, and default grid/seed/path parameters, and report to **KT** for a targeted root-cause fix before marking that page complete.

---

## Batch 3 Sign-Off

```bash
python -m pytest tests/
ruff check mc_lab tests
```

- `[ ]` All 10 Batch-3 pages (`#21`–`#30`) wired to `render_verification_panel` using live computed checks only.
- `[ ]` All 10 Batch-3 pages pass `AppTest` in both English and 中文 with zero exceptions.
- `[ ]` Any default-parameter verification failure discovered during adoption is preserved honestly in the UI and escalated to KT.
- `[ ]` Zero formula, seed, or benchmark drift across `#21`–`#30` (and `#01`–`#20`).
- `[ ]` Full test suite passes (`>= 151` tests) and `ruff check mc_lab tests` passes with zero errors.