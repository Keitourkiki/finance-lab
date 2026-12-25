# Round 4 Batch 2 Adoption Checklist (Pages #11–#20)

Canonical check names (EN / ZH), computed-variable wiring notes, and honest-failure rules for Batch 2 (`#11`–`#20`), aligned with the `README.md` verification column and `round4_adoption_spec.md`.

**Baseline entering Batch 2:** Batch 1 (`#01`–`#10`) landed with `#10` fixed via CN `M=320, N=260` (`3/3` panel pass) and **135 passing tests**.

---

## Placement, Wiring & Honest-Failure Rules

1. **Placement & language wiring (same as Batch 1):**
   - Place `render_verification_panel(checks, lang=panel_lang, show_heading=False)` at the **top** of each page's existing verification tab (or `show_heading=True` if the verification block is a standalone section without a tab).
   - Keep all existing detailed tables, plots, formulas, seeds, and explanatory copy intact below the panel.
   - Wire `panel_lang` directly from the page's existing language toggle (`"zh" if is_zh else "en"`, or pass `"English"` / `"中文"` directly).
2. **Honest-failure discipline (mandatory):**
   - **Never hard-code `passed=True`**, never relax an existing badge/assertion tolerance to make a check turn green, and never cherry-pick or drop a failing sub-check from the summary panel.
   - Map `passed` directly to the exact boolean condition already evaluated by the page's detailed verification table/badges.
   - If any page's existing detailed check fails under default inputs/seeds (as happened on `#10` before its grid fix), **let the summary panel honestly render the failure (`st.error` with the true `k/n` pass count and `❌ [FAIL]`)** and **report the measured numbers, solver settings, and tolerance to KT** for a root-cause fix rather than papering over it.
   - Skip a suggested sub-check only if the page genuinely does not compute that quantity today (do not invent new math in Round 4).

---

## Checklist Table (Pages #11–#20)

| Page | File | Suggested Canonical Checks (EN / ZH) | Computed Wiring Notes | Gate |
| --- | --- | --- | --- | --- |
| **#11 Exotic Options** (`奇异期权（亚式与障碍）`) | `pages/11_Exotic_Options.py` | 1. `Geometric Asian MC vs Kemna–Vorst closed form` / `几何亚式蒙特卡洛与 Kemna–Vorst 闭式解对比`<br>2. `Barrier → vanilla limit (B → ∞)` / `高障碍价下障碍期权收敛至香草期权` | 1. `expected=kv_closed_form`, `actual=mc_geom_asian`, `tolerance=f"{k_se} SE ({k_se*se:.4f})"` (use the page's exact SE multiple and live `passed` flag; include control-variate/Brownian-bridge check if separately badged).<br>2. `expected=vanilla_bs`, `actual=barrier_high_b`, `tolerance=page_tol`, `passed=bool(abs(barrier_high_b - vanilla_bs) <= page_tol)`. | `[ ]` EN AppTest<br>`[ ]` ZH AppTest<br>`[ ]` Numbers unchanged |
| **#12 Interest Rate Swaps** (`利率互换定价`) | `pages/12_Interest_Rate_Swaps.py` | 1. `Par swap NPV = 0` / `平价互换净现值为零`<br>2. `Floating leg = 1 − DF(Tₙ) identity` / `浮动端价值等于 1 − DF(Tₙ) 恒等式`<br>3. `DV01 vs bump-and-reprice` / `DV01 与利率微扰重定价对比` | 1. `expected=0.0`, `actual=par_swap_npv`, `tolerance=page_tol`.<br>2. `expected=1.0 - df_tn`, `actual=float_leg_pv`, `tolerance=page_tol`.<br>3. `expected=dv01_bump`, `actual=dv01_analytic` (or `expected=0.0`, `actual=abs(dv01_analytic - dv01_bump)`), `tolerance=page_tol`. | `[ ]` EN AppTest<br>`[ ]` ZH AppTest<br>`[ ]` Numbers unchanged |
| **#13 Merton Credit Risk** (`默顿结构化信用风险`) | `pages/13_Merton_Credit_Risk.py` | 1. `Calibration reproduces equity value & volatility` / `校准参数还原输入股权价值与波动率`<br>2. `Balance-sheet identity (E + D = V)` / `资产负债恒等式（股权 + 债权 = 资产）` | 1. `expected=0.0`, `actual=max_calib_err` (`~1e-12` benchmark; or split into equity value + equity vol checks if the page badges them separately), `tolerance=page_tol`.<br>2. `expected=asset_value`, `actual=equity_value + debt_value` (or `expected=0.0`, `actual=abs(equity_value + debt_value - asset_value)`), `tolerance=page_tol`. | `[ ]` EN AppTest<br>`[ ]` ZH AppTest<br>`[ ]` Numbers unchanged |
| **#14 Heston Stochastic Volatility** (`Heston 随机波动率模型`) | `pages/14_Heston_Stochastic_Vol.py` | 1. `Lewis vs Gil-Pelaez semi-analytic agreement` / `Lewis 与 Gil-Pelaez 半解析解一致性`<br>2. `Black–Scholes limit (vol-of-vol → 0)` / `波动率的波动率趋零收敛至 Black–Scholes`<br>3. `Heston MC vs semi-analytic within SE` / `Heston 蒙特卡洛与半解析解误差在标准误内` | 1. `expected=gil_pelaez_price`, `actual=lewis_price` (or `expected=0.0`, `actual=abs(lewis_price - gil_pelaez_price)`, `~2e-9`), `tolerance=page_tol`.<br>2. `expected=bs_price`, `actual=heston_zero_vov_price`, `tolerance=page_tol`.<br>3. `expected=semi_analytic_price`, `actual=mc_price`, `tolerance=f"{k_se} SE ({k_se*se:.4f})"`. | `[ ]` EN AppTest<br>`[ ]` ZH AppTest<br>`[ ]` Numbers unchanged |
| **#15 Black-Litterman** (`Black-Litterman 资产配置`) | `pages/15_Black_Litterman.py` | 1. `Implied returns reproduce market weights` / `均衡隐含收益还原市场权重`<br>2. `Zero-confidence limit (posterior → prior)` / `零信心极限（后验收敛至先验）`<br>3. `Full-confidence limit (posterior → view)` / `满信心极限（后验收敛至观点）` | 1. `expected=0.0`, `actual=max_weight_err` (`~1e-16`), `tolerance=page_tol`.<br>2. `expected=0.0`, `actual=zero_conf_diff`, `tolerance=page_tol`.<br>3. `expected=0.0`, `actual=full_conf_diff`, `tolerance=page_tol`. (If checks 2 & 3 are combined into one confidence-limits badge on the page, keep the same single check or match the exact badge count.) | `[ ]` EN AppTest<br>`[ ]` ZH AppTest<br>`[ ]` Numbers unchanged |
| **#16 Longstaff-Schwartz** (`Longstaff-Schwartz 美式期权`) | `pages/16_Longstaff_Schwartz.py` | 1. `LSM vs 2,000-step binomial benchmark (LS2001)` / `LSM 与 2,000 步二叉树基准对比（LS2001）`<br>2. `American LSM ≥ European put` / `美式 LSM 价格不低于欧式看跌` | 1. `expected=tree_price` (`4.487` LS2001 benchmark), `actual=lsm_price` (`4.481` benchmark), `tolerance=f"{k_se} SE ({k_se*se:.4f})"` (wire to page's exact SE criterion).<br>2. `expected=">= 0"`, `actual=lsm_price - euro_put_price`, `passed=bool(lsm_price >= euro_put_price - tol)`. | `[ ]` EN AppTest<br>`[ ]` ZH AppTest<br>`[ ]` Numbers unchanged |
| **#17 Short-Rate Models** (`短期利率模型（Vasicek & CIR）`) | `pages/17_Short_Rate_Models.py` | 1. `MC vs analytic bond price (Vasicek / CIR)` / `蒙特卡洛与解析债券价格对比（Vasicek / CIR）`<br>2. `CIR simulated paths non-negative` / `CIR 模拟利率路径非负性`<br>3. `Long-run yield asymptote` / `长期收益率渐近极限检验` | 1. `expected=analytic_bond_price`, `actual=mc_bond_price` (Vasicek diff `~4e-6`), `tolerance=page_tol` (if Vasicek and CIR are badged separately, include both).<br>2. `expected=">= 0"`, `actual=min_cir_rate`, `passed=bool(min_cir_rate >= 0.0)`.<br>3. `expected=y_inf_analytic`, `actual=y_long_maturity`, `tolerance=page_tol`. | `[ ]` EN AppTest<br>`[ ]` ZH AppTest<br>`[ ]` Numbers unchanged |
| **#18 GARCH Volatility** (`GARCH(1,1) 波动率建模`) | `pages/18_GARCH_Volatility.py` | 1. `MLE parameter recovery (ω, α, β)` / `极大似然参数还原（ω, α, β）`<br>2. `Log-likelihood optimality (LL(θ̂) ≥ LL(θ_true))` / `对数似然最优性（估计点 ≥ 真实参数点）`<br>3. `Multi-step forecast → unconditional variance` / `多步波动率预测收敛至无条件方差` | 1. `expected=true_alpha` (`0.08` benchmark; or max parameter error), `actual=est_alpha` (`0.0801`), `tolerance=page_tol`.<br>2. `expected=f">= {ll_true:.4f}"`, `actual=ll_hat`, `passed=bool(ll_hat >= ll_true - tol)`.<br>3. `expected=uncond_var`, `actual=long_horizon_var`, `tolerance=page_tol`. | `[ ]` EN AppTest<br>`[ ]` ZH AppTest<br>`[ ]` Numbers unchanged |
| **#19 Risk-Neutral Density** (`风险中性密度提取`) | `pages/19_Risk_Neutral_Density.py` | 1. `Risk-neutral density integrates to 1` / `风险中性密度积分为 1`<br>2. `Density mean ≈ forward price` / `密度期望近似等于远期价格`<br>3. `Repricing reproduces input call prices` / `基于提取密度的重定价还原输入看涨期权价` | 1. `expected=1.0`, `actual=density_integral` (`0.9986` on test grid), `tolerance=page_tol`.<br>2. `expected=forward_price`, `actual=density_mean`, `tolerance=page_tol`.<br>3. `expected=0.0`, `actual=max_reprice_err`, `tolerance=page_tol`. | `[ ]` EN AppTest<br>`[ ]` ZH AppTest<br>`[ ]` Numbers unchanged |
| **#20 Merton Jump-Diffusion** (`默顿跳跃扩散模型`) | `pages/20_Merton_Jump_Diffusion.py` | 1. `Black–Scholes limit (λ → 0)` / `零跳跃强度极限（λ → 0 收敛至 Black–Scholes）`<br>2. `Poisson series vs Monte Carlo within SE` / `泊松级数解与蒙特卡洛误差在标准误内` | 1. `expected=bs_price`, `actual=mjd_zero_lambda_price` (exact match), `tolerance=page_tol`.<br>2. `expected=series_price` (`13.358` benchmark), `actual=mc_price` (`13.334 ± 0.068` benchmark), `tolerance=f"{k_se} SE ({k_se*se:.4f})"`. | `[ ]` EN AppTest<br>`[ ]` ZH AppTest<br>`[ ]` Numbers unchanged |

---

## Per-Page Verification Gate & Escalation Protocol

For **every** page `#11`–`#20`:

1. **Dual-language `AppTest` smoke check:**
   - Run `AppTest.from_file("pages/<page>.py").run(timeout=30)` in English and toggled 中文.
   - Confirm zero exceptions, zero new deprecation warnings, and the summary panel renders with the exact count of live checks (`k/n checks passed` in EN; `k/n 项验证通过` in ZH).
2. **Numerical invariance check:**
   - Confirm all displayed benchmark numbers, seeds, and detailed verification tables remain bit-for-bit unchanged.
3. **Failure escalation (if any default check fails):**
   - Do **not** loosen tolerances or hide the failing check.
   - Record the exact failing check name, computed `actual`, `expected`, `tolerance`, and default grid/seed/path parameters, and report to **KT** for a targeted root-cause fix before marking that page complete.

---

## Batch 2 Sign-Off

```bash
python -m pytest tests/
ruff check mc_lab tests
```

- `[ ]` All 10 Batch-2 pages (`#11`–`#20`) wired to `render_verification_panel` using live computed checks only.
- `[ ]` All 10 Batch-2 pages pass `AppTest` in both English and 中文 with zero exceptions.
- `[ ]` Any default-parameter verification failure discovered during adoption is preserved honestly in the UI and escalated to KT.
- `[ ]` Zero formula, seed, or benchmark drift across `#11`–`#20` (and `#01`–`#10`).
- `[ ]` Full test suite passes (`>= 135` tests) and `ruff check mc_lab tests` passes with zero errors.
