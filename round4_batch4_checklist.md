# Round 4 Batch 4 Adoption Checklist (Final: Pages #31–#40)

Canonical check names (EN / ZH), computed-variable wiring notes, and honest-failure rules for Batch 4 (`#31`–`#40`), aligned with the `README.md` verification column and `round4_adoption_spec.md`.

**Baseline entering Batch 4:** Batches 1–3 (`#01`–`#30`) landed, `#10`/`#14`/`#17`/`#18`/`#26`/`#27` fixed, and CDF/PDF deduplication Batches 1–3 complete across all 40 pages.

---

## Placement, Wiring & Honest-Failure Rules

1. **Placement & language wiring (same as Batches 1–3):**
   - Place `render_verification_panel(checks, lang=panel_lang, show_heading=False)` at the **top** of each page's existing verification tab (or `show_heading=True` if the verification block is a standalone section without a tab).
   - Keep all existing detailed tables, plots, formulas, seeds, and explanatory copy intact below the panel.
   - Wire `panel_lang` directly from the page's existing language toggle (`"zh" if is_zh else "en"`, or pass `"English"` / `"中文"` directly).
2. **Honest-failure discipline (mandatory):**
   - **Never hard-code `passed=True`**, never relax an existing badge/assertion tolerance to make a check turn green, and never cherry-pick or drop a failing sub-check from the summary panel.
   - Map `passed` directly to the exact boolean condition already evaluated by the page's detailed verification table/badges.
   - If any page's existing detailed check fails under default inputs/seeds (as happened on `#10`, `#14`, `#17`, `#18`, `#26`, `#27` before their root-cause fixes), **let the summary panel honestly render the failure (`st.error` with the true `k/n` pass count and `❌ [FAIL]`)** and **report the measured numbers, solver settings, and tolerance to KT** for a root-cause fix rather than papering over it.
   - Skip a suggested sub-check only if the page genuinely does not compute that quantity today (do not invent new math in Round 4).

---

## Checklist Table (Pages #31–#40)

| Page | File | Suggested Canonical Checks (EN / ZH) | Computed Wiring Notes | Gate |
| --- | --- | --- | --- | --- |
| **#31 Interest Rate Caps & Floors** (`利率上限与下限期权`) | `pages/31_Interest_Rate_Caps.py` | 1. `Cap–floor parity exact` / `利率上限–下限平价精确成立`<br>2. `Calibrated flat vol recovers 20% target` / `校准平波动率还原 20% 目标值`<br>3. `Monte Carlo caplet cross-check` / `蒙特卡洛利率上限期权交叉验证` | 1. `expected=0.0`, `actual=parity_err` (`~1e-18` benchmark), `tolerance=page_tol`.<br>2. `expected=0.20` (or `target_vol`), `actual=calibrated_flat_vol`, `tolerance=page_tol`.<br>3. `expected=black_cap_price`, `actual=mc_cap_price`, `tolerance=f"{k_se} SE ({k_se*se:.4f})"` (wire to page's exact MC criterion). | `[ ]` EN AppTest<br>`[ ]` ZH AppTest<br>`[ ]` Numbers unchanged |
| **#32 Factor Attribution** (`多因子归因分析`) | `pages/32_Factor_Attribution.py` | 1. `OLS betas recover true FF3 loadings` / `OLS 回归贝塔还原真实三因子载荷`<br>2. `Residual orthogonality identity exact` / `残差正交性恒等式精确成立` | 1. `expected="1.1 / 0.5 / -0.3"` (or live `true_betas`), `actual=f"{b_mkt:.3f} / {b_smb:.3f} / {b_hml:.3f}"` (`1.149/0.508/-0.313` benchmark), `tolerance=page_tol` (wire to page's exact SE/abs tolerance).<br>2. `expected=0.0`, `actual=orthogonality_err` (`~1e-18` benchmark), `tolerance=page_tol`. | `[ ]` EN AppTest<br>`[ ]` ZH AppTest<br>`[ ]` Numbers unchanged |
| **#33 Regime Switching** (`马尔可夫区制转换`) | `pages/33_Regime_Switching.py` | 1. `Transition matrix diagonals recover truth (0.95 / 0.98)` / `状态转移矩阵对角线还原真实值（0.95 / 0.98）`<br>2. `State classification accuracy` / `隐含状态识别准确率`<br>3. `Log-likelihood optimality (LL(θ̂) ≥ LL(θ_true))` / `对数似然最优性（估计点 ≥ 真实参数点）` | 1. `expected="0.95 / 0.98"` (or live `true_diag`), `actual=f"{p00_hat:.4f} / {p11_hat:.4f}"`, `tolerance=page_tol`.<br>2. `expected=f">= {acc_tol:.1%}"`, `actual=f"{accuracy:.1%}"` (`95.5%` benchmark), `passed=bool(accuracy >= acc_tol)`.<br>3. `expected=f">= {ll_true:.4f}"`, `actual=ll_hat`, `passed=bool(ll_hat >= ll_true - tol)`. | `[ ]` EN AppTest<br>`[ ]` ZH AppTest<br>`[ ]` Numbers unchanged |
| **#34 Extreme Value Theory** (`极值理论与尾部风险`) | `pages/34_Extreme_Value_Theory.py` | 1. `GPD shape ξ̂ within SE of 1/ν` / `GPD 形状参数 ξ̂ 在理论值 1/ν 标准误内`<br>2. `EVT VaR matches analytic Student-t VaR` / `EVT 在险价值与解析 t 分布 VaR 一致`<br>3. `Expected Shortfall exceeds VaR (ES > VaR)` / `期望亏空严格大于在险价值（ES > VaR）` | 1. `expected=1.0 / nu`, `actual=xi_hat` (`~1.3 SE` benchmark), `tolerance=f"{k_se} SE ({k_se*se_xi:.4f})"`.<br>2. `expected=analytic_t_var`, `actual=evt_var` (`< 3%` rel err benchmark), `tolerance=page_tol`.<br>3. `expected=f"> {evt_var:.4f}"`, `actual=evt_es`, `passed=bool(evt_es > evt_var)`. | `[ ]` EN AppTest<br>`[ ]` ZH AppTest<br>`[ ]` Numbers unchanged |
| **#35 VaR Backtesting** (`VaR 回测与巴塞尔检验`) | `pages/35_VaR_Backtesting.py` | 1. `Kupiec LR statistic matches hand computation` / `Kupiec 似然比统计量与解析手算精确一致`<br>2. `Basel traffic-light 250-day boundaries (4, 10)` / `巴塞尔 250 日交通灯分区边界（4, 10）` | 1. `expected=12.9555` (or live `kupiec_ref`), `actual=kupiec_lr`, `tolerance=page_tol`.<br>2. `expected="(4, 10)"`, `actual=f"({yellow_cut}, {red_cut})"`, `passed=bool(basel_boundaries_ok)` (wire to page's exact boundary check). | `[ ]` EN AppTest<br>`[ ]` ZH AppTest<br>`[ ]` Numbers unchanged |
| **#36 Optimal Execution** (`最优算法执行（Almgren-Chriss）`) | `pages/36_Optimal_Execution.py` | 1. `Analytic sinh trajectory matches QP holdings` / `解析双曲正弦轨迹与二次规划持仓一致`<br>2. `Optimal objective strictly below TWAP` / `最优执行目标函数严格优于 TWAP`<br>3. `Total shares liquidated exact` / `总卖出股数精确守恒` | 1. `expected=0.0`, `actual=max_holdings_diff` (`~2e-9` benchmark), `tolerance=page_tol`.<br>2. `expected=f"< {twap_obj:.4f}"`, `actual=opt_obj`, `passed=bool(opt_obj < twap_obj)`.<br>3. `expected=total_shares`, `actual=shares_sold`, `tolerance=page_tol`. | `[ ]` EN AppTest<br>`[ ]` ZH AppTest<br>`[ ]` Numbers unchanged |
| **#37 Hull–White** (`Hull-White 利率模型`) | `pages/37_Hull_White.py` | 1. `Initial yield-curve repricing exact` / `初始收益率曲线精确重定价`<br>2. `Jamshidian swaption vs Monte Carlo within SE` / `Jamshidian 互换期权解析解与蒙特卡洛误差在标准误内` | 1. `expected=0.0`, `actual=max_curve_err` (`0` benchmark), `tolerance=page_tol`.<br>2. `expected=jamshidian_price`, `actual=mc_swaption_price` (`~0.6 SE` benchmark), `tolerance=f"{k_se} SE ({k_se*se:.4f})"`. | `[ ]` EN AppTest<br>`[ ]` ZH AppTest<br>`[ ]` Numbers unchanged |
| **#38 PCA Yield Curve** (`收益率曲线主成分分析`) | `pages/38_PCA_Yield_Curve.py` | 1. `PC loading correlations recover true factors` / `主成分载荷相关性还原真实三因子`<br>2. `Eigenvalue sum equals covariance trace` / `特征值之和等于协方差矩阵迹`<br>3. `PC hedge variance reduction` / `主成分对冲显著降低组合方差` | 1. `expected="> 0.9998"` (or page threshold), `actual=min_loading_corr`, `passed=bool(min_loading_corr > corr_tol)`.<br>2. `expected=cov_trace`, `actual=eig_sum` (or `expected=0.0`, `actual=abs(eig_sum - cov_trace)`), `tolerance=page_tol`.<br>3. `expected=f">= {hedge_tol:.1%}"`, `actual=f"{var_reduction:.1%}"` (`98.9%` benchmark), `passed=bool(var_reduction >= hedge_tol)`. | `[ ]` EN AppTest<br>`[ ]` ZH AppTest<br>`[ ]` Numbers unchanged |
| **#39 Portfolio Credit Risk** (`投资组合信用风险`) | `pages/39_Portfolio_Credit_Risk.py` | 1. `Expected loss additivity exact` / `预期损失可加性精确成立`<br>2. `Zero-correlation limit (ρ = 0) recovers independent SD` / `零相关极限（ρ = 0）还原独立标准差`<br>3. `Portfolio VaR monotone increasing in ρ` / `组合 VaR 随资产相关性 ρ 单调递增` | 1. `expected=sum_individual_el`, `actual=portfolio_el` (or `expected=0.0`, `actual=el_additivity_err`), `tolerance=page_tol`.<br>2. `expected=indep_sd`, `actual=rho0_sd`, `tolerance=page_tol`.<br>3. `expected="monotone in ρ"`, `actual=var_rho_summary`, `passed=bool(var_monotone_in_rho)`. | `[ ]` EN AppTest<br>`[ ]` ZH AppTest<br>`[ ]` Numbers unchanged |
| **#40 Merton Portfolio Choice** (`默顿最优消费与投资组合`) | `pages/40_Merton_Portfolio_Choice.py` | 1. `Optimal weight π* & consumption κ* match closed forms` / `最优风险权重 π* 与消费率 κ* 匹配闭式解`<br>2. `Certainty-equivalent growth maximized at π*` / `确定性等价增长率在 π* 处取得最大值` | 1. `expected=0.0`, `actual=max_policy_err` (or split `π*` and `κ*` checks if badged separately), `tolerance=page_tol`.<br>2. `expected=ce_at_pi_star`, `actual=max_grid_ce`, `passed=bool(ce_maximized_at_pi_star)`. | `[ ]` EN AppTest<br>`[ ]` ZH AppTest<br>`[ ]` Numbers unchanged |

---

## Per-Page Verification Gate & Escalation Protocol

For **every** page `#31`–`#40`:

1. **Dual-language `AppTest` smoke check:**
   - Run `AppTest.from_file("pages/<page>.py").run(timeout=30)` in English and toggled 中文.
   - Confirm zero exceptions, zero new deprecation warnings, and the summary panel renders with the exact count of live checks (`k/n checks passed` in EN; `k/n 项验证通过` in ZH).
2. **Numerical invariance check:**
   - Confirm all displayed benchmark numbers, seeds, and detailed verification tables remain bit-for-bit unchanged.
3. **Failure escalation (if any default check fails):**
   - Do **not** loosen tolerances or hide the failing check.
   - Record the exact failing check name, computed `actual`, `expected`, `tolerance`, and default grid/seed/path parameters, and report to **KT** for a targeted root-cause fix before marking that page complete.

---

## Batch 4 & Round 4 Final Sign-Off (All 40 Pages)

```bash
python -m pytest tests/
ruff check mc_lab tests
```

- `[ ]` All 10 Batch-4 pages (`#31`–`#40`) wired to `render_verification_panel` using live computed checks only.
- `[ ]` All 40 pages (`#01`–`#40`) now display the uniform Round 4 verification summary panel in both English and 中文.
- `[ ]` Any default-parameter verification failure discovered in Batch 4 is preserved honestly in the UI and escalated to KT.
- `[ ]` Zero formula, seed, or benchmark drift across all 40 pages (including core `10.4205` vs `10.4506`).
- `[ ]` Full test suite passes and `ruff check mc_lab tests` passes with zero errors.