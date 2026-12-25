# Round 4 Batch 1 Adoption Checklist (Pages #01–#10)

Canonical check names (EN / ZH) and expected wiring for the first 10 labs, aligned with the `README.md` verification column. Wire every `passed`, `expected`, `actual`, and `tolerance` to the page's real computed variables; skip any optional sub-check if the page does not already compute it rather than inventing new math.

---

## Checklist Table

| Page | File | Suggested Canonical Checks (EN / ZH) | Computed Wiring Notes | Gate |
| --- | --- | --- | --- | --- |
| **#01 Monte Carlo Pricing** | `pages/1_Monte_Carlo_Pricing.py` | 1. `MC vs Black–Scholes benchmark` / `蒙特卡洛与 Black–Scholes 基准`<br>2. `Put–call parity` / `看涨–看跌平价检验` | 1. `expected=bs_price` (`10.4506` default), `actual=mc_price` (`10.4205` default), `tolerance=f"3 SE ({3*se:.4f})"`.<br>2. `expected=S - K*exp(-rT)`, `actual=C - P`, page parity tolerance. | `[ ]` EN AppTest<br>`[ ]` ZH AppTest<br>`[ ]` Numbers unchanged |
| **#02 Greeks Sensitivity** | `pages/2_Greeks_Sensitivity.py` | 1. `Analytic vs finite-difference Greeks` / `解析希腊字母与中心有限差分对比`<br>2. `Hull textbook benchmark` / `Hull 教材基准校验` | 1. Either aggregate `max_rel_err` (`expected=0.0`, `actual=max_rel_err`, `tolerance=tol`) or individual Delta/Gamma/Vega/Theta/Rho checks if already computed separately.<br>2. Wire directly to page's Hull benchmark comparison flag and values. | `[ ]` EN AppTest<br>`[ ]` ZH AppTest<br>`[ ]` Numbers unchanged |
| **#03 Portfolio Risk** | `pages/3_Portfolio_Risk.py` | 1. `Simulated vs analytic portfolio volatility` / `模拟波动率与解析波动率对比`<br>2. `Euler risk-contribution identity` / `欧拉风险贡献加总恒等式`<br>3. `Diversification benefit bound` / `分散化风险降低基准` | 1. `expected=analytic_vol` ($\sqrt{w^\top \Sigma w}$), `actual=sim_vol`, page tolerance.<br>2. `expected=analytic_vol`, `actual=sum(risk_contrib)`, tolerance.<br>3. `passed=bool(port_vol <= weighted_vol + tol)`, `expected=f"<= {weighted_vol:.4f}"`, `actual=port_vol`. | `[ ]` EN AppTest<br>`[ ]` ZH AppTest<br>`[ ]` Numbers unchanged |
| **#04 Bond Pricing & Yield** | `pages/4_Bond_Pricing_Yield.py` | 1. `Price → YTM → price round-trip` / `价格 → 到期收益率 → 价格往返误差`<br>2. `Annuity vs cash-flow DCF identity` / `年金公式与现金流折现一致性`<br>3. `Textbook bond benchmarks` / `教材债券定价基准` | 1. `expected=0.0`, `actual=round_trip_err` (`~1e-11`), page tolerance.<br>2. `expected=dcf_price`, `actual=annuity_price`, page tolerance.<br>3. Wire to page's textbook benchmark error/pass flag. | `[ ]` EN AppTest<br>`[ ]` ZH AppTest<br>`[ ]` Numbers unchanged |
| **#05 Implied Volatility** | `pages/5_Implied_Volatility.py` | 1. `Price → IV → price round-trip` / `价格 → 隐含波动率 → 价格往返误差`<br>2. `Bisection vs Newton–Raphson agreement` / `二分法与牛顿法求解一致性`<br>3. `Benchmark σ = 20% recovery (10.4506)` / `10.4506 基准价反推 20% 波动率` | 1. `expected=market_price`, `actual=repriced`, page tolerance.<br>2. `expected=iv_bisect`, `actual=iv_newton`, page tolerance.<br>3. `expected=0.20`, `actual=recovered_iv`, page tolerance. | `[ ]` EN AppTest<br>`[ ]` ZH AppTest<br>`[ ]` Numbers unchanged |
| **#06 Binomial Tree** | `pages/6_Binomial_Tree.py` | 1. `CRR tree convergence to Black–Scholes` / `CRR 二叉树收敛至 Black–Scholes`<br>2. `American put early-exercise premium ≥ 0` / `美式看跌提前行权溢价非负`<br>3. `Put–call parity on the tree` / `二叉树看涨–看跌平价检验` | 1. `expected=bs_price`, `actual=tree_euro_price`, page tolerance.<br>2. `expected=">= 0"`, `actual=amer_put - euro_put`, `passed=bool(amer_put >= euro_put - tol)`.<br>3. `expected=parity_rhs`, `actual=tree_call - tree_put`, page tolerance. | `[ ]` EN AppTest<br>`[ ]` ZH AppTest<br>`[ ]` Numbers unchanged |
| **#07 Yield Curve Fitting** | `pages/7_Yield_Curve_Fitting.py` | 1. `Noiseless Nelson–Siegel parameter recovery` / `无噪声 Nelson–Siegel 参数还原`<br>2. `Yield curve refit residuals` / `收益率曲线拟合残差检验`<br>3. `Discount-factor monotonicity` / `折现因子单调递减性` | 1. `expected=0.0`, `actual=max_param_err` (`~1e-14`), page tolerance.<br>2. `expected=0.0`, `actual=max_residual` (or RMSE), page tolerance.<br>3. `expected="monotone decreasing"`, `actual=max_df_increase` (or `"True"`/`"False"`), `passed=is_monotone`. | `[ ]` EN AppTest<br>`[ ]` ZH AppTest<br>`[ ]` Numbers unchanged |
| **#08 Option Strategies** | `pages/8_Option_Strategies.py` | 1. `Expiry payoff vs piecewise-linear identity` / `到期损益与解析分段线性公式对比`<br>2. `Strategy value vs sum of leg BS prices` / `组合价值与各腿 Black–Scholes 价格加总` | 1. `expected=0.0`, `actual=max_payoff_err`, page tolerance.<br>2. `expected=sum_leg_bs`, `actual=strategy_value`, page tolerance. | `[ ]` EN AppTest<br>`[ ]` ZH AppTest<br>`[ ]` Numbers unchanged |
| **#09 Efficient Frontier** | `pages/9_Efficient_Frontier.py` | 1. `Analytic frontier vs KKT solution` / `解析有效前沿与 KKT 解一致性`<br>2. `Two-asset closed-form benchmark` / `两资产闭式解基准对比`<br>3. `Portfolio weights sum to 1` / `组合权重加总为 1` | 1. `expected=0.0`, `actual=kkt_diff` (`~1e-16`), page tolerance.<br>2. `expected=closed_form_vol`, `actual=solver_vol`, page tolerance.<br>3. `expected=1.0`, `actual=weight_sum`, page tolerance. | `[ ]` EN AppTest<br>`[ ]` ZH AppTest<br>`[ ]` Numbers unchanged |
| **#10 Finite Difference PDE** | `pages/10_Finite_Difference_PDE.py` | 1. `PDE vs Black–Scholes closed form` / `有限差分 PDE 与 Black–Scholes 闭式解对比`<br>2. `Second-order grid convergence` / `二阶网格收敛性检验`<br>3. `American put ≥ European put` / `美式看跌价格不低于欧式看跌` | 1. `expected=bs_price`, `actual=pde_price`, page tolerance.<br>2. `expected="~2.0"`, `actual=observed_order` (or grid error ratio), page tolerance.<br>3. `expected=">= 0"`, `actual=pde_amer - pde_euro`, `passed=bool(pde_amer >= pde_euro - tol)`. | `[ ]` EN AppTest<br>`[ ]` ZH AppTest<br>`[ ]` Numbers unchanged |

---

## Batch-Level Sign-Off

```bash
python -m pytest tests/
ruff check mc_lab tests
```

- `[ ]` All 10 Batch-1 pages pass `AppTest` in English and 中文.
- `[ ]` Zero formula, seed, or benchmark number drift across `#01`–`#10`.
- `[ ]` `tests/test_lab_chrome.py`, `tests/test_verification_panel.py`, and all existing tests pass.
- `[ ]` `ruff check mc_lab tests` passes with zero errors.
