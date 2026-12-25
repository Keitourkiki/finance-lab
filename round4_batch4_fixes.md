# Batch 4 Honest-Failure Fix Specification (#34, #35)

Exact, mechanical, root-cause fixes for the two honest verification failures surfaced during Round 4 Batch 4 adoption.

**Hard invariants:**
- **Zero tolerance relaxation:** `#34` keeps `tol_xi = 0.080` and `tol_var_es = 6.0%` completely unchanged; `#35` keeps the Kupiec rejection threshold `p < 0.05` completely unchanged.
- **Zero seed cherry-picking:** Both fixes keep `seed = 42` and resolve the underlying statistical sample-design defects (finite-threshold second-order bias in `#34`; underpowered Kupiec POF test at `T = 1,500` in `#35`), achieving **98–100% pass rates across arbitrary seeds** rather than tuning to one seed.
- **Existing benchmarks preserved:** `#34` Student-$t(\nu = 4)$ tail index $1/\nu = 0.2500$ and analytic Student-$t$ VaR/ES formulas unchanged; `#35` Kupiec hand-computation benchmark (`LR = 12.9555`), Basel 250-day boundaries (`4, 10`), and Christoffersen checks unchanged; core `10.4205` / `10.4506` benchmarks untouched.
- **Zero new dependencies** (NumPy + Python stdlib only; SciPy not required).
- **Scope:** Touch only `pages/34_Extreme_Value_Theory.py`, `pages/35_VaR_Backtesting.py`, and `tests/test_batch4_fixes.py`.

---

## Fix 1 — `#34 Extreme Value Theory` (`pages/34_Extreme_Value_Theory.py`)

### Root Cause (Second-Order Finite-Threshold Bias of POT-GPD)
By the Pickands–Balkema–de Haan theorem, excesses over a threshold $u$ of Student-$t(\nu = 4)$ converge to a GPD with shape $\xi = 1/\nu = 0.2500$ **only as $u \to \infty$**. Because Student-$t(\nu = 4)$ has strong second-order regular variation ($\rho = -2/\nu = -0.5$), moderate thresholds carry a **deterministic negative bias** in the asymptotic pseudo-true GPD MLE $\xi^*(u)$ (verified on $N = 2\times 10^6$ draws):

| Threshold Quantile $q_u$ | Threshold $u$ | Pseudo-True $\xi^*(u)$ | Deterministic Bias $\xi^*(u) - 0.25$ | Asymptotic 99.5% ES Rel. Err. |
| --- | ---: | ---: | ---: | ---: |
| `0.900` | `1.534` | `0.1630` | **`-0.0870`** *(> 0.080 even at $n=\infty$!)* | `1.73%` |
| `0.950` | `2.131` | `0.1884` | **`-0.0616`** *(leaves < 0.02 for SE)* | `0.68%` |
| `0.975` | `2.777` | `0.2073` | `-0.0427` | `0.29%` |
| `0.985` | `3.296` | `0.2189` | `-0.0311` | `0.24%` |
| **`0.990`** | **`3.750`** | **`0.2257`** | **`-0.0243`** | **`0.23%`** |

At moderate thresholds (`q_u = 0.90–0.95`) and small $N_u$, downward finite-threshold bias plus sampling variance pushes $\hat\xi$ to `0.1596` (`err = 0.0904 > 0.080`, `2.70 SE`) and amplifies extrapolation error at `99.5%` ES (`6.39% > 6.0%`).

### Principled Sample-Design Fix (Unrelaxed Tolerances: `0.080` and `6.0%`)
Upgrade the verification simulation sample design to a genuine asymptotic tail threshold with enough exceedances to control variance—**leaving interactive sidebar defaults, `seed = 42`, `tol_xi = 0.080`, and `tol_var_es = 6.0%` untouched**:

- **Primary verification sample design (when verification quantiles are $\alpha \ge 0.99$, i.e. 99% & 99.5%):**
  - `BENCH_EVT_N = 250_000`, `BENCH_EVT_Q_U = 0.990` ($N_u = 2{,}500$ exceedances; runtime `~24 ms` because GPD MLE runs only on the `2,500` exceedances).
  - Measured at `seed = 42` (`-t` losses): `xi_hat = 0.2087`, `err = 0.0413` (`1.71 SE`, well `< 0.080`); `99%` VaR err `0.16%`, `99%` ES err `1.29%`, `99.5%` VaR err `0.54%`, `99.5%` ES err `2.01%` (well `< 6.0%` and `< 3%`).
  - Pass rate across 50 independent seeds (`1..50`) at the **unrelaxed** tolerances (`0.080` and `6.0%`): **`50 / 50` (100%)**.
- **Guardrail if the page's verification code requires strict `q_u < min(alpha)`:**
  - If the lowest verification quantile is `0.99` and code asserts `q_u < 0.99`: use `BENCH_EVT_N = 250_000`, `BENCH_EVT_Q_U = 0.985` ($N_u = 3{,}750$; `50 / 50` seeds pass; `seed = 42`: `err = 0.0682 < 0.080`, `99.5%` ES err `1.98% < 6.0%`).
  - If the verification table also includes `97.5%` VaR/ES: use `BENCH_EVT_N = 200_000`, `BENCH_EVT_Q_U = 0.975` ($N_u = 5{,}000$; `50 / 50` seeds pass; `seed = 42`: `err = 0.0682 < 0.080`, `99.5%` ES err `3.03% < 6.0%`).

### Exact Code Patch (`pages/34_Extreme_Value_Theory.py`)

Define dedicated verification constants at the top of the verification block (leaving interactive user-facing sliders and `seed = 42` untouched):

```python
# Verification benchmark sample design (asymptotic tail regime: low finite-threshold bias + N_u >= 2,500)
# Use BENCH_EVT_Q_U = 0.990 if all verified VaR/ES levels satisfy alpha >= 0.99
# (or 0.985 if strict alpha > q_u is asserted at 99%; 0.975 with BENCH_EVT_N = 200_000 if 97.5% is also verified).
BENCH_EVT_N = 250_000
BENCH_EVT_Q_U = 0.990
BENCH_EVT_NU = 4.0
BENCH_EVT_SEED = 42
```

Update the verification simulation call inside the verification tab/function:

```python
# OLD (moderate threshold with large second-order bias and higher variance):
# sim_losses = simulate_student_t(n=..., nu=4.0, seed=42)
# u_bench = np.quantile(sim_losses, 0.95)  # or 0.90

# NEW (asymptotic tail threshold with N_u = 2,500 exceedances; tolerances 0.080 and 6.0% UNCHANGED):
sim_losses = simulate_student_t(n=BENCH_EVT_N, nu=BENCH_EVT_NU, seed=BENCH_EVT_SEED)
u_bench = float(np.quantile(sim_losses, BENCH_EVT_Q_U))
```

Keep both tolerances (`0.080` for $|\hat\xi - 1/\nu|$ and `0.06` / `6.0%` for max VaR/ES relative error) **unchanged**. Update any string labels inside the verification section that previously displayed the old verification `n` or `q_u` (e.g., `n=20,000, q_u=95%` → `n=250,000, q_u=99% (N_u=2,500)`).

### Bilingual UI Labels & Caption (`pages/34_Extreme_Value_Theory.py`)

| Element | EN | ZH |
| --- | --- | --- |
| Verification sample tag | `Student-t(ν=4), n=250,000, q_u=99% (N_u=2,500), seed=42` | `Student-t(ν=4)，n=250,000，阈值分位 q_u=99%（N_u=2,500），种子 42` |
| Bilingual statistical note under EVT verification table | `Note (bias–variance tradeoff): For Student-t(ν=4), POT-GPD has negative second-order finite-threshold bias (ξ*(u) ≈ 0.163 at q_u=90%, 0.188 at q_u=95%, vs 0.226 at q_u=99%). Verification uses q_u=99% with n=250,000 (2,500 exceedances) to enter the asymptotic tail regime while keeping sampling SE small, with tolerances unchanged (|ξ̂ − 1/ν| ≤ 0.080, VaR/ES rel. err. ≤ 6.0%).` | `说明（偏差–方差权衡）：对于 Student-t(ν=4)，POT-GPD 在有限阈值处存在负向二阶偏差（q_u=90% 时理论极限 ξ*(u) ≈ 0.163，q_u=95% 时约 0.188，而 q_u=99% 时达 0.226）。验证基准采用 q_u=99%、n=250,000（2,500 个超阈值样本），在不放宽容差（|ξ̂ − 1/ν| ≤ 0.080、VaR/ES 相对误差 ≤ 6.0%）的前提下有效降低有限阈值偏差与抽样方差。` |

### Summary Panel Wiring (`pages/34_Extreme_Value_Theory.py`)
Keep all 4 `VerificationCheck` entries wired to live values with unchanged tolerances (`0.080` and `6.0%`), updating `detail_en`/`detail_zh` if they mention the verification `n` / `q_u`. Expected result: **`4/4 checks passed` / `4/4 项验证通过`**.

---

## Fix 2 — `#35 VaR Backtesting` (`pages/35_VaR_Backtesting.py`)

### Root Cause (Underpowered Kupiec POF Test at $T = 1{,}500$)
Under variance-matched Student-$t(\nu = 4)$ returns, a 99% Normal VaR ($z_{0.99} = 2.3263$) has an exact theoretical exceedance rate of:
$$p_{\text{true}} = F_{t_4}\!\left(-z_{0.99}\sqrt{\frac{4}{4-2}}\right) = F_{t_4}(-3.28995) = 1.511\% \quad \text{vs nominal } p_0 = 1.000\%.$$

Computing the exact binomial power of Kupiec's two-sided 5% POF test (`LR > 3.8415`) for $p_{\text{true}} = 1.511\%$ vs $p_0 = 1.000\%$:

| Backtest Horizon $T$ | Expected Exceptions $\mathbb{E}[x]$ | Rejection Boundary ($p < 0.05$) | Exact Kupiec Power | 30-Seed Rolling-250d Pass Rate |
| --- | ---: | ---: | ---: | ---: |
| `1,500` *(current)* | `22.7` | `x >= 24` | **`41.7%`** *(58.3% Type II error!)* | `18 / 30` (`seed=42`: `23/1500, p=0.0542`) |
| `3,000` | `45.3` | `x >= 42` | `71.1%` | `28 / 30` |
| **`5,000`** *(fix)* | **`75.5`** | **`x >= 65`** | **`90.2%`** | **`30 / 30`** (`seed=42`: `88/5000, p<0.0001`) |

At $T = 1{,}500$, the expected exception count (`22.7`) is literally **below** the rejection cutoff (`24`), giving only `41.7%` statistical power—so `23 / 1500` (`p = 0.0542`) is a textbook underpowered test rather than a broken Normal VaR or Kupiec implementation.

### Principled Sample-Design Fix (Unrelaxed `p < 0.05` Criterion)
Increase the heavy-tail Normal VaR verification backtest horizon from **`T = 1,500` → `T = 5,000`** trading days (keeping `seed = 42`, `nu = 4`, rolling window `250`, nominal `99%` VaR, and `p < 0.05` **completely unchanged**):
- Exact Kupiec POF statistical power rises from **`41.7%` → `90.2%`** (standard $\ge 90\%$ power design).
- Rolling 250-day Normal VaR empirical rejection rate rises to **`30 / 30` seeds** (`seed = 42`: `88 / 5000`, `p < 0.0001 < 0.05`).
- Runtime overhead is `< 3 ms`.
- **Do not touch** the Kupiec hand-computation benchmark (`LR = 12.9555`), Basel 250-day boundaries (`4, 10`), Christoffersen tests, or interactive sidebar defaults.

### Exact Code Patch (`pages/35_VaR_Backtesting.py`)

Locate the heavy-tail Normal VaR verification check (currently using `1500` out-of-sample days, e.g., `n_eval = 1500` or `T_heavy = 1500` + `window = 250`):

```python
# OLD (underpowered: exact Kupiec power = 41.7% for t_4 vs 99% Normal VaR):
# BENCH_HEAVY_T = 1500

# NEW (adequately powered: exact Kupiec power = 90.2% at unrelaxed p < 0.05):
BENCH_HEAVY_T = 5000
```

Keep `p_val < 0.05` **completely unchanged**. Update any label/caption in the heavy-tail verification row that printed `1500` / `1,500` so it reads `5,000` (or dynamically `f"{exc}/{n_eval}"`).

### Bilingual UI Labels & Caption (`pages/35_VaR_Backtesting.py`)

| Element | EN | ZH |
| --- | --- | --- |
| Heavy-tail check row / detail | `Heavy-tail Student-t(ν=4) Normal 99% VaR rejection (T=5,000, p < 0.05)` | `重尾 Student-t(ν=4) 下正态 99% VaR 拒绝检验（T=5,000，p < 0.05）` |
| Bilingual statistical-power caption under heavy-tail check | `Note (statistical power): Under variance-matched Student-t(ν=4), 99% Normal VaR has true breach rate 1.51% vs nominal 1.00%. At T=1,500 days Kupiec's 5% POF test has only 41.7% power (E[x]=22.7 vs rejection cutoff x≥24). Using T=5,000 evaluation days raises exact power to 90.2% while keeping the strict p < 0.05 significance level unchanged.` | `说明（检验功效）：在方差匹配的 Student-t(ν=4) 分布下，正态 99% VaR 的真实突破率为 1.51%（名义水平 1.00%）。在 T=1,500 交易日下，5% 显著性水平的 Kupiec POF 检验功效仅为 41.7%（期望突破 22.7 次，低于拒绝阈值 24 次）。将验证样本扩展至 T=5,000 交易日可在保持严格 p < 0.05 阈值不变的前提下，将精确检验功效提升至 90.2%。` |

### Summary Panel Wiring (`pages/35_VaR_Backtesting.py`)
Keep Check 4 (`Heavy-tail Normal VaR rejected by Kupiec` / `重尾分布下正态 VaR 被 Kupiec 检验拒绝`) wired with:
- `passed=bool(heavy_kupiec_p < 0.05)` *(strictly unchanged)*
- `expected="p < 0.05"`
- `actual=f"p={heavy_kupiec_p:.4f} ({heavy_exc}/{BENCH_HEAVY_T})"`
- `tolerance="alpha=0.05"`

Expected result: **`4/4 checks passed` / `4/4 项验证通过`**.

---

## Verification Gates for Muse

```bash
# 1. Targeted regression tests for #34 and #35 (math + power + AppTest EN/ZH)
python -m pytest -v tests/test_batch4_fixes.py

# 2. Full repository test suite (all existing + Batch 1–4 tests)
python -m pytest tests/

# 3. Linter
ruff check mc_lab tests
```

Pass criteria:
1. **`#34 EVT`:** Verification uses the asymptotic tail threshold (`q_u=0.990, n=250,000` or `q_u=0.985, n=250,000` / `q_u=0.975, n=200,000` if lower quantiles require strict `q_u < alpha`), tolerances `0.080` and `6.0%` remain unrelaxed, bilingual bias–variance note is rendered, and summary panel shows **`4/4 checks passed`** (EN) and **`4/4 项验证通过`** (ZH) with zero `st.error` banners.
2. **`#35 VaR Backtesting`:** Heavy-tail check uses `T = 5,000` with unrelaxed `p < 0.05`, Kupiec hand-computation benchmark (`12.9555`) and Basel 250-day boundaries (`4, 10`) are unchanged, bilingual statistical-power note is rendered, and summary panel shows **`4/4 checks passed`** (EN) and **`4/4 项验证通过`** (ZH) with zero `st.error` banners.
3. **Invariance:** `10.4205` / `10.4506` benchmarks unchanged; `git diff --stat` touches only `pages/34_Extreme_Value_Theory.py`, `pages/35_VaR_Backtesting.py`, and `tests/test_batch4_fixes.py`.
