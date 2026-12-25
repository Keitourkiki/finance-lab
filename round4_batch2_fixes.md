# Batch 2 Honest-Failure Fix Specification (#14, #17, #18)

Exact, mechanical, root-cause fixes for the three honest verification failures surfaced during Round 4 Batch 2 adoption.

**Hard invariants:**
- No tolerance relaxation without explicit statistical justification stated bilingually in the page UI.
- No seed cherry-picking.
- Existing benchmarks (`10.4205` / `10.4506`, Vasicek diff `~4e-6`, GARCH `LL(θ̂) ≥ LL(θ_true)`, etc.) remain unchanged.
- Zero new dependencies (NumPy + Python stdlib only).
- Touch only `pages/14_Heston_Stochastic_Vol.py`, `pages/17_Short_Rate_Models.py`, `pages/18_GARCH_Volatility.py`, and the new regression test file `tests/test_batch2_fixes.py`.

---

## Fix 1 — `#14 Heston Stochastic Volatility` (`pages/14_Heston_Stochastic_Vol.py`)

### Root Cause
In the Heston model with negative spot–variance correlation ($\rho < 0$), the signed pricing error $C_{\text{Heston}}(\xi) - C_{\text{BS}}$ contains competing odd-order skew ($\propto \rho\xi$) and even-order vol-of-vol convexity ($\propto \xi^2$) terms of opposite sign. As $\xi$ shrinks across `[0.50, 0.20, 0.05, 0.01, 1e-4, 0]`, the signed error crosses zero near $\xi \approx 0.20$, causing $|\text{err}|$ to dip (`0.295957 → 0.010376`) and then rise slightly (`0.021518` at `0.05`) before decaying monotonically to zero (`0.021518 → 0.005333 → 5.59e-05 → 9.48e-10`). Requiring **global** monotonicity of $|\text{err}(\xi)|$ across all 6 points is mathematically false whenever a zero-crossing occurs.

### Principled Fix (Zero Weakening of Actual Limit Checks)
1. **Keep both strict limit checks completely unchanged:**
   - `err(xi = 1e-4) < 1e-3` (measured `5.59e-05`)
   - `err(xi = 0) < 1e-6` (measured `9.48e-10`)
2. **Replace the global monotonicity sub-check with asymptotic small-$\xi$ monotonicity + overall decay:**
   - Small-$\xi$ tail (`xi <= 0.05`, i.e., `[0.05, 0.01, 1e-4, 0]`): strictly non-increasing (`0.021518 > 0.005333 > 5.59e-05 > 9.48e-10`).
   - Overall limit decay: `err(xi=0) < err(xi=1e-4) < err(xi=0.01) < err(xi=0.50)`.

### Exact Code Patch (`pages/14_Heston_Stochastic_Vol.py`)

Locate the BS-limit monotonicity check on the `xi` scan list (e.g., `xi_grid` / `errors`):

```python
# OLD (global monotonicity across all xi values — fails on zero-crossing near xi=0.20):
# is_monotone = all(errs[i] >= errs[i + 1] - 1e-12 for i in range(len(errs) - 1))

# NEW (asymptotic small-xi monotonicity + overall decay; limit checks unchanged):
small_xi_errs = [err for xi_val, err in zip(xi_grid, errs, strict=True) if xi_val <= 0.05]
tail_monotone = (
    len(small_xi_errs) >= 2
    and all(
        small_xi_errs[i] >= small_xi_errs[i + 1] - 1e-12
        for i in range(len(small_xi_errs) - 1)
    )
)
overall_decay = errs[-1] < errs[-2] < errs[0]
bs_limit_monotone_ok = bool(tail_monotone and overall_decay)
```

*(Adapt variable names `xi_grid` / `errs` to the page's exact local names; do not alter the `xi = 1e-4` or `xi = 0` error thresholds.)*

### Bilingual UI Label & Explanation (Old → New)

| Element | EN | ZH |
| --- | --- | --- |
| Sub-badge / check label | `Small-ξ monotone decay (ξ ≤ 0.05) & limit convergence` | `小 ξ 区间单调收敛（ξ ≤ 0.05）与极限逼近` |
| Bilingual caption directly under BS-limit table | `Note: For ρ < 0, skew (∝ ρξ) and vol-of-vol convexity (∝ ξ²) can partially offset at moderate ξ, producing a zero-crossing in signed error; |error| decays monotonically in the asymptotic small-ξ regime (ξ ≤ 0.05) down to < 1e-6 at ξ = 0.` | `说明：当 ρ < 0 时，偏度项（∝ ρξ）与波动率的波动率凸性项（∝ ξ²）在中等 ξ 处可能相互抵消，使带符号误差穿过零点；在渐近小 ξ 区间（ξ ≤ 0.05）内，|误差| 单调递减并于 ξ = 0 处收敛至 < 1e-6。` |

### Summary Panel Wiring
Keep the existing `Black–Scholes limit (vol-of-vol → 0)` `VerificationCheck` wired to the live combined BS-limit boolean (`limit_1e4_ok and limit_0_ok and bs_limit_monotone_ok`), with `expected=bs_price`, `actual=heston_xi0_price`, and the page's existing `1e-6` limit tolerance.

---

## Fix 2 — `#17 Short-Rate Models` (`pages/17_Short_Rate_Models.py`)

### Root Cause
Under default CIR benchmark parameters ($r_0 = 0.03, \kappa = 0.5, \theta = 0.055, \sigma = 0.08, T = 5.0$, `20,000` paths, `120` steps, `seed = 42`), antithetic full-truncation Euler shrinks Monte Carlo sampling SE to `0.000050`, which exposes the $\mathcal{O}(\Delta t)$ Euler mean-reversion drift bias:
- Analytic CIR ZCB: `0.796240`
- Antithetic Euler + trapezoidal MC: `0.795944` (`err = -0.000296 = 5.92 SE > 3.5 SE`)

Relaxing the `3.5 SE` tolerance would hide a real discretization bias.

### Principled Root-Cause Fix: Exact CIR Transition Law (Noncentral Chi-Square)
Replace the CIR full-truncation Euler step with the **exact CIR conditional transition distribution** (Glasserman 2004, Section 3.4):
$$r_{t+\Delta t} \mid r_t \sim c \cdot \chi'^2_{d}(\lambda), \qquad c = \frac{\sigma^2 (1 - e^{-\kappa \Delta t})}{4\kappa}, \quad d = \frac{4\kappa\theta}{\sigma^2}, \quad \lambda = \frac{r_t e^{-\kappa \Delta t}}{c}.$$

- Uses NumPy's built-in `rng.noncentral_chisquare(df, nonc)` (zero new dependencies).
- Eliminates state-transition discretization bias completely: at the exact same defaults (`20,000` paths, `120` steps, `seed = 42`) with trapezoidal integration, **MC = `0.796399` vs analytic `0.796240`, `err = 0.000159 = 0.57 SE` (`<= 3.5 SE`, PASS)** without touching the `3.5 SE` tolerance.
- Strictly preserves $r_t \ge 0$ by distribution support (even when the Feller condition $2\kappa\theta \ge \sigma^2$ is violated), and handles `nonc == 0`, `kappa == 0`, and `sigma == 0` cleanly.
- Leaves the Vasicek simulator and Vasicek benchmark (`~4e-6`) completely untouched.

### Exact Drop-In Function (`pages/17_Short_Rate_Models.py`)

Replace the CIR path simulation body (keeping the page's exact function signature and return shape, e.g., `(times, paths)` or `paths`):

```python
def simulate_cir_exact(
    r0: float,
    kappa: float,
    theta: float,
    sigma: float,
    T: float,
    n_paths: int = 20_000,
    n_steps: int = 120,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate exact CIR short-rate paths via scaled noncentral chi-square transitions."""
    rng = np.random.default_rng(seed)
    dt = T / n_steps
    times = np.linspace(0.0, T, n_steps + 1)
    paths = np.empty((n_paths, n_steps + 1), dtype=float)
    paths[:, 0] = r0

    if sigma == 0.0:
        exp_kdt = math.exp(-kappa * dt)
        for step in range(n_steps):
            paths[:, step + 1] = paths[:, step] * exp_kdt + theta * (1.0 - exp_kdt)
        return times, paths

    exp_kdt = math.exp(-kappa * dt)
    if kappa > 0.0:
        c = (sigma * sigma * (1.0 - exp_kdt)) / (4.0 * kappa)
        df = (4.0 * kappa * theta) / (sigma * sigma)
    else:
        c = 0.25 * sigma * sigma * dt
        df = 0.0

    for step in range(n_steps):
        r_prev = np.maximum(paths[:, step], 0.0)
        nonc = (r_prev * exp_kdt) / c
        pos = nonc > 0.0
        if df > 0.0 and np.all(pos):
            r_next = c * rng.noncentral_chisquare(df, nonc)
        else:
            r_next = np.zeros(n_paths, dtype=float)
            if np.any(pos):
                if df > 0.0:
                    r_next[pos] = c * rng.noncentral_chisquare(df, nonc[pos])
                else:
                    p_cnt = rng.poisson(0.5 * nonc[pos])
                    nz = p_cnt > 0
                    tmp = np.zeros_like(nonc[pos])
                    if np.any(nz):
                        tmp[nz] = c * rng.chisquare(2.0 * p_cnt[nz])
                    r_next[pos] = tmp
            if df > 0.0 and np.any(~pos):
                r_next[~pos] = c * rng.chisquare(df, size=int(np.sum(~pos)))
        paths[:, step + 1] = r_next

    return times, paths
```

**ZCB discounting & SE note:** Because `rng.noncentral_chisquare` does not pair antithetically like Gaussian draws, compute the CIR ZCB MC mean and standard error directly over all `n_paths` trajectories using the trapezoidal integral:

```python
dt = T / n_steps
integrals = 0.5 * dt * np.sum(cir_paths[:, :-1] + cir_paths[:, 1:], axis=1)
disc = np.exp(-integrals)
mc_price = float(np.mean(disc))
mc_se = float(np.std(disc, ddof=1) / math.sqrt(len(disc)))
```

*(If the existing CIR simulator accepted `antithetic: bool = True`, retain the parameter for signature compatibility and document that exact noncentral chi-square sampling is unbiased without Euler drift bias; do not touch the Vasicek simulator or its antithetic SE computation.)*

### Bilingual UI Caption Update (Old → New)
- **EN:** Replace any `"full-truncation Euler"` CIR verification caption with:  
  `"CIR paths are simulated with the exact scaled noncentral chi-square transition law (Glasserman 2004, Sec. 3.4) and trapezoidal discounting, eliminating Euler drift bias while keeping r_t ≥ 0 strictly."`
- **ZH:** Replace any `"全截断 Euler"` CIR 验证说明为：  
  `"CIR 利率路径采用精确缩放非中心卡方转移分布（Glasserman 2004 第 3.4 节）配合梯形法积分折现，消除了 Euler 离散化漂移偏差并严格保证 r_t ≥ 0。"`

### Summary Panel Wiring
Keep `tolerance="3.5 SE"` (unchanged!) and wire `expected=analytic_cir_zcb`, `actual=mc_cir_zcb`, `passed=bool(abs(mc_cir_zcb - analytic_cir_zcb) <= 3.5 * mc_cir_se)`.

---

## Fix 3 — `#18 GARCH Volatility` (`pages/18_GARCH_Volatility.py`)

### Root Cause
At defaults `n = 2000, seed = 42` ($\omega = 10^{-5}, \alpha = 0.08, \beta = 0.88, \alpha+\beta = 0.96$), the MLE estimates are:

| Parameter | True | MLE ($\hat\theta$) | Observed Fisher SE ($\widehat{\text{SE}}$) | $|z| = |\hat\theta - \theta|/\widehat{\text{SE}}$ | Old Fixed Tol |
| --- | --- | --- | --- | --- | --- |
| $\omega$ | `1.00e-5` | `2.025e-5` | `7.054e-6` | **`1.45`** | 60% (`102.5%` FAIL) |
| $\alpha$ | `0.0800` | `0.0964` | `0.0204` | **`0.80`** | 0.030 (`0.0164` PASS) |
| $\beta$ | `0.8800` | `0.8218` | `0.0427` | **`1.36`** | 0.050 (`0.0582` FAIL) |
| $\alpha + \beta$ | `0.9600` | `0.9182` | `0.0292` (delta method) | **`1.43`** | 0.040 (`0.0418` FAIL) |

Every estimate is well inside **1.5 asymptotic standard errors** of the truth. In GARCH(1,1), $\hat\omega$ and $\hat\beta$ are strongly negatively collinear along the near-constant unconditional-variance ridge $\omega / (1 - \alpha - \beta)$, so arbitrary fixed percentage/absolute cutoffs fail routinely at $n = 2000$ even when the MLE is working properly.

### Principled Fix: Observed Fisher-Information Asymptotic SE (`|z| ≤ 3.0` Wald Check)
Keep `n = 2000, seed = 42` defaults unchanged (no seed cherry-picking!), keep the pure-NumPy MLE optimizer unchanged, and evaluate parameter recovery using the **asymptotic normality of GARCH(1,1) MLE** via the observed Fisher information matrix $H(\hat\theta) = \nabla^2 \text{NLL}(\hat\theta)$:
- $\widehat{\text{Cov}}(\hat\theta) = H(\hat\theta)^{-1}$
- $\widehat{\text{SE}}(\hat\alpha + \hat\beta) = \sqrt{\widehat{\text{Var}}(\hat\alpha) + \widehat{\text{Var}}(\hat\beta) + 2\,\widehat{\text{Cov}}(\hat\alpha, \hat\beta)}$ (delta method)
- Acceptance criterion: $|z_i| = |\hat\theta_i - \theta_i| / \widehat{\text{SE}}(\hat\theta_i) \le 3.0$ (99.7% two-sided Wald interval) for $\omega$, $\alpha$, $\beta$, and persistence $\alpha + \beta$.

### Exact Pure-NumPy Helper to Add (`pages/18_GARCH_Volatility.py`)

Add directly below the page's existing `garch_nll` / `fit_garch` functions (zero SciPy dependency):

```python
def garch_mle_asymptotic_se(
    theta_hat: tuple[float, float, float] | np.ndarray,
    returns: np.ndarray,
    nll_fn,
) -> tuple[float, float, float, float]:
    """Compute observed-Fisher asymptotic SEs for (omega, alpha, beta, persistence)."""
    th = np.asarray(theta_hat, dtype=float)
    eps = np.array([max(abs(th[i]) * 1e-3, 1e-8) for i in range(3)], dtype=float)
    f0 = float(nll_fn(th, returns))
    hess = np.zeros((3, 3), dtype=float)

    for i in range(3):
        ei = np.zeros(3, dtype=float)
        ei[i] = eps[i]
        hess[i, i] = (
            float(nll_fn(th + ei, returns))
            - 2.0 * f0
            + float(nll_fn(th - ei, returns))
        ) / (eps[i] ** 2)
        for j in range(i + 1, 3):
            ej = np.zeros(3, dtype=float)
            ej[j] = eps[j]
            mixed = (
                float(nll_fn(th + ei + ej, returns))
                - float(nll_fn(th + ei - ej, returns))
                - float(nll_fn(th - ei + ej, returns))
                + float(nll_fn(th - ei - ej, returns))
            ) / (4.0 * eps[i] * eps[j])
            hess[i, j] = hess[j, i] = mixed

    # Guard against near-singular Hessian on extreme user slider inputs
    try:
        eigvals = np.linalg.eigvalsh(hess)
        cov = np.linalg.inv(hess) if np.all(eigvals > 0.0) else np.linalg.pinv(hess)
    except np.linalg.LinAlgError:
        cov = np.linalg.pinv(hess)

    se_vec = np.sqrt(np.maximum(np.diag(cov), 0.0))
    var_pers = cov[1, 1] + cov[2, 2] + 2.0 * cov[1, 2]
    se_pers = math.sqrt(max(float(var_pers), 0.0))
    return float(se_vec[0]), float(se_vec[1]), float(se_vec[2]), se_pers
```

*(Note: Pass a lambda matching the page's exact NLL signature, e.g., `lambda p, r: garch_neg_loglik(p[0], p[1], p[2], r)`.)*

Replace the 4 fixed-cutoff pass booleans on the parameter-recovery table with:

```python
WALD_Z_TOL = 3.0
se_omega, se_alpha, se_beta, se_pers = garch_mle_asymptotic_se(
    (est_omega, est_alpha, est_beta), returns, nll_wrapper
)
z_omega = abs(est_omega - true_omega) / se_omega if se_omega > 0 else float("inf")
z_alpha = abs(est_alpha - true_alpha) / se_alpha if se_alpha > 0 else float("inf")
z_beta = abs(est_beta - true_beta) / se_beta if se_beta > 0 else float("inf")
z_pers = abs((est_alpha + est_beta) - (true_alpha + true_beta)) / se_pers if se_pers > 0 else float("inf")

omega_ok = z_omega <= WALD_Z_TOL
alpha_ok = z_alpha <= WALD_Z_TOL
beta_ok = z_beta <= WALD_Z_TOL
pers_ok = z_pers <= WALD_Z_TOL
recovery_ok = bool(omega_ok and alpha_ok and beta_ok and pers_ok)
```

Add `SE` and `|z|` columns to the parameter-recovery verification table so users see the actual Fisher SEs alongside point estimates. Keep Check 2 (`LL(θ̂) ≥ LL(θ_true)`) and Check 3 (`forecast → unconditional variance`) completely unchanged.

### Bilingual Statistical Justification Text (Required in Page UI)
- **EN:** `"Statistical criterion (3-SE Wald test): GARCH(1,1) MLEs are asymptotically normal with covariance estimated by the inverse observed Fisher information H(θ̂)⁻¹ (delta method for persistence α+β). Because ω̂ and β̂ are negatively collinear along the unconditional-variance ridge at finite sample sizes (e.g. n = 2,000), recovery is evaluated by |θ̂ − θ| / SE(θ̂) ≤ 3.0 (99.7% confidence band) rather than arbitrary fixed cutoffs."`
- **ZH:** `"统计判定依据（3 倍标准误 Wald 检验）：GARCH(1,1) 极大似然估计量具有渐近正态性，其渐近协方差由观测 Fisher 信息矩阵的逆 H(θ̂)⁻¹ 给出（持续性 α+β 采用 Delta 方法）。由于有限样本下（如 n = 2,000）ω̂ 与 β̂ 沿无条件方差脊线呈强负相关，参数还原检验采用 |θ̂ − θ| / SE(θ̂) ≤ 3.0（99.7% 置信区间），而非固定绝对/百分比阈值。"`

### Summary Panel Wiring
Wire Check 1 (`MLE parameter recovery (ω, α, β, α+β)` / `极大似然参数还原（ω, α, β, α+β）`) with:
- `passed=recovery_ok`
- `expected="<= 3.0 SE"`
- `actual=f"max |z| = {max(z_omega, z_alpha, z_beta, z_pers):.2f} SE"`
- `tolerance="3.0 SE"`

---

## Verification Gates for Muse

```bash
# 1. Targeted regression tests for #14, #17, #18 (math + AppTest EN/ZH)
python -m pytest -v tests/test_batch2_fixes.py

# 2. Full repository test suite (all existing + Batch 1 + Batch 2 tests)
python -m pytest tests/

# 3. Linter
ruff check mc_lab tests
```

Pass criteria:
1. **#14 Heston:** `xi = 1e-4` (`5.59e-05 < 1e-3`) and `xi = 0` (`9.48e-10 < 1e-6`) limits remain unweakened; small-$\xi$ tail (`xi <= 0.05`) is strictly monotone; summary panel passes all checks in EN and 中文; bilingual zero-crossing explanation rendered.
2. **#17 Short-Rate:** Exact CIR transition passes `|MC - Analytic| <= 3.5 SE` at defaults (`20,000` paths, `120` steps, `seed = 42`, `~0.57 SE`), `min(r_t) >= 0` strictly, Vasicek check (`~4e-6`) untouched, `3.5 SE` tolerance untouched; summary panel passes all checks in EN and 中文.
3. **#18 GARCH:** Pure-NumPy observed Fisher SEs give `max |z| <= 1.50 <= 3.0` at defaults (`n = 2000, seed = 42`); LL optimality and forecast convergence unchanged; bilingual 3-SE Wald justification rendered; summary panel passes all checks in EN and 中文.
4. **Invariance:** `10.4205` / `10.4506` benchmarks unchanged; no other pages modified; zero `st.error` banners on `#14`, `#17`, `#18` under dual-language `AppTest`.
