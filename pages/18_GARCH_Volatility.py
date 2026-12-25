import math
import sys
from pathlib import Path

import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from mc_lab.lab_chrome import VerificationCheck, render_verification_panel  # noqa: E402
from mc_lab.state_store import NO_DEFAULT, run_with_state_persistence  # noqa: E402

# R5 cross-page edit persistence allowlist: session key -> default
# (NO_DEFAULT = page init/default applies; "*" = dynamic key prefix;
# language value is carried by canonical flab::lang, default declares style).
PERSISTED_PARAMS = {
    'lang': "en",
    'inp_omega_e5': NO_DEFAULT,
    'inp_alpha': NO_DEFAULT,
    'inp_beta': NO_DEFAULT,
    'inp_n_obs': NO_DEFAULT,
    'inp_seed': NO_DEFAULT,
    'inp_horizon': NO_DEFAULT,
    'lab_n_initialized': NO_DEFAULT,
}

# =============================================================================
# 1. Mathematical Core: GARCH(1,1) Simulation, Pure-NumPy MLE & Forecasting
# =============================================================================

DEFAULT_SEED = 42
TRADING_DAYS = 252.0
LOG_2PI = math.log(2.0 * math.pi)

PRESETS = {
    "equity_standard": {
        "omega_e5": 1.00,   # omega = 1.0e-5 -> uncond ann vol ~ 25.1%
        "alpha": 0.08,
        "beta": 0.88,
        "n_obs": 2000,
    },
    "high_persistence": {
        "omega_e5": 0.50,   # omega = 0.5e-5, alpha+beta = 0.98 -> ann vol ~ 25.1%
        "alpha": 0.06,
        "beta": 0.92,
        "n_obs": 2500,
    },
    "reactive_shock": {
        "omega_e5": 2.00,   # omega = 2.0e-5, higher alpha -> spiky vol clusters
        "alpha": 0.16,
        "beta": 0.78,
        "n_obs": 2000,
    },
    "calm_low_vol": {
        "omega_e5": 0.40,   # omega = 0.4e-5 -> uncond ann vol ~ 14.2%
        "alpha": 0.05,
        "beta": 0.90,
        "n_obs": 2000,
    },
}


def unconditional_variance(omega, alpha, beta):
    """Exact GARCH(1,1) unconditional variance: omega / (1 - alpha - beta)."""
    return float(omega) / (1.0 - float(alpha) - float(beta))


def simulate_garch11(n_obs, omega, alpha, beta, seed=DEFAULT_SEED):
    """
    Simulate zero-mean GARCH(1,1) daily returns with fixed NumPy seed:
        sigma_t^2 = omega + alpha * r_{t-1}^2 + beta * sigma_{t-1}^2
        r_t       = sigma_t * z_t,   z_t ~ i.i.d. N(0, 1)
    """
    n = int(n_obs)
    rng = np.random.default_rng(int(seed))
    z = rng.standard_normal(n)

    sigma2 = np.empty(n, dtype=np.float64)
    returns = np.empty(n, dtype=np.float64)

    h0 = unconditional_variance(omega, alpha, beta)
    sigma2[0] = h0
    returns[0] = math.sqrt(h0) * z[0]

    for t in range(1, n):
        h_t = omega + alpha * (returns[t - 1] * returns[t - 1]) + beta * sigma2[t - 1]
        sigma2[t] = h_t
        returns[t] = math.sqrt(h_t) * z[t]

    return {
        "returns": returns,
        "sigma2": sigma2,
        "sigma": np.sqrt(sigma2),
        "innovations": z,
        "uncond_var": h0,
    }


def garch11_filter_variance(returns, omega, alpha, beta, init_var=None):
    """Filter conditional variance path sigma_t^2 given returns and parameters."""
    r = np.asarray(returns, dtype=np.float64)
    r2 = r * r
    n = len(r)
    h = np.empty(n, dtype=np.float64)
    h[0] = float(np.mean(r2)) if init_var is None else float(init_var)

    for t in range(1, n):
        h[t] = omega + alpha * r2[t - 1] + beta * h[t - 1]
    return h


def garch11_log_likelihood(returns, omega, alpha, beta, init_var=None):
    """Gaussian log-likelihood for GARCH(1,1) returns."""
    if omega <= 0.0 or alpha < 0.0 or beta < 0.0 or (alpha + beta) >= 0.9999:
        return -1e30

    r = np.asarray(returns, dtype=np.float64)
    r2 = r * r
    n = len(r)
    h0 = float(np.mean(r2)) if init_var is None else float(init_var)
    if h0 <= 1e-18:
        return -1e30

    h = np.empty(n, dtype=np.float64)
    h[0] = h0
    for t in range(1, n):
        h_t = omega + alpha * r2[t - 1] + beta * h[t - 1]
        if h_t <= 1e-18:
            return -1e30
        h[t] = h_t

    ll = -0.5 * (n * LOG_2PI + float(np.sum(np.log(h) + r2 / h)))
    return ll if math.isfinite(ll) else -1e30


def _batch_log_likelihood(r2, omegas, alphas, betas, h0):
    """Vectorized Gaussian log-likelihood across a batch of K candidate parameter triples."""
    k = len(omegas)
    n = len(r2)
    h = np.full(k, float(h0), dtype=np.float64)
    ll = -0.5 * (np.log(h) + r2[0] / h)

    for t in range(1, n):
        h = omegas + alphas * r2[t - 1] + betas * h
        ll -= 0.5 * (np.log(h) + r2[t] / h)

    return ll - 0.5 * n * LOG_2PI


def _sigmoid(x):
    if x >= 0.0:
        e = math.exp(-x)
        return 1.0 / (1.0 + e)
    e = math.exp(x)
    return e / (1.0 + e)


def _logit(p):
    p_c = min(1.0 - 1e-10, max(1e-10, float(p)))
    return math.log(p_c / (1.0 - p_c))


def _unconstrained_to_params(u):
    """Map R^3 -> (omega > 0, alpha > 0, beta > 0, alpha + beta < 0.9995)."""
    omega = math.exp(max(-30.0, min(5.0, float(u[0]))))
    persistence = 0.9995 * _sigmoid(float(u[1]))
    alpha_share = _sigmoid(float(u[2]))
    alpha = persistence * alpha_share
    beta = persistence - alpha
    return omega, alpha, beta


def _params_to_unconstrained(omega, alpha, beta):
    """Inverse map from valid GARCH(1,1) parameters to unconstrained R^3."""
    pers = min(0.999, max(1e-4, float(alpha) + float(beta)))
    share = min(1.0 - 1e-4, max(1e-4, float(alpha) / pers))
    return np.array(
        [
            math.log(max(1e-12, float(omega))),
            _logit(pers / 0.9995),
            _logit(share),
        ],
        dtype=np.float64,
    )


def _nelder_mead_minimize(func, x0, step_scales, max_iter=320, tol_f=1e-9, tol_x=1e-7):
    """Pure-NumPy Nelder-Mead simplex optimizer (zero SciPy dependency)."""
    dim = len(x0)
    simplex = np.empty((dim + 1, dim), dtype=np.float64)
    simplex[0] = np.asarray(x0, dtype=np.float64)
    for i in range(dim):
        pt = simplex[0].copy()
        pt[i] += float(step_scales[i])
        simplex[i + 1] = pt

    f_vals = np.array([func(pt) for pt in simplex], dtype=np.float64)

    for _ in range(max_iter):
        order = np.argsort(f_vals)
        simplex = simplex[order]
        f_vals = f_vals[order]

        f_span = float(f_vals[-1] - f_vals[0])
        x_span = float(np.max(np.abs(simplex[1:] - simplex[0])))
        if f_span < tol_f and x_span < tol_x:
            break

        centroid = np.mean(simplex[:-1], axis=0)
        x_refl = centroid + (centroid - simplex[-1])
        f_refl = func(x_refl)

        if f_vals[0] <= f_refl < f_vals[-2]:
            simplex[-1] = x_refl
            f_vals[-1] = f_refl
        elif f_refl < f_vals[0]:
            x_exp = centroid + 2.0 * (x_refl - centroid)
            f_exp = func(x_exp)
            if f_exp < f_refl:
                simplex[-1] = x_exp
                f_vals[-1] = f_exp
            else:
                simplex[-1] = x_refl
                f_vals[-1] = f_refl
        else:
            if f_refl < f_vals[-1]:
                x_con = centroid + 0.5 * (x_refl - centroid)
            else:
                x_con = centroid + 0.5 * (simplex[-1] - centroid)
            f_con = func(x_con)
            if f_con < min(f_refl, f_vals[-1]):
                simplex[-1] = x_con
                f_vals[-1] = f_con
            else:
                for i in range(1, dim + 1):
                    simplex[i] = simplex[0] + 0.5 * (simplex[i] - simplex[0])
                    f_vals[i] = func(simplex[i])

    best_idx = int(np.argmin(f_vals))
    return simplex[best_idx], float(f_vals[best_idx])


@st.cache_data(show_spinner=False)
def fit_garch11_mle(returns_tuple):
    """
    Estimate GARCH(1,1) parameters (omega, alpha, beta) via pure-NumPy MLE:
      Stage 1: Vectorized 2D grid search over (alpha, beta) with variance-targeted omega.
      Stage 2: Local 3D Nelder-Mead refinement over unconstrained (omega, alpha, beta).
    """
    r = np.asarray(returns_tuple, dtype=np.float64)
    r2 = r * r
    sample_var = float(np.mean(r2))

    # Stage 1: Vectorized 2D grid search with variance targeting
    alpha_grid = np.linspace(0.01, 0.28, 16)
    beta_grid = np.linspace(0.55, 0.96, 18)

    cand_a = []
    cand_b = []
    cand_w = []
    for a in alpha_grid:
        for b in beta_grid:
            if a + b <= 0.995:
                cand_a.append(float(a))
                cand_b.append(float(b))
                cand_w.append(max(1e-10, sample_var * (1.0 - float(a) - float(b))))

    cand_a = np.array(cand_a, dtype=np.float64)
    cand_b = np.array(cand_b, dtype=np.float64)
    cand_w = np.array(cand_w, dtype=np.float64)

    grid_lls = _batch_log_likelihood(r2, cand_w, cand_a, cand_b, sample_var)
    best_g = int(np.argmax(grid_lls))
    w_grid = float(cand_w[best_g])
    a_grid = float(cand_a[best_g])
    b_grid = float(cand_b[best_g])
    ll_grid = float(grid_lls[best_g])

    # Stage 2: Local 3D Nelder-Mead refinement in unconstrained space
    def neg_ll(u):
        w_u, a_u, b_u = _unconstrained_to_params(u)
        return -garch11_log_likelihood(r, w_u, a_u, b_u, init_var=sample_var)

    u0 = _params_to_unconstrained(w_grid, a_grid, b_grid)
    u_opt, neg_ll_opt = _nelder_mead_minimize(
        neg_ll, u0, step_scales=[0.20, 0.25, 0.25], max_iter=350, tol_f=1e-9, tol_x=1e-7
    )
    w_hat, a_hat, b_hat = _unconstrained_to_params(u_opt)
    ll_hat = -neg_ll_opt

    # Guarantee refined solution is at least as good as the best grid point
    if ll_grid > ll_hat:
        w_hat, a_hat, b_hat, ll_hat = w_grid, a_grid, b_grid, ll_grid

    filtered_var = garch11_filter_variance(r, w_hat, a_hat, b_hat, init_var=sample_var)
    std_resid = r / np.sqrt(filtered_var)

    return {
        "omega": float(w_hat),
        "alpha": float(a_hat),
        "beta": float(b_hat),
        "persistence": float(a_hat + b_hat),
        "uncond_var": unconditional_variance(w_hat, a_hat, b_hat),
        "ll": float(ll_hat),
        "ll_grid": float(ll_grid),
        "grid_count": int(len(cand_a)),
        "sample_var": sample_var,
        "filtered_var": filtered_var,
        "filtered_vol": np.sqrt(filtered_var),
        "std_resid": std_resid,
    }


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


def forecast_garch11_term_structure(omega, alpha, beta, last_r, last_sigma2, horizon):
    """
    Compute multi-step-ahead GARCH(1,1) variance forecasts h = 1, ..., horizon:
      - Step 1:  sigma_{T+1}^2 = omega + alpha * r_T^2 + beta * sigma_T^2
      - Step h:  sigma_{T+h}^2 = uncond_var + (alpha + beta)^(h - 1) * (sigma_{T+1}^2 - uncond_var)
    Also returns cumulative average variance (term-structure annualized volatility).
    """
    H = max(1, int(horizon))
    pers = float(alpha) + float(beta)
    uncond_v = unconditional_variance(omega, alpha, beta)
    var_1 = float(omega) + float(alpha) * (float(last_r) ** 2) + float(beta) * float(last_sigma2)

    steps = np.arange(1, H + 1, dtype=np.float64)
    fwd_var = uncond_v + (pers ** (steps - 1.0)) * (var_1 - uncond_v)
    cum_avg_var = np.cumsum(fwd_var) / steps

    return {
        "steps": steps,
        "fwd_var": fwd_var,
        "fwd_ann_vol": np.sqrt(fwd_var * TRADING_DAYS),
        "term_ann_vol": np.sqrt(cum_avg_var * TRADING_DAYS),
        "var_1": float(var_1),
        "uncond_var": float(uncond_v),
        "uncond_ann_vol": math.sqrt(uncond_v * TRADING_DAYS),
    }


# =============================================================================
# 2. Bilingual Copy Dictionary (English & Simplified Chinese — Strictly Symmetric)
# =============================================================================

TEXT = {
    "en": {
        "page_title": "#18 · GARCH Volatility",
        "title": "#18 · GARCH Volatility",
        "subtitle": (
            "Simulate daily returns from a GARCH(1,1) process (seed=42), estimate parameters by "
            "pure-NumPy Maximum Likelihood (grid search + Nelder-Mead refinement), plot volatility "
            "forecast term structures converging to unconditional variance, and audit four live checks."
        ),
        "lang_label": "Language / 语言",
        "intro_expander": "Plain-Language Guide: What Is GARCH(1,1) Volatility Modeling?",
        "intro_body": (
            "Financial returns exhibit **volatility clustering**: calm days tend to follow calm days, "
            "and turbulent market shocks tend to cluster together before gradually fading back to normal.\n\n"
            "Bollerslev's **GARCH(1,1)** model captures this with just three parameters $(\\omega, \\alpha, \\beta)$:\n\n"
            "$$\\sigma_t^2 = \\omega + \\alpha r_{t-1}^2 + \\beta \\sigma_{t-1}^2, \\qquad r_t = \\sigma_t \\varepsilon_t, \\quad \\varepsilon_t \\sim \\mathcal{N}(0, 1)$$\n\n"
            "- **$\\omega > 0$**: Baseline variance floor pulling volatility upward from zero.\n"
            "- **$\\alpha \\ge 0$ (ARCH / Shock Reaction)**: How sharply today's variance jumps after a big return surprise $r_{t-1}^2$.\n"
            "- **$\\beta \\ge 0$ (GARCH / Persistence)**: How much of yesterday's variance carries over into today.\n"
            "- **Stationarity ($\\alpha + \\beta < 1$)**: Ensures volatility mean-reverts to the long-run **unconditional variance** "
            "$\\bar{\\sigma}^2 = \\frac{\\omega}{1 - \\alpha - \\beta}$ with half-life $\\frac{\\ln(0.5)}{\\ln(\\alpha + \\beta)}$ days."
        ),
        "sidebar_header": "GARCH(1,1) Simulation & Forecast Controls",
        "presets_label": "Quick Volatility Regime Presets",
        "preset_standard": "Standard Equity GARCH (α+β=0.96)",
        "preset_persist": "High Persistence (α+β=0.98)",
        "preset_reactive": "Reactive Shock Regime (α=0.16)",
        "preset_calm": "Calm Low-Vol Market (~14% Ann.)",
        "sim_header": "True GARCH(1,1) Data-Generating Process",
        "inp_omega": "Baseline ω (× 10⁻⁵)",
        "inp_alpha": "ARCH Shock Parameter α",
        "inp_beta": "GARCH Persistence Parameter β",
        "inp_n_obs": "Simulated Daily Observations (T)",
        "inp_seed": "Random Seed (Fixed)",
        "forecast_header": "Forecast Horizon",
        "inp_horizon": "Forecast Horizon H (trading days)",
        "err_positive_omega": "Baseline parameter ω must be strictly positive (ω > 0).",
        "err_nonneg_ab": "Parameters α and β must be non-negative (α >= 0, β >= 0).",
        "err_stationary": (
            "Stationarity violated: α + β = {pers:.4f} >= 1.0000. "
            "GARCH(1,1) requires α + β < 1 for a finite unconditional variance ω / (1 − α − β). "
            "Lower α or β so α + β < 0.995."
        ),
        "sec1_header": "1. Maximum Likelihood Estimation (Pure-NumPy Grid + Nelder-Mead)",
        "sec1_desc": (
            "Simulates T = {n:,} daily returns (seed={seed}) from the true GARCH(1,1) process, then estimates "
            "(ω̂, α̂, β̂) by Gaussian MLE using a vectorized {grid_n}-point 2D grid search followed by 3D Nelder-Mead refinement."
        ),
        "metric_omega": "Estimated ω̂ (×10⁻⁵)",
        "metric_alpha": "Estimated α̂",
        "metric_beta": "Estimated β̂",
        "metric_pers": "Persistence α̂+β̂",
        "metric_ann_vol": "Uncond. Ann. Vol",
        "metric_halflife": "Vol Half-Life (days)",
        "tbl_param": "Parameter / Quantity",
        "tbl_true": "True DGP",
        "tbl_est": "MLE Estimate",
        "tbl_err": "Abs Error",
        "lbl_p_omega": "ω (Baseline Variance)",
        "lbl_p_alpha": "α (Shock Reaction)",
        "lbl_p_beta": "β (Variance Persistence)",
        "lbl_p_pers": "Persistence (α + β)",
        "lbl_p_uncond_var": "Unconditional Daily Variance ω/(1−α−β)",
        "lbl_p_uncond_vol": "Unconditional Annualized Vol (√252)",
        "lbl_p_halflife": "Variance Shock Half-Life (days)",
        "mle_caption": (
            "Log-Likelihood: Grid Search = {ll_g:,.3f} → Nelder-Mead Refined = {ll_h:,.3f} "
            "(True-Parameter LL = {ll_t:,.3f}) | Standardized Residuals: Mean = {rm:+.4f}, Std = {rs:.4f}"
        ),
        "sec2_header": "2. Simulated Returns & Filtered Conditional Volatility",
        "sec2_desc": (
            "Top: Simulated daily return series showing volatility clustering. "
            "Bottom: True latent annualized volatility vs. MLE-filtered conditional volatility and the long-run unconditional level."
        ),
        "sec3_header": "3. Multi-Step Volatility Forecast Term Structure",
        "sec3_desc": (
            "Projects forward daily variance σ²_{{T+h}} and cumulative term-structure annualized volatility over the next "
            "{h} trading days. Because α̂ + β̂ < 1, forecasts decay exponentially toward the unconditional variance."
        ),
        "forecast_caption": (
            "Current Last-Day Filtered Ann. Vol = {last_v:.2f}% | 1-Step Ahead Ann. Vol = {v1:.2f}% | "
            "Horizon-{h} Forward Ann. Vol = {vh:.2f}% | Long-Run Unconditional Ann. Vol = {vinf:.2f}%"
        ),
        "sec4_header": "4. Verification Panel — Reference Values & Error Checks",
        "verif_intro": (
            "This panel automatically audits four core GARCH(1,1) properties: "
            "(1) MLE parameter recovery of true simulation parameters within 3 asymptotic standard errors (Wald test), "
            "(2) one-step forecast variance matching the exact recursion, "
            "(3) unconditional variance = ω/(1 − α − β) identity, and "
            "(4) log-likelihood at MLE estimates >= log-likelihood at true parameters minus tolerance."
        ),
        "badge_pass": "PASS",
        "badge_fail": "CHECK / FAIL",
        "verif_metric": "Verification Check",
        "verif_ref": "Reference / Target",
        "verif_computed": "Computed Value",
        "verif_error": "Error / Margin",
        "verif_status": "Status",
        "check1_title": "Check 1 — Estimated Parameters Recover True Simulation Parameters",
        "check1_desc": (
            "Compares MLE estimates (ω̂, α̂, β̂) and persistence against true simulation parameters "
            "using observed Fisher-information asymptotic standard errors (|z| <= 3.0 Wald criterion)."
        ),
        "check1_justification": (
            "Statistical criterion (3-SE Wald test): GARCH(1,1) MLEs are asymptotically normal with covariance estimated by the inverse observed Fisher information H(θ̂)⁻¹ (delta method for persistence α+β). Because ω̂ and β̂ are negatively collinear along the unconditional-variance ridge at finite sample sizes (e.g. n = 2,000), recovery is evaluated by |θ̂ − θ| / SE(θ̂) ≤ 3.0 (99.7% confidence band) rather than arbitrary fixed cutoffs."
        ),
        "verif_se": "SE (Fisher)",
        "verif_z": "|z|",
        "lbl_c1_omega": "Baseline ω Recovery (|z| <= 3.0)",
        "lbl_c1_alpha": "ARCH α Recovery (|z| <= 3.0)",
        "lbl_c1_beta": "GARCH β Recovery (|z| <= 3.0)",
        "lbl_c1_pers": "Persistence (α + β) Recovery (|z| <= 3.0)",
        "check2_title": "Check 2 — One-Step Forecast Variance Matches the Recursion",
        "check2_desc": (
            "Verifies σ̂²_{T+1} from the forecast engine against direct manual evaluation of "
            "ω̂ + α̂·r²_T + β̂·σ̂²_T (both for MLE estimates and true parameters)."
        ),
        "lbl_c2_est": "MLE 1-Step Forecast σ̂²_{T+1} vs. ω̂ + α̂·r²_T + β̂·σ̂²_T",
        "lbl_c2_true": "True-Param 1-Step Forecast vs. ω + α·r²_T + β·σ²_T",
        "check3_title": "Check 3 — Unconditional Variance = ω / (1 − α − β) Identity",
        "check3_desc": (
            "Verifies that multi-step forecasts converge to ω/(1 − α − β) at long horizons (h = 1,000 days) "
            "and checks the identity against the empirical sample variance of simulated returns."
        ),
        "lbl_c3_est_lim": "MLE Long-Horizon Forecast σ̂²_{T+1000} vs. ω̂/(1 − α̂ − β̂)",
        "lbl_c3_true_lim": "True-Param Long-Horizon Forecast σ²_{T+1000} vs. ω/(1 − α − β)",
        "lbl_c3_sample": "Empirical Sample Variance (1/T Σ r²_t) vs. True ω/(1 − α − β)",
        "check4_title": "Check 4 — Log-Likelihood at Estimates >= Log-Likelihood at True Parameters",
        "check4_desc": (
            "By definition of Maximum Likelihood, ℓ(ω̂, α̂, β̂) must be greater than or equal to ℓ(ω_true, α_true, β_true) "
            "evaluated on the exact same return sample (up to tiny numerical tolerance 1e-4)."
        ),
        "lbl_c4_ll": "MLE Log-Likelihood ℓ(θ̂) vs. True-Parameter ℓ(θ_true)",
        "lbl_c4_grid": "Refined MLE ℓ(θ̂) vs. Best Coarse-Grid ℓ(θ_grid)",
        "cjk_font_fallback_note": "Note: Plot axes use English/symbolic labels because no CJK font was detected on this system.",
    },
    "zh": {
        "page_title": "#18 · GARCH(1,1) 波动率建模",
        "title": "#18 · GARCH(1,1) 波动率建模",
        "subtitle": (
            "基于固定随机种子（seed=42）模拟 GARCH(1,1) 收益率序列，使用纯 NumPy 极大似然估计（网格搜索 + Nelder-Mead 局部寻优）"
            "反推模型参数，绘制收敛至无条件方差的波动率预测期限结构，并实时核验四项核心检验。"
        ),
        "lang_label": "Language / 语言",
        "intro_expander": "通俗导读：什么是 GARCH(1,1) 条件异方差波动率模型？",
        "intro_body": (
            "真实金融市场收益率具有显著的**波动率聚集（Volatility Clustering）**特征：平静期之后往往仍是平静期，"
            "剧烈震荡之后往往伴随着持续的高波动，随后再逐步衰减回长期常态。\n\n"
            "Bollerslev 提出的 **GARCH(1,1)** 模型仅用三个参数 $(\\omega, \\alpha, \\beta)$ 即可刻画这一动态过程：\n\n"
            "$$\\sigma_t^2 = \\omega + \\alpha r_{t-1}^2 + \\beta \\sigma_{t-1}^2, \\qquad r_t = \\sigma_t \\varepsilon_t, \\quad \\varepsilon_t \\sim \\mathcal{N}(0, 1)$$\n\n"
            "- **$\\omega > 0$**：基准方差下限，防止波动率衰减至零。\n"
            "- **$\\alpha \\ge 0$（ARCH 冲击项）**：衡量昨日收益率平方冲击 $r_{t-1}^2$ 对今日波动率的拉升幅度。\n"
            "- **$\\beta \\ge 0$（GARCH 持续项）**：衡量昨日条件方差延续到今日的惯性权重。\n"
            "- **平稳性条件（$\\alpha + \\beta < 1$）**：确保波动率向长期**无条件方差** $\\bar{\\sigma}^2 = \\frac{\\omega}{1 - \\alpha - \\beta}$ 均值回归，"
            "冲击衰减半衰期为 $\\frac{\\ln(0.5)}{\\ln(\\alpha + \\beta)}$ 个交易日。"
        ),
        "sidebar_header": "GARCH(1,1) 模拟与预测设置",
        "presets_label": "一键载入典型波动率情景",
        "preset_standard": "标准股票 GARCH (α+β=0.96)",
        "preset_persist": "高持续性情景 (α+β=0.98)",
        "preset_reactive": "强冲击反应情景 (α=0.16)",
        "preset_calm": "平稳低波动市场（年化约 14%）",
        "sim_header": "真实 GARCH(1,1) 数据生成参数",
        "inp_omega": "基准项 ω (× 10⁻⁵)",
        "inp_alpha": "ARCH 冲击系数 α",
        "inp_beta": "GARCH 持续系数 β",
        "inp_n_obs": "模拟交易日样本长度 (T)",
        "inp_seed": "固定随机种子 (Seed)",
        "forecast_header": "预测期限设置",
        "inp_horizon": "波动率预测步数 H（交易日）",
        "err_positive_omega": "基准参数 ω 必须严格大于 0（ω > 0）。",
        "err_nonneg_ab": "参数 α 和 β 必须非负（α >= 0, β >= 0）。",
        "err_stationary": (
            "违背平稳性条件：α + β = {pers:.4f} >= 1.0000。"
            "GARCH(1,1) 需要满足 α + β < 1 才存在有限无条件方差 ω / (1 − α − β)。请调低 α 或 β 使 α + β < 0.995。"
        ),
        "sec1_header": "1. 极大似然估计（纯 NumPy 网格搜索 + Nelder-Mead 局部精修）",
        "sec1_desc": (
            "使用固定种子（seed={seed}）模拟 T = {n:,} 个交易日收益率，先在 {grid_n} 个网格点上进行向量化方差目标搜索，"
            "再用三维 Nelder-Mead 单纯形法精修高斯极大似然估计 (ω̂, α̂, β̂)。"
        ),
        "metric_omega": "估计 ω̂ (×10⁻⁵)",
        "metric_alpha": "估计 α̂",
        "metric_beta": "估计 β̂",
        "metric_pers": "持续性 α̂+β̂",
        "metric_ann_vol": "无条件年化波动率",
        "metric_halflife": "冲击半衰期（天）",
        "tbl_param": "参数 / 指标",
        "tbl_true": "真实参数",
        "tbl_est": "MLE 估计值",
        "tbl_err": "绝对误差",
        "lbl_p_omega": "ω（基准方差）",
        "lbl_p_alpha": "α（冲击反应系数）",
        "lbl_p_beta": "β（方差持续系数）",
        "lbl_p_pers": "持续性之和 (α + β)",
        "lbl_p_uncond_var": "无条件日方差 ω/(1−α−β)",
        "lbl_p_uncond_vol": "无条件年化波动率 (√252)",
        "lbl_p_halflife": "方差冲击半衰期（交易日）",
        "mle_caption": (
            "对数似然值：网格搜索 = {ll_g:,.3f} → Nelder-Mead 精修 = {ll_h:,.3f}"
            "（真实参数似然值 = {ll_t:,.3f}）| 标准化残差：均值 = {rm:+.4f}，标准差 = {rs:.4f}"
        ),
        "sec2_header": "2. 模拟日收益率与滤波条件波动率轨迹",
        "sec2_desc": "上图：呈现波动率聚集特征的模拟日收益率；下图：真实隐含年化波动率 vs. MLE 滤波条件波动率及长期无条件水平。",
        "sec3_header": "3. 多步波动率预测期限结构",
        "sec3_desc": "预测未来 {h} 个交易日的远期日方差 σ²_{{T+h}} 与累计平均年化波动率期限结构；由于 α̂ + β̂ < 1，预测值呈指数衰减收敛至无条件方差。",
        "forecast_caption": (
            "末日滤波年化波动率 = {last_v:.2f}% | 1 步预测年化波动率 = {v1:.2f}% | "
            "第 {h} 日远期年化波动率 = {vh:.2f}% | 长期无条件年化波动率 = {vinf:.2f}%"
        ),
        "sec4_header": "4. 数值验证面板 — 参考值与误差校验",
        "verif_intro": (
            "本面板实时检验 GARCH(1,1) 模型的四项核心性质："
            "(1) MLE 估计参数在 3 倍渐近标准误（Wald 检验）内还原真实模拟参数；"
            "(2) 一步向前预测方差精确满足递推公式；"
            "(3) 无条件方差 = ω/(1 − α − β) 恒等式；"
            "(4) 估计参数处的对数似然值不低于真实参数处的对数似然值。"
        ),
        "badge_pass": "通过 PASS",
        "badge_fail": "异常 / 未通过",
        "verif_metric": "校验项 / 指标",
        "verif_ref": "参考值 / 理论目标",
        "verif_computed": "计算结果",
        "verif_error": "误差 / 余量",
        "verif_status": "状态",
        "check1_title": "校验 1 — MLE 估计参数还原真实模拟参数",
        "check1_desc": "使用观测 Fisher 信息渐近标准误对比 MLE 估计值 (ω̂, α̂, β̂) 及持续性与真实数据生成参数（|z| <= 3.0 Wald 判定）。",
        "check1_justification": (
            "统计判定依据（3 倍标准误 Wald 检验）：GARCH(1,1) 极大似然估计量具有渐近正态性，其渐近协方差由观测 Fisher 信息矩阵的逆 H(θ̂)⁻¹ 给出（持续性 α+β 采用 Delta 方法）。由于有限样本下（如 n = 2,000）ω̂ 与 β̂ 沿无条件方差脊线呈强负相关，参数还原检验采用 |θ̂ − θ| / SE(θ̂) ≤ 3.0（99.7% 置信区间），而非固定绝对/百分比阈值。"
        ),
        "verif_se": "标准误 SE（Fisher）",
        "verif_z": "|z|",
        "lbl_c1_omega": "基准项 ω 还原（|z| <= 3.0）",
        "lbl_c1_alpha": "ARCH 系数 α 还原（|z| <= 3.0）",
        "lbl_c1_beta": "GARCH 系数 β 还原（|z| <= 3.0）",
        "lbl_c1_pers": "持续性 (α + β) 还原（|z| <= 3.0）",
        "check2_title": "校验 2 — 一步预测方差精确匹配 GARCH(1,1) 递推公式",
        "check2_desc": "核验预测模块输出的一步预测方差 σ̂²_{T+1} 与直接递推公式 ω̂ + α̂·r²_T + β̂·σ̂²_T 是否完全一致。",
        "lbl_c2_est": "MLE 一步预测 σ̂²_{T+1} vs. ω̂ + α̂·r²_T + β̂·σ̂²_T",
        "lbl_c2_true": "真实参数一步预测 vs. ω + α·r²_T + β·σ²_T",
        "check3_title": "校验 3 — 无条件方差 = ω / (1 − α − β) 恒等式检验",
        "check3_desc": "验证超长期多步预测（h = 1,000 天）精确收敛至 ω/(1 − α − β)，并对比模拟收益率的经验样本方差。",
        "lbl_c3_est_lim": "MLE 超长期预测 σ̂²_{T+1000} vs. ω̂/(1 − α̂ − β̂)",
        "lbl_c3_true_lim": "真实参数超长期预测 σ²_{T+1000} vs. ω/(1 − α − β)",
        "lbl_c3_sample": "经验样本方差 (1/T Σ r²_t) vs. 真实 ω/(1 − α − β)",
        "check4_title": "校验 4 — 估计参数对数似然值 >= 真实参数对数似然值",
        "check4_desc": "根据极大似然定义，在同一组收益率样本上 ℓ(ω̂, α̂, β̂) 必须大于等于 ℓ(ω_true, α_true, β_true)（允许微小数值容差 1e-4）。",
        "lbl_c4_ll": "MLE 对数似然 ℓ(θ̂) vs. 真实参数似然 ℓ(θ_true)",
        "lbl_c4_grid": "精修 MLE ℓ(θ̂) vs. 网格最优 ℓ(θ_grid)",
        "cjk_font_fallback_note": "提示：当前运行环境未检测到中文字体，图表坐标轴自动采用英文与数学符号以避免乱码。",
    },
}


# =============================================================================
# 3. Matplotlib Font Configuration & Plotting Helpers
# =============================================================================

CJK_FONT_CANDIDATES = [
    "PingFang SC",
    "Hiragino Sans GB",
    "Microsoft YaHei",
    "SimHei",
    "Noto Sans CJK SC",
    "Noto Sans SC",
    "WenQuanYi Micro Hei",
    "Source Han Sans SC",
    "STHeiti",
]


def configure_matplotlib_fonts(lang):
    """Configure Matplotlib fonts cleanly and detect whether CJK glyphs are available."""
    plt.rcParams["axes.unicode_minus"] = False
    if lang != "zh":
        plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Helvetica"]
        return False

    available_fonts = {f.name for f in fm.fontManager.ttflist}
    for candidate in CJK_FONT_CANDIDATES:
        if candidate in available_fonts:
            plt.rcParams["font.sans-serif"] = [candidate, "DejaVu Sans"]
            return True

    plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
    return False


def plot_returns_and_vol(sim_res, mle_res, use_zh_labels):
    """Two-row time-series plot of simulated daily returns and true vs filtered volatility."""
    n = len(sim_res["returns"])
    t_idx = np.arange(n)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12.0, 5.8), dpi=120, sharex=True)

    # Top: Daily returns
    ax1.plot(
        t_idx,
        sim_res["returns"] * 100.0,
        color="#475569",
        linewidth=0.75,
        alpha=0.85,
        label=("模拟日收益率 r_t (%)" if use_zh_labels else "Simulated Daily Returns r_t (%)"),
    )
    ax1.axhline(0.0, color="#111827", linewidth=0.8)
    ax1.set_title(
        "GARCH(1,1) 模拟日收益率与波动率聚集"
        if use_zh_labels
        else "Simulated GARCH(1,1) Daily Returns (Volatility Clustering)",
        fontsize=11,
        fontweight="bold",
    )
    ax1.set_ylabel("日收益率 (%)" if use_zh_labels else "Daily Return (%)")
    ax1.grid(True, linestyle=":", alpha=0.55)
    ax1.legend(loc="upper right", frameon=True, fontsize=8.3)

    # Bottom: Annualized volatility
    true_ann = sim_res["sigma"] * math.sqrt(TRADING_DAYS) * 100.0
    filt_ann = mle_res["filtered_vol"] * math.sqrt(TRADING_DAYS) * 100.0
    uncond_ann = math.sqrt(mle_res["uncond_var"] * TRADING_DAYS) * 100.0

    ax2.plot(
        t_idx,
        true_ann,
        color="#2563EB",
        linewidth=1.6,
        alpha=0.90,
        label=("真实条件年化波动率" if use_zh_labels else "True Conditional Ann. Vol"),
    )
    ax2.plot(
        t_idx,
        filt_ann,
        color="#DC2626",
        linewidth=1.3,
        linestyle="--",
        alpha=0.88,
        label=("MLE 滤波条件年化波动率" if use_zh_labels else "MLE-Filtered Conditional Ann. Vol"),
    )
    ax2.axhline(
        uncond_ann,
        color="#059669",
        linestyle=":",
        linewidth=1.6,
        label=(f"MLE 无条件波动率 = {uncond_ann:.2f}%" if use_zh_labels else f"MLE Unconditional Vol = {uncond_ann:.2f}%"),
    )
    ax2.set_title(
        "真实 vs. MLE 滤波条件年化波动率 (%)"
        if use_zh_labels
        else "True vs. MLE-Filtered Conditional Annualized Volatility (%)",
        fontsize=11,
        fontweight="bold",
    )
    ax2.set_xlabel("交易日 t" if use_zh_labels else "Trading Day (t)")
    ax2.set_ylabel("年化波动率 (%)" if use_zh_labels else "Annualized Vol (%)")
    ax2.grid(True, linestyle=":", alpha=0.55)
    ax2.legend(loc="upper right", frameon=True, fontsize=8.3)

    fig.tight_layout()
    return fig


def plot_forecast_term_structure(fc_est, fc_true, use_zh_labels):
    """Dual-panel forecast plot: (Left) Daily variance convergence; (Right) Annualized vol term structure."""
    steps = fc_est["steps"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.3), dpi=120)

    # Left: Daily variance forecast converging to unconditional variance
    ax1.plot(
        steps,
        fc_est["fwd_var"] * 1e4,
        color="#2563EB",
        linewidth=2.3,
        label=("MLE 远期日方差预测 σ̂²_{T+h}" if use_zh_labels else "MLE Forward Daily Variance σ̂²_{T+h}"),
    )
    ax1.plot(
        steps,
        fc_true["fwd_var"] * 1e4,
        color="#7C3AED",
        linewidth=1.8,
        linestyle="--",
        label=("真实参数远期方差预测" if use_zh_labels else "True-Param Forward Variance"),
    )
    ax1.axhline(
        fc_est["uncond_var"] * 1e4,
        color="#059669",
        linestyle=":",
        linewidth=1.7,
        label=(
            f"MLE 无条件方差 = {fc_est['uncond_var'] * 1e4:.3f} (×10⁻⁴)"
            if use_zh_labels
            else f"MLE Uncond. Var = {fc_est['uncond_var'] * 1e4:.3f} (×10⁻⁴)"
        ),
    )
    ax1.set_title(
        "多步日方差预测收敛至无条件方差"
        if use_zh_labels
        else "Multi-Step Variance Forecast Converging to Unconditional",
        fontsize=10.8,
        fontweight="bold",
    )
    ax1.set_xlabel("预测步数 h（交易日）" if use_zh_labels else "Forecast Horizon h (Trading Days)")
    ax1.set_ylabel("日方差 (× 10⁻⁴)" if use_zh_labels else "Daily Variance (× 10⁻⁴)")
    ax1.grid(True, linestyle=":", alpha=0.55)
    ax1.legend(frameon=True, fontsize=8.0)

    # Right: Annualized forward vol & cumulative term-structure vol
    ax2.plot(
        steps,
        fc_est["fwd_ann_vol"] * 100.0,
        color="#2563EB",
        linewidth=2.2,
        label=("远期瞬时年化波动率" if use_zh_labels else "Forward Daily Ann. Vol"),
    )
    ax2.plot(
        steps,
        fc_est["term_ann_vol"] * 100.0,
        color="#DC2626",
        linewidth=2.2,
        linestyle="--",
        label=("累计平均期限结构波动率" if use_zh_labels else "Cumulative Term-Structure Vol"),
    )
    ax2.axhline(
        fc_est["uncond_ann_vol"] * 100.0,
        color="#059669",
        linestyle=":",
        linewidth=1.7,
        label=(
            f"长期无条件年化波动率 = {fc_est['uncond_ann_vol'] * 100.0:.2f}%"
            if use_zh_labels
            else f"Long-Run Uncond. Vol = {fc_est['uncond_ann_vol'] * 100.0:.2f}%"
        ),
    )
    ax2.set_title(
        "年化波动率预测期限结构 (%)"
        if use_zh_labels
        else "Annualized Volatility Forecast Term Structure (%)",
        fontsize=10.8,
        fontweight="bold",
    )
    ax2.set_xlabel("预测步数 h（交易日）" if use_zh_labels else "Forecast Horizon h (Trading Days)")
    ax2.set_ylabel("年化波动率 (%)" if use_zh_labels else "Annualized Volatility (%)")
    ax2.grid(True, linestyle=":", alpha=0.55)
    ax2.legend(frameon=True, fontsize=8.0)

    fig.tight_layout()
    return fig


# =============================================================================
# 4. Pure-Markdown Table Helper (Zero pandas Dependency)
# =============================================================================

def render_markdown_table(headers, rows, alignments=None):
    """Render a Markdown table without pandas."""
    if alignments is None:
        alignments = ["left"] * len(headers)

    align_tokens = []
    for align in alignments:
        if align == "right":
            align_tokens.append("---:")
        elif align == "center":
            align_tokens.append(":---:")
        else:
            align_tokens.append(":---")

    lines = [
        "| " + " | ".join(str(h) for h in headers) + " |",
        "| " + " | ".join(align_tokens) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(cell) for cell in row) + " |")

    st.markdown("\n".join(lines))


# =============================================================================
# 5. Session State Initialization & Preset Callbacks
# =============================================================================

def apply_preset(preset_key):
    cfg = PRESETS[preset_key]
    st.session_state["inp_omega_e5"] = float(cfg["omega_e5"])
    st.session_state["inp_alpha"] = float(cfg["alpha"])
    st.session_state["inp_beta"] = float(cfg["beta"])
    st.session_state["inp_n_obs"] = int(cfg["n_obs"])


def init_session_state():
    """Initialize all persistent widget defaults cleanly."""
    if "lang" not in st.session_state:
        st.session_state["lang"] = "en"
    if "inp_seed" not in st.session_state:
        st.session_state["inp_seed"] = DEFAULT_SEED
    if "inp_horizon" not in st.session_state:
        st.session_state["inp_horizon"] = 120
    if "lab_n_initialized" not in st.session_state:
        apply_preset("equity_standard")
        st.session_state["lab_n_initialized"] = True


def cb_load_preset(preset_key):
    apply_preset(preset_key)


# =============================================================================
# 6. Main Streamlit Application
# =============================================================================

def main():
    st.set_page_config(
        page_title="#18 · GARCH Volatility",
        page_icon="📈",
        layout="wide",
    )
    init_session_state()

    header_col, lang_col = st.columns([4.2, 1.3])
    with lang_col:
        st.radio(
            TEXT[st.session_state["lang"]]["lang_label"],
            options=["en", "zh"],
            format_func=lambda x: "English" if x == "en" else "中文",
            horizontal=True,
            key="lang",
        )

    lang = st.session_state["lang"]
    t = TEXT[lang]
    use_zh_plot = configure_matplotlib_fonts(lang)

    with header_col:
        st.title(t["title"])
        st.caption(t["subtitle"])

    with st.expander(t["intro_expander"], expanded=False):
        st.markdown(t["intro_body"])

    # -------------------------------------------------------------------------
    # Sidebar Controls
    # -------------------------------------------------------------------------
    with st.sidebar:
        st.header(t["sidebar_header"])

        st.markdown(f"**{t['presets_label']}**")
        st.button(t["preset_standard"], on_click=cb_load_preset, args=("equity_standard",))
        st.button(t["preset_persist"], on_click=cb_load_preset, args=("high_persistence",))
        st.button(t["preset_reactive"], on_click=cb_load_preset, args=("reactive_shock",))
        st.button(t["preset_calm"], on_click=cb_load_preset, args=("calm_low_vol",))

        st.divider()
        st.subheader(t["sim_header"])
        st.number_input(
            t["inp_omega"],
            min_value=0.05,
            max_value=50.0,
            step=0.10,
            format="%.2f",
            key="inp_omega_e5",
        )
        st.slider(t["inp_alpha"], min_value=0.01, max_value=0.30, step=0.01, key="inp_alpha")
        st.slider(t["inp_beta"], min_value=0.50, max_value=0.96, step=0.01, key="inp_beta")
        st.slider(t["inp_n_obs"], min_value=500, max_value=5000, step=250, key="inp_n_obs")
        st.number_input(t["inp_seed"], min_value=0, max_value=999999, step=1, key="inp_seed")

        st.divider()
        st.subheader(t["forecast_header"])
        st.slider(t["inp_horizon"], min_value=20, max_value=252, step=10, key="inp_horizon")

    omega_true = float(st.session_state["inp_omega_e5"]) * 1e-5
    alpha_true = float(st.session_state["inp_alpha"])
    beta_true = float(st.session_state["inp_beta"])
    n_obs = int(st.session_state["inp_n_obs"])
    seed = int(st.session_state["inp_seed"])
    horizon = int(st.session_state["inp_horizon"])

    # Friendly Input Validation
    if omega_true <= 0.0:
        st.error(t["err_positive_omega"])
        return
    if alpha_true < 0.0 or beta_true < 0.0:
        st.error(t["err_nonneg_ab"])
        return
    pers_true = alpha_true + beta_true
    if pers_true >= 0.995:
        st.error(t["err_stationary"].format(pers=pers_true))
        return

    # -------------------------------------------------------------------------
    # Core Computations: Simulate, Fit MLE, Forecast Term Structure
    # -------------------------------------------------------------------------
    sim_res = simulate_garch11(n_obs, omega_true, alpha_true, beta_true, seed=seed)
    mle_res = fit_garch11_mle(tuple(sim_res["returns"].tolist()))

    ll_true = garch11_log_likelihood(
        sim_res["returns"], omega_true, alpha_true, beta_true, init_var=mle_res["sample_var"]
    )

    fc_est = forecast_garch11_term_structure(
        mle_res["omega"],
        mle_res["alpha"],
        mle_res["beta"],
        sim_res["returns"][-1],
        mle_res["filtered_var"][-1],
        horizon=horizon,
    )
    fc_true = forecast_garch11_term_structure(
        omega_true,
        alpha_true,
        beta_true,
        sim_res["returns"][-1],
        sim_res["sigma2"][-1],
        horizon=horizon,
    )

    # -------------------------------------------------------------------------
    # Section 1: MLE Results & Parameter Comparison
    # -------------------------------------------------------------------------
    st.header(t["sec1_header"])
    st.markdown(
        t["sec1_desc"].format(n=n_obs, seed=seed, grid_n=mle_res["grid_count"])
    )

    hl_true = math.log(0.5) / math.log(pers_true)
    hl_est = math.log(0.5) / math.log(mle_res["persistence"])
    uncond_vol_true = math.sqrt(sim_res["uncond_var"] * TRADING_DAYS) * 100.0
    uncond_vol_est = math.sqrt(mle_res["uncond_var"] * TRADING_DAYS) * 100.0

    m1, m2, m3, m4, m5, m6 = st.columns(6)
    m1.metric(t["metric_omega"], f"{mle_res['omega'] * 1e5:.3f}")
    m2.metric(t["metric_alpha"], f"{mle_res['alpha']:.4f}")
    m3.metric(t["metric_beta"], f"{mle_res['beta']:.4f}")
    m4.metric(t["metric_pers"], f"{mle_res['persistence']:.4f}")
    m5.metric(t["metric_ann_vol"], f"{uncond_vol_est:.2f}%")
    m6.metric(t["metric_halflife"], f"{hl_est:.1f}")

    render_markdown_table(
        [t["tbl_param"], t["tbl_true"], t["tbl_est"], t["tbl_err"]],
        [
            [
                t["lbl_p_omega"],
                f"{omega_true:.6e}",
                f"{mle_res['omega']:.6e}",
                f"{abs(mle_res['omega'] - omega_true):.2e}",
            ],
            [
                t["lbl_p_alpha"],
                f"{alpha_true:.5f}",
                f"{mle_res['alpha']:.5f}",
                f"{abs(mle_res['alpha'] - alpha_true):.5f}",
            ],
            [
                t["lbl_p_beta"],
                f"{beta_true:.5f}",
                f"{mle_res['beta']:.5f}",
                f"{abs(mle_res['beta'] - beta_true):.5f}",
            ],
            [
                t["lbl_p_pers"],
                f"{pers_true:.5f}",
                f"{mle_res['persistence']:.5f}",
                f"{abs(mle_res['persistence'] - pers_true):.5f}",
            ],
            [
                t["lbl_p_uncond_var"],
                f"{sim_res['uncond_var']:.6e}",
                f"{mle_res['uncond_var']:.6e}",
                f"{abs(mle_res['uncond_var'] - sim_res['uncond_var']):.2e}",
            ],
            [
                t["lbl_p_uncond_vol"],
                f"{uncond_vol_true:.3f}%",
                f"{uncond_vol_est:.3f}%",
                f"{abs(uncond_vol_est - uncond_vol_true):.3f}%",
            ],
            [
                t["lbl_p_halflife"],
                f"{hl_true:.2f}",
                f"{hl_est:.2f}",
                f"{abs(hl_est - hl_true):.2f}",
            ],
        ],
        alignments=["left", "right", "right", "right"],
    )

    st.caption(
        t["mle_caption"].format(
            ll_g=mle_res["ll_grid"],
            ll_h=mle_res["ll"],
            ll_t=ll_true,
            rm=float(np.mean(mle_res["std_resid"])),
            rs=float(np.std(mle_res["std_resid"], ddof=1)),
        )
    )

    st.divider()

    # -------------------------------------------------------------------------
    # Section 2: Simulated Returns & Conditional Volatility Plot
    # -------------------------------------------------------------------------
    st.header(t["sec2_header"])
    st.markdown(t["sec2_desc"])

    fig_ts = plot_returns_and_vol(sim_res, mle_res, use_zh_plot)
    st.pyplot(fig_ts)
    plt.close(fig_ts)

    st.divider()

    # -------------------------------------------------------------------------
    # Section 3: Volatility Forecast Term Structure
    # -------------------------------------------------------------------------
    st.header(t["sec3_header"])
    st.markdown(t["sec3_desc"].format(h=horizon))

    fig_fc = plot_forecast_term_structure(fc_est, fc_true, use_zh_plot)
    st.pyplot(fig_fc)
    plt.close(fig_fc)

    last_ann_vol = float(mle_res["filtered_vol"][-1]) * math.sqrt(TRADING_DAYS) * 100.0
    st.caption(
        t["forecast_caption"].format(
            last_v=last_ann_vol,
            v1=float(fc_est["fwd_ann_vol"][0]) * 100.0,
            h=horizon,
            vh=float(fc_est["fwd_ann_vol"][-1]) * 100.0,
            vinf=fc_est["uncond_ann_vol"] * 100.0,
        )
    )

    if lang == "zh" and not use_zh_plot:
        st.caption(t["cjk_font_fallback_note"])

    st.divider()

    # -------------------------------------------------------------------------
    # Section 4: Verification Panel (4 Required Checks)
    # -------------------------------------------------------------------------
    st.header(t["sec4_header"])
    st.markdown(t["verif_intro"])

    # Round 4 uniform summary panel: slot reserved at the top of this section,
    # filled at the end once every detailed check below has been computed.
    verification_panel_slot = st.empty()

    # --- Check 1: Estimated Parameters Recover True Simulation Parameters ---
    st.subheader(t["check1_title"])
    st.caption(t["check1_desc"])

    # Wald recovery check: observed Fisher-information asymptotic SEs.
    # scale_t is retained for the Check 3 empirical sample-variance bound.
    scale_t = math.sqrt(2000.0 / float(n_obs))

    err_a = abs(mle_res["alpha"] - alpha_true)
    err_b = abs(mle_res["beta"] - beta_true)
    err_p = abs(mle_res["persistence"] - pers_true)

    WALD_Z_TOL = 3.0

    def nll_wrapper(params, rets):
        return -garch11_log_likelihood(
            rets,
            float(params[0]),
            float(params[1]),
            float(params[2]),
            init_var=mle_res["sample_var"],
        )

    se_omega, se_alpha, se_beta, se_pers = garch_mle_asymptotic_se(
        (mle_res["omega"], mle_res["alpha"], mle_res["beta"]),
        sim_res["returns"],
        nll_wrapper,
    )
    z_omega = abs(mle_res["omega"] - omega_true) / se_omega if se_omega > 0 else float("inf")
    z_alpha = abs(mle_res["alpha"] - alpha_true) / se_alpha if se_alpha > 0 else float("inf")
    z_beta = abs(mle_res["beta"] - beta_true) / se_beta if se_beta > 0 else float("inf")
    z_pers = (
        abs((mle_res["alpha"] + mle_res["beta"]) - (alpha_true + beta_true)) / se_pers
        if se_pers > 0
        else float("inf")
    )

    omega_ok = z_omega <= WALD_Z_TOL
    alpha_ok = z_alpha <= WALD_Z_TOL
    beta_ok = z_beta <= WALD_Z_TOL
    pers_ok = z_pers <= WALD_Z_TOL
    recovery_ok = bool(omega_ok and alpha_ok and beta_ok and pers_ok)

    c1_rows = [
        [
            t["lbl_c1_omega"],
            f"{omega_true:.5e}",
            f"{mle_res['omega']:.5e}",
            f"{abs(mle_res['omega'] - omega_true):.2e}",
            f"{se_omega:.3e}",
            f"{z_omega:.2f}",
            t["badge_pass"] if omega_ok else t["badge_fail"],
        ],
        [
            t["lbl_c1_alpha"],
            f"{alpha_true:.5f}",
            f"{mle_res['alpha']:.5f}",
            f"{err_a:.5f}",
            f"{se_alpha:.5f}",
            f"{z_alpha:.2f}",
            t["badge_pass"] if alpha_ok else t["badge_fail"],
        ],
        [
            t["lbl_c1_beta"],
            f"{beta_true:.5f}",
            f"{mle_res['beta']:.5f}",
            f"{err_b:.5f}",
            f"{se_beta:.5f}",
            f"{z_beta:.2f}",
            t["badge_pass"] if beta_ok else t["badge_fail"],
        ],
        [
            t["lbl_c1_pers"],
            f"{pers_true:.5f}",
            f"{mle_res['persistence']:.5f}",
            f"{err_p:.5f}",
            f"{se_pers:.5f}",
            f"{z_pers:.2f}",
            t["badge_pass"] if pers_ok else t["badge_fail"],
        ],
    ]
    render_markdown_table(
        [
            t["verif_metric"],
            t["verif_ref"],
            t["verif_computed"],
            t["verif_error"],
            t["verif_se"],
            t["verif_z"],
            t["verif_status"],
        ],
        c1_rows,
        alignments=["left", "right", "right", "right", "right", "right", "center"],
    )
    st.caption(t["check1_justification"])

    # --- Check 2: One-Step Forecast Variance Matches the Recursion ---
    st.subheader(t["check2_title"])
    st.caption(t["check2_desc"])

    r_last = float(sim_res["returns"][-1])
    rec_est = mle_res["omega"] + mle_res["alpha"] * (r_last * r_last) + mle_res["beta"] * float(mle_res["filtered_var"][-1])
    err_rec_est = abs(float(fc_est["fwd_var"][0]) - rec_est)

    rec_true = omega_true + alpha_true * (r_last * r_last) + beta_true * float(sim_res["sigma2"][-1])
    err_rec_true = abs(float(fc_true["fwd_var"][0]) - rec_true)

    c2_rows = [
        [
            t["lbl_c2_est"],
            f"{rec_est:.10e}",
            f"{float(fc_est['fwd_var'][0]):.10e}",
            f"{err_rec_est:.2e}",
            t["badge_pass"] if err_rec_est < 1e-15 else t["badge_fail"],
        ],
        [
            t["lbl_c2_true"],
            f"{rec_true:.10e}",
            f"{float(fc_true['fwd_var'][0]):.10e}",
            f"{err_rec_true:.2e}",
            t["badge_pass"] if err_rec_true < 1e-15 else t["badge_fail"],
        ],
    ]
    render_markdown_table(
        [t["verif_metric"], t["verif_ref"], t["verif_computed"], t["verif_error"], t["verif_status"]],
        c2_rows,
        alignments=["left", "right", "right", "right", "center"],
    )

    # --- Check 3: Unconditional Variance = omega / (1 - alpha - beta) Identity ---
    st.subheader(t["check3_title"])
    st.caption(t["check3_desc"])

    fc_est_1000 = forecast_garch11_term_structure(
        mle_res["omega"],
        mle_res["alpha"],
        mle_res["beta"],
        r_last,
        mle_res["filtered_var"][-1],
        horizon=1000,
    )
    fc_true_1000 = forecast_garch11_term_structure(
        omega_true,
        alpha_true,
        beta_true,
        r_last,
        sim_res["sigma2"][-1],
        horizon=1000,
    )

    err_lim_est = abs(float(fc_est_1000["fwd_var"][-1]) - mle_res["uncond_var"])
    err_lim_true = abs(float(fc_true_1000["fwd_var"][-1]) - sim_res["uncond_var"])
    rel_sample_var = abs(mle_res["sample_var"] - sim_res["uncond_var"]) / max(sim_res["uncond_var"], 1e-12)

    c3_rows = [
        [
            t["lbl_c3_est_lim"],
            f"{mle_res['uncond_var']:.8e}",
            f"{float(fc_est_1000['fwd_var'][-1]):.8e}",
            f"{err_lim_est:.2e}",
            t["badge_pass"] if err_lim_est < 1e-6 * max(1.0, mle_res["uncond_var"]) else t["badge_fail"],
        ],
        [
            t["lbl_c3_true_lim"],
            f"{sim_res['uncond_var']:.8e}",
            f"{float(fc_true_1000['fwd_var'][-1]):.8e}",
            f"{err_lim_true:.2e}",
            t["badge_pass"] if err_lim_true < 1e-6 * max(1.0, sim_res["uncond_var"]) else t["badge_fail"],
        ],
        [
            t["lbl_c3_sample"],
            f"{sim_res['uncond_var']:.6e}",
            f"{mle_res['sample_var']:.6e}",
            f"{rel_sample_var * 100.0:.2f}% rel",
            t["badge_pass"] if rel_sample_var < 0.35 * scale_t else t["badge_fail"],
        ],
    ]
    render_markdown_table(
        [t["verif_metric"], t["verif_ref"], t["verif_computed"], t["verif_error"], t["verif_status"]],
        c3_rows,
        alignments=["left", "right", "right", "right", "center"],
    )

    # --- Check 4: Log-Likelihood at Estimates >= Log-Likelihood at True Parameters ---
    st.subheader(t["check4_title"])
    st.caption(t["check4_desc"])

    ll_margin_true = mle_res["ll"] - ll_true
    ll_margin_grid = mle_res["ll"] - mle_res["ll_grid"]

    c4_rows = [
        [
            t["lbl_c4_ll"],
            f">= {ll_true:,.4f}",
            f"{mle_res['ll']:,.4f}",
            f"{ll_margin_true:+.6f}",
            t["badge_pass"] if ll_margin_true >= -1e-4 else t["badge_fail"],
        ],
        [
            t["lbl_c4_grid"],
            f">= {mle_res['ll_grid']:,.4f}",
            f"{mle_res['ll']:,.4f}",
            f"{ll_margin_grid:+.6f}",
            t["badge_pass"] if ll_margin_grid >= -1e-8 else t["badge_fail"],
        ],
    ]
    render_markdown_table(
        [t["verif_metric"], t["verif_ref"], t["verif_computed"], t["verif_error"], t["verif_status"]],
        c4_rows,
        alignments=["left", "right", "right", "right", "center"],
    )


    # --- Round 4 uniform summary panel (rendered in the slot at the top) ---
    with verification_panel_slot.container():
        render_verification_panel(
            [
                VerificationCheck(
                    name_en="MLE parameter recovery (ω, α, β, α+β)",
                    name_zh="极大似然参数还原（ω, α, β, α+β）",
                    passed=recovery_ok,
                    expected="<= 3.0 SE",
                    actual=f"max |z| = {max(z_omega, z_alpha, z_beta, z_pers):.2f} SE",
                    tolerance="3.0 SE",
                    detail_en=(
                        f"|z|: ω {z_omega:.2f}, α {z_alpha:.2f}, "
                        f"β {z_beta:.2f}, α+β {z_pers:.2f} (observed Fisher SEs)"
                    ),
                    detail_zh=(
                        f"|z|：ω {z_omega:.2f}，α {z_alpha:.2f}，"
                        f"β {z_beta:.2f}，α+β {z_pers:.2f}（观测 Fisher 标准误）"
                    ),
                ),
                VerificationCheck(
                    name_en="One-step forecast matches GARCH recursion",
                    name_zh="\u4e00\u6b65\u9884\u6d4b\u4e0e GARCH \u9012\u63a8\u5f0f\u4e00\u81f4",
                    passed=bool(err_rec_est < 1e-15 and err_rec_true < 1e-15),
                    expected=0.0,
                    actual=float(max(err_rec_est, err_rec_true)),
                    tolerance=1e-15,
                    detail_en="max err across estimated / true parameters",
                    detail_zh="\u4f30\u8ba1 / \u771f\u5b9e\u53c2\u6570\u7684\u6700\u5927\u8bef\u5dee",
                ),
                VerificationCheck(
                    name_en="Multi-step forecast \u2192 unconditional variance",
                    name_zh="\u591a\u6b65\u6ce2\u52a8\u7387\u9884\u6d4b\u6536\u655b\u81f3\u65e0\u6761\u4ef6\u65b9\u5dee",
                    passed=bool(
                        err_lim_est < 1e-6 * max(1.0, mle_res["uncond_var"])
                        and err_lim_true < 1e-6 * max(1.0, sim_res["uncond_var"])
                        and rel_sample_var < 0.35 * scale_t
                    ),
                    expected=float(mle_res["uncond_var"]),
                    actual=float(fc_est_1000["fwd_var"][-1]),
                    tolerance=float(1e-6 * max(1.0, mle_res["uncond_var"])),
                    detail_en=(
                        f"h=1000, estimated params; true-param err "
                        f"{err_lim_true:.2e}, sample-var rel err "
                        f"{rel_sample_var * 100.0:.2f}%"
                    ),
                    detail_zh=(
                        f"h=1000\uff0c\u4f30\u8ba1\u53c2\u6570\uff1b\u771f\u5b9e\u53c2\u6570\u8bef\u5dee "
                        f"{err_lim_true:.2e}\uff0c\u6837\u672c\u65b9\u5dee\u76f8\u5bf9\u8bef\u5dee "
                        f"{rel_sample_var * 100.0:.2f}%"
                    ),
                ),
                VerificationCheck(
                    name_en="Log-likelihood optimality (LL(\u03b8\u0302) \u2265 LL(\u03b8_true))",
                    name_zh="\u5bf9\u6570\u4f3c\u7136\u6700\u4f18\u6027\uff08\u4f30\u8ba1\u70b9 \u2265 \u771f\u5b9e\u53c2\u6570\u70b9\uff09",
                    passed=bool(
                        ll_margin_true >= -1e-4 and ll_margin_grid >= -1e-8
                    ),
                    expected=f">= {ll_true:,.4f}",
                    actual=float(mle_res["ll"]),
                    tolerance=1e-4,
                    detail_en=(
                        f"margin vs true {ll_margin_true:+.4f}, "
                        f"vs grid best {ll_margin_grid:+.4f}"
                    ),
                    detail_zh=(
                        f"\u76f8\u5bf9\u771f\u5b9e\u70b9\u4f59\u91cf {ll_margin_true:+.4f}\uff0c"
                        f"\u76f8\u5bf9\u7f51\u683c\u6700\u4f18\u4f59\u91cf {ll_margin_grid:+.4f}"
                    ),
                ),
            ],
            lang=lang,
            show_heading=False,
        )


if __name__ == "__main__":
    run_with_state_persistence(main, "lab18", PERSISTED_PARAMS)
