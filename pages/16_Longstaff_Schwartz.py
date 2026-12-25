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
    'inp_S0': NO_DEFAULT,
    'inp_K': NO_DEFAULT,
    'inp_T': NO_DEFAULT,
    'inp_r_pct': NO_DEFAULT,
    'inp_sigma_pct': NO_DEFAULT,
    'inp_basis': NO_DEFAULT,
    'inp_degree': NO_DEFAULT,
    'inp_M': NO_DEFAULT,
    'inp_N': NO_DEFAULT,
    'inp_n_tree': NO_DEFAULT,
    'inp_slice_pct': NO_DEFAULT,
    'inp_seed': NO_DEFAULT,
    'lab_l_initialized': NO_DEFAULT,
}
from mc_lab.stats_helpers import norm_cdf  # noqa: E402

# =============================================================================
# 1. Mathematical Core: Black-Scholes, CRR Binomial Tree & Longstaff-Schwartz LSM
# =============================================================================

SQRT_2 = math.sqrt(2.0)
DEFAULT_SEED = 42

# Classic Longstaff & Schwartz (2001, Table 1) benchmark: S0=36, K=40, T=1, r=6%, sigma=20%
LS2001_BENCH = {
    "S0": 36.0,
    "K": 40.0,
    "T": 1.0,
    "r": 0.06,
    "sigma": 0.20,
}

# Canonical ATM benchmark: S0=100, K=100, T=1, r=5%, sigma=20%
ATM_BENCH = {
    "S0": 100.0,
    "K": 100.0,
    "T": 1.0,
    "r": 0.05,
    "sigma": 0.20,
}

PRESETS = {
    "atm": {
        "S0": 100.0,
        "K": 100.0,
        "T": 1.0,
        "r_pct": 5.0,
        "sigma_pct": 20.0,
        "M": 50,
        "N": 20000,
    },
    "ls2001": {
        "S0": 36.0,
        "K": 40.0,
        "T": 1.0,
        "r_pct": 6.0,
        "sigma_pct": 20.0,
        "M": 50,
        "N": 20000,
    },
    "deep_itm": {
        "S0": 80.0,
        "K": 100.0,
        "T": 1.0,
        "r_pct": 12.0,
        "sigma_pct": 25.0,
        "M": 50,
        "N": 20000,
    },
    "high_vol": {
        "S0": 100.0,
        "K": 100.0,
        "T": 2.0,
        "r_pct": 5.0,
        "sigma_pct": 35.0,
        "M": 60,
        "N": 20000,
    },
}



def bs_put_price(S, K, T, r, sigma):
    """Exact Black-Scholes-Merton price for a non-dividend European Put."""
    if T <= 0.0:
        return max(0.0, K - S)
    disc_k = K * math.exp(-r * T)
    if sigma <= 0.0:
        return max(0.0, disc_k - S)
    if S <= 0.0:
        return disc_k

    vol_sqrt_t = sigma * math.sqrt(T)
    d1 = (math.log(S / K) + (r + 0.5 * sigma * sigma) * T) / vol_sqrt_t
    d2 = d1 - vol_sqrt_t
    return disc_k * norm_cdf(-d2) - S * norm_cdf(-d1)


def crr_put_benchmark(S0, K, T, r, sigma, n_steps=500, extract_boundary=False):
    """
    Fine Cox-Ross-Rubinstein (CRR) binomial tree benchmark for American and European puts.
    Automatically enforces the no-arbitrage step floor N > T * (r / sigma)^2.
    """
    min_n = int(math.floor(T * ((r / max(sigma, 1e-6)) ** 2))) + 2
    N = max(int(n_steps), min_n, 2)
    dt = T / float(N)
    step_vol = sigma * math.sqrt(dt)
    u = math.exp(step_vol)
    d = 1.0 / u
    p = (math.exp(r * dt) - d) / (u - d)
    one_minus_p = 1.0 - p
    disc = math.exp(-r * dt)

    j_n = np.arange(N + 1, dtype=np.float64)
    s_n = S0 * np.exp((2.0 * j_n - N) * step_vol)
    v_am = np.maximum(K - s_n, 0.0)
    v_eu = v_am.copy()

    boundary_t = []
    boundary_s = []

    for i in range(N - 1, -1, -1):
        cont_am = disc * (p * v_am[1:] + one_minus_p * v_am[:-1])
        v_eu = disc * (p * v_eu[1:] + one_minus_p * v_eu[:-1])

        j_i = np.arange(i + 1, dtype=np.float64)
        s_i = S0 * np.exp((2.0 * j_i - i) * step_vol)
        intr = np.maximum(K - s_i, 0.0)

        ex_mask = (intr > cont_am + 1e-12) & (intr > 0.0)
        v_am = np.maximum(cont_am, intr)

        if extract_boundary:
            boundary_t.append(i * dt)
            if np.any(ex_mask):
                boundary_s.append(float(s_i[np.where(ex_mask)[0][-1]]))
            else:
                boundary_s.append(float("nan"))

    res = {
        "n_steps": N,
        "am_price": float(v_am[0]),
        "eu_price": float(v_eu[0]),
    }
    if extract_boundary:
        boundary_t.reverse()
        boundary_s.reverse()
        res["boundary_t"] = np.array(boundary_t, dtype=np.float64)
        res["boundary_s"] = np.array(boundary_s, dtype=np.float64)
    return res


def eval_polynomial_basis(x, degree=3, basis_type="laguerre"):
    """
    Build regression design matrix for scaled spot x = S / K.
      - "laguerre":     Standard Laguerre polynomials L_0(x), ..., L_deg(x)
      - "monomial":     Power basis 1, x, x^2, ..., x^deg
      - "weighted_lag": Constant 1 plus exp(-x/2) * L_k(x) (Longstaff-Schwartz 2001)
    """
    x_arr = np.asarray(x, dtype=np.float64)
    deg = int(degree)

    if basis_type == "monomial":
        cols = [np.ones_like(x_arr)]
        curr = np.ones_like(x_arr)
        for _ in range(1, deg + 1):
            curr = curr * x_arr
            cols.append(curr.copy())
        return np.column_stack(cols)

    # Recurrence for Laguerre polynomials:
    # L_0 = 1, L_1 = 1 - x, (k+1) L_{k+1} = (2k + 1 - x) L_k - k L_{k-1}
    lag = [np.ones_like(x_arr)]
    if deg >= 1:
        lag.append(1.0 - x_arr)
    for k in range(1, deg):
        l_next = ((2.0 * k + 1.0 - x_arr) * lag[k] - float(k) * lag[k - 1]) / float(k + 1)
        lag.append(l_next)

    if basis_type == "weighted_lag":
        w = np.exp(-0.5 * x_arr)
        cols = [np.ones_like(x_arr)] + [w * poly for poly in lag]
        return np.column_stack(cols)

    return np.column_stack(lag)


def _extract_regression_boundary(s_itm, coeffs, K, degree, basis_type, exercise_mask):
    """
    Extract the critical early-exercise stock price S*(t) from the fitted
    polynomial continuation curve within the in-the-money path support.
    """
    if not np.any(exercise_mask):
        return float("nan")

    s_min_itm = float(np.min(s_itm))
    s_emp_max = float(np.max(s_itm[exercise_mask]))

    # Probe finely over [s_min_itm, K] to find where (K - s) - cont_hat(s) crosses zero
    s_probe = np.linspace(max(1e-6, s_min_itm), float(K), 400)
    x_probe = s_probe / float(K)
    cont_probe = eval_polynomial_basis(x_probe, degree=degree, basis_type=basis_type) @ coeffs
    diff = (float(K) - s_probe) - cont_probe

    # Look for the highest-S downward crossing from exercise (>0) to hold (<=0)
    cross_indices = np.where((diff[:-1] > 0.0) & (diff[1:] <= 0.0))[0]
    if len(cross_indices) > 0:
        idx = int(cross_indices[-1])
        d0 = float(diff[idx])
        d1 = float(diff[idx + 1])
        frac = d0 / max(d0 - d1, 1e-16)
        s_star = float(s_probe[idx] + frac * (s_probe[idx + 1] - s_probe[idx]))
        # Guard against far extrapolation outside ITM sample cloud
        if s_min_itm * 0.95 <= s_star <= float(K):
            return s_star

    return s_emp_max


def price_american_put_lsm(
    S0,
    K,
    T,
    r,
    sigma,
    n_steps=50,
    n_paths=20000,
    degree=3,
    basis_type="laguerre",
    seed=DEFAULT_SEED,
    inspect_step=None,
    store_vis=False,
):
    """
    Price an American Put via Longstaff-Schwartz Least-Squares Monte Carlo (LSM)
    with Antithetic Variates and polynomial basis regression.

    Also computes the exact same-path European MC put price, the regression-implied
    early-exercise boundary S*(t), exercise timing statistics, and optional
    regression snapshot data for visualization.
    """
    half = max(2, int(n_paths) // 2)
    N = 2 * half
    M = max(2, int(n_steps))
    dt = T / float(M)
    disc_step = math.exp(-r * dt)
    disc_T = math.exp(-r * T)

    drift = (r - 0.5 * sigma * sigma) * dt
    vol_step = sigma * math.sqrt(dt)

    rng = np.random.default_rng(int(seed))
    z = rng.standard_normal((half, M))

    log_s0 = math.log(S0)
    log_pos = np.empty((half, M + 1), dtype=np.float64)
    log_neg = np.empty((half, M + 1), dtype=np.float64)
    log_pos[:, 0] = log_s0
    log_neg[:, 0] = log_s0
    np.cumsum(drift + vol_step * z, axis=1, out=log_pos[:, 1:])
    log_pos[:, 1:] += log_s0
    np.cumsum(drift - vol_step * z, axis=1, out=log_neg[:, 1:])
    log_neg[:, 1:] += log_s0

    S_paths = np.vstack([np.exp(log_pos), np.exp(log_neg)])

    # Terminal payoff at step M (also gives same-path European Put)
    term_payoff = np.maximum(K - S_paths[:, M], 0.0)
    eu_pair = 0.5 * disc_T * (term_payoff[:half] + term_payoff[half:])
    eu_mc_price = float(np.mean(eu_pair))
    eu_mc_se = math.sqrt(float(np.var(eu_pair, ddof=1)) / float(half))

    # Backward induction from step M-1 down to step 1
    cashflow = term_payoff.copy()
    ex_step = np.where(term_payoff > 0.0, M, -1).astype(np.int32)

    boundary_t = np.arange(1, M, dtype=np.float64) * dt
    boundary_s = np.full(M - 1, float("nan"), dtype=np.float64)

    inspect_k = int(inspect_step) if inspect_step is not None else (M // 2)
    inspect_k = max(1, min(M - 1, inspect_k))
    reg_snapshot = None

    min_itm_for_reg = int(degree) + 3

    for k in range(M - 1, 0, -1):
        cashflow *= disc_step
        s_k = S_paths[:, k]
        intrinsic = np.maximum(K - s_k, 0.0)
        itm_idx = np.where(intrinsic > 0.0)[0]

        if len(itm_idx) >= min_itm_for_reg:
            s_itm = s_k[itm_idx]
            y_itm = cashflow[itm_idx]
            x_itm = s_itm / float(K)
            design = eval_polynomial_basis(x_itm, degree=degree, basis_type=basis_type)
            coeffs, _, _, _ = np.linalg.lstsq(design, y_itm, rcond=None)
            cont_hat = design @ coeffs

            intr_itm = intrinsic[itm_idx]
            ex_local = intr_itm > cont_hat

            s_star = _extract_regression_boundary(
                s_itm, coeffs, K, degree, basis_type, ex_local
            )
            boundary_s[k - 1] = s_star

            if store_vis and k == inspect_k:
                n_sc = min(1200, len(s_itm))
                s_curve = np.linspace(max(1e-6, float(np.min(s_itm))), float(K), 200)
                c_curve = (
                    eval_polynomial_basis(s_curve / float(K), degree=degree, basis_type=basis_type)
                    @ coeffs
                )
                reg_snapshot = {
                    "step": k,
                    "time": k * dt,
                    "n_itm": int(len(s_itm)),
                    "n_ex": int(np.sum(ex_local)),
                    "s_scatter": s_itm[:n_sc].copy(),
                    "y_scatter": y_itm[:n_sc].copy(),
                    "ex_scatter": ex_local[:n_sc].copy(),
                    "s_curve": s_curve,
                    "c_curve": c_curve,
                    "s_star": s_star,
                }

            if np.any(ex_local):
                ex_global = itm_idx[ex_local]
                cashflow[ex_global] = intr_itm[ex_local]
                ex_step[ex_global] = k
        elif store_vis and k == inspect_k:
            reg_snapshot = {
                "step": k,
                "time": k * dt,
                "n_itm": int(len(itm_idx)),
                "n_ex": 0,
                "s_scatter": np.array([], dtype=np.float64),
                "y_scatter": np.array([], dtype=np.float64),
                "ex_scatter": np.array([], dtype=bool),
                "s_curve": np.array([], dtype=np.float64),
                "c_curve": np.array([], dtype=np.float64),
                "s_star": float("nan"),
            }

    # Discount final step from t_1 to t_0 and check immediate exercise at t=0
    cashflow *= disc_step
    am_pair = 0.5 * (cashflow[:half] + cashflow[half:])
    cont_0 = float(np.mean(am_pair))
    cont_0_se = math.sqrt(float(np.var(am_pair, ddof=1)) / float(half))

    intrinsic_0 = max(0.0, float(K) - float(S0))
    exercised_at_t0 = intrinsic_0 > cont_0
    if exercised_at_t0:
        am_price = intrinsic_0
        am_se = 0.0
        early_ex_rate = 1.0
    else:
        am_price = cont_0
        am_se = cont_0_se
        early_ex_rate = float(np.mean((ex_step > 0) & (ex_step < M)))

    out = {
        "n_paths": N,
        "n_steps": M,
        "am_price": am_price,
        "am_se": am_se,
        "cont_0": cont_0,
        "cont_0_se": cont_0_se,
        "intrinsic_0": intrinsic_0,
        "exercised_at_t0": exercised_at_t0,
        "eu_mc_price": eu_mc_price,
        "eu_mc_se": eu_mc_se,
        "early_ex_rate": early_ex_rate,
        "boundary_t": boundary_t,
        "boundary_s": boundary_s,
    }

    if store_vis:
        n_vis = min(30, half)
        out["sample_paths"] = S_paths[:n_vis].copy()
        out["sample_ex_step"] = ex_step[:n_vis].copy()
        out["reg_snapshot"] = reg_snapshot
    return out


# =============================================================================
# 2. Cached Verification Helpers (Keep Interactive Sliders Responsive)
# =============================================================================

@st.cache_data(show_spinner=False)
def run_fixed_benchmarks_cached(degree, basis_type, seed):
    """Run high-path LSM vs fine CRR benchmarks for Checks 1 & 2 and convergence chart."""
    # (a) Canonical ATM benchmark at high path count N=40,000
    atm_crr = crr_put_benchmark(
        ATM_BENCH["S0"], ATM_BENCH["K"], ATM_BENCH["T"], ATM_BENCH["r"], ATM_BENCH["sigma"], n_steps=500
    )
    atm_bs = bs_put_price(
        ATM_BENCH["S0"], ATM_BENCH["K"], ATM_BENCH["T"], ATM_BENCH["r"], ATM_BENCH["sigma"]
    )
    atm_lsm_hi = price_american_put_lsm(
        ATM_BENCH["S0"],
        ATM_BENCH["K"],
        ATM_BENCH["T"],
        ATM_BENCH["r"],
        ATM_BENCH["sigma"],
        n_steps=50,
        n_paths=40000,
        degree=degree,
        basis_type=basis_type,
        seed=seed,
    )

    # (b) Longstaff-Schwartz (2001) Table 1 benchmark at high path count N=40,000
    ls_crr = crr_put_benchmark(
        LS2001_BENCH["S0"],
        LS2001_BENCH["K"],
        LS2001_BENCH["T"],
        LS2001_BENCH["r"],
        LS2001_BENCH["sigma"],
        n_steps=500,
    )
    ls_bs = bs_put_price(
        LS2001_BENCH["S0"],
        LS2001_BENCH["K"],
        LS2001_BENCH["T"],
        LS2001_BENCH["r"],
        LS2001_BENCH["sigma"],
    )
    ls_lsm_hi = price_american_put_lsm(
        LS2001_BENCH["S0"],
        LS2001_BENCH["K"],
        LS2001_BENCH["T"],
        LS2001_BENCH["r"],
        LS2001_BENCH["sigma"],
        n_steps=50,
        n_paths=40000,
        degree=degree,
        basis_type=basis_type,
        seed=seed,
    )

    # (c) Path-count convergence scan on ATM benchmark
    path_counts = [2000, 5000, 10000, 20000, 40000]
    scan_prices = []
    scan_ses = []
    for n_p in path_counts:
        if n_p == 40000:
            scan_prices.append(atm_lsm_hi["am_price"])
            scan_ses.append(atm_lsm_hi["am_se"])
        else:
            r_p = price_american_put_lsm(
                ATM_BENCH["S0"],
                ATM_BENCH["K"],
                ATM_BENCH["T"],
                ATM_BENCH["r"],
                ATM_BENCH["sigma"],
                n_steps=50,
                n_paths=n_p,
                degree=degree,
                basis_type=basis_type,
                seed=seed,
            )
            scan_prices.append(r_p["am_price"])
            scan_ses.append(r_p["am_se"])

    # (d) Deep ITM rate sweep (S0=80, K=100, T=1.0, sigma=30%, intrinsic=20.0)
    rates = [0.01, 0.03, 0.06, 0.12, 0.25, 0.50]
    itm_s0 = 80.0
    itm_k = 100.0
    itm_t = 1.0
    itm_sig = 0.30
    itm_rows = []
    for r_val in rates:
        eu_p = bs_put_price(itm_s0, itm_k, itm_t, r_val, itm_sig)
        crr_p = crr_put_benchmark(itm_s0, itm_k, itm_t, r_val, itm_sig, n_steps=400)["am_price"]
        lsm_p = price_american_put_lsm(
            itm_s0,
            itm_k,
            itm_t,
            r_val,
            itm_sig,
            n_steps=40,
            n_paths=12000,
            degree=degree,
            basis_type=basis_type,
            seed=seed,
        )
        itm_rows.append(
            {
                "r": r_val,
                "eu_bs": eu_p,
                "crr_am": crr_p,
                "lsm_am": lsm_p["am_price"],
                "lsm_se": lsm_p["am_se"],
            }
        )

    return {
        "atm_crr": atm_crr,
        "atm_bs": atm_bs,
        "atm_lsm_hi": atm_lsm_hi,
        "ls_crr": ls_crr,
        "ls_bs": ls_bs,
        "ls_lsm_hi": ls_lsm_hi,
        "path_counts": path_counts,
        "scan_prices": scan_prices,
        "scan_ses": scan_ses,
        "itm_s0": itm_s0,
        "itm_k": itm_k,
        "itm_sig": itm_sig,
        "itm_intrinsic": itm_k - itm_s0,
        "itm_rows": itm_rows,
    }


# =============================================================================
# 3. Bilingual Copy Dictionary (English & Simplified Chinese — Strictly Symmetric)
# =============================================================================

TEXT = {
    "en": {
        "page_title": "#16 · Longstaff-Schwartz",
        "title": "#16 · Longstaff-Schwartz",
        "subtitle": (
            "Price American puts by Least-Squares Monte Carlo (Longstaff-Schwartz 2001) using "
            "polynomial basis regression and antithetic variates, compare against a fine CRR binomial "
            "tree and Black-Scholes European benchmark, visualize the regression early-exercise boundary, "
            "and audit live verification checks."
        ),
        "lang_label": "Language / 语言",
        "intro_expander": "Plain-Language Guide: How Does Longstaff-Schwartz (LSM) Price American Options?",
        "intro_body": (
            "Standard Monte Carlo works forward in time, which makes pricing **American options** tricky because "
            "you must decide at every date $t_k$ whether to **exercise immediately** for $K - S_{t_k}$ or **hold** "
            "for the unknown expected future value.\n\n"
            "**Longstaff & Schwartz (2001)** solved this with a clever backward-induction trick (**Least-Squares Monte Carlo, LSM**):\n"
            "1. **Simulate Forward**: Generate $N$ risk-neutral stock price paths $S_{t_1}, \\dots, S_{t_M}$ (paired with antithetic $-Z$ draws).\n"
            "2. **Regress Backward**: Starting one step before maturity ($t_{M-1}$ down to $t_1$), take only the **in-the-money** paths "
            "($S_{t_k} < K$) and fit a low-degree **polynomial regression** (e.g., Laguerre or power basis) of discounted future realized "
            "cash flows onto $S_{t_k}$. That smooth fitted curve $\\hat{C}(S_{t_k})$ estimates the conditional continuation value.\n"
            "3. **Apply Exercise Rule**: Whenever immediate intrinsic value $K - S_{t_k} > \\hat{C}(S_{t_k})$, exercise that path now and "
            "replace its future cash flow with $K - S_{t_k}$. The stock price where the two curves cross traces the **early-exercise boundary $S^*(t)$**.\n"
            "4. **Discount to Today**: Discount each path's single realized exercise cash flow back to $t = 0$, average across paths, and compare with immediate exercise $K - S_0$."
        ),
        "sidebar_header": "Option & LSM Controls",
        "presets_label": "Quick Scenario Presets",
        "preset_atm": "Default ATM Put (S=K=100)",
        "preset_ls2001": "Longstaff-Schwartz (2001) Classic",
        "preset_deep_itm": "Deep ITM High-Rate Put",
        "preset_high_vol": "Long-Dated High-Vol Put",
        "contract_header": "American Put Parameters",
        "spot": "Spot Price (S₀)",
        "strike": "Strike Price (K)",
        "maturity": "Time to Maturity T (years)",
        "rate": "Risk-Free Rate r (%)",
        "vol": "Volatility σ (%)",
        "lsm_header": "LSM Regression & Benchmark Settings",
        "basis_label": "Polynomial Regression Basis",
        "basis_laguerre": "Laguerre Polynomials L_k(S/K)",
        "basis_monomial": "Power / Monomial (1, x, x², ...)",
        "basis_weighted_lag": "Weighted Laguerre (1, e^(-x/2) L_k)",
        "degree_label": "Polynomial Degree",
        "steps_label": "Exercise Monitoring Dates (M)",
        "paths_label": "Antithetic MC Paths (N)",
        "tree_steps_label": "Fine CRR Tree Benchmark Steps",
        "seed_label": "Random Seed (Fixed)",
        "slice_step_label": "Regression Cross-Section Time (% of T)",
        "err_positive_params": "Spot (S₀), strike (K), maturity (T), and volatility (σ) must all be strictly positive.",
        "sec1_header": "1. American Put Valuation: LSM vs. Fine Binomial Tree & European Benchmark",
        "sec1_desc": (
            "Compares Antithetic Longstaff-Schwartz Monte Carlo against a fine Cox-Ross-Rubinstein binomial tree "
            "benchmark and the exact European Black-Scholes put price."
        ),
        "metric_lsm": "LSM American Put",
        "metric_crr": "Fine CRR Tree (N={n})",
        "metric_bs_eu": "European BS Put",
        "metric_eep": "Early-Exercise Premium",
        "metric_ex_rate": "Early Exercise Rate",
        "metric_gap_crr": "LSM − CRR Diff",
        "immediate_ex_info": (
            "Immediate exercise at t = 0 is optimal for this deep in-the-money put: "
            "intrinsic value K − S₀ = {intr:.4f} exceeds estimated continuation value {cont:.4f} (±{se:.4f} SE)."
        ),
        "pricing_tbl_method": "Valuation Method",
        "pricing_tbl_price": "Put Price",
        "pricing_tbl_se": "Std Error (1 SE)",
        "pricing_tbl_vs_crr": "Diff vs. Fine CRR",
        "pricing_tbl_eep": "Premium vs. European BS",
        "lbl_row_lsm": "Longstaff-Schwartz MC (M={m}, N={n:,}, deg={deg})",
        "lbl_row_crr": "Fine CRR Binomial Tree (American, N_tree={nt})",
        "lbl_row_eu_bs": "European Black-Scholes Put (Exact Closed Form)",
        "lbl_row_eu_mc": "European Antithetic MC Put (Same Paths)",
        "lbl_row_intr": "Immediate Intrinsic Payoff max(K − S₀, 0)",
        "lsm_stats_caption": (
            "Settings: Basis = {basis} (degree {deg}) | seed = {seed} | "
            "LSM 95% CI = [{ci_lo:.4f}, {ci_hi:.4f}] | "
            "Early-exercised before maturity: {ex_pct:.1f}% of simulated paths"
        ),
        "sec2_header": "2. Early-Exercise Boundary & Polynomial Regression Cross-Section",
        "sec2_desc": (
            "Left: Optimal early-exercise boundary S*(t) extracted from LSM polynomial regressions vs. the fine CRR "
            "binomial tree boundary, overlaid with sample paths showing exact early-exercise triggers. "
            "Right: Cross-sectional regression fit at t = {t_slice:.2f} yr (step {k_slice} / {m}) illustrating how "
            "LSM separates immediate exercise from continuation."
        ),
        "boundary_caption": (
            "Below the boundary S*(t), immediate exercise (K − S) beats holding the put. "
            "As maturity approaches (t → T), remaining time value vanishes so S*(t) climbs smoothly toward K = {k:.2f}."
        ),
        "reg_slice_caption": (
            "Regression Slice at t = {t_slice:.2f} yr: {n_itm:,} in-the-money paths regressed; "
            "{n_ex:,} triggered immediate exercise ({ex_share:.1f}% of ITM). Estimated crossing S*(t) = {s_star}."
        ),
        "reg_no_itm_warn": "Too few paths were in the money at the selected time slice to fit a regression curve. Try a higher strike or later time slice.",
        "sec3_header": "3. Verification Panel — Reference Values & Error Checks",
        "verif_intro": (
            "This panel automatically audits three core American option properties: "
            "(1) LSM American put price >= European put price, "
            "(2) LSM agrees with a fine binomial tree within tolerance at large path counts, and "
            "(3) a deep in-the-money American put approaches intrinsic value K − S₀ as interest rates rise."
        ),
        "badge_pass": "PASS",
        "badge_fail": "CHECK / FAIL",
        "verif_metric": "Verification Check",
        "verif_ref": "Reference / Target",
        "verif_computed": "Computed Value",
        "verif_error": "Error / Margin",
        "verif_status": "Status",
        "check1_title": "Check 1 — LSM American Put Price >= European Put Price",
        "check1_desc": (
            "Because early exercise is an additional right, the American put must be worth at least as much as "
            "the corresponding European put (checked against exact BS, same-path European MC, and the LS 2001 benchmark)."
        ),
        "lbl_c1_curr_bs": "Current Params: LSM American Put >= European BS Put",
        "lbl_c1_curr_mc": "Current Params: LSM American Put >= Same-Path European MC Put",
        "lbl_c1_ls2001": "Longstaff-Schwartz (2001) Benchmark (S=36, K=40, r=6%): LSM >= EU BS",
        "check2_title": "Check 2 — LSM vs. Fine Binomial Tree Agreement at Large Path Counts",
        "check2_desc": (
            "Evaluates Antithetic LSM at N = 40,000 paths (M = 50, seed = {seed}) against a fine 500-step CRR binomial tree "
            "on both the canonical ATM benchmark and the classic Longstaff-Schwartz (2001) benchmark, plus current parameters."
        ),
        "lbl_c2_atm_hi": "Canonical ATM Benchmark (N=40,000, M=50) vs. CRR (500 steps)",
        "lbl_c2_ls2001_hi": "LS (2001) Table 1 Benchmark (N=40,000, M=50) vs. CRR (500 steps)",
        "lbl_c2_curr": "Current User Params (N={n:,}, M={m}) vs. CRR ({nt} steps)",
        "check3_title": "Check 3 — Deep In-the-Money American Put Approaches Intrinsic Value as Rates Rise",
        "check3_desc": (
            "Sweeps risk-free rate r from 1% to 50% for a deep ITM put (S₀ = 80, K = 100, T = 1.0, σ = 30%; "
            "intrinsic value K − S₀ = 20.00). Higher interest rates increase the opportunity cost of waiting to receive K, "
            "driving American put time value to 0 while the European put drops well below intrinsic."
        ),
        "c3_col_r": "Risk-Free Rate r",
        "c3_col_eu": "European BS Put",
        "c3_col_crr": "Fine CRR Am. Put",
        "c3_col_lsm": "LSM Am. Put (±SE)",
        "c3_col_tv": "LSM − Intrinsic",
        "lbl_c3_mono": "American Time Value Shrinks Monotonically as r Rises (1% → 50%)",
        "lbl_c3_high_r_lsm": "Deep ITM LSM Put at r = 50% vs. Intrinsic Value (K − S₀ = 20.0)",
        "lbl_c3_high_r_crr": "Deep ITM CRR Put at r = 50% vs. Intrinsic Value (K − S₀ = 20.0)",
        "cjk_font_fallback_note": "Note: Plot axes use English/symbolic labels because no CJK font was detected on this system.",
    },
    "zh": {
        "page_title": "#16 · Longstaff-Schwartz 美式期权",
        "title": "#16 · Longstaff-Schwartz 美式期权",
        "subtitle": (
            "使用最小二乘蒙特卡洛方法（Longstaff-Schwartz 2001）结合多项式基函数回归与对偶变量为美式看跌期权定价，"
            "与精细 CRR 二叉树及欧式 Black-Scholes 基准对比，可视化回归提前行权边界，并实时核验三大理论检验。"
        ),
        "lang_label": "Language / 语言",
        "intro_expander": "通俗导读：Longstaff-Schwartz (LSM) 如何用蒙特卡洛为美式期权定价？",
        "intro_body": (
            "普通蒙特卡洛按时间向前推进，但**美式期权**在每个行权日 $t_k$ 都面临抉择：是**立即行权**拿走 $K - S_{t_k}$，"
            "还是**继续持有**等待未来不确定的收益？\n\n"
            "**Longstaff & Schwartz (2001)** 提出了巧妙的倒推回归算法（**最小二乘蒙特卡洛 / LSM**）：\n"
            "1. **向前模拟路径**：生成 $N$ 条风险中性股价路径 $S_{t_1}, \\dots, S_{t_M}$（搭配对偶变量 $-Z$ 降低抽样方差）。\n"
            "2. **向后多项式回归**：从到期前一步（$t_{M-1}$ 倒推至 $t_1$），仅筛选处于**实值状态**（$S_{t_k} < K$）的路径，"
            "将未来已实现现金流的贴现值对当前股价 $S_{t_k}$ 做低阶**多项式最小二乘回归**（如拉盖尔多项式或幂基），"
            "所得平滑拟合曲线 $\\hat{C}(S_{t_k})$ 即为条件继续持有价值的估计。\n"
            "3. **执行最优行权决策**：凡满足 $K - S_{t_k} > \\hat{C}(S_{t_k})$ 的路径立即行权并更新该路径现金流。"
            "两条曲线的交点即构成回归估计的**最优提前行权边界 $S^*(t)$**。\n"
            "4. **贴现至初始时刻**：将每条路径唯一一次行权的现金流贴现回 $t = 0$ 求均值，并与 $t = 0$ 立即行权价值 $K - S_0$ 取较大者。"
        ),
        "sidebar_header": "期权参数与 LSM 设置",
        "presets_label": "一键载入典型情景",
        "preset_atm": "标准平值看跌 (S=K=100)",
        "preset_ls2001": "Longstaff-Schwartz (2001) 经典算例",
        "preset_deep_itm": "深度实值高利率看跌",
        "preset_high_vol": "长期限高波动看跌",
        "contract_header": "美式看跌期权参数",
        "spot": "标的现价 (S₀)",
        "strike": "行权价 (K)",
        "maturity": "到期时间 T（年）",
        "rate": "无风险利率 r (%)",
        "vol": "波动率 σ (%)",
        "lsm_header": "LSM 回归与基准设置",
        "basis_label": "多项式回归基函数",
        "basis_laguerre": "拉盖尔多项式 L_k(S/K)",
        "basis_monomial": "普通幂基 (1, x, x², ...)",
        "basis_weighted_lag": "加权拉盖尔基 (1, e^(-x/2) L_k)",
        "degree_label": "多项式最高阶数",
        "steps_label": "可提前行权监测步数 (M)",
        "paths_label": "对偶模拟总路径数 (N)",
        "tree_steps_label": "精细 CRR 二叉树基准步数",
        "seed_label": "固定随机种子 (Seed)",
        "slice_step_label": "回归截面观察时间（占 T 比例 %）",
        "err_positive_params": "标的现价 (S₀)、行权价 (K)、到期时间 (T) 和波动率 (σ) 必须全部严格大于 0。",
        "sec1_header": "1. 美式看跌期权估值：LSM vs. 精细二叉树与欧式基准",
        "sec1_desc": "对比对偶变量 Longstaff-Schwartz 蒙特卡洛、精细 Cox-Ross-Rubinstein 二叉树基准与精确欧式 Black-Scholes 价格。",
        "metric_lsm": "LSM 美式看跌",
        "metric_crr": "精细 CRR 树 (N={n})",
        "metric_bs_eu": "欧式 BS 看跌",
        "metric_eep": "提前行权溢价",
        "metric_ex_rate": "提前行权路径占比",
        "metric_gap_crr": "LSM − CRR 差值",
        "immediate_ex_info": (
            "该深度实值看跌期权在 t = 0 立即行权即为最优："
            "内在价值 K − S₀ = {intr:.4f} 高于继续持有估计值 {cont:.4f}（±{se:.4f} SE）。"
        ),
        "pricing_tbl_method": "定价方法 / 基准",
        "pricing_tbl_price": "看跌期权价格",
        "pricing_tbl_se": "标准误 (1 SE)",
        "pricing_tbl_vs_crr": "相对精细 CRR 差值",
        "pricing_tbl_eep": "相对欧式 BS 溢价",
        "lbl_row_lsm": "Longstaff-Schwartz MC (M={m}, N={n:,}, 阶数={deg})",
        "lbl_row_crr": "精细 CRR 二叉树（美式，N_tree={nt}）",
        "lbl_row_eu_bs": "欧式 Black-Scholes 看跌（精确解析解）",
        "lbl_row_eu_mc": "欧式对偶蒙特卡洛看跌（同路径）",
        "lbl_row_intr": "初始内在价值 max(K − S₀, 0)",
        "lsm_stats_caption": (
            "参数：基函数 = {basis}（{deg} 阶）| seed = {seed} | "
            "LSM 95% 置信区间 = [{ci_lo:.4f}, {ci_hi:.4f}] | "
            "到期前触发提前行权路径占比：{ex_pct:.1f}%"
        ),
        "sec2_header": "2. 提前行权边界与多项式回归截面图",
        "sec2_desc": (
            "左图：由 LSM 多项式回归提取的提前行权边界 S*(t) 对比精细 CRR 二叉树边界，并叠加样本路径与提前行权触发点；"
            "右图：t = {t_slice:.2f} 年（第 {k_slice} / {m} 步）的截面回归拟合，直观展示继续持有曲线与立即行权直线的交点。"
        ),
        "boundary_caption": (
            "股价低于边界 S*(t) 时立即行权（K − S）优于继续持有。"
            "随着临近到期（t → T），时间价值趋零，边界 S*(t) 平滑收敛至行权价 K = {k:.2f}。"
        ),
        "reg_slice_caption": (
            "t = {t_slice:.2f} 年回归截面：共 {n_itm:,} 条实值路径参与拟合，其中 {n_ex:,} 条触发提前行权"
            "（占实值路径 {ex_share:.1f}%），回归交点临界股价 S*(t) = {s_star}。"
        ),
        "reg_no_itm_warn": "当前所选时间截面的实值路径过少，无法拟合多项式回归曲线，请适当调高行权价或向后移动观察时间。",
        "sec3_header": "3. 数值验证面板 — 参考值与误差校验",
        "verif_intro": (
            "本面板实时检验美式期权 LSM 定价的三项核心性质："
            "(1) LSM 美式看跌价格 >= 欧式看跌价格；"
            "(2) 大路径数下 LSM 与精细二叉树在容差范围内一致；"
            "(3) 随着无风险利率上升，深度实值美式看跌期权价格收敛至内在价值 K − S₀。"
        ),
        "badge_pass": "通过 PASS",
        "badge_fail": "异常 / 未通过",
        "verif_metric": "校验项 / 指标",
        "verif_ref": "参考值 / 理论目标",
        "verif_computed": "计算结果",
        "verif_error": "误差 / 余量",
        "verif_status": "状态",
        "check1_title": "校验 1 — LSM 美式看跌价格 >= 欧式看跌价格",
        "check1_desc": "提前行权是额外赋予持有人的权利，因此美式看跌价格必然不低于同条件欧式看跌价格（检验精确 BS、同路径欧式 MC 与 LS 2001 经典算例）。",
        "lbl_c1_curr_bs": "当前参数：LSM 美式看跌 >= 欧式 BS 看跌",
        "lbl_c1_curr_mc": "当前参数：LSM 美式看跌 >= 同路径欧式 MC 看跌",
        "lbl_c1_ls2001": "Longstaff-Schwartz (2001) 经典算例 (S=36, K=40, r=6%)：LSM >= 欧式 BS",
        "check2_title": "校验 2 — 大路径数下 LSM 与精细二叉树基准的一致性检验",
        "check2_desc": "在 N = 40,000 条对偶路径（M = 50, seed = {seed}）下将 LSM 与 500 步精细 CRR 二叉树对比，覆盖标准平值算例、LS (2001) 算例及当前参数。",
        "lbl_c2_atm_hi": "标准平值算例 (N=40,000, M=50) vs. CRR（500 步）",
        "lbl_c2_ls2001_hi": "LS (2001) 表 1 经典算例 (N=40,000, M=50) vs. CRR（500 步）",
        "lbl_c2_curr": "当前用户输入参数 (N={n:,}, M={m}) vs. CRR（{nt} 步）",
        "check3_title": "校验 3 — 利率上升时深度实值美式看跌期权趋近内在价值 K − S₀",
        "check3_desc": (
            "对深度实值看跌期权（S₀ = 80, K = 100, T = 1.0, σ = 30%，内在价值 K − S₀ = 20.00）将无风险利率 r 从 1% 扫至 50%。"
            "利率越高，推迟拿到现金 K 的机会成本越大，美式看跌的时间价值迅速归零，而欧式看跌价格则远低于内在价值。"
        ),
        "c3_col_r": "无风险利率 r",
        "c3_col_eu": "欧式 BS 看跌",
        "c3_col_crr": "精细 CRR 美式",
        "c3_col_lsm": "LSM 美式 (±SE)",
        "c3_col_tv": "LSM − 内在价值",
        "lbl_c3_mono": "美式时间价值随利率升高单调递减 (1% → 50%)",
        "lbl_c3_high_r_lsm": "r = 50% 时深度实值 LSM 看跌 vs. 内在价值 (K − S₀ = 20.0)",
        "lbl_c3_high_r_crr": "r = 50% 时深度实值 CRR 看跌 vs. 内在价值 (K − S₀ = 20.0)",
        "cjk_font_fallback_note": "提示：当前运行环境未检测到中文字体，图表坐标轴自动采用英文与数学符号以避免乱码。",
    },
}


# =============================================================================
# 4. Matplotlib Font Configuration & Plotting Helpers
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


def plot_boundary_and_regression(lsm_res, crr_res, K, T, use_zh_labels):
    """
    Dual-panel LSM diagnostic figure:
      Left:  Early-exercise boundary S*(t) from LSM regression vs fine CRR tree,
             with sample simulated paths and early-exercise trigger markers.
      Right: Cross-sectional polynomial regression fit at the chosen exercise step.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6), dpi=120)

    # --- Left Panel: Early-Exercise Boundary & Sample Paths ---
    paths = lsm_res["sample_paths"]
    ex_steps = lsm_res["sample_ex_step"]
    M = lsm_res["n_steps"]
    t_paths = np.linspace(0.0, T, M + 1)

    lbl_hold_added = False
    lbl_ex_added = False
    ex_dots_t = []
    ex_dots_s = []

    for idx in range(min(24, paths.shape[0])):
        es = int(ex_steps[idx])
        if 0 < es < M:
            lbl = ("触发提前行权路径" if use_zh_labels else "Early-Exercised Path") if not lbl_ex_added else None
            lbl_ex_added = True
            ax1.plot(t_paths[: es + 1], paths[idx, : es + 1], color="#F59E0B", linewidth=1.1, alpha=0.65, label=lbl)
            ex_dots_t.append(t_paths[es])
            ex_dots_s.append(paths[idx, es])
        else:
            lbl = ("持有至到期路径" if use_zh_labels else "Held-to-Maturity Path") if not lbl_hold_added else None
            lbl_hold_added = True
            ax1.plot(t_paths, paths[idx], color="#CBD5E1", linewidth=0.9, alpha=0.70, label=lbl)

    if ex_dots_t:
        ax1.scatter(
            ex_dots_t,
            ex_dots_s,
            color="#DC2626",
            s=22,
            zorder=5,
            label=("提前行权触发点" if use_zh_labels else "Early-Exercise Trigger"),
        )

    # Fine CRR early-exercise boundary
    crr_bt = crr_res["boundary_t"]
    crr_bs = crr_res["boundary_s"]
    crr_valid = np.isfinite(crr_bs)
    if np.any(crr_valid):
        ax1.plot(
            crr_bt[crr_valid],
            crr_bs[crr_valid],
            color="#111827",
            linewidth=2.2,
            linestyle="--",
            zorder=6,
            label=("精细 CRR 二叉树边界 S*(t)" if use_zh_labels else "Fine CRR Tree Boundary S*(t)"),
        )

    # LSM regression early-exercise boundary
    lsm_bt = lsm_res["boundary_t"]
    lsm_bs = lsm_res["boundary_s"]
    lsm_valid = np.isfinite(lsm_bs)
    if np.any(lsm_valid):
        ax1.plot(
            lsm_bt[lsm_valid],
            lsm_bs[lsm_valid],
            "o-",
            color="#2563EB",
            linewidth=2.1,
            markersize=3.8,
            zorder=7,
            label=("LSM 多项式回归边界 S*(t)" if use_zh_labels else "LSM Regression Boundary S*(t)"),
        )

    ax1.axhline(
        K,
        color="#6B7280",
        linestyle=":",
        linewidth=1.3,
        label=(f"行权价 K = {K:.2f}" if use_zh_labels else f"Strike K = {K:.2f}"),
    )
    ax1.set_title(
        "美式看跌最优提前行权边界 S*(t)" if use_zh_labels else "American Put Early-Exercise Boundary S*(t)",
        fontsize=11,
        fontweight="bold",
    )
    ax1.set_xlabel("时间 t（年）" if use_zh_labels else "Time t (Years)")
    ax1.set_ylabel("标的股价 S" if use_zh_labels else "Underlying Spot Price (S)")
    ax1.grid(True, linestyle=":", alpha=0.55)
    ax1.legend(loc="best", frameon=True, fontsize=7.6)

    # --- Right Panel: Regression Cross-Section ---
    snap = lsm_res["reg_snapshot"]
    if snap is not None and len(snap["s_curve"]) > 0:
        s_sc = snap["s_scatter"]
        y_sc = snap["y_scatter"]
        ex_sc = snap["ex_scatter"]

        if np.any(~ex_sc):
            ax2.scatter(
                s_sc[~ex_sc],
                y_sc[~ex_sc],
                color="#93C5FD",
                s=11,
                alpha=0.50,
                label=("选择继续持有样本" if use_zh_labels else "Hold Samples (Y_cont)"),
            )
        if np.any(ex_sc):
            ax2.scatter(
                s_sc[ex_sc],
                y_sc[ex_sc],
                color="#FCA5A5",
                s=11,
                alpha=0.55,
                label=("选择立即行权样本" if use_zh_labels else "Exercise Samples (Y_cont)"),
            )

        s_c = snap["s_curve"]
        c_c = snap["c_curve"]
        ax2.plot(
            s_c,
            K - s_c,
            color="#DC2626",
            linewidth=2.2,
            linestyle="--",
            label=("立即行权内在价值 K − S" if use_zh_labels else "Immediate Exercise (K − S)"),
        )
        ax2.plot(
            s_c,
            c_c,
            color="#1D4ED8",
            linewidth=2.4,
            label=("LSM 多项式拟合继续持有价值 Ĉ(S)" if use_zh_labels else "Fitted Continuation Curve Ĉ(S)"),
        )

        if math.isfinite(snap["s_star"]):
            ax2.axvline(
                snap["s_star"],
                color="#059669",
                linestyle="-.",
                linewidth=1.7,
                label=(
                    f"临界边界 S* = {snap['s_star']:.2f}"
                    if use_zh_labels
                    else f"Critical Boundary S* = {snap['s_star']:.2f}"
                ),
            )
            ax2.scatter([snap["s_star"]], [K - snap["s_star"]], color="#059669", s=65, zorder=7)

        ax2.set_title(
            f"多项式回归截面（t = {snap['time']:.2f} 年）"
            if use_zh_labels
            else f"LSM Polynomial Regression Slice (t = {snap['time']:.2f} yr)",
            fontsize=11,
            fontweight="bold",
        )
        ax2.set_xlabel("实值路径股价 S(t)" if use_zh_labels else "In-the-Money Spot S(t)")
        ax2.set_ylabel("贴现未来现金流 / 价值" if use_zh_labels else "Discounted Cash Flow / Value")
        ax2.grid(True, linestyle=":", alpha=0.55)
        ax2.legend(frameon=True, fontsize=7.8)
    else:
        ax2.text(
            0.5,
            0.5,
            "该截面实值路径不足" if use_zh_labels else "Insufficient ITM paths at this slice",
            ha="center",
            va="center",
            fontsize=10.5,
            color="#6B7280",
            transform=ax2.transAxes,
        )
        ax2.set_axis_off()

    fig.tight_layout()
    return fig


def plot_verification_charts(bench_data, use_zh_labels):
    """
    Dual-panel Verification figure:
      Left:  LSM path-count convergence vs fine CRR tree and European BS.
      Right: Deep ITM Put (S0=80, K=100, sigma=30%) converging to intrinsic value 20 as r rises.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.1), dpi=120)

    # Left: Path-count convergence
    ns = bench_data["path_counts"]
    ps = bench_data["scan_prices"]
    ses = bench_data["scan_ses"]

    ax1.errorbar(
        ns,
        ps,
        yerr=[1.96 * s for s in ses],
        fmt="o-",
        color="#2563EB",
        linewidth=2.1,
        markersize=6,
        capsize=4,
        label=("LSM 美式看跌 (±1.96 SE)" if use_zh_labels else "LSM American Put (±1.96 SE)"),
    )
    ax1.axhline(
        bench_data["atm_crr"]["am_price"],
        color="#059669",
        linestyle="--",
        linewidth=1.9,
        label=(
            f"精细 CRR 树 (N=500) = {bench_data['atm_crr']['am_price']:.4f}"
            if use_zh_labels
            else f"Fine CRR Tree (N=500) = {bench_data['atm_crr']['am_price']:.4f}"
        ),
    )
    ax1.axhline(
        bench_data["atm_bs"],
        color="#DC2626",
        linestyle=":",
        linewidth=1.7,
        label=(
            f"欧式 BS = {bench_data['atm_bs']:.4f}"
            if use_zh_labels
            else f"European BS = {bench_data['atm_bs']:.4f}"
        ),
    )
    ax1.set_xscale("log")
    ax1.set_title(
        "LSM 随模拟路径数 N 向精细二叉树收敛（平值基准）"
        if use_zh_labels
        else "LSM Convergence to Fine CRR Tree vs. Path Count (ATM)",
        fontsize=10.5,
        fontweight="bold",
    )
    ax1.set_xlabel("对偶模拟路径数 N（对数坐标）" if use_zh_labels else "Antithetic Paths N (Log Scale)")
    ax1.set_ylabel("期权价格" if use_zh_labels else "Put Price")
    ax1.grid(True, which="both", linestyle=":", alpha=0.55)
    ax1.legend(frameon=True, fontsize=8.0)

    # Right: Deep ITM rate sweep
    itm_rows = bench_data["itm_rows"]
    rs_pct = [row["r"] * 100.0 for row in itm_rows]
    eu_vals = [row["eu_bs"] for row in itm_rows]
    crr_vals = [row["crr_am"] for row in itm_rows]
    lsm_vals = [row["lsm_am"] for row in itm_rows]
    intr = bench_data["itm_intrinsic"]

    ax2.plot(
        rs_pct,
        lsm_vals,
        "o-",
        color="#2563EB",
        linewidth=2.2,
        markersize=6,
        label=("LSM 美式看跌" if use_zh_labels else "LSM American Put"),
    )
    ax2.plot(
        rs_pct,
        crr_vals,
        "s--",
        color="#059669",
        linewidth=1.9,
        markersize=5.5,
        label=("精细 CRR 美式看跌" if use_zh_labels else "Fine CRR American Put"),
    )
    ax2.plot(
        rs_pct,
        eu_vals,
        "^:",
        color="#DC2626",
        linewidth=1.9,
        markersize=5.5,
        label=("欧式 BS 看跌（低于内在价值）" if use_zh_labels else "European BS Put (Drops Below Intrinsic)"),
    )
    ax2.axhline(
        intr,
        color="#111827",
        linestyle="-.",
        linewidth=1.5,
        label=(f"内在价值 K − S₀ = {intr:.2f}" if use_zh_labels else f"Intrinsic Value K − S₀ = {intr:.2f}"),
    )
    ax2.set_title(
        "深度实值美式看跌随利率上升趋近内在价值"
        if use_zh_labels
        else "Deep ITM American Put Approaches Intrinsic as Rates Rise",
        fontsize=10.5,
        fontweight="bold",
    )
    ax2.set_xlabel("无风险利率 r (%)" if use_zh_labels else "Risk-Free Rate r (%)")
    ax2.set_ylabel("期权价格" if use_zh_labels else "Put Price")
    ax2.grid(True, linestyle=":", alpha=0.55)
    ax2.legend(frameon=True, fontsize=8.0)

    fig.tight_layout()
    return fig


# =============================================================================
# 5. Pure-Markdown Table Helper (Zero pandas Dependency)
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
# 6. Session State Initialization & Preset Callbacks
# =============================================================================

def apply_preset(preset_key):
    cfg = PRESETS[preset_key]
    st.session_state["inp_S0"] = float(cfg["S0"])
    st.session_state["inp_K"] = float(cfg["K"])
    st.session_state["inp_T"] = float(cfg["T"])
    st.session_state["inp_r_pct"] = float(cfg["r_pct"])
    st.session_state["inp_sigma_pct"] = float(cfg["sigma_pct"])
    st.session_state["inp_M"] = int(cfg["M"])
    st.session_state["inp_N"] = int(cfg["N"])


def init_session_state():
    """Initialize all persistent widget defaults cleanly."""
    if "lang" not in st.session_state:
        st.session_state["lang"] = "en"
    if "inp_basis" not in st.session_state:
        st.session_state["inp_basis"] = "laguerre"
    if "inp_degree" not in st.session_state:
        st.session_state["inp_degree"] = 3
    if "inp_n_tree" not in st.session_state:
        st.session_state["inp_n_tree"] = 500
    if "inp_seed" not in st.session_state:
        st.session_state["inp_seed"] = DEFAULT_SEED
    if "inp_slice_pct" not in st.session_state:
        st.session_state["inp_slice_pct"] = 50
    if "lab_l_initialized" not in st.session_state:
        apply_preset("atm")
        st.session_state["lab_l_initialized"] = True


def cb_load_preset(preset_key):
    apply_preset(preset_key)


# =============================================================================
# 7. Main Streamlit Application
# =============================================================================

def main():
    st.set_page_config(
        page_title="#16 · Longstaff-Schwartz",
        page_icon="📐",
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
    basis_labels = {
        "laguerre": t["basis_laguerre"],
        "monomial": t["basis_monomial"],
        "weighted_lag": t["basis_weighted_lag"],
    }

    with st.sidebar:
        st.header(t["sidebar_header"])

        st.markdown(f"**{t['presets_label']}**")
        st.button(t["preset_atm"], on_click=cb_load_preset, args=("atm",))
        st.button(t["preset_ls2001"], on_click=cb_load_preset, args=("ls2001",))
        st.button(t["preset_deep_itm"], on_click=cb_load_preset, args=("deep_itm",))
        st.button(t["preset_high_vol"], on_click=cb_load_preset, args=("high_vol",))

        st.divider()
        st.subheader(t["contract_header"])
        st.number_input(
            t["spot"],
            min_value=0.01,
            max_value=100000.0,
            step=1.0,
            format="%.2f",
            key="inp_S0",
        )
        st.number_input(
            t["strike"],
            min_value=0.01,
            max_value=100000.0,
            step=1.0,
            format="%.2f",
            key="inp_K",
        )
        st.number_input(
            t["maturity"],
            min_value=0.05,
            max_value=10.0,
            step=0.05,
            format="%.2f",
            key="inp_T",
        )
        st.number_input(
            t["rate"],
            min_value=0.0,
            max_value=60.0,
            step=0.25,
            format="%.2f",
            key="inp_r_pct",
        )
        st.number_input(
            t["vol"],
            min_value=1.0,
            max_value=150.0,
            step=1.0,
            format="%.2f",
            key="inp_sigma_pct",
        )

        st.divider()
        st.subheader(t["lsm_header"])
        st.selectbox(
            t["basis_label"],
            options=["laguerre", "monomial", "weighted_lag"],
            format_func=lambda b: basis_labels[b],
            key="inp_basis",
        )
        st.select_slider(t["degree_label"], options=[2, 3, 4], key="inp_degree")
        st.slider(t["steps_label"], min_value=10, max_value=100, step=5, key="inp_M")
        st.slider(t["paths_label"], min_value=4000, max_value=50000, step=2000, key="inp_N")
        st.select_slider(
            t["tree_steps_label"], options=[200, 400, 500, 800, 1000], key="inp_n_tree"
        )
        st.slider(t["slice_step_label"], min_value=10, max_value=90, step=5, key="inp_slice_pct")
        st.number_input(t["seed_label"], min_value=0, max_value=999999, step=1, key="inp_seed")

    S0 = float(st.session_state["inp_S0"])
    K = float(st.session_state["inp_K"])
    T = float(st.session_state["inp_T"])
    r = float(st.session_state["inp_r_pct"]) / 100.0
    sigma = float(st.session_state["inp_sigma_pct"]) / 100.0
    basis_type = st.session_state["inp_basis"]
    degree = int(st.session_state["inp_degree"])
    M = int(st.session_state["inp_M"])
    N = int(st.session_state["inp_N"])
    n_tree = int(st.session_state["inp_n_tree"])
    slice_pct = int(st.session_state["inp_slice_pct"])
    seed = int(st.session_state["inp_seed"])

    if S0 <= 0.0 or K <= 0.0 or T <= 0.0 or sigma <= 0.0:
        st.error(t["err_positive_params"])
        return

    inspect_k = max(1, min(M - 1, int(round(M * slice_pct / 100.0))))

    # -------------------------------------------------------------------------
    # Core Computations: Current LSM, Fine CRR Benchmark, Exact European BS
    # -------------------------------------------------------------------------
    lsm_res = price_american_put_lsm(
        S0,
        K,
        T,
        r,
        sigma,
        n_steps=M,
        n_paths=N,
        degree=degree,
        basis_type=basis_type,
        seed=seed,
        inspect_step=inspect_k,
        store_vis=True,
    )
    crr_res = crr_put_benchmark(S0, K, T, r, sigma, n_steps=n_tree, extract_boundary=True)
    eu_bs = bs_put_price(S0, K, T, r, sigma)

    eep_lsm = lsm_res["am_price"] - eu_bs
    gap_vs_crr = lsm_res["am_price"] - crr_res["am_price"]

    # -------------------------------------------------------------------------
    # Section 1: Valuation Snapshot & Method Comparison
    # -------------------------------------------------------------------------
    st.header(t["sec1_header"])
    st.markdown(t["sec1_desc"])

    m1, m2, m3, m4, m5, m6 = st.columns(6)
    m1.metric(
        t["metric_lsm"],
        f"{lsm_res['am_price']:.4f}",
        delta=f"±{lsm_res['am_se']:.4f} SE",
        delta_color="off",
    )
    m2.metric(t["metric_crr"].format(n=crr_res["n_steps"]), f"{crr_res['am_price']:.4f}")
    m3.metric(t["metric_bs_eu"], f"{eu_bs:.4f}")
    m4.metric(t["metric_eep"], f"{eep_lsm:+.4f}")
    m5.metric(t["metric_ex_rate"], f"{lsm_res['early_ex_rate'] * 100.0:.1f}%")
    m6.metric(t["metric_gap_crr"], f"{gap_vs_crr:+.4f}")

    if lsm_res["exercised_at_t0"]:
        st.info(
            t["immediate_ex_info"].format(
                intr=lsm_res["intrinsic_0"],
                cont=lsm_res["cont_0"],
                se=lsm_res["cont_0_se"],
            )
        )

    render_markdown_table(
        [
            t["pricing_tbl_method"],
            t["pricing_tbl_price"],
            t["pricing_tbl_se"],
            t["pricing_tbl_vs_crr"],
            t["pricing_tbl_eep"],
        ],
        [
            [
                t["lbl_row_lsm"].format(m=M, n=lsm_res["n_paths"], deg=degree),
                f"{lsm_res['am_price']:.6f}",
                f"{lsm_res['am_se']:.6f}",
                f"{gap_vs_crr:+.6f}",
                f"{eep_lsm:+.6f}",
            ],
            [
                t["lbl_row_crr"].format(nt=crr_res["n_steps"]),
                f"{crr_res['am_price']:.6f}",
                "0 (Tree)",
                "0.000000",
                f"{crr_res['am_price'] - eu_bs:+.6f}",
            ],
            [
                t["lbl_row_eu_bs"],
                f"{eu_bs:.6f}",
                "0 (Exact)",
                f"{eu_bs - crr_res['am_price']:+.6f}",
                "0.000000",
            ],
            [
                t["lbl_row_eu_mc"],
                f"{lsm_res['eu_mc_price']:.6f}",
                f"{lsm_res['eu_mc_se']:.6f}",
                f"{lsm_res['eu_mc_price'] - crr_res['am_price']:+.6f}",
                f"{lsm_res['eu_mc_price'] - eu_bs:+.6f}",
            ],
            [
                t["lbl_row_intr"],
                f"{lsm_res['intrinsic_0']:.6f}",
                "—",
                f"{lsm_res['intrinsic_0'] - crr_res['am_price']:+.6f}",
                f"{lsm_res['intrinsic_0'] - eu_bs:+.6f}",
            ],
        ],
        alignments=["left", "right", "right", "right", "right"],
    )

    st.caption(
        t["lsm_stats_caption"].format(
            basis=basis_labels[basis_type],
            deg=degree,
            seed=seed,
            ci_lo=lsm_res["am_price"] - 1.96 * lsm_res["am_se"],
            ci_hi=lsm_res["am_price"] + 1.96 * lsm_res["am_se"],
            ex_pct=lsm_res["early_ex_rate"] * 100.0,
        )
    )

    st.divider()

    # -------------------------------------------------------------------------
    # Section 2: Early-Exercise Boundary & Polynomial Regression Cross-Section
    # -------------------------------------------------------------------------
    st.header(t["sec2_header"])
    t_slice = inspect_k * (T / float(M))
    st.markdown(t["sec2_desc"].format(t_slice=t_slice, k_slice=inspect_k, m=M))

    fig_main = plot_boundary_and_regression(lsm_res, crr_res, K, T, use_zh_plot)
    st.pyplot(fig_main)
    plt.close(fig_main)

    st.caption(t["boundary_caption"].format(k=K))

    snap = lsm_res["reg_snapshot"]
    if snap is not None and len(snap["s_curve"]) > 0:
        s_star_str = f"{snap['s_star']:.2f}" if math.isfinite(snap["s_star"]) else "—"
        ex_share = (100.0 * snap["n_ex"] / max(snap["n_itm"], 1))
        st.caption(
            t["reg_slice_caption"].format(
                t_slice=snap["time"],
                n_itm=snap["n_itm"],
                n_ex=snap["n_ex"],
                ex_share=ex_share,
                s_star=s_star_str,
            )
        )
    else:
        st.warning(t["reg_no_itm_warn"])

    if lang == "zh" and not use_zh_plot:
        st.caption(t["cjk_font_fallback_note"])

    st.divider()

    # -------------------------------------------------------------------------
    # Section 3: Verification Panel (3 Required Checks)
    # -------------------------------------------------------------------------
    st.header(t["sec3_header"])
    st.markdown(t["verif_intro"])

    # Round 4 uniform summary panel: slot reserved at the top of this section,
    # filled at the end once every detailed check below has been computed.
    verification_panel_slot = st.empty()

    bench_data = run_fixed_benchmarks_cached(degree, basis_type, seed)

    # --- Check 1: LSM Price >= European Price ---
    st.subheader(t["check1_title"])
    st.caption(t["check1_desc"])

    margin_curr_bs = lsm_res["am_price"] - eu_bs
    margin_curr_mc = lsm_res["am_price"] - lsm_res["eu_mc_price"]
    margin_ls_bs = bench_data["ls_lsm_hi"]["am_price"] - bench_data["ls_bs"]

    tol_c1_curr = max(3.0 * lsm_res["am_se"], 1e-8)
    tol_c1_ls = max(3.0 * bench_data["ls_lsm_hi"]["am_se"], 1e-8)

    c1_rows = [
        [
            t["lbl_c1_curr_bs"],
            f">= {eu_bs:.6f}",
            f"{lsm_res['am_price']:.6f}",
            f"{margin_curr_bs:+.6f}",
            t["badge_pass"] if margin_curr_bs >= -tol_c1_curr else t["badge_fail"],
        ],
        [
            t["lbl_c1_curr_mc"],
            f">= {lsm_res['eu_mc_price']:.6f}",
            f"{lsm_res['am_price']:.6f}",
            f"{margin_curr_mc:+.6f}",
            t["badge_pass"] if margin_curr_mc >= -1e-10 else t["badge_fail"],
        ],
        [
            t["lbl_c1_ls2001"],
            f">= {bench_data['ls_bs']:.6f}",
            f"{bench_data['ls_lsm_hi']['am_price']:.6f}",
            f"{margin_ls_bs:+.6f}",
            t["badge_pass"] if margin_ls_bs >= -tol_c1_ls else t["badge_fail"],
        ],
    ]
    render_markdown_table(
        [t["verif_metric"], t["verif_ref"], t["verif_computed"], t["verif_error"], t["verif_status"]],
        c1_rows,
        alignments=["left", "right", "right", "right", "center"],
    )

    # --- Check 2: LSM vs. Binomial Tree Agreement Within Tolerance at Large Path Counts ---
    st.subheader(t["check2_title"])
    st.caption(t["check2_desc"].format(seed=seed))

    atm_hi = bench_data["atm_lsm_hi"]
    atm_crr_p = bench_data["atm_crr"]["am_price"]
    err_atm_hi = abs(atm_hi["am_price"] - atm_crr_p)
    tol_atm_hi = max(3.5 * atm_hi["am_se"] + 0.0005 * ATM_BENCH["K"], 0.03)

    ls_hi = bench_data["ls_lsm_hi"]
    ls_crr_p = bench_data["ls_crr"]["am_price"]
    err_ls_hi = abs(ls_hi["am_price"] - ls_crr_p)
    tol_ls_hi = max(3.5 * ls_hi["am_se"] + 0.0005 * LS2001_BENCH["K"], 0.02)

    err_curr_crr = abs(lsm_res["am_price"] - crr_res["am_price"])
    tol_curr_crr = max(3.5 * lsm_res["am_se"] + 0.001 * K, 0.03)

    c2_rows = [
        [
            t["lbl_c2_atm_hi"],
            f"{atm_crr_p:.5f} (±{tol_atm_hi:.4f})",
            f"{atm_hi['am_price']:.5f} (±{atm_hi['am_se']:.4f} SE)",
            f"{err_atm_hi:.5f}",
            t["badge_pass"] if err_atm_hi <= tol_atm_hi else t["badge_fail"],
        ],
        [
            t["lbl_c2_ls2001_hi"],
            f"{ls_crr_p:.5f} (±{tol_ls_hi:.4f})",
            f"{ls_hi['am_price']:.5f} (±{ls_hi['am_se']:.4f} SE)",
            f"{err_ls_hi:.5f}",
            t["badge_pass"] if err_ls_hi <= tol_ls_hi else t["badge_fail"],
        ],
        [
            t["lbl_c2_curr"].format(n=lsm_res["n_paths"], m=M, nt=crr_res["n_steps"]),
            f"{crr_res['am_price']:.5f} (±{tol_curr_crr:.4f})",
            f"{lsm_res['am_price']:.5f} (±{lsm_res['am_se']:.4f} SE)",
            f"{err_curr_crr:.5f}",
            t["badge_pass"] if err_curr_crr <= tol_curr_crr else t["badge_fail"],
        ],
    ]
    render_markdown_table(
        [t["verif_metric"], t["verif_ref"], t["verif_computed"], t["verif_error"], t["verif_status"]],
        c2_rows,
        alignments=["left", "right", "right", "right", "center"],
    )

    # --- Check 3: Deep In-the-Money American Put Approaches Intrinsic Value as Rates Rise ---
    st.subheader(t["check3_title"])
    st.caption(t["check3_desc"])

    intr_ref = bench_data["itm_intrinsic"]
    itm_rows = bench_data["itm_rows"]
    c3_sweep_rows = []
    time_vals_lsm = []

    for row in itm_rows:
        tv_lsm = row["lsm_am"] - intr_ref
        time_vals_lsm.append(tv_lsm)
        se_str = f"±{row['lsm_se']:.4f}" if row["lsm_se"] > 0.0 else "t=0 ex"
        c3_sweep_rows.append(
            [
                f"{row['r'] * 100.0:.0f}%",
                f"{row['eu_bs']:.4f}",
                f"{row['crr_am']:.4f}",
                f"{row['lsm_am']:.4f} ({se_str})",
                f"{tv_lsm:+.4f}",
            ]
        )

    render_markdown_table(
        [t["c3_col_r"], t["c3_col_eu"], t["c3_col_crr"], t["c3_col_lsm"], t["c3_col_tv"]],
        c3_sweep_rows,
        alignments=["right", "right", "right", "right", "right"],
    )

    mono_tv_ok = (time_vals_lsm[-1] < time_vals_lsm[0]) and all(
        time_vals_lsm[i + 1] <= time_vals_lsm[i] + 0.05 for i in range(len(time_vals_lsm) - 1)
    )
    high_r_row = itm_rows[-1]
    err_high_lsm = abs(high_r_row["lsm_am"] - intr_ref)
    err_high_crr = abs(high_r_row["crr_am"] - intr_ref)

    render_markdown_table(
        [t["verif_metric"], t["verif_ref"], t["verif_computed"], t["verif_error"], t["verif_status"]],
        [
            [
                t["lbl_c3_mono"],
                "TV(1%) > ... → 0.00",
                f"{time_vals_lsm[0]:+.4f} → {time_vals_lsm[-1]:+.4f}",
                "Monotonic" if mono_tv_ok else "Non-monotonic",
                t["badge_pass"] if mono_tv_ok else t["badge_fail"],
            ],
            [
                t["lbl_c3_high_r_lsm"],
                f"{intr_ref:.6f}",
                f"{high_r_row['lsm_am']:.6f}",
                f"{err_high_lsm:.2e}",
                t["badge_pass"] if err_high_lsm < 1e-4 else t["badge_fail"],
            ],
            [
                t["lbl_c3_high_r_crr"],
                f"{intr_ref:.6f}",
                f"{high_r_row['crr_am']:.6f}",
                f"{err_high_crr:.2e}",
                t["badge_pass"] if err_high_crr < 1e-4 else t["badge_fail"],
            ],
        ],
        alignments=["left", "right", "right", "right", "center"],
    )


    # --- Round 4 uniform summary panel (rendered in the slot at the top) ---
    with verification_panel_slot.container():
        render_verification_panel(
            [
                VerificationCheck(
                    name_en="American LSM \u2265 European put",
                    name_zh="\u7f8e\u5f0f LSM \u4ef7\u683c\u4e0d\u4f4e\u4e8e\u6b27\u5f0f\u770b\u8dcc",
                    passed=bool(
                        margin_curr_bs >= -tol_c1_curr
                        and margin_curr_mc >= -1e-10
                        and margin_ls_bs >= -tol_c1_ls
                    ),
                    expected=">= 0",
                    actual=float(min(margin_curr_bs, margin_curr_mc, margin_ls_bs)),
                    tolerance=(
                        f"3 SE (current {tol_c1_curr:.4f}, "
                        f"LS2001 {tol_c1_ls:.4f})"
                    ),
                    detail_en=(
                        f"margins: current vs BS {margin_curr_bs:+.4f}, "
                        f"current vs MC {margin_curr_mc:+.4f}, "
                        f"LS2001 {margin_ls_bs:+.4f}"
                    ),
                    detail_zh=(
                        f"\u4f59\u91cf\uff1a\u5f53\u524d vs BS {margin_curr_bs:+.4f}\uff0c"
                        f"\u5f53\u524d vs MC {margin_curr_mc:+.4f}\uff0c"
                        f"LS2001 {margin_ls_bs:+.4f}"
                    ),
                ),
                VerificationCheck(
                    name_en="LSM vs 500-step binomial benchmark (LS2001)",
                    name_zh="LSM \u4e0e 500 \u6b65\u4e8c\u53c9\u6811\u57fa\u51c6\u5bf9\u6bd4\uff08LS2001\uff09",
                    passed=bool(
                        err_atm_hi <= tol_atm_hi
                        and err_ls_hi <= tol_ls_hi
                        and err_curr_crr <= tol_curr_crr
                    ),
                    expected=float(ls_crr_p),
                    actual=float(ls_hi["am_price"]),
                    tolerance=f"3.5 SE + 0.0005K ({tol_ls_hi:.4f})",
                    detail_en=(
                        f"ATM err {err_atm_hi:.4f} (tol {tol_atm_hi:.4f}); "
                        f"current err {err_curr_crr:.4f} (tol {tol_curr_crr:.4f})"
                    ),
                    detail_zh=(
                        f"ATM \u8bef\u5dee {err_atm_hi:.4f}\uff08\u5bb9\u5dee {tol_atm_hi:.4f}\uff09\uff1b"
                        f"\u5f53\u524d\u8bef\u5dee {err_curr_crr:.4f}\uff08\u5bb9\u5dee {tol_curr_crr:.4f}\uff09"
                    ),
                ),
                VerificationCheck(
                    name_en="Deep ITM American put \u2192 intrinsic value at high rates",
                    name_zh="\u6df1\u5ea6\u5b9e\u503c\u7f8e\u5f0f\u770b\u8dcc\u5728\u9ad8\u5229\u7387\u4e0b\u6536\u655b\u81f3\u5185\u5728\u4ef7\u503c",
                    passed=bool(
                        mono_tv_ok and err_high_lsm < 1e-4 and err_high_crr < 1e-4
                    ),
                    expected=float(intr_ref),
                    actual=float(high_r_row["lsm_am"]),
                    tolerance=1e-4,
                    detail_en=(
                        f"time value {time_vals_lsm[0]:+.4f} \u2192 "
                        f"{time_vals_lsm[-1]:+.4f}; CRR err {err_high_crr:.2e}"
                    ),
                    detail_zh=(
                        f"\u65f6\u95f4\u4ef7\u503c {time_vals_lsm[0]:+.4f} \u2192 "
                        f"{time_vals_lsm[-1]:+.4f}\uff1bCRR \u8bef\u5dee {err_high_crr:.2e}"
                    ),
                ),
            ],
            lang=lang,
            show_heading=False,
        )

    fig_verif = plot_verification_charts(bench_data, use_zh_plot)
    st.pyplot(fig_verif)
    plt.close(fig_verif)


if __name__ == "__main__":
    run_with_state_persistence(main, "lab16", PERSISTED_PARAMS)
