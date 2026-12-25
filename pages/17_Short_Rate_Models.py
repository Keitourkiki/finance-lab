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
    'inp_r0_pct': NO_DEFAULT,
    'inp_theta_pct': NO_DEFAULT,
    'inp_kappa': NO_DEFAULT,
    'inp_sigma_v_pct': NO_DEFAULT,
    'inp_sigma_c_pct': NO_DEFAULT,
    'inp_T_bond': NO_DEFAULT,
    'inp_T_opt': NO_DEFAULT,
    'inp_opt_type': NO_DEFAULT,
    'inp_K_opt': NO_DEFAULT,
    'inp_steps': NO_DEFAULT,
    'inp_paths': NO_DEFAULT,
    'inp_seed': NO_DEFAULT,
    'lab_m_initialized': NO_DEFAULT,
}
from mc_lab.stats_helpers import norm_cdf  # noqa: E402

# =============================================================================
# 1. Mathematical Core: Vasicek & CIR Analytic Formulas & Monte Carlo Engines
# =============================================================================

SQRT_2 = math.sqrt(2.0)
DEFAULT_SEED = 42

PRESETS = {
    "normal_upward": {
        "r0_pct": 3.00,
        "theta_pct": 5.50,
        "kappa": 0.50,
        "sigma_v_pct": 1.50,
        "sigma_c_pct": 8.00,
        "T_bond": 5.0,
        "T_opt": 1.0,
        "K_opt": 0.8200,
        "opt_type": "call",
    },
    "inverted": {
        "r0_pct": 6.50,
        "theta_pct": 4.00,
        "kappa": 0.60,
        "sigma_v_pct": 1.50,
        "sigma_c_pct": 8.00,
        "T_bond": 5.0,
        "T_opt": 1.0,
        "K_opt": 0.8400,
        "opt_type": "call",
    },
    "feller_violated": {
        "r0_pct": 2.00,
        "theta_pct": 3.00,
        "kappa": 0.30,
        "sigma_v_pct": 2.00,
        "sigma_c_pct": 20.00,
        "T_bond": 5.0,
        "T_opt": 1.0,
        "K_opt": 0.9000,
        "opt_type": "call",
    },
    "low_rate_neg": {
        "r0_pct": 1.00,
        "theta_pct": 2.00,
        "kappa": 0.35,
        "sigma_v_pct": 2.50,
        "sigma_c_pct": 10.00,
        "T_bond": 5.0,
        "T_opt": 1.0,
        "K_opt": 0.9400,
        "opt_type": "put",
    },
}



# -----------------------------------------------------------------------------
# Vasicek (1977) Analytic Bond, Yield & Jamshidian Bond-Option Formulas
# -----------------------------------------------------------------------------

def vasicek_ab(T, kappa, theta, sigma):
    """Return (ln A(T), B(T)) for Vasicek ZCB price P(0, T) = exp(ln_A - B * r0)."""
    tau = float(T)
    if tau <= 0.0:
        return 0.0, 0.0

    k = float(kappa)
    th = float(theta)
    s = float(sigma)

    if k <= 1e-8:
        b = tau
        ln_a = -0.5 * k * th * tau * tau + (s * s * tau * tau * tau) / 6.0
        return ln_a, b

    b = (1.0 - math.exp(-k * tau)) / k
    ln_a = (th - (s * s) / (2.0 * k * k)) * (b - tau) - (s * s * b * b) / (4.0 * k)
    return ln_a, b


def vasicek_bond_price(r0, T, kappa, theta, sigma):
    """Exact Vasicek zero-coupon bond price P(0, T). Supports scalar or NumPy array r0."""
    ln_a, b = vasicek_ab(T, kappa, theta, sigma)
    if np.ndim(r0) == 0:
        return math.exp(ln_a - b * float(r0))
    r_arr = np.asarray(r0, dtype=np.float64)
    return np.exp(ln_a - b * r_arr)


def vasicek_yield(r0, T, kappa, theta, sigma):
    """Continuously compounded Vasicek zero-coupon yield y(0, T) = -ln P(0, T) / T."""
    tau = float(T)
    if tau <= 1e-12:
        return float(r0)
    ln_a, b = vasicek_ab(tau, kappa, theta, sigma)
    return (b * float(r0) - ln_a) / tau


def vasicek_long_run_yield(kappa, theta, sigma):
    """Exact asymptotic Vasicek yield as T -> infinity: y_inf = theta - sigma^2 / (2 * kappa^2)."""
    return float(theta) - (float(sigma) ** 2) / (2.0 * float(kappa) ** 2)


def vasicek_bond_option_analytic(r0, T_opt, T_bond, K, kappa, theta, sigma, option_type="call"):
    """
    Jamshidian (1989) exact closed-form European option price on a unit-face-value
    zero-coupon bond maturing at T_bond, with option expiry T_opt < T_bond and strike K.
    """
    p_to = vasicek_bond_price(r0, T_opt, kappa, theta, sigma)
    p_tb = vasicek_bond_price(r0, T_bond, kappa, theta, sigma)

    if T_opt <= 0.0:
        return max(0.0, p_tb - K) if option_type == "call" else max(0.0, K - p_tb)

    _, b_rem = vasicek_ab(T_bond - T_opt, kappa, theta, sigma)
    if kappa <= 1e-8:
        var_r = sigma * sigma * T_opt
    else:
        var_r = (sigma * sigma) * (1.0 - math.exp(-2.0 * kappa * T_opt)) / (2.0 * kappa)

    sigma_p = b_rem * math.sqrt(max(var_r, 0.0))

    if sigma_p <= 1e-14:
        if option_type == "call":
            return max(0.0, p_tb - K * p_to)
        return max(0.0, K * p_to - p_tb)

    if K <= 0.0:
        return p_tb if option_type == "call" else 0.0

    h = math.log(p_tb / (p_to * K)) / sigma_p + 0.5 * sigma_p
    if option_type == "call":
        price = p_tb * norm_cdf(h) - K * p_to * norm_cdf(h - sigma_p)
    else:
        price = K * p_to * norm_cdf(-h + sigma_p) - p_tb * norm_cdf(-h)

    return {
        "price": float(max(0.0, price)),
        "p_to": float(p_to),
        "p_tb": float(p_tb),
        "fwd_bond": float(p_tb / p_to),
        "sigma_p": float(sigma_p),
        "h": float(h),
    }


# -----------------------------------------------------------------------------
# Cox-Ingersoll-Ross (CIR, 1985) Analytic Bond, Yield & Feller Diagnostics
# -----------------------------------------------------------------------------

def cir_feller_diagnostics(kappa, theta, sigma):
    """Evaluate the CIR Feller condition 2 * kappa * theta > sigma^2."""
    lhs = 2.0 * float(kappa) * float(theta)
    rhs = float(sigma) * float(sigma)
    if rhs <= 1e-16:
        return {"lhs": lhs, "rhs": rhs, "ratio": math.inf, "satisfied": True}
    ratio = lhs / rhs
    return {"lhs": lhs, "rhs": rhs, "ratio": ratio, "satisfied": lhs > rhs}


def cir_ab(T, kappa, theta, sigma):
    """
    Overflow-safe (ln A(T), B(T)) for CIR ZCB price P(0, T) = exp(ln_A - B * r0).
    Uses exp(-gamma * T) factorization so arbitrary large T never overflows.
    """
    tau = float(T)
    if tau <= 0.0:
        return 0.0, 0.0

    k = float(kappa)
    th = float(theta)
    s = float(sigma)

    if s <= 1e-8:
        if k <= 1e-8:
            return 0.0, tau
        b = (1.0 - math.exp(-k * tau)) / k
        ln_a = th * (b - tau)
        return ln_a, b

    gamma = math.sqrt(k * k + 2.0 * s * s)
    exp_neg = math.exp(-gamma * tau)
    denom = (gamma + k) + (gamma - k) * exp_neg
    b = 2.0 * (1.0 - exp_neg) / denom

    coeff = (2.0 * k * th) / (s * s)
    ln_a = coeff * (math.log(2.0 * gamma) + 0.5 * (k - gamma) * tau - math.log(denom))
    return ln_a, b


def cir_bond_price(r0, T, kappa, theta, sigma):
    """Exact CIR zero-coupon bond price P(0, T). Supports scalar or NumPy array r0."""
    ln_a, b = cir_ab(T, kappa, theta, sigma)
    if np.ndim(r0) == 0:
        return math.exp(ln_a - b * float(r0))
    r_arr = np.asarray(r0, dtype=np.float64)
    return np.exp(ln_a - b * r_arr)


def cir_yield(r0, T, kappa, theta, sigma):
    """Continuously compounded CIR zero-coupon yield y(0, T) = -ln P(0, T) / T."""
    tau = float(T)
    if tau <= 1e-12:
        return float(r0)
    ln_a, b = cir_ab(tau, kappa, theta, sigma)
    return (b * float(r0) - ln_a) / tau


def cir_long_run_yield(kappa, theta, sigma):
    """Exact asymptotic CIR yield as T -> infinity: y_inf = 2*kappa*theta / (gamma + kappa)."""
    k = float(kappa)
    th = float(theta)
    s = float(sigma)
    gamma = math.sqrt(k * k + 2.0 * s * s)
    return (2.0 * k * th) / (gamma + k)


# -----------------------------------------------------------------------------
# Seed-Fixed Monte Carlo Engines (Vasicek Exact Antithetic & CIR Exact Transition)
# -----------------------------------------------------------------------------

def simulate_vasicek_mc(r0, T, kappa, theta, sigma, n_steps=120, n_paths=20000, seed=DEFAULT_SEED, store_paths=True):
    """
    Simulate Vasicek short-rate paths via exact Gaussian transition with
    antithetic variates (+Z / -Z), and estimate ZCB price P(0, T) via trapezoidal
    discount integration.
    """
    half = max(2, int(n_paths) // 2)
    M = max(10, int(n_steps))
    dt = float(T) / float(M)

    if kappa <= 1e-8:
        exp_k = 1.0
        shift = 0.0
        step_sd = sigma * math.sqrt(dt)
    else:
        exp_k = math.exp(-kappa * dt)
        shift = theta * (1.0 - exp_k)
        step_sd = sigma * math.sqrt((1.0 - math.exp(-2.0 * kappa * dt)) / (2.0 * kappa))

    rng = np.random.default_rng(int(seed))
    r_pos = np.full(half, float(r0), dtype=np.float64)
    r_neg = np.full(half, float(r0), dtype=np.float64)

    int_pos = 0.5 * dt * r_pos
    int_neg = 0.5 * dt * r_neg

    n_vis = min(30, half)
    if store_paths:
        vis_paths = np.empty((n_vis, M + 1), dtype=np.float64)
        vis_paths[:, 0] = r0
    else:
        vis_paths = None

    min_rate = float(r0)
    neg_count = int(r0 < 0.0) * (2 * half)
    total_points = (2 * half) * (M + 1)

    for k in range(1, M + 1):
        z = rng.standard_normal(half)
        r_pos = r_pos * exp_k + shift + step_sd * z
        r_neg = r_neg * exp_k + shift - step_sd * z

        w_trap = 0.5 * dt if k == M else dt
        int_pos += w_trap * r_pos
        int_neg += w_trap * r_neg

        step_min = min(float(np.min(r_pos)), float(np.min(r_neg)))
        if step_min < min_rate:
            min_rate = step_min
        neg_count += int(np.sum(r_pos < 0.0)) + int(np.sum(r_neg < 0.0))

        if store_paths:
            vis_paths[:, k] = r_pos[:n_vis]

    disc_pos = np.exp(-int_pos)
    disc_neg = np.exp(-int_neg)
    pair_bond = 0.5 * (disc_pos + disc_neg)
    bond_mc = float(np.mean(pair_bond))
    bond_se = math.sqrt(float(np.var(pair_bond, ddof=1)) / float(half))

    return {
        "n_paths": 2 * half,
        "n_steps": M,
        "bond_mc": bond_mc,
        "bond_se": bond_se,
        "min_rate": min_rate,
        "neg_fraction": float(neg_count) / float(total_points),
        "mean_term_rate": float(0.5 * (np.mean(r_pos) + np.mean(r_neg))),
        "r_end_pos": r_pos,
        "r_end_neg": r_neg,
        "disc_pos": disc_pos,
        "disc_neg": disc_neg,
        "sample_paths": vis_paths,
    }


def simulate_cir_mc(r0, T, kappa, theta, sigma, n_steps=120, n_paths=20000, seed=DEFAULT_SEED, store_paths=True):
    """
    Simulate CIR short-rate paths with the exact scaled noncentral chi-square
    transition law (Glasserman 2004, Sec. 3.4):

        r_{t+dt} | r_t ~ c * chi'^2_d(lambda),
        c = sigma^2 * (1 - exp(-kappa * dt)) / (4 * kappa),
        d = 4 * kappa * theta / sigma^2,
        lambda = r_t * exp(-kappa * dt) / c.

    Exact transition sampling is unbiased for the state dynamics (no Euler
    drift/discretization bias) and keeps r_t >= 0 strictly by distribution
    support, even when the Feller condition is violated.  Because noncentral
    chi-square draws do not pair antithetically like Gaussian draws, the ZCB
    Monte Carlo mean and standard error are computed directly over all
    n_paths trajectories with trapezoidal discounting (no antithetic pairing
    for CIR).  The legacy ``r_end_pos`` / ``r_end_neg`` and ``disc_pos`` /
    ``disc_neg`` entries are retained only for return-shape compatibility as
    the first/second independent halves of the paths (not antithetic pairs),
    and ``truncation_rate`` is 0.0 because the exact transition truncates
    nothing.
    """
    N = max(2, int(n_paths))
    M = max(10, int(n_steps))
    dt = float(T) / float(M)

    rng = np.random.default_rng(int(seed))
    paths = np.empty((N, M + 1), dtype=np.float64)
    paths[:, 0] = max(0.0, float(r0))

    if sigma == 0.0:
        exp_kdt = math.exp(-kappa * dt)
        for step in range(M):
            paths[:, step + 1] = paths[:, step] * exp_kdt + theta * (1.0 - exp_kdt)
    else:
        exp_kdt = math.exp(-kappa * dt)
        if kappa > 0.0:
            c = (sigma * sigma * (1.0 - exp_kdt)) / (4.0 * kappa)
            df = (4.0 * kappa * theta) / (sigma * sigma)
        else:
            c = 0.25 * sigma * sigma * dt
            df = 0.0

        for step in range(M):
            r_prev = np.maximum(paths[:, step], 0.0)
            nonc = (r_prev * exp_kdt) / c
            pos = nonc > 0.0
            if df > 0.0 and np.all(pos):
                r_next = c * rng.noncentral_chisquare(df, nonc)
            else:
                r_next = np.zeros(N, dtype=np.float64)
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

    # Trapezoidal discounting; MC mean/SE over all n_paths (no pairing).
    integrals = 0.5 * dt * np.sum(paths[:, :-1] + paths[:, 1:], axis=1)
    disc = np.exp(-integrals)
    bond_mc = float(np.mean(disc))
    bond_se = float(np.std(disc, ddof=1) / math.sqrt(len(disc)))

    half = N // 2
    n_vis = min(30, N)
    return {
        "n_paths": N,
        "n_steps": M,
        "bond_mc": bond_mc,
        "bond_se": bond_se,
        "min_rate": float(np.min(paths)),
        "truncation_rate": 0.0,
        "mean_term_rate": float(np.mean(paths[:, -1])),
        "r_end": paths[:, -1].copy(),
        "disc": disc,
        "r_end_pos": paths[:half, -1].copy(),
        "r_end_neg": paths[half:, -1].copy(),
        "disc_pos": disc[:half].copy(),
        "disc_neg": disc[half:].copy(),
        "sample_paths": paths[:n_vis].copy() if store_paths else None,
    }

def price_bond_options_mc(
    r0,
    T_opt,
    T_bond,
    K,
    kappa,
    theta,
    sigma_v,
    sigma_c,
    n_steps=80,
    n_paths=20000,
    seed=DEFAULT_SEED,
    scan_strikes=None,
):
    """
    Price European Call and Put options on a zero-coupon bond maturing at T_bond
    (option expiry T_opt < T_bond) by Monte Carlo under both Vasicek (antithetic)
    and CIR (exact transition, all paths, no antithetic pairing), using pathwise
    discounting up to T_opt and exact bond prices P(T_opt, T_bond).
    """
    rem_T = float(T_bond) - float(T_opt)
    vas_sim = simulate_vasicek_mc(
        r0, T_opt, kappa, theta, sigma_v, n_steps=n_steps, n_paths=n_paths, seed=seed, store_paths=False
    )
    cir_sim = simulate_cir_mc(
        r0, T_opt, kappa, theta, sigma_c, n_steps=n_steps, n_paths=n_paths, seed=seed, store_paths=False
    )

    half = vas_sim["n_paths"] // 2

    # Bond prices at T_opt for each simulated path
    p_vas_pos = vasicek_bond_price(vas_sim["r_end_pos"], rem_T, kappa, theta, sigma_v)
    p_vas_neg = vasicek_bond_price(vas_sim["r_end_neg"], rem_T, kappa, theta, sigma_v)
    p_cir = cir_bond_price(cir_sim["r_end"], rem_T, kappa, theta, sigma_c)

    def eval_pair_stats(disc_p, disc_n, bond_p, bond_n, strike):
        c_pair = 0.5 * (disc_p * np.maximum(bond_p - strike, 0.0) + disc_n * np.maximum(bond_n - strike, 0.0))
        p_pair = 0.5 * (disc_p * np.maximum(strike - bond_p, 0.0) + disc_n * np.maximum(strike - bond_n, 0.0))
        c_mean = float(np.mean(c_pair))
        c_se = math.sqrt(float(np.var(c_pair, ddof=1)) / float(half))
        p_mean = float(np.mean(p_pair))
        p_se = math.sqrt(float(np.var(p_pair, ddof=1)) / float(half))
        return c_mean, c_se, p_mean, p_se

    vc_mc, vc_se, vp_mc, vp_se = eval_pair_stats(
        vas_sim["disc_pos"], vas_sim["disc_neg"], p_vas_pos, p_vas_neg, K
    )
    def eval_direct_stats(disc, bond, strike):
        # CIR: mean/SE directly over all n_paths exact-transition trajectories.
        c_payoff = disc * np.maximum(bond - strike, 0.0)
        p_payoff = disc * np.maximum(strike - bond, 0.0)
        n_all = len(disc)
        return (
            float(np.mean(c_payoff)),
            math.sqrt(float(np.var(c_payoff, ddof=1)) / float(n_all)),
            float(np.mean(p_payoff)),
            math.sqrt(float(np.var(p_payoff, ddof=1)) / float(n_all)),
        )

    cc_mc, cc_se, cp_mc, cp_se = eval_direct_stats(cir_sim["disc"], p_cir, K)

    scan_vas_call = None
    scan_vas_call_se = None
    scan_vas_put = None
    scan_vas_put_se = None
    if scan_strikes is not None:
        ks = np.asarray(scan_strikes, dtype=np.float64)
        scan_vas_call = np.empty(len(ks), dtype=np.float64)
        scan_vas_call_se = np.empty(len(ks), dtype=np.float64)
        scan_vas_put = np.empty(len(ks), dtype=np.float64)
        scan_vas_put_se = np.empty(len(ks), dtype=np.float64)
        for idx, kv in enumerate(ks):
            cm, cs, pm, ps = eval_pair_stats(
                vas_sim["disc_pos"], vas_sim["disc_neg"], p_vas_pos, p_vas_neg, float(kv)
            )
            scan_vas_call[idx] = cm
            scan_vas_call_se[idx] = cs
            scan_vas_put[idx] = pm
            scan_vas_put_se[idx] = ps

    n_hist = min(5000, half)
    return {
        "n_paths": 2 * half,
        "vas_call_mc": vc_mc,
        "vas_call_se": vc_se,
        "vas_put_mc": vp_mc,
        "vas_put_se": vp_se,
        "cir_call_mc": cc_mc,
        "cir_call_se": cc_se,
        "cir_put_mc": cp_mc,
        "cir_put_se": cp_se,
        "scan_vas_call": scan_vas_call,
        "scan_vas_call_se": scan_vas_call_se,
        "scan_vas_put": scan_vas_put,
        "scan_vas_put_se": scan_vas_put_se,
        "hist_p_vas": p_vas_pos[:n_hist].copy(),
        "hist_p_cir": p_cir[:n_hist].copy(),
    }


# =============================================================================
# 2. Bilingual Copy Dictionary (English & Simplified Chinese — Strictly Symmetric)
# =============================================================================

TEXT = {
    "en": {
        "page_title": "#17 · Short-Rate Models",
        "title": "#17 · Short-Rate Models",
        "subtitle": (
            "Explore Vasicek (1977) and Cox-Ingersoll-Ross (CIR, 1985) one-factor short-rate models: "
            "compare analytic zero-coupon bond prices and yield curves against Monte Carlo paths "
            "price bond options against Jamshidian's closed form, and audit live verification checks."
        ),
        "lang_label": "Language / 语言",
        "intro_expander": "Plain-Language Guide: Vasicek vs. CIR Short-Rate Models",
        "intro_body": (
            "**Short-rate models** describe how the instantaneous risk-free interest rate $r_t$ evolves randomly over time "
            "and pulls back toward a long-run average $\\theta$ at speed $\\kappa$:\n\n"
            "- **Vasicek (1977)**: $dr_t = \\kappa(\\theta - r_t)\\,dt + \\sigma_V\\,dW_t$. "
            "Because volatility $\\sigma_V$ is constant, $r_t$ is Gaussian—giving simple closed-form bond prices and "
            "exact **Jamshidian (1989)** bond-option formulas, at the cost of allowing **negative interest rates**.\n"
            "- **Cox-Ingersoll-Ross (CIR, 1985)**: $dr_t = \\kappa(\\theta - r_t)\\,dt + \\sigma_{\\text{CIR}}\\sqrt{r_t}\\,dW_t$. "
            "Multiplying diffusion by $\\sqrt{r_t}$ shrinks randomness as $r_t \\to 0$, keeping simulated rates **non-negative**. "
            "The **Feller condition ($2\\kappa\\theta > \\sigma_{\\text{CIR}}^2$)** guarantees the continuous process never even touches zero.\n\n"
            "Both models are **affine**, so zero-coupon bond prices take the exponential form $P(0, T) = A(T)e^{-B(T)r_0}$ "
            "and equal the risk-neutral expectation $\\mathbb{E}^{\\mathbb{Q}}[\\exp(-\\int_0^T r_s\\,ds)]$. "
            "Notice that as maturity $T \\to \\infty$, Vasicek yields converge to the convexity-adjusted long-run rate "
            "$y_\\infty = \\theta - \\frac{\\sigma_V^2}{2\\kappa^2}$."
        ),
        "sidebar_header": "Short-Rate & Bond Option Controls",
        "presets_label": "Quick Interest-Rate Presets",
        "preset_normal": "Normal Upward (Feller OK)",
        "preset_inverted": "Inverted Yield Curve",
        "preset_feller_viol": "CIR Feller Violated Stress",
        "preset_low_neg": "Low-Rate Negative Vasicek Demo",
        "rate_params_header": "Short-Rate Model Parameters",
        "inp_r0": "Initial Short Rate r₀ (%)",
        "inp_theta": "Long-Run Mean θ (%)",
        "inp_kappa": "Mean-Reversion Speed κ",
        "inp_sig_v": "Vasicek Volatility σ_V (%)",
        "inp_sig_c": "CIR Volatility σ_CIR (%)",
        "cir_equiv_caption": "Matched CIR instantaneous vol at θ: σ_CIR·√θ = {eq_vol:.2f}% (vs Vasicek σ_V = {sv:.2f}%)",
        "btn_match_vol": "Match CIR Vol to Vasicek at θ",
        "btn_match_help": "Sets σ_CIR = σ_V / √θ so both models have identical diffusion volatility when r = θ.",
        "bond_header": "Zero-Coupon Bond & Bond Option",
        "inp_tb": "Bond Maturity T_b (years)",
        "inp_to": "Bond Option Expiry T_o (years)",
        "inp_opt_type": "Bond Option Type",
        "call": "Call on ZCB",
        "put": "Put on ZCB",
        "inp_k_opt": "Bond Option Strike K (per $1 Face)",
        "btn_atm_k": "Set Strike K = ATM Forward Bond",
        "mc_header": "Monte Carlo Settings",
        "inp_steps": "Time Steps (M)",
        "inp_paths": "Monte Carlo Paths (N)",
        "inp_seed": "Random Seed (Fixed)",
        "err_positive_params": "Mean-reversion speed (κ), volatilities (σ_V, σ_CIR), and maturities must be strictly positive, with r₀ >= 0 and θ > 0 for CIR.",
        "err_opt_expiry": "Bond option expiry T_o must satisfy 0 < T_o < T_b (bond maturity).",
        "err_strike_bounds": "Bond option strike K must lie strictly inside (0, 1.5).",
        "sec1_header": "1. Analytic Bond Prices, Yield Curves & CIR Feller Condition",
        "sec1_desc": (
            "Compares Vasicek and CIR closed-form zero-coupon bond prices $P(0, T_b)$ against Monte Carlo "
            "(exact Gaussian antithetic transition for Vasicek; exact scaled noncentral chi-square transition for CIR)."
        ),
        "cir_exact_caption": "CIR paths are simulated with the exact scaled noncentral chi-square transition law (Glasserman 2004, Sec. 3.4) and trapezoidal discounting, eliminating Euler drift bias while keeping r_t ≥ 0 strictly.",
        "metric_vas_an": "Vasicek ZCB (Analytic)",
        "metric_vas_mc": "Vasicek ZCB (MC)",
        "metric_cir_an": "CIR ZCB (Analytic)",
        "metric_cir_mc": "CIR ZCB (MC)",
        "metric_feller_ratio": "CIR Feller 2κθ/σ²",
        "metric_feller_stat": "CIR Feller Status",
        "feller_pass": "SATISFIED",
        "feller_fail": "VIOLATED",
        "feller_box_pass": (
            "CIR Feller Condition SATISFIED: 2κθ = {lhs:.5f} > σ_CIR² = {rhs:.5f} (ratio = {ratio:.2f}x). "
            "Continuous CIR rates stay strictly positive almost surely (min simulated CIR rate = {min_cir:.4f}%)."
        ),
        "feller_box_fail": (
            "CIR Feller Condition VIOLATED: 2κθ = {lhs:.5f} <= σ_CIR² = {rhs:.5f} (ratio = {ratio:.2f}x). "
            "Continuous CIR rates can reach zero; the exact noncentral chi-square transition keeps "
            "simulated rates non-negative by distribution support (min simulated CIR rate = {min_cir:.4f}%)."
        ),
        "yield_caption": (
            "At T_b = {tb:g}Y: Vasicek Yield = {yv:.3f}% (asymptotic y_∞ = {yvi:.3f}%) | "
            "CIR Yield = {yc:.3f}% (asymptotic y_∞ = {yci:.3f}%) | Long-Run Mean θ = {th:.3f}%"
        ),
        "sec2_header": "2. Simulated Short-Rate Paths (Vasicek Exact vs. CIR Exact Transition)",
        "sec2_desc": (
            "Monte Carlo short-rate trajectories (seed={seed}, N={n:,}, M={m}; antithetic Vasicek, exact-transition CIR) showing mean reversion "
            "toward θ = {th:.2f}% and contrasting Gaussian negative-rate risk (Vasicek) against CIR non-negativity."
        ),
        "paths_caption": (
            "Path Diagnostics (all {pts:,} simulated rate evaluations): "
            "Vasicek min r = {v_min:+.3f}% (negative share = {v_neg:.2f}%) | "
            "CIR min r = {c_min:.4f}% (always >= 0 by exact-transition support)"
        ),
        "sec3_header": "3. Zero-Coupon Bond Option Pricing: Monte Carlo vs. Analytic Vasicek (Jamshidian)",
        "sec3_desc": (
            "Prices a European {otype} expiring at T_o = {to:g}Y with strike K = {k:.4f} on a $1 face-value zero-coupon bond "
            "maturing at T_b = {tb:g}Y. Vasicek Monte Carlo is benchmarked directly against Jamshidian's exact closed form."
        ),
        "metric_opt_an": "Vasicek Analytic (Jamshidian)",
        "metric_opt_mc": "Vasicek Bond Option (MC)",
        "metric_opt_err": "MC − Analytic Error",
        "metric_fwd_bond": "Forward Bond P(0,T_b)/P(0,T_o)",
        "metric_sig_p": "Vasicek Bond Vol σ_P",
        "metric_cir_opt": "CIR Bond Option (MC)",
        "opt_tbl_contract": "Bond Option Contract",
        "opt_tbl_vas_an": "Vasicek Analytic",
        "opt_tbl_vas_mc": "Vasicek MC (±1 SE)",
        "opt_tbl_err": "|MC − Analytic| (SE)",
        "opt_tbl_cir_mc": "CIR MC (±1 SE)",
        "lbl_opt_call": "European Call on {tb:g}Y ZCB (T_o={to:g}Y, K={k:.4f})",
        "lbl_opt_put": "European Put on {tb:g}Y ZCB (T_o={to:g}Y, K={k:.4f})",
        "lbl_opt_pcp": "Put-Call Parity (Call − Put vs P(0,T_b) − K·P(0,T_o))",
        "sec4_header": "4. Verification Panel — Reference Values & Error Checks",
        "verif_intro": (
            "This panel automatically audits four core short-rate model properties: "
            "(1) Monte Carlo bond and bond-option prices vs. analytic formulas within standard error, "
            "(2) Vasicek yield converging to its long-run mean as maturity grows, "
            "(3) CIR simulated rates remaining strictly non-negative, and "
            "(4) CIR Feller condition diagnostics."
        ),
        "badge_pass": "PASS",
        "badge_fail": "CHECK / FAIL",
        "badge_info": "INFO",
        "verif_metric": "Verification Check",
        "verif_ref": "Reference / Target",
        "verif_computed": "Computed Value",
        "verif_error": "Error / Margin",
        "verif_status": "Status",
        "check1_title": "Check 1 — MC Bond & Bond-Option Prices vs. Analytic Within Standard Error",
        "check1_desc": (
            "Verifies that Monte Carlo (antithetic Vasicek; exact-transition CIR over all paths) agrees with exact closed-form Vasicek ZCB, CIR ZCB, "
            "and Jamshidian Vasicek Bond Call/Put formulas within 3.5 standard errors."
        ),
        "lbl_c1_vas_zcb": "Vasicek ZCB Price P(0, {tb:g}Y): MC vs. Analytic",
        "lbl_c1_cir_zcb": "CIR ZCB Price P(0, {tb:g}Y): Exact-Transition MC vs. Analytic",
        "lbl_c1_vas_call": "Vasicek Bond Call (T_o={to:g}Y, T_b={tb:g}Y): MC vs. Jamshidian",
        "lbl_c1_vas_put": "Vasicek Bond Put (T_o={to:g}Y, T_b={tb:g}Y): MC vs. Jamshidian",
        "check2_title": "Check 2 — Vasicek Yield -> Long-Run Mean as Maturity Grows",
        "check2_desc": (
            "Sweeps maturity T from 1Y to 500Y. Under Vasicek, E[r_T] -> θ and the zero yield converges to "
            "the exact convexity-adjusted long-run limit y_∞ = θ − σ_V²/(2κ²) = {yinf:.4f}% "
            "(convexity offset = −{conv_bps:.2f} bps below θ = {th:.4f}%)."
        ),
        "c2_col_t": "Maturity T (yr)",
        "c2_col_y": "Vasicek Yield y(0, T)",
        "c2_col_ert": "Expected Rate E[r_T]",
        "c2_col_gap_inf": "|y(0, T) − y_∞|",
        "c2_col_gap_th": "|y(0, T) − θ|",
        "lbl_c2_lim_yinf": "Long-Maturity Yield y(0, 500Y) vs. Exact Limit y_∞ = θ − σ²/(2κ²)",
        "lbl_c2_low_vol": "Low-Vol Check (σ_V = 0.1%): y(0, 500Y) vs. Long-Run Mean θ",
        "lbl_c2_ert": "Expected Short Rate E[r_500] vs. Long-Run Mean θ",
        "check3_title": "Check 3 — CIR Rates Stay Non-Negative in Simulation",
        "check3_desc": (
            "Audits the minimum simulated rate across every path and time step for both your current CIR parameters "
            "and a severe Feller-violated stress test (r₀=1%, θ=2%, κ=0.30, σ_CIR=25%, Feller ratio=0.19x, seed=42)."
        ),
        "lbl_c3_curr_cir": "Current Params CIR Min Rate ({pts:,} grid evals)",
        "lbl_c3_stress_cir": "Feller-Violated Stress CIR Min Rate (10,000 paths, seed=42)",
        "lbl_c3_curr_vas": "Contrast — Current Params Vasicek Min Rate (Gaussian, can be < 0)",
        "check4_title": "Check 4 — Feller Condition Display for CIR (2κθ > σ_CIR²)",
        "check4_desc": (
            "Evaluates 2κθ vs. σ_CIR² and the dimensionless Feller ratio 2κθ/σ_CIR² for your current CIR configuration "
            "alongside a reference Feller-satisfied benchmark (κ=0.50, θ=5.0%, σ_CIR=8.0%)."
        ),
        "lbl_c4_curr_lhs": "Current CIR: 2κθ vs. σ_CIR²",
        "lbl_c4_curr_ratio": "Current CIR: Feller Ratio 2κθ / σ_CIR² (> 1 required)",
        "lbl_c4_curr_trunc": "Current CIR: Exact-Transition Min Simulated Rate",
        "lbl_c4_ref": "Reference Benchmark CIR (κ=0.5, θ=5%, σ=8%): Feller Condition",
        "cjk_font_fallback_note": "Note: Plot axes use English/symbolic labels because no CJK font was detected on this system.",
    },
    "zh": {
        "page_title": "#17 · 短期利率模型（Vasicek & CIR）",
        "title": "#17 · 短期利率模型（Vasicek & CIR）",
        "subtitle": (
            "深入对比 Vasicek (1977) 与 Cox-Ingersoll-Ross (CIR, 1985) 单因子短期利率模型："
            "核验解析零息债券价格与收益率曲线、蒙特卡洛利率路径（Vasicek 对偶、CIR 精确转移）、债券期权定价（Jamshidian 解析解），以及实时校验面板。"
        ),
        "lang_label": "Language / 语言",
        "intro_expander": "通俗导读：Vasicek 与 CIR 短期利率模型有何区别？",
        "intro_body": (
            "**短期利率模型（Short-Rate Models）**刻画瞬时无风险利率 $r_t$ 如何随机波动并围绕长期均值 $\\theta$ 以速度 $\\kappa$ 均值回归：\n\n"
            "- **Vasicek (1977)**：$dr_t = \\kappa(\\theta - r_t)\\,dt + \\sigma_V\\,dW_t$。"
            "扩散波动率 $\\sigma_V$ 为常数，$r_t$ 服从正态分布，因此债券价格与 **Jamshidian (1989)** 债券期权均存在简洁闭式解，但缺点是允许出现**负利率**。\n"
            "- **Cox-Ingersoll-Ross (CIR, 1985)**：$dr_t = \\kappa(\\theta - r_t)\\,dt + \\sigma_{\\text{CIR}}\\sqrt{r_t}\\,dW_t$。"
            "扩散项乘以 $\\sqrt{r_t}$ 使得利率趋近 0 时波动自动衰减，从而保证模拟利率**非负**。"
            "**Feller 条件（$2\\kappa\\theta > \\sigma_{\\text{CIR}}^2$）**进一步保证连续过程严格大于 0 而不触及零边界。\n\n"
            "两个模型均属于**仿射期限结构模型**，零息债券价格均可写为 $P(0, T) = A(T)e^{-B(T)r_0}$ 且等于风险中性贴现期望 "
            "$\\mathbb{E}^{\\mathbb{Q}}[\\exp(-\\int_0^T r_s\\,ds)]$。当到期期限 $T \\to \\infty$ 时，Vasicek 零息收益率收敛至带凸性调整的长期水平 "
            "$y_\\infty = \\theta - \\frac{\\sigma_V^2}{2\\kappa^2}$。"
        ),
        "sidebar_header": "短期利率与债券期权参数",
        "presets_label": "一键载入利率情景预设",
        "preset_normal": "正常向上曲线（满足 Feller）",
        "preset_inverted": "倒挂收益率曲线",
        "preset_feller_viol": "CIR 违背 Feller 压力测试",
        "preset_low_neg": "低利率负 Vasicek 演示",
        "rate_params_header": "短期利率模型参数",
        "inp_r0": "初始短期利率 r₀ (%)",
        "inp_theta": "长期均值利率 θ (%)",
        "inp_kappa": "均值回归速度 κ",
        "inp_sig_v": "Vasicek 波动率 σ_V (%)",
        "inp_sig_c": "CIR 波动率 σ_CIR (%)",
        "cir_equiv_caption": "CIR 在 θ 处的瞬时波动率：σ_CIR·√θ = {eq_vol:.2f}%（对比 Vasicek σ_V = {sv:.2f}%）",
        "btn_match_vol": "令 CIR 在 θ 处瞬时波动率匹配 Vasicek",
        "btn_match_help": "自动设置 σ_CIR = σ_V / √θ，使两模型在 r = θ 处具有相同瞬时扩散幅度。",
        "bond_header": "零息债券与债券期权条款",
        "inp_tb": "标的零息债券期限 T_b（年）",
        "inp_to": "债券期权到期时间 T_o（年）",
        "inp_opt_type": "债券期权类型",
        "call": "零息债券看涨 (Call)",
        "put": "零息债券看跌 (Put)",
        "inp_k_opt": "债券期权行权价 K（每 1 元面值）",
        "btn_atm_k": "将行权价 K 设为平值远期债价",
        "mc_header": "蒙特卡洛模拟设置",
        "inp_steps": "时间离散步数 (M)",
        "inp_paths": "蒙特卡洛模拟总路径数 (N)",
        "inp_seed": "固定随机种子 (Seed)",
        "err_positive_params": "均值回归速度 (κ)、波动率 (σ_V, σ_CIR) 与期限必须严格大于 0，且 CIR 要求 r₀ >= 0、θ > 0。",
        "err_opt_expiry": "债券期权到期时间 T_o 必须满足 0 < T_o < T_b（标的债券期限）。",
        "err_strike_bounds": "债券期权行权价 K 必须严格位于 (0, 1.5) 之间。",
        "sec1_header": "1. 解析零息债券价格、收益率曲线与 CIR Feller 条件",
        "sec1_desc": "对比 Vasicek 与 CIR 零息债券解析价格 $P(0, T_b)$ 与蒙特卡洛模拟（Vasicek 采用精确高斯对偶转移，CIR 采用精确缩放非中心卡方转移）。",
        "cir_exact_caption": "CIR 利率路径采用精确缩放非中心卡方转移分布（Glasserman 2004 第 3.4 节）配合梯形法积分折现，消除了 Euler 离散化漂移偏差并严格保证 r_t ≥ 0。",
        "metric_vas_an": "Vasicek 债价（解析）",
        "metric_vas_mc": "Vasicek 债价（MC）",
        "metric_cir_an": "CIR 债价（解析）",
        "metric_cir_mc": "CIR 债价（MC）",
        "metric_feller_ratio": "CIR Feller 比值",
        "metric_feller_stat": "CIR Feller 状态",
        "feller_pass": "满足 SATISFIED",
        "feller_fail": "违背 VIOLATED",
        "feller_box_pass": (
            "CIR 满足 Feller 条件：2κθ = {lhs:.5f} > σ_CIR² = {rhs:.5f}（比值 = {ratio:.2f}x）。"
            "连续 CIR 短期利率几乎必然严格为正（模拟最低 CIR 利率 = {min_cir:.4f}%）。"
        ),
        "feller_box_fail": (
            "CIR 违背 Feller 条件：2κθ = {lhs:.5f} <= σ_CIR² = {rhs:.5f}（比值 = {ratio:.2f}x）。"
            "连续 CIR 利率可能触及 0；精确非中心卡方转移分布由其支撑保证模拟利率非负"
            "（模拟最低 CIR 利率 = {min_cir:.4f}%）。"
        ),
        "yield_caption": (
            "在 T_b = {tb:g} 年：Vasicek 零息收益率 = {yv:.3f}%（渐近极限 y_∞ = {yvi:.3f}%）| "
            "CIR 零息收益率 = {yc:.3f}%（渐近极限 y_∞ = {yci:.3f}%）| 长期均值 θ = {th:.3f}%"
        ),
        "sec2_header": "2. 蒙特卡洛短期利率路径（Vasicek 精确转移 vs. CIR 精确转移）",
        "sec2_desc": "蒙特卡洛短期利率路径（seed={seed}, N={n:,}, M={m}；Vasicek 对偶、CIR 精确转移），对比利率向 θ = {th:.2f}% 的均值回归特征以及 Vasicek 负利率风险与 CIR 非负约束。",
        "paths_caption": (
            "路径诊断（全部 {pts:,} 个模拟网格点）："
            "Vasicek 最低利率 = {v_min:+.3f}%（负利率占比 = {v_neg:.2f}%）| "
            "CIR 最低利率 = {c_min:.4f}%（精确转移分布支撑保证恒 >= 0）"
        ),
        "sec3_header": "3. 零息债券期权定价：蒙特卡洛 vs. Vasicek 解析公式 (Jamshidian)",
        "sec3_desc": "为到期日 T_o = {to:g} 年、行权价 K = {k:.4f}、标的为 T_b = {tb:g} 年期 1 元面值零息债券的欧式{otype}定价，并将 Vasicek 蒙特卡洛与 Jamshidian 精确闭式解对比。",
        "metric_opt_an": "Vasicek 解析价 (Jamshidian)",
        "metric_opt_mc": "Vasicek 债券期权 (MC)",
        "metric_opt_err": "MC − 解析误差",
        "metric_fwd_bond": "远期债价 P(0,T_b)/P(0,T_o)",
        "metric_sig_p": "Vasicek 债券波动率 σ_P",
        "metric_cir_opt": "CIR 债券期权 (MC)",
        "opt_tbl_contract": "债券期权合约",
        "opt_tbl_vas_an": "Vasicek 解析解",
        "opt_tbl_vas_mc": "Vasicek MC (±1 SE)",
        "opt_tbl_err": "|MC − 解析| (SE)",
        "opt_tbl_cir_mc": "CIR MC (±1 SE)",
        "lbl_opt_call": "{tb:g}Y 零息债券欧式看涨 (T_o={to:g}Y, K={k:.4f})",
        "lbl_opt_put": "{tb:g}Y 零息债券欧式看跌 (T_o={to:g}Y, K={k:.4f})",
        "lbl_opt_pcp": "债券期权平价检验 (Call − Put vs P(0,T_b) − K·P(0,T_o))",
        "sec4_header": "4. 数值验证面板 — 参考值与误差校验",
        "verif_intro": (
            "本面板实时检验短期利率模型的四项核心性质："
            "(1) 蒙特卡洛债券与债券期权价格在标准误内匹配解析解；"
            "(2) Vasicek 收益率随到期期限增长收敛至长期均值水平；"
            "(3) CIR 模拟利率全程严格保持非负；"
            "(4) CIR Feller 条件数值诊断。"
        ),
        "badge_pass": "通过 PASS",
        "badge_fail": "异常 / 未通过",
        "badge_info": "参考 INFO",
        "verif_metric": "校验项 / 指标",
        "verif_ref": "参考值 / 理论目标",
        "verif_computed": "计算结果",
        "verif_error": "误差 / 余量",
        "verif_status": "状态",
        "check1_title": "校验 1 — 蒙特卡洛债券与债券期权价格 vs. 解析解（标准误内一致）",
        "check1_desc": "检验蒙特卡洛（Vasicek 对偶；CIR 精确转移、全路径）在 3.5 倍标准误容差内与 Vasicek 零息债、CIR 零息债及 Jamshidian 债券看涨/看跌解析公式保持一致。",
        "lbl_c1_vas_zcb": "Vasicek 零息债 P(0, {tb:g}Y)：MC vs. 解析解",
        "lbl_c1_cir_zcb": "CIR 零息债 P(0, {tb:g}Y)：精确转移 MC vs. 解析解",
        "lbl_c1_vas_call": "Vasicek 债券看涨期权 (T_o={to:g}Y, T_b={tb:g}Y)：MC vs. Jamshidian",
        "lbl_c1_vas_put": "Vasicek 债券看跌期权 (T_o={to:g}Y, T_b={tb:g}Y)：MC vs. Jamshidian",
        "check2_title": "校验 2 — Vasicek 收益率随期限增长收敛至长期均值",
        "check2_desc": (
            "将期限 T 从 1 年扫至 500 年：预期短期利率 E[r_T] → θ，且零息收益率精确收敛至带凸性调整的渐近极限 "
            "y_∞ = θ − σ_V²/(2κ²) = {yinf:.4f}%（凸性偏移 = −{conv_bps:.2f} bps，θ = {th:.4f}%）。"
        ),
        "c2_col_t": "到期期限 T（年）",
        "c2_col_y": "Vasicek 收益率 y(0, T)",
        "c2_col_ert": "预期利率 E[r_T]",
        "c2_col_gap_inf": "|y(0, T) − y_∞|",
        "c2_col_gap_th": "|y(0, T) − θ|",
        "lbl_c2_lim_yinf": "超长期收益率 y(0, 500Y) vs. 精确极限 y_∞ = θ − σ²/(2κ²)",
        "lbl_c2_low_vol": "低波动率检验 (σ_V = 0.1%)：y(0, 500Y) vs. 长期均值 θ",
        "lbl_c2_ert": "预期短期利率 E[r_500] vs. 长期均值 θ",
        "check3_title": "校验 3 — CIR 模拟短期利率全程保持非负 (r_t >= 0)",
        "check3_desc": "检查当前参数与极端违背 Feller 压力情景（r₀=1%, θ=2%, κ=0.30, σ_CIR=25%, Feller 比值=0.19x, seed=42）下全部模拟网格点的最低 CIR 利率。",
        "lbl_c3_curr_cir": "当前参数 CIR 最低模拟利率（全部 {pts:,} 点）",
        "lbl_c3_stress_cir": "违背 Feller 压力测试 CIR 最低利率（10,000 路径，seed=42）",
        "lbl_c3_curr_vas": "对比参考 — 当前参数 Vasicek 最低模拟利率（高斯分布可 < 0）",
        "check4_title": "校验 4 — CIR Feller 条件诊断 (2κθ > σ_CIR²)",
        "check4_desc": "展示当前 CIR 参数与标准满足 Feller 基准（κ=0.50, θ=5.0%, σ_CIR=8.0%）的 2κθ、σ_CIR² 与无量纲 Feller 比值。",
        "lbl_c4_curr_lhs": "当前 CIR：2κθ vs. σ_CIR²",
        "lbl_c4_curr_ratio": "当前 CIR：Feller 比值 2κθ / σ_CIR²（需 > 1）",
        "lbl_c4_curr_trunc": "当前 CIR：精确转移模拟最低利率",
        "lbl_c4_ref": "标准参考基准 CIR (κ=0.5, θ=5%, σ=8%)：Feller 条件",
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


def plot_yield_and_bond_curves(r0, kappa, theta, sigma_v, sigma_c, T_bond, vas_mc_res, cir_mc_res, use_zh_labels):
    """Dual-panel chart: (Left) Analytic yield curves; (Right) ZCB price curves + MC dots at T_bond."""
    t_grid = np.linspace(0.1, max(30.0, T_bond * 1.2), 200)
    y_vas = [vasicek_yield(r0, float(tm), kappa, theta, sigma_v) * 100.0 for tm in t_grid]
    y_cir = [cir_yield(r0, float(tm), kappa, theta, sigma_c) * 100.0 for tm in t_grid]
    p_vas = [vasicek_bond_price(r0, float(tm), kappa, theta, sigma_v) for tm in t_grid]
    p_cir = [cir_bond_price(r0, float(tm), kappa, theta, sigma_c) for tm in t_grid]

    y_vas_inf = vasicek_long_run_yield(kappa, theta, sigma_v) * 100.0

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.4), dpi=120)

    # Left: Yield Curves
    ax1.plot(
        t_grid,
        y_vas,
        color="#2563EB",
        linewidth=2.3,
        label=("Vasicek 解析收益率 y(0, T)" if use_zh_labels else "Vasicek Analytic Yield y(0, T)"),
    )
    ax1.plot(
        t_grid,
        y_cir,
        color="#059669",
        linewidth=2.2,
        linestyle="--",
        label=("CIR 解析收益率 y(0, T)" if use_zh_labels else "CIR Analytic Yield y(0, T)"),
    )
    ax1.axhline(
        theta * 100.0,
        color="#6B7280",
        linestyle=":",
        linewidth=1.5,
        label=(f"长期均值 θ = {theta * 100.0:.2f}%" if use_zh_labels else f"Long-Run Mean θ = {theta * 100.0:.2f}%"),
    )
    ax1.axhline(
        y_vas_inf,
        color="#DC2626",
        linestyle="-.",
        linewidth=1.3,
        alpha=0.85,
        label=(f"Vasicek 渐近 y_∞ = {y_vas_inf:.2f}%" if use_zh_labels else f"Vasicek Asymptote y_∞ = {y_vas_inf:.2f}%"),
    )
    ax1.axvline(T_bond, color="#9CA3AF", linestyle=":", linewidth=1.1)
    ax1.set_title(
        "Vasicek 与 CIR 零息收益率曲线对比" if use_zh_labels else "Vasicek vs. CIR Analytic Yield Curves",
        fontsize=11,
        fontweight="bold",
    )
    ax1.set_xlabel("期限 T（年）" if use_zh_labels else "Maturity T (Years)")
    ax1.set_ylabel("连续复利收益率 (%)" if use_zh_labels else "Zero-Coupon Yield (%)")
    ax1.grid(True, linestyle=":", alpha=0.55)
    ax1.legend(frameon=True, fontsize=8.0)

    # Right: Bond Price Curves + MC points at T_bond
    ax2.plot(
        t_grid,
        p_vas,
        color="#2563EB",
        linewidth=2.3,
        label=("Vasicek 解析 P(0, T)" if use_zh_labels else "Vasicek Analytic P(0, T)"),
    )
    ax2.plot(
        t_grid,
        p_cir,
        color="#059669",
        linewidth=2.2,
        linestyle="--",
        label=("CIR 解析 P(0, T)" if use_zh_labels else "CIR Analytic P(0, T)"),
    )
    ax2.errorbar(
        [T_bond],
        [vas_mc_res["bond_mc"]],
        yerr=[1.96 * vas_mc_res["bond_se"]],
        fmt="o",
        color="#1D4ED8",
        markersize=7,
        capsize=4,
        zorder=6,
        label=("Vasicek MC (±1.96 SE)" if use_zh_labels else "Vasicek MC at T_b (±1.96 SE)"),
    )
    ax2.errorbar(
        [T_bond],
        [cir_mc_res["bond_mc"]],
        yerr=[1.96 * cir_mc_res["bond_se"]],
        fmt="s",
        color="#047857",
        markersize=6.5,
        capsize=4,
        zorder=6,
        label=("CIR MC (±1.96 SE)" if use_zh_labels else "CIR MC at T_b (±1.96 SE)"),
    )
    ax2.set_title(
        "零息债券价格曲线与蒙特卡洛核验" if use_zh_labels else "Zero-Coupon Bond Price Curves & MC Check",
        fontsize=11,
        fontweight="bold",
    )
    ax2.set_xlabel("期限 T（年）" if use_zh_labels else "Maturity T (Years)")
    ax2.set_ylabel("零息债券价格 P(0, T)" if use_zh_labels else "Bond Price P(0, T)")
    ax2.set_ylim(0.0, 1.05)
    ax2.grid(True, linestyle=":", alpha=0.55)
    ax2.legend(frameon=True, fontsize=8.0)

    fig.tight_layout()
    return fig


def plot_short_rate_paths(vas_mc, cir_mc, r0, T_bond, kappa, theta, sigma_v, use_zh_labels):
    """Side-by-side simulated short-rate paths for Vasicek (exact) vs CIR (exact transition)."""
    t_grid = np.linspace(0.0, T_bond, vas_mc["n_steps"] + 1)
    mean_curve = (r0 * np.exp(-kappa * t_grid) + theta * (1.0 - np.exp(-kappa * t_grid))) * 100.0
    vas_sd = sigma_v * np.sqrt((1.0 - np.exp(-2.0 * kappa * t_grid)) / (2.0 * kappa)) * 100.0

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.3), dpi=120)

    # Left: Vasicek paths
    vp = vas_mc["sample_paths"] * 100.0
    lbl_neg_added = False
    for idx in range(min(25, vp.shape[0])):
        has_neg = bool(np.any(vp[idx] < 0.0))
        if has_neg:
            lbl = ("跌破 0 的 Vasicek 路径" if use_zh_labels else "Path Dipping < 0%") if not lbl_neg_added else None
            lbl_neg_added = True
            ax1.plot(t_grid, vp[idx], color="#EF4444", linewidth=1.2, alpha=0.75, label=lbl)
        else:
            ax1.plot(t_grid, vp[idx], color="#93C5FD", linewidth=0.9, alpha=0.75)

    ax1.plot(
        t_grid,
        mean_curve,
        color="#1D4ED8",
        linewidth=2.3,
        label=("理论均值 E[r_t]" if use_zh_labels else "Analytical Mean E[r_t]"),
    )
    ax1.fill_between(
        t_grid,
        mean_curve - 2.0 * vas_sd,
        mean_curve + 2.0 * vas_sd,
        color="#2563EB",
        alpha=0.10,
        label=("±2σ 理论区间" if use_zh_labels else "±2 SD Band"),
    )
    ax1.axhline(theta * 100.0, color="#6B7280", linestyle=":", linewidth=1.3, label=f"θ = {theta * 100.0:.2f}%")
    ax1.axhline(0.0, color="#111827", linestyle="--", linewidth=1.2)
    ax1.set_title(
        "Vasicek 精确转移模拟路径（允许负利率）" if use_zh_labels else "Vasicek Exact-Transition Paths (Gaussian)",
        fontsize=10.8,
        fontweight="bold",
    )
    ax1.set_xlabel("时间 t（年）" if use_zh_labels else "Time t (Years)")
    ax1.set_ylabel("短期利率 r(t) (%)" if use_zh_labels else "Short Rate r(t) (%)")
    ax1.grid(True, linestyle=":", alpha=0.55)
    ax1.legend(frameon=True, fontsize=7.8)

    # Right: CIR paths (non-negative)
    cp = cir_mc["sample_paths"] * 100.0
    for idx in range(min(25, cp.shape[0])):
        ax2.plot(t_grid, cp[idx], color="#6EE7B7", linewidth=0.95, alpha=0.78)
    ax2.plot(
        t_grid,
        cp[0],
        color="#047857",
        linewidth=1.8,
        label=("示例 CIR 路径 #1" if use_zh_labels else "Sample CIR Path #1"),
    )
    ax2.plot(
        t_grid,
        mean_curve,
        color="#111827",
        linewidth=2.2,
        linestyle="--",
        label=("理论均值 E[r_t]" if use_zh_labels else "Analytical Mean E[r_t]"),
    )
    ax2.axhline(theta * 100.0, color="#6B7280", linestyle=":", linewidth=1.3, label=f"θ = {theta * 100.0:.2f}%")
    ax2.axhline(
        0.0,
        color="#DC2626",
        linestyle="--",
        linewidth=1.4,
        label=("非负下界 r = 0%" if use_zh_labels else "Non-Negativity Floor r = 0%"),
    )
    ax2.set_ylim(bottom=min(-0.2, float(np.min(cp)) - 0.2))
    ax2.set_title(
        "CIR 精确转移模拟路径（严格非负 r >= 0）"
        if use_zh_labels
        else "CIR Exact-Transition Paths (Strictly Non-Negative)",
        fontsize=10.8,
        fontweight="bold",
    )
    ax2.set_xlabel("时间 t（年）" if use_zh_labels else "Time t (Years)")
    ax2.set_ylabel("短期利率 r(t) (%)" if use_zh_labels else "Short Rate r(t) (%)")
    ax2.grid(True, linestyle=":", alpha=0.55)
    ax2.legend(frameon=True, fontsize=7.8)

    fig.tight_layout()
    return fig


def plot_bond_option_diagnostics(
    scan_ks,
    opt_mc,
    r0,
    T_opt,
    T_bond,
    K,
    kappa,
    theta,
    sigma_v,
    opt_type,
    use_zh_labels,
):
    """
    Dual-panel Bond Option figure:
      Left:  Vasicek Analytic curve vs MC points across strikes K.
      Right: Simulated bond price distribution P(T_opt, T_bond) at option expiry with strike K.
    """
    k_dense = np.linspace(float(scan_ks[0]), float(scan_ks[-1]), 120)
    an_dense = [
        vasicek_bond_option_analytic(r0, T_opt, T_bond, float(kv), kappa, theta, sigma_v, option_type=opt_type)["price"]
        for kv in k_dense
    ]

    mc_pts = opt_mc["scan_vas_call"] if opt_type == "call" else opt_mc["scan_vas_put"]
    mc_ses = opt_mc["scan_vas_call_se"] if opt_type == "call" else opt_mc["scan_vas_put_se"]

    p_to = vasicek_bond_price(r0, T_opt, kappa, theta, sigma_v)
    p_tb = vasicek_bond_price(r0, T_bond, kappa, theta, sigma_v)
    intr_dense = (
        np.maximum(p_tb - k_dense * p_to, 0.0)
        if opt_type == "call"
        else np.maximum(k_dense * p_to - p_tb, 0.0)
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.3), dpi=120)

    # Left: Option Price vs Strike K
    ax1.plot(
        k_dense,
        an_dense,
        color="#2563EB",
        linewidth=2.3,
        label=("Vasicek 解析价 (Jamshidian)" if use_zh_labels else "Vasicek Analytic (Jamshidian)"),
    )
    ax1.errorbar(
        scan_ks,
        mc_pts,
        yerr=1.96 * mc_ses,
        fmt="o",
        color="#DC2626",
        markersize=5.5,
        capsize=3.5,
        zorder=6,
        label=("Vasicek MC (±1.96 SE)" if use_zh_labels else "Vasicek MC (±1.96 SE)"),
    )
    ax1.plot(
        k_dense,
        intr_dense,
        color="#6B7280",
        linestyle=":",
        linewidth=1.4,
        label=("贴现远期内在价值" if use_zh_labels else "Discounted Forward Intrinsic"),
    )
    ax1.axvline(K, color="#059669", linestyle="--", linewidth=1.3, label=f"K = {K:.4f}")
    ax1.set_title(
        "零息债券期权价格 vs. 行权价 K" if use_zh_labels else "Bond Option Price vs. Strike K",
        fontsize=11,
        fontweight="bold",
    )
    ax1.set_xlabel("债券期权行权价 K" if use_zh_labels else "Bond Option Strike (K)")
    ax1.set_ylabel("期权价格（每 1 元面值）" if use_zh_labels else "Option Price (per $1 Face)")
    ax1.grid(True, linestyle=":", alpha=0.55)
    ax1.legend(frameon=True, fontsize=8.0)

    # Right: Simulated bond price P(T_opt, T_bond) distribution at expiry T_opt
    hv = opt_mc["hist_p_vas"]
    hc = opt_mc["hist_p_cir"]
    lo_q = min(float(np.percentile(hv, 0.5)), float(np.percentile(hc, 0.5)), K * 0.96)
    hi_q = max(float(np.percentile(hv, 99.5)), float(np.percentile(hc, 99.5)), K * 1.04)
    bins = np.linspace(lo_q, hi_q, 45)

    ax2.hist(
        hv,
        bins=bins,
        density=True,
        alpha=0.45,
        color="#2563EB",
        label=("Vasicek 到期债价 P(T_o, T_b)" if use_zh_labels else "Vasicek Bond Price P(T_o, T_b)"),
    )
    ax2.hist(
        hc,
        bins=bins,
        density=True,
        alpha=0.40,
        color="#059669",
        label=("CIR 到期债价 P(T_o, T_b)" if use_zh_labels else "CIR Bond Price P(T_o, T_b)"),
    )
    ax2.axvline(K, color="#DC2626", linestyle="--", linewidth=1.8, label=f"K = {K:.4f}")
    ax2.set_title(
        f"期权到期日 T_o = {T_opt:g}Y 的标的债券价格分布"
        if use_zh_labels
        else f"Underlying Bond Price Distribution at T_o = {T_opt:g}Y",
        fontsize=11,
        fontweight="bold",
    )
    ax2.set_xlabel("债券价格 P(T_o, T_b)" if use_zh_labels else "Bond Price P(T_o, T_b)")
    ax2.set_ylabel("概率密度" if use_zh_labels else "Density")
    ax2.grid(True, linestyle=":", alpha=0.55)
    ax2.legend(frameon=True, fontsize=8.0)

    fig.tight_layout()
    return fig


def plot_vasicek_asymptote(r0, kappa, theta, sigma_v, use_zh_labels):
    """Semi-log plot showing Vasicek zero yield converging to y_inf = theta - sigma^2/(2*kappa^2)."""
    t_vals = np.geomspace(0.25, 500.0, 200)
    y_vals = [vasicek_yield(r0, float(tm), kappa, theta, sigma_v) * 100.0 for tm in t_vals]
    y_low_vol = [vasicek_yield(r0, float(tm), kappa, theta, 0.001) * 100.0 for tm in t_vals]
    y_inf = vasicek_long_run_yield(kappa, theta, sigma_v) * 100.0

    fig, ax = plt.subplots(figsize=(7.8, 3.6), dpi=120)
    ax.semilogx(
        t_vals,
        y_vals,
        color="#2563EB",
        linewidth=2.3,
        label=(f"当前 Vasicek y(0, T) (σ_V={sigma_v * 100.0:.2f}%)" if use_zh_labels else f"Current Vasicek y(0, T) (σ_V={sigma_v * 100.0:.2f}%)"),
    )
    ax.semilogx(
        t_vals,
        y_low_vol,
        color="#7C3AED",
        linewidth=1.7,
        linestyle="--",
        label=("低波动参考 (σ_V=0.10%) → θ" if use_zh_labels else "Low-Vol Ref (σ_V=0.10%) → θ"),
    )
    ax.axhline(
        theta * 100.0,
        color="#059669",
        linestyle=":",
        linewidth=1.6,
        label=(f"长期均值 θ = {theta * 100.0:.3f}%" if use_zh_labels else f"Long-Run Mean θ = {theta * 100.0:.3f}%"),
    )
    ax.axhline(
        y_inf,
        color="#DC2626",
        linestyle="-.",
        linewidth=1.5,
        label=(f"精确渐近极限 y_∞ = {y_inf:.3f}%" if use_zh_labels else f"Exact Asymptote y_∞ = {y_inf:.3f}%"),
    )
    ax.set_title(
        "Vasicek 收益率随期限增长向长期极限收敛（对数期限轴）"
        if use_zh_labels
        else "Vasicek Yield Convergence to Long-Run Limit (Log Maturity)",
        fontsize=10.6,
        fontweight="bold",
    )
    ax.set_xlabel("到期期限 T（年，对数坐标）" if use_zh_labels else "Maturity T (Years, Log Scale)")
    ax.set_ylabel("连续复利收益率 (%)" if use_zh_labels else "Zero Yield (%)")
    ax.grid(True, which="both", linestyle=":", alpha=0.55)
    ax.legend(frameon=True, fontsize=8.0)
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
# 5. Session State Initialization & Callbacks
# =============================================================================

def apply_preset(preset_key):
    cfg = PRESETS[preset_key]
    st.session_state["inp_r0_pct"] = float(cfg["r0_pct"])
    st.session_state["inp_theta_pct"] = float(cfg["theta_pct"])
    st.session_state["inp_kappa"] = float(cfg["kappa"])
    st.session_state["inp_sigma_v_pct"] = float(cfg["sigma_v_pct"])
    st.session_state["inp_sigma_c_pct"] = float(cfg["sigma_c_pct"])
    st.session_state["inp_T_bond"] = float(cfg["T_bond"])
    st.session_state["inp_T_opt"] = float(cfg["T_opt"])
    st.session_state["inp_K_opt"] = float(cfg["K_opt"])
    st.session_state["inp_opt_type"] = cfg["opt_type"]


def init_session_state():
    """Initialize all persistent widget defaults cleanly."""
    if "lang" not in st.session_state:
        st.session_state["lang"] = "en"
    if "inp_steps" not in st.session_state:
        st.session_state["inp_steps"] = 120
    if "inp_paths" not in st.session_state:
        st.session_state["inp_paths"] = 20000
    if "inp_seed" not in st.session_state:
        st.session_state["inp_seed"] = DEFAULT_SEED
    if "lab_m_initialized" not in st.session_state:
        apply_preset("normal_upward")
        st.session_state["lab_m_initialized"] = True


def cb_load_preset(preset_key):
    apply_preset(preset_key)


def cb_match_cir_vol():
    theta = float(st.session_state["inp_theta_pct"]) / 100.0
    sig_v = float(st.session_state["inp_sigma_v_pct"]) / 100.0
    if theta > 1e-6:
        sig_c = sig_v / math.sqrt(theta)
        st.session_state["inp_sigma_c_pct"] = round(min(100.0, max(0.5, sig_c * 100.0)), 2)


def cb_set_atm_strike():
    r0 = float(st.session_state["inp_r0_pct"]) / 100.0
    theta = float(st.session_state["inp_theta_pct"]) / 100.0
    kappa = float(st.session_state["inp_kappa"])
    sigma_v = float(st.session_state["inp_sigma_v_pct"]) / 100.0
    T_bond = float(st.session_state["inp_T_bond"])
    T_opt = float(st.session_state["inp_T_opt"])
    if 0.0 < T_opt < T_bond and kappa > 0.0 and sigma_v > 0.0:
        p_to = vasicek_bond_price(r0, T_opt, kappa, theta, sigma_v)
        p_tb = vasicek_bond_price(r0, T_bond, kappa, theta, sigma_v)
        st.session_state["inp_K_opt"] = round(min(1.45, max(0.05, p_tb / p_to)), 4)


# =============================================================================
# 6. Main Streamlit Application
# =============================================================================

def main():
    st.set_page_config(
        page_title="#17 · Short-Rate Models",
        page_icon="🏦",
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
        st.button(t["preset_normal"], on_click=cb_load_preset, args=("normal_upward",))
        st.button(t["preset_inverted"], on_click=cb_load_preset, args=("inverted",))
        st.button(t["preset_feller_viol"], on_click=cb_load_preset, args=("feller_violated",))
        st.button(t["preset_low_neg"], on_click=cb_load_preset, args=("low_rate_neg",))

        st.divider()
        st.subheader(t["rate_params_header"])
        st.number_input(
            t["inp_r0"],
            min_value=0.0,
            max_value=25.0,
            step=0.25,
            format="%.2f",
            key="inp_r0_pct",
        )
        st.number_input(
            t["inp_theta"],
            min_value=0.10,
            max_value=25.0,
            step=0.25,
            format="%.2f",
            key="inp_theta_pct",
        )
        st.number_input(
            t["inp_kappa"],
            min_value=0.05,
            max_value=5.0,
            step=0.05,
            format="%.2f",
            key="inp_kappa",
        )
        st.number_input(
            t["inp_sig_v"],
            min_value=0.10,
            max_value=10.0,
            step=0.10,
            format="%.2f",
            key="inp_sigma_v_pct",
        )
        st.number_input(
            t["inp_sig_c"],
            min_value=0.50,
            max_value=100.0,
            step=0.50,
            format="%.2f",
            key="inp_sigma_c_pct",
        )

        th_preview = float(st.session_state["inp_theta_pct"]) / 100.0
        sc_preview = float(st.session_state["inp_sigma_c_pct"]) / 100.0
        sv_preview = float(st.session_state["inp_sigma_v_pct"])
        st.caption(
            t["cir_equiv_caption"].format(
                eq_vol=sc_preview * math.sqrt(max(th_preview, 0.0)) * 100.0,
                sv=sv_preview,
            )
        )
        st.button(t["btn_match_vol"], on_click=cb_match_cir_vol, help=t["btn_match_help"])

        st.divider()
        st.subheader(t["bond_header"])
        st.number_input(
            t["inp_tb"],
            min_value=0.5,
            max_value=30.0,
            step=0.5,
            format="%.2f",
            key="inp_T_bond",
        )
        st.number_input(
            t["inp_to"],
            min_value=0.1,
            max_value=29.0,
            step=0.25,
            format="%.2f",
            key="inp_T_opt",
        )
        st.selectbox(
            t["inp_opt_type"],
            options=["call", "put"],
            format_func=lambda x: t["call"] if x == "call" else t["put"],
            key="inp_opt_type",
        )
        st.number_input(
            t["inp_k_opt"],
            min_value=0.01,
            max_value=1.49,
            step=0.01,
            format="%.4f",
            key="inp_K_opt",
        )
        st.button(t["btn_atm_k"], on_click=cb_set_atm_strike)

        st.divider()
        st.subheader(t["mc_header"])
        st.slider(t["inp_steps"], min_value=40, max_value=250, step=10, key="inp_steps")
        st.slider(t["inp_paths"], min_value=4000, max_value=40000, step=2000, key="inp_paths")
        st.number_input(t["inp_seed"], min_value=0, max_value=999999, step=1, key="inp_seed")

    r0 = float(st.session_state["inp_r0_pct"]) / 100.0
    theta = float(st.session_state["inp_theta_pct"]) / 100.0
    kappa = float(st.session_state["inp_kappa"])
    sigma_v = float(st.session_state["inp_sigma_v_pct"]) / 100.0
    sigma_c = float(st.session_state["inp_sigma_c_pct"]) / 100.0
    T_bond = float(st.session_state["inp_T_bond"])
    T_opt = float(st.session_state["inp_T_opt"])
    opt_type = st.session_state["inp_opt_type"]
    K_opt = float(st.session_state["inp_K_opt"])
    n_steps = int(st.session_state["inp_steps"])
    n_paths = int(st.session_state["inp_paths"])
    seed = int(st.session_state["inp_seed"])

    # Friendly Input Validation
    if r0 < 0.0 or theta <= 0.0 or kappa <= 0.0 or sigma_v <= 0.0 or sigma_c <= 0.0 or T_bond <= 0.0:
        st.error(t["err_positive_params"])
        return
    if not (0.0 < T_opt < T_bond):
        st.error(t["err_opt_expiry"])
        return
    if not (0.0 < K_opt < 1.5):
        st.error(t["err_strike_bounds"])
        return

    # -------------------------------------------------------------------------
    # Core Computations: Analytic Prices, MC Paths & Bond Options
    # -------------------------------------------------------------------------
    p_vas_an = vasicek_bond_price(r0, T_bond, kappa, theta, sigma_v)
    p_cir_an = cir_bond_price(r0, T_bond, kappa, theta, sigma_c)
    y_vas_tb = vasicek_yield(r0, T_bond, kappa, theta, sigma_v)
    y_cir_tb = cir_yield(r0, T_bond, kappa, theta, sigma_c)
    feller = cir_feller_diagnostics(kappa, theta, sigma_c)

    vas_mc = simulate_vasicek_mc(
        r0, T_bond, kappa, theta, sigma_v, n_steps=n_steps, n_paths=n_paths, seed=seed, store_paths=True
    )
    cir_mc = simulate_cir_mc(
        r0, T_bond, kappa, theta, sigma_c, n_steps=n_steps, n_paths=n_paths, seed=seed, store_paths=True
    )

    opt_call_an = vasicek_bond_option_analytic(r0, T_opt, T_bond, K_opt, kappa, theta, sigma_v, "call")
    opt_put_an = vasicek_bond_option_analytic(r0, T_opt, T_bond, K_opt, kappa, theta, sigma_v, "put")

    # Strike scan around forward bond price for bond-option chart
    fwd_b = opt_call_an["fwd_bond"]
    k_span = max(0.03, 2.5 * opt_call_an["sigma_p"] * fwd_b)
    k_lo = max(0.05, min(K_opt - 0.02, fwd_b - k_span))
    k_hi = min(1.20, max(K_opt + 0.02, fwd_b + k_span))
    scan_ks = np.linspace(k_lo, k_hi, 7)

    opt_steps = max(60, min(120, n_steps))
    opt_mc = price_bond_options_mc(
        r0,
        T_opt,
        T_bond,
        K_opt,
        kappa,
        theta,
        sigma_v,
        sigma_c,
        n_steps=opt_steps,
        n_paths=n_paths,
        seed=seed,
        scan_strikes=scan_ks,
    )

    # -------------------------------------------------------------------------
    # Section 1: Analytic Bond Prices, Yield Curves & CIR Feller Condition
    # -------------------------------------------------------------------------
    st.header(t["sec1_header"])
    st.markdown(t["sec1_desc"])
    st.caption(t["cir_exact_caption"])

    feller_ratio_str = "∞" if math.isinf(feller["ratio"]) else f"{feller['ratio']:.2f}x"
    m1, m2, m3, m4, m5, m6 = st.columns(6)
    m1.metric(t["metric_vas_an"], f"{p_vas_an:.5f}")
    m2.metric(
        t["metric_vas_mc"],
        f"{vas_mc['bond_mc']:.5f}",
        delta=f"±{vas_mc['bond_se']:.5f} SE",
        delta_color="off",
    )
    m3.metric(t["metric_cir_an"], f"{p_cir_an:.5f}")
    m4.metric(
        t["metric_cir_mc"],
        f"{cir_mc['bond_mc']:.5f}",
        delta=f"±{cir_mc['bond_se']:.5f} SE",
        delta_color="off",
    )
    m5.metric(t["metric_feller_ratio"], feller_ratio_str)
    m6.metric(
        t["metric_feller_stat"],
        t["feller_pass"] if feller["satisfied"] else t["feller_fail"],
    )

    if feller["satisfied"]:
        st.success(
            t["feller_box_pass"].format(
                lhs=feller["lhs"],
                rhs=feller["rhs"],
                ratio=feller["ratio"],
                min_cir=cir_mc["min_rate"] * 100.0,
            )
        )
    else:
        st.warning(
            t["feller_box_fail"].format(
                lhs=feller["lhs"],
                rhs=feller["rhs"],
                ratio=feller["ratio"],
                min_cir=cir_mc["min_rate"] * 100.0,
            )
        )

    fig_yc = plot_yield_and_bond_curves(
        r0, kappa, theta, sigma_v, sigma_c, T_bond, vas_mc, cir_mc, use_zh_plot
    )
    st.pyplot(fig_yc)
    plt.close(fig_yc)

    st.caption(
        t["yield_caption"].format(
            tb=T_bond,
            yv=y_vas_tb * 100.0,
            yvi=vasicek_long_run_yield(kappa, theta, sigma_v) * 100.0,
            yc=y_cir_tb * 100.0,
            yci=cir_long_run_yield(kappa, theta, sigma_c) * 100.0,
            th=theta * 100.0,
        )
    )

    st.divider()

    # -------------------------------------------------------------------------
    # Section 2: Monte Carlo Short-Rate Paths
    # -------------------------------------------------------------------------
    st.header(t["sec2_header"])
    st.markdown(
        t["sec2_desc"].format(seed=seed, n=vas_mc["n_paths"], m=n_steps, th=theta * 100.0)
    )

    fig_paths = plot_short_rate_paths(
        vas_mc, cir_mc, r0, T_bond, kappa, theta, sigma_v, use_zh_plot
    )
    st.pyplot(fig_paths)
    plt.close(fig_paths)

    total_grid_evals = vas_mc["n_paths"] * (n_steps + 1)
    st.caption(
        t["paths_caption"].format(
            pts=total_grid_evals,
            v_min=vas_mc["min_rate"] * 100.0,
            v_neg=vas_mc["neg_fraction"] * 100.0,
            c_min=cir_mc["min_rate"] * 100.0,
        )
    )

    st.divider()

    # -------------------------------------------------------------------------
    # Section 3: Bond Option Pricing (MC vs. Analytic Vasicek)
    # -------------------------------------------------------------------------
    st.header(t["sec3_header"])
    otype_str = t["call"] if opt_type == "call" else t["put"]
    st.markdown(t["sec3_desc"].format(otype=otype_str, to=T_opt, k=K_opt, tb=T_bond))

    sel_an = opt_call_an if opt_type == "call" else opt_put_an
    sel_mc = opt_mc["vas_call_mc"] if opt_type == "call" else opt_mc["vas_put_mc"]
    sel_se = opt_mc["vas_call_se"] if opt_type == "call" else opt_mc["vas_put_se"]
    sel_cir_mc = opt_mc["cir_call_mc"] if opt_type == "call" else opt_mc["cir_put_mc"]
    sel_cir_se = opt_mc["cir_call_se"] if opt_type == "call" else opt_mc["cir_put_se"]

    opt_diff = sel_mc - sel_an["price"]
    opt_z = abs(opt_diff) / max(sel_se, 1e-12)

    o1, o2, o3, o4, o5, o6 = st.columns(6)
    o1.metric(t["metric_opt_an"], f"{sel_an['price']:.5f}")
    o2.metric(
        t["metric_opt_mc"],
        f"{sel_mc:.5f}",
        delta=f"±{sel_se:.5f} SE",
        delta_color="off",
    )
    o3.metric(t["metric_opt_err"], f"{opt_diff:+.5f}", delta=f"{opt_z:.2f} SE", delta_color="off")
    o4.metric(t["metric_fwd_bond"], f"{sel_an['fwd_bond']:.5f}")
    o5.metric(t["metric_sig_p"], f"{sel_an['sigma_p'] * 100.0:.2f}%")
    o6.metric(
        t["metric_cir_opt"],
        f"{sel_cir_mc:.5f}",
        delta=f"±{sel_cir_se:.5f} SE",
        delta_color="off",
    )

    err_c_opt = abs(opt_mc["vas_call_mc"] - opt_call_an["price"])
    err_p_opt = abs(opt_mc["vas_put_mc"] - opt_put_an["price"])
    pcp_rhs = opt_call_an["p_tb"] - K_opt * opt_call_an["p_to"]
    pcp_an_lhs = opt_call_an["price"] - opt_put_an["price"]
    pcp_mc_lhs = opt_mc["vas_call_mc"] - opt_mc["vas_put_mc"]
    pcp_cir_lhs = opt_mc["cir_call_mc"] - opt_mc["cir_put_mc"]

    render_markdown_table(
        [
            t["opt_tbl_contract"],
            t["opt_tbl_vas_an"],
            t["opt_tbl_vas_mc"],
            t["opt_tbl_err"],
            t["opt_tbl_cir_mc"],
        ],
        [
            [
                t["lbl_opt_call"].format(tb=T_bond, to=T_opt, k=K_opt),
                f"{opt_call_an['price']:.6f}",
                f"{opt_mc['vas_call_mc']:.6f} (±{opt_mc['vas_call_se']:.5f})",
                f"{err_c_opt:.6f} ({err_c_opt / max(opt_mc['vas_call_se'], 1e-12):.2f} SE)",
                f"{opt_mc['cir_call_mc']:.6f} (±{opt_mc['cir_call_se']:.5f})",
            ],
            [
                t["lbl_opt_put"].format(tb=T_bond, to=T_opt, k=K_opt),
                f"{opt_put_an['price']:.6f}",
                f"{opt_mc['vas_put_mc']:.6f} (±{opt_mc['vas_put_se']:.5f})",
                f"{err_p_opt:.6f} ({err_p_opt / max(opt_mc['vas_put_se'], 1e-12):.2f} SE)",
                f"{opt_mc['cir_put_mc']:.6f} (±{opt_mc['cir_put_se']:.5f})",
            ],
            [
                t["lbl_opt_pcp"],
                f"{pcp_an_lhs:+.6f} (ref {pcp_rhs:+.6f})",
                f"{pcp_mc_lhs:+.6f}",
                f"{abs(pcp_an_lhs - pcp_rhs):.2e}",
                f"{pcp_cir_lhs:+.6f}",
            ],
        ],
        alignments=["left", "right", "right", "right", "right"],
    )

    fig_opt = plot_bond_option_diagnostics(
        scan_ks, opt_mc, r0, T_opt, T_bond, K_opt, kappa, theta, sigma_v, opt_type, use_zh_plot
    )
    st.pyplot(fig_opt)
    plt.close(fig_opt)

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

    # --- Check 1: MC Bond & Bond-Option Prices vs. Analytic Within Standard Error ---
    st.subheader(t["check1_title"])
    st.caption(t["check1_desc"])

    err_vas_b = abs(vas_mc["bond_mc"] - p_vas_an)
    tol_vas_b = max(3.5 * vas_mc["bond_se"], 1e-5)

    err_cir_b = abs(cir_mc["bond_mc"] - p_cir_an)
    # Exact transition: no Euler discretization buffer; tolerance is 3.5 SE.
    tol_cir_b = 3.5 * cir_mc["bond_se"]

    tol_opt_c = max(3.5 * opt_mc["vas_call_se"], 1e-5)
    tol_opt_p = max(3.5 * opt_mc["vas_put_se"], 1e-5)

    c1_rows = [
        [
            t["lbl_c1_vas_zcb"].format(tb=T_bond),
            f"{p_vas_an:.6f} (±{tol_vas_b:.5f})",
            f"{vas_mc['bond_mc']:.6f}",
            f"{err_vas_b:.6f} ({err_vas_b / max(vas_mc['bond_se'], 1e-12):.2f} SE)",
            t["badge_pass"] if err_vas_b <= tol_vas_b else t["badge_fail"],
        ],
        [
            t["lbl_c1_cir_zcb"].format(tb=T_bond),
            f"{p_cir_an:.6f} (±{tol_cir_b:.5f})",
            f"{cir_mc['bond_mc']:.6f}",
            f"{err_cir_b:.6f} ({err_cir_b / max(cir_mc['bond_se'], 1e-12):.2f} SE)",
            t["badge_pass"] if err_cir_b <= tol_cir_b else t["badge_fail"],
        ],
        [
            t["lbl_c1_vas_call"].format(to=T_opt, tb=T_bond),
            f"{opt_call_an['price']:.6f} (±{tol_opt_c:.5f})",
            f"{opt_mc['vas_call_mc']:.6f}",
            f"{err_c_opt:.6f} ({err_c_opt / max(opt_mc['vas_call_se'], 1e-12):.2f} SE)",
            t["badge_pass"] if err_c_opt <= tol_opt_c else t["badge_fail"],
        ],
        [
            t["lbl_c1_vas_put"].format(to=T_opt, tb=T_bond),
            f"{opt_put_an['price']:.6f} (±{tol_opt_p:.5f})",
            f"{opt_mc['vas_put_mc']:.6f}",
            f"{err_p_opt:.6f} ({err_p_opt / max(opt_mc['vas_put_se'], 1e-12):.2f} SE)",
            t["badge_pass"] if err_p_opt <= tol_opt_p else t["badge_fail"],
        ],
    ]
    render_markdown_table(
        [t["verif_metric"], t["verif_ref"], t["verif_computed"], t["verif_error"], t["verif_status"]],
        c1_rows,
        alignments=["left", "right", "right", "right", "center"],
    )

    # --- Check 2: Vasicek Yield -> Long-Run Mean as Maturity Grows ---
    y_inf = vasicek_long_run_yield(kappa, theta, sigma_v)
    conv_bps = (theta - y_inf) * 1e4

    st.subheader(t["check2_title"])
    st.caption(
        t["check2_desc"].format(yinf=y_inf * 100.0, conv_bps=conv_bps, th=theta * 100.0)
    )

    sweep_mats = [1.0, 5.0, 10.0, 30.0, 100.0, 500.0]
    c2_sweep_rows = []
    for tm in sweep_mats:
        yt = vasicek_yield(r0, tm, kappa, theta, sigma_v)
        ert = r0 * math.exp(-kappa * tm) + theta * (1.0 - math.exp(-kappa * tm))
        c2_sweep_rows.append(
            [
                f"{tm:g}Y",
                f"{yt * 100.0:.4f}%",
                f"{ert * 100.0:.4f}%",
                f"{abs(yt - y_inf) * 1e4:.2f} bps",
                f"{abs(yt - theta) * 1e4:.2f} bps",
            ]
        )
    render_markdown_table(
        [t["c2_col_t"], t["c2_col_y"], t["c2_col_ert"], t["c2_col_gap_inf"], t["c2_col_gap_th"]],
        c2_sweep_rows,
        alignments=["right", "right", "right", "right", "right"],
    )

    y_500 = vasicek_yield(r0, 500.0, kappa, theta, sigma_v)
    y_500_low_vol = vasicek_yield(r0, 500.0, kappa, theta, 0.001)
    ert_500 = r0 * math.exp(-kappa * 500.0) + theta * (1.0 - math.exp(-kappa * 500.0))

    err_y500_inf = abs(y_500 - y_inf)
    err_y500_lv = abs(y_500_low_vol - theta)
    err_ert500 = abs(ert_500 - theta)

    # Tolerance scales cleanly with 1 / (kappa * 500)
    tol_y500 = max(5e-4, 2.0 * (abs(r0 - theta) + (sigma_v ** 2) / (kappa ** 2)) / (kappa * 500.0))

    render_markdown_table(
        [t["verif_metric"], t["verif_ref"], t["verif_computed"], t["verif_error"], t["verif_status"]],
        [
            [
                t["lbl_c2_lim_yinf"],
                f"{y_inf * 100.0:.5f}%",
                f"{y_500 * 100.0:.5f}%",
                f"{err_y500_inf * 1e4:.3f} bps",
                t["badge_pass"] if err_y500_inf <= tol_y500 else t["badge_fail"],
            ],
            [
                t["lbl_c2_low_vol"],
                f"{theta * 100.0:.5f}%",
                f"{y_500_low_vol * 100.0:.5f}%",
                f"{err_y500_lv * 1e4:.3f} bps",
                t["badge_pass"] if err_y500_lv <= max(5e-4, 2.0 * abs(r0 - theta) / (kappa * 500.0) + 1e-4) else t["badge_fail"],
            ],
            [
                t["lbl_c2_ert"],
                f"{theta * 100.0:.6f}%",
                f"{ert_500 * 100.0:.6f}%",
                f"{err_ert500:.2e}",
                t["badge_pass"] if err_ert500 < 1e-8 else t["badge_fail"],
            ],
        ],
        alignments=["left", "right", "right", "right", "center"],
    )

    fig_asym = plot_vasicek_asymptote(r0, kappa, theta, sigma_v, use_zh_plot)
    st.pyplot(fig_asym)
    plt.close(fig_asym)

    # --- Check 3: CIR Rates Stay Non-Negative in Simulation ---
    st.subheader(t["check3_title"])
    st.caption(t["check3_desc"])

    stress_cir = simulate_cir_mc(
        0.01, 5.0, 0.30, 0.02, 0.25, n_steps=100, n_paths=10000, seed=DEFAULT_SEED, store_paths=False
    )

    c3_rows = [
        [
            t["lbl_c3_curr_cir"].format(pts=total_grid_evals),
            ">= 0.0000%",
            f"{cir_mc['min_rate'] * 100.0:.6f}%",
            "exact transition",
            t["badge_pass"] if cir_mc["min_rate"] >= 0.0 else t["badge_fail"],
        ],
        [
            t["lbl_c3_stress_cir"],
            ">= 0.0000%",
            f"{stress_cir['min_rate'] * 100.0:.6f}%",
            "exact transition",
            t["badge_pass"] if stress_cir["min_rate"] >= 0.0 else t["badge_fail"],
        ],
        [
            t["lbl_c3_curr_vas"],
            "Gaussian (unbounded)",
            f"{vas_mc['min_rate'] * 100.0:+.4f}%",
            f"neg {vas_mc['neg_fraction'] * 100.0:.2f}%",
            t["badge_info"],
        ],
    ]
    render_markdown_table(
        [t["verif_metric"], t["verif_ref"], t["verif_computed"], t["verif_error"], t["verif_status"]],
        c3_rows,
        alignments=["left", "right", "right", "right", "center"],
    )

    # --- Check 4: Feller Condition Display for CIR ---
    st.subheader(t["check4_title"])
    st.caption(t["check4_desc"])

    ref_feller = cir_feller_diagnostics(0.50, 0.05, 0.08)

    c4_rows = [
        [
            t["lbl_c4_curr_lhs"],
            f"2κθ > {feller['rhs']:.5f}",
            f"2κθ = {feller['lhs']:.5f}",
            f"margin {feller['lhs'] - feller['rhs']:+.5f}",
            t["badge_pass"] if feller["satisfied"] else t["badge_info"],
        ],
        [
            t["lbl_c4_curr_ratio"],
            "> 1.00x",
            feller_ratio_str,
            t["feller_pass"] if feller["satisfied"] else t["feller_fail"],
            t["badge_pass"] if feller["satisfied"] else t["badge_info"],
        ],
        [
            t["lbl_c4_curr_trunc"],
            ">= 0.0000%",
            f"{cir_mc['min_rate'] * 100.0:.4f}%",
            "exact nc-χ² support",
            t["badge_pass"] if cir_mc["min_rate"] >= 0.0 else t["badge_fail"],
        ],
        [
            t["lbl_c4_ref"],
            "2κθ > σ² (ratio > 1)",
            f"{ref_feller['lhs']:.4f} vs {ref_feller['rhs']:.4f} ({ref_feller['ratio']:.2f}x)",
            f"margin +{ref_feller['lhs'] - ref_feller['rhs']:.4f}",
            t["badge_pass"] if ref_feller["satisfied"] else t["badge_fail"],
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
                    name_en="MC vs analytic bond price (Vasicek / CIR)",
                    name_zh="\u8499\u7279\u5361\u6d1b\u4e0e\u89e3\u6790\u503a\u5238\u4ef7\u683c\u5bf9\u6bd4\uff08Vasicek / CIR\uff09",
                    passed=bool(
                        abs(cir_mc["bond_mc"] - p_cir_an) <= 3.5 * cir_mc["bond_se"]
                        and err_vas_b <= tol_vas_b
                        and err_c_opt <= tol_opt_c
                        and err_p_opt <= tol_opt_p
                    ),
                    expected=float(p_cir_an),
                    actual=float(cir_mc["bond_mc"]),
                    tolerance="3.5 SE",
                    detail_en=(
                        f"CIR ZCB err {err_cir_b:.2e} = "
                        f"{err_cir_b / max(cir_mc['bond_se'], 1e-12):.2f} SE; "
                        f"Vasicek bond err {err_vas_b:.2e}; "
                        f"bond-option errs {err_c_opt:.2e} / {err_p_opt:.2e}"
                    ),
                    detail_zh=(
                        f"CIR 零息债误差 {err_cir_b:.2e} = "
                        f"{err_cir_b / max(cir_mc['bond_se'], 1e-12):.2f} SE；"
                        f"Vasicek 债误差 {err_vas_b:.2e}；"
                        f"债券期权误差 {err_c_opt:.2e} / {err_p_opt:.2e}"
                    ),
                ),
                VerificationCheck(
                    name_en="Long-run yield asymptote",
                    name_zh="\u957f\u671f\u6536\u76ca\u7387\u6e10\u8fd1\u6781\u9650\u68c0\u9a8c",
                    passed=bool(
                        err_y500_inf <= tol_y500
                        and err_y500_lv
                        <= max(5e-4, 2.0 * abs(r0 - theta) / (kappa * 500.0) + 1e-4)
                        and err_ert500 < 1e-8
                    ),
                    expected=float(y_inf),
                    actual=float(y_500),
                    tolerance=float(tol_y500),
                    detail_en=(
                        f"500Y yield vs y_inf; low-vol err {err_y500_lv:.2e}, "
                        f"E[r_500] err {err_ert500:.2e}"
                    ),
                    detail_zh=(
                        f"500 \u5e74\u6536\u76ca\u7387 vs y_inf\uff1b\u4f4e\u6ce2\u52a8\u8bef\u5dee "
                        f"{err_y500_lv:.2e}\uff0cE[r_500] \u8bef\u5dee {err_ert500:.2e}"
                    ),
                ),
                VerificationCheck(
                    name_en="CIR simulated paths non-negative",
                    name_zh="CIR \u6a21\u62df\u5229\u7387\u8def\u5f84\u975e\u8d1f\u6027",
                    passed=bool(
                        cir_mc["min_rate"] >= 0.0 and stress_cir["min_rate"] >= 0.0
                    ),
                    expected=">= 0",
                    actual=float(min(cir_mc["min_rate"], stress_cir["min_rate"])),
                    tolerance="0 (hard bound)",
                    detail_en=(
                        f"current min {cir_mc['min_rate'] * 100.0:.4f}%, "
                        f"stress min {stress_cir['min_rate'] * 100.0:.4f}% "
                        f"(Vasicek row below is info-only)"
                    ),
                    detail_zh=(
                        f"\u5f53\u524d\u6700\u5c0f {cir_mc['min_rate'] * 100.0:.4f}%\uff0c"
                        f"\u538b\u529b\u6700\u5c0f {stress_cir['min_rate'] * 100.0:.4f}%"
                        f"\uff08Vasicek \u884c\u4ec5\u4f9b\u53c2\u8003\uff09"
                    ),
                ),
                VerificationCheck(
                    name_en="Feller condition (reference parameters)",
                    name_zh="Feller \u6761\u4ef6\uff08\u53c2\u8003\u53c2\u6570\uff09",
                    passed=bool(
                        ref_feller["satisfied"] and cir_mc["min_rate"] >= 0.0
                    ),
                    expected=f"2\u03ba\u03b8 > {ref_feller['rhs']:.4f}",
                    actual=float(ref_feller["lhs"]),
                    tolerance="ratio > 1",
                    detail_en=(
                        f"reference ratio {ref_feller['ratio']:.2f}x; current "
                        f"2\u03ba\u03b8={feller['lhs']:.5f} vs \u03c3\u00b2={feller['rhs']:.5f} "
                        f"(info-only below)"
                    ),
                    detail_zh=(
                        f"\u53c2\u8003\u6bd4\u503c {ref_feller['ratio']:.2f}x\uff1b\u5f53\u524d "
                        f"2\u03ba\u03b8={feller['lhs']:.5f} vs \u03c3\u00b2={feller['rhs']:.5f}"
                        f"\uff08\u4e0b\u65b9\u4ec5\u4f9b\u53c2\u8003\uff09"
                    ),
                ),
            ],
            lang=lang,
            show_heading=False,
        )


if __name__ == "__main__":
    run_with_state_persistence(main, "lab17", PERSISTED_PARAMS)
