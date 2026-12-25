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


# =============================================================================
# 1. Mathematical Core: One-Factor Gaussian Copula CDO Tranche Engine
# =============================================================================

DEFAULT_SEED = 42
SQRT_2 = math.sqrt(2.0)
INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)

PRESETS = {
    "ig_standard": {
        "n_names": 100,
        "pd_pct": 5.0,
        "rec_pct": 40.0,
        "rho": 0.25,
        "T": 5.0,
        "r_pct": 4.0,
        "a1_pct": 3.0,
        "a2_pct": 10.0,
        "n_paths": 40000,
    },
    "high_corr_crisis": {
        "n_names": 100,
        "pd_pct": 12.0,
        "rec_pct": 35.0,
        "rho": 0.55,
        "T": 5.0,
        "r_pct": 4.0,
        "a1_pct": 5.0,
        "a2_pct": 15.0,
        "n_paths": 40000,
    },
    "low_corr_diverse": {
        "n_names": 100,
        "pd_pct": 6.0,
        "rec_pct": 40.0,
        "rho": 0.08,
        "T": 5.0,
        "r_pct": 4.0,
        "a1_pct": 3.0,
        "a2_pct": 10.0,
        "n_paths": 40000,
    },
    "small_bespoke": {
        "n_names": 40,
        "pd_pct": 8.0,
        "rec_pct": 40.0,
        "rho": 0.30,
        "T": 3.0,
        "r_pct": 4.0,
        "a1_pct": 5.0,
        "a2_pct": 15.0,
        "n_paths": 40000,
    },
}


def norm_cdf(x):
    """Exact standard normal CDF via stdlib math.erf (zero SciPy dependency)."""
    return 0.5 * (1.0 + math.erf(float(x) / SQRT_2))


def norm_pdf(x):
    """Exact standard normal PDF."""
    xf = float(x)
    return math.exp(-0.5 * xf * xf) * INV_SQRT_2PI


def norm_ppf(p):
    """
    High-precision inverse standard normal CDF (Acklam rational approximation
    refined with 2 Halley steps -> ~1e-15 accuracy, zero SciPy dependency).
    """
    p = float(p)
    if p <= 0.0:
        return -float("inf")
    if p >= 1.0:
        return float("inf")
    if p == 0.5:
        return 0.0

    a = (
        -3.969683028665376e01,
        2.209460984245205e02,
        -2.759285104469687e02,
        1.383577518672690e02,
        -3.066479806614716e01,
        2.506628277459239e00,
    )
    b = (
        -5.447609879822406e01,
        1.615858368580409e02,
        -1.556989798598866e02,
        6.680131188771972e01,
        -1.328068155288572e01,
    )
    c = (
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e00,
        -2.549732539343734e00,
        4.374664141464968e00,
        2.938163982698783e00,
    )
    d = (
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e00,
        3.754408661907416e00,
    )

    p_low = 0.02425
    p_high = 1.0 - p_low
    if p < p_low:
        q = math.sqrt(-2.0 * math.log(p))
        x = (
            (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5])
            / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
        )
    elif p <= p_high:
        q = p - 0.5
        r_sq = q * q
        x = (
            (((((a[0] * r_sq + a[1]) * r_sq + a[2]) * r_sq + a[3]) * r_sq + a[4]) * r_sq + a[5]) * q
            / (((((b[0] * r_sq + b[1]) * r_sq + b[2]) * r_sq + b[3]) * r_sq + b[4]) * r_sq + 1.0)
        )
    else:
        q = math.sqrt(-2.0 * math.log(1.0 - p))
        x = -(
            (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5])
            / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
        )

    for _ in range(2):
        err = norm_cdf(x) - p
        pdf = norm_pdf(x)
        if pdf > 1e-300:
            u = err / pdf
            x -= u / (1.0 + 0.5 * x * u)
    return x


def _build_normal_quadrature(n_per_panel=44, panels=(-8.5, -3.0, 0.0, 3.0, 8.5)):
    """
    Composite Gauss-Legendre quadrature over the standard normal density on [-8.5, 8.5].
    Handles sharp conditional default transitions even at very high correlations (rho -> 0.99).
    """
    gx, gw = np.polynomial.legendre.leggauss(n_per_panel)
    nodes_list = []
    weights_list = []
    for a, b in zip(panels[:-1], panels[1:]):
        mid = 0.5 * (a + b)
        half = 0.5 * (b - a)
        m = mid + half * gx
        w = half * gw * np.exp(-0.5 * m * m) * INV_SQRT_2PI
        nodes_list.append(m)
        weights_list.append(w)
    return np.concatenate(nodes_list), np.concatenate(weights_list)


QUAD_NODES, QUAD_WEIGHTS = _build_normal_quadrature()


@st.cache_data(show_spinner=False)
def _log_binom_coeffs(n_names):
    """Precompute log(C(N, k)) for k = 0, ..., N via math.lgamma."""
    n = int(n_names)
    lg_n = math.lgamma(n + 1)
    return np.array(
        [lg_n - math.lgamma(k + 1) - math.lgamma(n - k + 1) for k in range(n + 1)],
        dtype=np.float64,
    )


def tranche_payoff_vec(losses, attach, detach):
    """Portfolio-notional tranche loss: min(max(L - a, 0), d - a)."""
    width = float(detach) - float(attach)
    return np.minimum(np.maximum(losses - float(attach), 0.0), width)


def independent_loss_pmf(n_names, pd):
    """Exact Binomial(N, pd) default-count distribution (independent defaults, rho = 0)."""
    n = int(n_names)
    k_vals = np.arange(n + 1, dtype=np.float64)
    if pd <= 0.0:
        probs = np.zeros(n + 1, dtype=np.float64)
        probs[0] = 1.0
        return k_vals, probs
    if pd >= 1.0:
        probs = np.zeros(n + 1, dtype=np.float64)
        probs[-1] = 1.0
        return k_vals, probs

    log_comb = _log_binom_coeffs(n)
    log_p = log_comb + k_vals * math.log(pd) + (n - k_vals) * math.log(1.0 - pd)
    return k_vals, np.exp(log_p)


def comonotonic_tranche_el(pd, rec, attach, detach):
    """Exact comonotonic (rho -> 1-) expected tranche loss (portfolio notional units)."""
    lgd = 1.0 - float(rec)
    loss_if_all_default = min(max(lgd - float(attach), 0.0), float(detach) - float(attach))
    return float(pd) * loss_if_all_default


def semi_analytic_loss_pmf(n_names, pd, rho):
    """
    Exact unconditional default-count PMF P(K = k), k = 0, ..., N under the
    one-factor Gaussian copula via conditional integration over common factor M ~ N(0, 1):
        P(K = k) = integral P(K = k | M = m) * phi(m) dm
    """
    n = int(n_names)
    pd = float(pd)
    rho = float(rho)

    if rho <= 1e-12:
        return independent_loss_pmf(n, pd)
    if rho >= 1.0 - 1e-12:
        k_vals = np.arange(n + 1, dtype=np.float64)
        probs = np.zeros(n + 1, dtype=np.float64)
        probs[0] = 1.0 - pd
        probs[-1] = pd
        return k_vals, probs

    k_vals = np.arange(n + 1, dtype=np.float64)
    log_comb = _log_binom_coeffs(n)
    c = norm_ppf(pd)
    sqrt_rho = math.sqrt(rho)
    inv_sqrt_1m_rho = 1.0 / math.sqrt(1.0 - rho)

    z_nodes = (c - sqrt_rho * QUAD_NODES) * inv_sqrt_1m_rho
    p_nodes = np.array([norm_cdf(z) for z in z_nodes], dtype=np.float64)

    probs = np.zeros(n + 1, dtype=np.float64)
    for j in range(len(QUAD_NODES)):
        pj = p_nodes[j]
        wj = QUAD_WEIGHTS[j]
        if pj <= 1e-15:
            probs[0] += wj
        elif pj >= 1.0 - 1e-15:
            probs[-1] += wj
        else:
            lp = log_comb + k_vals * math.log(pj) + (n - k_vals) * math.log(1.0 - pj)
            probs += wj * np.exp(lp)

    return k_vals, probs


def semi_analytic_tranches(n_names, pd, rec, rho, a1, a2):
    """
    Compute exact semi-analytic expected losses (portfolio notional units) and
    expected loss ratios (tranche notional units) for Equity [0, a1],
    Mezzanine [a1, a2], Senior [a2, 1], and Full Portfolio [0, 1].
    """
    k_vals, probs = semi_analytic_loss_pmf(n_names, pd, rho)
    lgd = 1.0 - float(rec)
    losses = k_vals * (lgd / float(n_names))

    el_port = float(np.sum(probs * losses))
    el_eq = float(np.sum(probs * tranche_payoff_vec(losses, 0.0, a1)))
    el_mz = float(np.sum(probs * tranche_payoff_vec(losses, a1, a2)))
    el_sn = float(np.sum(probs * tranche_payoff_vec(losses, a2, 1.0)))

    return {
        "k_vals": k_vals,
        "losses": losses,
        "probs": probs,
        "el_port": el_port,
        "el_eq": el_eq,
        "el_mz": el_mz,
        "el_sn": el_sn,
        "elr_eq": el_eq / float(a1),
        "elr_mz": el_mz / float(a2 - a1),
        "elr_sn": el_sn / float(1.0 - a2),
    }


def semi_analytic_single_tranche_el(n_names, pd, rec, rho, attach, detach):
    """Expected loss (portfolio notional units) of a single tranche [attach, detach]."""
    k_vals, probs = semi_analytic_loss_pmf(n_names, pd, rho)
    losses = k_vals * ((1.0 - float(rec)) / float(n_names))
    return float(np.sum(probs * tranche_payoff_vec(losses, attach, detach)))


@st.cache_data(show_spinner=False)
def mc_gaussian_copula_tranches(n_names, pd, rec, rho, a1, a2, n_paths, seed=DEFAULT_SEED):
    """
    Seed-fixed Monte Carlo simulation of the one-factor Gaussian copula default model:
        X_i = sqrt(rho) * M + sqrt(1 - rho) * eps_i,   default iff X_i <= Phi^{-1}(pd)
    Processed in vectorized chunks to keep memory usage low while simulating all N obligors.
    """
    n = int(n_names)
    m_total = int(n_paths)
    lgd = 1.0 - float(rec)
    c = norm_ppf(pd)
    sqrt_rho = math.sqrt(max(float(rho), 0.0))
    sqrt_1m_rho = math.sqrt(max(1.0 - float(rho), 0.0))

    rng = np.random.default_rng(int(seed))
    chunk_size = 5000

    # Accumulators for exact mean and sample variance across chunks
    sum_port = sum_sq_port = 0.0
    sum_eq = sum_sq_eq = 0.0
    sum_mz = sum_sq_mz = 0.0
    sum_sn = sum_sq_sn = 0.0
    counts_hist = np.zeros(n + 1, dtype=np.int64)

    remaining = m_total
    while remaining > 0:
        bs = min(chunk_size, remaining)
        m_factor = rng.standard_normal((bs, 1))
        eps = rng.standard_normal((bs, n))
        x_latent = sqrt_rho * m_factor + sqrt_1m_rho * eps
        k_defaults = np.sum(x_latent <= c, axis=1)

        counts_hist += np.bincount(k_defaults, minlength=n + 1)

        loss = k_defaults.astype(np.float64) * (lgd / float(n))
        eq_l = tranche_payoff_vec(loss, 0.0, a1)
        mz_l = tranche_payoff_vec(loss, a1, a2)
        sn_l = tranche_payoff_vec(loss, a2, 1.0)

        sum_port += float(np.sum(loss))
        sum_sq_port += float(np.sum(loss * loss))
        sum_eq += float(np.sum(eq_l))
        sum_sq_eq += float(np.sum(eq_l * eq_l))
        sum_mz += float(np.sum(mz_l))
        sum_sq_mz += float(np.sum(mz_l * mz_l))
        sum_sn += float(np.sum(sn_l))
        sum_sq_sn += float(np.sum(sn_l * sn_l))

        remaining -= bs

    def _mean_se(s, s2):
        mean = s / m_total
        var = max((s2 - m_total * mean * mean) / max(m_total - 1, 1), 0.0)
        return mean, math.sqrt(var / m_total)

    el_port, se_port = _mean_se(sum_port, sum_sq_port)
    el_eq, se_eq = _mean_se(sum_eq, sum_sq_eq)
    el_mz, se_mz = _mean_se(sum_mz, sum_sq_mz)
    el_sn, se_sn = _mean_se(sum_sn, sum_sq_sn)

    return {
        "el_port": el_port,
        "se_port": se_port,
        "el_eq": el_eq,
        "se_eq": se_eq,
        "el_mz": el_mz,
        "se_mz": se_mz,
        "el_sn": el_sn,
        "se_sn": se_sn,
        "elr_eq": el_eq / float(a1),
        "se_elr_eq": se_eq / float(a1),
        "elr_mz": el_mz / float(a2 - a1),
        "se_elr_mz": se_mz / float(a2 - a1),
        "elr_sn": el_sn / float(1.0 - a2),
        "se_elr_sn": se_sn / float(1.0 - a2),
        "mc_probs": counts_hist.astype(np.float64) / float(m_total),
    }


def solve_implied_correlation(n_names, pd, rec, attach, detach, target_el, decreasing=True, tol=1e-9, max_iter=70):
    """
    Invert a monotonic tranche expected loss EL(rho) = target_el on rho in [0, 0.9999] via bisection.
    - Base tranches [0, d] (with d < 1 - R) are strictly DECREASING in rho (decreasing=True).
    - Full senior tranches [a, 1] (with a < 1 - R) are strictly INCREASING in rho (decreasing=False).
    Returns dict with status, implied rho, bounds, repriced EL, and residual error.
    """
    el_rho0 = semi_analytic_single_tranche_el(n_names, pd, rec, 0.0, attach, detach)
    el_rho1 = comonotonic_tranche_el(pd, rec, attach, detach)

    if decreasing:
        lo_val, hi_val = el_rho1, el_rho0
    else:
        lo_val, hi_val = el_rho0, el_rho1

    if target_el < lo_val - 1e-10 or target_el > hi_val + 1e-10:
        return {
            "ok": False,
            "rho": float("nan"),
            "min_el": lo_val,
            "max_el": hi_val,
            "repriced_el": float("nan"),
            "err_el": float("nan"),
        }

    # Handle exact boundary hits cleanly
    if abs(target_el - el_rho0) <= 1e-12:
        return {
            "ok": True,
            "rho": 0.0,
            "min_el": lo_val,
            "max_el": hi_val,
            "repriced_el": el_rho0,
            "err_el": abs(el_rho0 - target_el),
        }
    if abs(target_el - el_rho1) <= 1e-12:
        return {
            "ok": True,
            "rho": 0.9999,
            "min_el": lo_val,
            "max_el": hi_val,
            "repriced_el": el_rho1,
            "err_el": abs(el_rho1 - target_el),
        }

    lo_rho = 0.0
    hi_rho = 0.9995
    f_hi = semi_analytic_single_tranche_el(n_names, pd, rec, hi_rho, attach, detach)

    # Check if target sits in the extreme (0.9995, 1) sliver
    if decreasing and target_el < f_hi:
        return {
            "ok": True,
            "rho": hi_rho,
            "min_el": lo_val,
            "max_el": hi_val,
            "repriced_el": f_hi,
            "err_el": abs(f_hi - target_el),
        }
    if (not decreasing) and target_el > f_hi:
        return {
            "ok": True,
            "rho": hi_rho,
            "min_el": lo_val,
            "max_el": hi_val,
            "repriced_el": f_hi,
            "err_el": abs(f_hi - target_el),
        }

    mid_rho = 0.5 * (lo_rho + hi_rho)
    f_mid = semi_analytic_single_tranche_el(n_names, pd, rec, mid_rho, attach, detach)

    for _ in range(max_iter):
        mid_rho = 0.5 * (lo_rho + hi_rho)
        f_mid = semi_analytic_single_tranche_el(n_names, pd, rec, mid_rho, attach, detach)
        diff = f_mid - target_el
        if abs(diff) < tol or (hi_rho - lo_rho) < 1e-10:
            break
        if decreasing:
            if diff > 0.0:
                lo_rho = mid_rho
            else:
                hi_rho = mid_rho
        else:
            if diff < 0.0:
                lo_rho = mid_rho
            else:
                hi_rho = mid_rho

    return {
        "ok": True,
        "rho": mid_rho,
        "min_el": lo_val,
        "max_el": hi_val,
        "repriced_el": f_mid,
        "err_el": abs(f_mid - target_el),
    }


def default_skewed_target_prices(n_names, pd, rec, a1, a2, disc):
    """
    Generate realistic market-like target tranche upfront prices (% of tranche notional)
    from an upward-sloping base-correlation skew:
        rho_base(a1) = 0.16, rho_base(a2) = 0.34, rho_senior = 0.48
    """
    el_base1 = semi_analytic_single_tranche_el(n_names, pd, rec, 0.16, 0.0, a1)
    el_base2 = semi_analytic_single_tranche_el(n_names, pd, rec, 0.34, 0.0, a2)
    el_mz = max(0.0, el_base2 - el_base1)
    el_sn = semi_analytic_single_tranche_el(n_names, pd, rec, 0.48, a2, 1.0)

    p_eq_pct = disc * (el_base1 / a1) * 100.0
    p_mz_pct = disc * (el_mz / (a2 - a1)) * 100.0
    p_sn_pct = disc * (el_sn / (1.0 - a2)) * 100.0
    return round(p_eq_pct, 3), round(p_mz_pct, 3), round(p_sn_pct, 3)


# =============================================================================
# 2. Bilingual Copy Dictionary (English & Simplified Chinese — Strictly Symmetric)
# =============================================================================

TEXT = {
    "en": {
        "page_title": "#21 · Gaussian Copula CDO",
        "title": "#21 · Gaussian Copula CDO",
        "subtitle": (
            "Price Equity, Mezzanine, and Senior tranches of a homogeneous CDO portfolio under the one-factor "
            "Gaussian copula via (a) semi-analytic conditional integration and (b) seed-fixed Monte Carlo, "
            "invert base-correlation implied correlations from target tranche prices, and audit four core checks."
        ),
        "lang_label": "Language / 语言",
        "intro_expander": "Plain-Language Guide: How Does the One-Factor Gaussian Copula CDO Model Work?",
        "intro_body": (
            "A **Collateralized Debt Obligation (CDO)** pools $N$ credit-risky loans or bonds and slices the total "
            "portfolio loss $L$ into ordered layers (**tranches**) that absorb losses from the bottom up:\n\n"
            "- **Equity $[0, A_1]$**: Absorbs the very first losses up to detachment $A_1$. High risk, highest spread.\n"
            "- **Mezzanine $[A_1, A_2]$**: Absorbs losses between attachment $A_1$ and detachment $A_2$.\n"
            "- **Senior $[A_2, 100\\%]$**: Protected by a cushion of $A_2$, only hit during severe systemic waves of defaults.\n\n"
            "The **One-Factor Gaussian Copula** (Vasicek / Li) links all $N$ obligors through one shared systematic "
            "macroeconomic factor $M \\sim \\mathcal{N}(0, 1)$ and independent idiosyncratic shocks $\\varepsilon_i \\sim \\mathcal{N}(0, 1)$:\n\n"
            "$$X_i = \\sqrt{\\rho}\\,M + \\sqrt{1 - \\rho}\\,\\varepsilon_i, \\qquad \\text{Obligor } i \\text{ defaults iff } X_i \\le \\Phi^{-1}(p)$$\n\n"
            "- **Conditional Independence**: Given $M = m$, defaults are independent with probability "
            "$p(m) = \\Phi\\!\\left(\\frac{\\Phi^{-1}(p) - \\sqrt{\\rho}\\,m}{\\sqrt{1 - \\rho}}\\right)$, so total defaults $K \\mid M=m \\sim \\text{Binomial}(N, p(m))$. "
            "Integrating over $M$ yields exact tranche expected losses without Monte Carlo noise.\n"
            "- **How Correlation $\\rho$ Shifts Risk**: Total portfolio expected loss $\\mathbb{E}[L] = (1 - R)p$ never depends on $\\rho$. "
            "Higher $\\rho$ makes defaults cluster together (either very few defaults or a catastrophic wave), which **lowers** Equity expected loss "
            "(more zero-default scenarios) and **raises** Senior expected loss (more tail-crash scenarios).\n"
            "- **Base Correlation**: Because Mezzanine expected loss is hump-shaped (non-monotonic) in $\\rho$, markets quote "
            "**base correlations** on equity-like base tranches $[0, d]$, where expected loss decreases strictly monotonically with $\\rho$."
        ),
        "sidebar_header": "Gaussian Copula CDO Controls",
        "presets_label": "Quick Portfolio Presets",
        "preset_ig": "Standard IG Index (ρ=0.25, p=5%)",
        "preset_crisis": "Stress Crisis (ρ=0.55, p=12%)",
        "preset_lowcorr": "Diversified Low Corr (ρ=0.08, p=6%)",
        "preset_bespoke": "Compact Bespoke (N=40, ρ=0.30)",
        "port_header": "Homogeneous Portfolio & Copula",
        "inp_n_names": "Number of Obligors (N)",
        "inp_pd": "Marginal Default Prob. p (%)",
        "inp_rec": "Recovery Rate R (%)",
        "inp_rho": "Asset Correlation ρ",
        "inp_T": "Maturity Horizon T (years)",
        "inp_r": "Risk-Free Rate r (%)",
        "tranche_header": "Tranche Boundaries (Partition of 0–100%)",
        "inp_a1": "Equity Detachment / Mezz Attachment A₁ (%)",
        "inp_a2": "Mezz Detachment / Senior Attachment A₂ (%)",
        "mc_header": "Monte Carlo Settings",
        "inp_n_paths": "Monte Carlo Scenarios (M)",
        "inp_seed": "Random Seed (Fixed)",
        "err_n_names": "Number of obligors N must be at least 5.",
        "err_pd": "Marginal default probability p must satisfy 0% < p < 100%.",
        "err_rec": "Recovery rate R must satisfy 0% <= R < 100%.",
        "err_rho": "Asset correlation ρ must satisfy 0 <= ρ < 1.",
        "err_tranches": "Tranche boundaries must satisfy 0% < A₁ < A₂ < 100%.",
        "err_senior_cap": (
            "Senior attachment A₂ = {a2:.1f}% is at or above maximum possible portfolio loss (1 − R) = {lgd:.1f}%. "
            "Lower A₂ or Recovery Rate R so the Senior tranche can experience losses."
        ),
        "sec1_header": "1. Tranche Expected Losses — Semi-Analytic Integration vs. Monte Carlo",
        "sec1_desc": (
            "Compares exact conditional Binomial integration over common factor M (176-node composite Gauss-Legendre quadrature) "
            "against a seed-fixed Gaussian copula Monte Carlo simulation ({m:,} scenarios, N = {n} obligors, seed = {seed})."
        ),
        "metric_port_el": "Portfolio EL (% Port.)",
        "metric_eq_elr": "Equity ELR (% Tranche)",
        "metric_mz_elr": "Mezzanine ELR (% Tranche)",
        "metric_sn_elr": "Senior ELR (% Tranche)",
        "metric_max_loss": "Max Loss (1 − R)",
        "metric_hazard": "Implied Hazard Rate",
        "tbl_tranche": "Tranche [Attach, Detach]",
        "tbl_width": "Width (%)",
        "tbl_sa_el": "Semi-Analytic EL (% Port.)",
        "tbl_mc_el": "Monte Carlo EL (% Port.)",
        "tbl_sa_elr": "Semi-Analytic ELR (% Tranche)",
        "tbl_pv": "Protection PV (% Tranche)",
        "tbl_z": "MC − Semi-Analytic (z)",
        "lbl_equity": "Equity [0.0%, {a1:.1f}%]",
        "lbl_mezz": "Mezzanine [{a1:.1f}%, {a2:.1f}%]",
        "lbl_senior": "Senior [{a2:.1f}%, 100.0%]",
        "lbl_portfolio": "Full Portfolio [0.0%, 100.0%]",
        "sec1_caption": (
            "Discount Factor e^(-rT) = {df:.4f} (T = {T:.1f} yr, r = {r:.2f}%) | "
            "Default Threshold Φ⁻¹(p) = {thresh:+.4f} | Loss per Default = {lpd:.3f}% of portfolio | "
            "Tranche EL Sum = {sum_el:.5f}% vs. Exact (1 − R)p = {exact_el:.5f}%"
        ),
        "sec2_header": "2. Correlation Sensitivity — Risk Transfer from Equity to Senior",
        "sec2_desc": (
            "Sweeps asset correlation ρ ∈ [0.00, 0.90] using the semi-analytic engine. Notice that total portfolio expected loss "
            "(1 − R)p = {exact_el:.2f}% stays constant, while increasing ρ shifts expected loss from Equity toward Senior "
            "(with Mezzanine displaying a classic non-monotonic hump)."
        ),
        "sec3_header": "3. Base-Correlation Implied Correlation Solver (From Target Tranche Prices)",
        "sec3_desc": (
            "Enter target discounted protection-leg upfront prices (% of tranche notional, e^(-rT)·ELR) for each tranche. "
            "The bisection solver inverts the **base correlation** ρ_base(A₁) for Equity [0, A₁], bootstraps ρ_base(A₂) "
            "for cumulative base tranche [0, A₂] from Equity + Mezzanine, and inverts ρ_implied for Senior [A₂, 100%]."
        ),
        "btn_sync_targets": "Sync Targets to Skewed Market Quotes (ρ_eq=16%, ρ_base2=34%, ρ_sen=48%)",
        "inp_tgt_eq": "Target Equity [0–{a1:.1f}%] Price (% Tranche)",
        "inp_tgt_mz": "Target Mezzanine [{a1:.1f}–{a2:.1f}%] Price (% Tranche)",
        "inp_tgt_sn": "Target Senior [{a2:.1f}–100%] Price (% Tranche)",
        "tbl_bc_tranche": "Implied Correlation Quantity",
        "tbl_bc_target": "Target Price (% Tranche)",
        "tbl_bc_bounds": "Arbitrage-Free Range (%)",
        "tbl_bc_rho": "Solved Implied ρ",
        "tbl_bc_reprice": "Repriced Value (%)",
        "tbl_bc_err": "Round-Trip Error",
        "lbl_bc_eq": "Equity Base Tranche [0.0%, {a1:.1f}%] → ρ_base(A₁)",
        "lbl_bc_mz": "Bootstrapped Base Tranche [0.0%, {a2:.1f}%] (Eq + Mezz) → ρ_base(A₂)",
        "lbl_bc_sn": "Senior Tranche [{a2:.1f}%, 100.0%] → ρ_implied(Senior)",
        "bc_out_of_bounds": "Out of bounds",
        "bc_warn_bounds": (
            "One or more target prices fall outside the arbitrage-free Gaussian copula bounds (ρ ∈ [0, 1)). "
            "Adjust the highlighted target(s) into the listed range or click the sync button above."
        ),
        "sec4_header": "4. Verification Panel — Reference Values & Error Checks",
        "verif_intro": (
            "This panel automatically audits four core CDO Gaussian copula properties: "
            "(1) tranche expected losses sum identically to portfolio expected loss (1 − R)p, "
            "(2) Monte Carlo and semi-analytic conditional integration agree within standard error, "
            "(3) expected losses converge to the exact independent-defaults Binomial(N, p) benchmark as ρ → 0, and "
            "(4) Senior tranche expected loss strictly increases with ρ while Equity tranche expected loss strictly decreases."
        ),
        "badge_pass": "PASS",
        "badge_fail": "CHECK / FAIL",
        "verif_check": "Verification Check",
        "verif_ref": "Reference / Target",
        "verif_computed": "Computed Value",
        "verif_error": "Error / Margin",
        "verif_status": "Status",
        "check1_title": "Check 1 — Tranche Expected Losses Sum to Portfolio Expected Loss",
        "check1_desc": (
            "Verifies EL_eq + EL_mz + EL_sn = EL_portfolio = (1 − R)·p for both semi-analytic quadrature and Monte Carlo."
        ),
        "lbl_c1_sa_exact": "Semi-Analytic Tranche Sum vs. Analytic (1 − R)·p",
        "lbl_c1_sa_port": "Semi-Analytic Tranche Sum vs. Semi-Analytic Portfolio EL",
        "lbl_c1_mc_port": "Monte Carlo Tranche Sum vs. MC Portfolio EL (Pathwise Identity)",
        "lbl_c1_mc_exact": "Monte Carlo Portfolio EL vs. Analytic (1 − R)·p (SE = {se:.5f}%)",
        "check2_title": "Check 2 — Monte Carlo vs. Semi-Analytic Conditional Integration Agreement",
        "check2_desc": (
            "Verifies that Monte Carlo expected losses for all three tranches and the full portfolio agree with "
            "semi-analytic conditional integration within 3 standard errors (|z| <= 3.0)."
        ),
        "lbl_c2_eq": "Equity [0, {a1:.1f}%] EL (% Port., SE = {se:.5f}%)",
        "lbl_c2_mz": "Mezzanine [{a1:.1f}%, {a2:.1f}%] EL (% Port., SE = {se:.5f}%)",
        "lbl_c2_sn": "Senior [{a2:.1f}%, 100%] EL (% Port., SE = {se:.5f}%)",
        "lbl_c2_port": "Portfolio [0, 100%] EL (% Port., SE = {se:.5f}%)",
        "check3_title": "Check 3 — Convergence to Independent-Defaults Value as Correlation ρ → 0",
        "check3_desc": (
            "Compares semi-analytic tranche expected losses at ρ = 0 and vanishing correlations ρ ∈ {{1e-5, 1e-3, 1e-1}} "
            "against the exact closed-form independent Binomial(N = {n}, p = {p:.1f}%) formula."
        ),
        "lbl_c3_rho0_eq": "Exact ρ = 0 Equity EL vs. Independent Binomial(N, p)",
        "lbl_c3_rho0_mz": "Exact ρ = 0 Mezzanine EL vs. Independent Binomial(N, p)",
        "lbl_c3_rho0_sn": "Exact ρ = 0 Senior EL vs. Independent Binomial(N, p)",
        "lbl_c3_decay": "Vanishing ρ = {rho:.0e} Equity EL vs. Independent Binomial",
        "lbl_c3_monotone": "Monotone Decay |EL(1e-5)−Indep| <= |EL(1e-3)−Indep| <= |EL(1e-1)−Indep|",
        "check4_title": "Check 4 — Correlation Monotonicity: Senior Loss Increases, Equity Loss Decreases",
        "check4_desc": (
            "Sweeps ρ across {{0.05, 0.20, 0.40, 0.65, 0.85}} and confirms Equity EL strictly decreases, "
            "Senior EL strictly increases, and Portfolio EL remains invariant at (1 − R)·p."
        ),
        "lbl_c4_eq_dec": "Equity EL Strictly Decreases with ρ (ρ = 0.05 → 0.85)",
        "lbl_c4_sn_inc": "Senior EL Strictly Increases with ρ (ρ = 0.05 → 0.85)",
        "lbl_c4_port_inv": "Portfolio EL Invariant Across All ρ vs. Exact (1 − R)·p",
        "cjk_font_fallback_note": "Note: Plot axes use English/symbolic labels because no CJK font was detected on this system.",
    },
    "zh": {
        "page_title": "#21 · 高斯 Copula 与 CDO 定价",
        "title": "#21 · 高斯 Copula 与 CDO 定价",
        "subtitle": (
            "在单因子高斯 Copula 模型下，分别通过 (a) 对公共因子的半解析条件积分与 (b) 固定种子蒙特卡洛模拟"
            "计算同质资产池股权/夹层/优先分层预期损失，由目标分层价格反推基准相关性（Base Correlation），并实时核验四项核心性质。"
        ),
        "lang_label": "Language / 语言",
        "intro_expander": "通俗导读：单因子高斯 Copula CDO 分层模型是如何运作的？",
        "intro_body": (
            "**债务抵押债券（CDO）**将 $N$ 笔信用风险资产打包，并将组合总损失 $L$ 按优先级切分为由下至上吸收损失的**分层（Tranches）**：\n\n"
            "- **股权层（Equity $[0, A_1]$）**：最先吸收从 $0$ 到 $A_1$ 的首笔损失，风险最高、收益补偿最高。\n"
            "- **夹层（Mezzanine $[A_1, A_2]$）**：吸收介于起赔点 $A_1$ 与止赔点 $A_2$ 之间的损失。\n"
            "- **优先层（Senior $[A_2, 100\\%]$）**：受到下方 $A_2$ 厚度缓冲保护，仅在系统性集中违约时受损。\n\n"
            "**单因子高斯 Copula**（Vasicek / Li 模型）通过一个共同宏观系统因子 $M \\sim \\mathcal{N}(0, 1)$ 与独立特质冲击 $\\varepsilon_i \\sim \\mathcal{N}(0, 1)$ 将 $N$ 个债务人关联起来：\n\n"
            "$$X_i = \\sqrt{\\rho}\\,M + \\sqrt{1 - \\rho}\\,\\varepsilon_i, \\qquad \\text{第 } i \\text{ 个债务人违约当且仅当 } X_i \\le \\Phi^{-1}(p)$$\n\n"
            "- **条件独立性**：给定公共因子 $M = m$ 时，各债务人条件独立违约，条件违约概率为 "
            "$p(m) = \\Phi\\!\\left(\\frac{\\Phi^{-1}(p) - \\sqrt{\\rho}\\,m}{\\sqrt{1 - \\rho}}\\right)$，违约总数 $K \\mid M=m \\sim \\text{Binomial}(N, p(m))$。"
            "对 $M$ 进行数值积分即可无抽样噪声地得到精确分层预期损失。\n"
            "- **相关性 $\\rho$ 如何重新分配风险**：资产池总预期损失 $\\mathbb{E}[L] = (1 - R)p$ 与 $\\rho$ 无关。"
            "提高 $\\rho$ 会加剧违约抱团（要么几乎无人违约，要么爆发大规模系统性违约），从而**降低**股权层预期损失、**推高**优先层预期损失。\n"
            "- **基准相关性（Base Correlation）**：由于夹层预期损失随 $\\rho$ 呈驼峰状非单调变化，市场改用从 $0$ 开始的股权型基准分层 $[0, d]$ 报价；"
            "基准分层预期损失随 $\\rho$ 严格单调递减，因此反解出的隐含相关性唯一存在。"
        ),
        "sidebar_header": "高斯 Copula CDO 参数控制",
        "presets_label": "一键载入典型情景",
        "preset_ig": "标准投资级指数 (ρ=0.25, p=5%)",
        "preset_crisis": "危机高相关情景 (ρ=0.55, p=12%)",
        "preset_lowcorr": "分散低相关情景 (ρ=0.08, p=6%)",
        "preset_bespoke": "小型定制资产池 (N=40, ρ=0.30)",
        "port_header": "同质资产池与 Copula 参数",
        "inp_n_names": "债务人数量 (N)",
        "inp_pd": "边际违约概率 p (%)",
        "inp_rec": "违约回收率 R (%)",
        "inp_rho": "资产相关性 ρ",
        "inp_T": "期限 T（年）",
        "inp_r": "无风险利率 r (%)",
        "tranche_header": "分层边界（覆盖 0–100%）",
        "inp_a1": "股权止赔点 / 夹层起赔点 A₁ (%)",
        "inp_a2": "夹层止赔点 / 优先起赔点 A₂ (%)",
        "mc_header": "蒙特卡洛模拟设置",
        "inp_n_paths": "蒙特卡洛情景数 (M)",
        "inp_seed": "固定随机种子 (Seed)",
        "err_n_names": "债务人数量 N 必须不少于 5。",
        "err_pd": "边际违约概率 p 必须满足 0% < p < 100%。",
        "err_rec": "回收率 R 必须满足 0% <= R < 100%。",
        "err_rho": "资产相关性 ρ 必须满足 0 <= ρ < 1。",
        "err_tranches": "分层边界必须满足 0% < A₁ < A₂ < 100%。",
        "err_senior_cap": (
            "优先层起赔点 A₂ = {a2:.1f}% 已达到或超过组合最大可能损失 (1 − R) = {lgd:.1f}%。"
            "请调低 A₂ 或回收率 R，使优先层具备可观的损失敞口。"
        ),
        "sec1_header": "1. 分层预期损失 — 半解析条件积分 vs. 蒙特卡洛模拟",
        "sec1_desc": (
            "并行对比对公共因子 M 的精确条件二项积分（176 节点分段 Gauss-Legendre 求积）"
            "与固定种子高斯 Copula 蒙特卡洛模拟（{m:,} 个情景，N = {n} 个债务人，seed = {seed}）。"
        ),
        "metric_port_el": "资产池 EL（占组合）",
        "metric_eq_elr": "股权层 ELR（占本层）",
        "metric_mz_elr": "夹层 ELR（占本层）",
        "metric_sn_elr": "优先层 ELR（占本层）",
        "metric_max_loss": "最大损失 (1 − R)",
        "metric_hazard": "隐含违约强度",
        "tbl_tranche": "分层 [起赔点, 止赔点]",
        "tbl_width": "厚度 (%)",
        "tbl_sa_el": "半解析 EL（占组合%）",
        "tbl_mc_el": "蒙特卡洛 EL（占组合%）",
        "tbl_sa_elr": "半解析 ELR（占本层%）",
        "tbl_pv": "保护腿现值（占本层%）",
        "tbl_z": "MC − 半解析（z 值）",
        "lbl_equity": "股权层 [0.0%, {a1:.1f}%]",
        "lbl_mezz": "夹层 [{a1:.1f}%, {a2:.1f}%]",
        "lbl_senior": "优先层 [{a2:.1f}%, 100.0%]",
        "lbl_portfolio": "完整资产池 [0.0%, 100.0%]",
        "sec1_caption": (
            "折现因子 e^(-rT) = {df:.4f}（T = {T:.1f} 年，r = {r:.2f}%）| "
            "违约阈值 Φ⁻¹(p) = {thresh:+.4f} | 单笔违约损失 = 组合的 {lpd:.3f}% | "
            "各分层 EL 之和 = {sum_el:.5f}% vs. 精确 (1 − R)p = {exact_el:.5f}%"
        ),
        "sec2_header": "2. 相关性敏感性分析 — 风险如何从股权层向优先层转移",
        "sec2_desc": (
            "使用半解析引擎扫描资产相关性 ρ ∈ [0.00, 0.90]。可以看到组合总预期损失 (1 − R)p = {exact_el:.2f}% 保持恒定，"
            "而提高 ρ 会持续将预期损失从股权层转移至优先层（夹层则呈现典型的非单调驼峰形态）。"
        ),
        "sec3_header": "3. 基准相关性（Base Correlation）反解器 — 由目标分层价格反推隐含相关性",
        "sec3_desc": (
            "为各分层输入目标折现保护腿前端价格（占本层名义本金百分比，e^(-rT)·ELR）。"
            "二分法求解器直接反解股权基准分层 [0, A₁] 的基准相关性 ρ_base(A₁)，由股权 + 夹层自举反解累计基准分层 [0, A₂] 的 ρ_base(A₂)，"
            "并直接反解优先层 [A₂, 100%] 的隐含相关性。"
        ),
        "btn_sync_targets": "同步目标价至典型倾斜市场报价（ρ_eq=16%, ρ_base2=34%, ρ_sen=48%）",
        "inp_tgt_eq": "股权层 [0–{a1:.1f}%] 目标价（占本层%）",
        "inp_tgt_mz": "夹层 [{a1:.1f}–{a2:.1f}%] 目标价（占本层%）",
        "inp_tgt_sn": "优先层 [{a2:.1f}–100%] 目标价（占本层%）",
        "tbl_bc_tranche": "隐含相关性求解项",
        "tbl_bc_target": "目标价格（占本层%）",
        "tbl_bc_bounds": "无套利可达区间 (%)",
        "tbl_bc_rho": "反解隐含相关性 ρ",
        "tbl_bc_reprice": "回代定价 (%)",
        "tbl_bc_err": "往返定价误差",
        "lbl_bc_eq": "股权基准分层 [0.0%, {a1:.1f}%] → ρ_base(A₁)",
        "lbl_bc_mz": "自举基准分层 [0.0%, {a2:.1f}%]（股权 + 夹层）→ ρ_base(A₂)",
        "lbl_bc_sn": "优先层 [{a2:.1f}%, 100.0%] → ρ_implied(优先层)",
        "bc_out_of_bounds": "超出可达范围",
        "bc_warn_bounds": (
            "至少有一项目标价格超出了高斯 Copula 模型（ρ ∈ [0, 1)）的无套利可达区间。"
            "请将目标价格调整至表中所示区间内，或点击上方按钮一键同步市场报价。"
        ),
        "sec4_header": "4. 数值验证面板 — 参考值与误差校验",
        "verif_intro": (
            "本面板实时核验单因子高斯 Copula CDO 模型的四项核心性质："
            "(1) 各分层预期损失之和精确等于资产池总预期损失 (1 − R)p；"
            "(2) 蒙特卡洛模拟与半解析条件积分在标准误范围内一致；"
            "(3) 当相关性 ρ → 0 时，分层预期损失收敛至精确独立二项分布 Binomial(N, p) 解析值；"
            "(4) 优先层预期损失随相关性严格递增，而股权层预期损失随相关性严格递减。"
        ),
        "badge_pass": "通过 PASS",
        "badge_fail": "异常 / 未通过",
        "verif_check": "校验项 / 指标",
        "verif_ref": "参考值 / 理论目标",
        "verif_computed": "计算结果",
        "verif_error": "误差 / 余量",
        "verif_status": "状态",
        "check1_title": "校验 1 — 各分层预期损失之和等于资产池总预期损失",
        "check1_desc": "检验半解析求积与蒙特卡洛模拟下 EL_eq + EL_mz + EL_sn = EL_portfolio = (1 − R)·p。",
        "lbl_c1_sa_exact": "半解析分层之和 vs. 精确解析 (1 − R)·p",
        "lbl_c1_sa_port": "半解析分层之和 vs. 半解析资产池 EL",
        "lbl_c1_mc_port": "蒙特卡洛分层之和 vs. MC 资产池 EL（逐路径恒等）",
        "lbl_c1_mc_exact": "蒙特卡洛资产池 EL vs. 精确解析 (1 − R)·p（SE = {se:.5f}%）",
        "check2_title": "校验 2 — 蒙特卡洛与半解析条件积分在标准误范围内一致",
        "check2_desc": "检验三个分层及完整资产池的蒙特卡洛预期损失估值与半解析条件积分之差均处于 3 倍标准误内（|z| <= 3.0）。",
        "lbl_c2_eq": "股权层 [0, {a1:.1f}%] EL（占组合%，SE = {se:.5f}%）",
        "lbl_c2_mz": "夹层 [{a1:.1f}%, {a2:.1f}%] EL（占组合%，SE = {se:.5f}%）",
        "lbl_c2_sn": "优先层 [{a2:.1f}%, 100%] EL（占组合%，SE = {se:.5f}%）",
        "lbl_c2_port": "完整资产池 [0, 100%] EL（占组合%，SE = {se:.5f}%）",
        "check3_title": "校验 3 — 相关性 ρ → 0 时收敛至独立违约二项分布基准",
        "check3_desc": (
            "对比 ρ = 0 及递减相关性 ρ ∈ {{1e-5, 1e-3, 1e-1}} 下的半解析分层预期损失与"
            "精确独立二项分布 Binomial(N = {n}, p = {p:.1f}%) 基准值。"
        ),
        "lbl_c3_rho0_eq": "精确极限 ρ = 0 股权层 EL vs. 独立 Binomial(N, p)",
        "lbl_c3_rho0_mz": "精确极限 ρ = 0 夹层 EL vs. 独立 Binomial(N, p)",
        "lbl_c3_rho0_sn": "精确极限 ρ = 0 优先层 EL vs. 独立 Binomial(N, p)",
        "lbl_c3_decay": "极小相关性 ρ = {rho:.0e} 股权层 EL vs. 独立二项基准",
        "lbl_c3_monotone": "单调收敛校验 |EL(1e-5)−独立| <= |EL(1e-3)−独立| <= |EL(1e-1)−独立|",
        "check4_title": "校验 4 — 相关性单调性：优先层损失递增、股权层损失递减",
        "check4_desc": (
            "扫描 ρ ∈ {{0.05, 0.20, 0.40, 0.65, 0.85}}，验证股权层预期损失严格递减、优先层预期损失严格递增，"
            "且资产池总预期损失恒等于 (1 − R)·p。"
        ),
        "lbl_c4_eq_dec": "股权层 EL 随相关性严格递减（ρ = 0.05 → 0.85）",
        "lbl_c4_sn_inc": "优先层 EL 随相关性严格递增（ρ = 0.05 → 0.85）",
        "lbl_c4_port_inv": "资产池总 EL 在所有 ρ 下恒等于精确 (1 − R)·p",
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


def plot_loss_dist_and_tranches(sa_res, mc_res, a1, a2, use_zh_labels):
    """Dual-panel chart: (Left) Portfolio loss PMF with tranche bands; (Right) Tranche ELR comparison."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.4), dpi=120)

    losses_pct = sa_res["losses"] * 100.0
    sa_probs = sa_res["probs"]
    mc_probs = mc_res["mc_probs"]

    # Trim right tail beyond 99.7% cumulative mass (but always include a2 + margin)
    cum_p = np.cumsum(sa_probs)
    idx_997 = int(np.searchsorted(cum_p, 0.997))
    x_max = max(a2 * 100.0 * 1.45, losses_pct[min(idx_997, len(losses_pct) - 1)] * 1.10, 8.0)
    x_max = min(x_max, losses_pct[-1] + 1.0)
    mask = losses_pct <= x_max

    bar_w = max(0.25, 0.72 * (losses_pct[1] - losses_pct[0])) if len(losses_pct) > 1 else 0.5

    # Tranche background bands
    ax1.axvspan(0.0, a1 * 100.0, color="#FEE2E2", alpha=0.45, label=("股权层区间" if use_zh_labels else "Equity Band"))
    ax1.axvspan(a1 * 100.0, a2 * 100.0, color="#FEF3C7", alpha=0.45, label=("夹层区间" if use_zh_labels else "Mezzanine Band"))
    ax1.axvspan(a2 * 100.0, x_max, color="#DBEAFE", alpha=0.35, label=("优先层区间" if use_zh_labels else "Senior Band"))

    ax1.bar(
        losses_pct[mask],
        mc_probs[mask],
        width=bar_w,
        color="#94A3B8",
        alpha=0.55,
        label=("MC 经验分布" if use_zh_labels else "MC Empirical PMF"),
    )
    ax1.plot(
        losses_pct[mask],
        sa_probs[mask],
        color="#1D4ED8",
        linewidth=2.0,
        marker="o",
        markersize=2.8,
        label=("半解析精确分布" if use_zh_labels else "Semi-Analytic Exact PMF"),
    )
    ax1.axvline(
        sa_res["el_port"] * 100.0,
        color="#059669",
        linestyle="--",
        linewidth=1.6,
        label=(f"期望损失 E[L]={sa_res['el_port']*100:.2f}%" if use_zh_labels else f"Expected Loss E[L]={sa_res['el_port']*100:.2f}%"),
    )
    ax1.set_xlim(-0.3, x_max)
    ax1.set_title(
        "资产池损失分布与分层切分"
        if use_zh_labels
        else "Portfolio Loss Distribution & Tranche Attachment Bands",
        fontsize=10.6,
        fontweight="bold",
    )
    ax1.set_xlabel("资产池损失率 L (%)" if use_zh_labels else "Portfolio Loss Fraction L (%)")
    ax1.set_ylabel("概率质量 P(L)" if use_zh_labels else "Probability Mass P(L)")
    ax1.grid(True, linestyle=":", alpha=0.5)
    ax1.legend(loc="upper right", frameon=True, fontsize=7.4)

    # Right: Grouped bar chart of Tranche Expected Loss Ratios (% of tranche notional)
    labels = (
        [f"股权\n[0-{a1*100:.1f}%]", f"夹层\n[{a1*100:.1f}-{a2*100:.1f}%]", f"优先\n[{a2*100:.1f}-100%]"]
        if use_zh_labels
        else [f"Equity\n[0-{a1*100:.1f}%]", f"Mezzanine\n[{a1*100:.1f}-{a2*100:.1f}%]", f"Senior\n[{a2*100:.1f}-100%]"]
    )
    x_pos = np.arange(3)
    w_bar = 0.34
    sa_elrs = [sa_res["elr_eq"] * 100.0, sa_res["elr_mz"] * 100.0, sa_res["elr_sn"] * 100.0]
    mc_elrs = [mc_res["elr_eq"] * 100.0, mc_res["elr_mz"] * 100.0, mc_res["elr_sn"] * 100.0]
    mc_ci = [1.96 * mc_res["se_elr_eq"] * 100.0, 1.96 * mc_res["se_elr_mz"] * 100.0, 1.96 * mc_res["se_elr_sn"] * 100.0]

    ax2.bar(
        x_pos - w_bar / 2,
        sa_elrs,
        width=w_bar,
        color="#2563EB",
        label=("半解析积分" if use_zh_labels else "Semi-Analytic"),
    )
    ax2.bar(
        x_pos + w_bar / 2,
        mc_elrs,
        width=w_bar,
        yerr=mc_ci,
        capsize=4,
        color="#F97316",
        alpha=0.88,
        label=("蒙特卡洛 (±1.96 SE)" if use_zh_labels else "Monte Carlo (±1.96 SE)"),
    )
    for i, val in enumerate(sa_elrs):
        ax2.text(x_pos[i] - w_bar / 2, val + 0.8, f"{val:.2f}%", ha="center", va="bottom", fontsize=8.0, color="#1E3A8A")
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(labels)
    ax2.set_ylabel("分层预期损失率 ELR（占本层%）" if use_zh_labels else "Tranche Expected Loss Ratio (% of Tranche)")
    ax2.set_title(
        "各分层预期损失率：半解析 vs. 蒙特卡洛"
        if use_zh_labels
        else "Tranche Expected Loss Ratio: Semi-Analytic vs. Monte Carlo",
        fontsize=10.6,
        fontweight="bold",
    )
    ax2.set_ylim(0.0, max(max(sa_elrs), max(mc_elrs)) * 1.18 + 2.0)
    ax2.grid(True, axis="y", linestyle=":", alpha=0.55)
    ax2.legend(loc="upper right", frameon=True, fontsize=8.2)

    fig.tight_layout()
    return fig


def plot_correlation_sensitivity(n_names, pd, rec, a1, a2, current_rho, use_zh_labels):
    """Dual-panel correlation sensitivity plot: (Left) ELR vs rho; (Right) Portfolio EL share vs rho."""
    rho_grid = np.linspace(0.0, 0.90, 37)
    el_eq = np.empty_like(rho_grid)
    el_mz = np.empty_like(rho_grid)
    el_sn = np.empty_like(rho_grid)
    elr_eq = np.empty_like(rho_grid)
    elr_mz = np.empty_like(rho_grid)
    elr_sn = np.empty_like(rho_grid)

    for i, rv in enumerate(rho_grid):
        res = semi_analytic_tranches(n_names, pd, rec, float(rv), a1, a2)
        el_eq[i] = res["el_eq"]
        el_mz[i] = res["el_mz"]
        el_sn[i] = res["el_sn"]
        elr_eq[i] = res["elr_eq"] * 100.0
        elr_mz[i] = res["elr_mz"] * 100.0
        elr_sn[i] = res["elr_sn"] * 100.0

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.3), dpi=120)

    # Left: Tranche ELR (% of tranche notional) vs rho
    ax1.plot(rho_grid, elr_eq, color="#DC2626", linewidth=2.3, label=("股权层 ELR（递减）" if use_zh_labels else "Equity ELR (Decreasing)"))
    ax1.plot(rho_grid, elr_mz, color="#D97706", linewidth=2.2, linestyle="--", label=("夹层 ELR（非单调）" if use_zh_labels else "Mezzanine ELR (Hump-Shaped)"))
    ax1.plot(rho_grid, elr_sn, color="#2563EB", linewidth=2.3, label=("优先层 ELR（递增）" if use_zh_labels else "Senior ELR (Increasing)"))
    ax1.axvline(
        current_rho,
        color="#111827",
        linestyle=":",
        linewidth=1.5,
        label=(f"当前 ρ = {current_rho:.2f}" if use_zh_labels else f"Current ρ = {current_rho:.2f}"),
    )
    ax1.set_title(
        "各分层预期损失率随资产相关性 ρ 的变化"
        if use_zh_labels
        else "Tranche Expected Loss Ratio (% of Tranche) vs. Correlation ρ",
        fontsize=10.5,
        fontweight="bold",
    )
    ax1.set_xlabel("资产相关性 ρ" if use_zh_labels else "Asset Correlation ρ")
    ax1.set_ylabel("预期损失率 ELR (%)" if use_zh_labels else "Expected Loss Ratio (%)")
    ax1.grid(True, linestyle=":", alpha=0.55)
    ax1.legend(loc="best", frameon=True, fontsize=8.0)

    # Right: Stacked share of total portfolio expected loss
    el_tot = np.maximum(el_eq + el_mz + el_sn, 1e-12)
    s_eq = (el_eq / el_tot) * 100.0
    s_mz = (el_mz / el_tot) * 100.0
    s_sn = (el_sn / el_tot) * 100.0

    ax2.stackplot(
        rho_grid,
        s_eq,
        s_mz,
        s_sn,
        labels=(
            ["股权层占比", "夹层占比", "优先层占比"]
            if use_zh_labels
            else ["Equity Share", "Mezzanine Share", "Senior Share"]
        ),
        colors=["#FCA5A5", "#FCD34D", "#93C5FD"],
        alpha=0.88,
    )
    ax2.axvline(current_rho, color="#111827", linestyle=":", linewidth=1.6)
    ax2.set_xlim(0.0, 0.90)
    ax2.set_ylim(0.0, 100.0)
    ax2.set_title(
        "组合总预期损失在各分层间的分配比例 (%)"
        if use_zh_labels
        else "Share of Total Portfolio Expected Loss Across Tranches (%)",
        fontsize=10.5,
        fontweight="bold",
    )
    ax2.set_xlabel("资产相关性 ρ" if use_zh_labels else "Asset Correlation ρ")
    ax2.set_ylabel("占组合总 EL 比例 (%)" if use_zh_labels else "Share of Portfolio EL (%)")
    ax2.grid(True, linestyle=":", alpha=0.45)
    ax2.legend(loc="upper right", frameon=True, fontsize=8.0)

    fig.tight_layout()
    return fig


def plot_base_correlation_solver(
    n_names,
    pd,
    rec,
    a1,
    a2,
    disc,
    current_rho,
    sol_eq,
    sol_b2,
    sol_sn,
    tgt_eq_pct,
    tgt_b2_pct,
    tgt_sn_pct,
    use_zh_labels,
):
    """Dual-panel base-correlation plot: (Left) Monotonic price curves + inversions; (Right) Skew curve."""
    rho_grid = np.linspace(0.0, 0.95, 45)
    p_b1 = np.empty_like(rho_grid)
    p_b2 = np.empty_like(rho_grid)
    p_sn = np.empty_like(rho_grid)

    for i, rv in enumerate(rho_grid):
        res = semi_analytic_tranches(n_names, pd, rec, float(rv), a1, a2)
        p_b1[i] = disc * (res["el_eq"] / a1) * 100.0
        p_b2[i] = disc * ((res["el_eq"] + res["el_mz"]) / a2) * 100.0
        p_sn[i] = disc * (res["el_sn"] / (1.0 - a2)) * 100.0

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.3), dpi=120)

    # Left: Monotonic price(rho) curves & solved inversion points
    ax1.plot(
        rho_grid,
        p_b1,
        color="#DC2626",
        linewidth=2.2,
        label=(f"基准层 [0-{a1*100:.1f}%] 价格" if use_zh_labels else f"Base [0-{a1*100:.1f}%] Price"),
    )
    ax1.plot(
        rho_grid,
        p_b2,
        color="#D97706",
        linewidth=2.2,
        linestyle="--",
        label=(f"基准层 [0-{a2*100:.1f}%] 价格" if use_zh_labels else f"Base [0-{a2*100:.1f}%] Price"),
    )
    ax1.plot(
        rho_grid,
        p_sn,
        color="#2563EB",
        linewidth=2.2,
        linestyle="-.",
        label=(f"优先层 [{a2*100:.1f}-100%] 价格" if use_zh_labels else f"Senior [{a2*100:.1f}-100%] Price"),
    )

    if sol_eq["ok"]:
        ax1.scatter([sol_eq["rho"]], [tgt_eq_pct], color="#DC2626", s=55, zorder=6)
        ax1.plot([sol_eq["rho"], sol_eq["rho"]], [0.0, tgt_eq_pct], color="#DC2626", linestyle=":", linewidth=1.2)
    if sol_b2["ok"]:
        ax1.scatter([sol_b2["rho"]], [tgt_b2_pct], color="#D97706", s=55, zorder=6)
        ax1.plot([sol_b2["rho"], sol_b2["rho"]], [0.0, tgt_b2_pct], color="#D97706", linestyle=":", linewidth=1.2)
    if sol_sn["ok"]:
        ax1.scatter([sol_sn["rho"]], [tgt_sn_pct], color="#2563EB", s=55, zorder=6)
        ax1.plot([sol_sn["rho"], sol_sn["rho"]], [0.0, tgt_sn_pct], color="#2563EB", linestyle=":", linewidth=1.2)

    ax1.set_title(
        "单调分层价格曲线与相关性反解点"
        if use_zh_labels
        else "Monotonic Tranche Price Curves & Implied Correlation Inversions",
        fontsize=10.5,
        fontweight="bold",
    )
    ax1.set_xlabel("隐含相关性 ρ" if use_zh_labels else "Implied Correlation ρ")
    ax1.set_ylabel("折现保护腿价格（占本层%）" if use_zh_labels else "Discounted Protection Price (% of Tranche)")
    ax1.grid(True, linestyle=":", alpha=0.55)
    ax1.legend(loc="best", frameon=True, fontsize=7.8)

    # Right: Implied correlation skew across tranches vs flat model rho
    cat_labels = (
        [f"股权基准\n[0-{a1*100:.1f}%]", f"自举基准\n[0-{a2*100:.1f}%]", f"优先隐含\n[{a2*100:.1f}-100%]"]
        if use_zh_labels
        else [f"Equity Base\n[0-{a1*100:.1f}%]", f"Bootstrapped Base\n[0-{a2*100:.1f}%]", f"Senior Implied\n[{a2*100:.1f}-100%]"]
    )
    x_idx = np.arange(3)
    solved_vals = [
        sol_eq["rho"] * 100.0 if sol_eq["ok"] else 0.0,
        sol_b2["rho"] * 100.0 if sol_b2["ok"] else 0.0,
        sol_sn["rho"] * 100.0 if sol_sn["ok"] else 0.0,
    ]
    solved_ok = [sol_eq["ok"], sol_b2["ok"], sol_sn["ok"]]
    bar_cols = ["#DC2626", "#D97706", "#2563EB"]

    for i in range(3):
        if solved_ok[i]:
            ax2.bar(x_idx[i], solved_vals[i], width=0.48, color=bar_cols[i], alpha=0.85)
            ax2.text(x_idx[i], solved_vals[i] + 1.5, f"{solved_vals[i]:.1f}%", ha="center", va="bottom", fontsize=8.8, fontweight="bold")

    valid_x = [x_idx[i] for i in range(3) if solved_ok[i]]
    valid_y = [solved_vals[i] for i in range(3) if solved_ok[i]]
    if len(valid_x) >= 2:
        ax2.plot(
            valid_x,
            valid_y,
            color="#111827",
            marker="o",
            linewidth=1.8,
            label=("隐含相关性偏斜" if use_zh_labels else "Implied Correlation Skew"),
        )

    ax2.axhline(
        current_rho * 100.0,
        color="#059669",
        linestyle="--",
        linewidth=1.7,
        label=(f"当前平坦模型 ρ = {current_rho*100:.1f}%" if use_zh_labels else f"Flat Model ρ = {current_rho*100:.1f}%"),
    )
    ax2.set_xticks(x_idx)
    ax2.set_xticklabels(cat_labels)
    ax2.set_ylim(0.0, max(max(solved_vals + [current_rho * 100.0]) * 1.22, 20.0))
    ax2.set_ylabel("隐含相关性 (%)" if use_zh_labels else "Implied Correlation (%)")
    ax2.set_title(
        "各分层反解基准/隐含相关性结构"
        if use_zh_labels
        else "Solved Base / Implied Correlation Skew by Tranche",
        fontsize=10.5,
        fontweight="bold",
    )
    ax2.grid(True, axis="y", linestyle=":", alpha=0.55)
    ax2.legend(loc="upper left", frameon=True, fontsize=8.0)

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

def sync_targets_from_state():
    """Set target tranche prices to realistic skewed market quotes for current portfolio params."""
    n_names = int(st.session_state["inp_n_names"])
    pd = float(st.session_state["inp_pd_pct"]) / 100.0
    rec = float(st.session_state["inp_rec_pct"]) / 100.0
    a1 = float(st.session_state["inp_a1_pct"]) / 100.0
    a2 = float(st.session_state["inp_a2_pct"]) / 100.0
    T = float(st.session_state["inp_T"])
    r = float(st.session_state["inp_r_pct"]) / 100.0
    if 0.0 < a1 < a2 < 1.0 and 0.0 < pd < 1.0 and 0.0 <= rec < 1.0:
        disc = math.exp(-r * T)
        p_eq, p_mz, p_sn = default_skewed_target_prices(n_names, pd, rec, a1, a2, disc)
        st.session_state["inp_tgt_eq"] = p_eq
        st.session_state["inp_tgt_mz"] = p_mz
        st.session_state["inp_tgt_sn"] = p_sn


def apply_preset(preset_key):
    cfg = PRESETS[preset_key]
    st.session_state["inp_n_names"] = int(cfg["n_names"])
    st.session_state["inp_pd_pct"] = float(cfg["pd_pct"])
    st.session_state["inp_rec_pct"] = float(cfg["rec_pct"])
    st.session_state["inp_rho"] = float(cfg["rho"])
    st.session_state["inp_T"] = float(cfg["T"])
    st.session_state["inp_r_pct"] = float(cfg["r_pct"])
    st.session_state["inp_a1_pct"] = float(cfg["a1_pct"])
    st.session_state["inp_a2_pct"] = float(cfg["a2_pct"])
    st.session_state["inp_n_paths"] = int(cfg["n_paths"])
    sync_targets_from_state()


def init_session_state():
    """Initialize all persistent widget defaults cleanly."""
    if "lang" not in st.session_state:
        st.session_state["lang"] = "en"
    if "inp_seed" not in st.session_state:
        st.session_state["inp_seed"] = DEFAULT_SEED
    if "lab_q_initialized" not in st.session_state:
        apply_preset("ig_standard")
        st.session_state["lab_q_initialized"] = True


def cb_load_preset(preset_key):
    apply_preset(preset_key)


def cb_sync_targets():
    sync_targets_from_state()


# =============================================================================
# 6. Main Streamlit Application
# =============================================================================

def main():
    st.set_page_config(
        page_title="#21 · Gaussian Copula CDO",
        page_icon="🧱",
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
        st.button(t["preset_ig"], on_click=cb_load_preset, args=("ig_standard",))
        st.button(t["preset_crisis"], on_click=cb_load_preset, args=("high_corr_crisis",))
        st.button(t["preset_lowcorr"], on_click=cb_load_preset, args=("low_corr_diverse",))
        st.button(t["preset_bespoke"], on_click=cb_load_preset, args=("small_bespoke",))

        st.divider()
        st.subheader(t["port_header"])
        st.slider(t["inp_n_names"], min_value=10, max_value=150, step=5, key="inp_n_names")
        st.slider(t["inp_pd"], min_value=0.5, max_value=40.0, step=0.5, key="inp_pd_pct")
        st.slider(t["inp_rec"], min_value=0.0, max_value=80.0, step=5.0, key="inp_rec_pct")
        st.slider(t["inp_rho"], min_value=0.00, max_value=0.90, step=0.01, key="inp_rho")
        st.slider(t["inp_T"], min_value=1.0, max_value=10.0, step=0.5, key="inp_T")
        st.slider(t["inp_r"], min_value=0.0, max_value=12.0, step=0.25, key="inp_r_pct")

        st.divider()
        st.subheader(t["tranche_header"])
        st.slider(t["inp_a1"], min_value=1.0, max_value=20.0, step=0.5, key="inp_a1_pct")
        st.slider(t["inp_a2"], min_value=4.0, max_value=50.0, step=1.0, key="inp_a2_pct")

        st.divider()
        st.subheader(t["mc_header"])
        st.slider(t["inp_n_paths"], min_value=10000, max_value=100000, step=5000, key="inp_n_paths")
        st.number_input(t["inp_seed"], min_value=0, max_value=999999, step=1, key="inp_seed")

    n_names = int(st.session_state["inp_n_names"])
    pd = float(st.session_state["inp_pd_pct"]) / 100.0
    rec = float(st.session_state["inp_rec_pct"]) / 100.0
    rho = float(st.session_state["inp_rho"])
    T = float(st.session_state["inp_T"])
    r = float(st.session_state["inp_r_pct"]) / 100.0
    a1 = float(st.session_state["inp_a1_pct"]) / 100.0
    a2 = float(st.session_state["inp_a2_pct"]) / 100.0
    n_paths = int(st.session_state["inp_n_paths"])
    seed = int(st.session_state["inp_seed"])

    # Friendly Input Validation
    if n_names < 5:
        st.error(t["err_n_names"])
        return
    if pd <= 0.0 or pd >= 1.0:
        st.error(t["err_pd"])
        return
    if rec < 0.0 or rec >= 1.0:
        st.error(t["err_rec"])
        return
    if rho < 0.0 or rho >= 1.0:
        st.error(t["err_rho"])
        return
    if not (0.0 < a1 < a2 < 1.0):
        st.error(t["err_tranches"])
        return
    lgd = 1.0 - rec
    if a2 >= lgd - 1e-9:
        st.error(t["err_senior_cap"].format(a2=a2 * 100.0, lgd=lgd * 100.0))
        return

    # -------------------------------------------------------------------------
    # Core Computations: Semi-Analytic & Monte Carlo
    # -------------------------------------------------------------------------
    disc = math.exp(-r * T)
    exact_port_el = lgd * pd
    hazard_rate = -math.log(1.0 - pd) / T
    default_thresh = norm_ppf(pd)

    sa_res = semi_analytic_tranches(n_names, pd, rec, rho, a1, a2)
    mc_res = mc_gaussian_copula_tranches(n_names, pd, rec, rho, a1, a2, n_paths=n_paths, seed=seed)

    # -------------------------------------------------------------------------
    # Section 1: Tranche Expected Losses — Semi-Analytic vs. Monte Carlo
    # -------------------------------------------------------------------------
    st.header(t["sec1_header"])
    st.markdown(t["sec1_desc"].format(m=n_paths, n=n_names, seed=seed))

    m1, m2, m3, m4, m5, m6 = st.columns(6)
    m1.metric(t["metric_port_el"], f"{sa_res['el_port'] * 100.0:.3f}%")
    m2.metric(t["metric_eq_elr"], f"{sa_res['elr_eq'] * 100.0:.2f}%")
    m3.metric(t["metric_mz_elr"], f"{sa_res['elr_mz'] * 100.0:.2f}%")
    m4.metric(t["metric_sn_elr"], f"{sa_res['elr_sn'] * 100.0:.3f}%")
    m5.metric(t["metric_max_loss"], f"{lgd * 100.0:.1f}%")
    m6.metric(t["metric_hazard"], f"{hazard_rate * 100.0:.2f}%/yr")

    def _zscore(mc_val, sa_val, se_val):
        diff = mc_val - sa_val
        if se_val <= 1e-15:
            return diff, 0.0
        return diff, diff / se_val

    d_eq, z_eq = _zscore(mc_res["el_eq"], sa_res["el_eq"], mc_res["se_eq"])
    d_mz, z_mz = _zscore(mc_res["el_mz"], sa_res["el_mz"], mc_res["se_mz"])
    d_sn, z_sn = _zscore(mc_res["el_sn"], sa_res["el_sn"], mc_res["se_sn"])
    d_pt, z_pt = _zscore(mc_res["el_port"], sa_res["el_port"], mc_res["se_port"])

    render_markdown_table(
        [t["tbl_tranche"], t["tbl_width"], t["tbl_sa_el"], t["tbl_mc_el"], t["tbl_sa_elr"], t["tbl_pv"], t["tbl_z"]],
        [
            [
                t["lbl_equity"].format(a1=a1 * 100.0),
                f"{a1 * 100.0:.1f}%",
                f"{sa_res['el_eq'] * 100.0:.5f}%",
                f"{mc_res['el_eq'] * 100.0:.5f}% ± {mc_res['se_eq'] * 100.0:.5f}%",
                f"{sa_res['elr_eq'] * 100.0:.3f}%",
                f"{disc * sa_res['elr_eq'] * 100.0:.3f}%",
                f"{d_eq * 100.0:+.5f}% (z = {z_eq:+.2f})",
            ],
            [
                t["lbl_mezz"].format(a1=a1 * 100.0, a2=a2 * 100.0),
                f"{(a2 - a1) * 100.0:.1f}%",
                f"{sa_res['el_mz'] * 100.0:.5f}%",
                f"{mc_res['el_mz'] * 100.0:.5f}% ± {mc_res['se_mz'] * 100.0:.5f}%",
                f"{sa_res['elr_mz'] * 100.0:.3f}%",
                f"{disc * sa_res['elr_mz'] * 100.0:.3f}%",
                f"{d_mz * 100.0:+.5f}% (z = {z_mz:+.2f})",
            ],
            [
                t["lbl_senior"].format(a2=a2 * 100.0),
                f"{(1.0 - a2) * 100.0:.1f}%",
                f"{sa_res['el_sn'] * 100.0:.5f}%",
                f"{mc_res['el_sn'] * 100.0:.5f}% ± {mc_res['se_sn'] * 100.0:.5f}%",
                f"{sa_res['elr_sn'] * 100.0:.3f}%",
                f"{disc * sa_res['elr_sn'] * 100.0:.3f}%",
                f"{d_sn * 100.0:+.5f}% (z = {z_sn:+.2f})",
            ],
            [
                t["lbl_portfolio"],
                "100.0%",
                f"{sa_res['el_port'] * 100.0:.5f}%",
                f"{mc_res['el_port'] * 100.0:.5f}% ± {mc_res['se_port'] * 100.0:.5f}%",
                f"{sa_res['el_port'] * 100.0:.3f}%",
                f"{disc * sa_res['el_port'] * 100.0:.3f}%",
                f"{d_pt * 100.0:+.5f}% (z = {z_pt:+.2f})",
            ],
        ],
        alignments=["left", "right", "right", "right", "right", "right", "right"],
    )

    tranche_sum_sa = sa_res["el_eq"] + sa_res["el_mz"] + sa_res["el_sn"]
    st.caption(
        t["sec1_caption"].format(
            df=disc,
            T=T,
            r=r * 100.0,
            thresh=default_thresh,
            lpd=(lgd / float(n_names)) * 100.0,
            sum_el=tranche_sum_sa * 100.0,
            exact_el=exact_port_el * 100.0,
        )
    )

    fig_dist = plot_loss_dist_and_tranches(sa_res, mc_res, a1, a2, use_zh_plot)
    st.pyplot(fig_dist)
    plt.close(fig_dist)

    st.divider()

    # -------------------------------------------------------------------------
    # Section 2: Correlation Sensitivity
    # -------------------------------------------------------------------------
    st.header(t["sec2_header"])
    st.markdown(t["sec2_desc"].format(exact_el=exact_port_el * 100.0))

    fig_sens = plot_correlation_sensitivity(n_names, pd, rec, a1, a2, rho, use_zh_plot)
    st.pyplot(fig_sens)
    plt.close(fig_sens)

    st.divider()

    # -------------------------------------------------------------------------
    # Section 3: Base-Correlation Implied Correlation Solver
    # -------------------------------------------------------------------------
    st.header(t["sec3_header"])
    st.markdown(t["sec3_desc"])

    st.button(t["btn_sync_targets"], on_click=cb_sync_targets)

    bc_col1, bc_col2, bc_col3 = st.columns(3)
    with bc_col1:
        st.number_input(
            t["inp_tgt_eq"].format(a1=a1 * 100.0),
            min_value=0.0,
            max_value=100.0,
            step=0.5,
            format="%.3f",
            key="inp_tgt_eq",
        )
    with bc_col2:
        st.number_input(
            t["inp_tgt_mz"].format(a1=a1 * 100.0, a2=a2 * 100.0),
            min_value=0.0,
            max_value=100.0,
            step=0.5,
            format="%.3f",
            key="inp_tgt_mz",
        )
    with bc_col3:
        st.number_input(
            t["inp_tgt_sn"].format(a2=a2 * 100.0),
            min_value=0.0,
            max_value=100.0,
            step=0.05,
            format="%.3f",
            key="inp_tgt_sn",
        )

    tgt_eq_pct = float(st.session_state["inp_tgt_eq"])
    tgt_mz_pct = float(st.session_state["inp_tgt_mz"])
    tgt_sn_pct = float(st.session_state["inp_tgt_sn"])

    # Convert discounted target upfront prices (% of tranche) -> undiscounted expected loss (portfolio units)
    tgt_el_eq = (tgt_eq_pct / 100.0 / disc) * a1
    tgt_el_mz = (tgt_mz_pct / 100.0 / disc) * (a2 - a1)
    tgt_el_base2 = tgt_el_eq + tgt_el_mz
    tgt_base2_pct = disc * (tgt_el_base2 / a2) * 100.0
    tgt_el_sn = (tgt_sn_pct / 100.0 / disc) * (1.0 - a2)

    sol_eq = solve_implied_correlation(n_names, pd, rec, 0.0, a1, tgt_el_eq, decreasing=True)
    sol_b2 = solve_implied_correlation(n_names, pd, rec, 0.0, a2, tgt_el_base2, decreasing=True)
    sol_sn = solve_implied_correlation(n_names, pd, rec, a2, 1.0, tgt_el_sn, decreasing=False)

    def _bc_row(label, tgt_pct, sol, width):
        min_p = disc * (sol["min_el"] / width) * 100.0
        max_p = disc * (sol["max_el"] / width) * 100.0
        bounds_str = f"[{min_p:.3f}%, {max_p:.3f}%]"
        if sol["ok"]:
            rep_p = disc * (sol["repriced_el"] / width) * 100.0
            err_p = abs(rep_p - tgt_pct)
            return [
                label,
                f"{tgt_pct:.3f}%",
                bounds_str,
                f"{sol['rho'] * 100.0:.2f}%",
                f"{rep_p:.4f}%",
                f"{err_p:.2e}%",
            ]
        return [
            label,
            f"{tgt_pct:.3f}%",
            bounds_str,
            t["bc_out_of_bounds"],
            "—",
            "—",
        ]

    render_markdown_table(
        [t["tbl_bc_tranche"], t["tbl_bc_target"], t["tbl_bc_bounds"], t["tbl_bc_rho"], t["tbl_bc_reprice"], t["tbl_bc_err"]],
        [
            _bc_row(t["lbl_bc_eq"].format(a1=a1 * 100.0), tgt_eq_pct, sol_eq, a1),
            _bc_row(t["lbl_bc_mz"].format(a2=a2 * 100.0), tgt_base2_pct, sol_b2, a2),
            _bc_row(t["lbl_bc_sn"].format(a2=a2 * 100.0), tgt_sn_pct, sol_sn, 1.0 - a2),
        ],
        alignments=["left", "right", "right", "right", "right", "right"],
    )

    if not (sol_eq["ok"] and sol_b2["ok"] and sol_sn["ok"]):
        st.warning(t["bc_warn_bounds"])

    fig_bc = plot_base_correlation_solver(
        n_names,
        pd,
        rec,
        a1,
        a2,
        disc,
        rho,
        sol_eq,
        sol_b2,
        sol_sn,
        tgt_eq_pct,
        tgt_base2_pct,
        tgt_sn_pct,
        use_zh_plot,
    )
    st.pyplot(fig_bc)
    plt.close(fig_bc)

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

    # --- Check 1: Tranche Expected Losses Sum to Portfolio Expected Loss ---
    st.subheader(t["check1_title"])
    st.caption(t["check1_desc"])

    tranche_sum_mc = mc_res["el_eq"] + mc_res["el_mz"] + mc_res["el_sn"]
    err_sa_exact = abs(tranche_sum_sa - exact_port_el)
    err_sa_port = abs(tranche_sum_sa - sa_res["el_port"])
    err_mc_port = abs(tranche_sum_mc - mc_res["el_port"])
    diff_mc_exact = mc_res["el_port"] - exact_port_el
    z_mc_exact = diff_mc_exact / mc_res["se_port"] if mc_res["se_port"] > 1e-15 else 0.0

    c1_rows = [
        [
            t["lbl_c1_sa_exact"],
            f"{exact_port_el * 100.0:.8f}%",
            f"{tranche_sum_sa * 100.0:.8f}%",
            f"{err_sa_exact * 100.0:.2e}%",
            t["badge_pass"] if err_sa_exact < 1e-11 else t["badge_fail"],
        ],
        [
            t["lbl_c1_sa_port"],
            f"{sa_res['el_port'] * 100.0:.8f}%",
            f"{tranche_sum_sa * 100.0:.8f}%",
            f"{err_sa_port * 100.0:.2e}%",
            t["badge_pass"] if err_sa_port < 1e-13 else t["badge_fail"],
        ],
        [
            t["lbl_c1_mc_port"],
            f"{mc_res['el_port'] * 100.0:.8f}%",
            f"{tranche_sum_mc * 100.0:.8f}%",
            f"{err_mc_port * 100.0:.2e}%",
            t["badge_pass"] if err_mc_port < 1e-13 else t["badge_fail"],
        ],
        [
            t["lbl_c1_mc_exact"].format(se=mc_res["se_port"] * 100.0),
            f"{exact_port_el * 100.0:.5f}%",
            f"{mc_res['el_port'] * 100.0:.5f}%",
            f"{diff_mc_exact * 100.0:+.5f}% (|z| = {abs(z_mc_exact):.2f})",
            t["badge_pass"] if abs(z_mc_exact) <= 3.0 else t["badge_fail"],
        ],
    ]
    render_markdown_table(
        [t["verif_check"], t["verif_ref"], t["verif_computed"], t["verif_error"], t["verif_status"]],
        c1_rows,
        alignments=["left", "right", "right", "right", "center"],
    )

    # --- Check 2: MC vs. Semi-Analytic Agreement ---
    st.subheader(t["check2_title"])
    st.caption(t["check2_desc"])

    c2_rows = [
        [
            t["lbl_c2_eq"].format(a1=a1 * 100.0, se=mc_res["se_eq"] * 100.0),
            f"{sa_res['el_eq'] * 100.0:.5f}%",
            f"{mc_res['el_eq'] * 100.0:.5f}%",
            f"{d_eq * 100.0:+.5f}% (|z| = {abs(z_eq):.2f})",
            t["badge_pass"] if abs(z_eq) <= 3.0 else t["badge_fail"],
        ],
        [
            t["lbl_c2_mz"].format(a1=a1 * 100.0, a2=a2 * 100.0, se=mc_res["se_mz"] * 100.0),
            f"{sa_res['el_mz'] * 100.0:.5f}%",
            f"{mc_res['el_mz'] * 100.0:.5f}%",
            f"{d_mz * 100.0:+.5f}% (|z| = {abs(z_mz):.2f})",
            t["badge_pass"] if abs(z_mz) <= 3.0 else t["badge_fail"],
        ],
        [
            t["lbl_c2_sn"].format(a2=a2 * 100.0, se=mc_res["se_sn"] * 100.0),
            f"{sa_res['el_sn'] * 100.0:.5f}%",
            f"{mc_res['el_sn'] * 100.0:.5f}%",
            f"{d_sn * 100.0:+.5f}% (|z| = {abs(z_sn):.2f})",
            t["badge_pass"] if abs(z_sn) <= 3.0 else t["badge_fail"],
        ],
        [
            t["lbl_c2_port"].format(se=mc_res["se_port"] * 100.0),
            f"{sa_res['el_port'] * 100.0:.5f}%",
            f"{mc_res['el_port'] * 100.0:.5f}%",
            f"{d_pt * 100.0:+.5f}% (|z| = {abs(z_pt):.2f})",
            t["badge_pass"] if abs(z_pt) <= 3.0 else t["badge_fail"],
        ],
    ]
    render_markdown_table(
        [t["verif_check"], t["verif_ref"], t["verif_computed"], t["verif_error"], t["verif_status"]],
        c2_rows,
        alignments=["left", "right", "right", "right", "center"],
    )

    # --- Check 3: Expected Loss -> Independent-Defaults Value as rho -> 0 ---
    st.subheader(t["check3_title"])
    st.caption(t["check3_desc"].format(n=n_names, p=pd * 100.0))

    k_ind, p_ind = independent_loss_pmf(n_names, pd)
    losses_ind = k_ind * (lgd / float(n_names))
    ind_eq = float(np.sum(p_ind * tranche_payoff_vec(losses_ind, 0.0, a1)))
    ind_mz = float(np.sum(p_ind * tranche_payoff_vec(losses_ind, a1, a2)))
    ind_sn = float(np.sum(p_ind * tranche_payoff_vec(losses_ind, a2, 1.0)))

    sa_rho0 = semi_analytic_tranches(n_names, pd, rec, 0.0, a1, a2)
    err_r0_eq = abs(sa_rho0["el_eq"] - ind_eq)
    err_r0_mz = abs(sa_rho0["el_mz"] - ind_mz)
    err_r0_sn = abs(sa_rho0["el_sn"] - ind_sn)

    rho_decay_grid = [1e-5, 1e-3, 1e-1]
    decay_eq_vals = [semi_analytic_single_tranche_el(n_names, pd, rec, rv, 0.0, a1) for rv in rho_decay_grid]
    decay_eq_errs = [abs(v - ind_eq) for v in decay_eq_vals]
    decay_mono_ok = (decay_eq_errs[0] <= decay_eq_errs[1] <= decay_eq_errs[2]) and (decay_eq_errs[0] < 1e-4)

    c3_rows = [
        [
            t["lbl_c3_rho0_eq"],
            f"{ind_eq * 100.0:.8f}%",
            f"{sa_rho0['el_eq'] * 100.0:.8f}%",
            f"{err_r0_eq * 100.0:.2e}%",
            t["badge_pass"] if err_r0_eq < 1e-12 else t["badge_fail"],
        ],
        [
            t["lbl_c3_rho0_mz"],
            f"{ind_mz * 100.0:.8f}%",
            f"{sa_rho0['el_mz'] * 100.0:.8f}%",
            f"{err_r0_mz * 100.0:.2e}%",
            t["badge_pass"] if err_r0_mz < 1e-12 else t["badge_fail"],
        ],
        [
            t["lbl_c3_rho0_sn"],
            f"{ind_sn * 100.0:.8f}%",
            f"{sa_rho0['el_sn'] * 100.0:.8f}%",
            f"{err_r0_sn * 100.0:.2e}%",
            t["badge_pass"] if err_r0_sn < 1e-12 else t["badge_fail"],
        ],
    ]
    for rv, ev_val, err_v in zip(rho_decay_grid, decay_eq_vals, decay_eq_errs):
        c3_rows.append([
            t["lbl_c3_decay"].format(rho=rv),
            f"{ind_eq * 100.0:.6f}%",
            f"{ev_val * 100.0:.6f}%",
            f"{err_v * 100.0:.3e}%",
            t["badge_pass"] if err_v < max(0.05, 5.0 * rv) else t["badge_fail"],
        ])
    c3_rows.append([
        t["lbl_c3_monotone"],
        "Decreasing to 0",
        f"{decay_eq_errs[0]*100:.2e}% <= {decay_eq_errs[1]*100:.2e}% <= {decay_eq_errs[2]*100:.2e}%",
        f"Ratio = {decay_eq_errs[2] / max(decay_eq_errs[0], 1e-18):.1e}x",
        t["badge_pass"] if decay_mono_ok else t["badge_fail"],
    ])
    render_markdown_table(
        [t["verif_check"], t["verif_ref"], t["verif_computed"], t["verif_error"], t["verif_status"]],
        c3_rows,
        alignments=["left", "right", "right", "right", "center"],
    )

    # --- Check 4: Senior Tranche Loss Increases While Equity Tranche Loss Decreases ---
    st.subheader(t["check4_title"])
    st.caption(t["check4_desc"])

    mono_rhos = [0.05, 0.20, 0.40, 0.65, 0.85]
    mono_res = [semi_analytic_tranches(n_names, pd, rec, rv, a1, a2) for rv in mono_rhos]
    eq_seq = [r_i["el_eq"] for r_i in mono_res]
    sn_seq = [r_i["el_sn"] for r_i in mono_res]
    pt_seq = [r_i["el_port"] for r_i in mono_res]

    eq_diffs = [eq_seq[i + 1] - eq_seq[i] for i in range(len(eq_seq) - 1)]
    sn_diffs = [sn_seq[i + 1] - sn_seq[i] for i in range(len(sn_seq) - 1)]
    eq_strict_dec = all(d < 0.0 for d in eq_diffs)
    sn_strict_inc = all(d > 0.0 for d in sn_diffs)
    max_pt_dev = max(abs(pv - exact_port_el) for pv in pt_seq)

    c4_rows = [
        [
            t["lbl_c4_eq_dec"],
            "Strictly Decreasing",
            f"{eq_seq[0] * 100.0:.4f}% → {eq_seq[-1] * 100.0:.4f}%",
            f"Δ = {(eq_seq[-1] - eq_seq[0]) * 100.0:+.4f}% (max step {max(eq_diffs)*100:+.4f}%)",
            t["badge_pass"] if eq_strict_dec else t["badge_fail"],
        ],
        [
            t["lbl_c4_sn_inc"],
            "Strictly Increasing",
            f"{sn_seq[0] * 100.0:.4f}% → {sn_seq[-1] * 100.0:.4f}%",
            f"Δ = {(sn_seq[-1] - sn_seq[0]) * 100.0:+.4f}% (min step {min(sn_diffs)*100:+.4f}%)",
            t["badge_pass"] if sn_strict_inc else t["badge_fail"],
        ],
        [
            t["lbl_c4_port_inv"],
            f"{exact_port_el * 100.0:.6f}%",
            f"{min(pt_seq)*100:.6f}% .. {max(pt_seq)*100:.6f}%",
            f"Max Dev = {max_pt_dev * 100.0:.2e}%",
            t["badge_pass"] if max_pt_dev < 1e-11 else t["badge_fail"],
        ],
    ]
    render_markdown_table(
        [t["verif_check"], t["verif_ref"], t["verif_computed"], t["verif_error"], t["verif_status"]],
        c4_rows,
        alignments=["left", "right", "right", "right", "center"],
    )


    # --- Round 4 uniform summary panel (rendered in the slot at the top) ---
    with verification_panel_slot.container():
        render_verification_panel(
            [
                VerificationCheck(
                    name_en="Tranche ELs sum to portfolio EL (PD \u00d7 LGD)",
                    name_zh="分层预期损失之和等于组合预期损失（PD \u00d7 LGD）",
                    passed=bool(
                        err_sa_exact < 1e-11
                        and err_sa_port < 1e-13
                        and err_mc_port < 1e-13
                        and abs(z_mc_exact) <= 3.0
                    ),
                    expected=float(exact_port_el),
                    actual=float(tranche_sum_sa),
                    tolerance=1e-11,
                    detail_en=(
                        f"semi-analytic sum; MC portfolio diff {diff_mc_exact:+.2e} "
                        f"(|z| = {abs(z_mc_exact):.2f}, 3 SE)"
                    ),
                    detail_zh=(
                        f"半解析分层之和；MC 组合差 {diff_mc_exact:+.2e}"
                        f"（|z| = {abs(z_mc_exact):.2f}，3 SE）"
                    ),
                ),
                VerificationCheck(
                    name_en="Monte Carlo vs semi-analytic agreement",
                    name_zh="蒙特卡洛与半解析解一致性",
                    passed=bool(
                        abs(z_eq) <= 3.0
                        and abs(z_mz) <= 3.0
                        and abs(z_sn) <= 3.0
                        and abs(z_pt) <= 3.0
                    ),
                    expected=float(sa_res["el_port"]),
                    actual=float(mc_res["el_port"]),
                    tolerance=f"3 SE ({3.0 * mc_res['se_port']:.4f})",
                    detail_en=(
                        f"portfolio shown; max tranche |z| = "
                        f"{max(abs(z_eq), abs(z_mz), abs(z_sn)):.2f}"
                    ),
                    detail_zh=(
                        f"显示组合层；各分层最大 |z| = "
                        f"{max(abs(z_eq), abs(z_mz), abs(z_sn)):.2f}"
                    ),
                ),
                VerificationCheck(
                    name_en=(
                        "Convergence to independent-defaults value "
                        "as correlation \u03c1 \u2192 0"
                    ),
                    name_zh="相关性 \u03c1 \u2192 0 时收敛至独立违约二项分布基准",
                    passed=bool(
                        err_r0_eq < 1e-12
                        and err_r0_mz < 1e-12
                        and err_r0_sn < 1e-12
                        and all(
                            err_v < max(0.05, 5.0 * rv)
                            for rv, err_v in zip(rho_decay_grid, decay_eq_errs)
                        )
                        and decay_mono_ok
                    ),
                    expected=float(ind_eq),
                    actual=float(sa_rho0["el_eq"]),
                    tolerance=1e-12,
                    detail_en=(
                        f"equity at \u03c1=0; max tranche err "
                        f"{max(err_r0_eq, err_r0_mz, err_r0_sn):.2e}, "
                        f"decay errs {decay_eq_errs[0]:.2e} \u2192 {decay_eq_errs[-1]:.2e}"
                    ),
                    detail_zh=(
                        f"\u03c1=0 股权层；各分层最大误差 "
                        f"{max(err_r0_eq, err_r0_mz, err_r0_sn):.2e}，"
                        f"衰减误差 {decay_eq_errs[0]:.2e} \u2192 {decay_eq_errs[-1]:.2e}"
                    ),
                ),
                VerificationCheck(
                    name_en=(
                        "Correlation monotonicity "
                        "(senior EL \u2191, equity EL \u2193)"
                    ),
                    name_zh="相关性单调性（优先层 EL 上升、股权层 EL 下降）",
                    passed=bool(
                        eq_strict_dec and sn_strict_inc and max_pt_dev < 1e-11
                    ),
                    expected="senior \u2191, equity \u2193",
                    actual=(
                        f"eq {eq_seq[0] * 100.0:.4f}% \u2192 {eq_seq[-1] * 100.0:.4f}%, "
                        f"sn {sn_seq[0] * 100.0:.4f}% \u2192 {sn_seq[-1] * 100.0:.4f}%"
                    ),
                    tolerance="strict; portfolio dev < 1e-11",
                    detail_en=f"max portfolio EL deviation {max_pt_dev:.2e}",
                    detail_zh=f"组合 EL 最大偏离 {max_pt_dev:.2e}",
                ),
            ],
            lang=lang,
            show_heading=False,
        )


if __name__ == "__main__":
    main()
