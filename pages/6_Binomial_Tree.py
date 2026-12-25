import math
import sys
from pathlib import Path

import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
from mc_lab.lab_chrome import VerificationCheck, render_verification_panel  # noqa: E402
from mc_lab.state_store import NO_DEFAULT, run_with_state_persistence  # noqa: E402

# R5 cross-page edit persistence allowlist: session key -> default
# (NO_DEFAULT = page init/default applies; "*" = dynamic key prefix;
# language value is carried by canonical flab::lang, default declares style).
PERSISTED_PARAMS = {
    'lang': "en",
    'inp_option_type': NO_DEFAULT,
    'inp_style': NO_DEFAULT,
    'inp_S': NO_DEFAULT,
    'inp_K': NO_DEFAULT,
    'inp_T': NO_DEFAULT,
    'inp_r_pct': NO_DEFAULT,
    'inp_q_pct': NO_DEFAULT,
    'inp_sigma_pct': NO_DEFAULT,
    'inp_n_tree': NO_DEFAULT,
    'inp_conv_max_n': NO_DEFAULT,
    'inp_large_n': NO_DEFAULT,
    'inp_show_paths': NO_DEFAULT,
    'inp_num_paths': NO_DEFAULT,
}
from mc_lab.stats_helpers import norm_cdf, norm_pdf  # noqa: E402

# =============================================================================
# 1. Mathematical Core: Black-Scholes & Cox-Ross-Rubinstein (CRR) Binomial Tree
# =============================================================================

SQRT_2 = math.sqrt(2.0)
SQRT_2PI = math.sqrt(2.0 * math.pi)
SIMULATION_SEED = 42
MAX_SAFE_STEPS = 5000




def bs_price(S, K, T, r, sigma, option_type="call", q=0.0):
    """Black-Scholes-Merton price for a European option with continuous dividend yield q."""
    if T <= 0.0:
        return max(0.0, S - K) if option_type == "call" else max(0.0, K - S)

    disc_s = S * math.exp(-q * T)
    disc_k = K * math.exp(-r * T)
    if sigma <= 0.0:
        return max(0.0, disc_s - disc_k) if option_type == "call" else max(0.0, disc_k - disc_s)

    sqrt_t = math.sqrt(T)
    vol_sqrt_t = sigma * sqrt_t
    d1 = (math.log(S / K) + (r - q + 0.5 * sigma * sigma) * T) / vol_sqrt_t
    d2 = d1 - vol_sqrt_t

    if option_type == "call":
        return disc_s * norm_cdf(d1) - disc_k * norm_cdf(d2)
    return disc_k * norm_cdf(-d2) - disc_s * norm_cdf(-d1)


def bs_greeks(S, K, T, r, sigma, option_type="call", q=0.0):
    """Analytical Black-Scholes Greeks for a European option."""
    sqrt_t = math.sqrt(T)
    vol_sqrt_t = sigma * sqrt_t
    disc_q = math.exp(-q * T)
    disc_r = math.exp(-r * T)

    d1 = (math.log(S / K) + (r - q + 0.5 * sigma * sigma) * T) / vol_sqrt_t
    d2 = d1 - vol_sqrt_t
    pdf_d1 = norm_pdf(d1)

    gamma = (disc_q * pdf_d1) / (S * vol_sqrt_t)
    vega = S * disc_q * sqrt_t * pdf_d1

    if option_type == "call":
        delta = disc_q * norm_cdf(d1)
        theta = (
            -(S * disc_q * pdf_d1 * sigma) / (2.0 * sqrt_t)
            - r * K * disc_r * norm_cdf(d2)
            + q * S * disc_q * norm_cdf(d1)
        )
    else:
        delta = disc_q * (norm_cdf(d1) - 1.0)
        theta = (
            -(S * disc_q * pdf_d1 * sigma) / (2.0 * sqrt_t)
            + r * K * disc_r * norm_cdf(-d2)
            - q * S * disc_q * norm_cdf(-d1)
        )

    return {"delta": delta, "gamma": gamma, "vega": vega, "theta": theta}


def crr_min_valid_steps(T, r, q, sigma):
    """Minimum integer step count N such that CRR satisfies 0 < p < 1."""
    if sigma <= 0.0 or T <= 0.0:
        return 1
    ratio = (r - q) / sigma
    return int(math.floor(T * ratio * ratio)) + 1


def crr_parameters(T, r, sigma, N, q=0.0):
    """Compute CRR lattice parameters (dt, u, d, p, disc) and check no-arbitrage."""
    dt = T / float(N)
    sqrt_dt = math.sqrt(dt)
    u = math.exp(sigma * sqrt_dt)
    d = 1.0 / u
    growth = math.exp((r - q) * dt)
    p = (growth - d) / (u - d)
    disc = math.exp(-r * dt)
    valid = (0.0 < p < 1.0) and (u > d)
    return {
        "dt": dt,
        "u": u,
        "d": d,
        "growth": growth,
        "p": p,
        "disc": disc,
        "valid": valid,
    }


def crr_price(S, K, T, r, sigma, N, option_type="call", exercise_style="european", q=0.0):
    """
    Vectorized Cox-Ross-Rubinstein (CRR) binomial tree option pricer.

    Returns a dictionary containing the root price, lattice parameters, and
    tree-estimated Greeks (Delta, Gamma, Theta).
    """
    params = crr_parameters(T, r, sigma, N, q=q)
    if not params["valid"]:
        return {"valid": False, "price": None, "params": params, "greeks": None}

    dt = params["dt"]
    p = params["p"]
    one_minus_p = 1.0 - p
    disc = params["disc"]
    step_vol = sigma * math.sqrt(dt)
    is_call = option_type == "call"
    is_american = exercise_style == "american"

    # Terminal stock prices and payoffs at step N
    j_n = np.arange(N + 1, dtype=np.float64)
    s_n = S * np.exp((2.0 * j_n - N) * step_vol)
    values = np.maximum(s_n - K, 0.0) if is_call else np.maximum(K - s_n, 0.0)

    v_step2 = None
    v_step1 = None
    if N == 2:
        v_step2 = values.copy()
    elif N == 1:
        v_step1 = values.copy()

    # Backward induction from step N-1 down to 0
    for i in range(N - 1, -1, -1):
        values = disc * (p * values[1:] + one_minus_p * values[:-1])
        if is_american:
            j_i = np.arange(i + 1, dtype=np.float64)
            s_i = S * np.exp((2.0 * j_i - i) * step_vol)
            intrinsic = np.maximum(s_i - K, 0.0) if is_call else np.maximum(K - s_i, 0.0)
            values = np.maximum(values, intrinsic)

        if i == 2:
            v_step2 = values.copy()
        elif i == 1:
            v_step1 = values.copy()

    price = float(values[0])

    # Estimate Delta, Gamma, Theta from nodes at steps 0, 1, 2
    u = params["u"]
    d = params["d"]
    delta = None
    gamma = None
    theta = None

    if v_step1 is not None:
        s_u = S * u
        s_d = S * d
        delta = float((v_step1[1] - v_step1[0]) / (s_u - s_d))

    if v_step2 is not None:
        s_uu = S * u * u
        s_ud = S
        s_dd = S * d * d
        delta_u = (v_step2[2] - v_step2[1]) / (s_uu - s_ud)
        delta_d = (v_step2[1] - v_step2[0]) / (s_ud - s_dd)
        gamma = float((delta_u - delta_d) / (0.5 * (s_uu - s_dd)))
        theta = float((v_step2[1] - price) / (2.0 * dt))

    return {
        "valid": True,
        "price": price,
        "params": params,
        "greeks": {"delta": delta, "gamma": gamma, "theta": theta},
    }


def build_full_crr_tree(S, K, T, r, sigma, N, option_type="call", exercise_style="european", q=0.0):
    """
    Build complete CRR lattice arrays for visualization at small step counts.

    Returns stock prices, option values, intrinsic payoffs, continuation values,
    and early-exercise flags at every node (i, j) for 0 <= i <= N, 0 <= j <= i.
    """
    params = crr_parameters(T, r, sigma, N, q=q)
    if not params["valid"]:
        return {"valid": False, "params": params}

    dt = params["dt"]
    p = params["p"]
    one_minus_p = 1.0 - p
    disc = params["disc"]
    step_vol = sigma * math.sqrt(dt)
    is_call = option_type == "call"
    is_american = exercise_style == "american"

    stock = []
    intrinsic = []
    for i in range(N + 1):
        row_s = []
        row_intr = []
        for j in range(i + 1):
            s_val = S * math.exp((2 * j - i) * step_vol)
            intr_val = max(0.0, s_val - K) if is_call else max(0.0, K - s_val)
            row_s.append(s_val)
            row_intr.append(intr_val)
        stock.append(row_s)
        intrinsic.append(row_intr)

    values = [[0.0] * (i + 1) for i in range(N + 1)]
    continuation = [[None] * (i + 1) for i in range(N + 1)]
    early_ex = [[False] * (i + 1) for i in range(N + 1)]

    # Terminal step N
    for j in range(N + 1):
        values[N][j] = intrinsic[N][j]

    early_ex_count = 0
    for i in range(N - 1, -1, -1):
        for j in range(i + 1):
            cont = disc * (p * values[i + 1][j + 1] + one_minus_p * values[i + 1][j])
            continuation[i][j] = cont
            if is_american and intrinsic[i][j] > cont + 1e-12 and intrinsic[i][j] > 0.0:
                values[i][j] = intrinsic[i][j]
                early_ex[i][j] = True
                early_ex_count += 1
            else:
                values[i][j] = max(cont, intrinsic[i][j]) if is_american else cont

    return {
        "valid": True,
        "N": N,
        "params": params,
        "stock": stock,
        "intrinsic": intrinsic,
        "continuation": continuation,
        "values": values,
        "early_ex": early_ex,
        "early_ex_count": early_ex_count,
        "price": values[0][0],
    }


def simulate_seed_fixed_paths(tree_data, num_paths=2, seed=SIMULATION_SEED):
    """
    Simulate seed-fixed risk-neutral random walks through a small CRR lattice.

    Uses numpy.random.default_rng(seed) so paths are 100% reproducible.
    """
    rng = np.random.default_rng(seed)
    N = tree_data["N"]
    p = tree_data["params"]["p"]
    disc = tree_data["params"]["disc"]
    stock = tree_data["stock"]
    intrinsic = tree_data["intrinsic"]

    paths = []
    for _ in range(num_paths):
        moves = rng.random(N) < p
        j = 0
        coords = [(0, 0)]
        move_labels = []
        for step_idx, is_up in enumerate(moves, start=1):
            if is_up:
                j += 1
                move_labels.append("U")
            else:
                move_labels.append("D")
            coords.append((step_idx, j))
        terminal_s = stock[N][j]
        terminal_payoff = intrinsic[N][j]
        discounted_payoff = (disc ** N) * terminal_payoff
        paths.append(
            {
                "coords": coords,
                "moves": "".join(move_labels),
                "terminal_s": terminal_s,
                "terminal_payoff": terminal_payoff,
                "discounted_payoff": discounted_payoff,
            }
        )
    return paths


def compute_convergence_series(S, K, T, r, sigma, option_type, q, max_n):
    """Compute CRR European and American prices across increasing step counts N."""
    min_valid_n = crr_min_valid_steps(T, r, q, sigma)

    # Dense steps 1..40 to display odd-even sawtooth oscillation, then strided odd+even pairs
    step_set = set()
    for n in range(max(1, min_valid_n), min(max_n, 40) + 1):
        step_set.add(n)

    if max_n > 40:
        stride = max(2, (max_n - 40) // 25)
        for base in range(42, max_n + 1, stride):
            if base >= min_valid_n:
                step_set.add(base)
            if base + 1 <= max_n and (base + 1) >= min_valid_n:
                step_set.add(base + 1)
        if max_n >= min_valid_n:
            step_set.add(max_n)

    steps = sorted(step_set)
    bs_ref = bs_price(S, K, T, r, sigma, option_type=option_type, q=q)

    eu_prices = []
    am_prices = []
    eu_errors = []

    for n in steps:
        eu = crr_price(S, K, T, r, sigma, n, option_type=option_type, exercise_style="european", q=q)
        am = crr_price(S, K, T, r, sigma, n, option_type=option_type, exercise_style="american", q=q)
        eu_p = eu["price"]
        am_p = am["price"]
        eu_prices.append(eu_p)
        am_prices.append(am_p)
        eu_errors.append(abs(eu_p - bs_ref))

    return {
        "steps": steps,
        "eu_prices": eu_prices,
        "am_prices": am_prices,
        "eu_errors": eu_errors,
        "bs_ref": bs_ref,
        "min_valid_n": min_valid_n,
    }


# =============================================================================
# 2. Bilingual Copy Dictionary (English & Simplified Chinese)
# =============================================================================

TEXT = {
    "en": {
        "page_title": "#06 · Binomial Tree",
        "title": "#06 · Binomial Tree",
        "subtitle": (
            "Price European and American options on a Cox-Ross-Rubinstein (CRR) binomial lattice, "
            "visualize early-exercise nodes at small step counts, track convergence toward Black-Scholes, "
            "and inspect live verification checks."
        ),
        "lang_label": "Language / 语言",
        "intro_expander": "Plain-Language Guide: How Does a Binomial Tree Price an Option?",
        "intro_body": (
            "A **binomial tree** splits the time until expiration $T$ into $N$ small steps of length "
            "$\\Delta t = T/N$. At each step, the stock can either move **up** by a factor $u = e^{\\sigma\\sqrt{\\Delta t}}$ "
            "or **down** by $d = 1/u$. Because an up-then-down move lands at the exact same price as down-then-up, "
            "the tree **recombines** neatly into $N+1$ nodes at step $N$.\n\n"
            "To price the option, we work **backwards from expiration**:\n"
            "1. At expiration, we know the exact payoff: $\\max(S_T - K, 0)$ for a Call or $\\max(K - S_T, 0)$ for a Put.\n"
            "2. At every earlier node, the **continuation value** is the discounted risk-neutral average of the next up and down option values: "
            "$V_{\\text{cont}} = e^{-r\\Delta t}[p V_{\\text{up}} + (1 - p) V_{\\text{down}}]$.\n"
            "3. For a **European option**, you can only exercise at maturity, so $V = V_{\\text{cont}}$. "
            "For an **American option**, you may exercise early at any node, so $V = \\max(V_{\\text{cont}}, \\text{Intrinsic Payoff})$."
        ),
        "sidebar_header": "Option & Lattice Controls",
        "presets_label": "Quick Scenario Presets",
        "preset_am_put": "ATM American Put",
        "preset_eu_call": "ATM European Call",
        "preset_div_call": "Dividend Am. Call (q=4%)",
        "option_type": "Option Type",
        "call": "Call",
        "put": "Put",
        "exercise_style": "Exercise Style",
        "european": "European",
        "american": "American",
        "spot": "Spot Price (S)",
        "strike": "Strike Price (K)",
        "maturity": "Time to Maturity T (years)",
        "rate": "Risk-Free Rate r (%)",
        "div_yield": "Dividend Yield q (%)",
        "vol": "Volatility σ (%)",
        "tree_steps": "Visual Tree Steps (N_tree)",
        "conv_max_n": "Convergence Chart Max Steps",
        "large_n": "Verification Large-N Reference",
        "path_overlay_toggle": "Overlay Seed-Fixed Random Path (seed=42)",
        "path_count_label": "Number of Random Paths (seed=42)",
        "err_positive_params": "Spot (S), strike (K), maturity (T), and volatility (σ) must all be strictly positive.",
        "err_no_arb": (
            "The CRR risk-neutral probability p = {p:.4f} falls outside (0, 1) at N = {n}. "
            "With your current r, q, σ, and T, the lattice requires at least N >= {min_n} steps "
            "to satisfy the no-arbitrage condition d < exp((r - q)Δt) < u. "
            "Increase steps, raise volatility σ, or reduce |r - q|."
        ),
        "err_too_many_steps": (
            "The current parameter combination requires at least N >= {min_n} steps for 0 < p < 1, "
            "which exceeds the interactive step cap ({cap}). Raise volatility σ or narrow |r - q|."
        ),
        "sec1_header": "1. Cox-Ross-Rubinstein Pricing Snapshot & Lattice Parameters",
        "metric_selected": "Selected Tree Price (N={n})",
        "metric_eu_tree": "European Tree (N={n})",
        "metric_am_tree": "American Tree (N={n})",
        "metric_bs": "Black-Scholes (European)",
        "metric_eep": "Early-Exercise Premium",
        "metric_p": "Risk-Neutral Prob (p)",
        "lattice_params_caption": (
            "CRR Parameters at N = {n}: Δt = {dt:.4f} yr | Up u = {u:.5f} | Down d = {d:.5f} | "
            "Risk-Neutral p = {p:.5f} | Step Discount = {disc:.5f}"
        ),
        "greeks_expander": "Compare Tree-Estimated Greeks vs. Analytical Black-Scholes Greeks",
        "greeks_note": (
            "Tree Greeks are estimated directly from lattice nodes at steps 0, 1, and 2 (when N >= 2). "
            "For American options, tree Greeks incorporate early-exercise behavior, whereas Black-Scholes Greeks are European."
        ),
        "sec2_header": "2. Interactive Binomial Tree Visualization (Small Step Counts)",
        "tree_caption_am": (
            "Each node shows stock price S (top) and option value V (bottom). "
            "Amber nodes marked *EX* indicate where immediate early exercise beats holding the option "
            "({count} early-exercise node(s) detected in this {n}-step tree)."
        ),
        "tree_caption_eu": (
            "Each node shows stock price S (top) and European option value V (bottom). "
            "Switch to American Put (or a dividend-paying American Call) to see highlighted early-exercise nodes."
        ),
        "path_summary_title": "Seed-Fixed Simulated Lattice Path Summary (NumPy seed=42)",
        "path_col_id": "Path",
        "path_col_seq": "Move Sequence",
        "path_col_st": "Terminal Stock S_N",
        "path_col_payoff": "Terminal Payoff",
        "path_col_pv": "Discounted Payoff",
        "node_table_expander": "Inspect Full Node-by-Node Lattice Table",
        "col_step": "Step i",
        "col_node": "Up Moves j",
        "col_stock": "Stock S(i,j)",
        "col_intr": "Intrinsic",
        "col_cont": "Continuation",
        "col_val": "Node Value V",
        "col_ex": "Early Exercise?",
        "yes_ex": "YES (*EX*)",
        "no_ex": "No",
        "sec3_header": "3. Convergence Toward Black-Scholes vs. Number of Steps (N)",
        "conv_explain": (
            "As the step count $N$ increases, the discrete CRR European price converges to the continuous-time "
            "Black-Scholes price at rate $O(1/N)$. Notice the classic **even-odd sawtooth oscillation** caused by "
            "how the terminal stock price grid shifts relative to the strike $K$ as $N$ alternates between even and odd."
        ),
        "conv_skipped_note": (
            "Note: Step counts below N = {min_n} were skipped because CRR requires N >= {min_n} "
            "for 0 < p < 1 under your current parameters."
        ),
        "conv_empty_warn": "No valid step counts exist up to max N = {max_n}. Increase the Convergence Chart Max Steps slider.",
        "sec4_header": "4. Verification Panel — Reference Values & Error Checks",
        "verif_intro": (
            "This panel continuously verifies three mathematical pillars of binomial option pricing: "
            "(1) convergence of the European CRR tree to Black-Scholes at large N, "
            "(2) non-negativity of the American put early-exercise premium, and "
            "(3) exact put-call parity on the recombining binomial tree."
        ),
        "badge_pass": "PASS",
        "badge_fail": "CHECK / FAIL",
        "badge_na": "N/A",
        "verif_metric": "Verification Check",
        "verif_ref": "Reference / Bound",
        "verif_computed": "Computed Value",
        "verif_error": "Error / Margin",
        "verif_status": "Status",
        "check1_title": "Check 1 — European Tree Price vs. Black-Scholes at Large N (N = {n_large})",
        "check1_desc": (
            "At large N, CRR European Call and Put prices should closely match exact analytical Black-Scholes prices. "
            "Averaging N and N+1 cancels the primary odd-even oscillation for even tighter accuracy."
        ),
        "lbl_c1_call": "European Call (CRR N={n} vs. BS)",
        "lbl_c1_put": "European Put (CRR N={n} vs. BS)",
        "lbl_c1_avg": "Even-Odd Average Call (N={n}, {n1} vs. BS)",
        "lbl_c1_curr": "Current Small Tree European {otype} (N={n} vs. BS)",
        "check2_title": "Check 2 — American Put Early-Exercise Premium >= 0",
        "check2_desc": (
            "Because an American option grants all rights of a European option plus early exercise, "
            "the early-exercise premium (V_American - V_European) must always be non-negative."
        ),
        "lbl_c2_small": "American Put Premium (Current Params, N={n})",
        "lbl_c2_large": "American Put Premium (Current Params, N={n})",
        "lbl_c2_bench": "Textbook Benchmark Put Premium (S=K=100, T=1, r=5%, σ=20%, N=500)",
        "check3_title": "Check 3 — Put-Call Parity on the Binomial Tree",
        "check3_desc": (
            "For European options on a recombining CRR tree, C_tree - P_tree = S·exp(-qT) - K·exp(-rT) "
            "holds identically at EVERY valid step count N (up to floating-point rounding). "
            "When r >= 0 and q >= 0, American options obey the no-arbitrage inequality S·exp(-qT) - K <= C_Am - P_Am <= S - K·exp(-rT)."
        ),
        "lbl_c3_small": "European Tree Put-Call Parity (N={n})",
        "lbl_c3_large": "European Tree Put-Call Parity (N={n})",
        "lbl_c3_bs": "Black-Scholes Put-Call Parity (Exact)",
        "lbl_c3_am_ineq": "American Tree Put-Call Inequality (N={n})",
        "am_inside": "Inside bounds",
        "am_outside": "Violated",
        "am_neg_r": "Requires r >= 0",
        "cjk_font_fallback_note": "Note: Plot axes use English/symbolic labels because no CJK font was detected on this system.",
    },
    "zh": {
        "page_title": "#06 · 二叉树期权定价",
        "title": "#06 · 二叉树期权定价",
        "subtitle": (
            "基于 Cox-Ross-Rubinstein (CRR) 二叉树为欧式与美式期权定价，小步数下直观可视化节点与提前行权边界，"
            "追踪价格随步数向 Black-Scholes 收敛的过程，并实时检验三大理论性质。"
        ),
        "lang_label": "Language / 语言",
        "intro_expander": "通俗导读：二叉树是如何给期权定价的？",
        "intro_body": (
            "**二叉树模型（Binomial Tree）**将到期时间 $T$ 切分为 $N$ 个小时间步 $\\Delta t = T/N$。"
            "在每一步中，标的股价要么按比例 $u = e^{\\sigma\\sqrt{\\Delta t}}$ **上涨**，要么按 $d = 1/u$ **下跌**。"
            "由于“先涨后跌”与“先跌后涨”回到相同股价，网格会整齐地**重组（Recombine）**，第 $N$ 步共有 $N+1$ 个节点。\n\n"
            "期权价格通过**从到期日向后倒推（Backward Induction）**计算：\n"
            "1. 在到期日，期权收益已知：看涨期权为 $\\max(S_T - K, 0)$，看跌期权为 $\\max(K - S_T, 0)$。\n"
            "2. 在任意更早节点，**继续持有价值（Continuation Value）**等于下一步上涨与下跌价值的贴现风险中性期望："
            "$V_{\\text{cont}} = e^{-r\\Delta t}[p V_{\\text{up}} + (1 - p) V_{\\text{down}}]$。\n"
            "3. **欧式期权**只能在到期日行权，因此 $V = V_{\\text{cont}}$；"
            "**美式期权**允许在任意节点提前行权，因此 $V = \\max(V_{\\text{cont}}, \\text{立即行权内在价值})$。"
        ),
        "sidebar_header": "期权参数与二叉树设置",
        "presets_label": "一键载入典型情景",
        "preset_am_put": "平值美式看跌",
        "preset_eu_call": "平值欧式看涨",
        "preset_div_call": "分红美式看涨 (q=4%)",
        "option_type": "期权类型",
        "call": "看涨期权 (Call)",
        "put": "看跌期权 (Put)",
        "exercise_style": "行权方式",
        "european": "欧式 (European)",
        "american": "美式 (American)",
        "spot": "标的现价 (S)",
        "strike": "行权价 (K)",
        "maturity": "到期时间 T（年）",
        "rate": "无风险利率 r (%)",
        "div_yield": "连续股息率 q (%)",
        "vol": "波动率 σ (%)",
        "tree_steps": "树状图步数 (N_tree)",
        "conv_max_n": "收敛图最大步数",
        "large_n": "验证面板大步数 N",
        "path_overlay_toggle": "叠加固定种子随机路径 (seed=42)",
        "path_count_label": "模拟随机路径条数 (seed=42)",
        "err_positive_params": "标的现价 (S)、行权价 (K)、到期时间 (T) 和波动率 (σ) 必须全部大于 0。",
        "err_no_arb": (
            "在 N = {n} 时，CRR 风险中性概率 p = {p:.4f} 超出 (0, 1) 区间。"
            "在当前的 r、q、σ、T 下，二叉树至少需要 N >= {min_n} 步才能满足无套利条件 d < exp((r - q)Δt) < u。"
            "请增加步数、提高波动率 σ，或减小 |r - q|。"
        ),
        "err_too_many_steps": (
            "当前参数组合至少需要 N >= {min_n} 步才能满足 0 < p < 1，已超过交互式步数上限（{cap}）。"
            "请提高波动率 σ 或缩小 |r - q|。"
        ),
        "sec1_header": "1. CRR 二叉树定价结果与网格参数",
        "metric_selected": "当前所选树价格 (N={n})",
        "metric_eu_tree": "欧式二叉树 (N={n})",
        "metric_am_tree": "美式二叉树 (N={n})",
        "metric_bs": "Black-Scholes (欧式)",
        "metric_eep": "提前行权溢价",
        "metric_p": "风险中性概率 (p)",
        "lattice_params_caption": (
            "N = {n} 时的 CRR 参数：Δt = {dt:.4f} 年 | 上涨因子 u = {u:.5f} | 下跌因子 d = {d:.5f} | "
            "风险中性概率 p = {p:.5f} | 单步贴现因子 = {disc:.5f}"
        ),
        "greeks_expander": "对比二叉树估算希腊字母 vs. Black-Scholes 解析希腊字母",
        "greeks_note": (
            "二叉树希腊字母直接由第 0、1、2 步节点估算（需 N >= 2）。"
            "美式期权的树估算值包含提前行权影响，而 Black-Scholes 希腊字母对应欧式期权。"
        ),
        "sec2_header": "2. 小步数二叉树结构可视化",
        "tree_caption_am": (
            "每个节点上方为标的股价 S，下方为期权价值 V。"
            "标注 *EX* 的琥珀色节点表示“立即提前行权”优于继续持有（当前 {n} 步树中共检测到 {count} 个提前行权节点）。"
        ),
        "tree_caption_eu": (
            "每个节点上方为标的股价 S，下方为欧式期权价值 V。"
            "切换到美式看跌期权（或带股息的美式看涨期权）即可观察高亮显示的提前行权节点。"
        ),
        "path_summary_title": "固定种子风险中性随机路径明细（NumPy seed=42）",
        "path_col_id": "路径",
        "path_col_seq": "涨跌序列",
        "path_col_st": "到期股价 S_N",
        "path_col_payoff": "到期收益",
        "path_col_pv": "贴现现值",
        "node_table_expander": "展开查看全部节点数值明细表",
        "col_step": "时间步 i",
        "col_node": "上涨次数 j",
        "col_stock": "股价 S(i,j)",
        "col_intr": "内在价值",
        "col_cont": "继续持有价值",
        "col_val": "节点价值 V",
        "col_ex": "是否提前行权",
        "yes_ex": "是 (*EX*)",
        "no_ex": "否",
        "sec3_header": "3. 二叉树价格随步数 N 向 Black-Scholes 的收敛曲线",
        "conv_explain": (
            "随着步数 $N$ 增加，离散 CRR 欧式期权价格以 $O(1/N)$ 的速度收敛到连续时间的 Black-Scholes 理论价。"
            "图中可见经典的**奇偶锯齿振荡（Even-Odd Sawtooth）**现象，这是由于到期节点股价网格随 $N$ 奇偶交替相对行权价 $K$ 左右移动所致。"
        ),
        "conv_skipped_note": (
            "提示：由于当前参数下 CRR 需要 N >= {min_n} 才能满足 0 < p < 1，低于 {min_n} 的步数已自动跳过。"
        ),
        "conv_empty_warn": "在最大步数 N = {max_n} 以内没有满足无套利条件的有效步数，请调大收敛图最大步数滑块。",
        "sec4_header": "4. 数值验证面板 — 参考值与误差校验",
        "verif_intro": (
            "本面板实时检验二叉树定价的三项核心理论性质：(1) 大步数 N 下欧式二叉树价格与 Black-Scholes 的收敛误差；"
            "(2) 美式看跌期权的提前行权溢价非负（>= 0）；(3) 二叉树上的看涨-看跌平价关系（Put-Call Parity）。"
        ),
        "badge_pass": "通过 PASS",
        "badge_fail": "异常 / 未通过",
        "badge_na": "不适用",
        "verif_metric": "校验项 / 指标",
        "verif_ref": "参考值 / 理论边界",
        "verif_computed": "计算结果",
        "verif_error": "误差 / 余量",
        "verif_status": "状态",
        "check1_title": "校验 1 — 大步数欧式二叉树 vs. Black-Scholes（N = {n_large}）",
        "check1_desc": (
            "在较大步数 N 下，欧式 CRR 看涨与看跌期权价格应高度贴近 Black-Scholes 解析解。"
            "将相邻奇偶步数 (N 与 N+1) 取平均可有效抵消锯齿振荡，进一步大幅缩小误差。"
        ),
        "lbl_c1_call": "欧式看涨（CRR N={n} vs. BS）",
        "lbl_c1_put": "欧式看跌（CRR N={n} vs. BS）",
        "lbl_c1_avg": "奇偶平均看涨（N={n}, {n1} vs. BS）",
        "lbl_c1_curr": "当前小步数欧式{otype}（N={n} vs. BS）",
        "check2_title": "校验 2 — 美式看跌期权提前行权溢价 >= 0",
        "check2_desc": (
            "美式期权包含欧式期权的全部权利并额外拥有提前行权选择权，因此提前行权溢价（V_美式 - V_欧式）必然非负。"
        ),
        "lbl_c2_small": "美式看跌提前行权溢价（当前参数，N={n}）",
        "lbl_c2_large": "美式看跌提前行权溢价（当前参数，N={n}）",
        "lbl_c2_bench": "标准算例看跌溢价（S=K=100, T=1, r=5%, σ=20%, N=500）",
        "check3_title": "校验 3 — 二叉树上的看涨-看跌平价检验（Put-Call Parity）",
        "check3_desc": (
            "在重组 CRR 二叉树上，欧式看涨与看跌期权在**任意有效步数 N** 下均精确满足 C_tree - P_tree = S·exp(-qT) - K·exp(-rT)（仅存在浮点舍入误差）。"
            "当 r >= 0 且 q >= 0 时，美式期权满足无套利不等式：S·exp(-qT) - K <= C_美式 - P_美式 <= S - K·exp(-rT)。"
        ),
        "lbl_c3_small": "欧式二叉树平价检验（N={n}）",
        "lbl_c3_large": "欧式二叉树平价检验（N={n}）",
        "lbl_c3_bs": "Black-Scholes 精确平价检验",
        "lbl_c3_am_ineq": "美式二叉树平价不等式检验（N={n}）",
        "am_inside": "满足不等式",
        "am_outside": "超出边界",
        "am_neg_r": "需满足 r >= 0",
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


def plot_binomial_tree(tree_data, exercise_style, option_type, use_zh_labels, sim_paths=None):
    """Render a clean recombining CRR binomial tree diagram for small N."""
    N = tree_data["N"]
    stock = tree_data["stock"]
    values = tree_data["values"]
    early_ex = tree_data["early_ex"]
    u = tree_data["params"]["u"]
    d = tree_data["params"]["d"]

    fig_w = max(8.5, 1.55 * (N + 1.5))
    fig_h = max(4.6, 0.92 * (N + 2.2))
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=120)

    def node_xy(i, j):
        return float(i), float(2 * j - i)

    # Draw lattice edges
    for i in range(N):
        for j in range(i + 1):
            x0, y0 = node_xy(i, j)
            x_u, y_u = node_xy(i + 1, j + 1)
            x_d, y_d = node_xy(i + 1, j)
            ax.plot([x0, x_u], [y0, y_u], color="#CBD5E1", linewidth=1.4, zorder=1)
            ax.plot([x0, x_d], [y0, y_d], color="#CBD5E1", linewidth=1.4, zorder=1)

    # Annotate u and d factors on first step
    if N >= 1:
        ax.text(
            0.46,
            0.58,
            f"u={u:.3f}",
            fontsize=8.5,
            color="#2563EB",
            ha="center",
            va="bottom",
            fontweight="bold",
        )
        ax.text(
            0.46,
            -0.58,
            f"d={d:.3f}",
            fontsize=8.5,
            color="#64748B",
            ha="center",
            va="top",
            fontweight="bold",
        )

    # Overlay seed-fixed simulated random paths if requested
    path_colors = ["#059669", "#EC4899", "#0EA5E9", "#8B5CF6", "#F97316"]
    if sim_paths:
        for idx, path in enumerate(sim_paths):
            color = path_colors[idx % len(path_colors)]
            xs = [node_xy(i, j)[0] for i, j in path["coords"]]
            ys = [node_xy(i, j)[1] for i, j in path["coords"]]
            offset = (idx - 0.5 * (len(sim_paths) - 1)) * 0.06
            ys_shifted = [y + offset for y in ys]
            ax.plot(
                xs,
                ys_shifted,
                color=color,
                linewidth=2.8,
                linestyle="--",
                alpha=0.88,
                zorder=2,
                label=(
                    f"路径 {idx + 1}: {path['moves']}"
                    if use_zh_labels
                    else f"Path {idx + 1}: {path['moves']}"
                ),
            )

    if N <= 4:
        font_sz = 8.6
    elif N <= 6:
        font_sz = 7.4
    else:
        font_sz = 6.4

    # Draw node boxes
    for i in range(N + 1):
        for j in range(i + 1):
            x, y = node_xy(i, j)
            s_val = stock[i][j]
            v_val = values[i][j]
            is_ex = early_ex[i][j]

            if is_ex:
                face = "#FEF3C7"
                edge = "#D97706"
                txt_color = "#92400E"
                label = f"S={s_val:.2f}\nV={v_val:.2f} *EX*"
            elif i == N:
                face = "#EEF2FF"
                edge = "#4F46E5"
                txt_color = "#1E1B4B"
                label = f"S={s_val:.2f}\nV={v_val:.2f}"
            else:
                face = "#F8FAFC"
                edge = "#475569"
                txt_color = "#0F172A"
                label = f"S={s_val:.2f}\nV={v_val:.2f}"

            ax.text(
                x,
                y,
                label,
                ha="center",
                va="center",
                fontsize=font_sz,
                color=txt_color,
                fontweight="bold" if (is_ex or i == 0) else "normal",
                bbox=dict(
                    boxstyle="round,pad=0.30",
                    facecolor=face,
                    edgecolor=edge,
                    linewidth=1.7 if (is_ex or i == 0) else 1.0,
                ),
                zorder=3,
            )

    ax.scatter(
        [],
        [],
        marker="s",
        s=70,
        facecolor="#F8FAFC",
        edgecolor="#475569",
        label=("继续持有节点" if use_zh_labels else "Hold / Continuation Node"),
    )
    ax.scatter(
        [],
        [],
        marker="s",
        s=70,
        facecolor="#EEF2FF",
        edgecolor="#4F46E5",
        label=("到期节点" if use_zh_labels else "Maturity Payoff Node"),
    )
    if exercise_style == "american":
        ax.scatter(
            [],
            [],
            marker="s",
            s=70,
            facecolor="#FEF3C7",
            edgecolor="#D97706",
            label=("提前行权节点 (*EX*)" if use_zh_labels else "Early Exercise Node (*EX*)"),
        )

    style_txt = (
        ("美式" if exercise_style == "american" else "欧式")
        + ("看涨" if option_type == "call" else "看跌")
        if use_zh_labels
        else f"{exercise_style.capitalize()} {option_type.capitalize()}"
    )
    ax.set_title(
        f"CRR 二叉树网格（{style_txt}，N = {N}）"
        if use_zh_labels
        else f"CRR Binomial Lattice ({style_txt}, N = {N})",
        fontsize=12,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("时间步 i" if use_zh_labels else "Time Step (i)")
    ax.set_xticks(range(N + 1))
    ax.set_yticks([])
    ax.set_xlim(-0.55, N + 0.65)
    ax.set_ylim(-N - 0.95, N + 0.95)
    for spine in ["top", "right", "left"]:
        ax.spines[spine].set_visible(False)
    ax.legend(loc="upper left", frameon=True, fontsize=8.5, ncol=2 if sim_paths else 1)
    fig.tight_layout()
    return fig


def plot_convergence(conv_data, option_type, use_zh_labels):
    """Plot CRR price convergence toward Black-Scholes and log-log O(1/N) error decay."""
    steps = np.array(conv_data["steps"], dtype=np.float64)
    eu_prices = np.array(conv_data["eu_prices"], dtype=np.float64)
    am_prices = np.array(conv_data["am_prices"], dtype=np.float64)
    eu_errors = np.maximum(np.array(conv_data["eu_errors"], dtype=np.float64), 1e-14)
    bs_ref = conv_data["bs_ref"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.2), dpi=120)

    # Left subplot: Price vs N
    ax1.plot(
        steps,
        eu_prices,
        "o-",
        color="#2563EB",
        linewidth=1.8,
        markersize=3.2,
        label=("欧式 CRR 二叉树" if use_zh_labels else "European CRR Tree"),
    )
    ax1.plot(
        steps,
        am_prices,
        "s--",
        color="#7C3AED",
        linewidth=1.7,
        markersize=2.8,
        alpha=0.88,
        label=("美式 CRR 二叉树" if use_zh_labels else "American CRR Tree"),
    )
    ax1.axhline(
        bs_ref,
        color="#DC2626",
        linestyle="-.",
        linewidth=1.8,
        label=f"Black-Scholes = {bs_ref:.4f}",
    )

    otype_label = (
        ("看涨期权" if option_type == "call" else "看跌期权")
        if use_zh_labels
        else option_type.capitalize()
    )
    ax1.set_title(
        f"二叉树价格收敛图（{otype_label}）"
        if use_zh_labels
        else f"Tree Price Convergence ({otype_label})",
        fontsize=11,
        fontweight="bold",
    )
    ax1.set_xlabel("步数 N" if use_zh_labels else "Number of Steps (N)")
    ax1.set_ylabel("期权价格" if use_zh_labels else "Option Price")
    ax1.grid(True, linestyle=":", alpha=0.55)
    ax1.legend(frameon=True, fontsize=8.5)

    # Right subplot: Log-Log error vs N with O(1/N) slope guide
    ax2.loglog(
        steps,
        eu_errors,
        "o-",
        color="#2563EB",
        linewidth=1.6,
        markersize=3.5,
        label=("|欧式 CRR - BS|" if use_zh_labels else "|European CRR - BS|"),
    )
    if len(steps) >= 2:
        mid_idx = len(steps) // 2
        anchor_c = float(eu_errors[mid_idx] * steps[mid_idx])
        if anchor_c > 0.0:
            guide = anchor_c / steps
            ax2.loglog(
                steps,
                guide,
                "--",
                color="#6B7280",
                linewidth=1.5,
                label=("O(1/N) 参考斜率" if use_zh_labels else "O(1/N) Reference Slope"),
            )

    ax2.set_title(
        "欧式定价绝对误差（双对数坐标）"
        if use_zh_labels
        else "European Pricing Error (Log-Log Scale)",
        fontsize=11,
        fontweight="bold",
    )
    ax2.set_xlabel("步数 N（对数）" if use_zh_labels else "Number of Steps N (log)")
    ax2.set_ylabel("|CRR_Eu(N) - BS|")
    ax2.grid(True, which="both", linestyle=":", alpha=0.55)
    ax2.legend(frameon=True, fontsize=8.5)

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

def init_session_state():
    """Initialize widget defaults for a clean first-load experience."""
    defaults = {
        "lang": "en",
        "inp_option_type": "put",
        "inp_style": "american",
        "inp_S": 100.0,
        "inp_K": 100.0,
        "inp_T": 1.0,
        "inp_r_pct": 5.0,
        "inp_q_pct": 0.0,
        "inp_sigma_pct": 20.0,
        "inp_n_tree": 4,
        "inp_conv_max_n": 150,
        "inp_large_n": 500,
        "inp_show_paths": False,
        "inp_num_paths": 2,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def cb_preset_am_put():
    st.session_state["inp_option_type"] = "put"
    st.session_state["inp_style"] = "american"
    st.session_state["inp_S"] = 100.0
    st.session_state["inp_K"] = 100.0
    st.session_state["inp_T"] = 1.0
    st.session_state["inp_r_pct"] = 5.0
    st.session_state["inp_q_pct"] = 0.0
    st.session_state["inp_sigma_pct"] = 20.0
    st.session_state["inp_n_tree"] = 4


def cb_preset_eu_call():
    st.session_state["inp_option_type"] = "call"
    st.session_state["inp_style"] = "european"
    st.session_state["inp_S"] = 100.0
    st.session_state["inp_K"] = 100.0
    st.session_state["inp_T"] = 1.0
    st.session_state["inp_r_pct"] = 5.0
    st.session_state["inp_q_pct"] = 0.0
    st.session_state["inp_sigma_pct"] = 20.0
    st.session_state["inp_n_tree"] = 4


def cb_preset_div_call():
    st.session_state["inp_option_type"] = "call"
    st.session_state["inp_style"] = "american"
    st.session_state["inp_S"] = 100.0
    st.session_state["inp_K"] = 95.0
    st.session_state["inp_T"] = 1.0
    st.session_state["inp_r_pct"] = 3.0
    st.session_state["inp_q_pct"] = 4.0
    st.session_state["inp_sigma_pct"] = 20.0
    st.session_state["inp_n_tree"] = 4


# =============================================================================
# 6. Main Streamlit Application
# =============================================================================

def main():
    st.set_page_config(
        page_title="#06 · Binomial Tree",
        page_icon="🌳",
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
        st.button(t["preset_am_put"], on_click=cb_preset_am_put)
        st.button(t["preset_eu_call"], on_click=cb_preset_eu_call)
        st.button(t["preset_div_call"], on_click=cb_preset_div_call)

        st.divider()

        st.selectbox(
            t["option_type"],
            options=["call", "put"],
            format_func=lambda x: t["call"] if x == "call" else t["put"],
            key="inp_option_type",
        )
        st.selectbox(
            t["exercise_style"],
            options=["european", "american"],
            format_func=lambda x: t["european"] if x == "european" else t["american"],
            key="inp_style",
        )
        st.number_input(
            t["spot"],
            min_value=0.01,
            max_value=100000.0,
            step=1.0,
            format="%.2f",
            key="inp_S",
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
            min_value=0.01,
            max_value=30.0,
            step=0.05,
            format="%.4f",
            key="inp_T",
        )
        st.number_input(
            t["rate"],
            min_value=-10.0,
            max_value=40.0,
            step=0.25,
            format="%.2f",
            key="inp_r_pct",
        )
        st.number_input(
            t["div_yield"],
            min_value=0.0,
            max_value=30.0,
            step=0.25,
            format="%.2f",
            key="inp_q_pct",
        )
        st.number_input(
            t["vol"],
            min_value=0.5,
            max_value=300.0,
            step=1.0,
            format="%.2f",
            key="inp_sigma_pct",
        )

        st.divider()
        st.slider(t["tree_steps"], min_value=1, max_value=8, step=1, key="inp_n_tree")
        st.slider(t["conv_max_n"], min_value=30, max_value=300, step=10, key="inp_conv_max_n")
        st.select_slider(
            t["large_n"],
            options=[200, 300, 500, 800, 1000],
            key="inp_large_n",
        )

        st.divider()
        st.checkbox(t["path_overlay_toggle"], key="inp_show_paths")
        if st.session_state["inp_show_paths"]:
            st.slider(t["path_count_label"], min_value=1, max_value=5, step=1, key="inp_num_paths")

    # Read sanitized inputs
    option_type = st.session_state["inp_option_type"]
    exercise_style = st.session_state["inp_style"]
    S = float(st.session_state["inp_S"])
    K = float(st.session_state["inp_K"])
    T = float(st.session_state["inp_T"])
    r = float(st.session_state["inp_r_pct"]) / 100.0
    q = float(st.session_state["inp_q_pct"]) / 100.0
    sigma = float(st.session_state["inp_sigma_pct"]) / 100.0
    n_tree = int(st.session_state["inp_n_tree"])
    conv_max_n = int(st.session_state["inp_conv_max_n"])
    large_n = int(st.session_state["inp_large_n"])
    show_paths = bool(st.session_state["inp_show_paths"])
    num_paths = int(st.session_state["inp_num_paths"])

    # -------------------------------------------------------------------------
    # Input Validation
    # -------------------------------------------------------------------------
    if S <= 0.0 or K <= 0.0 or T <= 0.0 or sigma <= 0.0:
        st.error(t["err_positive_params"])
        return

    min_valid_n = crr_min_valid_steps(T, r, q, sigma)
    if min_valid_n > MAX_SAFE_STEPS:
        st.error(t["err_too_many_steps"].format(min_n=min_valid_n, cap=MAX_SAFE_STEPS))
        return

    small_params = crr_parameters(T, r, sigma, n_tree, q=q)
    if not small_params["valid"]:
        st.error(
            t["err_no_arb"].format(
                p=small_params["p"], n=n_tree, min_n=min_valid_n
            )
        )
        return

    large_n_eff = max(large_n, min_valid_n)

    # -------------------------------------------------------------------------
    # Section 1: Pricing Snapshot & CRR Lattice Parameters
    # -------------------------------------------------------------------------
    st.header(t["sec1_header"])

    eu_small = crr_price(
        S, K, T, r, sigma, n_tree, option_type=option_type, exercise_style="european", q=q
    )
    am_small = crr_price(
        S, K, T, r, sigma, n_tree, option_type=option_type, exercise_style="american", q=q
    )
    sel_small = am_small if exercise_style == "american" else eu_small
    bs_val = bs_price(S, K, T, r, sigma, option_type=option_type, q=q)
    eep_small = am_small["price"] - eu_small["price"]

    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric(t["metric_selected"].format(n=n_tree), f"{sel_small['price']:.4f}")
    c2.metric(t["metric_eu_tree"].format(n=n_tree), f"{eu_small['price']:.4f}")
    c3.metric(t["metric_am_tree"].format(n=n_tree), f"{am_small['price']:.4f}")
    c4.metric(t["metric_bs"], f"{bs_val:.4f}")
    c5.metric(t["metric_eep"], f"{eep_small:.4f}")
    c6.metric(t["metric_p"], f"{small_params['p']:.4f}")

    st.caption(
        t["lattice_params_caption"].format(
            n=n_tree,
            dt=small_params["dt"],
            u=small_params["u"],
            d=small_params["d"],
            p=small_params["p"],
            disc=small_params["disc"],
        )
    )

    with st.expander(t["greeks_expander"], expanded=False):
        sel_large = crr_price(
            S, K, T, r, sigma, large_n_eff, option_type=option_type, exercise_style=exercise_style, q=q
        )
        bs_g = bs_greeks(S, K, T, r, sigma, option_type=option_type, q=q)

        def fmt_opt(val):
            return f"{val:.6f}" if val is not None else "—"

        render_markdown_table(
            [
                "Greek",
                f"CRR Tree (N={n_tree})",
                f"CRR Tree (N={large_n_eff})",
                "Black-Scholes (European)",
            ],
            [
                [
                    "Delta (Δ)",
                    fmt_opt(sel_small["greeks"]["delta"]),
                    fmt_opt(sel_large["greeks"]["delta"]),
                    f"{bs_g['delta']:.6f}",
                ],
                [
                    "Gamma (Γ)",
                    fmt_opt(sel_small["greeks"]["gamma"]),
                    fmt_opt(sel_large["greeks"]["gamma"]),
                    f"{bs_g['gamma']:.6f}",
                ],
                [
                    "Theta (Θ / yr)",
                    fmt_opt(sel_small["greeks"]["theta"]),
                    fmt_opt(sel_large["greeks"]["theta"]),
                    f"{bs_g['theta']:.6f}",
                ],
            ],
            alignments=["left", "right", "right", "right"],
        )
        st.caption(t["greeks_note"])

    st.divider()

    # -------------------------------------------------------------------------
    # Section 2: Small-Step Tree Visualization
    # -------------------------------------------------------------------------
    st.header(t["sec2_header"])

    full_tree = build_full_crr_tree(
        S, K, T, r, sigma, n_tree, option_type=option_type, exercise_style=exercise_style, q=q
    )
    sim_paths = (
        simulate_seed_fixed_paths(full_tree, num_paths=num_paths, seed=SIMULATION_SEED)
        if show_paths
        else None
    )

    if exercise_style == "american":
        st.caption(
            t["tree_caption_am"].format(count=full_tree["early_ex_count"], n=n_tree)
        )
    else:
        st.caption(t["tree_caption_eu"])

    fig_tree = plot_binomial_tree(
        full_tree, exercise_style, option_type, use_zh_plot, sim_paths=sim_paths
    )
    st.pyplot(fig_tree)
    plt.close(fig_tree)

    if sim_paths:
        st.markdown(f"**{t['path_summary_title']}**")
        path_rows = [
            [
                idx + 1,
                f"`{p_item['moves']}`",
                f"{p_item['terminal_s']:.4f}",
                f"{p_item['terminal_payoff']:.4f}",
                f"{p_item['discounted_payoff']:.4f}",
            ]
            for idx, p_item in enumerate(sim_paths)
        ]
        render_markdown_table(
            [
                t["path_col_id"],
                t["path_col_seq"],
                t["path_col_st"],
                t["path_col_payoff"],
                t["path_col_pv"],
            ],
            path_rows,
            alignments=["right", "center", "right", "right", "right"],
        )

    with st.expander(t["node_table_expander"], expanded=False):
        node_rows = []
        for i in range(n_tree + 1):
            for j in range(i, -1, -1):
                cont_val = full_tree["continuation"][i][j]
                cont_str = f"{cont_val:.4f}" if cont_val is not None else "—"
                ex_str = t["yes_ex"] if full_tree["early_ex"][i][j] else t["no_ex"]
                node_rows.append(
                    [
                        i,
                        j,
                        f"{full_tree['stock'][i][j]:.4f}",
                        f"{full_tree['intrinsic'][i][j]:.4f}",
                        cont_str,
                        f"{full_tree['values'][i][j]:.4f}",
                        ex_str,
                    ]
                )
        render_markdown_table(
            [
                t["col_step"],
                t["col_node"],
                t["col_stock"],
                t["col_intr"],
                t["col_cont"],
                t["col_val"],
                t["col_ex"],
            ],
            node_rows,
            alignments=["right", "right", "right", "right", "right", "right", "center"],
        )

    st.divider()

    # -------------------------------------------------------------------------
    # Section 3: Convergence Chart Toward Black-Scholes
    # -------------------------------------------------------------------------
    st.header(t["sec3_header"])
    st.markdown(t["conv_explain"])

    conv_data = compute_convergence_series(S, K, T, r, sigma, option_type, q, conv_max_n)
    if conv_data["min_valid_n"] > 1:
        st.info(t["conv_skipped_note"].format(min_n=conv_data["min_valid_n"]))

    if not conv_data["steps"]:
        st.warning(t["conv_empty_warn"].format(max_n=conv_max_n))
    else:
        fig_conv = plot_convergence(conv_data, option_type, use_zh_plot)
        st.pyplot(fig_conv)
        plt.close(fig_conv)

    if lang == "zh" and not use_zh_plot:
        st.caption(t["cjk_font_fallback_note"])

    st.divider()

    # -------------------------------------------------------------------------
    # Section 4: Verification Panel (Reference Values & Error Checks)
    # -------------------------------------------------------------------------
    st.header(t["sec4_header"])
    st.markdown(t["verif_intro"])

    # Round 4 uniform summary panel: slot reserved at the top of this section,
    # filled at the end once every detailed check below has been computed.
    verification_panel_slot = st.empty()

    # --- Check 1: European tree price vs Black-Scholes at large N ---
    st.subheader(t["check1_title"].format(n_large=large_n_eff))
    st.caption(t["check1_desc"])

    bs_call_ref = bs_price(S, K, T, r, sigma, option_type="call", q=q)
    bs_put_ref = bs_price(S, K, T, r, sigma, option_type="put", q=q)

    crr_eu_call_large = crr_price(
        S, K, T, r, sigma, large_n_eff, option_type="call", exercise_style="european", q=q
    )["price"]
    crr_eu_put_large = crr_price(
        S, K, T, r, sigma, large_n_eff, option_type="put", exercise_style="european", q=q
    )["price"]
    crr_eu_call_large_p1 = crr_price(
        S, K, T, r, sigma, large_n_eff + 1, option_type="call", exercise_style="european", q=q
    )["price"]
    crr_eu_call_avg = 0.5 * (crr_eu_call_large + crr_eu_call_large_p1)

    err_call_large = abs(crr_eu_call_large - bs_call_ref)
    err_put_large = abs(crr_eu_put_large - bs_put_ref)
    err_call_avg = abs(crr_eu_call_avg - bs_call_ref)
    err_small_curr = abs(eu_small["price"] - bs_val)

    scale = max(S, K, 1.0)
    tol_large = max(0.02, 0.25 * scale / large_n_eff)
    tol_avg = max(0.005, 0.05 * scale / large_n_eff)

    otype_txt = (
        ("看涨" if option_type == "call" else "看跌")
        if lang == "zh"
        else option_type.capitalize()
    )

    c1_rows = [
        [
            t["lbl_c1_call"].format(n=large_n_eff),
            f"{bs_call_ref:.6f}",
            f"{crr_eu_call_large:.6f}",
            f"{err_call_large:.6f} ({err_call_large / max(bs_call_ref, 1e-8) * 100.0:.3f}%)",
            t["badge_pass"] if err_call_large <= tol_large else t["badge_fail"],
        ],
        [
            t["lbl_c1_put"].format(n=large_n_eff),
            f"{bs_put_ref:.6f}",
            f"{crr_eu_put_large:.6f}",
            f"{err_put_large:.6f} ({err_put_large / max(bs_put_ref, 1e-8) * 100.0:.3f}%)",
            t["badge_pass"] if err_put_large <= tol_large else t["badge_fail"],
        ],
        [
            t["lbl_c1_avg"].format(n=large_n_eff, n1=large_n_eff + 1),
            f"{bs_call_ref:.6f}",
            f"{crr_eu_call_avg:.6f}",
            f"{err_call_avg:.6f}",
            t["badge_pass"] if err_call_avg <= tol_avg else t["badge_fail"],
        ],
        [
            t["lbl_c1_curr"].format(otype=otype_txt, n=n_tree),
            f"{bs_val:.6f}",
            f"{eu_small['price']:.6f}",
            f"{err_small_curr:.6f}",
            "INFO",
        ],
    ]
    render_markdown_table(
        [t["verif_metric"], t["verif_ref"], t["verif_computed"], t["verif_error"], t["verif_status"]],
        c1_rows,
        alignments=["left", "right", "right", "right", "center"],
    )

    # --- Check 2: American put early-exercise premium >= 0 ---
    st.subheader(t["check2_title"])
    st.caption(t["check2_desc"])

    eu_put_small = crr_price(
        S, K, T, r, sigma, n_tree, option_type="put", exercise_style="european", q=q
    )["price"]
    am_put_small = crr_price(
        S, K, T, r, sigma, n_tree, option_type="put", exercise_style="american", q=q
    )["price"]
    prem_put_small = am_put_small - eu_put_small

    am_put_large = crr_price(
        S, K, T, r, sigma, large_n_eff, option_type="put", exercise_style="american", q=q
    )["price"]
    prem_put_large = am_put_large - crr_eu_put_large

    bench_eu_put = crr_price(
        100.0, 100.0, 1.0, 0.05, 0.20, 500, option_type="put", exercise_style="european", q=0.0
    )["price"]
    bench_am_put = crr_price(
        100.0, 100.0, 1.0, 0.05, 0.20, 500, option_type="put", exercise_style="american", q=0.0
    )["price"]
    bench_prem = bench_am_put - bench_eu_put

    c2_rows = [
        [
            t["lbl_c2_small"].format(n=n_tree),
            ">= 0.000000",
            f"Am {am_put_small:.6f} - Eu {eu_put_small:.6f}",
            f"+{prem_put_small:.6f}" if prem_put_small >= 0.0 else f"{prem_put_small:.6f}",
            t["badge_pass"] if prem_put_small >= -1e-12 else t["badge_fail"],
        ],
        [
            t["lbl_c2_large"].format(n=large_n_eff),
            ">= 0.000000",
            f"Am {am_put_large:.6f} - Eu {crr_eu_put_large:.6f}",
            f"+{prem_put_large:.6f}" if prem_put_large >= 0.0 else f"{prem_put_large:.6f}",
            t["badge_pass"] if prem_put_large >= -1e-12 else t["badge_fail"],
        ],
        [
            t["lbl_c2_bench"],
            ">= 0.000000",
            f"Am {bench_am_put:.6f} - Eu {bench_eu_put:.6f}",
            f"+{bench_prem:.6f}",
            t["badge_pass"] if bench_prem > 0.0 else t["badge_fail"],
        ],
    ]
    render_markdown_table(
        [t["verif_metric"], t["verif_ref"], t["verif_computed"], t["verif_error"], t["verif_status"]],
        c2_rows,
        alignments=["left", "right", "right", "right", "center"],
    )

    # --- Check 3: Put-Call Parity on the Tree ---
    st.subheader(t["check3_title"])
    st.caption(t["check3_desc"])

    eu_call_small = crr_price(
        S, K, T, r, sigma, n_tree, option_type="call", exercise_style="european", q=q
    )["price"]
    am_call_large = crr_price(
        S, K, T, r, sigma, large_n_eff, option_type="call", exercise_style="american", q=q
    )["price"]

    parity_rhs = S * math.exp(-q * T) - K * math.exp(-r * T)
    lhs_small = eu_call_small - eu_put_small
    lhs_large = crr_eu_call_large - crr_eu_put_large
    lhs_bs = bs_call_ref - bs_put_ref

    err_pcp_small = abs(lhs_small - parity_rhs)
    err_pcp_large = abs(lhs_large - parity_rhs)
    err_pcp_bs = abs(lhs_bs - parity_rhs)

    c3_rows = [
        [
            t["lbl_c3_small"].format(n=n_tree),
            f"{parity_rhs:.8f}",
            f"{lhs_small:.8f}",
            f"{err_pcp_small:.2e}",
            t["badge_pass"] if err_pcp_small < 1e-10 else t["badge_fail"],
        ],
        [
            t["lbl_c3_large"].format(n=large_n_eff),
            f"{parity_rhs:.8f}",
            f"{lhs_large:.8f}",
            f"{err_pcp_large:.2e}",
            t["badge_pass"] if err_pcp_large < 1e-9 else t["badge_fail"],
        ],
        [
            t["lbl_c3_bs"],
            f"{parity_rhs:.8f}",
            f"{lhs_bs:.8f}",
            f"{err_pcp_bs:.2e}",
            t["badge_pass"] if err_pcp_bs < 1e-11 else t["badge_fail"],
        ],
    ]

    am_diff_large = am_call_large - am_put_large
    if r >= 0.0 and q >= 0.0:
        am_low_bound = S * math.exp(-q * T) - K
        am_high_bound = S - K * math.exp(-r * T)
        am_ineq_ok = (am_low_bound - 1e-8) <= am_diff_large <= (am_high_bound + 1e-8)
        c3_rows.append(
            [
                t["lbl_c3_am_ineq"].format(n=large_n_eff),
                f"[{am_low_bound:.4f}, {am_high_bound:.4f}]",
                f"{am_diff_large:.6f}",
                t["am_inside"] if am_ineq_ok else t["am_outside"],
                t["badge_pass"] if am_ineq_ok else t["badge_fail"],
            ]
        )
    else:
        c3_rows.append(
            [
                t["lbl_c3_am_ineq"].format(n=large_n_eff),
                "—",
                f"{am_diff_large:.6f}",
                t["am_neg_r"],
                t["badge_na"],
            ]
        )

    render_markdown_table(
        [t["verif_metric"], t["verif_ref"], t["verif_computed"], t["verif_error"], t["verif_status"]],
        c3_rows,
        alignments=["left", "right", "right", "right", "center"],
    )


    # --- Round 4 uniform summary panel (rendered in the slot at the top) ---
    with verification_panel_slot.container():
        render_verification_panel(
            [
                VerificationCheck(
                    name_en="CRR tree convergence to Black–Scholes",
                    name_zh="CRR 二叉树收敛至 Black–Scholes",
                    passed=bool(
                        err_call_large <= tol_large
                        and err_put_large <= tol_large
                        and err_call_avg <= tol_avg
                    ),
                    detail_en=f"call, put and N/N+1 average at large N={large_n_eff}",
                    detail_zh=f"大步数 N={large_n_eff} 的看涨、看跌及 N/N+1 平均",
                    expected=bs_call_ref,
                    actual=crr_eu_call_large,
                    tolerance=tol_large,
                ),
                VerificationCheck(
                    name_en="American put early-exercise premium ≥ 0",
                    name_zh="美式看跌提前行权溢价非负",
                    passed=bool(
                        prem_put_small >= -1e-12
                        and prem_put_large >= -1e-12
                        and bench_prem > 0.0
                    ),
                    detail_en="minimum premium: current N, large N and benchmark",
                    detail_zh="当前 N、大步数与基准三种情形的最小溢价",
                    expected=">= 0",
                    actual=min(prem_put_small, prem_put_large, bench_prem),
                    tolerance=1e-12,
                ),
                VerificationCheck(
                    name_en="Put–call parity on the tree",
                    name_zh="二叉树看涨–看跌平价检验",
                    passed=bool(
                        err_pcp_small < 1e-10
                        and err_pcp_large < 1e-9
                        and err_pcp_bs < 1e-11
                    ),
                    detail_en="European tree at current/large N and Black–Scholes",
                    detail_zh="当前/大步数欧式二叉树与 Black–Scholes",
                    expected=parity_rhs,
                    actual=lhs_large,
                    tolerance=1e-9,
                ),
            ],
            lang=lang,
            show_heading=False,
        )


if __name__ == "__main__":
    run_with_state_persistence(main, "lab06", PERSISTED_PARAMS)
