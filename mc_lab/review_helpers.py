"""Drop-in reference helpers for Review Pack Rounds 1 & 2 (8b0d60e).

Covers:
- Item 1 (#01 Feedback privacy): In-memory CSV serialization + ``finance-lab`` links.
- Item 2 + R1 + R2 (#25 Causal pairs trading):
  * Single causal strategy entry point ``run_causal_pairs_backtest`` (supports
    ``train_freeze`` and ``rolling`` with true user ``rolling_window``).
  * Single trade ledger separating ``completed_trades`` from ``open_trade``
    (open position NEVER counted as completed; real ``win_rate`` & ``total_fees``).
  * Exact gross notional sizing matching the ``leverage`` control (no 0.5x halving).
  * Clean Buy & Hold accounting with single entry fee and exact ``initial_capital``
    denominator (zero double fee).
  * ``run_pairs_cost_scan`` delegating to the exact same strategy entry point,
    varying ONLY ``cost_bps``, inserting current ``cost_bps`` into the scan grid
    so the red dot matches the scanned curve in both modes, and strictly causal
    at every cost point.
- Item 4 + R3 + R4 (#01 Legal inputs & Agent core/hosted fixes):
  * ``bs_no_arbitrage_bounds`` for sub-cent quotes and manual bound validation.
  * ``solve_implied_volatility`` with dynamic upper-bracket expansion (e.g.
    ``S=K=100, T=1/365, price=12 -> 576.85%`` instead of capping at ``500%``)
    and mandatory pricing residual verification.
  * ``evaluate_mc_vs_analytic`` (reused by UI, CLI, and agent/tutor — never
    emits ``"0.00 SE"`` on zero variance).
  * ``antithetic_pair_se`` using pair means over ``n_pairs``.
  * ``explain_option_payoff_and_greeks`` with separate Call and Put bilingual
    templates (correct Put intrinsic ``K - S``, negative Put Delta direction,
    and bounded Put payoff ``<= K``).
"""

from __future__ import annotations

import csv
import io
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from mc_lab import stats_helpers
from mc_lab.validation import validate_positive, validate_positive_int

CANONICAL_REPO_SLUG = "finance-lab"
FEEDBACK_CSV_COLUMNS: tuple[str, ...] = (
    "timestamp_utc",
    "lab",
    "rating",
    "category",
    "message",
)


def rewrite_legacy_repo_url(url: str) -> str:
    """Replace stale ``monte-carlo-lab`` repository references with ``finance-lab``."""
    return url.replace("monte-carlo-lab", CANONICAL_REPO_SLUG)


def append_session_feedback(
    session_entries: list[dict[str, Any]],
    entry: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Append a feedback record strictly in memory (session state only)."""
    normalized = {col: str(entry.get(col, "")).strip() for col in FEEDBACK_CSV_COLUMNS}
    session_entries.append(normalized)
    return session_entries


def feedback_entries_to_csv_bytes(entries: Sequence[Mapping[str, Any]]) -> bytes:
    """Serialize session feedback entries to UTF-8 CSV bytes for ``st.download_button``."""
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(FEEDBACK_CSV_COLUMNS))
    writer.writeheader()
    for row in entries:
        writer.writerow({col: str(row.get(col, "")) for col in FEEDBACK_CSV_COLUMNS})
    return buf.getvalue().encode("utf-8")


@dataclass(frozen=True)
class TradeRecord:
    """Single trade entry in the canonical #25 pairs-trading ledger."""

    entry_idx: int
    exit_idx: int | None
    direction: int
    entry_gross_notional: float
    entry_fee: float
    exit_fee: float
    realized_pnl: float | None
    unrealized_pnl: float | None
    is_open: bool


@dataclass(frozen=True)
class CausalPairsResult:
    """Causal pairs-trading backtest output with single trade ledger & matched OOS B&H."""

    mode: str
    eval_start: int
    train_size: int
    rolling_window: int
    leverage: float
    cost_bps: float
    hedge_ratio: np.ndarray
    intercept: np.ndarray
    spread: np.ndarray
    zscore: np.ndarray
    position: np.ndarray
    strategy_nav: np.ndarray
    buy_hold_nav: np.ndarray
    cash: np.ndarray
    shares_y: np.ndarray
    shares_x: np.ndarray
    completed_trades: tuple[TradeRecord, ...]
    open_trade: TradeRecord | None
    total_fees: float
    win_rate: float | None
    sharpe: float
    total_return: float
    buy_hold_return: float
    buy_hold_entry_fee: float
    balance_sheet_max_err: float
    flow_accounting_max_err: float

    @property
    def n_completed_trades(self) -> int:
        return len(self.completed_trades)


@dataclass(frozen=True)
class CostScanPoint:
    """One fee-level evaluation produced by :func:`run_pairs_cost_scan`."""

    cost_bps: float
    sharpe: float
    total_return: float
    total_fees: float
    n_completed_trades: int
    result: CausalPairsResult


def _ols_y_on_x(y: np.ndarray, x: np.ndarray) -> tuple[float, float]:
    """Simple OLS ``y = alpha + beta * x``."""
    x_mean = float(np.mean(x))
    y_mean = float(np.mean(y))
    dx = x - x_mean
    denom = float(np.dot(dx, dx))
    beta = float(np.dot(dx, y - y_mean) / denom) if denom > 1e-15 else 0.0
    alpha = y_mean - beta * x_mean
    return alpha, beta


def _annualized_sharpe(nav_slice: np.ndarray, periods_per_year: float = 252.0) -> float:
    """Annualized Sharpe ratio (rf = 0) computed on out-of-sample NAV series."""
    if nav_slice.size < 2:
        return 0.0
    prev = nav_slice[:-1]
    rets = np.where(prev > 0.0, np.diff(nav_slice) / prev, 0.0)
    sd = float(np.std(rets, ddof=1))
    if sd <= 1e-15:
        return 0.0
    return float(np.mean(rets) / sd * math.sqrt(periods_per_year))


def run_causal_pairs_backtest(
    price_y: Any,
    price_x: Any,
    *,
    mode: str = "train_freeze",
    train_size: int = 120,
    rolling_window: int = 60,
    entry_z: float = 2.0,
    exit_z: float = 0.5,
    initial_capital: float = 100_000.0,
    leverage: float | None = None,
    notional_fraction: float | None = None,
    cost_bps: float = 0.0,
) -> CausalPairsResult:
    """Run the single canonical causal pairs-trading backtest with trade ledger."""
    y = np.asarray(price_y, dtype=float)
    x = np.asarray(price_x, dtype=float)
    if y.ndim != 1 or x.ndim != 1 or y.size != x.size:
        raise ValueError("price_y and price_x must be equal-length 1D arrays.")
    if not (np.all(np.isfinite(y)) and np.all(np.isfinite(x))):
        raise ValueError("price_y and price_x must contain finite numbers.")
    n_obs = y.size
    if mode not in {"train_freeze", "rolling"}:
        raise ValueError(f"mode must be 'train_freeze' or 'rolling' (got {mode!r}).")

    if leverage is not None:
        eff_leverage = float(leverage)
    elif notional_fraction is not None:
        eff_leverage = float(notional_fraction)
    else:
        eff_leverage = 1.0
    if not math.isfinite(eff_leverage) or eff_leverage <= 0.0:
        raise ValueError(f"leverage must be > 0 (got {eff_leverage!r}).")

    train_n = int(train_size)
    roll_w = int(rolling_window)
    eval_start = train_n if mode == "train_freeze" else roll_w
    if eval_start < 10 or eval_start >= n_obs - 1:
        raise ValueError(f"Invalid eval_start={eval_start} for series length {n_obs}.")

    alpha_arr = np.full(n_obs, np.nan, dtype=float)
    beta_arr = np.full(n_obs, np.nan, dtype=float)
    spread = np.full(n_obs, np.nan, dtype=float)
    zscore = np.full(n_obs, np.nan, dtype=float)

    if mode == "train_freeze":
        a_fit, b_fit = _ols_y_on_x(y[:eval_start], x[:eval_start])
        train_spread = y[:eval_start] - (a_fit + b_fit * x[:eval_start])
        mu_fit = float(np.mean(train_spread))
        sd_fit = float(np.std(train_spread, ddof=1))
        sd_fit = sd_fit if sd_fit > 1e-12 else 1.0

        alpha_arr[:] = a_fit
        beta_arr[:] = b_fit
        spread[:] = y - (a_fit + b_fit * x)
        zscore[:] = (spread - mu_fit) / sd_fit
    else:
        for t in range(eval_start, n_obs):
            sl = slice(t - roll_w, t)  # strictly prior days [t - roll_w, t - 1]
            a_t, b_t = _ols_y_on_x(y[sl], x[sl])
            past_spread = y[sl] - (a_t + b_t * x[sl])
            mu_t = float(np.mean(past_spread))
            sd_t = float(np.std(past_spread, ddof=1))
            sd_t = sd_t if sd_t > 1e-12 else 1.0

            alpha_arr[t] = a_t
            beta_arr[t] = b_t
            spread[t] = y[t] - (a_t + b_t * x[t])
            zscore[t] = (spread[t] - mu_t) / sd_t

    position = np.zeros(n_obs, dtype=int)
    cash = np.full(n_obs, initial_capital, dtype=float)
    shares_y = np.zeros(n_obs, dtype=float)
    shares_x = np.zeros(n_obs, dtype=float)
    nav = np.full(n_obs, initial_capital, dtype=float)

    cost_rate = float(cost_bps) * 1e-4
    cur_pos = 0
    cur_cash = float(initial_capital)
    cur_sy = 0.0
    cur_sx = 0.0

    active_entry_idx: int | None = None
    active_dir: int = 0
    active_entry_nav_before_fee: float = 0.0
    active_entry_notional: float = 0.0
    active_entry_fee: float = 0.0

    completed: list[TradeRecord] = []
    total_fees = 0.0
    max_bs_err = 0.0
    max_flow_err = 0.0

    for t in range(eval_start, n_obs):
        mtm_nav = cur_cash + cur_sy * y[t] + cur_sx * x[t]
        if t > eval_start:
            expected_nav = nav[t - 1] + cur_sy * (y[t] - y[t - 1]) + cur_sx * (x[t] - x[t - 1])
            max_flow_err = max(max_flow_err, abs(mtm_nav - expected_nav))

        zt = zscore[t]
        target_pos = cur_pos
        if cur_pos == 0:
            if zt > entry_z:
                target_pos = -1
            elif zt < -entry_z:
                target_pos = 1
        elif (cur_pos == 1 and zt >= -exit_z) or (cur_pos == -1 and zt <= exit_z):
            target_pos = 0

        if target_pos != cur_pos:
            if cur_pos != 0 and active_entry_idx is not None:
                close_turnover = abs(cur_sy) * y[t] + abs(cur_sx) * x[t]
                exit_fee = cost_rate * close_turnover
                cur_cash = cur_cash + (cur_sy * y[t] + cur_sx * x[t]) - exit_fee
                cur_sy = 0.0
                cur_sx = 0.0
                total_fees += exit_fee
                nav_after_close = cur_cash
                max_flow_err = max(max_flow_err, abs(nav_after_close - (mtm_nav - exit_fee)))
                realized_pnl = nav_after_close - active_entry_nav_before_fee
                completed.append(
                    TradeRecord(
                        entry_idx=active_entry_idx,
                        exit_idx=t,
                        direction=active_dir,
                        entry_gross_notional=active_entry_notional,
                        entry_fee=active_entry_fee,
                        exit_fee=exit_fee,
                        realized_pnl=realized_pnl,
                        unrealized_pnl=None,
                        is_open=False,
                    )
                )
                mtm_nav = nav_after_close
                cur_pos = 0
                active_entry_idx = None

            if target_pos != 0:
                b_t = beta_arr[t]
                gross_unit = abs(y[t]) + abs(b_t * x[t])
                desired_gross = eff_leverage * max(mtm_nav, 0.0)
                units = desired_gross / gross_unit if gross_unit > 1e-12 else 0.0
                new_sy = float(target_pos) * units
                new_sx = -float(target_pos) * b_t * units
                open_turnover = abs(new_sy) * y[t] + abs(new_sx) * x[t]
                entry_fee = cost_rate * open_turnover
                active_entry_nav_before_fee = mtm_nav
                cur_cash = cur_cash - (new_sy * y[t] + new_sx * x[t]) - entry_fee
                cur_sy = new_sy
                cur_sx = new_sx
                cur_pos = target_pos
                total_fees += entry_fee
                active_entry_idx = t
                active_dir = target_pos
                active_entry_notional = open_turnover
                active_entry_fee = entry_fee

                post_nav = cur_cash + cur_sy * y[t] + cur_sx * x[t]
                max_flow_err = max(max_flow_err, abs(post_nav - (mtm_nav - entry_fee)))
                mtm_nav = post_nav

        position[t] = cur_pos
        cash[t] = cur_cash
        shares_y[t] = cur_sy
        shares_x[t] = cur_sx
        nav[t] = mtm_nav

        bs_nav = cash[t] + shares_y[t] * y[t] + shares_x[t] * x[t]
        max_bs_err = max(max_bs_err, abs(nav[t] - bs_nav))

    open_trade: TradeRecord | None = None
    if cur_pos != 0 and active_entry_idx is not None:
        unrealized = nav[-1] - active_entry_nav_before_fee
        open_trade = TradeRecord(
            entry_idx=active_entry_idx,
            exit_idx=None,
            direction=active_dir,
            entry_gross_notional=active_entry_notional,
            entry_fee=active_entry_fee,
            exit_fee=0.0,
            realized_pnl=None,
            unrealized_pnl=float(unrealized),
            is_open=True,
        )

    bh_nav = np.full(n_obs, initial_capital, dtype=float)
    bh_investable = initial_capital / (1.0 + cost_rate)
    bh_entry_fee = initial_capital - bh_investable
    bh_sy = (0.5 * bh_investable) / y[eval_start]
    bh_sx = (0.5 * bh_investable) / x[eval_start]
    bh_nav[eval_start:] = bh_sy * y[eval_start:] + bh_sx * x[eval_start:]

    wins = sum(1 for tr in completed if tr.realized_pnl is not None and tr.realized_pnl > 0.0)
    win_rate = (wins / len(completed)) if completed else None
    oos_sharpe = _annualized_sharpe(nav[eval_start:])
    strat_ret = float(nav[-1] / initial_capital - 1.0)
    bh_ret = float(bh_nav[-1] / initial_capital - 1.0)

    return CausalPairsResult(
        mode=mode,
        eval_start=eval_start,
        train_size=train_n,
        rolling_window=roll_w,
        leverage=eff_leverage,
        cost_bps=float(cost_bps),
        hedge_ratio=beta_arr,
        intercept=alpha_arr,
        spread=spread,
        zscore=zscore,
        position=position,
        strategy_nav=nav,
        buy_hold_nav=bh_nav,
        cash=cash,
        shares_y=shares_y,
        shares_x=shares_x,
        completed_trades=tuple(completed),
        open_trade=open_trade,
        total_fees=float(total_fees),
        win_rate=win_rate,
        sharpe=oos_sharpe,
        total_return=strat_ret,
        buy_hold_return=bh_ret,
        buy_hold_entry_fee=float(bh_entry_fee),
        balance_sheet_max_err=max_bs_err,
        flow_accounting_max_err=max_flow_err,
    )


def run_pairs_cost_scan(
    price_y: Any,
    price_x: Any,
    *,
    current_cost_bps: float,
    cost_grid_bps: Sequence[float] = (0.0, 2.0, 5.0, 10.0, 20.0, 30.0, 50.0),
    mode: str = "train_freeze",
    train_size: int = 120,
    rolling_window: int = 60,
    entry_z: float = 2.0,
    exit_z: float = 0.5,
    initial_capital: float = 100_000.0,
    leverage: float = 1.0,
) -> tuple[CostScanPoint, ...]:
    """Scan transaction costs via the EXACT same causal strategy entry point (R1)."""
    unique_costs = sorted({float(c) for c in cost_grid_bps} | {float(current_cost_bps)})
    points: list[CostScanPoint] = []
    for fee_bps in unique_costs:
        res = run_causal_pairs_backtest(
            price_y,
            price_x,
            mode=mode,
            train_size=train_size,
            rolling_window=rolling_window,
            entry_z=entry_z,
            exit_z=exit_z,
            initial_capital=initial_capital,
            leverage=leverage,
            cost_bps=fee_bps,
        )
        points.append(
            CostScanPoint(
                cost_bps=fee_bps,
                sharpe=res.sharpe,
                total_return=res.total_return,
                total_fees=res.total_fees,
                n_completed_trades=res.n_completed_trades,
                result=res,
            )
        )
    return tuple(points)


def bs_no_arbitrage_bounds(
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    option_type: str = "call",
    dividend_yield: float = 0.0,
) -> tuple[float, float]:
    """Return strict theoretical Black–Scholes no-arbitrage bounds ``(lower, upper)``."""
    s = float(spot)
    k = float(strike)
    t = float(maturity)
    r = float(rate)
    q = float(dividend_yield)
    if not all(math.isfinite(v) for v in (s, k, t, r, q)):
        raise ValueError("All Black–Scholes inputs must be finite numbers.")
    if s <= 0.0 or k <= 0.0 or t <= 0.0:
        raise ValueError("spot, strike, and maturity must be > 0.")

    opt = option_type.strip().lower()
    disc_q = math.exp(-q * t)
    disc_r = math.exp(-r * t)
    if opt == "call":
        return max(0.0, s * disc_q - k * disc_r), s * disc_q
    if opt == "put":
        return max(0.0, k * disc_r - s * disc_q), k * disc_r
    raise ValueError(f"option_type must be 'call' or 'put' (got {option_type!r}).")


@dataclass(frozen=True)
class ImpliedVolResult:
    """Result of dynamic-bracket implied volatility inversion with residual check."""

    iv: float
    repriced: float
    residual: float
    upper_bracket_used: float
    iterations: int


def solve_implied_volatility(
    target_price: float,
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    option_type: str = "call",
    dividend_yield: float = 0.0,
    *,
    tol: float = 1e-8,
    max_iter: int = 140,
    initial_hi: float = 5.0,
    max_vol: float = 100.0,
) -> ImpliedVolResult:
    """Invert Black–Scholes with absolute price tolerance and a bisection budget.

    Bracket expansion is separate from the counted bisections. Only a
    repricing error at or below tol constitutes convergence.
    """
    tol = validate_positive(tol, "tol")
    max_iter = validate_positive_int(max_iter, "max_iter")
    max_vol = validate_positive(max_vol, "max_vol")
    initial_hi = validate_positive(initial_hi, "initial_hi")
    p_target = float(target_price)
    if not math.isfinite(p_target):
        raise ValueError(f"target_price must be a finite number (got {target_price!r}).")

    lower, upper = bs_no_arbitrage_bounds(spot, strike, maturity, rate, option_type, dividend_yield)
    if not (lower < p_target < upper):
        raise ValueError(
            f"Quote {p_target:.6g} violates no-arbitrage bounds ({lower:.6f}, {upper:.6f})."
        )

    lo = 0.0
    hi = min(initial_hi, max_vol)
    p_hi = stats_helpers.bs_price(spot, strike, maturity, rate, hi, option_type, dividend_yield)
    while p_hi < p_target and hi < max_vol:
        lo = hi
        hi = min(hi * 2.0, max_vol)
        p_hi = stats_helpers.bs_price(spot, strike, maturity, rate, hi, option_type, dividend_yield)

    if p_hi < p_target:
        raise ValueError(
            f"Implied volatility exceeds max_vol={max_vol:.2f} "
            f"(BS price at {max_vol:.0%} is {p_hi:.6f} < target {p_target:.6f})."
        )

    upper_used = hi
    if p_hi == p_target:
        return ImpliedVolResult(hi, p_hi, 0.0, upper_used, 0)

    for step in range(1, max_iter + 1):
        mid = lo + 0.5 * (hi - lo)
        if mid == lo or mid == hi:
            raise ValueError(
                f"IV solver reached floating-point precision before meeting tol={tol:g}."
            )
        p_mid = stats_helpers.bs_price(spot, strike, maturity, rate, mid, option_type, dividend_yield)
        residual = abs(p_mid - p_target)
        if residual <= tol:
            return ImpliedVolResult(mid, p_mid, residual, upper_used, step)
        if p_mid < p_target:
            lo = mid
        else:
            hi = mid

    raise ValueError(
        f"IV solver did not converge at the bisection limit of {max_iter} "
        f"(price residual {residual:.3g}, tol={tol:g})."
    )


@dataclass(frozen=True)
class MCAnalyticComparison:
    """Safe comparison between Monte Carlo estimate and analytic reference."""

    mc_price: float
    analytic_price: float
    mc_se: float
    abs_diff: float
    z_score: float | None
    estimable: bool
    z_label_en: str
    z_label_zh: str
    hint_en: str
    hint_zh: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize for JSON output (``z_score`` becomes JSON ``null`` when SE == 0)."""
        return {
            "mc_price": self.mc_price,
            "analytic_price": self.analytic_price,
            "mc_se": self.mc_se,
            "abs_diff": self.abs_diff,
            "z_score": self.z_score,
            "estimable": self.estimable,
        }


def evaluate_mc_vs_analytic(
    mc_price: float,
    analytic_price: float,
    mc_se: float,
) -> MCAnalyticComparison:
    """Compare MC vs analytic price without misreporting ``0.00 SE`` on zero variance."""
    mc_v = float(mc_price)
    ana_v = float(analytic_price)
    se_v = float(mc_se)
    abs_diff = abs(mc_v - ana_v)

    if not math.isfinite(se_v) or se_v <= 0.0:
        return MCAnalyticComparison(
            mc_price=mc_v,
            analytic_price=ana_v,
            mc_se=se_v,
            abs_diff=abs_diff,
            z_score=None,
            estimable=False,
            z_label_en="Not estimable (SE = 0)",
            z_label_zh="不可估计（标准误为 0）",
            hint_en=(
                f"Zero sample variance (e.g. deep OTM with no ITM paths); "
                f"standardized z-score is not estimable. Inspect absolute diff = {abs_diff:.4f}."
            ),
            hint_zh=(
                f"样本方差为零（例如深度虚值期权未采样到实值路径），标准化 z 值不可估计；"
                f"请直接查看绝对误差 {abs_diff:.4f}。"
            ),
        )

    z_val = abs_diff / se_v
    return MCAnalyticComparison(
        mc_price=mc_v,
        analytic_price=ana_v,
        mc_se=se_v,
        abs_diff=abs_diff,
        z_score=z_val,
        estimable=True,
        z_label_en=f"{z_val:.2f} SE",
        z_label_zh=f"{z_val:.2f} 倍标准误",
        hint_en="",
        hint_zh="",
    )


def antithetic_pair_se(
    values: Any,
    *,
    antithetic: bool = True,
    paired_layout: str = "halves",
) -> tuple[float, float, int]:
    """Compute sample mean, standard error, and effective i.i.d. unit count."""
    arr = np.asarray(values, dtype=float)
    if arr.ndim != 1 or arr.size < 2:
        raise ValueError("values must be a 1D array with at least 2 observations.")

    if not antithetic:
        mean = float(np.mean(arr))
        se = float(np.std(arr, ddof=1) / math.sqrt(arr.size))
        return mean, se, int(arr.size)

    if arr.size % 2 != 0:
        raise ValueError(f"Antithetic values must have even length (got {arr.size}).")

    n_pairs = arr.size // 2
    if n_pairs < 2:
        raise ValueError("At least 2 antithetic pairs (4 paths) are required for SE.")

    if paired_layout == "halves":
        pair_means = 0.5 * (arr[:n_pairs] + arr[n_pairs:])
    elif paired_layout == "interleaved":
        pair_means = 0.5 * (arr[0::2] + arr[1::2])
    else:
        raise ValueError(f"Unsupported paired_layout: {paired_layout!r}")

    mean = float(np.mean(pair_means))
    se = float(np.std(pair_means, ddof=1) / math.sqrt(n_pairs))
    return mean, se, n_pairs


@dataclass(frozen=True)
class OptionExplanation:
    """Option-type-aware intrinsic/time decomposition, delta direction & payoff bound (R4)."""

    option_type: str
    intrinsic_value: float
    time_value: float
    delta: float
    payoff_upper_bound: float | None
    summary_en: str
    summary_zh: str


def explain_option_payoff_and_greeks(
    option_type: str,
    spot: float,
    strike: float,
    price: float,
    delta: float,
) -> OptionExplanation:
    """Build separate, mathematically accurate Call vs Put bilingual explanations (R4)."""
    opt = option_type.strip().lower()
    s = float(spot)
    k = float(strike)
    v = float(price)
    d = float(delta)

    if opt == "call":
        intrinsic = max(s - k, 0.0)
        time_val = v - intrinsic
        summary_en = (
            f"Call option (S={s:.2f}, K={k:.2f}): intrinsic value = max(S - K, 0) = {intrinsic:.4f}, "
            f"time value = V - intrinsic = {time_val:.4f}. "
            f"Delta = {d:+.4f} (>= 0): call value rises as spot rises. "
            f"Expiry payoff max(S_T - K, 0) has limited downside (premium paid) and unbounded upside."
        )
        summary_zh = (
            f"看涨期权（S={s:.2f}，K={k:.2f}）：内在价值 = max(S − K, 0) = {intrinsic:.4f}，"
            f"时间价值 = 期权价格 − 内在价值 = {time_val:.4f}。"
            f"Delta = {d:+.4f}（非负）：标的上涨时看涨期权价值上升。"
            f"到期收益 max(S_T − K, 0) 下行损失以期权费为限，上行收益理论无上限。"
        )
        return OptionExplanation(
            option_type="call",
            intrinsic_value=intrinsic,
            time_value=time_val,
            delta=d,
            payoff_upper_bound=None,
            summary_en=summary_en,
            summary_zh=summary_zh,
        )

    if opt == "put":
        intrinsic = max(k - s, 0.0)
        time_val = v - intrinsic
        neg_tv_note_en = (
            " (negative time value can occur for deep ITM European puts when r > 0 due to discounting K)"
            if time_val < 0.0
            else ""
        )
        neg_tv_note_zh = (
            "（正利率下深度实值欧式看跌期权因行权价折现可出现负时间价值）"
            if time_val < 0.0
            else ""
        )
        summary_en = (
            f"Put option (S={s:.2f}, K={k:.2f}): intrinsic value = max(K - S, 0) = {intrinsic:.4f}, "
            f"time value = V - intrinsic = {time_val:.4f}{neg_tv_note_en}. "
            f"Delta = {d:+.4f} (<= 0): put value falls as spot rises and rises as spot falls. "
            f"Expiry payoff max(K - S_T, 0) is bounded above by K = {k:.2f} (reached if S_T = 0)."
        )
        summary_zh = (
            f"看跌期权（S={s:.2f}，K={k:.2f}）：内在价值 = max(K − S, 0) = {intrinsic:.4f}，"
            f"时间价值 = 期权价格 − 内在价值 = {time_val:.4f}{neg_tv_note_zh}。"
            f"Delta = {d:+.4f}（非正）：标的上涨时看跌期权价值下降，标的下跌时价值上升。"
            f"到期收益 max(K − S_T, 0) 存在上限，最高不超过行权价 K = {k:.2f}（当 S_T = 0 时达到），并非无上限。"
        )
        return OptionExplanation(
            option_type="put",
            intrinsic_value=intrinsic,
            time_value=time_val,
            delta=d,
            payoff_upper_bound=k,
            summary_en=summary_en,
            summary_zh=summary_zh,
        )

    raise ValueError(f"option_type must be 'call' or 'put' (got {option_type!r}).")
