"""Drop-in reference helpers for Review Pack items 1, 2, and 4.

- Item 1 (#01 Feedback privacy): Pure in-memory CSV formatting for session-only
  preview + download (zero server-side disk writes) and canonical ``finance-lab``
  repository URLs.
- Item 2 (#25 Causal pairs trading): Lookahead-free spread estimation via either
  frozen in-sample training fit or causal rolling prior-data OLS, explicit
  close-t signal -> t+1 execution timing, identical out-of-sample evaluation
  window for strategy vs buy-and-hold, and exact accounting checks.
- Item 4 (#01 SE reporting & antithetic parity SE): Zero-variance SE handling
  (absolute diff + ``None``/JSON ``null`` + bilingual ``not estimable`` hints)
  and pair-mean antithetic put–call parity SE over ``n_pairs``.
"""

from __future__ import annotations

import csv
import io
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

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
class CausalPairsResult:
    """Causal pairs-trading backtest output with explicit in/out-of-sample split."""

    eval_start: int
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
    balance_sheet_max_err: float
    flow_accounting_max_err: float


def _ols_y_on_x(y: np.ndarray, x: np.ndarray) -> tuple[float, float]:
    """Simple OLS ``y = alpha + beta * x``."""
    x_mean = float(np.mean(x))
    y_mean = float(np.mean(y))
    dx = x - x_mean
    denom = float(np.dot(dx, dx))
    beta = float(np.dot(dx, y - y_mean) / denom) if denom > 1e-15 else 0.0
    alpha = y_mean - beta * x_mean
    return alpha, beta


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
    notional_fraction: float = 0.5,
    cost_bps: float = 0.0,
    z_stop: float = float("inf"),
) -> CausalPairsResult:
    """Run a strictly causal pairs-trading backtest with matched OOS evaluation."""
    y = np.asarray(price_y, dtype=float)
    x = np.asarray(price_x, dtype=float)
    if y.ndim != 1 or x.ndim != 1 or y.size != x.size:
        raise ValueError("price_y and price_x must be equal-length 1D arrays.")
    n_obs = y.size
    if mode not in {"train_freeze", "rolling"}:
        raise ValueError(f"mode must be 'train_freeze' or 'rolling' (got {mode!r}).")

    eval_start = int(train_size) if mode == "train_freeze" else int(rolling_window)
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
            sl = slice(t - rolling_window, t)  # strictly prior data [t-W, t-1]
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
            if entry_z < zt < z_stop:
                target_pos = -1
            elif -z_stop < zt < -entry_z:
                target_pos = 1
        elif (cur_pos == 1 and (zt >= -exit_z or zt <= -z_stop)) or (
            cur_pos == -1 and (zt <= exit_z or zt >= z_stop)
        ):
            target_pos = 0

        if target_pos != cur_pos:
            if target_pos == 0:
                new_sy, new_sx = 0.0, 0.0
            else:
                b_t = beta_arr[t]
                gross_unit = abs(y[t]) + abs(b_t * x[t])
                units = (
                    (notional_fraction * max(mtm_nav, 0.0)) / gross_unit
                    if gross_unit > 1e-12
                    else 0.0
                )
                new_sy = float(target_pos) * units
                new_sx = -float(target_pos) * b_t * units

            dy = new_sy - cur_sy
            dx = new_sx - cur_sx
            turnover = abs(dy) * y[t] + abs(dx) * x[t]
            fee = cost_rate * turnover
            cur_cash = cur_cash - (dy * y[t] + dx * x[t]) - fee
            cur_sy = new_sy
            cur_sx = new_sx
            cur_pos = target_pos

            post_nav = cur_cash + cur_sy * y[t] + cur_sx * x[t]
            max_flow_err = max(max_flow_err, abs(post_nav - (mtm_nav - fee)))
            mtm_nav = post_nav

        position[t] = cur_pos
        cash[t] = cur_cash
        shares_y[t] = cur_sy
        shares_x[t] = cur_sx
        nav[t] = mtm_nav

        bs_nav = cash[t] + shares_y[t] * y[t] + shares_x[t] * x[t]
        max_bs_err = max(max_bs_err, abs(nav[t] - bs_nav))

    bh_nav = np.full(n_obs, initial_capital, dtype=float)
    bh_sy = (0.5 * initial_capital) / y[eval_start]
    bh_sx = (0.5 * initial_capital) / x[eval_start]
    bh_nav[eval_start:] = bh_sy * y[eval_start:] + bh_sx * x[eval_start:]

    return CausalPairsResult(
        eval_start=eval_start,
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
        balance_sheet_max_err=max_bs_err,
        flow_accounting_max_err=max_flow_err,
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
