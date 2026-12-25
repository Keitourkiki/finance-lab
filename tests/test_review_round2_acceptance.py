"""Review Round 2 (8b0d60e) acceptance tests covering R1 through R6.

Priority order:
- Priority 1 (R1 + R2): #25 Pairs Trading single-entry cost curve, causality
  per cost point, single trade ledger (fees, win rate, open != completed),
  exact leverage notional (no 0.5x halving), true rolling window, B&H single
  first-day fee with exact initial_capital denominator.
- Priority 2 (R3 + R4): #01 legal inputs (sub-cent 0.0048 quote, no-arb bounds,
  NaN/Inf rejection, superscript-2 seed parsing), dynamic IV bracket expansion
  (S=K=100, T=1/365, price=12 -> 576.85% + residual check), zero-variance
  not-estimable wording, separate Call vs Put ZH/EN explanations (intrinsic
  K - S, negative Put delta, bounded Put payoff <= K).
- Priority 3 (R5 + R6): Dual-barrier state persistence preserving user edit
  spot=123 across simulated GC + language carry + share-link non-clobbering,
  test_revisit marker hygiene (pytestmark = revisit), and benchmark invariance.
"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mc_lab import review_helpers, state_store, stats_helpers  # noqa: E402


def _make_cointegrated_pair(n_days: int = 360, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    x = 100.0 + np.cumsum(rng.normal(0.0, 1.0, size=n_days))
    eps = np.zeros(n_days, dtype=float)
    for t in range(1, n_days):
        eps[t] = 0.85 * eps[t - 1] + rng.normal(0.0, 1.8)
    y = 20.0 + 1.2 * x + eps
    return y, x


class TestPriority1PairsTradingR1R2(unittest.TestCase):
    def test_r1_cost_scan_uses_single_causal_entry_and_matches_current_sharpe_both_modes(self) -> None:
        y, x = _make_cointegrated_pair(n_days=360, seed=42)
        cutoff = 240
        y_shocked = y.copy()
        x_shocked = x.copy()
        y_shocked[cutoff + 1 :] += 90.0
        x_shocked[cutoff + 1 :] -= 45.0

        current_fee = 7.5
        base_grid = (0.0, 5.0, 10.0, 25.0)

        for mode in ("train_freeze", "rolling"):
            with self.subTest(mode=mode):
                single = review_helpers.run_causal_pairs_backtest(
                    y,
                    x,
                    mode=mode,
                    train_size=120,
                    rolling_window=40,
                    leverage=1.0,
                    cost_bps=current_fee,
                )
                scan = review_helpers.run_pairs_cost_scan(
                    y,
                    x,
                    current_cost_bps=current_fee,
                    cost_grid_bps=base_grid,
                    mode=mode,
                    train_size=120,
                    rolling_window=40,
                    leverage=1.0,
                )
                scan_shocked = review_helpers.run_pairs_cost_scan(
                    y_shocked,
                    x_shocked,
                    current_cost_bps=current_fee,
                    cost_grid_bps=base_grid,
                    mode=mode,
                    train_size=120,
                    rolling_window=40,
                    leverage=1.0,
                )

                grid_fees = [pt.cost_bps for pt in scan]
                self.assertIn(current_fee, grid_fees)
                self.assertEqual(grid_fees, sorted(grid_fees))

                pt_cur = next(pt for pt in scan if pt.cost_bps == current_fee)
                self.assertEqual(pt_cur.sharpe, single.sharpe)
                self.assertEqual(pt_cur.total_return, single.total_return)
                self.assertEqual(pt_cur.total_fees, single.total_fees)

                for pt_base, pt_sh in zip(scan, scan_shocked, strict=True):
                    self.assertTrue(
                        np.array_equal(
                            pt_base.result.position[: cutoff + 1],
                            pt_sh.result.position[: cutoff + 1],
                        ),
                        f"Lookahead leak in mode={mode} at cost_bps={pt_base.cost_bps}",
                    )
                    self.assertTrue(
                        np.allclose(
                            pt_base.result.strategy_nav[: cutoff + 1],
                            pt_sh.result.strategy_nav[: cutoff + 1],
                            atol=0.0,
                            rtol=0.0,
                        ),
                        f"NAV lookahead leak in mode={mode} at cost_bps={pt_base.cost_bps}",
                    )

    def test_r2_trade_ledger_fees_winrate_open_leverage_window_and_bh_denominator(self) -> None:
        y, x = _make_cointegrated_pair(n_days=360, seed=42)

        res_40 = review_helpers.run_causal_pairs_backtest(
            y, x, mode="rolling", rolling_window=40, leverage=1.0, cost_bps=5.0
        )
        res_60 = review_helpers.run_causal_pairs_backtest(
            y, x, mode="rolling", rolling_window=60, leverage=1.0, cost_bps=5.0
        )
        self.assertEqual(res_40.rolling_window, 40)
        self.assertEqual(res_40.eval_start, 40)
        self.assertEqual(res_60.rolling_window, 60)
        self.assertEqual(res_60.eval_start, 60)
        self.assertNotEqual(res_40.sharpe, res_60.sharpe)

        self.assertGreater(res_40.n_completed_trades, 0)
        self.assertGreater(res_40.total_fees, 0.0)
        ledger_fees = sum(t.entry_fee + t.exit_fee for t in res_40.completed_trades)
        if res_40.open_trade is not None:
            ledger_fees += res_40.open_trade.entry_fee
            self.assertTrue(res_40.open_trade.is_open)
            self.assertIsNone(res_40.open_trade.exit_idx)
            self.assertNotIn(res_40.open_trade, res_40.completed_trades)
        self.assertAlmostEqual(res_40.total_fees, ledger_fees, places=9)

        self.assertIsNotNone(res_40.win_rate)
        assert res_40.win_rate is not None
        self.assertTrue(0.0 <= res_40.win_rate <= 1.0)
        expected_wr = sum(
            1 for t in res_40.completed_trades if t.realized_pnl is not None and t.realized_pnl > 0.0
        ) / len(res_40.completed_trades)
        self.assertAlmostEqual(res_40.win_rate, expected_wr, places=12)

        res_half = review_helpers.run_causal_pairs_backtest(
            y, x, mode="train_freeze", train_size=120, leverage=0.5, cost_bps=5.0
        )
        res_full = review_helpers.run_causal_pairs_backtest(
            y, x, mode="train_freeze", train_size=120, leverage=1.0, cost_bps=5.0
        )
        self.assertGreater(len(res_full.completed_trades), 0)
        first_half = res_half.completed_trades[0]
        first_full = res_full.completed_trades[0]
        self.assertEqual(first_half.entry_idx, first_full.entry_idx)
        self.assertAlmostEqual(first_half.entry_gross_notional, 50_000.0, places=6)
        self.assertAlmostEqual(first_full.entry_gross_notional, 100_000.0, places=6)

        c0 = 100_000.0
        cost_rate = 5.0 * 1e-4
        expected_bh_investable = c0 / (1.0 + cost_rate)
        expected_bh_fee = c0 - expected_bh_investable
        self.assertAlmostEqual(res_full.buy_hold_entry_fee, expected_bh_fee, places=9)
        self.assertAlmostEqual(
            res_full.buy_hold_nav[res_full.eval_start] + res_full.buy_hold_entry_fee,
            c0,
            places=9,
        )
        self.assertAlmostEqual(
            res_full.buy_hold_return,
            res_full.buy_hold_nav[-1] / c0 - 1.0,
            places=12,
        )
        self.assertLess(res_40.balance_sheet_max_err, 1e-6)
        self.assertLess(res_40.flow_accounting_max_err, 1e-6)
        self.assertLess(res_full.balance_sheet_max_err, 1e-6)
        self.assertLess(res_full.flow_accounting_max_err, 1e-6)


class TestPriority2Lab01AndAgentR3R4(unittest.TestCase):
    def test_r3_subcent_quote_no_arb_bounds_nan_and_superscript_seed(self) -> None:
        s, k, t, r, opt = 100.0, 150.0, 0.25, 0.05, "call"
        lb, ub = review_helpers.bs_no_arbitrage_bounds(s, k, t, r, opt)
        self.assertLess(lb, 0.0048)
        self.assertLess(0.0048, ub)
        iv_subcent = review_helpers.solve_implied_volatility(0.0048, s, k, t, r, opt)
        self.assertLess(iv_subcent.residual, 1e-7)

        with self.assertRaises(ValueError):
            review_helpers.solve_implied_volatility(0.0, 100.0, 100.0, 1.0, 0.05, "call")
        with self.assertRaises(ValueError):
            review_helpers.solve_implied_volatility(100.5, 100.0, 100.0, 1.0, 0.05, "call")
        with self.assertRaises(ValueError):
            review_helpers.solve_implied_volatility(float("nan"), 100.0, 100.0, 1.0, 0.05, "call")

        for bad_f in (float("nan"), float("inf"), float("-inf"), "NaN", "inf", True, None):
            ok, val = state_store.validate_finite_float(bad_f, min_value=1e-6)
            self.assertFalse(ok, f"Should reject non-finite/bad float {bad_f!r}")
            self.assertIsNone(val)

        for bad_seed in ("²", "1²", "³", "-²", "٢", "-1", "3.14", "NaN", True, None):
            outcome = state_store.sanitize_seed(bad_seed, default=42)
            self.assertFalse(outcome.valid, f"Seed {bad_seed!r} must be rejected cleanly")
            self.assertEqual(outcome.value, 42)
            self.assertTrue(outcome.warning_en)
            self.assertTrue(outcome.warning_zh)

        for good_seed, exp in ((0, 0), (42, 42), ("42", 42), (" 1000 ", 1000)):
            outcome = state_store.sanitize_seed(good_seed, default=42)
            self.assertTrue(outcome.valid)
            self.assertEqual(outcome.value, exp)

    def test_r4_iv_dynamic_bracket_576_85pct_zero_var_se_and_put_zh_explanation(self) -> None:
        iv_res = review_helpers.solve_implied_volatility(
            12.0, spot=100.0, strike=100.0, maturity=1.0 / 365.0, rate=0.0, option_type="call"
        )
        self.assertGreater(iv_res.iv, 5.0)
        self.assertEqual(f"{iv_res.iv * 100:.2f}%", "576.85%")
        self.assertLess(iv_res.residual, 1e-7)
        self.assertGreater(iv_res.upper_bracket_used, 5.0)

        iv_bench = review_helpers.solve_implied_volatility(
            stats_helpers.bs_call_price(100.0, 100.0, 1.0, 0.05, 0.20),
            spot=100.0,
            strike=100.0,
            maturity=1.0,
            rate=0.05,
            option_type="call",
        )
        self.assertAlmostEqual(iv_bench.iv, 0.20, places=9)

        z_comp = review_helpers.evaluate_mc_vs_analytic(0.0, 0.0048, 0.0)
        self.assertFalse(z_comp.estimable)
        self.assertIsNone(z_comp.z_score)
        self.assertNotIn("0.00 SE", z_comp.z_label_en)
        self.assertIn("Not estimable", z_comp.z_label_en)
        self.assertIn("不可估计", z_comp.z_label_zh)
        self.assertIsNone(json.loads(json.dumps(z_comp.to_dict()))["z_score"])

        g_put = stats_helpers.bs_greeks(90.0, 100.0, 1.0, 0.05, 0.20, "put")
        put_exp = review_helpers.explain_option_payoff_and_greeks("put", 90.0, 100.0, g_put.price, g_put.delta)
        self.assertAlmostEqual(put_exp.intrinsic_value, 10.0, places=12)
        self.assertLess(put_exp.delta, 0.0)
        self.assertEqual(put_exp.payoff_upper_bound, 100.0)
        self.assertIn("max(K − S, 0)", put_exp.summary_zh)
        self.assertIn("非正", put_exp.summary_zh)
        self.assertIn("标的上涨时看跌期权价值下降", put_exp.summary_zh)
        self.assertIn("存在上限", put_exp.summary_zh)
        self.assertIn("并非无上限", put_exp.summary_zh)

        g_call = stats_helpers.bs_greeks(110.0, 100.0, 1.0, 0.05, 0.20, "call")
        call_exp = review_helpers.explain_option_payoff_and_greeks("call", 110.0, 100.0, g_call.price, g_call.delta)
        self.assertAlmostEqual(call_exp.intrinsic_value, 10.0, places=12)
        self.assertGreater(call_exp.delta, 0.0)
        self.assertIsNone(call_exp.payoff_upper_bound)
        self.assertIn("max(S − K, 0)", call_exp.summary_zh)
        self.assertIn("理论无上限", call_exp.summary_zh)


class TestPriority3StateAndCIMarkersR5R6(unittest.TestCase):
    def test_r5_user_edit_123_survives_revisit_and_home_zh_carries_to_lab01(self) -> None:
        ss: dict[str, object] = {}

        state_store.set_persisted_lang(ss, "中文")
        w_lang, code = state_store.sync_language_widget_state(ss, "lab01")
        self.assertEqual(code, "zh")
        self.assertEqual(ss[w_lang], "中文")

        v1, src1, _ = state_store.restore_param(
            ss, "lab01", "spot", 100.0, query_params={"spot": "105"}, min_value=1.0
        )
        self.assertEqual((v1, src1), (105.0, "share-link"))

        ss[state_store.widget_key("lab01", "spot")] = 123.0
        v2, src2, _ = state_store.restore_param(
            ss, "lab01", "spot", 100.0, query_params={"spot": "105"}, min_value=1.0
        )
        self.assertEqual((v2, src2), (123.0, "widget"))
        state_store.persist_param(ss, "lab01", "spot", 123.0)

        del ss[state_store.widget_key("lab01", "spot")]
        del ss[w_lang]

        v3, src3, _ = state_store.restore_param(
            ss, "lab01", "spot", 100.0, query_params={"spot": "105"}, min_value=1.0
        )
        self.assertEqual((v3, src3), (123.0, "saved"))
        self.assertEqual(ss[state_store.widget_key("lab01", "spot")], 123.0)

        w_lang2, code2 = state_store.sync_language_widget_state(ss, "lab01")
        self.assertEqual(code2, "zh")
        self.assertEqual(ss[w_lang2], "中文")

    def test_r6_revisit_module_marked_to_prevent_fast_ci_collection(self) -> None:
        revisit_path = REPO_ROOT / "tests" / "test_revisit.py"
        if not revisit_path.is_file():
            self.skipTest("tests/test_revisit.py not present")
        src = revisit_path.read_text(encoding="utf-8")
        self.assertIn("pytestmark = pytest.mark.revisit", src)
        self.assertIn("test_continuous_edit_cross_page_return_and_language_carry", src)


if __name__ == "__main__":
    unittest.main()
