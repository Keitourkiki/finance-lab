"""Verification tests for ``mc_lab.validation`` and ``mc_lab.stats_helpers``.

Dependency-light (Python standard library only); compatible with both
``pytest`` and ``python -m unittest``.

Pins:
1. Black-Scholes benchmark values at ``S=K=100, T=1, r=5%, sigma=20%``:
   call ``10.4506``, delta ``0.6368``, gamma ``0.0188``, put-call parity,
   and analytic Greeks vs central finite differences.
2. Normal PDF/CDF identities and edge-case behavior.
3. Validator accept/reject cases across positive, non-negative, range,
   probability, correlation, seed, path-count, option-type, weight, and
   Black-Scholes input helpers without rejecting valid defaults.
4. Bilingual (EN / ZH / bilingual) error messages and single-line CLI
   ``error: ...`` formatting.
"""

from __future__ import annotations

import math
import re
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mc_lab import stats_helpers, validation  # noqa: E402

_CJK_RE = re.compile(r"[\u4e00-\u9fff]")


class TestStatsHelpersBenchmarks(unittest.TestCase):
    def test_black_scholes_benchmark_exact_digits(self) -> None:
        greeks = stats_helpers.bs_greeks(
            spot=100.0,
            strike=100.0,
            maturity=1.0,
            rate=0.05,
            sigma=0.20,
            option_type="call",
        )
        call = stats_helpers.bs_call_price(100.0, 100.0, 1.0, 0.05, 0.20)
        put = stats_helpers.bs_put_price(100.0, 100.0, 1.0, 0.05, 0.20)

        self.assertAlmostEqual(call, greeks.price, places=15)
        self.assertEqual(f"{call:.4f}", "10.4506")
        self.assertEqual(f"{greeks.delta:.4f}", "0.6368")
        self.assertEqual(f"{greeks.gamma:.4f}", "0.0188")

        # Put-call parity: C - P = S - K * exp(-rT)
        parity_rhs = 100.0 - 100.0 * math.exp(-0.05 * 1.0)
        self.assertAlmostEqual(call - put, parity_rhs, places=12)

    def test_analytic_greeks_match_central_finite_differences(self) -> None:
        s, k, t, r, vol, q = 105.0, 100.0, 0.75, 0.04, 0.25, 0.015
        for opt in ("call", "put"):
            g = stats_helpers.bs_greeks(s, k, t, r, vol, opt, dividend_yield=q)

            hs_delta = 1e-4
            p_mid = stats_helpers.bs_price(s, k, t, r, vol, opt, q)
            fd_delta = (
                stats_helpers.bs_price(s + hs_delta, k, t, r, vol, opt, q)
                - stats_helpers.bs_price(s - hs_delta, k, t, r, vol, opt, q)
            ) / (2.0 * hs_delta)

            # Optimal O(eps^(1/4) * S) step for 2nd-order central difference
            hs_gamma = 1e-2
            fd_gamma = (
                stats_helpers.bs_price(s + hs_gamma, k, t, r, vol, opt, q)
                - 2.0 * p_mid
                + stats_helpers.bs_price(s - hs_gamma, k, t, r, vol, opt, q)
            ) / (hs_gamma * hs_gamma)

            hv = 1e-5
            fd_vega = (
                stats_helpers.bs_price(s, k, t, r, vol + hv, opt, q)
                - stats_helpers.bs_price(s, k, t, r, vol - hv, opt, q)
            ) / (2.0 * hv)

            ht = 1e-5
            fd_theta = -(
                stats_helpers.bs_price(s, k, t + ht, r, vol, opt, q)
                - stats_helpers.bs_price(s, k, t - ht, r, vol, opt, q)
            ) / (2.0 * ht)

            hr = 1e-5
            fd_rho = (
                stats_helpers.bs_price(s, k, t, r + hr, vol, opt, q)
                - stats_helpers.bs_price(s, k, t, r - hr, vol, opt, q)
            ) / (2.0 * hr)

            self.assertAlmostEqual(g.price, p_mid, places=15)
            self.assertAlmostEqual(g.delta, fd_delta, places=8)
            self.assertAlmostEqual(g.gamma, fd_gamma, places=8)
            self.assertAlmostEqual(g.vega, fd_vega, places=7)
            self.assertAlmostEqual(g.theta, fd_theta, places=7)
            self.assertAlmostEqual(g.rho, fd_rho, places=7)

    def test_norm_pdf_and_cdf_identities(self) -> None:
        self.assertAlmostEqual(stats_helpers.norm_cdf(0.0), 0.5, places=15)
        self.assertAlmostEqual(
            stats_helpers.norm_pdf(0.0),
            1.0 / math.sqrt(2.0 * math.pi),
            places=15,
        )
        self.assertAlmostEqual(
            stats_helpers.norm_cdf(1.959963984540054),
            0.975,
            places=12,
        )
        for x in (-3.0, -1.25, -0.5, 0.5, 1.25, 3.0):
            self.assertAlmostEqual(
                stats_helpers.norm_cdf(-x),
                1.0 - stats_helpers.norm_cdf(x),
                places=15,
            )
            self.assertAlmostEqual(
                stats_helpers.norm_pdf(-x),
                stats_helpers.norm_pdf(x),
                places=15,
            )
            h = 1e-6
            fd_pdf = (stats_helpers.norm_cdf(x + h) - stats_helpers.norm_cdf(x - h)) / (2.0 * h)
            self.assertAlmostEqual(stats_helpers.norm_pdf(x), fd_pdf, places=9)

    def test_edge_cases_and_invalid_domain(self) -> None:
        self.assertEqual(stats_helpers.bs_price(110.0, 100.0, 0.0, 0.05, 0.20, "call"), 10.0)
        self.assertEqual(stats_helpers.bs_price(90.0, 100.0, 0.0, 0.05, 0.20, "put"), 10.0)
        expected_zero_vol = max(100.0 - 100.0 * math.exp(-0.05), 0.0)
        self.assertAlmostEqual(
            stats_helpers.bs_price(100.0, 100.0, 1.0, 0.05, 0.0, "call"),
            expected_zero_vol,
            places=12,
        )
        neg_rate_price = stats_helpers.bs_call_price(100.0, 100.0, 1.0, -0.01, 0.20)
        self.assertGreater(neg_rate_price, 0.0)

        with self.assertRaises(ValueError):
            stats_helpers.bs_price(-1.0, 100.0, 1.0, 0.05, 0.20, "call")
        with self.assertRaises(ValueError):
            stats_helpers.bs_price(100.0, 100.0, 1.0, 0.05, 0.20, "straddle")


class TestValidationHelpers(unittest.TestCase):
    def test_accepts_valid_defaults_across_labs(self) -> None:
        self.assertEqual(validation.validate_positive(100, "spot"), 100.0)
        self.assertEqual(validation.validate_non_negative(0.0, "maturity"), 0.0)
        self.assertEqual(validation.validate_finite(-0.01, "rate"), -0.01)
        self.assertEqual(validation.validate_finite(0.0, "rate"), 0.0)
        self.assertEqual(validation.validate_range(0.05, "rate", min_value=-0.2, max_value=1.0), 0.05)
        self.assertEqual(validation.validate_probability(0.0), 0.0)
        self.assertEqual(validation.validate_probability(0.95), 0.95)
        self.assertEqual(validation.validate_probability(1.0), 1.0)
        self.assertEqual(validation.validate_probability(0.5, strict=True), 0.5)
        self.assertEqual(validation.validate_correlation(-1.0), -1.0)
        self.assertEqual(validation.validate_correlation(0.0), 0.0)
        self.assertEqual(validation.validate_correlation(1.0), 1.0)
        self.assertEqual(validation.validate_correlation(-0.5, strict=True), -0.5)
        self.assertEqual(validation.validate_seed(42), 42)
        self.assertEqual(validation.validate_seed(0), 0)
        self.assertIsNone(validation.validate_seed(None, allow_none=True))
        self.assertEqual(validation.validate_path_count(100_000), 100_000)
        self.assertEqual(validation.validate_option_type("CALL"), "call")
        self.assertEqual(validation.validate_option_type(" put "), "put")
        self.assertEqual(validation.validate_weights([0.6, 0.4]), (0.6, 0.4))
        self.assertEqual(validation.validate_weights([1.2, -0.2], allow_short=True), (1.2, -0.2))

        bs = validation.validate_bs_inputs(
            spot=100,
            strike=100,
            maturity=1,
            rate=0.05,
            vol=0.20,
            option_type="call",
        )
        self.assertEqual(bs, (100.0, 100.0, 1.0, 0.05, 0.20, 0.0, "call"))

    def test_rejects_invalid_inputs_with_value_error(self) -> None:
        bad_calls = [
            lambda: validation.validate_positive(0.0, "spot"),
            lambda: validation.validate_positive(-5.0, "strike"),
            lambda: validation.validate_positive(float("nan"), "spot"),
            lambda: validation.validate_positive(float("inf"), "spot"),
            lambda: validation.validate_positive(True, "spot"),
            lambda: validation.validate_non_negative(-0.001, "vol"),
            lambda: validation.validate_range(1.5, "x", min_value=0.0, max_value=1.0),
            lambda: validation.validate_range(0.0, "x", min_value=0.0, inclusive_min=False),
            lambda: validation.validate_probability(-0.01),
            lambda: validation.validate_probability(1.01),
            lambda: validation.validate_probability(0.0, strict=True),
            lambda: validation.validate_probability(1.0, strict=True),
            lambda: validation.validate_correlation(-1.01),
            lambda: validation.validate_correlation(1.01),
            lambda: validation.validate_correlation(1.0, strict=True),
            lambda: validation.validate_seed(-1),
            lambda: validation.validate_seed(3.14),
            lambda: validation.validate_seed(True),
            lambda: validation.validate_seed(None),
            lambda: validation.validate_seed(2**32),
            lambda: validation.validate_path_count(0),
            lambda: validation.validate_path_count(-100),
            lambda: validation.validate_path_count(100.5),
            lambda: validation.validate_path_count(False),
            lambda: validation.validate_path_count(10_000_000),
            lambda: validation.validate_option_type("binary"),
            lambda: validation.validate_weights([]),
            lambda: validation.validate_weights([0.5, 0.6]),
            lambda: validation.validate_weights([1.2, -0.2], allow_short=False),
        ]
        for fn in bad_calls:
            with self.assertRaises(ValueError):
                fn()

    def test_bilingual_messages_and_cli_single_line_format(self) -> None:
        with self.assertRaises(validation.ValidationError) as ctx_en:
            validation.validate_positive(-10.0, "spot", lang="en")
        err_en = ctx_en.exception
        self.assertIsInstance(err_en, ValueError)
        self.assertIn("spot", err_en.message_en)
        self.assertTrue(_CJK_RE.search(err_en.message_zh))
        self.assertNotIn("\n", str(err_en))

        with self.assertRaises(validation.ValidationError) as ctx_zh:
            validation.validate_correlation(1.5, "rho", lang="zh")
        err_zh = ctx_zh.exception
        self.assertTrue(_CJK_RE.search(str(err_zh)))
        self.assertIn("[-1, 1]", str(err_zh))

        with self.assertRaises(validation.ValidationError) as ctx_bi:
            validation.validate_path_count(0, "n_paths", lang="bilingual")
        err_bi = ctx_bi.exception
        self.assertIn(" | ", str(err_bi))
        self.assertTrue(_CJK_RE.search(str(err_bi)))

        cli_line = validation.format_cli_error(err_en, lang="en")
        self.assertTrue(cli_line.startswith("error: "))
        self.assertNotIn("\n", cli_line)

        cli_line_zh = validation.format_cli_error(err_en, lang="zh")
        self.assertTrue(cli_line_zh.startswith("error: "))
        self.assertTrue(_CJK_RE.search(cli_line_zh))
        self.assertNotIn("\n", cli_line_zh)


if __name__ == "__main__":
    unittest.main()
