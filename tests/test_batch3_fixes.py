"""Regression tests for Batch 3 honest-failure fixes (#26 Real Options, #27 Futures Hedging).

Dependency-light (Python standard library + NumPy; optional Streamlit AppTest);
compatible with both ``pytest`` and ``python -m unittest``.

Verifies:
1. #26 Real Options: CRR deferral even-odd oscillation envelope
   ``max(Err(400), Err(401)) < max(Err(25), Err(26))`` resolves lucky single-N
   zero-crossing artifacts without relaxing the tolerance, preserves the
   Dixit-Pindyck perpetual trigger benchmark (385.08), and fails on genuine
   non-convergence.
2. #27 Futures Hedging: machine-zero-aware monotonicity criterion passes when
   ``|h(rho) - 1|`` reaches exact float64 zero before the final rung while
   keeping the ``1e-10`` limit tolerance unrelaxed and strictly rejecting
   bumps, non-zero plateaus, bounces from zero, or limit violations.
3. Optional Streamlit ``AppTest`` verification on pages #26 and #27 in both
   English and 中文 with zero exceptions and zero error banners.
"""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import numpy as np

try:
    import pytest
except ModuleNotFoundError:  # unittest-only fallback: marker decorator is a no-op
    class _MarkStub:
        apptest = staticmethod(lambda obj: obj)

    class _PytestStub:
        mark = _MarkStub()

    pytest = _PytestStub()  # type: ignore[assignment]

REPO_ROOT = Path(__file__).resolve().parent.parent
PAGE_26 = REPO_ROOT / "pages" / "26_Real_Options.py"
PAGE_27 = REPO_ROOT / "pages" / "27_Futures_Hedging.py"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

try:
    from streamlit.testing.v1 import AppTest
except ModuleNotFoundError:
    AppTest = None  # type: ignore[assignment]


def _crr_deferral(
    v0: float,
    cost: float,
    r: float,
    delta: float,
    sigma: float,
    maturity: float,
    steps: int,
) -> float:
    dt = maturity / steps
    u = math.exp(sigma * math.sqrt(dt))
    d = 1.0 / u
    disc = math.exp(-r * dt)
    p = (math.exp((r - delta) * dt) - d) / (u - d)
    j = np.arange(steps + 1)
    spot = v0 * (u ** (steps - j)) * (d**j)
    val = np.maximum(spot - cost, 0.0)
    for step in range(steps - 1, -1, -1):
        idx = np.arange(step + 1)
        s_step = v0 * (u ** (step - idx)) * (d**idx)
        cont = disc * (p * val[:-1] + (1.0 - p) * val[1:])
        val = np.maximum(cont, np.maximum(s_step - cost, 0.0))
    return float(val[0])


def _check_even_odd_envelope(
    v_25: float,
    v_26: float,
    v_400: float,
    v_401: float,
    v_ref: float,
    tol: float,
) -> tuple[bool, float, float]:
    err_coarse = max(abs(v_25 - v_ref), abs(v_26 - v_ref))
    err_fine = max(abs(v_400 - v_ref), abs(v_401 - v_ref))
    return bool(err_fine < err_coarse and err_fine < tol), err_coarse, err_fine


def _check_rho_limit_monotone(
    errs: list[float],
    *,
    limit_tol: float = 1e-10,
    zero_floor: float = 1e-15,
) -> bool:
    if len(errs) < 2:
        return False
    limit_ok = errs[-1] <= limit_tol
    overall_decay = errs[-1] < errs[0]
    monotone_ok = all(
        (errs[i] > errs[i + 1]) or (errs[i] <= zero_floor and errs[i + 1] <= zero_floor)
        for i in range(len(errs) - 1)
    )
    return bool(limit_ok and overall_decay and monotone_ok)


def _switch_to_zh(at) -> bool:
    for radio in at.sidebar.radio:
        if "中文" in radio.options:
            radio.set_value("中文").run(timeout=45)
            return True
    for radio in at.radio:
        if "中文" in radio.options:
            radio.set_value("中文").run(timeout=45)
            return True
    return False


class TestBatch3MathFixes(unittest.TestCase):
    def test_26_dixit_pindyck_perpetual_trigger_benchmark_unchanged(self) -> None:
        cost, r, delta, sigma = 100.0, 0.05, 0.02, 0.20
        term = (r - delta) / (sigma * sigma)
        beta1 = 0.5 - term + math.sqrt((term - 0.5) ** 2 + 2.0 * r / (sigma * sigma))
        v_star = (beta1 / (beta1 - 1.0)) * cost
        self.assertEqual(f"{v_star:.2f}", "385.08")

    def test_26_even_odd_envelope_resolves_lucky_n25_crossing_without_relaxing_tol(self) -> None:
        # Concrete parameter set where single-N Err(400) > Err(25) due to CRR phase alignment
        v0, cost, r, delta, sigma, maturity = 115.0, 100.0, 0.05, 0.02, 0.30, 3.0
        v_ref = _crr_deferral(v0, cost, r, delta, sigma, maturity, 1000)
        v_25 = _crr_deferral(v0, cost, r, delta, sigma, maturity, 25)
        v_26 = _crr_deferral(v0, cost, r, delta, sigma, maturity, 26)
        v_400 = _crr_deferral(v0, cost, r, delta, sigma, maturity, 400)
        v_401 = _crr_deferral(v0, cost, r, delta, sigma, maturity, 401)

        # Demonstrate the raw single-N sawtooth inversion
        self.assertGreater(abs(v_400 - v_ref), abs(v_25 - v_ref))

        # Even-odd envelope decays cleanly and stays well within unrelaxed 1% tolerance
        tol = 0.01 * v_ref
        passed, err_coarse, err_fine = _check_even_odd_envelope(v_25, v_26, v_400, v_401, v_ref, tol)
        self.assertTrue(passed)
        self.assertLess(err_fine, err_coarse)
        self.assertLess(err_fine, tol)
        self.assertGreaterEqual(err_fine, abs(v_400 - v_ref))

        # Genuine non-convergence or tolerance violation must still FAIL
        bad_passed, _, _ = _check_even_odd_envelope(
            v_ref + 0.01,
            v_ref + 0.01,
            v_ref + 0.02,
            v_ref + 0.02,
            v_ref,
            tol=0.345,
        )
        self.assertFalse(bad_passed)

        tol_fail, _, _ = _check_even_odd_envelope(
            v_ref + 0.50,
            v_ref + 0.50,
            v_ref + 0.40,
            v_ref + 0.40,
            v_ref,
            tol=0.345,
        )
        self.assertFalse(tol_fail)

    def test_27_rho_limit_handles_early_exact_zero_and_rejects_bad_scans(self) -> None:
        # Early exact-zero saturation (reported #27 case) -> PASS
        self.assertTrue(_check_rho_limit_monotone([0.5, 0.1, 0.01, 1e-6, 0.0, 0.0]))
        # Normal strict decay to 0 -> PASS
        self.assertTrue(_check_rho_limit_monotone([0.5, 0.1, 0.01, 1e-6, 1e-12, 0.0]))
        # Machine-noise plateau below 1e-15 -> PASS
        self.assertTrue(_check_rho_limit_monotone([0.5, 0.05, 1e-16, 0.0]))

        # Non-monotone bump -> FAIL
        self.assertFalse(_check_rho_limit_monotone([0.5, 0.1, 0.2, 1e-6, 0.0]))
        # Non-zero flat plateau -> FAIL
        self.assertFalse(_check_rho_limit_monotone([0.5, 0.1, 0.1, 0.0]))
        # Bounce back up after hitting 0 -> FAIL
        self.assertFalse(_check_rho_limit_monotone([0.5, 0.0, 1e-12]))
        # Fails 1e-10 limit tolerance -> FAIL
        self.assertFalse(_check_rho_limit_monotone([0.5, 0.1, 0.01, 1e-8]))
        # Constant zero (no decay from start) -> FAIL
        self.assertFalse(_check_rho_limit_monotone([0.0, 0.0]))


@unittest.skipIf(AppTest is None, "streamlit is not installed in this environment")
@pytest.mark.apptest
class TestBatch3PagesAppTest(unittest.TestCase):
    def _assert_page_all_pass_en_zh(self, page_path: Path) -> None:
        if not page_path.is_file():
            self.skipTest(f"Page not found at {page_path}")

        at_en = AppTest.from_file(str(page_path)).run(timeout=45)
        self.assertEqual(len(at_en.exception), 0, f"{page_path.name} EN exception: {at_en.exception}")
        self.assertEqual(
            len(at_en.error),
            0,
            f"{page_path.name} EN error banners: {[e.value for e in at_en.error]}",
        )
        en_success = [s.value for s in at_en.success]
        self.assertTrue(
            any("checks passed" in msg and "failed" not in msg for msg in en_success),
            f"{page_path.name} expected all-pass EN banner, got: {en_success}",
        )

        at_zh = AppTest.from_file(str(page_path)).run(timeout=45)
        self.assertTrue(_switch_to_zh(at_zh), f"Could not toggle 中文 on {page_path.name}")
        self.assertEqual(len(at_zh.exception), 0, f"{page_path.name} ZH exception: {at_zh.exception}")
        self.assertEqual(
            len(at_zh.error),
            0,
            f"{page_path.name} ZH error banners: {[e.value for e in at_zh.error]}",
        )
        zh_success = [s.value for s in at_zh.success]
        self.assertTrue(
            any("项验证通过" in msg and "未通过" not in msg for msg in zh_success),
            f"{page_path.name} expected all-pass ZH banner, got: {zh_success}",
        )

    def test_26_real_options_apptest_en_zh(self) -> None:
        self._assert_page_all_pass_en_zh(PAGE_26)

    def test_27_futures_hedging_apptest_en_zh(self) -> None:
        self._assert_page_all_pass_en_zh(PAGE_27)


if __name__ == "__main__":
    unittest.main()
