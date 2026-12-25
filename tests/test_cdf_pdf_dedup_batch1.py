"""Equivalence, stdlib-only, and regression tests for Batch 1 CDF/PDF deduplication.

Covers:
1. Bit-for-bit equivalence between ``stats_helpers.norm_cdf_array`` /
   ``norm_pdf_array``, scalar ``norm_cdf`` / ``norm_pdf``, and legacy
   ``math.erf`` generator implementations across 0D/1D/2D/empty/edge inputs.
2. Stdlib-only import contract of ``mc_lab.stats_helpers`` (verified in an
   isolated subprocess with ``numpy`` blocked) plus stdlib list fallback.
3. Unchanged benchmarks (``10.4506`` call, ``0.6368`` delta, ``0.0188`` gamma),
   Greeks display-unit scaling (per-1% Vega/Rho, per-day Theta), and IV
   recovery (``10.4506 -> sigma = 20%``).
4. Static dedup audit of Batch 1 pages (``#01``, ``#02``, ``#05``, ``#08``)
   plus optional Streamlit ``AppTest`` dual-language smoke checks.
"""

from __future__ import annotations

import ast
import math
import subprocess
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
PAGES_DIR = REPO_ROOT / "pages"
PAGE_01 = PAGES_DIR / "1_Monte_Carlo_Pricing.py"
PAGE_02 = PAGES_DIR / "2_Greeks_Sensitivity.py"
PAGE_05 = PAGES_DIR / "5_Implied_Volatility.py"
PAGE_08 = PAGES_DIR / "8_Option_Strategies.py"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mc_lab import stats_helpers  # noqa: E402

try:
    from streamlit.testing.v1 import AppTest
except ModuleNotFoundError:
    AppTest = None  # type: ignore[assignment]


def _legacy_norm_cdf_gen(x: np.ndarray) -> np.ndarray:
    """Reference legacy page implementation using a math.erf generator."""
    arr = np.asarray(x, dtype=float)
    return np.array(
        [0.5 * (1.0 + math.erf(float(v) / math.sqrt(2.0))) for v in arr.ravel()],
        dtype=float,
    ).reshape(arr.shape)


def _legacy_norm_pdf_arr(x: np.ndarray) -> np.ndarray:
    """Reference legacy page array PDF implementation."""
    arr = np.asarray(x, dtype=float)
    return np.exp(-0.5 * arr * arr) / math.sqrt(2.0 * math.pi)


def _top_level_def_names(page_path: Path) -> set[str]:
    tree = ast.parse(page_path.read_text(encoding="utf-8"), filename=str(page_path))
    return {node.name for node in tree.body if isinstance(node, ast.FunctionDef)}


def _switch_to_zh(at) -> bool:
    for radio in at.sidebar.radio:
        if "中文" in radio.options:
            radio.set_value("中文").run(timeout=30)
            return True
    for radio in at.radio:
        if "中文" in radio.options:
            radio.set_value("中文").run(timeout=30)
            return True
    return False


class TestArrayEquivalenceAndStdlibContract(unittest.TestCase):
    def test_array_cdf_and_pdf_match_scalar_and_legacy_1d_and_2d(self) -> None:
        xs_1d = np.linspace(-6.0, 6.0, 1001)
        cdf_new = stats_helpers.norm_cdf_array(xs_1d)
        cdf_leg = _legacy_norm_cdf_gen(xs_1d)
        self.assertIsInstance(cdf_new, np.ndarray)
        self.assertEqual(cdf_new.shape, xs_1d.shape)
        self.assertTrue(np.array_equal(cdf_new, cdf_leg))

        pdf_new = stats_helpers.norm_pdf_array(xs_1d)
        pdf_leg = _legacy_norm_pdf_arr(xs_1d)
        self.assertIsInstance(pdf_new, np.ndarray)
        self.assertEqual(pdf_new.shape, xs_1d.shape)
        self.assertLessEqual(float(np.max(np.abs(pdf_new - pdf_leg))), 1e-15)

        # Spotcheck exact agreement with scalar helpers
        for v in (-3.5, -1.0, 0.0, 0.35, 1.96, 4.2):
            self.assertEqual(float(stats_helpers.norm_cdf_array(np.array([v]))[0]), stats_helpers.norm_cdf(v))
            self.assertAlmostEqual(
                float(stats_helpers.norm_pdf_array(np.array([v]))[0]),
                stats_helpers.norm_pdf(v),
                places=15,
            )

        # 2D meshgrid preservation (used by Greeks / payoff surfaces)
        grid_2d = np.linspace(-2.5, 2.5, 24).reshape(4, 6)
        cdf_2d = stats_helpers.norm_cdf_array(grid_2d)
        pdf_2d = stats_helpers.norm_pdf_array(grid_2d)
        self.assertEqual(cdf_2d.shape, (4, 6))
        self.assertEqual(pdf_2d.shape, (4, 6))
        self.assertTrue(np.array_equal(cdf_2d, _legacy_norm_cdf_gen(grid_2d)))

    def test_array_edge_cases_0d_empty_inf_nan(self) -> None:
        empty = np.empty((0, 3), dtype=float)
        self.assertEqual(stats_helpers.norm_cdf_array(empty).shape, (0, 3))
        self.assertEqual(stats_helpers.norm_pdf_array(empty).shape, (0, 3))

        zero_d = np.array(0.0)
        cdf_0d = stats_helpers.norm_cdf_array(zero_d)
        self.assertEqual(cdf_0d.shape, ())
        self.assertEqual(float(cdf_0d), 0.5)

        edges = np.array([-np.inf, 0.0, np.inf, np.nan])
        cdf_e = stats_helpers.norm_cdf_array(edges)
        self.assertEqual(cdf_e[0], 0.0)
        self.assertEqual(cdf_e[1], 0.5)
        self.assertEqual(cdf_e[2], 1.0)
        self.assertTrue(math.isnan(float(cdf_e[3])))

        pdf_e = stats_helpers.norm_pdf_array(edges)
        self.assertEqual(pdf_e[0], 0.0)
        self.assertEqual(pdf_e[2], 0.0)
        self.assertTrue(math.isnan(float(pdf_e[3])))

    def test_stats_helpers_imports_cleanly_without_numpy(self) -> None:
        probe = (
            "import sys\n"
            "class _BlockNumpy:\n"
            "    def find_spec(self, name, path, target=None):\n"
            "        if name == 'numpy' or name.startswith('numpy.'):\n"
            "            raise ModuleNotFoundError('numpy blocked for stdlib test')\n"
            "sys.meta_path.insert(0, _BlockNumpy())\n"
            f"sys.path.insert(0, {str(REPO_ROOT)!r})\n"
            "from mc_lab import stats_helpers as sh\n"
            "assert sh.np is None\n"
            "g = sh.bs_greeks(100.0, 100.0, 1.0, 0.05, 0.20, 'call')\n"
            "assert f'{g.price:.4f}' == '10.4506'\n"
            "assert f'{g.delta:.4f}' == '0.6368'\n"
            "assert f'{g.gamma:.4f}' == '0.0188'\n"
            "cdf_list = sh.norm_cdf_array([0.0, 1.0])\n"
            "assert isinstance(cdf_list, list) and cdf_list[0] == 0.5\n"
            "pdf_nested = sh.norm_pdf_array([[0.0]])\n"
            "assert isinstance(pdf_nested, list) and abs(pdf_nested[0][0] - sh.norm_pdf(0.0)) < 1e-15\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", probe],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, f"Stdlib-only import probe failed:\n{proc.stderr}")


class TestBenchmarksAndGreeksUnits(unittest.TestCase):
    def test_benchmarks_and_greeks_unit_scaling_preserved(self) -> None:
        g = stats_helpers.bs_greeks(100.0, 100.0, 1.0, 0.05, 0.20, "call")
        self.assertEqual(f"{g.price:.4f}", "10.4506")
        self.assertEqual(f"{g.delta:.4f}", "0.6368")
        self.assertEqual(f"{g.gamma:.4f}", "0.0188")

        # Verify standard continuous units and page display-scaling conversions
        vega_per_1pct = g.vega / 100.0
        theta_per_day = g.theta / 365.0
        rho_per_1pct = g.rho / 100.0
        self.assertEqual(f"{vega_per_1pct:.4f}", "0.3752")
        self.assertEqual(f"{theta_per_day:.4f}", "-0.0176")
        self.assertEqual(f"{rho_per_1pct:.4f}", "0.5323")

    def test_iv_bisection_recovers_20pct_from_10_4506_benchmark(self) -> None:
        target = stats_helpers.bs_call_price(100.0, 100.0, 1.0, 0.05, 0.20)
        self.assertEqual(f"{target:.4f}", "10.4506")
        lo, hi = 1e-4, 3.0
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            if stats_helpers.bs_call_price(100.0, 100.0, 1.0, 0.05, mid) < target:
                lo = mid
            else:
                hi = mid
        self.assertAlmostEqual(0.5 * (lo + hi), 0.20, places=10)


class TestBatch1StaticDedupAudit(unittest.TestCase):
    def test_page_01_has_no_local_cdf_pdf(self) -> None:
        if not PAGE_01.is_file():
            self.skipTest(f"Missing {PAGE_01}")
        defs = _top_level_def_names(PAGE_01)
        self.assertNotIn("norm_cdf", defs)
        self.assertNotIn("norm_pdf", defs)

    def test_page_02_uses_stats_helpers_without_local_math_erf(self) -> None:
        if not PAGE_02.is_file():
            self.skipTest(f"Missing {PAGE_02}")
        text = PAGE_02.read_text(encoding="utf-8")
        defs = _top_level_def_names(PAGE_02)
        self.assertIn("stats_helpers", text)
        self.assertNotIn("norm_pdf", defs)
        self.assertNotIn("math.erf", text)

    def test_page_05_uses_stats_helpers_without_local_cdf_pdf(self) -> None:
        if not PAGE_05.is_file():
            self.skipTest(f"Missing {PAGE_05}")
        text = PAGE_05.read_text(encoding="utf-8")
        defs = _top_level_def_names(PAGE_05)
        self.assertIn("stats_helpers", text)
        self.assertNotIn("norm_cdf", defs)
        self.assertNotIn("norm_pdf", defs)
        self.assertNotIn("math.erf", text)

    def test_page_08_uses_stats_helpers_without_local_cdf_pdf_variants(self) -> None:
        if not PAGE_08.is_file():
            self.skipTest(f"Missing {PAGE_08}")
        text = PAGE_08.read_text(encoding="utf-8")
        defs = _top_level_def_names(PAGE_08)
        self.assertIn("stats_helpers", text)
        self.assertNotIn("norm_cdf_scalar", defs)
        self.assertNotIn("norm_cdf_array", defs)
        self.assertNotIn("norm_pdf_array", defs)
        self.assertNotIn("math.erf", text)


@unittest.skipIf(AppTest is None, "streamlit is not installed in this environment")
@pytest.mark.apptest
class TestBatch1PagesAppTest(unittest.TestCase):
    def _assert_clean_en_zh(self, page_path: Path) -> None:
        if not page_path.is_file():
            self.skipTest(f"Missing {page_path}")
        at_en = AppTest.from_file(str(page_path)).run(timeout=30)
        self.assertEqual(len(at_en.exception), 0, f"{page_path.name} EN exception: {at_en.exception}")
        self.assertEqual(
            len(at_en.error),
            0,
            f"{page_path.name} EN errors: {[e.value for e in at_en.error]}",
        )

        at_zh = AppTest.from_file(str(page_path)).run(timeout=30)
        self.assertTrue(_switch_to_zh(at_zh), f"Missing 中文 toggle on {page_path.name}")
        self.assertEqual(len(at_zh.exception), 0, f"{page_path.name} ZH exception: {at_zh.exception}")
        self.assertEqual(
            len(at_zh.error),
            0,
            f"{page_path.name} ZH errors: {[e.value for e in at_zh.error]}",
        )

    def test_batch1_pages_render_cleanly_en_and_zh(self) -> None:
        for page in (PAGE_01, PAGE_02, PAGE_05, PAGE_08):
            with self.subTest(page=page.name):
                self._assert_clean_en_zh(page)


if __name__ == "__main__":
    unittest.main()
