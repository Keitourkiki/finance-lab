"""Equivalence, tail-accuracy, AST dedup audit, and README tests for norm_sf / norm_ppf.

Dependency-light (Python standard library + NumPy; optional Streamlit AppTest);
compatible with both ``pytest`` and ``python -m unittest``.

Verifies:
1. ``norm_sf`` / ``norm_sf_array`` preserve deep right-tail accuracy via
   ``math.erfc`` (non-zero and accurate out to ``x = 30``, avoiding
   ``1 - norm_cdf(x)`` cancellation past ``x = 8.3``).
2. ``norm_ppf`` / ``norm_ppf_array`` agree with Acklam's (2003) rational
   approximation (``<= 1e-8``), satisfy exact CDF/SF round-trip identities
   across ``[1e-12, 1 - 1e-12]``, handle ``0.0 -> -inf``, ``1.0 -> +inf``,
   ``nan -> nan``, and raise ``ValueError`` outside ``[0, 1]``.
3. Stdlib-only import contract of ``mc_lab.stats_helpers`` (isolated subprocess
   with ``numpy`` blocked) plus stdlib nested-list fallback.
4. LS2001 500-step CRR binomial tree benchmark (``4.486375 -> 4.486``) and
   ``README.md`` Longstaff–Schwartz row updated from ``2,000-step`` to
   ``500-step`` (``4.470 vs 4.486``, verified against page #16 actual output).
5. Static AST dedup audit on ``#03``, ``#21``, ``#34``, ``#35``, ``#39`` plus
   optional dual-language Streamlit ``AppTest`` checks on those 5 pages and ``#16``.
"""

from __future__ import annotations

import ast
import math
import re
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
README_PATH = REPO_ROOT / "README.md"

SF_PPF_PAGES: tuple[Path, ...] = (
    PAGES_DIR / "3_Portfolio_Risk.py",
    PAGES_DIR / "21_Gaussian_Copula_CDO.py",
    PAGES_DIR / "34_Extreme_Value_Theory.py",
    PAGES_DIR / "35_VaR_Backtesting.py",
    PAGES_DIR / "39_Portfolio_Credit_Risk.py",
)
PAGE_16 = PAGES_DIR / "16_Longstaff_Schwartz.py"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mc_lab import stats_helpers  # noqa: E402

try:
    from streamlit.testing.v1 import AppTest
except ModuleNotFoundError:
    AppTest = None  # type: ignore[assignment]

_SF_PPF_DEF_RE = re.compile(r"^_?(?:norm(?:al)?_(?:sf|ppf|quantile|inv))(?:_scalar|_array)?$")

# Acklam (2003) reference coefficients for algorithm-equivalence testing
_ACKLAM_A = (
    -3.969683028665376e01,
    2.209460984245205e02,
    -2.759285104469687e02,
    1.383577518672690e02,
    -3.066479806614716e01,
    2.506628277459239e00,
)
_ACKLAM_B = (
    -5.447609879822406e01,
    1.615858368580409e02,
    -1.556989798598866e02,
    6.680131188771972e01,
    -1.328068155288572e01,
)
_ACKLAM_C = (
    -7.784894002430293e-03,
    -3.223964580411365e-01,
    -2.400758277161838e00,
    -2.549732539343734e00,
    4.374664141464968e00,
    2.938163982698783e00,
)
_ACKLAM_D = (
    7.784695709041462e-03,
    3.224671290700398e-01,
    2.445134137142996e00,
    3.754408661907416e00,
)


def _acklam_ppf(p: float) -> float:
    """Reference Acklam (2003) inverse normal CDF approximation."""
    p_low = 0.02425
    p_high = 1.0 - p_low
    if p < p_low:
        q = math.sqrt(-2.0 * math.log(p))
        return (
            ((((_ACKLAM_C[0] * q + _ACKLAM_C[1]) * q + _ACKLAM_C[2]) * q + _ACKLAM_C[3]) * q + _ACKLAM_C[4]) * q
            + _ACKLAM_C[5]
        ) / ((((_ACKLAM_D[0] * q + _ACKLAM_D[1]) * q + _ACKLAM_D[2]) * q + _ACKLAM_D[3]) * q + 1.0)
    if p <= p_high:
        q = p - 0.5
        r = q * q
        return (
            (((((_ACKLAM_A[0] * r + _ACKLAM_A[1]) * r + _ACKLAM_A[2]) * r + _ACKLAM_A[3]) * r + _ACKLAM_A[4]) * r + _ACKLAM_A[5])
            * q
            / (((((_ACKLAM_B[0] * r + _ACKLAM_B[1]) * r + _ACKLAM_B[2]) * r + _ACKLAM_B[3]) * r + _ACKLAM_B[4]) * r + 1.0)
        )
    q = math.sqrt(-2.0 * math.log(1.0 - p))
    return -(
        ((((_ACKLAM_C[0] * q + _ACKLAM_C[1]) * q + _ACKLAM_C[2]) * q + _ACKLAM_C[3]) * q + _ACKLAM_C[4]) * q
        + _ACKLAM_C[5]
    ) / ((((_ACKLAM_D[0] * q + _ACKLAM_D[1]) * q + _ACKLAM_D[2]) * q + _ACKLAM_D[3]) * q + 1.0)


def _crr_american_put(s0: float, k: float, t: float, r: float, sigma: float, n_steps: int) -> float:
    dt = t / n_steps
    u = math.exp(sigma * math.sqrt(dt))
    d = 1.0 / u
    disc = math.exp(-r * dt)
    p = (math.exp(r * dt) - d) / (u - d)
    j = np.arange(n_steps + 1)
    spot = s0 * (u ** (n_steps - j)) * (d**j)
    val = np.maximum(k - spot, 0.0)
    for step in range(n_steps - 1, -1, -1):
        idx = np.arange(step + 1)
        s_step = s0 * (u ** (step - idx)) * (d**idx)
        cont = disc * (p * val[:-1] + (1.0 - p) * val[1:])
        val = np.maximum(cont, k - s_step)
    return float(val[0])


def _imported_stats_helper_symbols(tree: ast.Module) -> set[str]:
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and "stats_helpers" in node.module:
            for alias in node.names:
                names.add(alias.name)
    return names


def _find_duplicated_sf_ppf_defs(page_path: Path) -> list[str]:
    """Return local norm_sf / normal_sf / norm_ppf / normal_quantile defs that reimplement math."""
    tree = ast.parse(page_path.read_text(encoding="utf-8"), filename=str(page_path))
    offenders: list[str] = []
    for node in tree.body:
        if not isinstance(node, ast.FunctionDef):
            continue
        if not _SF_PPF_DEF_RE.match(node.name):
            continue
        for sub in ast.walk(node):
            if isinstance(sub, ast.Attribute) and sub.attr in {"erf", "erfc", "log", "sqrt", "inv_cdf"}:
                offenders.append(f"{node.name} (uses .{sub.attr})")
                break
            if isinstance(sub, ast.Name) and sub.id in {"erf", "erfc", "NormalDist"}:
                offenders.append(f"{node.name} (uses {sub.id})")
                break
    return offenders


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


class TestNormSfAndPpfEquivalence(unittest.TestCase):
    def test_norm_sf_tail_accuracy_and_identities(self) -> None:
        self.assertEqual(stats_helpers.norm_sf(0.0), 0.5)
        self.assertEqual(stats_helpers.norm_sf(-math.inf), 1.0)
        self.assertEqual(stats_helpers.norm_sf(math.inf), 0.0)
        self.assertTrue(math.isnan(stats_helpers.norm_sf(math.nan)))

        # Symmetry and CDF complementarity in central region
        for x in (-4.0, -1.96, -0.5, 0.0, 0.5, 1.96, 4.0):
            self.assertAlmostEqual(
                stats_helpers.norm_sf(x) + stats_helpers.norm_cdf(x),
                1.0,
                places=15,
            )
            self.assertAlmostEqual(
                stats_helpers.norm_sf(x),
                stats_helpers.norm_cdf(-x),
                places=15,
            )

        # Deep right-tail accuracy where 1 - norm_cdf(x) collapses to 0.0
        for x, expected_ref in (
            (8.5, 9.47953482220325e-18),
            (10.0, 7.61985302416047e-24),
            (20.0, 2.7536241186061556e-89),
            (30.0, 4.906713927147908e-198),
        ):
            sf_val = stats_helpers.norm_sf(x)
            self.assertGreater(sf_val, 0.0)
            self.assertLess(abs(sf_val - expected_ref) / expected_ref, 1e-12)
            # Confirm naive 1 - norm_cdf loses all precision at x >= 8.5
            self.assertEqual(1.0 - stats_helpers.norm_cdf(x), 0.0)

        # Chi2(df=1) survival function via 2 * norm_sf(sqrt(LR)) matches Kupiec audit 23/1500
        lr_23 = 3.705561614380732
        p_23 = 2.0 * stats_helpers.norm_sf(math.sqrt(lr_23))
        self.assertEqual(f"{p_23:.4f}", "0.0542")

    def test_norm_ppf_algorithm_equivalence_roundtrip_and_edges(self) -> None:
        self.assertEqual(stats_helpers.norm_ppf(0.5), 0.0)
        self.assertEqual(stats_helpers.norm_ppf(0.0), -math.inf)
        self.assertEqual(stats_helpers.norm_ppf(1.0), math.inf)
        self.assertTrue(math.isnan(stats_helpers.norm_ppf(math.nan)))

        for bad_p in (-1e-9, -0.5, 1.0 + 1e-9, 2.0, -math.inf, math.inf):
            with self.assertRaises(ValueError):
                stats_helpers.norm_ppf(bad_p)

        # Standard risk quantiles used in #03, #21, #34, #35, #39
        self.assertAlmostEqual(stats_helpers.norm_ppf(0.95), 1.6448536269514722, places=14)
        self.assertAlmostEqual(stats_helpers.norm_ppf(0.975), 1.959963984540054, places=14)
        self.assertAlmostEqual(stats_helpers.norm_ppf(0.99), 2.3263478740408408, places=14)
        self.assertAlmostEqual(stats_helpers.norm_ppf(0.995), 2.5758293035489004, places=14)

        test_ps = (
            1e-12,
            1e-9,
            1e-6,
            1e-4,
            0.001,
            0.005,
            0.01,
            0.02425,
            0.025,
            0.05,
            0.25,
            0.5,
            0.75,
            0.95,
            0.975,
            0.99,
            0.995,
            0.999,
            1.0 - 1e-6,
            1.0 - 1e-9,
            1.0 - 1e-12,
        )
        for p in test_ps:
            z = stats_helpers.norm_ppf(p)
            # Algorithm equivalence with Acklam (2003)
            self.assertLess(abs(z - _acklam_ppf(p)), 1e-8)
            # Anti-symmetry where 1.0 - p is accurately representable in float64
            if 1e-4 <= p <= 1.0 - 1e-4:
                self.assertAlmostEqual(stats_helpers.norm_ppf(1.0 - p), -z, places=12)
            # Tail-accurate round-trip via norm_sf (using exact float64 complement q = 1.0 - p)
            if p <= 0.5:
                self.assertLess(abs(stats_helpers.norm_sf(-z) - p) / p, 1e-12)
            else:
                q = 1.0 - p
                self.assertLess(abs(stats_helpers.norm_sf(z) - q) / q, 1e-12)

    def test_array_variants_match_scalars_across_shapes_and_edges(self) -> None:
        xs = np.linspace(-10.0, 20.0, 301)
        sf_arr = stats_helpers.norm_sf_array(xs)
        sf_ref = np.array([stats_helpers.norm_sf(float(v)) for v in xs], dtype=float)
        self.assertIsInstance(sf_arr, np.ndarray)
        self.assertEqual(sf_arr.shape, xs.shape)
        self.assertTrue(np.array_equal(sf_arr, sf_ref))

        ps = np.array([[0.0, 0.01, 0.5], [0.95, 0.99, 1.0]], dtype=float)
        ppf_arr = stats_helpers.norm_ppf_array(ps)
        self.assertIsInstance(ppf_arr, np.ndarray)
        self.assertEqual(ppf_arr.shape, (2, 3))
        self.assertEqual(ppf_arr[0, 0], -math.inf)
        self.assertEqual(ppf_arr[1, 2], math.inf)
        self.assertEqual(ppf_arr[0, 2], 0.0)
        self.assertAlmostEqual(float(ppf_arr[1, 1]), stats_helpers.norm_ppf(0.99), places=15)

        # Empty and 0D shapes
        empty = np.empty((0, 2), dtype=float)
        self.assertEqual(stats_helpers.norm_sf_array(empty).shape, (0, 2))
        self.assertEqual(stats_helpers.norm_ppf_array(empty).shape, (0, 2))
        self.assertEqual(stats_helpers.norm_sf_array(np.array(0.0)).shape, ())
        self.assertEqual(stats_helpers.norm_ppf_array(np.array(0.5)).shape, ())

        # Out-of-bounds probability inside array raises ValueError
        with self.assertRaises(ValueError):
            stats_helpers.norm_ppf_array(np.array([0.5, 1.05]))

    def test_stats_helpers_stdlib_only_without_numpy(self) -> None:
        probe = (
            "import math, sys\n"
            "class _BlockNumpy:\n"
            "    def find_spec(self, name, path, target=None):\n"
            "        if name == 'numpy' or name.startswith('numpy.'):\n"
            "            raise ModuleNotFoundError('numpy blocked for stdlib test')\n"
            "sys.meta_path.insert(0, _BlockNumpy())\n"
            f"sys.path.insert(0, {str(REPO_ROOT)!r})\n"
            "from mc_lab import stats_helpers as sh\n"
            "assert sh.np is None\n"
            "assert sh.norm_sf(10.0) > 0.0\n"
            "assert abs(sh.norm_ppf(0.99) - 2.3263478740408408) < 1e-14\n"
            "assert sh.norm_ppf(0.0) == -math.inf and sh.norm_ppf(1.0) == math.inf\n"
            "sf_list = sh.norm_sf_array([0.0, 10.0])\n"
            "assert isinstance(sf_list, list) and sf_list[0] == 0.5 and sf_list[1] > 0.0\n"
            "ppf_nested = sh.norm_ppf_array([[0.5, 0.99]])\n"
            "assert isinstance(ppf_nested, list) and ppf_nested[0][0] == 0.0\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", probe],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, f"Stdlib-only probe failed:\n{proc.stderr}")


class TestReadmeLongstaffSchwartzAndStaticAudit(unittest.TestCase):
    def test_ls2001_500step_binomial_benchmark_and_readme_row(self) -> None:
        # LS2001 Table 1 benchmark: S0=36, K=40, T=1.0, r=0.06, sigma=0.20
        p_500 = _crr_american_put(36.0, 40.0, 1.0, 0.06, 0.20, 500)
        self.assertEqual(f"{p_500:.3f}", "4.486")
        self.assertAlmostEqual(p_500, 4.486375, places=5)

        if not README_PATH.is_file():
            self.skipTest(f"README.md not found at {README_PATH}")
        readme_text = README_PATH.read_text(encoding="utf-8")
        ls_lines = [line for line in readme_text.splitlines() if "**Longstaff-Schwartz**" in line]
        self.assertEqual(len(ls_lines), 1, f"Expected exactly 1 Longstaff-Schwartz row, got {len(ls_lines)}")
        ls_row = ls_lines[0]
        self.assertIn("500-step binomial tree", ls_row)
        self.assertNotIn("2,000-step", ls_row)
        self.assertIn("4.486", ls_row)
        self.assertIn("4.470", ls_row)

    def test_five_pages_migrate_norm_sf_and_norm_ppf_to_stats_helpers(self) -> None:
        for page_path in SF_PPF_PAGES:
            with self.subTest(page=page_path.name):
                if not page_path.is_file():
                    self.skipTest(f"Missing {page_path}")
                tree = ast.parse(page_path.read_text(encoding="utf-8"), filename=str(page_path))
                imported = _imported_stats_helper_symbols(tree)
                self.assertTrue(
                    {"norm_ppf", "norm_ppf_array"} & imported,
                    f"{page_path.name} must import norm_ppf (or norm_ppf_array) from mc_lab.stats_helpers",
                )
                # #35 normal_sf was internal-only to its deleted local quantile; no call site remains.
                if page_path.name in {"34_Extreme_Value_Theory.py"}:
                    self.assertTrue(
                        {"norm_sf", "norm_sf_array"} & imported,
                        f"{page_path.name} must import norm_sf (or norm_sf_array) from mc_lab.stats_helpers",
                    )
                offenders = _find_duplicated_sf_ppf_defs(page_path)
                self.assertEqual(
                    offenders,
                    [],
                    f"{page_path.name} still defines duplicated sf/ppf helper(s): {offenders}",
                )


@unittest.skipIf(AppTest is None, "streamlit is not installed in this environment")
@pytest.mark.apptest
class TestSfPpfAndLsPagesAppTest(unittest.TestCase):
    def _assert_all_pass_en_zh(self, page_path: Path) -> None:
        if not page_path.is_file():
            self.skipTest(f"Missing {page_path}")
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
        self.assertTrue(_switch_to_zh(at_zh), f"Missing 中文 toggle on {page_path.name}")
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

    def test_five_migrated_pages_and_lsm_page_render_cleanly_en_zh(self) -> None:
        for page_path in (*SF_PPF_PAGES, PAGE_16):
            with self.subTest(page=page_path.name):
                self._assert_all_pass_en_zh(page_path)


if __name__ == "__main__":
    unittest.main()
