"""Equivalence, static AST dedup audit, and AppTest checks for CDF/PDF dedup Batch 2.

Covers pages #03, #06, #10, #11, #13, #14, #16, and #17:
1. Domain-specific numerical equivalence between ``mc_lab.stats_helpers``
   (scalar + array) and legacy ``math.erf`` / ``math.exp`` helpers across:
   - #03 parametric normal VaR / Expected Shortfall density & return curve
   - #06 / #10 / #16 scalar and spot-grid array Black–Scholes references
   - #11 Kemna–Vorst geometric Asian closed-form price
   - #13 Merton structural credit equity value, default probability, and vol
   - #14 Heston Black–Scholes limit reference
   - #17 Vasicek zero-coupon bond option (Jamshidian formula)
2. Polymorphic delegator contract (scalar ``float``/``np.float64`` vs ND array).
3. Static AST dedup audit of all 8 Batch 2 pages: verifies each page imports
   ``stats_helpers`` and contains zero raw ``math.erf``/``math.exp`` bodies
   inside univariate ``norm_cdf``/``norm_pdf`` definitions (while explicitly
   allowing Pattern C delegators and non-univariate helpers such as
   ``norm_ppf`` or bivariate/noncentral-chi-square CDFs).
4. Optional Streamlit ``AppTest`` dual-language smoke tests on all 8 pages.
"""

from __future__ import annotations

import ast
import math
import re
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

BATCH2_PAGES: tuple[Path, ...] = (
    PAGES_DIR / "3_Portfolio_Risk.py",
    PAGES_DIR / "6_Binomial_Tree.py",
    PAGES_DIR / "10_Finite_Difference_PDE.py",
    PAGES_DIR / "11_Exotic_Options.py",
    PAGES_DIR / "13_Merton_Credit_Risk.py",
    PAGES_DIR / "14_Heston_Stochastic_Vol.py",
    PAGES_DIR / "16_Longstaff_Schwartz.py",
    PAGES_DIR / "17_Short_Rate_Models.py",
)

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mc_lab import stats_helpers  # noqa: E402

try:
    from streamlit.testing.v1 import AppTest
except ModuleNotFoundError:
    AppTest = None  # type: ignore[assignment]

_UNIVARIATE_NORM_DEF_RE = re.compile(
    r"^_?(?:std_)?norm(?:al)?_(?:cdf|pdf)(?:_scalar|_array)?$"
)


def _legacy_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(float(x) / math.sqrt(2.0)))


def _legacy_pdf(x: float) -> float:
    return math.exp(-0.5 * float(x) * float(x)) / math.sqrt(2.0 * math.pi)


def _legacy_cdf_array(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=float)
    return np.array(
        [0.5 * (1.0 + math.erf(float(v) / math.sqrt(2.0))) for v in arr.ravel()],
        dtype=float,
    ).reshape(arr.shape)


def _legacy_pdf_array(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=float)
    return np.exp(-0.5 * arr * arr) / math.sqrt(2.0 * math.pi)


def _page_imports_stats_helpers(tree: ast.Module) -> bool:
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and "stats_helpers" in node.module:
            return True
        if isinstance(node, ast.Import):
            for alias in node.names:
                if "stats_helpers" in alias.name:
                    return True
    return False


def _find_duplicated_univariate_norm_defs(page_path: Path) -> list[str]:
    """Return names of local univariate norm_cdf/norm_pdf defs that still reimplement math.erf/exp."""
    source = page_path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(page_path))
    offenders: list[str] = []

    for node in tree.body:
        if not isinstance(node, ast.FunctionDef):
            continue
        if not _UNIVARIATE_NORM_DEF_RE.match(node.name):
            continue
        # Pattern C delegators call stats_helpers aliases without math.erf / math.exp / np.exp.
        for sub in ast.walk(node):
            if isinstance(sub, ast.Attribute) and sub.attr in {"erf", "erfc", "exp"}:
                offenders.append(f"{node.name} (uses .{sub.attr})")
                break
            if isinstance(sub, ast.Name) and sub.id in {"erf", "erfc"}:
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


class TestBatch2DomainEquivalence(unittest.TestCase):
    def test_03_portfolio_risk_normal_es_and_density_curve(self) -> None:
        # Parametric Normal Expected Shortfall factor: phi(z_alpha) / (1 - alpha)
        for z_alpha, alpha in ((1.6448536269514722, 0.95), (2.3263478740408408, 0.99)):
            es_new = stats_helpers.norm_pdf(z_alpha) / (1.0 - alpha)
            es_old = _legacy_pdf(z_alpha) / (1.0 - alpha)
            self.assertAlmostEqual(es_new, es_old, places=15)

        grid = np.linspace(-4.0, 4.0, 401)
        pdf_new = stats_helpers.norm_pdf_array(grid)
        pdf_old = _legacy_pdf_array(grid)
        self.assertLessEqual(float(np.max(np.abs(pdf_new - pdf_old))), 1e-15)

    def test_06_10_16_bs_scalar_and_spot_grid_equivalence(self) -> None:
        # Scalar benchmark (shared by #06 Binomial, #10 PDE, #14 Heston limit, #16 LSM)
        call = stats_helpers.bs_call_price(100.0, 100.0, 1.0, 0.05, 0.20)
        put = stats_helpers.bs_put_price(100.0, 100.0, 1.0, 0.05, 0.20)
        self.assertEqual(f"{call:.4f}", "10.4506")
        self.assertAlmostEqual(call - put, 100.0 - 100.0 * math.exp(-0.05), places=12)

        # Spot-grid array BS call (used by #10 PDE surface/slice plots)
        s_grid = np.linspace(50.0, 150.0, 201)
        k, t, r, sigma = 100.0, 1.0, 0.05, 0.20
        d1 = (np.log(s_grid / k) + (r + 0.5 * sigma * sigma) * t) / (sigma * math.sqrt(t))
        d2 = d1 - sigma * math.sqrt(t)

        bs_new = s_grid * stats_helpers.norm_cdf_array(d1) - k * math.exp(-r * t) * stats_helpers.norm_cdf_array(d2)
        bs_old = s_grid * _legacy_cdf_array(d1) - k * math.exp(-r * t) * _legacy_cdf_array(d2)
        self.assertTrue(np.array_equal(bs_new, bs_old))

    def test_11_kemna_vorst_geometric_asian_equivalence(self) -> None:
        s0, k, t, r, sigma = 100.0, 100.0, 1.0, 0.05, 0.20
        sigma_g = sigma / math.sqrt(3.0)
        b_g = 0.5 * (r - 0.5 * sigma * sigma + 0.5 * sigma_g * sigma_g)
        d1 = (math.log(s0 / k) + (b_g + 0.5 * sigma_g * sigma_g) * t) / (sigma_g * math.sqrt(t))
        d2 = d1 - sigma_g * math.sqrt(t)

        kv_new = math.exp((b_g - r) * t) * s0 * stats_helpers.norm_cdf(d1) - math.exp(-r * t) * k * stats_helpers.norm_cdf(d2)
        kv_old = math.exp((b_g - r) * t) * s0 * _legacy_cdf(d1) - math.exp(-r * t) * k * _legacy_cdf(d2)
        self.assertEqual(kv_new, kv_old)
        self.assertGreater(kv_new, 0.0)
        self.assertLess(kv_new, stats_helpers.bs_call_price(s0, k, t, r, sigma))

    def test_13_merton_credit_structural_equations_equivalence(self) -> None:
        v, d, t, r, sigma_v = 120.0, 80.0, 2.0, 0.04, 0.25
        sqrt_t = math.sqrt(t)
        d1 = (math.log(v / d) + (r + 0.5 * sigma_v * sigma_v) * t) / (sigma_v * sqrt_t)
        d2 = d1 - sigma_v * sqrt_t

        e_new = v * stats_helpers.norm_cdf(d1) - d * math.exp(-r * t) * stats_helpers.norm_cdf(d2)
        e_old = v * _legacy_cdf(d1) - d * math.exp(-r * t) * _legacy_cdf(d2)
        pd_new = stats_helpers.norm_cdf(-d2)
        pd_old = _legacy_cdf(-d2)
        sig_e_new = (v / e_new) * stats_helpers.norm_cdf(d1) * sigma_v
        sig_e_old = (v / e_old) * _legacy_cdf(d1) * sigma_v

        self.assertEqual(e_new, e_old)
        self.assertEqual(pd_new, pd_old)
        self.assertEqual(sig_e_new, sig_e_old)

    def test_17_vasicek_bond_option_jamshidian_equivalence(self) -> None:
        p_t, p_s, strike, sigma_p = 0.92, 0.78, 0.82, 0.045
        h = (1.0 / sigma_p) * math.log(p_s / (p_t * strike)) + 0.5 * sigma_p

        zbc_new = p_s * stats_helpers.norm_cdf(h) - strike * p_t * stats_helpers.norm_cdf(h - sigma_p)
        zbc_old = p_s * _legacy_cdf(h) - strike * p_t * _legacy_cdf(h - sigma_p)
        self.assertEqual(zbc_new, zbc_old)
        self.assertGreater(zbc_new, 0.0)

    def test_pattern_c_polymorphic_delegator_handles_scalars_and_ndarrays(self) -> None:
        def poly_cdf(x):
            return stats_helpers.norm_cdf_array(x) if isinstance(x, np.ndarray) else stats_helpers.norm_cdf(x)

        def poly_pdf(x):
            return stats_helpers.norm_pdf_array(x) if isinstance(x, np.ndarray) else stats_helpers.norm_pdf(x)

        # Python and NumPy scalars -> float
        for val in (0, 0.0, -1.25, np.float64(1.96)):
            out_c = poly_cdf(val)
            out_p = poly_pdf(val)
            self.assertIsInstance(out_c, float)
            self.assertIsInstance(out_p, float)
            self.assertEqual(out_c, _legacy_cdf(float(val)))
            self.assertAlmostEqual(out_p, _legacy_pdf(float(val)), places=15)

        # 0D array -> scalar-compatible values matching shape ()
        zero_d = np.array(0.5)
        self.assertEqual(np.asarray(poly_cdf(zero_d)).shape, ())
        self.assertEqual(np.asarray(poly_pdf(zero_d)).shape, ())
        self.assertEqual(float(poly_cdf(zero_d)), _legacy_cdf(0.5))
        self.assertAlmostEqual(float(poly_pdf(zero_d)), _legacy_pdf(0.5), places=15)

        # 1D and 2D arrays -> shape-preserving ndarray
        for arr in (np.linspace(-3.0, 3.0, 31), np.linspace(-2.0, 2.0, 12).reshape(3, 4)):
            out_c = poly_cdf(arr)
            out_p = poly_pdf(arr)
            self.assertIsInstance(out_c, np.ndarray)
            self.assertIsInstance(out_p, np.ndarray)
            self.assertEqual(out_c.shape, arr.shape)
            self.assertEqual(out_p.shape, arr.shape)
            self.assertTrue(np.array_equal(out_c, _legacy_cdf_array(arr)))
            self.assertLessEqual(float(np.max(np.abs(out_p - _legacy_pdf_array(arr)))), 1e-15)


class TestBatch2StaticDedupAudit(unittest.TestCase):
    def test_all_8_batch2_pages_migrate_univariate_norm_helpers_to_stats_helpers(self) -> None:
        for page_path in BATCH2_PAGES:
            with self.subTest(page=page_path.name):
                if not page_path.is_file():
                    self.skipTest(f"Missing {page_path}")
                tree = ast.parse(page_path.read_text(encoding="utf-8"), filename=str(page_path))
                self.assertTrue(
                    _page_imports_stats_helpers(tree),
                    f"{page_path.name} does not import from mc_lab.stats_helpers",
                )
                offenders = _find_duplicated_univariate_norm_defs(page_path)
                self.assertEqual(
                    offenders,
                    [],
                    f"{page_path.name} still defines duplicated univariate norm helper(s): {offenders}",
                )


@unittest.skipIf(AppTest is None, "streamlit is not installed in this environment")
@pytest.mark.apptest
class TestBatch2DedupPagesAppTest(unittest.TestCase):
    def _assert_clean_en_zh(self, page_path: Path) -> None:
        if not page_path.is_file():
            self.skipTest(f"Missing {page_path}")
        at_en = AppTest.from_file(str(page_path)).run(timeout=45)
        self.assertEqual(len(at_en.exception), 0, f"{page_path.name} EN exception: {at_en.exception}")
        self.assertEqual(
            len(at_en.error),
            0,
            f"{page_path.name} EN error banners: {[e.value for e in at_en.error]}",
        )

        at_zh = AppTest.from_file(str(page_path)).run(timeout=45)
        self.assertTrue(_switch_to_zh(at_zh), f"Missing 中文 toggle on {page_path.name}")
        self.assertEqual(len(at_zh.exception), 0, f"{page_path.name} ZH exception: {at_zh.exception}")
        self.assertEqual(
            len(at_zh.error),
            0,
            f"{page_path.name} ZH error banners: {[e.value for e in at_zh.error]}",
        )

    def test_batch2_pages_render_cleanly_en_and_zh(self) -> None:
        for page_path in BATCH2_PAGES:
            with self.subTest(page=page_path.name):
                self._assert_clean_en_zh(page_path)


if __name__ == "__main__":
    unittest.main()
