"""Equivalence, static AST dedup audit, and AppTest checks for CDF/PDF dedup Batch 3 (final).

Covers pages #19, #20, #21, #22, #23, #28, #31, #37, and #39:
1. Domain-specific numerical equivalence between ``mc_lab.stats_helpers``
   (scalar + array) and legacy ``math.erf`` / ``math.exp`` helpers across:
   - #19 Risk-Neutral Density: strike-grid BS call prices & Breeden-Litzenberger density
   - #20 Merton Jump-Diffusion: Poisson-series BS call sum & exact lambda -> 0 limit
   - #21 & #39 Gaussian Copula CDO / Portfolio Credit Risk: one-factor conditional
     default/migration probabilities over a factor grid (keeping bivariate/inverse local)
   - #22 Variance Swaps: flat-vol log-contract strike replication (= sigma^2)
   - #23 SABR & #31 Interest Rate Caps/Floors: Black-76 option pricing & cap-floor parity
   - #28 Portfolio Insurance: Black-Scholes protective-put pricing
   - #37 Hull-White: Jamshidian zero-coupon bond option pricing
2. Static AST dedup audit of all 9 Batch 3 pages: verifies each page imports
   ``mc_lab.stats_helpers`` and contains zero raw ``math.erf`` / ``math.exp``
   bodies inside univariate ``norm_cdf`` / ``norm_pdf`` definitions (while
   explicitly permitting Pattern C delegators and local bivariate/inverse helpers).
3. Optional Streamlit ``AppTest`` dual-language smoke checks on all 9 pages.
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

BATCH3_PAGES: tuple[Path, ...] = (
    PAGES_DIR / "19_Risk_Neutral_Density.py",
    PAGES_DIR / "20_Merton_Jump_Diffusion.py",
    PAGES_DIR / "21_Gaussian_Copula_CDO.py",
    PAGES_DIR / "22_Variance_Swaps.py",
    PAGES_DIR / "23_SABR_Model.py",
    PAGES_DIR / "28_Portfolio_Insurance.py",
    PAGES_DIR / "31_Interest_Rate_Caps.py",
    PAGES_DIR / "37_Hull_White.py",
    PAGES_DIR / "39_Portfolio_Credit_Risk.py",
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


class TestBatch3DomainEquivalence(unittest.TestCase):
    def test_19_risk_neutral_density_call_grid_and_breeden_litzenberger(self) -> None:
        s0, t, r, sigma = 100.0, 1.0, 0.05, 0.20
        k_grid = np.linspace(30.0, 220.0, 381)
        dk = float(k_grid[1] - k_grid[0])
        d1 = (np.log(s0 / k_grid) + (r + 0.5 * sigma * sigma) * t) / (sigma * math.sqrt(t))
        d2 = d1 - sigma * math.sqrt(t)

        calls_new = s0 * stats_helpers.norm_cdf_array(d1) - k_grid * math.exp(-r * t) * stats_helpers.norm_cdf_array(d2)
        calls_old = s0 * _legacy_cdf_array(d1) - k_grid * math.exp(-r * t) * _legacy_cdf_array(d2)
        self.assertTrue(np.array_equal(calls_new, calls_old))

        # Breeden-Litzenberger density: q(K) = exp(rT) * d^2 C / dK^2
        density = math.exp(r * t) * (calls_new[2:] - 2.0 * calls_new[1:-1] + calls_new[:-2]) / (dk * dk)
        k_mid = k_grid[1:-1]
        integral = float(np.sum(density) * dk)
        mean = float(np.sum(k_mid * density) * dk)
        forward = s0 * math.exp(r * t)
        self.assertAlmostEqual(integral, 1.0, places=3)
        self.assertAlmostEqual(mean, forward, delta=0.25)

    def test_20_merton_jump_diffusion_series_and_zero_lambda_limit(self) -> None:
        s0, k, t, r, sigma = 100.0, 100.0, 1.0, 0.05, 0.20
        lam, mu_j, sig_j = 0.75, -0.05, 0.15
        kappa = math.exp(mu_j + 0.5 * sig_j * sig_j) - 1.0

        def mjd_price(cdf_fn, lam_val: float) -> float:
            lp = lam_val * (1.0 + kappa)
            total = 0.0
            for n in range(30):
                weight = math.exp(-lp * t) * ((lp * t) ** n) / math.factorial(n)
                r_n = r - lam_val * kappa + (n * math.log(1.0 + kappa)) / t
                sig_n = math.sqrt(sigma * sigma + (n * sig_j * sig_j) / t)
                d1 = (math.log(s0 / k) + (r_n + 0.5 * sig_n * sig_n) * t) / (sig_n * math.sqrt(t))
                d2 = d1 - sig_n * math.sqrt(t)
                bs_n = s0 * cdf_fn(d1) - k * math.exp(-r_n * t) * cdf_fn(d2)
                total += weight * bs_n
            return total

        self.assertEqual(mjd_price(stats_helpers.norm_cdf, lam), mjd_price(_legacy_cdf, lam))

        # Exact Black-Scholes limit as lambda -> 0
        zero_lam = mjd_price(stats_helpers.norm_cdf, 0.0)
        bs_ref = stats_helpers.bs_call_price(s0, k, t, r, sigma)
        self.assertAlmostEqual(zero_lam, bs_ref, places=15)
        self.assertEqual(f"{zero_lam:.4f}", "10.4506")

    def test_21_39_one_factor_gaussian_copula_conditional_pd_equivalence(self) -> None:
        # Inverse-normal threshold c = Phi^{-1}(PD) stays local; univariate Phi uses stats_helpers
        c_threshold = -2.3263478740408408  # PD = 1%
        rho = 0.25
        z_nodes = np.linspace(-5.0, 5.0, 201)
        arg = (c_threshold - math.sqrt(rho) * z_nodes) / math.sqrt(1.0 - rho)

        cond_pd_new = stats_helpers.norm_cdf_array(arg)
        cond_pd_old = _legacy_cdf_array(arg)
        self.assertTrue(np.array_equal(cond_pd_new, cond_pd_old))

        # Unconditional PD integral over standard normal density recovers ~1%
        dz = float(z_nodes[1] - z_nodes[0])
        uncond_pd = float(np.sum(cond_pd_new * stats_helpers.norm_pdf_array(z_nodes)) * dz)
        self.assertAlmostEqual(uncond_pd, 0.01, places=4)

    def test_22_variance_swap_flat_vol_log_contract_replication(self) -> None:
        s0, t, r, sigma = 100.0, 1.0, 0.05, 0.20
        fwd = s0 * math.exp(r * t)
        k_put = np.linspace(20.0, fwd, 401)
        k_call = np.linspace(fwd, 320.0, 601)

        def bs_vec(k_arr: np.ndarray, is_call: bool, cdf_fn) -> np.ndarray:
            d1 = (np.log(s0 / k_arr) + (r + 0.5 * sigma * sigma) * t) / (sigma * math.sqrt(t))
            d2 = d1 - sigma * math.sqrt(t)
            if is_call:
                return s0 * cdf_fn(d1) - k_arr * math.exp(-r * t) * cdf_fn(d2)
            return k_arr * math.exp(-r * t) * cdf_fn(-d2) - s0 * cdf_fn(-d1)

        p_new = bs_vec(k_put, False, stats_helpers.norm_cdf_array)
        p_old = bs_vec(k_put, False, _legacy_cdf_array)
        c_new = bs_vec(k_call, True, stats_helpers.norm_cdf_array)
        c_old = bs_vec(k_call, True, _legacy_cdf_array)
        self.assertTrue(np.array_equal(p_new, p_old))
        self.assertTrue(np.array_equal(c_new, c_old))

        trapz = np.trapezoid
        integral = float(trapz(p_new / (k_put**2), k_put) + trapz(c_new / (k_call**2), k_call))
        k_var_sq = (2.0 * math.exp(r * t) / t) * integral
        self.assertAlmostEqual(k_var_sq, sigma * sigma, places=5)

    def test_23_31_black76_sabr_and_cap_floor_parity_equivalence(self) -> None:
        fwd, strike, t, vol, df, accrual = 0.045, 0.040, 2.0, 0.20, 0.91, 0.5
        vol_sqrt_t = vol * math.sqrt(t)
        d1 = (math.log(fwd / strike) + 0.5 * vol * vol * t) / vol_sqrt_t
        d2 = d1 - vol_sqrt_t

        caplet_new = df * accrual * (fwd * stats_helpers.norm_cdf(d1) - strike * stats_helpers.norm_cdf(d2))
        caplet_old = df * accrual * (fwd * _legacy_cdf(d1) - strike * _legacy_cdf(d2))
        floorlet_new = df * accrual * (strike * stats_helpers.norm_cdf(-d2) - fwd * stats_helpers.norm_cdf(-d1))
        vega_new = df * accrual * fwd * stats_helpers.norm_pdf(d1) * math.sqrt(t)
        vega_old = df * accrual * fwd * _legacy_pdf(d1) * math.sqrt(t)

        self.assertEqual(caplet_new, caplet_old)
        self.assertAlmostEqual(vega_new, vega_old, places=15)

        # Cap-floor parity: caplet - floorlet = DF * tau * (F - K)
        parity_err = abs((caplet_new - floorlet_new) - df * accrual * (fwd - strike))
        self.assertLessEqual(parity_err, 1e-16)

    def test_28_portfolio_insurance_protective_put_equivalence(self) -> None:
        s0, floor_k, t, r, sigma = 100.0, 90.0, 1.0, 0.04, 0.20
        d1 = (math.log(s0 / floor_k) + (r + 0.5 * sigma * sigma) * t) / (sigma * math.sqrt(t))
        d2 = d1 - sigma * math.sqrt(t)

        put_new = floor_k * math.exp(-r * t) * stats_helpers.norm_cdf(-d2) - s0 * stats_helpers.norm_cdf(-d1)
        put_old = floor_k * math.exp(-r * t) * _legacy_cdf(-d2) - s0 * _legacy_cdf(-d1)
        self.assertEqual(put_new, put_old)
        self.assertAlmostEqual(put_new, stats_helpers.bs_put_price(s0, floor_k, t, r, sigma), places=15)

    def test_37_hull_white_jamshidian_bond_option_equivalence(self) -> None:
        p_t, p_s, strike, sigma_p = 0.90, 0.72, 0.78, 0.052
        h = (1.0 / sigma_p) * math.log(p_s / (p_t * strike)) + 0.5 * sigma_p

        zbp_new = strike * p_t * stats_helpers.norm_cdf(-h + sigma_p) - p_s * stats_helpers.norm_cdf(-h)
        zbp_old = strike * p_t * _legacy_cdf(-h + sigma_p) - p_s * _legacy_cdf(-h)
        self.assertEqual(zbp_new, zbp_old)
        self.assertGreater(zbp_new, 0.0)


class TestBatch3StaticDedupAudit(unittest.TestCase):
    def test_all_9_batch3_pages_migrate_univariate_norm_helpers_to_stats_helpers(self) -> None:
        for page_path in BATCH3_PAGES:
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
class TestBatch3DedupPagesAppTest(unittest.TestCase):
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

    def test_batch3_pages_render_cleanly_en_and_zh(self) -> None:
        for page_path in BATCH3_PAGES:
            with self.subTest(page=page_path.name):
                self._assert_clean_en_zh(page_path)


if __name__ == "__main__":
    unittest.main()
