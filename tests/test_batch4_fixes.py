"""Regression tests for Batch 4 honest-failure fixes (#34 EVT, #35 VaR Backtesting).

Dependency-light (Python standard library + NumPy; optional Streamlit AppTest);
compatible with both ``pytest`` and ``python -m unittest``.

Verifies:
1. #34 EVT: pure-NumPy POT-GPD MLE on Student-t(nu=4) at n=250,000, q_u=0.990
   (and guardrail q_u=0.985), seed=42 satisfies BOTH unrelaxed tolerances
   (|xi_hat - 0.25| <= 0.080 and max 99%/99.5% VaR & ES rel err <= 6.0%).
2. #35 VaR Backtesting: reproduces exact Kupiec LR/p-value (23/1500 -> p=0.0542),
   confirms exact Kupiec statistical power at T=5,000 >= 90% vs ~42% at T=1,500,
   and confirms rolling 250-day Normal 99% VaR on Student-t(nu=4) at T=5,000,
   seed=42 rejects cleanly at unrelaxed p < 0.05.
3. Optional Streamlit ``AppTest`` verification on pages #34 and #35 in both
   English and 中文 asserting 4/4 checks passed and zero error banners.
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
PAGE_34 = REPO_ROOT / "pages" / "34_Extreme_Value_Theory.py"
PAGE_35 = REPO_ROOT / "pages" / "35_VaR_Backtesting.py"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

try:
    from streamlit.testing.v1 import AppTest
except ModuleNotFoundError:
    AppTest = None  # type: ignore[assignment]

# Exact analytic Student-t(nu=4) VaR and ES at 99% and 99.5% (no SciPy needed)
_T4_VAR_99 = 3.7469473879811366
_T4_VAR_995 = 4.604094871415897
_T4_ES_99 = 5.220584194485911
_T4_ES_995 = 6.324830696471737
_Z_99 = 2.3263478740408408
_P_TRUE_T4_NORMAL99 = 0.015108424539233244


def _gpd_nll(xi: float, beta: float, y: np.ndarray) -> float:
    if beta <= 1e-12:
        return 1e12
    if abs(xi) < 1e-8:
        return len(y) * math.log(beta) + float(np.sum(y)) / beta
    t = 1.0 + (xi / beta) * y
    if np.any(t <= 0.0):
        return 1e12
    return len(y) * math.log(beta) + (1.0 + 1.0 / xi) * float(np.sum(np.log(t)))


def _fit_gpd_nelder_mead_numpy(y: np.ndarray) -> tuple[float, float, float]:
    """Pure-NumPy Nelder-Mead MLE for GPD(xi, beta) with asymptotic SE(xi)."""
    mean_y = float(np.mean(y))
    simplex = np.array(
        [
            [0.20, max(mean_y * 0.80, 1e-3)],
            [0.30, max(mean_y * 0.80, 1e-3)],
            [0.20, max(mean_y * 1.05, 1e-3)],
        ],
        dtype=float,
    )
    fvals = np.array([_gpd_nll(p[0], p[1], y) for p in simplex], dtype=float)

    for _ in range(600):
        order = np.argsort(fvals)
        simplex = simplex[order]
        fvals = fvals[order]
        if np.max(np.abs(simplex[1:] - simplex[0])) < 1e-9 and abs(fvals[-1] - fvals[0]) < 1e-9:
            break
        centroid = 0.5 * (simplex[0] + simplex[1])
        xr = centroid + (centroid - simplex[2])
        fr = _gpd_nll(xr[0], xr[1], y)
        if fvals[0] <= fr < fvals[1]:
            simplex[2], fvals[2] = xr, fr
        elif fr < fvals[0]:
            xe = centroid + 2.0 * (xr - centroid)
            fe = _gpd_nll(xe[0], xe[1], y)
            if fe < fr:
                simplex[2], fvals[2] = xe, fe
            else:
                simplex[2], fvals[2] = xr, fr
        else:
            xc = centroid + 0.5 * (simplex[2] - centroid)
            fc = _gpd_nll(xc[0], xc[1], y)
            if fc < fvals[2]:
                simplex[2], fvals[2] = xc, fc
            else:
                simplex[1] = simplex[0] + 0.5 * (simplex[1] - simplex[0])
                simplex[2] = simplex[0] + 0.5 * (simplex[2] - simplex[0])
                fvals[1] = _gpd_nll(simplex[1, 0], simplex[1, 1], y)
                fvals[2] = _gpd_nll(simplex[2, 0], simplex[2, 1], y)

    xi_hat = float(simplex[0, 0])
    beta_hat = float(simplex[0, 1])
    se_xi = (1.0 + xi_hat) / math.sqrt(len(y))
    return xi_hat, beta_hat, se_xi


def _chi2_df1_sf(x: float) -> float:
    """Survival function P(Chi2_1 >= x) = erfc(sqrt(x / 2)) using stdlib math."""
    if x <= 0.0:
        return 1.0
    return math.erfc(math.sqrt(0.5 * x))


def _kupiec_pof(x: int, n_obs: int, p0: float = 0.01) -> tuple[float, float]:
    if x == 0:
        lr = -2.0 * n_obs * math.log(1.0 - p0)
    elif x == n_obs:
        lr = -2.0 * n_obs * math.log(p0)
    else:
        p_hat = x / n_obs
        lr = 2.0 * (
            x * math.log(p_hat / p0)
            + (n_obs - x) * math.log((1.0 - p_hat) / (1.0 - p0))
        )
    return lr, _chi2_df1_sf(lr)


def _exact_binomial_kupiec_upper_power(n_obs: int, p_true: float, p0: float = 0.01) -> float:
    """Exact upper-tail power P(LR > 3.841459 and x > n*p0) using log-space binomial PMF."""
    crit_lr = 3.841458820694124  # chi2_1(0.95)
    log_p = math.log(p_true)
    log_q = math.log(1.0 - p_true)
    log_n_fact = math.lgamma(n_obs + 1)
    power = 0.0
    start_x = int(math.floor(n_obs * p0)) + 1
    for k in range(start_x, n_obs + 1):
        lr, _ = _kupiec_pof(k, n_obs, p0)
        if lr > crit_lr:
            log_pmf = (
                log_n_fact
                - math.lgamma(k + 1)
                - math.lgamma(n_obs - k + 1)
                + k * log_p
                + (n_obs - k) * log_q
            )
            power += math.exp(log_pmf)
    return power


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


class TestBatch4MathFixes(unittest.TestCase):
    def test_34_evt_asymptotic_tail_design_passes_unrelaxed_tolerances(self) -> None:
        # Primary sample design: n=250,000, q_u=0.990 (N_u=2,500), nu=4, seed=42
        n_obs = 250_000
        q_u = 0.990
        rng = np.random.default_rng(42)
        losses = -rng.standard_t(df=4.0, size=n_obs)
        u = float(np.quantile(losses, q_u))
        exceedances = losses[losses > u] - u
        self.assertEqual(len(exceedances), 2500)

        xi_hat, beta_hat, se_xi = _fit_gpd_nelder_mead_numpy(exceedances)
        xi_err = abs(xi_hat - 0.25)
        self.assertLessEqual(
            xi_err,
            0.080,
            f"GPD xi_hat={xi_hat:.4f} err={xi_err:.4f} ({xi_err/se_xi:.2f} SE) exceeded unrelaxed 0.080",
        )

        p_u = len(exceedances) / n_obs
        for alpha, v_ana, es_ana in (
            (0.99, _T4_VAR_99, _T4_ES_99),
            (0.995, _T4_VAR_995, _T4_ES_995),
        ):
            v_evt = u + (beta_hat / xi_hat) * (((p_u / (1.0 - alpha)) ** xi_hat) - 1.0)
            es_evt = (v_evt + beta_hat - xi_hat * u) / (1.0 - xi_hat)
            self.assertGreater(es_evt, v_evt)
            self.assertLessEqual(abs(v_evt - v_ana) / v_ana, 0.060)
            self.assertLessEqual(abs(es_evt - es_ana) / es_ana, 0.060)

        # Strict q_u < 0.99 guardrail (n=250,000, q_u=0.985) also passes unrelaxed tols
        u_guard = float(np.quantile(losses, 0.985))
        exc_guard = losses[losses > u_guard] - u_guard
        xi_g, beta_g, _ = _fit_gpd_nelder_mead_numpy(exc_guard)
        self.assertLessEqual(abs(xi_g - 0.25), 0.080)
        p_u_g = len(exc_guard) / n_obs
        v995_g = u_guard + (beta_g / xi_g) * (((p_u_g / 0.005) ** xi_g) - 1.0)
        es995_g = (v995_g + beta_g - xi_g * u_guard) / (1.0 - xi_g)
        self.assertLessEqual(abs(es995_g - _T4_ES_995) / _T4_ES_995, 0.060)

    def test_35_kupiec_exact_reproduction_power_gain_and_t5000_rejection(self) -> None:
        # 1. Exact reproduction of audit evidence: 23/1500 -> p = 0.0542
        _, p_23 = _kupiec_pof(23, 1500, 0.01)
        self.assertEqual(f"{p_23:.4f}", "0.0542")
        self.assertGreaterEqual(p_23, 0.05)

        # 2. Exact Kupiec statistical power under variance-matched Student-t(nu=4)
        power_1500 = _exact_binomial_kupiec_upper_power(1500, _P_TRUE_T4_NORMAL99, 0.01)
        power_5000 = _exact_binomial_kupiec_upper_power(5000, _P_TRUE_T4_NORMAL99, 0.01)
        self.assertLess(power_1500, 0.45)  # Confirms T=1,500 is severely underpowered (~41.7%)
        self.assertGreater(power_5000, 0.90)  # Confirms T=5,000 exceeds 90% power (~90.2%)

        # 3. Rolling 250-day Normal 99% VaR on Student-t(nu=4) at T=5,000, seed=42 rejects p < 0.05
        win = 250
        n_eval = 5000
        scale = math.sqrt((4.0 - 2.0) / 4.0)
        rng = np.random.default_rng(42)
        rets = rng.standard_t(df=4.0, size=n_eval + win) * scale

        cs1 = np.concatenate([[0.0], np.cumsum(rets)])
        cs2 = np.concatenate([[0.0], np.cumsum(rets * rets)])
        mean_w = (cs1[win:-1] - cs1[: -win - 1]) / win
        var_w = (cs2[win:-1] - cs2[: -win - 1]) / win - mean_w * mean_w
        std_w = np.sqrt(np.maximum(var_w, 1e-12) * (win / (win - 1)))
        var_roll = -(mean_w - _Z_99 * std_w)
        exc_roll = int(np.sum(-rets[win:] > var_roll))
        _, p_roll = _kupiec_pof(exc_roll, n_eval, 0.01)

        self.assertGreater(exc_roll, 65)
        self.assertLess(
            p_roll,
            0.05,
            f"Expected p < 0.05 at T=5000, got {exc_roll}/{n_eval} (p={p_roll:.4f})",
        )


@unittest.skipIf(AppTest is None, "streamlit is not installed in this environment")
@pytest.mark.apptest
class TestBatch4PagesAppTest(unittest.TestCase):
    def _assert_page_4_of_4_en_zh(self, page_path: Path) -> None:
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
            any("4/4 checks passed" in msg for msg in en_success),
            f"{page_path.name} expected '4/4 checks passed' in EN, got: {en_success}",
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
            any("4/4 项验证通过" in msg for msg in zh_success),
            f"{page_path.name} expected '4/4 项验证通过' in ZH, got: {zh_success}",
        )

    def test_34_evt_apptest_4_of_4_en_zh(self) -> None:
        self._assert_page_4_of_4_en_zh(PAGE_34)

    def test_35_var_backtesting_apptest_4_of_4_en_zh(self) -> None:
        self._assert_page_4_of_4_en_zh(PAGE_35)


if __name__ == "__main__":
    unittest.main()
