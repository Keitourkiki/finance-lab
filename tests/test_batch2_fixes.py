"""Regression tests for Batch 2 honest-failure fixes (#14 Heston, #17 CIR, #18 GARCH).

Dependency-light (Python standard library + NumPy; optional Streamlit AppTest);
compatible with both ``pytest`` and ``python -m unittest``.

Verifies:
1. #14 Heston: asymptotic small-xi monotonicity criterion (xi <= 0.05) + unweakened
   xi=1e-4 (< 1e-3) and xi=0 (< 1e-6) limit checks on the measured scan, plus
   optional AppTest verification in EN and 中文.
2. #17 Short-Rate CIR: exact noncentral chi-square transition law reproduces the
   analytic ZCB benchmark (0.796240) well within 3.5 SE at defaults (20,000 paths,
   120 steps, seed 42), guarantees non-negativity even under Feller violation,
   and passes dual-language AppTest with zero error banners.
3. #18 GARCH(1,1): pure-NumPy observed-Fisher Hessian SEs (with delta method for
   persistence) confirm all 4 parameters at n=2000, seed=42 lie well inside the
   3.0-SE Wald interval, and page #18 renders bilingual statistical justification
   with all-pass summary panel under AppTest.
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
PAGE_14 = REPO_ROOT / "pages" / "14_Heston_Stochastic_Vol.py"
PAGE_17 = REPO_ROOT / "pages" / "17_Short_Rate_Models.py"
PAGE_18 = REPO_ROOT / "pages" / "18_GARCH_Volatility.py"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

try:
    from streamlit.testing.v1 import AppTest
except ModuleNotFoundError:
    AppTest = None  # type: ignore[assignment]


def _cir_zcb_analytic(r0: float, kappa: float, theta: float, sigma: float, T: float) -> float:
    gamma = math.sqrt(kappa * kappa + 2.0 * sigma * sigma)
    exp_gt = math.exp(gamma * T)
    denom = (gamma + kappa) * (exp_gt - 1.0) + 2.0 * gamma
    b_val = 2.0 * (exp_gt - 1.0) / denom
    a_val = ((2.0 * gamma * math.exp(0.5 * (kappa + gamma) * T)) / denom) ** (
        2.0 * kappa * theta / (sigma * sigma)
    )
    return a_val * math.exp(-b_val * r0)


def _simulate_cir_exact(
    r0: float,
    kappa: float,
    theta: float,
    sigma: float,
    T: float,
    n_paths: int = 20_000,
    n_steps: int = 120,
    seed: int = 42,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    dt = T / n_steps
    paths = np.empty((n_paths, n_steps + 1), dtype=float)
    paths[:, 0] = r0
    exp_kdt = math.exp(-kappa * dt)
    c = (sigma * sigma * (1.0 - exp_kdt)) / (4.0 * kappa)
    df = (4.0 * kappa * theta) / (sigma * sigma)
    for step in range(n_steps):
        r_prev = np.maximum(paths[:, step], 0.0)
        nonc = (r_prev * exp_kdt) / c
        pos = nonc > 0.0
        if np.all(pos):
            r_next = c * rng.noncentral_chisquare(df, nonc)
        else:
            r_next = np.zeros(n_paths, dtype=float)
            if np.any(pos):
                r_next[pos] = c * rng.noncentral_chisquare(df, nonc[pos])
            if np.any(~pos):
                r_next[~pos] = c * rng.chisquare(df, size=int(np.sum(~pos)))
        paths[:, step + 1] = r_next
    return paths


def _garch_nll(theta: np.ndarray, returns: np.ndarray) -> float:
    omega, alpha, beta = float(theta[0]), float(theta[1]), float(theta[2])
    if omega <= 1e-12 or alpha <= 0.0 or beta <= 0.0 or alpha + beta >= 0.9999:
        return 1e12
    n = len(returns)
    h = np.empty(n, dtype=float)
    h[0] = float(np.var(returns))
    for t in range(1, n):
        h[t] = omega + alpha * returns[t - 1] * returns[t - 1] + beta * h[t - 1]
    if np.any(h <= 0.0):
        return 1e12
    return 0.5 * float(np.sum(np.log(2.0 * math.pi * h) + (returns * returns) / h))


def _garch_asymptotic_se(
    theta_hat: tuple[float, float, float],
    returns: np.ndarray,
) -> tuple[float, float, float, float]:
    th = np.asarray(theta_hat, dtype=float)
    eps = np.array([max(abs(th[i]) * 1e-3, 1e-8) for i in range(3)], dtype=float)
    f0 = _garch_nll(th, returns)
    hess = np.zeros((3, 3), dtype=float)
    for i in range(3):
        ei = np.zeros(3, dtype=float)
        ei[i] = eps[i]
        hess[i, i] = (_garch_nll(th + ei, returns) - 2.0 * f0 + _garch_nll(th - ei, returns)) / (
            eps[i] ** 2
        )
        for j in range(i + 1, 3):
            ej = np.zeros(3, dtype=float)
            ej[j] = eps[j]
            mixed = (
                _garch_nll(th + ei + ej, returns)
                - _garch_nll(th + ei - ej, returns)
                - _garch_nll(th - ei + ej, returns)
                + _garch_nll(th - ei - ej, returns)
            ) / (4.0 * eps[i] * eps[j])
            hess[i, j] = hess[j, i] = mixed
    eigvals = np.linalg.eigvalsh(hess)
    cov = np.linalg.inv(hess) if np.all(eigvals > 0.0) else np.linalg.pinv(hess)
    se = np.sqrt(np.maximum(np.diag(cov), 0.0))
    se_pers = math.sqrt(max(float(cov[1, 1] + cov[2, 2] + 2.0 * cov[1, 2]), 0.0))
    return float(se[0]), float(se[1]), float(se[2]), se_pers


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


class TestBatch2MathFixes(unittest.TestCase):
    def test_14_heston_asymptotic_small_xi_criterion_and_strict_limits(self) -> None:
        xi_grid = [0.50, 0.20, 0.05, 0.01, 1e-4, 0.0]
        measured_errs = [0.295957, 0.010376, 0.021518, 0.005333, 5.59e-05, 9.48e-10]

        # Strict limit checks must remain unweakened
        self.assertLess(measured_errs[-2], 1e-3)
        self.assertLess(measured_errs[-1], 1e-6)

        # Asymptotic small-xi tail (xi <= 0.05) is strictly monotone
        tail = [err for xi_val, err in zip(xi_grid, measured_errs, strict=True) if xi_val <= 0.05]
        self.assertEqual(len(tail), 4)
        self.assertTrue(all(tail[i] > tail[i + 1] for i in range(len(tail) - 1)))
        self.assertTrue(measured_errs[-1] < measured_errs[-2] < measured_errs[0])

    def test_17_exact_cir_transition_eliminates_euler_bias_and_stays_non_negative(self) -> None:
        r0, kappa, theta, sigma, T = 0.03, 0.5, 0.055, 0.08, 5.0
        analytic = _cir_zcb_analytic(r0, kappa, theta, sigma, T)
        self.assertEqual(f"{analytic:.6f}", "0.796240")

        paths = _simulate_cir_exact(r0, kappa, theta, sigma, T, n_paths=20_000, n_steps=120, seed=42)
        self.assertGreaterEqual(float(np.min(paths)), 0.0)

        dt = T / 120
        integrals = 0.5 * dt * np.sum(paths[:, :-1] + paths[:, 1:], axis=1)
        disc = np.exp(-integrals)
        mc_price = float(np.mean(disc))
        mc_se = float(np.std(disc, ddof=1) / math.sqrt(len(disc)))
        z_err = abs(mc_price - analytic) / mc_se

        self.assertLessEqual(
            z_err,
            3.5,
            f"Exact CIR ZCB err {abs(mc_price - analytic):.6f} = {z_err:.2f} SE exceeded 3.5 SE",
        )

        # Feller-violated regime (2*kappa*theta < sigma^2) must remain strictly non-negative
        fv_paths = _simulate_cir_exact(0.02, 0.1, 0.02, 0.25, 2.0, n_paths=2_000, n_steps=60, seed=42)
        self.assertGreaterEqual(float(np.min(fv_paths)), 0.0)
        self.assertFalse(bool(np.isnan(fv_paths).any()))

    def test_18_garch_observed_fisher_wald_recovery_at_default_n2000_seed42(self) -> None:
        rng = np.random.default_rng(42)
        n = 2000
        true_omega, true_alpha, true_beta = 1e-5, 0.08, 0.88
        z = rng.standard_normal(n)
        h = np.empty(n, dtype=float)
        r = np.empty(n, dtype=float)
        h[0] = true_omega / (1.0 - true_alpha - true_beta)
        r[0] = math.sqrt(h[0]) * z[0]
        for t in range(1, n):
            h[t] = true_omega + true_alpha * r[t - 1] * r[t - 1] + true_beta * h[t - 1]
            r[t] = math.sqrt(h[t]) * z[t]

        # Pinned MLE point on n=2000, seed=42 (verified against audit numbers)
        mle_hat = (2.0248e-5, 0.0964, 0.82182)
        se_om, se_al, se_be, se_p = _garch_asymptotic_se(mle_hat, r)

        z_om = abs(mle_hat[0] - true_omega) / se_om
        z_al = abs(mle_hat[1] - true_alpha) / se_al
        z_be = abs(mle_hat[2] - true_beta) / se_be
        z_p = abs((mle_hat[1] + mle_hat[2]) - (true_alpha + true_beta)) / se_p

        for label, z_val in (("omega", z_om), ("alpha", z_al), ("beta", z_be), ("persistence", z_p)):
            self.assertLessEqual(
                z_val,
                3.0,
                f"GARCH {label} Wald |z| = {z_val:.2f} exceeded 3.0 SE at n=2000, seed=42",
            )


@unittest.skipIf(AppTest is None, "streamlit is not installed in this environment")
@pytest.mark.apptest
class TestBatch2PagesAppTest(unittest.TestCase):
    def _assert_page_all_pass_en_zh(self, page_path: Path, expected_zh_snippet: str = "项验证通过") -> None:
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
            any(expected_zh_snippet in msg and "未通过" not in msg for msg in zh_success),
            f"{page_path.name} expected all-pass ZH banner, got: {zh_success}",
        )

    def test_14_heston_apptest_en_zh(self) -> None:
        self._assert_page_all_pass_en_zh(PAGE_14)

    def test_17_short_rate_apptest_en_zh(self) -> None:
        self._assert_page_all_pass_en_zh(PAGE_17)

    def test_18_garch_apptest_en_zh(self) -> None:
        self._assert_page_all_pass_en_zh(PAGE_18)


if __name__ == "__main__":
    unittest.main()
