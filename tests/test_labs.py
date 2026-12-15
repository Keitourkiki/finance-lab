"""Verification tests: each lab's core formulas vs independent references."""

import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest

PAGES = Path(__file__).resolve().parent.parent / "pages"


def load(name, filename):
    spec = importlib.util.spec_from_file_location(name, PAGES / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def greeks():
    return load("greeks_page", "2_Greeks_Sensitivity.py")


@pytest.fixture(scope="module")
def portfolio():
    return load("portfolio_page", "3_Portfolio_Risk.py")


@pytest.fixture(scope="module")
def bond():
    return load("bond_page", "4_Bond_Pricing_Yield.py")


# --- Greeks lab -------------------------------------------------------------

def test_bs_prices(greeks):
    assert greeks.bs_price(100, 100, 1.0, 0.05, 0.20, "call") == pytest.approx(10.4506, abs=5e-5)
    assert greeks.bs_price(100, 100, 1.0, 0.05, 0.20, "put") == pytest.approx(5.5735, abs=5e-5)
    assert greeks.bs_price(42, 40, 0.5, 0.10, 0.20, "call") == pytest.approx(4.7594, abs=5e-5)


def test_greeks_values_and_finite_differences(greeks):
    raw = greeks.bs_greeks_raw(100, 100, 1.0, 0.05, 0.20, "call")
    assert raw["delta"] == pytest.approx(0.6368, abs=5e-5)
    assert raw["gamma"] == pytest.approx(0.0188, abs=5e-5)
    assert raw["vega"] == pytest.approx(37.5240, abs=5e-3)
    fd, _ = greeks.finite_diff_greeks_raw(100, 100, 1.0, 0.05, 0.20, "call")
    for key in ["delta", "gamma", "vega", "theta", "rho"]:
        rel = abs(fd[key] - raw[key]) / max(abs(raw[key]), 1e-12)
        assert rel < 1e-4, key


# --- Portfolio lab ----------------------------------------------------------

def test_portfolio_analytic(portfolio):
    w = np.array([0.6, 0.4])
    mus = np.array([0.08, 0.04])
    sigs = np.array([0.18, 0.07])
    corr = np.array([[1.0, 0.20], [0.20, 1.0]])
    ana = portfolio.analytic_portfolio_metrics(w, mus, sigs, corr, 100.0, 1.0)
    # hand-computed: .36*.0324 + .16*.0049 + 2*.6*.4*.2*.18*.07 = .0136576
    assert ana["var_p"] == pytest.approx(0.0136576, abs=1e-9)
    assert ana["mu_p"] == pytest.approx(0.064, abs=1e-9)
    assert float(sum(ana["ctr"])) == pytest.approx(ana["vol_p"], abs=1e-9)


def test_portfolio_benchmarks(portfolio):
    w = np.array([0.5, 0.5])
    mus = np.array([0.08, 0.08])
    sigs = np.array([0.20, 0.20])
    div = portfolio.analytic_portfolio_metrics(w, mus, sigs, np.eye(2), 100.0, 1.0)
    assert div["vol_p"] == pytest.approx(math.sqrt(0.02), abs=1e-9)
    perf = portfolio.analytic_portfolio_metrics(w, mus, sigs, np.ones((2, 2)), 100.0, 1.0)
    assert perf["vol_p"] == pytest.approx(0.20, abs=1e-9)


# --- Bond lab ---------------------------------------------------------------

def test_bond_prices(bond):
    assert bond.bond_price(1000, 0.05, 10, 0.06, 2) == pytest.approx(925.6126, abs=1e-3)
    assert bond.bond_price(1000, 0.05, 10, 0.05, 2) == pytest.approx(1000.0, abs=1e-9)
    assert bond.bond_price(1000, 0.06, 2, 0.10, 1) == pytest.approx(930.5785123967, abs=1e-6)


def test_bond_ytm_round_trip(bond):
    ytm, _, _, converged = bond.ytm_from_price_bisection(930.5785123967, 1000, 0.06, 2, 1)
    assert converged
    assert ytm == pytest.approx(0.10, abs=1e-8)
    assert bond.bond_price(1000, 0.06, 2, ytm, 1) == pytest.approx(930.5785123967, abs=1e-6)


def test_bond_duration(bond):
    metrics = bond.bond_risk_metrics(1000, 0.05, 10, 0.06, 2)
    independent = float(sum(t * pv for t, pv in zip(metrics["times"], metrics["pvs"])) / metrics["price"])
    assert metrics["mac_dur"] == pytest.approx(independent, abs=1e-9)
    zero = bond.bond_risk_metrics(1000, 0.0, 10, 0.05, 2)
    assert zero["mac_dur"] == pytest.approx(10.0, abs=1e-9)
