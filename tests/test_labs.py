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
    independent = float(
        sum(t * pv for t, pv in zip(metrics["times"], metrics["pvs"], strict=True))
        / metrics["price"]
    )
    assert metrics["mac_dur"] == pytest.approx(independent, abs=1e-9)
    zero = bond.bond_risk_metrics(1000, 0.0, 10, 0.05, 2)
    assert zero["mac_dur"] == pytest.approx(10.0, abs=1e-9)


# --- Implied volatility lab ---------------------------------------------------

@pytest.fixture(scope="module")
def ivlab():
    return load("iv_page", "5_Implied_Volatility.py")


def test_iv_recovery(ivlab):
    price = ivlab.bs_price(100, 100, 1.0, 0.05, 0.20, "call")
    assert price == pytest.approx(10.4506, abs=5e-5)
    bis = ivlab.solve_iv_bisection(price, 100, 100, 1.0, 0.05, "call")
    new = ivlab.solve_iv_newton(price, 100, 100, 1.0, 0.05, "call")
    assert bis["iv"] == pytest.approx(0.20, abs=1e-6)
    assert new["iv"] == pytest.approx(0.20, abs=1e-6)
    assert new["iterations"] < bis["iterations"]
    put_price = ivlab.bs_price(90, 110, 0.5, 0.03, 0.35, "put")
    assert ivlab.solve_iv_bisection(put_price, 90, 110, 0.5, 0.03, "put")["iv"] == pytest.approx(0.35, abs=1e-6)


@pytest.mark.parametrize("spot", [100, 10000])
def test_iv_lab_checks_price_tolerance_and_reports_last_evaluation(ivlab, spot):
    price = 10.4506 * spot / 100
    for solve in (ivlab.solve_iv_bisection, ivlab.solve_iv_newton):
        result = solve(price, spot, spot, 1, 0.05, tol=1e-8)
        assert result["converged"]
        assert result["round_trip_error"] <= 1e-8
        assert result["iv"] == result["history"][-1]["sigma"]
        failed = solve(price, spot, spot, 1, 0.05, max_iter=1)
        assert failed["status"] == "max_iter_reached"
        assert not failed["converged"] and failed["iv"] is None


@pytest.mark.apptest
def test_iv_lab_iteration_warning_in_both_languages():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(PAGES / "5_Implied_Volatility.py")).run(timeout=45)
    at.number_input(key="inp_max_iter").set_value(10).run(timeout=45)
    assert not at.exception
    assert any("in 10 steps" in w.value for w in at.warning)
    assert any("Iteration limit reached" in m.value for m in at.markdown)
    # Edit a slider and change language together. Streamlit 1.50 can
    # otherwise discard both the live edit and the default tolerance.
    at.slider(key="inp_nr_guess_pct").set_value(37.0)
    at.radio(key="lang").set_value("zh").run(timeout=45)
    assert not at.exception
    assert any("10 次迭代" in w.value for w in at.warning)
    assert any("达到迭代上限" in m.value for m in at.markdown)
    assert at.slider(key="inp_nr_guess_pct").value == 37.0
    assert at.select_slider(key="inp_tol_exp").value == -8
    at.radio(key="lang").set_value("en").run(timeout=45)
    assert not at.exception
    assert at.slider(key="inp_nr_guess_pct").value == 37.0
    assert at.select_slider(key="inp_tol_exp").value == -8


# --- Binomial tree lab --------------------------------------------------------

@pytest.fixture(scope="module")
def tree():
    return load("tree_page", "6_Binomial_Tree.py")


def test_binomial_convergence_and_parity(tree):
    bs = tree.bs_price(100, 100, 1.0, 0.05, 0.20, "call")
    errs = [abs(tree.crr_price(100, 100, 1.0, 0.05, 0.20, n, "call", "european")["price"] - bs) for n in (50, 500)]
    assert errs[1] < errs[0] and errs[1] < 0.01
    eu_put = tree.crr_price(100, 100, 1.0, 0.05, 0.20, 200, "put", "european")["price"]
    am_put = tree.crr_price(100, 100, 1.0, 0.05, 0.20, 200, "put", "american")["price"]
    assert am_put >= eu_put
    call = tree.crr_price(100, 100, 1.0, 0.05, 0.20, 200, "call", "european")["price"]
    assert call - eu_put == pytest.approx(100 - 100 * math.exp(-0.05), abs=1e-6)


# --- Yield curve fitting lab --------------------------------------------------

@pytest.fixture(scope="module")
def curve():
    return load("curve_page", "7_Yield_Curve_Fitting.py")


def test_nelson_siegel_recovery(curve):
    tenors, clean, noisy, _ = curve.generate_synthetic_yields()
    fit = curve.fit_nelson_siegel(tenors, clean)
    true = curve.SYNTHETIC_TRUE_PARAMS
    assert fit["beta0"] == pytest.approx(true["beta0"], abs=1e-8)
    assert fit["beta1"] == pytest.approx(true["beta1"], abs=1e-8)
    assert fit["beta2"] == pytest.approx(true["beta2"], abs=1e-8)
    assert fit["lam"] == pytest.approx(true["lam"], abs=1e-6)
    mono = curve.check_discount_monotonicity(fit["beta0"], fit["beta1"], fit["beta2"], fit["lam"])
    assert mono["is_monotone"]
    for t in (1.0, 5.0, 10.0):
        y = curve.nelson_siegel_yield(t, fit["beta0"], fit["beta1"], fit["beta2"], fit["lam"])
        d = curve.nelson_siegel_discount(t, fit["beta0"], fit["beta1"], fit["beta2"], fit["lam"])
        assert d == pytest.approx(math.exp(-y * t), abs=1e-12)


# --- Option strategies lab ----------------------------------------------------

@pytest.fixture(scope="module")
def strat():
    return load("strat_page", "8_Option_Strategies.py")


def test_straddle_payoff_and_value(strat):
    legs = strat.build_strategy_preset("straddle", 100, 1.0, 0.05, 0.20)
    for spot in (80.0, 100.0, 120.0):
        assert strat.strategy_expiry_payoff(spot, legs) == pytest.approx(abs(spot - 100), abs=1e-9)
    piecewise = strat.build_analytic_piecewise_payoff(legs)
    for spot in (85.0, 95.0, 105.0, 115.0):
        assert strat.evaluate_piecewise(spot, piecewise) == pytest.approx(
            strat.strategy_expiry_payoff(spot, legs), abs=1e-9
        )
    value = strat.strategy_bs_value(100, legs, 1.0, 0.05, 0.20)
    leg_sum = sum(
        leg["quantity"] * strat.bs_price(100, leg["strike"], 1.0, 0.05, 0.20, leg["option_type"])
        for leg in legs
    )
    assert value == pytest.approx(leg_sum, abs=1e-9)
    assert value == pytest.approx(10.4506 + 5.5735, abs=1e-3)


# --- Efficient frontier lab ---------------------------------------------------

@pytest.fixture(scope="module")
def frontier():
    return load("frontier_page", "9_Efficient_Frontier.py")


def test_frontier_analytic_vs_kkt(frontier):
    mu = np.array([0.08, 0.04, 0.12])
    vols = np.array([0.18, 0.07, 0.25])
    corr = np.array([[1, 0.2, 0.3], [0.2, 1, 0.1], [0.3, 0.1, 1.0]])
    cov = frontier.build_covariance_matrix(vols, corr)
    model = frontier.solve_markowitz_analytic(mu, cov)
    w = np.asarray(frontier.frontier_portfolio_analytic(0.08, model, cov)["weights"])
    assert w.sum() == pytest.approx(1.0, abs=1e-9)
    assert float(w @ mu) == pytest.approx(0.08, abs=1e-9)
    w_kkt, _ = frontier.frontier_portfolio_kkt(0.09, mu, cov)
    w_ana = np.asarray(frontier.frontier_portfolio_analytic(0.09, model, cov)["weights"])
    assert np.max(np.abs(w_ana - np.asarray(w_kkt))) < 1e-9
    assert model["var_mvp_analytic"] <= min(vols**2)


def test_two_asset_closed_form(frontier):
    two = frontier.two_asset_closed_form(0.08, 0.04, 0.18, 0.07, 0.2, 0.02)
    s1, s2, rho = 0.18, 0.07, 0.2
    w1 = (s2**2 - rho * s1 * s2) / (s1**2 + s2**2 - 2 * rho * s1 * s2)
    assert two["w1_mvp"] == pytest.approx(w1, abs=1e-12)


# --- Finite difference PDE lab ------------------------------------------------

@pytest.fixture(scope="module")
def pde():
    return load("pde_page", "10_Finite_Difference_PDE.py")


def test_pde_convergence(pde):
    bs = pde.bs_price_scalar(100, 100, 1.0, 0.05, 0.20, "call")
    assert bs == pytest.approx(10.4506, abs=5e-5)
    errs = []
    for m, n in ((100, 100), (200, 200), (400, 400)):
        res = pde.solve_bs_pde(100, 100, 1.0, 0.05, 0.20, m, n, "call", "european", "crank_nicolson")
        errs.append(abs(res["price"] - bs))
    assert errs[2] < errs[1] < errs[0] and errs[2] < 0.005


def test_pde_american_put_premium(pde):
    eu = pde.solve_bs_pde(100, 100, 1.0, 0.05, 0.20, 200, 200, "put", "european", "crank_nicolson")["price"]
    am = pde.solve_bs_pde(100, 100, 1.0, 0.05, 0.20, 200, 200, "put", "american", "crank_nicolson")["price"]
    assert am >= eu
    assert eu == pytest.approx(5.5735, abs=0.01)


# --- Exotic options lab -------------------------------------------------------

@pytest.fixture(scope="module")
def exotic():
    return load("exotic_page", "11_Exotic_Options.py")


def test_geometric_asian_mc_vs_closed_form(exotic):
    res = exotic.price_asian_mc(100, 100, 1.0, 0.05, 0.20, 252, 20000, "call")
    assert abs(res["geom_mc"] - res["geom_exact_disc"]) < 3 * res["geom_se"]
    assert res["arith_cv_price"] <= res["vanilla_exact"]
    assert res["arith_cv_se"] < res["arith_av_se"]


def test_barrier_limits(exotic):
    vanilla = exotic.bs_price(100, 100, 1.0, 0.05, 0.20, "call")
    far = exotic.barrier_call_closed_form(100, 100, 10000.0, 1.0, 0.05, 0.20, "up_and_out")
    assert far == pytest.approx(vanilla, abs=1e-6)
    near = exotic.barrier_call_closed_form(100, 100, 130.0, 1.0, 0.05, 0.20, "up_and_out")
    assert 0 < near < vanilla


# --- Interest rate swaps lab --------------------------------------------------

@pytest.fixture(scope="module")
def swaps():
    return load("swaps_page", "12_Interest_Rate_Swaps.py")


def test_flat_curve_par_swap(swaps):
    curve = swaps.build_curve([0.5, 1, 2, 3, 5, 7, 10], [0.05] * 7, "par_bootstrap", 2)
    res = swaps.price_vanilla_swap(curve, 1_000_000, 0.05, 5, 2, "payer")
    assert res["par_rate"] == pytest.approx(0.05, abs=1e-9)
    assert abs(res["npv"]) < 1e-3
    assert res["pv_flt_cf"] == pytest.approx(res["pv_flt_identity"], abs=1e-6)
    df5 = swaps.curve_discount_factor(curve, 5.0)
    assert res["pv_flt_identity"] == pytest.approx(1_000_000 * (1 - df5), abs=1e-3)


# --- Merton credit risk lab ---------------------------------------------------

@pytest.fixture(scope="module")
def merton():
    return load("merton_page", "13_Merton_Credit_Risk.py")


def test_merton_calibration_round_trip(merton):
    cal = merton.calibrate_merton_bisection(40, 0.40, 70, 1.0, 0.05)
    assert cal["converged"]
    assert cal["err_E"] < 1e-8
    equity = merton.bs_call_price(cal["V0"], 70, 1.0, 0.05, cal["sigma_V"])
    assert equity == pytest.approx(40.0, abs=1e-6)
    fwd = merton.merton_forward(cal["V0"], cal["sigma_V"], 70, 1.0, 0.05)
    total = fwd["equity"] + fwd["debt"] if isinstance(fwd, dict) else None
    if total is not None:
        assert total == pytest.approx(cal["V0"], abs=1e-6)


# --- Black-Litterman lab ------------------------------------------------------

@pytest.fixture(scope="module")
def blab():
    return load("bl_page", "15_Black_Litterman.py")


def test_black_litterman_limits(blab):
    vols = np.array([0.18, 0.07, 0.25, 0.15, 0.20])
    corr = np.eye(5) + 0.2 * (np.ones((5, 5)) - np.eye(5))
    cov = blab.build_covariance_matrix(vols, corr)
    w_mkt = np.array([0.3, 0.2, 0.2, 0.15, 0.15])
    pi = blab.equilibrium_implied_returns(2.5, cov, w_mkt)
    recovered = np.asarray(blab.optimize_mv_weights(pi, cov, 2.5, True))
    assert np.max(np.abs(recovered - w_mkt)) < 1e-9
    views = [{"active": True, "a": 0, "b": 1, "vtype": "absolute", "q_pct": 10.0, "conf_pct": 50.0}]
    for conf, want in ((0.0, pi[0]), (1.0, 0.10)):
        pack = blab.build_view_matrices(views, 5, 0.05, cov, confidence_override=conf)
        mu = np.asarray(blab.solve_black_litterman(pi, cov, 0.05, 2.5, pack)["mu_bl"])
        assert mu[0] == pytest.approx(want, abs=1e-9)


# --- Longstaff-Schwartz lab ---------------------------------------------------

@pytest.fixture(scope="module")
def lsm():
    return load("lsm_page", "16_Longstaff_Schwartz.py")


def test_lsm_against_tree_benchmark(lsm):
    bench = lsm.crr_put_benchmark(36, 40, 1.0, 0.06, 0.20, 2000)
    res = lsm.price_american_put_lsm(36, 40, 1.0, 0.06, 0.20, n_steps=50, n_paths=50000)
    assert res["am_price"] >= res["eu_mc_price"]
    assert abs(res["am_price"] - bench["am_price"]) < 3 * res["am_se"] + 0.01
    assert bench["eu_price"] == pytest.approx(lsm.bs_put_price(36, 40, 1.0, 0.06, 0.20), abs=1e-3)


# --- Heston lab ---------------------------------------------------------------

@pytest.fixture(scope="module")
def heston():
    return load("heston_page", "14_Heston_Stochastic_Vol.py")


def test_heston_lewis_matches_gil_pelaez(heston):
    for xi in (0.005, 0.3):
        lewis = heston.heston_price_lewis(100, 100, 1.0, 0.05, 0.04, 0.04, 2.0, xi, -0.7, "call")
        gp = heston.heston_price_gil_pelaez(100, 100, 1.0, 0.05, 0.04, 0.04, 2.0, xi, -0.7, "call")
        assert abs(lewis - gp) < 1e-6


def test_heston_zero_vol_of_vol_limit(heston):
    lewis = heston.heston_price_lewis(100, 100, 1.0, 0.05, 0.04, 0.04, 2.0, 1e-4, -0.7, "call")
    assert lewis == pytest.approx(10.4506, abs=1e-3)
    mc = heston.heston_mc_full_truncation(100, 100, 1.0, 0.05, 0.04, 0.04, 2.0, 0.3, -0.7, n_paths=40000, n_steps=100)
    gp = heston.heston_price_gil_pelaez(100, 100, 1.0, 0.05, 0.04, 0.04, 2.0, 0.3, -0.7, "call")
    assert abs(mc["call_price"] - gp) < 3 * mc["call_se"] + 0.02


# --- Short-rate models lab ----------------------------------------------------

@pytest.fixture(scope="module")
def shortrate():
    return load("shortrate_page", "17_Short_Rate_Models.py")


def test_vasicek_mc_vs_analytic(shortrate):
    analytic = shortrate.vasicek_bond_price(0.03, 5, 0.5, 0.05, 0.01)
    mc = shortrate.simulate_vasicek_mc(0.03, 5, 0.5, 0.05, 0.01, n_steps=120, n_paths=20000)
    assert abs(mc["bond_mc"] - analytic) < 5 * mc["bond_se"] + 1e-4
    assert shortrate.vasicek_yield(0.03, 30, 0.5, 0.05, 0.01) == pytest.approx(
        shortrate.vasicek_long_run_yield(0.5, 0.05, 0.01), abs=2e-3
    )


def test_cir_nonnegative_and_price(shortrate):
    mc = shortrate.simulate_cir_mc(0.03, 5, 0.5, 0.05, 0.08, n_steps=120, n_paths=20000)
    assert mc["min_rate"] >= 0
    analytic = shortrate.cir_bond_price(0.03, 5, 0.5, 0.05, 0.08)
    assert abs(mc["bond_mc"] - analytic) < 0.002


# --- GARCH lab ----------------------------------------------------------------

@pytest.fixture(scope="module")
def garch():
    return load("garch_page", "18_GARCH_Volatility.py")


def test_garch_parameter_recovery(garch):
    sim = garch.simulate_garch11(2000, 0.00002, 0.08, 0.90)
    fit = garch.fit_garch11_mle(tuple(np.asarray(sim["returns"])))
    assert fit["alpha"] == pytest.approx(0.08, abs=0.03)
    assert fit["beta"] == pytest.approx(0.90, abs=0.05)
    ll_true = garch.garch11_log_likelihood(np.asarray(sim["returns"]), 0.00002, 0.08, 0.90)
    assert fit["ll"] >= ll_true - 1.0
    assert garch.unconditional_variance(0.00002, 0.08, 0.90) == pytest.approx(0.001, abs=1e-12)


# --- Risk-neutral density lab -------------------------------------------------

@pytest.fixture(scope="module")
def rnd():
    return load("rnd_page", "19_Risk_Neutral_Density.py")


def test_rnd_integral_and_forward(rnd):
    forward = 100 * math.exp(0.05)
    strikes = np.linspace(70, 140, 15)
    ivs = rnd.sabr_hagan_iv(forward, strikes, 1.0, 0.20, 0.5, -0.3, 0.4)
    svi = rnd.fit_svi_smile(strikes, ivs, forward, 1.0)
    dens = rnd.extract_breeden_litzenberger_rnd(100, 1.0, 0.05, svi, 0.20)
    assert dens["integral"] == pytest.approx(1.0, abs=0.01)
    assert dens["mean"] == pytest.approx(forward, abs=0.5)
    assert dens["min_pdf"] >= 0
    repriced = rnd.reprice_options_from_rnd(strikes, dens, 1.0, 0.05)
    calls = np.array([rnd.bs_call_price(100, k, 1.0, 0.05, iv) for k, iv in zip(strikes, ivs, strict=True)])
    rep = np.asarray(repriced["call_prices"] if isinstance(repriced, dict) else repriced)
    if rep.ndim == 2:
        rep = rep[0]
    assert np.max(np.abs(rep - calls)) < 0.05


# --- Jump-diffusion lab -------------------------------------------------------

@pytest.fixture(scope="module")
def jumpdiff():
    return load("jumpdiff_page", "20_Merton_Jump_Diffusion.py")


def test_jump_diffusion_limits(jumpdiff):
    series0 = jumpdiff.merton_series_price(100, 100, 1, 0.05, 0, 0.2, 0.0, -0.1, 0.3)
    assert series0 == pytest.approx(10.4506, abs=1e-3)
    series = jumpdiff.merton_series_price(100, 100, 1, 0.05, 0, 0.2, 0.5, -0.1, 0.3)
    mc = jumpdiff.merton_mc_price(100, 100, 1, 0.05, 0, 0.2, 0.5, -0.1, 0.3, 100000)
    assert abs(mc["call_price"] - series) < 3 * mc["call_se"] + 0.02


# --- Gaussian copula CDO lab --------------------------------------------------

@pytest.fixture(scope="module")
def copula():
    return load("copula_page", "21_Gaussian_Copula_CDO.py")


def test_copula_tranche_adding_up(copula):
    sa = copula.semi_analytic_tranches(100, 0.05, 0.4, 0.3, 0.03, 0.07)
    assert sa["el_eq"] + sa["el_mz"] + sa["el_sn"] == pytest.approx(sa["el_port"], abs=1e-9)
    assert sa["el_port"] == pytest.approx(0.05 * 0.6, abs=1e-9)
    mc = copula.mc_gaussian_copula_tranches(100, 0.05, 0.4, 0.3, 0.03, 0.07, 200000)
    assert abs(mc["el_sn"] - sa["el_sn"]) < 3 * mc["se_sn"] + 0.001
    lo = copula.semi_analytic_tranches(100, 0.05, 0.4, 0.0, 0.03, 0.07)
    hi = copula.semi_analytic_tranches(100, 0.05, 0.4, 0.6, 0.03, 0.07)
    assert hi["el_sn"] > lo["el_sn"]
    assert hi["el_eq"] < lo["el_eq"]


# --- Variance swap lab --------------------------------------------------------

@pytest.fixture(scope="module")
def varswap():
    return load("varswap_page", "22_Variance_Swaps.py")


def test_variance_swap_flat_vol(varswap):
    rep = varswap.replicate_variance_swap(100.0, 0.05, 0.0, 1.0, 0.20, 0.0, 0.0, 400, 6.0)
    assert rep["k_var"] == pytest.approx(0.04, abs=1e-6)
    smile = varswap.replicate_variance_swap(100.0, 0.05, 0.0, 1.0, 0.20, -0.1, 0.3, 400, 6.0)
    assert smile["k_var"] > rep["k_var"]
    mc = varswap.simulate_bs_mc(100.0, 0.05, 0.0, 0.20, 1.0, 50000, 252, 42)
    assert abs(mc["mc_kvar"] - 0.04) < 3 * mc["mc_se"] + 0.002


# --- SABR lab -----------------------------------------------------------------

@pytest.fixture(scope="module")
def sabr():
    return load("sabr_page", "23_SABR_Model.py")


def test_sabr_calibration_recovery(sabr):
    strikes = np.linspace(80, 120, 9)
    ivs = sabr.hagan_implied_vol(strikes, 100.0, 1.0, 0.25, 0.5, -0.3, 0.4)
    cal = sabr.calibrate_sabr_least_squares(tuple(strikes), tuple(ivs), 100.0, 1.0, 0.5)
    assert cal["alpha"] == pytest.approx(0.25, abs=1e-6)
    assert cal["rho"] == pytest.approx(-0.3, abs=1e-6)
    assert cal["nu"] == pytest.approx(0.4, abs=1e-6)
    atm = sabr.hagan_implied_vol(np.array([100.0]), 100.0, 1.0, 0.25, 0.5, -0.3, 0.4)[0]
    assert atm == pytest.approx(sabr.hagan_atm_vol(100.0, 1.0, 0.25, 0.5, -0.3, 0.4), abs=1e-9)


# --- Kelly lab ----------------------------------------------------------------

@pytest.fixture(scope="module")
def kelly():
    return load("kelly_page", "24_Kelly_Criterion.py")


def test_kelly_formulas(kelly):
    f_star, _ = kelly.binary_kelly_analytic(0.55, 1.0)
    assert f_star == pytest.approx(0.55 - 0.45 / 1.0, abs=1e-12)
    assert kelly.binary_kelly_numeric(0.55, 1.0) == pytest.approx(f_star, abs=1e-6)
    assert kelly.normal_kelly_analytic(0.08, 0.02, 0.20) == pytest.approx(1.5, abs=1e-12)
    g_full = kelly.binary_growth_rate(np.array([f_star]), 0.55, 1.0)[0]
    g_half = kelly.binary_growth_rate(np.array([f_star / 2]), 0.55, 1.0)[0]
    assert g_full > g_half > 0


# --- Pairs trading lab --------------------------------------------------------

@pytest.fixture(scope="module")
def pairs():
    return load("pairs_page", "25_Pairs_Trading.py")


def test_pairs_cointegration(pairs):
    sim = pairs.simulate_cointegrated_pair(750, 1.5, 5.0, 0.01, 0.0002, 10.0, 1.0, 42)
    ols = pairs.ols_hedge_ratio(sim["p_a"], sim["p_b"])
    assert abs(ols["beta_hat"] - 1.5) < 3 * ols["se_beta"]
    spread = sim["p_a"] - ols["beta_hat"] * sim["p_b"] - ols["alpha_hat"]
    adf = pairs.adf_test_numpy(spread, 1)
    assert adf["t_stat"] < -3.4
    bt = pairs.backtest_pairs_zscore(sim["p_a"], sim["p_b"], ols["alpha_hat"], ols["beta_hat"], 60, 2.0, 0.5, 4.0, 5.0)
    assert bt["max_bs_err"] < 1e-6
    assert bt["max_flow_err"] < 1e-6


# --- Real options lab ---------------------------------------------------------

@pytest.fixture(scope="module")
def realopt():
    return load("realopt_page", "26_Real_Options.py")


def test_real_options_trigger(realopt):
    import math as _m
    b = 0.5 - 0.75 + _m.sqrt(0.0625 + 2.5)
    assert realopt.dixit_pindyck_perpetual_trigger(100.0, 0.05, 0.02, 0.20) == pytest.approx(b / (b - 1) * 100, abs=1e-9)
    v = realopt.value_deferral_lattice(120.0, 100.0, 0.05, 0.02, 0.20, 5.0, 200)
    assert v["option_value"] >= 20.0
    trig = realopt.find_deferral_trigger(100.0, 0.05, 0.02, 0.20, 5.0, 200)
    assert 100.0 < trig < realopt.dixit_pindyck_perpetual_trigger(100.0, 0.05, 0.02, 0.20)


# --- Futures hedging lab ------------------------------------------------------

@pytest.fixture(scope="module")
def hedging():
    return load("hedging_page", "27_Futures_Hedging.py")


def test_hedge_ratio_recovery(hedging):
    sim = hedging.simulate_spot_futures_returns(1000, 0.20, 0.25, 0.8, 0.22, 0.6, 42)
    ols = hedging.ols_min_var_hedge(sim["r_s"], sim["r_f"])
    assert abs(ols["h_hat"] - 0.8 * 0.20 / 0.25) < 3 * ols["se_h"]
    assert ols["identity_abs_err"] < 1e-15
    assert ols["he_is"] == pytest.approx(ols["r2"], abs=1e-9)


# --- Portfolio insurance lab --------------------------------------------------

@pytest.fixture(scope="module")
def cppi():
    return load("cppi_page", "28_Portfolio_Insurance.py")


def test_cppi_floor(cppi):
    paths = cppi.simulate_asset_paths(100.0, 0.05, 0.20, 1.0, 2000, 252, 42)
    res = cppi.run_cppi_on_paths(paths["s_paths"], 100.0, 90.0, 0.02, 1.0, 4.0)
    w_term = np.asarray(res["w_term"])
    assert w_term.min() >= 90.0 - 0.5
    assert res["max_mult_err"] < 1e-9


# --- Convertible bonds lab ----------------------------------------------------

@pytest.fixture(scope="module")
def convbond():
    return load("convbond_page", "29_Convertible_Bonds.py")


def test_convertible_limits(convbond):
    floor = convbond.analytic_straight_bond_floor(100.0, 0.03, 2, 5.0, 0.03, 0.01)
    low = convbond.price_convertible_tf(1.0, 100.0, 0.03, 2, 5.0, 1.0, 0.03, 0.0, 0.25, 0.01, 200)
    assert low["price"] == pytest.approx(floor, abs=1e-6)
    high = convbond.price_convertible_tf(500.0, 100.0, 0.03, 2, 5.0, 1.0, 0.03, 0.0, 0.25, 0.01, 200)
    assert high["price"] > 500.0
    mid = convbond.price_convertible_tf(50.0, 100.0, 0.03, 2, 5.0, 1.0, 0.03, 0.0, 0.25, 0.01, 200)
    assert mid["price"] >= max(floor, 50.0) - 1e-9


# --- CDS hazard rate lab ------------------------------------------------------

@pytest.fixture(scope="module")
def cds():
    return load("cds_page", "30_CDS_Hazard_Rate.py")


def test_cds_bootstrap_reprice(cds):
    tenors = (1.0, 3.0, 5.0, 7.0, 10.0)
    spreads = (0.008, 0.010, 0.012, 0.013, 0.014)
    boot = cds.bootstrap_hazard_curve(tenors, spreads, 0.03, 0.4)
    assert boot["max_reprice_err"] < 1e-10
    lams = tuple(boot["lambdas"]) if "lambdas" in boot else tuple(boot["hazards"])
    surv = cds.survival_prob_array(np.linspace(0, 10, 21), tenors, lams)
    assert np.all(np.diff(surv) <= 1e-12)


# --- Caps & floors lab --------------------------------------------------------

@pytest.fixture(scope="module")
def caps():
    return load("caps_page", "31_Interest_Rate_Caps.py")


def test_cap_floor_parity(caps):
    sch = caps.build_cap_schedule(5.0, 4, 0.04, -0.01, 0.01, 1.5)
    vols = np.full(len(sch["t_reset"]), 0.20)
    out = caps.black_caplets_unit(sch["t_reset"], sch["annuities"], sch["forwards"], 0.04, vols)
    assert out["parity_err_unit"] < 1e-12
    cal = caps.calibrate_flat_cap_vol(sch["t_reset"], sch["annuities"], sch["forwards"], 0.04, out["cap_unit"])
    assert cal["flat_vol"] == pytest.approx(0.20, abs=1e-6) if "flat_vol" in cal else cal["vol"] == pytest.approx(0.20, abs=1e-6)


@pytest.mark.apptest
@pytest.mark.parametrize(("filename", "key", "selection"), [
    ("30_CDS_Hazard_Rate.py", "flab::w::lab30::side", "side_sell"),
    ("31_Interest_Rate_Caps.py", "flab::w::lab31::target_source", "cal_mode_custom"),
])
def test_translated_contract_choices_survive_language_switch(filename, key, selection):
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(PAGES / filename)).run(timeout=45)
    at.radio(key=key).set_value(selection)
    if filename.startswith("31"):
        at.selectbox(key="flab::w::lab31::freq").set_value(2)
    lang_key = key.rsplit("::", 1)[0] + "::lang"
    at.radio(key=lang_key).set_value("中文").run(timeout=45)
    assert not at.exception
    assert at.radio(key=key).value == selection
    if filename.startswith("31"):
        assert at.selectbox(key="flab::w::lab31::freq").value == 2


# --- Factor attribution lab ---------------------------------------------------

@pytest.fixture(scope="module")
def factor():
    return load("factor_page", "32_Factor_Attribution.py")


def test_factor_recovery(factor):
    data = factor.generate_synthetic_ff3(1200, 2.0, (1.1, 0.5, -0.3), 20.0, (6.0, 2.0, 3.0), (16.0, 10.0, 12.0), (0.2, 0.1, 0.15), 2.0, 42)
    fit = factor.fit_ols_ff3(data["factors"], data["r_excess"], np.asarray(data["true_theta"]))
    est = np.asarray(fit["theta_hat"])
    assert abs(est[1] - 1.1) < 0.15 and abs(est[2] - 0.5) < 0.15 and abs(est[3] + 0.3) < 0.15
    assert fit["orthog_err"] < 1e-12
    assert 0.0 < fit["r2"] < 1.0


# --- Regime-switching lab -----------------------------------------------------

@pytest.fixture(scope="module")
def regime():
    return load("regime_page", "33_Regime_Switching.py")


def test_regime_em_recovery(regime):
    sim = regime.simulate_markov_switching(2000, 0.001, 0.008, -0.002, 0.02, 0.98, 0.95, 42)
    em = regime.fit_em_multistart(sim["returns"])
    p = np.asarray(em["p_mat"])
    diag = sorted([p[0, 0], p[1, 1]])
    assert abs(diag[0] - 0.95) < 0.03 and abs(diag[1] - 0.98) < 0.03
    pi, res_err, _ = regime.compute_stationary_distribution(p)
    assert res_err < 1e-10
    pi_t, _, _ = regime.compute_stationary_distribution(sim["p_true"])
    fb_t = regime.forward_backward_2state(sim["returns"], sim["mus_true"], sim["sigmas_true"], sim["p_true"], pi_t)
    assert em["log_likelihood"] >= fb_t["log_likelihood"] - 1e-6


# --- Extreme value theory lab -------------------------------------------------

@pytest.fixture(scope="module")
def evt():
    return load("evt_page", "34_Extreme_Value_Theory.py")


def test_evt_gpd_recovery(evt):
    d = evt.simulate_student_t_losses(5000, 5.0, 0.0, 1.0, 42)
    losses = np.asarray(d["losses"])
    u = np.quantile(losses, 0.95)
    exc = losses[losses > u] - u
    g = evt.fit_gpd_mle(exc)
    assert abs(g["xi_hat"] - 0.2) < 3 * g["se_xi"]
    var, es = evt.evt_var_es(0.99, u, len(losses), len(exc), g["xi_hat"], g["beta_hat"])
    av, ae = evt.analytic_t_var_es(0.99, 5.0, 0.0, 0.01)
    assert abs(var / av - 1) < 0.10
    assert es > var and abs(es / ae - 1) < 0.10


# --- VaR backtesting lab ------------------------------------------------------

@pytest.fixture(scope="module")
def varbt():
    return load("varbt_page", "35_VaR_Backtesting.py")


def test_kupiec_hand_value(varbt):
    exc = np.zeros(250, dtype=int)
    exc[:10] = 1
    st = varbt.run_backtest_statistics(exc, 0.99)
    assert st["lr_pof"] == pytest.approx(12.955491062356018, abs=1e-9)
    assert st["lr_cc"] == pytest.approx(st["lr_pof"] + st["lr_ind"], abs=1e-9)
    assert varbt.basel_boundaries(250, 0.99) == (4, 10)


# --- Optimal execution lab ----------------------------------------------------

@pytest.fixture(scope="module")
def opexec():
    return load("opexec_page", "36_Optimal_Execution.py")


def test_almgren_chriss_optimum(opexec):
    cf = opexec.closed_form_sinh_trajectory(1e6, 1.0, 20, 1e-6, 2.0, 1e-5)
    qp = opexec.solve_qp_trajectory(1e6, 1.0, 20, 1e-6, 2.0, 1e-5)
    assert np.max(np.abs(np.asarray(cf["holdings"]) - np.asarray(qp["holdings"]))) < 1e-6
    ev = opexec.evaluate_strategy(np.asarray(cf["holdings"]), 1.0, 1e-6, 1e-5, 0.0, 2.0, 1e-6, 50.0)
    twap, _ = opexec.build_benchmark_holdings(1e6, 20)
    ev_t = opexec.evaluate_strategy(np.asarray(twap), 1.0, 1e-6, 1e-5, 0.0, 2.0, 1e-6, 50.0)
    assert ev["objective"] <= ev_t["objective"]
    assert ev["total_sold"] == pytest.approx(1e6, abs=1e-3)


# --- Hull-White lab -----------------------------------------------------------

@pytest.fixture(scope="module")
def hullwhite():
    return load("hullwhite_page", "37_Hull_White.py")


def test_hull_white_repricing_and_swaption(hullwhite):
    b0, b1, b2, tau = 0.04, -0.01, 0.01, 1.5
    ts = np.array([1.0, 2.0, 5.0, 10.0])
    r0 = float(hullwhite.ns_forward(np.array([0.0]), b0, b1, b2, tau)[0])
    model = hullwhite.hw_bond_price(0.0, ts, np.array([r0]), 0.1, 0.01, b0, b1, b2, tau)
    assert np.max(np.abs(model - hullwhite.ns_bond_price(ts, b0, b1, b2, tau))) < 1e-10
    pay, acc = hullwhite.swap_schedule(1.0, 5.0, 2)
    k = float(hullwhite.par_swap_rate(1.0, pay, acc, b0, b1, b2, tau))
    jam = hullwhite.hw_swaption_jamshidian(1.0, pay, acc, k, 1.0, "payer", 0.1, 0.01, b0, b1, b2, tau)
    mc = hullwhite.hw_monte_carlo(1.0, pay, acc, k, 1.0, "payer", 0.1, 0.01, b0, b1, b2, tau, 200000, 40, 42)
    assert abs(jam["price"] - mc["price"]) < 3 * mc["se"]


# ---------- Batch 13: PCA Yield Curve, Portfolio Credit Risk, Merton Portfolio Choice ----------
def _load_page(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_pca_yield_curve():
    pca = _load_page("pca_page", "pages/38_PCA_Yield_Curve.py")
    sigmas = np.array([20.0, 8.0, 4.0])
    sigma_id, n_days = 0.60, 2500
    L = pca.build_true_factor_loadings(pca.TENORS, 2.5)
    pop = pca.population_covariance_spectrum(L, sigmas, sigma_id)
    sim = pca.simulate_yield_changes(L, sigmas, sigma_id, n_days=n_days, seed=42)
    res = pca.run_pca_numpy(sim["dY"], L)
    assert np.all(res["load_corrs"][:3] > 0.99)
    # independent population spectrum
    C = L @ np.diag(sigmas**2) @ L.T + sigma_id**2 * np.eye(len(pca.TENORS))
    ev = np.sort(np.linalg.eigvalsh(C))[::-1]
    assert np.allclose(pop["pop_shares"][:3], ev[:3] / ev.sum(), atol=1e-10)
    assert abs(res["eig_sum"] - res["total_var"]) < 1e-10
    d_p = pca.portfolio_key_rate_dv01(pca.PORTFOLIO_PRESETS["barbell"] * 1.0, pca.TENORS)
    h = pca.compute_pc_hedging(d_p, [3, 7, 10], pca.TENORS, res, sigma_id)
    assert not h.get("singular", False)
    assert h["var_reduction"] > 0.95
    checks = pca.run_verification_suite(n_days, sigma_id, pop, res, h)
    assert all(c["passed"] for c in checks)


def test_portfolio_credit_risk():
    cr = _load_page("credit_page", "pages/39_Portfolio_Credit_Risk.py")
    spreads = tuple(cr.DEFAULT_SPREADS_BPS[r] / 10000.0 for r in cr.NON_DEFAULT_RATINGS)
    eng = cr.run_full_lab_engine(
        tuple(cr.PORTFOLIO_PRESETS["balanced"]), 20000, 0.25, 0.99, 0.035, spreads, 0.40
    )
    v = eng["verification"]
    assert v["chk1"]["pass"] and v["chk2"]["pass"] and v["chk3a"]["pass"]
    assert v["chk3b"]["pass"] and v["chk4"]["pass"] and v["chk5"]["status"] == "PASS"
    mom, ms = eng["moments"], eng["main_sim"]
    assert abs(mom["port_el_exact"] - float(np.sum(mom["el_exact"]))) < 1e-9
    assert abs(ms["el_sim"] - mom["port_el_exact"]) < 4 * ms["sd_sim"] / np.sqrt(20000)
    assert np.allclose(mom["pd_exact"], cr.TRANSITION_MATRIX[eng["val_tables"]["init_idx"], 7])
    assert abs(cr.price_bond(100, 0.05, 5, 0.06) - 95.78763621443429) < 1e-9
    vars_ = [r["var_alpha"] for r in eng["sweep_rows"]]
    assert vars_[-1] > vars_[0]


def test_merton_portfolio_choice():
    mc = _load_page("merton_page", "pages/40_Merton_Portfolio_Choice.py")
    eng = mc.run_merton_lab_engine(0.08, 0.03, 0.20, 3.0, 0.04, 100.0, 20, 10000)
    assert abs(eng["pi_star"] - (0.08 - 0.03) / (3.0 * 0.04)) < 1e-12
    assert abs(eng["kappa_star"] - (0.04 / 3 + (1 - 1 / 3) * (0.03 + 0.05**2 / (2 * 3 * 0.04)))) < 1e-12
    v = eng["verification"]
    assert all(v[k]["pass"] for k in ("chk1", "chk2", "chk3", "chk4", "chk5"))
    # CE growth is maximized at pi*: analytic dominance over naive policies
    kap = eng["kappa_star"]
    ce_opt = mc.analytic_ce_growth_rate(0.08, 0.03, 0.20, 3.0, eng["pi_star"], kap)
    for pi_naive in (1.0, 0.6, 0.0):
        assert ce_opt >= mc.analytic_ce_growth_rate(0.08, 0.03, 0.20, 3.0, pi_naive, kap)
    assert abs(mc.merton_optimal_weight(0.08, 0.03, 0.2, 1.0) - mc.kelly_weight(0.08, 0.03, 0.2)) < 1e-12
