"""Unit tests for the headless pricing engine (mc_lab.pricing)."""

import json
import math

import numpy as np
import pytest

from mc_lab import pricing


def test_published_benchmarks_reproducible():
    s_terminal, payoffs = pricing.simulate_terminal(100, 100, 1.0, 0.05, 0.20, 100_000, 42)
    assert math.exp(-0.05) * payoffs.mean() == pytest.approx(10.4205, abs=5e-5)
    assert s_terminal.shape == (100_000,)

    paths, path_payoffs = pricing.simulate_paths_full(
        100, 100, 1.0, 0.05, 0.20, 100_000, 252, 42
    )
    assert paths.shape == (100_000, 253)
    assert math.exp(-0.05) * path_payoffs.mean() == pytest.approx(10.4829, abs=5e-5)
    assert pricing.black_scholes_call(100, 100, 1.0, 0.05, 0.20)[0] == pytest.approx(
        10.4506, abs=5e-5
    )


def test_black_scholes_call_matches_greeks():
    price, delta, vega = pricing.black_scholes_call(100, 100, 1.0, 0.05, 0.20)
    g = pricing.black_scholes_greeks(100, 100, 1.0, 0.05, 0.20, "call")
    assert price == pytest.approx(g["price"], abs=0)
    assert delta == pytest.approx(g["delta"], abs=0)
    assert vega == pytest.approx(g["vega"], abs=0)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"S0": 100, "K": 100, "T": 0.0, "r": 0.05, "sigma": 0.20},
        {"S0": 100, "K": 100, "T": 1.0, "r": 0.05, "sigma": 0.0},
        {"S0": 0.0, "K": 100, "T": 1.0, "r": 0.05, "sigma": 0.20},
        {"S0": 100, "K": -1.0, "T": 1.0, "r": 0.05, "sigma": 0.20},
        {"S0": 100, "K": 100, "T": 1.0, "r": float("nan"), "sigma": 0.20},
    ],
)
def test_black_scholes_call_validates_like_put_and_greeks(kwargs):
    for fn in (
        lambda: pricing.black_scholes_call(**kwargs),
        lambda: pricing.black_scholes_put(**kwargs),
        lambda: pricing.black_scholes_greeks(**kwargs),
    ):
        with pytest.raises(ValueError):
            fn()


def test_black_scholes_call_still_accepts_put_only_style_sig():
    # Same signature, positional call, no option_type argument needed.
    price, delta, vega = pricing.black_scholes_call(42, 40, 0.5, 0.10, 0.20)
    assert price == pytest.approx(4.7594, abs=5e-5)
    assert 0.0 < delta < 1.0
    assert vega > 0.0


def test_option_type_is_case_insensitive_and_stripped():
    assert pricing.black_scholes_greeks(100, 100, 1.0, 0.05, 0.2, " CALL ")["price"] == (
        pytest.approx(10.4506, abs=5e-5)
    )
    with pytest.raises(ValueError, match="option_type"):
        pricing.black_scholes_greeks(100, 100, 1.0, 0.05, 0.2, "straddle")


@pytest.mark.parametrize("bad_paths", [100.5, "100", True])
def test_simulate_terminal_rejects_non_integer_paths(bad_paths):
    with pytest.raises(ValueError, match="n_paths"):
        pricing.simulate_terminal(100, 100, 1.0, 0.05, 0.20, bad_paths, 42)


def test_simulate_terminal_accepts_integral_float_paths():
    a, pa = pricing.simulate_terminal(100, 100, 1.0, 0.05, 0.20, 1000, 42)
    b, pb = pricing.simulate_terminal(100, 100, 1.0, 0.05, 0.20, 1000.0, 42)
    assert a.shape == (1000,)
    assert np.array_equal(pa, pb)


def test_simulate_paths_full_validates_steps():
    for bad in (0, -5, 2.5, True, "252"):
        with pytest.raises(ValueError, match="n_steps"):
            pricing.simulate_paths_full(100, 100, 1.0, 0.05, 0.20, 100, bad, 42)


def test_simulate_terminal_antithetic_shapes_and_pairing():
    s_terminal, raw, pairs = pricing.simulate_terminal_antithetic(
        100, 100, 1.0, 0.05, 0.20, 10_000, 42
    )
    assert s_terminal.shape == (10_000,)
    assert raw.shape == (10_000,)
    assert pairs.shape == (5_000,)
    # Each pair is the average of the (Z, -Z) payoffs stored side by side.
    assert np.allclose(pairs, 0.5 * (raw[:5000] + raw[5000:]))


def test_simulate_terminal_antithetic_requires_two_pairs():
    with pytest.raises(ValueError, match="at least 4 paths"):
        pricing.simulate_terminal_antithetic(100, 100, 1.0, 0.05, 0.20, 3, 42)
    s_terminal, _, pairs = pricing.simulate_terminal_antithetic(
        100, 100, 1.0, 0.05, 0.20, 4, 42
    )
    assert s_terminal.shape == (4,)
    assert pairs.shape == (2,)


def test_price_option_rejects_antithetic_with_single_pair():
    with pytest.raises(ValueError, match="at least 4 paths"):
        pricing.price_option(100, 100, 1.0, 0.05, 0.20, 2, 42, antithetic=True)


def test_price_option_standard_and_antithetic_agree_with_each_other():
    plain = pricing.price_option(100, 100, 1.0, 0.05, 0.20, 20_000, 42)
    anti = pricing.price_option(100, 100, 1.0, 0.05, 0.20, 20_000, 42, antithetic=True)
    for res in (plain, anti):
        assert res["bs_price"] == pytest.approx(10.4506, abs=5e-5)
        assert abs(res["mc_price"] - res["bs_price"]) < 4 * res["mc_se"]
        assert res["parity_mc_gap"] < 0.5
        # Put-call parity: C - P on the same terminal draws equals S0 - K e^-rT.
        assert res["parity_mc_lhs"] == pytest.approx(res["parity_rhs"], abs=0.5)
    assert plain["n_paths_used"] == anti["n_paths_used"] == 20_000
    assert anti["variance_reduction_ratio"] is not None
    assert anti["variance_reduction_ratio"] > 1.0
    assert anti["std_mc_se"] is not None and anti["mc_se"] < anti["std_mc_se"]


def test_price_option_put_reports_itm_probability_below_strike():
    res = pricing.price_option(90, 100, 1.0, 0.05, 0.20, 20_000, 42, option_type="put")
    assert res["prob_itm"] == pytest.approx(float((res["s_terminal"] < 100).mean()))
    assert res["intrinsic_value"] == pytest.approx(10.0)
    assert res["time_value"] == pytest.approx(res["bs_price"] - 10.0)


@pytest.mark.parametrize("option_type", ["call", "put"])
def test_implied_volatility_round_trip(option_type):
    for S0, K, T, r, sigma in (
        (100, 100, 1.0, 0.05, 0.20),
        (90, 110, 0.5, 0.03, 0.35),
        (120, 100, 0.25, 0.01, 0.15),
        (50, 60, 1.5, 0.07, 0.25),
    ):
        price = pricing.black_scholes_greeks(S0, K, T, r, sigma, option_type)["price"]
        iv = pricing.implied_volatility(price, S0, K, T, r, option_type)
        assert iv == pytest.approx(sigma, abs=1e-7)


def test_implied_volatility_rejects_invalid_solver_settings():
    with pytest.raises(ValueError, match="tol"):
        pricing.implied_volatility(10.4506, 100, 100, 1.0, 0.05, "call", tol=0.0)
    with pytest.raises(ValueError, match="tol"):
        pricing.implied_volatility(10.4506, 100, 100, 1.0, 0.05, "call", tol=-1e-6)
    with pytest.raises(ValueError, match="max_iter"):
        pricing.implied_volatility(10.4506, 100, 100, 1.0, 0.05, "call", max_iter=0)
    with pytest.raises(ValueError, match="max_iter"):
        pricing.implied_volatility(10.4506, 100, 100, 1.0, 0.05, "call", max_iter=True)


def test_implied_volatility_raises_instead_of_returning_unconverged():
    # One fixed-point iteration cannot reach 1e-7; the solver must not hand back
    # whatever sigma it happened to hold (it used to return the initial guess).
    with pytest.raises(ValueError, match="did not converge"):
        pricing.implied_volatility(10.4506, 100, 100, 1.0, 0.05, "call", max_iter=1)


def test_implied_volatility_enforces_no_arbitrage_bounds():
    with pytest.raises(ValueError, match="no-arbitrage"):
        pricing.implied_volatility(0.0001, 100, 100, 1.0, 0.05, "call")
    with pytest.raises(ValueError, match="no-arbitrage"):
        pricing.implied_volatility(100.5, 100, 100, 1.0, 0.05, "call")
    with pytest.raises(ValueError, match="market_price"):
        pricing.implied_volatility(float("nan"), 100, 100, 1.0, 0.05, "call")


def test_build_pricing_handoff_is_json_serializable():
    res = pricing.price_option(100, 100, 1.0, 0.05, 0.20, 5_000, 42, antithetic=True)
    handoff = pricing.build_pricing_handoff(res, 100, 100, 1.0, 0.05, 0.20, 5_000, 42)
    round_trip = json.loads(json.dumps(handoff))
    assert round_trip["schema"] == "monte-carlo-lab/pricing-handoff/v1"
    assert round_trip["inputs"]["antithetic"] is True
    assert round_trip["inputs"]["n_paths"] == 5_000
    assert round_trip["outputs"]["bs_price"] == pytest.approx(10.450584, abs=1e-6)
    assert round_trip["outputs"]["ci_95"][0] < round_trip["outputs"]["mc_price"] < round_trip[
        "outputs"
    ]["ci_95"][1]
    assert isinstance(round_trip["diagnostics"]["ci_contains_bs"], bool)
    assert round_trip["outputs"]["variance_reduction_ratio"] > 0
    plain = pricing.price_option(100, 100, 1.0, 0.05, 0.20, 5_000, 42)
    plain_handoff = pricing.build_pricing_handoff(plain, 100, 100, 1.0, 0.05, 0.20, 5_000, 42)
    assert plain_handoff["outputs"]["variance_reduction_ratio"] is None


def test_iv_respects_volatility_ceiling_even_below_initial_bracket():
    from mc_lab.review_helpers import solve_implied_volatility

    args = (100, 100, 1, 0.05)
    with pytest.raises(ValueError, match="max_vol"):
        solve_implied_volatility(10.4506, *args, max_vol=0.10)
    result = solve_implied_volatility(10.4506, *args, max_vol=0.25, initial_hi=0.01)
    assert result.iv <= result.upper_bracket_used <= 0.25
    assert result.residual <= 1e-8


@pytest.mark.parametrize("settings", [
    {"tol": float("nan")}, {"tol": 0}, {"max_iter": True}, {"max_iter": 0},
    {"initial_hi": float("inf")}, {"max_vol": -1},
])
def test_iv_rejects_invalid_bisection_settings(settings):
    from mc_lab.review_helpers import solve_implied_volatility

    with pytest.raises(ValueError, match=next(iter(settings))):
        solve_implied_volatility(10.4506, 100, 100, 1, 0.05, **settings)


def test_newton_reprices_below_previous_volatility_floor():
    args = (100, 100, 1, 0)
    price = pricing.black_scholes_call(*args, 1e-7)[0]
    iv = pricing.implied_volatility(price, *args, tol=1e-10)
    assert abs(pricing.black_scholes_call(*args, iv)[0] - price) <= 1e-10


@pytest.mark.parametrize(("spot", "strike", "option_type", "delta"), [
    (100, 520, "call", 1.923347386670023e-16),
    (520, 100, "put", -3.612488941031464e-17),
])
def test_deep_otm_price_and_delta(spot, strike, option_type, delta):
    from mc_lab import stats_helpers
    from mc_lab.agent import core, hosted

    # 70-digit evaluation of the normal integral. At r=0 swapping spot and
    # strike maps the call to an equal-price put. An absolute tolerance
    # around 1e-12 would accidentally allow zero or even negative prices.
    price = 4.485313733366153e-16
    expected = pytest.approx(price, rel=1e-10, abs=0)
    expected_delta = pytest.approx(delta, rel=1e-12, abs=0)
    args = (spot, strike, 1, 0, 0.2, option_type)
    assert stats_helpers.bs_price(*args) == expected
    greeks = stats_helpers.bs_greeks(*args)
    assert greeks.price == expected and greeks.delta == expected_delta
    for result in (
        pricing.black_scholes_greeks(*args),
        core.black_scholes(core.OptionParams(*args)),
        hosted.black_scholes(hosted.OptionParams(*args)),
    ):
        assert result["price"] == expected
        assert result["delta"] == expected_delta
    iv = pricing.implied_volatility(price, spot, strike, 1, 0, option_type, tol=1e-25)
    assert iv == pytest.approx(0.2, abs=1e-10)
