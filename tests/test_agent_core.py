import math

from mc_lab.agent.core import (
    OptionParams,
    SessionStore,
    black_scholes,
    implied_vol,
    monte_carlo,
    parse_request,
    price_report,
    price_with_state,
)


def test_black_scholes_matches_streamlit_benchmarks():
    bs = black_scholes(OptionParams())
    assert round(bs["price"], 4) == 10.4506
    assert round(bs["put"], 4) == 5.5735
    assert round(bs["delta"], 4) == 0.6368
    assert round(bs["gamma"], 4) == 0.0188
    assert abs(bs["parity_gap"]) < 1e-12


def test_put_delta_and_vol40_benchmark():
    bs = black_scholes(OptionParams(option_type="put"))
    assert round(bs["price"], 4) == 5.5735
    assert round(bs["delta"], 4) == -0.3632
    bs40 = black_scholes(OptionParams(vol=0.40))
    assert round(bs40["price"], 4) == 18.0230


def test_monte_carlo_within_three_se_of_analytic():
    p = OptionParams()
    mc = monte_carlo(p)
    bs = black_scholes(p)
    assert abs(mc["price"] - bs["price"]) < 3 * mc["se"]
    assert mc["paths"] == 40000
    # Same draws: paired call-put must satisfy parity up to sampling error.
    parity_mc = mc["paired_call"] - mc["paired_put"]
    parity_exact = p.spot - p.strike * math.exp(-p.rate * p.maturity)
    assert abs(parity_mc - parity_exact) < 0.05


def test_monte_carlo_reproducible():
    assert monte_carlo(OptionParams())["price"] == monte_carlo(OptionParams())["price"]


def test_implied_vol_round_trip_and_bounds():
    p = OptionParams()
    assert abs(implied_vol(p, 10.45058) - 0.20) < 1e-4
    assert implied_vol(p, 150.0) is None  # above no-arbitrage bound


def test_parse_english_and_chinese():
    p, _ = parse_request("Price a put: S=120, K=90, 6 months, vol 35%, rate 3%")
    assert (p.option_type, p.spot, p.strike, p.maturity, p.vol, p.rate) == (
        "put",
        120.0,
        90.0,
        0.5,
        0.35,
        0.03,
    )
    p2, extras = parse_request("看跌期权，现价100，行权价105，波动率25%，6个月，隐含波动率 市价 12")
    assert p2.option_type == "put" and p2.strike == 105.0 and p2.vol == 0.25
    assert extras.get("market_price") == 12.0


def test_report_contains_verified_numbers():
    out = price_report("price a call S=100 K=100 1 year vol 20%")
    assert "10.4506" in out and "Monte Carlo" in out and "Greeks" in out


# --- New tests: follow-up context, bilingual replies, edge cases & errors ---


def test_followup_incremental_updates():
    reply1, state1 = price_with_state("price a call S=100 K=100 1 year vol 20%")
    assert state1 is not None and "10.4506" in reply1

    reply2, state2 = price_with_state("now a put, strike 105", prev=state1)
    assert state2 is not None
    assert (state2.option_type, state2.spot, state2.strike, state2.vol) == (
        "put",
        100.0,
        105.0,
        0.20,
    )
    assert "Updated from previous turn" in reply2

    reply3, state3 = price_with_state("波动率改成 30% 呢", prev=state2)
    assert state3 is not None
    assert state3.option_type == "put" and state3.strike == 105.0 and state3.vol == 0.30
    assert "基于上一轮增量更新" in reply3 and "直觉讲解" in reply3


def test_colloquial_and_mixed_maturity_units():
    p_half, _ = parse_request("看涨期权 S=100 K=100 半年 波动率20%")
    assert p_half.maturity == 0.5

    p_6m, _ = parse_request("call S=100 K=100 6m vol 20%")
    assert p_6m.maturity == 0.5

    p_days, _ = parse_request("put S=100 K=95 90天 vol 25%")
    assert abs(p_days.maturity - 90 / 365.0) < 1e-9

    p_t, _ = parse_request("call S=100 K=100 T=0.5 vol 20%")
    assert p_t.maturity == 0.5


def test_invalid_parameters_and_no_arbitrage_bounds():
    out_neg_vol = price_report("call S=100 K=100 T=1 vol -20%")
    assert "invalid parameters" in out_neg_vol.lower() and "volatility" in out_neg_vol.lower()

    out_zero_t = price_report("看涨期权 S=100 K=100 T=0 波动率20%")
    assert "参数有误" in out_zero_t and "到期时间" in out_zero_t

    out_iv_oob = price_report("implied vol for call S=100 K=100 1y market price 150")
    assert "no-arbitrage bounds" in out_iv_oob


def test_unparseable_and_missing_iv_market_price_do_not_guess():
    out_en = price_report("what is the weather today?")
    assert "won't guess" in out_en and "10.4506" not in out_en

    out_zh = price_report("今天天气怎么样")
    assert "不直接出价" in out_zh and "10.4506" not in out_zh

    out_iv_missing = price_report("隐含波动率呢")
    assert "期权市场价" in out_iv_missing


def test_session_store_isolation_and_reset():
    store = SessionStore(max_sessions=2)
    store.set("user_a", OptionParams(strike=110.0))
    store.set("user_b", OptionParams(strike=90.0))
    assert store.get("user_a").strike == 110.0
    assert store.get("user_b").strike == 90.0

    reply, next_state = price_with_state("重置", prev=store.get("user_a"))
    assert next_state is None and "已清空" in reply


def test_local_and_hosted_iv_reprice_small_quotes():
    from mc_lab.agent import core, hosted

    for engine in (core, hosted):
        params = engine.OptionParams(rate=0)
        result = engine.solve_implied_volatility(params, 1e-8)
        assert result is not None
        assert 0 < result.iv < 1e-8
        assert abs(result.repriced - 1e-8) <= 1e-10
