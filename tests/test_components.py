"""Tests for the Tutor Agent, bilingual catalog, and Chart Agent."""

import re

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from mc_lab import charts, i18n, pricing, tutor  # noqa: E402


@pytest.fixture(scope="module")
def call_result():
    return pricing.price_option(100, 100, 1.0, 0.05, 0.20, 10_000, 42, option_type="call")


@pytest.fixture(scope="module")
def av_result():
    return pricing.price_option(
        100, 100, 1.0, 0.05, 0.20, 10_000, 42, option_type="call", antithetic=True
    )


# --- i18n --------------------------------------------------------------------


def test_text_catalog_keys_match_between_languages():
    en, zh = set(i18n.TEXT["en"]), set(i18n.TEXT["zh"])
    assert en == zh
    assert all(i18n.TEXT["en"][k].strip() for k in en)
    assert all(i18n.TEXT["zh"][k].strip() for k in zh)


@pytest.mark.parametrize("lang", ["en", "zh"])
def test_text_catalog_values_are_non_empty(lang):
    assert all(value.strip() for value in i18n.TEXT[lang].values())


def test_text_catalog_placeholders_match():
    mismatched = {}
    for key in i18n.TEXT["en"]:
        en_args = set(re.findall(r"\{[^}:]*\}", i18n.TEXT["en"][key]))
        zh_args = set(re.findall(r"\{[^}:]*\}", i18n.TEXT["zh"][key]))
        if en_args != zh_args:
            mismatched[key] = (sorted(en_args), sorted(zh_args))
    assert mismatched == {}


def test_presets_are_well_formed():
    ids = [p["id"] for p in i18n.PRESETS]
    assert len(ids) == len(set(ids)) == 6
    for preset in i18n.PRESETS:
        params = preset["params"]
        assert params["option_type"] in ("call", "put")
        assert params["n_paths"] in i18n.PATH_OPTIONS
        assert params["S0"] > 0 and params["K"] > 0 and params["T"] > 0
        assert preset["label_en"] and preset["label_zh"]
        assert preset["desc_en"] and preset["desc_zh"]


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("=1+2", "'=1+2"),
        ("+cmd", "'+cmd"),
        ("-1.5", "'-1.5"),
        ("@SUM(A1)", "'@SUM(A1)"),
        (" =2", "'=2"),
        ("\n=2", "'=2"),
        ("\t=2", "'=2"),
        ("plain", "plain"),
        ("", ""),
    ],
)
def test_sanitize_csv_cell_neutralises_formulas(raw, expected):
    assert i18n.sanitize_csv_cell(raw) == expected


# --- Tutor -------------------------------------------------------------------


def test_rulebased_tutor_english_and_chinese(call_result):
    en = tutor.run_tutor_agent(call_result, 100, 100, 1.0, 0.05, 0.20, 10_000, "en")
    assert en["mode"] == "rule-based" and not en["fallback_used"]
    assert "Monte Carlo" in en["text"]
    assert en["misconception_title"].startswith("Myth check")
    assert en["misconception_body"]

    zh = tutor.run_tutor_agent(call_result, 100, 100, 1.0, 0.05, 0.20, 10_000, "zh")
    assert zh["mode"] == "rule-based"
    assert "蒙特卡洛" in zh["text"] or "模拟" in zh["text"]
    assert zh["misconception_title"].startswith("常见误区")


def test_tutor_uses_llm_only_on_request_and_falls_back_without_key(monkeypatch, call_result):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    report = tutor.run_tutor_agent(
        call_result, 100, 100, 1.0, 0.05, 0.20, 10_000, "en", use_llm=True
    )
    assert report["mode"] == "rule-based"
    assert report["fallback_used"] is True
    assert report["text"].startswith("**Where does this option stand?**")


def test_llm_tutor_is_not_called_when_toggle_is_off(monkeypatch, call_result):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-used")
    called = []
    monkeypatch.setattr(
        tutor, "tutor_explain_llm", lambda *a, **k: called.append(a) or "should not happen"
    )
    report = tutor.run_tutor_agent(call_result, 100, 100, 1.0, 0.05, 0.20, 10_000, "en")
    assert called == []
    assert report["mode"] == "rule-based"


def test_misconception_branches_are_input_driven(av_result, call_result):
    title, _ = tutor.detect_misconception(av_result, 100, 100, 1.0, 0.05, 0.20, "en")
    assert "Antithetic" in title

    put = pricing.price_option(100, 100, 1.0, 0.05, 0.20, 5_000, 42, option_type="put")
    title, _ = tutor.detect_misconception(put, 100, 100, 1.0, 0.05, 0.20, "en")
    assert "put option" in title

    otm = pricing.price_option(100, 130, 1.0, 0.05, 0.20, 5_000, 42, option_type="call")
    title, _ = tutor.detect_misconception(otm, 100, 130, 1.0, 0.05, 0.20, "en")
    assert "out-of-the-money" in title

    title, _ = tutor.detect_misconception(call_result, 100, 100, 1.0, 0.05, 0.40, "en")
    assert "higher volatility" in title

    title, _ = tutor.detect_misconception(call_result, 100, 100, 0.10, 0.05, 0.20, "en")
    assert "time value" in title

    title, _ = tutor.detect_misconception(call_result, 100, 100, 1.0, 0.05, 0.20, "en")
    assert "simulation drift" in title


def test_safe_base_url_for_llm_hook():
    assert tutor._is_safe_base_url("https://api.openai.com/v1")
    assert tutor._is_safe_base_url("http://localhost:11434/v1")
    assert tutor._is_safe_base_url("http://127.0.0.1:8000/v1")
    assert not tutor._is_safe_base_url("http://example.com/v1")
    assert not tutor._is_safe_base_url("file:///etc/passwd")


# --- Charts ------------------------------------------------------------------


def test_sample_display_paths_shape():
    paths = charts.sample_display_paths(100, 1.0, 0.05, 0.20, 42, n_display=20, n_steps=50)
    assert paths.shape == (20, 51)
    assert np.allclose(paths[:, 0], 100.0)
    assert np.all(paths > 0)


def test_chart_agents_return_figures(call_result, av_result):
    discount = np.exp(-0.05)
    paths = charts.sample_display_paths(100, 1.0, 0.05, 0.20, 42, n_display=30, n_steps=60)
    figs = [
        charts.chart_paths(paths, 100, "call"),
        charts.chart_distribution(call_result["s_terminal"], 100, "call"),
        charts.chart_convergence(call_result, discount),
        charts.chart_convergence(av_result, discount),
        charts.chart_sensitivity(100, 100, 1.0, 0.05, 0.20, "sigma"),
        charts.chart_sensitivity(100, 100, 1.0, 0.05, 0.20, "T", option_type="put"),
    ]
    for fig in figs:
        assert isinstance(fig, plt.Figure)
        plt.close(fig)


def test_running_stats_has_no_nan():
    samples = np.maximum(np.random.default_rng(7).lognormal(0.0, 0.3, 200) - 0.5, 0.0)
    xs, ys, ses = charts._running_stats(samples, 0.95)
    assert np.all(np.isfinite(ys))
    assert np.all(np.isfinite(ses))
    assert np.all(ses >= 0.0)
    assert np.all(np.diff(xs) > 0)
