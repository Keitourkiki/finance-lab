"""Monte Carlo Lab — Streamlit UI orchestrating three cooperating agents.

Agents:
  1. Pricing Agent (mc_lab.pricing) — GBM Monte Carlo + Black-Scholes + Parity
  2. Tutor Agent   (mc_lab.tutor)   — Plain-language bilingual tutor + myth check
  3. Chart Agent   (mc_lab.charts)  — Paths, distribution, convergence, sensitivities

Run locally:
  pip install -r requirements.txt
  streamlit run app.py
"""

from __future__ import annotations

import os
from datetime import datetime, timezone
from math import exp
from typing import Any
from urllib.parse import quote

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from mc_lab.charts import (
    chart_convergence,
    chart_distribution,
    chart_paths,
    chart_sensitivity,
    sample_display_paths,
)
from mc_lab.i18n import PATH_OPTIONS, PRESETS, TEXT, sanitize_csv_cell
from mc_lab.lab_chrome import VerificationCheck, render_verification_panel
from mc_lab.pricing import (  # noqa: F401 (re-exported for backwards compatibility)
    black_scholes_call,
    black_scholes_greeks,
    black_scholes_put,
    build_pricing_handoff,
    implied_volatility,
    norm_cdf,
    norm_pdf,
    price_option,
    simulate_paths_full,
    simulate_terminal,
    simulate_terminal_antithetic,
)
from mc_lab.review_helpers import (
    append_session_feedback,
    bs_no_arbitrage_bounds,
    evaluate_mc_vs_analytic,
    feedback_entries_to_csv_bytes,
    solve_implied_volatility,
)
from mc_lab.state_store import (  # noqa: E402
    parse_strict_ascii_int,
    sanitize_seed,
    validate_finite_float,
)

try:
    from mc_lab.state_store import run_with_state_persistence  # noqa: E402
except ImportError:  # persistence wrapper not landed yet; page must still run

    def run_with_state_persistence(main_fn, namespace):  # type: ignore[no-redef]
        """Fallback until state_store ships the persistence wrapper."""
        main_fn()
from mc_lab.tutor import run_tutor_agent

# Feedback must reach the maintainer, not just the visitor's own browser
# session. Streamlit Cloud storage is ephemeral and session_state is
# per-visitor, so the durable channel is a prefilled GitHub Issue on the
# public repo (persistent, countable, and answerable by the maintainer).
FEEDBACK_ISSUE_BASE = "https://github.com/Keitourkiki/finance-lab/issues/new"
FEEDBACK_TEMPLATE_URL = f"{FEEDBACK_ISSUE_BASE}?template=feedback.yml"


def feedback_issue_url(entry: dict[str, Any]) -> str:
    """Build a prefilled GitHub Issue URL carrying one feedback entry."""
    rating = int(entry["rating"])
    name = str(entry.get("name", "")).strip()
    comment = str(entry.get("comment", "")).strip()
    lang = str(entry.get("lang", "en"))
    title = f"[Feedback] {rating}/5 — Monte Carlo Lab"
    lines = [
        f"**Usefulness rating:** {rating}/5",
        f"**Name / school (optional):** {name or '—'}",
        f"**Language:** {'中文' if lang == 'zh' else 'English'}",
        "",
        "**What clicked / what confused me / what to add next:**",
        comment or "—",
        "",
        "_Sent from the live demo: https://keitour-finance-lab.streamlit.app_",
    ]
    body = "\n".join(lines)
    return f"{FEEDBACK_ISSUE_BASE}?title={quote(title)}&body={quote(body)}"


def feedback_copy_text(entry: dict[str, Any]) -> str:
    """Plain-text feedback a visitor can paste back to the maintainer."""
    rating = int(entry["rating"])
    name = str(entry.get("name", "")).strip()
    comment = str(entry.get("comment", "")).strip()
    lang = str(entry.get("lang", "en"))
    if lang == "zh":
        return (
            f"Monte Carlo Lab 反馈：{rating}/5 分"
            + (f"（{name}）" if name else "")
            + f"\n{comment or '—'}"
        )
    return (
        f"Monte Carlo Lab feedback: {rating}/5"
        + (f" ({name})" if name else "")
        + f"\n{comment or '—'}"
    )


@st.cache_data(show_spinner=False)
def _cached_price_option(
    S0: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    n_paths: int,
    seed: int,
    option_type: str,
    antithetic: bool,
) -> dict[str, Any]:
    return price_option(
        S0,
        K,
        T,
        r,
        sigma,
        n_paths,
        seed,
        option_type=option_type,
        antithetic=antithetic,
    )


@st.cache_data(show_spinner=False)
def _cached_display_paths(
    S0: float, T: float, r: float, sigma: float, seed: int
):
    return sample_display_paths(S0, T, r, sigma, seed, n_display=200, n_steps=252)


def _clamp_float(raw: str | None, lo: float, hi: float, default: float) -> float:
    """Parse a query float; NaN/±Inf/garbage fall back to ``default`` (R3).

    Finite out-of-range values are clamped to the widget range as before.
    """
    if raw is None:
        return default
    ok, val = validate_finite_float(raw)
    if not ok or val is None:
        return default
    return min(max(val, lo), hi)


def _parse_int(raw: str | None, default: int) -> int:
    """Parse a query int strictly (ASCII digits only; ``"²"`` -> default)."""
    if raw is None:
        return default
    ok, val = parse_strict_ascii_int(raw)
    return val if ok and val is not None else default


def _nearest_path_option(n: int) -> int:
    return min(PATH_OPTIONS, key=lambda x: abs(x - n))


def _init_state_from_query_params() -> None:
    if st.session_state.get("_initialized"):
        return
    qp = st.query_params
    if qp.get("lang") in ("zh", "en"):
        st.session_state["lang_choice"] = "中文" if qp.get("lang") == "zh" else "English"
    elif st.session_state.get("flab::lang") in ("zh", "en"):
        st.session_state["lang_choice"] = (
            "中文" if st.session_state["flab::lang"] == "zh" else "English"
        )
    elif st.session_state.get("lang_choice") not in ("中文", "English"):
        st.session_state["lang_choice"] = "English"
    st.session_state["option_type"] = "put" if qp.get("type") == "put" else "call"
    # NaN/±Inf (or otherwise non-finite) query values fall back to defaults
    # with a bilingual warning instead of crashing the pricer (R3).
    invalid_query: list[str] = []
    for _name in ("S0", "K", "T", "r", "sigma"):
        _raw = qp.get(_name)
        if _raw is not None and not validate_finite_float(_raw)[0]:
            invalid_query.append(f"{_name}={_raw}")
    if qp.get("paths") is not None and not parse_strict_ascii_int(qp.get("paths"))[0]:
        invalid_query.append(f"paths={qp.get('paths')}")
    st.session_state["_query_warning"] = invalid_query or None
    st.session_state["S0"] = _clamp_float(qp.get("S0"), 10.0, 500.0, 100.0)
    st.session_state["K"] = _clamp_float(qp.get("K"), 10.0, 500.0, 100.0)
    st.session_state["T"] = _clamp_float(qp.get("T"), 0.05, 3.0, 1.0)
    st.session_state["r_pct"] = _clamp_float(qp.get("r"), 0.0, 15.0, 5.0)
    st.session_state["sigma_pct"] = _clamp_float(qp.get("sigma"), 5.0, 80.0, 20.0)
    st.session_state["n_paths"] = _nearest_path_option(
        _parse_int(qp.get("paths"), 100_000)
    )
    seed_outcome = sanitize_seed(qp.get("seed", 42))
    st.session_state["seed"] = seed_outcome.value
    st.session_state["_seed_warning"] = seed_outcome if not seed_outcome.valid else None
    st.session_state["antithetic"] = str(qp.get("av", "0")).lower() in (
        "1",
        "true",
        "yes",
    )
    st.session_state["_initialized"] = True


def _apply_preset(params: dict[str, Any]) -> None:
    for key, val in params.items():
        st.session_state[key] = val


def _sync_query_params(
    lang: str,
    option_type: str,
    S0: float,
    K: float,
    T: float,
    r_pct: float,
    sigma_pct: float,
    n_paths: int,
    seed: int,
    antithetic: bool,
) -> None:
    desired = {
        "lang": lang,
        "type": option_type,
        "S0": f"{S0:g}",
        "K": f"{K:g}",
        "T": f"{T:g}",
        "r": f"{r_pct:g}",
        "sigma": f"{sigma_pct:g}",
        "paths": str(n_paths),
        "seed": str(seed),
        "av": "1" if antithetic else "0",
    }
    current = {k: st.query_params.get(k) for k in desired}
    if current != desired:
        st.query_params.update(desired)


def _save_feedback(entry: dict[str, Any]) -> None:
    """Append feedback to session state only; never write server files."""
    entries = st.session_state.setdefault("flab::feedback_preview", [])
    append_session_feedback(
        entries,
        {
            "timestamp_utc": entry["timestamp"],
            "lab": "#01",
            "rating": sanitize_csv_cell(str(entry["rating"])),
            "category": sanitize_csv_cell(entry["name"]),
            "message": sanitize_csv_cell(entry["comment"]),
        },
    )


def main() -> None:
    st.set_page_config(page_title="Monte Carlo Lab", page_icon="🎲", layout="wide")
    _init_state_from_query_params()

    # --- Sidebar controls ---
    lang_choice = st.sidebar.radio(
        "Language / 语言", ["English", "中文"], key="lang_choice", horizontal=True
    )
    lang = "zh" if lang_choice == "中文" else "en"
    t = TEXT[lang]

    with st.sidebar.expander(f"🧪 {t['presets_title']}", expanded=False):
        st.caption(t["presets_help"])
        for preset in PRESETS:
            label = preset["label_zh"] if lang == "zh" else preset["label_en"]
            desc = preset["desc_zh"] if lang == "zh" else preset["desc_en"]
            st.button(
                label,
                key=f"preset_{preset['id']}",
                help=desc,
                width="stretch",
                on_click=_apply_preset,
                args=(preset["params"],),
            )

    st.sidebar.header(t["params"])
    option_type = st.sidebar.radio(
        t["option_type"],
        options=["call", "put"],
        format_func=lambda x: t["call_label"] if x == "call" else t["put_label"],
        key="option_type",
    )
    S0 = st.sidebar.number_input(t["s0"], 10.0, 500.0, step=1.0, key="S0")
    K = st.sidebar.number_input(t["k"], 10.0, 500.0, step=1.0, key="K")
    T = st.sidebar.slider(t["t"], 0.05, 3.0, step=0.05, key="T")
    r_pct = st.sidebar.slider(t["r"], 0.0, 15.0, step=0.25, key="r_pct")
    sigma_pct = st.sidebar.slider(t["sigma"], 5.0, 80.0, step=1.0, key="sigma_pct")
    n_paths = st.sidebar.select_slider(t["paths"], options=PATH_OPTIONS, key="n_paths")
    seed = st.sidebar.number_input(t["seed"], min_value=0, max_value=2**32 - 1, step=1, key="seed")
    _seed_warn = st.session_state.pop("_seed_warning", None)
    if _seed_warn is not None:
        st.sidebar.warning(_seed_warn.warning_zh if lang == "zh" else _seed_warn.warning_en)
    _query_warn = st.session_state.pop("_query_warning", None)
    if _query_warn:
        _joined = ", ".join(_query_warn)
        st.sidebar.warning(
            f"链接参数 {_joined} 不是有限数值，已恢复默认值。"
            if lang == "zh"
            else f"Link parameter(s) {_joined} are not finite numbers; defaults restored."
        )
    antithetic = st.sidebar.toggle(
        t["antithetic"], help=t["antithetic_help"], key="antithetic"
    )
    st.sidebar.caption(f"🔗 {t['share_note']}")

    r = r_pct / 100.0
    sigma = sigma_pct / 100.0
    _sync_query_params(
        lang, option_type, S0, K, T, r_pct, sigma_pct, int(n_paths), int(seed), antithetic
    )

    # --- Execute Pricing Agent ---
    res = _cached_price_option(
        S0, K, T, r, sigma, int(n_paths), int(seed), option_type, antithetic
    )
    discount = exp(-r * T)
    handoff = build_pricing_handoff(res, S0, K, T, r, sigma, int(n_paths), int(seed))

    # --- Header ---
    st.title(f"🎲 {t['title']}")
    st.caption(t["subtitle"])

    # --- Agent 1: Pricing Agent ---
    st.header(f"🤖 {t['pricing_agent']}")
    st.caption(t["pricing_role"])

    k1, k2, k3, k4 = st.columns(4)
    k1.metric(t["mc_price"], f"{res['mc_price']:.4f}")
    k2.metric(t["bs_price"], f"{res['bs_price']:.4f}")
    _comp = evaluate_mc_vs_analytic(res["mc_price"], res["bs_price"], res["mc_se"])
    k3.metric(
        t["error"],
        f"{res['error']:.4f}",
        delta=_comp.z_label_zh if lang == "zh" else _comp.z_label_en,
        delta_color="off",
    )
    if not _comp.estimable:
        st.info(_comp.hint_zh if lang == "zh" else _comp.hint_en)
    k4.metric(
        t["se"],
        f"± {res['mc_se']:.4f}",
        help=f"95% CI: [{res['ci_low']:.4f}, {res['ci_high']:.4f}]",
    )

    g1, g2, g3, g4, g5, g6 = st.columns(6)
    g1.metric(t["prob_itm"], f"{res['prob_itm']:.1%}")
    g2.metric(t["delta"], f"{res['delta']:.4f}", help=t["delta_help"])
    g3.metric(t["gamma"], f"{res['gamma']:.4f}", help=t["gamma_help"])
    g4.metric(t["vega"], f"{res['vega'] / 100.0:.4f}", help=t["vega_help"])
    g5.metric(t["theta"], f"{res['theta_daily']:.4f}", help=t["theta_help"])
    g6.metric(t["rho"], f"{res['rho'] / 100.0:.4f}", help=t["rho_help"])

    if antithetic and res["variance_reduction_ratio"] is not None:
        st.info(
            f"⚡ **{t['vrf_badge']}:** ~**{res['variance_reduction_ratio']:.1f}×** "
            f"(SE {res['std_mc_se']:.4f} → **{res['mc_se']:.4f}** at {res['n_paths_used']:,} paths)"
        )

    # --- Agent 2: Tutor Agent ---
    st.header(f"🧑‍🏫 {t['tutor_agent']}")
    st.caption(t["tutor_role"])

    llm_ready = bool(os.environ.get("OPENAI_API_KEY", "").strip())
    use_llm = st.toggle(t["llm_toggle"], value=llm_ready, disabled=not llm_ready)
    if not llm_ready:
        st.caption(t["llm_off_note"])

    if use_llm and llm_ready:
        with st.spinner("Tutor Agent is thinking…"):
            tutor_report = run_tutor_agent(
                res, S0, K, T, r, sigma, int(n_paths), lang, use_llm=True
            )
    else:
        tutor_report = run_tutor_agent(
            res, S0, K, T, r, sigma, int(n_paths), lang, use_llm=False
        )

    if tutor_report["fallback_used"]:
        st.caption(t["llm_fallback_note"])

    st.markdown(tutor_report["text"])
    st.info(
        f"💡 **{tutor_report['misconception_title']}**\n\n{tutor_report['misconception_body']}"
    )

    # --- Multi-Agent Pipeline & Handoff Inspector ---
    tutor_mode_badge = "LLM" if tutor_report["mode"] == "llm" else "Offline Rule Engine"
    av_tag = "Antithetic" if antithetic else "Standard"
    st.caption(
        f"🔗 **{t['pipeline_title']}:** "
        f"Pricing Agent ✓ ({av_tag}, {res['elapsed_ms']:.1f} ms) → "
        f"Tutor Agent ✓ ({tutor_mode_badge}) → "
        f"Chart Agent ✓ (4 interactive views)")
    with st.expander(f"📦 {t['handoff_expander']}", expanded=False):
        st.json(handoff)

    # --- Agent 3: Chart Agent (tabbed for desktop & mobile ergonomics) ---
    st.header(f"📊 {t['chart_agent']}")
    st.caption(t["chart_role"])

    tab_paths, tab_conv, tab_sens, tab_lab = st.tabs(
        [t["tab_paths"], t["tab_conv"], t["tab_sens"], t["tab_lab"]]
    )

    with tab_paths:
        left, right = st.columns(2)
        with left:
            st.subheader(t["c1"])
            display_paths = _cached_display_paths(S0, T, r, sigma, int(seed))
            fig = chart_paths(display_paths, K, option_type=option_type)
            st.pyplot(fig)
            plt.close(fig)
            st.caption(t["c1_cap"])
        with right:
            st.subheader(t["c2"])
            fig = chart_distribution(res["s_terminal"], K, option_type=option_type)
            st.pyplot(fig)
            plt.close(fig)
            st.caption(t["c2_cap"])

    with tab_conv:
        st.subheader(t["c3"])
        fig = chart_convergence(res, discount)
        st.pyplot(fig)
        plt.close(fig)
        st.caption(t["c3_cap"])

    with tab_sens:
        st.subheader(t["c4"])
        s_left, s_right = st.columns(2)
        with s_left:
            fig = chart_sensitivity(
                S0, K, T, r, sigma, "sigma", option_type=option_type
            )
            st.pyplot(fig)
            plt.close(fig)
            st.caption(t["c4l_cap"])
        with s_right:
            fig = chart_sensitivity(
                S0, K, T, r, sigma, "T", option_type=option_type
            )
            st.pyplot(fig)
            plt.close(fig)
            st.caption(t["c4r_cap"])

    with tab_lab:
        # Round 4 uniform verification summary (no dedicated verification
        # tab on this page; the parity/IV lab tab is the nearest equivalent).
        # Pair-mean SE when antithetic (independent units are pairs).
        parity_se = float(res["parity_se"])
        render_verification_panel(
            [
                VerificationCheck(
                    name_en="MC vs Black–Scholes benchmark",
                    name_zh="蒙特卡洛与 Black–Scholes 基准",
                    passed=bool(
                        abs(res["mc_price"] - res["bs_price"]) <= 1e-8
                        if res["mc_se"] <= 0.0
                        else abs(res["mc_price"] - res["bs_price"]) <= 3.0 * res["mc_se"]
                    ),
                    expected=res["bs_price"],
                    actual=res["mc_price"],
                    tolerance=(
                        "SE = 0: |diff| <= 1e-8"
                        if res["mc_se"] <= 0.0
                        else f"3 SE ({3.0 * res['mc_se']:.4f})"
                    ),
                    detail_en=f"seed={int(seed)}, N={int(n_paths):,}",
                    detail_zh=f"种子 {int(seed)}，{int(n_paths):,} 条路径",
                ),
                VerificationCheck(
                    name_en="Put–call parity",
                    name_zh="看涨–看跌平价检验",
                    passed=bool(res["parity_mc_gap"] <= 3.0 * parity_se),
                    expected=res["parity_rhs"],
                    actual=res["parity_mc_lhs"],
                    tolerance=f"3 SE ({3.0 * parity_se:.4f})",
                ),
            ],
            lang=lang,
            show_heading=True,
        )
        st.subheader(f"⚖️ {t['parity_title']}")
        st.caption(t["parity_desc"])
        if option_type == "call":
            c_mc, c_bs = res["mc_price"], res["bs_price"]
            p_mc, p_bs = res["companion_mc_price"], res["companion_bs_price"]
        else:
            c_mc, c_bs = res["companion_mc_price"], res["companion_bs_price"]
            p_mc, p_bs = res["mc_price"], res["bs_price"]

        p1, p2, p3, p4 = st.columns(4)
        p1.metric(t["parity_c_mc"], f"{c_mc:.4f}", delta=f"BS {c_bs:.4f}", delta_color="off")
        p2.metric(t["parity_p_mc"], f"{p_mc:.4f}", delta=f"BS {p_bs:.4f}", delta_color="off")
        p3.metric(t["parity_lhs"], f"{res['parity_mc_lhs']:.4f}")
        p4.metric(
            t["parity_rhs"],
            f"{res['parity_rhs']:.4f}",
            delta=f"gap {res['parity_mc_gap']:.4f}",
            delta_color="off",
        )
        st.caption(t["parity_explain"].format(gap=res["parity_mc_gap"]))

        st.divider()
        st.subheader(f"🔍 {t['iv_title']}")
        st.caption(t["iv_desc"])
        iv_col1, iv_col2 = st.columns([1, 1])
        # Sub-cent quotes (e.g. deep-OTM default 0.0048) are legal: floor 0,
        # fine step, exact no-arbitrage bounds shown + warning, no crash (R3).
        iv_lb, iv_ub = bs_no_arbitrage_bounds(S0, K, T, r, option_type)
        with iv_col1:
            iv_key = f"iv_px_{option_type}_{S0:g}_{K:g}_{T:g}_{r_pct:g}_{sigma_pct:g}"
            market_px = st.number_input(
                t["iv_input"],
                min_value=0.0,
                value=float(round(res["bs_price"], 4)),
                step=0.0001,
                format="%.4f",
                key=iv_key,
            )
            st.caption(
                f"无套利价格区间：({iv_lb:.4f}, {iv_ub:.4f})"
                if lang == "zh"
                else f"Valid no-arbitrage range: ({iv_lb:.4f}, {iv_ub:.4f})"
            )
        with iv_col2:
            if not (iv_lb < market_px < iv_ub):
                st.warning(
                    f"市价 {market_px:.4f} 超出无套利价格区间 "
                    f"({iv_lb:.4f}, {iv_ub:.4f})，不存在有效隐含波动率。"
                    if lang == "zh"
                    else f"Quote {market_px:.4f} is outside the valid no-arbitrage "
                    f"range ({iv_lb:.4f}, {iv_ub:.4f}); no implied volatility exists."
                )
            else:
                try:
                    iv_res = solve_implied_volatility(
                        market_px, S0, K, T, r, option_type
                    )
                    diff_pp = (iv_res.iv - sigma) * 100.0
                    st.metric(
                        t["iv_result"],
                        f"{iv_res.iv * 100.0:.2f}%",
                        delta=f"{diff_pp:+.2f} pp ({t['iv_diff']})",
                        delta_color="off",
                    )
                    st.caption(
                        f"定价残差 |BS(IV) − 市价| = {iv_res.residual:.2e}"
                        if lang == "zh"
                        else f"Pricing residual |BS(IV) − quote| = {iv_res.residual:.2e}"
                    )
                except ValueError as exc:
                    st.warning(str(exc))

    with st.expander(f"📘 {t['how']}"):
        st.markdown(t["how_body"])

    # --- Feedback ---
    st.header(f"💬 {t['feedback']}")
    st.write(t["feedback_intro"])
    st.info(t["fb_session_note"])
    st.link_button(t["fb_issue_button"], FEEDBACK_TEMPLATE_URL)
    with st.form("feedback_form", clear_on_submit=True):
        fb_name = st.text_input(t["fb_name"], value="")
        fb_rating = st.slider(t["fb_rating"], 1, 5, 4)
        fb_comment = st.text_area(t["fb_comment"], value="")
        submitted = st.form_submit_button(t["fb_submit"])

    if submitted:
        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "name": fb_name,
            "rating": int(fb_rating),
            "comment": fb_comment,
            "lang": lang,
        }
        _save_feedback(entry)
        st.success(t["fb_thanks"])
        st.link_button(t["fb_issue_send"], feedback_issue_url(entry))
        st.caption(t["fb_copy_label"])
        st.code(feedback_copy_text(entry), language=None)

    feedback = st.session_state.get("flab::feedback_preview", [])
    if feedback:
        df = pd.DataFrame(feedback)
        st.dataframe(df, width="stretch")
        st.download_button(
            t["fb_download"],
            data=feedback_entries_to_csv_bytes(feedback),
            file_name="finance_lab_feedback.csv",
            mime="text/csv",
        )
        st.caption(f"{len(feedback)} {t['fb_count']}")

    st.divider()
    st.caption(t["footer"])


if __name__ == "__main__":
    run_with_state_persistence(main, "lab01")
