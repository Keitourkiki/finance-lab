"""Tutor Agent — plain-language bilingual explainer with optional LLM hook.

Works 100% offline using rule-based pedagogy by default. When OPENAI_API_KEY
is set in the environment, an optional LLM explanation can be requested,
automatically falling back to rule-based text if the API call fails.
"""

from __future__ import annotations

import json
import os
import urllib.request
from time import perf_counter
from typing import Any

from mc_lab.pricing import black_scholes_greeks
from mc_lab.review_helpers import (
    evaluate_mc_vs_analytic,
    explain_option_payoff_and_greeks,
)


def _moneyness(S0: float, K: float, option_type: str) -> str:
    ratio = S0 / K
    if option_type == "call":
        if ratio > 1.05:
            return "itm"
        if ratio < 0.95:
            return "otm"
        return "atm"
    # Put option: in the money when S0 < K
    if ratio < 0.95:
        return "itm"
    if ratio > 1.05:
        return "otm"
    return "atm"


def detect_misconception(
    res: dict[str, Any],
    S0: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    lang: str,
) -> tuple[str, str]:
    """Return a contextual (myth_title, myth_debunk) pair tailored to current inputs."""
    opt = res.get("option_type", "call")
    money = _moneyness(S0, K, opt)

    if res.get("antithetic") and res.get("variance_reduction_ratio"):
        vrf = res["variance_reduction_ratio"]
        if lang == "zh":
            return (
                "常见误区：对偶变量法只是“把路径数翻倍”吗？",
                f"不是。这里总路径数仍然是 {res['n_paths_used']:,} 条，计算量与普通蒙特卡洛一致。"
                f"它之所以把方差压低了约 **{vrf:.1f}×**，是因为正负对称样本 $(Z, -Z)$ 的收益负相关，高估和低估互相抵消了一大部分。",
            )
        return (
            "Myth check: Does Antithetic Variates just double the path count?",
            f"No — total path evaluations stay fixed at {res['n_paths_used']:,}. "
            f"Variance drops by roughly **{vrf:.1f}×** because paired $(Z, -Z)$ shocks produce negatively correlated payoffs, cancelling out much of the sampling noise.",
        )

    if opt == "put":
        if lang == "zh":
            return (
                "常见误区：看跌期权买方怕波动大吗？",
                "恰恰相反！波动率上升会让**看跌期权也更贵**（Vega 依然为正）。"
                "因为股价暴跌时盈利放大，而股价暴涨时买方最多只亏掉期权费——不对称收益结构让波动对看涨、看跌买方都值钱。",
            )
        return (
            "Myth check: Does higher volatility hurt a put option?",
            "Quite the opposite — higher volatility makes **puts more expensive too** (Vega is still positive). "
            "Big drops create bigger payouts while big rallies are capped at zero payoff, so extra uncertainty benefits both call and put buyers.",
        )

    if money == "otm":
        if lang == "zh":
            return (
                "常见误区：虚值期权单价很低，所以更“便宜划算”吗？",
                f"单价低不等于期望划算。当前只有 **{res['prob_itm']:.1%}** 的模拟路径到期能落到价内，绝大多数路径最终归零。"
                "它的全部价格都是时间价值，离到期越近贬值（Theta）占比越显著。",
            )
        return (
            "Myth check: Is an out-of-the-money option a bargain because its price is low?",
            f"Low ticket price does not mean cheap. Only **{res['prob_itm']:.1%}** of simulated paths finish in the money here; the rest expire at zero. "
            "Every cent of its price is time value competing against the clock.",
        )

    if sigma >= 0.35:
        if lang == "zh":
            return (
                "常见误区：高波动率意味着股价平均涨得更高吗？",
                "不是的。在风险中性定价下，股价的期望增长率始终由无风险利率 $r$ 决定，而不是 $\\sigma$。"
                "高波动率只是把到期分布拉得更宽——右尾更高、左尾被 0 截断，所以折现期望收益上升。",
            )
        return (
            "Myth check: Does higher volatility mean the stock rises faster on average?",
            "No. Under risk-neutral pricing, expected growth is pinned to the risk-free rate $r$, not $\\sigma$. "
            "Higher volatility widens the expiry distribution: the upside tail stretches out while downside losses remain clipped at zero.",
        )

    if T <= 0.25:
        if lang == "zh":
            return (
                "常见误区：离到期越近，时间价值是匀速消失的吗？",
                f"不是匀速，而是**加速衰减**。平值期权的时间价值大致按 $\\sqrt{{T}}$ 变化，临近到期时每日 Theta 衰减（当前约 {res['theta_daily']:.4f}/天）会明显变陡。",
            )
        return (
            "Myth check: Does time value decay in a straight line?",
            f"No — decay **accelerates** near expiry. For near-the-money options, time value scales roughly with $\\sqrt{{T}}$, so daily Theta burn (currently {res['theta_daily']:.4f}/day) gets steeper as expiry approaches.",
        )

    if lang == "zh":
        return (
            "常见误区：黑箱公式里的利率 $r$，能直接换成股票自己的预期收益率 $\\mu$ 吗？",
            "不能！这是初学者最容易卡壳的地方。期权定价用的是**风险中性测度**（可通过动态对冲复制收益），所以漂移项一定是无风险利率 $r$，而不是你主观预测的股票涨幅。",
        )
    return (
        "Myth check: Should the simulation drift use the stock's expected return instead of r?",
        "No — and this is the #1 intuition trap in derivatives. Because an option can be hedged dynamically, pricing happens in the **risk-neutral world** where drift is always the risk-free rate $r$, regardless of how bullish you feel about the stock.",
    )


def tutor_explain_rulebased(
    res: dict[str, Any],
    S0: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    n_paths: int,
    lang: str,
) -> str:
    """Build a plain-language explanation purely from computed values."""
    opt = res.get("option_type", "call")
    money = _moneyness(S0, K, opt)
    vega_per_pct = res["vega"] / 100.0
    half_time_price = black_scholes_greeks(
        S0, K, max(T / 2.0, 0.01), r, sigma, option_type=opt
    )["price"]
    time_value_gap = res["bs_price"] - half_time_price
    ci_contains_bs = res["ci_low"] <= res["bs_price"] <= res["ci_high"]
    # Shared R4 helpers: zero-variance wording + separate Call/Put templates
    # (put intrinsic max(K - S, 0), non-positive delta, payoff bounded by K).
    comp = evaluate_mc_vs_analytic(res["mc_price"], res["bs_price"], res["mc_se"])
    explanation = explain_option_payoff_and_greeks(
        opt, S0, K, res["bs_price"], res["delta"]
    )

    if not res.get("antithetic") and n_paths <= 50_000:
        try_key = "try_av"
    elif n_paths < 50_000:
        try_key = "try_paths"
    elif sigma < 0.30:
        try_key = "try_vol"
    elif money != "otm":
        try_key = "try_otm"
    else:
        try_key = "try_time"

    if lang == "zh":
        opt_name = "看涨期权（Call）" if opt == "call" else "看跌期权（Put）"
        direction_text = "高于" if opt == "call" else "低于"
        money_text = {
            "itm": (
                f"这是一份{opt_name}。当前股价（{S0:g}）相对行权价（{K:g}）处于**价内（ITM）**——"
                f"就算立刻到期也能拿到 {res['intrinsic_value']:.2f} 的内在价值，剩余 {res['time_value']:.2f} 是时间价值。"
            ),
            "atm": (
                f"这是一份{opt_name}。当前股价（{S0:g}）与行权价（{K:g}）非常接近，属于**平值（ATM）**——"
                f"价格几乎全来自时间价值（内在价值 {res['intrinsic_value']:.2f}，时间价值 {res['time_value']:.2f}）。"
            ),
            "otm": (
                f"这是一份{opt_name}。当前股价（{S0:g}）相对行权价（{K:g}）处于**价外（OTM）**——"
                f"现在行权一分钱拿不到，它还值 {res['bs_price']:.4f}，纯粹是在买“到期前翻盘”的机会。"
            ),
        }[money]

        ci_text = (
            f"Black-Scholes 解析解 {res['bs_price']:.4f} 落在 95% 置信区间 [{res['ci_low']:.4f}, {res['ci_high']:.4f}] 内，说明模拟与公式吻合。"
            if ci_contains_bs
            else f"Black-Scholes 解析解 {res['bs_price']:.4f} 这次刚好落在 95% 置信区间 [{res['ci_low']:.4f}, {res['ci_high']:.4f}] 外——别慌，95% 置信区间本来就有约 5% 概率漏掉真值，调大路径数或换个种子通常会回到区间内。"
        )

        av_note = ""
        if res.get("antithetic") and res.get("variance_reduction_ratio"):
            av_note = (
                f"\n\n**对偶变量法效果如何？** 同样跑 {res['n_paths_used']:,} 条路径，"
                f"标准误从普通蒙特卡洛的 {res['std_mc_se']:.4f} 压低到了 **{res['mc_se']:.4f}**"
                f"（方差缩减约 **{res['variance_reduction_ratio']:.1f}×**），置信区间明显更窄。"
            )

        time_delta_word = "降到" if time_value_gap >= 0 else "升到"
        try_text = {
            "try_av": "打开左侧的「对偶变量法（Antithetic Variates）」开关，再看收敛图：相同路径数下误差带会明显收窄。",
            "try_paths": "把路径数拉到 100,000，观察收敛图的 95% 置信带如何按 1/√N 收拢到公式红线。",
            "try_vol": "把波动率拖到 40%：无论看涨还是看跌，期权价格都会显著跳升。",
            "try_otm": "把行权价往价外方向移动 20%：观察价内概率暴跌，但价格并不会立刻归零。",
            "try_time": "切换到看跌期权（Put），再到「平价与隐含波动率」页签，看看 C − P 是否紧贴 S0 − K·e^(-rT)。",
        }[try_key]

        return (
            f"**这张期权现在是什么状态？** {money_text}\n\n"
            f"**为什么是这个价格？** 模拟里有 **{res['prob_itm']:.1%}** 的路径到期时股价{direction_text}行权价（能赚钱），"
            f"所有路径的平均到期收益为 {res['mean_payoff']:.4f}，按利率 {r:.2%} 折现回今天就是蒙特卡洛价格 **{res['mc_price']:.4f}**。\n\n"
            f"**波动率和时间在起什么作用？** 当前波动率 {sigma * 100:.0f}%，Vega 告诉我们：波动率每涨 1 个百分点，价格大约涨 {vega_per_pct:.4f}；"
            f"Delta = {res['delta']:.4f} 表示股价每涨 1 元，期权价格大约变动 {res['delta']:.4f} 元。"
            f"时间方面，如果只剩一半到期时间，解析价格会{time_delta_word}约 {half_time_price:.4f}（日均 Theta ≈ {res['theta_daily']:.4f}）。\n\n"
            f"**误差条怎么读？** 蒙特卡洛与解析解差距为 {res['error']:.4f}，"
            + (
                f"但样本方差为零（未采样到实值路径），标准化 z 值{comp.z_label_zh}；"
                f"绝对误差 {comp.abs_diff:.4f}，请增加路径数或改用稀有事件方法。"
                if not comp.estimable
                else f"约为 {comp.z_score:.2f} 个标准误。"
            )
            + ci_text
            + f"{av_note}\n\n"
            f"**内在价值、Delta 与收益上限：** {explanation.summary_zh}\n\n"
            f"**试试这个：** {try_text}"
        )

    opt_name = "European call" if opt == "call" else "European put"
    direction_text = "above" if opt == "call" else "below"
    money_text = {
        "itm": (
            f"This {opt_name} is **in the money (ITM)** (S0={S0:g} vs K={K:g}) — "
            f"it already carries {res['intrinsic_value']:.2f} of intrinsic value plus {res['time_value']:.2f} of time value."
        ),
        "atm": (
            f"This {opt_name} is **at the money (ATM)** (S0={S0:g} vs K={K:g}) — "
            f"almost its entire value comes from time value ({res['time_value']:.2f} vs {res['intrinsic_value']:.2f} intrinsic)."
        ),
        "otm": (
            f"This {opt_name} is **out of the money (OTM)** (S0={S0:g} vs K={K:g}) — "
            f"it pays zero if expired today, so its entire {res['bs_price']:.4f} price is paying for the chance of a favorable move."
        ),
    }[money]

    ci_text = (
        f"The Black-Scholes price {res['bs_price']:.4f} sits inside the 95% confidence interval [{res['ci_low']:.4f}, {res['ci_high']:.4f}], confirming agreement."
        if ci_contains_bs
        else f"The Black-Scholes price {res['bs_price']:.4f} landed outside the 95% confidence interval [{res['ci_low']:.4f}, {res['ci_high']:.4f}] this run — that happens about 5% of the time by chance; raise paths or try another seed."
    )

    av_note = ""
    if res.get("antithetic") and res.get("variance_reduction_ratio"):
        av_note = (
            f"\n\n**How much did Antithetic Variates help?** At the exact same {res['n_paths_used']:,}-path budget, "
            f"standard error dropped from {res['std_mc_se']:.4f} to **{res['mc_se']:.4f}** "
            f"(about **{res['variance_reduction_ratio']:.1f}×** lower variance), tightening the 95% interval."
        )

    time_verb = "drop" if time_value_gap >= 0 else "move"
    try_text = {
        "try_av": "Flip on 'Antithetic variates' in the sidebar and open the Convergence tab: watch the 95% error band tighten at the exact same path count.",
        "try_paths": "Raise paths to 100,000 and watch the 95% confidence cone shrink like 1/√N around the Black-Scholes line.",
        "try_vol": "Drag volatility up to 40%: both calls and puts jump in price because losses stop at the premium while favorable moves pay off (a put's payoff is bounded above by K; a call's upside is unbounded).",
        "try_otm": "Push the strike 20% out of the money: the probability of finishing in the money drops sharply, yet time value keeps the price above zero.",
        "try_time": "Switch to a Put and check the Parity & IV tab to verify that C − P matches S0 − K·e^(-rT).",
    }[try_key]

    return (
        f"**Where does this option stand?** {money_text}\n\n"
        f"**Why this price?** In the simulation, **{res['prob_itm']:.1%}** of paths finish {direction_text} the strike (paying off). "
        f"Discounting the average expiry payoff ({res['mean_payoff']:.4f}) at r={r:.2%} gives the Monte Carlo estimate **{res['mc_price']:.4f}**.\n\n"
        f"**What are volatility, price moves, and time doing?** At {sigma * 100:.0f}% volatility, Vega says each +1pp of volatility adds about {vega_per_pct:.4f}; "
        f"Delta = {res['delta']:.4f} estimates the price change per +1 move in the stock. "
        f"With only half the time left, the analytic price would {time_verb} to {half_time_price:.4f} (daily Theta ≈ {res['theta_daily']:.4f}).\n\n"
        f"**How to read the error bar.** The Monte Carlo gap vs Black-Scholes is {res['error']:.4f} "
        + (
            f"({comp.z_label_en}: zero sample variance, no ITM paths sampled; "
            f"absolute diff = {comp.abs_diff:.4f}; increase paths or use a "
            "rare-event method). "
            if not comp.estimable
            else f"({comp.z_score:.2f} standard errors). "
        )
        + ci_text
        + f"{av_note}\n\n"
        f"**Intrinsic value, delta & payoff bound:** {explanation.summary_en}\n\n"
        f"**Try this:** {try_text}"
    )


def _is_safe_base_url(url: str) -> bool:
    return (
        url.startswith("https://")
        or url.startswith("http://localhost")
        or url.startswith("http://127.0.0.1")
    )


def tutor_explain_llm(
    res: dict[str, Any],
    S0: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    n_paths: int,
    lang: str,
) -> str | None:
    """Optional LLM tutor. Reads OPENAI_API_KEY strictly from environment variables."""
    api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not api_key:
        return None
    base_url = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
    if not _is_safe_base_url(base_url):
        return None
    model = os.environ.get("OPENAI_MODEL", "gpt-4o-mini").strip() or "gpt-4o-mini"
    language = "Simplified Chinese" if lang == "zh" else "English"
    opt = res.get("option_type", "call")
    av_clause = (
        f"Antithetic variates ON (variance reduction {res['variance_reduction_ratio']:.1f}x). "
        if res.get("antithetic") and res.get("variance_reduction_ratio")
        else ""
    )
    prompt = (
        f"You are a concise, warm finance tutor for undergrads. Explain these European {opt} option "
        f"results in plain {language}, under 220 words, using short bold-headed paragraphs: "
        f"S0={S0}, K={K}, T={T}y, r={r:.2%}, sigma={sigma:.0%}, paths={n_paths}, {av_clause}"
        f"MC={res['mc_price']:.4f} (SE {res['mc_se']:.4f}, 95% CI [{res['ci_low']:.4f}, {res['ci_high']:.4f}]), "
        f"Black-Scholes={res['bs_price']:.4f}, "
        + (
            "gap z-score Not estimable (SE = 0), "
            if res["error_in_se"] is None
            else f"gap={res['error_in_se']:.2f} SE, "
        )
        + "Reference (keep call/put intrinsic, delta sign and payoff bound "
        + "exactly as stated): "
        + explain_option_payoff_and_greeks(
            opt, S0, K, res["bs_price"], res["delta"]
        ).summary_en
        + f" P(ITM)={res['prob_itm']:.1%}, Delta={res['delta']:.3f}, "
        f"Vega/+1pp={res['vega']/100:.4f}, Theta/day={res['theta_daily']:.4f}. "
        "Cover: moneyness, volatility & time effects, reading the error bar, and one concrete 'Try this' experiment."
    )
    payload = json.dumps(
        {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.4,
        }
    ).encode("utf-8")
    request = urllib.request.Request(
        f"{base_url}/chat/completions",
        data=payload,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=20) as response:
            data = json.loads(response.read().decode("utf-8"))
        content = data["choices"][0]["message"]["content"].strip()
        return content or None
    except Exception:
        return None


def run_tutor_agent(
    res: dict[str, Any],
    S0: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    n_paths: int,
    lang: str,
    use_llm: bool = False,
) -> dict[str, Any]:
    """Orchestrate the Tutor Agent and return structured explanation + misconception check."""
    t0 = perf_counter()
    mode = "rule-based"
    fallback_used = False
    text: str | None = None

    if use_llm:
        text = tutor_explain_llm(res, S0, K, T, r, sigma, n_paths, lang)
        if text is not None:
            mode = "llm"
        else:
            fallback_used = True

    if text is None:
        text = tutor_explain_rulebased(res, S0, K, T, r, sigma, n_paths, lang)

    myth_title, myth_body = detect_misconception(res, S0, K, T, r, sigma, lang)
    return {
        "mode": mode,
        "fallback_used": fallback_used,
        "text": text,
        "misconception_title": myth_title,
        "misconception_body": myth_body,
        "elapsed_ms": (perf_counter() - t0) * 1000.0,
    }
