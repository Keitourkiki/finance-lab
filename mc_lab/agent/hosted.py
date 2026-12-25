"""Finance Lab — Fetch.ai Agentverse Hosted Agent (ASI:One compatible).

Agentverse Discoverability Metadata (recommended for README / Agent Profile):
- Name: Finance Lab — Option Pricing Tutor
- Short Description: Real-time European option pricing agent (Monte Carlo
  simulation + Black-Scholes + Greeks + Implied Vol + plain-language finance
  tutoring) in English and Chinese.
- Keywords / Tags: option pricing, black-scholes, monte carlo, implied
  volatility, greeks, finance tutor, derivatives, quantitative finance, 期权定价

Pure standard-library Python (no numpy/scipy/pandas). Single-file pasteable
into the Agentverse Build editor.
"""

from __future__ import annotations

import math
import random
import re
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from uuid import uuid4


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _norm_pdf(x: float) -> float:
    return math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


def detect_language(text: str) -> str:
    """Return 'zh' if text contains CJK characters, otherwise 'en'."""
    return "zh" if re.search(r"[\u4e00-\u9fff]", text) else "en"


@dataclass
class OptionParams:
    spot: float = 100.0
    strike: float = 100.0
    maturity: float = 1.0  # years
    rate: float = 0.05
    vol: float = 0.20
    option_type: str = "call"  # "call" | "put"

    def validate(self, lang: str = "en") -> list[str]:
        errors: list[str] = []
        if lang == "zh":
            if not math.isfinite(self.spot) or self.spot <= 0:
                errors.append(f"标的价格 (S={self.spot:g}) 必须为有限数且大于 0")
            if not math.isfinite(self.strike) or self.strike <= 0:
                errors.append(f"行权价 (K={self.strike:g}) 必须为有限数且大于 0")
            if not math.isfinite(self.maturity) or self.maturity <= 0:
                errors.append(f"到期时间 (T={self.maturity:g}) 必须为有限数且大于 0")
            if not math.isfinite(self.rate):
                errors.append(f"无风险利率 (r={self.rate:g}) 必须为有限数")
            if not math.isfinite(self.vol) or self.vol <= 0:
                errors.append(f"波动率 (σ={self.vol:.2%}) 必须为有限数且大于 0")
            if self.option_type not in ("call", "put"):
                errors.append("期权类型必须是看涨 (call) 或看跌 (put)")
        else:
            if not math.isfinite(self.spot) or self.spot <= 0:
                errors.append(f"spot (S={self.spot:g}) must be finite and positive")
            if not math.isfinite(self.strike) or self.strike <= 0:
                errors.append(f"strike (K={self.strike:g}) must be finite and positive")
            if not math.isfinite(self.maturity) or self.maturity <= 0:
                errors.append(f"maturity (T={self.maturity:g}) must be finite and positive")
            if not math.isfinite(self.rate):
                errors.append(f"rate (r={self.rate:g}) must be finite")
            if not math.isfinite(self.vol) or self.vol <= 0:
                errors.append(f"volatility ({self.vol:.2%}) must be finite and positive")
            if self.option_type not in ("call", "put"):
                errors.append("option type must be call or put")
        return errors


class SessionStore:
    """Lightweight in-memory per-user parameter store with bounded size."""

    def __init__(self, max_sessions: int = 500) -> None:
        self._store: dict[str, OptionParams] = {}
        self._max_sessions = max_sessions

    def get(self, key: str) -> OptionParams | None:
        val = self._store.get(key)
        return replace(val) if val is not None else None

    def set(self, key: str, params: OptionParams) -> None:
        if key not in self._store and len(self._store) >= self._max_sessions:
            oldest = next(iter(self._store))
            del self._store[oldest]
        self._store[key] = replace(params)

    def reset(self, key: str) -> None:
        self._store.pop(key, None)


def black_scholes(p: OptionParams) -> dict:
    """Analytic price and Greeks. Theta is per calendar day, vega per 1.00 vol."""
    s, k, t, r, v = p.spot, p.strike, p.maturity, p.rate, p.vol
    sqrt_t = math.sqrt(t)
    d1 = (math.log(s / k) + (r + 0.5 * v * v) * t) / (v * sqrt_t)
    d2 = d1 - v * sqrt_t
    disc = math.exp(-r * t)
    call = s * _norm_cdf(d1) - k * disc * _norm_cdf(d2)
    put = k * disc * _norm_cdf(-d2) - s * _norm_cdf(-d1)
    gamma = _norm_pdf(d1) / (s * v * sqrt_t)
    vega = s * _norm_pdf(d1) * sqrt_t
    theta_common = -(s * _norm_pdf(d1) * v) / (2.0 * sqrt_t)
    if p.option_type == "call":
        price, delta = call, _norm_cdf(d1)
        theta = (theta_common - r * k * disc * _norm_cdf(d2)) / 365.0
        rho = k * t * disc * _norm_cdf(d2) / 100.0
    else:
        price, delta = put, _norm_cdf(d1) - 1.0
        theta = (theta_common + r * k * disc * _norm_cdf(-d2)) / 365.0
        rho = -k * t * disc * _norm_cdf(-d2) / 100.0
    parity_gap = (call - put) - (s - k * disc)
    return {
        "price": price,
        "call": call,
        "put": put,
        "delta": delta,
        "gamma": gamma,
        "vega": vega,
        "theta_per_day": theta,
        "rho_per_pct": rho,
        "parity_gap": parity_gap,
        "d1": d1,
        "d2": d2,
    }


def monte_carlo(p: OptionParams, pairs: int = 20000, seed: int = 42) -> dict:
    """Antithetic-variates Monte Carlo on the terminal price."""
    rng = random.Random(seed)
    drift = (p.rate - 0.5 * p.vol * p.vol) * p.maturity
    diffusion = p.vol * math.sqrt(p.maturity)
    disc = math.exp(-p.rate * p.maturity)
    pair_payoffs: list[float] = []
    call_sum = 0.0
    put_sum = 0.0
    itm = 0
    total = 0
    for _ in range(pairs):
        z = rng.gauss(0.0, 1.0)
        pair_total = 0.0
        for zz in (z, -z):
            st = p.spot * math.exp(drift + diffusion * zz)
            call_payoff = max(st - p.strike, 0.0)
            put_payoff = max(p.strike - st, 0.0)
            call_sum += call_payoff
            put_sum += put_payoff
            pair_total += call_payoff if p.option_type == "call" else put_payoff
            if (p.option_type == "call" and st > p.strike) or (
                p.option_type == "put" and st < p.strike
            ):
                itm += 1
            total += 1
        pair_payoffs.append(0.5 * pair_total)
    n = len(pair_payoffs)
    mean = sum(pair_payoffs) / n
    var = sum((x - mean) ** 2 for x in pair_payoffs) / (n - 1)
    se = math.sqrt(var / n) * disc
    return {
        "price": mean * disc,
        "se": se,
        "pairs": pairs,
        "paths": total,
        "itm_share": itm / total,
        "paired_call": call_sum / total * disc,
        "paired_put": put_sum / total * disc,
    }


def implied_vol_bounds(p: OptionParams) -> tuple[float, float]:
    disc = math.exp(-p.rate * p.maturity)
    if p.option_type == "call":
        return max(p.spot - p.strike * disc, 0.0), p.spot
    return max(p.strike * disc - p.spot, 0.0), p.strike * disc


@dataclass(frozen=True)
class ImpliedVolResult:
    """Dynamic-bracket implied-vol inversion with pricing-residual check (R4)."""

    iv: float
    repriced: float
    residual: float
    upper_bracket_used: float
    iterations: int


def solve_implied_volatility(
    p: OptionParams, market_price: float
) -> ImpliedVolResult | None:
    """Invert Black-Scholes with dynamic upper-bracket expansion (R4).

    The upper bracket doubles from 500% up to ``max_vol = 100.0`` instead of
    silently capping at 500% (S=K=100, T=1/365, r=0, price=12 -> 576.85%).
    Returns ``None`` when the quote breaks no-arbitrage bounds, is
    non-finite, exceeds ``max_vol``, or fails the mandatory residual check
    ``abs(BS(iv) - market_price) <= max(tol * 100, 1e-5)`` with tol=1e-8.
    Mirrors ``mc_lab.review_helpers.solve_implied_volatility``; duplicated
    here so the hosted agent stays single-file / standard-library only.
    """
    if not math.isfinite(market_price):
        return None
    if (
        not math.isfinite(p.spot)
        or not math.isfinite(p.strike)
        or not math.isfinite(p.maturity)
        or not math.isfinite(p.rate)
        or p.spot <= 0
        or p.strike <= 0
        or p.maturity <= 0
        or p.option_type not in ("call", "put")
    ):
        return None
    lower, upper = implied_vol_bounds(p)
    if not (lower < market_price < upper):
        return None

    probe = OptionParams(p.spot, p.strike, p.maturity, p.rate, 0.2, p.option_type)

    def price_at(vol: float) -> float:
        probe.vol = vol
        return black_scholes(probe)["price"]

    lo, hi = 1e-8, 5.0
    p_hi = price_at(hi)
    while p_hi < market_price and hi < 100.0:
        lo = hi
        hi = min(hi * 2.0, 100.0)
        p_hi = price_at(hi)
    if p_hi < market_price:
        return None

    upper_used = hi
    mid = 0.5 * (lo + hi)
    p_mid = price_at(mid)
    iterations = 0
    for _iteration in range(1, 201):
        iterations = _iteration
        mid = 0.5 * (lo + hi)
        p_mid = price_at(mid)
        if abs(p_mid - market_price) <= 1e-10 or (hi - lo) <= 1e-13:
            break
        if p_mid < market_price:
            lo = mid
        else:
            hi = mid

    residual = abs(p_mid - market_price)
    if residual > max(1e-8 * 100.0, 1e-5):
        return None
    return ImpliedVolResult(
        iv=mid,
        repriced=p_mid,
        residual=residual,
        upper_bracket_used=upper_used,
        iterations=iterations,
    )


def implied_vol(p: OptionParams, market_price: float) -> float | None:
    """Implied volatility; None when no valid IV exists (see solver above)."""
    result = solve_implied_volatility(p, market_price)
    return result.iv if result is not None else None


_NUM = r"(-?\d+(?:\.\d+)?)"
_SEP = r"(?:\s*(?:[=:]|is|to|at|为|是|改成|改为|设为|调到|调成|等于)\s*|\s+)"

_ZH_MATURITY_WORDS: list[tuple[str, float]] = [
    (r"一年半|1年半", 1.5),
    (r"半年|half\s+a?\s*year", 0.5),
    (r"一个季度|一季度|三个月", 0.25),
    (r"六个月", 0.5),
    (r"九个月", 0.75),
    (r"两年|二年", 2.0),
    (r"一年", 1.0),
]


def parse_request(
    text: str, prev: OptionParams | None = None
) -> tuple[OptionParams, dict]:
    lang = detect_language(text)
    t = text.lower().strip()
    p = replace(prev) if prev is not None else OptionParams()
    parsed_fields: set[str] = set()
    extras: dict = {
        "lang": lang,
        "wants": set(),
        "parsed_fields": parsed_fields,
        "is_followup": prev is not None,
        "is_reset": bool(re.search(r"\breset\b|\bclear\b|重置|重新开始|清空上下文", t)),
    }

    if re.search(r"\bput\b|看跌|认沽|卖权", t):
        p.option_type = "put"
        parsed_fields.add("option_type")
    elif re.search(r"\bcall\b|看涨|认购|买权", t):
        p.option_type = "call"
        parsed_fields.add("option_type")

    def grab(patterns: list[str]) -> tuple[float, bool] | None:
        for pat in patterns:
            m = re.search(pat, t)
            if m:
                val = float(m.group(1))
                has_pct = m.lastindex is not None and m.lastindex >= 2 and bool(m.group(2))
                return val, has_pct
        return None

    spot_m = grab([
        rf"\b(?:spot|s)\b{_SEP}?{_NUM}",
        rf"(?:现价|股价|标的价|标的价格|当前价)\s*(?:[=:]|为|是|改成|改为|设为)?\s*{_NUM}",
    ])
    if spot_m is not None:
        p.spot = spot_m[0]
        parsed_fields.add("spot")

    strike_m = grab([
        rf"\b(?:strike|k)\b{_SEP}?{_NUM}",
        rf"(?:行权价|执行价|履约价)\s*(?:[=:]|为|是|改成|改为|设为)?\s*{_NUM}",
    ])
    if strike_m is not None:
        p.strike = strike_m[0]
        parsed_fields.add("strike")

    vol_m = grab([
        rf"\b(?:vol|volatility|sigma)\b{_SEP}?{_NUM}\s*(%)?",
        rf"σ\s*(?:[=:]|为|是)?\s*{_NUM}\s*(%)?",
        rf"(?:波动率|波动)\s*(?:[=:]|为|是|改成|改为|设为|调到|调成)?\s*{_NUM}\s*(%)?",
    ])
    if vol_m is not None:
        v_val, has_pct = vol_m
        p.vol = v_val / 100.0 if has_pct or abs(v_val) > 1.5 else v_val
        parsed_fields.add("vol")

    rate_m = grab([
        rf"\b(?:rate|rf|r)\b{_SEP}?{_NUM}\s*(%)?",
        rf"(?:无风险利率|利率)\s*(?:[=:]|为|是|改成|改为|设为|调到|调成)?\s*{_NUM}\s*(%)?",
    ])
    if rate_m is not None:
        r_val, has_pct = rate_m
        p.rate = r_val / 100.0 if has_pct or abs(r_val) > 1.5 else r_val
        parsed_fields.add("rate")

    maturity_set = False
    for pat, yrs in _ZH_MATURITY_WORDS:
        if re.search(pat, t):
            p.maturity = yrs
            parsed_fields.add("maturity")
            maturity_set = True
            break

    if not maturity_set:
        days_m = grab([rf"{_NUM}\s*(?:days?|d\b|天|日)"])
        weeks_m = grab([rf"{_NUM}\s*(?:weeks?|w\b|周)"])
        months_m = grab([rf"{_NUM}\s*(?:months?|mo\b|m\b|个月|月)"])
        years_m = grab([
            rf"\b(?:maturity|expiry|t)\b{_SEP}?{_NUM}\s*(?:y\b|years?|年)?",
            rf"(?:到期|期限|到期时间)\s*(?:[=:]|为|是|改成|改为|设为)?\s*{_NUM}\s*(?:y\b|years?|年)?",
            rf"{_NUM}\s*(?:years?|y\b|年)",
        ])
        if days_m is not None:
            p.maturity = days_m[0] / 365.0
            parsed_fields.add("maturity")
        elif weeks_m is not None:
            p.maturity = weeks_m[0] / 52.0
            parsed_fields.add("maturity")
        elif months_m is not None:
            p.maturity = months_m[0] / 12.0
            parsed_fields.add("maturity")
        elif years_m is not None:
            p.maturity = years_m[0]
            parsed_fields.add("maturity")

    wants_iv = bool(re.search(r"implied|\biv\b|隐含波动率|隐含", t))
    if wants_iv:
        extras["wants"].add("iv")
        market_m = grab([
            rf"(?:market\s*price|market|price)\s*(?:[=:]|is|at|=)?\s*{_NUM}",
            rf"(?:市价|市场价|期权价|权利金|价格)\s*(?:[=:]|为|是)?\s*{_NUM}",
        ])
        if market_m is not None:
            extras["market_price"] = market_m[0]

    if re.search(r"greek|delta|gamma|vega|theta|rho|希腊", t):
        extras["wants"].add("greeks")
    if re.search(r"parity|平价", t):
        extras["wants"].add("parity")
    if re.search(r"explain|why|teach|讲解|解释|为什么|什么意思", t):
        extras["wants"].add("explain")

    return p, extras


def tutor_note(p: OptionParams, bs: dict, mc: dict, lang: str = "en") -> str:
    moneyness = p.spot / p.strike
    is_call = p.option_type == "call"
    # Separate Call/Put intrinsic formulas; time value keeps its sign so a
    # deep-ITM European put at r > 0 can show negative time value (R4).
    intrinsic = max(p.spot - p.strike, 0.0) if is_call else max(p.strike - p.spot, 0.0)
    time_value = bs["price"] - intrinsic
    abs_diff = abs(mc["price"] - bs["price"])
    estimable = math.isfinite(mc["se"]) and mc["se"] > 0
    gap_se = abs_diff / mc["se"] if estimable else None
    delta_abs = abs(bs["delta"])

    if lang == "zh":
        if 0.97 <= moneyness <= 1.03:
            pos = f"平值附近（ATM），当前价格 {bs['price']:.4f} 几乎全部是时间价值（{time_value:.4f}），对波动率最敏感"
        elif (is_call and moneyness > 1.03) or (not is_call and moneyness < 0.97):
            pos = f"实值（ITM），价格由内在价值 {intrinsic:.4f} 和时间价值 {time_value:.4f} 组成"
        else:
            pos = f"虚值（OTM），内在价值为 0，全部 {bs['price']:.4f} 都是时间价值"

        if is_call:
            expl = (
                f"内在价值 = max(S − K, 0) = {intrinsic:.4f}，"
                f"时间价值 = 期权价格 − 内在价值 = {time_value:.4f}。"
                f"Delta = {bs['delta']:+.4f}（非负）：标的上涨时看涨期权价值上升，"
                f"标的每上涨 1 元价格大约上升 {delta_abs:.2f} 元。"
                f"到期收益 max(S_T − K, 0) 下行损失以期权费为限，上行收益理论无上限。"
            )
            myth = (
                "常见误区：波动率变大并不会让看涨期权“更危险所以更便宜”——"
                "下行损失以权利金为限、上行收益理论无上限，波动率上升会推高看涨期权价格。"
            )
        else:
            neg_tv = (
                "（正利率下深度实值欧式看跌期权因行权价折现可出现负时间价值）"
                if time_value < 0
                else ""
            )
            expl = (
                f"内在价值 = max(K − S, 0) = {intrinsic:.4f}，"
                f"时间价值 = 期权价格 − 内在价值 = {time_value:.4f}{neg_tv}。"
                f"Delta = {bs['delta']:+.4f}（非正）：标的上涨时看跌期权价值下降，"
                f"标的下跌时价值上升，标的每上涨 1 元价格大约下降 {delta_abs:.2f} 元。"
                f"到期收益 max(K − S_T, 0) 存在上限，最高不超过行权价 K = {p.strike:.2f}"
                f"（当 S_T = 0 时达到），并非无上限。"
            )
            myth = (
                "常见误区：波动率变大并不会让看跌期权“更危险所以更便宜”——"
                "到期收益虽存在上限（最高不超过行权价 K），但买方下行损失以权利金为限，"
                "收益结构的凸性仍使波动率上升推高看跌期权价格。"
            )

        if gap_se is None:
            gap_text = (
                f"蒙特卡洛结果 {mc['price']:.4f} 与 Black-Scholes 解析解 {bs['price']:.4f} "
                f"绝对误差 {abs_diff:.4f}；样本方差为零，标准化 z 值不可估计（标准误为 0），"
                f"请增加路径数或改用稀有事件方法，不要把零标准误读成完全吻合。"
            )
        else:
            gap_text = (
                f"蒙特卡洛结果 {mc['price']:.4f} 与 Black-Scholes 解析解 {bs['price']:.4f} 相差 "
                f"{gap_se:.2f} 个标准误（绝对误差 {abs_diff:.4f}），这属于正常抽样噪声"
                f"（增加路径数会按 1/√N 缩小）。"
            )
        return (
            f"**直觉讲解**：这笔{'看涨' if is_call else '看跌'}期权处于{pos}。{expl}"
            f"Theta = {bs['theta_per_day']:.4f}/天 表示在其他条件不变时，每天流逝的时间价值。\n"
            f"**误差与纠偏**：{gap_text}{myth}"
        )

    if 0.97 <= moneyness <= 1.03:
        pos = (
            f"at-the-money (ATM), where almost all of the {bs['price']:.4f} price "
            f"is time value ({time_value:.4f}) and sensitivity to volatility is highest"
        )
    elif (is_call and moneyness > 1.03) or (not is_call and moneyness < 0.97):
        pos = (
            f"in-the-money (ITM): {intrinsic:.4f} intrinsic value plus "
            f"{time_value:.4f} time value"
        )
    else:
        pos = (
            f"out-of-the-money (OTM): zero intrinsic value, so the entire "
            f"{bs['price']:.4f} price is time value"
        )

    if is_call:
        expl = (
            f"Intrinsic value = max(S - K, 0) = {intrinsic:.4f}, "
            f"time value = price - intrinsic = {time_value:.4f}. "
            f"Delta = {bs['delta']:+.4f} (>= 0): call value rises as spot rises. "
            f"Expiry payoff max(S_T - K, 0) has downside capped at the premium "
            f"and unbounded upside."
        )
        myth = (
            "Common misconception: higher volatility does not make a call cheaper "
            "for being 'riskier' — downside is capped at the premium while upside "
            "is unbounded, so higher volatility raises the call price."
        )
    else:
        neg_tv = (
            " (negative time value can occur for deep ITM European puts when "
            "r > 0 due to discounting K)"
            if time_value < 0
            else ""
        )
        expl = (
            f"Intrinsic value = max(K - S, 0) = {intrinsic:.4f}, "
            f"time value = price - intrinsic = {time_value:.4f}{neg_tv}. "
            f"Delta = {bs['delta']:+.4f} (<= 0): put value falls as spot rises "
            f"and rises as spot falls. "
            f"Expiry payoff max(K - S_T, 0) is bounded above by K = {p.strike:.2f} "
            f"(reached if S_T = 0), not unbounded."
        )
        myth = (
            "Common misconception: higher volatility does not make a put cheaper "
            "for being 'riskier' — the payoff is bounded above by K, but the "
            "buyer's downside is capped at the premium and the convex payoff "
            "still makes higher volatility raise the put price."
        )

    if gap_se is None:
        gap_text = (
            f"The Monte Carlo estimate {mc['price']:.4f} vs Black-Scholes "
            f"{bs['price']:.4f}: absolute diff = {abs_diff:.4f}, standardized "
            f"z-score Not estimable (SE = 0) because sample variance is zero; "
            f"increase paths or use a rare-event method instead of reading "
            f"zero SE as perfect agreement."
        )
    else:
        gap_text = (
            f"The Monte Carlo estimate {mc['price']:.4f} sits {gap_se:.2f} "
            f"standard errors from Black-Scholes {bs['price']:.4f} "
            f"(absolute diff = {abs_diff:.4f}) — sampling noise that shrinks "
            f"as 1/sqrt(N), not a pricing bug."
        )
    return (
        f"**Tutor note**: This {p.option_type} is {pos}. {expl} "
        f"Theta ({bs['theta_per_day']:.4f}/day) is the daily time decay.\n"
        f"**MC vs BS & misconception check**: {gap_text} {myth}"
    )


def _unparseable_reply(lang: str) -> str:
    if lang == "zh":
        return (
            "我没能从这句话里识别出期权定价参数，为了不胡乱猜测价格，先不直接出价。\n\n"
            "你可以直接复制下面任意一句试试：\n"
            "- `看涨期权，S=100，K=105，半年，波动率25%`\n"
            "- `看跌期权，现价100，行权价95，到期6个月，利率3%，波动率30%`\n"
            "- `隐含波动率，看涨期权 S=100 K=100 1年 市价 12`"
        )
    return (
        "I couldn't recognize option parameters in that message, so I won't guess a price.\n\n"
        "Try copying one of these:\n"
        "- `price a call, S=100, K=105, 6 months, vol 25%`\n"
        "- `put with spot 100, strike 95, T=0.5, rate 3%, vol 30%`\n"
        "- `implied vol for a call, S=100, K=100, 1 year, market price 12`"
    )


def price_with_state(
    text: str, prev: OptionParams | None = None
) -> tuple[str, OptionParams | None]:
    p, extras = parse_request(text, prev=prev)
    lang = extras["lang"]
    parsed_fields: set[str] = extras["parsed_fields"]
    wants: set[str] = extras["wants"]

    if extras["is_reset"]:
        msg = (
            "已清空上一轮参数。请发送新的期权条件，例如：`看涨期权 S=100 K=105 半年 波动率25%`。"
            if lang == "zh"
            else "Cleared previous parameters. Send a new option request, e.g. `price a call S=100 K=105 6m vol 25%`."
        )
        return msg, None

    if not parsed_fields and not wants:
        return _unparseable_reply(lang), prev

    if "iv" in wants and "market_price" not in extras and not parsed_fields:
        if lang == "zh":
            return (
                "计算隐含波动率需要知道**期权市场价**。\n"
                "可以直接这样说：`隐含波动率，市价 12`（会沿用当前参数），或完整写："
                "`看涨期权 S=100 K=100 1年 隐含波动率 市价 12`。",
                prev,
            )
        return (
            "To solve for implied volatility, please include the **market price**.\n"
            "Try: `implied vol, market price 12` (reuses your last parameters) or "
            "`implied vol for a call, S=100, K=100, 1y, market price 12`.",
            prev,
        )

    errors = p.validate(lang=lang)
    if errors:
        if lang == "zh":
            return (
                "参数有误，暂时无法定价：\n- "
                + "\n- ".join(errors)
                + "\n\n可以照这样修改后重试：`看涨期权，S=100，K=105，半年，波动率25%`",
                prev,
            )
        return (
            "I could not price that due to invalid parameters:\n- "
            + "\n- ".join(errors)
            + "\n\nTry a valid example like: `price a call, S=100, K=105, 6 months, vol 25%`",
            prev,
        )

    bs = black_scholes(p)
    mc = monte_carlo(p)
    parity_exact = p.spot - p.strike * math.exp(-p.rate * p.maturity)
    parity_mc = mc["paired_call"] - mc["paired_put"]

    all_fields = {"spot", "strike", "maturity", "rate", "vol", "option_type"}
    missing = all_fields - parsed_fields
    context_note = ""
    if prev is not None and parsed_fields:
        if lang == "zh":
            names = {
                "option_type": f"类型→{'看涨' if p.option_type == 'call' else '看跌'}",
                "spot": f"S→{p.spot:g}",
                "strike": f"K→{p.strike:g}",
                "maturity": f"T→{p.maturity:g}年",
                "rate": f"r→{p.rate:.2%}",
                "vol": f"σ→{p.vol:.2%}",
            }
            changed = "，".join(names[f] for f in sorted(parsed_fields))
            context_note = f"（基于上一轮增量更新：{changed}）"
        else:
            names = {
                "option_type": f"type->{p.option_type}",
                "spot": f"S->{p.spot:g}",
                "strike": f"K->{p.strike:g}",
                "maturity": f"T->{p.maturity:g}y",
                "rate": f"r->{p.rate:.2%}",
                "vol": f"vol->{p.vol:.2%}",
            }
            changed = ", ".join(names[f] for f in sorted(parsed_fields))
            context_note = f"(Updated from previous turn: {changed})"
    elif prev is None and missing:
        if lang == "zh":
            context_note = "（未提及的参数暂按实验室默认值补齐：S=100, K=100, T=1年, r=5%, σ=20%）"
        else:
            context_note = "(Unmentioned inputs use lab defaults: S=100, K=100, T=1y, r=5%, vol=20%)"

    if lang == "zh":
        kind_zh = "看涨期权 (Call)" if p.option_type == "call" else "看跌期权 (Put)"
        lines = [
            f"**Finance Lab — {kind_zh} 定价**",
            f"参数：S={p.spot:g}, K={p.strike:g}, T={p.maturity:g}年, "
            f"r={p.rate:.2%}, σ={p.vol:.2%} {context_note}".strip(),
            "",
            f"- 蒙特卡洛模拟（对偶变量，{mc['paths']:,} 条路径，种子 42）：**{mc['price']:.4f}** ± {mc['se']:.4f} (1 SE)",
            f"- Black-Scholes 解析解：**{bs['price']:.4f}**",
            f"- 到期实值路径占比：{mc['itm_share']:.1%}",
            f"- 看涨-看跌平价校验：同源配对 Call {mc['paired_call']:.4f} - Put {mc['paired_put']:.4f} = {parity_mc:.4f}"
            f"（理论值 S - Ke^(-rT) = {parity_exact:.4f}，解析误差 {bs['parity_gap']:.2e}）",
            f"- 希腊字母：Delta {bs['delta']:.4f} | Gamma {bs['gamma']:.4f} | "
            f"Vega {bs['vega']:.4f}（每 100% 波动率）| Theta {bs['theta_per_day']:.4f}/天 | "
            f"Rho {bs['rho_per_pct']:.4f}（每 +1% 利率）",
        ]
        if "iv" in wants:
            if "market_price" not in extras:
                lines.append("- 隐含波动率：未提供市价，无法反推。可追问：`隐含波动率，市价 12`")
            else:
                mp = extras["market_price"]
                iv_res = solve_implied_volatility(p, mp)
                lo, hi = implied_vol_bounds(p)
                if iv_res is None:
                    lines.append(
                        f"- 隐含波动率：市价 {mp:g} 超出无套利区间 ({lo:.4f}, {hi:.4f})，不存在有效隐含波动率。"
                        if not (lo < mp < hi)
                        else f"- 隐含波动率：市价 {mp:g} 在无套利区间内，但求解未通过定价残差校验。"
                    )
                else:
                    lines.append(
                        f"- 隐含波动率（按市价 {mp:g} 反推）：**{iv_res.iv:.2%}**"
                        f"（定价残差 {iv_res.residual:.2e}）"
                    )
        lines += ["", tutor_note(p, bs, mc, lang="zh")]
        lines += [
            "",
            "想继续试？可以直接追问：`改成看跌，行权价 105`、`波动率改成 30% 呢`、`隐含波动率，市价 12`，"
            "或打开交互实验室：https://keitour-finance-lab.streamlit.app",
        ]
    else:
        kind = "call" if p.option_type == "call" else "put"
        lines = [
            f"**Finance Lab — {kind} pricing**",
            f"Inputs: S={p.spot:g}, K={p.strike:g}, T={p.maturity:g}y, "
            f"r={p.rate:.2%}, vol={p.vol:.2%} {context_note}".strip(),
            "",
            f"- Monte Carlo (antithetic, {mc['paths']:,} paths, seed 42): "
            f"**{mc['price']:.4f}** ± {mc['se']:.4f} (1 SE)",
            f"- Black-Scholes analytic: **{bs['price']:.4f}**",
            f"- Share of paths finishing in-the-money: {mc['itm_share']:.1%}",
            f"- Put-call parity check (same draws): paired call {mc['paired_call']:.4f} - "
            f"paired put {mc['paired_put']:.4f} = {parity_mc:.4f} "
            f"(exact S - Ke^(-rT) = {parity_exact:.4f}, analytic gap {bs['parity_gap']:.2e})",
            f"- Greeks: delta {bs['delta']:.4f} | gamma {bs['gamma']:.4f} | "
            f"vega {bs['vega']:.4f} (per 1.00 vol) | theta {bs['theta_per_day']:.4f}/day | "
            f"rho {bs['rho_per_pct']:.4f} (per +1% rate)",
        ]
        if "iv" in wants:
            if "market_price" not in extras:
                lines.append(
                    "- Implied vol: market price missing. Follow up with e.g. `implied vol, market price 12`."
                )
            else:
                mp = extras["market_price"]
                iv_res = solve_implied_volatility(p, mp)
                lo, hi = implied_vol_bounds(p)
                if iv_res is None:
                    lines.append(
                        f"- Implied vol: market price {mp:g} breaks no-arbitrage bounds "
                        f"({lo:.4f}, {hi:.4f}), so no implied vol exists."
                        if not (lo < mp < hi)
                        else f"- Implied vol: market price {mp:g} is inside the "
                        f"no-arbitrage bounds but failed residual verification."
                    )
                else:
                    lines.append(
                        f"- Implied vol from market price {mp:g}: **{iv_res.iv:.2%}** "
                        f"(pricing residual {iv_res.residual:.2e})"
                    )
        lines += ["", tutor_note(p, bs, mc, lang="en")]
        lines += [
            "",
            "Want a variant? Follow up with `now a put, strike 105`, `vol 30%`, "
            "`implied vol, market price 12`, or open the full lab: "
            "https://keitour-finance-lab.streamlit.app",
        ]

    return "\n".join(lines), p


HELP_TEXT = (
    "**Finance Lab — Option Pricing & Finance Tutor**\n"
    "I run real Monte Carlo simulations (40,000 antithetic paths) checked live "
    "against Black-Scholes, with Greeks, put-call parity, implied volatility, "
    "and plain-language intuition.\n\n"
    "Try:\n"
    "- `Price a call: S=100, K=100, 1 year, vol 20%`\n"
    "- `Put with strike 90, 6m, volatility 35%`\n"
    "- Follow-ups: `now a put, strike 105` or `vol 30%` (I remember your last setup!)\n"
    "- `Implied vol, market price 12`\n"
    "- 中文也支持：`看跌期权，现价100，行权价105，波动率25%，半年`"
)

HELP_TEXT_ZH = (
    "**Finance Lab — 期权定价与金融教学助手**\n"
    "我会真实运行 40,000 条对偶变量蒙特卡洛路径，并与 Black-Scholes 解析解、"
    "看涨-看跌平价、希腊字母（Greeks）及隐含波动率实时对照，附上大白话直觉讲解。\n\n"
    "你可以这样问：\n"
    "- `看涨期权，S=100，K=100，1年，波动率20%`\n"
    "- `看跌期权，行权价95，半年，波动率30%`\n"
    "- 支持连续追问：`改成看跌，行权价105`、`波动率改成30%呢`、`隐含波动率，市价12`\n"
    "- 发送 `重置` 可清空上一轮参数"
)

# ---------------------------------------------------------------------------
# Agent Chat Protocol (ACP) glue for Agentverse / ASI:One.
# Hosted Agent: if the Agentverse editor template already creates `agent`,
# delete the Agent() line below and keep everything else.
# ---------------------------------------------------------------------------
try:
    from uagents import Agent, Context, Protocol
    from uagents_core.contrib.protocols.chat import (
        ChatAcknowledgement,
        ChatMessage,
        EndSessionContent,
        TextContent,
        chat_protocol_spec,
    )

    _UAGENTS_AVAILABLE = True
except ImportError:  # local checkout without the optional uagents dependency
    _UAGENTS_AVAILABLE = False

SESSION_STORE = SessionStore()

if _UAGENTS_AVAILABLE:
    agent = Agent()
    chat_proto = Protocol(spec=chat_protocol_spec)
else:  # pragma: no cover - exercised only without uagents installed
    agent = None
    chat_proto = None


def create_text_chat(text, end_session=False):
    content = [TextContent(type="text", text=text)]
    if end_session:
        content.append(EndSessionContent(type="end-session"))
    return ChatMessage(
        timestamp=datetime.now(timezone.utc), msg_id=uuid4(), content=content
    )


def extract_text(msg):
    parts = []
    for item in msg.content:
        if isinstance(item, TextContent):
            parts.append(item.text)
    return " ".join(parts).strip()


if _UAGENTS_AVAILABLE:
    _register = chat_proto.on_message(ChatMessage)
else:
    def _register(fn):
        return fn


@_register
async def handle_message(ctx: Context, sender: str, msg: ChatMessage):
    await ctx.send(
        sender,
        ChatAcknowledgement(
            timestamp=datetime.now(timezone.utc), acknowledged_msg_id=msg.msg_id
        ),
    )
    text = extract_text(msg)
    ctx.logger.info("Finance Lab request: " + text[:200])
    lowered = text.lower().strip()
    if not text or lowered in ("hi", "hello", "help", "start", "你好", "帮助", "开始"):
        help_msg = HELP_TEXT_ZH if detect_language(text) == "zh" else HELP_TEXT
        await ctx.send(sender, create_text_chat(help_msg))
        return
    try:
        prev = SESSION_STORE.get(sender)
        reply, next_params = price_with_state(text, prev=prev)
        if next_params is None:
            SESSION_STORE.reset(sender)
        else:
            SESSION_STORE.set(sender, next_params)
    except Exception as exc:  # keep the agent alive on unexpected input
        ctx.logger.info("pricing error: " + str(exc))
        if detect_language(text) == "zh":
            reply = (
                "定价过程中遇到异常，请换一种更清晰的表述重试，"
                "例如：`看涨期权，S=100，K=105，半年，波动率25%`。"
            )
        else:
            reply = (
                "Something went wrong pricing that. Please try a simpler request, "
                "e.g. `price a call S=100 K=105 vol 25% 6 months`."
            )
    await ctx.send(sender, create_text_chat(reply))


if _UAGENTS_AVAILABLE:
    _register_ack = chat_proto.on_message(ChatAcknowledgement)
else:
    def _register_ack(fn):
        return fn


@_register_ack
async def handle_ack(ctx: Context, sender: str, msg: ChatAcknowledgement):
    ctx.logger.info("ack received for " + str(msg.acknowledged_msg_id))


if _UAGENTS_AVAILABLE:
    agent.include(chat_proto, publish_manifest=True)

if __name__ == "__main__":
    if not _UAGENTS_AVAILABLE:
        raise SystemExit("Install the optional uagents package to run the hosted agent.")
    agent.run()
