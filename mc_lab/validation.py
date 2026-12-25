"""Shared input-validation helpers for Finance Lab pages and CLI.

Standard-library-only validators with bilingual (English / 中文) messages and
clean ``ValueError`` semantics. All error strings are guaranteed to be single
line so CLI callers can emit ``error: <message>`` on stderr and exit with
status code 2 without custom formatting.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence

SUPPORTED_LANGS: tuple[str, ...] = ("en", "zh", "bilingual")

# Built-in bilingual field labels for common quantitative-finance parameters.
FIELD_LABELS_ZH: dict[str, str] = {
    "spot": "标的现价 (spot)",
    "s0": "初始价格 (S0)",
    "strike": "行权价 (strike)",
    "maturity": "到期期限 (maturity)",
    "t": "到期期限 (T)",
    "rate": "无风险利率 (rate)",
    "r": "无风险利率 (r)",
    "dividend_yield": "股息率 (q)",
    "q": "股息率 (q)",
    "vol": "波动率 (vol)",
    "sigma": "波动率 (sigma)",
    "volatility": "波动率 (volatility)",
    "price": "价格 (price)",
    "option_type": "期权类型 (option_type)",
    "probability": "概率 (probability)",
    "p": "概率 (p)",
    "confidence": "置信水平 (confidence)",
    "alpha": "显著性水平 (alpha)",
    "correlation": "相关系数 (correlation)",
    "rho": "相关系数 (rho)",
    "seed": "随机种子 (seed)",
    "paths": "模拟路径数 (paths)",
    "n_paths": "模拟路径数 (n_paths)",
    "steps": "时间步数 (steps)",
    "n_steps": "时间步数 (n_steps)",
    "weights": "资产权重 (weights)",
}

DEFAULT_MAX_SEED = 2**32 - 1


def normalize_lang(lang: str | None) -> str:
    """Normalize language selector to ``'en'``, ``'zh'``, or ``'bilingual'``."""
    if not lang:
        return "en"
    cleaned = lang.strip().lower()
    if cleaned in {"en", "english"}:
        return "en"
    if cleaned in {"zh", "cn", "chinese", "中文"}:
        return "zh"
    if cleaned in {"bilingual", "both", "dual", "双语"}:
        return "bilingual"
    raise ValueError(f"Unsupported language {lang!r}; expected one of {SUPPORTED_LANGS}")


def _sanitize_line(text: str) -> str:
    """Collapse internal whitespace/newlines so CLI errors stay on one line."""
    return " ".join(text.split())


def _resolve_zh_label(name: str, name_zh: str | None) -> str:
    if name_zh and name_zh.strip():
        return name_zh.strip()
    return FIELD_LABELS_ZH.get(name.strip().lower(), name)


class ValidationError(ValueError):
    """``ValueError`` carrying clean single-line English and Chinese messages."""

    def __init__(
        self,
        message_en: str,
        message_zh: str,
        *,
        field: str = "",
        lang: str = "en",
    ) -> None:
        self.message_en = _sanitize_line(message_en)
        self.message_zh = _sanitize_line(message_zh)
        self.field = field
        self.lang = normalize_lang(lang)
        super().__init__(self.format_message(self.lang))

    def format_message(self, lang: str = "en") -> str:
        """Return a single-line message in ``'en'``, ``'zh'``, or ``'bilingual'``."""
        mode = normalize_lang(lang)
        if mode == "en":
            return self.message_en
        if mode == "zh":
            return self.message_zh
        return f"{self.message_en} | {self.message_zh}"


def format_cli_error(exc: BaseException, *, lang: str = "en") -> str:
    """Format an exception as a single ``error: ...`` stderr line for CLI exit 2."""
    if isinstance(exc, ValidationError):
        body = exc.format_message(lang)
    else:
        body = _sanitize_line(str(exc))
    return f"error: {body}"


def _coerce_finite_float(
    value: object,
    name: str,
    *,
    name_zh: str | None = None,
    lang: str = "en",
) -> float:
    zh = _resolve_zh_label(name, name_zh)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValidationError(
            f"{name} must be a finite number (got {value!r}).",
            f"{zh} 必须为有限数值（当前为 {value!r}）。",
            field=name,
            lang=lang,
        )
    num = float(value)
    if not math.isfinite(num):
        raise ValidationError(
            f"{name} must be finite (got {value!r}).",
            f"{zh} 必须为有限值（不能为 NaN 或无穷大，当前为 {value!r}）。",
            field=name,
            lang=lang,
        )
    return num


def _coerce_exact_int(
    value: object,
    name: str,
    *,
    name_zh: str | None = None,
    lang: str = "en",
) -> int:
    zh = _resolve_zh_label(name, name_zh)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValidationError(
            f"{name} must be an integer (got {value!r}).",
            f"{zh} 必须为整数（当前为 {value!r}）。",
            field=name,
            lang=lang,
        )
    return int(value)


def validate_finite(
    value: object,
    name: str = "value",
    *,
    name_zh: str | None = None,
    lang: str = "en",
) -> float:
    """Ensure ``value`` is a finite real number (negative, zero, or positive)."""
    return _coerce_finite_float(value, name, name_zh=name_zh, lang=lang)


def validate_positive(
    value: object,
    name: str = "value",
    *,
    name_zh: str | None = None,
    lang: str = "en",
) -> float:
    """Ensure ``value`` is a finite number strictly greater than 0."""
    num = _coerce_finite_float(value, name, name_zh=name_zh, lang=lang)
    if num <= 0.0:
        zh = _resolve_zh_label(name, name_zh)
        raise ValidationError(
            f"{name} must be > 0 (got {num:g}).",
            f"{zh} 必须大于 0（当前为 {num:g}）。",
            field=name,
            lang=lang,
        )
    return num


def validate_non_negative(
    value: object,
    name: str = "value",
    *,
    name_zh: str | None = None,
    lang: str = "en",
) -> float:
    """Ensure ``value`` is a finite number greater than or equal to 0."""
    num = _coerce_finite_float(value, name, name_zh=name_zh, lang=lang)
    if num < 0.0:
        zh = _resolve_zh_label(name, name_zh)
        raise ValidationError(
            f"{name} must be >= 0 (got {num:g}).",
            f"{zh} 必须大于等于 0（当前为 {num:g}）。",
            field=name,
            lang=lang,
        )
    return num


def validate_range(
    value: object,
    name: str = "value",
    *,
    min_value: float | None = None,
    max_value: float | None = None,
    inclusive_min: bool = True,
    inclusive_max: bool = True,
    name_zh: str | None = None,
    lang: str = "en",
) -> float:
    """Ensure ``value`` is finite and within the specified numeric interval."""
    num = _coerce_finite_float(value, name, name_zh=name_zh, lang=lang)
    zh = _resolve_zh_label(name, name_zh)

    if min_value is not None:
        too_small = num < min_value if inclusive_min else num <= min_value
        if too_small:
            op = ">=" if inclusive_min else ">"
            op_zh = "大于等于" if inclusive_min else "大于"
            raise ValidationError(
                f"{name} must be {op} {min_value:g} (got {num:g}).",
                f"{zh} 必须{op_zh} {min_value:g}（当前为 {num:g}）。",
                field=name,
                lang=lang,
            )

    if max_value is not None:
        too_large = num > max_value if inclusive_max else num >= max_value
        if too_large:
            op = "<=" if inclusive_max else "<"
            op_zh = "小于等于" if inclusive_max else "小于"
            raise ValidationError(
                f"{name} must be {op} {max_value:g} (got {num:g}).",
                f"{zh} 必须{op_zh} {max_value:g}（当前为 {num:g}）。",
                field=name,
                lang=lang,
            )

    return num


def validate_probability(
    value: object,
    name: str = "probability",
    *,
    strict: bool = False,
    name_zh: str | None = None,
    lang: str = "en",
) -> float:
    """Ensure ``value`` lies in ``[0, 1]`` (or ``(0, 1)`` when ``strict=True``)."""
    num = _coerce_finite_float(value, name, name_zh=name_zh, lang=lang)
    in_bounds = (0.0 < num < 1.0) if strict else (0.0 <= num <= 1.0)
    if not in_bounds:
        zh = _resolve_zh_label(name, name_zh)
        interval = "(0, 1)" if strict else "[0, 1]"
        raise ValidationError(
            f"{name} must be in {interval} (got {num:g}).",
            f"{zh} 必须在区间 {interval} 内（当前为 {num:g}）。",
            field=name,
            lang=lang,
        )
    return num


def validate_correlation(
    value: object,
    name: str = "correlation",
    *,
    strict: bool = False,
    name_zh: str | None = None,
    lang: str = "en",
) -> float:
    """Ensure ``value`` lies in ``[-1, 1]`` (or ``(-1, 1)`` when ``strict=True``)."""
    num = _coerce_finite_float(value, name, name_zh=name_zh, lang=lang)
    in_bounds = (-1.0 < num < 1.0) if strict else (-1.0 <= num <= 1.0)
    if not in_bounds:
        zh = _resolve_zh_label(name, name_zh)
        interval = "(-1, 1)" if strict else "[-1, 1]"
        raise ValidationError(
            f"{name} must be in {interval} (got {num:g}).",
            f"{zh} 必须在区间 {interval} 内（当前为 {num:g}）。",
            field=name,
            lang=lang,
        )
    return num


def validate_seed(
    value: object,
    name: str = "seed",
    *,
    allow_none: bool = False,
    min_seed: int = 0,
    max_seed: int | None = DEFAULT_MAX_SEED,
    name_zh: str | None = None,
    lang: str = "en",
) -> int | None:
    """Ensure ``value`` is a valid integer random seed (default ``0 .. 2**32 - 1``)."""
    if value is None:
        if allow_none:
            return None
        zh = _resolve_zh_label(name, name_zh)
        raise ValidationError(
            f"{name} must be an integer >= {min_seed} (got None).",
            f"{zh} 必须为大于等于 {min_seed} 的整数（不能为 None）。",
            field=name,
            lang=lang,
        )

    seed = _coerce_exact_int(value, name, name_zh=name_zh, lang=lang)
    zh = _resolve_zh_label(name, name_zh)
    if seed < min_seed:
        raise ValidationError(
            f"{name} must be >= {min_seed} (got {seed}).",
            f"{zh} 必须大于等于 {min_seed}（当前为 {seed}）。",
            field=name,
            lang=lang,
        )
    if max_seed is not None and seed > max_seed:
        raise ValidationError(
            f"{name} must be <= {max_seed} (got {seed}).",
            f"{zh} 必须小于等于 {max_seed}（当前为 {seed}）。",
            field=name,
            lang=lang,
        )
    return seed


def validate_positive_int(
    value: object,
    name: str = "count",
    *,
    min_value: int = 1,
    max_value: int | None = None,
    name_zh: str | None = None,
    lang: str = "en",
) -> int:
    """Ensure ``value`` is an integer within ``[min_value, max_value]``."""
    count = _coerce_exact_int(value, name, name_zh=name_zh, lang=lang)
    zh = _resolve_zh_label(name, name_zh)
    if count < min_value:
        raise ValidationError(
            f"{name} must be an integer >= {min_value} (got {count}).",
            f"{zh} 必须为大于等于 {min_value} 的整数（当前为 {count}）。",
            field=name,
            lang=lang,
        )
    if max_value is not None and count > max_value:
        raise ValidationError(
            f"{name} must be <= {max_value} (got {count}).",
            f"{zh} 必须小于等于 {max_value}（当前为 {count}）。",
            field=name,
            lang=lang,
        )
    return count


def validate_path_count(
    value: object,
    name: str = "paths",
    *,
    min_paths: int = 1,
    max_paths: int | None = 5_000_000,
    name_zh: str | None = None,
    lang: str = "en",
) -> int:
    """Ensure Monte Carlo path count is a sane positive integer."""
    return validate_positive_int(
        value,
        name=name,
        min_value=min_paths,
        max_value=max_paths,
        name_zh=name_zh,
        lang=lang,
    )


def validate_option_type(
    value: object,
    name: str = "option_type",
    *,
    name_zh: str | None = None,
    lang: str = "en",
) -> str:
    """Ensure ``value`` is ``'call'`` or ``'put'`` (case-insensitive)."""
    if not isinstance(value, str):
        zh = _resolve_zh_label(name, name_zh)
        raise ValidationError(
            f"{name} must be 'call' or 'put' (got {value!r}).",
            f"{zh} 必须为 'call' 或 'put'（当前为 {value!r}）。",
            field=name,
            lang=lang,
        )
    normalized = value.strip().lower()
    if normalized not in {"call", "put"}:
        zh = _resolve_zh_label(name, name_zh)
        raise ValidationError(
            f"{name} must be 'call' or 'put' (got {value!r}).",
            f"{zh} 必须为 'call' 或 'put'（当前为 {value!r}）。",
            field=name,
            lang=lang,
        )
    return normalized


def validate_weights(
    weights: Iterable[object],
    name: str = "weights",
    *,
    require_sum_one: bool = True,
    allow_short: bool = True,
    tol: float = 1e-6,
    name_zh: str | None = None,
    lang: str = "en",
) -> tuple[float, ...]:
    """Validate a non-empty sequence of finite portfolio weights."""
    zh = _resolve_zh_label(name, name_zh)
    if isinstance(weights, (str, bytes)):
        raise ValidationError(
            f"{name} must be a sequence of finite numbers.",
            f"{zh} 必须为有限数值序列。",
            field=name,
            lang=lang,
        )
    items: Sequence[object] = tuple(weights)
    if not items:
        raise ValidationError(
            f"{name} must not be empty.",
            f"{zh} 不能为空。",
            field=name,
            lang=lang,
        )
    cleaned = tuple(
        _coerce_finite_float(w, f"{name}[{i}]", name_zh=f"{zh}[{i}]", lang=lang)
        for i, w in enumerate(items)
    )
    if not allow_short and any(w < -tol for w in cleaned):
        raise ValidationError(
            f"{name} must be non-negative when shorting is disabled.",
            f"禁止做空时 {zh} 不能包含负值。",
            field=name,
            lang=lang,
        )
    if require_sum_one:
        total = sum(cleaned)
        if abs(total - 1.0) > tol:
            raise ValidationError(
                f"{name} must sum to 1 (got {total:.6f}).",
                f"{zh} 之和必须等于 1（当前为 {total:.6f}）。",
                field=name,
                lang=lang,
            )
    return cleaned


def validate_bs_inputs(
    *,
    spot: object,
    strike: object,
    maturity: object,
    rate: object,
    vol: object,
    dividend_yield: object = 0.0,
    option_type: object = "call",
    allow_zero_maturity: bool = False,
    allow_zero_vol: bool = False,
    lang: str = "en",
) -> tuple[float, float, float, float, float, float, str]:
    """Validate standard Black-Scholes inputs without rejecting valid defaults.

    Rates (``rate`` and ``dividend_yield``) may be negative, zero, or positive.
    """
    s = validate_positive(spot, "spot", lang=lang)
    k = validate_positive(strike, "strike", lang=lang)
    t = (
        validate_non_negative(maturity, "maturity", lang=lang)
        if allow_zero_maturity
        else validate_positive(maturity, "maturity", lang=lang)
    )
    r = validate_finite(rate, "rate", lang=lang)
    sigma = (
        validate_non_negative(vol, "vol", lang=lang)
        if allow_zero_vol
        else validate_positive(vol, "vol", lang=lang)
    )
    q = validate_finite(dividend_yield, "dividend_yield", lang=lang)
    opt = validate_option_type(option_type, "option_type", lang=lang)
    return s, k, t, r, sigma, q, opt
