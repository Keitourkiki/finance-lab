"""Shared UI chrome and canonical registry for the 40 Finance Lab pages.

Provides a lightweight, dependency-free (Python standard library + optional
Streamlit) module that lab pages can adopt incrementally without touching any
financial formulas, random seeds, or verification math:

- Canonical registry of all 40 labs (number ``#01``–``#40``, exact page
  filename, canonical English and Chinese titles, and category key) aligned
  with the Round 1 home catalog.
- Standard page header renderer (uniform ``#NN · English / 中文`` title +
  category caption).
- Standard language-toggle label, options, and helper renderer.
- Standard verification-panel renderer (uniform ``Verification · 验证``
  summary banner, pass/fail counts, and per-check expected/actual/tolerance
  formatting that works cleanly inside tabs, containers, and expanders).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

try:
    import streamlit as st
except ModuleNotFoundError:  # Allows dependency-light unit tests without Streamlit
    st = None  # type: ignore[assignment]

EXPECTED_LAB_COUNT = 40

LANGUAGE_TOGGLE_LABEL = "Language / 语言"
LANGUAGE_OPTIONS: tuple[str, str] = ("English", "中文")
LANGUAGE_CODE_BY_OPTION: dict[str, str] = {"English": "en", "中文": "zh"}
LANGUAGE_OPTION_BY_CODE: dict[str, str] = {"en": "English", "zh": "中文"}

VERIFICATION_HEADING_BILINGUAL = "Verification · 验证"
VERIFICATION_HEADING_EN = "Verification"
VERIFICATION_HEADING_ZH = "验证"

BENCHMARK_MC = "10.4205"
BENCHMARK_BS = "10.4506"


@dataclass(frozen=True)
class CategoryMeta:
    """Canonical category metadata consistent with the Round 1 catalog."""

    key: str
    icon: str
    name_en: str
    name_zh: str


@dataclass(frozen=True)
class LabMeta:
    """Canonical metadata for one of the 40 Finance Lab pages."""

    number: int
    filename: str
    title_en: str
    title_zh: str
    category_key: str

    @property
    def badge(self) -> str:
        return f"#{self.number:02d}"

    @property
    def stem(self) -> str:
        return self.filename[:-3] if self.filename.endswith(".py") else self.filename

    @property
    def rel_path(self) -> str:
        return f"pages/{self.filename}"

    def catalog_title(self, lang: str = "bilingual") -> str:
        """Title matching the Round 1 catalog card style."""
        mode = normalize_lang(lang)
        if mode == "en":
            return self.title_en
        if mode == "zh":
            return self.title_zh
        return f"{self.title_en} · {self.title_zh}"

    def header_title(self, lang: str = "bilingual") -> str:
        """Uniform in-page title using ``#NN · ...`` numbering."""
        mode = normalize_lang(lang)
        if mode == "en":
            return f"{self.badge} · {self.title_en}"
        if mode == "zh":
            return f"{self.badge} · {self.title_zh}"
        return f"{self.badge} · {self.title_en} / {self.title_zh}"


@dataclass(frozen=True)
class VerificationCheck:
    """Single verification assertion displayed in the standard panel.

    ``expected``, ``actual``, and ``tolerance`` may be passed either as
    pre-formatted strings (e.g. ``"10.4205"``, ``"~1e-11"``, ``"3 SE"``) or
    as numeric values (``float`` / ``int``), which are formatted consistently.
    """

    name_en: str
    passed: bool
    detail_en: str = ""
    name_zh: str = ""
    detail_zh: str = ""
    expected: float | int | str | None = None
    actual: float | int | str | None = None
    tolerance: float | int | str | None = None


CATEGORIES: tuple[CategoryMeta, ...] = (
    CategoryMeta(
        key="derivatives",
        icon="📈",
        name_en="Derivatives & Option Pricing",
        name_zh="衍生品与期权定价",
    ),
    CategoryMeta(
        key="fixed_income",
        icon="🏦",
        name_en="Fixed Income & Interest Rates",
        name_zh="固定收益与利率模型",
    ),
    CategoryMeta(
        key="portfolio",
        icon="⚖️",
        name_en="Portfolio Theory & Asset Pricing",
        name_zh="投资组合与资产定价",
    ),
    CategoryMeta(
        key="risk_credit",
        icon="🛡️",
        name_en="Risk Management, Credit & Volatility",
        name_zh="风险管理、信用与波动率",
    ),
    CategoryMeta(
        key="corporate_valuation",
        icon="🏢",
        name_en="Corporate Finance & Valuation",
        name_zh="公司金融与估值分析",
    ),
    CategoryMeta(
        key="quant_markets",
        icon="🧮",
        name_en="Quantitative Methods & Market Analysis",
        name_zh="量化方法与市场分析",
    ),
)

CATEGORY_BY_KEY: dict[str, CategoryMeta] = {c.key: c for c in CATEGORIES}


LAB_REGISTRY: tuple[LabMeta, ...] = (
    LabMeta(1, "1_Monte_Carlo_Pricing.py", "Monte Carlo Pricing", "蒙特卡洛期权定价", "derivatives"),
    LabMeta(2, "2_Greeks_Sensitivity.py", "Greeks Sensitivity", "希腊字母敏感度分析", "derivatives"),
    LabMeta(3, "3_Portfolio_Risk.py", "Portfolio Risk", "投资组合风险与 VaR", "risk_credit"),
    LabMeta(4, "4_Bond_Pricing_Yield.py", "Bond Pricing & Yield", "债券定价与到期收益率", "fixed_income"),
    LabMeta(5, "5_Implied_Volatility.py", "Implied Volatility", "隐含波动率与微笑", "derivatives"),
    LabMeta(6, "6_Binomial_Tree.py", "Binomial Tree", "二叉树期权定价", "derivatives"),
    LabMeta(7, "7_Yield_Curve_Fitting.py", "Yield Curve Fitting", "收益率曲线拟合", "fixed_income"),
    LabMeta(8, "8_Option_Strategies.py", "Option Strategies", "多腿期权策略", "derivatives"),
    LabMeta(9, "9_Efficient_Frontier.py", "Efficient Frontier", "马科维茨有效前沿", "portfolio"),
    LabMeta(10, "10_Finite_Difference_PDE.py", "Finite Difference PDE", "有限差分 PDE 定价", "derivatives"),
    LabMeta(11, "11_Exotic_Options.py", "Exotic Options", "奇异期权（亚式与障碍）", "derivatives"),
    LabMeta(12, "12_Interest_Rate_Swaps.py", "Interest Rate Swaps", "利率互换定价", "fixed_income"),
    LabMeta(13, "13_Merton_Credit_Risk.py", "Merton Credit Risk", "默顿结构化信用风险", "risk_credit"),
    LabMeta(14, "14_Heston_Stochastic_Vol.py", "Heston Stochastic Volatility", "Heston 随机波动率模型", "derivatives"),
    LabMeta(15, "15_Black_Litterman.py", "Black-Litterman", "Black-Litterman 资产配置", "portfolio"),
    LabMeta(16, "16_Longstaff_Schwartz.py", "Longstaff-Schwartz", "Longstaff-Schwartz 美式期权", "derivatives"),
    LabMeta(17, "17_Short_Rate_Models.py", "Short-Rate Models", "短期利率模型（Vasicek & CIR）", "fixed_income"),
    LabMeta(18, "18_GARCH_Volatility.py", "GARCH Volatility", "GARCH(1,1) 波动率建模", "risk_credit"),
    LabMeta(19, "19_Risk_Neutral_Density.py", "Risk-Neutral Density", "风险中性密度提取", "derivatives"),
    LabMeta(20, "20_Merton_Jump_Diffusion.py", "Merton Jump-Diffusion", "默顿跳跃扩散模型", "derivatives"),
    LabMeta(21, "21_Gaussian_Copula_CDO.py", "Gaussian Copula CDO", "高斯 Copula 与 CDO 定价", "risk_credit"),
    LabMeta(22, "22_Variance_Swaps.py", "Variance Swaps", "方差互换与波动率凸性", "derivatives"),
    LabMeta(23, "23_SABR_Model.py", "SABR Model", "SABR 波动率模型", "derivatives"),
    LabMeta(24, "24_Kelly_Criterion.py", "Kelly Criterion", "凯利准则与资金管理", "portfolio"),
    LabMeta(25, "25_Pairs_Trading.py", "Pairs Trading", "协整配对交易", "quant_markets"),
    LabMeta(26, "26_Real_Options.py", "Real Options", "实物期权与投资决策", "corporate_valuation"),
    LabMeta(27, "27_Futures_Hedging.py", "Futures Hedging", "期货套期保值", "quant_markets"),
    LabMeta(28, "28_Portfolio_Insurance.py", "Portfolio Insurance", "投资组合保险（CPPI）", "portfolio"),
    LabMeta(29, "29_Convertible_Bonds.py", "Convertible Bonds", "可转换债券定价", "corporate_valuation"),
    LabMeta(30, "30_CDS_Hazard_Rate.py", "CDS Hazard Rate", "CDS 违约强度与曲线拔靴", "risk_credit"),
    LabMeta(31, "31_Interest_Rate_Caps.py", "Interest Rate Caps & Floors", "利率上限与下限期权", "fixed_income"),
    LabMeta(32, "32_Factor_Attribution.py", "Factor Attribution", "多因子归因分析", "portfolio"),
    LabMeta(33, "33_Regime_Switching.py", "Regime Switching", "马尔可夫区制转换", "quant_markets"),
    LabMeta(34, "34_Extreme_Value_Theory.py", "Extreme Value Theory", "极值理论与尾部风险", "risk_credit"),
    LabMeta(35, "35_VaR_Backtesting.py", "VaR Backtesting", "VaR 回测与巴塞尔检验", "risk_credit"),
    LabMeta(36, "36_Optimal_Execution.py", "Optimal Execution", "最优算法执行（Almgren-Chriss）", "quant_markets"),
    LabMeta(37, "37_Hull_White.py", "Hull–White", "Hull-White 利率模型", "fixed_income"),
    LabMeta(38, "38_PCA_Yield_Curve.py", "PCA Yield Curve", "收益率曲线主成分分析", "fixed_income"),
    LabMeta(39, "39_Portfolio_Credit_Risk.py", "Portfolio Credit Risk", "投资组合信用风险", "risk_credit"),
    LabMeta(40, "40_Merton_Portfolio_Choice.py", "Merton Portfolio Choice", "默顿最优消费与投资组合", "portfolio"),
)

LAB_BY_NUMBER: dict[int, LabMeta] = {lab.number: lab for lab in LAB_REGISTRY}
LAB_BY_FILENAME: dict[str, LabMeta] = {lab.filename: lab for lab in LAB_REGISTRY}
LAB_BY_STEM: dict[str, LabMeta] = {lab.stem: lab for lab in LAB_REGISTRY}


def normalize_lang(lang: str | None) -> str:
    """Normalize language labels to ``'en'``, ``'zh'``, or ``'bilingual'``."""
    if not lang:
        return "bilingual"
    cleaned = lang.strip().lower()
    if cleaned in {"en", "english", "eng"}:
        return "en"
    if cleaned in {"zh", "cn", "chinese", "中文", "简体中文"}:
        return "zh"
    if cleaned in {"bilingual", "both", "dual", "双语", "双语 / bilingual"}:
        return "bilingual"
    raise ValueError(f"Unsupported language code/label: {lang!r}")


def get_lab(identifier: int | str | LabMeta) -> LabMeta:
    """Look up a canonical :class:`LabMeta` by number, filename, stem, or path."""
    if isinstance(identifier, LabMeta):
        return identifier
    if isinstance(identifier, int):
        if identifier in LAB_BY_NUMBER:
            return LAB_BY_NUMBER[identifier]
        raise KeyError(f"Unknown lab number: {identifier}")
    key = identifier.strip()
    if "/" in key or "\\" in key:
        key = key.replace("\\", "/").rsplit("/", 1)[-1]
    if key in LAB_BY_FILENAME:
        return LAB_BY_FILENAME[key]
    if key in LAB_BY_STEM:
        return LAB_BY_STEM[key]
    if key.startswith("#") and key[1:].isdigit():
        num = int(key[1:])
        if num in LAB_BY_NUMBER:
            return LAB_BY_NUMBER[num]
    if key.isdigit():
        num = int(key)
        if num in LAB_BY_NUMBER:
            return LAB_BY_NUMBER[num]
    raise KeyError(f"Unknown lab identifier: {identifier!r}")


def get_category(category_key: str) -> CategoryMeta:
    """Look up canonical category metadata by key."""
    if category_key not in CATEGORY_BY_KEY:
        raise KeyError(f"Unknown category key: {category_key!r}")
    return CATEGORY_BY_KEY[category_key]


def format_header_title(identifier: int | str | LabMeta, lang: str = "bilingual") -> str:
    """Format the uniform ``#NN · English / 中文`` (or single-language) header title."""
    return get_lab(identifier).header_title(lang)


def format_category_caption(identifier: int | str | LabMeta, lang: str = "bilingual") -> str:
    """Format the category caption shown under the lab header."""
    lab = get_lab(identifier)
    cat = CATEGORY_BY_KEY[lab.category_key]
    mode = normalize_lang(lang)
    if mode == "en":
        return f"{cat.icon} {cat.name_en}"
    if mode == "zh":
        return f"{cat.icon} {cat.name_zh}"
    return f"{cat.icon} {cat.name_en} · {cat.name_zh}"


def format_verification_heading(lang: str = "bilingual") -> str:
    """Return the standardized verification section heading."""
    mode = normalize_lang(lang)
    if mode == "en":
        return VERIFICATION_HEADING_EN
    if mode == "zh":
        return VERIFICATION_HEADING_ZH
    return VERIFICATION_HEADING_BILINGUAL


def format_check_value(
    value: float | int | str | None,
    *,
    decimals: int = 4,
) -> str | None:
    """Format a check's ``expected`` or ``actual`` value cleanly.

    Pre-formatted strings are preserved verbatim (stripped); numeric values
    use fixed-point formatting in typical ranges and scientific notation for
    very small/large magnitudes.
    """
    if value is None:
        return None
    if isinstance(value, str):
        cleaned = value.strip()
        return cleaned or None
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, int):
        return str(value)
    num = float(value)
    if not math.isfinite(num):
        return str(num)
    if num == 0.0:
        return "0"
    abs_num = abs(num)
    if abs_num < 1e-3 or abs_num >= 1e6:
        return f"{num:.2e}"
    return f"{num:.{decimals}f}"


def format_tolerance(tolerance: float | int | str | None) -> str | None:
    """Format a verification check tolerance cleanly.

    Pre-formatted strings (e.g. ``"3 SE"``, ``"<= 1e-10"``, ``"±0.05"``) are
    preserved verbatim. Numeric tolerances are rendered with compact ``±``
    notation (e.g. ``1e-8`` -> ``"±1e-08"``, ``0.05`` -> ``"±0.05"``).
    """
    if tolerance is None:
        return None
    if isinstance(tolerance, str):
        cleaned = tolerance.strip()
        return cleaned or None
    if isinstance(tolerance, bool):
        return str(tolerance)
    if isinstance(tolerance, int):
        return f"±{tolerance}"
    num = float(tolerance)
    if not math.isfinite(num):
        return str(num)
    if num == 0.0:
        return "0"
    abs_num = abs(num)
    if abs_num < 1e-3 or abs_num >= 1e6:
        return f"±{abs_num:.2g}"
    return f"±{abs_num:g}"


def format_verification_summary(
    passed_count: int,
    total_count: int,
    lang: str = "bilingual",
) -> str:
    """Format the uniform pass-count summary line for EN, ZH, or bilingual mode."""
    mode = normalize_lang(lang)
    if total_count <= 0:
        return _pick_bilingual(
            mode,
            "No verification checks registered.",
            "当前视图尚未注册验证项。",
        )

    if passed_count == total_count:
        return _pick_bilingual(
            mode,
            f"{passed_count}/{total_count} checks passed",
            f"{passed_count}/{total_count} 项验证通过",
        )

    failed_count = total_count - passed_count
    return _pick_bilingual(
        mode,
        f"{passed_count}/{total_count} checks passed ({failed_count} failed)",
        f"{passed_count}/{total_count} 项验证通过（{failed_count} 项未通过）",
    )


def format_check_metrics(check: VerificationCheck, lang: str = "bilingual") -> str:
    """Format ``expected`` / ``actual`` / ``tolerance`` metadata for one check."""
    mode = normalize_lang(lang)
    exp_str = format_check_value(check.expected)
    act_str = format_check_value(check.actual)
    tol_str = format_tolerance(check.tolerance)

    labels = {
        "en": ("expected", "actual", "tol"),
        "zh": ("预期", "实际", "容差"),
        "bilingual": ("expected/预期", "actual/实际", "tol/容差"),
    }[mode]

    parts: list[str] = []
    if exp_str is not None:
        parts.append(f"{labels[0]}={exp_str}")
    if act_str is not None:
        parts.append(f"{labels[1]}={act_str}")
    if tol_str is not None:
        parts.append(f"{labels[2]}={tol_str}")
    return ", ".join(parts)


def format_check_line(check: VerificationCheck, lang: str = "bilingual") -> str:
    """Format a single Markdown bullet row for a :class:`VerificationCheck`."""
    mode = normalize_lang(lang)
    status_tag = (
        _pick_bilingual(mode, "PASS", "通过")
        if check.passed
        else _pick_bilingual(mode, "FAIL", "未通过")
    )
    icon = "✅" if check.passed else "❌"
    label = _pick_bilingual(mode, check.name_en, check.name_zh)
    detail = _pick_bilingual(mode, check.detail_en, check.detail_zh)
    metrics = format_check_metrics(check, mode)

    line = f"- {icon} **[{status_tag}] {label}**"
    if detail:
        line += f" — {detail}"
    if metrics:
        line += f" ({metrics})"
    return line


def _coerce_check(item: VerificationCheck | Mapping[str, Any]) -> VerificationCheck:
    if isinstance(item, VerificationCheck):
        return item
    if isinstance(item, Mapping):
        name_en = str(item.get("name_en") or item.get("name") or item.get("label") or "")
        name_zh = str(item.get("name_zh") or "")
        detail_en = str(item.get("detail_en") or item.get("detail") or "")
        detail_zh = str(item.get("detail_zh") or "")
        return VerificationCheck(
            name_en=name_en,
            passed=bool(item.get("passed", False)),
            detail_en=detail_en,
            name_zh=name_zh,
            detail_zh=detail_zh,
            expected=item.get("expected"),
            actual=item.get("actual"),
            tolerance=item.get("tolerance"),
        )
    raise TypeError(f"Unsupported verification check item: {type(item).__name__}")


def summarize_verification(
    checks: Sequence[VerificationCheck | Mapping[str, Any]],
) -> tuple[int, int, bool]:
    """Return ``(passed_count, total_count, all_passed)`` for a sequence of checks."""
    coerced = [_coerce_check(item) for item in checks]
    total = len(coerced)
    passed = sum(1 for c in coerced if c.passed)
    return passed, total, (total > 0 and passed == total)


def _pick_bilingual(lang: str, en: str, zh: str) -> str:
    mode = normalize_lang(lang)
    if mode == "en":
        return en or zh
    if mode == "zh":
        return zh or en
    if en and zh and en != zh:
        return f"{en} · {zh}"
    return en or zh


def _require_streamlit(st_mod: Any | None) -> Any:
    mod = st if st_mod is None else st_mod
    if mod is None:
        raise RuntimeError("Streamlit is required to render lab chrome components.")
    return mod


def render_language_toggle(
    default: str = "English",
    *,
    location: str = "sidebar",
    key: str = "lab_language",
    horizontal: bool = True,
    st_mod: Any | None = None,
) -> str:
    """Render the standardized language toggle and return ``'en'`` or ``'zh'``."""
    mod = _require_streamlit(st_mod)
    default_code = normalize_lang(default)
    default_option = LANGUAGE_OPTION_BY_CODE.get(default_code, LANGUAGE_OPTIONS[0])
    default_index = LANGUAGE_OPTIONS.index(default_option)

    target = mod.sidebar if location == "sidebar" else mod
    selected = target.radio(
        LANGUAGE_TOGGLE_LABEL,
        options=LANGUAGE_OPTIONS,
        index=default_index,
        horizontal=horizontal,
        key=key,
    )
    return LANGUAGE_CODE_BY_OPTION.get(selected, "en")


def render_lab_header(
    identifier: int | str | LabMeta,
    lang: str = "bilingual",
    subtitle: str | None = None,
    *,
    show_divider: bool = False,
    st_mod: Any | None = None,
) -> LabMeta:
    """Render the uniform lab page header (``#NN · Title`` + category caption)."""
    mod = _require_streamlit(st_mod)
    lab = get_lab(identifier)
    mod.title(lab.header_title(lang))
    mod.caption(format_category_caption(lab, lang))
    if subtitle:
        mod.caption(subtitle)
    if show_divider:
        mod.divider()
    return lab


def render_verification_panel(
    checks: Sequence[VerificationCheck | Mapping[str, Any]],
    *,
    lang: str = "bilingual",
    heading: str | None = None,
    expanded: bool = True,
    note: str | None = None,
    use_expander: bool = False,
    show_heading: bool = True,
    show_details: bool = True,
    container: Any | None = None,
    st_mod: Any | None = None,
) -> bool:
    """Render a uniform ``Verification · 验证`` summary panel and return ``all_passed``.

    Designed to sit at the top of a lab's existing verification tab or section
    without replacing its detailed tables/charts:

    - Works directly inside ``with st.tabs(...)[i]:`` or ``with st.expander(...):``
      (default ``container=None`` uses ``st``), or when given an explicit
      ``container`` object.
    - When ``use_expander=True``, wraps the panel in ``expander(section_heading)``.
    - Displays an all-pass ``success`` banner, a failures-present ``error``
      banner, or an ``info`` notice when ``checks`` is empty.
    """
    mod = container if container is not None else _require_streamlit(st_mod)
    coerced = [_coerce_check(item) for item in checks]
    passed_count, total_count, all_passed = summarize_verification(coerced)
    section_heading = heading or format_verification_heading(lang)
    summary_line = format_verification_summary(passed_count, total_count, lang)

    def _body(target: Any) -> None:
        if total_count == 0:
            target.info(summary_line)
            return

        if all_passed:
            target.success(summary_line)
        else:
            target.error(summary_line)

        if show_details:
            for check in coerced:
                target.markdown(format_check_line(check, lang))

        if note:
            target.caption(note)

    if use_expander:
        with mod.expander(section_heading, expanded=expanded) as exp_ctx:
            inner = (
                exp_ctx
                if hasattr(exp_ctx, "markdown") and hasattr(exp_ctx, "success")
                else mod
            )
            _body(inner)
    else:
        if show_heading:
            mod.subheader(section_heading)
        _body(mod)

    return all_passed
