"""Finance Lab — Bilingual Interactive Quantitative Finance Catalog.

Home and catalog entry point for the 40 bilingual (English / 中文) Streamlit
finance labs. Discovers the existing page files in ``pages/`` at runtime
without modifying any financial formulas, seeds, or page implementations, and
maps them to canonical bilingual titles and topic categories.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

try:
    import streamlit as st
except ModuleNotFoundError:  # Allows dependency-light unit tests without Streamlit
    st = None  # type: ignore[assignment]

BASE_DIR = Path(__file__).resolve().parent
try:
    from mc_lab.state_store import LANG_STATE_KEY, set_persisted_lang
except Exception:  # pragma: no cover
    LANG_STATE_KEY = "flab::lang"  # type: ignore[assignment]
    set_persisted_lang = None  # type: ignore[assignment]
DEFAULT_PAGES_DIR = BASE_DIR / "pages"
EXPECTED_LAB_COUNT = 40

BENCHMARK_MC = "10.4205"
BENCHMARK_BS = "10.4506"


@dataclass(frozen=True)
class CategorySpec:
    """Metadata for a catalog category."""

    key: str
    icon: str
    name_en: str
    name_zh: str
    description_en: str
    description_zh: str


@dataclass(frozen=True)
class CanonicalLabMeta:
    """Canonical bilingual title and category for an existing lab page."""

    title_en: str
    title_zh: str
    category_key: str
    icon: str = ""


@dataclass(frozen=True)
class LabEntry:
    """Single discovered lab page from ``pages/``."""

    index: int
    number: int | None
    filename: str
    stem: str
    rel_path: str
    icon: str
    title_en: str
    title_zh: str
    category_key: str

    def display_title(self, lang: str = "bilingual") -> str:
        """Format the lab title according to the active language mode."""
        if lang == "en":
            return self.title_en or self.title_zh or self.stem
        if lang == "zh":
            return self.title_zh or self.title_en or self.stem
        if self.title_en and self.title_zh and self.title_en != self.title_zh:
            return f"{self.title_en} · {self.title_zh}"
        return self.title_en or self.title_zh or self.stem

    @property
    def number_badge(self) -> str:
        num = self.number if self.number is not None else self.index
        return f"#{num:02d}"


CATEGORIES: tuple[CategorySpec, ...] = (
    CategorySpec(
        key="derivatives",
        icon="📈",
        name_en="Derivatives & Option Pricing",
        name_zh="衍生品与期权定价",
        description_en="Monte Carlo, Greeks, trees, PDEs, stochastic volatility, jumps, exotics, and variance swaps.",
        description_zh="蒙特卡洛、希腊字母、二叉树、偏微分方程、随机波动率、跳跃扩散、奇异期权与方差互换。",
    ),
    CategorySpec(
        key="fixed_income",
        icon="🏦",
        name_en="Fixed Income & Interest Rates",
        name_zh="固定收益与利率模型",
        description_en="Bonds, yield curve fitting, swaps, short-rate models, caps/floors, Hull–White, and PCA.",
        description_zh="债券定价、收益率曲线拟合、利率互换、短期利率模型、利率上下限、Hull-White 与主成分分析。",
    ),
    CategorySpec(
        key="risk_credit",
        icon="🛡️",
        name_en="Risk Management, Credit & Volatility",
        name_zh="风险管理、信用与波动率",
        description_en="Portfolio risk, VaR/ES backtesting, GARCH, EVT, Merton credit, CDS, CDO, and portfolio credit risk.",
        description_zh="组合风险、VaR/ES 回测、GARCH 波动率、极值理论、默顿信用、CDS、CDO 与组合信用风险。",
    ),
    CategorySpec(
        key="portfolio",
        icon="⚖️",
        name_en="Portfolio Theory & Asset Pricing",
        name_zh="投资组合与资产定价",
        description_en="Efficient frontier, Black-Litterman, Kelly criterion, portfolio insurance, factor attribution, and Merton choice.",
        description_zh="有效前沿、Black-Litterman、凯利准则、组合保险、多因子归因与默顿最优消费投资组合。",
    ),
    CategorySpec(
        key="corporate_valuation",
        icon="🏢",
        name_en="Corporate Finance & Valuation",
        name_zh="公司金融与估值分析",
        description_en="Real options investment triggers and convertible bond valuation.",
        description_zh="实物期权投资决策与可转换债券估值。",
    ),
    CategorySpec(
        key="quant_markets",
        icon="🧮",
        name_en="Quantitative Methods & Market Analysis",
        name_zh="量化方法与市场分析",
        description_en="Pairs trading, futures hedging, regime switching, and optimal execution.",
        description_zh="协整配对交易、期货套期保值、区制转换与最优算法执行。",
    ),
)

CATEGORY_BY_KEY: dict[str, CategorySpec] = {c.key: c for c in CATEGORIES}
FALLBACK_CATEGORY_KEY = "quant_markets"

# Canonical English titles match the README 40-lab table verbatim;
# Chinese titles provide consistent bilingual presentation.
CANONICAL_LABS: dict[str, CanonicalLabMeta] = {
    "1_Monte_Carlo_Pricing": CanonicalLabMeta(
        "Monte Carlo Pricing", "蒙特卡洛期权定价", "derivatives"
    ),
    "2_Greeks_Sensitivity": CanonicalLabMeta(
        "Greeks Sensitivity", "希腊字母敏感度分析", "derivatives"
    ),
    "3_Portfolio_Risk": CanonicalLabMeta(
        "Portfolio Risk", "投资组合风险与 VaR", "risk_credit"
    ),
    "4_Bond_Pricing_Yield": CanonicalLabMeta(
        "Bond Pricing & Yield", "债券定价与到期收益率", "fixed_income"
    ),
    "5_Implied_Volatility": CanonicalLabMeta(
        "Implied Volatility", "隐含波动率与微笑", "derivatives"
    ),
    "6_Binomial_Tree": CanonicalLabMeta(
        "Binomial Tree", "二叉树期权定价", "derivatives"
    ),
    "7_Yield_Curve_Fitting": CanonicalLabMeta(
        "Yield Curve Fitting", "收益率曲线拟合", "fixed_income"
    ),
    "8_Option_Strategies": CanonicalLabMeta(
        "Option Strategies", "多腿期权策略", "derivatives"
    ),
    "9_Efficient_Frontier": CanonicalLabMeta(
        "Efficient Frontier", "马科维茨有效前沿", "portfolio"
    ),
    "10_Finite_Difference_PDE": CanonicalLabMeta(
        "Finite Difference PDE", "有限差分 PDE 定价", "derivatives"
    ),
    "11_Exotic_Options": CanonicalLabMeta(
        "Exotic Options", "奇异期权（亚式与障碍）", "derivatives"
    ),
    "12_Interest_Rate_Swaps": CanonicalLabMeta(
        "Interest Rate Swaps", "利率互换定价", "fixed_income"
    ),
    "13_Merton_Credit_Risk": CanonicalLabMeta(
        "Merton Credit Risk", "默顿结构化信用风险", "risk_credit"
    ),
    "14_Heston_Stochastic_Vol": CanonicalLabMeta(
        "Heston Stochastic Volatility", "Heston 随机波动率模型", "derivatives"
    ),
    "15_Black_Litterman": CanonicalLabMeta(
        "Black-Litterman", "Black-Litterman 资产配置", "portfolio"
    ),
    "16_Longstaff_Schwartz": CanonicalLabMeta(
        "Longstaff-Schwartz", "Longstaff-Schwartz 美式期权", "derivatives"
    ),
    "17_Short_Rate_Models": CanonicalLabMeta(
        "Short-Rate Models", "短期利率模型（Vasicek & CIR）", "fixed_income"
    ),
    "18_GARCH_Volatility": CanonicalLabMeta(
        "GARCH Volatility", "GARCH(1,1) 波动率建模", "risk_credit"
    ),
    "19_Risk_Neutral_Density": CanonicalLabMeta(
        "Risk-Neutral Density", "风险中性密度提取", "derivatives"
    ),
    "20_Merton_Jump_Diffusion": CanonicalLabMeta(
        "Merton Jump-Diffusion", "默顿跳跃扩散模型", "derivatives"
    ),
    "21_Gaussian_Copula_CDO": CanonicalLabMeta(
        "Gaussian Copula CDO", "高斯 Copula 与 CDO 定价", "risk_credit"
    ),
    "22_Variance_Swaps": CanonicalLabMeta(
        "Variance Swaps", "方差互换与波动率凸性", "derivatives"
    ),
    "23_SABR_Model": CanonicalLabMeta(
        "SABR Model", "SABR 波动率模型", "derivatives"
    ),
    "24_Kelly_Criterion": CanonicalLabMeta(
        "Kelly Criterion", "凯利准则与资金管理", "portfolio"
    ),
    "25_Pairs_Trading": CanonicalLabMeta(
        "Pairs Trading", "协整配对交易", "quant_markets"
    ),
    "26_Real_Options": CanonicalLabMeta(
        "Real Options", "实物期权与投资决策", "corporate_valuation"
    ),
    "27_Futures_Hedging": CanonicalLabMeta(
        "Futures Hedging", "期货套期保值", "quant_markets"
    ),
    "28_Portfolio_Insurance": CanonicalLabMeta(
        "Portfolio Insurance", "投资组合保险（CPPI）", "portfolio"
    ),
    "29_Convertible_Bonds": CanonicalLabMeta(
        "Convertible Bonds", "可转换债券定价", "corporate_valuation"
    ),
    "30_CDS_Hazard_Rate": CanonicalLabMeta(
        "CDS Hazard Rate", "CDS 违约强度与曲线拔靴", "risk_credit"
    ),
    "31_Interest_Rate_Caps": CanonicalLabMeta(
        "Interest Rate Caps & Floors", "利率上限与下限期权", "fixed_income"
    ),
    "32_Factor_Attribution": CanonicalLabMeta(
        "Factor Attribution", "多因子归因分析", "portfolio"
    ),
    "33_Regime_Switching": CanonicalLabMeta(
        "Regime Switching", "马尔可夫区制转换", "quant_markets"
    ),
    "34_Extreme_Value_Theory": CanonicalLabMeta(
        "Extreme Value Theory", "极值理论与尾部风险", "risk_credit"
    ),
    "35_VaR_Backtesting": CanonicalLabMeta(
        "VaR Backtesting", "VaR 回测与巴塞尔检验", "risk_credit"
    ),
    "36_Optimal_Execution": CanonicalLabMeta(
        "Optimal Execution", "最优算法执行（Almgren-Chriss）", "quant_markets"
    ),
    "37_Hull_White": CanonicalLabMeta(
        "Hull–White", "Hull-White 利率模型", "fixed_income"
    ),
    "38_PCA_Yield_Curve": CanonicalLabMeta(
        "PCA Yield Curve", "收益率曲线主成分分析", "fixed_income"
    ),
    "39_Portfolio_Credit_Risk": CanonicalLabMeta(
        "Portfolio Credit Risk", "投资组合信用风险", "risk_credit"
    ),
    "40_Merton_Portfolio_Choice": CanonicalLabMeta(
        "Merton Portfolio Choice", "默顿最优消费与投资组合", "portfolio"
    ),
}

_NUMBER_PREFIX_RE = re.compile(r"^(\d+)[_\-\s.]*(.*)$")


def _parse_number_and_fallback_title(stem: str) -> tuple[int | None, str]:
    match = _NUMBER_PREFIX_RE.match(stem)
    if match:
        number = int(match.group(1))
        rest = match.group(2).strip("_- .")
    else:
        number = None
        rest = stem
    readable = " ".join(part.capitalize() for part in re.split(r"[_\-\s]+", rest) if part)
    return number, readable or stem


def list_page_files(pages_dir: Path = DEFAULT_PAGES_DIR) -> list[Path]:
    """Return sorted Streamlit page files in ``pages_dir`` (ignoring private files)."""
    if not pages_dir.is_dir():
        return []
    candidates = [
        p
        for p in pages_dir.iterdir()
        if p.is_file() and p.suffix == ".py" and not p.name.startswith(("_", "."))
    ]

    def sort_key(path: Path) -> tuple[int, str]:
        num, _ = _parse_number_and_fallback_title(path.stem)
        return (num if num is not None else 9999, path.name.lower())

    return sorted(candidates, key=sort_key)


def discover_labs(pages_dir: Path = DEFAULT_PAGES_DIR) -> list[LabEntry]:
    """Discover all lab pages from ``pages_dir`` and attach canonical metadata."""
    labs: list[LabEntry] = []
    for idx, page_path in enumerate(list_page_files(pages_dir), start=1):
        number, fallback_title = _parse_number_and_fallback_title(page_path.stem)
        meta = CANONICAL_LABS.get(page_path.stem)
        if meta is not None:
            title_en = meta.title_en
            title_zh = meta.title_zh
            category_key = meta.category_key
            icon = meta.icon
        else:
            title_en = fallback_title
            title_zh = ""
            category_key = FALLBACK_CATEGORY_KEY
            icon = ""

        labs.append(
            LabEntry(
                index=idx,
                number=number,
                filename=page_path.name,
                stem=page_path.stem,
                rel_path=f"{pages_dir.name}/{page_path.name}",
                icon=icon,
                title_en=title_en,
                title_zh=title_zh,
                category_key=category_key,
            )
        )
    return labs


def build_catalog(pages_dir: Path = DEFAULT_PAGES_DIR) -> dict[str, list[LabEntry]]:
    """Group all discovered labs into ordered categories (each lab appears once)."""
    grouped: dict[str, list[LabEntry]] = {spec.key: [] for spec in CATEGORIES}
    for lab in discover_labs(pages_dir):
        target_key = lab.category_key if lab.category_key in grouped else FALLBACK_CATEGORY_KEY
        grouped[target_key].append(lab)
    return {key: entries for key, entries in grouped.items() if entries}


def filter_labs(
    labs: Sequence[LabEntry],
    query: str = "",
    category_key: str | None = None,
) -> list[LabEntry]:
    """Filter labs by optional category key and case-insensitive search query."""
    needle = query.strip().lower()
    results: list[LabEntry] = []
    for lab in labs:
        if category_key and lab.category_key != category_key:
            continue
        if needle:
            cat = CATEGORY_BY_KEY.get(lab.category_key)
            haystack = " ".join(
                [
                    lab.number_badge,
                    str(lab.number or lab.index),
                    lab.filename,
                    lab.stem,
                    lab.title_en,
                    lab.title_zh,
                    cat.name_en if cat else "",
                    cat.name_zh if cat else "",
                ]
            ).lower()
            if needle not in haystack:
                continue
        results.append(lab)
    return results


def _ui_text(lang: str, en: str, zh: str) -> str:
    if lang == "en":
        return en
    if lang == "zh":
        return zh
    return f"{en} · {zh}"


def format_card_label(lab: LabEntry, lang: str = "bilingual") -> str:
    """Format the single-line clickable card label for a lab."""
    return f"{lab.number_badge}  {lab.display_title(lang)}"


def _render_lab_card(st_mod: Any, lab: LabEntry, lang: str) -> None:
    cat = CATEGORY_BY_KEY[lab.category_key]
    icon = lab.icon or cat.icon
    open_label = format_card_label(lab, lang)

    with st_mod.container(border=True):
        if hasattr(st_mod, "page_link"):
            st_mod.page_link(lab.rel_path, label=open_label, icon=icon, width="stretch")
        else:
            st_mod.markdown(f"**{icon} {open_label}**")
        st_mod.caption(f"`{lab.filename}`")


def _render_sidebar(
    st_mod: Any,
    labs: Sequence[LabEntry],
    catalog: dict[str, list[LabEntry]],
    lang: str,
) -> None:
    with st_mod.sidebar:
        st_mod.markdown(f"### {_ui_text(lang, 'Catalog Overview', '目录概览')}")
        for spec in CATEGORIES:
            count = len(catalog.get(spec.key, ()))
            if count == 0:
                continue
            label = _ui_text(lang, spec.name_en, spec.name_zh)
            st_mod.markdown(f"- {spec.icon} **{label}** (`{count}`)")

        st_mod.divider()
        st_mod.markdown(f"### {_ui_text(lang, 'About This Project', '项目说明')}")
        st_mod.caption(
            _ui_text(
                lang,
                f"{len(labs)} interactive bilingual labs · Fixed random seeds · Zero API keys required.",
                f"共 {len(labs)} 个中英双语交互实验 · 固定随机种子可复现 · 无需 API 密钥。",
            )
        )
        st_mod.caption(
            _ui_text(
                lang,
                f"Reference benchmark: Monte Carlo {BENCHMARK_MC} vs Black-Scholes {BENCHMARK_BS}.",
                f"参考基准：蒙特卡洛 {BENCHMARK_MC} 对比布莱克-斯科尔斯 {BENCHMARK_BS}。",
            )
        )
        st_mod.caption(
            _ui_text(
                lang,
                "Educational learning project only — not financial or investment advice.",
                "仅用于金融学习与教学演示，不构成任何投资或理财建议。",
            )
        )


def main() -> None:
    """Render the Streamlit home and lab catalog page."""
    if st is None:
        raise RuntimeError("Streamlit is required to run app.py. Install requirements.txt first.")

    st.set_page_config(
        page_title="Finance Lab · 金融实验室",
        page_icon="📊",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    labs = discover_labs(DEFAULT_PAGES_DIR)
    catalog = build_catalog(DEFAULT_PAGES_DIR)

    header_col, lang_col = st.columns([3, 1.4])
    with lang_col:
        _saved_lang = st.session_state.get(LANG_STATE_KEY)
        _lang_index = {"en": 1, "zh": 2}.get(_saved_lang, 0)
        lang_choice = st.radio(
            "Language / 语言",
            options=("bilingual", "en", "zh"),
            index=_lang_index,
            format_func=lambda k: {"bilingual": "双语 / Bilingual", "en": "English", "zh": "中文"}[k],
            horizontal=True,
            label_visibility="collapsed",
        )

    if lang_choice in ("en", "zh") and set_persisted_lang is not None:
        set_persisted_lang(st.session_state, lang_choice)

    with header_col:
        st.title(_ui_text(lang_choice, "Finance Lab", "金融实验室"))
        st.caption(
            _ui_text(
                lang_choice,
                "Maintained open-source collection of 40 bilingual interactive finance labs — deterministic seeds, no API keys.",
                "持续维护的 40 个中英双语交互式金融学习实验室——固定随机种子、无需 API 密钥。",
            )
        )

    _render_sidebar(st, labs, catalog, lang_choice)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric(_ui_text(lang_choice, "Interactive Labs", "交互实验"), str(len(labs)))
    m2.metric(_ui_text(lang_choice, "Topic Categories", "主题分类"), str(len(catalog)))
    m3.metric(
        _ui_text(lang_choice, "Reproducibility", "可复现性"),
        _ui_text(lang_choice, "Seed-Fixed", "固定种子"),
    )
    m4.metric(
        _ui_text(lang_choice, "MC vs BS Benchmark", "基准校验"),
        f"{BENCHMARK_MC} / {BENCHMARK_BS}",
    )

    st.divider()

    search_col, cat_col, view_col = st.columns([2.2, 1.6, 1.2])
    with search_col:
        query = st.text_input(
            _ui_text(lang_choice, "Search labs", "搜索实验"),
            placeholder=_ui_text(
                lang_choice,
                "Search by number, English/Chinese name, or topic (e.g. 01, Monte Carlo, VaR, 债券)...",
                "按编号、中英文名称或主题搜索（如 01、Monte Carlo、VaR、债券）...",
            ),
        )

    category_options: list[str | None] = [None] + [
        spec.key for spec in CATEGORIES if spec.key in catalog
    ]

    def format_category(key: str | None) -> str:
        if key is None:
            return _ui_text(lang_choice, f"All Categories ({len(labs)})", f"全部分类 ({len(labs)})")
        spec = CATEGORY_BY_KEY[key]
        return f"{spec.icon} {_ui_text(lang_choice, spec.name_en, spec.name_zh)} ({len(catalog[key])})"

    with cat_col:
        selected_category = st.selectbox(
            _ui_text(lang_choice, "Category", "按分类筛选"),
            options=category_options,
            format_func=format_category,
        )

    with view_col:
        view_mode = st.selectbox(
            _ui_text(lang_choice, "Layout", "浏览视图"),
            options=("grouped", "index"),
            format_func=lambda m: (
                _ui_text(lang_choice, "By Category", "按分类分组")
                if m == "grouped"
                else _ui_text(lang_choice, "Numeric Index", "按编号顺序")
            ),
        )

    filtered = filter_labs(labs, query=query, category_key=selected_category)
    st.caption(
        _ui_text(
            lang_choice,
            f"Showing {len(filtered)} of {len(labs)} labs",
            f"当前显示 {len(filtered)} / {len(labs)} 个实验",
        )
    )

    if not filtered:
        st.info(
            _ui_text(
                lang_choice,
                "No labs matched your filter. Try clearing the search box or choosing All Categories.",
                "未找到匹配的实验，请尝试清空搜索关键词或切换到“全部分类”。",
            )
        )
    elif view_mode == "index":
        cols = st.columns(2)
        for idx, lab in enumerate(filtered):
            with cols[idx % 2]:
                _render_lab_card(st, lab, lang_choice)
    else:
        filtered_by_cat: dict[str, list[LabEntry]] = {}
        for lab in filtered:
            filtered_by_cat.setdefault(lab.category_key, []).append(lab)

        for spec in CATEGORIES:
            entries = filtered_by_cat.get(spec.key)
            if not entries:
                continue
            st.subheader(
                f"{spec.icon} {_ui_text(lang_choice, spec.name_en, spec.name_zh)} ({len(entries)})"
            )
            st.caption(_ui_text(lang_choice, spec.description_en, spec.description_zh))
            cols = st.columns(2)
            for idx, lab in enumerate(entries):
                with cols[idx % 2]:
                    _render_lab_card(st, lab, lang_choice)

    st.divider()
    st.caption(
        _ui_text(
            lang_choice,
            "Disclaimer: Finance Lab is an educational learning project. Models and numerical outputs are for study and demonstration only and do not constitute financial, investment, or trading advice.",
            "免责声明：本仓库为金融学习与教学演示项目，所有模型与计算结果仅供参考，不构成任何金融、投资或交易建议。",
        )
    )


if __name__ == "__main__":
    main()
