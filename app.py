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

from mc_lab.lab_chrome import (
    CATEGORIES as _REGISTRY_CATEGORIES,
)
from mc_lab.lab_chrome import (
    GUIDED_PATH_CONTRACT,
    LAB_REGISTRY,
    get_guided_path_labs,
    search_labs,
)

BASE_DIR = Path(__file__).resolve().parent
try:
    from mc_lab.state_store import (
        LANG_STATE_KEY,
        run_with_state_persistence,
        set_persisted_lang,
    )
except Exception:  # pragma: no cover
    LANG_STATE_KEY = "flab::lang"  # type: ignore[assignment]
    run_with_state_persistence = None  # type: ignore[assignment]
    set_persisted_lang = None  # type: ignore[assignment]

# R5 cross-page edit persistence allowlist (see mc_lab.state_store).
# Language value is carried by canonical flab::lang; the default declares the
# home widget's option style and its bilingual first-visit choice.
PERSISTED_PARAMS = {
    "flab::w::home::lang": "bilingual",
    "flab::w::home::search": "",
    "flab::w::home::category": None,
    "flab::w::home::view_mode": "grouped",
}
DEFAULT_PAGES_DIR = BASE_DIR / "pages"
EXPECTED_LAB_COUNT = 40

from mc_lab.lab_chrome import BENCHMARK_BS, BENCHMARK_MC  # noqa: E402,F401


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
    question_en: str = ""
    question_zh: str = ""
    keywords: tuple[str, ...] = ()

    def card_question(self, lang: str = "bilingual") -> str:
        """Verifiable guiding question shown on the home card."""
        if lang == "en":
            return self.question_en
        if lang == "zh":
            return self.question_zh
        if self.question_en and self.question_zh:
            return f"{self.question_en} · {self.question_zh}"
        return self.question_en or self.question_zh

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


# Single metadata source: mc_lab.lab_chrome.LAB_REGISTRY / CATEGORIES.
# Only bilingual category descriptions (home-page presentation) live here.
_CATEGORY_DESCRIPTIONS: dict[str, tuple[str, str]] = {
    "derivatives": (
        "Monte Carlo, Greeks, trees, PDEs, stochastic volatility, jumps, exotics, and variance swaps.",
        "蒙特卡洛、希腊字母、二叉树、偏微分方程、随机波动率、跳跃扩散、奇异期权与方差互换。",
    ),
    "fixed_income": (
        "Bonds, yield curve fitting, swaps, short-rate models, caps/floors, Hull–White, and PCA.",
        "债券定价、收益率曲线拟合、利率互换、短期利率模型、利率上下限、Hull-White 与主成分分析。",
    ),
    "risk_credit": (
        "Portfolio risk, VaR/ES backtesting, GARCH, EVT, Merton credit, CDS, CDO, and portfolio credit risk.",
        "组合风险、VaR/ES 回测、GARCH 波动率、极值理论、默顿信用、CDS、CDO 与组合信用风险。",
    ),
    "portfolio": (
        "Efficient frontier, Black-Litterman, Kelly criterion, portfolio insurance, factor attribution, and Merton choice.",
        "有效前沿、Black-Litterman、凯利准则、组合保险、多因子归因与默顿最优消费投资组合。",
    ),
    "corporate_valuation": (
        "Real options investment triggers and convertible bond valuation.",
        "实物期权投资决策与可转换债券估值。",
    ),
    "quant_markets": (
        "Pairs trading, futures hedging, regime switching, and optimal execution.",
        "协整配对交易、期货套期保值、区制转换与最优算法执行。",
    ),
}
_CATEGORY_ORDER = (
    "derivatives",
    "fixed_income",
    "risk_credit",
    "portfolio",
    "corporate_valuation",
    "quant_markets",
)
_REGISTRY_CATEGORY_BY_KEY = {c.key: c for c in _REGISTRY_CATEGORIES}
CATEGORIES: tuple[CategorySpec, ...] = tuple(
    CategorySpec(
        key=key,
        icon=_REGISTRY_CATEGORY_BY_KEY[key].icon,
        name_en=_REGISTRY_CATEGORY_BY_KEY[key].name_en,
        name_zh=_REGISTRY_CATEGORY_BY_KEY[key].name_zh,
        description_en=_CATEGORY_DESCRIPTIONS[key][0],
        description_zh=_CATEGORY_DESCRIPTIONS[key][1],
    )
    for key in _CATEGORY_ORDER
)

CATEGORY_BY_KEY: dict[str, CategorySpec] = {c.key: c for c in CATEGORIES}
FALLBACK_CATEGORY_KEY = "quant_markets"

# Derived from the single registry in mc_lab.lab_chrome (no duplicate titles).
CANONICAL_LABS: dict[str, CanonicalLabMeta] = {
    lab.stem: CanonicalLabMeta(lab.title_en, lab.title_zh, lab.category_key)
    for lab in LAB_REGISTRY
}
_REGISTRY_BY_STEM = {lab.stem: lab for lab in LAB_REGISTRY}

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
        reg = _REGISTRY_BY_STEM.get(page_path.stem)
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
                question_en=reg.question_en if reg else "",
                question_zh=reg.question_zh if reg else "",
                keywords=reg.keywords if reg else (),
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
    """Filter labs via mc_lab.lab_chrome.search_labs precision search.

    Exact numbers match only that lab; whole-word acronyms (VaR) never match
    longer words (Variance); EN/ZH keywords are supported.
    """
    matched_numbers = {
        lab.number for lab in search_labs(query, category_key=category_key)
    }
    return [
        lab
        for lab in labs
        if lab.number in matched_numbers
        and (not category_key or lab.category_key == category_key)
    ]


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
        question = lab.card_question(lang)
        if question:
            st_mod.caption(question)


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


def _render_guided_path(st_mod: Any, lang: str) -> None:
    """3-lab guided path #01 -> #02 -> #05 on one canonical contract."""
    c = GUIDED_PATH_CONTRACT
    st_mod.subheader(
        _ui_text(
            lang,
            "Start Here: 3-Lab Guided Path "
            f"(Same Contract: S=K={c['spot']:.0f}, T={c['maturity']:.0f}, "
            f"r={float(c['rate']) * 100:.0f}%, σ={float(c['sigma']) * 100:.0f}%)",
            "推荐入门路径：三步贯通同一期权合约"
            f"（S=K={c['spot']:.0f}, T={c['maturity']:.0f}, "
            f"r={float(c['rate']) * 100:.0f}%, σ={float(c['sigma']) * 100:.0f}%）",
        )
    )
    steps_en = (
        f"Simulate 100k paths → verify {BENCHMARK_MC} MC vs {BENCHMARK_BS} BS.",
        "Measure sensitivities of the same call → Delta = 0.6368, Gamma = 0.0188.",
        f"Feed {BENCHMARK_BS} back into bisection / Newton → recover σ = 20.0%.",
    )
    steps_zh = (
        f"模拟 10 万条路径 → 验证 MC {BENCHMARK_MC} 对比 BS {BENCHMARK_BS}。",
        "测同一看涨期权的敏感度 → Delta = 0.6368，Gamma = 0.0188。",
        f"把 {BENCHMARK_BS} 代回二分法 / 牛顿法 → 反推 σ = 20.0%。",
    )
    cols = st_mod.columns(3)
    for idx, (lab, col) in enumerate(zip(get_guided_path_labs(), cols, strict=True)):
        with col, st_mod.container(border=True):
            label = f"{_ui_text(lang, 'Step', '第')} {idx + 1} · {lab.badge} {lab.catalog_title(lang)}"
            if hasattr(st_mod, "page_link"):
                st_mod.page_link(lab.rel_path, label=label, width="stretch")
            else:
                st_mod.markdown(f"**{label}**")
            st_mod.caption(_ui_text(lang, steps_en[idx], steps_zh[idx]))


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
        lang_choice = st.radio(
            "Language / 语言",
            options=("bilingual", "en", "zh"),
            format_func=lambda k: {"bilingual": "双语 / Bilingual", "en": "English", "zh": "中文"}[k],
            horizontal=True,
            label_visibility="collapsed",
            key="flab::w::home::lang",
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
    _render_guided_path(st, lang_choice)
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
            key="flab::w::home::search",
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
            key="flab::w::home::category",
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
            key="flab::w::home::view_mode",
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
    if run_with_state_persistence is not None:
        run_with_state_persistence(main, "home", PERSISTED_PARAMS)
    else:  # pragma: no cover
        main()
