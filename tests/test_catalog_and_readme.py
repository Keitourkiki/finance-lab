"""Dependency-light verification tests for the home catalog and README.

Compatible with both ``pytest`` and standard-library ``unittest``.

Verifies:
1. Exactly the 40 existing lab pages in ``pages/`` are discovered and appear
   once each in the categorized home catalog (no missing or duplicate labs).
2. All 40 labs have canonical bilingual titles (no legacy "Lab A — ..." labels)
   and expected category placements.
3. ``README.md`` no longer carries legacy deprecation/no-value phrasing and
   preserves the maintained-learning-project status, educational disclaimer,
   exact CLI flags, and reference benchmark figures.
"""

from __future__ import annotations

import re
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
PAGES_DIR = REPO_ROOT / "pages"
README_PATH = REPO_ROOT / "README.md"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import app  # noqa: E402

BANNED_README_PHRASES_EN = (
    "no longer maintained",
    "not maintained",
    "unmaintained",
    "no practical value",
    "thrown together",
)

BANNED_README_PHRASES_ZH = (
    "不再维护",
    "停止维护",
    "没有实用价值",
    "毫无实用价值",
    "无实用价值",
    "随便拼凑",
    "随手拼凑",
)

_LEGACY_PREFIX_RE = re.compile(r"^Lab\s+[A-Z]{1,2}\s*[—–-]", re.IGNORECASE)


def _existing_page_paths() -> list[Path]:
    assert PAGES_DIR.is_dir(), f"Expected pages directory at {PAGES_DIR}"
    return sorted(
        p
        for p in PAGES_DIR.iterdir()
        if p.is_file() and p.suffix == ".py" and not p.name.startswith(("_", "."))
    )


class TestCatalogAndReadme(unittest.TestCase):
    def test_home_catalog_contains_exactly_the_40_existing_labs_once_each(self) -> None:
        page_files = _existing_page_paths()
        self.assertEqual(len(page_files), app.EXPECTED_LAB_COUNT)
        self.assertEqual(len(page_files), 40)

        expected_rel_paths = {f"pages/{p.name}" for p in page_files}

        labs = app.discover_labs(PAGES_DIR)
        discovered_rel_paths = [lab.rel_path for lab in labs]

        self.assertEqual(len(labs), 40)
        self.assertEqual(len(set(discovered_rel_paths)), 40)
        self.assertEqual(set(discovered_rel_paths), expected_rel_paths)

        for lab in labs:
            self.assertTrue((REPO_ROOT / lab.rel_path).is_file())
            self.assertTrue(lab.title_en.strip(), f"Missing English title for {lab.filename}")
            self.assertTrue(lab.title_zh.strip(), f"Missing Chinese title for {lab.filename}")
            self.assertIsNone(
                _LEGACY_PREFIX_RE.match(lab.title_en),
                f"Legacy prefix found in title for {lab.filename}: {lab.title_en!r}",
            )
            for mode in ("bilingual", "en", "zh"):
                title = lab.display_title(mode).strip()
                self.assertTrue(title)
                label = app.format_card_label(lab, mode)
                self.assertIn(lab.number_badge, label)
                self.assertEqual(label.count(lab.number_badge), 1)

    def test_categorized_catalog_covers_all_40_labs_and_key_placements(self) -> None:
        labs = app.discover_labs(PAGES_DIR)
        catalog = app.build_catalog(PAGES_DIR)

        self.assertTrue(catalog, "Categorized catalog must not be empty")

        flattened = [lab for entries in catalog.values() for lab in entries]
        flattened_paths = [lab.rel_path for lab in flattened]

        self.assertEqual(len(flattened), 40)
        self.assertEqual(len(set(flattened_paths)), 40)
        self.assertEqual(set(flattened_paths), {lab.rel_path for lab in labs})

        by_stem = {lab.stem: lab for lab in labs}
        for credit_stem in (
            "13_Merton_Credit_Risk",
            "21_Gaussian_Copula_CDO",
            "30_CDS_Hazard_Rate",
            "39_Portfolio_Credit_Risk",
        ):
            self.assertEqual(by_stem[credit_stem].category_key, "risk_credit")

        self.assertEqual(by_stem["26_Real_Options"].category_key, "corporate_valuation")
        self.assertEqual(by_stem["40_Merton_Portfolio_Choice"].category_key, "portfolio")

        for category_key, entries in catalog.items():
            self.assertIn(category_key, app.CATEGORY_BY_KEY)
            spec = app.CATEGORY_BY_KEY[category_key]
            self.assertTrue(spec.name_en.strip())
            self.assertTrue(spec.name_zh.strip())
            self.assertTrue(all(lab.category_key == category_key for lab in entries))

    def test_catalog_search_and_category_filtering(self) -> None:
        labs = app.discover_labs(PAGES_DIR)
        self.assertEqual(len(app.filter_labs(labs)), 40)

        first_lab = labs[0]
        by_filename = app.filter_labs(labs, query=first_lab.filename)
        self.assertTrue(any(lab.rel_path == first_lab.rel_path for lab in by_filename))

        by_category = app.filter_labs(labs, category_key=first_lab.category_key)
        self.assertTrue(by_category)
        self.assertTrue(all(lab.category_key == first_lab.category_key for lab in by_category))

        self.assertEqual(app.filter_labs(labs, query="__no_such_finance_lab_match__"), [])

    def test_readme_removes_unmaintained_and_no_value_claims(self) -> None:
        self.assertTrue(README_PATH.is_file(), f"Expected README.md at {README_PATH}")
        text = README_PATH.read_text(encoding="utf-8")
        lower = text.lower()

        for phrase in BANNED_README_PHRASES_EN:
            self.assertNotIn(phrase, lower, f"README.md must not contain {phrase!r}")

        for phrase in BANNED_README_PHRASES_ZH:
            self.assertNotIn(phrase, text, f"README.md must not contain {phrase!r}")

    def test_readme_retains_maintained_status_cli_and_benchmarks(self) -> None:
        text = README_PATH.read_text(encoding="utf-8")
        lower = text.lower()

        self.assertIn("maintained", lower)
        self.assertTrue("learning" in lower or "educational" in lower)
        self.assertTrue(
            "not financial advice" in lower or "not constitute financial" in lower
        )
        self.assertIn("10.4205", text)
        self.assertIn("10.4506", text)
        self.assertIn("40", text)
        self.assertIn("streamlit run app.py", text)
        self.assertIn("pytest", lower)
        self.assertIn(
            "python -m mc_lab price --type put --strike 130 --maturity 0.5 --rate 0.04 --vol 0.35 --spot 100 --antithetic --json",
            text,
        )
        self.assertNotIn("--option put", text)


if __name__ == "__main__":
    unittest.main()
