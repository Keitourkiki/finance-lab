"""Verification tests for ``mc_lab.lab_chrome`` and ``round2_title_replacements.json``.

Dependency-light (Python standard library only); compatible with both
``pytest`` and ``python -m unittest``.

Verifies:
1. ``LAB_REGISTRY`` contains exactly 40 labs with unique ``#01``–``#40``
   numbering in existing page order and valid categories.
2. When ``pages/`` is present, registry filenames match the 40 existing page
   files one-to-one.
3. When ``app.py`` exposes Round 1's ``discover_labs``, canonical English
   titles, Chinese titles, and category keys match the Round 1 home catalog.
4. ``round2_title_replacements.json`` covers all 40 pages once each, stays
   in lockstep with ``LAB_REGISTRY``, and has all 40 EN + 40 ZH old strings
   confirmed.
5. Header, language-toggle, and verification-panel renderers work cleanly
   against a lightweight Streamlit stub.
"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
PAGES_DIR = REPO_ROOT / "pages"
MANIFEST_PATH = REPO_ROOT / "round2_title_replacements.json"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mc_lab import lab_chrome  # noqa: E402


class _DummyContext:
    def __enter__(self) -> _DummyContext:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        return False


class _FakeSidebar:
    def __init__(self, calls: list[tuple[str, Any]], radio_return: str = "English") -> None:
        self._calls = calls
        self._radio_return = radio_return

    def radio(self, label: str, options: Any, index: int = 0, **kwargs: Any) -> str:
        self._calls.append(("sidebar.radio", (label, tuple(options), index, kwargs)))
        return self._radio_return


class _FakeStreamlit:
    def __init__(self, radio_return: str = "English") -> None:
        self.calls: list[tuple[str, Any]] = []
        self.sidebar = _FakeSidebar(self.calls, radio_return=radio_return)
        self._radio_return = radio_return

    def title(self, text: str) -> None:
        self.calls.append(("title", text))

    def subheader(self, text: str) -> None:
        self.calls.append(("subheader", text))

    def caption(self, text: str) -> None:
        self.calls.append(("caption", text))

    def markdown(self, text: str) -> None:
        self.calls.append(("markdown", text))

    def success(self, text: str) -> None:
        self.calls.append(("success", text))

    def error(self, text: str) -> None:
        self.calls.append(("error", text))

    def info(self, text: str) -> None:
        self.calls.append(("info", text))

    def divider(self) -> None:
        self.calls.append(("divider", None))

    def expander(self, label: str, expanded: bool = True) -> _DummyContext:
        self.calls.append(("expander", (label, expanded)))
        return _DummyContext()

    def radio(self, label: str, options: Any, index: int = 0, **kwargs: Any) -> str:
        self.calls.append(("radio", (label, tuple(options), index, kwargs)))
        return self._radio_return


def _existing_page_filenames() -> list[str]:
    return sorted(
        (
            p.name
            for p in PAGES_DIR.iterdir()
            if p.is_file() and p.suffix == ".py" and not p.name.startswith(("_", "."))
        ),
        key=lambda name: (
            int(name.split("_", 1)[0]) if name.split("_", 1)[0].isdigit() else 9999,
            name,
        ),
    )


class TestLabChromeRegistry(unittest.TestCase):
    def test_registry_has_exact_40_unique_numbered_labs(self) -> None:
        registry = lab_chrome.LAB_REGISTRY
        self.assertEqual(len(registry), lab_chrome.EXPECTED_LAB_COUNT)
        self.assertEqual(len(registry), 40)

        numbers = [lab.number for lab in registry]
        self.assertEqual(numbers, list(range(1, 41)))

        badges = [lab.badge for lab in registry]
        self.assertEqual(badges, [f"#{i:02d}" for i in range(1, 41)])
        self.assertEqual(len(set(badges)), 40)

        filenames = [lab.filename for lab in registry]
        self.assertEqual(len(set(filenames)), 40)

        for lab in registry:
            self.assertTrue(lab.filename.endswith(".py"))
            self.assertTrue(lab.filename.startswith(f"{lab.number}_"))
            self.assertTrue(lab.title_en.strip())
            self.assertTrue(lab.title_zh.strip())
            self.assertIn(lab.category_key, lab_chrome.CATEGORY_BY_KEY)
            self.assertEqual(lab_chrome.get_lab(lab.number), lab)
            self.assertEqual(lab_chrome.get_lab(lab.filename), lab)
            self.assertEqual(lab_chrome.get_lab(lab.stem), lab)
            self.assertEqual(lab_chrome.get_lab(lab.badge), lab)

        self.assertEqual(lab_chrome.get_lab(27).category_key, "quant_markets")
        self.assertEqual(lab_chrome.get_lab(29).category_key, "corporate_valuation")

    def test_registry_matches_existing_page_files(self) -> None:
        self.assertTrue(PAGES_DIR.is_dir(), f"Expected pages directory at {PAGES_DIR}")
        page_files = _existing_page_filenames()
        self.assertEqual(len(page_files), 40)
        self.assertEqual([lab.filename for lab in lab_chrome.LAB_REGISTRY], page_files)

    def test_registry_matches_round1_canonical_titles_and_categories_in_app(self) -> None:
        if not (REPO_ROOT / "app.py").is_file():
            self.skipTest("app.py not present in test workspace")

        import app

        if not hasattr(app, "discover_labs"):
            self.skipTest("app.py does not expose discover_labs")

        app_labs = app.discover_labs(PAGES_DIR)
        self.assertEqual(len(app_labs), 40)
        app_by_filename = {lab.filename: lab for lab in app_labs}

        mismatches: list[str] = []
        for entry in lab_chrome.LAB_REGISTRY:
            self.assertIn(entry.filename, app_by_filename)
            app_lab = app_by_filename[entry.filename]
            if entry.title_en != app_lab.title_en:
                mismatches.append(
                    f"{entry.badge} {entry.filename} EN: chrome={entry.title_en!r} vs app={app_lab.title_en!r}"
                )
            if entry.title_zh != app_lab.title_zh:
                mismatches.append(
                    f"{entry.badge} {entry.filename} ZH: chrome={entry.title_zh!r} vs app={app_lab.title_zh!r}"
                )
            if entry.category_key != app_lab.category_key:
                mismatches.append(
                    f"{entry.badge} {entry.filename} CAT: chrome={entry.category_key!r} vs app={app_lab.category_key!r}"
                )

        self.assertEqual(
            mismatches,
            [],
            "Round 1 app.py catalog differs from mc_lab.lab_chrome:\n"
            + "\n".join(mismatches),
        )

    def test_benchmarks_and_constants_unchanged(self) -> None:
        self.assertEqual(lab_chrome.BENCHMARK_MC, "10.4205")
        self.assertEqual(lab_chrome.BENCHMARK_BS, "10.4506")
        self.assertEqual(lab_chrome.LANGUAGE_TOGGLE_LABEL, "Language / 语言")
        self.assertEqual(lab_chrome.LANGUAGE_OPTIONS, ("English", "中文"))
        self.assertEqual(lab_chrome.VERIFICATION_HEADING_BILINGUAL, "Verification · 验证")


class TestReplacementManifest(unittest.TestCase):
    def test_manifest_covers_all_40_pages_with_all_old_strings_confirmed(self) -> None:
        self.assertTrue(MANIFEST_PATH.is_file(), f"Expected manifest at {MANIFEST_PATH}")
        data = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))

        labs = data.get("labs")
        self.assertIsInstance(labs, list)
        self.assertEqual(len(labs), 40)

        seen_numbers: set[int] = set()
        seen_filenames: set[str] = set()

        for item, reg in zip(labs, lab_chrome.LAB_REGISTRY, strict=True):
            self.assertEqual(item["number"], reg.number)
            self.assertEqual(item["badge"], reg.badge)
            self.assertEqual(item["filename"], reg.filename)
            self.assertEqual(item["rel_path"], reg.rel_path)
            self.assertEqual(item["category"], reg.category_key)
            self.assertEqual(item["canonical_en"], reg.title_en)
            self.assertEqual(item["canonical_zh"], reg.title_zh)
            self.assertEqual(item["new_bilingual"], reg.header_title("bilingual"))

            expected_source = "mc_lab/i18n.py" if reg.number == 1 else reg.rel_path
            self.assertEqual(item["title_source_file"], expected_source)

            seen_numbers.add(item["number"])
            seen_filenames.add(item["filename"])

            for lang_key in ("en", "zh"):
                spec = item[lang_key]
                self.assertEqual(spec["status"], "confirmed")
                self.assertIsInstance(spec["old"], str)
                self.assertTrue(spec["old"].strip())
                self.assertEqual(spec["new"], reg.header_title(lang_key))
                self.assertEqual(spec["expected_pattern"], spec["old"])

        self.assertEqual(seen_numbers, set(range(1, 41)))
        self.assertEqual(len(seen_filenames), 40)

        summary = data["summary"]
        self.assertEqual(summary["total_pages"], 40)
        self.assertEqual(summary["confirmed_en"], 40)
        self.assertEqual(summary["confirmed_zh"], 40)
        self.assertEqual(summary["unverified_en"], 0)
        self.assertEqual(summary["unverified_zh"], 0)


class TestChromeRenderers(unittest.TestCase):
    def test_render_header_and_language_toggle(self) -> None:
        fake = _FakeStreamlit(radio_return="中文")
        lang = lab_chrome.render_language_toggle(default="English", st_mod=fake)
        self.assertEqual(lang, "zh")
        self.assertEqual(fake.calls[0][0], "sidebar.radio")
        self.assertEqual(fake.calls[0][1][0], lab_chrome.LANGUAGE_TOGGLE_LABEL)

        lab = lab_chrome.render_lab_header(
            5,
            lang="bilingual",
            subtitle="Smoke test",
            show_divider=True,
            st_mod=fake,
        )
        self.assertEqual(lab.number, 5)
        self.assertIn(("title", "#05 · Implied Volatility / 隐含波动率与微笑"), fake.calls)
        self.assertIn(("caption", "📈 Derivatives & Option Pricing · 衍生品与期权定价"), fake.calls)
        self.assertIn(("caption", "Smoke test"), fake.calls)
        self.assertIn(("divider", None), fake.calls)

    def test_render_verification_panel_pass_fail_and_empty(self) -> None:
        fake_pass = _FakeStreamlit()
        ok = lab_chrome.render_verification_panel(
            [
                lab_chrome.VerificationCheck(
                    name_en="MC vs BS benchmark",
                    name_zh="蒙特卡洛与 BS 基准",
                    passed=True,
                    actual="10.4205",
                    expected="10.4506",
                ),
                {"name_en": "Put-call parity", "name_zh": "看涨看跌平价", "passed": True},
            ],
            lang="bilingual",
            st_mod=fake_pass,
        )
        self.assertTrue(ok)
        self.assertEqual(fake_pass.calls[0], ("subheader", "Verification · 验证"))
        self.assertEqual(fake_pass.calls[1][0], "success")

        fake_fail = _FakeStreamlit()
        ok_fail = lab_chrome.render_verification_panel(
            [
                {"name": "Check 1", "passed": True},
                {"name": "Check 2", "passed": False, "detail": "exceeded tolerance"},
            ],
            lang="en",
            use_expander=True,
            st_mod=fake_fail,
        )
        self.assertFalse(ok_fail)
        self.assertEqual(fake_fail.calls[0][0], "expander")
        self.assertEqual(fake_fail.calls[1][0], "error")

        fake_empty = _FakeStreamlit()
        self.assertFalse(lab_chrome.render_verification_panel([], lang="zh", st_mod=fake_empty))
        self.assertEqual(fake_empty.calls[1][0], "info")


if __name__ == "__main__":
    unittest.main()
