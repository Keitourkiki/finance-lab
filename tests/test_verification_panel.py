"""Unit tests for the Round 4 verification panel in ``mc_lab.lab_chrome``.

Dependency-light (Python standard library only); compatible with both
``pytest`` and ``python -m unittest``.

Covers:
1. Summary counts and pass-rate text in EN, ZH, and bilingual modes.
2. All-pass vs failures-present rendering via mock Streamlit (including
   tabs/containers and expanders).
3. Bilingual labels, expected/actual/tolerance formatting (both numeric and
   pre-formatted string inputs).
4. Empty-checks behavior and invalid-item handling.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mc_lab import lab_chrome  # noqa: E402


class _MockContainer:
    """Mock Streamlit tab / container / expander DeltaGenerator."""

    def __init__(self, calls: list[tuple[str, Any]] | None = None, prefix: str = "") -> None:
        self.calls: list[tuple[str, Any]] = calls if calls is not None else []
        self._prefix = prefix

    def _record(self, method: str, payload: Any) -> None:
        name = f"{self._prefix}{method}" if self._prefix else method
        self.calls.append((name, payload))

    def __enter__(self) -> _MockContainer:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        return False

    def subheader(self, text: str) -> None:
        self._record("subheader", text)

    def success(self, text: str) -> None:
        self._record("success", text)

    def error(self, text: str) -> None:
        self._record("error", text)

    def info(self, text: str) -> None:
        self._record("info", text)

    def markdown(self, text: str) -> None:
        self._record("markdown", text)

    def caption(self, text: str) -> None:
        self._record("caption", text)

    def expander(self, label: str, expanded: bool = True) -> _MockContainer:
        self._record("expander", (label, expanded))
        return _MockContainer(self.calls, prefix="expander.")


class TestVerificationSummaryAndFormatting(unittest.TestCase):
    def test_summary_counts_and_bilingual_labels(self) -> None:
        self.assertEqual(
            lab_chrome.format_verification_summary(3, 3, lang="bilingual"),
            "3/3 checks passed · 3/3 项验证通过",
        )
        self.assertEqual(
            lab_chrome.format_verification_summary(3, 3, lang="en"),
            "3/3 checks passed",
        )
        self.assertEqual(
            lab_chrome.format_verification_summary(3, 3, lang="zh"),
            "3/3 项验证通过",
        )

        self.assertEqual(
            lab_chrome.format_verification_summary(2, 3, lang="bilingual"),
            "2/3 checks passed (1 failed) · 2/3 项验证通过（1 项未通过）",
        )
        self.assertEqual(
            lab_chrome.format_verification_summary(2, 3, lang="en"),
            "2/3 checks passed (1 failed)",
        )
        self.assertEqual(
            lab_chrome.format_verification_summary(2, 3, lang="zh"),
            "2/3 项验证通过（1 项未通过）",
        )

        self.assertEqual(
            lab_chrome.format_verification_summary(0, 0, lang="en"),
            "No verification checks registered.",
        )
        self.assertEqual(
            lab_chrome.format_verification_summary(0, 0, lang="zh"),
            "当前视图尚未注册验证项。",
        )

    def test_value_and_tolerance_formatting(self) -> None:
        self.assertEqual(lab_chrome.format_check_value(10.45058357), "10.4506")
        self.assertEqual(lab_chrome.format_check_value("10.4205"), "10.4205")
        self.assertEqual(lab_chrome.format_check_value(0.0), "0")
        self.assertEqual(lab_chrome.format_check_value(1.23e-9), "1.23e-09")
        self.assertEqual(lab_chrome.format_check_value(2000), "2000")
        self.assertIsNone(lab_chrome.format_check_value(None))
        self.assertIsNone(lab_chrome.format_check_value("   "))

        self.assertEqual(lab_chrome.format_tolerance(1e-8), "±1e-08")
        self.assertEqual(lab_chrome.format_tolerance(0.05), "±0.05")
        self.assertEqual(lab_chrome.format_tolerance("3 SE"), "3 SE")
        self.assertEqual(lab_chrome.format_tolerance("<= 1e-11"), "<= 1e-11")
        self.assertEqual(lab_chrome.format_tolerance(0.0), "0")
        self.assertIsNone(lab_chrome.format_tolerance(None))

    def test_check_metrics_and_line_in_all_language_modes(self) -> None:
        chk = lab_chrome.VerificationCheck(
            name_en="MC vs Black–Scholes benchmark",
            name_zh="蒙特卡洛与 Black–Scholes 基准",
            passed=True,
            expected=10.45058357,
            actual=10.4205,
            tolerance="3 SE",
        )
        self.assertEqual(
            lab_chrome.format_check_metrics(chk, lang="en"),
            "expected=10.4506, actual=10.4205, tol=3 SE",
        )
        self.assertEqual(
            lab_chrome.format_check_metrics(chk, lang="zh"),
            "预期=10.4506, 实际=10.4205, 容差=3 SE",
        )
        self.assertEqual(
            lab_chrome.format_check_metrics(chk, lang="bilingual"),
            "expected/预期=10.4506, actual/实际=10.4205, tol/容差=3 SE",
        )

        line_en = lab_chrome.format_check_line(chk, lang="en")
        self.assertIn("✅ **[PASS] MC vs Black–Scholes benchmark**", line_en)
        self.assertIn("expected=10.4506, actual=10.4205, tol=3 SE", line_en)

        line_zh = lab_chrome.format_check_line(chk, lang="zh")
        self.assertIn("✅ **[通过] 蒙特卡洛与 Black–Scholes 基准**", line_zh)
        self.assertIn("预期=10.4506, 实际=10.4205, 容差=3 SE", line_zh)

        line_bi = lab_chrome.format_check_line(chk, lang="bilingual")
        self.assertIn("✅ **[PASS · 通过] MC vs Black–Scholes benchmark · 蒙特卡洛与 Black–Scholes 基准**", line_bi)


class TestVerificationPanelRendering(unittest.TestCase):
    def test_all_pass_rendering_in_bilingual_mode(self) -> None:
        mock_st = _MockContainer()
        checks = [
            lab_chrome.VerificationCheck(
                name_en="MC vs Black–Scholes",
                name_zh="蒙特卡洛与 BS 基准",
                passed=True,
                expected=10.4506,
                actual=10.4205,
                tolerance=0.10,
            ),
            lab_chrome.VerificationCheck(
                name_en="Put–call parity",
                name_zh="看涨–看跌平价",
                passed=True,
                expected=0.0,
                actual=1.5e-12,
                tolerance=1e-8,
            ),
        ]

        result = lab_chrome.render_verification_panel(
            checks,
            lang="bilingual",
            note="Seed 42, 100k paths",
            st_mod=mock_st,
        )

        self.assertTrue(result)
        self.assertEqual(mock_st.calls[0], ("subheader", "Verification · 验证"))
        self.assertEqual(
            mock_st.calls[1],
            ("success", "2/2 checks passed · 2/2 项验证通过"),
        )
        markdown_lines = [payload for name, payload in mock_st.calls if name == "markdown"]
        self.assertEqual(len(markdown_lines), 2)
        self.assertIn("expected/预期=10.4506", markdown_lines[0])
        self.assertIn("actual/实际=10.4205", markdown_lines[0])
        self.assertIn("tol/容差=±0.1", markdown_lines[0])
        self.assertIn("actual/实际=1.50e-12", markdown_lines[1])
        self.assertIn("tol/容差=±1e-08", markdown_lines[1])
        self.assertIn(("caption", "Seed 42, 100k paths"), mock_st.calls)

    def test_failure_rendering_inside_expander(self) -> None:
        mock_st = _MockContainer()
        checks = [
            {"name_en": "Tree convergence", "name_zh": "二叉树收敛", "passed": True, "actual": 10.4501},
            {
                "name_en": "American put premium >= 0",
                "name_zh": "美式看跌溢价非负",
                "passed": False,
                "expected": ">= 0",
                "actual": -0.0012,
                "tolerance": 1e-6,
            },
        ]

        result = lab_chrome.render_verification_panel(
            checks,
            lang="en",
            use_expander=True,
            expanded=False,
            st_mod=mock_st,
        )

        self.assertFalse(result)
        self.assertEqual(mock_st.calls[0], ("expander", ("Verification", False)))
        self.assertEqual(
            mock_st.calls[1],
            ("expander.error", "1/2 checks passed (1 failed)"),
        )
        md_lines = [payload for name, payload in mock_st.calls if name == "expander.markdown"]
        self.assertEqual(len(md_lines), 2)
        self.assertIn("✅ **[PASS] Tree convergence**", md_lines[0])
        self.assertIn("❌ **[FAIL] American put premium >= 0**", md_lines[1])
        self.assertIn("expected=>= 0, actual=-0.0012, tol=±1e-06", md_lines[1])

    def test_works_inside_explicit_tab_container_and_without_heading(self) -> None:
        tab_mock = _MockContainer(prefix="tab.")
        checks = [
            lab_chrome.VerificationCheck(
                name_en="Weights sum to 1",
                name_zh="权重加总为 1",
                passed=True,
                expected=1.0,
                actual=1.0,
                tolerance=1e-12,
            ),
        ]

        result = lab_chrome.render_verification_panel(
            checks,
            lang="中文",
            show_heading=False,
            container=tab_mock,
        )

        self.assertTrue(result)
        self.assertEqual(tab_mock.calls[0], ("tab.success", "1/1 项验证通过"))
        self.assertEqual(len(tab_mock.calls), 2)
        self.assertIn("预期=1.0000, 实际=1.0000, 容差=±1e-12", tab_mock.calls[1][1])

    def test_empty_checks_renders_info_and_returns_false(self) -> None:
        mock_en = _MockContainer()
        self.assertFalse(lab_chrome.render_verification_panel([], lang="en", st_mod=mock_en))
        self.assertEqual(mock_en.calls[0], ("subheader", "Verification"))
        self.assertEqual(mock_en.calls[1], ("info", "No verification checks registered."))

        mock_zh = _MockContainer()
        self.assertFalse(lab_chrome.render_verification_panel([], lang="zh", st_mod=mock_zh))
        self.assertEqual(mock_zh.calls[0], ("subheader", "验证"))
        self.assertEqual(mock_zh.calls[1], ("info", "当前视图尚未注册验证项。"))

    def test_invalid_check_item_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            lab_chrome.summarize_verification(["not-a-check"])  # type: ignore[list-item]


if __name__ == "__main__":
    unittest.main()
