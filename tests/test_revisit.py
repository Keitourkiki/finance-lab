"""Parametrized cross-page revisit & continuous user-edit tests across all 40 pages.

Fixes Review Round 2 R5 & R6:
- Module-level ``pytestmark = pytest.mark.revisit`` guarantees the fast CI
  command ``pytest -m "not apptest and not revisit"`` collects ZERO tests from
  this file (fixing the R6 revisit-fallback leakage bug!).
- ``TestRevisitFallbackUnittest`` skips its 40-page AppTest loop when executed
  under ``pytest`` (avoiding duplicate 40-page runs alongside parametrized tests).
- Adds continuous ``edit -> cross-page -> return -> language`` acceptance test
  verifying ``Home (中文) -> #01 (中文, edit spot=123) -> Home (中文) -> #01
  (spot==123 & 中文)`` (R5).
"""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
APP_PATH = REPO_ROOT / "app.py"
PAGES_DIR = REPO_ROOT / "pages"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mc_lab import lab_chrome  # noqa: E402

try:
    import pytest
except ModuleNotFoundError:
    pytest = None  # type: ignore[assignment]

try:
    from streamlit.testing.v1 import AppTest
except ModuleNotFoundError:
    AppTest = None  # type: ignore[assignment]

if pytest is not None:
    pytestmark = pytest.mark.revisit

ALL_40_LABS: tuple[lab_chrome.LabMeta, ...] = lab_chrome.LAB_REGISTRY


def _snapshot_widget_values(at) -> dict[str, list[object]]:
    """Capture numeric/slider/select/radio values on a rendered AppTest page."""
    return {
        "number_input": [w.value for w in at.number_input],
        "slider": [w.value for w in at.slider],
        "selectbox": [w.value for w in at.selectbox],
        "radio": [w.value for w in at.radio],
        "sidebar_number_input": [w.value for w in at.sidebar.number_input],
        "sidebar_slider": [w.value for w in at.sidebar.slider],
        "sidebar_selectbox": [w.value for w in at.sidebar.selectbox],
        "sidebar_radio": [w.value for w in at.sidebar.radio],
    }


def _find_language_radio(at):
    for radio in (*at.sidebar.radio, *at.radio):
        if any("中文" in str(opt) for opt in radio.options):
            return radio
    return None


def _assert_single_lab_revisit(lab: lab_chrome.LabMeta) -> None:
    """Run ``home -> lab -> home -> lab`` in a shared session and assert state invariance."""
    page_path = PAGES_DIR / lab.filename
    assert page_path.is_file(), f"Missing page file: {page_path}"
    assert APP_PATH.is_file(), f"Missing home file: {APP_PATH}"

    at = AppTest.from_file(str(APP_PATH)).run(timeout=45)
    assert len(at.exception) == 0, f"Home initial run raised: {at.exception}"

    at.switch_page(str(page_path)).run(timeout=45)
    assert len(at.exception) == 0, f"{lab.filename} first visit raised: {at.exception}"
    assert len(at.error) == 0, f"{lab.filename} first visit error banners: {[e.value for e in at.error]}"
    first_snapshot = _snapshot_widget_values(at)

    at.switch_page(str(APP_PATH)).run(timeout=45)
    assert len(at.exception) == 0, f"Return to home from {lab.filename} raised: {at.exception}"

    at.switch_page(str(page_path)).run(timeout=45)
    assert len(at.exception) == 0, f"{lab.filename} revisit raised: {at.exception}"
    assert len(at.error) == 0, f"{lab.filename} revisit error banners: {[e.value for e in at.error]}"
    second_snapshot = _snapshot_widget_values(at)

    assert second_snapshot == first_snapshot, (
        f"{lab.filename} parameters drifted after home -> lab -> home -> lab revisit:\n"
        f"  first:  {first_snapshot}\n"
        f"  second: {second_snapshot}"
    )


if pytest is not None:

    @pytest.mark.revisit
    @pytest.mark.skipif(AppTest is None, reason="streamlit is not installed")
    @pytest.mark.skipif(os.environ.get("SKIP_REVISIT") == "1", reason="Skipped via SKIP_REVISIT=1")
    @pytest.mark.parametrize("lab", ALL_40_LABS, ids=[lab.badge for lab in ALL_40_LABS])
    def test_lab_revisit_preserves_state_and_has_no_errors(lab: lab_chrome.LabMeta) -> None:
        _assert_single_lab_revisit(lab)

    @pytest.mark.revisit
    @pytest.mark.skipif(AppTest is None, reason="streamlit is not installed")
    @pytest.mark.skipif(os.environ.get("SKIP_REVISIT") == "1", reason="Skipped via SKIP_REVISIT=1")
    def test_continuous_edit_cross_page_return_and_language_carry() -> None:
        """R5 acceptance: Home (ZH) -> #01 (ZH, edit spot=123) -> Home (ZH) -> #01 (spot=123 & ZH)."""
        page_01 = PAGES_DIR / "1_Monte_Carlo_Pricing.py"
        assert page_01.is_file() and APP_PATH.is_file()

        at = AppTest.from_file(str(APP_PATH)).run(timeout=45)
        assert len(at.exception) == 0
        # Streamlit 1.50 expects the underlying option in set_value.
        # The localized label is only the result of the home format_func.
        home_language = at.radio(key="flab::w::home::lang")
        assert "中文" in home_language.options
        home_language.set_value("zh").run(timeout=45)
        assert len(at.exception) == 0
        assert at.radio(key="flab::w::home::lang").value == "zh"

        at.switch_page(str(page_01)).run(timeout=45)
        assert len(at.exception) == 0
        assert len(at.error) == 0
        lang_radio_01 = _find_language_radio(at)
        assert lang_radio_01 is not None
        assert "中文" in str(lang_radio_01.value), (
            f"Expected Home ZH -> #01 ZH, but #01 language was {lang_radio_01.value!r}"
        )

        spot_widget = next(
            (
                w
                for w in (*at.sidebar.number_input, *at.number_input)
                if "spot" in w.label.lower() or "标的" in w.label or "现价" in w.label or "股价" in w.label or "S0" in w.label
            ),
            None,
        )
        assert spot_widget is not None, "Could not locate spot number_input on #01"
        spot_widget.set_value(123.0).run(timeout=45)
        assert len(at.exception) == 0

        at.switch_page(str(APP_PATH)).run(timeout=45)
        assert len(at.exception) == 0
        home_radio = _find_language_radio(at)
        assert home_radio is not None and ("中文" in str(home_radio.value) or str(home_radio.value) == "zh")

        at.switch_page(str(page_01)).run(timeout=45)
        assert len(at.exception) == 0
        assert len(at.error) == 0
        revisit_radio = _find_language_radio(at)
        assert revisit_radio is not None and "中文" in str(revisit_radio.value)

        revisit_spot = next(
            (
                w
                for w in (*at.sidebar.number_input, *at.number_input)
                if "spot" in w.label.lower() or "标的" in w.label or "现价" in w.label or "股价" in w.label or "S0" in w.label
            ),
            None,
        )
        assert revisit_spot is not None
        assert abs(float(revisit_spot.value) - 123.0) < 1e-6, (
            f"User edit spot=123.0 was lost on revisit; got {revisit_spot.value!r}"
        )

    @pytest.mark.revisit
    @pytest.mark.skipif(AppTest is None, reason="streamlit is not installed")
    @pytest.mark.skipif(os.environ.get("SKIP_REVISIT") == "1", reason="Skipped via SKIP_REVISIT=1")
    def test_lab01_invalid_url_inputs_seed_superscript_and_nan_do_not_crash() -> None:
        """R3 + R5 acceptance: ?seed=-1, ?seed=², ?spot=NaN, ?price=0.0048 never crash #01."""
        page_01 = PAGES_DIR / "1_Monte_Carlo_Pricing.py"
        assert page_01.is_file()
        for bad_query in ({"seed": "-1"}, {"seed": "²"}, {"spot": "NaN"}, {"price": "0.0048"}):
            at = AppTest.from_file(str(page_01))
            for k, v in bad_query.items():
                at.query_params[k] = v
            at.run(timeout=45)
            assert len(at.exception) == 0, f"Query {bad_query} crashed #01: {at.exception}"


class TestRevisitFallbackUnittest(unittest.TestCase):
    """Stdlib unittest fallback (skipped under pytest to prevent marker/double-run leakage)."""

    @unittest.skipIf("pytest" in sys.modules, "Covered by parametrized pytest.mark.revisit tests")
    @unittest.skipIf(AppTest is None, "streamlit is not installed in this environment")
    @unittest.skipIf(os.environ.get("SKIP_REVISIT") == "1", "Skipped via SKIP_REVISIT=1")
    def test_all_40_labs_revisit_unittest(self) -> None:
        for lab in ALL_40_LABS:
            with self.subTest(lab=lab.badge):
                _assert_single_lab_revisit(lab)


if __name__ == "__main__":
    unittest.main()
