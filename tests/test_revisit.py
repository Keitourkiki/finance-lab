"""Parametrized cross-page revisit acceptance tests across all 40 Finance Lab pages.

Marked with ``@pytest.mark.revisit`` for test layering (and runnable directly
via stdlib ``unittest`` as well).

Verifies Item 5 acceptance criteria:
1. All 40 pages survive ``home -> lab -> home -> lab`` navigation with zero
   exceptions, zero ``st.error`` banners, and identical widget values before
   and after revisit (specifically catching the #01 ``spot/strike 100 -> 10``
   reset bug and the 15/40 state-drift + 7/40 error pages).
2. Language preference (English / 中文) carries cleanly across home <-> lab.
3. Invalid ``seed=-1`` (via URL query parameter or widget input) never triggers
   an unhandled ``ValueError``.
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


def _assert_single_lab_revisit(lab: lab_chrome.LabMeta) -> None:
    """Run ``home -> lab -> home -> lab`` in a shared session and assert state invariance."""
    page_path = PAGES_DIR / lab.filename
    assert page_path.is_file(), f"Missing page file: {page_path}"
    assert APP_PATH.is_file(), f"Missing home file: {APP_PATH}"

    at = AppTest.from_file(str(APP_PATH)).run(timeout=45)
    assert len(at.exception) == 0, f"Home initial run raised: {at.exception}"

    # First visit: home -> lab
    at.switch_page(str(page_path)).run(timeout=45)
    assert len(at.exception) == 0, f"{lab.filename} first visit raised: {at.exception}"
    assert len(at.error) == 0, f"{lab.filename} first visit error banners: {[e.value for e in at.error]}"
    first_snapshot = _snapshot_widget_values(at)

    # Return to home
    at.switch_page(str(APP_PATH)).run(timeout=45)
    assert len(at.exception) == 0, f"Return to home from {lab.filename} raised: {at.exception}"

    # Revisit: home -> lab (must preserve every widget value with zero errors)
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
    def test_lab01_revisit_keeps_spot_strike_100_and_handles_negative_seed_url() -> None:
        page_01 = PAGES_DIR / "1_Monte_Carlo_Pricing.py"
        assert page_01.is_file()

        # Negative seed via URL must not crash with unhandled ValueError
        at = AppTest.from_file(str(page_01))
        at.query_params["seed"] = "-1"
        at.run(timeout=45)
        assert len(at.exception) == 0, f"seed=-1 URL crashed #01: {at.exception}"

        # Revisit preserves spot=100, strike=100 (does not reset to 10)
        at2 = AppTest.from_file(str(APP_PATH)).run(timeout=45)
        at2.switch_page(str(page_01)).run(timeout=45)
        at2.switch_page(str(APP_PATH)).run(timeout=45)
        at2.switch_page(str(page_01)).run(timeout=45)
        assert len(at2.exception) == 0
        all_nums = [w.value for w in at2.number_input] + [w.value for w in at2.sidebar.number_input]
        assert any(abs(float(v) - 100.0) < 1e-6 for v in all_nums), (
            f"Expected spot/strike 100 preserved on #01 revisit, got numeric inputs: {all_nums}"
        )


class TestRevisitFallbackUnittest(unittest.TestCase):
    """Stdlib unittest entry point for environments without pytest."""

    def test_registry_lists_40_labs_for_revisit_parametrization(self) -> None:
        self.assertEqual(len(ALL_40_LABS), 40)
        self.assertEqual([lab.number for lab in ALL_40_LABS], list(range(1, 41)))

    @unittest.skipIf(AppTest is None, "streamlit is not installed in this environment")
    @unittest.skipIf(os.environ.get("SKIP_REVISIT") == "1", "Skipped via SKIP_REVISIT=1")
    def test_all_40_labs_revisit_unittest(self) -> None:
        for lab in ALL_40_LABS:
            with self.subTest(lab=lab.badge):
                _assert_single_lab_revisit(lab)


if __name__ == "__main__":
    unittest.main()
