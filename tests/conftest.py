"""Shared pytest configuration & Streamlit PagesManager cache-reset defense (R6).

Note: Process separation in CI (single-page ``apptest`` vs multipage ``revisit``
in distinct ``pytest`` OS processes) is the primary isolation mechanism for
Streamlit 1.50's ``PagesManager`` cache. This fixture provides defense-in-depth
when developers run mixed suites locally in a single process.
"""

from __future__ import annotations

try:
    import pytest
except ModuleNotFoundError:
    pytest = None  # type: ignore[assignment]


def reset_streamlit_pages_manager() -> None:
    """Safely clear Streamlit ``PagesManager`` module/class caches if loaded."""
    try:
        from streamlit.runtime import pages_manager as pm_mod
    except Exception:
        return

    pm_cls = getattr(pm_mod, "PagesManager", None)
    if pm_cls is None:
        return
    for attr in ("uses_pages_directory", "_pages_cache", "_main_script_path"):
        if hasattr(pm_cls, attr):
            val = getattr(pm_cls, attr)
            if isinstance(val, dict):
                val.clear()


if pytest is not None:

    @pytest.fixture(autouse=True)
    def _isolate_streamlit_pages_manager(request: pytest.FixtureRequest):
        """Reset PagesManager caches around apptest/revisit tests."""
        markers = {m.name for m in request.node.iter_markers()}
        if markers & {"apptest", "revisit"}:
            reset_streamlit_pages_manager()
        yield
        if markers & {"apptest", "revisit"}:
            reset_streamlit_pages_manager()


if pytest is not None:

    def pytest_collection_modifyitems(items) -> None:
        """Defense-in-depth marker hygiene (R6).

        Any test in a ``Test*AppTest`` class (or with ``apptest`` in its
        name) is marked ``apptest`` even if its decorator is ever dropped,
        and everything in ``test_revisit.py`` is marked ``revisit``, so the
        fast CI command ``-m "not apptest and not revisit"`` can never
        collect Streamlit AppTest/revisit work.
        """
        for item in items:
            cls = getattr(item, "cls", None)
            if (cls is not None and cls.__name__.endswith("AppTest")) or (
                "apptest" in item.name.lower()
            ):
                item.add_marker(pytest.mark.apptest)
            if item.path.name == "test_revisit.py":
                item.add_marker(pytest.mark.revisit)
