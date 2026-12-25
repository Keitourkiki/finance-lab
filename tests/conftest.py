"""Test layering: auto-mark AppTest-rendering modules as ``apptest``.

Fast CI layer:  ``pytest -m "not apptest and not revisit"``
Full gate:      ``pytest tests/`` (includes AppTest + 40-lab revisit)
"""

from __future__ import annotations

from pathlib import Path

import pytest

_APPTEST_MODULES = {
    "test_batch2_fixes.py",
    "test_batch3_fixes.py",
    "test_batch4_fixes.py",
    "test_cdf_pdf_dedup_batch1.py",
    "test_cdf_pdf_dedup_batch2.py",
    "test_cdf_pdf_dedup_batch3.py",
    "test_norm_sf_ppf_dedup.py",
    "test_pde10_benchmark.py",
    "test_ruff_ratchet.py",
}


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    for item in items:
        if Path(str(item.fspath)).name in _APPTEST_MODULES:
            item.add_marker(pytest.mark.apptest)
