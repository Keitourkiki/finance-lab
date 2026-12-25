"""Verification tests for Round 5 Ruff ratchet tightening across all 40 pages.

Dependency-light (Python standard library + optional Streamlit AppTest / Ruff CLI);
compatible with both ``pytest`` and ``python -m unittest``.

Verifies:
1. ``pyproject.toml`` no longer excludes ``pages`` and no longer ignores
   ``UP006``, ``UP035``, ``I001``, or ``B905`` on ``pages/*.py``.
2. Static AST audit across all 40 ``pages/*.py`` files:
   - Zero deprecated ``typing`` imports (``UP035`` / ``UP006``).
   - Zero bare ``zip(...)`` calls without explicit ``strict=`` (``B905``).
   - Zero module-level builtin shadowing (``list``, ``dict``, ``tuple``, ``set``,
     ``type``) that could break runtime PEP 585 annotations.
3. Optional ``ruff check mc_lab tests app.py pages`` CLI check (when ``ruff`` is
   installed in PATH).
4. Core Black–Scholes reference benchmarks (``10.4506``, ``0.6368``, ``0.0188``)
   remain unchanged.
5. Full 40-page dual-language (English + 中文) Streamlit ``AppTest`` gate
   verifying zero exceptions, zero ``st.error`` banners, and all-pass Round 4
   verification panels across every page (set ``SKIP_ALL40_APPTEST=1`` to skip
   during quick inner-loop runs).
"""

from __future__ import annotations

import ast
import os
import re
import shutil
import subprocess
import sys
import unittest

try:
    import pytest
except ModuleNotFoundError:  # unittest-only fallback: marker decorator is a no-op
    class _MarkStub:
        apptest = staticmethod(lambda obj: obj)

    class _PytestStub:
        mark = _MarkStub()

    pytest = _PytestStub()  # type: ignore[assignment]
from pathlib import Path

try:
    import tomllib  # Python 3.11+
except ModuleNotFoundError:
    tomllib = None  # type: ignore[assignment]

REPO_ROOT = Path(__file__).resolve().parent.parent
PAGES_DIR = REPO_ROOT / "pages"
PYPROJECT_PATH = REPO_ROOT / "pyproject.toml"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mc_lab import lab_chrome, stats_helpers  # noqa: E402

try:
    from streamlit.testing.v1 import AppTest
except ModuleNotFoundError:
    AppTest = None  # type: ignore[assignment]

TIGHTENED_RUFF_RULES: tuple[str, ...] = ("UP006", "UP035", "I001", "B905")

DEPRECATED_TYPING_IMPORTS: frozenset[str] = frozenset(
    {
        "AbstractSet",
        "AsyncGenerator",
        "AsyncIterable",
        "AsyncIterator",
        "Awaitable",
        "ByteString",
        "Callable",
        "ChainMap",
        "Collection",
        "Container",
        "ContextManager",
        "Coroutine",
        "Counter",
        "DefaultDict",
        "Deque",
        "Dict",
        "FrozenSet",
        "Generator",
        "Hashable",
        "ItemsView",
        "Iterable",
        "Iterator",
        "KeysView",
        "List",
        "Mapping",
        "MappingView",
        "MutableMapping",
        "MutableSequence",
        "MutableSet",
        "OrderedDict",
        "Reversible",
        "Sequence",
        "Set",
        "Sized",
        "Tuple",
        "Type",
        "ValuesView",
    }
)

PEP585_BUILTINS: frozenset[str] = frozenset({"list", "dict", "tuple", "set", "frozenset", "type"})


def _page_paths() -> list[Path]:
    return [PAGES_DIR / lab.filename for lab in lab_chrome.LAB_REGISTRY]


def _parse_pyproject_ruff(pyproject_path: Path) -> tuple[list[str], dict[str, list[str]]]:
    """Return ``(extend_exclude, per_file_ignores)`` from ``pyproject.toml``."""
    raw = pyproject_path.read_text(encoding="utf-8")
    if tomllib is not None:
        data = tomllib.loads(raw)
        ruff_cfg = data.get("tool", {}).get("ruff", {})
        extend_exclude = list(ruff_cfg.get("extend-exclude", []))
        lint_cfg = ruff_cfg.get("lint", {})
        per_file = dict(lint_cfg.get("per-file-ignores", ruff_cfg.get("per-file-ignores", {})))
        return extend_exclude, {str(k): list(v) for k, v in per_file.items()}

    # Python 3.10 stdlib fallback (no tomli dependency required)
    extend_exclude: list[str] = []
    m_ex = re.search(r"extend-exclude\s*=\s*\[([^\]]*)\]", raw, re.DOTALL)
    if m_ex:
        extend_exclude = re.findall(r'["\']([^"\']+)["\']', m_ex.group(1))

    per_file: dict[str, list[str]] = {}
    in_pfi = False
    for line in raw.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("["):
            in_pfi = stripped in {
                "[tool.ruff.lint.per-file-ignores]",
                "[tool.ruff.per-file-ignores]",
            }
            continue
        if in_pfi and "=" in stripped:
            lhs, rhs = stripped.split("=", 1)
            key = lhs.strip().strip('"').strip("'")
            vals = re.findall(r'["\']([^"\']+)["\']', rhs)
            per_file[key] = vals
    return extend_exclude, per_file


def _find_deprecated_typing_imports(tree: ast.Module) -> list[str]:
    found: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == "typing":
            for alias in node.names:
                if alias.name in DEPRECATED_TYPING_IMPORTS:
                    found.append(f"typing.{alias.name} (line {node.lineno})")
    return found


def _find_bare_zip_calls(tree: ast.Module) -> list[str]:
    """Find ``zip(...)`` calls lacking an explicit ``strict=`` keyword argument (B905)."""
    offenders: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        if isinstance(node.func, ast.Name) and node.func.id == "zip":
            has_strict = any(kw.arg == "strict" for kw in node.keywords)
            has_kwargs_unpack = any(kw.arg is None for kw in node.keywords)
            if not has_strict and not has_kwargs_unpack:
                offenders.append(f"line {node.lineno}")
    return offenders


def _find_top_level_builtin_shadows(tree: ast.Module) -> list[str]:
    """Detect top-level assignments shadowing PEP 585 builtins (list/dict/tuple/set/type)."""
    shadows: list[str] = []
    for stmt in tree.body:
        targets: list[ast.AST] = []
        if isinstance(stmt, ast.Assign):
            targets = list(stmt.targets)
        elif isinstance(stmt, ast.AnnAssign):
            targets = [stmt.target]
        for tgt in targets:
            if isinstance(tgt, ast.Name) and tgt.id in PEP585_BUILTINS:
                shadows.append(f"{tgt.id} (line {stmt.lineno})")
    return shadows


def _switch_to_zh(at) -> bool:
    for radio in at.sidebar.radio:
        if "中文" in radio.options:
            radio.set_value("中文").run(timeout=45)
            return True
    for radio in at.radio:
        if "中文" in radio.options:
            radio.set_value("中文").run(timeout=45)
            return True
    return False


class TestRuffRatchetConfigAndStaticAudit(unittest.TestCase):
    def test_pyproject_tightens_ruff_ratchet_for_pages(self) -> None:
        if not PYPROJECT_PATH.is_file():
            self.skipTest(f"pyproject.toml not found at {PYPROJECT_PATH}")

        extend_exclude, per_file_ignores = _parse_pyproject_ruff(PYPROJECT_PATH)
        for entry in extend_exclude:
            normalized = entry.strip("/").strip()
            self.assertNotEqual(
                normalized,
                "pages",
                "pyproject.toml extend-exclude must not exclude 'pages'",
            )

        for pattern, codes in per_file_ignores.items():
            if "pages" in pattern:
                remaining = [c for c in codes if c in TIGHTENED_RUFF_RULES]
                self.assertEqual(
                    remaining,
                    [],
                    f"pyproject.toml still ignores {remaining} for {pattern!r}",
                )

    def test_all_40_pages_pass_static_up006_up035_b905_and_shadow_checks(self) -> None:
        if not PAGES_DIR.is_dir():
            self.skipTest(f"pages directory not found at {PAGES_DIR}")

        paths = _page_paths()
        self.assertEqual(len(paths), 40)

        typing_issues: list[str] = []
        zip_issues: list[str] = []
        shadow_issues: list[str] = []

        for page_path in paths:
            self.assertTrue(page_path.is_file(), f"Missing page file: {page_path}")
            source = page_path.read_text(encoding="utf-8")
            tree = ast.parse(source, filename=str(page_path))

            dep = _find_deprecated_typing_imports(tree)
            if dep:
                typing_issues.append(f"{page_path.name}: {', '.join(dep)}")

            bare_zips = _find_bare_zip_calls(tree)
            if bare_zips:
                zip_issues.append(f"{page_path.name}: {', '.join(bare_zips)}")

            shadows = _find_top_level_builtin_shadows(tree)
            if shadows:
                shadow_issues.append(f"{page_path.name}: {', '.join(shadows)}")

        self.assertEqual(
            typing_issues,
            [],
            "Deprecated typing imports remain (UP006/UP035):\n" + "\n".join(typing_issues),
        )
        self.assertEqual(
            zip_issues,
            [],
            "Bare zip() calls without explicit strict= remain (B905):\n" + "\n".join(zip_issues),
        )
        self.assertEqual(
            shadow_issues,
            [],
            "Top-level PEP 585 builtin shadowing detected:\n" + "\n".join(shadow_issues),
        )

    @unittest.skipIf(shutil.which("ruff") is None, "ruff CLI is not installed in this environment")
    def test_ruff_cli_clean_across_repo_including_pages(self) -> None:
        if not PAGES_DIR.is_dir():
            self.skipTest("pages directory not present")
        targets = [p for p in ("mc_lab", "tests", "app.py", "pages") if (REPO_ROOT / p).exists()]
        proc = subprocess.run(
            ["ruff", "check", *targets],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"ruff check failed across {targets}:\n{proc.stdout}\n{proc.stderr}",
        )

    def test_core_benchmarks_unchanged_after_ratchet_tightening(self) -> None:
        greeks = stats_helpers.bs_greeks(100.0, 100.0, 1.0, 0.05, 0.20, "call")
        self.assertEqual(f"{greeks.price:.4f}", "10.4506")
        self.assertEqual(f"{greeks.delta:.4f}", "0.6368")
        self.assertEqual(f"{greeks.gamma:.4f}", "0.0188")
        self.assertEqual(lab_chrome.BENCHMARK_MC, "10.4205")
        self.assertEqual(lab_chrome.BENCHMARK_BS, "10.4506")


@unittest.skipIf(AppTest is None, "streamlit is not installed in this environment")
@unittest.skipIf(
    os.environ.get("SKIP_ALL40_APPTEST") == "1",
    "Skipped via SKIP_ALL40_APPTEST=1",
)
@pytest.mark.apptest
class TestAll40PagesRuffRatchetAppTest(unittest.TestCase):
    def test_all_40_pages_render_and_pass_verification_panels_en_and_zh(self) -> None:
        if not PAGES_DIR.is_dir():
            self.skipTest(f"pages directory not found at {PAGES_DIR}")

        for page_path in _page_paths():
            with self.subTest(page=page_path.name):
                self.assertTrue(page_path.is_file(), f"Missing {page_path}")

                # 1. English run
                at_en = AppTest.from_file(str(page_path)).run(timeout=45)
                self.assertEqual(
                    len(at_en.exception),
                    0,
                    f"{page_path.name} EN exception: {at_en.exception}",
                )
                self.assertEqual(
                    len(at_en.error),
                    0,
                    f"{page_path.name} EN error banners: {[e.value for e in at_en.error]}",
                )
                en_success = [s.value for s in at_en.success]
                self.assertTrue(
                    any("checks passed" in msg and "failed" not in msg for msg in en_success),
                    f"{page_path.name} missing all-pass EN panel banner; got: {en_success}",
                )

                # 2. Chinese run
                at_zh = AppTest.from_file(str(page_path)).run(timeout=45)
                self.assertTrue(_switch_to_zh(at_zh), f"Missing 中文 toggle on {page_path.name}")
                self.assertEqual(
                    len(at_zh.exception),
                    0,
                    f"{page_path.name} ZH exception: {at_zh.exception}",
                )
                self.assertEqual(
                    len(at_zh.error),
                    0,
                    f"{page_path.name} ZH error banners: {[e.value for e in at_zh.error]}",
                )
                zh_success = [s.value for s in at_zh.success]
                self.assertTrue(
                    any("项验证通过" in msg and "未通过" not in msg for msg in zh_success),
                    f"{page_path.name} missing all-pass ZH panel banner; got: {zh_success}",
                )


if __name__ == "__main__":
    unittest.main()
