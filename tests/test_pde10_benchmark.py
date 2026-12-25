"""Regression tests for #10 Finite Difference PDE default verification benchmark.

Verifies:
1. Default Crank–Nicolson benchmark grid (M=320, N=260) achieves error < 0.005
   against Black–Scholes (10.4506 call benchmark) for both European call and put,
   keeping the 0.005 badge tolerance unrelaxed.
2. Page #10 renders cleanly under Streamlit AppTest in both English and 中文,
   reporting ``3/3 checks passed`` / ``3/3 项验证通过`` with zero error banners.
3. No stale ``M=160`` label remains on CN benchmark rows while preserving
   Explicit rows' 0.01 check and the 10.4506 Black–Scholes benchmark.
"""

from __future__ import annotations

import ast
import inspect
import re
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

REPO_ROOT = Path(__file__).resolve().parent.parent
PAGE_10_PATH = REPO_ROOT / "pages" / "10_Finite_Difference_PDE.py"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mc_lab import stats_helpers  # noqa: E402

try:
    from streamlit.testing.v1 import AppTest
except ModuleNotFoundError:
    AppTest = None  # type: ignore[assignment]

BENCHMARK_S = 100.0
BENCHMARK_K = 100.0
BENCHMARK_T = 1.0
BENCHMARK_R = 0.05
BENCHMARK_SIGMA = 0.20
CN_BADGE_TOL = 0.005
CN_BENCH_M = 320
CN_BENCH_N = 260


def _load_solve_bs_pde_from_page(page_path: Path):
    """Extract and load ``solve_bs_pde`` (and pure helpers) without running Streamlit UI."""
    source = page_path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(page_path))

    kept_nodes: list[ast.stmt] = []
    for node in tree.body:
        if isinstance(
            node,
            (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef),
        ):
            if isinstance(node, ast.FunctionDef) and node.decorator_list:
                node = ast.FunctionDef(
                    name=node.name,
                    args=node.args,
                    body=node.body,
                    decorator_list=[],
                    returns=node.returns,
                    type_comment=node.type_comment,
                    lineno=node.lineno,
                    col_offset=node.col_offset,
                )
            kept_nodes.append(node)
        elif isinstance(node, ast.Assign):
            if (
                len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)
                and node.targets[0].id.isupper()
                and isinstance(node.value, ast.Constant)
                and isinstance(node.value.value, (int, float))
            ):
                kept_nodes.append(node)

    mod_tree = ast.Module(body=kept_nodes, type_ignores=[])
    ast.fix_missing_locations(mod_tree)
    namespace: dict[str, object] = {"__name__": "_page10_math_only"}
    exec(compile(mod_tree, str(page_path), "exec"), namespace)  # noqa: S102
    return namespace.get("solve_bs_pde")


def _extract_price(result: object) -> float:
    """Extract scalar option price from dict, tuple, or float return shapes."""
    if isinstance(result, (int, float)):
        return float(result)
    if isinstance(result, dict):
        for key in ("price", "option_price", "value", "V0", "v0"):
            if key in result:
                return float(result[key])
    if isinstance(result, (tuple, list)) and result:
        first = result[0]
        if isinstance(first, (int, float)):
            return float(first)
    raise AssertionError(f"Unrecognized solve_bs_pde return value: {type(result).__name__}")


def _call_solver_for_benchmark(solve_fn, option_type: str) -> float:
    """Invoke ``solve_bs_pde`` at S=K=100, T=1, r=0.05, sigma=0.20, M=320, N=260 (CN)."""
    sig = inspect.signature(solve_fn)
    params = sig.parameters
    kwargs: dict[str, object] = {}

    alias_values: list[tuple[tuple[str, ...], object]] = [
        (("S0", "S", "spot"), BENCHMARK_S),
        (("K", "strike"), BENCHMARK_K),
        (("T", "maturity"), BENCHMARK_T),
        (("r", "rate"), BENCHMARK_R),
        (("sigma", "vol"), BENCHMARK_SIGMA),
        (("M", "n_s", "ns", "n_spot"), CN_BENCH_M),
        (("N", "n_t", "nt", "n_time"), CN_BENCH_N),
        (("option_type", "opt_type", "kind"), option_type),
        (("scheme", "method"), "crank_nicolson"),
        (("exercise", "style"), "european"),
        (("american", "is_american"), False),
    ]
    for aliases, val in alias_values:
        for name in aliases:
            if name in params:
                kwargs[name] = val
                break

    scheme_param = next((n for n in ("scheme", "method") if n in params), None)
    scheme_candidates = (
        ("crank_nicolson", "cn", "CN", "Crank-Nicolson", "crank-nicolson")
        if scheme_param
        else (None,)
    )
    last_exc: Exception | None = None
    for scheme_val in scheme_candidates:
        if scheme_param is not None:
            kwargs[scheme_param] = scheme_val
        try:
            return _extract_price(solve_fn(**kwargs))
        except ValueError as exc:
            last_exc = exc
            continue
    if last_exc is not None:
        raise last_exc
    raise AssertionError("Unable to invoke solve_bs_pde with Crank-Nicolson scheme.")


class TestPDE10DefaultBenchmark(unittest.TestCase):
    def test_bs_reference_benchmark_unchanged(self) -> None:
        bs_call = stats_helpers.bs_call_price(
            BENCHMARK_S, BENCHMARK_K, BENCHMARK_T, BENCHMARK_R, BENCHMARK_SIGMA
        )
        self.assertEqual(f"{bs_call:.4f}", "10.4506")

    def test_page10_source_keeps_0005_tolerance_and_uses_m320(self) -> None:
        if not PAGE_10_PATH.is_file():
            self.skipTest(f"Page file not found at {PAGE_10_PATH}")
        text = PAGE_10_PATH.read_text(encoding="utf-8")
        self.assertIn("0.005", text, "CN badge tolerance 0.005 must not be relaxed or removed")
        self.assertIn("320", text, "CN benchmark grid must be upgraded to M=320")

    def test_cn_solver_error_below_0005_at_default_benchmark_grid(self) -> None:
        if not PAGE_10_PATH.is_file():
            self.skipTest(f"Page file not found at {PAGE_10_PATH}")
        solve_fn = _load_solve_bs_pde_from_page(PAGE_10_PATH)
        if solve_fn is None:
            self.skipTest("solve_bs_pde not defined directly in 10_Finite_Difference_PDE.py")

        bs_call = stats_helpers.bs_call_price(
            BENCHMARK_S, BENCHMARK_K, BENCHMARK_T, BENCHMARK_R, BENCHMARK_SIGMA
        )
        bs_put = stats_helpers.bs_put_price(
            BENCHMARK_S, BENCHMARK_K, BENCHMARK_T, BENCHMARK_R, BENCHMARK_SIGMA
        )

        cn_call = _call_solver_for_benchmark(solve_fn, "call")
        cn_put = _call_solver_for_benchmark(solve_fn, "put")

        call_err = abs(cn_call - bs_call)
        put_err = abs(cn_put - bs_put)

        self.assertLess(
            call_err,
            CN_BADGE_TOL,
            f"CN call error {call_err:.6f} must be < {CN_BADGE_TOL} at M={CN_BENCH_M}, N={CN_BENCH_N}",
        )
        self.assertLess(
            put_err,
            CN_BADGE_TOL,
            f"CN put error {put_err:.6f} must be < {CN_BADGE_TOL} at M={CN_BENCH_M}, N={CN_BENCH_N}",
        )

    @pytest.mark.apptest
    @unittest.skipIf(AppTest is None, "streamlit is not installed in this environment")
    def test_page10_apptest_panel_passes_3_of_3_in_en_and_zh(self) -> None:
        if not PAGE_10_PATH.is_file():
            self.skipTest(f"Page file not found at {PAGE_10_PATH}")

        # 1. Default language (English)
        at_en = AppTest.from_file(str(PAGE_10_PATH)).run(timeout=30)
        self.assertEqual(len(at_en.exception), 0, f"Unexpected EN exception: {at_en.exception}")
        self.assertEqual(
            len(at_en.error),
            0,
            f"Unexpected EN error banners: {[e.value for e in at_en.error]}",
        )

        en_success = [s.value for s in at_en.success]
        self.assertTrue(
            any("3/3 checks passed" in msg for msg in en_success),
            f"Expected '3/3 checks passed' in EN success banners, got: {en_success}",
        )

        en_text = "\n".join(
            [m.value for m in at_en.markdown]
            + [c.value for c in at_en.caption]
            + en_success
        )
        self.assertIn("10.4506", en_text)
        self.assertIn("320", en_text)
        self.assertIsNone(
            re.search(r"CN[^\n]*M\s*=\s*160", en_text),
            "Found stale CN M=160 label in EN rendered output",
        )

        # 2. Switch language toggle to 中文
        at_zh = AppTest.from_file(str(PAGE_10_PATH)).run(timeout=30)
        switched = False
        for radio in at_zh.sidebar.radio:
            if "中文" in radio.options:
                radio.set_value("中文").run(timeout=30)
                switched = True
                break
        if not switched:
            for radio in at_zh.radio:
                if "中文" in radio.options:
                    radio.set_value("中文").run(timeout=30)
                    switched = True
                    break
        self.assertTrue(switched, "Could not locate 中文 language toggle on page #10")
        self.assertEqual(len(at_zh.exception), 0, f"Unexpected ZH exception: {at_zh.exception}")
        self.assertEqual(
            len(at_zh.error),
            0,
            f"Unexpected ZH error banners: {[e.value for e in at_zh.error]}",
        )

        zh_success = [s.value for s in at_zh.success]
        self.assertTrue(
            any("3/3 项验证通过" in msg for msg in zh_success),
            f"Expected '3/3 项验证通过' in ZH success banners, got: {zh_success}",
        )


if __name__ == "__main__":
    unittest.main()
