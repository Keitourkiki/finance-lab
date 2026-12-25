# Ruff Ratchet Tightening Specification (`pages/*.py`)

Mechanical, behavior-preserving phase plan to eliminate all four remaining per-file ignores on `pages/*.py` (`UP006`, `UP035`, `I001`, `B905`) under `target-version = "py310"`.

**Audit baseline (`pages/*.py`):**
- `UP006`: `564` occurrences (autofixable)
- `UP035`: `50` occurrences (deprecated `typing` imports)
- `I001`: `37` occurrences (autofixable import sorting)
- `B905`: `46` occurrences (`zip()` without explicit `strict=`, **manual review required**)

**Hard invariants:**
- Zero changes to financial math, formulas, seeds, tolerances, or verification benchmarks (`10.4205` Monte Carlo vs `10.4506` Black–Scholes, `delta = 0.6368`, `gamma = 0.0188`, and all Batch 1–4 verification panel results).
- Zero behavioral changes to `zip()` calls where lengths can legitimately differ (never blind `strict=True`).
- Bilingual EN/ZH UI and all 40 page verification panels preserved cleanly.
- Zero new dependencies.

---

## 1. Phase Execution Order (Why This Order Matters)

Execute strictly in **three commits/phases**, tightening `[tool.ruff.lint.per-file-ignores]` after each phase so regressions cannot creep back in:

| Phase | Rules Removed from `pages/*.py` Ignore | Count | Strategy | Why This Order |
| --- | --- | ---: | --- | --- |
| **Phase 1** | `UP006`, `UP035` | 564 + 50 | Pre-flight safety audit → autofix `UP006` → migrate/autofix `UP035` → prune unused `typing` imports (`F401`) | Running `UP006` first replaces `List`/`Dict`/`Tuple`/`Set`/`Type` annotations with builtins, making most `typing` imports dead (`F401`) before `UP035` moves remaining ABCs (`Callable`, `Iterable`, `Mapping`, `Sequence`) to `collections.abc`. |
| **Phase 2** | `I001` | 37 | Guard `sys.path` / side-effect imports → autofix `I001` | Sorting imports *after* `UP035` avoids sorting twice once `collections.abc` imports are added and obsolete `typing` imports are removed. |
| **Phase 3** | `B905` | 46 | **Manual per-call audit** using the decision rubric below → explicit `strict=True` or `strict=False` | Never run `--unsafe-fixes` on `B905`; each `zip()` must be audited against actual runtime lengths across all valid slider states. |

---

## 2. Autofix Safety Analysis (`py310` Target + Streamlit Runtime)

### 2.1 `UP006` & PEP 585 Runtime Annotations on Python 3.10+
- **Native runtime support:** Since Python 3.9+ (and target `py310`), built-in generics `list[T]`, `dict[K, V]`, `tuple[T, ...]`, `set[T]`, `frozenset[T]`, `type[T]` and `collections.abc` generics (`Sequence[T]`, `Mapping[K, V]`, `Iterable[T]`, `Callable[[...], R]`) are valid **at runtime** even on pages that do **not** declare `from __future__ import annotations`.
- **Streamlit runtime interaction (`@st.cache_data`, `inspect.signature`, `typing.get_type_hints`):**
  - `@st.cache_data` inspects parameter names and default values via `inspect.signature`; it does not break on PEP 585 built-in generics or `collections.abc` annotations.
  - `dataclass`, `NamedTuple`, and `TypedDict` in Python 3.10+ accept PEP 585 generics natively both with and without `from __future__ import annotations`.
- **Real edge cases to audit BEFORE running `UP006` autofix:**
  1. **Builtin name shadowing (highest risk!):** If a page binds a module-level or enclosing-scope variable named `list`, `dict`, `tuple`, `set`, or `type` (e.g., `type = "call"` or `dict = {...}`), changing `Dict[str, float]` → `dict[str, float]` in a file **without** `from __future__ import annotations` raises `TypeError: 'dict' object is not subscriptable` at import/definition time!
     - **Pre-flight grep:**
       ```bash
       rg -n "^(list|dict|tuple|set|type)\s*=" pages/
       ```
       If any match appears in a file, either rename the shadowing variable (preferred only if purely local/private) or ensure `from __future__ import annotations` is at the top of that page before running `UP006`.
  2. **Runtime `isinstance` / `issubclass` checks:** `isinstance(x, list[int])` is illegal (just as `isinstance(x, List[int])` was). `UP006` only rewrites type expressions, not bare `isinstance(x, list)`.
  3. **Quoted forward references:** Pages using stringified forward references without `from __future__ import annotations` are safe under `UP006`, though adding `from __future__ import annotations` is optional and not required unless forward references exist.
  4. **AST loaders in tests (`tests/test_pde10_benchmark.py`):** `_load_solve_bs_pde_from_page` keeps `ast.Import` / `ast.ImportFrom` and `ast.FunctionDef` nodes. PEP 585 builtins (`list[...]`, `dict[...]`, `tuple[...]`) and top-level `from collections.abc import ...` work identically under AST extraction.

### 2.2 `I001` Import-Sorting Safety in Streamlit Pages
- **Risk 1 — `sys.path` shims before `mc_lab` imports:** If a page calls `sys.path.insert(0, ...)` before `from mc_lab import ...`, `I001` sorts each contiguous import block independently and will NOT move code above `sys.path.insert(...)`, **unless** someone manually deletes the blank-line/statement boundary. Verify every page still imports cleanly from repo root (`python -c "import py_compile; ..."` + `AppTest`).
- **Risk 2 — `matplotlib.use("Agg")` or `st.set_page_config(...)` placement:** `st.set_page_config(...)` must remain the first Streamlit UI call; `I001` only reorders contiguous import blocks and will not cross executable statements. Still verify via `git diff` that no executable statement moved relative to imports.
- **Risk 3 — `E402` interaction:** Keep `# noqa: E402` on intentional post-`sys.path` or post-`set_page_config` imports so `E402` stays green without requiring an ignore in `pyproject.toml`.

---

## 3. Phase 1 Detailed Spec: `UP006` (564) + `UP035` (50)

### 3.1 `UP035` Typing Imports Migration Table (`py310`)

| Legacy `typing` Import | Replacement (`py310`) | Target Module | Notes |
| --- | --- | --- | --- |
| `List`, `Dict`, `Tuple`, `Set`, `FrozenSet`, `Type` | `list`, `dict`, `tuple`, `set`, `frozenset`, `type` | *(builtin — delete import)* | Replaced by `UP006`; unused imports removed cleanly |
| `DefaultDict`, `OrderedDict`, `Counter`, `Deque`, `ChainMap` | `defaultdict`, `OrderedDict`, `Counter`, `deque`, `ChainMap` | `collections` | Subscriptable natively in Python 3.9+ |
| `Callable`, `Iterable`, `Iterator`, `Generator`, `Sequence`, `MutableSequence`, `Mapping`, `MutableMapping`, `Collection`, `Container`, `Sized`, `Hashable`, `Reversible`, `AbstractSet` | Same name (`AbstractSet` → `Set` or keep alias `Set as AbstractSet`) | `collections.abc` | Subscriptable natively in Python 3.9+; **never** shadow builtin `set` if importing `collections.abc.Set` |
| `Any`, `Optional`, `Union`, `Literal`, `Final`, `TypedDict`, `NamedTuple`, `Protocol`, `TypeVar`, `cast`, `overload`, `TYPE_CHECKING` | **Keep in `typing`** | `typing` | Still canonical in `py310` (`UP007` for `Optional`/`Union` is separate and not part of `UP006`/`UP035`) |

### 3.2 Mechanical Commands (Phase 1)

```bash
# 1. Pre-flight check for builtin shadowing in pages/
rg -n "^(list|dict|tuple|set|type)\s*=" pages/

# 2. Preview UP006 + UP035 changes before applying
ruff check --select UP006,UP035 --diff pages/

# 3. Apply safe autofixes for UP006 and UP035 (plus remove newly-unused typing imports via F401)
ruff check --select UP006,UP035,F401 --fix pages/

# 4. Verify zero remaining UP006 / UP035 / F401 diagnostics on pages/
ruff check --select UP006,UP035,F401 pages/
```

Update `[tool.ruff.lint.per-file-ignores]` in `pyproject.toml`:
```toml
[tool.ruff.lint.per-file-ignores]
"pages/*.py" = ["I001", "B905"]
```

Run `python -m pytest tests/` and verify zero regressions before proceeding to Phase 2.

---

## 4. Phase 2 Detailed Spec: `I001` (37)

```bash
# 1. Inspect any pages with sys.path or matplotlib.use between imports
rg -n "sys\.path|matplotlib\.use|set_page_config" pages/

# 2. Preview I001 diff
ruff check --select I001 --diff pages/

# 3. Apply I001 autofix
ruff check --select I001 --fix pages/

# 4. Verify zero I001 / E402 issues on pages/
ruff check --select I001,E402 pages/
```

Update `[tool.ruff.lint.per-file-ignores]` in `pyproject.toml`:
```toml
[tool.ruff.lint.per-file-ignores]
"pages/*.py" = ["B905"]
```

Run `python -m pytest tests/` and verify zero regressions before proceeding to Phase 3.

---

## 5. Phase 3 Detailed Spec: `B905` (`zip()` without `strict=` — 46 Occurrences)

**Hard Rule:** **NEVER** run `ruff check --select B905 --fix --unsafe-fixes pages/`. Blindly inserting `strict=True` changes runtime behavior on any `zip()` whose iterables can legitimately have different lengths (raising `ValueError` at runtime, potentially only under non-default user slider inputs!).

### 5.1 Pre-Flight Extraction Command

List all 46 `B905` sites with 3 lines of surrounding context for systematic manual review:

```bash
ruff check --select B905 --output-format concise pages/
```

For each reported `file:line`, inspect the definition of every argument passed to `zip(...)` (not just the call line).

### 5.2 Per-`zip()` Decision Rubric (`strict=True` vs `strict=False`)

| Category | Pattern Examples in Quant Finance Pages | Choice | Rationale |
| --- | --- | --- | --- |
| **1. Mathematical / Data-Grid Invariants** | `zip(maturities, yields)`, `zip(strikes, prices)`, `zip(strikes, ivs)`, `zip(names, weights)`, `zip(cashflows, discount_factors)`, `zip(true_params, est_params)`, `zip(legs, leg_prices)`, `zip(x_vals, y_vals)` computed from the same grid | **`strict=True`** | Unequal lengths would indicate a genuine bug or silent truncation; `strict=True` enforces mathematical alignment. |
| **2. Equal-Length Slices / Adjacent Pairs** | `zip(grid[:-1], grid[1:])`, `zip(times[:-1], times[1:])`, `zip(xs[:-1], ys[:-1])` | **`strict=True`** | Both slices have exact length `N - 1` by construction (verify both sides are sliced identically!). |
| **3. Fixed Palette / Color / Dash / Marker Cycles** | `zip(asset_names, COLORS)`, `zip(curves, LINE_STYLES)`, `zip(series, PALETTE)` where `len(PALETTE) >= len(series)` | **`strict=False`** | Palette arrays typically hold 6–10 constants while the user selects 2–4 assets or scenarios. **`strict=True` WILL CRASH with `ValueError`!** |
| **4. Infinite Iterators / `itertools.count` / `range` Prefixing** | `zip(items, itertools.count(1))`, `zip(rows, range(max_rows))` | **`strict=False`** | Second iterable is unbounded or acts as a cap. **`strict=True` WILL CRASH!** |
| **5. Streamlit Layout Columns (`st.columns(k)`)** | `zip(st.columns(len(items)), items)` → **`strict=True`**<br>`zip(st.columns(4), active_metrics)` where `len(active_metrics)` can be `< 4` → **`strict=False`** | **Inspect both lengths** | Only use `strict=True` when column count is derived directly from `len(items)` (or both are the same literal constant). |
| **6. Lagged / Offset / Padded Series** | `zip(arr, arr[1:])` (lengths `N` vs `N - 1`!), `zip(dates, diffs)`, `zip(labels_padded, values)` | **`strict=False`** *(or rewrite `zip(arr[:-1], arr[1:], strict=True)` only if identical)* | **`zip(arr, arr[1:], strict=True)` WILL CRASH!** Prefer `strict=False` to guarantee zero behavioral change, or keep both sides explicitly equal-length. |
| **7. Independent User-Slider Lengths** | Any `zip(seq_a, seq_b)` where `len(seq_a)` and `len(seq_b)` come from separate UI widgets or optional filters | **`strict=False`** | Must stay safe across *all* slider combinations, not only default values. |

### 5.3 Comment Convention for `strict=False`
Whenever you choose `strict=False`, add a concise inline comment stating *why* lengths may differ (e.g., `# palette longer than active series` or `# lagged offset pair`) so future maintainers do not flip it to `strict=True`.

### 5.4 Final `pyproject.toml` Ruff Section (After Phase 3)

Once all 46 `B905` calls carry an explicit `strict=True` or `strict=False`:

```toml
[tool.ruff]
target-version = "py310"
line-length = 100
extend-exclude = [".venv", "build", "dist"]

[tool.ruff.lint]
select = ["E", "F", "I", "B", "UP", "W"]

# [tool.ruff.lint.per-file-ignores]
# All four legacy pages/*.py ignores (UP006, UP035, I001, B905) are now removed.
# Keep per-file-ignores omitted (or empty) unless a specific E402 shim is required.
```

---

## 6. Verification Gates (Required Before Landing)

Run all five gates locally after Phase 3 (and Gates 1, 2, 4 after Phases 1 and 2):

```bash
# Gate 1 — Full-repo Ruff lint with zero per-file ignores on UP006/UP035/I001/B905
ruff check mc_lab tests app.py pages

# Gate 2 — Ratchet contract, AST static safety audit, benchmark pin & 40-page EN/ZH AppTest
python -m pytest -v tests/test_ruff_ratchet.py

# Gate 3 — Full repository test suite (all existing + Round 1–4 + dedup tests)
python -m pytest tests/

# Gate 4 — Headless CLI benchmark & error-handling sanity check
python -m mc_lab price --spot 100 --strike 100 --maturity 1 --vol 0.20
python -m mc_lab iv --price 10.4506 --spot 100 --strike 100 --maturity 1
```

### Pass Criteria
1. **Ruff gate:** `ruff check mc_lab tests app.py pages` exits `0` with zero errors; `pyproject.toml` does not exclude `pages` and does not ignore `UP006`, `UP035`, `I001`, or `B905` on `pages/*.py`.
2. **AST safety gate:** Across all 40 `pages/*.py`, zero deprecated `typing` imports (`List`, `Dict`, `Tuple`, `Set`, `FrozenSet`, `Type`, `Callable`, `Iterable`, `Mapping`, `Sequence`, etc.), zero bare `zip(...)` calls without explicit `strict=`, and zero top-level builtin shadowing (`list`/`dict`/`tuple`/`set`/`type`).
3. **All-40 EN/ZH `AppTest` gate:** All 40 pages render in both English and 中文 with `0` exceptions, `0` `st.error` banners, and all Round 4 verification summary panels passing (`checks passed` / `项验证通过` with zero `failed` / `未通过`).
4. **Benchmark invariance gate:**
   - Monte Carlo European Call (seed 42, 100k paths): `10.4205`
   - Black–Scholes Call (`S=K=100, T=1, r=5%, sigma=20%`): `10.4506`, `delta = 0.6368`, `gamma = 0.0188`
   - All Batch 1–4 regression tests (`test_pde10_benchmark.py`, `test_batch2_fixes.py`, `test_batch3_fixes.py`, `test_batch4_fixes.py`, `test_cdf_pdf_dedup_batch1..3.py`) remain green.
