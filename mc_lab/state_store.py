"""Cross-page state persistence, URL restore precedence, and seed validation.

Solves Streamlit multi-page widget-key garbage collection (Item 5):
- Stores persistent values under long-term session keys (``flab::saved::...``)
  separate from ephemeral widget keys (``flab::w::...``).
- Enforces deterministic restore precedence:
  ``share-link (query_params) > saved (long-term session) > default``.
- Persists shared UI language preference (``flab::lang``) across home/lab visits.
- Validates and clamps integer seeds (``0 .. 2**32 - 1``) on both widget and URL
  inputs so invalid values like ``seed=-1`` never raise unhandled ``ValueError``.
"""

from __future__ import annotations

import copy as _copy
import math
from collections.abc import Callable, Mapping, MutableMapping
from dataclasses import dataclass
from typing import Any

LANG_STATE_KEY = "flab::lang"
DEFAULT_SEED = 42
MAX_SEED = 2**32 - 1


def saved_key(namespace: str, param: str) -> str:
    """Return the long-term session key isolated from Streamlit widget cleanup."""
    return f"flab::saved::{namespace}::{param}"


def widget_key(namespace: str, param: str) -> str:
    """Return the ephemeral Streamlit widget key paired with :func:`saved_key`."""
    return f"flab::w::{namespace}::{param}"


@dataclass(frozen=True)
class SeedValidationOutcome:
    """Result of sanitizing a seed value from widget or URL query parameters."""

    value: int
    valid: bool
    warning_en: str = ""
    warning_zh: str = ""


def sanitize_seed(
    raw: object,
    *,
    default: int = DEFAULT_SEED,
    min_seed: int = 0,
    max_seed: int = MAX_SEED,
) -> SeedValidationOutcome:
    """Validate an integer random seed without raising unhandled ``ValueError``."""
    if isinstance(raw, bool) or raw is None:
        return SeedValidationOutcome(
            value=default,
            valid=False,
            warning_en=f"Invalid seed {raw!r}; reverted to default {default}.",
            warning_zh=f"随机种子 {raw!r} 无效，已恢复默认值 {default}。",
        )

    parsed: int | None = None
    if isinstance(raw, int):
        parsed = raw
    elif isinstance(raw, str):
        text = raw.strip()
        if text and (text.isdigit() or (text[0] in "+-" and text[1:].isdigit())):
            parsed = int(text)

    if parsed is None:
        return SeedValidationOutcome(
            value=default,
            valid=False,
            warning_en=f"Seed must be an integer in [{min_seed}, {max_seed}] (got {raw!r}); using {default}.",
            warning_zh=f"随机种子必须为 [{min_seed}, {max_seed}] 内的整数（当前为 {raw!r}），已使用默认值 {default}。",
        )

    if parsed < min_seed or parsed > max_seed:
        return SeedValidationOutcome(
            value=default,
            valid=False,
            warning_en=f"Seed {parsed} is outside [{min_seed}, {max_seed}]; reverted to default {default}.",
            warning_zh=f"随机种子 {parsed} 超出范围 [{min_seed}, {max_seed}]，已恢复默认值 {default}。",
        )

    return SeedValidationOutcome(value=parsed, valid=True)


def _extract_query_value(query_params: Mapping[str, Any] | None, name: str) -> tuple[bool, Any]:
    if not query_params or name not in query_params:
        return False, None
    val = query_params[name]
    if isinstance(val, (list, tuple)):
        if not val:
            return False, None
        val = val[0]
    if val is None or (isinstance(val, str) and not val.strip()):
        return False, None
    return True, val


def _coerce_numeric(
    raw: object,
    *,
    as_int: bool,
    min_value: float | None = None,
    max_value: float | None = None,
) -> tuple[bool, int | float | None]:
    if isinstance(raw, bool) or raw is None:
        return False, None
    try:
        if as_int:
            if isinstance(raw, str):
                text = raw.strip()
                if not (text and (text.isdigit() or (text[0] in "+-" and text[1:].isdigit()))):
                    return False, None
                num: int | float = int(text)
            elif isinstance(raw, int):
                num = raw
            else:
                return False, None
        else:
            num = float(raw)  # type: ignore[arg-type]
            if not math.isfinite(num):
                return False, None
    except (TypeError, ValueError):
        return False, None

    if min_value is not None and num < min_value:
        return False, None
    if max_value is not None and num > max_value:
        return False, None
    return True, num


def restore_param(
    session_state: MutableMapping[str, Any],
    namespace: str,
    param: str,
    default: Any,
    *,
    query_params: Mapping[str, Any] | None = None,
    query_name: str | None = None,
    parser: Callable[[Any], Any] | None = None,
    min_value: float | None = None,
    max_value: float | None = None,
    choices: tuple[Any, ...] | None = None,
) -> tuple[Any, str, str | None]:
    """Resolve parameter value with precedence ``share-link > saved > default``."""
    s_key = saved_key(namespace, param)
    w_key = widget_key(namespace, param)
    q_key = query_name or param
    warning: str | None = None

    def _validate(raw: Any) -> tuple[bool, Any]:
        if parser is not None:
            try:
                parsed = parser(raw)
            except (TypeError, ValueError):
                return False, None
            if choices is not None and parsed not in choices:
                return False, None
            if isinstance(parsed, (int, float)) and not isinstance(parsed, bool):
                if not math.isfinite(float(parsed)):
                    return False, None
                if min_value is not None and parsed < min_value:
                    return False, None
                if max_value is not None and parsed > max_value:
                    return False, None
            return True, parsed

        if choices is not None:
            if raw in choices:
                return True, raw
            return False, None

        if isinstance(default, bool):
            if isinstance(raw, bool):
                return True, raw
            if isinstance(raw, str):
                low = raw.strip().lower()
                if low in {"1", "true", "yes", "on"}:
                    return True, True
                if low in {"0", "false", "no", "off"}:
                    return True, False
            return False, None

        if isinstance(default, int):
            return _coerce_numeric(raw, as_int=True, min_value=min_value, max_value=max_value)

        if isinstance(default, float):
            return _coerce_numeric(raw, as_int=False, min_value=min_value, max_value=max_value)

        if isinstance(default, str):
            return (True, str(raw)) if raw is not None else (False, None)

        return True, raw

    has_q, raw_q = _extract_query_value(query_params, q_key)
    if has_q:
        ok, val = _validate(raw_q)
        if ok:
            session_state[s_key] = val
            session_state[w_key] = val
            return val, "share-link", None
        warning = f"Ignored invalid URL parameter {q_key}={raw_q!r}."

    if s_key in session_state:
        ok, val = _validate(session_state[s_key])
        if ok:
            if w_key not in session_state:
                session_state[w_key] = val
            return val, "saved", warning

    session_state[s_key] = default
    if w_key not in session_state:
        session_state[w_key] = default
    return default, "default", warning


def make_sync_callback(
    session_state: MutableMapping[str, Any],
    namespace: str,
    param: str,
) -> Callable[[], None]:
    """Create an ``on_change`` callback copying ephemeral widget state to ``saved_key``."""
    s_key = saved_key(namespace, param)
    w_key = widget_key(namespace, param)

    def _sync() -> None:
        if w_key in session_state:
            session_state[s_key] = session_state[w_key]

    return _sync


def get_persisted_lang(
    session_state: MutableMapping[str, Any],
    *,
    query_params: Mapping[str, Any] | None = None,
    default: str = "en",
) -> str:
    """Retrieve shared language preference (``'en'`` or ``'zh'``) across pages."""
    has_q, raw_q = _extract_query_value(query_params, "lang")
    if has_q:
        low = str(raw_q).strip().lower()
        if low in {"zh", "cn", "chinese", "中文"}:
            session_state[LANG_STATE_KEY] = "zh"
            return "zh"
        if low in {"en", "english"}:
            session_state[LANG_STATE_KEY] = "en"
            return "en"

    saved = session_state.get(LANG_STATE_KEY)
    if isinstance(saved, str):
        low = saved.strip().lower()
        if low in {"zh", "cn", "chinese", "中文"}:
            return "zh"
        if low in {"en", "english"}:
            return "en"

    norm_default = "zh" if default.strip().lower() in {"zh", "cn", "chinese", "中文"} else "en"
    session_state[LANG_STATE_KEY] = norm_default
    return norm_default


def set_persisted_lang(session_state: MutableMapping[str, Any], lang: str) -> str:
    """Persist shared language preference (``'en'`` or ``'zh'``) in session state."""
    code = "zh" if lang.strip().lower() in {"zh", "cn", "chinese", "中文"} else "en"
    session_state[LANG_STATE_KEY] = code
    return code


# --- Whole-page snapshot persistence (Item 5, all 40 labs) ---

_SNAPSHOT_PREFIX = "flab::saved::"
_EXCLUDED_KEYS = {"feedback", "flab::feedback_preview"}
_BUTTON_KEY_PREFIXES = ("preset_", "btn_", "button_", "FormSubmitter:")


def _snapshot_key(namespace: str) -> str:
    return f"{_SNAPSHOT_PREFIX}{namespace}::__snapshot__"


def restore_page_state(session_state: MutableMapping[str, Any], namespace: str) -> dict[str, Any]:
    """Re-seed GC-cleared widget keys from the long-term snapshot.

    Returns the pre-run session values so :func:`snapshot_page_state` can
    tell which keys this page created or changed. Language preference
    (``flab::lang``) seeds the page ``lang`` / ``lang_choice`` keys when
    Streamlit cleared them.
    """
    before = {k: _copy.deepcopy(v) for k, v in session_state.items()
              if not str(k).startswith(_SNAPSHOT_PREFIX)}
    saved = session_state.get(_snapshot_key(namespace))
    if isinstance(saved, Mapping):
        for key, value in saved.items():
            if key not in session_state:
                session_state[key] = _copy.deepcopy(value)
    lang = session_state.get(LANG_STATE_KEY)
    if lang in ("en", "zh"):
        if "lang" not in session_state:
            session_state["lang"] = lang
        if "lang_choice" not in session_state:
            session_state["lang_choice"] = "中文" if lang == "zh" else "English"
    return before


def snapshot_page_state(
    session_state: MutableMapping[str, Any],
    namespace: str,
    before: Mapping[str, Any],
) -> None:
    """Persist keys this page created/changed under a GC-immune saved key."""
    saved = dict(session_state.get(_snapshot_key(namespace)) or {})
    for key, value in session_state.items():
        key = str(key)
        if key.startswith(_SNAPSHOT_PREFIX) or key in _EXCLUDED_KEYS or key.startswith(_BUTTON_KEY_PREFIXES):
            continue
        if key not in before or before[key] != value:
            try:
                saved[key] = _copy.deepcopy(value)
            except Exception:
                continue
    session_state[_snapshot_key(namespace)] = saved
    # Sync shared language preference from whichever key the page uses.
    lang_val = session_state.get("lang")
    if lang_val in ("en", "zh"):
        session_state[LANG_STATE_KEY] = lang_val
    elif session_state.get("lang_choice") in ("English", "中文"):
        session_state[LANG_STATE_KEY] = (
            "zh" if session_state["lang_choice"] == "中文" else "en"
        )


def run_with_state_persistence(main_fn: Callable[[], Any], namespace: str) -> Any:
    """Run a lab ``main()`` with cross-page state restore + snapshot."""
    import streamlit as st

    before = restore_page_state(st.session_state, namespace)
    try:
        return main_fn()
    finally:
        snapshot_page_state(st.session_state, namespace, before)
