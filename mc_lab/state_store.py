"""Cross-page state persistence, URL restore precedence, and seed validation.

Review Round 2 (8b0d60e) hardened state store (R3 + R5):
- Long-term session keys (``flab::saved::<ns>::<param>``) are strictly
  separate from ephemeral Streamlit widget keys (``flab::w::<ns>::<param>``).
- Enforces deterministic restore precedence without clobbering live user edits:
  ``unapplied share-link (query_params) > live widget edit > saved > default``.
- Provides ``persist_param`` / ``persist_allowlisted`` for explicit post-render
  copy in addition to ``on_change`` callbacks (preventing ``spot=123 -> 100``
  resets on revisit or language toggle under Streamlit 1.50+).
- Shares one canonical language key (``flab::lang``) across Home and all 40 labs
  so ``Home (中文) -> #01`` opens ``#01`` in 中文.
- Strict ASCII integer parsing in ``sanitize_seed`` and ``_coerce_numeric`` so
  Unicode superscripts (``"²"``, ``"1²"``), Arabic-Indic digits (``"٢"``),
  ``NaN``, ``Inf``, and ``-1`` never raise unhandled ``ValueError``.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Callable, Iterable, Mapping, MutableMapping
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


def _applied_query_key(namespace: str, param: str) -> str:
    return f"flab::q_applied::{namespace}::{param}"


def parse_strict_ascii_int(raw: object) -> tuple[bool, int | None]:
    """Parse an integer strictly from ``int`` or ASCII base-10 string.

    Explicitly rejects booleans, floats, and Unicode non-ASCII digits such as
    superscript ``"²"`` (where ``str.isdigit()`` is ``True`` but ``int()``
    raises ``ValueError``).
    """
    if isinstance(raw, bool) or raw is None:
        return False, None
    if isinstance(raw, int):
        return True, int(raw)
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return False, None
        digits = text[1:] if text[0] in "+-" else text
        if digits and digits.isascii() and digits.isdigit():
            try:
                return True, int(text, 10)
            except ValueError:
                return False, None
    return False, None


def validate_finite_float(
    raw: object,
    *,
    min_value: float | None = None,
    max_value: float | None = None,
    inclusive_min: bool = True,
    inclusive_max: bool = True,
) -> tuple[bool, float | None]:
    """Parse and validate a finite float, rejecting ``NaN``, ``±inf``, and bools."""
    if isinstance(raw, bool) or raw is None:
        return False, None
    try:
        num = float(raw)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return False, None
    if not math.isfinite(num):
        return False, None
    if min_value is not None:
        if (num < min_value) if inclusive_min else (num <= min_value):
            return False, None
    if max_value is not None:
        if (num > max_value) if inclusive_max else (num >= max_value):
            return False, None
    return True, num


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
    """Validate an integer random seed without raising unhandled ``ValueError``.

    Safe against ``None``, booleans, floats, ``NaN``, negative integers
    (``-1``), out-of-range ints, and Unicode superscripts (``"²"``, ``"1²"``).
    """
    ok, parsed = parse_strict_ascii_int(raw)
    if not ok or parsed is None:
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
    if as_int:
        ok, num_i = parse_strict_ascii_int(raw)
        if not ok or num_i is None:
            return False, None
        if min_value is not None and num_i < min_value:
            return False, None
        if max_value is not None and num_i > max_value:
            return False, None
        return True, num_i
    return validate_finite_float(raw, min_value=min_value, max_value=max_value)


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
    force_query: bool = False,
) -> tuple[Any, str, str | None]:
    """Resolve parameter value with safe precedence and live-edit preservation.

    Precedence:
    1. ``share-link`` (``query_params``) when newly present or changed (or
       ``force_query=True``) — tracked via ``_applied_query_key`` so a stale URL
       query does not overwrite subsequent interactive user edits.
    2. Live widget edit in ``widget_key`` (when different from ``saved_key``),
       immediately mirrored into ``saved_key``.
    3. ``saved`` value in ``saved_key`` (survives Streamlit page-switch GC of
       ephemeral widget keys), re-seeding ``widget_key`` when absent.
    4. ``default`` fallback.
    """
    s_key = saved_key(namespace, param)
    w_key = widget_key(namespace, param)
    q_key = query_name or param
    aq_key = _applied_query_key(namespace, param)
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
            return (True, raw) if raw in choices else (False, None)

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

    # 1. Share-link query parameter (only re-apply if unseen/changed or forced)
    has_q, raw_q = _extract_query_value(query_params, q_key)
    if has_q:
        raw_q_token = str(raw_q)
        if force_query or session_state.get(aq_key) != raw_q_token:
            ok, val = _validate(raw_q)
            if ok:
                session_state[s_key] = val
                session_state[w_key] = val
                session_state[aq_key] = raw_q_token
                return val, "share-link", None
            warning = f"Ignored invalid URL parameter {q_key}={raw_q!r}."

    # 2. Live widget edit already present in session_state (sync into saved_key)
    if w_key in session_state:
        ok, val = _validate(session_state[w_key])
        if ok:
            if s_key in session_state and session_state[s_key] == val:
                return val, "saved", warning
            session_state[s_key] = val
            return val, "widget", warning

    # 3. Long-term saved value (survives Streamlit page navigation GC)
    if s_key in session_state:
        ok, val = _validate(session_state[s_key])
        if ok:
            session_state[w_key] = val
            return val, "saved", warning

    # 4. Canonical default
    session_state[s_key] = default
    session_state[w_key] = default
    return default, "default", warning


def persist_param(
    session_state: MutableMapping[str, Any],
    namespace: str,
    param: str,
    value: Any,
) -> Any:
    """Explicitly mirror a rendered widget's value into its long-term ``saved_key``."""
    session_state[saved_key(namespace, param)] = value
    return value


def persist_allowlisted(
    session_state: MutableMapping[str, Any],
    namespace: str,
    params: Iterable[str],
) -> dict[str, Any]:
    """Copy every allowlisted widget currently in ``session_state`` into ``saved_key``."""
    copied: dict[str, Any] = {}
    for param in params:
        w_key = widget_key(namespace, param)
        if w_key in session_state:
            val = session_state[w_key]
            session_state[saved_key(namespace, param)] = val
            copied[param] = val
    return copied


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


def _lang_code(raw: object) -> str | None:
    """Normalize a language value (code or label) to ``'en'``/``'zh'``/``None``."""
    if not isinstance(raw, str):
        return None
    low = raw.strip().lower()
    if low in {"zh", "cn", "chinese", "中文"}:
        return "zh"
    if low in {"en", "english"}:
        return "en"
    return None


def _canonical_lang(
    session_state: MutableMapping[str, Any],
    *,
    query_params: Mapping[str, Any] | None = None,
) -> str | None:
    """Return the canonical ``flab::lang`` code, or ``None`` if never set.

    A ``?lang=`` share-link value is applied only once per distinct token
    (tracked under ``flab::q_applied::lang``) so a static address-bar query
    cannot overwrite a later interactive language toggle.
    """
    has_q, raw_q = _extract_query_value(query_params, "lang")
    if has_q:
        token = str(raw_q)
        if session_state.get("flab::q_applied::lang") != token:
            code = _lang_code(raw_q)
            if code is not None:
                session_state["flab::q_applied::lang"] = token
                session_state[LANG_STATE_KEY] = code
                return code
    return _lang_code(session_state.get(LANG_STATE_KEY))


def get_persisted_lang(
    session_state: MutableMapping[str, Any],
    *,
    query_params: Mapping[str, Any] | None = None,
    default: str = "en",
) -> str:
    """Retrieve shared language preference (``'en'`` or ``'zh'``) across pages."""
    code = _canonical_lang(session_state, query_params=query_params)
    if code is not None:
        return code
    norm_default = _lang_code(default) or "en"
    session_state[LANG_STATE_KEY] = norm_default
    return norm_default


def set_persisted_lang(session_state: MutableMapping[str, Any], lang: str) -> str:
    """Persist shared language preference (``'en'`` or ``'zh'``) in session state."""
    code = _lang_code(lang) or "en"
    session_state[LANG_STATE_KEY] = code
    return code


def _seed_language_widgets(
    session_state: MutableMapping[str, Any],
    namespace: str,
    code: str,
    *,
    style_hint: object = None,
) -> str:
    """Seed both language widget representations from the canonical code.

    Pages use one of two widget shapes: ``key="lang"`` with ``en``/``zh``
    option codes, or ``key=widget_key(ns, "lang")`` whose options are either
    codes (``en``/``zh``, home also ``bilingual``) or labels
    (``English``/``中文``).  ``style_hint`` is the page's declared default for
    its language widget and selects the representation; without a hint an
    existing widget value's style is preserved, defaulting to labels.
    """
    w_key = widget_key(namespace, "lang")
    session_state["lang"] = code
    # Legacy alias used by lab01's language radio (key="lang_choice", labels).
    session_state["lang_choice"] = "中文" if code == "zh" else "English"
    hint = style_hint if style_hint is not None else session_state.get(w_key)
    if hint in ("en", "zh", "bilingual"):
        session_state[w_key] = code
    else:
        session_state[w_key] = "中文" if code == "zh" else "English"
    return w_key


def prepare_page_language(
    session_state: MutableMapping[str, Any],
    namespace: str,
    *,
    query_params: Mapping[str, Any] | None = None,
    default: str = "en",
    live_wins: bool = False,
    style_hint: object = None,
) -> tuple[str, str]:
    """Synchronize a page's language widget with canonical ``flab::lang``.

    Precedence: an unapplied ``?lang=`` share link, then -- only when
    ``live_wins`` (a rerun of the page that rendered last, i.e. the user just
    toggled the widget) -- the live widget value, then the canonical
    ``flab::lang`` (arrival from another page overwrites any stale widget
    value), then a live value if canonical was never set, then ``default``.
    ``default="bilingual"`` (home catalog) leaves ``flab::lang`` unset until
    the user picks ``en``/``zh`` and returns ``"bilingual"``.
    """
    w_key = widget_key(namespace, "lang")
    canonical = _canonical_lang(session_state, query_params=query_params)
    _live_codes = [
        c
        for c in (
            _lang_code(session_state.get(w_key)),
            _lang_code(session_state.get("lang")),
            _lang_code(session_state.get("lang_choice")),
        )
        if c is not None
    ]
    # All representations are seeded identically; after a user toggle exactly
    # one representation differs from canonical -- that one is the live edit.
    _differing = [c for c in _live_codes if canonical is not None and c != canonical]
    live = _differing[0] if _differing else (_live_codes[0] if _live_codes else None)
    if live_wins and live is not None:
        code = set_persisted_lang(session_state, live)
    elif canonical is not None:
        code = canonical
    elif live is not None:
        code = set_persisted_lang(session_state, live)
    elif default == "bilingual":
        session_state[w_key] = "bilingual"
        return w_key, "bilingual"
    else:
        code = set_persisted_lang(session_state, default)
    _seed_language_widgets(session_state, namespace, code, style_hint=style_hint)
    return w_key, code


def sync_language_widget_state(
    session_state: MutableMapping[str, Any],
    namespace: str,
    *,
    query_params: Mapping[str, Any] | None = None,
    default: str = "en",
) -> tuple[str, str]:
    """Prepare a page's language widget key from the shared ``flab::lang`` key.

    Arrival semantics: the canonical language overwrites a stale widget
    value, so ``Home (中文) -> lab`` opens the lab in 中文.
    """
    return prepare_page_language(
        session_state, namespace, query_params=query_params, default=default
    )


# ---------------------------------------------------------------------------
# Generic per-page edit persistence (R5)
# ---------------------------------------------------------------------------

#: Session key recording which namespace rendered last.  Distinguishes a live
#: rerun of the same page (widget edits in session state win) from arrival
#: from another page (saved snapshot wins; foreign same-named keys from other
#: labs are dropped so page defaults/init apply instead of leaking across).
ACTIVE_NS_KEY = "flab::active_ns"

#: Allowlist entry meaning "seed nothing; the page's own init/default applies".
NO_DEFAULT = object()


def _allowlist_defaults(
    persisted_params: Mapping[str, Any] | Iterable[str] | None,
) -> dict[str, Any] | None:
    if persisted_params is None:
        return None
    if isinstance(persisted_params, Mapping):
        return dict(persisted_params)
    return {str(param): NO_DEFAULT for param in persisted_params}


def _matches_allowlist(key: str, defaults: Mapping[str, Any]) -> bool:
    for entry in defaults:
        if entry.endswith("*"):
            if key.startswith(entry[:-1]):
                return True
        elif key == entry:
            return True
    return False


def _deepcopy(value: Any) -> Any:
    try:
        return copy.deepcopy(value)
    except Exception:
        return value


def run_with_state_persistence(
    main: Callable[[], Any],
    namespace: str,
    persisted_params: Mapping[str, Any] | Iterable[str] | None = None,
    *,
    session_state: MutableMapping[str, Any] | None = None,
    query_params: Mapping[str, Any] | None = None,
) -> Any:
    """Run a page ``main()`` with dual-barrier cross-page edit persistence.

    ``persisted_params`` is the page's explicit allowlist: a mapping of
    session-state widget keys to their defaults (``NO_DEFAULT``/``None``-free
    sentinel for keys the page initializes itself; entries ending in ``*``
    match dynamic key prefixes such as ``smile_k_*``).  Language keys
    (``"lang"`` / ``widget_key(ns, "lang")``) may be listed to declare the
    widget's option style via their default; the value itself is carried by
    canonical ``flab::lang``, never by the snapshot.

    Pre-render (arrival only): allowlisted keys are restored from the saved
    snapshot ``flab::saved::<ns>::__snapshot__`` -- or seeded with their
    declared default / dropped so page init applies -- overwriting any
    same-named foreign keys left by other labs. On a language change, rebind
    the current values before rendering translated widgets. Live edits take
    precedence over the snapshot on all same-page reruns.

    Post-render: every allowlisted key present in session state is copied
    into the snapshot (surviving Streamlit's page-switch widget GC), and
    ``flab::w::<ns>::<param>`` keys are additionally mirrored to
    ``flab::saved::<ns>::<param>`` for :func:`restore_param` consumers.
    The live language widget value is folded back into ``flab::lang``
    (home's ``bilingual`` choice leaves the canonical lab language intact).

    With ``persisted_params=None`` (generic mode, e.g. lab01/lab25 callers
    that manage individual params via :func:`restore_param` /
    :func:`persist_param`), all non-bookkeeping session keys are snapshotted
    and restored on arrival, so an edit such as ``spot=123`` under
    ``widget_key("lab01", "spot")`` survives home -> lab -> home -> lab.
    """
    if session_state is None or query_params is None:
        import streamlit as st

        if session_state is None:
            session_state = st.session_state
        if query_params is None:
            try:
                query_params = st.query_params
            except Exception:
                query_params = None

    defaults = _allowlist_defaults(persisted_params)
    w_lang_key = widget_key(namespace, "lang")
    style_hint = None
    if defaults is not None:
        style_hint = defaults.get(w_lang_key, defaults.get("lang"))
        if style_hint is NO_DEFAULT:
            style_hint = None
    live_wins = session_state.get(ACTIVE_NS_KEY) == namespace
    previous_lang = session_state.get(LANG_STATE_KEY)
    _, current_lang = prepare_page_language(
        session_state,
        namespace,
        query_params=query_params,
        default="bilingual" if namespace == "home" else "en",
        live_wins=live_wins,
        style_hint=style_hint,
    )

    snapshot_key = saved_key(namespace, "__snapshot__")
    snapshot = session_state.get(snapshot_key)
    if not isinstance(snapshot, dict):
        snapshot = {}

    if live_wins and previous_lang != current_lang and defaults is not None:
        # Streamlit 1.50 treats a translated slider label as a new widget,
        # even with an explicit key. Copy the live value into session state
        # before registration so it survives the widget ID change.
        for key in snapshot:
            if key in session_state and _matches_allowlist(key, defaults):
                session_state[key] = _deepcopy(session_state[key])
    elif not live_wins:
        if defaults is None:
            for key, value in snapshot.items():
                if key not in ("lang", "lang_choice", w_lang_key) and not isinstance(
                    value, bool
                ):
                    session_state[key] = _deepcopy(value)
        else:
            for key in list(session_state.keys()):
                if key in ("lang", w_lang_key):
                    continue
                if _matches_allowlist(str(key), defaults) and key not in snapshot:
                    del session_state[key]
            for entry, default in defaults.items():
                if entry in ("lang", w_lang_key) or entry.endswith("*"):
                    continue
                if entry in snapshot:
                    session_state[entry] = _deepcopy(snapshot[entry])
                elif default is not NO_DEFAULT:
                    session_state[entry] = _deepcopy(default)
            for key, value in snapshot.items():
                if key not in ("lang", w_lang_key) and _matches_allowlist(
                    str(key), defaults
                ):
                    session_state[key] = _deepcopy(value)

    try:
        return main()
    finally:
        # Fold the live language choice back into the canonical key.
        live_lang = (
            _lang_code(session_state.get(w_lang_key))
            or _lang_code(session_state.get("lang"))
            or _lang_code(session_state.get("lang_choice"))
        )
        if live_lang is not None:
            set_persisted_lang(session_state, live_lang)
        if defaults is None:
            keys = [
                str(key)
                for key in session_state.keys()
                if not str(key).startswith(("flab::saved::", "flab::q_applied::"))
                and key
                not in (ACTIVE_NS_KEY, LANG_STATE_KEY, "lang", "lang_choice", w_lang_key)
                # Button widget keys are read-only in session state; restoring
                # one crashes the next render.  Buttons are bool-valued and
                # lab01's are preset_*; toggles are sacrificed in generic
                # mode only (allowlisted pages persist them explicitly).
                and not isinstance(session_state[key], bool)
                and not str(key).startswith("preset_")
                and not (
                    str(key).startswith("flab::w::")
                    and not str(key).startswith(f"flab::w::{namespace}::")
                )
            ]
        else:
            keys = [
                str(key)
                for key in session_state.keys()
                if key not in ("lang", w_lang_key)
                and _matches_allowlist(str(key), defaults)
            ]
        new_snapshot = {key: _deepcopy(session_state[key]) for key in keys}
        session_state[snapshot_key] = new_snapshot
        w_prefix = f"flab::w::{namespace}::"
        for key, value in new_snapshot.items():
            if key.startswith(w_prefix):
                persist_param(session_state, namespace, key[len(w_prefix) :], value)
        session_state[ACTIVE_NS_KEY] = namespace
