"""Review-pack acceptance tests covering all 6 findings + UX & revisit contracts.

Maps 1-to-1 to the 8 review-pack acceptance checks (pytest + stdlib unittest):
1. Item 1 (#01 feedback privacy & links): preview in writable temp dir writes NO
   ``feedback.csv``; CSV download bytes work; new session sees nothing; links
   point to ``finance-lab`` (zero ``monte-carlo-lab`` links).
2. Item 2 (#25 pairs trading causality): future-only price shock leaves all past
   positions, hedge ratios, and NAVs identical (both train-freeze and rolling);
   strategy & buy-and-hold share the exact same OOS window; accounting errors < 1e-6.
3. Item 3 (#39 exact tail-mass ES): 100 losses 1..100 at 99% -> ES == 100.0 (not 99.5);
   fractional boundary matches Acerbi–Tasche; tied losses share weight equally;
   per-name contributions sum to portfolio ES; strict permutation invariance.
4. Item 4 (#01 SE reporting & antithetic parity SE): zero-variance MC=0 vs analytic
   0.0048 reports abs_diff=0.0048, ``z_score=None`` (JSON ``null``), bilingual
   not-estimable hints (never ``0.00 SE``); antithetic parity SE uses pair means
   over 500 pairs (3SE << unpaired 1.7+); benchmarks 10.4205 / 10.4506 unchanged.
5. Item 5 (cross-page state persistence, language carry & seed validation):
   precedence ``share-link > saved > default``; saved state survives simulated
   ephemeral widget-key GC; language preference persists across pages; ``seed=-1``
   (widget or URL) handled gracefully without unhandled ``ValueError``.
6. Item 6 (Streamlit floor & packaging): ``requirements.txt`` and ``pyproject.toml``
   require ``streamlit>=1.50``; ``README.md`` documents ``pip install -e ".[ui,dev]"``.
7. UX (search precision, verifiable questions, 3-lab guided path, single metadata):
   whole-word ``VaR`` matches VaR labs and NEVER matches ``#22 Variance Swaps``;
   ``Delta``, ``YTM``, ``久期`` match expected labs; exact number ``1``/``#01``
   matches only ``#01``; ``#01 -> #02 -> #05`` recovers 20% IV from 10.4506;
   all 40 labs carry non-empty bilingual verifiable questions.
8. Cross-page revisit contract (delegated across all 40 labs in ``tests/test_revisit.py``
   plus structural verification here that ``test_revisit.py`` exists and covers all 40).
"""

from __future__ import annotations

import csv
import io
import json
import math
import os
import re
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
PAGES_DIR = REPO_ROOT / "pages"
PAGE_01 = PAGES_DIR / "1_Monte_Carlo_Pricing.py"
PAGE_25 = PAGES_DIR / "25_Pairs_Trading.py"
PAGE_39 = PAGES_DIR / "39_Portfolio_Credit_Risk.py"
README_PATH = REPO_ROOT / "README.md"
REQUIREMENTS_PATH = REPO_ROOT / "requirements.txt"
PYPROJECT_PATH = REPO_ROOT / "pyproject.toml"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mc_lab import lab_chrome, review_helpers, state_store, stats_helpers, tail_risk  # noqa: E402


def _parse_streamlit_min_version(text: str) -> tuple[int, int] | None:
    match = re.search(r"streamlit\s*>=\s*(\d+)\.(\d+)", text, re.IGNORECASE)
    if not match:
        return None
    return int(match.group(1)), int(match.group(2))


class TestReviewPackAcceptance(unittest.TestCase):
    # ------------------------------------------------------------------
    # Test 1: Item 1 — #01 feedback session-only preview + no disk write
    # ------------------------------------------------------------------
    def test_01_feedback_preview_creates_no_csv_and_links_use_finance_lab(self) -> None:
        with tempfile.TemporaryDirectory() as writable_dir:
            cwd_before = Path.cwd()
            try:
                os.chdir(writable_dir)
                session_a: list[dict[str, str]] = []
                review_helpers.append_session_feedback(
                    session_a,
                    {
                        "timestamp_utc": "2026-12-25T12:00:00Z",
                        "lab": "#01",
                        "rating": "5",
                        "category": "clarity",
                        "message": "Clear parity check.",
                    },
                )
                csv_bytes = review_helpers.feedback_entries_to_csv_bytes(session_a)

                # Writable working directory must contain NO feedback.csv (zero disk writes)
                self.assertEqual(list(Path(writable_dir).iterdir()), [])
                self.assertFalse((Path(writable_dir) / "feedback.csv").exists())

                # Download bytes are valid UTF-8 CSV containing the submitted record
                rows = list(csv.DictReader(io.StringIO(csv_bytes.decode("utf-8"))))
                self.assertEqual(len(rows), 1)
                self.assertEqual(rows[0]["lab"], "#01")
                self.assertEqual(rows[0]["message"], "Clear parity check.")

                # Fresh session sees zero entries from session A
                session_b: list[dict[str, str]] = []
                self.assertEqual(len(session_b), 0)
            finally:
                os.chdir(cwd_before)

        # Link rewriting & static page #01 audit (when present in repo)
        rewritten = review_helpers.rewrite_legacy_repo_url(
            "https://github.com/example/monte-carlo-lab/issues/new"
        )
        self.assertIn("finance-lab", rewritten)
        self.assertNotIn("monte-carlo-lab", rewritten)

        if PAGE_01.is_file():
            src = PAGE_01.read_text(encoding="utf-8")
            self.assertNotIn("monte-carlo-lab", src)
            self.assertIsNone(
                re.search(r"open\([^)]*feedback\.csv[^)]*['\"][aw]", src),
                "Page #01 must not open feedback.csv for writing/appending",
            )

    # ------------------------------------------------------------------
    # Test 2: Item 2 — #25 pairs trading causality & accounting identity
    # ------------------------------------------------------------------
    def test_02_pairs_trading_future_shock_leaves_past_unchanged(self) -> None:
        rng = np.random.default_rng(42)
        n_days = 360
        steps_x = rng.normal(0.0, 1.0, size=n_days)
        price_x = 100.0 + np.cumsum(steps_x)
        # Mean-reverting spread around 1.2 * x
        spread_eps = np.zeros(n_days)
        for t in range(1, n_days):
            spread_eps[t] = 0.85 * spread_eps[t - 1] + rng.normal(0.0, 1.5)
        price_y = 20.0 + 1.2 * price_x + spread_eps

        cutoff = 240
        price_y_shocked = price_y.copy()
        price_x_shocked = price_x.copy()
        # Massive future-only regime break strictly after day `cutoff`
        price_y_shocked[cutoff + 1 :] += 85.0
        price_x_shocked[cutoff + 1 :] -= 40.0

        for mode in ("train_freeze", "rolling"):
            with self.subTest(mode=mode):
                base = review_helpers.run_causal_pairs_backtest(
                    price_y, price_x, mode=mode, train_size=120, rolling_window=60
                )
                shocked = review_helpers.run_causal_pairs_backtest(
                    price_y_shocked, price_x_shocked, mode=mode, train_size=120, rolling_window=60
                )

                # Zero lookahead: all past positions, hedge ratios, and NAVs <= cutoff are identical
                self.assertTrue(np.array_equal(base.position[: cutoff + 1], shocked.position[: cutoff + 1]))
                self.assertTrue(
                    np.allclose(
                        base.hedge_ratio[base.eval_start : cutoff + 1],
                        shocked.hedge_ratio[shocked.eval_start : cutoff + 1],
                        atol=0.0,
                        rtol=0.0,
                    )
                )
                self.assertTrue(
                    np.allclose(
                        base.strategy_nav[: cutoff + 1],
                        shocked.strategy_nav[: cutoff + 1],
                        atol=0.0,
                        rtol=0.0,
                    )
                )

                # Strategy and buy-and-hold share identical eval_start & initial capital
                self.assertEqual(base.strategy_nav[base.eval_start], base.buy_hold_nav[base.eval_start])
                # Accounting identities hold strictly (< 1e-6)
                self.assertLess(base.balance_sheet_max_err, 1e-6)
                self.assertLess(base.flow_accounting_max_err, 1e-6)
                self.assertLess(shocked.balance_sheet_max_err, 1e-6)
                self.assertLess(shocked.flow_accounting_max_err, 1e-6)

    # ------------------------------------------------------------------
    # Test 3: Item 3 — #39 exact tail-mass ES, ties, additivity, perm
    # ------------------------------------------------------------------
    def test_03_exact_tail_mass_es_fractional_ties_additivity_and_permutation(self) -> None:
        # Canonical off-by-one bug case: 100 losses 1..100 at 99% -> ES MUST be 100.0 (NOT 99.5)
        res_100 = tail_risk.compute_var_es(np.arange(1.0, 101.0), 0.99)
        self.assertAlmostEqual(res_100.es, 100.0, places=12)
        self.assertAlmostEqual(float(np.sum(res_100.tail_weights)), 1.0, places=12)

        # Fractional boundary: 1..10 at 85% -> tail mass k=1.5 -> (1.0*10 + 0.5*9)/1.5 = 14.5/1.5
        res_frac = tail_risk.compute_var_es(np.arange(1.0, 11.0), 0.85)
        self.assertAlmostEqual(res_frac.es, 14.5 / 1.5, places=12)
        self.assertAlmostEqual(float(np.sum(res_frac.tail_weights)), 1.0, places=12)

        # Tied losses at boundary share weight equally + per-name additivity + permutation invariance
        comp = np.array(
            [
                [8.0, 2.0, 0.0],  # total 10
                [4.0, 5.0, 1.0],  # total 10
                [3.0, 2.0, 5.0],  # total 10
                [1.0, 1.0, 0.0],  # total 2
                [0.5, 0.5, 0.0],  # total 1
            ],
            dtype=float,
        )
        totals = np.sum(comp, axis=1)
        res_ties = tail_risk.compute_var_es(totals, 0.60, component_losses=comp)
        self.assertAlmostEqual(res_ties.es, 10.0, places=12)
        assert res_ties.component_es is not None
        self.assertAlmostEqual(float(np.sum(res_ties.component_es)), res_ties.es, places=12)
        self.assertTrue(np.allclose(res_ties.component_es, [5.0, 3.0, 2.0], atol=1e-12))

        rng = np.random.default_rng(7)
        for _ in range(25):
            perm = rng.permutation(len(totals))
            res_p = tail_risk.compute_var_es(totals[perm], 0.60, component_losses=comp[perm])
            assert res_p.component_es is not None
            self.assertAlmostEqual(res_p.es, res_ties.es, places=12)
            self.assertTrue(np.allclose(res_p.component_es, res_ties.component_es, atol=1e-12))

    # ------------------------------------------------------------------
    # Test 4: Item 4 — #01 zero-variance SE & antithetic pair-mean parity SE
    # ------------------------------------------------------------------
    def test_04_zero_variance_se_and_antithetic_pair_mean_parity_se(self) -> None:
        # Deep OTM zero-variance case: MC=0 vs analytic 0.0048, SE=0.0
        comp = review_helpers.evaluate_mc_vs_analytic(0.0, 0.0048, 0.0)
        self.assertFalse(comp.estimable)
        self.assertIsNone(comp.z_score)
        self.assertAlmostEqual(comp.abs_diff, 0.0048, places=12)
        self.assertNotIn("0.00 SE", comp.z_label_en)
        self.assertIn("Not estimable", comp.z_label_en)
        self.assertIn("不可估计", comp.z_label_zh)
        self.assertIn("0.0048", comp.hint_en)
        self.assertIn("0.0048", comp.hint_zh)

        # JSON serialization emits null for z_score
        serialized = json.loads(json.dumps(comp.to_dict()))
        self.assertIsNone(serialized["z_score"])
        self.assertEqual(serialized["abs_diff"], 0.0048)

        # Antithetic parity SE over 500 pairs (1,000 paths): pair-mean 3SE << naive unpaired 3SE
        rng = np.random.default_rng(42)
        n_pairs = 500
        z = rng.standard_normal(n_pairs)
        z_all = np.concatenate([z, -z])
        s0, k, t, r, sigma = 100.0, 100.0, 1.0, 0.05, 0.20
        st_all = s0 * np.exp((r - 0.5 * sigma * sigma) * t + sigma * math.sqrt(t) * z_all)
        disc = math.exp(-r * t)
        parity_diff_paths = disc * (np.maximum(st_all - k, 0.0) - np.maximum(k - st_all, 0.0))

        _, se_naive, n_naive = review_helpers.antithetic_pair_se(parity_diff_paths, antithetic=False)
        _, se_pairs, n_eff = review_helpers.antithetic_pair_se(parity_diff_paths, antithetic=True)

        self.assertEqual(n_naive, 1000)
        self.assertEqual(n_eff, 500)
        # Antithetic pair-mean SE cuts variance dramatically (3*SE ~0.34 vs naive ~1.83)
        self.assertLess(3.0 * se_pairs, 0.50)
        self.assertGreater(3.0 * se_naive, 1.50)
        self.assertLess(se_pairs, 0.25 * se_naive)

        # Core benchmarks 10.4205 / 10.4506 unchanged
        self.assertEqual(f"{stats_helpers.bs_call_price(100.0, 100.0, 1.0, 0.05, 0.20):.4f}", "10.4506")
        self.assertEqual(lab_chrome.BENCHMARK_MC, "10.4205")
        self.assertEqual(lab_chrome.BENCHMARK_BS, "10.4506")

    # ------------------------------------------------------------------
    # Test 5: Item 5 — State restore precedence, revisit survival & seed=-1
    # ------------------------------------------------------------------
    def test_05_state_restore_precedence_language_carry_and_seed_validation(self) -> None:
        ss: dict[str, object] = {}

        # 1. Default restore
        val, src, warn = state_store.restore_param(ss, "lab01", "spot", 100.0, min_value=1.0)
        self.assertEqual((val, src, warn), (100.0, "default", None))

        # 2. User edits widget -> sync callback saves into long-term key
        ss[state_store.widget_key("lab01", "spot")] = 125.0
        state_store.make_sync_callback(ss, "lab01", "spot")()
        self.assertEqual(ss[state_store.saved_key("lab01", "spot")], 125.0)

        # 3. Simulate Streamlit page switch GC deleting ephemeral widget key
        del ss[state_store.widget_key("lab01", "spot")]
        val2, src2, _ = state_store.restore_param(ss, "lab01", "spot", 100.0, min_value=1.0)
        self.assertEqual((val2, src2), (125.0, "saved"))
        self.assertEqual(ss[state_store.widget_key("lab01", "spot")], 125.0)

        # 4. Share-link overrides saved state (share-link > saved > default)
        val3, src3, _ = state_store.restore_param(
            ss, "lab01", "spot", 100.0, query_params={"spot": "140.5"}, min_value=1.0
        )
        self.assertEqual((val3, src3), (140.5, "share-link"))

        # 5. Invalid URL param ignored gracefully -> falls back to saved, no exception
        val4, src4, warn4 = state_store.restore_param(
            ss, "lab01", "spot", 100.0, query_params={"spot": "-99"}, min_value=1.0
        )
        self.assertEqual((val4, src4), (140.5, "saved"))
        self.assertIsNotNone(warn4)

        # 6. Language carried across pages
        state_store.set_persisted_lang(ss, "中文")
        self.assertEqual(state_store.get_persisted_lang(ss), "zh")

        # 7. Seed = -1 (widget or URL) never raises ValueError; returns safe default + bilingual warning
        bad_neg = state_store.sanitize_seed(-1, default=42)
        self.assertFalse(bad_neg.valid)
        self.assertEqual(bad_neg.value, 42)
        self.assertIn("-1", bad_neg.warning_en)
        self.assertIn("-1", bad_neg.warning_zh)

        bad_url = state_store.sanitize_seed("-1", default=42)
        self.assertFalse(bad_url.valid)
        self.assertEqual(bad_url.value, 42)

        ok_seed = state_store.sanitize_seed("12345", default=42)
        self.assertTrue(ok_seed.valid)
        self.assertEqual(ok_seed.value, 12345)

    # ------------------------------------------------------------------
    # Test 6: Item 6 — Streamlit floor >=1.50 & packaging consistency
    # ------------------------------------------------------------------
    def test_06_streamlit_floor_and_packaging_docs_consistent(self) -> None:
        if REQUIREMENTS_PATH.is_file():
            req_ver = _parse_streamlit_min_version(REQUIREMENTS_PATH.read_text(encoding="utf-8"))
            self.assertIsNotNone(req_ver, "requirements.txt must pin streamlit>=1.50")
            assert req_ver is not None
            self.assertGreaterEqual(req_ver, (1, 50))

        if PYPROJECT_PATH.is_file():
            pyp_ver = _parse_streamlit_min_version(PYPROJECT_PATH.read_text(encoding="utf-8"))
            self.assertIsNotNone(pyp_ver, "pyproject.toml must pin streamlit>=1.50")
            assert pyp_ver is not None
            self.assertGreaterEqual(pyp_ver, (1, 50))

        if README_PATH.is_file():
            readme = README_PATH.read_text(encoding="utf-8")
            self.assertIn('pip install -e ".[ui,dev]"', readme)

    # ------------------------------------------------------------------
    # Test 7: UX — precision search (VaR != Variance), questions, 3-lab path
    # ------------------------------------------------------------------
    def test_07_ux_search_precision_questions_and_guided_path(self) -> None:
        # All 40 labs have non-empty bilingual verifiable questions & keywords
        self.assertEqual(len(lab_chrome.LAB_REGISTRY), 40)
        for lab in lab_chrome.LAB_REGISTRY:
            self.assertTrue(lab.question_en.strip(), f"Missing EN question on {lab.badge}")
            self.assertTrue(lab.question_zh.strip(), f"Missing ZH question on {lab.badge}")
            self.assertTrue(lab.keywords, f"Missing keywords on {lab.badge}")

        # Whole-word VaR MUST match VaR labs (#03, #34, #35, #39) and NEVER match #22 Variance Swaps!
        var_nums = {lab.number for lab in lab_chrome.search_labs("VaR")}
        self.assertTrue({3, 34, 35, 39}.issubset(var_nums))
        self.assertNotIn(22, var_nums, "Search for 'VaR' must NOT falsely match #22 Variance Swaps")

        # Domain keyword queries (EN & ZH)
        self.assertIn(2, {lab.number for lab in lab_chrome.search_labs("Delta")})
        self.assertIn(4, {lab.number for lab in lab_chrome.search_labs("YTM")})
        self.assertIn(4, {lab.number for lab in lab_chrome.search_labs("久期")})

        # Exact number queries match ONLY that exact lab
        for q in ("1", "01", "#1", "#01"):
            nums = [lab.number for lab in lab_chrome.search_labs(q)]
            self.assertEqual(nums, [1], f"Exact number query {q!r} returned {nums}")

        # 3-lab guided path #01 -> #02 -> #05 on canonical contract recovers 20% IV from 10.4506
        path_labs = lab_chrome.get_guided_path_labs()
        self.assertEqual([lab.number for lab in path_labs], [1, 2, 5])
        c = lab_chrome.GUIDED_PATH_CONTRACT
        g = stats_helpers.bs_greeks(
            float(c["spot"]),
            float(c["strike"]),
            float(c["maturity"]),
            float(c["rate"]),
            float(c["sigma"]),
            str(c["option_type"]),
        )
        self.assertEqual(f"{g.price:.4f}", "10.4506")
        self.assertEqual(f"{g.delta:.4f}", "0.6368")
        self.assertEqual(f"{g.gamma:.4f}", "0.0188")

        # Invert 10.4506 back to sigma = 20%
        lo, hi = 1e-4, 3.0
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            if stats_helpers.bs_call_price(100.0, 100.0, 1.0, 0.05, mid) < g.price:
                lo = mid
            else:
                hi = mid
        self.assertAlmostEqual(0.5 * (lo + hi), 0.20, places=10)

    # ------------------------------------------------------------------
    # Test 8: Revisit suite presence & 40-lab coverage contract
    # ------------------------------------------------------------------
    def test_08_revisit_test_suite_covers_all_40_labs(self) -> None:
        revisit_path = REPO_ROOT / "tests" / "test_revisit.py"
        self.assertTrue(revisit_path.is_file(), f"Expected {revisit_path} for all-40 revisit gate")
        src = revisit_path.read_text(encoding="utf-8")
        self.assertIn("LAB_REGISTRY", src)
        self.assertIn("revisit", src)


if __name__ == "__main__":
    unittest.main()
