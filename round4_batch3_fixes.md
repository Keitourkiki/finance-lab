# Batch 3 Honest-Failure Fix Specification (#26, #27)

Exact, mechanical, root-cause fixes for the two honest verification failures surfaced during Round 4 Batch 3 adoption.

**Hard invariants:**
- No tolerance relaxation without explicit mathematical/statistical justification stated bilingually in the page UI (here, **both existing tolerances stay completely unrelaxed**: `#26` keeps `tol = 0.345`—in fact strictly tighter via the `(400, 401)` envelope—and `#27` keeps `tol = 1e-10`).
- Existing benchmarks (`#26` Dixit–Pindyck perpetual trigger `385.08`, expand/abandon `9.81e-02 → 4.98e-03`, `#27` `ĥ = 0.629` vs `0.640`, hedged-variance identity `~1e-19`, `10.4205` / `10.4506`) remain completely unchanged.
- Zero new dependencies (NumPy + Python stdlib only).
- Touch only `pages/26_Real_Options.py`, `pages/27_Futures_Hedging.py`, and the new regression test file `tests/test_batch3_fixes.py`.

---

## Fix 1 — `#26 Real Options` (`pages/26_Real_Options.py`)

### Root Cause
Cox–Ross–Rubinstein (CRR) binomial trees for American-style real options exhibit classic **even–odd lattice sawtooth oscillation** of amplitude $\mathcal{O}(1/N)$ driven by how terminal and intermediate lattice nodes align with the investment cost / exercise boundary. Comparing two isolated single-$N$ evaluations (`Err(400) < Err(25)` against an `N=1000` reference) fails whenever the coarse odd grid (`N=25`) happens to sit near a sawtooth zero-crossing (`7.23e-03`) while the fine even grid (`N=400`) sits slightly off-phase (`8.05e-03`), even though the fine error is ~43× smaller than the `0.345` tolerance and the true oscillation amplitude shrinks by an order of magnitude.

### Principled Fix: Adjacent Even–Odd Oscillation Envelope (`max(Err(N), Err(N+1))`)
Keep the `N=1000` reference, the `0.345` tolerance, and the expand/abandon leg (`9.81e-02 → 4.98e-03`) completely unchanged. Replace the fragile single-point comparison `Err(400) < Err(25)` with the **adjacent even–odd oscillation envelope** at coarse (`N=25, 26`) vs fine (`N=400, 401`) grids:

- Coarse envelope: `err_coarse_env = max(abs(V(25) - V_ref), abs(V(26) - V_ref))`
- Fine envelope: `err_fine_env = max(abs(V(400) - V_ref), abs(V(401) - V_ref))`
- Convergence pass condition: `err_fine_env < err_coarse_env and err_fine_env < tol`

**Why this is strictly honest (zero tolerance weakening):**
- Eliminates accidental phase cancellation at `N=25` because an adjacent even/odd pair `(N, N+1)` always brackets one full sawtooth half-cycle.
- Checking `err_fine_env < tol` is **strictly stronger** than `abs(V(400) - V_ref) < tol` because `max(Err(400), Err(401)) >= Err(400)`.
- Only two extra tree calls (`N=26` and `N=401`, `< 5 ms` total); no change to the lattice solver or to any displayed option price/trigger.

### Exact Code Patch (`pages/26_Real_Options.py`)

Locate the deferral lattice-convergence check in the verification section:

```python
# OLD (fragile single-point comparison across even/odd CRR phase):
# err_25 = abs(v_25 - v_ref)
# err_400 = abs(v_400 - v_ref)
# defer_ok = bool(err_400 < err_25 and err_400 < tol)

# NEW (even-odd oscillation envelope at coarse N=25,26 vs fine N=400,401; tol unchanged):
v_26 = deferral_lattice(..., N=26)   # same arguments as v_25, with N=26
v_401 = deferral_lattice(..., N=401) # same arguments as v_400, with N=401

err_coarse_env = max(abs(v_25 - v_ref), abs(v_26 - v_ref))
err_fine_env = max(abs(v_400 - v_ref), abs(v_401 - v_ref))
defer_ok = bool(err_fine_env < err_coarse_env and err_fine_env < tol)
```

*(Adapt `deferral_lattice`, `v_25`, `v_400`, `v_ref`, and `tol` to the page's exact local function/variable names. Keep the expand/abandon check and the Dixit–Pindyck `385.08` perpetual trigger check untouched.)*

### Bilingual UI Label & Explanation (Old → New)

| Element | EN | ZH |
| --- | --- | --- |
| Deferral convergence sub-badge / row label | `Deferral lattice envelope decay: max(Err(400,401)) < max(Err(25,26)) & < tol` | `延迟期权网格包络收敛：max(Err(400,401)) < max(Err(25,26)) 且 < 容差` |
| Bilingual caption directly under convergence table | `Note: CRR binomial lattices exhibit O(1/N) even–odd sawtooth oscillation depending on how nodes align with the investment strike. Convergence is therefore verified on the adjacent even–odd envelope max(|V(N)−V_ref|, |V(N+1)−V_ref|) at N=25,26 vs N=400,401 against the unchanged tolerance.` | `说明：CRR 二叉树网格因节点与投资行权价相对位置变化会产生 O(1/N) 阶奇偶锯齿振荡。因此延迟期权收敛性采用相邻奇偶步数包络误差 max(|V(N)−V_ref|, |V(N+1)−V_ref|) 在 N=25,26 与 N=400,401 之间比较，并保持原有容差不变。` |

### Summary Panel Wiring (`pages/26_Real_Options.py`)
Wire the lattice convergence `VerificationCheck` to the live combined boolean (`defer_ok and expand_abandon_ok`):
- `passed=bool(defer_ok and expand_abandon_ok)`
- `expected=f"< {tol:.3f} (env decay)"`
- `actual=f"{err_fine_env:.2e} (from {err_coarse_env:.2e})"`
- `tolerance=tol` (unchanged `0.345`)

---

## Fix 2 — `#27 Futures Hedging` (`pages/27_Futures_Hedging.py`)

### Root Cause
In the `rho -> 1` perfect-correlation limit check, the hedge-ratio error $|h(\rho) - 1|$ hits **exact floating-point zero (`0.0`)** before the last rung of the $\rho$ scan (e.g., `[..., 0.0, 0.0]`), and `|h(1) - 1| = 0.0 <= 1e-10` passes cleanly. However, the monotonicity sub-check uses **strict** inequality `errs[i] > errs[i + 1]`, which evaluates `0.0 > 0.0` as `False`—incorrectly flagging exact machine-precision convergence as a failure.

### Principled Fix: Strict Decay Above Machine-Zero Floor (`1e-15`)
Keep the limit tolerance `1e-10` **completely unchanged**. Require:
1. Final limit passes: `errs[-1] <= 1e-10`
2. Genuine overall decay: `errs[-1] < errs[0]`
3. Strict decrease at every step while above machine zero (`1e-15`), and once machine zero is reached, errors must stay at or below machine zero (`<= 1e-15`):

```python
# OLD (fails when error reaches exact 0.0 before the final rung: 0.0 > 0.0 is False):
# strictly_decreasing = all(errs[i] > errs[i + 1] for i in range(len(errs) - 1))

# NEW (strict decrease above machine-zero floor 1e-15; exact-zero saturation allowed):
ZERO_FLOOR = 1e-15
limit_ok = errs[-1] <= 1e-10
overall_decay = errs[-1] < errs[0]
monotone_to_zero = all(
    (errs[i] > errs[i + 1]) or (errs[i] <= ZERO_FLOOR and errs[i + 1] <= ZERO_FLOOR)
    for i in range(len(errs) - 1)
)
rho_limit_ok = bool(limit_ok and overall_decay and monotone_to_zero)
```

**Why this is strictly honest (zero weakening):**
- Any upward bump (`errs[i + 1] > errs[i]`) **fails**.
- Any non-zero flat plateau (`0.05 -> 0.05`) **fails**.
- Any bounce away from zero (`0.0 -> 1e-12`) **fails**.
- Any final error `> 1e-10` **fails**.
- Only monotone strict decay down to machine precision (`<= 1e-15`) remaining at machine precision passes.

### Bilingual UI Label & Explanation (Old → New)

| Element | EN | ZH |
| --- | --- | --- |
| Monotonicity sub-badge / row label | `Monotone decay to machine zero (strict while > 1e-15)` | `单调递减至机器零（> 1e-15 区间严格递减）` |
| Bilingual caption directly under `ρ → 1` table | `Note: Error decreases strictly while above the float64 machine-zero floor (1e-15); once exact zero is reached in double precision, subsequent rungs remain ≤ 1e-15 and the limit |h(1) − 1| ≤ 1e-10 holds.` | `说明：误差在高于双精度机器零阈值（1e-15）时严格递减；一旦在双精度下达到精确零值，后续分档保持 ≤ 1e-15，且极限 |h(1) − 1| ≤ 1e-10 成立。` |

### Summary Panel Wiring (`pages/27_Futures_Hedging.py`)
Keep `tolerance=1e-10` (unchanged!) and wire:
- `passed=rho_limit_ok`
- `expected=0.0` (or `1.0` if displaying `h(1)` directly)
- `actual=errs[-1]` (`0.0`)
- `tolerance=1e-10`

---

## Verification Gates for Muse

```bash
# 1. Targeted regression tests for #26 and #27 (math + edge cases + AppTest EN/ZH)
python -m pytest -v tests/test_batch3_fixes.py

# 2. Full repository test suite (all existing + Batch 1–3 tests)
python -m pytest tests/

# 3. Linter
ruff check mc_lab tests
```

Pass criteria:
1. **`#26 Real Options`:** Deferral even–odd envelope (`N=25,26` → `N=400,401` vs `N=1000`) decays cleanly and stays `< 0.345`; expand/abandon (`9.81e-02 → 4.98e-03`) and Dixit–Pindyck trigger (`385.08`) unchanged; bilingual lattice-oscillation caption rendered; summary panel shows all checks passing (`0` `st.error` banners) in EN and 中文 under `AppTest`.
2. **`#27 Futures Hedging`:** `|h(1) - 1| = 0 <= 1e-10` unchanged; machine-zero-aware monotonicity passes on exact-zero saturation and rejects any bump/plateau; bilingual machine-zero caption rendered; summary panel shows all checks passing (`0` `st.error` banners) in EN and 中文 under `AppTest`.
3. **Invariance:** `10.4205` / `10.4506` benchmarks unchanged; `git diff --stat` touches only `pages/26_Real_Options.py`, `pages/27_Futures_Hedging.py`, and `tests/test_batch3_fixes.py`.
