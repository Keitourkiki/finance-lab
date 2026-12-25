"""Verification suite for Finance Lab Lab #01 (merged from Monte Carlo Lab).

Reproduces all published benchmark numbers and validates new features:
  A. Endpoint (one-step) sampling — app default (Call, sigma=20%)
  B. Full 252-step day-by-day GBM paths — classic textbook cross-check
  C. Volatility check (Call, sigma=40%)
  D. European Put + Put-Call Parity identity check
  E. Antithetic Variates variance reduction check (same 100k path budget)
  F. Implied Volatility round-trip recovery check

Run:
  python verify.py
"""

from __future__ import annotations

from math import exp, sqrt

from mc_lab.pricing import (
    black_scholes_call,
    black_scholes_put,
    implied_volatility,
    price_option,
    simulate_paths_full,
    simulate_terminal,
)

S0, K, T, R, SIGMA = 100.0, 100.0, 1.0, 0.05, 0.20
N_PATHS, SEED = 100_000, 42


def summarize(label: str, payoffs, bs_price: float) -> tuple[float, float]:
    discount = exp(-R * T)
    mc = discount * float(payoffs.mean())
    se = discount * float(payoffs.std(ddof=1)) / sqrt(len(payoffs))
    err_se = abs(mc - bs_price) / se
    print(f"{label}")
    print(f"  Monte Carlo price : {mc:.4f}  (SE {se:.4f})")
    print(f"  Black-Scholes     : {bs_price:.4f}")
    print(f"  Gap               : {abs(mc - bs_price):.4f}  = {err_se:.2f} standard errors")
    print(f"  95% CI            : [{mc - 1.96 * se:.4f}, {mc + 1.96 * se:.4f}]")
    return mc, se


def main() -> None:
    bs_price, delta, vega = black_scholes_call(S0, K, T, R, SIGMA)
    print("Finance Lab #01 verification")
    print(
        f"Params: S0={S0:g} K={K:g} T={T:g} r={R:.0%} sigma={SIGMA:.0%} "
        f"paths={N_PATHS:,} seed={SEED}"
    )
    print(f"Black-Scholes Call: price={bs_price:.4f} delta={delta:.4f} vega={vega:.4f}\n")

    # A. Endpoint sampling (published baseline)
    _, payoffs_a = simulate_terminal(S0, K, T, R, SIGMA, N_PATHS, SEED)
    mc_a, se_a = summarize("A. Endpoint (one-step) sampling — app default", payoffs_a, bs_price)

    # B. Full 252-step paths (published baseline)
    _, payoffs_b = simulate_paths_full(S0, K, T, R, SIGMA, N_PATHS, 252, SEED)
    mc_b, _ = summarize("\nB. Full 252-step GBM paths — classic method", payoffs_b, bs_price)

    # C. Volatility check sigma=40% (published baseline)
    bs40, _, _ = black_scholes_call(S0, K, T, R, 0.40)
    _, payoffs40 = simulate_terminal(S0, K, T, R, 0.40, N_PATHS, SEED)
    mc40 = exp(-R * T) * float(payoffs40.mean())
    print("\nC. Volatility check (sigma=40%, endpoint method)")
    print(f"  Monte Carlo price : {mc40:.4f}")
    print(f"  Black-Scholes     : {bs40:.4f}")

    # D. European Put + Put-Call Parity
    bs_put, put_delta, _ = black_scholes_put(S0, K, T, R, SIGMA)
    res_put = price_option(S0, K, T, R, SIGMA, N_PATHS, SEED, option_type="put")
    bs_parity_gap = abs((bs_price - bs_put) - (S0 - K * exp(-R * T)))
    print("\nD. European Put & Put-Call Parity (endpoint method)")
    print(f"  Put MC price      : {res_put['mc_price']:.4f}  (SE {res_put['mc_se']:.4f})")
    print(f"  Put Black-Scholes : {bs_put:.4f}  (delta={put_delta:.4f})")
    print(f"  BS parity gap     : {bs_parity_gap:.2e}")
    print(f"  MC parity gap     : {res_put['parity_mc_gap']:.4f}")

    # E. Antithetic Variates variance reduction
    res_av = price_option(
        S0, K, T, R, SIGMA, N_PATHS, SEED, option_type="call", antithetic=True
    )
    print("\nE. Antithetic Variates (100,000 total path evaluations)")
    print(f"  Antithetic MC     : {res_av['mc_price']:.4f}  (SE {res_av['mc_se']:.4f})")
    print(f"  Standard MC SE    : {se_a:.4f}")
    print(f"  Variance reduction: {res_av['variance_reduction_ratio']:.2f}x")

    # F. Implied Volatility round-trip
    iv_call = implied_volatility(bs_price, S0, K, T, R, option_type="call")
    iv_put = implied_volatility(bs_put, S0, K, T, R, option_type="put")
    print("\nF. Implied Volatility round-trip (target sigma=0.200000)")
    print(f"  Call recovered IV : {iv_call:.6f}")
    print(f"  Put recovered IV  : {iv_put:.6f}")

    # Published reference values (strict tolerance 0.001)
    reference_checks = [
        ("A endpoint MC", mc_a, 10.4205, 0.001),
        ("B 252-step MC", mc_b, 10.4829, 0.001),
        ("Black-Scholes Call", bs_price, 10.4506, 0.001),
        ("C sigma=40% MC", mc40, 18.0072, 0.001),
        ("C sigma=40% BS", bs40, 18.0230, 0.001),
        ("D Black-Scholes Put", bs_put, 5.5735, 0.001),
        ("F Call IV round-trip", iv_call, SIGMA, 1e-6),
        ("F Put IV round-trip", iv_put, SIGMA, 1e-6),
    ]

    print("\nReference checks:")
    ok = True
    for name, got, want, tol in reference_checks:
        passed = abs(got - want) <= tol
        ok = ok and passed
        print(f"  {'PASS' if passed else 'FAIL'}  {name}: got {got:.6f}, expected {want:.6f} (tol {tol:g})")

    # Invariant checks for extended features
    invariants = [
        ("D BS Put-Call Parity exact", bs_parity_gap < 1e-12),
        ("D Put MC within 3 SE of BS", (res_put["error_in_se"] or 99.0) < 3.0),
        ("E Antithetic MC within 3 SE of BS", (res_av["error_in_se"] or 99.0) < 3.0),
        (
            "E Antithetic reduces variance (>1.5x)",
            (res_av["variance_reduction_ratio"] or 0.0) > 1.5,
        ),
    ]
    print("\nInvariant checks:")
    for name, passed in invariants:
        ok = ok and passed
        print(f"  {'PASS' if passed else 'FAIL'}  {name}")

    print("\nAll checks passed." if ok else "\nSOME CHECKS FAILED.")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
