"""Headless command-line interface for the Monte Carlo Lab pricing engine.

Runs without Streamlit so the same pricing, Greeks and implied-volatility code
can be scripted or piped into notebooks and other tools:

  python -m mc_lab price --spot 100 --strike 100 --maturity 1 --vol 0.20
  python -m mc_lab price --type put --strike 130 --antithetic --json
  python -m mc_lab iv --price 10.4506 --spot 100 --strike 100 --maturity 1
  python -m mc_lab presets

Exit codes: 0 on success, 2 on invalid arguments or inputs that fail
validation (a one-line ``error: ...`` message on stderr, no traceback).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Sequence

from mc_lab import __version__
from mc_lab.i18n import PRESETS
from mc_lab.pricing import build_pricing_handoff, price_option
from mc_lab.review_helpers import evaluate_mc_vs_analytic, solve_implied_volatility


def _add_market_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--type",
        dest="option_type",
        choices=("call", "put"),
        default="call",
        help="option type (default: call)",
    )
    parser.add_argument("--spot", type=float, required=True, help="spot price S0")
    parser.add_argument("--strike", type=float, required=True, help="strike price K")
    parser.add_argument(
        "--maturity", type=float, required=True, help="time to expiry T in years"
    )
    parser.add_argument(
        "--rate", type=float, default=0.05, help="risk-free rate r as a decimal (default: 0.05)"
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mc-lab",
        description="Price European options and solve implied volatility from the terminal.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    price_cmd = sub.add_parser("price", help="run the Monte Carlo pricer against Black-Scholes")
    _add_market_args(price_cmd)
    price_cmd.add_argument(
        "--vol", type=float, required=True, help="volatility sigma as a decimal (0.20 = 20%%)"
    )
    price_cmd.add_argument("--paths", type=int, default=100_000, help="simulated paths (default: 100000)")
    price_cmd.add_argument("--seed", type=int, default=42, help="random seed (default: 42)")
    price_cmd.add_argument(
        "--antithetic",
        action="store_true",
        help="use antithetic variates at the same path budget",
    )
    price_cmd.add_argument(
        "--json", action="store_true", help="print the JSON handoff payload instead of text"
    )

    iv_cmd = sub.add_parser("iv", help="solve implied volatility from an observed option price")
    _add_market_args(iv_cmd)
    iv_cmd.add_argument("--price", type=float, required=True, help="observed option price")
    iv_cmd.add_argument("--tol", type=float, default=1e-7, help="solver tolerance (default: 1e-7)")
    iv_cmd.add_argument(
        "--max-iter", type=int, default=100, help="iteration cap (default: 100)"
    )
    iv_cmd.add_argument("--json", action="store_true", help="print JSON instead of text")

    presets_cmd = sub.add_parser("presets", help="list the guided classroom presets")
    presets_cmd.add_argument("--json", action="store_true", help="print JSON instead of text")
    return parser


def _cmd_price(args: argparse.Namespace) -> int:
    res = price_option(
        args.spot,
        args.strike,
        args.maturity,
        args.rate,
        args.vol,
        args.paths,
        args.seed,
        option_type=args.option_type,
        antithetic=args.antithetic,
    )
    if args.json:
        payload = build_pricing_handoff(
            res, args.spot, args.strike, args.maturity, args.rate, args.vol,
            args.paths, args.seed,
        )
        print(json.dumps(payload, indent=2))
        return 0

    header = (
        f"Monte Carlo Lab {__version__} · {res['option_type']} · "
        f"S0={args.spot:g} K={args.strike:g} T={args.maturity:g}y "
        f"r={args.rate * 100:.2f}% sigma={args.vol * 100:.2f}% · "
        f"{res['n_paths_used']:,} paths, seed {args.seed}"
    )
    print(header)
    print(
        f"  Monte Carlo      {res['mc_price']:.4f}  "
        f"(SE {res['mc_se']:.4f}, 95% CI {res['ci_low']:.4f} .. {res['ci_high']:.4f})"
    )
    comp = evaluate_mc_vs_analytic(res["mc_price"], res["bs_price"], res["mc_se"])
    if not comp.estimable:
        gap_text = (
            f"gap {comp.abs_diff:.4f}, {comp.z_label_en} "
            "(zero sample variance — increase paths or use a rare-event method)"
        )
    else:
        gap_text = f"gap {comp.abs_diff:.4f} = {comp.z_score:.2f} SE"
    print(f"  Black-Scholes    {res['bs_price']:.4f}  ({gap_text})")
    print(
        f"  Greeks           delta {res['delta']:.4f}  gamma {res['gamma']:.4f}  "
        f"vega/1pp {res['vega'] / 100:.4f}  theta/day {res['theta_daily']:.4f}  "
        f"rho/1pp {res['rho'] / 100:.4f}"
    )
    print(f"  Probability ITM  {res['prob_itm']:.2%}")
    if res["antithetic"] and res["variance_reduction_ratio"] is not None:
        print(
            f"  Antithetic       SE {res['mc_se']:.4f} vs standard MC {res['std_mc_se']:.4f} "
            f"({res['variance_reduction_ratio']:.1f}x variance reduction)"
        )
    return 0


def _cmd_iv(args: argparse.Namespace) -> int:
    if not math.isfinite(args.tol) or args.tol <= 0.0:
        raise ValueError(f"tol must be finite and > 0, got {args.tol}")
    if args.max_iter < 1:
        raise ValueError(f"max_iter must be an integer >= 1, got {args.max_iter!r}")
    # Dynamic bracket expansion + residual verification (R4): the 1-day
    # S=K=100, price=12 case solves to 576.85%, not a capped 500%.
    iv_res = solve_implied_volatility(
        args.price,
        args.spot,
        args.strike,
        args.maturity,
        args.rate,
        args.option_type,
        tol=args.tol,
    )
    iv = iv_res.iv
    if args.json:
        payload = {
            "schema": "monte-carlo-lab/implied-volatility/v1",
            "inputs": {
                "option_type": args.option_type,
                "market_price": args.price,
                "S0": args.spot,
                "K": args.strike,
                "T": args.maturity,
                "r": args.rate,
                "tol": args.tol,
                "max_iter": args.max_iter,
            },
            "implied_volatility": round(iv, 8),
            "implied_volatility_pct": round(iv * 100.0, 4),
            "repriced_price": round(iv_res.repriced, 8),
            "residual": iv_res.residual,
        }
        print(json.dumps(payload, indent=2))
        return 0

    print(
        f"Implied volatility  {iv * 100.0:.4f}%  "
        f"({args.option_type} price {args.price:g}, S0={args.spot:g}, K={args.strike:g}, "
        f"T={args.maturity:g}y, r={args.rate * 100:.2f}%, "
        f"residual {iv_res.residual:.2e})"
    )
    return 0


def _cmd_presets(args: argparse.Namespace) -> int:
    if args.json:
        print(json.dumps(PRESETS, indent=2))
        return 0
    for preset in PRESETS:
        params = preset["params"]
        print(
            f"{preset['id']:20s} {preset['label_en']}\n"
            f"  {preset['desc_en']}\n"
            f"  type={params['option_type']} S0={params['S0']:g} K={params['K']:g} "
            f"T={params['T']:g} r={params['r_pct']:g}% sigma={params['sigma_pct']:g}% "
            f"paths={params['n_paths']} seed={params['seed']} "
            f"antithetic={params['antithetic']}"
        )
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point; returns a process exit code."""
    parser = _build_parser()
    args = parser.parse_args(argv)
    handlers = {"price": _cmd_price, "iv": _cmd_iv, "presets": _cmd_presets}
    try:
        return handlers[args.command](args)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except (ArithmeticError, OverflowError) as exc:
        print(f"error: numerical failure: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
