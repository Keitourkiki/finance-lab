"""Tests for the headless command-line interface (python -m mc_lab)."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from mc_lab.cli import main
from mc_lab.i18n import PRESETS

ROOT = Path(__file__).resolve().parent.parent


def run(argv, capsys):
    code = main(argv)
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def test_price_text_output_matches_published_benchmark(capsys):
    code, out, err = run(
        ["price", "--spot", "100", "--strike", "100", "--maturity", "1", "--vol", "0.2"],
        capsys,
    )
    assert code == 0
    assert err == ""
    assert "10.4205" in out          # Monte Carlo price (seed 42, 100k paths)
    assert "10.4506" in out          # Black-Scholes
    assert "delta 0.6368" in out
    assert "100,000 paths" in out


def test_price_put_antithetic_json(capsys):
    code, out, _ = run(
        [
            "price", "--type", "put", "--spot", "100", "--strike", "130",
            "--maturity", "0.5", "--rate", "0.04", "--vol", "0.35",
            "--paths", "20000", "--seed", "7", "--antithetic", "--json",
        ],
        capsys,
    )
    assert code == 0
    payload = json.loads(out)
    assert payload["schema"] == "monte-carlo-lab/pricing-handoff/v1"
    assert payload["inputs"]["option_type"] == "put"
    assert payload["inputs"]["n_paths"] == 20_000
    assert payload["inputs"]["antithetic"] is True
    assert payload["outputs"]["variance_reduction_ratio"] > 1.0
    assert payload["outputs"]["prob_itm"] > 0.5


def test_price_rejects_out_of_range_inputs_with_one_line_error(capsys):
    code, out, err = run(
        ["price", "--spot", "-5", "--strike", "100", "--maturity", "1", "--vol", "0.2"],
        capsys,
    )
    assert code == 2
    assert out == ""
    assert err.startswith("error: ")
    assert "S0" in err
    assert "Traceback" not in err


def test_price_tiny_paths_antithetic_returns_error_not_zero_se(capsys):
    code, _, err = run(
        [
            "price", "--spot", "100", "--strike", "100", "--maturity", "1",
            "--vol", "0.2", "--paths", "2", "--antithetic",
        ],
        capsys,
    )
    assert code == 2
    assert "at least 4 paths" in err


def test_iv_text_and_json(capsys):
    code, out, _ = run(
        [
            "iv", "--price", "10.4506", "--spot", "100", "--strike", "100", "--maturity", "1",
        ],
        capsys,
    )
    assert code == 0
    assert "20.0000%" in out

    code, out, _ = run(
        [
            "iv", "--type", "put", "--price", "5.5735", "--spot", "100", "--strike", "100",
            "--maturity", "1", "--json",
        ],
        capsys,
    )
    assert code == 0
    payload = json.loads(out)
    assert payload["schema"] == "monte-carlo-lab/implied-volatility/v1"
    assert payload["implied_volatility"] == pytest.approx(0.20, abs=1e-4)
    assert payload["inputs"]["option_type"] == "put"


def test_iv_rejects_arbitrage_violating_price(capsys):
    code, out, err = run(
        [
            "iv", "--price", "100.5", "--spot", "100", "--strike", "100", "--maturity", "1",
        ],
        capsys,
    )
    assert code == 2
    assert out == ""
    assert "no-arbitrage" in err


def test_presets_json_lists_all_presets(capsys):
    code, out, _ = run(["presets", "--json"], capsys)
    assert code == 0
    listed = json.loads(out)
    assert [p["id"] for p in listed] == [p["id"] for p in PRESETS]
    assert len(listed) == 6


def test_argparse_rejects_unknown_option_type(capsys):
    with pytest.raises(SystemExit) as excinfo:
        main(["price", "--type", "straddle", "--spot", "100", "--strike", "100",
              "--maturity", "1", "--vol", "0.2"])
    assert excinfo.value.code == 2


def test_python_dash_m_entrypoint_runs():
    proc = subprocess.run(
        [sys.executable, "-m", "mc_lab", "presets", "--json"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert [p["id"] for p in json.loads(proc.stdout)][0] == "atm_benchmark"
