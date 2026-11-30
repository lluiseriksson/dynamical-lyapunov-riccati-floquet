"""Automated pytest verification suite for Track BL (ARR-2026-6CSC54CQEH93GBK2)."""
from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import dynamical_systems_suite as suite


def test_theorem_21_lyapunov_chord_jensen() -> None:
    rng = np.random.default_rng(suite.SEED + 1)
    res = suite.verify_theorem_21(rng)
    assert res["max_violation"] <= 1e-9
    # 1 slow + 9 fast: exact upper bound on normal case (9.17x over classical 50.0)
    assert res["rows"][1]["ub_gain"] > 9.0
    assert res["rows"][0]["width_gain"] > 10.0


def test_theorem_31_care_trace_sandwich() -> None:
    rng = np.random.default_rng(suite.SEED + 2)
    res = suite.verify_theorem_31(rng)
    assert res["max_violation"] <= 1e-9
    assert res["rows"][0]["width_gain"] > 3.0


def test_theorem_41_discrete_stein_schur_floor() -> None:
    rng = np.random.default_rng(suite.SEED + 3)
    res = suite.verify_theorem_41(rng)
    assert res["max_violation"] <= 1e-9
    assert res["rows"][0]["gain_vs_n"] > 6.0
    assert res["rows"][1]["norm_A"] > 1.0  # non-normal ||A||_2 > 1 still certified!


def test_theorem_51_floquet_liouville_wazewski() -> None:
    res = suite.verify_theorem_51()
    assert res["max_violation"] <= 1e-9
    # First two resonant cases certified stable by Thm 5.1 whereas raw Wazewski is > +3!
    assert res["rows"][0]["certified_stable"] is True
    assert res["rows"][0]["chi_ub_raw"] > 3.0
    assert res["rows"][1]["certified_stable"] is True
    assert res["rows"][2]["chi1_exact"] > 0.0  # genuinely unstable parametric resonance
