"""The exported interaction law behaves like a Morse potential and matches the page's data."""
import json
import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import potentials as pot  # noqa: E402

BONDS = sorted(pot.PARAMS)


@pytest.mark.parametrize("bond", BONDS)
def test_force_is_minus_gradient(bond):
    """F(r) must equal -dU/dr; checked by central differences across the fitted range."""
    r0, h = pot.PARAMS[bond]["r0"], 1e-5
    for dr in (-0.15, -0.05, 0.0, 0.1, 0.3):
        r = r0 + dr
        numeric = -(pot.morse_potential(r + h, bond) - pot.morse_potential(r - h, bond)) / (2 * h)
        assert pot.morse_force(r, bond) == pytest.approx(numeric, abs=1e-6)


@pytest.mark.parametrize("bond", BONDS)
def test_minimum_and_curvature(bond):
    p, h = pot.PARAMS[bond], 1e-4
    assert pot.morse_potential(p["r0"], bond) == pytest.approx(0, abs=1e-12)
    assert pot.morse_force(p["r0"], bond) == pytest.approx(0, abs=1e-12)
    curvature = (pot.morse_potential(p["r0"] + h, bond) - 2 * pot.morse_potential(p["r0"], bond)
                 + pot.morse_potential(p["r0"] - h, bond)) / h**2
    assert curvature == pytest.approx(pot.stiffness(bond), rel=1e-4)
    assert pot.stiffness(bond) == pytest.approx(p["k"], rel=1e-3)


@pytest.mark.parametrize("bond", BONDS)
def test_force_signs(bond):
    """Positive force (repulsive) when compressed, negative (attractive) when stretched."""
    r0 = pot.PARAMS[bond]["r0"]
    assert pot.morse_force(r0 - 0.1, bond) > 0
    assert pot.morse_force(r0 + 0.1, bond) < 0


def test_si_c_softer_and_longer_than_c_c():
    assert pot.PARAMS["SiC"]["r0"] > pot.PARAMS["CC"]["r0"]
    assert pot.stiffness("SiC") < pot.stiffness("CC")


def test_matches_page_data_and_report():
    data = json.loads((ROOT / "data.json").read_text())
    report = json.loads((ROOT / "force_field_report.json").read_text())
    for row in data["law"]["morse"]:
        if row["method"] != "mace":
            continue
        p = pot.PARAMS[row["bond"]]
        assert p["r0"] == pytest.approx(row["r0"], abs=1e-3)
        assert p["k"] == pytest.approx(row["k_morse"], abs=1e-2)
        assert report["interaction_law"]["mace"][row["bond"]]["r0"] == pytest.approx(p["r0"])


def test_unknown_bond_raises():
    with pytest.raises(KeyError):
        pot.morse_potential(1.5, "SiSi")


def test_tersoff_table_usable():
    for bond in pot.TERSOFF:
        assert math.isfinite(pot.morse_force(1.6, bond, params=pot.TERSOFF))
