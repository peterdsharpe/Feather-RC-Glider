"""What breaks on the airplane, and its repairs (feather/repairs.py): by the functions that size the parts, and by hand."""

import json
from pathlib import Path

import pytest

from feather import design as d
from feather import hardware as hw
from feather import repairs
from feather.analysis import structures

DESIGN = Path(__file__).resolve().parents[1] / "designs" / "feather.json"


@pytest.fixture(scope="module")
def saved():
    return d.load_params(DESIGN), json.loads(DESIGN.with_suffix(".performance.json").read_text())


def test_loads_are_those_of_the_parts(saved):
    pytest.importorskip("cadquery")
    from feather.cad import builtup, tail

    params, perf = saved
    q, ribs = repairs.loads(params, perf), structures.rib_beams(d.make_design(params), perf)["grams"]
    assert q["rib_down"] == (ribs["edge_down"].min(), ribs["edge_down"].max()) and q["rib_up"][0] == ribs["edge_up"].min()
    assert q["tail_tip"] * hw.g / 1e3 == pytest.approx(tail.strap_margins(params, perf["dive_speed"])["knock_force"])
    # The root joint, at a push on the tip that is its ultimate moment times the least of its margins (the fitting's factor apart)
    brace = builtup._brace(params)
    assert q["root"] * hw.g / 1e3 * params["span"] / 2 == pytest.approx(brace["moment"] * 1.15 * min(brace["plate_margin"], brace["bond_margin"]))
    # As the table says it, and the notes (`repairs.rounded`)
    assert f"{repairs.rounded(q['root'])} g up or down at a tip" in next(r for r in repairs.table(params, perf) if r["part"] == "Root joint")["cause"]
    # A tip breaks before the root does, a rib's tail before the strip between two ribs
    assert q["tip"] < q["root"] < q["tip_caught"] and q["rib_down"][1] < q["edge_between"]
    assert repairs.ballast(params, float(d.make_design(params).mass_props_TOGW.x_cg)) == 0 and repairs.ballast(params, params["x_tail"]) > 1


def test_every_break_has_its_repair(saved):
    params, perf = saved
    rows = repairs.table(params, perf)
    assert all(r["field"] or r["home"] for r in rows) and len({r["part"] for r in rows}) == len(rows)
    assert all(r["grams"] is None or 0 < r["grams"] < 1 for r in rows)
    text = json.dumps(repairs.page(params, perf), default=float)
    assert "nan" not in text.lower().split() and "{" not in "".join(r["cause"] + r["field"] + r["home"] for r in rows)
    # Rohacell: thin CA for a crease, glass only for a break
    crease, broken = (next(r for r in rows if r["part"] == f"Tail panel, {k}") for k in ("creased", "broken"))
    assert "CA" in crease["field"] and "glass" not in crease["field"] and "glass" in broken["home"] and crease["grams"] < broken["grams"] / 5


def test_the_tape_is_in_the_mass(saved, monkeypatch):
    params, _ = saved
    whole = d.make_design(params).mass_props_TOGW
    monkeypatch.setattr(hw, "wear_tape_masses", {k: 1e-15 for k in hw.wear_tape_masses})
    bare = d.make_design(params).mass_props_TOGW
    assert whole.mass - bare.mass == pytest.approx(hw.wear_tape_mass) and 0.05e-3 < hw.wear_tape_mass < 0.3e-3
    assert whole.x_cg > bare.x_cg and whole.y_cg == pytest.approx(0, abs=1e-12)
