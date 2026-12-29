"""The CAD package's totals and README (feather.cad.package, feather.cad.bom, feather.drawings.mass_totals)."""

import csv
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("cadquery")

from feather import design as d  # noqa: E402
from feather import drawings  # noqa: E402
from feather.cad import bom, package  # noqa: E402
from feather.cad.parts import FlatPart  # noqa: E402

STANDINS = Path("/home/psharpe/gh/Feather-RC-Glider/.scratch/cad-2026-12-28/standins")


def load(name):
    path = STANDINS / f"{name}_standin.json"
    if not path.exists():
        pytest.skip(f"no stand-in {path}")
    return d.load_params(path)


def _square(name, group, size=10.0):
    outline = np.array([(0, 0), (size, 0), (size, size), (0, size)], dtype=float)
    return FlatPart(name=name, group=group, material="balsa", thickness=1.0, density=100.0, outline=outline)


def test_bom_marks_tooling_and_totals_the_flown_parts(tmp_path):
    parts = [_square("rib_00", "rib"), _square("block", "foam_block", 100.0), _square("t", "jig_rail", 50.0)]
    rows = bom.bom_rows(parts)
    assert [r["use"] for r in rows] == ["flown", "tooling", "tooling"]
    flown = parts[0].mass() * 2 * 1e3
    assert bom.total_mass(rows, "flown") == pytest.approx(flown)
    path = bom.write_csv(rows, tmp_path / "bom.csv", dict(cad_flown_g=1.25, model_g=2.5))
    out = list(csv.DictReader(open(path)))
    totals = [r for r in out if r["group"] == "TOTAL"]
    assert [float(r["mass_total_g"]) for r in totals] == pytest.approx([flown, 1.25, 2.5], abs=1e-3)


@pytest.fixture(scope="module")
def a_strip():
    p = load("A_strip")
    parts, standin = drawings.package_parts(p)
    assert not standin
    return p, parts


def test_one_set_of_mass_totals(a_strip):
    """masses.txt's totals are mass_totals': the CAD's flown parts as built and the model's all-up mass; the BOM's
    flown rows are the flown parts as cut; the differences are explained (in the reviewed package masses.txt said
    71.185 and 75.920 g, the README 71.49 and 75.33, the BOM 71.48 with the tooling's)."""
    p, parts = a_strip
    t = drawings.mass_totals(p, parts)
    assert t["model_g"] == pytest.approx(d.make_design(p).mass_props_TOGW.mass * 1e3)
    flown = [q for q in parts if not package.is_tooling(q)]
    assert bom.total_mass(bom.bom_rows(parts), "flown") == pytest.approx(sum(q.mass() * bom.copies(q) for q in flown) * 1e3)
    assert t["cad_as_cut_g"] == pytest.approx(bom.total_mass(bom.bom_rows(parts), "flown"))
    assert 0 <= t["cad_as_cut_g"] - (t["cad_flown_g"] - t["sealer_g"]) < 0.02 * t["cad_flown_g"]  # The ribs' jig tabs
    text = drawings.mass_report(p, parts)
    total = next(ln for ln in text.splitlines() if ln.startswith("total "))
    assert total.split()[1:] == [f"{t['cad_flown_g']:.3f}", f"{t['model_g']:.3f}"]
    assert "not explained" not in text and "lane" not in text
    assert "otherwise" not in text  # The model column's sum is explained in full


def test_readme_counts_each_folder_on_disk(tmp_path):
    (tmp_path / "avl").mkdir()
    for k in range(5):
        (tmp_path / "avl" / f"f{k}").write_text("")
    (tmp_path / "bom.csv").write_text("")
    written = dict(avl=[tmp_path / "avl" / "f0"], bom=[tmp_path / "bom.csv"], printed=[])
    p = load("A_strip")
    package._readme(tmp_path, "x", "x.json", p, dict(cad_flown_g=1.0, model_g=2.0), [], [], [], [], written)
    text = (tmp_path / "README.txt").read_text()
    assert "   5 files in avl/" in text and "   1 files in bom.csv" in text and "printed" not in text
    assert "1.00 g" in text and "2.00 g" in text
