"""The CAD package's totals and README (feather.cad.package, feather.cad.bom, feather.drawings.mass_totals)."""

import csv
import re
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("cadquery")

from feather import design as d  # noqa: E402
from feather import drawings  # noqa: E402
from feather.cad import bom, package, pod, wing_mount  # noqa: E402
from feather.cad.parts import FlatPart  # noqa: E402



def load():
    """Wing A as solved on 2026-12-30."""
    return d.load_params(Path(__file__).resolve().parents[1] / "designs/feather.json")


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
def wing_a():
    p = load()
    parts, standin = drawings.package_parts(p)
    assert not standin
    return p, parts


def test_one_set_of_mass_totals(wing_a):
    """masses.txt's totals are mass_totals': the CAD's flown parts as built and the model's all-up mass; the BOM's
    flown rows are the flown parts as cut; the differences are explained (in the reviewed package masses.txt said
    71.185 and 75.920 g, the README 71.49 and 75.33, the BOM 71.48 with the tooling's)."""
    p, parts = wing_a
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


@pytest.mark.parametrize("name, bays, span", [("A_h1_b4_x", 4, 1.35), ("A_h1_b4_x", 6, 1.75), ("H_h1_b5_x", 5, 1.6)])
def test_stock_to_buy_covers_the_parts(name, bays, span, tmp_path):
    """The lengths, sheets, film and cloth to buy hold all that the parts take and a spare; and the halves' joining has a surface
    as long as the span."""
    from feather.cad import nesting
    from feather.cad.parts import StockPart

    p = d.load_params(Path(__file__).resolve().parent / "data" / f"{name}.json")
    p.update(span=span, rib_spacing=span / 2 / bays)
    p["riblet_spacing"] = p["rib_spacing"] / max(1, round(p["rib_spacing"] / 0.04))
    parts, _ = drawings.package_parts(p)
    rows = {r["parts"]: r for r in bom.stock_to_buy(p, parts)}
    mats = nesting.nest(bom.with_spare_ribs(parts))
    sheets = [r for k, r in rows.items() if k.startswith("balsa sheet")]
    assert sum(r["quantity"] for r in sheets) >= sum(m.sheets_used() for m in mats) + len(sheets)
    caps = [q.length() for q in parts if isinstance(q, StockPart) and q.group == "spar_cap" for _ in range(bom.copies(q))]
    cap = next(r for k, r in rows.items() if "carbon strip 0.3 x 3 mm" in k)
    assert 1e3 * cap["quantity"] > sum(caps) + 4 * 80 + 1000  # The trial joint's, and a spare
    assert "trial joint" in cap["stock"] and max(caps) < bom.CARBON_LENGTH
    films = sum(bom.copies(q) for q in parts if q.group == "film")
    assert next(r for k, r in rows.items() if k.startswith("Mylar"))["quantity"] > films
    assert any(k.startswith("hardwood strip") for k in rows) and any(k.startswith("7075-T6 aluminium plate") for k in rows)
    if p.get("vtail_skin") == "glass":
        wing = 2 * 0.06 * span if name.startswith("H") else 0.0  # Its nose's, both surfaces of some 60 mm at the least
        assert float(next(r for k, r in rows.items() if "E-glass" in k)["quantity"]) > wing + sum(q.area() * bom.copies(q) for q in parts if q.group == "vtail_skin") * 1e-6
    table = next(r for r in bom.tools(p) if "joining" in r["parts"])
    assert float(table["size_mm"].split(" x ")[0]) >= p["span"] * 1e3
    straight = next(r for r in bom.tools(p) if r["parts"].startswith("straightedge"))
    assert f"{bom.joining_length(p):.0f} mm" in straight["size_mm"] and any("alcohol" in r["parts"] for r in bom.consumables(p))
    out = list(csv.DictReader(open(bom.write_csv(bom.bom_rows(parts), tmp_path / "bom.csv", None, bom.stock_to_buy(p, parts)))))
    assert sum(r["group"] == "stock to buy" for r in out) == len(rows)


def test_every_flown_part_has_a_line_to_buy(wing_a):
    """The stock list is built from the flown parts: each printed plastic, tape, rubber and wire has its line, and a part of a stuff that has none stops the package."""
    p, parts = wing_a
    rows = {r["parts"]: r for r in bom.stock_to_buy(p, parts)}
    for word in ("PETG filament", "LW-PLA filament", "LW-ASA filament", "PLA filament", "clear polypropylene tape", "contest rubber", "elastic thread", "hook-up wire", "heat-set insert", "Happymodel", "LiPo", "rohacell sheet", "Skyshark"):
        assert any(k.startswith(word) or word in k for k in rows), word
    same = wing_mount.layout(p)["insert"]["front"] == pod.hatch_insert(p)[1]  # As long as the hatch's, if the pylon has the room
    assert rows["M2 x 3 heat-set insert, 3.2 across"]["stock"].endswith(": 2" if same else ": 1") and rows["M2 x 4 pan head"]["quantity"] >= 5
    # The spares are in what to buy, and in no row or mass of the airplane
    spares = {r["parts"]: r for r in bom.spares(p, parts)}
    ribs = [q for q in parts if q.group == "rib"]
    assert spares["ribs, one whole set"]["quantity"] == sum(bom.copies(q) for q in ribs) and spares["tail panels, one pair"]["quantity"] == 2
    assert {r["use"] for r in spares.values()} == {"spare"} and "wing_mount" in spares and not any(r["use"] == "spare" for r in bom.bom_rows(parts))
    from feather.cad import nesting
    mats = [m for m in nesting.nest(bom.with_spare_ribs(parts)) if any(k.part.group == "rib" for k in m.placed)]
    codes = [k.code for m in mats for k in m.placed]
    assert len(set(codes)) == len(codes) == 2 * spares["ribs, one whole set"]["quantity"] and {"S" + c for c in codes if c[0] == "R"} == {c for c in codes if c[0] == "S"}
    thick = next(r for k, r in rows.items() if k.startswith(f"balsa sheet, {ribs[0].thickness:.2f} mm"))
    assert thick["quantity"] > sum(m.sheets_used() for m in mats)
    odd = FlatPart(name="odd_plate", group="brace", material="unobtainium", thickness=1.0, density=1e3, outline=np.array([[0.0, 0], [1, 0], [0, 1]]), grain=None)
    with pytest.raises(ValueError, match="odd_plate"):
        bom.stock_to_buy(p, [*parts, odd])


def test_a_weak_joint_or_mount_stops_the_package(tmp_path, monkeypatch):
    """No package of a design whose root joint or wing mount is under the margin asked: it names the part and writes nothing, but for a study that says so."""
    from feather.cad import builtup, wing_mount

    p = d.load_params(Path(__file__).resolve().parent / "data" / "A_gentle_small.json")
    assert package.weak_parts(p, {}) == [] and "TOO WEAK" not in builtup.brace_note(p)
    brace, rows = builtup._brace(p), wing_mount.margins(p)
    monkeypatch.setattr(builtup, "_brace", lambda params: {**brace, "plate_margin": 1.24})
    monkeypatch.setattr(wing_mount, "margins", lambda *_: [{**rows[0], "margin": 0.97}, *rows[1:]])
    assert "TOO WEAK" in builtup.brace_note(p)
    with pytest.raises(ValueError, match="the brace's plate, margin 1.24, at least 1.25.*" + re.escape(rows[0]["part"]) + ".*0.97"):
        package.build(p, {}, tmp_path / "x")
    assert not (tmp_path / "x").exists()
    monkeypatch.setattr(drawings, "package_parts", lambda params: ([], True))  # Past the check, a study goes on
    with pytest.raises(RuntimeError, match="stand-ins"):
        package.build(p, {}, tmp_path / "x", weak=True)


def test_lengths_are_cut_from_what_is_sold():
    assert bom._lengths([600, 600, 390, 390], 1000) == 2
    assert bom._lengths([600, 600, 399, 399], 1000) == 3  # No room for the cut between them
    assert bom._lengths([500, 500], 1000) == 2 and bom._lengths([1000], 1000) == 1
    assert [bom._with_spare(n) for n in (1, 4, 5, 8)] == [2, 5, 7, 10]


def test_readme_counts_each_folder_on_disk(tmp_path):
    (tmp_path / "avl").mkdir()
    for k in range(5):
        (tmp_path / "avl" / f"f{k}").write_text("")
    (tmp_path / "bom.csv").write_text("")
    written = dict(avl=[tmp_path / "avl" / "f0"], bom=[tmp_path / "bom.csv"], printed=[])
    p = load()
    package._readme(tmp_path, "x", "/home/me/build/x.json", p, dict(cad_flown_g=1.0, model_g=2.0), [], [], [], [], written)
    text = (tmp_path / "README.txt").read_text()
    assert "   5 files in avl/" in text and "   1 files in bom.csv" in text and "printed" not in text
    assert "1.00 g" in text and "2.00 g" in text
    assert "from x.json at git" in text and "/home/me" not in text  # The package is published
