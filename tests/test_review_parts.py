"""The mass, part by part, on the page (feather/review/parts.py): each item of the mass model has an entry that says what it is and where its mass comes from."""
import json
import re
from pathlib import Path

import numpy as np
import pytest

from feather import design as d
from feather import hardware as hw
from feather.review import parts

DESIGN = Path(__file__).parents[1] / "designs" / "feather.json"
PARAMS, PERF = d.load_params(DESIGN), json.loads(DESIGN.with_name("feather.performance.json").read_text())


def _row(group, name, kind, material, stock, mass, use="flown"):
    return dict(group=group, parts=name, kind=kind, material=material, stock=stock, size_mm="", quantity=1, mass_each_g=mass, mass_total_g=mass, use=use)


@pytest.fixture(scope="module")
def page():
    """Of a package's data, what `parts.data` reads, with a few parts in its bill and in its 3D view."""
    import base64

    from make_explorer import _mass

    design = d.make_design(PARAMS)
    bom = [_row("bought", "motor", "bought", "motor", "Happymodel EX1103 6000 kV", 4.49), _row("printed", "motor_mount", "printed", "PETG", "", 0.8), _row("wiring", "brick_lead", "stock", "wire", "wires", 0.85),
           _row("rib", "rib_01_tail", "cut", "balsa", "1.59 mm sheet", 1.1), _row("dbox", "dbox_top_0", "cut", "balsa", "0.397 mm sheet", 6.4), _row("linkage", "pushrod_right", "stock", "carbon", "pultruded carbon rod 0.7 mm (dia 0.7 mm)", 1.0),
           _row("brace", "dihedral_brace", "cut", "7075-T6 aluminium", "5 mm sheet", 0.6)]
    points = np.array([[0, 0, 0], [65535, 0, 0], [0, 65535, 0], [0, 0, 65535]], dtype="<u2").tobytes()
    faces = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]], dtype="<u2").tobytes()
    mesh = [dict(name=r["parts"], row=k + 1, look="balsa", low=[0.1 * k, 0, 0], step=0.01 / 65535, at=[0, len(points)], n=[4, 12], mirror=False) for k, r in enumerate(bom)]
    return dict(
        mass=_mass(design), construction=dict(settings=dict(cap_stock="strip 0.3 x 3 mm", web_sheet=hw.balsa_sheet_stocks[1], dbox_sheet=hw.balsa_sheet_stocks[0], rib_sheet=hw.balsa_sheet_stocks[3], riblet_sheet=hw.balsa_sheet_stocks[1], mylar=7.5e-6)),
        mesh=dict(parts=mesh, bytes=base64.b64encode(points + faces).decode()),
        package=dict(bom=bom, stock=[dict(parts=q) for q in ("Happymodel EX1103 6000 kV", "balsa sheet, 1.59 mm (1/16 in)", "balsa sheet, 0.40 mm (1/64 in)", "pultruded carbon rod 0.7 mm", "PETG filament", "7075-T6 aluminium plate, 5 mm or 3/16 in, T651 as good")],
                     sequence=[["Pod and boom", ["[overnight] Boom: cut it", "Bolt the motor to its plate from behind"]]], sheets=[["a.png", "Pod, full size"]], totals=dict(sealer_g=0.7, cad_flown_g=64.7, cad_as_cut_g=64.3),
                     what_if=[["All-up mass -3 g", "", 0.186, 2.2, None], ["All-up mass +5 g", "", 0.193, 2.2, None]]))


@pytest.fixture(scope="module")
def data(page):
    return parts.data(PARAMS, PERF, page, None)


def test_each_mass_item_has_an_entry_with_a_source(data):
    assert {q["name"] for q in data["items"]} == set(d.make_design(PARAMS).mass_props) == set(parts.ITEMS)
    for q in data["items"]:
        assert q["what"].endswith(".") and q["basis"] and q["source"] in ("weighed", "maker’s figure", "computed", "judged"), q["name"]
        assert q["group"] in parts.GROUPS and (q["doubt"] and q["error"] > 0 or q["name"] == "ballast")
    motor = next(q for q in data["items"] if q["name"] == "motor")
    assert "EX1103" in motor["what"] and motor["bom"] == [0] and motor["stock"] == [0] and motor["step"] == (1, 2) and motor["cad"]["x"] == pytest.approx(0.0025, abs=1e-6)  # A tetrahedron's centroid


def test_the_lumps_are_what_their_pieces_sum_to(data):
    """`feather.mass` adds the growth up from the same numbers of `feather.hardware`: a change there must come here too."""
    for q in data["items"]:
        if q["pieces"]:
            assert sum(m for _, m, _ in q["pieces"]) == pytest.approx(q["mass"], rel=1e-6), q["name"]
    assert {q["name"] for q in data["items"] if q["pieces"]} >= {"pod", "glue"}


def test_the_band_and_what_a_gram_does(data):
    errors = [q["error"] for q in data["items"]]
    assert np.sqrt(np.sum(np.square(errors))) <= data["band"]["mass"] <= sum(errors)
    nose, tail = data["moves"][0], data["moves"][-1]
    assert nose["shift"] < 0 < tail["shift"] and nose["ballast"] == -1 and tail["ballast"] == pytest.approx(-tail["shift"] / nose["shift"])
    masses = d.make_design(PARAMS).mass_props_TOGW
    assert data["inertia"]["Ixz"] == float(masses.Ixz) and data["inertia"]["Ixx"] + data["inertia"]["Izz"] > data["inertia"]["Iyy"]


def test_a_sheet_of_the_bill_finds_its_stock(page):
    stock = page["package"]["stock"]
    assert [parts.sold_as(r, stock) for r in page["package"]["bom"]] == [[0], [4], [], [1], [2], [3], [5]]


def test_the_page_has_a_name_for_each_item():
    names = re.search(r"const PART_NAMES = \{(.*?)\n  \};", (Path(__file__).parents[1] / "explorer" / "app.js").read_text(), re.S)[1]
    plain = {"battery", "motor", "motor_bolts", "pod_shell", "boom", "ballast"}  # Read well as they are
    assert set(re.findall(r"(\w+): '", names)) | plain == set(parts.ITEMS)
