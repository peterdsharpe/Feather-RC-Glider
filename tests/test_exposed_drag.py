"""Everything that stands in the air is in the drag: glide, climb and mission (Peter, 2026-12-30: "we should be")."""

from pathlib import Path

import pytest

from feather import design as d, hardware as hw

DATA = Path(__file__).parent / "data"
# The flown parts outside the wing, the tail's panels, the pod's shell and the boom, by the item that has their drag
PARTS = dict(wing_mount="wing_mount", vtail_mount="tail_mount",
             vtail_horn_right="horns", vtail_horn_left="horns", pushrod_right="pushrods", pushrod_left="pushrods",
             pushrod_wire_rear_right="pushrods", pushrod_wire_rear_left="pushrods", **{f"pushrod_guide_{k}": "pushrod_guides" for k in range(1, 10)})
INSIDE = ("motor_mount", "avionics_mount", "pod_", "motor", "brick", "battery", "wires", "vtail_hinge_tape", "cell_band", "belly_glass", "plate_screws", "hatch_insert", "antenna", "blade_elastic", "shell_screws", "root_block", "wing_screw", "wing_insert",
          "pushrod_wire_front")  # In or on what has its drag


def test_exposed_parts_are_in_the_drag():
    params = d.load_params(DATA / "A_h1_b4_x.json")
    extra = sum(hw.exposed_drag_areas.values())
    assert d.exposed_drag_area(params) == pytest.approx(extra) and extra > 1.5e-4
    assert d.parasite_drag_area(params) == pytest.approx(hw.folding_propeller_drag_area + hw.pod_excrescence_drag_area + extra)


def test_every_exposed_part_of_the_cad_has_an_item():
    pytest.importorskip("cadquery")
    from feather import drawings
    from feather.cad import package

    parts = [p for p in drawings.package_parts(d.load_params(DATA / "A_h1_b4_x.json"))[0]
             if not package.is_tooling(p) and p.group in ("printed", "bought", "linkage", "fastening", "wiring", "hinge")]
    unknown = [p.name for p in parts if p.name not in PARTS and not p.name.startswith(INSIDE)]
    assert not unknown, unknown
    assert {PARTS[p.name] for p in parts if p.name in PARTS} == set(hw.exposed_drag_areas) - {"tail_edges"}  # (Those of the panels, whose faces the model has)
