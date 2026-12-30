"""Smoke tests of the CAD of the V-tail, the pod and the assembly, on the 2023 design and on a changed one."""

from pathlib import Path

import numpy as np
import pytest

cq = pytest.importorskip("cadquery")

from feather import design as d  # noqa: E402
from feather import hardware as hw  # noqa: E402
from feather.cad import assembly, tail  # noqa: E402
from feather.cad.tail import printed_mass  # noqa: E402

DESIGN_2023 = d.load_params(Path(__file__).resolve().parents[1] / "designs/design_2023.json")
CHANGED = {
    **DESIGN_2023,
    **d.kulfan_parameters("sd7037"),
    # Two straight-tapered panels a side, washed out, about a spar at 35%
    "wing_chords": list(np.interp(DESIGN_2023["wing_station_eta"], [0, 0.6, 1], [0.17, 0.13, 0.05])),
    "wing_twists": list(np.interp(DESIGN_2023["wing_station_eta"], [0, 1], [0, -2])),
    "spar_x_over_c": 0.35,
    "wing_dihedral": 7.0,
    "vtail_chords": [0.06, 0.058, 0.052, 0.044, 0.032, 0.02],  # Its own planform, tapered
    "vtail_panel_span": 0.2,
    "vtail_hinge_fraction": 0.62,
    "vtail_adapter_wall": 0.6e-3,
    "vtail_tab_depth": 8e-3,
    "battery_capacity": 600e-3 * 3600,  # A cell of its own, bigger than the pack on hand
    "vtail_dihedral": 30.0,
    "vtail_incidence": 2.0,
    "x_nose": -0.12,
    "x_tail": 0.6,
}


# A chord that grows from a narrow root, on a steep V, skinned foam: its ruddervators would meet if they started by the
# root's chord
WIDENING = {**CHANGED, "vtail_chords": [0.02, 0.09, 0.1, 0.09, 0.06, 0.03], "vtail_dihedral": 45.0, "vtail_incidence": -5.0,
            "vtail_core": "rohacell", "vtail_skin": "glass", "vtail_sheet_thickness": 2.0e-3}


@pytest.fixture(scope="module", params=["2023", "changed", "widening"])
def parts(request):
    params = {"2023": DESIGN_2023, "changed": CHANGED, "widening": WIDENING}[request.param]
    return params, {k: v[0].val() for k, v in assembly.printed_parts(params).items()}


def test_parts_are_valid_solids(parts):
    _, shapes = parts
    for name, shape in shapes.items():
        assert shape.isValid(), name
        assert len(shape.Solids()) == 1, name
        assert shape.Volume() > 50, name  # mm^3


def test_panels_are_two_valid_solids(parts):
    params, _ = parts
    for name, (panel, _) in tail.vtail_panels(params).items():
        solids = panel.val().Solids()
        assert len(solids) == 2, name  # The fixed part and the ruddervator
        for solid in solids:
            assert solid.isValid(), name
            assert solid.Volume() > 1000, name  # mm^3


def test_parts_clear_the_boom_and_what_they_hold(parts):
    params, shapes = parts
    panels = {k: v[0].val() for k, v in tail.vtail_panels(params).items()}
    held = dict(boom=assembly.boom(params), **assembly.bought_parts(params), **panels)
    pairs = [(part, "boom") for part in [*shapes, *panels]] + [
        ("motor_plate", "motor"),
        ("motor_mount", "motor_plate"),
        ("avionics_mount", "brick"),
        ("avionics_mount", "battery"),
        ("motor_mount", "avionics_mount"),
        ("vtail_mount", "vtail_panel_right"),
        ("vtail_mount", "vtail_panel_left"),
        ("vtail_horn_right", "vtail_panel_right"),
        ("vtail_horn_left", "vtail_panel_left"),
        ("vtail_horn_right", "vtail_panel_left"),
        ("vtail_horn_left", "vtail_panel_right"),
    ]
    for a, b in pairs:
        assert {**shapes, **held}[a].intersect({**shapes, **held}[b]).Volume() < 0.5, (a, b)  # mm^3


@pytest.mark.parametrize("deflections", [(1, 1), (-1, -1), (1, -1)])
def test_ruddervators_clear_at_full_travel(parts, deflections):
    """Each ruddervator and its horn, deflected `travel` either way, clear the boom, the mount and the other panel."""
    params, shapes = parts
    moving, fixed = {}, {"boom": assembly.boom(params), "vtail_mount": shapes["vtail_mount"]}
    for side, sign in zip((1, -1), deflections):
        panel = tail.vtail_panel(params, side, sign * tail.travel).val().Solids()
        fixed[f"fixed_{side}"], moving[f"ruddervator_{side}"] = panel
        moving[f"horn_{side}"] = tail.vtail_horn(params, side, sign * tail.travel).val()
    glued = {("horn_1", "ruddervator_1"), ("horn_-1", "ruddervator_-1")}
    pairs = [(a, b) for a in moving for b in fixed] + [(a, b) for a in moving for b in moving if a < b]
    for a, b in pairs:
        if (a, b) not in glued:
            assert moving[a].intersect({**fixed, **moving}[b]).Volume() < 0.5, (a, b)  # mm^3


def test_wing_mount_fits_the_wing(parts):
    params, shapes = parts
    for half in assembly.wing(params).Solids():
        overlap = half.intersect(shapes["wing_mount"])
        spar_region = cq.Solid.makeBox(40, 60, 20, cq.Vector(geo_spar_x(params) - 20, -30, -10))
        # Only the spar sockets stand in the wing; elsewhere, the saddle's polyline airfoil and the wing's splined
        # one differ by microns: 10 mm^3 over the saddle's ~1300 mm^2 is 8 um.
        assert overlap.cut(spar_region).Volume() < 10.0  # mm^3


def geo_spar_x(params):
    from feather import geometry as geo

    return geo.spar_ends(params)[0][0] * 1e3


def test_masses_match_the_model_on_the_2023_design():
    parts = assembly.printed_parts(DESIGN_2023)
    mounts = sum(printed_mass(*parts[k]) for k in ("motor_plate", "motor_mount", "avionics_mount", "wing_mount"))
    assert 0.3 * hw.pod_mass < mounts < hw.pod_mass


@pytest.mark.parametrize("params", [DESIGN_2023, CHANGED], ids=["2023", "changed"])
def test_balsa_tail_masses_match_the_model(params):
    """The balsa against the model's sheet, and the horns within its allowance for fittings (tape and glue too)."""
    params = {**params, "vtail_areal_density": hw.vtail_areal_density}
    area = d.make_design(params).vtail.area()  # Both panels [m^2]
    sheet = hw.vtail_sheet_density * hw.vtail_sheet_thickness * area
    balsa = sum(printed_mass(*v) for v in tail.vtail_panels(params).values())
    assert balsa == pytest.approx(sheet, rel=0.2)
    horns = sum(printed_mass(*v) for k, v in tail.vtail_parts(params).items() if k.startswith("vtail_horn"))
    assert 0 < horns < params["vtail_areal_density"] * area - sheet


def test_templates(tmp_path):
    params = CHANGED
    dxf, svg = tail.templates(params, tmp_path)
    assert svg.stat().st_size > 500
    cut = cq.importers.importDXF(str(dxf), include=["cut"]).faces().vals()  # Faces only of closed outlines
    assert len(cut) == 2  # The fixed part with its tab, and the ruddervator
    flat = tail.vtail_panel_flat(params).val()
    assert sum(f.Area() for f in cut) == pytest.approx(flat.Volume() / tail.panel_thickness(params), rel=0.02)
    box, ys = cq.Compound.makeCompound(cut).BoundingBox(), tail.planform(params)[0]
    assert (box.ymin, box.ymax) == pytest.approx((tail.root_stations(params)[0], ys[-1]))
    assert box.xmax == pytest.approx(flat.BoundingBox().xmax)
    marks = cq.importers.importDXF(str(dxf), include=["horn"]).faces().vals()
    assert [f.Area() for f in marks] == pytest.approx([tail.horn_foot[0] * tail.horn_foot[1]])


def test_panel_planform_matches_the_model():
    params = CHANGED
    flat = tail.vtail_panel_flat(params)
    t = tail.panel_thickness(params)
    area = sum(  # Of the sheet's inner faces, of the fixed part and the ruddervator
        f.Area() for f in flat.faces("|Z").vals() if abs(f.Center().z - t / 2) < 1e-6 and f.normalAt().z > 0
    )
    model_area = d.make_design(params).vtail.area() / 2 * 1e6  # One panel [mm^2]
    assert area == pytest.approx(model_area, rel=0.1)


def test_export(tmp_path):
    assembly.export(DESIGN_2023, tmp_path)
    assert (tmp_path / "feather.step").stat().st_size > 1e5
    stls = {p.stem for p in (tmp_path / "parts").glob("*.stl")}
    assert stls == set(assembly.printed_parts(DESIGN_2023))
    imported = cq.importers.importStep(str(tmp_path / "feather.step"))
    assert len(imported.solids().vals()) >= 10


def test_hinge_moment_is_thin_airfoil_theory_s():
    """Hinged at the leading edge, the flap is the whole plate: its lift 2 pi a at the quarter chord, so pi / 2 about the hinge."""
    assert tail.hinge_moment_coefficient(1e-9) == pytest.approx(np.pi / 2, rel=1e-3)
    # By the flap's Fourier series, integrated on its own points
    hinge, n = 0.58, np.arange(1, 4001)
    t_h = np.arccos(1 - 2 * hinge)
    t = np.linspace(t_h, np.pi, 4001)[:-1]
    load = 4 * ((1 - t_h / np.pi) / np.tan(t / 2) + (2 * np.sin(np.outer(t, n)) * np.sin(n * t_h) / (n * np.pi)) @ np.ones(len(n)))
    x = (1 - np.cos(t)) / 2
    assert tail.hinge_moment_coefficient(hinge) == pytest.approx(np.trapezoid(load * (x - hinge), x) / (1 - hinge) ** 2, rel=0.01)


@pytest.mark.parametrize("name, dive", [("A_h1_b4_x", 10.0), ("A_h1_b4_x", 11.5), ("A1_h1_b5_thincaps", 10.0), ("H_h1_b5_x", 10.0)])
def test_return_springs_hold_the_ruddervators_out(name, dive):
    """The spring's moment is `spring_factor` times the air's, at the glide's trim at the dive speed and at full throw out at the
    fastest trimmed speed; in still air it still pulls out at full throw, so the line never goes slack; the wire holds."""
    params = d.load_params(Path(__file__).resolve().parent / "data" / f"{name}.json")
    perf = dict(elevator=4.7, envelope_elevators=[4.1, 6.8], envelope_speeds=[2.1, 4.7], dive_speed=dive)
    s = tail.return_spring(params, perf)
    assert s["trim"] == 6.8 and s["dive"] == dive and s["fast"] == 4.7
    for deflection, speed in ((6.8, dive), (tail.travel, 4.7)):
        assert s["moment"][deflection] >= tail.spring_factor * tail.air_moment(params, speed, deflection) > 0
    assert min(s["margin_trim"], s["margin_full"]) < 1.05 * tail.spring_factor + 5 * s["rate"] / min(s["air_trim"], s["air_full"])  # No stronger than asked, to 5 deg
    # A wire's torque by its twist, G J / L
    twist = np.radians(s["free"] + tail.travel)
    torque = tail.spring_shear_modulus * np.pi * (tail.spring_wire * 1e-3) ** 4 / 32 / (tail.spring_legs[1] * 1e-3) * twist
    assert s["moment"][-tail.travel] == pytest.approx(torque * 1e3)
    assert s["stress"] < tail.spring_strength
    assert s["pull"] * tail.horn_hole_arm * np.cos(np.radians(tail.travel)) == pytest.approx(s["moment"][-tail.travel] + s["air_full"])
    y = tail.spring_path(params)[:, 1]
    assert np.ptp(y) == tail.spring_legs[1] and y.max() < params["vtail_panel_span"] * 1e3 - 5
