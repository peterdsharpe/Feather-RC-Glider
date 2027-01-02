"""Smoke tests of the CAD of the V-tail, the pod and the assembly, on the 2023 design and on a changed one."""

from pathlib import Path

import numpy as np
import pytest

cq = pytest.importorskip("cadquery")

from feather import design as d  # noqa: E402
from feather import geometry as geo  # noqa: E402
from feather import hardware as hw  # noqa: E402
from feather import structure  # noqa: E402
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
        assert shape.Volume() > 20, name  # mm^3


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
        ("battery_shelf", "battery"),
        ("battery_shelf", "brick"),
        ("battery_shelf", "avionics_mount"),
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
        panel = tail.vtail_panel(params, side, sign * tail.travel(params)).val().Solids()
        fixed[f"fixed_{side}"], moving[f"ruddervator_{side}"] = panel
        moving[f"horn_{side}"] = tail.vtail_horn(params, side, sign * tail.travel(params)).val()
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
    return geo.spar_ends(params)[0][0] * 1e3


def test_masses_match_the_model_on_the_2023_design():
    parts = assembly.printed_parts(DESIGN_2023)
    mounts = sum(printed_mass(*parts[k]) for k in ("motor_plate", "motor_mount", "avionics_mount", "battery_shelf", "wing_mount"))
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
    assert [f.Area() for f in marks] == pytest.approx([tail.horn_foot[0] * tail.horn_foot[1] - (4 - np.pi) * tail.horn_corner**2], rel=0.01)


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
    assert structure.hinge_moment_coefficient(1e-9) == pytest.approx(np.pi / 2, rel=1e-3)
    # By the flap's Fourier series, integrated on its own points
    hinge, n = 0.58, np.arange(1, 4001)
    t_h = np.arccos(1 - 2 * hinge)
    t = np.linspace(t_h, np.pi, 4001)[:-1]
    load = 4 * ((1 - t_h / np.pi) / np.tan(t / 2) + (2 * np.sin(np.outer(t, n)) * np.sin(n * t_h) / (n * np.pi)) @ np.ones(len(n)))
    x = (1 - np.cos(t)) / 2
    assert structure.hinge_moment_coefficient(hinge) == pytest.approx(np.trapezoid(load * (x - hinge), x) / (1 - hinge) ** 2, rel=0.01)


FINAL = ("A_h1_b4_x", "A1_h1_b5_thincaps", "H_h1_b5_x", "A_gentle_small")
PERF = dict(elevator=4.7, envelope_elevators=[4.1, 9.3], envelope_speeds=[2.1, 4.7], dive_speed=10.1)


@pytest.fixture(scope="module", params=FINAL)
def final(request):
    return d.load_params(Path(__file__).resolve().parent / "data" / f"{request.param}.json")


NEXT = dict(vtail_hinge_fraction=0.5, vtail_tip_sheet_thickness=1.5e-3, vtail_nose_length=6e-3, vtail_incidence=-3.0)  # A slimmer tail, its core thinned to the tip, its nose long
# Its leading edge slopes and its trailing edge nearly not: both parts' chords straight, 36 to 12 mm ahead of the hinge and 24 to 18 behind; with a travel and horns of its own
_ETA = geo.vtail_stations({})
EDGES = dict(NEXT, vtail_chords=(0.060 - 0.030 * _ETA).tolist(), vtail_hinge_fraction=((0.036 - 0.024 * _ETA) / (0.060 - 0.030 * _ETA)).tolist(), vtail_travel=21.0, horn_arm=6.2e-3)
TAILS = {"feather": {}, "unequal edges": EDGES, "38 deg": dict(NEXT, vtail_dihedral=38.0), "50 deg": dict(NEXT, vtail_dihedral=50.0), "leading edge up": dict(vtail_incidence=2.0)}


@pytest.fixture(scope="module", params=TAILS)
def feather(request):
    return {**d.load_params(Path(__file__).resolve().parents[1] / "designs/feather.json"), **TAILS[request.param]}


def test_the_mount_is_one_clean_form(feather):
    """One closed solid without slivers, flat behind, closed to the boom in front, no wall under a printed line, its skins no steeper on the printer than they can stand; off the ruddervators; and as heavy as the model has it."""
    mount, q = tail.vtail_mount(feather).val(), tail._adapter_layout(feather)
    assert mount.isValid() and len(mount.Solids()) == 1 and len(mount.Faces()) < 160
    box = mount.BoundingBox()
    assert box.xmax == pytest.approx(feather["x_tail"] * 1e3 - tail.gap / 2, abs=1e-3) and box.xmin == pytest.approx(tail.print_front(feather), abs=1e-3)
    # In front, one ring round the boom, a line wide
    ring = [f for f in mount.Faces() if abs(f.Center().x - box.xmin) < 1e-3]
    assert len(ring) == 1 and ring[0].Area() == pytest.approx(np.pi * (q["outer_radius"] ** 2 - q["bore_radius"] ** 2), rel=0.01)
    # It closes in at no more than 55 deg from the printer's vertical
    section = tail.mount_sections(feather, q["x_front"])
    outline = np.vstack([section["tip"], tail._bezier(section["below"], np.linspace(0, 1, 9)), tail._bezier(section["above"], np.linspace(0, 1, 9))])
    assert np.hypot(*outline.T).max() - q["outer_radius"] < np.tan(np.radians(55)) * tail.adapter_ramp
    # A wall everywhere: a probe at the middle of each skin, half a wall in, is inside it
    for x in np.linspace(q["x_front"] + 0.5, q["x_back"] - 0.5, 4):
        outer = tail.mount_sections(feather, x)
        for curve in ("below", "above"):
            p = tail._bezier(outer[curve], np.linspace(0.02, 0.98, 6))
            away = np.gradient(p, axis=0) @ [[0, 1], [-1, 0]]
            away = away / np.linalg.norm(away, axis=1)[:, None] * (1 if curve == "above" else -1)
            inside = p + away * q["wall"] / 2 * np.sign(np.sum(away * (np.array([0, 0]) - p), axis=1))[:, None]
            for y, z in inside:
                assert mount.isInside(cq.Vector(x, y, geo.boom_z(feather) * 1e3 + z), 0.03), (x, curve, y, z)
    straps = sum(area for _, area in tail.straps(feather).values()) * 1e-6 * hw.glass_ply["areal_density"]
    assert printed_mass(tail.vtail_mount(feather), hw.lw_asa_density) + straps == pytest.approx(float(geo.vtail_adapter(feather)["mass"]), rel=0.05)


def test_the_ruddervators_clear_everything(feather):
    """Both up, both down, one each way, and 3 deg farther than the travel into the V: each ruddervator and its horn clear the other ones, the mount, the straps, the boom and the fixed parts."""
    fixed = {"mount": tail.vtail_mount(feather).val(), "boom": assembly.boom(feather), **{f"strap {k}": v[0] for k, v in tail.straps(feather).items()}}
    for deflections in ((1, 1), (-1, -1), (1, -1), (1.12, 1.12)):
        moving = {}
        for side, share in zip((1, -1), deflections):
            fixed[f"fixed {side}"], ruddervator = tail.vtail_panel(feather, side, share * tail.travel(feather)).val().Solids()
            moving[side] = (ruddervator, tail.vtail_horn(feather, side, share * tail.travel(feather)).val())
            for name, other in fixed.items():
                if name != f"fixed {side}" and "strap" not in name:  # (Those lie on the mount)
                    assert ruddervator.distance(other) > 0.45, (name, deflections)
                # (The straps are drawn thicker than they are, and a short horn comes down on them, `geometry.horn_clearance`)
                assert moving[side][1].distance(other) > (0.4 if max(deflections) <= 1 else 0.2), (name, deflections)
        gap = min(a.distance(b) for a in moving[1] for b in moving[-1])
        assert gap > (2 * tail.gap - 0.05 if max(deflections) <= 1 else 0.2), (gap, deflections)


def test_the_core_thins_to_the_tip_with_a_flat_outer_face(feather):
    parts = {p.name: p for p in tail.parts(feather) if p.name in ("vtail_fixed_right", "vtail_ruddervator_right")}
    back, tip = np.linalg.inv(tail.panel_matrix(feather)), float(tail.planform(feather)[0][-1])
    for p in parts.values():
        flat = [r @ back[:3, :3].T + back[:3, 3] for r in p.formed]
        at = np.vstack([r[:, 1:] for r in flat])
        skin = 0.027
        assert at[:, 1].min() == pytest.approx(tail.hinge_z(feather) + skin, abs=1e-6)  # Nowhere below
        for r in flat:
            y = r[:, 1].mean()
            assert np.ptp(r[:, 2]) == pytest.approx(tail.panel_thickness(feather, y) - 2 * skin, abs=0.06)
        assert np.ptp(flat[-1][:, 2]) == pytest.approx(feather.get("vtail_tip_sheet_thickness", feather["vtail_sheet_thickness"]) * 1e3, abs=0.01)
        assert assembly.part_shape(p).Volume() < p.mass() / p.density * 1e9
    nose = parts["vtail_fixed_right"].formed[-1] @ back[:3, :3].T + back[:3, 3]
    long, half = feather.get("vtail_nose_length", tail.panel_thickness(feather, tip) / 2e3) * 1e3, np.ptp(nose[:, 2]) / 2
    for share in (0.3, 0.7):  # A half ellipse so long
        x = nose[:, 0].min() + share * long
        top = nose[nose[:, 2] >= nose[:, 2].min() + half]
        top = top[np.argsort(top[:, 0], kind="stable")]
        assert np.interp(x, top[:, 0], top[:, 2]) - nose[:, 2].min() - half == pytest.approx(half * (1 - (1 - share) ** 2) ** 0.5, abs=0.06)


@pytest.mark.parametrize("nose", [None, 6e-3])
def test_the_narrowest_fixed_part_holds_its_nose_and_half_the_tape(nose):
    """As narrow at the tip as `geometry.vtail_least_chords` lets it: the nose ends ahead of the hinge, and the tape's front edge lies within 0.1 mm of the flat."""
    params = {**d.load_params(Path(__file__).resolve().parents[1] / "designs/feather.json"), **EDGES, "vtail_nose_length": nose}
    params = {k: v for k, v in params.items() if v is not None}
    strip = float(geo.vtail_least_chords(params)[1])
    assert strip < 7e-3
    fixed = np.array([36e-3, strip]) @ [1 - _ETA, _ETA]
    params.update(vtail_chords=(fixed + 0.024).tolist(), vtail_hinge_fraction=(fixed / (fixed + 0.024)).tolist())
    hinge, tip = float(tail.hinge_x(params)), tail.formed_sections(params, "fixed", "outer")[-1]
    face = tip[tip[:, 2] <= tail.hinge_z(params) + 1.01 * np.ptp(tip[:, 2]) / 2]  # The outer skin's own face
    face = face[np.argsort(face[:, 0])]
    low = np.array([face[np.isclose(face[:, 0], x), 2].min() for x in np.unique(face[:, 0].round(6))])
    assert hinge - tip[:, 0].min() < 1e3 * strip and np.interp(hinge - hw.vtail_hinge_tape_width * 500, np.unique(face[:, 0].round(6)), low) - tail.hinge_z(params) < 0.1
    nose_end = tail.formed_sections(params, "fixed", "core")[-1]
    assert nose_end[:19, 0].max() < nose_end[-1, 0]


def test_a_panel_of_unequal_edges_is_the_model_s():
    """A panel whose hinge stands at another fraction of each chord: its two parts as cut against the model's, in outline, area, mass and its balance, and the hinge where the model turns it."""
    params = {**d.load_params(Path(__file__).resolve().parents[1] / "designs/feather.json"), **EDGES}
    ys, x_le, chord = tail.planform(params)
    hinge, vtail = float(tail.hinge_x(params)), geo.make_vtail(params)
    assert hinge == pytest.approx(36.0) and hinge - x_le[-1] == pytest.approx(12.0) and (x_le + chord)[-1] - hinge == pytest.approx(18.0)
    for k, y in ((0, ys[0]), (-1, ys[-1])):  # The corners of the model's panel, in the airplane's axes
        at = (tail.panel_matrix(params) @ np.array([x_le[k], y, 0, 1]))[:3]
        assert at == pytest.approx(1e3 * np.array([float(v) for v in vtail.xsecs[k].xyz_le]), abs=1e-3)
    for s in (0.0, 0.1, params["vtail_panel_span"]):
        assert (tail.panel_matrix(params) @ np.array([hinge, 1e3 * s, 0, 1]))[:3] == pytest.approx(1e3 * np.array([float(v) for v in geo.vtail_point(params, s, 0)]))
    fixed, ruddervator = tail.vtail_panel_flat(params).val().Solids()
    assert fixed.isValid() and ruddervator.isValid() and fixed.BoundingBox().xmax < hinge < ruddervator.BoundingBox().xmin
    # The cut parts' area and centroid, with the model's strip at the boom that they lack taken off it
    pieces = [cq.Face.makeFromWires(cq.Workplane("XY").polyline(v).close().val()) for v in tail.outlines(params).values()]
    area, x = sum(f.Area() for f in pieces), sum(f.Area() * f.Center().x for f in pieces) / sum(f.Area() for f in pieces)
    start, (_, y_moving) = tail.root_stations(params)[0], tail.moving_ends(params)
    root = [(36.0, start, 18.0), (24.0, (tail.moving_ends(params)[0] + y_moving) / 2, 48.0)]  # (Chord, missing span, its middle): of the fixed part and the ruddervator
    whole = 1e6 * float(geo.vtail_panel_area(params))
    model_x = np.trapezoid(chord * (x_le + chord / 2), ys) / whole  # (Its stations are close enough: 0.1 mm)
    assert area == pytest.approx(whole - sum(c * w for c, w, _ in root), rel=0.01)
    assert x == pytest.approx((whole * model_x - sum(c * w * at for c, w, at in root)) / (whole - sum(c * w for c, w, _ in root)), abs=0.3)
    parts = [p for p in tail.parts(params) if p.group in ("vtail_panel", "vtail_skin") and "right" in p.name]
    sheet = structure.vtail_areal_density(params) - hw.vtail_fittings_areal_density
    assert sum(p.mass() for p in parts) == pytest.approx(sheet * 1e-6 * area, rel=0.02)


def test_the_servo_s_load_is_the_cad_s(final):
    """What the optimizer takes for it (`structure.servo_load`), against the rod as it lies: its way per degree, and its friction."""
    q = tail.pushrod_loads(final, PERF)
    assert q["friction"] == pytest.approx(hw.pushrod_friction, abs=0.02)
    for key, speed, deflection in (("full", 4.7, tail.travel(final)), ("dive", PERF["dive_speed"], 9.3)):
        assert float(structure.servo_load(final, speed, deflection)) - hw.pushrod_friction == pytest.approx(q[key], rel=0.1)


def test_travel_and_horns_are_the_design_s():
    """Another travel and arm: the horn's hole over the hinge at that height, its way and the servo's stroke, the bevel past the travel, the play, and the force against the same torque."""
    usual = d.load_params(Path(__file__).resolve().parents[1] / "designs/feather.json")
    params = {**usual, "vtail_travel": 20.0, "horn_arm": 6e-3}
    for p, arm, travel in ((usual, 8.0, 25.0), (params, 6.0, 20.0)):
        assert (tail.travel(p), tail.horn_hole_arm(p), tail.bevel(p)) == pytest.approx((travel, arm, travel + 5))
        horn = tail.vtail_horn_flat(p).val()
        assert horn.isValid() and horn.BoundingBox().zmax == pytest.approx(tail.hinge_z(p) + arm + 1.6, abs=1e-3)
        up, fixed = tail.vtail_horn_flat(p, travel).val(), tail.vtail_panel_flat(p).val().Solids()[0]
        assert up.distance(fixed) == pytest.approx(min(1e3 * float(geo.horn_clearance(p)), 0.8), abs=0.01)  # (Its foot's front edge, with the longer arm)
        q = tail.pushrod_loads(p, PERF)
        assert q["stroke"] == pytest.approx(2 * arm * np.sin(np.radians(travel)), rel=0.02)
        assert q["play"] == pytest.approx(np.degrees(2 * 0.02 / arm), rel=0.03)
        assert q["full"] == pytest.approx(float(structure.servo_load(p, 4.7, travel)) - hw.pushrod_friction, rel=0.1)
        assert q["buckling"] > q["dive_full"]
    less = d.make_design(usual).mass_props_TOGW.mass - d.make_design(params).mass_props_TOGW.mass
    assert less == pytest.approx(2 * 9.5e-6, rel=1e-6) and d.exposed_drag_area(usual) - d.exposed_drag_area(params) == pytest.approx(2 / 8 * 0.3e-4)


def test_pushrods_move_and_hold_the_ruddervators(final):
    """Full throw either way within the least stroke of a servo like the brick's; free play under 0.5 deg and the trim set to 0.5 deg; no
    length of rod buckles under 1.5 times the air's load within the flight limits, or at full throw in a dive."""
    q = tail.pushrod_loads(final, PERF)
    assert 0.85 * tail.servo_stroke < q["stroke"] <= tail.servo_stroke and q["stroke"] == pytest.approx(sum(tail.rod_travel(final, 0.0)))
    into, out = tail.rod_travel(final, 0.0)
    assert into > 0 and out > 0 and max(into, out) < tail.servo_stroke / 2  # From a centered servo
    assert q["play"] < 0.5 and q["step"] < 0.5 and q["range"] > 5
    assert q["buckling"] > max(1.5 * q["full"], 1.5 * q["dive"], q["dive_full"])
    assert q["give"] < (4 if final["wing_construction"] == "A'" else 2) and q["glide"] < 0.1 * q["full"]  # The ruddervators of A' are the widest
    # The moment about the hinge by the horn's arm, to the rod's slant
    assert q["full"] * tail.horn_hole_arm(final) == pytest.approx(float(tail.air_moment(final, 4.7, tail.travel(final))), rel=0.25)
    # A pinned strut, by hand
    x = np.sort(np.r_[tail.servo_x(final), tail.rod_passage(final)[0], tail.pushrod_guides(final)[:, 0], tail.horn_hole(final)[0]])  # Each place that holds the rod
    assert np.diff(x).max() <= tail.guide_spacing + 1e-6 and q["buckling"] >= np.pi**2 * 130e9 * np.pi * 0.7e-3**4 / 64 / 0.0951**2
    # The rod keeps its length as the horn swings, and lies on the last guide: no play there
    for deflection in (-tail.travel(final), 0.0, tail.travel(final)):
        path = tail.pushrod_paths(final, deflection)[1]
        assert np.linalg.norm(np.diff(path, axis=0), axis=1).sum() == pytest.approx(np.linalg.norm(np.diff(tail.pushrod_paths(final)[1], axis=0), axis=1).sum(), abs=0.1)
        assert path[-1] == pytest.approx(tail.horn_hole(final, 1, deflection))
    # Its bend holds it against one side of the last guide, harder than its load at the dive speed can push it off there: that load times the angle by which the rod turns in the guide
    at = np.vstack([tail.pushrod_guides(final)[-2:], tail.horn_hole(final)])
    a, b = (v / np.linalg.norm(v) for v in np.diff(at, axis=0))
    assert q["lean"] > 1.2 * q["dive"] * np.linalg.norm(b - a) and q["stress"] < 500e6


def test_pushrods_clear_everything(final):
    """At every deflection the rods clear the boom, the mount, the straps and the panels, and in the guides' bores they fit."""
    boom, mount = assembly.boom(final), tail.vtail_mount(final).val()
    parts = {p.name: assembly.part_shape(p) for p in tail.pushrod_parts(final)}
    guides = [v for k, v in parts.items() if k.startswith("pushrod_guide")]
    assert len(guides) == len(tail.pushrod_guides(final)) and all(g.isValid() and len(g.Solids()) == 1 and g.distance(boom) < 0.2 for g in guides)
    along = lambda q: np.vstack([np.linspace(a, b, 9) for a, b in zip(q, q[1:])])  # noqa: E731
    for deflection in (-tail.travel(final), 0.0, tail.travel(final)):
        panels = [tail.vtail_panel(final, side, deflection).val() for side in (1, -1)]
        for side, path in tail.pushrod_paths(final, deflection).items():
            wire = cq.Wire.makePolygon([cq.Vector(*q) for q in path])
            for name, other in (("boom", boom), ("mount", mount), *((f"panel {k}", v) for k, v in enumerate(panels))):
                assert wire.distance(other) > tail.rod_diameter / 2 + 0.2, (name, deflection)
            assert np.min(side * path[:, 1]) > tail.rod_diameter / 2 + 0.2  # And the other rod
            x0, x1 = tail.strap_stations(final)
            for q in along(path):  # And over the inner strap, across the boom at each point
                if x0 <= q[0] <= x1:
                    strap = along(tail.strap_paths(final, q[0])["inner"])
                    assert np.min(np.linalg.norm(strap - [q[1], q[2] - geo.boom_z(final) * 1e3], axis=1)) > tail.rod_diameter / 2 + 0.2
    for side in ("right", "left"):
        assert max(g.intersect(parts[f"pushrod_{side}"]).Volume() for g in guides) < 0.05
        horn = tail.vtail_horn(final, 1 if side == "right" else -1).val()
        rear = parts[f"pushrod_wire_rear_{side}"]
        assert horn.distance(rear) < 0.05 and horn.intersect(rear).Volume() < 0.1  # Through the hole


def test_the_straps_carry_the_tail(final, request):
    """Both straps lie on the print and both panels, not on the hinge's tape, and hold every case with 1.5 to spare; without them the cheeks would peel."""
    q = tail.strap_margins(final, PERF["dive_speed"])
    for name, case in q["cases"].items():
        assert min(case[k] for k in ("strap", "wrinkle", "lap", "boom")) >= 1.5, (name, case)
    assert q["cases"]["knock"]["peel"] < 1 and q["sleeve"] > 1.5  # The one ring of glue on the boom, in both panels' worst twist of it
    # By hand: the panel's lift at its centroid of area, over the sheet's thickness and the strap's width
    lift = 1.5 * 0.5 * structure.RHO * PERF["dive_speed"] ** 2 * 0.9 * float(geo.vtail_panel_area(final))
    arm = float(structure.vtail_area_centroid(final)) * 1e3 - tail.adapter(final)["tab_tip"]
    assert q["cases"]["flight"]["tension"] == pytest.approx(lift * arm / tail.panel_thickness(final) / q["width"])
    if request.node.callspec.id not in ("A_h1_b4_x", "A_gentle_small"):  # The solids of two designs are enough
        return
    mount, panels = tail.vtail_mount(final).val(), [tail.vtail_panel(final, side).val() for side in (1, -1)]
    for name, (shape, area) in tail.straps(final).items():
        assert shape.isValid() and area == pytest.approx(shape.Volume() / tail.strap_drawn, rel=0.05)
        ends = [cq.Vertex.makeVertex(*v.toTuple()) for v in shape.tessellate(1.0)[0][::12]]
        gap = np.array([[v.distance(other) for other in (mount, *panels)] for v in ends])  # Of points on the strap's two faces
        assert np.all(gap.min(axis=1) < 1.0) and np.all(gap.min(axis=0) < 0.1), name
        for other in (mount, *panels):
            assert shape.intersect(other).Volume() < 0.05 * shape.Volume(), name  # Its facets on the print's
        assert shape.BoundingBox().xmax < final["x_tail"] * 1e3 - tail.hinge_tape["width"] / 2
        length, width = tail.strap_sizes(final)[name]
        assert area < length * width < 1.15 * area


def test_panels_have_no_square_edge_to_the_wind_and_nothing_loose_behind_the_hinge(final):
    """As they fly: a half circle in front, behind no thicker than the thinned core and two plies, and the fixed part no farther aft than the hinge, where the adapter ends too."""
    parts = {p.name: p for p in tail.parts(final) if p.group in ("vtail_panel", "vtail_skin") and "right" in p.name}
    t, back = tail.panel_thickness(final), np.linalg.inv(tail.panel_matrix(final))
    for p in parts.values():
        assert assembly.part_shape(p).isValid(), p.name
    if final.get("vtail_skin") is None:
        return

    def flat(piece, y):  # The points of a piece's core and skins at `y` of the panel
        rows = [r @ back[:3, :3].T + back[:3, 3] for p in parts.values() if p.name.startswith(f"vtail_{piece}") for r in p.formed]
        return np.vstack([r for r in rows if abs(r[0, 1] - y) < 1e-6])

    tip = float(tail.planform(final)[0][-1])
    nose, rear = flat("fixed", tip), flat("ruddervator", tip)
    ahead = nose[nose[:, 0] < nose[:, 0].min() + t / 2 - 0.05]
    assert np.hypot(ahead[:, 0] - nose[:, 0].min() - t / 2, ahead[:, 2]).max() <= t / 2 + 0.03  # (Its points are chords of the circle)
    assert np.ptp(rear[rear[:, 0] > rear[:, 0].max() - 1e-6, 2]) == pytest.approx(tail.te_thickness + 2 * 0.027, abs=0.01)
    assert np.ptp(rear[:, 2]) == pytest.approx(t, abs=1e-6) and nose[:, 0].max() < float(tail.hinge_x(final))
    assert max(x for x, _ in tail.outlines(final)["fixed"]) < float(tail.hinge_x(final))
