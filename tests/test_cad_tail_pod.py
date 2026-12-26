"""Smoke tests of the CAD of the V-tail, the pod and the assembly, on the 2023 design and on a changed one."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # The repository has no pytest pythonpath setting
cq = pytest.importorskip("cadquery")

from feather import design as d  # noqa: E402
from feather import hardware as hw  # noqa: E402
from feather.cad import assembly, pod, tail  # noqa: E402
from feather.cad.tail import printed_mass  # noqa: E402

AS_BUILT = d.load_params(Path(__file__).resolve().parents[1] / "designs/as_built_2023.json")
CHANGED = {
    **AS_BUILT,
    **d.kulfan_parameters("sd7037"),
    "wing_root_chord": 0.17,
    "wing_taper": 0.3,
    "wing_rounding": 0.6,
    "wing_dihedral": 7.0,
    "vtail_scale": 1.3,
    "vtail_dihedral": 30.0,
    "vtail_incidence": 2.0,
    "x_nose": -0.12,
    "x_tail": 0.6,
}


@pytest.fixture(scope="module", params=["as_built", "changed"])
def parts(request):
    params = AS_BUILT if request.param == "as_built" else CHANGED
    return params, {k: v[0].val() for k, v in assembly.printed_parts(params).items()}


def test_parts_are_valid_solids(parts):
    _, shapes = parts
    for name, shape in shapes.items():
        assert shape.isValid(), name
        assert len(shape.Solids()) == 1, name
        assert shape.Volume() > 100, name  # mm^3


def test_parts_clear_the_boom_and_what_they_hold(parts):
    params, shapes = parts
    held = dict(boom=assembly.boom(params), **assembly.bought_parts(params))
    pairs = [(part, "boom") for part in shapes] + [
        ("motor_mount", "motor"),
        ("avionics_mount", "brick"),
        ("avionics_mount", "battery"),
        ("motor_mount", "avionics_mount"),
        ("vtail_mount", "vtail_panel_right"),
        ("vtail_mount", "vtail_panel_left"),
    ]
    for a, b in pairs:
        assert shapes[a].intersect(shapes.get(b) or held[b]).Volume() < 0.5, (a, b)  # mm^3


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
    parts = assembly.printed_parts(AS_BUILT)
    panels = sum(printed_mass(*parts[k]) for k in ("vtail_panel_right", "vtail_panel_left"))
    assert panels == pytest.approx(hw.vtail_mass, rel=0.2)
    mounts = sum(printed_mass(*parts[k]) for k in ("motor_mount", "avionics_mount", "wing_mount"))
    assert 0.3 * hw.pod_mass < mounts < hw.pod_mass


def test_panel_planform_matches_the_model():
    params = CHANGED
    flat = tail.vtail_panel_flat(params)
    t = tail.panel_thickness(params)
    area = sum(  # Of the plate's inner face, which the hinge groove splits in two
        f.Area() for f in flat.faces("|Z").vals() if abs(f.Center().z - t / 2) < 1e-6 and f.normalAt().z > 0
    )
    model_area = d.make_design(params).vtail.area() / 2 * 1e6  # One panel [mm^2]
    assert area == pytest.approx(model_area, rel=0.1)


def test_export(tmp_path):
    assembly.export(AS_BUILT, tmp_path)
    assert (tmp_path / "feather.step").stat().st_size > 1e5
    stls = {p.stem for p in (tmp_path / "parts").glob("*.stl")}
    assert stls == set(assembly.printed_parts(AS_BUILT))
    imported = cq.importers.importStep(str(tmp_path / "feather.step"))
    assert len(imported.solids().vals()) >= 10
