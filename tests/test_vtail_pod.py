"""The V-tail's own planform, its adapter on the boom, and the pod around its cell: straight hinge, migrated tails
that fly as before, nothing in the carbon, a pod that holds its cell, and all of it inside the optimizer."""

import json
from pathlib import Path

import aerosandbox as asb
import aerosandbox.numpy as np
import numpy as onp
import pytest

from feather import design as d
from feather import drawing
from feather import geometry as geo
from feather import hardware as hw
from feather import structure

DESIGNS = Path(__file__).resolve().parents[1] / "designs"
NAMES = ["design_2023", "design_2026", "option_cast_foam_ascent_300", "option_foam_core_ascent_300"]

# Of each design before the migration of 2026-12-27 (its 2023 panel scaled, the hinge straight through about 0.6 of its
# chords), by the code of commit 6c96daf: the V-tail's area [m^2] and the x of its aerodynamic center [m], the
# design's CG [m], the tail-reversal speed [m/s], and the tail's roll moment per q at 5 deg (structure.
# tail_roll_moment_per_q)
# The boom's end on each design before the planform's migration, which moved the body and the tail forward with
# the wing's neutral point (geometry.migrate_planform): the tail is compared in its own frame, from there
X_TAIL_BEFORE = {
    "design_2023": 0.6765,
    "design_2026": 0.6610851306847484,
    "option_cast_foam_ascent_300": 0.6697738706447448,
    "option_foam_core_ascent_300": 0.6530367926688855,
}
BEFORE = {
    "design_2023": (0.01682147905518414, 0.6534251558708726, 0.10070394819767428, 14.437815884782669, -0.00021606783754346963),
    "design_2026": (0.04175446796668605, 0.6341880403519655, 0.12203343646010231, 20.16618425082073, -0.001945981656414422),
    "option_cast_foam_ascent_300": (0.022817981201003413, 0.6507643310921153, 0.05811266755363886, 30.552140463616812, -0.0008792998215615681),
    "option_foam_core_ascent_300": (0.033655713406396975, 0.6257782601622874, 0.11279377062083724, 25.692973055767055, -0.001181990960081357),
}


def load(name):
    return d.load_params(DESIGNS / f"{name}.json")


@pytest.mark.parametrize("name", NAMES)
def test_hinge_is_straight_and_unswept(name):
    """The model's hinge points, at every section, lie on one line normal to x, through the boom's axis at x_tail."""
    p = load(name)
    vtail = geo.make_vtail(p)
    points = []
    for i, xsec in enumerate(vtail.xsecs):
        le = onp.asarray(vtail._compute_xyz_of_WingXSec(i, 0, 0), dtype=float)
        te = onp.asarray(vtail._compute_xyz_of_WingXSec(i, 1, 0), dtype=float)
        points.append(le + p["vtail_hinge_fraction"] * (te - le))
        if xsec.control_surfaces:
            assert xsec.control_surfaces[0].hinge_point == p["vtail_hinge_fraction"]
    points = onp.array(points)
    direction = [0, float(np.cosd(p["vtail_dihedral"])), float(np.sind(p["vtail_dihedral"]))]
    off_line = points - [p["x_tail"], 0, geo.boom_z] - onp.outer(points[:, 1] / direction[1], direction)
    assert onp.abs(off_line).max() < 1e-5  # m: AeroSandbox turns each section in a frame of its own, to microns


@pytest.mark.parametrize("name", NAMES)
def test_migrated_tails_fly_as_before(name):
    """The migrated tail's area (within 2%) and its aerodynamic centre from the boom's end (within 5 mm, about 2% of
    the tail arm), its reversal speed and its roll moment (within 2%), against the scaled 2023 panel's."""
    p = load(name)
    area, x_ac, x_cg, reversal, roll = BEFORE[name]
    vtail = geo.make_vtail(p)
    assert float(vtail.area()) == pytest.approx(area, rel=0.02)
    assert float(vtail.aerodynamic_center()[0] - p["x_tail"]) == pytest.approx(x_ac - X_TAIL_BEFORE[name], abs=5e-3)
    q = structure.tail_panel_reversal_dynamic_pressure(p, p["vtail_sheet_thickness"])
    assert float((2 * q / structure.RHO) ** 0.5) == pytest.approx(reversal, rel=0.02)
    assert float(structure.tail_roll_moment_per_q(p, 5.0)) == pytest.approx(roll, rel=0.02)


@pytest.mark.parametrize("name", NAMES)
def test_nothing_cuts_into_the_boom(name):
    """The panels as built, from the sleeve's surface out, and the section the drawing draws, stay outside the boom;
    the adapter's bore clears the boom; the adapter holds the panels at the ultimate load at the dive speed."""
    p = load(name)
    adapter = {k: float(v) for k, v in geo.vtail_adapter(p).items()}
    r_boom = float(geo.boom_diameters(p, 1.0)[0]) / 2
    assert adapter["bore_radius"] > r_boom
    h = p["vtail_hinge_fraction"]
    for s in onp.linspace(adapter["tab_root"], p["vtail_panel_span"], 20):
        c = onp.interp(s / p["vtail_panel_span"], geo.vtail_stations(p), p["vtail_chords"])
        for x in onp.linspace(-h * c, (1 - h) * c, 11):
            for z in (-0.5, 0.5):
                point = onp.asarray(geo.vtail_point(p, s, x, z * float(geo.vtail_sheet_thickness(p))), dtype=float)
                assert onp.hypot(point[1], point[2] - geo.boom_z) >= adapter["bore_radius"] - 1e-9
    root = drawing.vtail_root_section(p)
    assert onp.hypot(root[:, 1], root[:, 2] - geo.boom_z).min() > adapter["outer_radius"]
    perf = json.loads((DESIGNS / f"{name}.performance.json").read_text())
    margins = structure.vtail_adapter_margins(p, 0.5 * structure.RHO * perf["dive_speed"] ** 2)
    assert max(float(v) for v in margins.values()) <= 1 + 1e-6
    assert adapter["wall"] >= hw.print_wall_min - 1e-12
    assert 0.1e-3 < adapter["mass"] < 2e-3  # A few tenths of a gram


@pytest.mark.parametrize("capacity_mAh", [None, 100, 150, 400, 1100])
def test_pod_holds_the_cell(capacity_mAh):
    """The pod's box holds the brick on the boom and the cell below it, in its slot over its travel, and its shell;
    the cell's size grows with its capacity, as real cells do."""
    p = {**load("design_2026"), "battery_capacity": None if capacity_mAh is None else capacity_mAh * 3.6}
    L, W, H = (float(v) for v in hw.battery(p)["size"])
    pod = {k: float(v) for k, v in geo.pod_size(p).items()}
    boom = float(geo.boom_diameters(p, 0.0)[0])
    assert pod["width"] >= max(W, hw.brick_size[1])
    assert pod["z_bottom"] <= geo.boom_z - boom / 2 - geo.pod_tray - H - hw.pod_slot_wall - hw.pod_shell_thickness + 1e-9
    assert pod["z_top"] >= geo.boom_z + boom / 2 + geo.pod_tray + hw.brick_size[2]
    battery_x = float(geo.battery_x(p))
    assert battery_x - L / 2 - geo.battery_slide >= geo.battery_slot_front - 1e-9  # Behind the motor mount
    assert battery_x + L / 2 + geo.battery_slide <= pod["length"]
    assert geo.brick_x + hw.brick_size[0] / 2 <= pod["length"]
    if capacity_mAh == 150:  # Near the cells of 150 mAh sold (E-flite 37.5 x 12.2 x 5.5, Lectron Pro 38 x 12 x 7 mm)
        assert (L, W, H) == pytest.approx((40e-3, 11e-3, 6e-3), rel=0.15)
    if capacity_mAh == 1100:  # GNB 1100: 56 x 26 x 8 mm; Turnigy 1000: 67 x 34 x 6 mm
        assert 55e-3 < L < 80e-3 and 24e-3 < W < 34e-3 and 6e-3 < H < 8e-3


def test_functions_are_casadi_compatible():
    """The V-tail's, the adapter's and the pod's functions evaluate on the optimizer's variables, to their values on
    floats."""
    p = load("design_2026")
    opti = asb.Opti()
    q = {**p}
    for name in ("vtail_chords", "vtail_panel_span", "vtail_adapter_wall", "vtail_tab_depth", "battery_capacity",
                 "vtail_incidence", "vtail_dihedral", "x_tail", "boom_scale"):
        q[name] = opti.variable(init_guess=onp.array(p[name]))
    values = lambda params: [  # noqa: E731
        geo.vtail_moving_root(params),
        geo.vtail_aspect_ratio(params),
        geo.vtail_adapter(params)["mass"],
        geo.make_vtail(params).area(),
        geo.make_vtail(params).aerodynamic_center()[0],
        geo.pod_size(params)["length"],
        geo.pod_wetted_area(params),
        structure.tail_panel_reversal_dynamic_pressure(params, params["vtail_sheet_thickness"]),
        structure.tail_roll_moment_per_q(params, 5.0),
        *structure.vtail_adapter_margins(params, 80.0).values(),
        d.make_design(params).mass_props_TOGW.mass,
    ]
    for symbolic, number in zip(values(q), values(p)):
        assert float(opti.value(symbolic, opti.initial())) == pytest.approx(float(number), rel=1e-9)


def test_problem_builds_and_iterates():
    """The clean-sheet optimization, with the V-tail's chords, span and adapter and the cell free, builds and runs an
    IPOPT iteration."""
    p = load("design_2026")
    perf = json.loads((DESIGNS / "design_2026.performance.json").read_text())
    opti, _, outputs = d._problem(d.Settings(variant="clean_sheet"), p, free=True, guess=perf)
    sol = opti.solve(
        max_iter=1, behavior_on_failure="return_last", verbose=False,
        options={"ipopt.hessian_approximation": "limited-memory"},
    )
    assert sol.stats()["iter_count"] == 1
    assert onp.isfinite(float(sol(outputs["sink_rate"])))
    assert float(sol(outputs["pod_length"])) > 0.05
