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
from feather import structure, transition

ROOT = Path(__file__).resolve().parents[1]
NAMES = ["design_2023", "design_2026", "option_cast_foam_ascent_300", "option_foam_core_ascent_300"]

# Of each design before the migration of 2026-12-27 (its 2023 panel scaled, the hinge straight through about 0.6 of its
# chords), by the code of commit 6c96daf: the V-tail's area [m^2] and the x of its aerodynamic center [m], the
# design's CG [m], the tail-reversal speed [m/s] (times 0.799, as that code took the hinge's angle from the wrong edge),
# and the tail's roll moment per q at 5 deg (structure.tail_roll_moment_per_q)
# The boom's end on each design before the planform's migration, which moved the body and the tail forward with
# the wing's neutral point (geometry.migrate_planform): the tail is compared in its own frame, from there
X_TAIL_BEFORE = {
    "design_2023": 0.6765,
    "design_2026": 0.6610851306847484,
    "option_cast_foam_ascent_300": 0.6697738706447448,
    "option_foam_core_ascent_300": 0.6530367926688855,
}
BEFORE = {
    "design_2023": (0.01682147905518414, 0.6534251558708726, 0.10070394819767428, 11.537, -0.00021606783754346963),
    "design_2026": (0.04175446796668605, 0.6341880403519655, 0.12203343646010231, 16.114, -0.001945981656414422),
    "option_cast_foam_ascent_300": (0.022817981201003413, 0.6507643310921153, 0.05811266755363886, 24.414, -0.0008792998215615681),
    "option_foam_core_ascent_300": (0.033655713406396975, 0.6257782601622874, 0.11279377062083724, 20.531, -0.001181990960081357),
}


def folder(name):
    return ROOT / ("designs" if name == "design_2023" else "tests/data")


def load(name):
    return d.load_params(folder(name) / f"{name}.json")


@pytest.mark.parametrize("name", NAMES)
def test_hinge_is_straight_and_unswept(name):
    """The model's hinge points, at every section, lie on one line normal to x, through the boom's axis at x_tail."""
    p = load(name)
    vtail = geo.make_vtail(p)
    points = onp.array(vtail.mesh_line(p["vtail_hinge_fraction"], 0, add_camber=False), dtype=float)
    for xsec in vtail.xsecs:
        if xsec.control_surfaces:
            assert xsec.control_surfaces[0].hinge_point == p["vtail_hinge_fraction"]
    direction = [0, float(np.cosd(p["vtail_dihedral"])), float(np.sind(p["vtail_dihedral"]))]
    off_line = points - [p["x_tail"], 0, geo.boom_z(p)] - onp.outer(points[:, 1] / direction[1], direction)
    assert onp.abs(off_line).max() < 1e-5  # m: AeroSandbox turns each section in a frame of its own, to microns


# Of two designs, by the code of commit cb5cbf8, whose panels had one hinge fraction all along: the sum of the sections' leading edges' x [m], the adapter's mass [kg] and tab [m], where
# the ruddervator's trailing edge starts [m], the sum of its clearances [m], the dynamic pressure of reversal [Pa], the divergence margin at 1.44 times the dive speed's, the sheet's
# largest load over its strength there, and the sockets' bearing
ONE_FRACTION = {
    "design_2026": [4.390337632039141, 0.0012440066659836805, 0.04619697274532279, 0.026720462534896867, 0.5954829411498219, 177.75434946131162, 1.2457458365149765, 3.0023016152669024, 1.01121961664122],
    "A_h1_b4_x": [4.287760854033719, 0.0010407811003326026, 0.05075715360511517, 0.02687053387654828, 0.48309704814773546, 545.3287028964716, 0.945369714402894, 1.3435918667050977, 1.3564312802617344],
}


@pytest.mark.parametrize("name", ONE_FRACTION)
def test_one_hinge_fraction_is_as_it_was(name):
    """A tail with one fraction gives the numbers that it gave before the panel's two edges were independent; and so does that fraction said of every station."""
    p, before = load(name), ONE_FRACTION[name]
    for q, close in ((p, 1e-13), ({**p, "vtail_hinge_fraction": [p["vtail_hinge_fraction"]] * geo.vtail_n_stations}, 1e-9)):
        adapter = geo.vtail_adapter(q)
        now = [sum(x.xyz_le[0] for x in geo.make_vtail(q).xsecs), adapter["mass"], adapter["tab_length"], geo.vtail_moving_ends(q)[1], onp.sum(geo.vtail_ruddervator_clearance(q)),
               structure.tail_panel_reversal_dynamic_pressure(q, q["vtail_sheet_thickness"]), structure.tail_panel_divergence_margin(q, q["vtail_sheet_thickness"], 1.44 * Q_DIVE),
               max(float(onp.max(v)) for v in structure.vtail_sheet_loads(q, Q_DIVE).values()), structure.vtail_adapter_margins(q, Q_DIVE)["bearing"]]
        assert [float(onp.ravel(v)[0]) for v in now] == pytest.approx(before, rel=close)


def unequal(fixed, moving, **changes) -> dict:
    """design_2026 with the chords of the fixed part and of the ruddervator [m] each from the first to the second."""
    eta = onp.asarray(geo.vtail_stations({}), dtype=float)
    ahead, behind = (a + (b - a) * eta for a, b in (fixed, moving))
    return {**load("design_2026"), "vtail_chords": (ahead + behind).tolist(), "vtail_hinge_fraction": (ahead / (ahead + behind)).tolist(), **changes}


def test_two_edges_about_one_straight_hinge():
    """The fixed part and the ruddervator each a trapezoid of its own: the sections stand on one hinge line, square to the boom, each strip's control surface at the mean of its
    ends', and between the stations both parts' chords are straight."""
    p = unequal((0.040, 0.012), (0.020, 0.024))
    vtail, span = geo.make_vtail(p), p["vtail_panel_span"]
    for xsec, s in zip(vtail.xsecs, [0, float(geo.vtail_moving_root(p)), *(onp.asarray(geo.vtail_stations(p)[1:]) * span)]):
        fixed, moving = 0.040 - 0.028 * s / span, 0.020 + 0.004 * s / span
        assert float(geo.vtail_hinge_fraction(p, s / span)) == pytest.approx(fixed / (fixed + moving)) and float(xsec.chord) == pytest.approx(fixed + moving)
        assert [float(v) for v in xsec.xyz_le] == pytest.approx([float(v) for v in geo.vtail_point(p, s, -fixed)], abs=1e-9)
    strips = [x.control_surfaces[0].hinge_point for x in vtail.xsecs if x.control_surfaces]
    assert onp.all(onp.diff(strips) < 0) and strips[-1] == pytest.approx(0.4, abs=0.1)


def test_loads_of_a_panel_of_unequal_edges():
    """Against each part's own chord, integrated afresh: the sheet's stress at the socket, a push at the tip, the speed of reversal of a fixed part of one width, and the torque on the hinge."""
    from scipy.integrate import quad

    p = unequal((0.030, 0.030), (0.030, 0.014), vtail_core="balsa", vtail_skin=None, vtail_sheet_thickness=2e-3)
    L, mouth, t = p["vtail_panel_span"], float(geo.vtail_adapter(p)["tab_tip"]), 2e-3
    moving = lambda s: 0.030 - 0.016 * s / L  # noqa: E731
    push = hw.vtail_cores["balsa"]["bending_strength"] * 0.030 * t**2 / 6  # [N m] What breaks the fixed part
    lift = hw.ultimate_factor * Q_DIVE * hw.vtail_lift_coefficient_max
    assert float(structure.vtail_sheet_loads(p, Q_DIVE)["core"][0]) == pytest.approx(lift * quad(lambda s: (0.030 + moving(s)) * (s - mouth), mouth, L)[0] / push, rel=1e-6)
    assert float(structure.vtail_tip_push(p)) == pytest.approx(push / (L - mouth - hw.vtail_strap_lap))
    # GJ theta' is the couple outboard; the lift of twist and deflection cancel in sum
    share = lambda s: 0.030 / (0.030 + moving(s))  # noqa: E731
    couple = lambda s: onp.sin(2 * onp.arccos(1 - 2 * share(s)) / 2) * 2 * share(s) / 2 * (0.030 + moving(s)) ** 2  # noqa: E731
    GJ = structure.vtail_panel(p, t)["torsional_stiffness"] * 0.030
    twisted = quad(lambda s: (0.030 + moving(s)) * quad(lambda r: quad(couple, r, L)[0] / GJ, mouth, s)[0], mouth, L)[0]
    lifted = quad(lambda s: (0.030 + moving(s)) * structure.flap_effectiveness(share(s)), mouth, L)[0]
    assert float(structure.tail_panel_reversal_dynamic_pressure(p, t)) == pytest.approx(lifted / twisted, rel=0.01)
    root, full = (float(v) for v in geo.vtail_moving_ends(p))
    of = lambda s: structure.hinge_moment_coefficient(share(s)) * (moving(s) * min((s - root) / (full - root), 1)) ** 2  # noqa: E731
    torque = 0.5 * structure.RHO * 25 * onp.radians(10) * (quad(of, root, full)[0] + quad(of, full, L)[0])
    assert float(structure.ruddervator_hinge_moment(p, 5.0, 10.0)) == pytest.approx(torque, rel=1e-3)


def test_flap_effectiveness():
    """All of a wing that is all flap, none of one without; and the panel's is between its ends'."""
    assert structure.flap_effectiveness(0.0) == pytest.approx(1) and structure.flap_effectiveness(1.0) == pytest.approx(0) and structure.flap_effectiveness(0.5) == pytest.approx(0.8183, abs=1e-4)
    p = unequal((0.040, 0.012), (0.020, 0.024))
    assert structure.flap_effectiveness(2 / 3) < structure.ruddervator_effectiveness(p) < structure.flap_effectiveness(1 / 3)


@pytest.mark.parametrize("fixed, moving", [((0.035, 0.011), (0.018, 0.018)), ((0.018, 0.018), (0.035, 0.011)), ((0.031, 0.010), (0.010, 0.031)), ((0.030, 0.016), (0.022, 0.012))])
def test_the_aerodynamics_of_unequal_edges(fixed, moving):
    """Quarter-chord lines swept by up to 5 degrees and fractions from 24 to 76%: what either edge changes in the lift slope, the aerodynamic center and the ruddervators' forces is the
    same by AeroBuildup, which the optimizer trusts, and by a lifting line with the same sections."""
    skinned = load("A_h1_b4_x")
    changed = {k: v for k, v in unequal(fixed, moving).items() if k in ("vtail_chords", "vtail_hinge_fraction")}
    change = {}
    for method in (asb.AeroBuildup, asb.NonlinearLiftingLine):
        found = []
        for hinge in (changed["vtail_hinge_fraction"], 0.5):
            p = {**skinned, **changed, "vtail_hinge_fraction": hinge, "vtail_incidence": 0.0}
            airplane = asb.Airplane(wings=[geo.make_vtail(p)], xyz_ref=[p["x_tail"], 0, geo.boom_z(p)], s_ref=1, c_ref=1, b_ref=1)

            def loads(alpha=0.0, beta=0.0, **deflections):
                flown = airplane.with_control_deflections(deflections_deg=deflections) if deflections else airplane
                run = transition.wing_analysis(p, method)(airplane=flown, op_point=asb.OperatingPoint(velocity=3.5, alpha_deg=alpha, beta_deg=beta)).run()
                return onp.array([float(onp.ravel(v)[0]) for v in (*run["F_g"], *run["M_g"])])

            pitch, yaw, elevator, rudder = loads(alpha=2.0) - loads(), loads(beta=2.0) - loads(), loads(Elevator=3.0) - loads(), loads(Rudder=3.0) - loads()
            found.append([pitch[2], yaw[1], elevator[2], rudder[1], rudder[3], -1e3 * pitch[4] / pitch[2]])
        ours, half = found
        change[method] = onp.array([*[a / b for a, b in zip(ours[:5], half[:5])], (ours[5] - half[5]) / 50])  # The center's move, over 50 mm
    assert change[asb.AeroBuildup] == pytest.approx(change[asb.NonlinearLiftingLine], abs=0.04)


@pytest.mark.parametrize("name", NAMES)
def test_migrated_tails_fly_as_before(name):
    """The migrated tail's area (within 2%) and its aerodynamic centre from the boom's end (within 5 mm, about 2% of
    the tail arm) and its roll moment (within 2%), against the scaled 2023 panel's; and its reversal speed, by its
    compliance from the socket's mouth, within 8% of the old Rayleigh quotient's from the boom's axis."""
    p = load(name)
    area, x_ac, x_cg, reversal, roll = BEFORE[name]
    vtail = geo.make_vtail(p)
    assert float(vtail.area()) == pytest.approx(area, rel=0.02)
    assert float(vtail.aerodynamic_center()[0] - p["x_tail"]) == pytest.approx(x_ac - X_TAIL_BEFORE[name], abs=5e-3)
    q = structure.tail_panel_reversal_dynamic_pressure(p, p["vtail_sheet_thickness"])
    assert float((2 * q / structure.RHO) ** 0.5) == pytest.approx(reversal, rel=0.08)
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
                assert onp.hypot(point[1], point[2] - geo.boom_z(p)) >= adapter["bore_radius"] - 1e-9
    root = drawing.vtail_root_section(p)
    assert onp.hypot(root[:, 1], root[:, 2] - geo.boom_z(p)).min() > adapter["outer_radius"]
    perf = json.loads((folder(name) / f"{name}.performance.json").read_text())
    margins = structure.vtail_adapter_margins(p, 0.5 * structure.RHO * perf["dive_speed"] ** 2)
    was = adapter["tab_length"] / (adapter["tab_length"] + hw.ruddervator_gap / 2)  # Their sockets went on to the hinge
    assert float(margins["bearing"]) * was <= 1 + 1e-6
    assert float(margins["cheeks"]) * hw.lw_asa_strength / hw.lw_pla_strength <= 1 + 1e-6  # These walls were sized for LW-PLA
    assert adapter["wall"] >= hw.print_wall_min - 1e-12
    assert 0.1e-3 < adapter["mass"] < 2e-3  # A few tenths of a gram


@pytest.mark.parametrize("capacity_mAh", [None, 100, 150, 400, 1100])
def test_pod_holds_the_cell(capacity_mAh):
    """The pod's box holds the brick on the boom and, on its shelf over it, each kind of cell sold of that capacity, with room behind, and its shell;
    the cell's size grows with its capacity, as real cells do."""
    p = {**load("design_2026"), "battery_capacity": None if capacity_mAh is None else capacity_mAh * 3.6}
    cells = [[float(v) for v in cell] for cell in hw.battery(p)["shapes"]]
    (L, W, H), at = cells[-1], geo.pod_levels(p)
    pod = {k: float(v) for k, v in geo.pod_size(p).items()}
    boom = float(geo.boom_diameters(p, 0.0)[0])
    assert pod["width"] >= max(W, hw.brick_size[1])
    assert pod["z_bottom"] <= geo.boom_z(p) - boom / 2 - hw.pod_slot_wall - hw.pod_shell_thickness + 1e-9
    assert float(at["brick"][0]) >= boom / 2 + geo.pod_tray and float(at["shelf"]) - geo.pod_shelf > float(at["brick"][1]) and float(at["cell"][0]) == float(at["shelf"]) > float(at["pocket"]) > float(at["tray"])
    assert pod["z_top"] >= geo.boom_z(p) + float(at["cell"][0]) + max(cell[2] for cell in cells) + hw.pod_shell_thickness
    assert float(geo.battery_x(p)) - float(hw.battery(p)["size"][0]) / 2 == pytest.approx(geo.battery_front)  # Whatever the cell, against the motor mount
    assert all(geo.battery_front + cell[0] + geo.battery_room <= pod["length"] + 1e-9 for cell in cells)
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
        *geo.vtail_moving_ends(params), geo.vtail_moving_root(params), geo.vtail_root_end(params),
        *[geo.vtail_ruddervator_clearance(params)[k] for k in range(geo.vtail_n_stations)],
        geo.vtail_aspect_ratio(params),
        geo.vtail_adapter(params)["mass"],
        geo.make_vtail(params).area(),
        geo.make_vtail(params).aerodynamic_center()[0],
        geo.pod_size(params)["length"],
        geo.pod_wetted_area(params),
        structure.tail_panel_reversal_dynamic_pressure(params, params["vtail_sheet_thickness"]),
        structure.tail_roll_moment_per_q(params, 5.0),
        *structure.vtail_adapter_margins(params, 80.0).values(),
        structure.tail_panel_divergence_margin(params, params["vtail_sheet_thickness"], 80.0),
        *[loads[k] for loads in structure.vtail_sheet_loads(params, 80.0).values() for k in range(5)],
        d.make_design(params).mass_props_TOGW.mass,
    ]
    for symbolic, number in zip(values(q), values(p)):
        assert float(opti.value(symbolic, opti.initial())) == pytest.approx(float(number), rel=1e-9)


Q_DIVE = 0.5 * structure.RHO * 11.74**2  # At design_2026's dive speed [Pa]


def necked(chord, name="design_2026"):
    """The design with a V-tail panel `chord` [m] wide from the boom to its second station, past the socket's mouth."""
    p = load(name)
    return {**p, "vtail_chords": [chord, chord, *p["vtail_chords"][2:]]}


def aeroelastic(p):
    """The reversal speed [m/s], and the divergence margin and the sheet's largest load over strength at `Q_DIVE`."""
    t = p["vtail_sheet_thickness"]
    q = float(structure.tail_panel_reversal_dynamic_pressure(p, t))
    loads = structure.vtail_sheet_loads(p, Q_DIVE)
    return (2 * q / structure.RHO) ** 0.5, float(structure.tail_panel_divergence_margin(p, t, 1.44 * Q_DIVE)), max(
        float(onp.max(v)) for v in loads.values())


def test_sheet_strength_by_hand():
    """A uniform panel of bare balsa: at the socket's mouth, the stall lift outboard of it at half its length, on the
    fixed part's section modulus. design_2026's sheet, sized without this check, carries a third of the load."""
    p = {**load("design_2026"), "vtail_chords": [0.06] * 6, "vtail_core": "balsa", "vtail_skin": None, "vtail_sheet_thickness": 2e-3}
    arm = p["vtail_panel_span"] - float(geo.vtail_adapter(p)["tab_tip"])
    moment = hw.ultimate_factor * Q_DIVE * hw.vtail_lift_coefficient_max * 0.06 * arm**2 / 2
    stress = moment / (p["vtail_hinge_fraction"] * 0.06 * 2e-3**2 / 6)
    loads = structure.vtail_sheet_loads(p, Q_DIVE)
    assert set(loads) == {"core"}
    assert float(loads["core"][0]) == pytest.approx(stress / hw.vtail_cores["balsa"]["bending_strength"], rel=2e-3)
    assert aeroelastic(load("design_2026"))[2] == pytest.approx(3.0, abs=0.1)


def test_compliance_against_closed_forms():
    """On a uniform panel clamped at the socket's mouth, GJ theta'' + q m = 0: the ruddervator's couple m gives a mean
    twist of q m L^2 / (3 GJ), and the lift, at the arm e, diverges at q = pi^2 GJ / (4 L^2 e c a), which the margin's
    one-term estimate, 3 GJ / (L^2 e c a), exceeds by 22%."""
    p = {**load("design_2026"), "vtail_chords": [0.06] * 6}
    h, c, t = p["vtail_hinge_fraction"], 0.06, p["vtail_sheet_thickness"]
    L = p["vtail_panel_span"] - float(geo.vtail_adapter(p)["tab_tip"])
    GJ = structure.vtail_panel(p, t)["torsional_stiffness"] * h * c
    theta = onp.arccos(1 - 2 * h)
    couple = onp.sin(theta) * (1 - onp.cos(theta)) / 2 * c**2
    q = (onp.pi - theta + onp.sin(theta)) / onp.pi * 3 * GJ / (couple * L**2)
    assert float(structure.tail_panel_reversal_dynamic_pressure(p, t)) == pytest.approx(q, rel=0.01)
    AR = float(geo.vtail_aspect_ratio(p))
    slope = 2 * onp.pi * AR / (2 + (AR**2 + 4) ** 0.5)
    q = 3 * GJ / (L**2 * (h / 2 - 0.25) * c**2 * slope)
    assert float(structure.tail_panel_divergence_margin(p, t, q)) == pytest.approx(0, abs=0.01)


def test_a_narrow_neck_fails():
    """The narrower the panel's neck, the higher its stress and the lower its reversal speed, to zero, and it diverges;
    design_2026's plain taper keeps 1.2 times the reversal speed it needs, and does not diverge."""
    speed, margin, load_plain = aeroelastic(load("design_2026"))
    assert speed == pytest.approx(17.0, abs=0.1) and speed > 1.2 * 1.2 * 11.74 and margin > 0
    necks = [aeroelastic(necked(c)) for c in (20e-3, 6e-3, 1e-3, 1e-4)]
    speeds, margins, loads = zip(*necks)
    assert speed > speeds[0] > speeds[1] > speeds[2] > speeds[3] and speeds[1] < 1.2 * 11.74 and speeds[3] < 2
    assert margin > margins[0] > margins[1] > margins[2] > margins[3] > -1 and margins[1] < 0
    assert load_plain < loads[0] < loads[1] < loads[2] and loads[1] > 20


@pytest.mark.parametrize("chords", [[1e-4] * 6, [1e-4, 0.1, 1e-4, 0.1, 0.1, 1e-4], [0.08, 0.07, 0.06, 0.05, 0.03, 1e-4], [1e-4, 1e-4, 0.3, 0.2, 0.2, 0.01],
                                    [0.0, 0.0, 0.3, 0.2, 0.2, 0.0]])
def test_no_nan_at_vanishing_chords(chords):
    """The sheet's requirements and their derivatives by the chords, the span and the tab are finite with chords of
    0.1 mm, and of some of zero, and with a tab that ends at the panel's next station, or runs past it."""
    p = load("design_2026")
    to_station = float(geo.vtail_stations(p)[1] * p["vtail_panel_span"] - geo.vtail_adapter(p)["tab_root"])
    for tab in (5e-3, to_station, 0.15):
        p = {**load("design_2026"), "vtail_tab_depth": tab}
        opti = asb.Opti()
        for name, value in dict(vtail_chords=chords, vtail_panel_span=p["vtail_panel_span"], vtail_tab_depth=tab).items():
            p[name] = opti.variable(init_guess=onp.array(value))
        t = p["vtail_sheet_thickness"]
        outputs = np.concatenate([
            *structure.vtail_sheet_loads(p, Q_DIVE).values(),
            np.array([structure.tail_panel_reversal_dynamic_pressure(p, t), structure.tail_panel_divergence_margin(p, t, Q_DIVE)]),
        ])
        jacobian = np.concatenate([np.reshape(opti.jacobian(outputs, p[name]), -1) for name in ("vtail_chords", "vtail_panel_span", "vtail_tab_depth")])
        assert np.size(jacobian) == np.size(outputs) * (len(chords) + 2)
        assert onp.isfinite(onp.asarray(opti.value(outputs, opti.initial()), dtype=float)).all()
        assert onp.isfinite(onp.asarray(opti.value(jacobian, opti.initial()), dtype=float)).all()


@pytest.mark.parametrize("aspect_ratio", [4.0, 11.0])
def test_fin_effectiveness_against_the_vortex_lattice(aspect_ratio):
    """A slimmer tail's side force per unit of area and sideslip, over that of the 2023 tail's aspect ratio."""
    def side_force(A):
        span = 0.25
        p = {**load("design_2026"), "vtail_chords": [2 * span / A] * 6, "vtail_panel_span": span, "vtail_incidence": 0.0, "vtail_dihedral": 50.0}
        tail = asb.Airplane(wings=[geo.make_vtail(p)], xyz_ref=[0, 0, 0], s_ref=1, c_ref=1, b_ref=1)
        run = asb.VortexLatticeMethod(tail, asb.OperatingPoint(velocity=3.0, beta_deg=2.0), spanwise_resolution=4, chordwise_resolution=5).run()
        return abs(float(np.ravel(run["Y"])[0])) / tail.wings[0].area(), float(structure.fin_effectiveness(p))

    (force, factor), (force_2023, factor_2023) = side_force(aspect_ratio), side_force(geo.vtail_aspect_ratio_2023)
    assert factor_2023 == pytest.approx(1)
    assert factor == pytest.approx(force / force_2023, rel=0.05)


def test_sections_never_cross():
    """However deep the tab, the V-tail's sections stay in order, and its area and mass near their own; where the
    ruddervator would start past the next station, the requirement `vtail_root` fails."""
    p = load("design_2026")
    span = p["vtail_panel_span"]
    for tab in (5e-3, 0.0875, 0.1, 0.2):
        q = {**p, "vtail_tab_depth": tab}
        vtail = geo.make_vtail(q)
        along = [onp.hypot(x.xyz_le[1], x.xyz_le[2] - geo.boom_z(p)) for x in vtail.xsecs]
        assert along[1] <= float(geo.vtail_moving_root_limit(q)) + 2e-3 and along[1] < span * geo.vtail_stations(q)[1]
        assert onp.all(onp.diff([float(x.xyz_le[1]) for x in vtail.xsecs]) > 0)
        assert float(vtail.area()) == pytest.approx(float(geo.make_vtail(p).area()), rel=0.01)
        assert float(vtail.mass_properties(areal_density=0.07).mass) == pytest.approx(0.07 * 2 * float(vtail.area()), rel=0.05)
    assert geo.vtail_root_end(p) < geo.vtail_moving_root_limit(p) < geo.vtail_root_end(q)


WIDENING = [0.02, 0.09, 0.1, 0.09, 0.06, 0.03]  # Chords [m] that grow from a narrow root, as attempts 11 and 12 liked


@pytest.mark.parametrize("chords, dihedral, incidence", [(None, 40.0, 0.0), (WIDENING, 45.0, -5.0), (WIDENING, 35.0, 3.0), ([0.1] * 6, 60.0, -5.0)])
def test_ruddervators_clear_each_other(chords, dihedral, incidence):
    """From where its trailing edge starts to its tip, and all along its toed-in root, each ruddervator at full throw into the V, by the chord it has there, stays
    `hw.ruddervator_gap` off the plane of symmetry; and it starts no farther out than that takes, or the sleeve. One strip square to the hinge would start, with the same area, at
    `vtail_moving_root`."""
    p = {**load("design_2026"), "vtail_dihedral": dihedral, "vtail_incidence": incidence}
    p["vtail_chords"] = p["vtail_chords"] if chords is None else chords
    (hinge, start), limit, span = (float(v) for v in geo.vtail_moving_ends(p)), float(geo.vtail_moving_root_limit(p)), p["vtail_panel_span"]
    assert start < limit and onp.all(geo.vtail_ruddervator_clearance(p)[2:] >= 0)

    def behind(s):
        """The ruddervator's chord at s."""
        return (1 - p["vtail_hinge_fraction"]) * onp.interp(s / span, geo.vtail_stations(p), p["vtail_chords"])

    def clear(s, aft):
        """The least |y| [m] of the deflected ruddervator at s, `aft` of the hinge, over the gap: both faces."""
        turn, half = onp.radians(geo.ruddervator_travel(p)), float(geo.vtail_sheet_thickness(p)) / 2
        points = [geo.vtail_point(p, s, aft * onp.cos(turn) - z * onp.sin(turn), aft * onp.sin(turn) + z * onp.cos(turn)) for z in (-half, half)]
        return min(float(q[1]) for q in points) - hw.ruddervator_gap

    assert min(clear(s, behind(s)) for s in onp.linspace(start, span, 200)) > -1e-9
    bevel = float(geo.vtail_sheet_thickness(p)) * onp.tan(onp.radians(30))  # Where its inner face starts
    assert min(clear(hinge + f * (start - hinge), f * behind(start)) for f in onp.linspace(bevel / behind(start), 1, 50)) > -1e-9
    assert hinge > float(geo.vtail_adapter(p)["outer_radius"])
    assert start < hinge + 1e-4 or clear(start, behind(start)) < 2e-4  # m: the smooth maximum's softness, 0.1 mm
    assert float(geo.vtail_moving_root(p)) == pytest.approx((hinge + start) / 2)


def test_a_chord_that_outgrows_the_clearance():
    """Attempt 12's A_strip_h0 grew its tail's chord faster than the V opens, so that no start inboard of the next
    station clears; one that does so a station later, behind a neck, clears at the start and not there. The requirements
    say so, finitely, with their derivatives."""
    for chords, fails in (([1e-3, 0.27, 0.3, 0.12, 1e-3, 1e-3], "root"), ([1e-3, 0.009, 0.45, 0.26, 0.26, 0.007], "outboard")):
        p = {**load("design_2026"), "vtail_dihedral": 60.0, "vtail_incidence": -4.6, "vtail_panel_span": 0.24}
        opti = asb.Opti()
        p["vtail_chords"] = opti.variable(init_guess=onp.array(chords))
        out = np.concatenate([np.array([geo.vtail_root_end(p) - geo.vtail_moving_root_limit(p)]), geo.vtail_ruddervator_clearance(p)[2:]])
        jacobian = opti.jacobian(out, p["vtail_chords"])
        assert np.shape(jacobian) == (np.size(out), len(chords))
        value = onp.asarray(opti.value(out, opti.initial()), dtype=float)
        assert onp.isfinite(onp.asarray(opti.value(jacobian, opti.initial()), dtype=float)).all()
        assert (value[0] > 0) == (fails == "root") and (fails == "root" or value[1:].min() < 0)


def test_plain_vtail():
    """A start's necked V-tail replaced by a plain taper: the same area and aerodynamic center, every requirement on the
    panels and the adapter met, and the chords straight down to the tip."""
    p = {**necked(6e-3), "vtail_dihedral": 60.0}
    out = structure.plain_vtail(p, 11.74)
    assert float(geo.vtail_panel_area(out)) == pytest.approx(float(geo.vtail_panel_area(p)), rel=1e-6)
    assert float(geo.make_vtail(out).aerodynamic_center()[0]) == pytest.approx(float(geo.make_vtail(p).aerodynamic_center()[0]), abs=1e-4)
    assert onp.all(onp.diff(out["vtail_chords"]) < 0)
    speed, margin, load = aeroelastic(out)
    assert speed >= 1.2 * 11.74 and margin >= 0 and load <= 1
    assert max(float(v) for v in structure.vtail_adapter_margins(out, Q_DIVE).values()) <= 1
    assert geo.vtail_root_end(out) <= geo.vtail_moving_root_limit(out)


def test_problem_builds_and_iterates():
    """The clean-sheet optimization, with the V-tail's chords, span and adapter and the cell free, builds and runs an
    IPOPT iteration."""
    p = load("design_2026")
    perf = json.loads((ROOT / "tests/data/design_2026.performance.json").read_text())
    opti, _, outputs = d._problem(d.Settings(variant="clean_sheet"), p, free=True, guess=perf)
    sol = opti.solve(
        max_iter=1, on_failure="last", verbose=False,
        exact_hessian=False,
    )
    assert sol.stats()["iter_count"] == 1
    assert onp.isfinite(float(sol(outputs["sink_rate"])))
    assert float(sol(outputs["pod_length"])) > 0.05
