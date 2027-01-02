"""Three small decisions of the tail, by numbers: the flat rear face of its adapter (`mount`), the toed-in roots of its ruddervators (`cut`), and how their horns are held on their skins
(`horns`, by `feather.analysis.horn`, which `compute` runs: some minutes)."""

import numpy as np

from feather import geometry as geo
from feather import hardware as hw
from feather import repairs, structure

MM = 1e3
AIR_VISCOSITY = 1.5e-5  # Kinematic [m^2/s]
SUCTION = 0.2  # The most that a blunt base's pressure falls below the air's, over the dynamic pressure, with no boundary layer ahead of it (Hoerner, Fluid-Dynamic Drag, ch. 3: 0.1 to 0.2 for bodies)
BOAT_TAIL = 15.0  # [deg] From the axis: about the steepest that the flow follows


def _area(points) -> float:
    x, y = np.asarray(points, dtype=float).T
    return abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))) / 2


def rear_face(params: dict) -> np.ndarray:
    """The outline of the adapter's rear face, (N, 2) of (y, z) [mm] from the boom's axis."""
    from feather.cad import tail

    section = tail.mount_sections(params, tail._adapter_layout(params)["x_back"])
    u = np.linspace(0, 1, 17)
    right = np.vstack([tail._bezier(section["above"], u[::-1]), section["tip"], tail._bezier(section["below"], u)])
    return np.vstack([right, right[-2:0:-1] * [-1, 1]])


def mount(params: dict, perf: dict) -> dict:
    """
    The rear face's drag and what a fairing behind it would weigh: `ways`, {id: (base [mm^2], drag area by Hoerner and at most [cm^2], mass that it adds [g])}. Hoerner's base drag of a body, on its base's area S, is
    0.029 / (C_f A / S)^0.5, with C_f A the friction's drag area of all that is ahead of it: a thick boundary layer fills the wake. `most` has none: `SUCTION` all over the base.
    """
    from feather.cad import tail

    face, q = rear_face(params), tail._adapter_layout(params)
    S, t, speed = _area(face), tail.panel_thickness(params), float(perf["speed"])
    start, edge = tail.moving_ends(params)
    filled = lambda s: 2 * t * max(q["tip"] - s, 0.0)  # By the two ruddervators' front edges, from `s` out  # noqa: E731
    length = params["x_tail"] - params["x_nose"]
    boundary = 5.0 * (AIR_VISCOSITY * length / speed) ** 0.5
    wall, slope = q["wall"], np.tan(np.radians(BOAT_TAIL))
    shell = lambda perimeter, area: perimeter * (area / np.pi) ** 0.5 / slope / 2 * wall * hw.lw_asa_density * 1e-6  # [g] A cone over `area`, a wall thick  # noqa: E731
    round_ = np.pi * q["outer_radius"] ** 2
    around = float(np.sum(np.linalg.norm(np.diff(np.vstack([face, face[:1]]), axis=0), axis=1)))
    chosen = S - filled(start)
    ways = dict(toed=(chosen, 0.0), square=(S - filled(max(edge, q["tip"])), 0.0), cone=(chosen - round_, shell(2 * np.pi * q["outer_radius"], round_)), boat_tail=(0.0, shell(around, S)))
    friction = hw.pod_friction_drag_area * MM**2
    return dict(ways={k: dict(base=a, drag=1e-2 * 0.029 * a / (friction / S) ** 0.5, most=1e-2 * SUCTION * a, mass=m) for k, (a, m) in ways.items()}, face=S, outline=face, boom=[q["bore_radius"], q["outer_radius"]],
                sheets=[[p.tolist() for p in tail._across(params, params["x_tail"] * MM, [start, q["tip"]], -t / 2)] + [p.tolist() for p in tail._across(params, params["x_tail"] * MM, [q["tip"], start], t / 2)]],
                boundary=boundary * MM, high=float(np.ptp(face[:, 1])), sink_per_area=1e-4 * 0.5 * structure.RHO * speed**3 / (perf["mass"] * hw.g), ballast=repairs.ballast(params, params["x_tail"]), slope=BOAT_TAIL, friction=friction * 1e-2)


def _turned(params: dict, points, deflection: float, side: int = 1) -> np.ndarray:
    """Points (x, y, z) [mm] of the right ruddervator in the panel's flat frame, deflected into the V, in the airplane's axes."""
    from feather.cad import tail

    a, zero = np.radians(deflection), np.array([float(tail.hinge_x(params)), 0, tail.hinge_z(params)])
    p = np.asarray(points, dtype=float) - zero
    p = np.stack([p[:, 0] * np.cos(a) - p[:, 2] * np.sin(a), p[:, 1], p[:, 2] * np.cos(a) + p[:, 0] * np.sin(a)], 1) + zero
    m = tail.panel_matrix(params, side)
    return p @ m[:3, :3].T + m[:3, 3]


def cut(params: dict, perf: dict) -> dict:
    """
    The ruddervators' toed-in roots [mm, deg, cm^2]: where they start at the hinge and at the trailing edge (`start`), the cut's angle to the flow (`angle`), what they gain on a square cut (`gain`, each) and its share of them;
    the gap between the two, both at full throw into the V (`gap`), and the deflection at which they would touch (`touch`); how much of the gap a degree more of throw, or a V a degree steeper on each side, takes (`per_degree`); and the corner that runs on past the
    fixed part without tape (`corner`): how long it is, its lowest frequency [Hz], and how far the air of the dive bends it [mm].
    """
    from feather.cad import tail

    start, edge = tail.moving_ends(params)
    hinge, t = float(tail.hinge_x(params)), tail.panel_thickness(params)
    ys, x_le, chord = tail.planform(params)
    aft = lambda s: float(np.interp(s, ys, x_le + chord))  # noqa: E731
    c_f, half = aft(edge) - hinge, t / 2
    root = [(x, tail.moving_cut(params, x), half) for x in np.linspace(hinge + tail.hinge_gap / 2 + tail.bevel_width(params), aft(edge), 30)]
    root += [(x, tail.moving_cut(params, x), -half) for x in np.linspace(hinge + tail.hinge_gap / 2, aft(edge), 30)]
    gap = lambda throw, q=params: 2 * float(np.min(_turned(q, root, throw)[:, 1]))  # noqa: E731
    throws = np.linspace(tail.travel(params), 60, 351)
    gaps = np.array([gap(v) for v in throws])
    touch = float(throws[np.argmax(gaps < 0)]) if np.any(gaps < 0) else None
    panel = structure.vtail_panel(params, params["vtail_sheet_thickness"])
    loose = (tail.root_stations(params)[1] - start) / MM
    stiff, areal = panel["bending_stiffness"], panel["areal_density"]
    pressure = 0.5 * structure.RHO * perf["dive_speed"] ** 2 * 2.0  # [Pa] Twice the dynamic pressure, across the sheet: more than a flap can have
    gain = (edge - start) * c_f / 2 * 1e-2
    moving = _area(tail.outlines(params)["ruddervator"]) * 1e-2
    reach = 42.0  # [mm] Of the panel, in the picture
    pieces = {k: [[x - hinge, min(s, reach)] if s <= reach else [float(np.interp(reach, ys, x_le if x < hinge - 1 else x_le + chord)) - hinge if abs(x - hinge) > 1 else x - hinge, reach] for x, s in v] for k, v in tail.outlines(params).items()}
    # Seen from behind, both up: each one's root face and its trailing edge
    face = [(hinge + tail.hinge_gap / 2, start, -half), (aft(edge), edge, -half), (aft(edge), edge, half), (hinge + tail.hinge_gap / 2 + tail.bevel_width(params), tail.moving_cut(params, hinge + tail.bevel_width(params)), half)]
    sheet = [(aft(edge), edge, half), (aft(reach), reach, half), (hinge, reach, half), (hinge, start, half)]
    zero = [0, 0, geo.boom_z(params) * MM]
    behind = {k: {name: (_turned(params, pts, throw) - zero)[:, 1:] for name, pts in (("face", face), ("sheet", sheet))} for k, throw in (("up", tail.travel(params)), ("straight", 0.0))}
    return dict(start=[start, edge], angle=float(np.degrees(np.arctan2(edge - start, c_f))), gain=gain, share=gain / (moving - gain), chord=c_f, gap=gap(tail.travel(params)), touch=touch, travel=tail.travel(params),
                per_degree=dict(throw=gap(tail.travel(params)) - gap(tail.travel(params) + 1), v=gap(tail.travel(params)) - gap(tail.travel(params), dict(params, vtail_dihedral=params["vtail_dihedral"] + 1))),
                corner=dict(length=loose * MM, frequency=3.516 / (2 * np.pi) * (stiff / (areal * loose**4)) ** 0.5, bend=MM * pressure * loose**4 / (8 * stiff)), pieces=pieces, behind=behind,
                horn=tail.horn_plan(params) - [hinge, 0], sockets=tail.root_stations(params)[1], reach=reach)


def compute(params: dict, perf: dict) -> dict:
    from feather.analysis import horn

    return horn.study(params)


def data(params: dict, perf: dict, page: dict, saved: dict | None) -> dict:
    from feather.analysis import horn
    from feather.cad import tail

    horns = None
    if saved:
        link = tail.pushrod_loads(params, perf)
        horns = dict(saved, names={k: dict(name=name, minutes=minutes) for k, (name, _, minutes) in horn.WAYS.items()}, foot=tail.horn_foot, arm=tail.horn_hole_arm(params), test=horn.PULL_TEST, stall=horn.SERVO_STALL,
                     air=link["dive_full"], buckling=link["buckling"], reach=horn.reach(), strength=dict(foam=horn.FOAM_TENSION, fin=horn.FIN_STRENGTH, skin=horn.SKIN_STRENGTH), toughness=horn.TOUGHNESS)
    return dict(mount=mount(params, perf), cut=cut(params, perf), horns=horns)
