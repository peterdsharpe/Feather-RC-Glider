"""
The geometry of Feather, built from a dictionary of design parameters.

Every function here works both with numbers and with optimization variables, so the same code
builds the airplane inside the optimization and for analysis and CAD afterwards.

Axes: AeroSandbox geometry axes. x points aft, y to the right, z up. The origin is the leading edge
of the wing's root chord. Lengths are in meters, angles in degrees.

Parameters (keys of `params`):
    span                         Wing span along its surface, tip to tip [m]
    wing_station_eta             The planform's stations (its breaks), as fractions of the half-span, root (0) to
                                 tip (1); fixed for a design: ribs for a built-up wing, panel breaks for a hot-wired
                                 one. Between them the edges are straight (see `make_wing`).
    wing_chords                  At the stations [m]
    wing_twists                  Built-in twist at the stations, nose-up, about the spar [deg]
    spar_x_over_c                The spar's chord fraction, the same at every station [-]
    wing_analysis_eta            Optional: the grid on which the wing is analyzed (`wing_stations`)
    wing_dihedral                Of each half of the wing, which is flat (a "V") [deg]
    wing_airfoil_upper_weights   Kulfan (CST) weights of the wing airfoil, 8 per side
    wing_airfoil_lower_weights
    wing_airfoil_leading_edge_weight
    wing_airfoil_TE_thickness    Trailing-edge thickness over chord [-]
    vtail_scale                  Size of the V-tail panels relative to those of the 2023 design [-]
    vtail_aspect_ratio           Of the two V-tail panels together: span squared over area, both along the
                                 panels [-]
    vtail_dihedral               [deg]
    vtail_incidence              Of both panels, positive with the leading edge up [deg]
    x_nose                       Front face of the motor mount, where the boom starts [m]
    x_tail                       Rear end of the boom [m]
"""

import aerosandbox as asb
import aerosandbox.numpy as np
import numpy as onp

from feather import hardware as hw

wing_n_stations = 11  # Of the analysis grid, by default: closer together toward the tip
boom_z = -8e-3  # Height of the boom's axis below the wing's root chord line [m]
vtail_root_on_boom = 0.7  # The boom ends at this fraction of the V-tail's root chord [-]
# The panels are flat plates about 1% of their chord thick. At the tail's Reynolds number of about 10k, thin
# sections all have nearly the lift slope of a flat plate, and NeuralFoil agrees with XFoil on NACA 0003 (with
# NACA 0002, trims at large deflections fall onto a stalled branch).
vtail_airfoil = asb.Airfoil("naca0003")
# Of the 2023 V-tail, both panels together, along the panels (about 5.5)
vtail_aspect_ratio_2023 = float(
    (2 * hw.vtail_planform["y_le"][-1]) ** 2
    / (2 * np.trapezoid(hw.vtail_planform["chord"], hw.vtail_planform["y_le"]))
)


### The pod, relative to x_nose: the motor sits in front of the mount, the brick on top of the boom and
# the battery below it, as in the 2023 design.
motor_x = -0.3 * 25.4e-3  # Center of the motor
motor_z = boom_z + 8.95e-3  # Axis of the motor, above the boom so that its bolts clear it (2023 mount)
propeller_x = -0.7 * 25.4e-3
battery_x = 2.0 * 25.4e-3  # Center of the battery
brick_x = 2.65 * 25.4e-3  # Center of the brick
pod_length = 88e-3  # From x_nose to the end of the brick
pod_width = hw.brick_size[1]
pod_height = 22e-3  # Brick, boom, battery and the printed mount between them
pod_clearance = 5e-3  # Between the end of the pod and the wing's leading edge, which the brick would hit


def make_wing_airfoil(params: dict) -> asb.KulfanAirfoil:
    return asb.KulfanAirfoil(
        name="Feather wing",
        upper_weights=params["wing_airfoil_upper_weights"],
        lower_weights=params["wing_airfoil_lower_weights"],
        leading_edge_weight=params["wing_airfoil_leading_edge_weight"],
        TE_thickness=params["wing_airfoil_TE_thickness"],
    )


def wing_breaks(params: dict):
    """The planform's stations, as fractions of the half-span, root to tip: where its edges may kink."""
    return onp.asarray(params["wing_station_eta"], dtype=float)


def wing_stations(params: dict):
    """
    The wing's analysis grid, as fractions of the half-span, root to tip: its cross-sections in the
    aerodynamics, and the stations at which `feather.structure` integrates. It is params["wing_analysis_eta"]
    (by default `wing_n_stations`, closer together toward the tip) with the planform's breaks added, so that
    the straight edges between the breaks, and so the ruled panels, are represented exactly.
    """
    grid = params.get("wing_analysis_eta")
    grid = onp.asarray(np.sinspace(0, 1, wing_n_stations, reverse_spacing=True) if grid is None else grid, dtype=float)
    if "wing_station_eta" not in params:
        return grid
    grid = onp.union1d(grid, wing_breaks(params))
    return grid[onp.concatenate([[True], onp.diff(grid) > 1e-9])]


def _between_breaks(params: dict, values, eta=None):
    """`values` at the planform's breaks, interpolated linearly to `eta` (default: `wing_stations`)."""
    breaks = wing_breaks(params)
    eta = wing_stations(params) if eta is None else onp.atleast_1d(onp.asarray(eta, dtype=float))
    weights = onp.stack([onp.interp(eta, breaks, row) for row in onp.eye(len(breaks))], axis=1)
    if not np.is_casadi_type(values):
        values = np.array(values, dtype=float)
    return np.dot(weights, values)


def wing_chords(params: dict, eta=None):
    """The chords [m] at the wing's stations (`wing_stations`), or at fractions `eta` of the half-span."""
    return _between_breaks(params, params["wing_chords"], eta)


def wing_twists(params: dict, eta=None):
    """The built-in twist [deg, nose-up] at the wing's stations (`wing_stations`), or at `eta`."""
    return _between_breaks(params, params["wing_twists"], eta)


def spar_x(params: dict):
    """
    The x of the spar [m]: one straight, unswept line, at `spar_x_over_c` of every chord. The root's
    leading edge is the origin, so it runs at that fraction of the root chord.
    """
    return params["spar_x_over_c"] * params["wing_chords"][0]


def wing_leading_edge_x(params: dict, chord):
    """The x of the leading edge [m] where the chord is `chord`: the spar runs at `spar_x_over_c` of it."""
    return spar_x(params) - params["spar_x_over_c"] * chord


def wing_roughness(params: dict):
    """
    Of the planform's breaks: the sums of the squared second differences of the chords over the root chord
    [-], and of the twists [deg^2]. Each is zero for edges and twist that run straight across the breaks; a
    smoothing term for the optimization's objective.
    """
    def second_differences(v):
        v = v if np.is_casadi_type(v) else np.array(v, dtype=float)
        return v[2:] - 2 * v[1:-1] + v[:-2]

    chords = params["wing_chords"]
    return (
        np.sum((second_differences(chords) / chords[0]) ** 2),
        np.sum(second_differences(params["wing_twists"]) ** 2),
    )


def resample_wing(params: dict, eta) -> dict:
    """
    `params` with the planform's breaks moved to `eta` (root 0 to tip 1), say the 3-5 panel breaks of a
    hot-wired wing: the chords and twists there linearly from the old breaks, and the spar's diameters at the
    new stations (`wing_stations`, which hold the new breaks) those of the tube that runs there, each tube
    running from its station to the next at that station's diameter; none past the old spar's end.
    """
    eta = onp.asarray(eta, dtype=float)
    out = dict(params)
    out.update(
        wing_station_eta=eta.tolist(),
        wing_chords=onp.asarray(wing_chords(params, eta), dtype=float).ravel().tolist(),
        wing_twists=onp.asarray(wing_twists(params, eta), dtype=float).ravel().tolist(),
    )
    old, diameters = wing_stations(params), onp.asarray(params["spar_diameters"], dtype=float)
    new = wing_stations(out)
    index = onp.searchsorted(old, new + 1e-9) - 1
    out["spar_diameters"] = onp.where(new <= spar_end(params) + 1e-9, diameters[index], 0.0).tolist()
    return out


def migrate_planform(params: dict, shift=None) -> dict:
    """
    `params` of a design saved with the old planform (`wing_root_chord`, `wing_taper`, `wing_rounding`: a
    straight trailing edge, a straight taper plus an elliptic term that rounds the tip) in the new one: its
    breaks at the old cross-sections (`wing_n_stations`), the old chords there, no twist, and the spar at 30%
    of every chord, where the old one ran at the root.

    The old wing's quarter-chord line swept back, toward its straight trailing edge. With the same chords about
    the straight spar, its leading edge moves forward by (1 - f) (c_root - c) at each station, and the wing's
    aerodynamic centre (the area-weighted quarter chord) by (1 - f) (c_root - MAC), with MAC the integral of
    c^2 over that of c: 51 mm on the 2026 design. The body, the tail and the ballast (`x_nose`, `x_tail`,
    `ballast_x`) move forward as much, so that the wing sits where it did on them, or by `shift` [m] if given
    (the designs in designs/ moved so as to keep their static margin: about 5 mm more on the 2026 design, as
    AeroBuildup moves the neutral point further than the area-weighted quarter chord when the sweep goes).
    """
    if "wing_chords" in params:
        return params
    out = {k: v for k, v in params.items() if k not in ("wing_root_chord", "wing_taper", "wing_rounding")}
    eta = onp.asarray(np.sinspace(0, 1, wing_n_stations, reverse_spacing=True), dtype=float)
    fraction = 1 - params["wing_taper"] * eta - params["wing_rounding"] * (1 - (1 - eta**2 + 1e-16) ** 0.5)
    chords = params["wing_root_chord"] * fraction
    f = 0.3
    mac = onp.trapezoid(chords**2, eta) / onp.trapezoid(chords, eta)
    shift = (1 - f) * (chords[0] - mac) if shift is None else shift
    out.update(
        wing_station_eta=eta.tolist(),
        wing_chords=chords.tolist(),
        wing_twists=[0.0] * len(eta),
        spar_x_over_c=f,
        **{k: params[k] - shift for k in ("x_nose", "x_tail", "ballast_x") if k in params},
    )
    return out


def spar_end(params: dict) -> float:
    """Where the spar ends, as a fraction of the half-span: at the outermost station that has one."""
    diameters = onp.asarray(params["spar_diameters"], dtype=float)
    return float(wing_stations(params)[onp.flatnonzero(diameters > 0)[-1]])


def wing_point(params: dict, eta, x):
    """
    The point at fraction `eta` of the half-span (right half) and at `x` along the root chord's direction
    in the wing's own plane, before the dihedral. Returns [x, y, z].
    """
    y = eta * params["span"] / 2
    return [
        x,
        y * np.cosd(params["wing_dihedral"]),
        y * np.sind(params["wing_dihedral"]),
    ]


def make_wing(params: dict, twist=None, deflection=None) -> asb.Wing:
    """
    The wing: two flat halves, one airfoil throughout, scaled to the chords at the wing's stations
    (`wing_stations`), with straight edges between the planform's breaks. The spar is one straight, unswept
    line at `spar_x` (`spar_x_over_c` of every chord): each station's leading edge is f c ahead of it and its
    trailing edge (1 - f) c behind, so the panels between breaks are ruled surfaces.

    Each section turns about the spar by its built-in twist (`wing_twists`), as the jig sets it, so the spar
    stays straight. In flight the wing bends and twists under its loads: `twist` [deg, nose-up] and
    `deflection` [m, up, normal to the wing] at each station, from `feather.structure`, add to its shape then;
    it twists about the spar too.
    """
    airfoil = make_wing_airfoil(params)
    f = params["spar_x_over_c"]
    chords = wing_chords(params)
    twists = wing_twists(params)
    up = [0, -np.sind(params["wing_dihedral"]), np.cosd(params["wing_dihedral"])]
    xsecs = []
    for i, eta in enumerate(wing_stations(params)):
        total_twist = twists[i] if twist is None else twists[i] + twist[i]
        ahead = f * chords[i]  # Of the spar, along the chord
        xyz_le = wing_point(params, eta, wing_leading_edge_x(params, chords[i]) + ahead * (1 - np.cosd(total_twist)))
        lift = ahead * np.sind(total_twist) + (0 if deflection is None else deflection[i])  # Along `up`
        xsecs.append(
            asb.WingXSec(
                xyz_le=[xyz_le[j] + lift * up[j] for j in range(3)],
                chord=chords[i],
                twist=total_twist,
                airfoil=airfoil,
            )
        )
    return asb.Wing(name="Wing", symmetric=True, xsecs=xsecs)


def boom_diameters(params: dict, along):
    """
    The tail boom's outer and inner diameters [m] at `along` (0 at the nose, 1 at the tail): a tube like
    the one on hand (`hardware`), its diameters scaled by params["boom_scale"] and its walls as thick.
    """
    outer = params["boom_scale"] * (
        hw.boom_outer_diameter_front + along * (hw.boom_outer_diameter_rear - hw.boom_outer_diameter_front)
    )
    wall = hw.boom_wall_front + along * (hw.boom_wall_rear - hw.boom_wall_front)
    return outer, outer - 2 * wall


def vtail_scales(params: dict) -> tuple:
    """
    The chordwise and spanwise scale factors [-] of the V-tail panels, relative to the 2023 panels:
    `vtail_scale` sets their size and `vtail_aspect_ratio` stretches them along their span.
    """
    stretch = (params["vtail_aspect_ratio"] / vtail_aspect_ratio_2023) ** 0.5
    return params["vtail_scale"] / stretch, params["vtail_scale"] * stretch


_hinge_slope_2023, _hinge_x0_2023 = onp.polyfit(
    hw.vtail_planform["y_le"],
    onp.array(hw.vtail_planform["x_le"]) + hw.vtail_hinge_x_over_c * onp.array(hw.vtail_planform["chord"]),
    1,
)  # The hinge line of the 2023 panel: the least-squares straight line through `vtail_hinge_x_over_c` of the chord


def vtail_hinge_fractions(planform: dict = hw.vtail_planform):
    """
    The ruddervator's hinge at each station of a V-tail panel's planform (in the 2023 panel's units, as
    `hardware.vtail_planform`, perhaps with the ruddervator's root station added, as `make_vtail` does), as a
    fraction of the local chord [-]: on one straight line, the least-squares line through
    `hardware.vtail_hinge_x_over_c` of the measured stations' chords. A tape hinge is straight; at a fixed
    fraction of a curved panel's chord it was not (off by up to 1.35 mm on the 2026 design's tail). The scaling
    of `vtail_scales` keeps a straight line straight, so the fractions hold at any scale. 2023 stations:
    0.59, 0.60, 0.64, 0.63, 0.60 and, at the tip, 0.47.
    """
    y, x, chord = (np.array(planform[k]) if not np.is_casadi_type(planform[k]) else planform[k] for k in ("y_le", "x_le", "chord"))
    return (_hinge_slope_2023 * y + _hinge_x0_2023 - x) / chord


def vtail_moving_root(params: dict):
    """
    Where each ruddervator starts, along the panel's span from the boom axis [m]: past the mount (the boom,
    the sleeve's wall and the panel's root tab), and far enough out that, deflected `hw.ruddervator_travel`
    into the V, its root trailing edge clears the plane of symmetry, and so the other ruddervator, by
    `hw.ruddervator_gap` (as feather/cad/tail.py builds it).
    """
    sx, _ = vtail_scales(params)
    y_fixed = (
        boom_diameters(params, 1.0)[0] / 2 + hw.vtail_mount_bore_clearance + hw.vtail_mount_wall + hw.vtail_tab_depth
    )
    x_hinge = sx * _hinge_x0_2023
    aft = sx * hw.vtail_planform["chord"][0] - x_hinge
    skin = hw.vtail_skins.get(params.get("vtail_skin")) or dict(thickness=0)
    t, travel = params["vtail_sheet_thickness"] + 2 * skin["thickness"], hw.ruddervator_travel
    incidence, dihedral = params["vtail_incidence"], params["vtail_dihedral"]
    x = x_hinge + aft * np.cosd(travel) - t / 2 * np.sind(travel)
    z = aft * np.sind(travel) + t / 2 * np.cosd(travel)
    z = z * np.cosd(incidence) - x * np.sind(incidence)  # Negative incidence lifts the trailing edge into the V
    return np.fmax(y_fixed, (z * np.sind(dihedral) + hw.ruddervator_gap) / np.cosd(dihedral))


def make_vtail(params: dict) -> asb.Wing:
    """
    The V-tail: panels of the 2023 shape, scaled as `vtail_scales` says, with ruddervators.

    Each panel has one control surface behind a tape hinge, from `vtail_moving_root` to the tip. Moving both
    the same way is "Elevator" and moving them opposite ways is "Rudder"; AeroBuildup adds the two.
    """
    sx, sy = vtail_scales(params)
    planform = dict(hw.vtail_planform)
    # A section where the ruddervator starts, between the root and the first measured station
    y_moving = vtail_moving_root(params) / sy
    fraction = y_moving / planform["y_le"][1]
    planform = {
        k: [v[0], v[0] + fraction * (v[1] - v[0]), *v[1:]] if k != "y_le" else [v[0], y_moving, *v[1:]]
        for k, v in planform.items()
    }
    root_chord = sx * planform["chord"][0]
    x_le_root = params["x_tail"] - vtail_root_on_boom * root_chord
    n = len(planform["chord"])
    hinge = [(_hinge_slope_2023 * planform["y_le"][i] + _hinge_x0_2023 - planform["x_le"][i]) / planform["chord"][i] for i in range(n)]
    xsecs = []
    for i in range(n):
        y = sy * planform["y_le"][i]
        xsecs.append(
            asb.WingXSec(
                xyz_le=[
                    x_le_root + sx * planform["x_le"][i],
                    y * np.cosd(params["vtail_dihedral"]),
                    boom_z + y * np.sind(params["vtail_dihedral"]),
                ],
                chord=sx * planform["chord"][i],
                twist=params["vtail_incidence"],
                airfoil=vtail_airfoil,
                control_surfaces=[
                    asb.ControlSurface(
                        name="Elevator",
                        symmetric=True,
                        hinge_point=hinge[i],
                    ),
                    asb.ControlSurface(
                        name="Rudder",
                        symmetric=False,
                        hinge_point=hinge[i],
                    ),
                ]
                if 0 < i < n - 1
                else [],
            )
        )
    return asb.Wing(name="V-tail", symmetric=True, xsecs=xsecs)


def make_fuselage(params: dict) -> asb.Fuselage:
    """
    The pod and the tail boom, as one body: the motor, a rounded box around the brick and the battery,
    and the tapered boom behind it.
    """
    x_nose = params["x_nose"]
    x_tail = params["x_tail"]
    r_motor = hw.motor_diameter / 2

    def boom_radius(x):  # The boom tapers linearly from the nose to the tail
        return boom_diameters(params, (x - x_nose) / (x_tail - x_nose))[0] / 2

    def circle(x, r, z=boom_z):
        return asb.FuselageXSec(xyz_c=[x, 0, z], radius=r)

    def box(x):
        return asb.FuselageXSec(
            xyz_c=[x, 0, boom_z], width=pod_width, height=pod_height, shape=3
        )

    x_motor_front = x_nose + motor_x - hw.motor_length / 2
    x_pod_end = x_nose + pod_length
    return asb.Fuselage(
        name="Pod and boom",
        xsecs=[
            circle(x_motor_front, 0.6 * r_motor, motor_z),
            circle(x_motor_front + 3e-3, r_motor, motor_z),
            circle(x_nose, r_motor, motor_z),
            box(x_nose + 25e-3),
            box(x_pod_end),
            circle(x_pod_end + 20e-3, boom_radius(x_pod_end + 20e-3)),
            circle(x_tail, boom_radius(x_tail)),
        ],
    )


def make_airplane(params: dict) -> asb.Airplane:
    wing = make_wing(params)
    return asb.Airplane(
        name="Feather",
        wings=[wing, make_vtail(params)],
        fuselages=[make_fuselage(params)],
        s_ref=wing.area(),
        c_ref=wing.mean_aerodynamic_chord(),
        b_ref=wing.span(),
    )


def spar_ends(params: dict):
    """
    The two ends of the right half of the wing spar: a straight carbon tube from the root to `spar_end`,
    along `spar_x`, on the airfoil's mean line at both ends. Returns (root, end), each [x, y, z].
    """
    end = spar_end(params)
    chord_root, chord_end = params["wing_chords"][0], wing_chords(params, end)[0]
    camber = make_wing_airfoil(params).local_camber(params["spar_x_over_c"])
    up = [0, -np.sind(params["wing_dihedral"]), np.cosd(params["wing_dihedral"])]  # Normal to the wing

    def on_mean_line(eta, chord):
        point = wing_point(params, eta, spar_x(params))
        return [point[i] + camber * chord * up[i] for i in range(3)]

    return on_mean_line(0, chord_root), on_mean_line(end, chord_end)
