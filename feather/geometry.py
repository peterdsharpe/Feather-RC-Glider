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
    wing_twists                  Built-in twist at the stations, nose-up, about the spar [deg], from the boom's axis: the root's is the wing's angle on the boom
    spar_x_over_c                The spar's chord fraction, the same at every station [-]
    wing_analysis_eta            Optional: the grid on which the wing is analyzed (`wing_stations`)
    wing_dihedral                Of each half of the wing, which is flat (a "V") [deg]
    wing_airfoil_upper_weights   Kulfan (CST) weights of the wing airfoil, 8 per side
    wing_airfoil_lower_weights
    wing_airfoil_leading_edge_weight
    wing_airfoil_TE_thickness    Trailing-edge thickness over chord [-]
    wing_tip_airfoil_upper_weights, wing_tip_airfoil_lower_weights, wing_tip_airfoil_leading_edge_weight,
    wing_tip_airfoil_TE_thickness
                                 Optional: the tip's airfoil, likewise; each station's is blended linearly in eta
                                 from the root's (`wing_airfoil_at`). Without them, the root's airfoil throughout.
    vtail_chords                 Of each V-tail panel at `vtail_stations` [m]
    vtail_panel_span             Of each V-tail panel, along it from the boom axis [m]
    vtail_tip_sheet_thickness    Optional: of the V-tail's core at the tip, sanded thinner from the boom's axis on (`vtail_core_thickness`) [m]
    vtail_nose_length            Optional: how far back from the front edge the V-tail's sheet is sanded, to a half ellipse [m] (`vtail_section`)
    vtail_rear_taper             Optional: how far ahead of the trailing edge the sanding of its rear starts [m]
    vtail_hinge_fraction         Of each V-tail chord ahead of the ruddervators' straight hinge line [-]: a number, or one at each of
                                 `vtail_stations`, where the panel's two edges are independent lines (`vtail_hinge_fraction`)
    vtail_travel                 Optional: of each ruddervator, either way [deg] (`ruddervator_travel`)
    horn_arm                     Optional: of the pushrod's hole in each horn, from the hinge [m] (`horn_arm`)
    vtail_adapter_wall           Of the printed tail adapter (`vtail_adapter`) [m]
    vtail_tab_depth              Of each panel's root tab in its socket in the adapter [m]
    vtail_dihedral               [deg]
    vtail_incidence              Of both panels, positive with the leading edge up [deg]
    boom_drop                    Optional: how far the boom's axis lies below the root's chord line at the spar [m]; `hardware.boom_drop` without it
    x_nose                       Front face of the motor mount, where the boom starts [m]
    motor_down, motor_right      How far the shaft's front leans down and to the right (`motor_turn`); 0 if absent [deg]
    x_tail                       Rear end of the boom [m]
"""

import aerosandbox as asb
import aerosandbox.numpy as np
import numpy as onp
from scipy.special import comb

from feather import hardware as hw
from feather.transition import TailSection, has_sheet_tail

wing_n_stations = 11  # Of the analysis grid, by default: closer together toward the tip
vtail_n_stations = 6  # Of each V-tail panel, root to tip
# A thin section: in the air of the 2023 design, whose panels are printed, and only an outline (for drawings, areas and masses) of those cut from sheet, which have `vtail_section`
vtail_airfoil = asb.Airfoil("naca0003")
# Of the 2023 V-tail, both panels together, along the panels (about 5.5)
vtail_aspect_ratio_2023 = float(
    (2 * hw.vtail_planform["y_le"][-1]) ** 2
    / (2 * onp.trapezoid(hw.vtail_planform["chord"], hw.vtail_planform["y_le"]))
)


### The pod, relative to x_nose: the propeller and the motor in its spinner ahead, the boom along the pod's bottom, the brick on its tray
# on top of the boom, and the battery on a shelf over the brick, under a hatch in the pod's top (sizes in `pod_box`, built in feather/cad/pod.py). Above, for
# it is changed with the airplane upright: gravity holds the cell on its shelf, no landing touches the hatch, and the belly is whole.
motor_x = -0.3 * 25.4e-3  # Center of the motor
motor_over_boom = 9e-3  # Axis of the motor: so far over the boom's that the pod stands centered behind the spinner, its top and its bottom swelling alike (judged)
propeller_x = -0.7 * 25.4e-3  # Of the rigid propeller of before 2026-12-27
spinner_diameter = 25.5e-3  # A hollow cone that encloses the motor; printed, as wide as HyperFlight's SG-SPINNER [HF]
spinner_length = 18e-3  # Of its cone (judged from HyperFlight's photographs: some 0.7 of its diameter)
spinner_gap = 0.8e-3  # Between its rim, which turns, and the pod's front (judged)
pod_front_radius = spinner_diameter / 2 - 1.55e-3  # The pod stands this far inside the spinner's rim: just behind it the folded blades' trailing
# edges reach in to 11 mm from the axis, and on a pod as wide as the spinner they would stand off at 31 deg, not 17 (feather/cad/pod.py, `fold_angle`)
boom_front = 12.0e-3  # Where the boom starts, in the motor mount's socket: as soon as the shell, which starts round the motor, is deep enough for it
battery_front = 17.0e-3  # Where the cell's front stands, whatever its size, against the motor mount: the CG repeats at each change
battery_room = 6e-3  # Behind the longest cell, for a fingertip, its lead, and to trim the CG (judged)
battery_plugs = 16e-3  # Of the pod's full height behind the brick, for the cell's plugs in their scoop, however short the cell (judged)
battery_sill = 2.0e-3  # Of the hatch's lower edge over the shelf: the cell stands out of its opening, to be held by its sides (judged)
brick_x = 27.2e-3 + hw.brick_size[0] / 2  # Center of the brick: far enough aft for the motor's leads ahead of it
pod_tray = 1e-3  # Printed floor under the brick, beside the boom and level with its top
pod_shelf = 0.8e-3  # Printed floor under the cell, over the brick
pod_shelf_gap = 0.5e-3  # Of air between the brick and the shelf (judged)
pod_velcro = 3.0e-3  # Of hook and loop, engaged, in pockets of the shelf ahead of the brick and behind it, so that the cell lies on the shelf itself (judged: MEASURE it; thin kinds have 2, or 0.84 and last some 25 closings)
pod_fit_clearance = 0.1e-3  # Radial, of bores on the boom
wing_mount_front = 0.025  # Where the wing's mount starts, over the root's chord, behind its leading edge (feather/cad/wing_mount.py)
wing_mount_slide = 0.01  # How far it slides on the boom, either way, to set the CG before it is glued: the shell ends that far ahead of it
pod_brick_tape = 1.0e-3  # Foam tape under the brick, whose lower side has solder joints
pod_room = 0.6e-3  # Over the cell, and beside the tray, to the shell (judged)
pod_front_sections = 14  # Of `pod_xsecs`, up to where the shell is full
pod_shape = 4.0  # The shell's superellipse exponent round the brick and the cell: 2 is round (judged: at 4 the box is smallest, `pod_box`)
pod_corner = 0.55  # Where the corners of a cell as wide as the brick stand on it: (y / half width)^shape there (judged: near the least perimeter)
pod_swell = (20e-3, 12e-3, 26e-3)  # From the motor's plate to where the shell's top, its bottom and its sides are full: over the cell's front, under the boom's, and beside the brick
# The mean slope of the boat-tail's upper side, behind the cell; its steepest is 1.5 times it. The flow is laminar (Re 16,000 to
# 25,000 on the pod's length) and leaves any useful boat-tail before its end (Thwaites's method): a longer
# one only makes the wake smaller. 15.4 deg, as the pod has to end ahead of the wing's mount (judged)
# The wake runs over the middle 40 mm of the wing, 3.6% of its lift. By strip theory, with the deficit of the pod's drag spread over the wake (5% less speed) and that strip turbulent from its front on, it costs some 0.5 mm/s of
# sink (0.2 to 0.9), and within 0.1 as much behind a pod 4 mm taller or with its cell under the boom; what the flow leaves behind the boat-tail drags some 0.4 mm/s more (0.2 to 0.6, Hoerner's base drag)
pod_boat_tail_deg = 15.4


def boom_z(params: dict):
    """z of the boom's axis [m], `boom_drop` below the root's chord line at the spar, about which the root turns to the wing's angle on the boom (wing_twists[0]). Pod, motor and tail go with it."""
    return -params.get("boom_drop", hw.boom_drop)


def wing_pylon_height(params: dict):
    """Of the pylon's strut from its sleeve to the wing [m], at its rear end with the wing level. The mean along it is 2.9 mm less, within 0.3 mm at any angle of the wing, which turns about the spar."""
    return hw.wing_pylon_height + (-boom_z(params) - hw.boom_drop)


def motor_z(params: dict):
    """z of the motor's axis where it meets its plate [m]."""
    return boom_z(params) + motor_over_boom


def motor_turn(params: dict, share=1.0):
    """
    The rotation (3 x 3) of the motor and all that is square to its shaft, about where the shaft's axis meets its plate at x_nose, by `share` of the design's
    `motor_down` and `motor_right`: as the simulator tilts it, down first. The propeller's pull is along minus its first column.
    """
    down, right = (np.radians(share * float(params.get(key) or 0.0)) for key in ("motor_down", "motor_right"))
    (cd, sd), (cr, sr) = ((np.cos(a), np.sin(a)) for a in (down, right))
    return np.array([[cr * cd, sr, -cr * sd], [-sr * cd, cr, sr * sd], [sd, 0.0, cd]])


def pod_turn_share(x):
    """How much of the motor's lean (`motor_turn`) the pod's cross-section `x` [m] behind x_nose has: all of it at its front, square to the shaft behind the
    spinner's rim, and none from the cell's front on."""
    return 1 - _ease(np.fmax(np.fmin(x / battery_front, 1), 0))


def battery_x(params: dict):
    """The battery's center, relative to x_nose [m]: its front against the motor mount."""
    return battery_front + hw.battery(params)["size"][0] / 2


def pod_levels(params: dict) -> dict:
    """
    The heights over the boom's axis [m] of what the pod holds: `brick` and `cell`, each its bottom and its top, `tray` and `shelf`, the tops of their floors, `pocket`, of the
    floors under the hook and loop, `sill`, the hatch's lower edge, and `bottom`, of the sleeves on the boom (negative).
    """
    tray = boom_diameters(params, 0.0)[0] / 2
    brick = (tray + pod_brick_tape, tray + pod_brick_tape + hw.brick_size[2])
    shelf = brick[1] + pod_shelf_gap + pod_shelf
    cell = (shelf, shelf + hw.battery(params)["size"][2])
    return dict(tray=tray, brick=brick, shelf=shelf, pocket=shelf - pod_velcro, cell=cell, sill=shelf + battery_sill, bottom=-(boom_diameters(params, 0.0)[0] / 2 + pod_fit_clearance + hw.pod_slot_wall))


def pod_box(params: dict) -> dict:
    """
    The shell round the brick and the cell, and how far it runs. Inside its wall it is a superellipse of exponent `pod_shape`, on which the lower corners of the brick's
    tray and the cell's upper ones stand, and the boom's sleeves at its bottom. Relative to x_nose and to the boom's axis [m]:
    x0 (where it is full), x1 (the brick's tray ends, and the sides begin to close), x2 (near the cell's end, or the plugs': the top and the bottom begin to), x3 (the shell's end, on the boom);
    half_width, top and bottom (of the shell, both positive) and end_radius, at x3.
    """
    n, shell, wall = pod_shape, hw.pod_shell_thickness, hw.pod_slot_wall
    cells = hw.battery(params)["shapes"]
    at = pod_levels(params)
    x1 = brick_x + hw.brick_size[0] / 2 + wall
    x2 = np.softmax(x1 + battery_plugs, battery_front + cells[0][0] - 3.5e-3, softness=1e-3)  # The longest
    low, widest = at["bottom"], cells[-1][1] / 2 / pod_corner ** (1 / n)
    tray_width, tray_low = hw.brick_size[1] / 2 + wall + pod_fit_clearance, at["tray"] - pod_tray

    def reach(y, a):  # Of the superellipse over its half height, at y; and across it, over its half width, at z
        return (1 - (y / a) ** n) ** (1 / n)

    a = np.softmax(tray_width, widest, softness=0.5e-3)
    for _ in range(3):  # Each makes the other a little larger
        heights = [(at["shelf"] + H + pod_room - low) / (1 + reach(W / 2, a)) for _, W, H in cells]
        b = heights[0] if len(cells) == 1 else np.softmax(*heights, softness=0.05e-3)
        center = low + b
        a = np.softmax(tray_width / reach(center - tray_low, b), widest, softness=0.5e-3)
    top, bottom = center + b, b - center
    # Where it ends, its bore on the boom and its wall, printed whole: a turn of tape covers the edge
    r_end = boom_diameters(params, x2 / (params["x_tail"] - params["x_nose"]))[0] / 2 + pod_fit_clearance + shell
    x3 = x2 + (top + shell - r_end) / np.tand(pod_boat_tail_deg)
    return dict(x0=max(pod_swell), x1=x1, x2=x2, x3=x3, half_width=a + shell, top=top + shell, bottom=bottom + shell, end_radius=r_end)


def _ease(f):
    """From 0 to 1 as f goes from 0 to 1, level at both ends."""
    return f**2 * (3 - 2 * f)


def pod_size(params: dict) -> dict:
    """
    The pod's box round the brick on top of the boom and the cell on its shelf over it, in its printed shell (`pod_box`). Returns
    [m]: length (from x_nose to the end of the cell's room), end (of the shell, on the boom), width, height, z_top and z_bottom
    (of the shell).
    """
    L = hw.battery(params)["shapes"][0][0]  # The longest kind
    box = pod_box(params)
    return dict(
        length=battery_front + L + battery_room,
        end=box["x3"],
        width=2 * box["half_width"],
        height=box["top"] + box["bottom"],
        z_top=boom_z(params) + box["top"],
        z_bottom=boom_z(params) - box["bottom"],
    )


def make_wing_airfoil(params: dict) -> asb.KulfanAirfoil:
    return asb.KulfanAirfoil(
        name="Feather wing",
        upper_weights=params["wing_airfoil_upper_weights"],
        lower_weights=params["wing_airfoil_lower_weights"],
        leading_edge_weight=params["wing_airfoil_leading_edge_weight"],
        TE_thickness=params["wing_airfoil_TE_thickness"],
    )


def upper_curvature(airfoil: asb.KulfanAirfoil, x_over_c, lower=False):
    """
    The second derivative d2y/dx2 [1/chord] of the airfoil's upper side (or its `lower` one) at `x_over_c` (numbers inside 0 to 1): negative where
    the upper side bulges outward, positive where it is hollow; of the lower side the other way round. Exact, and linear in the airfoil's weights: each term of a Kulfan
    surface is a constant times x^a (1 - x)^b. (AeroSandbox has it as `KulfanAirfoil.curvature` from its commit 134ba065 on.)
    """
    x = onp.asarray(x_over_c, dtype=float)[:, None]
    n = np.length(airfoil.upper_weights) - 1
    k = onp.arange(n + 1)
    a = onp.append(k + airfoil.N1, 1.0)  # The last term is Kulfan's leading-edge modification
    b = onp.append(n - k + airfoil.N2, n + 1.5)
    terms = onp.append(comb(n, k), 1.0) * x**a * (1 - x) ** b
    terms = terms * (a * (a - 1) / x**2 - 2 * a * b / (x * (1 - x)) + b * (b - 1) / (1 - x) ** 2)
    return np.dot(terms, np.concatenate([airfoil.lower_weights if lower else airfoil.upper_weights, np.reshape(np.array(airfoil.leading_edge_weight), (1,))]))


TIP_AIRFOIL_KEYS = tuple(f"wing_tip_airfoil_{k}" for k in ("upper_weights", "lower_weights", "leading_edge_weight", "TE_thickness"))


def has_tip_airfoil(params: dict) -> bool:
    """Whether the design has a tip airfoil of its own (`wing_airfoil_at`)."""
    return TIP_AIRFOIL_KEYS[0] in params


def wing_airfoil_at(params: dict, eta):
    """
    The wing's airfoil at fraction `eta` of the half-span (a number: an airfoil; an array: a list, one at each): its
    Kulfan parameters (the upper and lower weights, the leading-edge weight and the trailing-edge thickness) blended
    linearly from the root's (`make_wing_airfoil`, eta 0) to the tip's (params["wing_tip_airfoil_..."], eta 1). So
    the surfaces, and the thickness at any chord fraction, are blended linearly too: the Kulfan surface is linear in
    its parameters. A design without a tip airfoil has the root's airfoil, this very object, at every station.
    """
    root = make_wing_airfoil(params)
    scalar = np.is_symbolic(eta) or onp.ndim(eta) == 0  # A number or an expression (`wing_centroid_eta`)
    etas = [eta] if scalar else list(onp.ravel(onp.asarray(eta, dtype=float)))
    if not has_tip_airfoil(params):
        airfoils = [root] * len(etas)
    else:
        def blend(key, e):
            r, t = (v if np.is_symbolic(v) else onp.asarray(v, dtype=float)
                    for v in (params[f"wing_airfoil_{key}"], params[f"wing_tip_airfoil_{key}"]))
            return (1 - e) * r + e * t

        airfoils = [
            asb.KulfanAirfoil(
                name="Feather wing" if np.is_symbolic(e) else f"Feather wing at eta {float(e):.3f}",
                **{key: blend(key, e) for key in ("upper_weights", "lower_weights", "leading_edge_weight", "TE_thickness")},
            )
            for e in etas
        ]
    return airfoils[0] if scalar else airfoils


def wing_centroid_eta(params: dict):
    """The fraction of the half-span at the planform's centroid of area: of the chords, straight between the
    planform's breaks, exactly (the integrals of c and of c eta over each panel)."""
    eta, c = wing_breaks(params), params["wing_chords"]
    area = moment = 0
    for k in range(len(eta) - 1):
        a, b = eta[k], eta[k + 1]
        area = area + (b - a) * (c[k] + c[k + 1]) / 2
        moment = moment + (b - a) / 6 * (c[k] * (2 * a + b) + c[k + 1] * (a + 2 * b))
    return moment / area


def per_station(function, airfoils):
    """
    `function(airfoil)` (a dict of numbers, expressions, and dicts, lists and tuples of them) for each station's airfoil
    in `airfoils` (`wing_airfoil_at`), each leaf stacked into an array along the stations; just `function(airfoil)`,
    with no stacking, where all the stations share one airfoil, as a wing without a tip airfoil does.
    """
    if all(a is airfoils[0] for a in airfoils):
        return function(airfoils[0])
    results = {}
    values = [results.setdefault(id(a), function(a)) for a in airfoils]

    def stack(items):
        first = items[0]
        if isinstance(first, dict):
            return {k: stack([item[k] for item in items]) for k in first}
        if isinstance(first, (list, tuple)):
            return type(first)(stack([item[i] for item in items]) for i in range(len(first)))
        if any(np.is_symbolic(item) for item in items):
            return np.concatenate([np.reshape(item, (1,)) if np.is_symbolic(item) else onp.reshape(onp.asarray(item, dtype=float), (1,))
                                   for item in items])
        if isinstance(first, (int, float, onp.ndarray, onp.generic)):
            return onp.array([float(item) for item in items])
        return first  # Not a number (a name, a setting): the same at every station

    return stack(values)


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
    if not np.is_symbolic(values):
        values = np.array(values, dtype=float)
    return np.dot(weights, values)


def wing_chords(params: dict, eta=None):
    """The chords [m] at the wing's stations (`wing_stations`), or at fractions `eta` of the half-span."""
    return _between_breaks(params, params["wing_chords"], eta)


def wing_twists(params: dict, eta=None):
    """The built-in twist [deg, nose-up] at the wing's stations (`wing_stations`), or at `eta`."""
    return _between_breaks(params, params["wing_twists"], eta)


def wing_line_x_over_c(params: dict):
    """
    The fraction of every chord at which the planform's straight line runs: by default the spar's
    (`spar_x_over_c`), so that the spar is one straight line at the same fraction of every rib. The designs of
    before 2026-12-27 had a straight trailing edge, so theirs is 1.0 (params["wing_line_x_over_c"]), and their
    spar ran at `spar_x_over_c` of each chord, as the old model had it.
    """
    return params.get("wing_line_x_over_c", params["spar_x_over_c"])


def wing_leading_edge_x(params: dict, chord, eta=0.0):
    """
    The x of the leading edge [m] at fraction `eta` of the half-span, where the chord is `chord`: the
    planform's straight line (`wing_line_x_over_c`) runs at its fraction of every chord, from the root's
    (the root's leading edge is the origin), swept back by params["wing_sweep"] [deg] (0 if not given).
    """
    f = wing_line_x_over_c(params)
    sweep = eta * params["span"] / 2 * np.tand(params.get("wing_sweep", 0.0))
    return f * params["wing_chords"][0] + sweep - f * chord


def spar_x(params: dict, eta=0.0):
    """
    The x of the spar [m] at fraction `eta` of the half-span (a number or an array): at `spar_x_over_c` of the
    chord there. On a design whose planform's line is the spar's (`wing_line_x_over_c`), one straight line,
    swept as the planform is.
    """
    scalar = onp.ndim(eta) == 0
    eta_ = onp.atleast_1d(onp.asarray(eta, dtype=float))
    chord = wing_chords(params, eta_)
    x = wing_leading_edge_x(params, chord, eta_) + params["spar_x_over_c"] * chord
    return x[0] if scalar else x


def chord_bends(params: dict):
    """
    How the chord turns along the span, over the root chord: its slope over eta in the root's bay, then the change of slope at
    each inner break. None above zero: a chord that never grows outward, and is concave, d2c/dy2 <= 0 (Peter, 2026-12-31).
    """
    chords, eta = params["wing_chords"], onp.asarray(params["wing_station_eta"], dtype=float)
    chords = chords if np.is_symbolic(chords) else onp.asarray(chords, dtype=float)
    slopes = (chords[1:] - chords[:-1]) / onp.diff(eta)
    return np.concatenate([slopes[:1], slopes[1:] - slopes[:-1]]) / chords[0]


def wing_roughness(params: dict):
    """
    Of the planform's breaks: the sums of the squared second differences of the chords over the root chord
    [-], and of the twists [deg^2]. Each is zero for edges and twist that run straight across the breaks; a
    smoothing term for the optimization's objective.
    """
    def second_differences(v):
        v = v if np.is_symbolic(v) else np.array(v, dtype=float)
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


def migrate_planform(params: dict, shift=0.0) -> dict:
    """
    `params` of a design saved with the old planform (`wing_root_chord`, `wing_taper`, `wing_rounding`: a
    straight trailing edge, a straight taper plus an elliptic term that rounds the tip) in the new one, exactly:
    its breaks at the old cross-sections (`wing_n_stations`), the old chords there, no twist, the planform's
    straight line at its trailing edge (`wing_line_x_over_c` 1.0) and the spar at 30% of every chord, as the
    old model had them. The body, the tail and the ballast (`x_nose`, `x_tail`, `ballast_x`) stay, unless moved
    forward by `shift` [m].
    """
    if "wing_chords" in params:
        return params
    out = {k: v for k, v in params.items() if k not in ("wing_root_chord", "wing_taper", "wing_rounding")}
    eta = onp.asarray(np.sinspace(0, 1, wing_n_stations, reverse_spacing=True), dtype=float)
    fraction = 1 - params["wing_taper"] * eta - params["wing_rounding"] * (1 - (1 - eta**2 + 1e-16) ** 0.5)
    chords = params["wing_root_chord"] * fraction
    out.update(
        wing_station_eta=eta.tolist(),
        wing_chords=chords.tolist(),
        wing_twists=[0.0] * len(eta),
        spar_x_over_c=0.3,
        wing_line_x_over_c=1.0,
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


def make_wing(params: dict, twist=None, deflection=None, airfoils=None, camber=None, air_chords=None) -> asb.Wing:
    """
    The wing: two flat halves, each station's airfoil (`wing_airfoil_at`; or `airfoils`, one at each station: the
    section the air sees, `feather.constructions.air_section`), scaled to the chords at the wing's stations (`wing_stations`),
    with straight edges between the planform's breaks. The planform's straight line (`wing_line_x_over_c`, on a
    new design the spar's, `spar_x`) runs at the same fraction of every chord, swept by params["wing_sweep"]:
    each station's leading edge is f c ahead of it and its trailing edge (1 - f) c behind, so the panels between
    breaks are ruled surfaces.

    Each section turns about the spar by its built-in twist (`wing_twists`), as the jig sets it, so the spar
    stays straight. In flight the wing bends and twists under its loads: `twist` [deg, nose-up] and
    `deflection` [m, up, normal to the wing] at each station, from `feather.structure`, add to its shape then;
    it twists about the spar too. The aft section flexes under its load: `camber` [deg, trailing edge down] at
    each station turns it about the spar, as a flap (AeroBuildup bends the camber line) on each strip between
    stations, by the mean of its two stations'. `air_chords`, if given, the chord the air sees at each station, its
    trailing edge short of the planform's (`feather.constructions.air_chords`).
    """
    airfoils = wing_airfoil_at(params, wing_stations(params)) if airfoils is None else airfoils
    f = params["spar_x_over_c"]
    chords = wing_chords(params)
    twists = wing_twists(params)
    up = [0, -np.sind(params["wing_dihedral"]), np.cosd(params["wing_dihedral"])]
    xsecs = []
    stations = wing_stations(params)
    for i, eta in enumerate(stations):
        total_twist = twists[i] if twist is None else twists[i] + twist[i]
        ahead = f * chords[i]  # Of the spar, along the chord
        xyz_le = wing_point(params, eta, wing_leading_edge_x(params, chords[i], eta) + ahead * (1 - np.cosd(total_twist)))
        lift = ahead * np.sind(total_twist) + (0 if deflection is None else deflection[i])  # Along `up`
        # The root section lies in the plane of symmetry, which both halves share: it turns there, its leading edge
        # moving straight up. Along the half's normal, a twisted root's leading edge left y = 0, and the halves of a
        # vortex lattice (or AVL) parted at the root: -1 deg of twist cost 5% of the lift (01a2a92b's hunt, 2026-12-28)
        normal = [0, 0, 1] if i == 0 else up
        xsecs.append(
            asb.WingXSec(
                xyz_le=[xyz_le[j] + lift * normal[j] for j in range(3)],
                chord=chords[i] if air_chords is None else air_chords[i],
                twist_deg=total_twist,
                airfoil=airfoils[i],
                # Each strip, from this section to the next, flexes by the mean of its two stations'
                control_surfaces=[]
                if camber is None or i == len(stations) - 1
                else [asb.ControlSurface(name=f"Aft flex {i}", symmetric=True, hinge_point=f,
                                         deflection_deg=(camber[i] + camber[i + 1]) / 2)],
            )
        )
    return asb.Wing(name="Wing", symmetric=True, xsecs=xsecs)


def xsec_frames(wing: asb.Wing) -> tuple:
    """
    Each cross-section's leading edge, and its chord's and its up direction (x and z of its frame, as AeroSandbox draws and
    lofts it), in geometry axes, each (n, 3) [m]: from AeroSandbox's points at 0 and 1 of the chord and 1 chord above it
    (`Wing.mesh_line`), since it has no public frames of the cross-sections. Where the dihedral changes, z is longer than 1, so
    that the sections on both sides have their airfoils' thickness.
    """
    le, te, up = (onp.array(wing.mesh_line(x, z, add_camber=False), dtype=float) for x, z in ((0, 0), (1, 0), (0, 1)))
    chords = onp.array([float(xsec.chord) for xsec in wing.xsecs])[:, None]
    return le, (te - le) / chords, (up - le) / chords


def wing_mount_end(params: dict):
    """x [m] where the wing's mount lets go of the boom, which is free from there to the tail: the pylon's rear end, `hardware.wing_pylon_tail` behind the spar (feather/cad/wing_mount.py);
    on the designs before `feather.constructions`, the root's trailing edge."""
    chord = params["wing_chords"][0]
    return params["spar_x_over_c"] * chord + hw.wing_pylon_tail if has_sheet_tail(params) else chord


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


def vtail_stations(params: dict):
    """Positions of the V-tail panel's stations, as fractions of its span from the boom axis, root to tip:
    closer together toward the tip, where the chord changes fastest."""
    return np.sinspace(0, 1, vtail_n_stations, reverse_spacing=True)


def vtail_from_2023_scaled(vtail_scale: float, vtail_aspect_ratio: float, hinge_fraction: float = 0.58) -> dict:
    """
    The V-tail parameters of a design whose panels were the 2023 panel (`hardware.vtail_planform`) scaled by
    `vtail_scale` and stretched to `vtail_aspect_ratio` (the designs before 2026-12-27): its chords at
    `vtail_stations`, straight between the measured stations, and its span. Its hinge, a straight line through about
    0.6 of the 2023 panel's chords (0.47-0.64), is now at `hinge_fraction` of every chord: at 0.58 the migrated
    designs keep their tail-reversal speed to 1%.
    """
    stretch = (vtail_aspect_ratio / vtail_aspect_ratio_2023) ** 0.5
    sx, sy = vtail_scale / stretch, vtail_scale * stretch
    y, chord = onp.asarray(hw.vtail_planform["y_le"]), onp.asarray(hw.vtail_planform["chord"])
    return dict(
        vtail_chords=(sx * onp.interp(vtail_stations({}) * y[-1], y, chord)).tolist(),
        vtail_panel_span=float(sy * y[-1]),
        vtail_hinge_fraction=hinge_fraction,
    )


def vtail_point(params: dict, s, x, z=0.0):
    """
    The point [x, y, z] of the right V-tail panel at `s` along its span from the boom axis, `x` aft of the hinge
    line in the panel's plane, and `z` off that plane (toward the inside of the V). The panel is a flat sheet: its
    hinge line is straight and unswept, through the boom's axis at x_tail; the sheet is turned by
    `vtail_incidence` about it (leading edge up for positive), then by `vtail_dihedral`.
    """
    i, dihedral = params["vtail_incidence"], params["vtail_dihedral"]
    chordwise = [np.cosd(i), np.sind(i) * np.sind(dihedral), -np.sind(i) * np.cosd(dihedral)]
    spanwise = [0, np.cosd(dihedral), np.sind(dihedral)]
    normal = [np.sind(i), -np.cosd(i) * np.sind(dihedral), np.cosd(i) * np.cosd(dihedral)]
    origin = [params["x_tail"], 0, boom_z(params)]
    return [origin[k] + s * spanwise[k] + x * chordwise[k] + z * normal[k] for k in range(3)]


def vtail_chords(params: dict):
    """The panel's chords at `vtail_stations` [m], as an array (or the optimizer's variables)."""
    c = params["vtail_chords"]
    return c if np.is_symbolic(c) else onp.asarray(c, dtype=float)


def vtail_hinge_fraction(params: dict, along=None):
    """
    The fraction of the V-tail panel's chord that is fixed, ahead of the hinge, at `vtail_stations`, or at the fractions `along` of the panel's span: the fixed
    part's chord and the ruddervator's are each straight between the stations. One number where the design has one for the whole panel.
    """
    h = params["vtail_hinge_fraction"]
    if np.length(h) == 1:
        return h
    h = h if np.is_symbolic(h) else onp.asarray(h, dtype=float)
    if along is None:
        return h
    eta, chords = vtail_stations(params), vtail_chords(params)
    fixed = [h[k] * chords[k] for k in range(len(eta))]

    def at(values):
        return values[0] + sum((b - a) * np.fmin(np.fmax((along - x0) / (x1 - x0), 0), 1) for a, b, x0, x1 in zip(values, values[1:], eta, eta[1:]))

    return at(fixed) / at([chords[k] for k in range(len(eta))])


def vtail_mean_hinge(params: dict):
    """`vtail_hinge_fraction` of the panel's whole area: the fixed part's share of it."""
    h = vtail_hinge_fraction(params)
    if np.length(h) == 1:
        return h
    return np.trapezoid(h * vtail_chords(params), vtail_stations(params)) / np.trapezoid(vtail_chords(params), vtail_stations(params))


def ruddervator_travel(params: dict):
    """Of each ruddervator, either way [deg]."""
    return params.get("vtail_travel", hw.ruddervator_travel)


def horn_arm(params: dict):
    """Of the pushrod, from the hinge's axis, normal to the panel [m]."""
    return params.get("horn_arm", hw.horn_arm)


def horn_clearance(params: dict):
    """How far the head of a horn's fin stays off the fixed part's inner face [m], its ruddervator at full travel into the V: its lower front corner swings over the hinge, down on that."""
    half, travel = hw.horn_top / 2, ruddervator_travel(params)
    return (horn_arm(params) - half) * np.cosd(travel) - half * np.sind(travel) - vtail_sheet_thickness(params)


def vtail_bevel(params: dict):
    """Of the ruddervator's leading edge, from the sheet's normal, back from the taped face [deg]: past its travel."""
    return ruddervator_travel(params) + hw.vtail_bevel_margin


def vtail_root_chord(params: dict, s):
    """The chord [m] at `s` along the panel's span from the boom axis, for `s` between the root and the next station
    (as the adapter and the ruddervator's root are): straight between them."""
    chords = vtail_chords(params)
    return chords[0] + s / (vtail_stations(params)[1] * params["vtail_panel_span"]) * (chords[1] - chords[0])


def vtail_panel_area(params: dict):
    """Of one panel, to the boom axis [m^2]."""
    return params["vtail_panel_span"] * np.trapezoid(vtail_chords(params), vtail_stations(params))


def vtail_aspect_ratio(params: dict):
    """Of the two panels together: span squared over area, both along the panels [-]."""
    return (2 * params["vtail_panel_span"]) ** 2 / (2 * vtail_panel_area(params))


def vtail_adapter(params: dict) -> dict:
    """
    The tail adapter: a printed LW-ASA sleeve over the boom's end that holds both panels at their dihedral and
    incidence. It ends half of `hw.ruddervator_gap` ahead of the hinge line, where the boom ends, so that it holds the root
    of each panel's fixed part and the ruddervators swing behind it. A socket for each panel's root tab stands out
    of the sleeve along the panel's span; its two cheeks clamp the tab, glued, from the sleeve to the tab's depth.
    The sheet's chord turns about the hinge line, which crosses the boom's axis, and so off the span only across the
    sheet: a panel whose tab starts at the sleeve's surface stays at least that far from the axis, at any incidence,
    and nothing cuts into the carbon.

    The wall (params["vtail_adapter_wall"]) and the tab's depth (params["vtail_tab_depth"]) are sized by
    `structure.vtail_adapter_margins`: the print holds the tail alone at the ultimate load, and two straps of glass over it,
    from panel to panel, keep it on the boom (feather/cad/tail.py: `strap_margins`). Returns lengths [m] (s along the panel's span from the boom axis, x along
    the boom) and the mass [kg] of the print and the straps:
        bore_radius, outer_radius, wall, socket_thickness (across the cheeks), tab_root (s where the tab starts,
        at the sleeve's surface), tab_tip (s where the fixed part's free root edge is), tab_length (chordwise, the
        fixed part's root: from its leading edge as far as the sockets go), x_front, x_back (the sleeve's ends), mass.
    """
    wall = params["vtail_adapter_wall"]
    bore = boom_diameters(params, 1.0)[0] / 2 + hw.vtail_mount_bore_clearance
    outer = bore + wall
    tab_root = outer
    tab_tip = tab_root + params["vtail_tab_depth"]
    h = vtail_hinge_fraction(params, tab_tip / params["vtail_panel_span"])
    behind = hw.ruddervator_gap / 2  # The hinge, off the adapter's rear face
    tab_length = h * vtail_root_chord(params, tab_tip) - behind
    thickness = vtail_sheet_thickness(params)
    socket = thickness + hw.vtail_socket_clearance + 2 * wall
    length = tab_length * np.cosd(params["vtail_incidence"]) + wall  # Along the boom, with a wall in front
    x_back = params["x_tail"] - behind
    ### The solid: the sleeve and two sockets, each a box across the cheeks from the boom's axis out to
    # the tab's tip, less the bore inside it and the slot
    sleeve = np.pi * (outer**2 - bore**2) * length
    sockets = 2 * (socket * length * (tab_tip - bore) - (thickness + hw.vtail_socket_clearance) * tab_length * (tab_tip - tab_root))
    ### The skin that rounds it off below and between the panels and closes it in front (feather/cad/tail.py: `mount_sections`): the more of it, the farther the
    # incidence sets the sockets beside the sleeve at the front; fitted to the CAD, from no incidence to 7 deg. And the straps, a ply below and one between, from
    # `hw.vtail_strap_lap` out on one panel to as far on the other, short of the panel's edge and the hinge's tape
    skins = wall * length * (2 * tab_tip + 4.6 * length * (np.tand(params["vtail_incidence"]) ** 2 + 1e-4) ** 0.5)
    straps = 2 * 2 * (tab_tip + hw.vtail_strap_lap) * (tab_length - 4.5e-3)
    return dict(
        bore_radius=bore,
        outer_radius=outer,
        wall=wall,
        socket_thickness=socket,
        tab_root=tab_root,
        tab_tip=tab_tip,
        tab_length=tab_length,
        x_front=x_back - length,
        x_back=x_back,
        mass=hw.lw_asa_density * (sleeve + sockets + skins) + hw.glass_ply["areal_density"] * straps,
    )


def vtail_core_thickness(params: dict, along=0.0):
    """Of the panels' sheet, without its skins [m], at the fraction `along` of the panel's span from the boom's axis: sanded straight from "vtail_sheet_thickness" there to
    "vtail_tip_sheet_thickness" at the tip, if the design has that."""
    root = params["vtail_sheet_thickness"]
    return root + along * (params.get("vtail_tip_sheet_thickness", root) - root)


def vtail_sheet_thickness(params: dict, along=0.0):
    """Of the panels' sheet [m] at the fraction `along` of their span: the core (`vtail_core_thickness`) and its skins (`hardware.vtail_skins`)."""
    skin = hw.vtail_skins.get(params.get("vtail_skin")) or dict(thickness=0)
    return vtail_core_thickness(params, along) + 2 * skin["thickness"]


def vtail_sheet_text(params: dict) -> str:
    """What the panels' sheet is, for the drawings and the cutting template."""
    core, t = params.get("vtail_core") or "balsa", params["vtail_sheet_thickness"] * 1e3
    if params.get("vtail_skin"):
        return f"{t:.3g} mm {core} core, {params['vtail_skin']} skins at +-45 deg"
    return f"{t:.3g} mm {'contest balsa' if core == 'balsa' else core}, {hw.vtail_cores[core]['density']:.0f} kg/m^3"


def vtail_ruddervator_clearance(params: dict):
    """
    At each of `vtail_stations`, how far [m] the ruddervator's trailing edge there, deflected by its travel (`ruddervator_travel`)
    into the V, clears the plane of symmetry, and so the other ruddervator, by more than `hw.ruddervator_gap` (as
    feather/cad/tail.py builds it). Linear between the stations, as the chords are.
    """
    aft = (1 - vtail_hinge_fraction(params)) * vtail_chords(params)
    t, travel = vtail_sheet_thickness(params), ruddervator_travel(params)
    incidence, dihedral = params["vtail_incidence"], params["vtail_dihedral"]
    x = aft * np.cosd(travel) - t / 2 * np.sind(travel)  # From the hinge
    z = aft * np.sind(travel) + t / 2 * np.cosd(travel)
    z = z * np.cosd(incidence) - x * np.sind(incidence)  # Negative incidence lifts the trailing edge into the V
    return vtail_stations(params) * params["vtail_panel_span"] * np.cosd(dihedral) - z * np.sind(dihedral) - hw.ruddervator_gap


def vtail_moving_ends(params: dict) -> tuple:
    """
    Where each ruddervator starts, along the panel's span from the boom axis [m], at its hinge line and at its trailing edge: a straight cut between the two,
    toed in, as a point of the ruddervator rises the more out of the panel the farther it is behind the hinge. At the hinge it starts just outside the tail adapter's sleeve
    (`vtail_adapter`, which ends ahead of it); at the trailing edge, where that, deflected into the V, clears the other ruddervator
    (`vtail_ruddervator_clearance`): with the chord it has there, between the root's and the next station's. Where
    the chord grows too fast to clear by the next station, at that station (smoothly), past `vtail_moving_root_limit`;
    `design` requires that it clears at every station outboard too.
    """
    at_axis, at_next = [vtail_ruddervator_clearance(params)[k] for k in (0, 1)]  # Below zero (the axis), and above
    clears = -at_axis / (np.softmax(0.0, at_next, softness=1e-4) - at_axis)  # Of the way to the next station
    hinge = vtail_adapter(params)["outer_radius"] + hw.ruddervator_gap / 2
    return hinge, np.softmax(hinge, clears * vtail_stations(params)[1] * params["vtail_panel_span"], softness=1e-4)


def vtail_moving_root(params: dict):
    """Where a ruddervator cut square to the hinge would start [m], with the area of the one cut from `vtail_moving_ends`: for the models, whose strips are square to it."""
    return sum(vtail_moving_ends(params)) / 2


def vtail_root_end(params: dict):
    """How far out the panel's root reaches [m]: to the end of the adapter's sockets and of the ruddervator's cut, whichever is farther (smoothly)."""
    return np.softmax(vtail_adapter(params)["tab_tip"], vtail_moving_ends(params)[1], softness=1e-4)


def vtail_moving_root_limit(params: dict):
    """The farthest out the root may reach (`vtail_root_end`) [m]: `hw.ruddervator_gap` short of the panel's next station, up to
    which the root's chord is straight (`vtail_root_chord`). `design` requires it."""
    return vtail_stations(params)[1] * params["vtail_panel_span"] - hw.ruddervator_gap


_SHEET_X = (1 - onp.cos(onp.linspace(0, onp.pi, 162)[1:-1])) / 2  # Where `vtail_section` fits its outline, x/c
_SHEET_FIT = onp.linalg.pinv(onp.stack([comb(7, i) * _SHEET_X ** (i + 0.5) * (1 - _SHEET_X) ** (8 - i) for i in range(8)], axis=1))  # Kulfan's shapes: x^0.5 (1 - x) times Bernstein's


def vtail_least_chords(params: dict) -> tuple:
    """The least chord [m] of a ruddervator, and of the fixed part ahead of it, that can be made, at the panel's tip: half the hinge's tape or the bevel, whichever is
    wider, and the sanded rear; the rounded front and half a millimeter of flat behind it, or half the tape, which may lie on the rear half of the front's ellipse, whichever is
    wider: there that falls by 13% of half the sheet, 0.1 mm."""
    tape, thick = hw.vtail_hinge_tape_width / 2, vtail_sheet_thickness(params, 1.0)
    bevel = thick * np.tand(vtail_bevel(params))
    nose = params.get("vtail_nose_length", thick / 2)
    return np.softmax(tape, bevel, softness=1e-4) + params.get("vtail_rear_taper", hw.vtail_rear_taper), np.softmax(nose + 0.5e-3, tape + nose / 2, softness=1e-4)


def vtail_horn_room(params: dict):
    """How much of each ruddervator's chord where its trailing edge starts [m] is left over by the bevel, the horn's foot behind it, flat on the skin, and the sanded rear behind that (feather/cad/tail.py)."""
    s = vtail_moving_ends(params)[1]
    chord = (1 - vtail_hinge_fraction(params, s / params["vtail_panel_span"])) * vtail_root_chord(params, s)
    bevel = vtail_sheet_thickness(params) * np.tand(vtail_bevel(params)) + hw.vtail_horn_clearance
    return chord - bevel - hw.horn_foot_length - params.get("vtail_rear_taper", hw.vtail_rear_taper)


def vtail_section(params: dict, chord, along=0.0) -> asb.KulfanAirfoil:
    """
    The V-tail's section at the fraction `along` of the panel's span, where its chord is `chord` [m] (numbers or expressions), as the air meets it, the ruddervator straight: the sheet with its skins, its front edge a half circle, or a half
    ellipse `vtail_nose_length` long; its rear sanded from both faces over the last `vtail_rear_taper` to `hardware.vtail_rear_thickness` under the skins (a bare sheet's is only rounded
    off). Its half thickness at `_SHEET_X` is fitted with Kulfan's shapes, whose weights are then a constant matrix times it: smooth in the chord and the thickness. The fit is within 0.5% of the chord. The hinge's gap
    and the bevel behind it are left out.
    """
    t, core = vtail_sheet_thickness(params, along), vtail_core_thickness(params, along)
    c = np.softmax(chord, 5e-3, softness=5e-4)  # An iterate's chord can shrink to nothing; above that a smaller chord must read as a thicker section, or a pointed tip looks free
    half = t / 2
    nose = params.get("vtail_nose_length", half)
    if params.get("vtail_skin"):
        taper, edge = params.get("vtail_rear_taper", hw.vtail_rear_taper), (hw.vtail_rear_thickness + t - core) / 2
    else:
        taper, edge = params.get("vtail_rear_taper", half), half / 3  # (judged)
    ahead = np.fmax(1 - _SHEET_X * c / nose, 0.0)  # Of the nose's end, over its length
    aft = np.softmax(1 - (1 - _SHEET_X) * c / taper, 0.0, softness=0.02)  # Into the taper, over its length
    z = half * (1 - ahead**2) ** 0.5 - (half - edge) * aft
    weights = np.dot(_SHEET_FIT, z / c - _SHEET_X * edge / c)
    return asb.KulfanAirfoil(name="V-tail's sheet", upper_weights=weights, lower_weights=-weights, leading_edge_weight=0.0, TE_thickness=2 * edge / c)


def tail_airfoils(params: dict, stations) -> list:
    """The V-tail's airfoils at `stations` [(chord, fraction of the span)]: `vtail_section`; NACA 0003 for the 2023 design's printed panels."""
    return [vtail_section(params, *at) if has_sheet_tail(params) else vtail_airfoil for at in stations]


def tail_airfoil(params: dict) -> asb.Airfoil:
    """The V-tail's airfoil at the panel's mean chord, halfway out, to be analyzed alone: with its own aerodynamics, as in the airplane (`transition.TailSection`)."""
    (airfoil,) = tail_airfoils(params, [(vtail_panel_area(params) / params["vtail_panel_span"], 0.5)])
    return TailSection(airfoil) if has_sheet_tail(params) else airfoil


def make_vtail(params: dict) -> asb.Wing:
    """
    The V-tail: two flat panels with chords `vtail_chords` at `vtail_stations` of `vtail_panel_span`, straight
    between them, on one straight, unswept hinge line with `vtail_hinge_fraction` of each chord ahead of it (see
    `vtail_point`); where that differs along the panel, each strip's control surface has the mean of its ends'. The model's panels run to the boom's axis; the sheet starts at the tail adapter's sleeve.

    Each panel has one control surface behind a tape hinge, from `vtail_moving_root` to the tip. Moving both
    the same way is "Elevator" and moving them opposite ways is "Rudder"; AeroBuildup adds the two.
    """
    span = params["vtail_panel_span"]
    stations = vtail_stations(params)
    chords = vtail_chords(params)
    # A section where the ruddervator starts, between the root and the next station: an iterate that asks for more gets
    # the limit (smoothly), as sections that cross make an area and a mass without meaning
    s_moving = np.softmin(vtail_moving_root(params), vtail_moving_root_limit(params), softness=1e-4)
    s = [0.0, s_moving, *[eta * span for eta in stations[1:]]]
    c = [chords[0], vtail_root_chord(params, s_moving), *[chords[k] for k in range(1, len(stations))]]
    n = len(s)
    h = vtail_hinge_fraction(params)
    if np.length(h) == 1:
        h = hinge = [h] * n
    else:
        h = [h[0], vtail_hinge_fraction(params, s_moving / span), *[h[k] for k in range(1, len(stations))]]
        hinge = [(h[k] * c[k] + h[k + 1] * c[k + 1]) / (c[k] + c[k + 1]) for k in range(n - 1)]  # Of each strip, outboard of its section
    airfoils = tail_airfoils(params, [(c[k], s[k] / span) for k in range(n)])
    xsecs = []
    for k in range(n):
        xsecs.append(
            asb.WingXSec(
                # Each section turns about its leading edge by its twist: placed from the hinge, they make one
                # flat sheet
                xyz_le=vtail_point(params, s[k], -h[k] * c[k]),
                chord=c[k],
                twist_deg=params["vtail_incidence"],
                airfoil=airfoils[k],
                control_surfaces=[
                    asb.ControlSurface(name="Elevator", symmetric=True, hinge_point=hinge[k]),
                    asb.ControlSurface(name="Rudder", symmetric=False, hinge_point=hinge[k]),
                ]
                if 0 < k < n - 1
                else [],
            )
        )
    return asb.Wing(name="V-tail", symmetric=True, xsecs=xsecs)


def pod_xsecs(params: dict) -> list:
    """
    The cross-sections of the pod's shell (`pod_box`), outer surface, from the motor's plate at x_nose, where it is round and just
    inside the spinner's rim ahead of it, to where it ends on the boom. Its top, its bottom, its half width and its exponent are each a curve
    along x whose slope is continuous, level at the front, round the box and on the boom: it swells from the spinner's circle to the
    box (`pod_swell`), its sides close from the brick's end on, and its top and bottom from the cell's, down to the boom. Close enough together that straight lines
    between them stay within 0.1 mm of the curves.
    """
    x_nose, box = params["x_nose"], pod_box(params)
    r_end, axis = box["end_radius"], motor_z(params) - boom_z(params)
    x0, x1, x2, x3 = (box[k] for k in ("x0", "x1", "x2", "x3"))
    front = dict(top=pod_front_radius + axis, bottom=pod_front_radius - axis, half_width=pod_front_radius)

    def section(x, swell, sides, ends):  # Its top, its bottom, its half width and its exponent: from the spinner to the box by `swell` of their ways, and on to the boom by `sides` and `ends`, the bottom late: the shell's tongues pass under the boom there
        up, down, half = (front[k] + _ease(f) * (box[k] - front[k]) for k, f in zip(front, swell))
        closing = [v + (r_end - v) * _ease(f) for v, f in zip((up, down, half), (ends, max(ends - 0.6, 0) / 0.4, sides))]
        return asb.FuselageXSec(xyz_c=[x_nose + x, 0, boom_z(params) + (closing[0] - closing[1]) / 2], width=2 * closing[2], height=closing[0] + closing[1],
                                shape=2 + (pod_shape - 2) * _ease(swell[2]) * (1 - _ease(ends)))

    sections = [section(x, [min(x / q, 1) for q in pod_swell], 0, 0) for x in x0 * onp.linspace(0, 1, pod_front_sections)]
    sections += [section(x0 + f * (x1 - x0), (1, 1, 1), 0, 0) for f in (1 / 3, 2 / 3)]
    sections += [section(x, (1, 1, 1), (x - x1) / (x3 - x1), 0) for x in (x1 + f * (x2 - x1) for f in (0, 0.25, 0.5, 0.75))]
    return sections + [section(x2 + f * (x3 - x2), (1, 1, 1), (x2 + f * (x3 - x2) - x1) / (x3 - x1), f) for f in onp.linspace(0, 1, 11)]


def pod_wetted_area(params: dict):
    """Of the pod's shell [m^2], from the spinner to the boom: the area of its print."""
    return asb.Fuselage(xsecs=pod_xsecs(params)).area_wetted()


def make_fuselage(params: dict) -> asb.Fuselage:
    """
    The pod and the tail boom, as one body: the spinner with the motor in it, the pod's shell around the brick and the battery
    (`pod_xsecs`), and the tapered boom behind it. AeroBuildup takes the pod's drag from its wetted area and
    fineness.
    """
    x_nose = params["x_nose"]

    def circle(x, r, z=boom_z(params)):
        return asb.FuselageXSec(xyz_c=[x, 0, z], radius=r)

    def leaning(xsec, share, x=0.0):
        """`xsec` turned with the motor, by `share` of its lean, about the shaft's height `x` behind x_nose."""
        turn = motor_turn(params, share)
        arm = [xsec.xyz_c[0] - x_nose - x, 0, xsec.xyz_c[2] - motor_z(params)]
        at = [sum(turn[i, k] * arm[k] for k in (0, 2)) for i in range(3)]
        return asb.FuselageXSec(xyz_c=[x_nose + x + at[0], at[1], motor_z(params) + at[2]], xyz_normal=turn[:, 0], width=xsec.width, height=xsec.height, shape=xsec.shape)

    x_end = pod_box(params)["x3"]
    spinner = [circle(x_nose - spinner_gap - spinner_length * (1 - f), spinner_diameter / 2 * spinner_profile(f), motor_z(params)) for f in (0.0, 0.05, 0.2, 0.45, 0.7)]
    shell = pod_xsecs(params)
    if params.get("motor_down") or params.get("motor_right"):
        front = [q.xyz_c[0] - x_nose for q in shell[:pod_front_sections]]
        spinner = [leaning(q, 1.0) for q in spinner]
        shell = [leaning(q, pod_turn_share(x), x) for x, q in zip(front, shell)] + shell[len(front):]
    return asb.Fuselage(
        name="Pod and boom",
        xsecs=[
            *spinner,
            *shell,
            circle(x_nose + x_end + 1e-3, boom_diameters(params, x_end / (params["x_tail"] - x_nose))[0] / 2),
            circle(params["x_tail"], boom_diameters(params, 1.0)[0] / 2),
        ],
    )


def spinner_profile(f):
    """The spinner's radius over that of its rim, at the fraction `f` of its length from its tip (0) to its rim (1): an ellipse,
    blunted at the tip to a third of it (judged from HyperFlight's photographs)."""
    return (1 - (1 - f) ** 2 * (1 - 0.33**2)) ** 0.5


def make_airplane(params: dict, wing_airfoils=None, wing_air_chords=None) -> asb.Airplane:
    """The airplane; `wing_airfoils` and `wing_air_chords`, if given, the airfoil and the chord the air sees at each of the
    wing's stations."""
    wing = make_wing(params, airfoils=wing_airfoils, air_chords=wing_air_chords)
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
    up = [0, -np.sind(params["wing_dihedral"]), np.cosd(params["wing_dihedral"])]  # Normal to the wing

    def on_mean_line(eta, chord):
        point = wing_point(params, eta, spar_x(params, eta))
        camber = wing_airfoil_at(params, eta).local_camber(params["spar_x_over_c"])
        return [point[i] + camber * chord * up[i] for i in range(3)]

    return on_mean_line(0, chord_root), on_mean_line(end, chord_end)
