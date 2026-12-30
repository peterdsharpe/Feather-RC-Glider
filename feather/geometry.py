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
    wing_tip_airfoil_upper_weights, wing_tip_airfoil_lower_weights, wing_tip_airfoil_leading_edge_weight,
    wing_tip_airfoil_TE_thickness
                                 Optional: the tip's airfoil, likewise; each station's is blended linearly in eta
                                 from the root's (`wing_airfoil_at`). Without them, the root's airfoil throughout.
    vtail_chords                 Of each V-tail panel at `vtail_stations` [m]
    vtail_panel_span             Of each V-tail panel, along it from the boom axis [m]
    vtail_hinge_fraction         Of each V-tail chord ahead of the ruddervators' straight hinge line [-]
    vtail_adapter_wall           Of the printed tail adapter (`vtail_adapter`) [m]
    vtail_tab_depth              Of each panel's root tab in its socket in the adapter [m]
    vtail_dihedral               [deg]
    vtail_incidence              Of both panels, positive with the leading edge up [deg]
    x_nose                       Front face of the motor mount, where the boom starts [m]
    x_tail                       Rear end of the boom [m]
"""

import aerosandbox as asb
import aerosandbox.numpy as np
import numpy as onp
from scipy.special import comb

from feather import hardware as hw
from feather.transition import FreeTransitionAirfoil, has_open_bottom

wing_n_stations = 11  # Of the analysis grid, by default: closer together toward the tip
boom_z = -8e-3  # Height of the boom's axis below the wing's root chord line [m]
vtail_n_stations = 6  # Of each V-tail panel, root to tip
# The panels are flat plates about 1% of their chord thick. At the tail's Reynolds number of about 10k, thin
# sections all have nearly the lift slope of a flat plate, and NeuralFoil agrees with XFoil on NACA 0003 (with
# NACA 0002, trims at large deflections fall onto a stalled branch).
vtail_airfoil = asb.Airfoil("naca0003")
_vtail_airfoil_free = FreeTransitionAirfoil(vtail_airfoil)  # Beside an open-bottomed wing, whose own transition is forced
# Of the 2023 V-tail, both panels together, along the panels (about 5.5)
vtail_aspect_ratio_2023 = float(
    (2 * hw.vtail_planform["y_le"][-1]) ** 2
    / (2 * onp.trapezoid(hw.vtail_planform["chord"], hw.vtail_planform["y_le"]))
)


### The pod, relative to x_nose: the motor sits in front of the mount, the brick on top of the boom and
# the battery below it, as in the 2023 design (sizes in `pod_size`, built in feather/cad/pod.py).
motor_x = -0.3 * 25.4e-3  # Center of the motor
motor_z = boom_z + 8.95e-3  # Axis of the motor, above the boom so that its bolts clear it (2023 mount)
propeller_x = -0.7 * 25.4e-3
brick_x = 2.65 * 25.4e-3  # Center of the brick
pod_tray = 1e-3  # Printed floor under the brick, and roof over the battery, on the boom
pod_fit_clearance = 0.1e-3  # Of the battery in its slot, on each side (as of bores on the boom)
battery_slot_front = 11.2e-3  # The slot starts behind the motor mount: its 1.2 mm plate and 10 mm boom socket
battery_slide = 10e-3  # Of the battery in its slot, either way, to set the CG
pod_clearance = 5e-3  # Between the end of the pod and the wing's leading edge, which the brick would hit
pod_brick_room = 0.5e-3  # Between the brick and the shell over it, the tape under the brick included (judged; none until 2026-12-30)
pod_lip = 1.5e-3  # Of the rims on the brick's tray that locate it, a printed wall outside it (feather/cad/pod.py)


def battery_x(params: dict):
    """The battery's center, relative to x_nose [m], at the middle of its travel in the slot."""
    return battery_slot_front + battery_slide + hw.battery(params)["size"][0] / 2


def pod_size(params: dict) -> dict:
    """
    The pod: a rounded box around the brick on top of the boom and the cell in its slot below it, in its printed
    shell (`hardware.pod_shell_thickness`). Returns [m]: length (from x_nose to the pod's end), width, height, z_top
    and z_bottom (of the shell), and slot_area: of the battery slot's two sides and floor, along the cell and its
    travel, for its mass.
    """
    L, W, H = hw.battery(params)["size"]
    shell = hw.pod_shell_thickness
    boom = boom_diameters(params, 0.0)[0]
    slot_length = L + 2 * battery_slide
    cell_height = H + 3 * pod_fit_clearance  # Below the roof, and twice that above the floor (feather/cad/pod.py)
    cell_width = W + 4 * pod_fit_clearance
    end = np.softmax(brick_x + hw.brick_size[0] / 2, battery_slot_front + slot_length, softness=1e-3)
    z_top = boom_z + boom / 2 + pod_tray + hw.brick_size[2] + pod_brick_room + shell
    z_bottom = boom_z - boom / 2 - pod_tray - cell_height - hw.pod_slot_wall - shell
    return dict(
        length=end + shell,
        width=np.softmax(hw.brick_size[1], cell_width + 2 * hw.pod_slot_wall, softness=1e-3) + 2 * shell,
        height=z_top - z_bottom,
        z_top=z_top,
        z_bottom=z_bottom,
        slot_area=(2 * cell_height + cell_width) * slot_length,
    )


def make_wing_airfoil(params: dict) -> asb.KulfanAirfoil:
    return asb.KulfanAirfoil(
        name="Feather wing",
        upper_weights=params["wing_airfoil_upper_weights"],
        lower_weights=params["wing_airfoil_lower_weights"],
        leading_edge_weight=params["wing_airfoil_leading_edge_weight"],
        TE_thickness=params["wing_airfoil_TE_thickness"],
    )


def upper_curvature(airfoil: asb.KulfanAirfoil, x_over_c):
    """
    The second derivative d2y/dx2 [1/chord] of the airfoil's upper side at `x_over_c` (numbers inside 0 to 1): negative where
    the side bulges outward, positive where it is hollow. Exact, and linear in the airfoil's weights: each term of a Kulfan
    surface is a constant times x^a (1 - x)^b. (AeroSandbox has it as `KulfanAirfoil.curvature` from its commit 134ba065 on.)
    """
    x = onp.asarray(x_over_c, dtype=float)[:, None]
    n = np.length(airfoil.upper_weights) - 1
    k = onp.arange(n + 1)
    a = onp.append(k + airfoil.N1, 1.0)  # The last term is Kulfan's leading-edge modification
    b = onp.append(n - k + airfoil.N2, n + 1.5)
    terms = onp.append(comb(n, k), 1.0) * x**a * (1 - x) ** b
    terms = terms * (a * (a - 1) / x**2 - 2 * a * b / (x * (1 - x)) + b * (b - 1) / (1 - x) ** 2)
    return np.dot(terms, np.concatenate([airfoil.upper_weights, np.reshape(np.array(airfoil.leading_edge_weight), (1,))]))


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
    origin = [params["x_tail"], 0, boom_z]
    return [origin[k] + s * spanwise[k] + x * chordwise[k] + z * normal[k] for k in range(3)]


def vtail_chords(params: dict):
    """The panel's chords at `vtail_stations` [m], as an array (or the optimizer's variables)."""
    c = params["vtail_chords"]
    return c if np.is_symbolic(c) else onp.asarray(c, dtype=float)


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
    The tail adapter: a printed LW-PLA sleeve over the boom's end that holds both panels at their dihedral and
    incidence. Its bore takes the boom's end, which stops at the hinge line, so that the sleeve holds the whole root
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
        fixed part's root: from its leading edge to the hinge), x_front, x_back (the sleeve's ends), mass.
    """
    wall = params["vtail_adapter_wall"]
    bore = boom_diameters(params, 1.0)[0] / 2 + hw.vtail_mount_bore_clearance
    outer = bore + wall
    tab_root = outer
    tab_tip = tab_root + params["vtail_tab_depth"]
    h = params["vtail_hinge_fraction"]
    tab_length = h * vtail_root_chord(params, tab_tip)
    thickness = vtail_sheet_thickness(params)
    socket = thickness + hw.vtail_socket_clearance + 2 * wall
    length = tab_length * np.cosd(params["vtail_incidence"]) + 2 * wall  # Along the boom, with a wall at each end
    x_back = params["x_tail"] + wall
    ### The solid: the sleeve, its end cap, and two sockets, each a box across the cheeks from the boom's axis out to
    # the tab's tip, less the bore inside it and the slot
    sleeve = np.pi * (outer**2 - bore**2) * length + np.pi * bore**2 * wall
    sockets = 2 * (socket * length * (tab_tip - bore) - (thickness + hw.vtail_socket_clearance) * tab_length * (tab_tip - tab_root))
    ### Two skins that round it off, below and between the panels, each about as wide as both sockets; and the straps, a ply below and
    # one between, from `hw.vtail_strap_lap` out on one panel to as far on the other, short of the panel's edge and the hinge's tape
    skins = 2 * 2 * tab_tip * wall * length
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
        mass=hw.lw_pla_density * (sleeve + sockets + skins) + hw.glass_ply["areal_density"] * straps,
    )


def vtail_sheet_thickness(params: dict):
    """Of the panels' sheet [m]: the core and its skins (`hardware.vtail_skins`)."""
    skin = hw.vtail_skins.get(params.get("vtail_skin")) or dict(thickness=0)
    return params["vtail_sheet_thickness"] + 2 * skin["thickness"]


def vtail_sheet_text(params: dict) -> str:
    """What the panels' sheet is, for the drawings and the cutting template."""
    core, t = params.get("vtail_core") or "balsa", params["vtail_sheet_thickness"] * 1e3
    if params.get("vtail_skin"):
        return f"{t:.3g} mm {core} core, {params['vtail_skin']} skins at +-45 deg"
    return f"{t:.3g} mm {'contest balsa' if core == 'balsa' else core}, {hw.vtail_cores[core]['density']:.0f} kg/m^3"


def vtail_ruddervator_clearance(params: dict):
    """
    At each of `vtail_stations`, how far [m] the ruddervator's trailing edge there, deflected `hw.ruddervator_travel`
    into the V, clears the plane of symmetry, and so the other ruddervator, by more than `hw.ruddervator_gap` (as
    feather/cad/tail.py builds it). Linear between the stations, as the chords are.
    """
    aft = (1 - params["vtail_hinge_fraction"]) * vtail_chords(params)
    t, travel = vtail_sheet_thickness(params), hw.ruddervator_travel
    incidence, dihedral = params["vtail_incidence"], params["vtail_dihedral"]
    x = aft * np.cosd(travel) - t / 2 * np.sind(travel)  # From the hinge
    z = aft * np.sind(travel) + t / 2 * np.cosd(travel)
    z = z * np.cosd(incidence) - x * np.sind(incidence)  # Negative incidence lifts the trailing edge into the V
    return vtail_stations(params) * params["vtail_panel_span"] * np.cosd(dihedral) - z * np.sind(dihedral) - hw.ruddervator_gap


def vtail_moving_root(params: dict):
    """
    Where each ruddervator starts, along the panel's span from the boom axis [m]: past the tail adapter's socket
    (`vtail_adapter`), and where its trailing edge, deflected into the V, clears the other ruddervator
    (`vtail_ruddervator_clearance`): with the chord it has there, between the root's and the next station's. Where
    the chord grows too fast to clear by the next station, at that station (smoothly), past `vtail_moving_root_limit`;
    `design` requires that it clears at every station outboard too.
    """
    at_axis, at_next = [vtail_ruddervator_clearance(params)[k] for k in (0, 1)]  # Below zero (the axis), and above
    clears = -at_axis / (np.softmax(0.0, at_next, softness=1e-4) - at_axis)  # Of the way to the next station
    return np.softmax(vtail_adapter(params)["tab_tip"], clears * vtail_stations(params)[1] * params["vtail_panel_span"],
                      softness=1e-4)


def vtail_moving_root_limit(params: dict):
    """The farthest out a ruddervator may start [m]: `hw.ruddervator_gap` short of the panel's next station, up to
    which the root's chord is straight (`vtail_root_chord`). `design` requires it, and with it that the adapter's tab,
    which ends inboard of the ruddervator, lies in the panel."""
    return vtail_stations(params)[1] * params["vtail_panel_span"] - hw.ruddervator_gap


def make_vtail(params: dict) -> asb.Wing:
    """
    The V-tail: two flat panels with chords `vtail_chords` at `vtail_stations` of `vtail_panel_span`, straight
    between them, on one straight, unswept hinge line with `vtail_hinge_fraction` of each chord ahead of it (see
    `vtail_point`). The model's panels run to the boom's axis; the sheet starts at the tail adapter's sleeve.

    Each panel has one control surface behind a tape hinge, from `vtail_moving_root` to the tip. Moving both
    the same way is "Elevator" and moving them opposite ways is "Rudder"; AeroBuildup adds the two.
    """
    h = params["vtail_hinge_fraction"]
    span = params["vtail_panel_span"]
    stations = vtail_stations(params)
    chords = vtail_chords(params)
    # A section where the ruddervator starts, between the root and the next station: an iterate that asks for more gets
    # the limit (smoothly), as sections that cross make an area and a mass without meaning
    s_moving = np.softmin(vtail_moving_root(params), vtail_moving_root_limit(params), softness=1e-4)
    s = [0.0, s_moving, *[eta * span for eta in stations[1:]]]
    c = [chords[0], vtail_root_chord(params, s_moving), *[chords[k] for k in range(1, len(stations))]]
    n = len(s)
    airfoil = _vtail_airfoil_free if has_open_bottom(params) else vtail_airfoil
    xsecs = []
    for k in range(n):
        xsecs.append(
            asb.WingXSec(
                # Each section turns about its leading edge by its twist: placed from the hinge, they make one
                # flat sheet
                xyz_le=vtail_point(params, s[k], -h * c[k]),
                chord=c[k],
                twist_deg=params["vtail_incidence"],
                airfoil=airfoil,
                control_surfaces=[
                    asb.ControlSurface(name="Elevator", symmetric=True, hinge_point=h),
                    asb.ControlSurface(name="Rudder", symmetric=False, hinge_point=h),
                ]
                if 0 < k < n - 1
                else [],
            )
        )
    return asb.Wing(name="V-tail", symmetric=True, xsecs=xsecs)


def pod_xsecs(params: dict) -> list:
    """
    The cross-sections of the pod's shell (`pod_size`), outer surface, from the motor mount's face at x_nose to
    where it closes onto the boom: the nose, the box around the brick and the cell, and a taper to the boom.

    The nose is a rounded box around the motor mount's plate (feather/cad/pod.py), which carries the motor and,
    `motor_z - boom_z` below it, the socket on the boom's front end (the boom, its fit clearance and a printed
    wall, `hardware.pod_slot_wall`): as tall as the two together and as wide as the wider, grown as the box is (below)
    until both lie inside it, with the shell's wall outside. (Until 2026-12-28 it was the motor's round face alone, which left the
    boom's socket, the plate's lower lobe and its gusset outside the shell for the first ~11 mm.)
    """
    x_nose = params["x_nose"]
    pod = pod_size(params)
    z_box = (pod["z_top"] + pod["z_bottom"]) / 2
    x_end = x_nose + pod["length"]
    shell = hw.pod_shell_thickness
    socket = boom_diameters(params, 0.0)[0] / 2 + pod_fit_clearance + hw.pod_slot_wall  # Its outer radius
    r_motor = hw.motor_diameter / 2
    nose_top, nose_bottom = motor_z + r_motor, boom_z - socket  # Inside the shell
    nose_z = (nose_top + nose_bottom) / 2
    a, b = np.softmax(r_motor, socket, softness=1e-4), (nose_top - nose_bottom) / 2
    angles = onp.linspace(0, 2 * onp.pi, 180, endpoint=False)
    reach = [  # Of points round the motor's face and the socket, as of the box's corners below
        (((r * onp.cos(t)) ** 2) ** 0.5 / a) ** 3 + (((z + r * onp.sin(t) - nose_z) ** 2) ** 0.5 / b) ** 3
        for z, r in ((motor_z, r_motor), (boom_z, socket)) for t in angles
    ]
    grow = np.softmax(*reach, softness=1e-3) ** (1 / 3)
    nose_width, nose_height = 2 * (grow * a + shell), 2 * (grow * b + shell)

    ### The box, a rounded one (a superellipse of exponent 3) that holds the corners of what it carries: the brick's
    # top, the rims of its tray beside it and the battery slot's floor. `pod_size` gives their bounding rectangle;
    # its rounded box, of the same width and height, would cut the corners off. Grown alike both ways about its
    # center, until the corner that sticks out most is on it.
    a, b = pod["width"] / 2 - shell, pod["height"] / 2 - shell  # Inside the shell
    boom_top = boom_z + boom_diameters(params, 0.0)[0] / 2
    corners = [  # (half width, height above or below the center) inside the shell
        (hw.brick_size[1] / 2, pod["z_top"] - shell - z_box),
        (hw.brick_size[1] / 2 + hw.pod_slot_wall, boom_top + pod_tray + pod_lip - z_box),
        (hw.battery(params)["size"][1] / 2 + 2 * pod_fit_clearance + hw.pod_slot_wall, z_box - pod["z_bottom"] - shell),
    ]
    reach = [(y / a) ** 3 + ((z**2) ** 0.5 / b) ** 3 for y, z in corners]  # 1 on the superellipse
    grow = np.softmax(*reach, softness=1e-3) ** (1 / 3)

    def box(x):
        return asb.FuselageXSec(xyz_c=[x, 0, z_box], width=2 * (grow * a + shell), height=2 * (grow * b + shell), shape=3)

    x_taper = x_end + 20e-3
    boom = boom_diameters(params, (x_taper - x_nose) / (params["x_tail"] - x_nose))[0]
    return [
        asb.FuselageXSec(xyz_c=[x_nose, 0, nose_z], width=nose_width, height=nose_height, shape=3),
        box(x_nose + battery_slot_front),  # Where the battery's slot starts
        box(x_end),
        asb.FuselageXSec(xyz_c=[x_taper, 0, boom_z], radius=boom / 2),
    ]


def pod_wetted_area(params: dict):
    """Of the pod's shell [m^2], from the motor mount's face to the boom: the area of its print."""
    return asb.Fuselage(xsecs=pod_xsecs(params)).area_wetted()


def make_fuselage(params: dict) -> asb.Fuselage:
    """
    The pod and the tail boom, as one body: the motor, the pod's shell around the brick and the battery
    (`pod_xsecs`), and the tapered boom behind it. AeroBuildup takes the pod's drag from its wetted area and
    fineness.
    """
    x_nose = params["x_nose"]
    r_motor = hw.motor_diameter / 2

    def circle(x, r, z=boom_z):
        return asb.FuselageXSec(xyz_c=[x, 0, z], radius=r)

    x_motor_front = x_nose + motor_x - hw.motor_length / 2
    return asb.Fuselage(
        name="Pod and boom",
        xsecs=[
            circle(x_motor_front, 0.6 * r_motor, motor_z),
            circle(x_motor_front + 3e-3, r_motor, motor_z),
            *pod_xsecs(params),
            circle(params["x_tail"], boom_diameters(params, 1.0)[0] / 2),
        ],
    )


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
