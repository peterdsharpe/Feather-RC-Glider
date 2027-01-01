"""
Stability of a Feather design: its dynamic modes, its neutral point by three aerodynamic methods,
and its static margin and elevator trim over the CG position.

The modes are those of the whole linearized equations of motion (`linear_system`): on the glide's path, with the mass of the air that moves
with the airplane, and with derivatives over finite steps (`derivatives`).

Everything is evaluated at the trimmed glide of minimum sink (see
`feather.analysis.performance.optimum`), with AeroBuildup (NeuralFoil "medium") unless noted.
Static margins are fractions of the wing's mean aerodynamic chord (`airplane.c_ref`); positive is
stable.

Run as `python -m feather.analysis.stability [design.json ...]` to write the figures and a summary
under build/stability/, for the 2023 design and the designs given.
"""

import copy
import functools
import json
import sys
from pathlib import Path

import aerosandbox as asb
import aerosandbox.numpy as np

from feather import design as dsn_module
from feather import hardware as hw
from feather import transition
from feather.analysis import performance as pf

BUILD = pf.ROOT / "build" / "stability"

METHODS = {  # Each a function of a design's params (`design.wing_analysis`)
    "AeroBuildup": pf.analysis,
    "LiftingLine": functools.partial(pf.analysis, method=asb.LiftingLine),
    "VortexLatticeMethod": functools.partial(transition.wing_analysis, method=asb.VortexLatticeMethod),
}

MODE_LABELS = {
    "phugoid": "phugoid",
    "short_period": "short period",
    "roll_subsidence": "roll",
    "dutch_roll": "Dutch roll",
    "spiral": "spiral",
}


ALPHA_STEP = 1.0  # [deg], as `feather.design.Settings.stability_alpha_step`


def _alpha_derivatives(method, airplane, op_point, step=ALPHA_STEP) -> dict:
    """
    CLa and Cma [1/rad] and the neutral point x_np [m], from the secants of CL and Cm over alpha +- `step`
    [deg] at fixed controls. At these Reynolds numbers the lift curves have kinks, where the local
    derivatives can take almost any value.
    """
    runs = []
    for sign in (-1, 1):
        shifted = copy.copy(op_point)
        shifted.alpha_deg = op_point.alpha_deg + sign * step
        runs.append(method(airplane=airplane, op_point=shifted).run())
    d_alpha = np.radians(2 * step)
    CLa = (runs[1]["CL"] - runs[0]["CL"]) / d_alpha
    Cma = (runs[1]["Cm"] - runs[0]["Cm"]) / d_alpha
    return dict(CLa=CLa, Cma=Cma, x_np=airplane.xyz_ref[0] - Cma / CLa * airplane.c_ref)


def _speed_margin(design, wing_structure, deflection, method, speed, alpha, elevator, speed_step=0.04) -> float:
    """-dCm/dCL along lift = weight at this elevator, by secants over +-`speed_step` of the speed and +-`ALPHA_STEP`, in the shape that the wing takes at each."""
    def load(V, a):  # Lift and moment about the CG, over the dynamic pressure at the trim
        twist, camber = dsn_module.flight_shape(design, wing_structure, V, a, 1.0)
        airplane = dsn_module.deformed_airplane(design, twist, deflection, camber).with_control_deflections(deflections_deg={"Elevator": elevator})
        airplane.xyz_ref = list(design.mass_props_TOGW.xyz_cg)
        aero = method(airplane=airplane, op_point=asb.OperatingPoint(velocity=V, alpha_deg=a)).run()
        return np.array([float(np.ravel(aero[k])[0]) for k in ("CL", "Cm")]) * (V / speed) ** 2

    by_speed = (load(speed * (1 + speed_step), alpha) - load(speed * (1 - speed_step), alpha)) / (2 * speed_step)  # Per change of ln V
    by_alpha = (load(speed, alpha + ALPHA_STEP) - load(speed, alpha - ALPHA_STEP)) / (2 * ALPHA_STEP)
    CL = load(speed, alpha)[0]
    return float((by_speed[1] - by_alpha[1] * by_speed[0] / by_alpha[0]) / (2 * CL))  # CL falls by 2 CL per ln V


def pitch_wander(method, airplane, op_point, reach=2.0, step=0.1) -> float:
    """
    How far [deg] the nose can leave an unstable trim, controls and wing shape held, until the pitching moment about the CG holds it
    again: the farther of the nearest stable balances either side, or infinity if there is none within `reach` on one.
    """
    offsets = np.linspace(-reach, reach, 2 * round(reach / step) + 1)
    Cm = []
    for offset in offsets:
        shifted = copy.copy(op_point)
        shifted.alpha_deg = op_point.alpha_deg + offset
        Cm.append(float(np.ravel(method(airplane=airplane, op_point=shifted).run()["Cm"])[0]))
    Cm, middle = np.array(Cm), len(offsets) // 2
    Cm = Cm - Cm[middle]
    ends = []
    for side in (-1, 1):  # Outward from the trim: the moment pushes away, until it turns back
        out = side * Cm[middle::side]
        back = next((i for i in range(2, len(out)) if out[i - 1] > 0 >= out[i]), None)
        ends.append(np.inf if back is None and np.any(out > 0) else 0.0 if back is None else step * (back - 1 + out[back - 1] / (out[back - 1] - out[back])))
    return float(max(ends))


# The steps of `derivatives`, as far as gusts and a pilot's corrections go: each changes the angle of attack on most of the wing, or of the tail, by about a degree
STEPS = dict(alpha_deg=ALPHA_STEP, beta_deg=2.0, p=0.035, q=0.005, r=0.035)  # The rates as p b / 2V, q c / 2V, r b / 2V


def derivatives(method, airplane, op_point, steps=STEPS) -> dict:
    """
    The coefficients at a glide, wings level, and their derivatives in AeroSandbox's names, axes and units (`asb.get_linearized_dynamics`), as secants
    over +-`steps`. With the derivatives at the point, the roll damping jumped by half from one speed of a polar to the next: NeuralFoil's lift curves have
    kinks at these Reynolds numbers. (By symmetry one side is enough for those sideways.)
    """
    V = op_point.velocity

    def run(**change):
        at = copy.copy(op_point)
        for name, value in change.items():
            length = dict(p=airplane.b_ref, q=airplane.c_ref, r=airplane.b_ref).get(name)
            setattr(at, name, getattr(op_point, name) + value if length is None else value * 2 * V / length)
        aero = method(airplane=airplane, op_point=at).run()
        return {k: float(np.ravel(aero[k])[0]) for k in ("CL", "CD", "CY", "Cl", "Cm", "Cn")}

    out = run()
    for name, short, coefficients in (("alpha_deg", "a", ("CL", "CD", "Cm")), ("q", "q", ("CL", "CD", "Cm"))):
        low, high = run(**{name: -steps[name]}), run(**{name: steps[name]})
        per = 2 * (np.radians(steps[name]) if name == "alpha_deg" else steps[name])
        out.update({f"{c}{short}": (high[c] - low[c]) / per for c in coefficients})
    for name, short in (("beta_deg", "b"), ("p", "p"), ("r", "r")):
        high = run(**{name: steps[name]})
        per = np.radians(steps[name]) if name == "beta_deg" else steps[name]
        out.update({f"{c}{short}": high[c] / per for c in ("CY", "Cl", "Cn")})
    return out


def _plate(aspect_ratio: float) -> float:
    """The air that a flat plate takes along, over that of strips of an endless one: Lamb's elliptic plate, 1 / E, of the same aspect ratio."""
    slender = 4 / (np.pi * aspect_ratio)  # The ellipse's axes, short over long
    angle = (np.arange(400) + 0.5) / 400 * np.pi / 2
    return float(1 / (np.mean(np.sqrt(1 - (1 - slender**2) * np.sin(angle) ** 2)) * np.pi / 2))


def apparent_mass(airplane, strips: int = 8):
    """
    The mass of the air that moves with the airplane, over its density [m^3, m^4, m^5]: a 6x6 matrix for the accelerations (u, v, w, p, q, r) in body
    axes (x forward, y right, z down) about `airplane.xyz_ref`. Each strip of wing and tail takes along pi c^2 / 4 per span, normal to its chord, at the
    middle of the chord, and pi c^4 / 128 about that (Theodorsen), times `_plate`; the body, its cross-section (Munk). As `sim/flight/src/airplane/shape.rs`.
    """
    def to_body(points):
        return (np.array(points, dtype=float) - np.array(airplane.xyz_ref, dtype=float)) * [-1, 1, -1]

    air = np.zeros((6, 6))

    def add(normal, place, mass):
        row = np.concatenate([normal, np.cross(place, normal)])
        air[:] += mass * np.outer(row, row)

    f = (np.arange(strips) + 0.5) / strips
    for wing in airplane.wings:
        lead, trail = (to_body(wing.mesh_line(x_nondim=x, add_camber=False)) for x in (0.0, 1.0))
        found = []
        for k in range(len(lead) - 1):
            along = (lead[k + 1] + trail[k + 1] - lead[k] - trail[k]) / 2 / strips
            for s in f:
                a, b = (q[k] + s * (q[k + 1] - q[k]) for q in (lead, trail))
                for side in ([1, 1, 1], [1, -1, 1]) if wing.symmetric else ([1, 1, 1],):
                    chord, outward = (b - a) * side, along * side
                    c = np.linalg.norm(chord)
                    normal = np.cross(chord, outward)
                    found.append(((a + b) / 2 * side, normal / np.linalg.norm(normal), np.cross(normal, chord) / np.linalg.norm(normal) / c, c, np.linalg.norm(normal) / c))
        area = sum(c * width for *_, c, width in found)
        share = _plate(wing.span() ** 2 / area)
        for place, normal, axis, c, width in found:
            add(normal, place, share * np.pi * c**2 / 4 * width)
            air[3:, 3:] += share * np.pi * c**4 / 128 * width * np.outer(axis, axis)
    for body in airplane.fuselages:
        areas, places = [float(x.xsec_area()) for x in body.xsecs], to_body([x.xyz_c for x in body.xsecs])
        for k in range(len(places) - 1):
            for normal in np.eye(3)[1:]:
                add(normal, (places[k] + places[k + 1]) / 2, (areas[k] + areas[k + 1]) / 2 * abs(places[k + 1][0] - places[k][0]))
    return air


def linear_system(airplane, op_point, mass_props, aero, gamma=0.0, air=None) -> tuple:
    """
    The matrices A of d(state)/dt = A @ state in stability axes, for [u, w, q, theta] and for [v, p, r, phi]: `asb.get_linearized_dynamics`, whole and with the
    product of inertia, on a path that climbs by `gamma` [deg], and with the mass of the air (`apparent_mass`) if `air` is given. The air adds to the
    masses only. What its momentum does as the airplane turns is in the derivatives, but for a force along the chord, of the second order in the angle of attack.
    """
    level = asb.get_linearized_dynamics(airplane, op_point, mass_props, aero, g=hw.g)
    along, across = np.array(level["A_longitudinal"], dtype=float), np.array(level["A_lateral"], dtype=float)
    along[0, 3], along[1, 3] = -hw.g * np.cosd(gamma), -hw.g * np.sind(gamma)
    across[0, 3], across[3, 2] = hw.g * np.cosd(gamma), np.tand(gamma)
    if air is not None:
        ca, sa = np.cosd(op_point.alpha_deg), np.sind(op_point.alpha_deg)
        turn = np.kron(np.eye(2), np.array([[ca, 0, sa], [0, 1, 0], [-sa, 0, ca]]))  # Body to stability axes
        own = np.zeros((6, 6))
        own[:3, :3] = mass_props.mass * np.eye(3)
        own[3:, 3:] = np.array(mass_props.inertia_tensor, dtype=float) * [[1, -1, 1], [-1, 1, -1], [1, -1, 1]]  # From geometry axes, half a turn about y
        own = turn @ own @ turn.T
        both = own + op_point.atmosphere.density() * turn @ air @ turn.T
        for A, i in ((along, [0, 2, 4]), (across, [1, 3, 5])):
            A[:3] = np.linalg.solve(both[np.ix_(i, i)], own[np.ix_(i, i)] @ A[:3])
    return along, across


def roots(along, across) -> dict:
    """
    The eigenvalues [1/s] of `linear_system`'s matrices by mode: two each of the short period (the faster pair), the phugoid, and the Dutch roll, one of
    the roll and of the spiral. In a pair, that with the positive imaginary part comes first, or else the less stable.
    """
    def ordered(values):
        return sorted((complex(v) for v in values), key=lambda v: (-v.imag, -v.real))

    pitch = sorted(np.linalg.eigvals(along), key=lambda v: (abs(v), v.real))
    side = sorted(np.linalg.eigvals(across), key=lambda v: (abs(v), v.real))
    if abs(side[0].imag) > 1e-9:  # Roll and spiral have met in a slow swing, or the Dutch roll is the slowest
        pair, real = [v for v in side if abs(v.imag) > 1e-9][:2], sorted((v for v in side if abs(v.imag) <= 1e-9), key=abs)
        side = [real[0], *pair, real[1]] if real else side
    return dict(short_period=ordered(pitch[2:]), phugoid=ordered(pitch[:2]), roll_subsidence=[complex(side[3])], dutch_roll=ordered(side[1:3]), spiral=[complex(side[0])])


def damping_ratio(pair) -> float:
    """Of a mode of two eigenvalues: above 1 if it does not swing, NaN if one of the two grows and the other does not."""
    product = (pair[0] * pair[1]).real
    return float(-(pair[0] + pair[1]).real / (2 * product**0.5)) if product > 0 else np.nan


def modes(params, min_sink: dict = None) -> list:
    """
    The rigid-body modes at the minimum-sink trim (`linear_system`, `roots`), with the air's mass.

    Returns a list with one dict per mode: mode (name), eigenvalue (complex, of a pair the less stable) [1/s], damping_ratio,
    frequency [Hz] (damped, of the imaginary part), time_constant [s] (-1/Re, for a decaying mode,
    else None) and time_to_double [s] (ln 2/Re, for a growing mode, else None).
    """
    design = pf._design(params)
    min_sink = pf.optimum(design, "min_sink") if min_sink is None else min_sink
    trim = min_sink["trim"]
    aero = _on_the_glide(derivatives(pf.analysis(design.params), trim.airplane, trim.op_point), min_sink["gamma"])
    found = roots(*linear_system(trim.airplane, trim.op_point, design.mass_props_TOGW, aero, min_sink["gamma"], apparent_mass(trim.airplane)))
    table = []
    for name in MODE_LABELS:
        value = max(found[name], key=lambda v: (v.real, v.imag))
        re, im = value.real, value.imag
        table.append(
            dict(
                mode=name,
                eigenvalue=value,
                damping_ratio=damping_ratio(found[name]) if len(found[name]) == 2 else float(-np.sign(re)),
                frequency=abs(im) / (2 * np.pi),
                time_constant=-1 / re if re < 0 else None,
                time_to_double=np.log(2) / re if re > 0 else None,
            )
        )
    return table


def _on_the_glide(aero: dict, gamma: float) -> dict:
    """`aero` with the drag that the glide's path has, which also holds that of the small parts and the lifting line's correction (`performance`)."""
    return {**aero, "CD": -aero["CL"] * np.tand(gamma)}


def over_speed(params, polar: dict, n_crit: float = 9.0) -> dict:
    """
    The stability at every glide of a speed polar (`performance.speed_polar`): a design held to a static margin at a few
    speeds was unstable between two of them. Each in the wing's shape there, at the polar's angle of attack and elevator,
    about the CG (AeroBuildup).
    speed_margin is the static margin along the trim curve, elevator held, lift equal to weight, the wing free to take its shape at each speed:
    what `Settings.speed_margin_min` holds between the glides. The others hold the shape.

    Returns a dict of arrays over polar["speed"], NaN where the polar is: speed [m/s], static_margin (secants over
    +-`ALPHA_STEP`), derivatives (a dict, as `derivatives`, CD as on the glide), roots and roots_without_air (dicts by mode, the real and the imaginary part of
    each of its eigenvalues [1/s], with and without the air's mass); and of the former short_period_damping, dutch_roll_damping, phugoid_damping (ratios; an overdamped mode's is 1),
    roll_eigenvalue, spiral_eigenvalue, and phugoid_eigenvalue and dutch_roll_eigenvalue (their real parts) [1/s]: above zero the mode grows; and, where the slow
    pitching mode is no oscillation but leaves the trim, pitch_wander [deg] (`pitch_wander`), else NaN.
    """
    design = pf._design(params)
    mass_props = design.mass_props_TOGW
    wing_structure = dsn_module.wing_structure_of(design.params)
    deflection = dsn_module.bend(wing_structure, mass_props.mass * hw.g)
    method = pf.analysis(design.params, n_crit=n_crit)
    names = ("speed_margin", "static_margin", "short_period_damping", "dutch_roll_damping", "phugoid_damping", "roll_eigenvalue", "spiral_eigenvalue",
             "phugoid_eigenvalue", "dutch_roll_eigenvalue", "pitch_wander")
    out = {name: np.full(len(polar["speed"]), np.nan) for name in names}
    by_mode = {k: {m: np.full((len(polar["speed"]), n, 2), np.nan) for m, n in dict(short_period=2, phugoid=2, roll_subsidence=1, dutch_roll=2, spiral=1).items()}
               for k in ("roots", "roots_without_air")}
    derived = {}
    for i, (speed, alpha, elevator) in enumerate(zip(polar["speed"], polar["alpha"], polar["elevator"])):
        if not np.isfinite(alpha):
            continue
        twist, camber = dsn_module.flight_shape(design, wing_structure, speed, alpha, 1.0)
        airplane = dsn_module.deformed_airplane(design, twist, deflection, camber)
        airplane = airplane.with_control_deflections(deflections_deg={"Elevator": elevator})
        airplane.xyz_ref = list(mass_props.xyz_cg)
        op_point = asb.OperatingPoint(velocity=speed, alpha_deg=alpha)
        secant = _alpha_derivatives(method, airplane, op_point)
        out["speed_margin"][i] = _speed_margin(design, wing_structure, deflection, method, speed, alpha, elevator)
        aero = derivatives(method, airplane, op_point)
        gamma = float(polar["gamma"][i])
        aero = _on_the_glide(aero, gamma)
        for k, v in aero.items():
            derived.setdefault(k, np.full(len(polar["speed"]), np.nan))[i] = v
        for key, air in (("roots", apparent_mass(airplane)), ("roots_without_air", None)):
            mode = roots(*linear_system(airplane, op_point, mass_props, aero, gamma, air))
            for name, values in mode.items():
                by_mode[key][name][i] = [(v.real, v.imag) for v in values]
        slow = {name: by_mode["roots"][name][i][:, 0].max() for name in MODE_LABELS}
        out["static_margin"][i] = float(-secant["Cma"] / secant["CLa"])
        for name in ("short_period", "dutch_roll", "phugoid"):
            out[f"{name}_damping"][i] = damping_ratio([complex(*v) for v in by_mode["roots"][name][i]])
        for name, mode in (("roll", "roll_subsidence"), ("spiral", "spiral"), ("phugoid", "phugoid"), ("dutch_roll", "dutch_roll")):
            out[f"{name}_eigenvalue"][i] = slow[mode]
        if out["phugoid_eigenvalue"][i] > 0 and np.isnan(out["phugoid_damping"][i]):
            out["pitch_wander"][i] = pitch_wander(method, airplane, op_point)
    return dict(speed=np.array(polar["speed"], dtype=float), **out, derivatives=derived, **by_mode)


def format_modes(table: list) -> str:
    """The table from `modes`, as text."""
    lines = [f"{'mode':16s} {'eigenvalue [1/s]':>22s} {'damping':>8s} {'f [Hz]':>7s} {'tau [s]':>8s} {'t2 [s]':>8s}"]
    for row in table:
        ev = row["eigenvalue"]
        tau = "" if row["time_constant"] is None else f"{row['time_constant']:.3g}"
        t2 = "" if row["time_to_double"] is None else f"{row['time_to_double']:.3g}"
        lines.append(
            f"{row['mode']:16s} {ev.real:+10.3f} {ev.imag:+10.3f}j {row['damping_ratio']:8.3f} "
            f"{row['frequency']:7.3f} {tau:>8s} {t2:>8s}"
        )
    return "\n".join(lines)


def neutral_point_by_method(params, min_sink: dict = None) -> dict:
    """
    The neutral point x_np [m] and the static margin, by AeroBuildup (NeuralFoil "medium"),
    LiftingLine (NeuralFoil "medium") and VortexLatticeMethod (inviscid, thin surfaces), at the
    minimum-sink trim (its alpha, speed and elevator), with the moments about the CG.

    To find why they differ, each method also runs on parts of the airplane: without the fuselage,
    the wing alone and the V-tail alone (each with the whole airplane's reference area and chord),
    which separates the fuselage's destabilizing moment, the wing's lift slope, the tail's lift
    slope and the downwash at the tail. The VLM has no fuselage model.

    Returns a dict: x_cg [m], mac [m], and per method a dict with x_np [m], static_margin, CLa and
    Cma [1/rad] of the whole airplane, and CLa [1/rad] and x_np [m] of each part ("no_fuselage",
    "wing", "tail"); and tail_efficiency per method: the tail's CLa in the airplane over its CLa
    alone, about (1 - d(epsilon)/d(alpha)) times the change in its dynamic pressure.
    """
    design = pf._design(params)
    min_sink = pf.optimum(design, "min_sink") if min_sink is None else min_sink
    trim = min_sink["trim"]
    airplane, op_point = trim.airplane, trim.op_point
    mac = airplane.c_ref
    x_cg = float(design.mass_props_TOGW.x_cg)
    wing, vtail = airplane.wings

    def part(wings, fuselages):
        return asb.Airplane(
            name=airplane.name, xyz_ref=airplane.xyz_ref, wings=wings, fuselages=fuselages,
            s_ref=airplane.s_ref, c_ref=airplane.c_ref, b_ref=airplane.b_ref,
        )

    parts = dict(
        no_fuselage=part([wing, vtail], []),
        wing=part([wing], []),
        tail=part([vtail], []),
    )
    result = dict(x_cg=x_cg, mac=mac)
    for name, analysis in METHODS.items():
        method = analysis(design.params)
        aero = _alpha_derivatives(method, airplane, op_point)
        entry = dict(
            x_np=float(aero["x_np"]),
            static_margin=(float(aero["x_np"]) - x_cg) / mac,
            CLa=float(aero["CLa"]),
            Cma=float(aero["Cma"]),
        )
        for part_name, part_airplane in parts.items():
            part_aero = _alpha_derivatives(method, part_airplane, op_point)
            entry[part_name] = dict(
                CLa=float(part_aero["CLa"]), x_np=float(part_aero["x_np"])
            )
        entry["tail_efficiency"] = (
            entry["no_fuselage"]["CLa"] - entry["wing"]["CLa"]
        ) / entry["tail"]["CLa"]
        result[name] = entry
    return result


def cg_range(params, x_cgs=None, min_sink: dict = None) -> dict:
    """
    The static margin (AeroBuildup) and the elevator trim in a straight glide at the minimum-sink
    speed of the design as it is, over the CG position x_cg [m] (default: from 15% of the mean
    aerodynamic chord ahead of the design's CG to 10% behind it). The mass and the inertia stay
    those of the design: the CG is moved, as by shifting ballast of no mass.

    Returns a dict of arrays: x_cg [m], static_margin, elevator [deg], alpha [deg], sink_rate [m/s];
    and speed [m/s], x_cg_design [m] and mac [m].
    """
    design = pf._design(params)
    min_sink = pf.optimum(design, "min_sink") if min_sink is None else min_sink
    mass_props = design.mass_props_TOGW
    mac = design.wing.mean_aerodynamic_chord()
    x_cg0 = float(mass_props.x_cg)
    if x_cgs is None:
        x_cgs = x_cg0 + mac * np.linspace(-0.15, 0.10, 11)
    x_cgs = np.array(x_cgs, dtype=float)
    shifted = asb.MassProperties(
        **{k: v for k, v in mass_props.__dict__.items() if k != "x_cg"}, x_cg=x_cgs
    )
    speed = min_sink["speed"]
    glides = pf.glide(design, speed, mass_props=shifted)
    airplane = design.airplane.with_control_deflections(deflections_deg={"Elevator": glides["Elevator"]})
    airplane.xyz_ref = [x_cgs, mass_props.y_cg, mass_props.z_cg]
    aero = _alpha_derivatives(
        pf.analysis(design.params), airplane, asb.OperatingPoint(velocity=speed, alpha_deg=glides["alpha"])
    )
    return dict(
        x_cg=x_cgs,
        static_margin=-aero["Cma"] / aero["CLa"],
        elevator=glides["Elevator"],
        alpha=glides["alpha"],
        sink_rate=glides["sink_rate"],
        speed=speed,
        x_cg_design=x_cg0,
        mac=mac,
    )


def plot_modes(designs: dict, path, tables: dict = None) -> dict:
    """
    The eigenvalues of the modes of `designs` ({label: params}) in the complex plane, upper half
    (each oscillatory mode also has its conjugate), labeled by mode. The real axis is symmetric-log,
    so that the slow modes (spiral, phugoid) show beside the fast roll. Saves to `path`. Returns the
    tables ({label: `modes` result}).
    """
    import matplotlib.pyplot as plt
    import aerosandbox.tools.pretty_plots as p

    tables = tables or {label: modes(params) for label, params in designs.items()}
    colors = pf.design_colors(tables)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.axvspan(0, 100, color="0.95", zorder=0)
    ax.annotate("unstable", (0.02, 0.97), xycoords=("data", "axes fraction"), color="0.5",
                ha="left", va="top", fontsize=9)
    labels = list(tables)
    for label, table in tables.items():
        c = colors[label]
        for row in table:
            ev = row["eigenvalue"]
            ax.plot(ev.real, abs(ev.imag), "o", color=c, ms=7 if c != pf.GRAY else 6)
            if label == labels[-1]:  # Each mode named once, by the last design's point
                ax.annotate(MODE_LABELS.get(row["mode"], row["mode"]), (ev.real, abs(ev.imag)),
                            xytext=(0, 9), textcoords="offset points", ha="center", color="0.3",
                            fontsize=9)
            if row["mode"] == "dutch_roll" and len(labels) > 1:  # Each design named once
                ax.annotate(label, (ev.real, abs(ev.imag)), xytext=(7, -3), textcoords="offset points",
                            ha="left", va="top", color=c, fontsize=9)
    ax.set_xscale("symlog", linthresh=0.1)
    ax.set_ylim(bottom=-0.5)
    real = [row["eigenvalue"].real for t in tables.values() for row in t]
    ax.set_xlim(1.5 * min(min(real), -1), max(0.3, 2 * max(real)))
    p.show_plot(
        "Modes at the minimum-sink trim (AeroBuildup)",
        "Real part of eigenvalue [1/s] (symmetric log)",
        "Imaginary part [rad/s]",
        savefig=str(path), show=False,
    )
    plt.close(fig)
    return tables


def plot_cg_range(designs: dict, path, ranges: dict = None) -> dict:
    """
    Static margin and elevator trim at minimum sink over the CG position, in percent of each design's
    mean aerodynamic chord behind the wing's root leading edge, with each design's own CG marked.
    Saves to `path`. Returns the ranges ({label: `cg_range` result}).
    """
    import matplotlib.pyplot as plt
    import aerosandbox.tools.pretty_plots as p

    ranges = ranges or {label: cg_range(params) for label, params in designs.items()}
    colors = pf.design_colors(ranges)
    fig, axes = plt.subplots(2, 1, figsize=(7, 6), sharex=True)
    for label, r in ranges.items():
        c = colors[label]
        x = 100 * r["x_cg"] / r["mac"]
        x0 = 100 * r["x_cg_design"] / r["mac"]
        axes[0].plot(x, 100 * r["static_margin"], color=c, lw=2)
        axes[1].plot(x, r["elevator"], color=c, lw=2)
        sm0 = 100 * np.interp(r["x_cg_design"], r["x_cg"], r["static_margin"])
        axes[0].plot(x0, sm0, "o", color=c)
        axes[0].annotate(f"{sm0:.1f}% at the CG\nof the design", (x0, sm0), xytext=(8, 4),
                         textcoords="offset points", ha="left", va="bottom", color=c, fontsize=9)
        axes[1].annotate(label, (x[-1], r["elevator"][-1]), xytext=(-6, 4),
                         textcoords="offset points", ha="right", va="bottom", color=c, fontsize=10)
        axes[1].plot(x0, np.interp(r["x_cg_design"], r["x_cg"], r["elevator"]), "o", color=c)
    axes[0].axhline(0, color="0.8", lw=1, zorder=0)
    axes[0].set_ylabel("Static margin [% MAC]")
    axes[1].set_ylabel("Elevator trim at min sink [deg]\n(+: trailing edge down)")
    plt.sca(axes[1])
    p.show_plot("CG range (AeroBuildup)", "CG behind the wing's root leading edge [% MAC]", None,
                savefig=str(path), show=False, label_current_axes_only=True)
    plt.close(fig)
    return ranges


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    paths = [pf.DESIGN_2023] + [Path(a) for a in argv]
    designs = {
        ("2023" if path == pf.DESIGN_2023 else path.stem): dsn_module.load_params(path)
        for path in paths
    }
    BUILD.mkdir(parents=True, exist_ok=True)
    minima = {label: pf.optimum(params, "min_sink") for label, params in designs.items()}
    tables = plot_modes(
        designs, BUILD / "modes.png",
        {label: modes(params, minima[label]) for label, params in designs.items()},
    )
    ranges = plot_cg_range(
        designs, BUILD / "cg_range.png",
        {label: cg_range(params, min_sink=minima[label]) for label, params in designs.items()},
    )
    text = []
    summary = {}
    for label, params in designs.items():
        neutral = neutral_point_by_method(params, minima[label])
        text += [f"== {label}", format_modes(tables[label]), ""]
        for name in METHODS:
            e = neutral[name]
            text.append(
                f"{name:20s} x_np {1e3 * e['x_np']:6.1f} mm  SM {100 * e['static_margin']:+5.1f}%  "
                f"CLa {e['CLa']:.3f}/rad, wing {e['wing']['CLa']:.3f} with x_np "
                f"{1e3 * e['wing']['x_np']:.1f} mm, tail alone {e['tail']['CLa']:.3f} with x_np "
                f"{1e3 * e['tail']['x_np']:.1f} mm, tail efficiency {e['tail_efficiency']:.2f}, "
                f"x_np without fuselage {1e3 * e['no_fuselage']['x_np']:.1f} mm"
            )
        text.append("")
        summary[label] = dict(
            modes=[{**row, "eigenvalue": [row["eigenvalue"].real, row["eigenvalue"].imag]}
                   for row in tables[label]],
            neutral_point=neutral,
            cg_range={k: np.asarray(v, dtype=float).tolist() for k, v in ranges[label].items()},
        )
    (BUILD / "summary.txt").write_text("\n".join(text) + "\n")
    (BUILD / "summary.json").write_text(json.dumps(summary, indent=4, default=float) + "\n")
    print("\n".join(text))


if __name__ == "__main__":
    main()
