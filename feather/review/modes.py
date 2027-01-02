"""
How the eigenmodes move with the airspeed, and what they rest on: derivatives, inertias, the mass of the air, other methods, and what they leave out.

The poles over the speed are `stability.over_speed`'s. Here, at the optimizer's glides: what changes them, the same by other methods (the lifting line, the
vortex lattice, and AVL, whose command `avl` must be on the PATH for `compute`), and what the ruddervators can do.
"""

import copy
import shutil
import subprocess
import tempfile
from pathlib import Path

import aerosandbox as asb
import numpy as np

import make_explorer
from feather import design as dsn
from feather import geometry as geo
from feather import handling, structure, transition
from feather import hardware as hw
from feather.analysis import performance as pf
from feather.analysis import stability as st

SIDEWAYS = [f"{c}{x}" for x in "bpr" for c in ("CY", "Cl", "Cn")]
ALONG = ["CLa", "CDa", "Cma", "CLq", "CDq", "Cmq"]
JONES = ((0.165, 0.0455), (0.335, 0.3))  # Of the lift that comes late, its share and its rate per half chord flown (R. T. Jones, NACA Rep. 681, 1940)


def glides(perf: dict) -> list:
    """[(speed, alpha, elevator, path angle)] at which the optimizer held its limits, slowest first."""
    return list(zip(*make_explorer.held_glides(perf).values()))


def at(design, speed, alpha, elevator, rudder=0.0, bank=0.0):
    """The airplane in the shape that it takes in a glide, its moments about the CG."""
    wing = dsn.wing_structure_of(design.params)
    twist, camber = dsn.flight_shape(design, wing, speed, alpha, 1 / np.cos(np.radians(bank)))
    airplane = dsn.deformed_airplane(design, twist, dsn.bend(wing, design.mass_props_TOGW.mass * hw.g), camber)
    airplane = airplane.with_control_deflections(deflections_deg=dict(Elevator=elevator, Rudder=rudder))
    airplane.xyz_ref = list(design.mass_props_TOGW.xyz_cg)
    return airplane


def part(airplane, wings):
    return asb.Airplane(name="Feather", wings=wings, xyz_ref=airplane.xyz_ref, s_ref=airplane.s_ref, c_ref=airplane.c_ref, b_ref=airplane.b_ref)


def number(x) -> float:
    return float(np.ravel(x)[0])


def avl_modes(airplane, mass_props, op_point, CL) -> list:
    """AVL's own eigenvalues [1/s], with its apparent mass, trimmed to `CL` and no pitching moment by the elevator, in level flight."""
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        airplane.export_AVL(folder / "a.avl", include_fuselages=False)
        mass_props.export_AVL_mass_file(folder / "a.mass")
        keys = ["plop", "g", "", "mass a.mass", "mset 0", "oper", "m", f"v {op_point.velocity}", f"d {op_point.atmosphere.density()}", "", f"a c {CL}", "d1 pm 0", "x", "", "mode", "n", "w", "a.eig", "", "quit", ""]
        subprocess.run(["avl", "a.avl"], cwd=folder, input="\n".join(keys), text=True, capture_output=True, timeout=300)
        rows = [line.split() for line in (folder / "a.eig").read_text().splitlines() if line.strip() and not line.startswith("#")]
    return [[float(r[1]), float(r[2])] for r in rows]


def compute(params: dict, perf: dict) -> dict:
    """
    At the optimizer's glides, the poles and what changes them (`variants`), and the neutral point by the lifting line and the vortex lattice, and the derivatives
    by AVL (wing and tail only, in the shape that the wing has there). Some 10 minutes.
    """
    design = dsn.make_design(params)
    found = []
    for glide in glides(perf):
        speed, alpha, elevator, _ = glide
        airplane, op_point = at(design, speed, alpha, elevator), asb.OperatingPoint(velocity=speed, alpha_deg=alpha)
        row = dict(speed=speed)
        for name, method in (("lifting_line", pf.analysis(params, method=asb.LiftingLine)), ("vortex_lattice", transition.wing_analysis(params, method=asb.VortexLatticeMethod))):
            row[name] = {k: number(v) for k, v in st._alpha_derivatives(method, airplane, op_point).items()}
        # The downwash at the tail over the angle of attack: the tail's lift slope in the airplane over its own
        slopes = []
        for wings in (airplane.wings, airplane.wings[:1], airplane.wings[1:]):
            slopes.append(number(st._alpha_derivatives(transition.wing_analysis(params, method=asb.VortexLatticeMethod), part(airplane, wings), op_point)["CLa"]))
        row["vortex_lattice"]["tail_ratio"] = (slopes[0] - slopes[1]) / slopes[2]
        if shutil.which("avl"):
            for wing in airplane.parts:
                if isinstance(wing, asb.Wing):  # Enough vortices for AVL to put one edge on each rib
                    wing.analysis_specific_options[asb.AVL] = dict(spanwise_resolution=90 if len(wing.xsecs) > 10 else 24)
            only = part(airplane, airplane.wings)
            a = asb.AVL(airplane=only, op_point=op_point, timeout=300).run()
            row["avl"] = {k: number(a[k]) for k in ("CL", "x_np", "CLa", "Cma", "CLq", "Cmq", *SIDEWAYS)}
            if abs(speed / perf["speed"] - 1) < 1e-6:
                row["avl"]["own_modes"] = avl_modes(only, design.mass_props_TOGW, op_point, design.mass_props_TOGW.mass * hw.g / (op_point.dynamic_pressure() * airplane.s_ref))
        found.append({**variants(design, glide, row.get("avl")), "other": row})
    return dict(glides=found, control=control(design, perf))


def tail_slopes(method, airplane, op_point, step=st.ALPHA_STEP) -> dict:
    """
    The tail's lift slopes, per radian of the airplane's angle of attack and on the wing's area: `alpha`, as the airplane pitches; `own`, as the tail alone is
    turned behind the wing, at the same flow; `alone`, without the wing. alpha / own is 1 less the slope of the downwash. alpha / alone is not: the tail without
    the wing flies at another angle, where its lift curve has another slope.
    """
    def lift(offset=0.0, turn=0.0, alone=False):
        wing, tail = airplane.wings
        tail = copy.deepcopy(tail)
        for xsec in tail.xsecs:
            xsec.twist_deg = xsec.twist_deg + turn
        shifted = copy.copy(op_point)
        shifted.alpha_deg = op_point.alpha_deg + offset
        aero = method(airplane=part(airplane, [tail] if alone else [wing, tail]), op_point=shifted).run()
        return number(aero["wing_aero_components"][-1].L) / (number(op_point.dynamic_pressure()) * airplane.s_ref)

    edge, inner = (np.array(airplane.wings[1].xsecs[k].xyz_le, dtype=float) for k in (-1, 0))
    lean = abs(edge[1] - inner[1]) / np.hypot(*(edge - inner)[1:])  # Of a panel's angle, per angle of the airplane
    per = 2 * np.radians(step)
    return dict(lift=lift(), alpha=(lift(step) - lift(-step)) / per, own=(lift(turn=step * lean) - lift(turn=-step * lean)) / per, alone=(lift(step, alone=True) - lift(-step, alone=True)) / per)


def roll_dies_out(Clp, inertia, airplane, op_point, late) -> float:
    """[s] until a roll rate is down to 1/e, the airplane free in roll alone: with `late`, the lift follows Jones's fit of Wagner's function on the mean chord."""
    q = number(op_point.dynamic_pressure())
    rate = q * airplane.s_ref * airplane.b_ref**2 / (2 * op_point.velocity) * Clp / inertia
    if not late:
        return -1 / rate
    half_chords = 2 * op_point.velocity / airplane.c_ref
    # p' = rate (p - x1 - x2): the x, what of the lift is still to come, grow with each change of p and fade with the way flown
    A = np.array([[rate, -rate, -rate], *([s * rate, -s * rate - (k == 0) * r * half_chords, -s * rate - (k == 1) * r * half_chords] for k, (s, r) in enumerate(JONES))])
    values, vectors = np.linalg.eig(A)
    start = np.linalg.solve(vectors, np.array([1, *(s for s, _ in JONES)], dtype=complex))
    t = np.linspace(0, 0.5, 5001)
    p = (vectors[0] * start * np.exp(np.outer(t, values))).sum(axis=1).real
    return float(t[np.argmax(p < np.exp(-1))])


def variants(design, glide, lattice: dict | None) -> dict:
    """The poles of one glide, and those with one thing of the model changed at a time."""
    speed, alpha, elevator, gamma = glide
    mass = design.mass_props_TOGW
    airplane, op_point, method = at(design, speed, alpha, elevator), asb.OperatingPoint(velocity=speed, alpha_deg=alpha), pf.analysis(design.params)
    aero, air = st._on_the_glide(st.derivatives(method, airplane, op_point), gamma), st.apparent_mass(airplane)

    def poles(aero=aero, gamma=gamma, air=air):
        return {k: [[v.real, v.imag] for v in values] for k, values in st.roots(*st.linear_system(airplane, op_point, mass, aero, gamma, air)).items()}

    out = dict(page=poles(), without_air=poles(air=None), level=poles(gamma=0.0))
    point = method(airplane=airplane, op_point=op_point).run_with_stability_derivatives()
    out["at_a_point"] = poles({**aero, **{k: number(point[k]) for k in (*ALONG, *SIDEWAYS)}})
    # The wing free to take its shape at each angle of attack and speed
    def free(V, a):
        r = method(airplane=at(design, V, a, elevator), op_point=asb.OperatingPoint(velocity=V, alpha_deg=a)).run()
        return {k: number(r[k]) for k in ("CL", "CD", "Cm")}
    low, high, slow, fast = free(speed, alpha - st.ALPHA_STEP), free(speed, alpha + st.ALPHA_STEP), free(0.96 * speed, alpha), free(1.04 * speed, alpha)
    out["free_shape"] = poles({**aero, **{f"{k}a": (high[k] - low[k]) / np.radians(2 * st.ALPHA_STEP) for k in low}, **{f"{k}u": (fast[k] - slow[k]) / 0.08 for k in low}})
    # The downwash that reaches the tail late: slow motions see it as a derivative by the rate of the angle of attack; the fast one is over before it comes
    tail = tail_slopes(method, airplane, op_point)
    arm = (airplane.wings[1].aerodynamic_center()[0] - airplane.xyz_ref[0]) / airplane.c_ref
    way = airplane.wings[1].aerodynamic_center()[0] - airplane.wings[0].aerodynamic_center()[0]
    missing = tail["own"] - tail["alpha"]
    late = 2 * way / airplane.c_ref * missing
    out["downwash_late"] = poles({**aero, "CLadot": late, "Cmadot": -late * arm})
    out["downwash_never"] = poles({**aero, "CLa": aero["CLa"] + missing, "Cma": aero["Cma"] - missing * arm})
    if lattice:
        out["avl"] = poles({**aero, **{k: lattice[k] for k in ("CLa", "Cma", "CLq", "Cmq", *SIDEWAYS)}})
    return dict(speed=speed, poles=out, tail={**tail, "arm": arm, "delay": way / speed}, aero=aero, Clp_at_the_point=number(point["Clp"]), Cnb_at_the_point=number(point["Cnb"]))


def control(design, perf: dict) -> dict:
    """What the ruddervators do, and what is left of their travel in the turns."""
    mass, method, travel = design.mass_props_TOGW, pf.analysis(design.params), geo.ruddervator_travel(design.params)
    rows = []
    for glide in glides(perf):
        speed, alpha, elevator, gamma = glide
        op_point = asb.OperatingPoint(velocity=speed, alpha_deg=alpha)

        def run(de=0.0, dr=0.0):
            r = method(airplane=at(design, speed, alpha, elevator + de, dr), op_point=op_point).run()
            return {k: number(r[k]) for k in ("CL", "CY", "Cl", "Cm", "Cn")}

        up, down, side = run(-2.0), run(2.0), run(0.0, 2.0)
        row = dict(speed=speed, elevator=elevator)
        row.update({f"{k}de": (down[k] - up[k]) / np.radians(4) for k in ("CL", "Cm")})
        row.update({f"{k}dr": side[k] / np.radians(2) for k in ("CY", "Cl", "Cn")})
        # A rudder held, without what gravity does to a bank: the roll rate that it settles to
        airplane = at(design, speed, alpha, elevator)
        aero, air = st._on_the_glide(st.derivatives(method, airplane, op_point), gamma), st.apparent_mass(airplane)
        _, A = st.linear_system(airplane, op_point, mass, aero, gamma, air)
        ca, sa = np.cos(np.radians(alpha)), np.sin(np.radians(alpha))
        QS, b = number(op_point.dynamic_pressure()) * airplane.s_ref, airplane.b_ref
        full = run(0.0, travel - abs(elevator))

        def push(c):  # The accelerations that a rudder's coefficients give, of [v, p, r] in stability axes
            load = np.array([c["CY"] * QS, 0, 0, c["Cl"] * QS * b, 0, c["Cn"] * QS * b])
            own = np.zeros((6, 6))
            own[:3, :3] = mass.mass * np.eye(3)
            own[3:, 3:] = np.array(mass.inertia_tensor, dtype=float)
            turn = np.array([[ca, 0, sa], [0, 1, 0], [-sa, 0, ca]])
            both = own + number(op_point.atmosphere.density()) * air
            i = [1, 3, 5]
            rates = np.linalg.solve(both[np.ix_(i, i)], load[[0, 3, 5]])
            return np.array([rates[0], *(turn @ [rates[1], 0, rates[2]])[[0, 2]]])

        settled = -np.linalg.solve(A[:3, :3], push(side) / 2)
        row["roll_rate_per_deg"], row["roll_helix_per_deg"] = float(np.degrees(settled[1])), float(settled[1] * b / (2 * speed))
        # Full rudder from wings level, by these linear equations: the bank that it comes to
        B, state, step = np.array([*push(full), 0.0]), np.zeros(4), 1e-3
        row["full_rudder"], row["bank_settled"] = travel - abs(elevator), float(np.degrees(-np.linalg.solve(A, B)[3]))
        for n in range(1, 2001):
            state = state + step * (A @ state + B)
            if n % 1000 == 0:
                row[f"bank_{n // 1000}_s"] = float(np.degrees(state[3]))
        rows.append(row)

    e, r, V = perf["turn_elevator"], perf["turn_rudder"], perf["turn_speed"]
    bank = dsn.Settings().turn_bank_angle
    op_point = handling.steady_turn(V, perf["turn_alpha"], perf["turn_sideslip"], bank, perf["turn_gamma"])
    q = number(op_point.dynamic_pressure())
    airplane = at(design, V, perf["turn_alpha"], e, r, bank)
    both = np.array(mass.inertia_tensor, dtype=float) + number(op_point.atmosphere.density()) * st.apparent_mass(airplane)[3:, 3:]

    def moments(e, r):
        aero = method(airplane=at(design, V, perf["turn_alpha"], e, r, bank), op_point=op_point).run()
        return q * airplane.s_ref * np.array([number(aero["Cl"]) * airplane.b_ref, number(aero["Cm"]) * airplane.c_ref, number(aero["Cn"]) * airplane.b_ref])

    now, side = moments(e, r), np.sign(r)
    left = {}
    for name, to in (("nose_up", (-(travel - abs(r)), r)), ("nose_down", (travel - abs(r), r)), ("rudder_in", (e, side * (travel - abs(e)))), ("rudder_out", (e, -side * (travel - abs(e))))):
        left[name] = dict(elevator=to[0], rudder=to[1], acceleration=np.degrees(np.linalg.solve(both, moments(*to) - now)).tolist())  # Roll, pitch, yaw, body axes [deg/s^2]
    return dict(glides=rows, travel=travel, turn=dict(speed=V, bank=bank, sideslip=perf["turn_sideslip"], elevator=e, rudder=r, used=abs(e) + abs(r), left=left))


def climb(design, perf: dict) -> dict:
    """The spiral of the climb at full power [1/s], at its speed [m/s] and path [deg], and what it would be in level flight; the propeller's own effects left out."""
    speed, gamma = perf["climb_speed"], float(np.degrees(np.arcsin(perf["climb_rate"] / perf["climb_speed"])))
    airplane, op_point = at(design, speed, perf["climb_alpha"], perf["climb_elevator"]), asb.OperatingPoint(velocity=speed, alpha_deg=perf["climb_alpha"])
    aero, air = st.derivatives(pf.analysis(design.params), airplane, op_point), st.apparent_mass(airplane)
    spiral = lambda path: st.roots(*st.linear_system(airplane, op_point, design.mass_props_TOGW, aero, path, air))["spiral"][0].real  # noqa: E731
    return dict(speed=speed, gamma=gamma, spiral=spiral(gamma), spiral_level=spiral(0.0))


def data(params: dict, perf: dict, page: dict, saved: dict | None) -> dict:
    over = page.get("stability_over_speed") or {}
    if saved is None or "roots" not in (over.get("polar") or {}):  # Not computed for this design, or a package analyzed before the roots were kept
        return {}
    design = dsn.make_design(params)
    mass, flown = design.mass_props_TOGW, glides(perf)
    airplane = at(design, *flown[[g[0] for g in flown].index(perf["speed"])][:3])
    density = number(asb.OperatingPoint().atmosphere.density())
    air = density * st.apparent_mass(airplane)
    alone = density * st.apparent_mass(part(airplane, airplane.wings[:1]))
    cases = copy.deepcopy(saved["glides"])
    for case in cases:  # The static margin with the vortex lattice's slope of the downwash in place of AeroBuildup's
        aero, tail = case["aero"], case["tail"]
        case["static_margin"] = -aero["Cma"] / aero["CLa"]
        change = tail["own"] * case["other"]["vortex_lattice"]["tail_ratio"] - tail["alpha"]
        case["static_margin_lattice_downwash"] = -(aero["Cma"] - change * tail["arm"]) / (aero["CLa"] + change)
        op_point = asb.OperatingPoint(velocity=case["speed"])
        rolls = (("without_air", mass.Ixx, False), ("air", mass.Ixx + air[3, 3], False), ("late", mass.Ixx + air[3, 3], True))
        case["roll_time"] = {name: roll_dies_out(aero["Clp"], number(inertia), airplane, op_point, late) for name, inertia, late in rolls}
    c = page["circling"]["midday"]
    turns = [dict(bank=bank, speed=V, elevator=e, rudder=r, used=abs(e) + abs(r)) for bank, V, e, r in zip(*(c[k] for k in ("bank_angle", "speed", "elevator", "rudder"))) if V is not None and np.isfinite(V)]
    return dict(
        reference=dict(area=airplane.s_ref, chord=airplane.c_ref, span=airplane.b_ref, density=density, gravity=hw.g, cg=[float(x) for x in mass.xyz_cg], steps=st.STEPS),
        mass=dict(mass=number(mass.mass), **{k: number(getattr(mass, k)) for k in ("Ixx", "Iyy", "Izz", "Ixz")}),
        air=dict(heave=air[2, 2], heave_wing=alone[2, 2], side=air[1, 1], Ixx=air[3, 3], Iyy=air[4, 4], Izz=air[5, 5], Ixz=air[3, 5], matrix=air),
        glides=cases, climb=climb(design, perf), control={**saved["control"], "turns": turns},
        volumes=dict(horizontal=perf["horizontal_tail_volume"], vertical=perf["vertical_tail_volume"], fin=number(structure.fin_effectiveness(params)), B=perf["spiral_parameter"], B_CL=perf["roll_control_CL"],
                     B_least_sink=perf["spiral_parameter"] * perf["roll_control_CL"] / perf["CL"], CL=perf["CL"], roll_control=perf["roll_control"],
                     arm=number(design.vtail.aerodynamic_center()[0] - mass.x_cg), tail_area=number(design.vtail.area()),
                     tail_reynolds=perf["reynolds"] * number(design.vtail.mean_aerodynamic_chord()) / perf["wing_mac"]),
    )
