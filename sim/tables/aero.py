"""
The airplane as the simulator flies it, from the design: `flight-tables.bin`, for sim/pack.

    python -W ignore sim/tables/aero.py [sim/tables/out/flight-tables.bin]   # Some minutes, on 8 cores with 16 GB

Everything comes from `designs/feather.json`, its `.performance.json` and `feather`'s models: the sections that the air sees, by NeuralFoil
(turbulent under the wing behind the spar), over the full circle; the masses and stiffnesses; the pod, by its outline; the motor, the cell and
the propeller; the limits. The file: the length of a JSON header (u32, little-endian), the header, and the tables, i16, one after another, in
the order of the header's "tables". `sim/flight/src/airplane/tables.rs` reads it.
"""

import json
import struct
import sys
from pathlib import Path

import aerosandbox as asb
import numpy as np

from feather import constructions
from feather import blades
from feather import design as dsn
from feather import geometry as geo
from feather import hardware as hw
from feather import propulsion
from feather import structure
from feather.analysis import structures
from aerosandbox.aerodynamics.aero_3D.aero_buildup_submodels.fuselage_aerodynamics_utilities import jorgensen_eta

ROOT = Path(__file__).resolve().parents[2]
DESIGN = ROOT / "designs" / "feather.json"

### The tables' axes. Angles of attack: fine where the lift jumps (cl 0.7 to 0.9 within a degree)
ALPHA = np.concatenate([np.arange(-180, -30, 7.5), np.arange(-30, -14, 2.0), np.arange(-14, 16, 0.25), np.arange(16, 30, 2.0), np.arange(30, 180.1, 7.5)])
WING_RE = np.array([5e3, 8e3, 12e3, 17e3, 24e3, 34e3, 50e3, 75e3, 120e3])
WING_ETA = np.array([0.0, 0.4, 0.7, 1.0])
FLEX = np.array([-6.0, -2.5, -1.0, 0.5])  # Of the aft section, about the spar [deg, trailing edge down]
N_CRIT = np.array([9.0, 11.0])
TAIL_RE = np.array([3e3, 6e3, 12e3, 24e3, 50e3, 100e3])
DEFLECTION = np.arange(-30, 30.1, 2.5)  # Of a ruddervator [deg]
MODEL = "medium"  # NeuralFoil's, as in all the design's analyses, so that the two can be compared


def numbers(x, digits=6):
    """`x` for JSON: numbers of so many digits."""
    if isinstance(x, dict):
        return {k: numbers(v, digits) for k, v in x.items()}
    if isinstance(x, (list, tuple, np.ndarray)):
        return [numbers(v, digits) for v in x]
    return x if isinstance(x, (str, bool)) or x is None else float(f"{float(x):.{digits}g}")


def grid(airfoil, reynolds, **kwargs):
    """NeuralFoil over `ALPHA` by `reynolds`, each result an array of that shape."""
    a, r = (v.ravel() for v in np.meshgrid(ALPHA, reynolds, indexing="ij"))
    aero = airfoil.get_aero_from_neuralfoil(alpha_deg=a, Re=r, model_size=MODEL, **kwargs)
    return {k: np.broadcast_to(np.asarray(v, dtype=float), a.shape).reshape(len(ALPHA), len(reynolds)) for k, v in aero.items()}


def aft_moment(aero, x_spar):
    """`design.aft_moment_coefficient` of attached flow; past 15 degrees, where NeuralFoil's boundary layer is an extrapolation, a flat plate's even
    load, the normal force over the chord, faded in over 5 degrees."""
    alpha = ALPHA[:, None]
    normal = aero["CL"] * np.cos(np.radians(alpha)) + aero["CD"] * np.sin(np.radians(alpha))
    plate = normal * (1 - x_spar) ** 2 / 2
    share = np.clip((np.abs(alpha) - 15) / 5, 0, 1)
    return (1 - share) * dsn.aft_moment_coefficient(aero, x_spar) + share * plate


def wing_sections(params):
    """cl, sqrt(cd), cm about the quarter chord and the aft section's moment about the spar, by n_crit, eta, flex, angle and Reynolds number."""
    settings, variables = constructions.settings_of(params), constructions.variables_of(params)
    x_spar = params["spar_x_over_c"]
    out = np.zeros((4, len(N_CRIT), len(WING_ETA), len(FLEX), len(ALPHA), len(WING_RE)))
    for j, eta in enumerate(WING_ETA):
        chord = float(geo.wing_chords(params, eta)[0])
        section = dsn._with_transition(params, constructions.air_section(geo.wing_airfoil_at(params, float(eta)), chord, settings, variables, x_spar))
        for i, n_crit in enumerate(N_CRIT):
            for k, flex in enumerate(FLEX):
                aero = grid(section, WING_RE, n_crit=n_crit, control_surfaces=[asb.ControlSurface(name="aft", hinge_point=x_spar, deflection_deg=flex)])
                out[:, i, j, k] = aero["CL"], np.sqrt(aero["CD"]), aero["CM"], aft_moment(aero, x_spar)
    return out


def hinge_fraction(params):
    """The tail's one fraction of the chord ahead of its hinge. The flight model (`sim/flight`: `Tail::hinge_fraction`) has no other."""
    h = np.ravel(params["vtail_hinge_fraction"])
    if np.ptp(h) > 1e-3:
        raise NotImplementedError(f"The simulator takes one hinge fraction for the whole tail panel; this design's goes from {h[0]:.3f} at the root to {h[-1]:.3f} at the tip (feather.geometry.vtail_hinge_fraction).")
    return float(h[0])


def tail_sections(params):
    """The same of the tail's sheet at its mean chord, without the last, by deflection, angle and Reynolds number."""
    section = geo.tail_airfoil(params)
    out = np.zeros((3, len(DEFLECTION), len(ALPHA), len(TAIL_RE)))
    for k, deflection in enumerate(DEFLECTION):
        flap = asb.ControlSurface(name="ruddervator", hinge_point=hinge_fraction(params), deflection_deg=deflection)
        aero = grid(section, TAIL_RE, xtr_lower=1.0, control_surfaces=[flap])
        out[:, k] = aero["CL"], np.sqrt(aero["CD"]), aero["CM"]
    return out


def beam_modes(stiffness, mass, order, n=2):
    """
    The `n` lowest modes of a half wing clamped at its root, of finite elements between its fine stations: `order` 2 bends (stiffness EI, mass per
    length), 1 twists (GJ, polar inertia per length). `stiffness` and `mass`: (s, values). Returns the shapes at the stations [m/m, or rad/rad: 1 at the
    tip], their slopes (of a bend), and their generalized stiffnesses.
    """
    s = stiffness[0]
    m = len(s)
    size = m * order
    K, M = np.zeros((size, size)), np.zeros((size, size))
    for e in range(m - 1):
        L = s[e + 1] - s[e]
        k, mu = (stiffness[1][e] + stiffness[1][e + 1]) / 2, (mass[1][e] + mass[1][e + 1]) / 2
        dofs = np.arange(e * order, (e + 2) * order)
        if order == 2:
            ke = k / L**3 * np.array([[12, 6 * L, -12, 6 * L], [6 * L, 4 * L**2, -6 * L, 2 * L**2], [-12, -6 * L, 12, -6 * L], [6 * L, 2 * L**2, -6 * L, 4 * L**2]])
            me = mu * L / 420 * np.array([[156, 22 * L, 54, -13 * L], [22 * L, 4 * L**2, 13 * L, -3 * L**2], [54, 13 * L, 156, -22 * L], [-13 * L, -3 * L**2, -22 * L, 4 * L**2]])
        else:
            ke, me = k / L * np.array([[1, -1], [-1, 1]]), mu * L / 6 * np.array([[2, 1], [1, 2]])
        K[np.ix_(dofs, dofs)] += ke
        M[np.ix_(dofs, dofs)] += me
    K, M = K[order:, order:], M[order:, order:]
    chol = np.linalg.inv(np.linalg.cholesky(M))
    values, vectors = np.linalg.eigh(chol @ K @ chol.T)
    shapes, slopes, stiff = [], [], []
    for i in range(n):
        v = np.concatenate([np.zeros(order), chol.T @ vectors[:, i]])
        v = v / v[-order]
        shapes.append(v[::order])
        slopes.append(v[1::2] if order == 2 else np.gradient(v, s))
        stiff.append(float(v[order:] @ K @ v[order:]))
    return shapes, slopes, stiff


def wing(params, design, performance):
    """The wing: its stations' geometry, its mass along the span, its modes, and what its spar and sheets carry."""
    ws = dsn.wing_structure_of(params)
    eta, chord = np.asarray(ws["eta"], dtype=float), np.asarray(ws["chord"], dtype=float)
    # The simulator's wing twists about one straight axis, which it takes to be its spar: the one that stands for the D-box with its film and trailing-edge strip
    beam = structure.on_one_axis(ws, float(structure.helmbold(design.wing.aspect_ratio())))
    half, x_spar = params["span"] / 2, beam["spar_x_over_c"]
    mass, x_mass = (np.asarray(v, dtype=float) for v in structure.mass_per_length(ws))
    glue = 1 + hw.wing_glue_fraction[params["wing_construction"]]
    # Each part's distance from the section's center of mass, and a twelfth of what it spreads over: of the covering and the ribs, the aft section
    inertia = sum(np.asarray(m, dtype=float) * ((np.asarray(x, dtype=float) - x_mass) * chord) ** 2 for m, x in ws["parts"].values())
    spread = sum(np.asarray(ws["parts"][k][0], dtype=float) * ((1 - x_spar) * chord) ** 2 / 12 for k in ("wing_covering", "wing_ribs", "wing_rib_caps") if k in ws["parts"])
    about_spar = inertia + spread + mass * ((x_mass - x_spar) * chord) ** 2
    fine = np.linspace(0, 1, 81)

    def at(values):
        return np.interp(fine, eta, np.asarray(values, dtype=float))

    along = fine * half * ws["spar_length_factor"]
    bends, slopes, k_bend = beam_modes((along, at(beam["EI"])), (along, at(mass) * glue), 2)
    twists, _, k_twist = beam_modes((along, at(beam["GJ"])), (along, at(about_spar) * glue), 1)
    pick = lambda rows: [np.interp(eta, fine, row) for row in rows]  # noqa: E731

    # What bending moment each station carries: at the ultimate load, the members' shares of their limits u, of the margins (1 - u) / (1 + u)
    load_1g = np.asarray(structure.lift_per_length(ws, performance["mass"] * hw.g)) - hw.g * mass
    moment = structure.N_ULTIMATE * np.asarray(structure.bending_moment(ws, load_1g))
    used = np.max([(1 - np.asarray(performance[f"wing_{k}"])) / (1 + np.asarray(performance[f"wing_{k}"]))
                   for k in ("cap_compressive_strength", "cap_buckling_on_web", "web_shear_strength", "web_shear_buckling")], axis=0)
    capacity = np.where(moment > 1e-3 * moment[0], moment / np.maximum(used, 1e-3), 0)
    capacity = np.maximum.accumulate(capacity[::-1])[::-1]
    settings, variables = dsn.constructions.settings_of(params), dsn.constructions.variables_of(params)
    ribs, step = constructions.rib_drag_coefficients(geo.wing_airfoil_at(params, eta), chord, 1.0, settings, variables, params["spar_x_over_c"])
    sec = ws["section"]
    return dict(
        half_span=half, dihedral=np.radians(params["wing_dihedral"]), sweep=np.radians(params.get("wing_sweep", 0.0)), x_spar=x_spar,
        eta=eta, chord=np.asarray(dsn.air_chords(params), dtype=float), chord_built=chord, x_le=np.asarray(geo.wing_leading_edge_x(params, chord, eta), dtype=float),
        twist=np.radians(np.asarray(geo.wing_twists(params), dtype=float)),
        mass=mass * glue, x_mass=x_mass, inertia=(inertia + spread) * glue,
        bend=pick(bends), bend_slope=pick(slopes), bend_stiffness=k_bend, torsion=pick(twists), torsion_stiffness=k_twist,
        aft_turn=np.asarray(sec["covering_te_rotation"], dtype=float) * np.ones(len(eta)), aft_compliance=np.asarray(sec["aft_compliance"], dtype=float),
        rib_drag=np.asarray(ribs, dtype=float), step_drag=np.asarray(step, dtype=float), moment_capacity=capacity, moment_limit=moment / structure.FACTOR_OF_SAFETY,
    )


def tail(params, performance):
    """The V-tail's panels, its boom, the horns' rods and what they carry."""
    tab = geo.vtail_adapter(params)
    span, x_wing = params["vtail_panel_span"], float(geo.wing_mount_end(params))
    along = (np.linspace(x_wing, params["x_tail"], 41) - params["x_nose"]) / (params["x_tail"] - params["x_nose"])
    outer, inner = (np.asarray(v, dtype=float) for v in geo.boom_diameters(params, along))
    EI = hw.boom_youngs_modulus * np.pi / 64 * (outer**4 - inner**4)
    x = np.linspace(0, params["x_tail"] - x_wing, 41)
    # A unit load at the tail bends the boom, clamped behind the wing's mount: its shape, 1 at the tail
    curvature = (x[-1] - x) / EI
    slope = np.concatenate([[0], np.cumsum((curvature[1:] + curvature[:-1]) / 2 * np.diff(x))])
    down = np.concatenate([[0], np.cumsum((slope[1:] + slope[:-1]) / 2 * np.diff(x))])
    q_dive = 0.5 * structure.RHO * performance["dive_speed"] ** 2
    adapter = structure.vtail_adapter_margins(params, q_dive)
    panel_load = hw.ultimate_factor * q_dive * hw.vtail_lift_coefficient_max * geo.vtail_panel_area(params)
    root_moment = panel_load * (structure.vtail_area_centroid(params) - tab["tab_tip"])
    return dict(
        x_hinge=params["x_tail"], z_hinge=geo.boom_z(params), span=span, dihedral=np.radians(params["vtail_dihedral"]), incidence=np.radians(params["vtail_incidence"]),
        hinge_fraction=hinge_fraction(params), moving_root=geo.vtail_moving_root(params), s=np.asarray(geo.vtail_stations(params)) * span,
        chord=np.asarray(geo.vtail_chords(params), dtype=float), areal_density=params["vtail_areal_density"], mount_mass=tab["mass"],
        root_moment_capacity=root_moment / max(float(adapter["bearing"]), float(adapter["cheeks"])),
        x_clamp=x_wing, boom_stiffness=1 / down[-1], boom_x=np.linspace(0, 1, 9), boom_bend=np.interp(np.linspace(0, 1, 9), x / x[-1], down / down[-1]),
        boom_slope=slope[-1] / down[-1], boom_torsion_stiffness=1 / float(structure.boom_torsional_compliance(params)),
        boom_moment_capacity=structures.BOOM_STRENGTH * EI[0] / hw.boom_youngs_modulus / (outer[0] / 2),
    )


def servos(params, performance):
    """The ruddervators' drive (`feather.cad.tail`): the lever of the rod about the hinge, the play and the give, the friction."""
    from feather.cad import tail as cad  # CadQuery, slow to load

    loads = cad.pushrod_loads(params, performance)
    return dict(
        travel=np.radians(geo.ruddervator_travel(params)), lever=cad.horn_hole_arm(params) * 1e-3, play=np.radians(loads["play"]),
        compliance=np.radians(loads["give"]) / max(loads["dive"], 1e-9) if loads["dive"] else 0.0,  # [rad per N in the rod]
        friction=loads["friction"], hinge_moment=structure.hinge_moment_coefficient(hinge_fraction(params)),
        steps=1024.0,  # Of the receiver's 10-bit word over the stroke (judged)
        speed=60e-3,  # Of the servo [m/s]: 7 mm in 0.12 s, as Spektrum's linear servos in such bricks (judged; Buzzard publishes none)
        force=hw.servo_force,  # At stall [N]: what the air may ask of it
    )


def body(params, design):
    """The pod and the boom as stations along x, and the small parts in the air."""
    fuselage = geo.make_fuselage(params)
    z = [float(s.xyz_c[2]) for s in fuselage.xsecs]
    items = []

    def item(name, x, area, z=geo.boom_z(params), folds=False):
        items.append(dict(name=name, at=[x, 0, z], area=area, folds=folds))

    exposed = dsn.exposed_drag_areas(params)
    x_wing, x_tail = 0.35 * params["wing_chords"][0], params["x_tail"]
    item("folded propeller", params["x_nose"], hw.folding_propeller_drag_area if params["folding_propeller"] else hw.propeller_drag_area, folds=True)
    item("cooling air", params["x_nose"] + 0.05, hw.pod_excrescence_drag_area)
    for name, x in dict(wing_mount=x_wing, tail_mount=x_tail - 0.03, tail_edges=x_tail, horns=x_tail, pushrods=(x_wing + x_tail) / 2, pushrod_guides=(x_wing + x_tail) / 2).items():
        if name in exposed:
            item(name.replace("_", " "), x, exposed[name])
    # Its friction, as AeroBuildup takes it in the design's glides: the drag area along the flow, by airspeed at sea level
    speeds = np.array([0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0])
    alone = asb.Airplane(wings=[], fuselages=[fuselage], s_ref=1, c_ref=1, b_ref=1)
    friction = [float(np.ravel(asb.AeroBuildup(alone, asb.OperatingPoint(velocity=v)).run()["D"])[0]) / (0.5 * structure.RHO * v**2) for v in speeds]
    return dict(
        friction_reynolds=asb.OperatingPoint(velocity=speeds).reynolds(1.0), friction_area=friction,
        x=[float(s.xyz_c[0]) for s in fuselage.xsecs], z=z, width=[float(s.width) for s in fuselage.xsecs], height=[float(s.height) for s in fuselage.xsecs],
        area=[float(s.xsec_area()) for s in fuselage.xsecs], volume=float(fuselage.volume()), length=float(fuselage.length()),
        crossflow=float(jorgensen_eta(fuselage.fineness_ratio())), items=items,
    )


def masses(params, design):
    """The whole airplane's mass, center of gravity and inertia (geometry axes, about the CG), and what each part weighs."""
    total = design.mass_props_TOGW
    return dict(
        mass=total.mass, cg=[total.x_cg, total.y_cg, total.z_cg],
        inertia=[[total.Ixx, total.Ixy, total.Ixz], [total.Ixy, total.Iyy, total.Iyz], [total.Ixz, total.Iyz, total.Izz]],
        parts={k: v.mass for k, v in design.mass_props.items()},
    )


def power(params):
    battery = hw.battery(params)
    propeller, exponent = blades.of(params), propulsion.propeller_reynolds_exponent
    if isinstance(propeller, dict):  # By blade elements, at the climb's rpm: its CT moves 2% from 7,000 to 14,000
        J, data_rpm, exponent = np.linspace(0, 1, 21), 10000, 0.0
        CT, CP = blades.coefficients(J, data_rpm, propeller)
        diameter, data = propeller["propeller_diameter"], dict(J=J, CT=CT, CP=CP)
    else:
        diameter, data, data_rpm = propulsion.propellers[propeller]
    return dict(
        axis_z=geo.motor_z(params), x=params["x_nose"] - geo.spinner_gap, kv=hw.motor_kv * np.pi / 30, resistance=hw.motor_resistance, no_load_current=hw.motor_no_load_current,
        avionics_current=hw.avionics_current, capacity=battery["capacity"], battery_resistance=battery["resistance"], voltage=hw.battery_voltage_nominal,
        diameter=diameter, J=data["J"], CT=data["CT"], CP=data["CP"], data_rpm=data_rpm, reynolds_exponent=exponent,
        folding=bool(params["folding_propeller"]), blades_mass=(hinged := hw.folding_blades_mass * blades.size(params)), hub_mass=blades.mass(params) - hinged, motor_mass=hw.motor_mass,
        spinner_radius=geo.spinner_diameter / 2, down=np.radians(params.get("motor_down", 0.0)), right=np.radians(params.get("motor_right", 0.0)),
    )


def mount(params, performance):
    """What tears the wing off its pylon (`feather.cad.wing_mount`): its own push forward as the nose stops [N], and a turn about the vertical, as when a tip is caught [N m]."""
    from feather.cad import builtup, wing_mount

    loads = wing_mount.loads(params, performance["dive_speed"])
    margins = wing_mount.margins(params, performance["dive_speed"])
    least = lambda case: builtup.FITTING_FACTOR * min(m["margin"] for m in margins if m["case"] == case)  # noqa: E731
    return dict(forward=loads["nose"] * least("nose first"), yaw=loads["yaw"] * least("tip caught or pushed back"))


def contacts(params):
    """What touches the ground first: the airplane's outermost points [m], in geometry axes."""
    pod, x_nose = geo.pod_box(params), params["x_nose"]
    points = [("nose", [x_nose - geo.spinner_gap - geo.spinner_length, 0, geo.motor_z(params)], "nose")]
    points += [("pod", [x_nose + pod[k], 0, geo.boom_z(params) - pod["bottom"]], "belly") for k in ("x0", "x2")]
    from feather.cad import wing_mount

    mount = wing_mount.layout(params)
    if "grip" in mount:  # Designs until 2026-12-31; since then the mount itself is held, and its sleeve on the boom is its lowest part
        x0, x1, z0 = (float(v) * 1e-3 for v in mount["grip"])
        points += [("grip", [x, 0, z0], "belly") for x in (x0 + wing_mount.grip["rake"] * 1e-3, x1)]
    else:
        points += [("sleeve", [float(mount[k]) * 1e-3, 0, geo.boom_z(params) - float(mount["r_out"]) * 1e-3], "belly") for k in ("x_nose", "x_tail")]
    points += [("tail", [params["x_tail"], 0, geo.boom_z(params) - float(geo.vtail_adapter(params)["outer_radius"])], "tail")]
    return [dict(name=n, at=at, kind=kind) for n, at, kind in points]


def main(out=ROOT / "sim" / "tables" / "out" / "flight-tables.bin", saved=DESIGN):
    """`saved`: the design's file, with its `.performance.json` beside it."""
    params = dsn.load_params(saved)
    performance = json.loads(saved.with_suffix(".performance.json").read_text())
    design = dsn.make_design(params)
    ws, ts = wing_sections(params), tail_sections(params)
    tables, blob = [], b""
    for name, data, scale in (
        *((f"wing_{k}", ws[i], s) for i, (k, s) in enumerate(dict(cl=8000, cd=16000, cm=20000, aft=40000).items())),
        *((f"tail_{k}", ts[i], s) for i, (k, s) in enumerate(dict(cl=8000, cd=16000, cm=20000).items())),
    ):
        whole = np.round(data * scale)
        if np.abs(whole).max() > 32767:
            raise ValueError(f"{name} is too large for its scale: {np.abs(data).max()}")
        tables.append(dict(name=name, shape=list(data.shape), scale=1 / scale))
        blob += whole.astype("<i2").tobytes()
    header = dict(
        design=saved.stem,
        axes=dict(alpha=np.radians(ALPHA), wing_reynolds=WING_RE, wing_eta=WING_ETA, flex=np.radians(FLEX), n_crit=N_CRIT, tail_reynolds=TAIL_RE,
                  deflection=np.radians(DEFLECTION)),
        reference=dict(area=design.wing.area(), chord=design.wing.mean_aerodynamic_chord(), span=params["span"]),
        mass=masses(params, design), wing=wing(params, design, performance), tail=tail(params, performance), servo=servos(params, performance),
        body=body(params, design), power=power(params), contacts=contacts(params), mount=mount(params, performance),
        performance={k: performance[k] for k in ("speed", "sink_rate", "elevator", "alpha")},
    )
    head = json.dumps({**numbers(header), "tables": tables}, separators=(",", ":")).encode()
    head += b" " * (-(len(head) + 4) % 4)
    data = struct.pack("<I", len(head)) + head + blob
    out.parent.mkdir(parents=True, exist_ok=True)
    part = out.with_name(out.name + ".part")
    part.write_bytes(data)
    part.replace(out)
    print(f"{out}: {len(data) / 1e3:.0f} kB; header {len(head) / 1e3:.0f}")


if __name__ == "__main__":
    main(*[Path(a) for a in sys.argv[1:]])
