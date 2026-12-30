"""
The design explorer: one HTML page to view and compare Feather's designs, which opens offline.

    uv run --extra explorer python make_explorer.py analyze [name or path ...]   # every analysis it shows; heavy
    uv run --extra explorer python make_explorer.py build                        # the page, from those results

`analyze` runs, for each design (a name in designs/ or a path to its .json, with <name>.performance.json
beside it; default: every designs/*.json with its performance, but the warm start), the glide and circling
polars, stability, the climb and the mission, the structure, the spanwise loads, the stall progression, the
airfoil's polars, the drawing sheet and a mesh of every part, and for a wing of the constructions of
2026-12-27 its members' margins, mass by part, hours by task, aft flex and sections; and saves them as
build/explorer/data/<name>.json. It takes a few minutes a design, one process each: run it on a remote
box (`--workers` at a time), not on a shared workstation. A design in a directory named stand-ins is
labeled a stand-in.

`build` writes build/explorer/feather-explorer.html: explorer/page.html with explorer/app.js, the 3D view
(explorer/viewer.js, on three.js from explorer/vendor/), the data of every design analyzed, and plotly.js (from
the `plotly` package of the `explorer` extra) inlined.
"""

import argparse
import base64
import dataclasses
import json
import multiprocessing
import tempfile
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as onp

ROOT = Path(__file__).parent
DESIGNS = ROOT / "designs"
OUT = ROOT / "build" / "explorer"
DATA = OUT / "data"
SOURCE = ROOT / "explorer"

SMOOTH_N_CRIT = 11.0  # NeuralFoil's n_crit for very smooth air and a clean wing; 9 is ordinary air

# The designs and how the page names them, in the order it lists them
CONSTRUCTIONS = dict(
    built_up="Built-up wing", foam_core="Hot-wire EPS core", xps_core="Hot-wire XPS (Foamular) core", cast_foam="Cast foam"
)
LABELS = {
    "design_2026": "2026 design",
    **{f"option_{c}_folding": f"{label}, folding prop" for c, label in CONSTRUCTIONS.items()},
    **{f"option_{c}_ascent_{h}": f"{label}, {h} m per charge" for c, label in CONSTRUCTIONS.items() for h in (200, 300, 400)},
    "design_2023": "2023 design, as drawn",
}


# The constructions of 2026-12-27 (feather.constructions)
CONSTRUCTIONS_2026 = {
    "A": "built up, bottom open", "A'": "built up, bottom covered", "H": "foam nose, built-up aft",
    "B'": "molded, carbon tissue", "B": "molded, glass",
}


def label(name: str, params: dict, stand_in: bool = False) -> str:
    """A design's name on the page; the 2026 design's says how it is built, and a design of the constructions of
    2026-12-27 its construction and stock (and whether it stands in for an optimized one)."""
    construction = params.get("wing_construction")
    if construction in CONSTRUCTIONS_2026:
        stock = params.get("construction_settings") or {}
        what = [f"{construction}, {CONSTRUCTIONS_2026[construction]}", f"{stock.get('cap_stock', 'strip 0.3 x 3 mm')} caps"]
        if construction in ("H", "B'", "B"):
            what.append(f"{stock.get('foam', 'EPS')} core")
        return f"{name}: {', '.join(what)}" + (" (stand-in, napkin sizes)" if stand_in else "")
    if name == "design_2026":
        return f"2026 design: {CONSTRUCTIONS.get(construction, construction)}"
    return LABELS.get(name, name)


def jsonable(x):
    """Numbers, arrays, complex numbers, dataclasses and nested containers, as JSON-ready values."""
    if dataclasses.is_dataclass(x) and not isinstance(x, type):
        return {f.name: jsonable(getattr(x, f.name)) for f in dataclasses.fields(x)}
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, (str, bool)) or x is None:
        return x
    a = onp.asarray(x)
    if onp.iscomplexobj(a):
        return {"real": jsonable(a.real), "imag": jsonable(a.imag)}
    if a.dtype.kind in "fiu":
        a = a.astype(float)
        out = onp.where(onp.isfinite(a), a, onp.nan).tolist() if a.ndim else float(a)
        return _nan_to_none(out)
    return str(x)


def _nan_to_none(v):
    if isinstance(v, list):
        return [_nan_to_none(u) for u in v]
    return None if (isinstance(v, float) and not onp.isfinite(v)) else v


def designs_available() -> list:
    """The saved designs with their performance, but the warm start."""
    names = [p.stem for p in DESIGNS.glob("*.json") if not p.name.endswith(".performance.json")]
    names = [n for n in names if (DESIGNS / f"{n}.performance.json").exists() and n not in ("start", "trades", "compare")]
    known = [n for n in LABELS if n in names]
    return known + sorted(set(names) - set(known))


##### The analyses of one design


def _geometry(dsn) -> dict:
    """The outlines the three-view draws: every section's leading and trailing edge, both sides, and the
    pod and boom as sections of width and height."""
    def sections(wing):
        out = []
        for xs in wing.xsecs:
            le = onp.array(xs.xyz_le, dtype=float)
            twist = onp.radians(float(xs.twist_deg))  # Nose-up positive, so the trailing edge drops
            te = le + float(xs.chord) * onp.array([onp.cos(twist), 0, -onp.sin(twist)])
            out.append(dict(le=le.tolist(), te=te.tolist(), chord=float(xs.chord), twist=float(xs.twist_deg)))
        return out

    fuselage = dsn.airplane.fuselages[0] if dsn.airplane.fuselages else None
    body = []
    if fuselage is not None:
        for xs in fuselage.xsecs:
            body.append(dict(xyz=onp.array(xs.xyz_c, dtype=float).tolist(), width=float(xs.width), height=float(xs.height)))
    from feather import design as d
    from feather import geometry as geo

    wing_af = geo.make_wing_airfoil(dsn.params)  # The root's
    tail_af = geo.vtail_airfoil

    def coordinates(af):
        return onp.array(af.to_airfoil(n_coordinates_per_side=80).coordinates, dtype=float).round(5).tolist()

    def figures(af, eta):
        return dict(eta=eta, thickness=float(af.max_thickness()), camber=float(af.max_camber()))

    # A tip airfoil of its own (`geometry.wing_airfoil_at`): the root's and the tip's apart, each with its figures
    tip = (dict(wing_tip_airfoil=coordinates(geo.wing_airfoil_at(dsn.params, 1.0)),
                wing_airfoil_figures=dict(root=figures(wing_af, 0.0), tip=figures(geo.wing_airfoil_at(dsn.params, 1.0), 1.0)))
           if geo.has_tip_airfoil(dsn.params) else {})
    return dict(
        wing=sections(dsn.wing),
        vtail=sections(dsn.vtail),
        body=body,
        wing_airfoil=coordinates(wing_af),
        **tip,
        vtail_airfoil=onp.array(tail_af.coordinates, dtype=float).round(5).tolist(),
        wing_area=float(dsn.wing.area()),
        wing_span=float(dsn.wing.span()),
        wing_mac=float(dsn.wing.mean_aerodynamic_chord()),
        wing_aspect_ratio=float(dsn.wing.aspect_ratio()),
        vtail_area=float(dsn.vtail.area()),
        stations=onp.asarray(geo.wing_stations(dsn.params), dtype=float).tolist(),
        spar_x_over_c=float(dsn.params["spar_x_over_c"]),
        # The tube spar of the earlier constructions; the caps and web of 2026-12-27's run to the tip
        **(_cap_layers(dsn.params)
           if d.is_2026_construction(dsn.params) else
           dict(spar_diameters=onp.asarray(dsn.params["spar_diameters"], dtype=float).tolist(), spar_end=geo.spar_end(dsn.params))),
    )


def _cap_layers(params) -> dict:
    """The layers of cap stock at the stations; and of a design that says where each ends (params["cap_ends"]), the
    layers as they are built: 'cap_layer_steps', each of its 'layers' from its 'eta' to the next."""
    from feather import constructions as cs

    out = dict(cap_layers=onp.asarray(cs.variables_of(params)["cap_layers"], dtype=float).tolist())
    if "cap_ends" in params:
        ends = cs.cap_ends_built(params)
        out["cap_layer_steps"] = dict(eta=[0.0, *ends[::-1].tolist()], layers=[*range(len(ends), 0, -1), 1])
    return out


def pack_mesh(parts: list) -> dict:
    """
    The 3D view's data (explorer/viewer.js): 'parts', and 'bytes', in base64. Each of `parts` is a dict of its `points` [m] and
    `faces` (triangles), `name`, `group`, `look` (of viewer.js's LOOKS), `explode` [m], and what else the page says of it. Its points
    are welded, and kept as 16-bit steps of `step` from `low` [m]; `at` and `n` say where its points and corners start in the bytes
    and how many there are, the corners 16 or 32 bits each.
    """
    out, chunks, size = [], [], 0
    for part in parts:
        points, faces = onp.asarray(part["points"], dtype=float), onp.asarray(part["faces"], dtype=int)
        low = points.min(axis=0)
        step = max(float((points.max(axis=0) - low).max()) / 65535, 1e-9)
        points, index = onp.unique(((points - low) / step).round().astype("<u2"), axis=0, return_inverse=True)
        faces = index.reshape(-1)[faces]
        faces = faces[(faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 2] != faces[:, 0])]
        at = []
        for a in (points, faces.astype("<u2" if len(points) < 65536 else "<u4")):
            at.append(size)
            chunks.append(a.tobytes() + bytes(-a.nbytes % 4))
            size += len(chunks[-1])
        rest = {k: v for k, v in part.items() if k not in ("points", "faces") and v is not None}
        out.append(jsonable(dict(rest, explode=onp.round(rest["explode"], 5), low=low.round(7), step=float(f"{step:.7g}"))) | dict(at=at, n=[len(points), faces.size]))
    return dict(parts=out, bytes=base64.b64encode(b"".join(chunks)).decode())


def _mesh(dsn, params) -> dict:
    """The meshes of the parts, for the 3D view (`pack_mesh`), each with the direction it moves in the exploded view."""
    from feather import geometry as geo
    from feather import hardware as hw

    parts = []

    def add(name, group, points, faces, explode, look):
        faces = onp.asarray(faces, dtype=int)
        if faces.shape[1] == 4:  # Quads to triangles
            faces = onp.concatenate([faces[:, [0, 1, 2]], faces[:, [0, 2, 3]]])
        parts.append(dict(name=name, group=group, look=look, points=points, faces=faces, explode=explode))

    def box(center, size):
        cx, cy, cz = center
        sx, sy, sz = (s / 2 for s in size)
        points = [[cx + a * sx, cy + b * sy, cz + c * sz] for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)]
        faces = [[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]]
        return points, faces

    def cylinder(start, end, radius, n=16):
        start, end = onp.asarray(start, float), onp.asarray(end, float)
        axis = end - start
        axis = axis / onp.linalg.norm(axis)
        ref = onp.array([0, 0, 1.0]) if abs(axis[2]) < 0.9 else onp.array([0, 1.0, 0])
        u = onp.cross(axis, ref)
        u /= onp.linalg.norm(u)
        v = onp.cross(axis, u)
        angles = onp.linspace(0, 2 * onp.pi, n, endpoint=False)
        ring = [radius * (onp.cos(a) * u + onp.sin(a) * v) for a in angles]
        points = [start + r for r in ring] + [end + r for r in ring]
        faces = [[k, (k + 1) % n, n + (k + 1) % n, n + k] for k in range(n)]
        return points, faces

    add("Wing", "wing", *dsn.wing.mesh_body(method="quad", chordwise_resolution=24), (0, 0, 0.12), "glass")
    add("V-tail", "tail", *dsn.vtail.mesh_body(method="quad", chordwise_resolution=8), (0.18, 0, 0.08), "foam")
    for fuselage in dsn.airplane.fuselages:
        add("Pod and boom", "fuselage", *fuselage.mesh_body(method="quad", tangential_resolution=16), (0, 0, -0.10), "foamed print")
    x_nose = params["x_nose"]
    boom_top = geo.boom_z + geo.boom_diameters(params, 0.0)[0] / 2
    boom_bottom = geo.boom_z - geo.boom_diameters(params, 0.0)[0] / 2
    add("Brick (receiver, ESC, servos)", "avionics",
        *box([x_nose + geo.brick_x, 0, boom_top + geo.pod_tray + geo.pod_brick_tape + hw.brick_size[2] / 2], hw.brick_size), (0, 0, 0.12), "board")
    battery = hw.battery(params)  # Placed as feather.mass places it
    add("Battery", "avionics",
        *box([x_nose + geo.battery_x(params), 0, boom_bottom - geo.pod_tray - geo.pod_fit_clearance - battery["size"][2] / 2],
             battery["size"]), (0, 0, -0.16), "cell")
    x_motor = x_nose + geo.motor_x
    add("Motor", "propulsion",
        *cylinder([x_motor - hw.motor_length / 2, 0, geo.motor_z], [x_motor + hw.motor_length / 2, 0, geo.motor_z], hw.motor_diameter / 2),
        (-0.10, 0, 0), "aluminium")
    from feather import propulsion

    r_prop = propulsion.propellers[bool(params["folding_propeller"])][0] / 2
    x_prop = x_motor - hw.motor_length / 2 - 3e-3
    add("Propeller (disk)", "propulsion",
        *cylinder([x_prop - 0.5e-3, 0, geo.motor_z], [x_prop + 0.5e-3, 0, geo.motor_z], r_prop, n=32), (-0.18, 0, 0), "film")
    # The spar: a tube from each station to the next, of the inner station's diameter, on both halves, along
    # the spar's straight line (spar_x_over_c of every chord). The constructions of 2026-12-27 have caps and a web
    # inside the wing's skin instead, which the wing's mesh hides.
    if params["wing_construction"] in CONSTRUCTIONS_2026:
        return pack_mesh(parts)
    stations = onp.asarray(geo.wing_stations(params), dtype=float)
    diameters = onp.asarray(params["spar_diameters"], dtype=float)

    def on_spar(eta):
        return onp.array(geo.wing_point(params, eta, geo.spar_x(params, eta)), dtype=float)

    for side in (1, -1):
        for k in range(len(stations) - 1):
            if diameters[k] > 0 and diameters[k + 1] > 0:  # The spar ends at the last station that has one
                p0, p1 = on_spar(stations[k]), on_spar(stations[k + 1])
                p0[1], p1[1] = side * p0[1], side * p1[1]
                add(f"Spar, {'right' if side > 0 else 'left'}, segment {k + 1}", "spar",
                    *cylinder(p0, p1, diameters[k] / 2, n=10), (0, 0, 0.12), "carbon")
    return pack_mesh(parts)


def _mass(dsn) -> dict:
    parts = [
        dict(name=name, mass=float(mp.mass), x=float(mp.x_cg), y=float(mp.y_cg), z=float(mp.z_cg))
        for name, mp in dsn.mass_props.items()
    ]
    total = dsn.mass_props_TOGW
    return dict(
        parts=parts,
        total=float(total.mass),
        cg=[float(total.x_cg), float(total.y_cg), float(total.z_cg)],
        inertia=dict(Ixx=float(total.Ixx), Iyy=float(total.Iyy), Izz=float(total.Izz)),
    )


def _airfoil(dsn, perf) -> dict:
    """NeuralFoil's polars of the wing's section at the design point's Reynolds number, at n_crit 5, 7 and 9
    (9 is what AeroBuildup assumes), and of the tail's at its own. The wing's: the airfoil at the planform's centroid
    of area (`geometry.wing_centroid_eta`), the mean chord's; the root's throughout without a tip airfoil."""
    from feather import geometry as geo
    from feather import transition

    alphas = onp.linspace(-4, 10, 57)
    out = dict(alpha=alphas.tolist(), Re=float(perf["reynolds"]), wing={}, vtail={})
    af = geo.wing_airfoil_at(dsn.params, geo.wing_centroid_eta(dsn.params))
    for n_crit in (5, 7, 9):
        r = af.get_aero_from_neuralfoil(alpha_deg=alphas, Re=perf["reynolds"], n_crit=n_crit, model_size="medium",
                                        xtr_lower=transition.lower_transition(dsn.params))
        out["wing"][str(n_crit)] = {k: jsonable(r[k]) for k in ("CL", "CD", "CM", "analysis_confidence")}
    tail_Re = perf["reynolds"] * dsn.vtail.mean_aerodynamic_chord() / dsn.wing.mean_aerodynamic_chord()
    r = geo.vtail_airfoil.get_aero_from_neuralfoil(alpha_deg=alphas, Re=tail_Re, model_size="medium")
    out["vtail"] = dict(Re=float(tail_Re), **{k: jsonable(r[k]) for k in ("CL", "CD", "CM", "analysis_confidence")})
    return out


def _drawing(params, perf) -> str:
    from feather import drawing

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "sheet"
        drawing.make_drawing(params, path, perf=perf)
        return base64.b64encode((path.with_suffix(".png")).read_bytes()).decode()


def _construction(dsn, perf) -> dict:
    """A wing of the constructions of 2026-12-27 (`feather.constructions`): its members' margins along the span at
    their loads (`structures.construction_margins`), its mass by part with the expected growth of glue and joint,
    Peter's hands-on hours by task, the aft section's flex, and the rib's section and the section the air sees at
    the root and the tip, at their chords [m], with the spar caps' stacks."""
    from feather import constructions as cs
    from feather import design as d
    from feather import geometry as geo
    from feather import hardware as hw
    from feather.analysis import structures

    params = dsn.params
    sv, cv = cs.settings_of(params), cs.variables_of(params)
    eta, chords = geo.wing_stations(params), geo.wing_chords(params)
    airfoil = geo.wing_airfoil_at(params, eta)  # Each station's
    x_spar = params["spar_x_over_c"]
    sec = d.wing_structure_of(params)["section"]
    wing = {name[len("wing_"):]: float(mp.mass) for name, mp in dsn.mass_props.items() if name.startswith("wing_")}
    fraction = hw.wing_glue_fraction[params["wing_construction"]]
    build = cs.build(eta, chords, params["span"] / 2, airfoil, sv, cv, x_spar)

    def outline(af, chord):
        return (chord * onp.array(af.to_airfoil(n_coordinates_per_side=100).coordinates, dtype=float)).round(6).tolist()

    air = d.air_sections(params)
    sections = {}
    for where, k in (("root", 0), ("tip", len(eta) - 1)):
        c = float(chords[k])
        sections[where] = dict(
            chord=c, eta=float(eta[k]), rib=outline(airfoil[k], c), air=outline(air[k], c), x_spar=x_spar * c,
            cap_width=sec["cap"]["width"], stack=float(onp.ravel(sec["stack"])[k]),
            z_cap_top=float(onp.ravel(sec["z_cap_top"])[k]), z_cap_bottom=float(onp.ravel(sec["z_cap_bottom"])[k]),
            cap_layers=float(onp.ravel(sec["cap_layers"])[k]),
        )
    return dict(
        construction=params["wing_construction"],
        settings=dataclasses.asdict(sv),
        variables={k: v for k, v in cv.items()},
        members=structures.construction_margins(dsn, perf),
        mass=dict(parts=wing, glue=fraction * sum(wing.values()), glue_fraction=fraction,
                  joint=hw.wing_joint_mass[params["wing_construction"]]),
        hours=dict(total=build["hours"], breakdown=build["breakdown"], counts=build["counts"], parts=build["parts"],
                   cricut_mats=build["cricut_mats"], cricut_mats_packed=cs.cricut_mats_packed(
                       eta, chords, params["span"] / 2, airfoil, sv, cv, x_spar)["total"],
                   minutes={k: list(v) for k, v in cs.TASK_MINUTES.items()}),
        flex=dict(eta=eta, aft_length=sec["L_aft"], min_sink=perf["camber"], fastest=perf["camber_fastest"],
                  min_sink_speed=perf["speed"], fastest_speed=onp.ravel(perf["envelope_speeds"])[-1],
                  covering_te_rotation=onp.asarray(sec["covering_te_rotation"], dtype=float) * onp.ones(len(eta))),  # [rad, TE up]
        sections=sections,
    )


def _stall(dsn, perf, max_lift: float = 1.0) -> dict:
    """NACA TN 713's stall progression, as `design._problem` holds it (`handling.stall_margins`): at the stall onset
    from the slowest speed of the envelope in straight flight, and in the design turn, each on the wing as it twists
    there, with each station's section as the air sees it at the mean chord (`design.mean_chord_airfoils`). Each
    case's strips: c_l at the stall onset, c_l,max and Re per half, at the strip centers. `max_lift`: of the turn's stall
    speed only, the share of its lift at the stall that the wing really has."""
    import aerosandbox as asb

    from feather import design as d
    from feather import geometry as geo
    from feather import handling

    params, settings = dsn.params, d.Settings()
    eta, chords = geo.wing_stations(params), d.air_chords(params)
    n = len(eta)
    mac = dsn.wing.mean_aerodynamic_chord()
    airfoil = d.mean_chord_airfoils(params, mac)
    wing_args = dict(
        eta=eta, half_span=params["span"] / 2, chord=chords, dihedral=params["wing_dihedral"], airfoil=airfoil,
        x=geo.wing_leading_edge_x(params, geo.wing_chords(params), eta) + chords / 4, xyz_ref=dsn.mass_props_TOGW.xyz_cg, model_size=settings.model_size,
    )
    built_in = onp.asarray(geo.wing_twists(params), dtype=float)
    slow = int(onp.argmin(perf["envelope_speeds"]))  # The design's own envelope, whatever speeds its optimization flew
    envelope_twists = onp.reshape(onp.ravel(perf["envelope_twists"]), (len(perf["envelope_speeds"]), n))
    cases = dict(
        straight=(asb.OperatingPoint(velocity=perf["envelope_speeds"][slow], alpha_deg=perf["envelope_alphas"][slow]),
                  envelope_twists[slow]),
        turn=(handling.steady_turn(perf["turn_speed"], perf["turn_alpha"], perf["turn_sideslip"], settings.turn_bank_angle,
                                   perf["turn_gamma"]), onp.ravel(perf["turn_twist"])),
    )
    out = dict(tn713_margin=handling.TN713_MARGIN, tn713_eta=handling.TN713_ETA, bank_angle=settings.turn_bank_angle)
    lifts = {}  # Of the wing at the stall onset [N], by case
    straight = None  # The first case's result, which the turn's needs
    for name, (op_point, twist) in cases.items():
        r = straight = handling.stall_margins(op_point, twist=built_in + twist, straight=straight, **wing_args)
        out[name] = dict(speed=op_point.velocity, alpha=op_point.alpha_deg, **{k: r[k] for k in (
            "alpha_stall", "CL_stall", "L_stall", "eta_stall", "right_stall", "required_07", "margin_07", "criterion",
            "margin_outboard", "criterion_outboard", "criterion_damping", "eta", "strips")})
        lifts[name] = float(r["L_stall"])
    if "turn_stall_lift_margin" in perf:
        def stall_at(speed):
            r = handling.stall_margins(
                handling.steady_turn(speed, perf["turn_alpha"], perf["turn_sideslip"], settings.turn_bank_angle, perf["turn_gamma"]),
                twist=built_in + cases["turn"][1], **wing_args)
            return {**r, "L_stall": max_lift * r["L_stall"]}

        out["turn_stall"] = _turn_stall(perf, lifts["turn"], stall_at)
    return out


def _turn_stall(perf, L_stall: float, stall_at) -> dict:
    """The airspeed at which the design turn's first section stalls [m/s], where (eta, a fraction of the half-span) and on
    which half ('inner' or 'outer'): the speed at which `stall_at(speed)` (`handling.stall_margins`' result there), at the
    bank, sideslip and twist of the design turn, has the lift the turn needs at every speed. `L_stall` is that lift at the
    stall at the turn's own speed. perf's turn_stall_lift_margin is the share by which it exceeds the need with the turn at
    the slowest speed's share of its own, the lift going with the speed squared. That flatters it: the slower the
    turn, the tighter, and the slower its inner wing (wing A: 2.35 m/s, against 2.51 so)."""
    from scipy.optimize import brentq

    ratio = min(perf["envelope_speeds"]) / perf["speed"]
    need = L_stall * ratio**2 / (1 + perf["turn_stall_lift_margin"])
    speed = brentq(lambda v: float(stall_at(v)["L_stall"]) - need, 0.6 * perf["turn_speed"], 1.2 * perf["turn_speed"], xtol=0.005)
    r = stall_at(speed)
    return dict(speed=speed, eta=float(r["eta_stall"]), half="inner" if float(r["right_stall"]) > 0.5 else "outer")


def design_path(name_or_path: str) -> Path:
    """A design's parameters: a path to its .json (its performance beside it, as <name>.performance.json), or the
    name of one in designs/."""
    path = Path(name_or_path)
    return path if path.suffix == ".json" else DESIGNS / f"{name_or_path}.json"


def analyze_one(name_or_path: str, data_dir: Path = DATA) -> str:
    """Every analysis of the design (`design_path`) that the page shows, saved as <data_dir>/<name>.json.
    Each part that fails is recorded with its traceback, and the rest go on."""
    import warnings

    warnings.filterwarnings("ignore")
    from feather import design as d
    from feather import hardware as hw
    from feather import structure
    from feather.analysis import mission as m
    from feather.analysis import performance as pf
    from feather.analysis import stability as st
    from feather.analysis import structures as structures
    from feather.analysis import validation as val

    t0 = time.time()
    path = design_path(name_or_path)
    name = path.stem
    params = d.load_params(path)
    perf = json.loads(path.with_name(f"{name}.performance.json").read_text())
    dsn = d.make_design(params)
    out = dict(name=name, label=label(name, params, stand_in=path.parent.name == "stand-ins"), params=jsonable(params),
               performance=perf, errors={}, seconds={})
    conditions = dict(
        min_sink=dict(velocity=perf["speed"], alpha=perf["alpha"], elevator=perf["elevator"]),
        slow=dict(velocity=perf["envelope_speeds"][0], alpha=perf["envelope_alphas"][0], elevator=perf["envelope_elevators"][0]),
    )

    def run(key, function):
        t = time.time()
        try:
            out[key] = jsonable(function())
        except Exception:  # Recorded, so that one analysis does not lose the rest
            out[key] = None
            out["errors"][key] = traceback.format_exc()
        out["seconds"][key] = time.time() - t

    run("geometry", lambda: _geometry(dsn))
    run("mesh", lambda: _mesh(dsn, params))
    run("mass", lambda: _mass(dsn))
    run("polar", lambda: pf.speed_polar(dsn))
    run("polar_smooth", lambda: pf.speed_polar(dsn, n_crit=SMOOTH_N_CRIT))
    run("lift_curve", lambda: pf.trimmed_sweep(dsn))
    try:  # The minimum-sink glide with its trim (below the stall), from which circling and stability start: the polar's
        start = (out.get("polar") or {}).get("min_sink")
        min_sink = pf.optimum(dsn, "min_sink", alpha_max=(start or {}).get("alpha_max"), start=start)
    except Exception:  # Then each computes its own, and records why that fails
        min_sink = None

    def circling():
        turn = dict(bank_angle=d.Settings().turn_bank_angle, speed=perf["turn_speed"], gamma=perf["turn_gamma"], alpha=perf["turn_alpha"],
                    sideslip=perf["turn_sideslip"], Elevator=perf["turn_elevator"], Rudder=perf["turn_rudder"]) if "turn_speed" in perf else None
        circle = pf.circling_polar(dsn, min_sink=min_sink, turn=turn)
        early = pf.in_thermal(circle, pf.allen_thermal(**pf.EARLY_MORNING))
        return dict(midday=circle, early_morning=early)

    run("circling", circling)

    def stability():
        return dict(
            modes=st.modes(params, min_sink=min_sink),
            neutral_points=st.neutral_point_by_method(params, min_sink=min_sink),
            cg_range=st.cg_range(params, min_sink=min_sink),
        )

    run("stability", stability)
    run("stability_over_speed", lambda: {key: st.over_speed(dsn, {k: onp.array(v, dtype=float) for k, v in out[key].items() if isinstance(v, list)},
                                                            out[key]["n_crit"]) for key in ("polar", "polar_smooth")})
    run("stability_at_min_sink", lambda: {key: st.over_speed(dsn, {k: [v] for k, v in out[key]["min_sink"].items()}, out[key]["n_crit"])
                                          for key in ("polar", "polar_smooth")})

    def power():
        speeds = perf["speed"] * onp.linspace(0.95, 2.6, 16)
        throttles = onp.round(onp.arange(1.0, 0.39, -0.1), 2)
        c = m.climb(dsn, speeds, throttles)
        fastest, cheapest = m.best_climb_rate(c), m.least_energy_climb(c)
        return dict(
            climb=c,
            fastest=fastest,
            cheapest=cheapest,
            mission_fastest=m.mission(fastest, perf["sink_rate"], capacity=hw.battery(params)["capacity"]),
            mission_cheapest=m.mission(cheapest, perf["sink_rate"], capacity=hw.battery(params)["capacity"]),
        )

    run("power", power)

    def spanwise():
        return {k: val.spanwise_loads(dsn, c) for k, c in conditions.items()}

    run("spanwise", spanwise)

    def structure_():
        loads = val.spanwise_loads(dsn, conditions["min_sink"])
        n = structures.limit_load_factor(perf, loads)
        n_ultimate = n["n_limit"] * structures.FACTOR_OF_SAFETY
        return dict(
            load_factor=n,
            one_g=structures.wing_bending(dsn, loads, 1.0),
            ultimate=structures.wing_bending(dsn, loads, n_ultimate),
            n_ultimate=n_ultimate,
            boom=structures.tail_boom(dsn, perf),
            aeroelastic=structures.wing_aeroelasticity(dsn, conditions["min_sink"]),
            full_elevator=structures.full_elevator(dsn),
            dive_twist=structures.dive_twist(dsn, perf) if "dive_alphas" in perf else None,
            required_speed=structure.AEROELASTIC_MARGIN * perf["dive_speed"],
        )

    run("structure", structure_)
    if d.is_2026_construction(params):
        run("construction", lambda: _construction(dsn, perf))
    if "turn_twist" in perf and "envelope_twists" in perf:
        run("stall", lambda: _stall(dsn, perf))
    run("airfoil", lambda: _airfoil(dsn, perf))
    run("drawing", lambda: _drawing(params, perf))
    out["seconds"]["total"] = time.time() - t0
    data_dir.mkdir(parents=True, exist_ok=True)
    (data_dir / f"{name}.json").write_text(json.dumps(out, allow_nan=False, separators=(",", ":")))
    return f"{name}: {out['seconds']['total'] / 60:.1f} min, {len(out['errors'])} failed: {', '.join(out['errors']) or 'none'}"


##### The page


def build() -> Path:
    import plotly

    page = (SOURCE / "page.html").read_text()
    app = (SOURCE / "app.js").read_text()
    plotly_js = (Path(plotly.__file__).parent / "package_data" / "plotly.min.js").read_text()
    # Every design analyzed: those of designs/ in their order, then the others (as the stand-ins) by name
    analyzed = {p.stem for p in DATA.glob("*.json")}
    names = [n for n in designs_available() if n in analyzed]
    names += sorted(analyzed - set(names))
    data = dict(
        order=names,
        designs={n: json.loads((DATA / f"{n}.json").read_text()) for n in names},
        trades=json.loads((DESIGNS / "trades.json").read_text()) if (DESIGNS / "trades.json").exists() else None,
        built=time.strftime("%Y-%m-%d %H:%M"),
    )
    blob = json.dumps(data, allow_nan=False, separators=(",", ":")).replace("</", "<\\/")
    html = (
        page.replace("/*PLOTLY*/", plotly_js)
        .replace("/*THREE*/", (SOURCE / "vendor" / "three.min.js").read_text())
        .replace("/*VIEWER*/", (SOURCE / "viewer.js").read_text())
        .replace("/*DATA*/", f"window.FEATHER = {blob};")
        .replace("/*APP*/", app)
        .replace("/*PACKAGE*/", "")  # Only a design's package has a script of its own (make_package.py)
    )
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "feather-explorer.html"
    path.write_text(html)
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("stage", choices=["analyze", "build"])
    parser.add_argument("names", nargs="*", help="designs to analyze: names in designs/ or paths to .json files (default: all of designs/)")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    if args.stage == "analyze":
        # A glob of a directory of designs (build/round12/*.json) also matches their performance files
        names = [n for n in args.names if not n.endswith(".performance.json")] or designs_available()
        # A design saved under several names (the best at several floors, or the 2026 design) is analyzed once
        groups = {}
        for name in names:
            groups.setdefault(design_path(name).read_text(), []).append(name)
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            for line, same in zip(pool.map(analyze_one, [g[0] for g in groups.values()]), groups.values()):
                print(line, flush=True)
                first = design_path(same[0]).stem
                for name in (design_path(n).stem for n in same[1:]):
                    data = json.loads((DATA / f"{first}.json").read_text())
                    data.update(name=name, label=label(name, data["params"]))
                    (DATA / f"{name}.json").write_text(json.dumps(data, allow_nan=False, separators=(",", ":")))
                    print(f"{name}: the same design as {first}", flush=True)
    else:
        print(build())
