"""
What sizes each part, and where the margins are: every part's load case, how it fails, how much of its limit it uses, and which of strength, stiffness, the
stock sold, what can be cut or printed, and handling on the ground holds it at its size. The class is worked out from those numbers (`held_by`), not written down.
And the loads, the stiffness and the axis of twist along the wing and the boom, the wing's bend once its sheet has buckled, and the whole airplane's flutter.

`compute` has the flutter (`feather.analysis.flutter`), about half a minute.
"""

import json
from fractions import Fraction
from pathlib import Path

import numpy as np

from feather import constructions, structure
from feather import design as d
from feather import geometry as geo
from feather import hardware as hw

AT_LIMIT = 0.95  # Of a limit used, from which it counts as what holds the part at its size
PRICED = 1e-6  # [m/s] of sink: the optimizer's gain by a tenth more of a limit, over which that limit is active


##### Flutter


def rod_stiffness(params: dict, perf: dict) -> float:
    """What holds a ruddervator [N m/rad], its servo standing still: the air's moment about the hinge at the dive speed over what the rod, its bends and its wire V give under it (`tail.pushrod_loads`)."""
    from feather.cad import tail

    loads = tail.pushrod_loads(params, perf)
    return abs(float(tail.air_moment(params, loads["dive_speed"], loads["most"]))) * 1e-3 / np.radians(loads["give"])


def compute(params: dict, perf: dict) -> dict:
    from feather.analysis import flutter

    frame, rod = flutter.Airplane(params), rod_stiffness(params, perf)
    slow, fast = np.arange(0.5, 12.6, 0.25), np.arange(13.0, 61.0, 1.0)
    speeds = np.concatenate([slow, fast])

    ws = d.wing_structure_of(params)
    one_axis = structure.on_one_axis(ws, float(structure.helmbold(d.make_design(params).wing.aspect_ratio())))["spar_x_over_c"]

    def onset(airplane, held, damping=0.0):
        at = flutter.onset(speeds, airplane.roots(speeds, held, damping))
        return None if at is None else dict(speed=at[0], frequency=at[1])

    modes = []
    for air in (False, True):
        f, shapes, _ = frame.modes(rod, 24, air)
        modes.append([dict(frequency=float(f[k]), **flutter.energies(frame, shapes[:, k])) for k in range(6, 14)])
    grid = np.arange(0.5, 16.01, 0.1)
    on = flutter.tracked(grid, frame.roots(grid, rod))
    # With the rods off, the one that grows: from 3 m/s, where it is plain, followed up and down
    loose, start = frame.roots(grid, 0.0), int(np.searchsorted(grid, 3.0))
    follow = lambda order: max(flutter.tracked(order, [loose[i] for i in order]), key=lambda q: q[0].real)  # noqa: E731
    off = np.concatenate([follow(range(start, -1, -1))[::-1], follow(range(start, len(grid)))[1:]])
    swings = lambda q: dict(frequency=q.imag / (2 * np.pi), damping=-q.real / np.abs(q))  # noqa: E731
    # Within the play a ruddervator is free, past it held: over a swing of amplitude A it feels the share 1 - 2/pi (asin(s) + s sqrt(1 - s^2)), s = half the play / A, of the rod's
    # stiffness. It settles where that is what just keeps it from growing
    needed = {}
    for V in (3.0, perf["dive_speed"], structure.AEROELASTIC_MARGIN * perf["dive_speed"]):
        low, high = 0.0, rod
        for _ in range(18):
            middle = (low + high) / 2
            w = frame.roots([V], middle)[0][0]
            low, high = (middle, high) if np.any((w.imag > 4 * np.pi) & (w.real > 1e-4)) else (low, middle)
        needed[f"{V:.2f}"] = high
    total = np.tile(np.eye(6)[2], frame.free)  # Every node up alike
    V = 3.0
    w, shapes = frame.roots([V], 0.0)[0]
    worst = np.argmax(np.where(w.imag > 4 * np.pi, w.real, -np.inf))
    place, master, T = frame.T[frame.tail]
    twist = abs((T @ shapes[6 * master : 6 * master + 6, worst])[3]) / np.max(np.abs(shapes[-2:, worst]))
    return dict(
        rod=rod, modes=dict(vacuum=modes[0], air=modes[1]), speed=grid, lines=dict(on=[swings(q) for q in on if q[0].imag < 2 * np.pi * 45], off=swings(off)), searched=float(speeds[-1]),
        by_rod=[dict(share=s, **(onset(frame, s * rod) or dict(speed=None, frequency=None))) for s in (0.0, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 10.0)],
        cases=[dict(name=n, on=onset(a, rod, z), off=onset(a, 0.0, z)) for n, a, z in (
            ("As built", frame, 0.0), ("With 2% of critical damping in the structure", frame, 0.02), ("The boom 30% softer in twist", flutter.Airplane(params, boom=0.7), 0.0), ("The tail’s panels half as stiff", flutter.Airplane(params, skin=0.5), 0.0),
            ("The wing’s axis of twist where the D-box alone would have it", flutter.Airplane(params, axis=float(np.mean(one_axis - ws["shear_center_x_over_c"]))), 0.0),
            ("Each ruddervator balanced about its hinge, by a weight at the middle of its span", flutter.Airplane(params, balance=1.0), 0.0),
            ("The same, the weight next to the horn", flutter.Airplane(params, balance=1.0, at_span=0.1), 0.0))],
        one_off=onset(frame, np.array([0.0, rod])), balance=dict(weight=flutter.Airplane(params, balance=1.0, arm=0.015).flap[0]["weight"], arm=0.015),
        needed=needed, twist_per_play=dict(speed=V, ratio=float(twist), frequency=float(w[worst].imag / (2 * np.pi)), growth=float(w[worst].real)),
        flap={k: float(v) for k, v in frame.flap[0].items()}, goland=flutter.goland(), clamped_divergence=flutter.clamped_divergence(frame, rod), mass=float(total @ frame.M[:-2, :-2] @ total),
    )


def _play(params: dict, page: dict, saved: dict) -> dict:
    """What keeps the play in the rod's holes closed: a ruddervator's own weight, trailing edge down, and the air on it at the trimmed glides' elevator, both about the hinge
    [N mm]; and the speed [m/s] at which the two cancel, so that it floats in the play."""
    from feather.cad import tail

    polar, link = page["polar"], page["package"]["linkage"]
    V, e = (np.array([np.nan if x is None else x for x in polar[k]], float) for k in ("speed", "elevator"))
    weight = saved["flap"]["moment"] * hw.g * float(np.cos(np.radians(params["vtail_dihedral"]))) * 1e3
    air = np.array([float(tail.air_moment(params, v, a)) for v, a in zip(V, e)])
    k = next((k for k in range(len(V) - 1) if air[k] < weight <= air[k + 1]), None)
    return dict(weight=weight, speed=None if k is None else float(np.interp(weight, air[k : k + 2], V[k : k + 2])), degrees=link["play"],
                friction=link["friction"] * tail.horn_hole_arm(params), twist=saved["twist_per_play"]["ratio"] * link["play"] / 2)


##### Along the span


def shear_centre(places, carries, give, web_give: float) -> float:
    """
    How far ahead (-x) of its web a closed cell's shear centre is: where a lift bends it without twisting it. The cell's wall runs from the web's top forward and
    back to its bottom, in pieces: `places` [(x, z)], their ends, first and last on the web; `carries`, the axial stiffness E A of each piece, with one more for what stands at either
    end (the caps) first and last; `give`, each piece's length over G t; `web_give`, the web's. The web carries shear only.
    """
    places, carries = np.asarray(places, float), np.asarray(carries, float)
    at = np.vstack([places[:1], (places[1:] + places[:-1]) / 2, places[-1:]])
    r = at - carries @ at / carries.sum()
    Ixx, Izz, Ixz = carries @ r[:, 1] ** 2, carries @ r[:, 0] ** 2, carries @ (r[:, 0] * r[:, 1])
    stress = carries * (r[:, 1] * Izz - r[:, 0] * Ixz) / (Ixx * Izz - Ixz**2)
    flow = np.cumsum(stress)[:-2] + stress[1:-1] / 2  # With the web cut open; then the constant flow round the cell that leaves no twist
    flow = flow - (flow @ give) / (np.sum(give) + web_give)
    (x, z), (dx, dz) = (places[:-1] - [places[0, 0], 0]).T, np.diff(places, axis=0).T
    return float(flow @ (x * dz - z * dx))


def axis_of_twist(section: dict, sheet: bool = True) -> np.ndarray:
    """`shear_centre` of the D-box ahead of the spar, in chords, at the wing's stations; without `sheet`'s part of the bending (buckled, at most) only the caps bend, and the sheet has the shear alone."""
    out, stations = [], len(np.ravel(section["chord"]))
    row = lambda k: np.ravel(section[k] * np.ones(stations))  # noqa: E731
    for i, c in enumerate(row("chord")):
        t, f, airfoil = section["t_skin"], section["x_spar"], section["airfoils"][i]
        x = f * (1 - np.cos(np.linspace(0, np.pi / 2, 61)))
        places = c * np.vstack([airfoil.upper_coordinates(x)[::-1], airfoil.lower_coordinates(x)[1:]])
        length = np.hypot(*np.diff(places, axis=0).T)
        cap = hw.carbon_youngs_modulus * row("A_cap")[i]
        out.append(shear_centre(places, [cap, *(hw.balsa_youngs_modulus * t * length * (1.0 if sheet else 1e-9)), cap], length / (hw.balsa_shear_modulus * t),
                                row("h_web")[i] / (hw.balsa_shear_modulus * section["settings"].web_sheet)) / c)
    return np.array(out)


def _axes(params: dict, ws: dict) -> tuple:
    """Of the D-box alone, of the wing (where a lift spread as at 1 g twists a station by nothing; at the root, as at the next one), and of the D-box whose sheet has buckled: ahead of the spar, in chords."""
    section = dict(ws["section"], airfoils=geo.wing_airfoil_at(params, ws["eta"]), x_spar=params["spar_x_over_c"])
    load = np.asarray(structure.lift_per_length(ws, 1.0), float)
    per_lift, per_torque = structure._twist_per_lift(ws) @ load, structure._flexibility_of(ws)["twist_torque"] @ (load * ws["chord"])
    wing = 0.25 + per_lift[1:] / per_torque[1:]
    f = params["spar_x_over_c"]
    return f - np.asarray(ws["shear_center_x_over_c"], float), f - np.append(wing[:1], wing), axis_of_twist(section, sheet=False)


def _along(params: dict, perf: dict, page: dict) -> dict:
    """The wing's loads, stiffness and bend at its stations, and the boom's."""
    from feather.cad import wing_mount

    ws, members = d.wing_structure_of(params), page["construction"]["members"]
    sec, (axis, axis_wing, axis_caps) = ws["section"], _axes(params, ws)
    M, V, n = np.array(members["moment_1g"]), np.array(members["shear_1g"]), members["n_ultimate"]
    beam = structure.on_one_axis(ws, float(structure.helmbold(d.make_design(params).wing.aspect_ratio())))
    EI, caps = np.array(beam["EI"], float), np.array(sec["EI_ultimate"], float)  # With what the trailing-edge strip takes of the bending
    buckles = np.array([(1 - g) / (1 + g) for g in members["margins"]["dbox_buckling_1g"]])  # Of the sheet's stress, at 1 g
    bend = lambda curvature: structure.deflection(dict(beam, EI=1.0), curvature)  # noqa: E731
    # Past its buckling the sheet carries what it carried there, and the caps the rest
    held = (1 - caps / EI) * M / np.maximum(buckles, 1e-6)
    after = lambda g: np.where(g * buckles > 1, (g * M - held) / caps, g * M / EI)  # noqa: E731
    limit = n / structure.FACTOR_OF_SAFETY
    bends = {k: dict(linear=bend(g * M / EI), buckled=bend(after(g)), caps=bend(g * M / caps)) for k, g in (("one", 1.0), ("limit", limit), ("ultimate", n))}
    x0, x1, at = params["wing_chords"][0], params["x_tail"], wing_mount.layout(params)["x_tail"] / 1e3
    x = np.linspace(at, x1, 30)
    outer, inner = geo.boom_diameters(params, (x - params["x_nose"]) / (x1 - params["x_nose"]))
    I = np.pi / 64 * (outer**4 - inner**4)
    return dict(
        y=ws["y"], chord=ws["chord"], shear=V, moment=M, torque_dive=np.array(perf["torque_dive"]), n_ultimate=n, EI=EI, EI_caps=caps, GJ=np.array(ws["GJ"], float),
        axis=axis, axis_wing=axis_wing, axis_caps=axis_caps, one_axis=float(beam["spar_x_over_c"]), strip_force=float(members["strip_force_1g"][0]), arm=params["spar_x_over_c"] - 0.25, cap_gap=float((np.ravel(sec["z_cap_top"]) - np.ravel(sec["z_cap_bottom"]))[0]),
        EA_cap=float(hw.carbon_youngs_modulus * np.ravel(sec["A_cap"] * np.ones(1))[0]), buckles=1 / np.maximum(buckles, 1e-3), deflection=bends,
        boom=dict(x=x, EI=hw.boom_youngs_modulus * I, GJ=hw.boom_shear_modulus * 2 * I, clamp=at, clamp_model=x0, outer=outer),
    )


def _boom(params: dict, perf: dict, page: dict, along: dict) -> dict:
    """The boom by its load cases: bending and twist at the end of the wing's mount, as the model has it (`x0`, the root's trailing edge) and as the CAD has it."""
    from feather.analysis import structures

    b, q = page["structure"]["boom"], 0.5 * structure.RHO * perf["dive_speed"] ** 2
    x, EI, GJ = (np.array(along["boom"][k]) for k in ("x", "EI", "GJ"))
    compliance = float(np.trapezoid(1 / GJ, x))
    torque = b["torque"] / structure.FACTOR_OF_SAFETY
    model = structure.boom_torsional_compliance(params)
    area, panel = 2 * float(geo.vtail_panel_area(params)), np.radians(params["vtail_dihedral"])
    tail = hw.ultimate_factor * q * hw.vtail_lift_coefficient_max * area * float(np.cos(panel))  # Both panels stalled the same way, as the mount's case
    arm = lambda start: b["arm"] + along["boom"]["clamp_model"] - start  # noqa: E731
    outer, inner = (float(v) for v in geo.boom_diameters(params, (x[0] - params["x_nose"]) / (params["x_tail"] - params["x_nose"])))
    per_moment = max(b["failure_indices"]["axial_strength"], b["failure_indices"]["buckling"]) / b["bending_moment"]
    case = tail * arm(x[0])
    return dict(
        torque=torque, twist_model=float(np.degrees(torque * model)), twist=float(np.degrees(torque * compliance)), longer=compliance / model, optimizer=perf["boom_twist"], throw=20.0, travel=geo.ruddervator_travel(params),
        tail_stalled=dict(force=tail, arm=arm(x[0]), moment=case, stress=case / (np.pi / 64 * (outer**4 - inner**4)) * outer / 2, strength=structures.BOOM_STRENGTH, share=case * per_moment, speed=perf["dive_speed"]),
        elevator=dict(force=b["lift"], moment=b["bending_moment"], speed=b["speed"]), heave=b["heave"],
    )


##### The parts


def held_by(checks: list, gauge: str | None) -> list:
    """What holds a part at its size, the first the most: the kinds of its checks that use `AT_LIMIT` of their limit or more, or that the optimizer pushed against (a 'price'), and `gauge` ('stock', 'made') if it is as thin as it is sold or can be
    made. If neither does, it is stronger and thicker than any flight case asks: it was chosen for the ground and the hand ('handling')."""
    out = []
    for c in sorted((c for c in checks if c["used"] >= AT_LIMIT or c["price"]), key=lambda c: -c["used"]):
        if c["kind"] not in out:
            out.append(c["kind"])
    if gauge and gauge not in out:
        out.append(gauge)
    return out or ["handling"]


def _prices() -> dict:
    """{requirement: what the sink [m/s], straight and in the turn alike, gains if it is eased by 1}, by the optimizer's multipliers at the optimum; the wing's members' are per unit of their margin."""
    from feather.review import decisions

    perf = json.loads((Path(__file__).parents[2] / "designs" / "feather_solved.performance.json").read_text())
    return {k[11:]: decisions.multiplier_unit(perf) * float(np.sum(np.abs(np.ravel(v)))) for k, v in perf.items() if k.startswith("multiplier_")}


def _parts(params: dict, perf: dict, page: dict, along: dict, boom: dict, saved: dict) -> list:
    from feather import review
    from feather.analysis import horn
    from feather.cad import tail

    pk, L, price = page["package"], page["package"]["limits"], _prices()
    horns = (review.saved("tail", params) or {}).get("ways", {}).get("foot", {}).get("fails")
    margins, sv = page["construction"]["members"]["margins"], constructions.settings_of(params)
    grams = lambda *names: 1e3 * sum(q["mass"] for q in page["mass"]["parts"] if q["name"] in names)  # noqa: E731
    bought = lambda *names: sum(r["mass_total_g"] for r in pk["bom"] if r["use"] == "flown" and r["parts"].startswith(names))  # Of the CAD  # noqa: E731
    used = lambda *names: max((1 - g) / (1 + g) for n in names for g in np.ravel(margins[n]))  # noqa: E731
    ae, VD, hand = page["structure"]["aeroelastic"], perf["dive_speed"], pk["handling"]
    required, j, link = L["aeroelastic_margin"] * VD, pk["joint"], pk["linkage"]
    mm = lambda v, n=2: f"{1e3 * v:.{n}f} mm"  # noqa: E731
    inch = lambda v: f"{Fraction(round(v / 0.0254 * 64), 64)} in"  # noqa: E731
    A = lambda case, mode, kind, share, key=None, tenth=0.1: dict(case=case, mode=mode, kind=kind, used=float(share), price=None if key is None or price[key] * tenth < PRICED else price[key] * tenth)  # noqa: E731
    ult, dive = f"Pull-up, {L['n_ultimate']:.2f} g", f"Dive, {VD:.1f} m/s"
    lap = f"{required:.1f} m/s, 1.2 times the dive speed"
    mount = {}
    for r in _mount_rows(params, perf):
        if r["case"] not in mount or r["margin"] < mount[r["case"]]["margin"]:
            mount[r["case"]] = r
    ground = ("tip pushed up or down", "tip caught or pushed back", "nose first", "held by thumb and finger", "proof load from the rear hole")
    boom_case = boom["tail_stalled"]
    skins = np.array(perf["vtail_sheet_loads"])
    core = hw.vtail_cores[params["vtail_core"]]
    film = np.array(sorted(hw.mylar_films))
    web_area = used("web_shear_strength")
    rows = [
        # part, as built, mass [g], checks, gauge, what stops it there, what the loads alone would take [g] and how that scales
        ("Spar caps", f"carbon strip, {sv.cap_stock.removeprefix('strip ')}, one each side", grams("wing_spar_caps"), [
            A(ult, "the top one crushed", "strength", used("cap_compressive_strength")), A(ult, "the top one buckles on the web", "strength", used("cap_buckling_on_web"))],
         "stock", "one layer of the thinnest strip sold this wide", "area"),
        ("Spar web", f"balsa, {mm(sv.web_sheet)}, grain upright", grams("wing_web"), [A(ult, "sheared", "strength", web_area), A(ult, "buckles in shear", "strength", used("web_shear_buckling"))],
         "stock" if sv.web_sheet <= hw.cricut_balsa[0] + 1e-9 else None, f"{inch(hw.cricut_balsa[0])} is the thinnest balsa that Cricut lists", "area"),
        ("D-box sheet", f"balsa, {mm(sv.dbox_sheet)}, above and below", grams("wing_dbox"), [
            A(lap, "the wing twists off (divergence)", "stiffness", required / ae["divergence_speed"], "wing_divergence"), A(dive, "buckles in shear; no factor", "strength", used("dbox_shear_buckling")),
            A("Level flight, 1 g", "buckles in bending; no factor", "strength", used("dbox_buckling_1g")), A(lap, "the wing flutters", "stiffness", required / ae["flutter_speed"])],
         "stock" if sv.dbox_sheet <= hw.balsa_sheet_stocks[0] + 1e-9 else None, f"{inch(hw.balsa_sheet_stocks[0])} is the thinnest balsa sold", None),
        ("Riblets", f"balsa, {mm(sv.riblet_sheet)}, every {mm(params['riblet_spacing'], 0)}", grams("wing_riblets"), [A(dive, "the sheet between them buckles in shear; no factor", "strength", used("dbox_shear_buckling"))],
         "stock" if sv.riblet_sheet <= hw.cricut_balsa[0] + 1e-9 else None, f"{inch(hw.cricut_balsa[0])} is the thinnest balsa that Cricut lists", None),
        ("Ribs: their sheet", f"balsa, {mm(sv.rib_sheet)}, every {mm(params['rib_spacing'], 0)}", grams("wing_ribs"), [
            A(ult, "the strip at the spar pulls off its bend", "strength", pk["rib_joint"]["used"]), A(dive, "the tail folds sideways", "strength", used("rib_tail_sideways")),
            A(dive, "the tail’s balsa sheared", "strength", used("rib_tail_shear")), A(dive, "the tail bends and breaks", "strength", used("rib_tail_strength"))],
         "stock" if sv.rib_sheet <= hw.cricut_balsa[0] + 1e-9 else None, f"a hand breaks a rib’s rear end at {min(hand['rib_down'] + hand['rib_up']):.0f} g", "area"),
        ("Ribs: depth of their rear ends", f"{mm(hw.rib_tail_depth_min, 1)} of balsa", None, [A("In the knife’s mat", "crushed as it is cut (judged)", "made", used("rib_tail_depth"), "wing_rib_tail_depth")],
         "made", "the thinnest that the knife leaves whole (judged)", None),
        ("Rib caps", f"carbon, {mm(hw.rib_cap_width, 0)} × {mm(params['rib_cap_thickness'])}", grams("wing_rib_caps"), [A(dive, "the top one wrinkles", "strength", used("rib_cap_wrinkling"))], "stock", "the thinnest strip sold this narrow", None),
        ("Trailing-edge strip", f"carbon strip, {sv.te_strip.removeprefix('strip ')}", grams("wing_trailing_edge"), [
            A("The film’s pull", "tips over between ribs", "strength", used("te_strip_tipping")), A("The film’s pull", "buckles in the wing’s bending; no factor", "strength", used("te_strip_buckling"))], "stock", "the thinnest strip sold this wide", None),
        ("Film", f"polyester, {1e6 * sv.mylar:.1f} µm, top only", grams("wing_covering"), [A("Level flight, 1 g", "goes slack; no factor", "stiffness", used("covering_taut_1g"))],
         "stock" if sv.mylar <= film[0] + 1e-12 else None, f"a blunt stem goes through it at {hand['film_point']:.0f} g; {1e6 * film[0]:.0f} µm is sold too", None),
        ("Root joint: the plate", f"7075-T6, {j['thickness']:.0f} mm", bought("dihedral_brace"), [A(ult, "breaks in bending", "strength", j["plate_asked"] / j["plate_margin"], "root_joint", 0.1 * j["height"])], None, None, None),
        ("Root joint: the glue", f"epoxy, {j['bond_area']:.0f} mm² at each cap", None, [A(ult, "shears (10 MPa, judged)", "strength", j["bond_asked"] / j["bond_margin"], "root_joint", 0.1 * j["height"])], None, None, None),
        ("Wing’s mount", "printed ASA pylon, M3 and M2 nylon screws", bought("wing_mount", "wing_screw", "wing_insert"), [
            A(_plain(c).capitalize() if c != "lift" else ult, _plain(r["part"]), "handling" if c in ground else "strength", 1 / r["margin"]) for c, r in mount.items()], None, "a hand or the ground loads it more than the air", None),
        ("Boom", f"carbon tube, {mm(hw.boom_outer_diameter_front, 1)} to {mm(hw.boom_outer_diameter_rear, 1)}, walls {mm(hw.boom_wall_front)} to {mm(hw.boom_wall_rear)}", grams("boom"), [
            A(f"{boom['throw']:.0f}° of rudder at {boom['elevator']['speed']:.1f} m/s", f"twists to {L['boom_twist_max']:.0f}°, if it were held up to the wing’s trailing edge, as the optimizer has it", "stiffness", perf["boom_twist"] / L["boom_twist_max"], "boom_twist", 0.1 * L["boom_twist_max"]),
            A(f"{boom['throw']:.0f}° of rudder at {boom['elevator']['speed']:.1f} m/s, the boom as drawn", f"twists over {L['boom_twist_max']:.0f}°: it is free from where the wing’s mount ends", "stiffness", perf["boom_twist"] * boom["longer"] / L["boom_twist_max"]),
            A(f"Tail stalled at {VD:.1f} m/s", "its wall buckles or breaks", "strength", boom_case["share"])], "stock", "a tube on hand, whole", None),
        ("Tail’s panels", f"foam, {mm(params['vtail_sheet_thickness'], 0)}, glass each side", grams("vtail"), [
            A(f"Tail stalled at {VD:.1f} m/s", "a skin wrinkles at the socket", "strength", skins.max()), A(lap, "the ruddervators reverse", "stiffness", required / perf["tail_reversal_speed"])],
         "stock" if params["vtail_sheet_thickness"] <= core["thickness_min"] + 1e-9 else None, f"a push on a panel’s tip breaks it at {hand['tail_tip']:.0f} g; foam is sold from {mm(core['thickness_min'], 0)}", None),
        ("Tail’s sockets: depth", mm(params["vtail_tab_depth"], 1), grams("vtail_mount"), [A(f"Tail stalled at {VD:.1f} m/s", "the panel’s foam is crushed in them", "strength", perf["vtail_adapter_bearing"], "vtail_adapter_bearing")], None, None, None),
        ("Tail’s sockets: wall", f"printed ASA, {mm(params['vtail_adapter_wall'], 1)}", None, [A(f"Tail stalled at {VD:.1f} m/s", "the cheeks bend", "strength", perf["vtail_adapter_cheeks"])],
         "made" if params["vtail_adapter_wall"] <= hw.print_wall_min * 1.001 else None, "one line of the printer’s nozzle", None),
        ("Tail’s glass straps", "glass cloth, one ply, above and below", None, [A("Panel, strap or boom: the worst of three cases", "the weakest of strap, glue and foam", "strength", 1 / link["strap_margin"])], "stock", "one ply is the least there is", None),
        ("Hinges", f"clear tape, {tail.hinge_tape['width']:.0f} mm wide", bought("vtail_hinge_tape"), [], None, None, None),
        ("Pushrods", f"carbon rod, {tail.rod_diameter:.1f} mm, guides at most {tail.guide_spacing:.0f} mm apart", grams("linkages"), [
            A(f"Full throw at {VD:.1f} m/s, times 1.5", "buckles between guides", "strength", hw.ultimate_factor * (link["dive_full"] + link["friction"]) / link["buckling"]),
            A(lap, "the tail flutters", "stiffness", saved["needed"][f"{required:.2f}"] / saved["rod"])], None, f"a finger buckles one at {hand['rod']:.0f} g", None),
        *([("Horns, on the tail’s skin", f"printed PLA, a foot of {tail.horn_foot[0]:.0f} × {tail.horn_foot[1]:.0f} mm in epoxy", None, [
            A("A knock that breaks its fin", "its foot tears the foam under the skin", "handling", horns["knock"]["fin"] / horns["knock"]["foam"]),
            A(f"A stalled servo, {horn.SERVO_STALL:.0f} N", "its foot tears the foam under the skin", "strength", horn.SERVO_STALL / min(v["foam"] for k, v in horns.items() if k.startswith("rod")))], None, "a narrower foot tears before the fin breaks", None)] if horns else []),
        ("Pod’s shell", f"printed PLA, {mm(hw.pod_shell_thickness, 1)}", grams("pod_shell"), [], "made", "one line of the printer’s nozzle", None),
        ("Ballast", "none", 0.0, [], None, None, None),
    ]
    out = []
    unchecked = {"Hinges": "not computed", "Pod’s shell": "not computed: only the ground loads it", "Ballast": "none needed for the balance"}
    for name, built, m, checks, gauge, stops, scales in rows:
        checks = sorted(checks, key=lambda c: -c["used"])
        strength = max((c["used"] for c in checks if c["kind"] == "strength"), default=None)
        out.append(dict(name=name, built=built, mass=m, checks=checks, held=held_by(checks, gauge) if checks or gauge else [], stops=stops, note=unchecked.get(name),
                        alone=None if scales is None or strength is None else m * strength))
    return out


def _plain(part: str) -> str:
    """A part of the mount and how it fails, as `wing_mount.margins` names them."""
    return part.replace("'", "’").removesuffix(" [N mm]")


def _mount_rows(params, perf):
    from feather.cad import wing_mount

    return wing_mount.margins(params, perf["dive_speed"])


def _margins(params: dict, perf: dict, page: dict, boom: dict) -> list:
    """Every factor and reserve that the sizes have in them, and where there is none: [where, how much, what it is for, whence]."""
    pk, L = page["package"], page["package"]["limits"]
    deflection = abs(perf["turn_elevator"]) + abs(perf["turn_rudder"])
    rows = [
        ("Limit load factor", f"{L['n_limit']:.1f} g", "what a pull-up or a gust may reach", "CS 22.337, Utility, by analogy"),
        ("Ultimate over limit load", f"{structure.FACTOR_OF_SAFETY:.1f}", "wing, root joint, mount, tail’s panels and sockets", "CS 22.303"),
        ("Fittings", f"{hw.fitting_factor:.2f} more", "root joint and wing’s mount", "CS 22.625"),
        ("Root joint’s plate", f"{hw.brace_margin:.2f} more", f"its strength of {hw.brace_strength / 1e6:.0f} MPa is the least of the alloy; the lean and the fit are not exact", "judged"),
        ("Glued joints", f"{hw.joint_margin:.1f} more", "strengths taken from no test: root joint, and the ribs’ at the spar", "judged"),
        ("The film’s pull", "1.5", f"{hw.mylar_shrink_stress / 1e6:.0f} MPa assumed; the trailing-edge strip’s tipping", "judged"),
        ("Wing’s twisting off, flutter, reversal", f"{L['aeroelastic_margin']:.1f} on speed, {100 * (L['aeroelastic_margin'] ** 2 - 1):.0f}% on dynamic pressure", "above the dive speed", "CS 22.629"),
        ("The method for the twisting off", f"{100 * (L['divergence_speed_ratio'] - 1):.0f}% on speed", "the optimizer’s simpler method reads higher than the vortex lattice", "compared on six wings"),
        ("Speed for the pilot", f"{pk['never']['speed']:.1f} m/s, not {perf['dive_speed']:.1f}", "softer balsa and the lift farther forward, both at once", "computed for that bad case"),
        ("Stall", f"least sink is {100 * (page['polar']['min_sink']['speed'] / page['polar']['stall']['speed'] - 1):.0f}% faster than the stall", "gusts at least sink", "computed"),
        ("Static margin", f"{100 * L['static_margin_min']:.0f}% held; {100 * perf['static_margin']:.0f}% at least sink as built", "balance, and methods that disagree", "judged; then the CG moved forward"),
        ("Control travel", f"{L['ruddervator_travel'] - deflection:.1f}° of {L['ruddervator_travel']:.0f}° left in the design turn", "gusts while circling", "computed"),
        ("Mass: expected growth", f"{1e3 * perf['mass_glue']:.1f} g of {1e3 * perf['mass']:.1f}", "glue, joints, tape and small parts that no part’s mass has", "counted or judged"),
    ]
    none = [
        ("Mass: contingency", "none", "growth nobody expects", "the Assumptions tab prices 10 g more"),
        ("The D-box sheet’s buckling", "none", "it may buckle at the load itself, in bending and in twist", "what the wing does after is an estimate"),
        ("The boom’s twist", "none", f"{boom['twist_model']:.1f}° computed of {L['boom_twist_max']:.0f}° at {boom['throw']:.0f}° of rudder, but {boom['twist']:.1f}° with the length that is free in the CAD, and more at the full {boom['travel']:.0f}°", "a limit on stiffness"),
        ("Speed in flight", "none", "nothing on board measures it", "the pilot’s eye"),
        ("Flutter of the tail", "none asked", "a first estimate only", "see below"),
    ]
    return [dict(where=a, much=b, why=c, source=e, none=False) for a, b, c, e in rows] + [dict(where=a, much=b, why=c, source=e, none=True) for a, b, c, e in none]


def _cases(params: dict, perf: dict, page: dict, boom: dict) -> list:
    """The load cases that the parts are sized by: [name, n, speed, what it loads, factor in it]."""
    from feather.cad import wing_mount

    L, m, VD = page["package"]["limits"], wing_mount.loads(params, perf["dive_speed"]), perf["dive_speed"]
    V = page["structure"]["full_elevator"]["maneuvering_speed"]
    return [dict(zip(("name", "n", "speed", "loads", "factor"), q)) for q in (
        ("Pull-up or gust at the stall", f"{L['n_limit']:.1f}", f"{V:.1f}", "spar, root joint, wing’s mount, ribs", "1.5; fittings 1.15 more"),
        ("Level flight", "1.0", f"{perf['speed']:.1f}", "D-box’s sheet and film, whose stiffness the glide counts on", "none"),
        ("Dive, at no lift and at 1 g", "0 and 1.0", f"{VD:.1f}", "D-box in twist (no factor); ribs, by the camber’s load aft (1.5)", "as said"),
        ("Tail stalled in the dive, both panels one way", "—", f"{VD:.1f}", f"panels, sockets, straps, boom, wing’s mount: {m['pitch'] * 1e3:.0f} N·mm at its rear screw", "1.5"),
        ("Full rudder", "1.0", f"{boom['elevator']['speed']:.1f}", f"boom in twist, {1e3 * boom['torque']:.0f} N·mm at {boom['throw']:.0f}°", "none: stiffness"),
        ("Tip pushed up or down on the ground", "—", "0", f"wing’s mount: the spar’s own ultimate moment, {1e3 * m['roll']:.0f} N·mm", "1.15"),
        ("Tip caught in a landing", "—", f"{wing_mount.tip_strike['speed']:.1f}", f"wing’s mount: {m['caught']:.1f} N at the tip (judged)", "1.15"),
        ("Nose first", "—", f"{wing_mount.nose_strike['speed']:.1f}", f"wing’s mount: {m['nose']:.0f} N forward (judged)", "1.15"),
        ("In the hand and in the grass", "—", "0", "ribs, tail’s panels, pushrods: what they hold is computed, and no load is asked", "—"))]


def data(params: dict, perf: dict, page: dict, saved: dict | None) -> dict | None:
    if saved is None:
        return None
    along = _along(params, perf, page)
    boom = _boom(params, perf, page, along)
    parts = _parts(params, perf, page, along, boom, saved)
    return dict(parts=parts, along=along, boom=boom, margins=_margins(params, perf, page, boom), cases=_cases(params, perf, page, boom),
                classes={k: sum(1 for q in parts if q["held"] and q["held"][0] == k) for k in ("strength", "stiffness", "stock", "made", "handling")}, at_limit=AT_LIMIT, flutter=dict(saved, play=_play(params, page, saved)))
