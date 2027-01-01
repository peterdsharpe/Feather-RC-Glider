"""
What sets each design choice, and what it costs to choose otherwise: a choice is held at other values, and everything else is optimized
again with the requirements of the finished design (`optimize.WING_A`). The sweeps are about the optimum, designs/feather_solved.json; the
design that is built has its pod, boom and tail moved forward from there (`optimize.BODY_FORWARD`).

    python -m feather.review.sweeps run span boom_length ... --workers 40   # Hours, 5 to 12 GB a worker: on a cluster. One file a solve in build/runs/sweeps/
    python -m feather.review compute sweeps                              # Collects them in designs/review/sweeps.json, with the sensitivities

Each point is solved from the optimum with the value changed, and then from the result of its neighbor on the optimum's side; the lower
objective of those that meet every requirement is kept. A point that meets none is kept too, and says so.
"""

import argparse
import concurrent.futures
import dataclasses
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from feather import geometry as geo

ROOT = Path(__file__).parents[2]
OPTIMUM = ROOT / "designs" / "feather_solved.json"
RUNS = ROOT / "build" / "runs" / "sweeps"
MAX_ITER = 400  # Of a solve: the optimum comes back in under 200

# Of each choice, the values to hold it at, besides the optimum's own (`own`); what they are is in `setup` and, in words, in explorer/review/sweeps.js
VALUES = dict(
    span=(1.1, 1.2, 1.3, 1.4, 1.6, 1.75, 1.9),
    wing_area=(0.17, 0.20, 0.225, 0.28, 0.31, 0.35),
    thickness=(0.034, 0.038, 0.046, 0.051, 0.057),
    wing_dihedral=(6.0, 8.0, 10.5, 15.0, 18.0, 22.0),
    spar_x_over_c=(0.24, 0.27, 0.295, 0.345, 0.37, 0.40),
    rib_bays=(5, 6, 8, 9, 10),
    sweep=(0.0, 4.5, 13.5, 18.0),
    vtail_dihedral=(30.0, 35.0, 40.0, 48.0, 52.0, 56.0),
    boom_length=(0.60, 0.68, 0.76, 0.90, 1.0, 1.1),
    tail_area=(0.018, 0.022, 0.025, 0.032, 0.037, 0.043),
    tail_volume=(0.22, 0.26, 0.30, 0.35),
    vtail_core=(1e-3, 1.5e-3, 2e-3, 4e-3),
    vtail_aspect_ratio=(1.0, 1.3, 1.6, 2.4, 2.8),
    tail_weight=(0.4, 0.6, 0.8, 1.25, 1.5),
    hinge=(0.46, 0.50, 0.54, 0.62, 0.66),
    battery_capacity=(100, 150, 200, 250, 450, 600, 850),
    battery_eased=(100, 150, 200, 250),
    drive=(1.2, 1.5, 1.8, 2.2),
    height_per_charge=(200.0, 400.0, 500.0),
    static_margin_min=(0.04, 0.08, 0.12, 0.20, 0.24),
    speed_margin_min=(0.0, 0.04, 0.12, 0.16),
    roll_control_min=(0.05, 0.10, 0.125, 0.175, 0.20, 0.25),
    turn_bank_angle=(15.0, 20.0, 30.0, 35.0),
    turn_sideslip=(5.0, 7.5, 12.5, 15.0),
    turn_weight=(0.0, 0.25, 0.75, 1.0),
    LD_min=(4.0, 5.0, 5.5, 6.5, 7.0),
    divergence=(0.0, 0.8, 1.0, 1.1, 1.35, 1.5),
    dbox_sheet=(1 / 32 * 0.0254,),
    film=(5e-6, 10e-6, 12.5e-6),
    n_crit=(9.0, 10.0, 12.0, 13.0),
)
GRID = dict(span=(1.1, 1.3, 1.489, 1.7, 1.9), wing_area=(0.18, 0.215, 0.254, 0.295, 0.34))  # Both held: the map of the wing's size
SETTING = dict(static_margin_min="static_margin_min", speed_margin_min="speed_margin_min", roll_control_min="roll_control_min", turn_bank_angle="turn_bank_angle", turn_weight="objective_turn_weight",
               turn_sideslip="turn_sideslip_max", LD_min="LD_min", tail_volume="horizontal_tail_volume_min", boom_length="boom_length_max", height_per_charge="total_ascent_min")
HELD = dict(wing_dihedral="wing_dihedral", spar_x_over_c="spar_x_over_c", vtail_dihedral="vtail_dihedral", vtail_core="vtail_sheet_thickness", battery_capacity="battery_capacity", battery_eased="battery_capacity", hinge="vtail_hinge_fraction")


def own(name: str, params: dict, perf: dict, settings) -> float:
    """The optimum's own value of a choice."""
    from feather import constructions, structure

    if name in SETTING and name != "tail_volume":
        return getattr(settings, SETTING[name])
    if name in HELD and not name.startswith("battery"):
        return params[HELD[name]]
    return dict(
        span=params["span"], wing_area=perf["wing_area"], thickness=perf["airfoil_max_thickness"], sweep=params["wing_sweep"], rib_bays=settings.rib_bays, tail_area=2 * float(geo.vtail_panel_area(params)),
        tail_volume=perf["horizontal_tail_volume"], vtail_aspect_ratio=settings.vtail_aspect_ratio_bounds[1], battery_capacity=params["battery_capacity"] / 3.6, battery_eased=params["battery_capacity"] / 3.6,
        divergence=structure.DIVERGENCE_SPEED_RATIO * structure.AEROELASTIC_MARGIN, n_crit=settings.extra_n_crits[0], tail_weight=1.0, drive=1.0,
        dbox_sheet=constructions.settings_of(params).dbox_sheet, film=constructions.settings_of(params).mylar,
    )[name]


def setup(name: str, value: float, params: dict, settings) -> tuple:
    """The start `params` with the choice `name` at `value`, the settings that hold it there, and the outputs of the problem to hold besides, {name: value}."""
    from feather import propulsion, structure

    p, change, hold = dict(params), {}, {}
    if name in HELD:
        p[HELD[name]] = value * (3.6 if name.startswith("battery") else 1)  # [C] from mAh
        change["held"] = tuple(dict.fromkeys((*settings.held, HELD[name])))
        if name == "battery_eased":  # What is asked of the climb would hide what the cell itself costs
            change.update(total_ascent_min=0.0, climb_rate_min=0.5)
    elif name in SETTING:
        change[SETTING[name]] = value
        if name == "boom_length":
            p["x_tail"] = p["x_nose"] + value
        elif name == "height_per_charge":  # By the cell that it takes
            change["held"] = tuple(q for q in settings.held if q != "battery_capacity")
    elif name == "span":
        p["wing_chords"] = (np.array(p["wing_chords"]) * (p["span"] / value) ** 0.5).tolist()
        p["span"] = value
        change.update(free_span=False, span=value)
    elif name == "wing_area":
        area = np.trapezoid(p["wing_chords"], p["wing_station_eta"]) * p["span"]
        p["wing_chords"] = (np.array(p["wing_chords"]) * value / area).tolist()
        hold["wing_area"] = value
    elif name == "thickness":
        hold["airfoil_max_thickness"] = value
    elif name == "sweep":
        p["wing_sweep"] = value
        change["free_sweep"] = False
    elif name == "tail_area":
        by = (value / (2 * float(geo.vtail_panel_area(p)))) ** 0.5
        p.update(vtail_chords=(by * np.array(p["vtail_chords"])).tolist(), vtail_panel_span=by * p["vtail_panel_span"])
        hold["tail_area"] = value
    elif name == "rib_bays":  # The planform's breaks are at the ribs
        eta, old = np.linspace(0, 1, int(value) + 1), (p["wing_station_eta"], geo.wing_stations(p))
        p.update({k: np.interp(eta, old[0], p[k]).tolist() for k in ("wing_chords", "wing_twists")}, wing_station_eta=eta.tolist())
        p["spar_diameters"] = np.interp(geo.wing_stations(p), old[1], p["spar_diameters"]).tolist()  # (Not this wing's, but as long as the others)
        change.update(rib_bays=int(value), riblets_per_bay=round(21 / value) - 1)  # The riblets as far apart as they are, or nearly
    elif name == "vtail_aspect_ratio":
        change["vtail_aspect_ratio_bounds"] = (min(settings.vtail_aspect_ratio_bounds[0], value), value)
    elif name == "divergence":  # Of the dive speed; 0: not asked
        structure.DIVERGENCE_SPEED_RATIO = value / structure.AEROELASTIC_MARGIN
        change["divergence_requirement"] = value > 0
    elif name == "n_crit":  # 9 is in the objective anyway: with no other, it is alone
        change["extra_n_crits"] = (value,) if value != 9 else ()
    elif name in ("dbox_sheet", "film"):
        p["construction_settings"] = {**(p.get("construction_settings") or {}), {"film": "mylar"}.get(name, name): value}
    elif name == "tail_weight":  # Panels of this times the weight, as strong and as stiff
        panel = structure.vtail_panel
        structure.vtail_panel = lambda *args: (lambda q: {**q, "areal_density": q["areal_density"] * value})(panel(*args))
        p["vtail_areal_density"] = structure.vtail_panel(p, p["vtail_sheet_thickness"])["areal_density"]
    elif name == "drive":  # Motor and controller of this times the efficiency, at the same thrust and weight: that much less current, and the cell as the climb then needs it
        train = propulsion.powertrain
        propulsion.powertrain = lambda *args, **kwargs: (lambda q: {**q, "battery_current": q["battery_current"] / value, "battery_power": q["battery_power"] / value})(train(*args, **kwargs))
        change["held"] = tuple(q for q in settings.held if q != "battery_capacity")
    settings = dataclasses.replace(settings, **change)
    p["rib_spacing"] = p["span"] / 2 / settings.rib_bays
    p["riblet_spacing"] = p["rib_spacing"] / (settings.riblets_per_bay + 1)
    return p, settings, hold


def solve(choices: dict, start: Path, out: Path, polish: bool = False) -> None:
    """Holds each of `choices` {name: value}, optimizes the rest from the design `start`, and writes the result to `out` (.json, its .performance.json beside it)."""
    import aerosandbox.numpy as anp

    import optimize
    from feather import design as d

    t = time.time()
    params, guess = d.load_params(start), json.loads(start.with_suffix(".performance.json").read_text())
    params, settings = optimize.of_stock(params, optimize.WING_A) if start == OPTIMUM else (params, dataclasses.replace(optimize.WING_A, riblets_per_bay=round(params["rib_spacing"] / params["riblet_spacing"]) - 1))
    hold, before = {}, dict(params)
    for name, value in choices.items():
        params, settings, more = setup(name, value, params, settings)
        hold.update(more)
    if "rib_bays" in choices:  # On other stations: no guess for the wing's shape
        guess = {k: v for k, v in guess.items() if "twist" not in k and k != "deflection"}
    if any(before.get(k) != v for k, v in params.items()):  # Another airplane: its trims first (5 minutes). With only a limit moved, the guess has them
        try:
            _, guess = d.analyze(params, settings, init_speeds=(guess["speed"],), guess=guess)
        except RuntimeError:
            print("the start's trims did not converge: from the guess", flush=True)
    opti, design, outputs = d._problem(settings, params, free=True, guess=guess)
    outputs["tail_area"] = 2 * geo.vtail_panel_area(design.params)
    for name, value in hold.items():
        outputs[f"held_{name}"] = opti.subject_to(outputs[name] / value == 1)
    g, low, high = (np.ravel(np.asarray(opti.value(q, opti.initial()), dtype=float)) for q in (opti.g, opti.lbg, opti.ubg))
    off = np.maximum(np.maximum(low - g, g - high), 0)
    print(f"start: largest violations {np.sort(off)[-5:][::-1].round(3).tolist()}, {np.sum(off > 1e-2)} over 0.01, after {time.time() - t:.0f} s", flush=True)
    options = {"ipopt.hessian_approximation": "limited-memory", **d.ACCEPTABLE} if not polish else {**d.ACCEPTABLE, **d.WARM_START}
    design, perf = d._solve(opti, design, outputs, False, options=options, max_iter=MAX_ITER if not polish else d.POLISH_ITERATIONS)
    perf = {k: anp.array(v, dtype=float).tolist() for k, v in perf.items()}
    try:  # At its own speed of least sink in ordinary air, which the objective does not ask for
        _, glide = d.analyze(design.params, settings, init_speeds=(perf["speed"],), guess=perf)
        perf.update(least_sink=float(glide["sink_rate"]), least_sink_speed=float(glide["speed"]), least_turn_sink=float(glide["turn_sink_rate"]))
    except RuntimeError:
        print("the result's glide of least sink was not found", flush=True)
    perf.update(start=str(start.relative_to(ROOT)), minutes=(time.time() - t) / 60, settings={f.name: v for f in dataclasses.fields(settings) if (v := getattr(settings, f.name)) != f.default})
    out.parent.mkdir(parents=True, exist_ok=True)
    d.save_params(design.params, out)
    out.with_suffix(".performance.json").write_text(json.dumps(perf) + "\n")
    print(f"{out.stem}: {perf['minutes']:.0f} min, {perf['iterations']:.0f} iterations, converged {perf['converged']:.0f}, acceptable {perf['acceptable']:.0f}, violation {perf['violation']:.1e}, "
          f"objective {1e3 * perf['solver_objective']:.2f} mm/s", flush=True)


def points(names: list, params: dict, perf: dict, settings) -> list:
    """The solves of these sweeps: [(file's name, choices, its neighbor's file or None for the optimum itself)]. 'map' is `GRID`."""
    out = []
    for name in names:
        if name == "map":
            spans, areas = GRID.values()
            out += [(f"map-{b:g}-{S:g}", dict(span=b, wing_area=S), f"map-{b:g}-{areas[j + (1 if j < 2 else -1)]:g}" if j != 2 else f"map-{spans[i + (1 if i < 2 else -1)]:g}-{S:g}" if i != 2 else None)
                    for i, b in enumerate(spans) for j, S in enumerate(areas)]
            continue
        v0 = own(name, params, perf, settings)
        below, above = sorted((v for v in VALUES[name] if v < v0), reverse=True), sorted(v for v in VALUES[name] if v > v0)
        for side in (below, above):
            for k, v in enumerate(side):
                out.append((f"{name}-{v:g}", {name: v}, f"{name}-{side[k - 1]:g}" if k else None))
    return out


def run(names: list, workers: int) -> None:
    """All solves of these sweeps, `workers` at a time: each point from the optimum, and then again from its neighbor's first result."""
    import optimize
    from feather import design as d

    params, perf = d.load_params(OPTIMUM), json.loads(OPTIMUM.with_suffix(".performance.json").read_text())
    _, settings = optimize.of_stock(params, optimize.WING_A)
    todo = points(names, params, perf, settings)

    def one(name, choices, start, tag):
        out = RUNS / f"{name}.{tag}.json"
        if out.exists() or not start.exists():
            return
        with open(out.with_suffix(".log"), "w") as log:
            subprocess.run([sys.executable, "-W", "ignore", "-m", "feather.review.sweeps", "solve", json.dumps(choices), str(start), str(out)], stdout=log, stderr=subprocess.STDOUT, cwd=ROOT)
        print(time.strftime("%H:%M"), *out.with_suffix(".log").read_text().splitlines()[-1:], flush=True)

    RUNS.mkdir(parents=True, exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(workers) as pool:
        first = {name: pool.submit(one, name, choices, OPTIMUM, "a") for name, choices, _ in todo}
        waiting = {name: (choices, near) for name, choices, near in todo if near}
        while waiting:
            for name, (choices, near) in list(waiting.items()):
                if first[near].done() if near in first else True:
                    pool.submit(one, name, choices, RUNS / f"{near}.a.json", "b")
                    del waiting[name]
            time.sleep(5)


### The finished design, nothing optimized again

CHANGES = dict(  # Each both ways by this share of itself (or this much, in its own unit)
    mass=0.04, wing_drag=0.05, tail_drag=0.10, small_parts=0.25, induced_drag=0.05, wing_area=0.04, span=0.03, cg=5e-3)


def changed(what: str, by: float, params: dict, guess: dict, settings) -> dict:
    """The least sink of the design `params` in the straight glide and in the design turn, each trimmed at its own best speed, in ordinary air, with `what` of `CHANGES` changed by `by`."""
    from feather import design as d
    from feather import transition
    from feather.analysis import performance as pf

    p, make, buildup = dict(params), d.make_design, transition.OpenBottomBuildup
    kept = make(params).mass_props_TOGW
    scale, forward = 1 + by if what == "mass" else 1.0, 0.0
    if what in ("wing_drag", "tail_drag"):  # Of its sections, as `performance.airfoil_error` changes the wing's
        class Dragging(buildup):
            def _get_wing_strips(self, wings):
                strips = super()._get_wing_strips(wings)
                if len(wings) > 1 or what == "wing_drag":  # (The tail alone is for the boom's twist)
                    own = strips.slices[0 if what == "wing_drag" else 1]
                    here = (np.arange(strips.n_strips) >= own.start) & (np.arange(strips.n_strips) < own.stop)
                    strips.airfoils = pf._ErringStack(strips.airfoils, np.where(here, 1.0, np.nan), 1 + by, 1.0)
                return strips

        transition.OpenBottomBuildup = Dragging
    elif what == "small_parts":
        area = d.parasite_drag_area
        d.parasite_drag_area = lambda *args: (1 + by) * area(*args)
    elif what == "induced_drag":  # The wing's own: as 1 / its span efficiency
        correction = d.induced_drag_correction

        def more(*args, **kwargs):
            drag, line = correction(*args, **kwargs)
            return drag + by * line["D"], line

        d.induced_drag_correction = more
    elif what in ("wing_area", "span"):  # The area at the same shape, or the span at the same area; the mass stays, and the CG at the same place of the mean chord
        k_span, k_chord = ((1 + by) ** 0.5,) * 2 if what == "wing_area" else (1 + by, 1 / (1 + by))
        p.update(span=k_span * p["span"], wing_chords=(k_chord * np.array(p["wing_chords"])).tolist(), rib_spacing=k_span * p["rib_spacing"], riblet_spacing=k_span * p["riblet_spacing"])
        ends = [(lambda w: w.aerodynamic_center()[0] - 0.25 * w.mean_aerodynamic_chord())(make(q).wing) for q in (params, p)]
        macs = [make(q).wing.mean_aerodynamic_chord() for q in (params, p)]
        forward = kept.x_cg - (ends[1] + (kept.x_cg - ends[0]) * macs[1] / macs[0])
    elif what == "cg":
        forward = -by

    def made(*args, **kwargs):  # As heavy as the design but for the change, whatever the change's own parts weigh
        design = make(*args, **kwargs)
        props = kept * scale
        props.x_cg = kept.x_cg - forward
        design.mass_props_TOGW = props
        return design

    d.make_design = made
    _, perf = d.analyze(p, settings, init_speeds=(guess["speed"],), guess=guess)
    return {k: float(perf[k]) for k in ("sink_rate", "speed", "turn_sink_rate", "turn_speed", "CL", "elevator", "turn_elevator", "span_efficiency")}


def drag_shares(params: dict, perf: dict) -> dict:
    """The drag of the design at its least sink, by what makes it, as shares of the whole."""
    import copy

    import aerosandbox as asb

    from feather import design as d
    from feather import transition

    design, V = d.make_design(params), perf["speed"]
    shaped = d.deformed_airplane(design, np.array(perf["twist"]), np.array(perf["deflection"]), np.array(perf["camber"]))
    shaped = shaped.with_control_deflections(deflections_deg={"Elevator": perf["elevator"]})
    shaped.xyz_ref = copy.copy(design.mass_props_TOGW.xyz_cg)
    op = asb.OperatingPoint(velocity=V, alpha_deg=perf["alpha"])
    aero = transition.wing_analysis(params, model_size="medium")(airplane=shaped, op_point=op).run()
    small, correction = (op.dynamic_pressure() * x for x in (d.parasite_drag_area(params, V), perf["induced_correction"] * design.wing.area()))
    wing, tail = (float(c.D) for c in aero["wing_aero_components"])
    parts = dict(wing_profile=wing, induced=float(aero["D_induced"]) + correction, tail=tail, small_parts=small, pod=sum(float(c.D) for c in aero["fuselage_aero_components"]))
    total = sum(parts.values())
    return dict(total=total, shares={k: v / total for k, v in parts.items()}, small_area=float(d.parasite_drag_area(params, V)))


### What the page shows

def tenths(settings: dict, perf: dict) -> dict:
    """What a tenth of each limit is, in the units of its multiplier; the wing's members are shares of their strength, whose tenth is 0.1 (as explorer/package.js, `TENTH`)."""
    from feather import design as d
    from feather import hardware as hw

    of = lambda name: 0.1 * abs(settings.get(name, getattr(d.Settings, name)) or 0)  # noqa: E731
    return dict(
        LD=of("LD_min"), roll_control=of("roll_control_min"), turn_sideslip=of("turn_sideslip_max"), static_margin=of("static_margin_min"), speed_margin=of("speed_margin_min"), boom_twist=of("boom_twist_max"),
        boom_length=0.1 * perf["boom_length"], confidence=of("confidence_min"), design_confidence=of("design_confidence_min"), leading_edge_radius=0.1, trim_deflection=of("trim_deflection_max"),
        climb_rate=of("climb_rate_min"), total_ascent=None, stall_progression=of("stall_progression_min"), turn_deflection=of("turn_deflection_max"), rudder_pitch=of("rudder_pitch_max"), horizontal_tail_volume=of("horizontal_tail_volume_min"),
        vtail_aspect_ratio_max=0.1 * settings.get("vtail_aspect_ratio_bounds", d.Settings.vtail_aspect_ratio_bounds)[1], vtail_adapter_bearing=0.1, vtail_sheet_strength=0.1, battery_current=0.1 * hw.battery(dict(battery_capacity=3.6 * 300))["current_max"])


def multipliers(perf: dict, settings: dict, most: int = 8) -> list:
    """The limits that hold the objective up the most: [[name, multiplier, what easing it by a tenth gains [m/s], None where it has no size to take a tenth of]], the dearest first."""
    size, out = tenths(settings, perf), []
    for name, value in perf.items():
        if name.startswith("multiplier_"):
            name, total = name.removeprefix("multiplier_"), float(np.nansum(np.abs(np.array(value, dtype=float))))
            tenth = 0.1 if name.startswith("wing_") and not name.startswith("wing_chords") else size.get(name)
            if (total * tenth if tenth else total / 10) > 1e-4:
                out.append([name, total, total * tenth if tenth else None])
    return sorted(out, key=lambda q: -(q[2] if q[2] is not None else q[1] / 10))[:most]


NUMBERS = dict(  # Of a point, as the page calls them: the optimizer's own names
    objective="solver_objective", mix="objective", straight="objective_sink_rate", turn="turn_sink_rate", least_sink="least_sink", least_sink_speed="least_sink_speed", turn_speed="turn_speed", mass="mass", span="span",
    wing_area="wing_area", wing_aspect_ratio="wing_aspect_ratio", tail_area="tail_area", boom_length="boom_length", hours="build_hours", violation="violation", climb_rate="climb_rate", height_per_charge="total_ascent",
    cell="battery_capacity", roll_control="roll_control", sideslip="turn_sideslip", boom_twist="boom_twist", static_margin="static_margin", CL="CL", thickness="airfoil_max_thickness", tail_volume="horizontal_tail_volume",
    fin_volume="vertical_tail_volume", spiral="spiral_eigenvalue", LD="LD", x_cg="x_cg")


MET = 5e-3  # The largest violation of a point that meets its limits, in their units: IPOPT's own tolerance here is twice that (`design.ACCEPTABLE`)


def point(value, params: dict, perf: dict, settings: dict) -> dict:
    numbers = {k: float(np.ravel(perf[v])[0]) if perf.get(v) is not None else None for k, v in NUMBERS.items()}
    throw = max(abs(perf["turn_elevator"] + sign * perf["turn_rudder"]) for sign in (1, -1))
    return dict(value=value, met=bool(perf["violation"] <= MET and (perf["converged"] or perf["acceptable"])), converged=bool(perf["converged"]), iterations=int(perf["iterations"]), start=perf.get("start"),
                wing_dihedral=float(params["wing_dihedral"]), vtail_dihedral=float(params["vtail_dihedral"]), sweep=float(params["wing_sweep"]), spar_x_over_c=float(params["spar_x_over_c"]), turn_throw=float(throw),
                fast_LD=float(perf["envelope_LD"][-1]), limits=multipliers(perf, settings), **numbers)


def better(results: list):
    """Of the solves of one point, the one that the page shows: the least objective of those that meet every requirement, or else the least violation."""
    met = [q for q in results if q["met"]]
    return min(met, key=lambda q: q["objective"]) if met else min(results, key=lambda q: q["violation"])


def compute(params: dict, perf: dict) -> dict:
    """Collects what `run` and `change` left in build/runs/. `params` and `perf` are of the finished design."""
    import optimize

    best, best_perf = json.loads(OPTIMUM.read_text()), json.loads(OPTIMUM.with_suffix(".performance.json").read_text())
    _, settings = optimize.of_stock(best, optimize.WING_A)
    mine = {f.name: v for f in dataclasses.fields(settings) if (v := getattr(settings, f.name)) != f.default}

    def solved(name):
        found = []
        for path in sorted(RUNS.glob(f"{name}.?.json")):
            p, q = json.loads(path.read_text()), json.loads(path.with_suffix(".performance.json").read_text())
            found.append((p, q, q["settings"]))
        return found

    again = solved("own")  # The optimum itself, from itself: the least of them is the reference
    optimum = better([point(None, *q) for q in again] + [point(None, best, {**best_perf, "tail_area": 2 * float(geo.vtail_panel_area(best))}, mine)])
    sweeps, grid = {}, []
    for name, choices, _ in points([*VALUES, "map"], best, best_perf, settings):
        results = [point(list(choices.values()) if name.startswith("map") else float(*choices.values()), *q) for q in solved(name)]
        if not results:
            print(f"{name}: no result")
            continue
        kept = better(results)
        kept["others"] = [[q["objective"], q["violation"]] for q in results if q is not kept]
        grid.append(kept) if name.startswith("map") else sweeps.setdefault(name.rsplit("-", 1)[0], []).append(kept)
    for name, rows in sweeps.items():
        rows.append(dict(optimum, value=float(own(name, best, best_perf, settings)), optimum=True))
        rows.sort(key=lambda q: q["value"])
    changes = RUNS.with_name("changes")
    return dict(optimum=optimum, sweeps=sweeps, grid=grid, base={k: float(perf[k]) for k in ("sink_rate", "speed", "turn_sink_rate", "turn_speed", "CL")}, drag=json.loads((changes / "shares.0.json").read_text()),
                changes={k: dict(by=by, more=json.loads((changes / f"{k}.{by:g}.json").read_text()), less=json.loads((changes / f"{k}.{-by:g}.json").read_text())) for k, by in CHANGES.items()})


def data(params: dict, perf: dict, page: dict, saved: dict | None) -> dict | None:
    return saved and dict(saved, built=dict(static_margin_min=None, roll_control_min=perf["roll_control"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="what", required=True)
    q = commands.add_parser("run")
    q.add_argument("names", nargs="+", choices=(*VALUES, "map"))
    q.add_argument("--workers", type=int, default=8)
    q = commands.add_parser("solve")
    q.add_argument("choices", type=json.loads)
    q.add_argument("start", type=Path)
    q.add_argument("out", type=Path)
    q.add_argument("--polish", action="store_true")
    q = commands.add_parser("change")
    q.add_argument("name", choices=(*CHANGES, "shares"))
    q.add_argument("by", type=float)
    q.add_argument("out", type=Path)
    args = parser.parse_args()
    if args.what == "change":
        import optimize
        from feather import design as d

        built = ROOT / "designs" / "feather.json"
        params, perf = d.load_params(built), json.loads(built.with_suffix(".performance.json").read_text())
        settings = dataclasses.replace(optimize.of_stock(params, optimize.WING_A)[1], **optimize.MOVED)
        result = drag_shares(params, perf) if args.name == "shares" else changed(args.name, args.by, params, perf, settings)
        args.out.write_text(json.dumps(result) + "\n")
        print(args.name, args.by, result, flush=True)
    elif args.what == "run":
        run(args.names, args.workers)
    else:
        solve(args.choices, args.start.resolve(), args.out.resolve(), args.polish)
