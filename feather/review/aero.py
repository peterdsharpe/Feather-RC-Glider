"""
Where the lift and the drag come from: each part's drag in every glide of the page's polar and in the design turn (`build_up`).
"""

import numpy as np

from feather import design as d
from feather import handling
from feather import hardware as hw
from feather import transition
from feather.analysis import performance

PARTS = ("wing_profile", "wing_induced", "step", "ribs", "tail_profile", "tail_induced", "body", "small")
FASTEST = 7.0  # [m/s]


def _flow(design, glide: dict, bank: float):
    """(operating point, airplane as it is bent, twisted and trimmed there, the wing's twist, its aft section's turn) of a glide with
    the keys of `performance.speed_polar`'s points: in a turn, with its rates."""
    structure = d.wing_structure_of(design.params)
    weight, load_factor = design.mass_props_TOGW.mass * hw.g, 1 / np.cos(np.radians(bank))
    twist, camber = d.flight_shape(design, structure, glide["speed"], glide["alpha"], load_factor, weight=weight)
    airplane = d.deformed_airplane(design, twist, d.bend(structure, weight), camber).with_control_deflections(
        deflections_deg={"Elevator": glide["elevator"], "Rudder": glide.get("rudder", 0.0)})
    airplane.xyz_ref = list(design.mass_props_TOGW.xyz_cg)
    return handling.steady_turn(glide["speed"], glide["alpha"], glide.get("sideslip", 0.0), bank, glide["gamma"]), airplane, twist, camber


def rib_and_step_areas(params: dict, speed: float) -> tuple:
    """(the drag area of the step, that of the ribs' faces) [m^2], which add up to `design.rib_drag_area`."""
    both, kept = d.rib_drag_area(params, speed), hw.step_drag_coefficient
    try:
        hw.step_drag_coefficient = 0.0
        ribs = d.rib_drag_area(params, speed)
    finally:
        hw.step_drag_coefficient = kept
    return both - ribs, ribs


def build_up(design, glide: dict, bank: float = 0.0, n_crit: float = 9.0) -> dict:
    """
    The drag of each part [N] in a trimmed glide of the page (`_flow`), which is solved nowhere here: so `sink`, the sum of the
    parts' drags times the speed over the weight, checks the glide's own sink rate.

    A part's drag is the power that it takes from the flight over the airspeed: in a turn, its force at its place, so with its moment times the
    rates. The moments of the whole trimmed airplane balance, so the parts still add up to the drag.
    """
    op, airplane, twist, camber = _flow(design, glide, bank)
    aero = transition.wing_analysis(design.params, model_size="medium", n_crit=n_crit)(airplane, op).run()
    wing, tail = aero["wing_aero_components"]
    along = np.array(op.compute_freestream_velocity_geometry_axes(), dtype=float) / op.velocity
    # The air's velocity against a part is the freestream plus the rotation's (`op.compute_rotation_velocity_geometry_axes`): r x omega
    rates = np.ravel(op.convert_axes(op.p, op.q, op.r, from_axes="body", to_axes="geometry")).astype(float)

    def profile(part):
        return float(np.dot(np.ravel(part.F_g), along) - np.dot(np.ravel(part.M_g), rates) / op.velocity)

    def induced(part):  # [N], of each strip, and what the rotation makes of it
        strips = np.ravel(part.sectional_D_induced).astype(float)
        rotation = op.compute_rotation_velocity_geometry_axes(np.array([xyz for _, xyz in part.sectional_loads], dtype=float))
        return float(np.sum(strips)), float(np.sum(strips * (np.asarray(rotation) @ along))) / op.velocity

    trim = type("Trim", (), dict(aero=aero, op_point=op, mass_props=design.mass_props_TOGW))
    _, line = d.induced_drag_correction(design, trim, twist, camber)
    q, s = float(op.dynamic_pressure()), float(airplane.s_ref)
    (of_wing, in_wing), (of_tail, in_tail) = induced(wing), induced(tail)
    shared = [float(w.shared_induced_drag) for w in (wing, tail)]
    step, ribs = rib_and_step_areas(design.params, glide["speed"])
    drag = dict(
        wing_profile=profile(wing), wing_induced=float(line["D"]) + in_wing, step=q * step, ribs=q * ribs,
        tail_profile=profile(tail), tail_induced=of_tail + in_tail + shared[0],
        body=sum(profile(b) for b in aero["fuselage_aero_components"]) + float(aero["D_induced"]) - of_wing - of_tail,
        small=q * (d.parasite_drag_area(design.params, glide["speed"]) - step - ribs),
    )
    weight = design.mass_props_TOGW.mass * hw.g
    sink = {k: v * glide["speed"] / weight for k, v in drag.items()}
    lift = op.convert_axes(0, 0, -1, from_axes="wind", to_axes="geometry")
    return dict(
        speed=glide["speed"], sink=sink, total=sum(sink.values()), page=glide["sink_rate"], drag=drag, CD={k: v / q / s for k, v in drag.items()},
        CL=float(aero["CL"]), e=float(line["e"]), mutual=sum(shared) * glide["speed"] / weight,  # [m/s] of the tail's `tail_induced`, what it and the wing cause each other
        tail_lift=float(np.dot(np.ravel(tail.F_g), np.ravel(lift))) / (weight / np.cos(np.radians(bank))),  # Over the airplane's
    )


def powers(design, least: dict) -> dict:
    """{part: n}, its sink going with the speed to the power n at the polar's point of least sink, from trimmed glides 1% slower and faster. At
    least sink the parts' powers, each weighted with its share, add up to zero."""
    slow, fast = (build_up(design, {**g, "elevator": g["Elevator"]}) for g in (
        {k: float(v) for k, v in performance._solve_glides(design, least["speed"] * x, ("Elevator",), 0.0, design.mass_props_TOGW,
                                                           {**least, "Elevator": least["elevator"]}).items()} for x in (0.99, 1.01)))

    def power(f):
        return float(np.log(f(fast) / f(slow)) / np.log(fast["speed"] / slow["speed"]))

    return {**{k: power(lambda r, k=k: r["sink"][k]) for k in PARTS}, "tail": power(lambda r: r["sink"]["tail_profile"] + r["sink"]["tail_induced"]),
            "total": power(lambda r: r["total"])}


def drag(design, perf: dict, page: dict) -> dict:
    """The build-up at the glides of the page's polar up to `FASTEST`, at its points of least sink (in very smooth air too) and best glide,
    and in the design turn; the exponents of speed at least sink; and the two spans."""
    params, polar, smooth = design.params, page["polar"], page["polar_smooth"]
    rows = [build_up(design, {k: polar[k][i] for k in ("speed", "alpha", "elevator", "gamma", "sink_rate")})
            for i, V in enumerate(polar["speed"]) if polar["alpha"][i] is not None and V <= FASTEST]
    turn = dict({k: perf[f"turn_{k}"] for k in ("speed", "alpha", "elevator", "rudder", "sideslip", "gamma", "sink_rate")})
    points = dict(min_sink=build_up(design, polar["min_sink"]), best_glide=build_up(design, polar["best_glide"]),
                  turn=build_up(design, turn, d.Settings().turn_bank_angle), smooth=build_up(design, smooth["min_sink"], n_crit=smooth["n_crit"]))
    least, area = points["min_sink"], float(design.wing.area())
    # A wing whose other drag stayed as it is at least sink would sink least at this lift coefficient
    flat = params["span"] * np.cos(np.radians(params["wing_dihedral"]))
    other = sum(least["CD"].values()) - least["CD"]["wing_induced"]
    step, ribs = rib_and_step_areas(params, least["speed"])
    step_at_any_speed = rib_and_step_areas(params, 1.0)[0]  # `design.rib_drag_area` takes the whole area at 1 m/s over sqrt(V), the step's too
    return dict(
        rows=rows, points=points, powers=powers(design, polar["min_sink"]),
        parabola_CL=float(np.sqrt(3 * np.pi * flat**2 / area * least["e"] * other)), CL_max=polar["stall"]["CL"],
        span=dict(along=params["span"], flat=float(flat), area=area), cl_slope_aspect_ratio=float(design.wing.aspect_ratio()),
        step=dict(used=step, constant=step_at_any_speed, ribs=ribs, sink=(step_at_any_speed - step) / step * least["sink"]["step"],
                  turn=(1 - points["turn"]["speed"] ** -0.5) / points["turn"]["speed"] ** -0.5 * points["turn"]["sink"]["step"]),
    )


def data(params: dict, perf: dict, page: dict, saved: dict | None) -> dict:
    design = d.make_design(params)
    return dict(drag=drag(design, perf, page))
