"""
Where the lift and the drag come from: each part's drag in every glide of the page's polar and in the design turn (`build_up`).
"""

import aerosandbox as asb
import numpy as np

from feather import design as d
from feather import geometry as geo
from feather import handling
from feather import hardware as hw
from feather import transition
from feather.analysis import performance

PARTS = ("wing_profile", "wing_induced", "step", "ribs", "tail_profile", "tail_induced", "body", "small")
FASTEST = 7.0  # [m/s]


def flow(design, glide: dict, bank: float, rigid: bool = False):
    """(operating point, airplane as it is bent, twisted and trimmed there, or if `rigid` as built, the wing's twist, its aft section's turn) of a glide with
    the keys of `performance.speed_polar`'s points: in a turn, with its rates."""
    structure = d.wing_structure_of(design.params)
    weight, load_factor = design.mass_props_TOGW.mass * hw.g, 1 / np.cos(np.radians(bank))
    twist, camber = d.flight_shape(design, structure, glide["speed"], glide["alpha"], load_factor, weight=weight)
    airplane = (design.airplane if rigid else d.deformed_airplane(design, twist, d.bend(structure, weight), camber)).with_control_deflections(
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
    The drag of each part [N] in a trimmed glide of the page (`flow`), which is solved nowhere here: so `sink`, the sum of the
    parts' drags times the speed over the weight, checks the glide's own sink rate.

    The wing and the tail each have their own induced drag and half of what they cause each other (Munk), as AeroBuildup's wake gives them.

    A part's drag is the power that it takes from the flight over the airspeed: in a turn, its force at its place, so with its moment times the
    rates. The moments of the whole trimmed airplane balance, so the parts still add up to the drag.
    """
    op, airplane, *_ = flow(design, glide, bank)
    aero = transition.wing_analysis(design.params, model_size="medium", n_crit=n_crit)(airplane, op).run()
    wing, tail = aero["wing_aero_components"]
    along = np.array(op.compute_freestream_velocity_geometry_axes(), dtype=float) / op.velocity
    # The air's velocity against a part is the freestream plus the rotation's (`op.compute_rotation_velocity_geometry_axes`): r x omega
    rates = np.ravel(op.convert_axes(op.p, op.q, op.r, from_axes="body", to_axes="geometry")).astype(float)

    def profile(part):
        return float(np.dot(np.ravel(part.F_g), along) - np.dot(np.ravel(part.M_g), rates) / op.velocity)

    def induced(part):  # [N], of each strip, and what the rotation makes of it
        strips = np.asarray(part.strip_D_induced, dtype=float)
        rotation = op.compute_rotation_velocity_geometry_axes(np.asarray(part.strip_positions, dtype=float))
        return float(np.sum(strips)), float(np.sum(strips * (np.asarray(rotation) @ along))) / op.velocity

    q, s = float(op.dynamic_pressure()), float(airplane.s_ref)
    (of_wing, in_wing), (of_tail, in_tail) = induced(wing), induced(tail)
    step, ribs = rib_and_step_areas(design.params, glide["speed"])
    drag = dict(
        wing_profile=profile(wing), wing_induced=of_wing + in_wing, step=q * step, ribs=q * ribs,
        tail_profile=profile(tail), tail_induced=of_tail + in_tail,
        body=sum(profile(b) for b in aero["fuselage_aero_components"]) + float(aero["D_induced"]) - of_wing - of_tail,
        small=q * (d.parasite_drag_area(design.params, glide["speed"], glide.get("sideslip", 0.0)) - step - ribs),
    )
    weight = design.mass_props_TOGW.mass * hw.g
    sink = {k: v * glide["speed"] / weight for k, v in drag.items()}
    lift = op.convert_axes(0, 0, -1, from_axes="wind", to_axes="geometry")
    return dict(
        speed=glide["speed"], sink=sink, total=sum(sink.values()), page=glide["sink_rate"], drag=drag, CD={k: v / q / s for k, v in drag.items()},
        CL=float(aero["CL"]), e=float(d.wing_induced(design.params, wing, op)["e"]),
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


def design_glide(perf: dict, prefix: str = "") -> dict:
    """The optimizer's own glide of least sink, or with `prefix` "turn_" its turn, as `build_up` takes it."""
    keys = ("speed", "alpha", "elevator", "gamma", "sink_rate", "rudder", "sideslip")
    return {k: perf[prefix + k] for k in keys if prefix + k in perf}


def drag(design, perf: dict, page: dict) -> dict:
    """The build-up at the glides of the page's polar up to `FASTEST`, at its points of least sink (in very smooth air too) and best glide,
    and in the design turn; the exponents of speed at least sink; and the two spans."""
    params, polar, smooth = design.params, page["polar"], page["polar_smooth"]
    rows = [build_up(design, {k: polar[k][i] for k in ("speed", "alpha", "elevator", "gamma", "sink_rate")})
            for i, V in enumerate(polar["speed"]) if polar["alpha"][i] is not None and V <= FASTEST]
    points = dict(min_sink=build_up(design, polar["min_sink"]), best_glide=build_up(design, polar["best_glide"]),
                  turn=build_up(design, design_glide(perf, "turn_"), d.Settings().turn_bank_angle), smooth=build_up(design, smooth["min_sink"], n_crit=smooth["n_crit"]))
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


##### The sections

REYNOLDS = (("tip", 11e3, "inner tip in the turn"), ("tip", 15e3, "tip at least sink"), ("mean", 28e3, "mean chord at least sink"), ("root", 34e3, "root at least sink"))
CASES = ("low", "design", "stall")  # The c_l of `boundary_layers`: 0.4, that at least sink, and 95% of the highest


def sections_of(design) -> dict:
    """The sections as the air sees them: the root's, the mean chord's and the tip's."""
    return dict(root=design.air_sections[0], mean=d.air_sections(design.params, [design.wing.mean_aerodynamic_chord()])[0], tip=design.air_sections[-1])


def polars(design) -> list:
    """XFoil's and NeuralFoil's polars of those sections at the Reynolds numbers that the wing sees, in ordinary and very smooth air."""
    from feather.review import evidence

    def both(case):
        (where, Re, what), n_crit = case
        xf, nf = evidence.both(sections_of(design)[where], Re, n_crit, transition.lower_transition(design.params), np.arange(-3, 12.01, 0.25))
        return dict(section=where, Re=Re, what=what, n_crit=n_crit, **{name: {k: q[k].round(5) for k in ("alpha", "CL", "CD", "CM", "Top_Xtr", "Bot_Xtr")} for name, q in (("xfoil", xf), ("neuralfoil", nf))})

    return evidence.each(both, [(r, n) for r in REYNOLDS for n in (9.0, 11.0)])


def boundary_layers(design, glide: dict) -> list:
    """The pressure, the skin friction and the shape factor H along the root's and the tip's section at least sink's Reynolds number, at three lift
    coefficients (`CASES`): from XFoil at its panels, and from NeuralFoil at its 32 stations, each at its own angle for that lift."""
    import neuralfoil

    from feather.analysis import validation
    from feather.review import evidence

    wing, x_lower = evidence.strips_of(design, glide)[0], transition.lower_transition(design.params)
    out = []
    for where, k in (("root", 0), ("tip", -1)):
        section, Re, at_design = sections_of(design)[where], float(wing["Re"][k]), float(wing["cl"][k])
        xf, nf = evidence.both(section, Re, 9.0, x_lower, np.arange(-1, 12.01, 0.25))
        highest = float(np.max(xf["CL"][evidence.to_stall(xf["CL"])]))
        for case, cl in zip(CASES, (0.4, at_design, 0.95 * highest)):
            angle = {n: float(np.interp(cl, np.maximum.accumulate(q["CL"][evidence.to_stall(q["CL"])]), q["alpha"][evidence.to_stall(q["CL"])])) for n, q in (("xfoil", xf), ("neuralfoil", nf))}
            run = asb.XFoil(airfoil=section.to_airfoil(), Re=Re, n_crit=9.0, xtr_lower=x_lower, max_iter=200, xfoil_command=validation.XFOIL_COMMAND, xfoil_repanel_n_points=validation.XFOIL_N_POINTS,
                            include_bl_data=True, timeout=60).alpha(np.linspace(0, angle["xfoil"], max(2, int(2 * angle["xfoil"]) + 1)))
            i = int(np.argmin(np.abs(run["CL"] - cl)))
            bl = run["bl_data"][i]
            on = bl[bl["x"] <= 1.0].reset_index(drop=True)  # Without the wake
            on = on.iloc[: 2 * (len(on) // 2)]
            nose = int(on["x"].idxmin())
            sides = {side: {k: part[k].to_numpy().round(5) for k in ("x", "Cp", "cf", "H")} for side, part in (("upper", on.iloc[: nose + 1][::-1]), ("lower", on.iloc[nose:]))}
            own = section.get_aero_from_neuralfoil(alpha_deg=angle["neuralfoil"], Re=Re, n_crit=9.0, xtr_lower=x_lower, model_size="medium")
            stations = np.array(neuralfoil.bl_x_points, dtype=float)
            out.append(dict(section=where, case=case, Re=Re, cl=float(run["CL"][i]), xtr=dict(xfoil=float(run["Top_Xtr"][i]), neuralfoil=float(np.ravel(own["Top_Xtr"])[0])), alpha=angle, cd=dict(xfoil=float(run["CD"][i]), neuralfoil=float(np.ravel(own["CD"])[0])),
                            xfoil=sides, neuralfoil={side: dict(x=stations, Cp=1 - np.array([float(np.ravel(own[f"{side}_bl_ue/vinf_{j}"])[0]) for j in range(len(stations))]) ** 2,
                                                                H=np.array([float(np.ravel(own[f"{side}_bl_H_{j}"])[0]) for j in range(len(stations))])) for side in ("upper", "lower")}))
    return out


def compute(params: dict, perf: dict) -> dict:
    design = d.make_design(params)
    return dict(polars=polars(design), layers=boundary_layers(design, design_glide(perf)))


##### Along the span


def strips(wing) -> dict:
    """AeroBuildup's strips of a symmetric `wing`, two to each section between two stations, a right one before its mirror image on the left: eta (negative on the left),
    width and mean chord [m]."""
    le, chord = np.array([x.xyz_le for x in wing.xsecs], dtype=float), np.array([x.chord for x in wing.xsecs], dtype=float)
    length = np.diff(le[:, 1:], axis=0)
    edges = np.concatenate([[0], np.cumsum(np.hypot(*length.T))])
    middle = np.stack([0.75 * edges[:-1] + 0.25 * edges[1:], 0.25 * edges[:-1] + 0.75 * edges[1:]], axis=1).ravel()
    sides = np.tile([1, -1], len(middle))
    return dict(eta=np.repeat(middle, 2) / edges[-1] * sides, width=np.repeat(np.diff(edges) / 2, 4), chord=np.repeat(np.interp(middle, edges, chord), 2))


def speeds(op, part) -> np.ndarray:
    """The speed of the air against each strip of AeroBuildup's results `part` [m/s]: in a turn they differ along the span."""
    along = np.array(op.compute_freestream_velocity_geometry_axes(), dtype=float)
    return np.linalg.norm(along + np.array(op.compute_rotation_velocity_geometry_axes(np.asarray(part.strip_positions, dtype=float)), dtype=float), axis=1)


def sections_recorded(params: dict) -> tuple:
    """(a `section_model` for an analysis of the airplane of `params`, as `transition.section_model`, a dict of what it was last asked and answered): at the angles at
    which the analysis then takes the strips' drag."""
    sections, last = transition.section_model(params), {}

    def recorded(airfoil, **inputs):
        found = sections(airfoil, **inputs)
        last.update(alpha=inputs["alpha_deg"], Re=inputs["Re"], cl=found["CL"], cd=found["CD"])
        return found

    return recorded, last


def lifting_line(design, op, airplane, lift: float) -> dict:
    """
    The strips of the wing of `airplane` alone, from the left tip to the right, in AeroSandbox's lifting line, at the angle of attack near `op`'s at which the
    wing lifts `lift` [N]: y, chord [m], area [m^2], the speed of the air against each [m/s], Reynolds number, angle of attack [deg], c_l, c_d, and the
    downwash's angle [deg]. Each has the lift and the drag that NeuralFoil gives at its own angle and Reynolds number.
    """
    op, alone, found = op.copy(), asb.Airplane(wings=[airplane.wings[0]], xyz_ref=airplane.xyz_ref), []
    for _ in range(4):  # By secants: the lift is nearly linear in the angle
        sections, last = sections_recorded(design.params)
        line = asb.LiftingLine(alone, op, model_size="medium", spanwise_resolution=2, spanwise_spacing_function=np.linspace, section_model=sections)
        found.append((op.alpha_deg, float(line.run()["L"])))
        if abs(found[-1][1] / lift - 1) < 1e-3:
            break
        slope = (found[-1][1] - found[-2][1]) / (found[-1][0] - found[-2][0]) if len(found) > 1 else found[-1][1] / 10
        op.alpha_deg = op.alpha_deg + (lift - found[-1][1]) / slope
    strips = dict({k: np.asarray(v, dtype=float) for k, v in last.items()}, y=np.asarray(line.vortex_centers[:, 1], dtype=float), chord=line.chords, area=line.areas)
    strips["speed"] = strips["Re"] * op.atmosphere.kinematic_viscosity() / strips["chord"]
    # Glauert's series: a circulation sum(A_n sin(n t)) at y = -cos(t) b / 2 has the downwash sum(n A_n sin(n t)) / (2 b sin(t)). Read from the strips' own vortices,
    # it would jump at each joint of short and long ones
    half = design.params["span"] / 2 * np.cos(np.radians(design.params["wing_dihedral"]))
    t, n = np.arccos(-strips["y"] / half)[:, None], np.arange(1, 13)
    series = np.linalg.lstsq(np.sin(n * t), strips["cl"] * strips["speed"] * strips["chord"] / 2, rcond=None)[0]
    strips["downwash"] = np.degrees(np.sum(n * series * np.sin(n * t) / np.sin(t), axis=1) / (4 * half) / strips["speed"])
    order = np.argsort(strips["y"])
    return {k: v[order] for k, v in strips.items()}


def loading(design, glide: dict, bank: float = 0.0, rigid: bool = False) -> dict:
    """
    The wing's load along the span by `lifting_line`, at the lift that the wing carries in the trimmed `glide`. `rigid`: with its built-in twist only. Of each strip,
    from the left tip to the right: eta, c_l, the circulation over that of an ellipse at the center with the same lift, Reynolds number, the downwash's angle
    [deg, half of it far behind], and the section's highest c_l by NeuralFoil there. In a turn to the right, the right half is the inner one.
    """
    op, airplane, *_ = flow(design, glide, bank)
    lift = float(transition.wing_analysis(design.params, model_size="medium")(airplane, op).run()["wing_aero_components"][0].L)
    s = lifting_line(design, op, flow(design, glide, bank, rigid)[1], lift)
    lean, span = np.cos(np.radians(design.params["wing_dihedral"])), design.params["span"]
    eta = s["y"] / (span / 2 * lean)
    sections = d.mean_chord_airfoils(design.params, design.wing.mean_aerodynamic_chord())
    nearest = np.abs(geo.wing_stations(design.params)[:, None] - np.abs(eta)).argmin(axis=0)
    ellipse = lift / lean / (op.atmosphere.density() * op.velocity * np.pi / 4 * span)  # The circulation at the center [m^2/s]
    return dict(eta=eta, load=s["cl"] * s["speed"] * s["chord"] / 2 / ellipse, cl_max=np.asarray(handling.section_cl_max([sections[i] for i in nearest], s["Re"])["cl_max"]),
                **{k: s[k] for k in ("cl", "Re", "chord", "downwash")})


def shapes(design) -> dict:
    """The root's and the tip's airfoil as drawn, and the section that the air sees: thickness, camber and nose radius over the chord; the chord [m]; and the
    step's depth over the chord."""
    params, out = design.params, {}
    for where, eta, chord, air in zip(("root", "tip"), (0.0, 1.0), (geo.wing_chords(params)[0], geo.wing_chords(params)[-1]), (design.air_sections[0], design.air_sections[-1])):
        airfoil = geo.wing_airfoil_at(params, eta)
        x = params["spar_x_over_c"]
        out[where] = dict(chord=float(chord), thickness=float(airfoil.max_thickness()), camber=float(airfoil.max_camber()), nose=float(airfoil.LE_radius()), step=float(airfoil.local_thickness(x)),
                          air=dict(thickness=float(air.max_thickness()), camber=float(air.max_camber())))
    return out


def where_sections_work(design, least: dict, turn: dict) -> dict:
    """What NeuralFoil is asked of the strips at which `REYNOLDS` stands: c_l, c_d and Reynolds number."""
    from feather.review import evidence

    (wing, _), (banked, _) = evidence.strips_of(design, least), evidence.strips_of(design, turn, d.Settings().turn_bank_angle)
    mean = int(np.argmin(np.abs(wing["eta"] - geo.wing_centroid_eta(design.params))))
    return {what: {k: float(q[k][i]) for k in ("cl", "cd", "Re", "alpha")} for (_, _, what), q, i in zip(REYNOLDS, (banked, wing, wing, wing), (int(np.argmax(banked["eta"])), int(np.argmax(wing["eta"])), mean, 0))}


def laminar_below(design, least: dict) -> float:
    """What the sink rate at least sink would lose [m/s] if the flow under the open bottom stayed laminar behind the step: NeuralFoil's drag at the same lift, with its
    lower side free, less that with the forced transition."""
    from feather.review import evidence

    wing, _ = evidence.strips_of(design, least)
    stations, angles, x = geo.wing_stations(design.params), np.arange(0.0, 11.01, 0.25), transition.lower_transition(design.params)

    def drag_of(section, Re, cl, alpha, lower):
        nf = section.get_aero_from_neuralfoil(alpha_deg=angles, Re=Re, xtr_lower=lower, model_size="medium")
        return evidence.drag_at(dict(alpha=angles, CL=nf["CL"], CD=nf["CD"]), cl, alpha)[0]

    sections = [design.air_sections[int(np.argmin(np.abs(stations - abs(e))))] for e in wing["eta"]]
    return float(sum(s * (1 - drag_of(a, Re, cl, alpha, 1.0) / drag_of(a, Re, cl, alpha, x)) for s, a, Re, cl, alpha in zip(wing["sink"], sections, wing["Re"], wing["cl"], wing["alpha"])))


def data(params: dict, perf: dict, page: dict, saved: dict | None) -> dict:
    design = d.make_design(params)
    polar = page["polar"]
    fastest = int(np.argmin(np.abs(np.array(polar["speed"]) - max(perf["envelope_speeds"]))))  # Of those that the optimizer checked
    glides = dict(glide=(polar["min_sink"], 0.0), fast=({k: polar[k][fastest] for k in ("speed", "alpha", "elevator", "gamma", "sink_rate")}, 0.0),
                  turn=(design_glide(perf, "turn_"), d.Settings().turn_bank_angle))
    return dict(**(saved or {}), shape=shapes(design), laminar_below=laminar_below(design, glides["glide"][0]), points=where_sections_work(design, glides["glide"][0], glides["turn"][0]), drag=drag(design, perf, page), span={k: dict(speed=g["speed"], flexible=loading(design, g, b), rigid=loading(design, g, b, rigid=True)) for k, (g, b) in glides.items()})
