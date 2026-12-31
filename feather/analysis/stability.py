"""
Stability of a Feather design: its dynamic modes, its neutral point by three aerodynamic methods,
and its static margin and elevator trim over the CG position.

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


def modes(params, min_sink: dict = None) -> list:
    """
    The rigid-body modes at the minimum-sink trim, from `asb.get_modes` with AeroBuildup's
    stability derivatives about the CG.

    Returns a list with one dict per mode: mode (name), eigenvalue (complex) [1/s], damping_ratio,
    frequency [Hz] (damped, of the imaginary part), time_constant [s] (-1/Re, for a decaying mode,
    else None) and time_to_double [s] (ln 2/Re, for a growing mode, else None).
    """
    design = pf._design(params)
    min_sink = pf.optimum(design, "min_sink") if min_sink is None else min_sink
    trim = min_sink["trim"]
    aero = pf.analysis(design.params)(airplane=trim.airplane, op_point=trim.op_point).run_with_stability_derivatives()
    result = asb.get_modes(trim.airplane, trim.op_point, design.mass_props_TOGW, aero, g=hw.g)
    table = []
    for name, mode in result.items():
        re, im = float(mode["eigenvalue_real"]), float(mode["eigenvalue_imag"])
        table.append(
            dict(
                mode=name,
                eigenvalue=complex(re, im),
                damping_ratio=float(mode["damping_ratio"]),
                frequency=abs(im) / (2 * np.pi),
                time_constant=-1 / re if re < 0 else None,
                time_to_double=np.log(2) / re if re > 0 else None,
            )
        )
    return table


def over_speed(params, polar: dict, n_crit: float = 9.0) -> dict:
    """
    The stability at every glide of a speed polar (`performance.speed_polar`): a design held to a static margin at a few
    speeds was unstable between two of them. Each in the wing's shape there, at the polar's angle of attack and elevator,
    about the CG (AeroBuildup).
    speed_margin is the static margin along the trim curve, elevator held, lift equal to weight, the wing free to take its shape at each speed:
    what `Settings.speed_margin_min` holds between the glides. The others hold the shape.

    Returns a dict of arrays over polar["speed"], NaN where the polar is: speed [m/s], static_margin (secants over
    +-`ALPHA_STEP`), short_period_damping, dutch_roll_damping, phugoid_damping (ratios; an overdamped mode's is 1),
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
        aero = method(airplane=airplane, op_point=op_point).run_with_stability_derivatives()
        mode = asb.get_modes(airplane, op_point, mass_props, aero, g=hw.g)
        out["static_margin"][i] = float(-secant["Cma"] / secant["CLa"])
        for name in ("short_period", "dutch_roll", "phugoid"):
            out[f"{name}_damping"][i] = float(mode[name]["damping_ratio"])
        out["roll_eigenvalue"][i] = float(mode["roll_subsidence"]["eigenvalue_real"])
        out["spiral_eigenvalue"][i] = float(mode["spiral"]["eigenvalue_real"])
        out["phugoid_eigenvalue"][i] = float(mode["phugoid"]["eigenvalue_real"])
        out["dutch_roll_eigenvalue"][i] = float(mode["dutch_roll"]["eigenvalue_real"])
        if out["phugoid_eigenvalue"][i] > 0 and np.isnan(out["phugoid_damping"][i]):
            out["pitch_wander"][i] = pitch_wander(method, airplane, op_point)
    return dict(speed=np.array(polar["speed"], dtype=float), **out)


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
