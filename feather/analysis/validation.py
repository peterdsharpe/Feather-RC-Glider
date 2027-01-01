"""
Checks of the aerodynamic models that the design rests on.

Airfoil: NeuralFoil, the model inside AeroBuildup, against XFoil, on the wing airfoil at the Reynolds
numbers of the flight envelope and in calm (Ncrit 9) and gusty (Ncrit 5) air.

Wing: AeroBuildup, which the optimization uses, against LiftingLine and a vortex lattice with profile
drag, at the trimmed minimum-sink point; and the spanwise lift and stall margin from LiftingLine,
at minimum sink and just below it, to see where the wing stalls first.

Run as `python -m feather.analysis.validation [path/to/design.json]`; the figures and a text report go
to build/validation/.
"""

import sys
from pathlib import Path

import aerosandbox as asb
import aerosandbox.numpy as np
import matplotlib.pyplot as plt
import aerosandbox.tools.pretty_plots as p

from feather import design as d
from feather import geometry as geo
from feather import transition

XFOIL_COMMAND = str(Path("~/.local/bin/xfoil").expanduser())
XFOIL_N_POINTS = 180  # Panels XFoil repanels the airfoil to

# One colour per thing, the same in every figure of this package
COLORS = dict(
    xfoil="black",
    neuralfoil_medium="#1f6fd1",
    neuralfoil_large="#d62728",
    min_sink="#1f6fd1",
    slow="#e8890c",
    limit="#d62728",
    context="gray",
)
OUTPUT_DIR = Path("build") / "validation"


def flight_conditions(params: dict):
    """
    Runs `feather.design.analyze` (about 20 s) and returns (design, performance, conditions).

    `conditions` maps "min_sink" and "slow" (0.9x the min-sink speed; the first of
    `Settings.speed_ratios`) to dicts of the trimmed `velocity` [m/s], `alpha` [deg] and `elevator`
    deflection [deg], all at sea level. The moment reference is the center of gravity.
    """
    dsn, perf = d.analyze(params)
    conditions = dict(
        min_sink=dict(
            velocity=perf["speed"], alpha=perf["alpha"], elevator=perf["elevator"]
        ),
        slow=dict(
            velocity=perf["envelope_speeds"][0],
            alpha=perf["envelope_alphas"][0],
            elevator=perf["envelope_elevators"][0],
        ),
    )
    return dsn, perf, conditions


def trimmed(dsn: d.Design, condition: dict):
    """The airplane with its trim deflection, its CG as reference, and the operating point."""
    mp = dsn.mass_props_TOGW
    airplane = dsn.airplane.with_control_deflections(
        deflections_deg={"Elevator": condition["elevator"]}
    )
    airplane.xyz_ref = [mp.x_cg, mp.y_cg, mp.z_cg]
    op_point = asb.OperatingPoint(
        velocity=condition["velocity"], alpha_deg=condition["alpha"]
    )
    return airplane, op_point


##### Airfoil


def compare_airfoil(
    airfoil: asb.Airfoil,
    reynolds: float,
    re_factors=(0.5, 1.0, 1.5),
    n_crits=(9.0, 5.0),
    alphas=np.arange(-4, 12.01, 0.5),
    xfoil_command: str = XFOIL_COMMAND,
    xtr_lower: float = 1.0,
) -> list:
    """
    Polars of `airfoil` from XFoil and from NeuralFoil ("medium" and "large"), at the Reynolds
    numbers `reynolds * re_factors` and at each Ncrit (9: calm air; 5: gusty air, earlier transition).

    XFoil repanels to `XFOIL_N_POINTS` points, runs up to 150 iterations, and sweeps up from 0 deg and
    down from 0 deg, so that each point starts from a converged neighbour. Its unconverged points are
    dropped, and NeuralFoil runs at the converged angles. Both with the lower side turbulent from `xtr_lower` (x/c) on.

    Returns a list of dicts, one per (Re, Ncrit), each with 'Re', 'n_crit', and 'xfoil',
    'neuralfoil_medium', 'neuralfoil_large', each a dict of arrays 'alpha' [deg], 'CL', 'CD', 'CM'
    (about the quarter chord), 'Top_Xtr' and 'Bot_Xtr' (transition, x/c) and 'endurance' (CL^1.5 / CD). Each NeuralFoil dict also has
    'cd_optimism': (CD_xfoil - CD_neuralfoil) / CD_xfoil, positive where NeuralFoil's drag is lower.
    """
    alphas = np.asarray(alphas, dtype=float)
    up, down = alphas[alphas >= 0], alphas[alphas < 0][::-1]
    results = []
    for factor in re_factors:
        Re = reynolds * factor
        for n_crit in n_crits:
            xf = asb.XFoil(
                airfoil=airfoil.to_airfoil() if hasattr(airfoil, "to_airfoil") else airfoil,
                Re=Re,
                n_crit=n_crit,
                xtr_lower=xtr_lower,
                max_iter=150,
                xfoil_command=xfoil_command,
                xfoil_repanel_n_points=XFOIL_N_POINTS,
                timeout=60,
            )
            polars = [xf.alpha(sweep) for sweep in (up, down) if len(sweep)]
            xfoil = {
                k: np.concatenate([pol["alpha_deg" if k == "alpha" else k] for pol in polars])
                for k in ("alpha", "CL", "CD", "CM", "Top_Xtr", "Bot_Xtr")
            }
            order = np.argsort(xfoil["alpha"])
            xfoil = {k: v[order] for k, v in xfoil.items()}
            xfoil["endurance"] = np.maximum(xfoil["CL"], 0) ** 1.5 / xfoil["CD"]
            result = dict(Re=Re, n_crit=n_crit, xfoil=xfoil)
            for size in ("medium", "large"):
                nf = airfoil.get_aero_from_neuralfoil(
                    alpha_deg=xfoil["alpha"], Re=Re, n_crit=n_crit, xtr_lower=xtr_lower, model_size=size
                )
                nf = dict(
                    alpha=xfoil["alpha"],
                    CL=np.asarray(nf["CL"]),
                    CD=np.asarray(nf["CD"]),
                    CM=np.asarray(nf["CM"]),
                    Top_Xtr=np.asarray(nf["Top_Xtr"]),
                    Bot_Xtr=np.asarray(nf["Bot_Xtr"]),
                    confidence=np.asarray(nf["analysis_confidence"]),
                )
                nf["endurance"] = np.maximum(nf["CL"], 0) ** 1.5 / nf["CD"]
                nf["cd_optimism"] = (xfoil["CD"] - nf["CD"]) / xfoil["CD"]
                result[f"neuralfoil_{size}"] = nf
            results.append(result)
    return results


def summarize_airfoil(results: list, alpha_range=(0.0, 10.0), threshold=0.10) -> list:
    """
    One line per (Re, Ncrit, NeuralFoil size): the maximum of CL^1.5/CD from each model, and the
    angles in `alpha_range` [deg] (the flight envelope) where NeuralFoil's CD is more than
    `threshold` (10%) below XFoil's.
    """
    lines = []
    for r in results:
        xf = r["xfoil"]
        in_range = (xf["alpha"] >= alpha_range[0]) & (xf["alpha"] <= alpha_range[1])
        for size in ("medium", "large"):
            nf = r[f"neuralfoil_{size}"]
            flagged = xf["alpha"][in_range & (nf["cd_optimism"] > threshold)]
            lines.append(
                f"Re {r['Re']:6.0f}  Ncrit {r['n_crit']:.0f}  NF-{size:6s}: "
                f"max CL^1.5/CD {np.max(nf['endurance']):5.1f} vs XFoil "
                f"{np.max(xf['endurance']):5.1f}; CD optimism in {alpha_range} deg: "
                f"median {100 * np.median(nf['cd_optimism'][in_range]):+5.1f}%, max "
                f"{100 * np.max(nf['cd_optimism'][in_range]):+5.1f}%; >{100 * threshold:.0f}% at "
                + (
                    f"{len(flagged)} of {np.sum(in_range)} angles ({flagged.min():.1f} to {flagged.max():.1f} deg)"
                    if len(flagged)
                    else "no angle"
                )
            )
    return lines


def plot_airfoil_validation(results: list, path: Path, show: bool = False):
    """
    Stacked panels of CL, CD, CM and CL^1.5/CD versus alpha, one column per Reynolds number. XFoil
    is black, NeuralFoil medium and large are coloured; Ncrit 9 is solid, Ncrit 5 dashed.
    """
    Res = sorted({r["Re"] for r in results})
    quantities = [
        ("CL", "$C_l$ [-]"),
        ("CD", "$C_d$ [-]"),
        ("CM", "$C_m$ [-]"),
        ("endurance", "$C_l^{1.5}/C_d$ [-]"),
    ]
    fig, ax = plt.subplots(
        len(quantities), len(Res), figsize=(4 * len(Res), 9), sharex=True, sharey="row", squeeze=False
    )
    for j, Re in enumerate(Res):
        for r in [r for r in results if r["Re"] == Re]:
            style = "-" if r["n_crit"] >= 9 else "--"
            for i, (key, _) in enumerate(quantities):
                for model, lw in (
                    ("xfoil", 1.6),
                    ("neuralfoil_medium", 1.2),
                    ("neuralfoil_large", 1.2),
                ):
                    ax[i, j].plot(
                        r[model]["alpha"],
                        r[model][key],
                        style,
                        color=COLORS[model],
                        linewidth=lw,
                        alpha=0.9,
                    )
        ax[0, j].text(0.04, 0.93, f"Re = {Re / 1e3:.0f}k", transform=ax[0, j].transAxes, va="top", fontsize=12)
        ax[-1, j].set_xlabel(r"Angle of attack $\alpha$ [deg]")
    for i, (_, label) in enumerate(quantities):
        ax[i, 0].set_ylabel(label)
    ax[1, 0].set_ylim(bottom=0)
    ax[3, 0].set_ylim(bottom=0)
    # Direct labels, in the first column, instead of a legend
    a = ax[1, -1]
    for k, (model, text) in enumerate(
        (
            ("xfoil", "XFoil"),
            ("neuralfoil_medium", "NeuralFoil medium"),
            ("neuralfoil_large", "NeuralFoil large"),
        )
    ):
        a.text(0.03, 0.93 - 0.11 * k, text, color=COLORS[model], transform=a.transAxes, va="top")
    a.text(0.03, 0.60, "solid: Ncrit 9\ndashed: Ncrit 5", color=COLORS["context"], transform=a.transAxes, va="top")
    fig.suptitle("Wing airfoil: NeuralFoil versus XFoil")
    p.show_plot(
        None,
        savefig=str(path),
        show=show,
        rotate_axis_labels=False,
    )
    plt.close(fig)


##### Wing


def compare_3d(dsn: d.Design, condition: dict) -> dict:
    """
    CL, CD, CDi (induced), L/D and Cm (about the CG) of the whole airplane at `condition` (see
    `flight_conditions`), from AeroBuildup ("medium" NeuralFoil), LiftingLine ("medium") and
    VortexLatticeMethod with profile drag. Coefficients use the wing's area and MAC.
    """
    airplane, op_point = trimmed(dsn, condition)
    analyses = dict(
        AeroBuildup=transition.wing_analysis(dsn.params, model_size="medium")(airplane, op_point),
        LiftingLine=transition.wing_analysis(dsn.params, asb.LiftingLine, model_size="medium")(airplane, op_point),
        VortexLatticeMethod=transition.wing_analysis(dsn.params, asb.VortexLatticeMethod, include_profile_drag=True)(airplane, op_point),
    )
    q_S = op_point.dynamic_pressure() * airplane.s_ref
    out = {}
    for name, analysis in analyses.items():
        aero = analysis.run()
        if "CD_induced" in aero:
            CDi = aero["CD_induced"]
        elif "D_induced" in aero:
            CDi = aero["D_induced"] / q_S
        else:
            CDi = np.nan
        out[name] = dict(
            CL=float(aero["CL"]),
            CD=float(aero["CD"]),
            CDi=float(CDi),
            LD=float(aero["CL"] / aero["CD"]),
            Cm=float(aero["Cm"]),
        )
    return out


def spanwise_loads(dsn: d.Design, condition: dict) -> dict:
    """
    The loads along the right half of the wing from LiftingLine ("medium"), at `condition`, with
    NeuralFoil's section CL_max and the stall margin (CL_max - CL, smoothed over half a chord); see
    `LiftingLine.get_spanwise_loads`. The reference axis is the spar, at params["spar_x_over_c"].
    """
    airplane, op_point = trimmed(dsn, condition)
    ll = transition.wing_analysis(dsn.params, asb.LiftingLine, model_size="medium", spanwise_resolution=8)(airplane, op_point)
    ll.run()
    loads = ll.get_spanwise_loads(
        wing=0, axis_x_over_c=dsn.params["spar_x_over_c"], include_stall_margin=True
    )
    return {
        k: np.asarray(v) if not isinstance(v, list) else v for k, v in loads.items()
    }


def plot_spanwise_loads(loads: dict, dsn: d.Design, path: Path, show: bool = False):
    """
    Stacked panels along the half-span: section CL with NeuralFoil's CL_max, the stall margin, and
    the lift per span, at minimum sink (blue) and at 0.9x that speed (red).
    """
    half_span = dsn.params["span"] / 2
    labels = dict(min_sink="min sink", slow="0.9x min-sink speed")
    fig, ax = plt.subplots(3, 1, figsize=(7, 8), sharex=True)
    for name, l in loads.items():
        y = l["distance_from_root"] / half_span
        c = COLORS[name]
        ax[0].plot(y, l["CL"], color=c)
        ax[0].plot(y, l["CL_max"], ":", color=c, linewidth=1)
        ax[1].plot(y, l["stall_margin"], color=c)
        ax[2].plot(y, l["lift_per_span"], color=c)
        i = int(np.argmin(l["stall_margin"]))
        ax[1].annotate(
            f"{labels[name]}: least {l['stall_margin'][i]:.2f} at {y[i]:.2f}",
            (y[i], l["stall_margin"][i]),
            xytext=(0, -16 if name == "slow" else 8),
            textcoords="offset points",
            color=c,
            ha="center",
            fontsize=9,
        )
        k = int(np.argmin(np.abs(y - 0.5)))
        ax[2].annotate(
            labels[name],
            (y[k], l["lift_per_span"][k]),
            xytext=(6, 6) if name == "min_sink" else (-6, -6),
            textcoords="offset points",
            color=c,
            ha="left" if name == "min_sink" else "right",
            va="bottom" if name == "min_sink" else "top",
        )
    ax[0].text(0.02, 0.1, "solid: section $C_l$; dotted: NeuralFoil $C_{l,max}$", color=COLORS["context"], transform=ax[0].transAxes)
    ax[1].axhline(0, color=COLORS["context"], linewidth=1)
    ax[1].axvline(geo.spar_end(dsn.params), color=COLORS["context"], linewidth=0.8, linestyle="--")
    ax[1].text(geo.spar_end(dsn.params), ax[1].get_ylim()[1], " spar end", color=COLORS["context"], va="top", fontsize=9)
    ax[0].set_ylabel("Section $C_l$ [-]")
    ax[1].set_ylabel("Stall margin $C_{l,max} - C_l$ [-]")
    ax[2].set_ylabel("Lift per span [N/m]")
    ax[2].set_xlabel(r"Spanwise position $\eta = y / (b/2)$ [-]")
    ax[2].set_xlim(0, 1)
    ax[2].set_ylim(bottom=0)
    fig.suptitle("Wing loads from LiftingLine")
    p.show_plot(
        None,
        savefig=str(path),
        show=show,
        rotate_axis_labels=False,
    )
    plt.close(fig)


def main(path: str = "designs/design_2023.json"):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    params = d.load_params(path)
    dsn, perf, conditions = flight_conditions(params)
    report = [f"Design {path}: {1e3 * perf['mass']:.1f} g, min sink {perf['sink_rate']:.3f} m/s at {perf['speed']:.2f} m/s, Re {perf['reynolds']:.0f}"]

    results = compare_airfoil(geo.wing_airfoil_at(params, geo.wing_centroid_eta(params)), perf["reynolds"], xtr_lower=transition.lower_transition(params))  # The mean chord's
    plot_airfoil_validation(results, OUTPUT_DIR / "airfoil_validation.png")
    report += ["", "Airfoil, NeuralFoil versus XFoil:"] + summarize_airfoil(results)

    report += ["", "Whole airplane at min sink:", f"{'':20s}{'CL':>8s}{'CD':>9s}{'CDi':>9s}{'L/D':>7s}{'Cm':>8s}"]
    for name, r in compare_3d(dsn, conditions["min_sink"]).items():
        report.append(f"{name:20s}{r['CL']:8.3f}{r['CD']:9.4f}{r['CDi']:9.4f}{r['LD']:7.2f}{r['Cm']:8.3f}")

    loads = {k: spanwise_loads(dsn, c) for k, c in conditions.items()}
    plot_spanwise_loads(loads, dsn, OUTPUT_DIR / "spanwise_loads.png")
    report += ["", "Stall margin (LiftingLine):"]
    for name, l in loads.items():
        i = int(np.argmin(l["stall_margin"]))
        report.append(
            f"{name:9s} V {conditions[name]['velocity']:.2f} m/s: least margin {l['stall_margin'][i]:.3f} at eta "
            f"{l['distance_from_root'][i] / (params['span'] / 2):.2f} (CL {l['CL'][i]:.2f}, CL_max {l['CL_max'][i]:.2f}, Re {l['Re'][i]:.0f})"
        )
    text = "\n".join(report)
    (OUTPUT_DIR / "validation.txt").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main(*sys.argv[1:])
