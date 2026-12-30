"""
Make the figures of the README from the designs in designs/.

    uv run python make_figures.py

Run optimize.py first (and `optimize.py --trades` for the trade figure). Writes figures/*.png and
figures/drawing.pdf. Takes about 10 minutes.
"""

import copy
import json
import runpy
import sys
from pathlib import Path

import aerosandbox.numpy as np
import aerosandbox.tools.pretty_plots as p
import matplotlib.pyplot as plt

from feather import design as d
from feather import drawing
from feather import geometry as geo
from feather import transition
from feather.analysis import mission, performance, validation

ROOT = Path(__file__).parent
FIGURES = ROOT / "figures"
DESIGNS = ROOT / "designs"


def load_performance(name: str) -> dict:
    return json.loads((DESIGNS / f"{name}.performance.json").read_text())


def mass_budget(params: dict, path: Path) -> None:
    design = d.make_design(params)
    mass_props = copy.copy(design.mass_props)
    if mass_props["ballast"].mass < 1e-6:
        mass_props.pop("ballast")
    names = {
        "wing_core": "Wing core (foam)",
        "wing_spar": "Wing spar",
        "vtail": "V-tail",
        "vtail_mount": "V-tail mount",
        "brick": "Receiver, ESC, servos",
        "pod": "Pod mounts, wires",
        "glue": "Glue, joints and small parts",
    }
    fig, ax = plt.subplots(figsize=(12, 5), subplot_kw=dict(aspect="equal"), dpi=300)
    p.pie(
        values=[v.mass for v in mass_props.values()],
        names=[names.get(k, k.replace("_", " ").capitalize()) for k in mass_props],
        center_text=f"$\\bf{{Mass\\ budget}}$\nTotal: {design.mass_props_TOGW.mass * 1e3:.1f} g",
        label_format=lambda name, value, percentage: f"{name}, {value * 1e3:.2f} g, {percentage:.1f}%",
        startangle=110,
        arm_length=30,
        arm_radius=20,
        y_max_labels=1.1,
    )
    p.show_plot(savefig=path, show=False)


def airfoils(designs: dict, performances: dict, path: Path) -> None:
    """The wing airfoil of each design: its shape (the root's, and a tip airfoil of its own dashed), and the root's polar
    at the design's own Reynolds number."""
    colors = performance.design_colors(list(designs))
    fig, (ax_shape, ax_polar) = plt.subplots(
        2, 1, figsize=(7, 7), gridspec_kw=dict(height_ratios=[1, 2.6])
    )
    for label, params in designs.items():
        airfoil = geo.make_wing_airfoil(params)
        reynolds = performances[label]["reynolds"]
        x, y = airfoil.coordinates.T
        ax_shape.plot(x, y, color=colors[label], linewidth=2 if label != "2023" else 1.5)
        name = f"{label}: {airfoil.max_thickness():.1%} thick, {airfoil.max_camber():.1%} camber"
        if geo.has_tip_airfoil(params):  # A tip airfoil of its own (`geometry.wing_airfoil_at`), dashed
            tip = geo.wing_airfoil_at(params, 1.0)
            ax_shape.plot(*tip.coordinates.T, "--", color=colors[label], linewidth=1.5)
            name = (f"{label}: root {airfoil.max_thickness():.1%} thick, {airfoil.max_camber():.1%} camber; "
                    f"tip (dashed) {tip.max_thickness():.1%}, {tip.max_camber():.1%}")
        ax_shape.annotate(
            name,
            (0.5, airfoil.local_camber(0.5) + airfoil.local_thickness(0.5) / 2),
            xytext=(0, 6 if label == "2023" else 16),
            textcoords="offset points",
            color=colors[label],
            ha="center",
            fontsize=9,
        )
        result, = validation.compare_airfoil(airfoil, reynolds, re_factors=(1.0,), n_crits=(9.0,), xtr_lower=transition.lower_transition(params))
        nf, xf = result["neuralfoil_medium"], result["xfoil"]
        order = np.argsort(nf["alpha"])
        nf = {k: v[order] for k, v in nf.items()}
        ax_polar.plot(nf["CL"], nf["endurance"], "-", color=colors[label])
        ax_polar.plot(xf["CL"], xf["endurance"], ".", color=colors[label], alpha=0.6)
        i = np.nanargmax(nf["endurance"])
        ax_polar.annotate(
            f"{label} (Re {reynolds / 1e3:.0f}k)",
            (nf["CL"][i], nf["endurance"][i]),
            xytext=(0, 8),
            textcoords="offset points",
            color=colors[label],
            ha="center",
            fontsize=9,
        )
    ax_shape.set_aspect("equal")
    ax_shape.axis("off")
    ax_polar.set_ylim(bottom=0)
    ax_polar.set_xlim(0, 1.3)
    plt.sca(ax_polar)
    p.show_plot(
        "Wing airfoils: endurance figure of merit at each design's Reynolds number",
        "Section lift coefficient $c_l$ [-]",
        "$c_l^{1.5} / c_d$ [-]\n(line: NeuralFoil; dots: XFoil)",
        savefig=path,
        show=False,
    )


def trades(path: Path) -> None:
    """
    What a longer wing would buy (each span re-optimized) and what lighter or heavier foam would do to
    the 2026 design as it is, from designs/trades.json.
    """
    data = json.loads((DESIGNS / "trades.json").read_text())
    design_point = {"span": 1.0, "foam_density": d.load_params(DESIGNS / "design_2026.json")["foam_density"]}
    labels = {"span": "Span [m]", "foam_density": "Foam density [kg/m$^3$]"}
    notes = {"span": "each span re-optimized", "foam_density": "the 2026 design as it is"}
    color = performance.PALETTE[0]
    fig, axes = plt.subplots(2, 2, figsize=(9, 6), sharey="row")
    for column, trade in enumerate(["span", "foam_density"]):
        x = np.array([float(k) for k in data[trade]])
        order = np.argsort(x)
        x = x[order]
        sink = np.array([data[trade][k]["sink_rate"] for k in data[trade]])[order]
        mass = np.array([data[trade][k]["mass"] for k in data[trade]])[order] * 1e3
        for row, y in enumerate([sink, mass]):
            ax = axes[row, column]
            ax.plot(x, y, ".-", color=color)
            i = np.argmin(np.abs(x - design_point[trade]))
            ax.plot(x[i], y[i], "o", color=color, markersize=7)
            if row == 0:
                ax.annotate("2026 design", (x[i], y[i]), xytext=(6, 6), textcoords="offset points", color=color, fontsize=9)
                ax.set_title(notes[trade], fontsize=10, color="0.3")
        axes[1, column].set_xlabel(labels[trade])
    axes[0, 0].set_ylabel("Minimum sink rate [m/s]")
    axes[1, 0].set_ylabel("Mass [g]")
    plt.sca(axes[1, 1])
    p.show_plot(
        "What a longer wing would buy, and what lighter or heavier foam would do",
        savefig=path,
        show=False,
    )


def main():
    FIGURES.mkdir(exist_ok=True)
    designs = {year: d.load_params(DESIGNS / f"design_{year}.json") for year in ("2023", "2026")}
    performances = {year: load_performance(f"design_{year}") for year in ("2023", "2026")}

    drawing.make_drawing(
        designs["2026"],
        FIGURES / "drawing.png",
        title="Feather Motor-Glider",
        perf=performances["2026"],
    )
    mass_budget(designs["2026"], FIGURES / "mass_budget.png")
    performance.plot_speed_polar(designs, FIGURES / "speed_polar.png")
    performance.plot_circling(designs, FIGURES / "circling.png")
    airfoils(designs, performances, FIGURES / "airfoils.png")
    mission.plot_mission(mission.analyze_mission(designs["2026"]), FIGURES / "mission.png")
    if (DESIGNS / "trades.json").exists():
        trades(FIGURES / "trades.png")
    sys.argv = ["regression.py", str(DESIGNS / "design_2023.json"), str(DESIGNS / "design_2026.json")]
    runpy.run_path(str(ROOT / "historical_weights" / "regression.py"), run_name="__main__")


if __name__ == "__main__":
    main()
