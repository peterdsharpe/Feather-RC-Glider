"""
Wing mass versus span of 28 RC gliders, and a power-law fit to it.

Run from anywhere: `uv run python historical_weights/regression.py [design.json ...]`. Prints the fit
and saves build/historical_wing_weights.png, with the wing of each given Feather design (default:
the final one) marked.
"""

import sys
from pathlib import Path

import aerosandbox as asb
import aerosandbox.numpy as np
import aerosandbox.tools.pretty_plots  # noqa: F401  (house style)
import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

from feather import design as d  # noqa: E402
from feather import hardware as hw  # noqa: E402

df = pd.read_excel(HERE / "data.xlsx", skiprows=2)  # All masses in grams
span = df["Span"].values  # [m]
mass_wing = df["Wing"].values / 1e3  # [kg]

fit = asb.FittedModel(
    model=lambda x, p: p["c"] * x ** p["s"],
    x_data=span,
    y_data=mass_wing,
    parameter_guesses={"c": 1, "s": 1},
    put_residuals_in_logspace=True,
)


def feather_wing_mass(params: dict) -> float:
    """The mass of the wing of a Feather design: its parts, with their expected growth (glue, joint and
    tips) [kg]."""
    mass_props = d.make_design(params).mass_props
    construction = params["wing_construction"]
    parts = sum(v.mass for k, v in mass_props.items() if k.startswith("wing_"))
    return parts * (1 + hw.wing_glue_fraction[construction]) + hw.wing_joint_mass[construction]


if __name__ == "__main__":
    print(
        f"Wing mass = {fit.parameters['c']:.4f} kg * (span / 1 m) ^ {fit.parameters['s']:.3f}"
        f"  (at 1 m: {fit(1.0) * 1e3:.1f} g)"
    )

    designs = sys.argv[1:] or [str(ROOT / "designs" / "feather_A.json")]

    fig, ax = plt.subplots(figsize=(6, 4.5))
    plt.loglog(span, mass_wing * 1e3, ".", color="gray", alpha=0.6, markersize=8)
    for name, x, y in zip(df["Name"], span, mass_wing * 1e3):
        offset = {"Apogee 40": (-75, 18), "Allegro": (8, -3), "Supra AVA Pro": (-30, -22)}.get(name)
        if offset is not None:
            plt.annotate(
                name, (x, y), xytext=offset, textcoords="offset points", fontsize=8, color="gray",
                arrowprops=dict(arrowstyle="-", color="gray", linewidth=0.5) if name == "Apogee 40" else None,
            )
    x_fit = np.geomspace(0.7, 4, 100)
    plt.loglog(x_fit, fit(x_fit) * 1e3, "-", color="gray", linewidth=1)
    plt.annotate(
        f"Fit: {fit.parameters['c'] * 1e3:.0f} g $\\times$ (span / 1 m)$^{{{fit.parameters['s']:.2f}}}$",
        (1.4, fit(1.4) * 1e3),
        xytext=(10, -45),
        textcoords="offset points",
        fontsize=9,
        color="gray",
        ha="left",
    )
    ratios = []
    for path in designs:
        params = d.load_params(path)
        m = feather_wing_mass(params)
        ratios.append(m / fit(params["span"]))
        plt.loglog(params["span"], m * 1e3, "o", color="C0", markersize=8)
        plt.annotate(
            f"Feather ({Path(path).stem}): {m * 1e3:.0f} g",
            (params["span"], m * 1e3),
            xytext=(8, -4),
            textcoords="offset points",
            fontsize=9,
            color="C0",
        )
    for axis in [ax.xaxis, ax.yaxis]:
        axis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}"))
        axis.set_minor_formatter(plt.NullFormatter())
    ax.set_xticks([0.7, 1, 2, 3, 4])
    ax.set_yticks([20, 50, 100, 200, 500, 1000])
    plt.title(f"Feather's wing weighs {ratios[-1]:.0%} of the trend for its span")
    plt.xlabel("Span [m]")
    plt.ylabel("Wing mass [g]")
    plt.tight_layout()
    (ROOT / "build").mkdir(exist_ok=True)
    plt.savefig(ROOT / "build" / "historical_wing_weights.png", dpi=200)
