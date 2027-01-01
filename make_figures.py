"""
Make the figures of the README, from the final design, designs/feather.json.

    uv run python make_figures.py               # figures/glide.png, mass.png and span.png: about 10 minutes, nearly all for the glides
    uv run python make_figures.py <package>     # And from its design package (make_package.py): figures/feather.jpg, of its 3D view, and one-page.png, its first drawing

span.png draws figures/span_sweep.csv, which says where it comes from. All have a white ground, to be read in GitHub's dark mode too.
"""

import csv
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from feather import design as d
from feather.analysis import performance

ROOT = Path(__file__).parent
FIGURES = ROOT / "figures"
DESIGNS = ROOT / "designs"
BLUE, ORANGE, GRAY, INK = "#0b66a8", "#b34700", "#8a929d", "#1b1e23"
STYLE = {"font.size": 11, "font.family": "sans-serif", "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": GRAY, "axes.labelcolor": INK,
         "xtick.color": INK, "ytick.color": INK, "text.color": INK, "axes.titlesize": 12.5, "axes.titleweight": "bold", "axes.titlelocation": "left",
         "figure.facecolor": "white", "savefig.facecolor": "white", "savefig.dpi": 200, "figure.constrained_layout.use": True}
DRAG_ERROR = 1.2  # Of NeuralFoil on the wing's sections (judged: at these Reynolds numbers its error is not known), as make_package.what_if


def glides() -> dict:
    """The trimmed glides over speed (`performance.speed_polar`): the final design in ordinary and very smooth air, and in ordinary air
    with `DRAG_ERROR`."""
    feather = d.load_params(DESIGNS / "feather.json")
    out = dict(ordinary=performance.speed_polar(feather), smooth=performance.speed_polar(feather, n_crit=11.0))
    with performance.airfoil_error(feather, drag=DRAG_ERROR):
        out["more_drag"] = performance.speed_polar(feather)
    return out


def plot_glides(polars: dict, path: Path) -> None:
    """Sink rate over speed, with the band from ordinary air to `DRAG_ERROR` times the drag."""
    fig, ax = plt.subplots(figsize=(8, 4.6))
    at = {k: (np.asarray(q["speed"], dtype=float), np.asarray(q["sink_rate"], dtype=float)) for k, q in polars.items()}
    at = {k: (v[ok := np.isfinite(s)], s[ok]) for k, (v, s) in at.items()}
    v = np.linspace(max(at[k][0][0] for k in ("ordinary", "more_drag")), 4.75, 200)
    ax.fill_between(v, *(np.interp(v, *at[k]) for k in ("ordinary", "more_drag")), color=BLUE, alpha=0.18, linewidth=0)
    ax.plot(*at["smooth"], "--", color=ORANGE, linewidth=1.8)
    ax.plot(*at["ordinary"], color=BLUE, linewidth=2.4)
    least = polars["ordinary"]["min_sink"]
    ax.plot(least["speed"], least["sink_rate"], "o", color=BLUE)
    ax.annotate(f"least sink {least['sink_rate']:.2f} m/s\nat {least['speed']:.1f} m/s", (least["speed"], least["sink_rate"]), (0, -12), textcoords="offset points", ha="center", va="top", color=BLUE)

    def name(text, key, speed, offset, color, **kwargs):
        ax.annotate(text, (speed, np.interp(speed, *at[key])), offset, textcoords="offset points", color=color, **kwargs)

    name("Feather, ordinary air", "ordinary", 2.75, (0, -8), BLUE, va="top")
    name(f"with {DRAG_ERROR - 1:.0%} more airfoil drag", "more_drag", 4.1, (-8, 4), BLUE, ha="right", alpha=0.75)
    name("very smooth air", "smooth", 2.12, (-6, 22), ORANGE, ha="left")
    ax.set(xlim=(1.9, 4.75), ylim=(0, 0.95), xlabel="Airspeed [m/s]", ylabel="Sink rate [m/s]", title="Straight glides, trimmed, motor off (computed)")
    fig.savefig(path)
    plt.close(fig)


def mass_groups(design: d.Design) -> dict:
    """{group: {part: mass [g]}} of every mass of the design."""
    left = {k: 1e3 * float(v.mass) for k, v in design.mass_props.items() if float(v.mass) > 1e-5}
    groups = {
        "Wing": dict(wing_dbox="D-box", wing_spar_caps="spar caps", wing_covering="film", wing_trailing_edge="trailing edge", wing_leading_edge="leading edge",
                     wing_riblets="riblets", wing_rib_caps="rib caps", wing_ribs="ribs", wing_web="web"),
        "Motor and propeller": dict(motor="motor", propeller="folding propeller", motor_bolts="bolts"),
        "V-tail": dict(vtail="panels", linkages="linkage", vtail_mount="mount"),
        "Pod": dict(pod="mounts, wires", pod_shell="shell"),
        "Battery": dict(battery="1S cell"),
        "Boom": dict(boom="carbon tube"),
        "Receiver, ESC, servos": dict(brick="one board"),
        "Glue, joints, small parts": dict(glue="allowance"),
    }
    out = {group: {label: left.pop(key) for key, label in parts.items()} for group, parts in groups.items()}
    assert not left, f"masses in no group: {left}"
    return dict(sorted(out.items(), key=lambda q: -sum(q[1].values())))


def plot_mass(design: d.Design, path: Path) -> None:
    groups = mass_groups(design)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for y, (group, parts) in enumerate(groups.items()):
        x = 0.0
        for k, (part, mass) in enumerate(parts.items()):
            ax.barh(y, mass, left=x, height=0.68, color=BLUE, alpha=0.62 if k % 2 else 0.9, linewidth=0)
            if mass > 0.17 * len(part) + 0.2:  # Room for its name, in g of the axis
                ax.text(x + mass / 2, y, part, ha="center", va="center", color="white", fontsize=9)
            x += mass
        ax.text(x + 0.2, y, f"{x:.1f} g", va="center")
    ax.set_yticks(range(len(groups)), groups)
    ax.invert_yaxis()
    ax.tick_params(axis="y", length=0)
    ax.set(xlabel="Mass [g]", title=f"Where the {1e3 * float(design.mass_props_TOGW.mass):.0f} g are")
    fig.savefig(path)
    plt.close(fig)


def plot_span(path: Path) -> None:
    """The designs of figures/span_sweep.csv: what a longer span gains in a straight glide, it loses in the turn."""
    with open(FIGURES / "span_sweep.csv") as f:
        rows = list(csv.DictReader(line for line in f if not line.startswith("#")))
    span, straight, turn = (np.array([float(q[k]) for q in rows]) for k in ("span_m", "mean_straight_sink_m_s", "turn_sink_m_s"))
    chosen = json.loads((DESIGNS / "feather.performance.json").read_text())["span"]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.axvline(chosen, color=GRAY, linewidth=1, linestyle=":")
    ax.text(chosen, 0.279, f" final design: {chosen:.2f} m", color="#4a515c", va="top")
    for y, color, text in ((turn, ORANGE, "in a 25° turn"), ((straight + turn) / 2, INK, "the two,\nhalf and half"), (straight, BLUE, "in straight glides\n(mean over speed)")):
        ax.plot(span, y, "o-", color=color, linewidth=2)
        ax.annotate(text, (span[-1], y[-1]), (9, 0), textcoords="offset points", color=color, va="center")
    ax.set_xticks([1.35, 1.4, 1.45, 1.5, 1.55])
    ax.set(xlim=(1.33, 1.65), ylim=(0.19, 0.28), xlabel="Span along the wing [m], each design optimized for it", ylabel="Sink rate [m/s]",
           title="A longer span gains straight ahead what it loses in the turn")
    fig.savefig(path)
    plt.close(fig)


def plot_airplane(package: Path, path: Path) -> None:
    """The airplane, from its package's 3D view (make_renders.py), cropped to it and the near part of its shadow."""
    import io

    from PIL import Image, ImageChops

    import make_renders

    page = json.loads((package / "analysis" / "page.json").read_text())
    mesh = page["designs"][page["order"][0]]["mesh"]
    picture = Image.open(io.BytesIO(make_renders.render(mesh, dict(hero=dict(make_renders.VIEWS["hero"], background=make_renders.LIGHT)))["hero"])).convert("RGB")
    box = ImageChops.difference(picture, Image.new("RGB", picture.size, "white")).point(lambda v: 255 * (v > 50)).getbbox()
    picture = picture.crop((max(box[0] - 30, 0), max(box[1] - 30, 0), min(box[2] + 30, picture.width), min(box[3] + 10, picture.height)))
    picture.resize((1600, round(1600 * picture.height / picture.width)), Image.LANCZOS).save(path, quality=88)


def one_page(package: Path, path: Path) -> None:
    """The package's first drawing, the airplane on one page, in the few grays that it has."""
    from PIL import Image

    sheet = Image.open(package / "drawings" / "sheet_01.png").convert("RGBA")
    Image.alpha_composite(Image.new("RGBA", sheet.size, "white"), sheet).convert("L").quantize(16).save(path, optimize=True)


def main(package: Path | None = None) -> None:
    FIGURES.mkdir(exist_ok=True)
    with plt.rc_context(STYLE):
        plot_mass(d.make_design(d.load_params(DESIGNS / "feather.json")), FIGURES / "mass.png")
        plot_span(FIGURES / "span.png")
        plot_glides(glides(), FIGURES / "glide.png")
    if package:
        plot_airplane(package, FIGURES / "feather.jpg")
        one_page(package, FIGURES / "one-page.png")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:2]))
