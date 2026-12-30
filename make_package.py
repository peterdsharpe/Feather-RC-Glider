"""
The design package of one Feather: everything to judge it, build it and check it, in one folder.

    uv run --extra cad --extra explorer python make_package.py <design.json> <out_dir>

`<design>.performance.json` lies beside the design. Writes, to `out_dir` (made new each time; an older package there is
replaced once the new one is complete):

    index.html              the design on one page, which opens offline: open this first
    README.txt              what is in each folder
    bill-of-materials.csv   every part, with what to buy or cut it from
    drawings/               the drawing package: drawings.pdf, and each sheet as a PNG
    cut/                    the balsa mats for the Cricut: SVG, DXF, a picture and a legend of each
    print/                  the airplane's 3D-printed parts (STL, on the bed as printed)
    templates/              hand-cut parts full size (SVG, DXF), and board_plan.pdf, the building board's plan
    jig/                    the building jig's parts, printed/ and others
    hotwire/                each foam core's cuts (constructions with foam only)
    cad/                    assembly.step, parts/ (each flown part), and masses.txt (the CAD's masses against the model's)
    analysis/               the numbers behind the page: the design's own two files, page.json (all that the page draws),
                            tables as CSV, and avl/ (AVL and XFLR5 files)

The CAD and drawings are `feather.cad.package`'s, the analyses `make_explorer.analyze_one`'s, and the page is
explorer/package.html with the design explorer's script and explorer/package.js. `--page-only` writes index.html again
from the analysis/page.json of a package already made, for work on the page itself.
"""

import argparse
import csv
import dataclasses
import functools
import json
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np

import make_explorer as explorer

ROOT = Path(__file__).parent
PRINTED = "print"
# How the 3D view groups the CAD's parts (`feather.cad.parts` groups): its name on the page, color, opacity, and the way
# it moves in the exploded view [m, x aft, y right, z up]
VIEW_GROUPS = {
    "Film": (("film",), "#9db8d6", 0.35, (0, 0, 0.18)),
    "D-box sheets": (("dbox",), "#d9b98a", 1.0, (-0.13, 0, 0.07)),
    "Foam and skins": (("core", "skin"), "#c9d6e6", 1.0, (0, 0, 0.11)),
    "Ribs and riblets": (("rib", "riblet", "rib_cap"), "#c79a5b", 1.0, (0, 0, 0.07)),
    "Spar, leading and trailing edge": (("spar_cap", "web", "brace", "le_strip", "te_strip"), "#3c424b", 1.0, (0, 0, 0.0)),
    "V-tail": (("vtail_panel", "vtail_skin", "hinge"), "#7fae9a", 1.0, (0.09, 0, 0.05)),
    "Boom": (("boom",), "#59616d", 1.0, (0, 0, -0.07)),
    "Printed parts": (("printed",), "#d9763a", 1.0, (0, 0, -0.14)),
    "Motor, battery and electronics": (("bought", "propeller", "wiring", "linkage", "fastening"), "#6f7f95", 1.0, (-0.06, 0, -0.21)),
}


##### The 3D view: the CAD's own parts, as light meshes


def _simplified(points, tolerance: float):
    """A closed polygon [mm] less the points within `tolerance` of the line through those kept (Douglas-Peucker)."""
    points = np.asarray(points, dtype=float)

    def keep(a, b):  # Between a and b, exclusive
        if b - a < 2:
            return []
        chord = points[b] - points[a]
        off = points[a + 1 : b] - points[a]
        length = np.hypot(*chord)
        distance = np.abs(chord[0] * off[:, 1] - chord[1] * off[:, 0]) / length if length > 1e-9 else np.hypot(*off.T)
        i = int(np.argmax(distance))
        if distance[i] <= tolerance:
            return []
        middle = a + 1 + i
        return keep(a, middle) + [middle] + keep(middle, b)

    far = int(np.argmax(np.hypot(*(points - points[0]).T)))
    points = np.vstack([points, points[:1]])
    index = [0, *keep(0, far), far, *keep(far, len(points) - 1)]
    return points[index] if len(index) >= 3 else points[:-1]


def _grid_faces(n: int, m: int, closed: bool = False):
    """Triangles of an n x m grid of points in row order; `closed` joins each row's last point to its first."""
    faces = []
    for i in range(n - 1):
        for j in range(m if closed else m - 1):
            k = (j + 1) % m
            a, b, c, e = i * m + j, i * m + k, (i + 1) * m + k, (i + 1) * m + j
            faces += [(a, b, c), (a, c, e)]
    return np.array(faces, dtype=int)


def part_mesh(params: dict, part) -> list:
    """[(points [mm, airplane's frame], triangles)] of a part, with its mirrored twin: formed sheets from their sections and
    stock from its path, thinned, and the rest tessellated from the CAD's shape."""
    from feather.cad import assembly
    from feather.cad.parts import FlatPart, StockPart

    if isinstance(part, FlatPart) and part.formed is not None:
        rows = [np.asarray(row, dtype=float)[np.unique(np.linspace(0, len(row) - 1, 25).round().astype(int))] for row in part.formed]
        points, faces = np.vstack(rows), _grid_faces(len(rows), len(rows[0]))
    elif isinstance(part, StockPart) and len(part.section) == 2:
        path = np.asarray(part.path, dtype=float)
        some = np.unique(np.linspace(0, len(path) - 1, 25).round().astype(int))
        some = some[np.append(True, np.linalg.norm(np.diff(path[some], axis=0), axis=1) > 1e-6)]  # No point twice
        path = path[some]
        along = np.gradient(path, axis=0)
        along /= np.linalg.norm(along, axis=1, keepdims=True)
        up = np.tile([0.0, 0.0, 1.0], (len(path), 1)) if part.up is None else np.asarray(part.up, dtype=float)[some]
        parallel = np.linalg.norm(np.cross(up, along), axis=1) < 1e-6  # Any normal there, as `assembly.stock_shape`
        up[parallel] = np.where(np.abs(along[parallel, :1]) < 0.9, [[1.0, 0, 0]], [[0, 1.0, 0]])
        up = up - np.sum(up * along, axis=1, keepdims=True) * along
        up /= np.linalg.norm(up, axis=1, keepdims=True)
        side = np.cross(up, along)
        w, h = part.section[0] / 2, part.section[1] / 2
        points = np.stack([path + a * w * side + b * h * up for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))], axis=1).reshape(-1, 3)
        n = len(points)
        faces = np.vstack([_grid_faces(len(path), 4, closed=True), [(0, 1, 2), (0, 2, 3), (n - 4, n - 3, n - 2), (n - 4, n - 2, n - 1)]])
    else:
        if isinstance(part, FlatPart):
            part = dataclasses.replace(part, outline=_simplified(part.outline, 0.05), holes=[_simplified(q, 0.05) for q in part.holes])
        out = []
        for _, shape in assembly.placed(params, part):
            vertices, faces = shape.tessellate(0.15, 0.5)
            out.append((np.array([v.toTuple() for v in vertices]), np.array(faces, dtype=int)))
        return out
    if part.frame == "wing_half":  # As `assembly.placed`: turned about the root's leading edge by the dihedral
        c, s = np.cos(np.radians(params["wing_dihedral"])), np.sin(np.radians(params["wing_dihedral"]))
        points = points @ np.array([[1, 0, 0], [0, c, s], [0, -s, c]])
    return [(points, faces)] + ([(points * [1, -1, 1], faces)] if part.mirrored_twin else [])


def cad_mesh(params: dict, parts: list) -> list:
    """The 3D view's meshes, one per entry of `VIEW_GROUPS` [m], of the flown `parts`."""
    groups = {g: name for name, (members, *_) in VIEW_GROUPS.items() for g in members}
    found = {name: [] for name in VIEW_GROUPS}
    for part in parts:
        found[groups.get(part.group, "Motor, battery and electronics")] += part_mesh(params, part)
    out = []
    for name, meshes in found.items():
        if not meshes:
            continue
        _, color, opacity, explode = VIEW_GROUPS[name]
        start = np.cumsum([0] + [len(p) for p, _ in meshes[:-1]])
        points = np.vstack([p for p, _ in meshes]) / 1e3
        faces = np.vstack([f + k for (_, f), k in zip(meshes, start)])
        out.append(dict(name=name, group=name, color=color, opacity=opacity, flat=True, explode=explode,
                        **{k: points[:, i].round(5).tolist() for i, k in enumerate("xyz")},
                        **{k: faces[:, i].tolist() for i, k in enumerate("ijk")}))
    return out


##### The CAD and the drawings


def make_cad(params: dict, perf: dict, source: str, out: Path, log=print) -> dict:
    """The CAD package (`feather.cad.package`) in the folders of this module's docstring; returns what the page says of
    it: 'sheets' [(file, title)], 'bom', 'totals', 'mesh'."""
    from feather import drawings
    from feather.cad import bom, package

    titles = []
    title_block = drawings.Page.title_block

    def recorded(page, n, total, meta, left=False):  # The sheets' titles, which the package does not return
        titles.append(page.title)
        title_block(page, n, total, meta, left=left)

    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        raw = Path(tmp) / "package"
        drawings.Page.title_block = recorded
        try:
            package.build(params, perf, raw, source=source, log=log)
        finally:
            drawings.Page.title_block = title_block
        (out / "cad").mkdir(parents=True)
        (out / "analysis").mkdir()
        (out / "drawings").mkdir()
        for a, b in {"assembly.step": "cad", "parts": "cad", "masses.txt": "cad", "bom.csv": "bill-of-materials.csv", "printed": PRINTED,
                     "cut": ".", "templates": ".", "jig": ".", "hotwire": ".", "avl": "analysis"}.items():
            if (raw / a).exists():
                shutil.move(raw / a, out / b)
        sheets = sorted((raw / "drawings").glob("*.png"))
        shutil.move(next((raw / "drawings").glob("*.pdf")), out / "drawings" / "drawings.pdf")
        for k, sheet in enumerate(sheets):
            shutil.move(sheet, out / "drawings" / f"sheet_{k + 1:02d}.png")
        about = (raw / "README.txt").read_text().split("What is where:")[0].strip()
    parts, _ = drawings.package_parts(params)
    flown = [p for p in parts if not package.is_tooling(p)]
    return dict(
        sheets=[(f"drawings/sheet_{k + 1:02d}.png", title) for k, title in enumerate(titles)],
        bom=bom.bom_rows(parts), stock=bom.stock_to_buy(params, parts), totals=drawings.mass_totals(params, parts), mesh=cad_mesh(params, flown), about=about,
    )


##### What the page says beyond the analyses


def what_if(params: dict, min_sink: dict) -> list:
    """What the least sink becomes [m/s] if a judged number is wrong: the finished airplane glides at its new speed of least
    sink. [(what, value, sink_rate)], the first the design as modeled."""
    from feather import design as d
    from feather import hardware as hw
    from feather.analysis import performance as pf

    start = {k: min_sink[k] for k in ("speed", "alpha", "gamma")}

    def sink(p=params, mass=None):
        design = d.make_design(p)
        if mass is not None:  # Spread as the airplane's own, the CG kept
            design = dataclasses.replace(design, mass_props_TOGW=design.mass_props_TOGW * (mass / design.mass_props_TOGW.mass))
        return pf.optimum(design, "min_sink", alpha_max=min_sink["alpha_max"], start=start)["sink_rate"]

    out = []
    mass = float(d.make_design(params).mass_props_TOGW.mass)
    for extra in (-3e-3, 5e-3, 10e-3):
        out.append((f"All-up mass {1e3 * extra:+.0f} g", f"{1e3 * (mass + extra):.0f} g", sink(mass=mass + extra)))
    if params["wing_construction"] in ("A", "H"):
        kept = hw.step_drag_coefficient
        try:
            for value, what in ((0.03, "low end of its range"), (0.18, "high end of its range")):
                hw.step_drag_coefficient = value
                out.append((f"Drag of the open bottom's step, {what}", f"{value:g} times the step's depth, instead of {kept:g}", sink()))
        finally:
            hw.step_drag_coefficient = kept
    return out


def limits(params: dict, settings: dict | None = None) -> dict:
    """The requirements' bounds (`feather.design.Settings`, `feather.hardware`) that the page draws and lists: with
    those that the design's optimization changed (`settings`, its <name>.settings.json, if it has one)."""
    from feather import design as d
    from feather import hardware as hw
    from feather import structure
    from feather.drawings import sequence

    s = d.Settings(**(settings or {}))
    return dict(
        LD_min=s.LD_min, static_margin_min=s.static_margin_min, climb_rate_min=s.climb_rate_min, total_ascent_min=s.total_ascent_min,
        turn_bank_angle=s.turn_bank_angle, turn_sideslip_max=s.turn_sideslip_max, boom_twist_max=s.boom_twist_max,
        trim_deflection_max=s.trim_deflection_max, short_period_damping_min=s.short_period_damping_min,
        dutch_roll_damping_min=s.dutch_roll_damping_min, roll_control_min=s.roll_control_min, confidence_min=s.confidence_min,
        design_confidence_min=s.design_confidence_min, ruddervator_travel=hw.ruddervator_travel, n_ultimate=structure.N_ULTIMATE,
        n_limit=structure.N_LIMIT, cg_tolerance=sequence.CG_TOLERANCE, aeroelastic_margin=structure.AEROELASTIC_MARGIN, divergence_speed_ratio=structure.DIVERGENCE_SPEED_RATIO, step_drag_coefficient=hw.step_drag_coefficient,
        lw_pla_density=hw.lw_pla_density, rib_tail_depth_min=hw.rib_tail_depth_min, leading_edge_radius_min=hw.leading_edge_radius_min, smooth_n_crit=explorer.SMOOTH_N_CRIT,
    )


def joint(params: dict) -> dict | None:
    """The root joint's plate and glue (`feather.cad.builtup`), for the wings that have them; both margins with the fitting factor."""
    from feather.cad import builtup

    if not hasattr(builtup, "_brace"):
        return None
    b = {k: float(v) for k, v in builtup._brace(params).items()}
    return dict(b, plate_strength=builtup.BRACE_STRENGTH, bond_strength=builtup.BRACE_BOND_STRENGTH, fitting_factor=builtup.FITTING_FACTOR)


def springs(params: dict, perf: dict) -> dict:
    """The ruddervators' return springs (`feather.cad.tail.return_spring`), and the moments at trim and at full throw out."""
    from feather.cad import tail

    s = tail.return_spring(params, perf)
    moment = s.pop("moment")
    return {k: float(v) for k, v in s.items()} | dict(thou=tail.spring_thou, spring_trim=moment[s["trim"]], spring_full=moment[tail.travel],
                                                      hold=moment[s["trim"]] / tail.horn_hole_arm)


def other_wings(paths: list, note: str = "") -> dict:
    """The designs at `paths` (.json, each with its .performance.json beside it) that the page sets beside one another, in
    their order: one of this design's own construction and the other wings of its round. `note`: what to know of them."""
    rows = []
    for path in map(Path, paths):
        perf = json.loads(path.with_name(f"{path.stem}.performance.json").read_text())
        rows.append(dict(name=path.stem, construction=json.loads(path.read_text())["wing_construction"],
                         **{k: perf[k] for k in ("sink_rate", "turn_sink_rate", "mass", "build_hours")}))
    return dict(designs=rows, note=note)


##### The folder


FOLDERS = {
    "index.html": "the design on one page: open this first",
    "bill-of-materials.csv": "every part, with what to buy or cut it from",
    "drawings": "the drawing package: drawings.pdf, and each sheet as a picture",
    "cut": "balsa mats for the Cricut: SVG, DXF, a picture and a legend of each",
    PRINTED: "3D-printed parts of the airplane (STL, on the bed as printed)",
    "templates": "hand-cut parts full size (SVG, DXF); board_plan.pdf is the building board's plan",
    "jig": "the building jig's parts (printed/: STL)",
    "hotwire": "the foam cores' cuts (CSV)",
    "cad": "assembly.step, parts/ (STEP, each flown part), and masses.txt (the CAD's masses against the model's)",
    "analysis": "the numbers behind the page (JSON, CSV), the design's own two files, and avl/ (AVL and XFLR5)",
}


def _csv(path: Path, columns: dict) -> None:
    """Columns of equal length as CSV; missing values are empty."""
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(columns)
        w.writerows(["" if v is None else v for v in row] for row in zip(*columns.values(), strict=True))


def write_tables(d: dict, out: Path) -> None:
    """The page's main curves and tables as CSV, the units in the columns' names."""
    for key, name in (("polar", "glide_ordinary_air"), ("polar_smooth", "glide_very_smooth_air")):
        q, st = d.get(key), (d.get("stability_over_speed") or {}).get(key)
        if q:
            _csv(out / f"{name}.csv", {
                "speed_m_s": q["speed"], "sink_rate_m_s": q["sink_rate"], "L_over_D": q["LD"], "CL": q["CL"], "alpha_deg": q["alpha"],
                "elevator_deg": q["elevator"], "neuralfoil_confidence": q["confidence"],
                **({k: v for k, v in st.items() if k != "speed"} if st else {}),
            })
    if (d.get("structure") or {}).get("full_elevator"):
        e = d["structure"]["full_elevator"]
        _csv(out / "full_elevator.csv", {"speed_m_s": e["speed"], "load_factor_g": e["load_factor"]})
    if d.get("circling"):
        c = d["circling"]["midday"]
        _csv(out / "turn.csv", {"bank_deg": c["bank_angle"], "speed_m_s": c["speed"], "sink_rate_m_s": c["sink_rate"], "radius_m": c["radius"],
                                "elevator_deg": c["elevator"], "rudder_deg": c["rudder"], "sideslip_deg": c["sideslip"]})
    if d.get("mass"):
        m = d["mass"]["parts"]
        _csv(out / "mass.csv", {"part": [q["name"] for q in m], "mass_g": [1e3 * q["mass"] for q in m],
                                **{f"{a}_mm": [1e3 * q[a] for q in m] for a in "xyz"}})
    if d.get("construction"):
        h, k = d["construction"]["hours"], d["construction"]["members"]
        _csv(out / "hours.csv", {"task": list(h["breakdown"]), "hours": list(h["breakdown"].values()),
                                 "count": [h["counts"][t] for t in h["breakdown"]], "minutes_each": [h["minutes"][t][0] for t in h["breakdown"]]})
        _csv(out / "wing_margins.csv", {"y_m": k["y"], **{name: v if isinstance(v, list) else [v] * len(k["y"]) for name, v in k["margins"].items()}})


def write_page(out: Path) -> Path:
    """index.html, from analysis/page.json and the files of the package."""
    import plotly

    data = json.loads((out / "analysis" / "page.json").read_text())
    files = {folder: sorted(str(p.relative_to(out)) for p in (out / folder).rglob("*") if p.is_file())
             for folder in FOLDERS if (out / folder).is_dir()}
    d = data["designs"][data["order"][0]]
    d["package"]["files"] = files
    d["package"]["folders"] = {k: v for k, v in FOLDERS.items() if (out / k).exists() or k == "index.html"}
    d["package"]["bytes"] = {k: sum(p.stat().st_size for p in (out / k).rglob("*") if p.is_file()) for k in files}
    html = (explorer.SOURCE / "page.html").read_text()  # Its frame, styles and tabs, around the package's own body
    head, rest = html.split("<main>")
    html = head + (explorer.SOURCE / "package.html").read_text() + rest.split("</main>")[1]
    for mark, text in {
        "/*PLOTLY*/": (Path(plotly.__file__).parent / "package_data" / "plotly.min.js").read_text(),
        "/*DATA*/": "window.FEATHER = " + json.dumps(data, allow_nan=False, separators=(",", ":")).replace("</", "<\\/") + ";",
        "/*APP*/": (explorer.SOURCE / "app.js").read_text(),
        "/*PACKAGE*/": (explorer.SOURCE / "package.js").read_text(),
    }.items():
        html = html.replace(mark, text)
    (out / "index.html").write_text(html)
    return out / "index.html"


def make(design: Path, out: Path, others: dict = None, log=functools.partial(print, flush=True)) -> Path:
    """The whole package of the design at `design`, in `out`; `others`: `other_wings`."""
    import plotly  # noqa: F401  (The page's charts, at the end: missing, it fails here, before the long part)

    from feather import design as d
    from feather.cad import package
    from feather.drawings import sequence

    if out.exists() and any(out.iterdir()) and not (out / "analysis" / "page.json").exists():
        raise SystemExit(f"{out} exists and is not a design package: give a new folder")
    t0 = time.time()
    params = d.load_params(design)
    perf_path = design.with_name(f"{design.stem}.performance.json")
    perf = json.loads(perf_path.read_text())
    settings_path = design.with_name(f"{design.stem}.settings.json")
    settings = json.loads(settings_path.read_text()) if settings_path.exists() else {}
    new = out.with_name(out.name + ".partial")
    shutil.rmtree(new, ignore_errors=True)
    new.mkdir(parents=True)

    cad = make_cad(params, perf, str(design), new, log=log)
    log(f"CAD and drawings: {time.time() - t0:.0f} s")
    shutil.copy(design, new / "analysis" / "design.json")
    shutil.copy(perf_path, new / "analysis" / "design.performance.json")
    log(explorer.analyze_one(str(design), new / "analysis"))
    page = new / "analysis" / f"{design.stem}.json"
    data = json.loads(page.read_text())
    min_sink = (data.get("polar") or {}).get("min_sink")
    data.pop("drawing", None)  # The package has the sheets themselves
    about = cad.pop("about")
    data["mesh"] = cad.pop("mesh")
    data["package"] = explorer.jsonable(dict(
        cad, sequence=sequence.build_sequence(params, perf), limits=limits(params, settings), joint=joint(params), springs=springs(params, perf),
        what_if=what_if(params, min_sink) if min_sink else [], commit=package._git("rev-parse", "--short", "HEAD"),
        built=time.strftime("%Y-%m-%d"), others=others,
    ))
    page = new / "analysis" / "page.json"
    page.write_text(json.dumps(dict(order=[data["name"]], designs={data["name"]: data}, trades=None, built=time.strftime("%Y-%m-%d %H:%M")),
                               allow_nan=False, separators=(",", ":")))
    (new / "analysis" / f"{design.stem}.json").unlink()  # All of it is in page.json
    write_tables(data, new / "analysis")
    write_page(new)
    (new / "README.txt").write_text(about + "\n\nWhat is in this folder:\n" + "".join(
        f"  {k + ('/' if (new / k).is_dir() else ''):24s}{v}\n" for k, v in FOLDERS.items() if (new / k).exists()))
    if out.exists():
        shutil.rmtree(out)
    new.rename(out)
    failed = [k for k, v in data["errors"].items() if v]
    log(f"{out / 'index.html'}: {(time.time() - t0) / 60:.1f} min" + (f"; FAILED analyses: {', '.join(failed)}" if failed else ""))
    return out / "index.html"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0].strip())
    parser.add_argument("design", type=Path, help="the design's .json, its .performance.json beside it")
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--page-only", action="store_true", help="only write out_dir/index.html again, from its analysis/page.json")
    parser.add_argument("--others", type=Path, nargs="+", default=[], metavar="DESIGN",
                        help="designs to set beside one another: one of this construction, then the other wings of its round")
    parser.add_argument("--others-note", default="", help="what the page says of them")
    args = parser.parse_args()
    others = other_wings(args.others, args.others_note) if args.others else None
    if args.page_only:
        if others:
            page = args.out_dir / "analysis" / "page.json"
            data = json.loads(page.read_text())
            data["designs"][data["order"][0]]["package"]["others"] = others
            page.write_text(json.dumps(data, allow_nan=False, separators=(",", ":")))
        print(write_page(args.out_dir))
    else:
        make(args.design, args.out_dir, others)
