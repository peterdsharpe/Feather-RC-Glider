"""
The CAD package of one design: every component as a model, and a drawing package to review. Peter (2026-12-28):
"a complete, detailed, dimensionally-exact cad package of all components, both in model form and in a drawing
package I can review", for every variant compared.

    uv run --no-sync python make_cad.py designs/<name>.json [out_dir] [--weak]

(`--weak`: even if the root joint or the wing's mount is too weak, for a study)

writes, to out_dir (by default build/cad/<name>/):

    README.txt              what is where, and the checks' results
    assembly.step           the airplane: every flown part placed (both halves, the dihedral), named, colored by group
    parts/<group>/<p>.step  each flown part, the right half's as it sits in the airplane
    printed/<p>.stl         the airplane's printed parts, on the bed as printed
    jig/printed/<p>.stl     the building jig's printed parts, both halves' (`jig.bed_shapes`); jig/*.step the rest
    cut/                    the Cricut mats of balsa, nested with the grain along the sheets: SVG (for Cricut Design
                            Space), DXF, a PNG and a legend of each, and summary.txt
    templates/              hand-cut parts full size (films, cloth, Mylar mold sheets, hot-wire templates: SVG, DXF)
                            and board_plan.pdf, the building board's plan tiled on letter
    hotwire/                each foam panel's cuts: synchronized root and tip coordinates (CSV), for H, B' and B
    drawings/<name>.pdf     the drawing package, and a PNG of each sheet
    bom.csv                 the bill of materials
    masses.txt              CAD masses against the mass model's
    avl/                    AVL and XFLR5 files of the airplane

The parts come from `feather.cad.builtup` (ribbed structure, every spar), `cores` and `hotwire` (foam), `jig`
(tooling), `pod` and `tail` (fuselage and tail), collected by `feather.drawings.package_parts`; each part is in mm,
from the functions that size it in the model.
"""

import json
import sys
import time
from pathlib import Path

import cadquery as cq

from feather import design as d
from feather import drawings
from feather.cad import assembly, bom, hotwire, jig, nesting
from feather.cad.parts import FlatPart, SolidPart

FOAM = ("H", "B'", "B")
# Groups that are tooling or patterns, not flown: the jig's ("jig_..."), the hot-wire templates, the cloth patterns,
# the Mylar mold sheets and the foam blocks (`feather.cad.cores`)
TOOLING_GROUPS = ("template", "skin_pattern", "mold_sheet", "foam_block")


def is_tooling(part) -> bool:
    """Whether a part is tooling or a pattern, not part of the airplane."""
    return part.group.startswith("jig_") or part.group in TOOLING_GROUPS


def _export(shape, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    cq.exporters.export(cq.Workplane().add(shape), str(path), opt=dict(write_pcurves=False) if path.suffix == ".step" else None)
    return path


def weak_parts(params: dict, perf: dict) -> list:
    """Each part of the root joint and of the wing's mount whose margin is under the least asked of it, in words: what stops a package."""
    from feather.cad import builtup, pod, wing_mount

    out = [f"the root joint: {part}, margin {m:.2f}, at least {least:g} is asked" for part, m, least in builtup.weak_joint(params)]
    if not pod.has_spar_tube(params):
        out += [f"the wing's mount: {r['part']} ({r['case']}), margin {r['margin']:.2f}, at least 1 is asked" for r in wing_mount.margins(params, float(perf.get("dive_speed", 10.0))) if r["margin"] < 1]
    return out


def build(params: dict, perf: dict, out_dir, source: str = "<params>", log=print, weak: bool = False, hands_off: dict | None = None) -> dict:
    """Writes the design's package to `out_dir` (see the module's docstring); returns {what: [paths]}. ValueError, before anything is written, if a part of the
    root joint or the wing's mount is too weak (`weak_parts`), unless `weak`, for a study that is not to be built from. `hands_off`: as `drawings.make_package`."""
    if (failing := weak_parts(params, perf)) and not weak:
        raise ValueError("Too weak to build, so no package: " + "; ".join(failing) + ". For a study only: weak=True, or --weak")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    name = Path(source).stem if source != "<params>" else out.name
    t0 = time.time()
    parts, standin = drawings.package_parts(params)
    if standin:
        raise RuntimeError("Some parts came from the drawings' stand-ins: a CAD lane's module is missing")
    flown = [p for p in parts if not is_tooling(p)]
    tools = [p for p in parts if is_tooling(p)]
    written = {}
    log(f"  {name}: {len(flown)} flown parts, {len(tools)} tooling and patterns ({time.time() - t0:.0f} s)")

    written["assembly"] = [assembly.write_step(assembly.make_assembly(params, flown), out / "assembly.step")]
    log(f"  {name}: assembly.step ({time.time() - t0:.0f} s)")
    written["parts"] = []
    for p in flown:
        shapes = assembly.placed(params, p) or [(p.name, assembly.part_shape(p))]
        written["parts"].append(_export(shapes[0][1], out / "parts" / p.group / f"{p.name}.step"))
    written["printed"] = assembly.write_stls(flown, out / "printed")
    written["jig"] = []
    for p in tools:
        if isinstance(p, SolidPart) and p.printed:
            for bed_name, shape in jig.bed_shapes(p).items():
                written["jig"].append(_export(shape, out / "jig" / "printed" / f"{bed_name}.stl"))
        elif isinstance(p, SolidPart):
            written["jig"].append(_export(assembly.part_shape(p), out / "jig" / f"{p.name}.step"))
    log(f"  {name}: parts, printed and jig files ({time.time() - t0:.0f} s)")

    flat = [p for p in parts if isinstance(p, FlatPart)]
    mats = nesting.nest(bom.with_spare_ribs(flat))
    written["cut"] = []
    (out / "cut").mkdir(parents=True, exist_ok=True)
    (out / "templates").mkdir(parents=True, exist_ok=True)
    for m in mats:
        written["cut"] += [nesting.write_svg(m, out / "cut" / f"{m.name}.svg"), nesting.write_dxf(m, out / "cut" / f"{m.name}.dxf"),
                           nesting.render_png(m, out / "cut" / f"{m.name}.png")]
        (out / "cut" / f"{m.name}.txt").write_text(nesting.legend(m) + "\n")
    problems = nesting.check(mats)
    (out / "cut" / "summary.txt").write_text(nesting.summary(mats, params) + "\n"
                                              + "".join(f"PROBLEM: {q}\n" for q in problems))
    written["templates"] = []
    for m in nesting.pattern_sheets(flat):
        written["templates"] += [nesting.write_svg(m, out / "templates" / f"{m.name}.svg"),
                                 nesting.write_dxf(m, out / "templates" / f"{m.name}.dxf")]
    if params["wing_construction"] not in ("B'", "B"):  # The ribbed wings' building board
        tiles = jig.write_board_plan(params, out / "templates" / "board_plan.pdf", name)  # Its pages: (half, row, column)
        written["templates"].append(out / "templates" / "board_plan.pdf")
        log(f"  {name}: board plan, {len(tiles)} letter pages")
    written["hotwire"] = hotwire.write_cuts(params, out / "hotwire") if params["wing_construction"] in FOAM else []
    log(f"  {name}: {len(mats)} mats, patterns, hot-wire cuts ({time.time() - t0:.0f} s)")

    written["drawings"] = drawings.make_package(params, perf, parts, out / "drawings" / name, source=source, hands_off=hands_off)
    log(f"  {name}: drawings, {len(written['drawings']) - 1} sheets ({time.time() - t0:.0f} s)")
    rows = bom.bom_rows(parts)
    totals = drawings.mass_totals(params, parts)
    written["bom"] = [bom.write_csv(rows, out / "bom.csv", totals, bom.spares(params, parts) + bom.stock_to_buy(params, parts) + bom.consumables(params) + bom.tools(params))]
    (out / "masses.txt").write_text(drawings.mass_report(params, parts) + "\n")
    written["masses"] = [out / "masses.txt"]
    written["avl"] = _aero_exports(params, out / "avl")
    _readme(out, name, source, params, totals, flown, tools, mats, problems, written)
    log(f"  {name}: done in {time.time() - t0:.0f} s")
    return written


def _aero_exports(params: dict, out_dir: Path) -> list:
    """AVL and XFLR5 files (`make_cad.exports`)."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    import make_cad

    return make_cad.exports(params, out_dir)


def _readme(out, name, source, params, totals, flown, tools, mats, problems, written) -> None:
    lines = [
        f"{drawings.drawing.plain_name(params)}",
        f"CAD package {name}",
        f"Wing: {drawings.CONSTRUCTION.get(params['wing_construction'], params['wing_construction'])}; "
        f"generated {time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime())} from {Path(source).name} at git {drawings.git_commit()}.",
        "Units: mm. Frames: the airplane's (x aft, y right, z up, origin at the wing root's leading edge); a wing half's",
        "parts in parts/ sit on the right half, with the dihedral; the left half is their mirror image.",
        "",
        f"Parts: {len(flown)} flown ({sum(bom.copies(p) for p in flown)} pieces with the left half's), "
        f"{len(tools)} tooling and patterns. CAD mass of the flown parts as built {totals['cad_flown_g']:.2f} g; the mass "
        f"model's all-up mass {totals['model_g']:.2f} g (it adds glue that has no part: see masses.txt; with it the CAD's all-up "
        f"mass is {totals.get('cad_all_up_g', float('nan')):.2f} g).",
        f"Cricut mats: {len(mats)}" + (f"; nesting PROBLEMS: {len(problems)} (cut/summary.txt)" if problems else "; nesting checked, no overlaps"),
        "",
        "What is where:",
    ]
    for key, paths in written.items():  # Each folder's files counted on disk
        for folder in sorted({Path(p).relative_to(out).parts[0] for p in paths}):
            n = sum(f.is_file() for f in (out / folder).rglob("*")) if (out / folder).is_dir() else int((out / folder).is_file())
            lines.append(f"  {key:10s} {n:4d} files in {folder}{'/' if (out / folder).is_dir() else ''}")
    lines += ["", "See drawings/ for the drawing package (its Notes sheet lists every judged number)."]
    (out / "README.txt").write_text("\n".join(lines) + "\n")


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if weak := "--weak" in argv:
        argv.remove("--weak")
    src = Path(argv[0])
    params = d.load_params(src)
    perf_path = src.with_name(src.stem + ".performance.json")
    perf = json.loads(perf_path.read_text()) if perf_path.exists() else d.analyze(params)[1]
    out = Path(argv[1]) if len(argv) > 1 else Path("build/cad") / src.stem
    build(params, perf, out, source=str(src), weak=weak)
    print((out / "README.txt").read_text())


if __name__ == "__main__":
    main()
