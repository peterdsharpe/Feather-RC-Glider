"""
Make all the CAD of a Feather design, and its exports to other aerodynamics tools.

    uv sync --extra cad
    uv run python make_cad.py [designs/<name>.json] [out_dir]

A design of the constructions of 2026-12-27 (A, A', H, B', B) gets its whole CAD package, models and drawings, in
build/cad/<name>/ (`feather.cad.package`, which says what is where). An earlier design writes to build/cad/
(git-ignored): the wing half (STEP, STL), its foam-casting molds (STL), the printed parts and the whole airplane,
the V-tail panel's cutting template, and the AVL and XFLR5 files. Defaults to the final design, designs/feather.json.
"""

import sys
from pathlib import Path

import aerosandbox as asb

from feather import design as d

ROOT = Path(__file__).parent
BUILD = ROOT / "build" / "cad"


def exports(params: dict, out_dir: Path = BUILD) -> list:
    """AVL and XFLR5 files of the design, with its mass properties."""
    out_dir.mkdir(parents=True, exist_ok=True)
    design = d.make_design(params)
    airplane = design.airplane
    airplane.xyz_ref = list(design.mass_props_TOGW.xyz_cg)  # Moments about the center of gravity
    paths = [out_dir / "feather.avl", out_dir / "feather.mass", out_dir / "feather_xflr5.xml"]
    for wing in airplane.parts:  # AVL stops if it cannot put an edge between vortices on each rib
        if isinstance(wing, asb.Wing):
            wing.analysis_specific_options[asb.AVL] = dict(spanwise_resolution=90 if len(wing.xsecs) > 10 else 24)
    airplane.export_AVL(paths[0])
    design.mass_props_TOGW.export_AVL_mass_file(paths[1])
    airplane.export_XFLR5_xml(
        paths[2],
        mass_props=design.mass_props_TOGW,
        mainwing=design.wing,
        elevator=design.vtail,
    )
    return paths


def main(argv=None):
    from feather.cad import assembly, molds, tail, wing

    argv = sys.argv[1:] if argv is None else argv
    path = Path(argv[0]) if argv else ROOT / "designs" / "feather.json"
    params = d.load_params(path)
    print(f"Design: {path}")
    if d.is_2026_construction(params):  # The constructions of 2026-12-27: the whole CAD package (feather.cad.package)
        from feather.cad import package

        package.main([str(path), *argv[1:2]])
        return

    for p in wing.export(params).values():
        print(f"Wrote {p}")
    for p in molds.export(molds.make_molds(params)):
        print(f"Wrote {p}")
    assembly.export(params, BUILD)
    print((BUILD / "masses.txt").read_text())
    print(f"Wrote {BUILD / 'feather.step'}, {BUILD / 'parts'}/*.stl and {BUILD / 'masses.txt'}")
    for p in tail.templates(params, BUILD / "templates"):
        print(f"Wrote {p}")
    for p in exports(params):
        print(f"Wrote {p}")


if __name__ == "__main__":
    main()
