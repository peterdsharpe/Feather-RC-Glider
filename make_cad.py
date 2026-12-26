"""
Make all the CAD of a Feather design, and its exports to other aerodynamics tools.

    uv sync --extra cad
    uv run python make_cad.py [designs/<name>.json]

Writes to build/cad/ (git-ignored): the wing half (STEP, STL), its foam-casting molds (STL), the
printed parts and the whole airplane, the V-tail panel's cutting template, and the AVL and XFLR5 files.
Defaults to the chosen design.
"""

import sys
from pathlib import Path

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
    if argv:
        path = Path(argv[0])
    else:
        path = ROOT / "designs" / f"{(ROOT / 'designs' / 'chosen.txt').read_text().strip()}.json"
    params = d.load_params(path)
    print(f"Design: {path}")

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
