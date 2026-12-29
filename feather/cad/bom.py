"""
The bill of materials of Feather's CAD package: one row per distinct part, from the parts of every module
(`feather.cad.parts` types, mm).

Identical parts merge into one row: same kind, group, material, stock or thickness, size (to 0.1 mm) and mass (to
0.01 g). A part's quantity in the airplane is its `quantity`, twice over if it has a mirrored twin on the left half. Column
`use`: "flown", or "tooling" for the jig, templates, patterns, mold sheets and foam blocks (`package.is_tooling`);
`write_csv`'s totals count the flown rows only (`total_mass(rows, "flown")`).
"""

import csv
from pathlib import Path

import numpy as np

from feather.cad.parts import FlatPart, StockPart

COLUMNS = ("group", "parts", "use", "kind", "material", "stock", "size_mm", "quantity", "mass_each_g", "mass_total_g")


def copies(part) -> int:
    """Of `part` in the whole airplane: its quantity, doubled by a mirrored twin."""
    return part.quantity * (2 if part.mirrored_twin else 1)


def _bbox(points) -> np.ndarray:
    points = np.asarray(points, dtype=float)
    return points.max(axis=0) - points.min(axis=0)


def describe(part) -> tuple[str, str, str]:
    """(kind, stock, size) of a part: what to buy or cut it from, and its size [mm]."""
    if isinstance(part, FlatPart):
        w, h = _bbox(part.outline)
        return "cut", f"{part.thickness:.3g} mm sheet", f"{w:.1f} x {h:.1f}"
    if isinstance(part, StockPart):
        section = " x ".join(f"{s:.3g}" for s in part.section) if len(part.section) == 2 else f"dia {part.section[0]:.3g}"
        return "stock", f"{part.stock} ({section} mm)", f"L {part.length():.1f}"
    bought = part.material == "bought" or part.group in ("bought", "boom")
    kind = "printed" if part.printed else "bought" if bought else "made"
    shape = None if part.shape is None else part.shape.val() if hasattr(part.shape, "val") else part.shape
    size = "" if shape is None else " x ".join(f"{v:.1f}" for v in extent(shape))
    return kind, part.label if bought else "", size


def extent(shape) -> np.ndarray:
    """A shape's size along x, y and z [mm], from its surface (OpenCASCADE's bounding box is loose on splined ones)."""
    return _bbox([v.toTuple() for v in shape.tessellate(0.02)[0]])


def bom_rows(parts) -> list[dict]:
    """
    Rows of the BOM, in the order the parts first appear: group, parts (names merged), use (flown, tooling), kind
    (cut, stock, printed, bought, made), material, stock, size_mm, quantity (in the airplane), mass_each_g and
    mass_total_g.
    """
    from feather.cad.package import is_tooling

    rows = {}
    for part in parts:
        kind, stock, size = describe(part)
        m = part.mass() * 1e3
        use = "tooling" if is_tooling(part) else "flown"
        key = (kind, part.group, use, part.material, stock, size, round(m, 2))
        if key in rows:
            row = rows[key]
            row["names"].append(part.name)
            row["quantity"] += copies(part)
        else:
            rows[key] = dict(group=part.group, names=[part.name], use=use, kind=kind, material=part.material, stock=stock,
                             size_mm=size, quantity=copies(part), mass_each_g=m)
    out = []
    for row in rows.values():
        names = row.pop("names")
        row["parts"] = names[0] if len(names) == 1 else f"{names[0]} .. {names[-1]} ({len(names)})"
        row["mass_total_g"] = row["mass_each_g"] * row["quantity"]
        out.append({k: row[k] for k in COLUMNS})
    return out


def total_mass(rows, use=None) -> float:
    """[g] of the rows of `use` ("flown", "tooling"; None: all)."""
    return float(sum(r["mass_total_g"] for r in rows if use is None or r["use"] == use))


def write_csv(rows, path, totals: dict = None) -> Path:
    """Writes the rows as CSV (masses to 0.001 g), then, with `totals` (`feather.drawings.mass_totals`), rows of
    group TOTAL: the flown rows' sum (as cut), the flown parts as built and the model's all-up mass; returns the path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        for r in rows:
            w.writerow({**r, "mass_each_g": f"{r['mass_each_g']:.3f}", "mass_total_g": f"{r['mass_total_g']:.3f}"})
        total = [] if totals is None else [
            ("flown rows, as cut (the ribs with their jig tabs)", total_mass(rows, "flown")),
            ("flown, as built (the tabs cut off): the CAD mass of masses.txt and README.txt", totals["cad_flown_g"]),
            ("the mass model's all-up mass (glue and ballast included)", totals["model_g"])]
        for what, g in total:
            w.writerow(dict(group="TOTAL", parts=what, use="flown", mass_total_g=f"{g:.3f}"))
    return path
