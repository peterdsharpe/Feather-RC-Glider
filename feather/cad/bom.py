"""
The bill of materials of Feather's CAD package: one row per distinct part, from the parts of every module
(`feather.cad.parts` types, mm).

Identical parts merge into one row: same kind, group, material, stock or thickness, size (to 0.1 mm) and mass (to
0.01 g). A part's quantity in the airplane is its `quantity`, twice over if it has a mirrored twin on the left half. Column
`use`: "flown", or "tooling" for the jig, templates, patterns, mold sheets and foam blocks (`package.is_tooling`);
`write_csv`'s totals count the flown rows only (`total_mass(rows, "flown")`). What is used up (`consumables`) has rows of its own.
"""

import csv
from pathlib import Path

import numpy as np

from feather import hardware as hw
from feather.cad.parts import FlatPart, StockPart

COLUMNS = ("group", "parts", "use", "kind", "material", "stock", "size_mm", "quantity", "mass_each_g", "mass_total_g")


def copies(part) -> int:
    """Of `part` in the whole airplane: its quantity, doubled by a mirrored twin."""
    return part.quantity * (2 if part.mirrored_twin else 1)


def _bbox(points) -> np.ndarray:
    points = np.asarray(points, dtype=float)
    return points.max(axis=0) - points.min(axis=0)


def cloth(material, full=False) -> str | None:
    """What to buy for a skin of this material (`hardware.skin_cloths`; `full`: all of it), or None."""
    if material not in hw.skin_cloths:
        return None
    dry, name, more = hw.skin_cloths[material]
    return f"{dry * 1e3:.0f} g/m^2 {name}" + (f" ({more})" if full else "")


def end_heights(part) -> tuple[float, float]:
    """A web piece's height at its inner and its outer end [mm], across its length (its outline's box is higher, where the
    piece rises along the span)."""
    uv = np.asarray(part.outline, dtype=float)
    p, q = uv, np.roll(uv, -1, axis=0)

    def at(u):
        k = (p[:, 0] <= u) != (q[:, 0] <= u)
        v = p[k, 1] + (u - p[k, 0]) / (q[k, 0] - p[k, 0]) * (q[k, 1] - p[k, 1])
        return float(np.ptp(v))

    return at(uv[:, 0].min() + 0.01), at(uv[:, 0].max() - 0.01)


def consumables(params) -> list[dict]:
    """Rows of the BOM (`COLUMNS`, no masses: what dries or stays of them is in the model's glue, but for the D-box's
    sealer) for what is used up: glues, tapes, abrasives and the layups' film."""
    from feather.cad import builtup

    kind = params["wing_construction"]
    built_up, ribbed = kind in ("A", "A'"), kind in ("A", "A'", "H")
    skin = hw.vtail_skins.get(params.get("vtail_skin"))
    out = [("thin CA", "caps to web and ribs, rib caps, springs, the boom's ends", "one 10 g bottle"),
           ("slow epoxy, 30 min or more", "dihedral brace and root ribs, trailing edge's splices, boom, collars, shell, hub", "2 x 15 g")]
    if built_up:
        out += [("aliphatic wood glue", "D-box sheets and balsa joints", "about 10 g"),
                ("clear nitrate dope and its thinner, 1:1", f"seals the bare D-box: {builtup.sealer_mass(params) * 1e3:.1f} g stays on",
                 "50 ml"),
                ("packing tape, 50 mm", "on the cradles' tops: glue lets go", "3 m")]
    if ribbed:
        out += [("heat-activated film adhesive (brush-on)", "the film's frame" + (" and every bottom rib cap" if kind == "A'" else ""), "30 ml"),
                ("low-tack tape, 12 mm", "holds sheets, plan and jig", "one roll")]
    if skin is not None or not built_up:
        out.append(("laminating epoxy, thin, slow", "the skins' layups: no more than 0.8 g to each g of cloth", "30 g mixed"))
        out.append(("Mylar release sheet, 0.1-0.2 mm", "under and over the layups; wiped with release wax", "0.5 m^2"))
    out += [("double-sided transfer tape, 0.1 mm", "brick on its tray (foam tape would lift it into the shell)", "30 x 20 mm"),
            ("thin release film, 0.01 mm", "one wrap round the dummy brace; no wax near the joint", "50 x 50 mm") if ribbed else
            ("release wax", "the mold sheets", "a little"),
            ("clear tape, 12 mm", "shell's top and battery hatch, renewed each time they are opened", "one roll"),
            ("abrasive paper, 120 and 240", "bonds abraded; bevels; the brace's edges (wear a mask: carbon dust)", "2 sheets each")]
    return [dict(zip(COLUMNS, ("consumable", item, "used up", "bought", "", use, amount, "as needed", "", ""))) for item, use, amount in out]


def tools(params) -> list[dict]:
    """Rows of the BOM (`COLUMNS`, no masses) for the tools that the build sequence names and the package does not make."""
    ribbed, built_up = params["wing_construction"] in ("A", "A'", "H"), params["wing_construction"] in ("A", "A'")
    half = params["span"] / 2 * 1e3
    out = [("flat board, 0.2 mm true", "the wing half's jig stands on it; another for the joining", f"{half + 100:.0f} x 350 mm"),
           ("printer, 0.4 mm nozzle", "the jig, the pod, the mounts, the horns", "bed 220 x 220 mm"),
           ("carbon cutting: razor saw or diamond disk", "strips, rib caps, 3 mm plate, the boom (wear a mask; wet it)", "one"),
           ("flat needle files and a sanding block", "the brace's edges, the strips' mitres, scarfs", "a set"),
           ("scales, 0.01 g", "each part against the bill; resin; the CG", "two"),
           ("straightedge, square, calipers", "straightness, the web, stock as bought", "one each"),
           ("M2 countersunk driver, 1.5 and 1.6 mm drills", "motor, propeller hub", "one each")]
    if built_up:
        out[1:1] = [("Cricut Maker with its knife blade", "the balsa (cut/)", "mat 12 x 24 in"),
                    ("sandbags, 0.5 kg, long and thin", "press the D-box into its cradle, end to end", f"{half / 100:.0f}")]
    if ribbed:
        out += [("covering iron and its thermometer", "tacks and shrinks the film", "one"),
                ("foam blocks, clothes-pegs, a 20 mm strap", "the joined wing's rests; the root ribs; the proof load", "4, 4, 1")]
    return [dict(zip(COLUMNS, ("tool", item, "kept", "bought", "", use, amount, "", "", ""))) for item, use, amount in out]


def describe(part) -> tuple[str, str, str]:
    """(kind, stock, size) of a part: what to buy or cut it from, and its size [mm]."""
    if isinstance(part, FlatPart):
        w, h = _bbox(part.outline)
        if cloth(part.material):
            return "cut", f"{cloth(part.material)}, {part.thickness:.3g} mm cured", f"{w:.1f} x {h:.1f}"
        if part.group == "web":
            a, b = end_heights(part)
            return "cut", f"{part.thickness:.3g} mm sheet", f"{w:.1f} x {a:.2f}-{b:.2f}"
        return "cut", f"{part.thickness:.3g} mm sheet", f"{w:.1f} x {h:.1f}"
    if isinstance(part, StockPart):
        section = " x ".join(f"{s:.3g}" for s in part.section) if len(part.section) == 2 else f"dia {part.section[0]:.3g}"
        return "stock", f"{part.stock} ({section} mm)", f"L {part.length():.1f}"
    bought = part.material == "bought" or part.group in ("bought", "boom")
    kind = "printed" if part.printed else "bought" if bought else "made"
    shape = None if part.shape is None else part.shape.val() if hasattr(part.shape, "val") else part.shape
    size = "" if shape is None else " x ".join(f"{v:.1f}" for v in extent(shape))
    stock = part.label if bought else cloth(part.material) or ""
    if part.printed and part.group == "propeller":
        stock = part.label
    if part.group == "printed":
        stock = f"{part.material} {'foamed ' if part.material == 'LW-PLA' else ''}at {part.density / 1e3:.2f} g/cm^3 (settings: notes)"
    return kind, stock, size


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
            row["mass_total_g"] += m * copies(part)  # (Parts of one row weigh the same to 0.01 g)
        else:
            rows[key] = dict(group=part.group, names=[part.name], use=use, kind=kind, material=part.material, stock=stock,
                             size_mm=size, quantity=copies(part), mass_each_g=m, mass_total_g=m * copies(part))
    out = []
    for row in rows.values():
        names = row.pop("names")
        row["parts"] = names[0] if len(names) == 1 else f"{names[0]} .. {names[-1]} ({len(names)})"
        row["mass_each_g"] = row["mass_total_g"] / row["quantity"]
        out.append({k: row[k] for k in COLUMNS})
    return out


def total_mass(rows, use=None) -> float:
    """[g] of the rows of `use` ("flown", "tooling"; None: all)."""
    return float(sum(r["mass_total_g"] for r in rows if use is None or r["use"] == use))


def write_csv(rows, path, totals: dict = None, used_up=()) -> Path:
    """Writes the rows as CSV (masses to 0.001 g), then, with `used_up`, the `consumables`' and, with `totals` (`feather.drawings.mass_totals`), rows of
    group TOTAL: the flown rows' sum (as cut), the flown parts as built and the model's all-up mass; returns the path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        for r in rows:
            w.writerow({**r, "mass_each_g": f"{r['mass_each_g']:.3f}", "mass_total_g": f"{r['mass_total_g']:.3f}"})
        w.writerows(used_up)
        total = [] if totals is None else [
            ("flown rows, as cut (the ribs with their jig tabs)", total_mass(rows, "flown")),
            ("flown, as built (the tabs cut off, a bare D-box sealed): the CAD mass of masses.txt and README.txt", totals["cad_flown_g"]),
            ("the mass model's all-up mass (glue and ballast included)", totals["model_g"])]
        for what, g in total:
            w.writerow(dict(group="TOTAL", parts=what, use="flown", mass_total_g=f"{g:.3f}"))
    return path
