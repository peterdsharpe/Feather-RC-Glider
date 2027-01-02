"""
The bill of materials of Feather's CAD package: one row per distinct part, from the parts of every module
(`feather.cad.parts` types, mm).

Identical parts merge into one row: same kind, group, material, stock or thickness, size (to 0.1 mm) and mass (to
0.01 g). A part's quantity in the airplane is its `quantity`, twice over if it has a mirrored twin on the left half. Column
`use`: "flown", or "tooling" for the jig, templates, patterns, mold sheets and foam blocks (`package.is_tooling`);
`write_csv`'s totals count the flown rows only (`total_mass(rows, "flown")`). What is used up (`consumables`) has rows of its own.
"""

import csv
import re
from dataclasses import replace
from pathlib import Path

import numpy as np

from feather import geometry as geo
from feather import hardware as hw
from feather.cad.parts import FlatPart, SolidPart, StockPart

BALSA_LENGTH = hw.balsa_sheet_length * 1e3  # [mm]
CARBON_LENGTH = 1000.0  # [mm] Of carbon strip and rod as sold (judged: the usual length)
SPOILAGE = 0.25  # Of sheets, strips and cloth bought beyond what the parts take, at least one of each (judged)
EDGE_WEIGHT = 15.0  # [g] On the trailing edge at a rib while the glue sets there (judged: enough to seat a tail on its rest; under a third of what breaks the weakest, `repairs.rib_loads`)
KERF = 2.0  # [mm] Lost at each cut of a strip (judged)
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
    from feather.cad import builtup, wing_mount

    kind = params["wing_construction"]
    built_up, ribbed = kind in ("A", "A'"), kind in ("A", "A'", "H")
    skin = hw.vtail_skins.get(params.get("vtail_skin"))
    splices, glass = builtup.te_splices(params), builtup.glass_budget(params)
    out = [("thin CA", "caps to web and ribs, rib caps, the pushrods' ends over their thread, the boom's ends", "one 10 g bottle"),
           ("slow epoxy, 30 min or more", "brace, root ribs, " + ("TE splices, " if splices else "") + "pylon and block, the spinner on the motor's shaft, tail's adapter, horns, rod guides", "2 x 15 g")]
    if (filler := builtup.web_filler(params)[2]) > 0:
        out.append(("microballoons", f"thicken the epoxy that fills between the caps beyond the web's wedge: {filler * 1e3:.2f} g with it stays on", "a spoonful"))
    if built_up:
        out += [("aliphatic wood glue", "D-box sheets and balsa joints", "about 10 g"),
                ("clear nitrate dope and its thinner, 1:1", f"seals the bare D-box: {builtup.sealer_mass(params) * 1e3:.1f} g stays on",
                 "50 ml"),
                ("packing tape, 50 mm", "in the cradles' troughs: glue lets go", "3 m")]
    if ribbed:
        out += [("heat-activated film adhesive (brush-on)", f"the film's frame, and a thin line on every rib's top cap ({builtup.film_line_mass(params) * 1e3:.2f} g there)" + (" and every bottom rib cap" if kind == "A'" else ""), "30 ml"),
                ("low-tack tape, 12 mm", "holds sheets, plan and jig", "one roll")]
    if glass:
        out += [("release film, smooth, 0.05 mm (polypropylene, or as sold for vacuum bags, without holes)", "under the D-box's glass as it is wet out, and on it as it cures, and on the frame under the top sheet; no wax, for film is glued there later", f"{np.ceil(60 * sum(q['area'] for q in glass)) / 10:.1f} m^2"),
                ("paper towels, a foam roller, gloves", "the D-box's glass: rolled and blotted to its weight", "a roll, 2, a box")]
    if skin is not None or not built_up or glass:
        out.append(("laminating epoxy, thin, slow", "the skins' layups, the tail's straps: no more than 0.8 g to each g of cloth" + (f"; the D-box's glass: {hw.dbox_ply_areal_density / hw.skin_cloths['glass'][0] - 1:.1f} g stays to each g" if glass else ""), f"{30 + 10 * np.ceil(2 * sum(q['resin'] for q in glass) / 10):.0f} g mixed"))
        out.append(("Mylar release sheet, 0.1-0.2 mm", "under and over the layups; wiped with release wax", "0.5 m^2"))
        out.append(("release wax", "the Mylar sheets of the layups", "a little"))
    if ribbed:
        brace, block = builtup._brace(params), wing_mount.layout(params)  # One wrap round the dummy brace, one round its block, 10 to lap
        w, h = 2 * brace["arm"] + 10, 2 * (brace["thickness"] + brace["height"]) + 10
        a, b = 2 * wing_mount.block_half[1] + 10, 2 * (block["x_spar"] - block["x_front"] + 20) + 10
        out.append(("thin release film, 0.01 mm", "one wrap round the dummy brace, one round its block; no wax near the joint", f"{np.ceil(max(w, a) / 10) * 10:.0f} x {np.ceil((h + b) / 10) * 10:.0f} mm"))
    out += [("sewing thread, polyester", "binds the wires on the pushrods' ends; the boom's two ends, in the motor mount and the tail adapter", "2 m"),
            (f"double-sided foam tape, {geo.pod_brick_tape * 1e3:g} mm", "brick on its tray: its solder joints sink into it" + ("; slips under the TE splices while they cure" if splices else ""), "60 x 20 mm" if splices else "30 x 20 mm"),
            ("solder, 0.5 mm, with flux", "the motor's three leads to the brick; the brick's plug", "a little"),
            ("abrasive paper, 120 and 240", "bonds abraded, the brace's among them; bevels (wear a mask: carbon dust)", "2 sheets each"),
            ("alcohol (isopropyl), lint-free cloth", "wipes the carbon and the aluminium before they are glued", "50 ml")]
    return [dict(zip(COLUMNS, ("consumable", item, "used up", "bought", "", use, amount, "as needed", "", ""))) for item, use, amount in out]


def _lengths(pieces, sold) -> int:
    """How many lengths `sold` long the `pieces` take, the longest first, each in the first length with room for it [mm]."""
    left = []
    pieces = [q for piece in pieces for q in [sold] * int(piece // sold) + [piece % sold] if q > 0]  # (One that is longer, butted)
    for piece in sorted(pieces, reverse=True):
        k = next((k for k, room in enumerate(left) if room >= piece), None)
        if k is None:
            k = len(left)
            left.append(sold)
        left[k] -= piece + KERF
    return len(left)


def _with_spare(n) -> int:
    return n + max(1, int(np.ceil(SPOILAGE * n - 1e-9)))


def _shop(part) -> tuple[str, int]:
    """(what to ask for, how many) of a part that is bought whole, from its label: "4 x M2 x 4 pan head, no longer: ..." is 4 of "M2 x 4 pan head"."""
    label = re.split(r", cut to |, in the |, no longer|, of a pair|: (?!\d)|; ", part.label or part.name.replace("_", " "))[0]
    several = re.match(r"(\d+) x (M\d.*)", label)
    return (several[2], int(several[1])) if several else (label, 1)


SPARE_PRINTS = ("pod_shell_", "pod_hatch", "wing_mount", "vtail_mount", "vtail_horn_", "pushrod_guide_", "spinner_yoke")  # Made twice (judged: what breaks, wears, or is cut off in a repair)


def spare_parts(parts) -> list:
    """The parts that are made once more while the tools for them are out: a set of ribs, the tail panels in the same layup, and `SPARE_PRINTS`."""
    return [p for p in parts if p.group in ("rib", "vtail_panel", "vtail_skin") or p.name.startswith(SPARE_PRINTS)]


def with_spare_ribs(parts) -> list:
    """The flat parts to nest on the mats: all of `parts`, and the spare set of ribs beside the first (spare_rib_03_nose: SR03N)."""
    return [p for p in parts if isinstance(p, FlatPart)] + [replace(p, name=f"spare_{p.name}", group="spare rib") for p in parts if p.group == "rib"]


def _spare_strips(params, parts) -> dict:
    """{(material, stock): lengths [mm]} of strip to keep: trailing edge and rib cap (`feather.repairs`), if the wing has them."""
    from feather import repairs

    out = {}
    for group, lengths in (("te_strip", [repairs.SPARE_EDGE] * repairs.SPARE_EDGES), ("rib_cap", [repairs.SPARE_CAP])):
        p = next((p for p in parts if p.group == group and isinstance(p, StockPart)), None)
        if p is not None:
            out[_strip(p)] = lengths
    return out


def _strip(p) -> tuple:
    """(material, what to ask for) of a strip or rod."""
    stock = p.stock.partition(" (")[0]
    return p.material, stock if p.material in stock else f"{p.material} {stock}"


def spares(params, parts) -> list[dict]:
    """Rows of the BOM (`COLUMNS`) of the spares, `use` "spare": none is in the airplane's mass or in its rows."""
    mine, ribs = spare_parts(parts), [p for p in parts if p.group == "rib"]
    grams = lambda some: f"{sum(p.mass() * copies(p) for p in some) * 1e3:.2f}"  # noqa: E731
    out = []
    if ribs:
        out.append(("ribs, one whole set", "balsa", f"{ribs[0].thickness:.2f} mm sheet", "on the same mats (cut/), their codes with an S before", sum(copies(p) for p in ribs), grams(ribs)))
    panels = [p for p in mine if p.group in ("vtail_panel", "vtail_skin")]
    out.append(("tail panels, one pair", panels[0].material, "the same core and layup, made with the first pair", "as the V-tail's drawing", 2, grams(panels)))
    for (material, stock), lengths in _spare_strips(params, parts).items():
        out.append((stock, material, "for splints and patches", f"L {lengths[0]:.0f}", len(lengths), ""))
    prints = {}  # Those that differ by a number or a side alone, as one
    for p in mine:
        if p.group in ("printed", "propeller"):
            prints.setdefault(re.sub(r"_(\d+|left|right|top|bottom)$", "", p.name), []).append(p)
    for name, some in prints.items():
        out.append((name, some[0].material, "printed twice", "", sum(copies(p) for p in some), grams(some)))
    return [dict(zip(COLUMNS, ("spare", what, "spare", "made", material, stock, size, n, "", g))) for what, material, stock, size, n, g in out]


def stock_to_buy(params, parts) -> list[dict]:
    """
    Rows of the BOM (`COLUMNS`, no masses) of all there is to buy for the flown parts, the trial root joint the spares (`spares`) and the jig, as it is sold: `quantity` with `SPOILAGE` in it (but for
    what is bought whole), `size_mm` what one is, and `stock` what the parts take. The balsa sheets are the mats' (`nesting.nest`), one of 36 in for each of 24 in on them.
    ValueError if a flown part has no line here.
    """
    from feather.cad import builtup, nesting
    from feather.cad.package import is_tooling
    from feather.drawings import sequence

    flown = [p for p in parts if not is_tooling(p)]
    flat, spare = [p for p in parts if isinstance(p, FlatPart)], {p.name for p in spare_parts(parts)}
    out, bought = [], {"antenna"}  # The names of the parts that a line covers; the antenna is the brick's own

    def covers(some):
        bought.update(p.name for p in some)
        return some

    ### Bought whole
    whole = {}
    for p in covers([p for p in flown if isinstance(p, SolidPart) and not p.printed and p.material not in ("glass", "carbon_tissue", "plastic", "tape") and p.group not in ("core", "nose_core")]):
        what, n = _shop(p)
        whole.setdefault(what, [0, p.group, []])
        whole[what][0] += n * copies(p)
        whole[what][2].append(p.name)
    for what, (n, group, names) in whole.items():
        if "propeller_blade_1" in names:
            from feather.cad import pod

            buy = pod.blades_to_buy(params)
            if buy:
                other = buy[1]
                out.append((f"{other['name']} folding blades, a pair: the second choice", "", "if the bench test of the first ones fails; sold by " + ", ".join(shop for shop, _ in other["shops"]), 1))
                names = ["the propeller's blades, and a spare pair; sold by " + ", ".join(shop for shop, _ in buy[0]["shops"])]
            what, n = what.partition(", of a pair")[0] + ", a pair", 2
        small = bool(re.match(r"M\d", what))
        need = ", ".join(dict.fromkeys(re.sub(r"_\d+$|_(front|rear)$", "", k).replace("_", " ") for k in names))
        out.append((what, "", f"{need}: {n}", _with_spare(n) + ("wing_screw_front" in names) if small else n))  # (The front one is meant to break first: `repairs.kit` has two)
    ### Sheets
    sheets, narrow = {}, {}
    for mat in nesting.nest(with_spare_ribs(parts)):
        narrow[mat.material, mat.thickness] = narrow.get((mat.material, mat.thickness), 0) + sum(any(p.sheet == k for p in mat.placed) for k, w in enumerate(nesting.SHEETS) if w < max(nesting.SHEETS))
        sheets[mat.material, mat.thickness] = sheets.get((mat.material, mat.thickness), 0) + mat.sheets_used()
    by_hand = [p for p in parts if isinstance(p, FlatPart) and p.group in nesting.BY_HAND]
    for (material, t), n in sheets.items():
        long = sum(copies(p) for p in by_hand if p.material == material and abs(p.thickness - t) < 0.01)  # One of each sheet
        covers([p for p in flown if isinstance(p, FlatPart) and p.material == material and abs(p.thickness - t) < 0.01])
        out.append((f"{material} sheet, {t:.2f} mm (1/{round(25.4 / t)} in)", f"{hw.balsa_sheet_width * 1e3:.0f} x {BALSA_LENGTH:.0f}", (f"{long} for the D-box, each cut by hand in one length; " if long else "") + f"the mats take {n} sheet{'s' if n > 1 else ''}, cut to {hw.cricut_wood[1] * 1e3:.0f}" + (f", {narrow[material, t]} of them also to {min(nesting.SHEETS) * 1e3:.0f} wide" if narrow[material, t] else ""), _with_spare(n + long)))
    ### Strips and rods
    strips = {}
    for p in covers([p for p in flown if isinstance(p, StockPart) and p.material in ("balsa", "carbon") and p.group != "fastening" and p.stock]):
        strips.setdefault(_strip(p), []).extend([p.length()] * copies(p))
    for key, lengths in _spare_strips(params, parts).items():
        strips[key] += lengths
    trial = 0.0
    if params["wing_construction"] in ("A", "A'", "H", "B'", "B"):
        trial = sequence.TRIAL_ARM + 20
        layers = max(builtup.layers_at(params, 0.0), 1) * (max(1, round(builtup.station(params, 0.0).cap_width / (hw.cap_stocks[builtup.C.settings_of(params).cap_stock]["width"] * 1e3))))
        cap = next(p for p in parts if p.group == "spar_cap")
        strips[_strip(cap)] += [trial] * 4 * layers
    for (material, stock), pieces in strips.items():
        sold = BALSA_LENGTH if material == "balsa" else CARBON_LENGTH
        n = _lengths(pieces, sold)
        out.append((stock, f"{sold:.0f} long", f"{len(pieces)} pieces, {sum(pieces) / 1e3:.2f} m in all, out of {n}" + (", with the trial joint's caps" if any(p == trial for p in pieces) else ""), _with_spare(n)))
    plates = covers([p for p in flat if p.name in ("dihedral_brace", "jig_dummy_brace")])
    if plates:
        w, h = np.max([_bbox(p.outline) for p in plates], axis=0)
        (long, apart), n = (sequence.trial_joint(params)[k] for k in ("long", "apart")), sum(copies(p) for p in plates) + 1  # And the trial joint's
        w_all = max(w, long)
        out.append((f"{plates[0].material} plate, {plates[0].thickness:g} mm" + (" or 3/16 in" if plates[0].thickness == 5 else "") + ", T651 as good, no other alloy", f"{np.ceil((w_all + 10) / 10) * 10:.0f} x {np.ceil(_with_spare(n) * (h + 3) / 10) * 10:.0f}",
                    f"brace and dummy: {n - 1} strips {np.ceil(w):.0f} x {np.ceil(h):.0f}; trial joint: one {np.ceil(long):.0f} x {np.ceil(h):.0f}", 1))
        root = builtup.station(params, 0.0)
        out.append((f"hardwood strip, {root.cap_width:.0f} x {np.ceil(apart):.0f} mm, spruce", "300 long", f"the trial joint: 2 of {trial:.0f}, planed to {apart:.2f} high", 1))
    films = covers([p for p in flat if p.group == "film"])
    if films:
        w, h = np.max([_bbox(p.outline) for p in films], axis=0)
        n = sum(copies(p) for p in films)
        out.append((f"Mylar film, {films[0].thickness * 1e3:.3g} um", f"{np.ceil((w + 40) / 10) * 10:.0f} x {np.ceil((h + 40) / 10) * 10:.0f}", f"{n} pieces, with 20 all round to hold", _with_spare(n)))
    cured = dict(glass=hw.glass_ply, carbon_tissue=hw.carbon_tissue)  # The wing's skins, which are solids
    skins = [(p.material, p.area() * 1e-6 if isinstance(p, FlatPart) else p.mass() / cured[p.material]["areal_density"], copies(p) * (1 + (p.name in spare))) for p in covers([p for p in flown
             if isinstance(p, FlatPart) and cloth(p.material) or isinstance(p, SolidPart) and p.material in cured])]
    for material in dict.fromkeys(m for m, _, _ in skins):
        area = sum(a * n for m, a, n in skins if m == material)
        long = any(p.group == "dbox_ply" for p in flat) and material == "glass"  # Strips at 45 deg leave more of a square cloth over
        out.append((cloth(material), "m^2", f"{area:.2f} m^2 of parts and spares; {'twice that' if long else 'as much'} again for bias, edges, spoilage", f"{np.ceil((30 if long else 20) * area) / 10:.1f}"))
    core = covers([p for p in flat if p.group == "vtail_panel" and p.material != "balsa"])
    if core:
        area = 2 * sum(p.area() * copies(p) for p in core) * 1e-6  # With the spare pair's
        side = np.max([_bbox(p.outline) for p in core], axis=0)
        out.append((f"{core[0].material} sheet, {core[0].thickness:.2g} mm", "m^2", f"the V-tail's core and a spare pair's: {area:.3f} m^2, pieces to {side.max():.0f} long; half again", f"{np.ceil(150 * area) / 100:.2f}"))
    tapes = covers([p for p in flat if p.material == "tape"])
    covers([p for p in flown if isinstance(p, SolidPart) and p.material == "tape"])
    if tapes:
        w, h = np.sort(np.max([_bbox(p.outline) for p in tapes], axis=0))
        out.append((f"clear polypropylene tape, {tapes[0].thickness:g} mm", "a roll", f"the ruddervators' hinges: {sum(copies(p) for p in tapes)} of {h:.0f} x {w:.0f}, cut from wider; the hatch's hinge, tab and film, a tongue on each cell; what touches the ground; repairs", 1))
    ### Wire, rubber and thread
    for stock, extra, use in (("music wire", 200.0, "the pushrods' ends, and 50 to hold each by while it is bent"), ("elastic", 200.0, "folds the blades; renew it when it slackens")):
        found = covers([p for p in flown if isinstance(p, StockPart) and p.material == stock and p.stock])
        if found:
            size = BALSA_LENGTH if stock == "music wire" else 1000.0
            total = sum(p.length() * copies(p) for p in found) + extra
            n = int(np.ceil(total / size))
            out.append((found[0].stock.partition(",")[0], f"{size:.0f} long", f"{use}: {total:.0f} in all", _with_spare(n) if stock == "music wire" else n))
    if covers([p for p in flown if p.name in ("brick_lead", "cell_lead")]):
        out.append(("hook-up wire, PVC, 1.2 mm across (26 AWG)", "300 long", "the leads, if the brick's or the motor's are short", 1))
    ### What is printed, the jig too
    for material in dict.fromkeys(p.material for p in parts if getattr(p, "printed", False)):
        mine = covers([p for p in parts if getattr(p, "printed", False) and p.material == material])
        grams = sum(p.mass() * copies(p) for p in [*mine, *(p for p in mine if p.name in spare)]) * 1e3
        out.append((f"{material} filament", "g", f"{grams:.0f} g of parts and spares" + (", the jig's among them" if any(map(is_tooling, mine)) else ""), f"{np.ceil(grams * 1.5 / 10) * 10:.0f}"))
    if params["wing_construction"] not in ("A", "A'"):
        covers([p for p in flown if isinstance(p, SolidPart) and p.group in ("core", "nose_core")])
        out.append((f"foam board, {builtup.C.settings_of(params).foam}", "see hotwire/", "the cores' blocks", "as cut"))
    missing = sorted({p.name for p in flown} - bought)
    if missing:
        raise ValueError(f"The bill has no line to buy these parts from: {', '.join(missing)}")
    return [dict(zip(COLUMNS, ("stock to buy", item, "bought", "bought", "", need, size, buy, "", ""))) for item, size, need, buy in out]


def joining_length(params) -> float:
    """The least length [mm] of the flat surface that the joined halves stand on: the span and the stands' feet beyond it, up to the next 50."""
    return float(np.ceil((params["span"] * 1e3 + 40) / 50 - 1e-6) * 50)


def tools(params) -> list[dict]:
    """Rows of the BOM (`COLUMNS`, no masses) for the tools that the build sequence names and the package does not make."""
    from feather import repairs
    from feather.cad import builtup, jig, tail

    ribbed, built_up = params["wing_construction"] in ("A", "A'", "H"), params["wing_construction"] in ("A", "A'")
    half = params["span"] / 2 * 1e3
    out = [("flat boards, 0.2 mm true", "one for each half's jig: both stand while the film is shrunk in turns", f"2 of {half + 100:.0f} x 350 mm"),
           ("flat surface for the joining (a table)", "both halves stand on it, tip to tip; shims under the stands", f"{joining_length(params):.0f} x 300 mm"),
           ("printer, 0.4 mm nozzle, its bed to 100 C, closed", "the jig, the pod, the mounts, the horns; LW-ASA warps in a draft, and smells: air the room", "bed 220 x 220 mm"),
           ("carbon cutting: razor saw or diamond disk", "strips, rib caps, the boom (wear a mask; wet it)", "one"),
           ("hacksaw with a fine blade", "the brace's aluminium plate", "one"),
           ("flat needle files and a sanding block", "the brace's outline, the strips' mitres, scarfs, the nose", "a set"),
           ("scales, 0.01 g", "each part against the bill; resin; the CG", "two"),
           ("straightedge, square, calipers", "straightness, the leading edge's groove, the web, stock as bought", "one each; the straightedge " + (f"{joining_length(params):.0f} mm, such as an aluminium box section: turned over on the table, it must show the same" if ribbed else "1 m")),
           ("M2 pan-head driver, its shaft at most 3 mm; 1.5 and 1.6 mm drills", "motor, spinner", "one each"),
           ("M2 tap and its holder", "the motor mount's four holes, for nylon screws", "one"),
           ("flat screwdriver, 3 mm; 2.2, 3.2 mm drills, a countersink", "the wing's two nylon screws", "one each"),
           ("0.5 and 1.0 mm drills, a pin vise, fine flat pliers", "the horns' holes, the pushrods' guides, their wire ends", "one each"),
           ("weights, 10 to 200 g", "the servos' push, the tail's and the trials' loads; for the root joint's, water in a bag", "a set"),
           ("multimeter, to 10 A", "the brick's current, and the motor's", "one"),
           ("transmitter that binds to the brick: sold for DSMX/DSM2, S-FHSS, FrSky or AFHDS, as ordered", "a mix of two channels, sub-trim, failsafe; a switch with three positions for the gyro; the range check", "one"),
           ("USB tool MXUSB-PG02, with the cord for the brick's M.BUS port, and a Windows computer", "the brick's aircraft type, the gyro's directions and sensitivities", "one"),
           ("charger for one LiPo cell, with its plug, and a setting for HV cells (4.35 V)", f"at most {float(hw.battery(params)['capacity']) / 3600:.1f} A, one hour's charge", "one"),
           ("hobby knife and spare blades", "sheets, tape, film, the prints' whiskers", "one"),
           ("soldering iron, fine tip", "the motor's leads, the brick's plug", "one")]
    blank = tail.blank(params)
    if blank is not None:  # The V-tail's skins
        kg = tail.LAYUP_PRESSURE * blank[0] * blank[1] * 1e-6 / hw.g
        out += [("flat boards for the tail's layup", "a panel between them, its Mylar sheets on it: four nights with the spare pair, or two with twice the boards and weights", f"2 of {blank[0] + 40:.0f} x {blank[1] + 40:.0f} mm"),
                ("weights for it (books, water)", f"{tail.LAYUP_PRESSURE / 1e3:g} kPa on one panel; twice that for two side by side", f"{np.ceil(kg):.0f} kg")]
    if built_up:
        out[1:1] = [("Cricut Maker with its knife blade", "the balsa (cut/)", "mat 12 x 24 in"),
                    (f"{jig.nose_drill(params):.1f} mm drill", "its shank tries the nose gauges' slots", "one"),
                    ("sandbags, 0.5 kg, long and thin", "press the D-box into its cradle, end to end", f"{half / 100:.0f}"),
                    *([("soft foam, 10 mm, and a rotary cutter on a cutting mat", "over the D-box's glass, under the bags; its cloth", f"{half:.0f} x 80 mm")] if builtup.glass_budget(params) else []),
                    ("steel rod, 4 x 200 mm (20 g)", "swings on a strip of each D-box sheet: how stiff it is in shear", "one"),
                    (f"small weights, {EDGE_WEIGHT:g} g each (sand in twists of film)", "the trailing edge on its rest, one at each rib, while the glue sets there", f"{len(builtup.rib_stations(params))}"),
                    ("two light sticks, 300 mm", "show the D-box's twist: weigh them", "2")]
    if ribbed:
        out += [("covering iron and its thermometer", "tacks and shrinks the film", "one"),
                ("towels, a sheet of card", "under the wing and over the jig, which softens near 60 C, while the film is ironed", "2, 1"),
                ("soft foam blocks, 60 mm; clothes-pegs; an M3 x 20 steel screw, its nut and washer", "the joined wing's rests; the root ribs; the proof load hangs from it", "4, 4, 1")]
    if built_up:
        wide, long, high = jig.box_size(params)
        out += [("box for the airplane, of corrugated plastic or card", "carries it", f"inside {wide:.0f} x {long:.0f} x {high:.0f} mm"),
                (f"soft foam, {jig.SADDLE['thick']:.0f} mm", "the box's two saddles (templates/)", f"2 of {np.ptp(jig.saddle(params).outline[:, 0]):.0f} x {np.ptp(jig.saddle(params).outline[:, 1]):.0f} mm")]
        out += [(what, "the repair kit, in the airplane's box", amount) for what, amount in repairs.kit(params)]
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
    bought = part.material == "bought" or part.group in ("bought", "boom", "fastening")
    kind = "printed" if part.printed else "bought" if bought else "made"
    shape = None if part.shape is None else part.shape.val() if hasattr(part.shape, "val") else part.shape
    size = "" if shape is None else " x ".join(f"{v:.1f}" for v in extent(shape))
    stock = part.label if bought else cloth(part.material) or ""
    if part.group == "propeller":
        stock = part.label
    if part.group == "printed":
        stock = f"{part.material} {'foamed ' if part.material.startswith('LW-') else ''}at {part.density / 1e3:.2f} g/cm^3 (settings: notes)"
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
        if part.name.startswith("blade_elastic"):  # Drawn as two arcs, above and below: one loop
            rows[key]["quantity"] = 1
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
            ("flown rows, as cut", total_mass(rows, "flown")),
            ("flown, as built (a bare D-box sealed): the CAD mass of masses.txt and README.txt", totals["cad_flown_g"]),
            ("the mass model's all-up mass (glue and ballast included)", totals["model_g"])]
        for what, g in total:
            w.writerow(dict(group="TOTAL", parts=what, use="flown", mass_total_g=f"{g:.3f}"))
    return path
