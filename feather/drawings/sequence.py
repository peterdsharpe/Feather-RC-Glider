"""
The build sequence of a design, for the drawing package's notes: `build_sequence(params, perf)` gives its steps, with the
design's own numbers from the modules that size the parts (`feather.cad`), so that every sheet says the same.
"""

import numpy as np

from feather import design as d
from feather import geometry as geo
from feather import hardware as hw
from feather.cad import builtup, jig, pod, tail

MM = 1e3
CG_TOLERANCE = 1.0  # [mm] (judged: about 0.5% of the mean chord of static margin)
SPRING_BEYOND = 10.0  # [deg] Past the full throw, where a free torsion spring holds its ruddervator (judged)


def balance(params) -> dict:
    """The target CG x [mm, aft of the wing root's leading edge] and what sets it: `slide` (forward, aft) [mm] of the wing
    on the boom before its mount is glued, `per_slide` [mm] the CG moves the other way, relative to the wing, for 1 mm of
    it, and `battery` [mm], what the cell's travel gives either way."""
    dsn = d.make_design(params)
    masses = {k: float(v.mass) for k, v in dsn.mass_props.items()}
    total = sum(masses.values())
    kind = params["wing_construction"]
    wing = sum(m for k, m in masses.items() if k.startswith("wing_")) * (1 + hw.wing_glue_fraction[kind]) + hw.wing_joint_mass[kind]
    return dict(x=float(dsn.mass_props_TOGW.x_cg) * MM, slide=pod.slide_range(params), per_slide=1 - wing / total,
                battery=masses["battery"] / total * geo.battery_slide * MM)


def balance_text(params) -> str:
    b = balance(params)
    fore, aft = b["slide"]
    return (f"CG {b['x']:.1f} mm aft of the root's leading edge, +/-{CG_TOLERANCE:g} (judged), battery at mid-travel. The wing slides "
            f"{fore:.0f} mm forward to {aft:.0f} mm aft of its drawn place: each mm aft brings the CG {b['per_slide']:.2f} mm forward on "
            f"the wing, so {-aft * b['per_slide']:+.1f} to {fore * b['per_slide']:+.1f} mm; the battery's travel then gives "
            f"+/-{b['battery']:.1f} mm")


def linkage_text(params=None) -> str:
    """What the linkage is, in one line, on every sheet."""
    return "a pull line and a return spring a side"


def _throw() -> str:
    pull = tail.horn_hole_arm * np.sin(np.radians(tail.travel))
    return f"+/-{tail.travel:g} deg, {pull:.1f} mm of line either way at the horn's hole"


def _wing_ribbed(params) -> list:
    kind, box = params["wing_construction"], params["wing_construction"] != "H"
    brace = builtup._brace(params)
    y0, y1, y2 = builtup.web_span(params)
    i = jig.joining_rib(params)
    y_stand = jig.to_airplane(params, float(builtup.rib_stations(params)[i]), jig.datum_z(params))[0]
    cant = params["wing_dihedral"]
    wedge = f", then the sanded wedge from y {y1:.0f} to {y2:.0f}" if y2 > y1 + 1 else ""
    slot = (f"Epoxy the brace between the caps of the RIGHT half, half its {2 * brace['arm']:.0f} mm standing out; in the left half "
            "keep its place open with the brace's offcut, waxed")
    lift = ("Off the jig only when all of it has cured: slide the root fence away first (the root rib's pockets are open on its side), "
            "peel the tapes, and lift the half straight up by the spar at both ends: nothing hooks under it")
    if box:
        steps = [
            "Cut the parts (cut/). Tape the plan (templates/board_plan.pdf) to a board flat to 0.2 mm; on it the two rails, the D-box's "
            "cradle (packing tape on its top: glue lets go), the TE rest, and last the root fence, its face on the plane of symmetry",
            "Bottom D-box sheets first: wet them, lay them in the cradle, front edge against the shelf, sandbags on, and let them dry "
            "there, so that they lie in it with no force. Tape their front edge to the shelf; glue their joints",
            "Glue the bottom spar cap on the sheet, flush with its aft edge, under a sandbag. TE strip on its rest",
            f"Rib tails down into the rails, their notch on the cap; the root rib leans {cant:.2f} deg outboard, its face on the fence. "
            "No light between any rib and its gauge; then glue them to the cap and the TE strip",
            "On the sheet, glued: the LE strip, the rib noses, the bottom riblets",
            f"Web pieces on the bottom cap against the web squares, from y {y0:.0f} (the brace's end){wedge}. " + slot,
            "Top cap into the notches, on web and brace. Top riblets between LE strip and cap, flush with the ribs' edges. Top rib caps, "
            "their aft ends sanded to a scarf, lapped on the TE strip",
            "Close the box on the jig: wet the top sheets, form them over the frame under sandbags, let them dry; then glue them to LE "
            "strip, ribs, riblets and cap (aliphatic: time to place them), the front edge taped to the shelf, sandbags end to end: they "
            "press the box down into the cradle, which holds the washout until the glue has cured overnight",
            lift + ". The closed box holds the twist now",
        ]
    else:
        steps = [
            "Hot-wire the nose cores (hotwire/); keep the lower offcuts: they are the cradles. Tape the plan to a board flat to 0.2 mm; on "
            "it the cradles, the rails, the TE rest and the root fence",
            "Join the nose panels in the cradles. Glass the nose (one ply) and let it cure lying in them under sandbags on film: it then "
            "sets at the model's washout",
            "Bottom spar cap at the nose's aft face. TE strip on its rest. " + f"Rib tails down into the rails, their notch on the cap; the "
            f"root rib leans {cant:.2f} deg outboard, its face on the fence. No light between any rib and its gauge; then glue",
            f"Web on the nose's aft face from y {y0:.0f} (the brace's end){wedge}. Relieve the foam where the brace stands. " + slot,
            "Top cap into the notches; top rib caps, their aft ends sanded to a scarf, lapped on the TE strip",
            lift,
        ]
    steps += [
        "The other half the same way, on the plan's left pages and the parts named _L",
        f"Join, standing on the tabs: the root block at the middle of a flat board, a tip stand each side under rib {i:02d}, its middle "
        f"{y_stand:.1f} mm from the plane of symmetry. Abrade the caps' inner faces and the brace; slow epoxy on brace and root ribs; "
        "slide the left half on. Both root ribs' tabs in the block's pockets, and no gap under any tab on the stands: a gap is twist. "
        "Clothes-pegs on the root ribs; overnight",
        "Cut the tabs off at their marks. Bottom rib caps on, scarfed and lapped under the TE strip, each tail held to its incidence "
        "gauge while the glue sets, as the top cap alone springs it",
        "Cover the top aft of the spar with Mylar" + (", and the bottom too, glued to every rib" if kind == "A'" else "")
        + ("; shrink each half lying in its cradle again, evenly, a little at a time" if box else "; shrink evenly, a little at a time"),
    ]
    return steps


def _wing_molded(params) -> list:
    brace = builtup._brace(params)
    return ["Hot-wire the cores in three passes (top, bottom, the slot); join the panels",
            f"Lay the caps and web in the slot, the web from y {brace['y1']:.0f}: the brace's place stays open",
            "Bag the skins on the Mylar mold sheets, the cores in their cradles on a flat board, which hold the twist; cure",
            "Demold, trim the TE and flash. Epoxy the brace into one half, then join the halves in their cradles on the V-blocks and "
            "the tip stands; overnight"]


def build_sequence(params, perf=None) -> list:
    """[(title, [steps])] of the whole airplane, in the order to build it."""
    ribbed = params["wing_construction"] in ("A", "A'", "H")
    boom = params["x_tail"] * MM - pod.boom_front(params)
    a = tail.adapter(params)
    trim = float((perf or {}).get("elevator", np.nan))
    band = pod.rubber_paths(params)["wing_band"]
    around = np.sum(np.linalg.norm(np.diff(band, axis=0), axis=1)) / pod.rubber["stretch"]
    out = [("Wing", _wing_ribbed(params) if ribbed else _wing_molded(params))]
    out.append(("Pod and boom", [
        f"Cut the Skyshark Zero Air tube to {boom:.1f} mm from its thick end; dust off, seal the ends with CA" if
        abs(params["boom_scale"] - 1) < 5e-3 else f"Boom, {boom:.1f} mm long: a tube {params['boom_scale']:.2f} times the Zero Air; none is on hand",
        "Bolt the motor to its mount from behind (countersunk heads flush), its three leads through the hole beside the socket; glue the "
        "boom into the socket, against the plate",
        "Glue the avionics mount on the boom, its slot starting at the motor mount's socket, tray up. Brick on the tray with thin foam "
        "tape; join the motor's leads, check its direction with the propeller off",
        "From the boom's tail end, slide on the shell, then the wing mount (still free). Glue the shell at the motor plate's rim, at the "
        "slot's lower edges and on the boom",
        "Battery, whenever it needs charging or swapping: peel the hatch's front tape and hinge it on the rear one; unhook the two rubber "
        "straps from their stubs; the cell drops out. Back in: cell up against the roof, plug, straps, hatch, tape",
    ]))
    out.append(("Tail, hinges and horns", [
        "Cut the panels (templates or the 1:1 sheet)" + (", the core skinned both sides first" if params.get("vtail_skin") else "")
        + f"; sand the {tail.bevel:g} deg bevels; hinge the ruddervators with tape on both faces, a {tail.hinge_gap:g} mm gap, folded flat to set it",
        "Glue the horns on the inner faces (inside the V), their foot just behind the hinge",
        f"Springs of 9 thou music wire, Z-bent, on the outer faces: free, each must hold its ruddervator {tail.travel + SPRING_BEYOND:.0f} deg "
        f"to the outside ({SPRING_BEYOND:g} past full throw, judged), so that the line never goes slack",
        f"Glue the panels' tabs into the adapter's sockets. Slip the adapter on the boom, its end at the bore's bottom ({a['wall']:.1f} mm of "
        "wall behind it). With the wing strapped on, sight from behind: turn the adapter until both panels stand alike to the wing; glue",
    ]))
    out.append(("Balance, then glue the wing's mount", [
        f"Seat the wing: root ribs in the keel's seat, spar on the bulkhead. Rubber band ({around:.0f} mm round) from one end of the front peg "
        "over the wing to the far end of the rear peg, under, and back crosswise",
        "Everything on board. " + balance_text(params),
        "Measure it with two kitchen scales (0.01 g) under the boom, level, supports at xa and xb from the root's leading edge: "
        "CG = xa + (xb - xa) Wb / (Wa + Wb). Or on a ruler's edge under the boom",
        "Slide the mount, wing and all, until it is there and the wing is square to the tail; then glue its three collars to the boom. "
        "Only if the slide runs out: nose ballast in the motor mount's socket",
    ]))
    out.append((f"Linkage: {linkage_text(params)}", [
        "Only now, as the slide changes their length: a Spectra line from each servo, through the shell's exit, the passages over the "
        "boom in the wing's mount, the adapter's guide, to the horn's hole on its own side. The line pulls the ruddervator into the V; "
        "the spring pulls it back out",
        "Servos centered, V-tail mix on" + (f"; tie the lines with the ruddervators {abs(trim):.1f} deg trailing edge "
                                           f"{'down (out of the V)' if trim >= 0 else 'up (into the V)'}, the glide's trim" if np.isfinite(trim) else ""),
        f"Throws, from the fixed panel's plane: {_throw()}. Up elevator: both into the V. Right rudder: the right one down, the left one up",
        "Pull each ruddervator into the V by hand and let go: it must come back at once. Check the CG once more; test glide",
    ]))
    return out
