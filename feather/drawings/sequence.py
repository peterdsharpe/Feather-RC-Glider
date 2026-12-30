"""
The build sequence of a design, for the drawing package's notes: `build_sequence(params, perf)` gives its steps, with the
design's own numbers from the modules that size the parts (`feather.cad`), so that every sheet says the same.
"""

import json

import numpy as np

from feather import constructions as con
from feather import design as d
from feather import geometry as geo
from feather import hardware as hw
from feather.cad import bom, builtup, jig, nesting, pod, tail, wing_mount

MM = 1e3
CG_TOLERANCE = 1.0  # [mm] (judged: about 0.5% of the mean chord of static margin)
LW_PLA_START = "Start at 250 C, 45% flow, 40 mm/s, fan off, no retraction (judged, after ColorFabb's data sheet: each printer differs)"
PLA_START = "210 C, 0.15 mm layers, 100% infill (judged)"
TRIAL_RIB = 60.0  # [mm] Behind the spar, where the trial rib's weight hangs (judged: nearer than the tail's end, which folds sideways first); and its stubs of cap
GLUE_ROOM = 20.0  # [mm] That the wing's mount is slid aft of its place while the boom gets its glue (judged)
TRIAL_ARM = 60.0  # [mm] From the trial root joint to each support (judged: with no D-box to hold them, longer caps fold sideways first)
PARTS = ("Wing", "Pod and boom", "Tail, hinges and horns", "Linkage", "Balance, then glue the wing's mount", "First flight")  # Of the build, in their order: the linkage before the balance, for it weighs behind the CG
WIND = 0.5  # Of the glide's speed, the most for a first flight (judged: it always makes headway home, and a gust as strong leaves it under the fastest glide checked)
HAND = 1.8  # [m] Over the ground, of a launch (judged)
STICK, SHRINK = 100, 140  # [deg C] of the iron, to tack the film's adhesive and to shrink the film (judged, usual for both; their labels win)


def balance(params) -> dict:
    """The target CG x [mm, aft of the wing root's leading edge] and what sets it: `slide` (forward, aft) [mm] of the wing
    on the boom before its mount is glued, `per_slide` [mm] the CG moves the other way, relative to the wing, for 1 mm of
    it, and `battery` [mm], what the cell's travel gives either way."""
    dsn = d.make_design(params)
    masses = {k: float(v.mass) for k, v in dsn.mass_props.items()}
    total = sum(masses.values())
    kind = params["wing_construction"]
    wing = sum(m for k, m in masses.items() if k.startswith("wing_")) * (1 + hw.wing_glue_fraction[kind]) + hw.wing_joint_mass[kind]
    return dict(x=float(dsn.mass_props_TOGW.x_cg) * MM, slide=wing_mount.slide_range(params), per_slide=1 - wing / total,
                battery=masses["battery"] / total * geo.battery_slide * MM)


def balance_text(params) -> str:
    b = balance(params)
    fore, aft = b["slide"]
    return (f"CG {b['x']:.1f} mm aft of the root's leading edge, +/-{CG_TOLERANCE:g} (judged), battery at mid-travel. The wing slides "
            f"{fore:.0f} mm forward to {aft:.0f} mm aft of its drawn place: each mm aft brings the CG {b['per_slide']:.2f} mm forward on "
            f"the wing, so {-aft * b['per_slide']:+.1f} to {fore * b['per_slide']:+.1f} mm; the battery's travel then gives "
            f"+/-{b['battery']:.1f} mm")


def screws_text(params) -> str:
    """The wing's two screws, in words."""
    m = wing_mount.layout(params)
    return " and ".join(f"M{wing_mount.screws[k]['d']:g} x {m['sold'][k]:g}{wing_mount.cut_text(m, k)} {where}" for k, where in (("rear", "ahead of the spar"), ("front", "behind the leading edge"))) + ", nylon, from above, with a flat screwdriver"


def hold_text(params) -> str:
    """Where to hold the airplane, and where not (an audit's figures, 2026-12-30)."""
    x0, x1, _ = wing_mount.layout(params)["grip"]
    return (f"Hold it, and launch it, by the grip under the wing, x {x0:.0f} to {x1:.0f}, between thumb and finger. NOT by the pod (its shell cracks at about 120 g of pinch), the nose between riblets (150 g of a fingertip), "
            "the trailing edge, the ribs' tails or the film. To carry it, the other hand under the spar")


def flight_limits(params, perf) -> dict:
    """The speeds [m/s] not to pass in flight, from where the page has its own: `checked`, the fastest glide the optimizer trimmed, `dive` (both `perf`'s), and `maneuvering`, the fastest at which full up
    elevator stays within the spar's limit (`structures.full_elevator`; NaN if none)."""
    from feather.analysis import structures

    key = json.dumps(params, sort_keys=True, default=lambda v: np.asarray(v).tolist())
    if key not in _MANEUVERING:
        _MANEUVERING.clear()
        _MANEUVERING[key] = float(structures.full_elevator(d.make_design(params))["maneuvering_speed"])
    return dict(checked=float(max(perf["envelope_speeds"])), dive=float(perf["dive_speed"]), maneuvering=_MANEUVERING[key])


_MANEUVERING = {}


def trim_clicks(params, perf) -> dict:
    """The transmitter's trim about the glide's, from the design's trimmed glides: `step` [deg of the ruddervators] of a click, the clicks `down` (out of the V) that make it fly 10% faster and `up` that
    make it 10% slower, and `most`, the clicks down to its last trimmed glide."""
    glides = sorted({(float(v), float(e)) for v, e in [(perf["speed"], perf["elevator"]), *zip(perf["envelope_speeds"], perf["envelope_elevators"]), *zip(np.ravel(perf.get("polar_speeds", [])), np.ravel(perf.get("polar_elevators", [])))]})
    speeds, trims = np.array(glides).T
    step, at = float(tail.pushrod_loads(params, perf)["step"]), lambda ratio: float(np.interp(ratio * perf["speed"], speeds, trims))
    return dict(step=step, down=max(1, round((at(1.1) - at(1.0)) / step)), up=max(1, round((at(1.0) - at(0.9)) / step)), most=int((trims.max() - at(1.0)) / step))


def full_throttle_heat(params, perf) -> float:
    """What stays as heat in the motor, the ESC and the leads [W] at full throttle, at the speed of the design's own climb. The one number for it: the notes and the page."""
    from feather.analysis import mission

    s = mission.powertrain(1.0, perf["climb_speed"], battery_resistance=hw.battery(params)["resistance"], folding=params["folding_propeller"])
    return float(s["motor_voltage"] * s["motor_current"] - s["shaft_power"])


def linkage_text(params=None) -> str:
    """What the linkage is, in one line, on every sheet."""
    return "a carbon pushrod a side"


def throw_text(params, perf=None) -> str:
    """The ruddervators' throws and how far the servo moves each pushrod for them, from its center, where the ruddervator is in the plane of its
    fixed panel (`tail.rod_travel`)."""
    into, out = tail.rod_travel(params, 0.0)
    trim = float((perf or {}).get("elevator", np.nan))
    way = f"; the glide's trim, {abs(trim):.1f} deg {'out of' if trim >= 0 else 'into'} the V, is {abs(tail.rod_slide(params, -trim)):.2f} mm {'aft' if trim >= 0 else 'forward'}" if np.isfinite(trim) else ""
    return (f"+/-{tail.travel:g} deg from the fixed panel's plane, where the servo is centered: it draws the rod {into:.1f} mm forward to full throw into the V, and pushes it "
            f"{out:.1f} mm aft to full throw out{way}")


def _sheet(sheets, title) -> str:
    """How a step names a sheet: by its number, if the drawings know it."""
    return f"sheet {sheets[title]}" if title in sheets else f"the sheet \"{title}\""


def _by_hand(params) -> dict:
    """What joining the halves needs of the parts' numbers: `way` (how far out and how far aft [mm] the left half starts, to
    slide on along its caps), `support` (the proof load's: the rib's number, y [mm] and moment [N m]) and `mass` [g]."""
    brace, v, proof = builtup._brace(params), builtup.slide_direction(params), builtup.proof_load(params)
    out = np.ceil(brace["y1"] + 5)
    return dict(way=(out, out * v[0] / v[1]), i=int(np.argmin(np.abs(builtup.rib_stations(params) - proof["y"]))), y=proof["y"],
                moment=proof["moment"], mass=proof["mass"] * 1e3)


def rib_moments(params, perf) -> np.ndarray:
    """The ultimate moment [N m] of each rib's tail at the spar, from the optimizer's aft load (`structures.rib_beams`' 'dive')."""
    ribs = builtup.rib_stations(params) / builtup.rib_stations(params)[-1]
    share = np.r_[0.5, np.ones(len(ribs) - 2), 0.5]  # Of a bay, that each carries
    return np.interp(ribs, np.asarray(geo.wing_stations(params), float), np.asarray(perf["aft_moment_ultimate"], float)) * builtup.rib_stations(params)[1] / MM * share


def _trial_rib(params, perf, sheets) -> str:
    """A rib's joint at the spar, loaded until it breaks."""
    r = builtup._build(params)["extra"]["ribs"][1]
    lap = r["body"]["joint"][1][0][-1, 0] - r["body"]["x_rib_caps"]
    text = (f". Next the trial of a rib's joint at the spar, with the trial rib: its nose and tail over and under two {TRIAL_RIB:.0f} mm stubs of spar cap with a stub of web between, the top rib cap in one length and the bottom one on a joint strip with "
            f"{lap:.0f} mm of slow epoxy, as on {_sheet(sheets, 'Detail: rib joint')}. Glue the nose's flat side to the edge of a board, to {builtup.JOINT_STEP:.0f} mm short of the spar, the rib upside down, for the air bends the tail up")
    if not perf or "aft_moment_ultimate" not in perf:
        return text + f"; hang weight {TRIAL_RIB:.0f} mm behind the spar, where the load follows from the design's (feather.analysis.structures.rib_beams)"
    from feather.analysis import structures

    most = float(rib_moments(params, perf).max())
    grams, share = most / (TRIAL_RIB / MM) / hw.g * 1e3, structures.rib_joints(params, [most] * 2, [most / (TRIAL_RIB / MM)] * 2)
    return (text + f". Cured, hang weight from the tail {TRIAL_RIB:.0f} mm behind the spar, a finger's breadth of tape on either side to keep it from folding over. It passes if it carries {np.ceil(grams):.0f} g, the most any rib bears at the ultimate load; "
            f"go on until it breaks, and note where: the lap should part at about {grams / share['lap'][1]:.0f} g, the strips lift at their bends at about {grams / share['kink'][1]:.0f} (judged strengths). Under {np.ceil(grams):.0f} g, no wing with this joint")


def _trial_joint(params, sheets, perf=None) -> str:
    """What to try before the wing is built: the judged limits of its shape, and a root joint loaded until it breaks."""
    kind, brace = params["wing_construction"], builtup._brace(params)
    sv = con.settings_of(params)
    knife = (f"Trial cuts, before any mat: with the knife blade, on a spare 1/{round(0.0254 / sv.rib_sheet)} in sheet, rib 1 (R01N, R01T) and four riblets, the rest of their mat hidden in Design Space. Nearly every piece is narrower "
             f"than the {hw.cricut_piece_min * MM:.0f} mm that Cricut advises. If they crush or tear: a new blade, the sheet's back taped all over, more passes. If they still do, cut by hand along a straightedge or a template: the ribs "
             f"from {_sheet(sheets, 'Ribs, full size')}, the rest from the mats' own drawings (cut/, SVG), printed at full size"
             + (f". The D-box's {sv.dbox_sheet * MM:.1f} mm balsa is not on Cricut's list at all: try one gusset or strip of it, or cut its long sheets by hand from templates/" if not nesting.on_cricuts_list(sv.dbox_sheet * MM) else "") + ". Then "
             if kind in ("A", "A'") else "")
    pieces = ([f"sheet a short balsa leading edge as the steps below do, and sand it round to the root's nose gauge (jig_nose_gauge_00, radius {jig.nose_radius(params, 0.0):.2f} mm)"]
              if kind in ("A", "A'") else []) + (
        [f"cut a rib tail down to {hw.rib_tail_depth_min * MM:.1f} mm"] if kind in ("A", "A'", "H") else [])
    root = builtup.station(params, 0.0)
    into = brace["bond_area"] / min(brace["thickness"], root.cap_width)  # Of a straight joint with the swept one's glue on each cap
    needed = builtup.FITTING_FACTOR * 2 * brace["moment"] / (TRIAL_ARM / MM) / hw.g  # [kg]
    deep = builtup.brace_trial_depth(params)
    # The trial's caps lie closer together than the wing's, so that a weight pulls harder on their glue
    apart = (deep + 2 * builtup.BRACE_GLUE + root.stack) / (root.h_web + root.stack)
    breaks = sorted([(brace["plate_margin"], "the plate", f"{builtup.BRACE_STRENGTH / 1e6:.0f} MPa"),
                     (brace["bond_margin"] * apart, "the glue", f"{builtup.BRACE_BOND_STRENGTH / 1e6:.0f} MPa")])
    expected = " and ".join(f"{part} {'at' if k else 'first, at'} about {needed * margin:.1f} kg (at {strength}, judged)" for k, (margin, part, strength) in enumerate(breaks))
    return (f"Before the wing, trials in spare stock. {knife}{('; '.join(pieces) if knife else '; '.join(pieces).capitalize()) + '. ' if pieces else ''}Then a trial root joint, straight, its plate as weak as the real one's: a piece of the "
            f"brace's {brace['thickness']:g} mm plate {2 * into + 1:.0f} mm long, its edges square, {deep:.2f} mm deep, as the brace is at its middle, its weakest. Two stubs of spar, each "
            f"{TRIAL_ARM + 20:.0f} mm of cap over and under a hardwood strip {root.cap_width:.0f} mm wide and {deep + 2 * builtup.BRACE_GLUE:.2f} mm deep, their ends 1 mm apart, the strip short of them by {into:.1f} mm, "
            f"where the plate is glued between the caps as in the wing (the real joint's {brace['bond_area']:.0f} mm^2 on each cap). Cured, lay it on supports "
            f"{TRIAL_ARM:.0f} mm either side of the gap and hang weight from its middle until it breaks. It passes if it carries {needed:.1f} kg, the ultimate load ({brace['moment']:.2f} N m, times "
            f"{builtup.FITTING_FACTOR:g} for a fitting). Expect {expected}: note which broke, and at what. The {builtup.BRACE_BOND_STRENGTH / 1e6:.0f} MPa is a mean over the bond: its ends carry more, so a longer brace "
            f"would add little. If it breaks under {needed:.1f} kg, do not build the wing with this joint"
            + (_trial_rib(params, perf, sheets) if kind in ("A", "A'") else ""))


def _fit_coupon() -> str:
    return (f"Before the rails, print jig_fit_coupon: five pockets, 0 to 0.2 mm wider than the rib sheet, the notch at 0. Try the trial rib's tab in each: the snuggest that takes it without force must be the middle one, "
            f"{jig.FIT:g}, which the rails' pockets have. If it is another, set the slicer's XY compensation of holes by the difference and print it again; only then the rails and the rest of the jig (jig/printed/)")


def _twist_text(params) -> str:
    """The twist's tolerance, as light under each rib's gauge."""
    light = [g for g, _ in jig.twist_light(params)]
    return f"{jig.TWIST[0]:g} deg at each rib, {jig.TWIST[1]:g} at the most (judged): a wedge of light of " + ", ".join(f"{g:.2f}" for g in light) + " mm at the one end of the gauge, root to tip, and twice that"


def _strips_text(params, sheets) -> str:
    n = len(builtup.te_splices(params)) + 1
    return (f"TE strip on its rest: {n} straight lengths, one a bay, their ends mitred to the table on {_sheet(sheets, 'Detail: edge strips')}, to meet under each inner rib; a touch of CA at each mitre. It never bends "
            "edgewise")


def _wing_ribbed(params, sheets) -> list:
    kind, box = params["wing_construction"], params["wing_construction"] != "H"
    brace, hand, t_rc = builtup._brace(params), _by_hand(params), params["rib_cap_thickness"] * MM
    y0, y1, y2 = builtup.web_span(params)
    i = jig.joining_rib(params)
    y_stand = jig.to_airplane(params, float(builtup.rib_stations(params)[i]), jig.datum_z(params))[0]
    cant = params["wing_dihedral"]
    wedge = f", then the sanded wedge from y {y1:.0f} to {y2:.0f}" if y2 > y1 + 1 else ""
    fit = (f"Cut two braces alike to the outline on {_sheet(sheets, 'Detail: root joint')} (templates/), their edges square: the brace leans as the caps do, so no edge needs a bevel. Glue each to the back of a printed root block, slow epoxy, both abraded, their middles in line: "
           "the block's back holds it at its lean. Check each with the top cap dry in its notches: it slides in from the root, "
           "along the caps, and stops with its middle at the root's face; sand the block where it binds. The better one is the wing's; the other, sanded to go in with one wrap of thin release film, taped to it, is the dummy. "
           "No wax: the caps' faces there carry the wing")
    slot = (f"In the RIGHT half, the tape off the caps' abraded ends, the brace goes between them, its block on the bottom sheet and against the LE strip, half of their {2 * brace['arm']:.0f} mm standing out through the fence's notch: slow epoxy, no CA, on all that touches, "
            "the brace's bottom edge now and its top edge when the top cap goes on. In the left half the dummy in its film keeps their place")
    bare = sorted({p.name[7:9] for p in builtup.parts(params) if p.name.startswith("gusset_")})  # The ribs outboard of the web
    bare = f"rib{'s' if len(bare) > 1 else ''} {' and '.join(bare)}" if bare else ""
    corner = (f". Gussets (G) of {bare}, once the top cap is on: from behind, flat in the corners of tail and caps, halfway up, their front edge in between the caps to the wedge as far as they leave room; CA along tail and caps"
              if bare else "")
    butts = f" ({bare}, outboard of the web, have no notch: their front end butts on the caps' aft edges and waits for its gussets)" if bare else ""
    gusset = ". Root gusset (RG) on edge behind the brace, from the web and the caps to the root rib's face: that rib's tail reaches no web"
    lift = ("Off the jig only when all of it has cured: slide the root fence away first (the root rib's pockets are open on its side), "
            "peel the tapes, and lift the half straight up by the spar at both ends: nothing hooks under it. Draw the left half's dummy out along the caps")
    if box:
        steps = [
            f"Cut the parts (cut/). Abrade the inner face of all four spar caps over their last {np.ceil(brace['arm']) + 3:.0f} mm at the root, 240 paper, wipe them with alcohol and tape over them: the brace is glued there, and later nothing reaches them. A mat's wood is two sheets of {hw.balsa_sheet_width * MM:.0f} mm and one cut to {min(nesting.SHEETS) * MM:.0f}, {hw.cricut_wood[1] * MM:.0f} long: no wider, or it passes under the star wheels. Tape the plan (templates/board_plan.pdf) to a board flat to 0.2 mm; on it the two rails, the D-box's "
            "cradle (packing tape on its top: glue lets go), the TE rest, and last the root fence, its face on the plane of symmetry",
            "Bottom D-box sheets first: wet them, lay them in the cradle, front edge against the shelf, sandbags on, and let them dry "
            "there, so that they lie in it with no force. Tape their front edge to the shelf, short of its notches; glue their joints",
            f"Before the bottom spar cap, the joint strips, one at each rib: rib cap carbon, cut to the table on {_sheet(sheets, 'Detail: rib joint')}. Each lies on the sheet along its rib's line, in line with the rails' pockets, its front end {builtup.JOINT_NOSE:.0f} mm behind the LE strip's place (the root's {builtup.ROOT_STRIP:.0f} mm ahead of the spar cap's) and its aft end "
            f"standing out behind the sheet; wet the spot where the spar cap will cross it, press it in there with a thumbnail, flush ({t_rc:.2f} mm), and fix it with CA once dry. Then glue the bottom spar cap on sheet and strips, flush with the sheet's aft edge, under a sandbag. " + _strips_text(params, sheets),
            f"Rib tails down into the rails, dry, their notch on the cap, their front end's lower edge on the joint strip{butts}; the root rib leans {cant:.2f} deg outboard, its face on the fence; the tip's is two laminated, with a gusset flat in its corner with the TE strip. "
            "No light between any rib and its gauge: if there is, find what lifts it. Only then thin CA, on the joint strip, the cap (the root rib, clear of it, waits for its gusset) and the TE strip",
            "Chamfer the LE strip's lower front corner to the bottom sheet's inside, about 1 mm back from its front face, before it goes in. On the sheet, glued: the LE strip, its front face "
            f"{con.settings_of(params).dbox_sheet * MM:.1f} mm behind the leading edge, the rib noses, each along its joint strip (the root has none: the block goes there), the bottom riblets, each in line with its notch in the cradle's shelf ({_sheet(sheets, 'Wing half plan')} has their y). Crack the strip half through where it turns ({_sheet(sheets, 'Detail: edge strips')}), CA in the crack",
            fit,
            f"Web pieces on the bottom cap against the web squares, from y {y0:.0f} (the brace's end){wedge}. " + slot + gusset + ". Root fillet (RF) flush with the top sheet's aft edge, once that is on: it lies on the root gusset and closes the corner over the brace, for the film to be glued to",
            "Top cap into the notches: slow epoxy on the brace's top edge and 5 mm past its end, CA on the web beyond" + corner + ". Top riblets between LE strip and cap, over the bottom ones, up against a straightedge laid across two ribs. Top rib caps, each in one length "
            f"from the TE strip, over the spar cap, to {builtup.JOINT_NOSE:.0f} mm behind the LE strip (the root's only {builtup.ROOT_STRIP:.0f} mm past the spar cap, on the block): their aft ends sanded to a scarf and lapped on the TE strip, the rest down in the ribs' edges, which are cut lower for them from {builtup.JOINT_RAMP:.0f} mm behind the spar cap on; CA all along, on the spar cap too. "
            "They carry the tails' load past the spar: no gap under them",
            "Before the box is closed, chamfer the LE strip's upper front corner to the top sheet's inside: a sanding block along the span, lying on the rib noses' and riblets' top edges, "
            "until the strip carries on their curve, about 1 mm back from its front face. Take nothing off the ribs, nor off the bottom sheet's front edge. The top sheet then lies on the strip without a step",
            f"Close the box on the jig: wet the top sheets, form them over the frame under sandbags, rub them down where each rib cap crosses the spar cap, so that they take up its thickness (what stays proud there is {t_rc:.2f} mm at the most), let them dry; then glue them to LE "
            "strip, ribs, riblets and cap (aliphatic: time to place them), the front edge taped to the shelf, sandbags end to end: they "
            "press the box down into the cradle, which holds the built-in twist until the glue has cured overnight",
            lift + ". The closed box holds the twist now",
            f"Let the leading edge's rod in, off the jig, the half in soft foam: trim the two sheets' front edges flush with each other, file a groove {hw.cap_stocks[hw.leading_edge_rod]['width'] * MM:g} mm wide and deep along the seam with a folded strip of 240 paper, "
            "wick the carbon rod in with thin CA, in lengths that butt where the edge turns. It takes the knocks of grass stems that the bare balsa would dent at. Then sand the nose round until the paper just touches the rod, never into it (carbon dust: a mask), 240 paper on a soft block, in strokes along the span, working from both surfaces to the front. "
            "At each rib the nose gauge with that rib's notches (one more than its number; turned over for the left half) goes on square to the chord, to its bottom, with no light round it. Radius, root to tip: "
            + ", ".join(f"{jig.nose_radius(params, y):.2f}" for y in builtup.rib_stations(params)) + f" mm. Sharper than {hw.leading_edge_radius_min * MM:.1f} mm it dents and stalls abruptly; blunter, it sinks faster. "
            f"First try the gauges themselves: a drill's shank of {jig.nose_drill(params):.1f} mm must reach the bottom of the slot, or clear it with a needle file",
        ]
    else:
        ahead = jig.CLEAR + 4
        steps = [
            "Hot-wire the nose cores (hotwire/); keep the lower offcuts: they are the cradles. Tape the plan to a board flat to 0.2 mm; on "
            f"it the rails and the TE rest (the root fence waits); the cradles in line {ahead:.0f} mm AHEAD of their places, lined with release film",
            f"Join the nose panels in the cradles; glue the web upright on their aft face from y {y0:.0f} (the brace's end){wedge}. Relieve the foam where the brace stands",
            fit.replace("until each slides in from the root, along the caps,", "until each slides in from the root between two offcuts of cap held on the web,"),
            f"Abrade the inner face of both spar caps over their last {np.ceil(brace['arm']) + 3:.0f} mm at the root, for the brace, and tape over it until then. The caps go under the glass, so nose, caps and glass cure in one go. Cut the cloth (templates/: {bom.cloth('glass', full=True)}); wet it on film with as "
            f"much laminating epoxy as makes it weigh {hw.glass_ply['areal_density'] / hw.skin_cloths['glass'][0]:.1f} times as much, blot it, and lay it in the cradles. Slow epoxy on the bottom cap: on the cloth's lower aft edge. "
            "Down on it the nose with its web; the top cap, epoxied, into its step. " + slot.replace(" through the fence's notch", ""),
            "Wrap the cloth round the leading edge to the top cap's aft edge; film over it; a turn of release tape round both caps every "
            "50 mm holds them on the web; sandbags end to end. Overnight: it sets at the model's twist, which the cradles hold. Trim the "
            "aft edges and the root",
            _strips_text(params, sheets) + f". Rib tails down into the rails; the root rib leans {cant:.2f} deg outboard. Then slide "
            f"nose and cradles together {ahead:.0f} mm aft to their lines: the ribs' fronts enter between the caps and meet the web. Push the root fence in "
            "against the root rib, its notch over the brace. No light between any rib and its gauge; then glue" + gusset + corner,
            "Top rib caps, their aft ends sanded to a scarf, lapped on the TE strip",
            lift,
        ]
    stand = min(jig.twist_light(params)[k][1] for k in (0, i))
    tabs = [sum(rear) / 2 - sum(front) / 2 for front, rear in (jig.rib_tabs(params)[k] for k in (0, i))]
    steps += [
        "The other half the same way, on the plan's left pages, the parts named _L and a second board: both jigs stand until the film is on",
        f"Dry-fit the halves. The left one slides onto the brace ALONG ITS SPAR CAPS, at the dihedral, not square to the root: start it {hand['way'][0]:.0f} mm "
        f"out and {hand['way'][1]:.1f} mm {'aft' if hand['way'][1] >= 0 else 'forward'} of home. Sand the block or file the brace where it binds, until the root ribs meet",
        f"Join, standing on the tabs, on a flat surface at least {bom.joining_length(params) / MM:.2f} m long (a table; a straightedge laid along it, and across it at each stand, finds no hollow over {stand:.2f} mm, or shim the stands with paper: that much between tabs {min(tabs):.0f} mm apart, the narrowest stand's, is {jig.TWIST[0]:g} deg): the root block at its middle, a tip stand each side under rib {i:02d}, its middle "
        f"{y_stand:.1f} mm from the plane of symmetry. Peel the tape off the left caps' abraded faces and wipe them; abrade the brace's edges. Slow epoxy, no CA, on the brace's top and bottom edges, inside the left "
        "caps, round the block, on the left sheets' inside there and on the root ribs; slide the left half on, in the hands, then set both down. Both root ribs' tabs in the block's pockets, and no gap under any tab on the stands: a gap is twist. "
        "Clothes-pegs on the root ribs; overnight. Then the wing's two screw holes: drill 2.2 mm in front and 3.2 mm behind up through the block's own holes, square to the bottom sheet's crease, through both sheets; countersink from above by hand until each head lies flush, "
        "its rim on the block; thin CA round the edges",
        f"The twist, first check, the joint cured and the wing still on its stands: no gap over {jig.twist_light(params)[i][1]:.2f} mm under either tab of rib {i:02d}, on either side, with both root ribs down in the block. Up to twice that, note the side and the way: "
        "the film's last shrinking takes it out. More, and the joint is made again",
        f"Splices and bottom rib caps, half by half, the wing on its back in soft foam. Cut the tabs off at their marks. A splice on each joint of the TE strip, its middle on the joint, slow epoxy, both faces abraded, its corners sanded off to the strip's own outline beforehand, so that no film or finger catches there ("
        + builtup.splice_note(params) + "). Bottom rib caps on, a touch of slow epoxy at both ends: their aft ends scarfed and against the splice (the root's and the tip's lapped on the TE strip)" + (", their front ends on the ends of the joint strips, both abraded: that lap carries the tail" if box else "") + ". Low-tack tape holds them. At once, "
        f"before it sets, turn the wing over and lay the half in its jig, the front rail and the TE rest on the board, the root fence off it, the other half propped at its tip rib and at mid-span. The top cap alone springs each tail: now the rest holds it at its height. Film on the rest, and in its pocket under each splice a slip of {jig.SPLICE_ROOM:g} mm foam tape, which presses it up; film and a slip of soft foam on the front rail "
        "under each cap's front end; sandbags on the spar and, small ones, on the TE strip at each rib. Overnight; then peel the tape and run thin CA along each cap. The twist, second check, once both halves have their caps, each lying in its cradle by its own weight: "
        + _twist_text(params),
        f"Proof-load the joint before covering: the wing right way up on two foam blocks under the spar at rib {hand['i']:02d} each side, y {hand['y']:.0f} mm; hang {hand['mass']:.0f} g "
        f"for a minute from an M3 x 20 steel screw put down through the block's rear hole, a nut and a wide washer under it, a loop of cord above the washer: where the airplane hangs in flight, and clear of the root ribs. That is the limit load's {hand['moment']:.2f} N m. A creak, or a tip that does "
        "not come back to its height, and the joint is not to fly",
    ]
    if box:
        steps.append(f"Seal the bare D-box: sand it, one thin coat of clear nitrate dope thinned 1:1 outside, {hw.dbox_sealer_areal_density * 1e3:.0f} g/m^2 dry "
                     f"({builtup.sealer_mass(params) * 1e3:.1f} g on the wing); let it dry in the cradle")
    up = 2 * jig.half_span(params) * np.sin(np.radians(cant)) * np.cos(np.radians(cant))
    aft = f"the {'top sheet' if box else 'glass'}'s aft {builtup.FILM_GLUE_MARGIN:.0f} mm, over the spar cap"
    iron = (f"The film's adhesive goes on the frame's edges only: {aft}, the TE strip, the root and the tip rib; let it dry, then iron the film on at about {STICK} C and shrink "
            f"at about {SHRINK} C (judged: the labels win; try both on scrap). The jig is LW-PLA, which softens near 60 C" + ("" if box else ", and its cradles are foam, which melts") + ": iron the film on with the wing off it, each half on a folded towel")
    cool = ("For the shrinking the half lies in its cradle again, which holds the twist: sandbags on the nose, from its front edge to the spar. First take the TE rest and the rear rail off the board, and lay card and a folded cloth over the front rail and the "
            "cradle's aft edge, under the open bays. The iron stays behind the spar cap, never over the cradle, and moves on after a second or two; the sandbags stay until the film is cold")
    if kind == "A'":
        steps += [
            f"Bottom film first. Turn the wing over, each D-box on soft foam blocks under the ribs. Brush heat-activated adhesive on the bottom sheet's aft {builtup.FILM_GLUE_MARGIN:.0f} mm, over the spar cap, on the TE strip "
            f"and the WHOLE length of every bottom rib cap: over the hollow the shrunk film pulls off each with about {builtup.film_pull(params):.1f} N per m of rib. Iron the "
            "film on the sheet's aft edge, press it into the hollow along each rib, middle first, then on the TE strip. Try it on a spare rib first",
            "Shrink it as it lies, the bottom up, where the iron reaches it, only until it is flat, keeping 5 mm off the ribs, so that their glue stays cold",
            "Turn it back. Cover the top aft of the spar, both halves, before either is shrunk. " + cool + ". Shrink the top so; then finish top and bottom in turns, a little "
            "at a time. Sight both halves' ribs in line after each: a twist comes out with heat on the other side",
        ]
    else:
        steps.append(iron)
        steps.append("Cover the top aft of the spar with Mylar, both halves, before either is shrunk; the bottom stays open. " + cool + f". Shrink the two in turns, a third of the way each time: one drawn tight alone would pull the root joint, and the wing would come out with two different twists. With one half in its cradle the other's tip stands {up:.0f} mm up: prop it at the tip rib and at mid-span")
    steps.append(f"The twist, last check, the film cold: each half in its cradle by its own weight, sandbags, card and cloth off, the gauge at every rib, on the front rail and the board. {_twist_text(params)}. Over it, twist the half by hand past the "
                 "design's angle the other way, as much again as it was off, have it held or weighted so, and go over the film with the iron, off the jig, until it is tight; let it cool, and check again. What does not come out in three goes is in the D-box: note it, and trim the "
                 "airplane for it only if both halves are within the most" if box else
                 f"The twist, last check, the film cold: each half's nose in its cradles by its own weight, the front rail back in its place, the gauge at every rib. {_twist_text(params)}. Over it, shrink the film again with the half held twisted the other way")
    return steps


def _wing_molded(params) -> list:
    brace = builtup._brace(params)
    return ["Hot-wire the cores in three passes (top, bottom, the slot); join the panels",
            f"Lay the caps and web in the slot, the web from y {brace['y1']:.0f}: the brace's place stays open",
            "Bag the skins on the Mylar mold sheets, the cores in their cradles on a flat board, which hold the twist; cure",
            "Demold, trim the TE and flash. Epoxy the brace into one half, slide the other onto it along its caps, and join them in their cradles on the V-blocks and "
            "the tip stands; overnight"]


def _tail_skins(params, sheets) -> list:
    """The layup of the V-tail's skins, if it has any."""
    skin = hw.vtail_skins.get(params.get("vtail_skin"))
    if skin is None:
        return []
    name = params["vtail_skin"]
    dry = hw.skin_cloths[name][0]
    core = params["vtail_sheet_thickness"] * MM
    a, b = tail.taper_line(params)
    back = f"{a:.1f}" if abs(a - b) < 0.05 else f"{a:.1f} (root) to {b:.1f} (tip)"
    return [f"For each panel cut a {core:.2g} mm {params.get('vtail_core') or 'balsa'} blank, its rear edge ON the outline's trailing edge, {tail.blank_margin:g} mm over the outline at the front, the root and the tip; draw the hinge line on it. Before the skins, sand its rear from both faces, evenly from a line {back} mm behind the hinge line, {tail.te_taper:g} ahead of the edge, to {tail.te_thickness:g} mm thick at the edge "
            f"({_sheet(sheets, 'V-tail panel, full size')}), a block on a strip of tape at the line (10 min for both): the plies then close over it to a trailing edge of "
            f"{tail.te_thickness + 2 * skin['thickness'] * MM:.2f} mm. Left square, {tail.panel_thickness(params):.1f} mm thick, it would drag as much as the wing's mount and more",
            f"Skin the blanks before cutting the panels out: for each two plies of "
            f"{bom.cloth(name, full=True)}, cut on the bias (fibres at +-45 deg to the hinge), one for each face, over the rear edge by {tail.blank_margin:g} mm: cured, trim them to the core there, and take no more off",
            f"Wet each ply on a waxed Mylar sheet with laminating epoxy, {(skin['areal_density'] - dry) * 1e3:.0f} g/m^2 of it: weigh the cloth and mix {(skin['areal_density'] - dry) / dry:.1f} times "
            f"that, blot the rest. Core between the two, both faces at once so that it stays flat; between two flat boards under {tail.LAYUP_PRESSURE / 1e3:g} kPa "
            f"their edges at the taper's line and a strip of soft foam over and under the taper (50 g on each cm^2: {tail.LAYUP_PRESSURE * np.prod(tail.blank(params)) * 1e-6 / hw.g:.0f} kg on a panel), overnight. Peeled, it weighs {(hw.vtail_cores[params.get('vtail_core') or 'balsa']['density'] * params['vtail_sheet_thickness'] + 2 * skin['areal_density']) * 1e3:.0f} g/m^2, "
            "or it is too wet"]


def _servos(params, perf) -> str:
    """The servos' test, before anything is built: whether they move the rods far and hard enough, and what the brick draws."""
    into, out = tail.rod_travel(params, 0.0)
    text = ("First the servos, before anything is built: this needs the brick, bound to its transmitter, a charged cell with a multimeter in one lead, calipers and weights. Read the brick's current idle, without the motor: the design counts on "
            f"{hw.avionics_current * MM:.0f} mA in the glide, and much more would mean less climb. Measure each servo's stroke, end to end at full travel: Buzzard publishes none; the tail needs {into + out:.1f} mm, and the horns are made for "
            f"{tail.servo_stroke:g}, the least of servos like it. With less, the throws shrink in proportion. Measure too the hole in its arm (the rods' wire is {tail.wire_diameter:g} mm: bush a wider one with a drop of CA round a "
            f"waxed wire) and where the arm stands, which the drawings put {tail.rod_passage(params)[1]:g} mm either side of the middle, {tail.rod_passage(params)[2]:.1f} above the boom's axis")
    if not perf or "dive_speed" not in perf:
        return text + ". What the servos must push follows from the design's speeds (feather.cad.tail.pushrod_loads)"
    s, grams = tail.pushrod_loads(params, perf), 1e3 / hw.g
    return (f"{text}. The air loads a servo with {s['glide'] * grams:.0f} g in the glide, {s['full'] * grams:.0f} g at full throw at {s['fast_speed']:.1f} m/s and {s['dive'] * grams:.0f} g at the dive speed, {s['dive_speed']:.1f} m/s, at "
            f"the most trim; the bent rod's friction in its guides adds {s['friction'] * grams:.0f} g (judged, {tail.rod_friction:g} times its push on them). Hang {tail.servo_test_load(params, perf):.0f} g, 1.5 times the most of these, from each arm, and see it lifted through the whole stroke, three times. If it is not, the airplane flies, but its dive speed is lower, "
            "as the square root of what they lift")


def _straps(params, perf) -> list:
    """The steps for the glass straps that hold the tail on the boom, and their proof load."""
    size = tail.strap_sizes(params)
    x = tail.strap_stations(params)
    cut = " and ".join(f"{np.ceil(a):.0f} x {b:.0f} mm ({name})" for name, (a, b) in size.items())
    out = [f"Straps, which carry the tail's load past the print (20 min): two pieces of {bom.cloth('glass')}, {cut}, threads along and across. Sand the panels' faces and the print dull, {tail.strap_lap:.0f} mm past the sockets. Fill the step at each "
           f"socket's mouth with a thin fillet of epoxy. The outer one runs from one panel's outer face under the boom to the other's; the inner one from inner face to inner face across the V. Both x {x[0]:.0f} to {x[1]:.0f}, clear of the "
           "hinge's tape. Laminating epoxy, blotted until the weave shows, no air under it anywhere; overnight, the tail hanging free so that nothing turns it. The print softens near 60 C, in a parked car: the glass still holds the tail on, but its angles can creep"]
    if perf and "dive_speed" in perf:
        s = tail.strap_margins(params, perf["dive_speed"])
        limit = s["moments"]["flight"] / 1.5 / (params["vtail_panel_span"] - tail.adapter(params)["tab_tip"] / MM) / hw.g * 1e3
        out.append(f"Proof-load it, the boom held just ahead of the adapter: {limit:.0f} g on each panel's tip in turn, from inside the V and from outside, is the most that the air can do at {perf['dive_speed']:.1f} m/s. Nothing may crack or turn. Some "
                   f"{s['knock_force'] / hw.g * 1e3:.0f} g breaks the panel, outside the straps")
    return out


def _pushrods(params, perf, sheets) -> list:
    """The steps for the pushrods, before the airplane is balanced: the wing's mount still slides on the boom, with the rods in its passages."""
    dsn_x, ahead, (fore, aft) = balance(params)["x"], tail.guide_distances(params), wing_mount.slide_range(params)
    fittings = tail.pushrod_parts(params)
    grams = [p.mass() * 1e3 for p in fittings]
    middle = [float(np.mean(np.asarray(p.path)[[0, -1], 0])) if hasattr(p, "path") else float(p.shape.val().Center().x) for p in fittings]
    whole = float(d.make_design(params).mass_props_TOGW.mass) * 1e3
    moved = float(np.dot(grams, np.array(middle) - dsn_x)) / whole
    loose = tail.loose_guides(params, GLUE_ROOM)
    apart = (f"Leave guide{'s' if len(loose) > 1 else ''} {' and '.join(map(str, loose))} loose until the wing's mount is glued: it slides there" if loose else
             f"The wing's mount, still loose, slides its {fore:.0f} mm forward and {aft:.0f} aft, and {GLUE_ROOM:g} more for its glue, clear of them all")
    guides, trim = tail.pushrod_guides(params), float((perf or {}).get("elevator", np.nan))
    rod = next(p for p in tail.pushrod_parts(params) if p.name == "pushrod_right").length()
    deg = np.degrees(1 / tail.horn_hole_arm)
    first = ", and there the first guide, which stands between it and the pod" if guides[0, 0] < tail.passage_end(params) else ""
    return [
        f"Before the balance, for rods, wires and guides weigh {sum(grams):.1f} g and move the CG {moved:.0f} mm aft; servos and horns are fixed to the boom, so the wing's slide changes no length. The shell's top is off (about 45 min). Two {tail.rod_diameter:g} mm carbon rods, {rod:.0f} mm long. Bend the rear wires ({_sheet(sheets, 'Detail: tail adapter and linkage')}), a Z each, and turn "
        "them into the horns' holes, from the V's middle outward",
        f"Slide the {len(guides)} guides on both rods, in their order on the print's bed, the tall one last; the rods from behind through the wing mount's passages{first}. Lay each rod's end beside its horn's wire, {tail.rod_lap:.0f} mm "
        f"of it, bind them with thread, wet it with thin CA. Glue the guides on the boom, their middles "
        + ", ".join(f"{x:.0f}" for x in ahead) + f" mm ahead of the tail adapter's front edge, front guide first, measured along the boom, not from the wing, which still moves. {apart}. Slow epoxy, all in one line as seen from above. The rods bend up to the horns by themselves, and lean on the last guide: no play there. They must slide by the weight of a few grams",
        f"Servos centered, trims at zero, V-tail mix on. Bend the front wires: a hook through the servo's hole, then a V {tail.adjuster[2]:g} mm high, lying flat. Tape both ruddervators in the plane of their fixed panels, hook in the front wires, bind and CA them to "
        "the rods as they lie. Peel the tape: neither may move",
        f"Throws: {throw_text(params, perf)}. Set them on the transmitter. Up elevator: both into the V. Right rudder: the right one down, the left one up",
        (f"The glide's trim, {abs(trim):.1f} deg {'out of' if trim >= 0 else 'into'} the V, with the transmitter's sub-trim, by a card cut to that angle on the hinge. " if np.isfinite(trim) else "")
        + f"At the field a click of trim is about {trim_clicks(params, perf)['step'] if perf and 'envelope_speeds' in perf else tail.trim_step * deg:.2f} deg. For more, squeeze or open the V in the front wire with flat pliers: 0.1 mm of rod is {0.1 * deg:.1f} deg, and it has {tail.adjuster_range:g} mm either way",
    ]


def _propeller(params, sheets) -> list:
    if not params["folding_propeller"]:
        return ["Propeller, once the motor's direction is checked: press it on the shaft"]
    return [f"Propeller, once the motor's direction is checked ({_sheet(sheets, 'Detail: propeller')}): drill the printed hub to slide on the 1.5 mm shaft; abrade the shaft, slow epoxy, hub against the bell, no "
            "glue on the bell or behind it, overnight. Hold the spinner on it: its two holes must meet the hub's, or drill the hub through them. Blades on their pins, curved face forward, free to fold back by "
            "their own weight; spinner on with its two M2 screws, short of the bell. The motor has no brake, and at a glide's speed the air does not lift a hanging blade: one loop of thin elastic thread round both blades' "
            "roots, just outside the pins, across the spinner, just tight enough to fold both blades from any angle; under power they must still swing out by themselves. Renew it when it slackens. Balance it on the shaft; run it up at arm's length, out of its plane"]


def _first_flight(params, perf) -> list:
    """The last checks, the launch, what the first glides ask of the trim, and the limits."""
    x = balance(params)["x"]
    out = [
        "Range check, outdoors, the airplane whole and its antenna standing as installed: the transmitter in its range-check mode, at the distance its manual gives. Turn the airplane every way, the boom toward you too; no servo may stutter or stop. Again with the motor running, held by the grip, out of the propeller's plane",
        "Failsafe: with the motor running slowly, held so, switch the transmitter off. The motor must stop, and stay off; if not, bind again with the throttle closed. Then transmitter on first, airplane second, always",
        "Controls, seen from behind the airplane, moved at the transmitter: stick back, both trailing edges up, into the V; stick right, the right one down and the left one up; at rest, both at the glide's trim. Wrong, and it does not fly today",
        f"CG once more, the cell that flies in its place against its stop: {x:.1f} mm aft of the root's leading edge, +/-{CG_TOLERANCE:g}",
    ]
    if not perf or "envelope_speeds" not in perf:
        return out + ["Calm air, long grass; launch by the grip, wings level, a little downward, at the glide's speed, which follows from the design's analysis"]
    speed, reach = float(perf["speed"]), HAND * float(perf["LD"])
    t, lim = trim_clicks(params, perf), flight_limits(params, perf)
    pull = f" Above {lim['maneuvering']:.1f} m/s, no full up elevator: it can load the wing past what the spar is sized for." if np.isfinite(lim["maneuvering"]) else ""
    return out + [
        f"Calm air, early or late in the day, over long grass: the wind at most {WIND * speed:.1f} m/s, half the glide's {speed:.1f} (judged). Smoke then drifts, and leaves hang still",
        f"Launch, motor off, into what wind there is: by the grip, wings level, nose a little down. Push it off at {speed:.1f} m/s ({3.6 * speed:.0f} km/h, a slow jog; no throw), toward a spot on the ground some {reach:.0f} m ahead, where its glide from {HAND:g} m ends",
        f"Trim the glide, one change a launch. A click is about {t['step']:.2f} deg of the ruddervators. It stalls (nose up, slows, drops): {t['down']} click{'s' if t['down'] > 1 else ''} down, out of the V, about 10% faster. It dives, or lands fast and short: {t['up']} up, about 10% slower. "
        f"Some {t['most']} clicks down of the glide's trim is its fastest trimmed glide: past that it only dives. If it asks for more than {t['most']} either way, look for a wrong CG or a twist instead",
        f"Power only once the glide is trimmed: half throttle, short, from the same launch, ready to close it. The limits: first flights no faster than {lim['checked']:.1f} m/s, the fastest glide checked; never over {lim['dive']:.1f}, the dive speed.{pull} Nothing on board measures speed: keep well under",
    ]


def print_settings(params, perf=None) -> list:
    """How to print the parts that fly, for the notes: the materials' settings, then each part's place on the bed."""
    heat = f"{full_throttle_heat(params, perf):.1f} W" if perf and "climb_speed" in perf else "several watts"
    box = 4 * (20 - 0.4) * 0.4 * 20 * hw.lw_pla_density * 1e-6
    out = [f"LW-PLA (it foams in the nozzle), 0.4 mm nozzle and line, 0.2 mm layers, foamed to {hw.lw_pla_density / 1e3:.2f} g/cm^3, which every mass here assumes. {LW_PLA_START}",
           f"Check it first: an open box 20 x 20 x 20 mm, one 0.4 mm wall, no floor, must weigh {box:.2f} g; trim the flow, then the temperature. Solid "
           "PLA would make these parts three times as heavy",
           f"Solid PLA (horns, pushrods' guides, propeller hub: foamed, the hub could shed the propeller): {PLA_START}",
           f"Solid PETG (the motor's plate and mount: at full throttle motor, ESC and leads give {heat} of heat, and PLA softens near 60 C, PETG near 80): 240 C, bed 80 C, little fan"]
    how = dict(motor_plate="flat; solid", motor_mount="on its ring; solid, no supports", avionics_mount="slot down, tray up; walls of two lines, solid; supports under the tray's overhang",
               wing_mount="standing on its nose; walls of two lines, the posts and the grip solid; 5 mm brim, no supports",
               pod_shell_bottom="standing on its nose edge; one line, no infill, no floor or roof; 5 mm brim",
               pod_shell_top="as the bottom half", pod_tail_cone="on its wide end; one line; 5 mm brim", pod_hatch="on its front edge, its hooks on supports; one line; 5 mm brim",
               vtail_mount=f"standing on its closed rear end; walls of one line, no infill, its hollows left empty, its walls {tail.adapter(params)['wall']:.1f} mm", vtail_horn="on its foot; solid",
               pushrod_guide="standing on their rear faces, in a row, front to rear; solid")
    if not pod.has_spar_tube(params):
        how["root_block"] = "on its right end; solid, as its dummy (jig/)"
    if params["folding_propeller"]:
        how["propeller_hub"] = "on its flat face; solid"
    return out + ["; ".join(f"{k}: {v}".replace("; ", ", ") for k, v in how.items())]


def build_sequence(params, perf=None, sheets=None) -> list:
    """[(title, [steps])] of the whole airplane, in the order to build it; `sheets`: {title: number} of the drawings' sheets, for
    the steps that name one (without it, by its title)."""
    sheets = sheets or {}
    ribbed = params["wing_construction"] in ("A", "A'", "H")
    boom = params["x_tail"] * MM - pod.boom_front(params)
    out = [("Wing", [_servos(params, perf), _trial_joint(params, sheets, perf), *([_fit_coupon(), *_wing_ribbed(params, sheets)] if ribbed else _wing_molded(params))])]
    out.append(("Pod and boom", [
        f"Boom: {pod.boom_stock(params)}; cut to {boom:.1f} mm from its thick end; dust off, seal the ends with CA",
        f"Bolt the motor to its plate from behind, four M2 x {pod.motor_bolt_length:g} pan heads. NO LONGER ONES: the windings stand right behind the motor's threaded holes, {pod.motor_bolt_length - pod.motor_plate:.1f} mm "
        "from the plate; first turn a bolt in by hand without the plate and count. The leads go back through a window of the plate",
        "Motor mount on the boom, dry first: wrap sewing thread round the boom's end until it goes in snug, up to the four webs, then one drop of thin CA at the socket's rear. No epoxy: after a nose-in, "
        "a twist, or a drop of debonder, takes it off again",
        "Melt the brass inserts in with a soldering iron at about 200 C, flush, a drop of thin CA round each: into the wing mount's top, M2 in front, M3 behind; and an M2 one into the boss of the shell's bottom half, from below, for the hatch's screw, which comes out at every charge",
        "From the boom's tail end slide on the avionics mount, tray up, then the shell's tail cone, its wide end ahead, and the wing mount, grip down and aft (both still free). Avionics mount up against the motor mount's socket, turned level, one drop of CA at its rear. "
        f"Motor's plate on the mount, its two nylon M2 x {pod.plate_screw['length']:g} screws from ahead: they also let the motor off again, spinner off first",
        f"Brick on the tray on {pod.brick_tape:g} mm foam tape, for the solder joints under it; join the motor's leads, check its direction with the propeller off",
        f"Glue one ply of 25 g/m^2 glass on the hatch's outside with thin epoxy, over film, its screw's hole opened again when cured: the airplane lands on it, with the cell {pod.avionics_layout(params)['battery'][2] - pod.shell_curves(params, pod.avionics_layout(params)['battery'][0])[0] + pod.shell_curves(params, pod.avionics_layout(params)['battery'][0])[2]:.1f} mm above",
        f"Shell, bottom half: its rear end into the tail cone, then its front up from below, over the slot and round the boom; one nylon M2 x {pod.shell_screw['length']:g} screw from below into the motor mount. Its hole at the left edge is the antenna's: lead the bare last {pod.antenna['length']:g} mm out through it and leave it standing aft and out at 45 deg, "
        f"away from the carbon boom, which would shade it; never along the boom, never cut. An {pod.antenna_sleeve['length']:g} mm sleeve of PVC insulation, off hook-up wire, goes round it in the hole, a drop of CA to the shell",
        f"Shell, top half: its rear end into the cone, then its front down over the lip; one nylon M2 x {pod.shell_screw['length']:g} screw from above. With both halves on and level, tack the cone to the boom with a drop of thin CA at its "
        "rear edge; take the top off, and run CA round inside. No half is ever glued: screw out, front up past the spinner's rim, and forward out of the cone. Leave the top off until the pushrods are in",
        "Battery, whenever it needs charging or swapping: the hatch's one screw out, its rear end down, then 2 mm aft, its two hooks out of the front edge, and down; slip both rubber bands off their hooks, the cell drops out. Back in: plug it, lead and plug up beside the slot behind the brick; "
        "cell against its balsa stop; both bands under it and over their hooks; hatch, hooks first, and its screw. The bands and the stop hold the cell, the hatch only the air out: "
        "shake the airplane, and tap it nose down on a cushion, with the hatch off: the cell may not move",
        *_propeller(params, sheets),
    ]))
    out.append(("Tail, hinges and horns", [
        *_tail_skins(params, sheets),
        f"Cut the panels (templates/, or {_sheet(sheets, 'V-tail panel, full size')}, 1:1) and part them at the hinge. Bevel the ruddervator's leading edge {tail.bevel:g} deg back from "
        f"its OUTER face, {tail.bevel_width(params):.1f} mm at the inner one",
        f"Lay both pieces outer face up, {tail.hinge_gap:g} mm apart, and tape them there, on that face only: tape on both would have to stretch. "
        f"Swing it {tail.travel:g} deg either way: it must fall freely",
        "Sand the panels' front edges to a half circle, but not the tabs', and the tips just until they are no longer sharp (10 min); a wipe of thin epoxy on the bare foam. Leave the trailing edges, but for whiskers",
        f"Drill the horns' holes to {tail.horn_hole_diameter:g} mm: the wire must turn in them without shake, as {tail.hole_play:g} mm is {tail.hole_play * np.degrees(1 / tail.horn_hole_arm):.2f} deg of the tail. Glue them on the inner faces (inside the V), their "
        "foot just behind the bevel, the hole over the hinge",
        "Glue the panels' tabs into the adapter's sockets: the print sets both their angles. Slip the adapter on the boom, its end at the bore's bottom. "
        f"With the wing screwed on as in step {PARTS.index("Balance, then glue the wing's mount") + 1}.1, sight from behind: "
        "turn the adapter until both panels stand alike to the wing; glue, slow epoxy all round the boom",
        *_straps(params, perf),
    ]))
    loose = tail.loose_guides(params, GLUE_ROOM)
    out.append((f"Linkage: {linkage_text(params)}", [
        *_pushrods(params, perf, sheets),
        "Shell's top on, and its screw. Move each ruddervator by hand, lightly, the servos on: it may give, and must not click",
    ]))
    out.append(("Balance, then glue the wing's mount", [
        f"Seat the wing on the pylon: its top is the wing's own lower surface, so it lies there one way only. {screws_text(params)}. Snug, and no more: nylon. Off again the same way",
        hold_text(params),
        "Everything on board: the rods and their guides, their servos centered, the propeller folded, the shell's top and the hatch on. " + balance_text(params),
        "Measure it with two kitchen scales (0.01 g) under the boom, level, supports at xa and xb from the root's leading edge: "
        "CG = xa + (xb - xa) Wb / (Wa + Wb). Or on a ruler's edge under the boom",
        "Slide the mount, wing and all, until it is there and the wing is square to the tail. Mark it, for its place and for its roll: both its ends on the boom, and one straight line along the boom's side and over the sleeve. Wing off; slide the "
        f"mount {GLUE_ROOM:g} mm aft, the rods in its passages, slow epoxy round the boom where the sleeve goes, none near the rods; slide it back to the marks, the line in one. "
        "Before the epoxy sets, the wing on again, by its two screws: sight from behind, and turn the mount until the wing stands alike to both tail panels; leave the wing on until it has set. The rods must still slide",
        *([f"Now glue guide{'s' if len(loose) > 1 else ''} {' and '.join(map(str, loose))}, in line with the others"] if loose else []),
        "Then the cell's stop: a balsa block as long as the gap between the slot's front wall and the cell where it balances, a drop of glue on the wall. "
        "Only if the slide runs out: nose ballast glued in the motor mount, between its webs",
    ]))
    out.append(("First flight", _first_flight(params, perf)))
    return out
