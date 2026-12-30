"""
The build sequence of a design, for the drawing package's notes: `build_sequence(params, perf)` gives its steps, with the
design's own numbers from the modules that size the parts (`feather.cad`), so that every sheet says the same.
"""

import numpy as np

from feather import constructions as con
from feather import design as d
from feather import geometry as geo
from feather import hardware as hw
from feather.cad import bom, builtup, jig, pod, tail

MM = 1e3
CG_TOLERANCE = 1.0  # [mm] (judged: about 0.5% of the mean chord of static margin)
LW_PLA_START = "Start at 250 C, 45% flow, 40 mm/s, fan off, no retraction (judged, after ColorFabb's data sheet: each printer differs)"
PLA_START = "210 C, 0.15 mm layers, 100% infill (judged)"
TRIAL_ARM = 60.0  # [mm] From the trial root joint to each support (judged: with no D-box to hold them, longer caps fold sideways first)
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


def _by_hand(params) -> dict:
    """What joining the halves needs of the parts' numbers: `way` (how far out and how far aft [mm] the left half starts, to
    slide on along its caps), `support` (the proof load's: the rib's number, y [mm] and moment [N m]) and `mass` [g]."""
    brace, v, proof = builtup._brace(params), builtup.slide_direction(params), builtup.proof_load(params)
    out = np.ceil(brace["y1"] + 5)
    return dict(way=(out, out * v[0] / v[1]), i=int(np.argmin(np.abs(builtup.rib_stations(params) - proof["y"]))), y=proof["y"],
                moment=proof["moment"], mass=proof["mass"] * 1e3)


def _trial_joint(params) -> str:
    """What to try before the wing is built: the judged limits of its shape, and a root joint loaded until it breaks."""
    kind, brace = params["wing_construction"], builtup._brace(params)
    pieces = ([f"sheet a short balsa leading edge as the steps below do, and sand it round to the root's nose gauge (jig_nose_gauge_00, radius {jig.nose_radius(params, 0.0):.2f} mm)"]
              if kind in ("A", "A'") else []) + (
        [f"cut a rib tail down to {hw.rib_tail_depth_min * MM:.1f} mm"] if kind in ("A", "A'", "H") else [])
    root = builtup.station(params, 0.0)
    into = brace["bond_area"] / min(brace["thickness"], root.cap_width)  # Of a straight joint with the swept one's glue on each cap
    needed = builtup.FITTING_FACTOR * 2 * brace["moment"] / (TRIAL_ARM / MM) / hw.g  # [kg]
    deep = builtup.brace_trial_depth(params)
    breaks = sorted([(brace["plate_margin"], "the plate", f"{builtup.BRACE_STRENGTH / 1e6:.0f} MPa"),
                     (brace["bond_margin"], "the glue", f"{builtup.BRACE_BOND_STRENGTH / 1e6:.0f} MPa")])
    expected = " and ".join(f"{part} {'at' if k else 'first, at'} about {needed * margin:.1f} kg (at {strength}, judged)" for k, (margin, part, strength) in enumerate(breaks))
    return (f"Before the wing, trials in spare stock. {'; '.join(pieces).capitalize() + '. ' if pieces else ''}Then a trial root joint, straight, its plate as weak as the real one's: a piece of the "
            f"brace's {brace['thickness']:g} mm plate {2 * into + 1:.0f} mm long, its edges square and filed to {deep:.2f} mm deep, which is as strong as the brace's filed section at its middle, its weakest. Two stubs of spar, each "
            f"{TRIAL_ARM + 20:.0f} mm of cap over and under a hardwood strip {root.cap_width:.0f} mm wide and {deep + 2 * builtup.BRACE_GLUE:.2f} mm deep, their ends 1 mm apart, the strip short of them by {into:.1f} mm, "
            f"where the plate is glued between the caps as in the wing (the real joint's {brace['bond_area']:.0f} mm^2 on each cap). Cured, lay it on supports "
            f"{TRIAL_ARM:.0f} mm either side of the gap and hang weight from its middle until it breaks. It passes if it carries {needed:.1f} kg, the ultimate load ({brace['moment']:.2f} N m, times "
            f"{builtup.FITTING_FACTOR:g} for a fitting). Expect {expected}: note which broke, and at what. "
            f"If it breaks under {needed:.1f} kg, do not build the wing with this joint")


def _strips_text(params) -> str:
    n = len(builtup.te_splices(params)) + 1
    return (f"TE strip on its rest: {n} straight lengths, one a bay, their ends mitred to the strips' sheet, to meet under each inner rib; a touch of CA at each mitre. It never bends "
            "edgewise")


def _wing_ribbed(params) -> list:
    kind, box = params["wing_construction"], params["wing_construction"] != "H"
    brace, hand = builtup._brace(params), _by_hand(params)
    y0, y1, y2 = builtup.web_span(params)
    i = jig.joining_rib(params)
    y_stand = jig.to_airplane(params, float(builtup.rib_stations(params)[i]), jig.datum_z(params))[0]
    cant = params["wing_dihedral"]
    wedge = f", then the sanded wedge from y {y1:.0f} to {y2:.0f}" if y2 > y1 + 1 else ""
    fit = ("Cut two braces alike and file their edges to the root joint's sheet's depths. Check each with the top cap dry in its notches: it slides in from the root, "
           "along the caps, and stops with its middle at the root's face. The better one is the brace; file the other to go in with one wrap of thin release film, taped to it: it is the dummy. "
           "No wax: the caps' faces there carry the wing")
    slot = (f"Epoxy the brace between the caps of the RIGHT half, half its {2 * brace['arm']:.0f} mm standing out through the fence's notch; in the "
            "left half the dummy in its film keeps its place")
    gusset = ". Root gusset (RG) on edge behind the brace, from the web and the caps to the root rib's face: that rib's tail reaches no cap"
    lift = ("Off the jig only when all of it has cured: slide the root fence away first (the root rib's pockets are open on its side), "
            "peel the tapes, and lift the half straight up by the spar at both ends: nothing hooks under it. Draw the left half's dummy out along the caps")
    if box:
        steps = [
            "Cut the parts (cut/). Tape the plan (templates/board_plan.pdf) to a board flat to 0.2 mm; on it the two rails, the D-box's "
            "cradle (packing tape on its top: glue lets go), the TE rest, and last the root fence, its face on the plane of symmetry",
            "Bottom D-box sheets first: wet them, lay them in the cradle, front edge against the shelf, sandbags on, and let them dry "
            "there, so that they lie in it with no force. Tape their front edge to the shelf; glue their joints",
            "Glue the bottom spar cap on the sheet, flush with its aft edge, under a sandbag. " + _strips_text(params),
            f"Rib tails down into the rails, their notch on the cap; the root rib leans {cant:.2f} deg outboard, its face on the fence. "
            "No light between any rib and its gauge; then glue them to the cap (the root rib, clear of it, waits for its gusset) and the TE strip",
            "Chamfer the LE strip's lower front corner to the bottom sheet's inside, about 1 mm back from its front face, before it goes in. On the sheet, glued: the LE strip, its front face "
            f"{con.settings_of(params).dbox_sheet * MM:.1f} mm behind the leading edge, the rib noses, the bottom riblets. Crack the strip half through where it turns (the strips' sheet), CA in the crack",
            fit,
            f"Web pieces on the bottom cap against the web squares, from y {y0:.0f} (the brace's end){wedge}. " + slot + gusset,
            "Top cap into the notches, on web and brace. Top riblets between LE strip and cap, flush with the ribs' edges. Top rib caps, "
            "their aft ends sanded to a scarf, lapped on the TE strip",
            "Before the box is closed, chamfer the LE strip's upper front corner to the top sheet's inside: a sanding block along the span, lying on the rib noses' and riblets' top edges, "
            "until the strip carries on their curve, about 1 mm back from its front face. Take nothing off the ribs, nor off the bottom sheet's front edge. The top sheet then lies on the strip without a step",
            "Close the box on the jig: wet the top sheets, form them over the frame under sandbags, let them dry; then glue them to LE "
            "strip, ribs, riblets and cap (aliphatic: time to place them), the front edge taped to the shelf, sandbags end to end: they "
            "press the box down into the cradle, which holds the washout until the glue has cured overnight",
            lift + ". The closed box holds the twist now",
            "Sand the nose round, off the jig, the half in soft foam: trim the two sheets' front edges flush with each other, then 240 paper on a soft block, in strokes along the span, working from both surfaces to the front. "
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
            f"The caps go under the glass, so nose, caps and glass cure in one go. Cut the cloth (templates/: {bom.cloth('glass', full=True)}); wet it on film with as "
            f"much laminating epoxy as makes it weigh {hw.glass_ply['areal_density'] / hw.skin_cloths['glass'][0]:.1f} times as much, blot it, and lay it in the cradles. Slow epoxy on the bottom cap: on the cloth's lower aft edge. "
            "Down on it the nose with its web; the top cap, epoxied, into its step. " + slot.replace(" through the fence's notch", ""),
            "Wrap the cloth round the leading edge to the top cap's aft edge; film over it; a turn of release tape round both caps every "
            "50 mm holds them on the web; sandbags end to end. Overnight: it sets at the model's washout, which the cradles hold. Trim the "
            "aft edges and the root",
            _strips_text(params) + f". Rib tails down into the rails; the root rib leans {cant:.2f} deg outboard. Then slide "
            f"nose and cradles together {ahead:.0f} mm aft to their lines: the ribs' fronts enter between the caps and meet the web. Push the root fence in "
            "against the root rib, its notch over the brace. No light between any rib and its gauge; then glue" + gusset,
            "Top rib caps, their aft ends sanded to a scarf, lapped on the TE strip",
            lift,
        ]
    steps += [
        "The other half the same way, on the plan's left pages and the parts named _L",
        f"Dry-fit the halves. The left one slides onto the brace ALONG ITS SPAR CAPS, at the dihedral, not square to the root: start it {hand['way'][0]:.0f} mm "
        f"out and {hand['way'][1]:.1f} mm {'aft' if hand['way'][1] >= 0 else 'forward'} of home. File the brace where it binds, until the root ribs meet",
        f"Join, standing on the tabs, on a flat surface at least {bom.joining_length(params) / MM:.2f} m long (a table; a straightedge finds no hollow over 0.5 mm, or shim the stands): the root block at its middle, a tip stand each side under rib {i:02d}, its middle "
        f"{y_stand:.1f} mm from the plane of symmetry. Abrade the caps' inner faces and the brace; slow epoxy on the brace's edges, inside the left "
        "caps and on the root ribs; slide the left half on, in the hands, then set both down. Both root ribs' tabs in the block's pockets, and no gap under any tab on the stands: a gap is twist. "
        "Clothes-pegs on the root ribs; overnight",
        "Cut the tabs off at their marks. A splice under each joint of the TE strip, its middle on the joint, slow epoxy, both faces abraded, pegged over film; sand off what stands proud of the edge ("
        + builtup.splice_note(params) + "). Bottom rib caps on, their aft ends scarfed and against the splice (the root's and the tip's lapped under the TE strip), each tail held to its incidence "
        "gauge while the glue sets, as the top cap alone springs it",
        f"Proof-load the joint before covering: the wing right way up on two foam blocks under the spar at rib {hand['i']:02d} each side, y {hand['y']:.0f} mm; hang {hand['mass']:.0f} g "
        f"from a strap 20 mm wide round the root at the spar, for a minute. That is the limit load's {hand['moment']:.2f} N m. A creak, or a tip that does "
        "not come back to its height, and the joint is not to fly",
    ]
    if box:
        steps.append(f"Seal the bare D-box: sand it, one thin coat of clear nitrate dope thinned 1:1 outside, {hw.dbox_sealer_areal_density * 1e3:.0f} g/m^2 dry "
                     f"({builtup.sealer_mass(params) * 1e3:.1f} g on the wing); let it dry in the cradle")
    up = 2 * jig.half_span(params) * np.sin(np.radians(cant)) * np.cos(np.radians(cant))
    aft = f"the {'top sheet' if box else 'glass'}'s aft {builtup.FILM_GLUE_MARGIN:.0f} mm, over the spar cap"
    iron = (f"The film's adhesive goes on the frame's edges only: {aft}, the TE strip, the root and the tip rib; let it dry, then iron the film on at about {STICK} C and shrink "
            f"at about {SHRINK} C (judged: the labels win; try both on scrap)")
    if kind == "A'":
        steps += [
            f"Bottom film first. Turn the wing over, each D-box on soft foam blocks under the ribs. Brush heat-activated adhesive on the bottom sheet's aft {builtup.FILM_GLUE_MARGIN:.0f} mm, over the spar cap, on the TE strip "
            f"and the WHOLE length of every bottom rib cap: over the hollow the shrunk film pulls off each with about {builtup.film_pull(params):.1f} N per m of rib. Iron the "
            "film on the sheet's aft edge, press it into the hollow along each rib, middle first, then on the TE strip. Try it on a spare rib first",
            "Shrink it as it lies, the bottom up, where the iron reaches it, only until it is flat, keeping 5 mm off the ribs, so that their glue stays cold",
            "Turn it back. Cover the top aft of the spar; shrink it with each half lying in its cradle; then finish top and bottom in turns, a little "
            "at a time. Sight both halves' ribs in line after each: a twist comes out with heat on the other side",
        ]
    else:
        steps.append(iron + f". With one half in its cradle the other's tip stands {up:.0f} mm up: prop it at the tip rib and at mid-span")
        steps.append("Cover the top aft of the spar with Mylar; the bottom stays open"
                     + ("; shrink each half lying in its cradle again, evenly, a little at a time" if box else "; shrink evenly, a little at a time, the nose lying in its cradles"))
    return steps


def _wing_molded(params) -> list:
    brace = builtup._brace(params)
    return ["Hot-wire the cores in three passes (top, bottom, the slot); join the panels",
            f"Lay the caps and web in the slot, the web from y {brace['y1']:.0f}: the brace's place stays open",
            "Bag the skins on the Mylar mold sheets, the cores in their cradles on a flat board, which hold the twist; cure",
            "Demold, trim the TE and flash. Epoxy the brace into one half, slide the other onto it along its caps, and join them in their cradles on the V-blocks and "
            "the tip stands; overnight"]


def _tail_skins(params) -> list:
    """The layup of the V-tail's skins, if it has any."""
    skin = hw.vtail_skins.get(params.get("vtail_skin"))
    if skin is None:
        return []
    name = params["vtail_skin"]
    dry = hw.skin_cloths[name][0]
    core = params["vtail_sheet_thickness"] * MM
    return [f"Skin the panels before cutting them: for each a {core:.2g} mm {params.get('vtail_core') or 'balsa'} blank 5 mm over the outline, and two plies of "
            f"{bom.cloth(name, full=True)}, cut on the bias (fibres at +-45 deg to the hinge), one for each face",
            f"Wet each ply on a waxed Mylar sheet with laminating epoxy, {(skin['areal_density'] - dry) * 1e3:.0f} g/m^2 of it: weigh the cloth and mix {(skin['areal_density'] - dry) / dry:.1f} times "
            "that, blot the rest. Core between the two, both faces at once so that it stays flat; between two flat boards under 5 kPa "
            f"(50 g on each cm^2), overnight. Peeled, it weighs {(hw.vtail_cores[params.get('vtail_core') or 'balsa']['density'] * params['vtail_sheet_thickness'] + 2 * skin['areal_density']) * 1e3:.0f} g/m^2, "
            "or it is too wet"]


def _spring_at(params) -> str:
    y = tail.spring_path(params)[:, 1]
    return f"Y {y.min():.0f} to {y.max():.0f} from the boom's axis (the panel's sheet)"


def _springs(params, perf) -> list:
    """The steps for the ruddervators' return springs, with what they hold (`tail.return_spring`)."""
    leg, run = tail.spring_legs
    what = (f"of {tail.spring_thou} thou ({tail.spring_wire:.2f} mm) music wire, Z-bent, legs {leg:g} mm and {run:g} mm along the hinge, on the outer faces, {_spring_at(params)}")
    fix = "Each leg in CA under a 12 x 12 mm scrap of 25 g/m^2 glass; the length along the hinge stays free to twist"
    if not perf or "dive_speed" not in perf:
        return [f"Springs {what}. {fix}. The angle they are bent to follows from the design's speeds (feather.cad.tail.return_spring)"]
    s = tail.return_spring(params, perf)
    grams = 1e3 / hw.g
    out = tail.travel
    return [
        f"First the servos. The springs need lines that pull {s['pull'] * grams:.0f} g ({s['pull']:.1f} N) at full throw into the V at {s['fast']:.1f} m/s, and {s['moment'][s['trim']] / tail.horn_hole_arm * grams:.0f} g all through a glide; "
        f"nobody states what the brick's servos pull. Power it, hang {10 * np.ceil(s['pull'] * grams / 10):.0f} g from each servo's arm, and see it lifted through the whole stroke, three times. If it is not, stop: "
        "softer springs mean a lower dive speed, as the square root of their moment",
        f"Springs {what}: bent so that, free, each would hold its ruddervator {s['free']:.0f} deg out of the V. {fix}. Check it with a scale: the line must pull {s['pull_neutral'] * grams:.0f} g at the horn's hole, "
        "within 10%, to hold the ruddervator in the fixed panel's plane, or bend a leg",
        f"What they hold: the line only pulls in, so the spring alone keeps the air from floating a ruddervator up into the V. At the glide's most trim, {s['trim']:.1f} deg out, it gives {s['moment'][s['trim']]:.1f} N mm against the "
        f"air's {s['air_trim']:.1f} at the dive speed, {s['dive']:.1f} m/s: {s['margin_trim']:.2f} times. At full throw out, {s['moment'][out]:.1f} N mm against {s['air_full']:.1f} at {s['fast']:.1f} m/s: {s['margin_full']:.2f} times "
        f"(at least {tail.spring_factor:g} wanted of both; the air by thin-airfoil theory, an upper bound). Above {s['held_full']:.1f} m/s full throw out has less than that, and above {s['held_full'] * tail.spring_factor**0.5:.1f} m/s the air takes part of it back"
        + (f". OVERSTRESSED: {s['stress'] / 1e6:.0f} MPa in the wire, over its {tail.spring_strength / 1e6:.0f}: this tail needs thicker wire" if s["stress"] > tail.spring_strength else ""),
    ]


def _propeller(params) -> list:
    if not params["folding_propeller"]:
        return ["Propeller, once the motor's direction is checked: press it on the shaft"]
    return ["Propeller, once the motor's direction is checked (its sheet): drill the printed hub to slide on the 1.5 mm shaft; abrade the shaft, slow epoxy, hub against the bell, no "
            "glue on the bell or behind it, overnight. Hold the spinner on it: its two holes must meet the hub's, or drill the hub through them. Blades on their pins, curved face forward, free to fold back by "
            "their own weight; spinner on with its two M2 screws, short of the bell. Balance it on the shaft; run it up at arm's length, out of its plane"]


def print_settings(params) -> list:
    """How to print the parts that fly, for the notes: the materials' settings, then each part's place on the bed."""
    box = 4 * (20 - 0.4) * 0.4 * 20 * hw.lw_pla_density * 1e-6
    out = [f"LW-PLA (it foams in the nozzle), 0.4 mm nozzle and line, 0.2 mm layers, foamed to {hw.lw_pla_density / 1e3:.2f} g/cm^3, which every mass here assumes. {LW_PLA_START}",
           f"Check it first: an open box 20 x 20 x 20 mm, one 0.4 mm wall, no floor, must weigh {box:.2f} g; trim the flow, then the temperature. Solid "
           "PLA would make these parts three times as heavy",
           f"Solid PLA (motor mount, horns, propeller hub: foamed, the hub could shed the propeller): {PLA_START}"]
    how = dict(motor_mount="on its front face; solid", avionics_mount="slot down, tray up; walls of two lines, solid; supports under the tray's overhang",
               wing_mount="on its lugs, as it stands; walls of two lines, solid; supports under the keel and collars",
               pod_shell_bottom="standing on its nose edge; one line, no infill, no floor or roof; 5 mm brim",
               pod_shell_top="as the bottom half", pod_hatch="on its front edge; one line; 5 mm brim",
               vtail_mount=f"standing on its closed rear end; solid, its walls {tail.adapter(params)['wall']:.1f} mm", vtail_horn="on its foot; solid")
    long = np.ptp([v.X for v in pod.wing_mount(params).val().Vertices()])
    if long > jig.BED[0] - 2 * jig.BED_MARGIN:
        how["wing_mount"] += f"; {long:.0f} mm long, it fits a {jig.BED[0]:.0f} mm bed only across its diagonal, as its STL lies"
    if params["folding_propeller"]:
        how["propeller_hub"] = "on its flat face; solid"
    return out + ["; ".join(f"{k}: {v}".replace("; ", ", ") for k, v in how.items())]


def build_sequence(params, perf=None) -> list:
    """[(title, [steps])] of the whole airplane, in the order to build it."""
    ribbed = params["wing_construction"] in ("A", "A'", "H")
    boom = params["x_tail"] * MM - pod.boom_front(params)
    a = tail.adapter(params)
    trim = float((perf or {}).get("elevator", np.nan))
    band = pod.rubber_paths(params)["wing_band"]
    around = np.sum(np.linalg.norm(np.diff(band, axis=0), axis=1)) / pod.rubber["stretch"]
    out = [("Wing", [_trial_joint(params), *(_wing_ribbed(params) if ribbed else _wing_molded(params))])]
    out.append(("Pod and boom", [
        f"Boom: {pod.boom_stock(params)}; cut to {boom:.1f} mm from its thick end; dust off, seal the ends with CA",
        "Bolt the motor to its mount from behind (countersunk heads flush), its three leads through the hole beside the socket; glue the "
        "boom into the socket, against the plate",
        "From the boom's tail end slide on the avionics mount, tray up, then the wing mount (still free). Glue the avionics mount, its slot "
        "against the motor mount's socket. Brick on the tray with thin transfer tape, 0.1 mm (foam tape lifts it into the shell); join the motor's leads, check its direction with the propeller off",
        "Shell, bottom half: up from below, over the slot and round the boom. Glue it at the motor plate's rim, at the slot's lower edges and on the boom",
        "Shell, top half: down from above, over the lip, never glued: a turn of clear tape round the pod behind the motor, one round its middle and one "
        "at its end hold it. Leave it off until the lines are tied; slit the tapes to reach the brick, the leads and the lines again",
        f"Glue the soft foam pad, {pod.battery_pad(params)['thickness']:.0f} mm thick, along the inside of the hatch: closed, it presses the cell against its roof. Battery, whenever it needs charging or swapping: peel the "
        "hatch's tapes; the cell drops out. Back in: plug, cell up against the roof at its mark, hatch, three strips of clear tape right across the pod's belly and "
        "up its sides, at the hatch's front, middle and rear. Shake it: nothing may move",
        *_propeller(params),
    ]))
    out.append(("Tail, hinges and horns", [
        *_tail_skins(params),
        f"Cut the panels (templates or the 1:1 sheet) and part them at the hinge. Bevel the ruddervator's leading edge {tail.bevel:g} deg back from "
        f"its OUTER face, {tail.bevel_width(params):.1f} mm at the inner one",
        f"Lay both pieces outer face up, {tail.hinge_gap:g} mm apart, and tape them there, on that face only: tape on both would have to stretch. "
        f"Swing it {tail.travel:g} deg either way: it must fall freely",
        "Glue the horns on the inner faces (inside the V), their foot just behind the bevel",
        *_springs(params, perf),
        f"Glue the panels' tabs into the adapter's sockets. Slip the adapter on the boom, its end at the bore's bottom ({a['wall']:.1f} mm of "
        "wall behind it). With the wing strapped on, sight from behind: turn the adapter until both panels stand alike to the wing; glue",
    ]))
    out.append(("Balance, then glue the wing's mount", [
        f"Seat the wing: root ribs in the keel's seat, spar on the bulkhead. Rubber band ({around:.0f} mm round) from one end of the front peg "
        "over the wing to the far end of the rear peg, under, and back crosswise",
        "Everything on board, the shell's top and the hatch on. " + balance_text(params),
        "Measure it with two kitchen scales (0.01 g) under the boom, level, supports at xa and xb from the root's leading edge: "
        "CG = xa + (xb - xa) Wb / (Wa + Wb). Or on a ruler's edge under the boom",
        "Slide the mount, wing and all, until it is there and the wing is square to the tail; then glue its three collars to the boom: mark both on the boom, wing off, slide the "
        "mount 20 mm aft, slow epoxy round the boom where the collars go, slide it back to the marks. "
        "Only if the slide runs out: nose ballast glued behind the motor's plate, beside the boom's socket",
    ]))
    out.append((f"Linkage: {linkage_text(params)}", [
        "Only now, as the slide changes their length, and with the shell's top off: a Spectra line from each servo, out over the boom, the wing mount's two passages (its front "
        "frame and its spar bulkhead) and over its rear collar, the adapter's guide, to the horn's hole on its own side. The line pulls the ruddervator into the V; "
        "the spring pulls it back out",
        "Servos centered, V-tail mix on" + (f"; tie the lines with the ruddervators {abs(trim):.1f} deg trailing edge "
                                           f"{'down (out of the V)' if trim >= 0 else 'up (into the V)'}, the glide's trim" if np.isfinite(trim) else ""),
        f"Throws, from the fixed panel's plane: {_throw()}. Up elevator: both into the V. Right rudder: the right one down, the left one up",
        "Shell's top on, the lines in the notch at its end; tape it. "
        "Pull each ruddervator into the V by hand and let go: it must come back at once. Check the CG once more; test glide",
    ]))
    return out
