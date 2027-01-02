"""
What breaks on Feather, at what load, what then, and how it is repaired: for the drawings' sheet and the page of the package.

`loads` has what each part bears of a hand, a landing or a door frame, from the functions that size it, and by hand formulas
where none does (each marked). None is a measurement. `table` has the breaks with their repairs; its
"how often" (of a season of some 40 outings and 200 landings), its times and what a break does in flight are judged. The
order of the repairs is that of RC and free-flight builders (the sources: Gregorie's and Joyner's notes on carbon and Mylar wings;
two threads on creased Rohacell tails, both mended with thin CA alone).
"""

import json

import numpy as np

from feather import constructions
from feather import design as d
from feather import geometry as geo
from feather import hardware as hw

MM = 1e3
SHELL_PINCH, NOSE_PRESS = 120.0, 150.0  # [g] That crack the pod's shell between two fingers, and dent the nose's sheet between riblets under a fingertip (an audit's figures, 2026-12-30)
MYLAR_STRENGTH = 170e6  # [Pa] Of the film, in tension (polyester film's data sheets, 170 to 230)
BOOM_CROSS_STRENGTH = 50e6  # [Pa] Of the boom's wall, bent across its fibres (judged; it could be off by a factor of two)
SHAFT = dict(diameter=1.5, strength=1000e6, arm=10.0)  # [mm, Pa, mm] The motor's: hardened steel, pushed sideways so far ahead of its bearing (judged)
HORN_KNOCK = 580.0  # [g] At a horn's hole, sideways, that breaks its fin (`feather.analysis.horn`)
FINGER = 15.0  # [mm] Of the boom, that a hard pinch bends (judged)
HOT = 80.0  # [deg C] Of the hot air that softens a ring of room-cured epoxy, and spares the carbon and LW-ASA (judged)
SPLINT = dict(length=60.0, depth=3.0, sheet=hw.balsa_sheet_stocks[1] * MM, lap=15.0)  # [mm] Beside a broken rib, 30 past the break each way; and of new carbon over a broken rib cap, each way
TE_SPLINT, ROD_SPLINT, PATCH = 30.0, 30.0, 30.0  # [mm] Lengths of the same strip and rod; the side of a patch of tape
PLUG = 60.0  # [mm] Of a carbon rod or tube in a broken boom
SPARE_EDGES, SPARE_EDGE = 4, 150.0  # Lengths of trailing-edge strip, and how long [mm]
SPARE_CAP = 500.0  # [mm] Of rib-cap strip
CA = 0.02  # [g] That stays of a drop or two (judged)
_CACHE = {}


def _cached(name, params, perf, value):
    key = name + json.dumps([params, perf], sort_keys=True, default=lambda v: np.asarray(v).tolist())
    if key not in _CACHE:
        if len(_CACHE) > 8:
            _CACHE.clear()
        _CACHE[key] = value()
    return _CACHE[key]


def rib_loads(params, perf) -> dict:
    """What the ribs hold of a hand at the trailing and the leading edge [g], root to tip (`structures.rib_beams`)."""
    from feather.analysis import structures

    return _cached("ribs", params, perf, lambda: structures.rib_beams(d.make_design(params), perf)["grams"])


def loads(params, perf) -> dict:
    """What breaks each part [g on a scale], and for a part that has a range its least and most."""
    return _cached("loads", params, perf, lambda: _loads(params, perf))


def _loads(params, perf) -> dict:
    from feather.analysis import structures
    from feather.cad import builtup, pod, tail, wing_mount

    grams = 1e3 / hw.g
    ribs, half, dive = rib_loads(params, perf), params["span"] / 2, perf["dive_speed"]
    out = dict(rib_down=ribs["edge_down"], rib_up=ribs["edge_up"], edge_between=float(np.min(ribs["edge_between"])), nose_edge=ribs["nose_sheets"])
    out = {k: (float(np.min(v)), float(np.max(v))) if np.ndim(v) else v for k, v in out.items()}
    film = lambda width: np.pi * width * constructions.settings_of(params).mylar * MYLAR_STRENGTH * grams  # Punched out round a blunt point  # noqa: E731
    out.update(film_point=film(0.3e-3), film_stem=film(1e-3))
    # The outer wing: the least push up or down on a tip that uses up the spar's caps or its web somewhere, the web outboard of its end being the
    # wedge, as many times as thick (the D-box's sheets, which help, are left out)
    q = structures.construction_margins(d.make_design(params), perf)
    y = np.asarray(q["y"], float)[:-1]
    left = {k: (1 + np.asarray(q["margins"][k], float)[:-1]) / (1 - np.asarray(q["margins"][k], float)[:-1]) for k in ("cap_compressive_strength", "cap_buckling_on_web", "web_shear_strength", "web_shear_buckling")}
    by_moment = [q["n_ultimate"] * np.asarray(q["moment_1g"], float)[:-1] * left[k] / (half - y) for k in ("cap_compressive_strength", "cap_buckling_on_web")]
    sv = constructions.settings_of(params)
    web = np.where(y * MM > builtup.web_span(params)[1], sv.le_strip_area**0.5 / sv.web_sheet, 1.0)
    by_shear = [web * q["n_ultimate"] * np.asarray(q["shear_1g"], float)[:-1] * left[k] for k in ("web_shear_strength", "web_shear_buckling")]
    out["tip"] = grams * float(np.min([*by_moment, *by_shear]))
    brace = builtup._brace(params)
    out["root"] = grams * float(brace["moment"]) * builtup.FITTING_FACTOR * min(float(brace["plate_margin"]), float(brace["bond_margin"])) / half
    screw = next(r for r in wing_mount.margins(params, dive) if r["part"] == "front screw, sheared")
    out["tip_caught"] = grams * wing_mount.loads(params, dive)["caught"] * screw["margin"] * builtup.FITTING_FACTOR
    out["shaft"] = grams * np.pi * (SHAFT["diameter"] / MM) ** 3 / 32 * SHAFT["strength"] / (SHAFT["arm"] / MM)
    if params["folding_propeller"]:
        strike = pod.propeller_margins(params, dive)["strike"]
        out.update(hub_glue=strike["glue"], cheek=strike["cheek"])
    out["rod"] = grams * float(tail.pushrod_loads(params, perf)["buckling"])
    out["ruddervator"] = out["rod"] * tail.horn_hole_arm(params) / ((1 - geo.vtail_hinge_fraction(params, 0.0)) * params["vtail_chords"][0] * MM)
    out["tail_tip"] = grams * float(tail.strap_margins(params, dive)["knock_force"])
    # The boom: pinched, as a ring whose wall bends (P r / pi, over `FINGER`), and pushed sideways at the tail, bent behind the wing
    at = lambda x: tuple(float(v) for v in geo.boom_diameters(params, (x - params["x_nose"]) / (params["x_tail"] - params["x_nose"])))  # noqa: E731
    a, b = at(0.0)
    out["boom_pinch"] = grams * BOOM_CROSS_STRENGTH * ((a - b) / 2) ** 2 / 6 * np.pi / ((a + b) / 4) * FINGER / MM
    a, b = at(params["wing_chords"][0])
    out["boom_side"] = grams * structures.BOOM_STRENGTH * np.pi / 64 * (a**4 - b**4) / (a / 2) / (params["x_tail"] - params["wing_chords"][0])
    return {k: v if isinstance(v, tuple) else float(v) for k, v in out.items()}


def ballast(params, x) -> float:
    """The nose ballast [g] that each gram added at `x` [m] asks for, at the motor's plate, to keep the CG."""
    at = float(d.make_design(params).mass_props_TOGW.x_cg)
    return max(0.0, (x - at) / (at - params["x_nose"]))


def _grams(params) -> dict:
    """What each repair adds [g], where: {part: (g, x [m])}, of the pieces that it takes."""
    from feather.cad import tail

    te, tail_x = hw.cap_stocks[constructions.settings_of(params).te_strip], params["x_tail"]
    c, glass = params["wing_chords"][0], hw.glass_ply["areal_density"] * 1e-3  # [g/mm^2], wet
    tape = tail.hinge_tape["thickness"] * tail.hinge_tape["density"] * 1e-6  # [g/mm^2]
    balsa, carbon = hw.balsa_density * 1e-6, hw.carbon_density * 1e-6  # [g/mm^3]
    cap = hw.rib_cap_width * MM * params["rib_cap_thickness"] * MM * carbon  # [g/mm]
    r = float(geo.boom_diameters(params, 0.5)[0]) * MM / 2
    return dict(
        rib=(np.prod([SPLINT[k] for k in ("length", "depth", "sheet")]) * balsa + 4 * SPLINT["lap"] * cap + CA, 0.8 * c),
        film=(PATCH**2 * tape, 0.8 * c), nose=(40 * 25 * (constructions.settings_of(params).dbox_sheet * MM * balsa + glass), 0.2 * c),
        tip=(60 * te["mass_per_length"] + 0.13, 0.5 * c), root=(0.3, 0.5 * c), edge=(TE_SPLINT * te["mass_per_length"] + CA, c),
        shell=(20 * 40 * tape, params["x_nose"] / 2), rod=(ROD_SPLINT * np.pi / 4 * tail.rod_diameter**2 * tail.rod_density * 1e-6 + CA, (c + tail_x) / 2),
        crease=(CA, tail_x), horn=(0.15, tail_x), panel=(2 * 40 * 50 * glass + 0.05, tail_x), pylon=(15 * 40 * glass + 0.03, 0.5 * c),
        boom=(PLUG * (2 * np.pi * r * 3 * glass + np.pi / 4 * (2 * r * 0.85) ** 2 * 0.3 * carbon), (c + tail_x) / 2))


def table(params, perf) -> list:
    """The breaks, the likeliest first within a part: [dict(part, cause, often, then, field, home, time, grams, ballast)]; `grams` that the
    repair adds and the nose `ballast` that asks for, both None where it adds nothing; `field` and `home`, what to do there ("" if nothing; with no `field`, do not fly it before the repair)."""
    q, g = loads(params, perf), _grams(params)
    span = lambda v: f"{rounded(v[0])} to {rounded(v[1])} g" if rounded(v[0]) != rounded(v[1]) else f"{rounded(v[0])} g"  # noqa: E731
    one = lambda v: f"{v / 1e3:.1f} kg" if v >= 950 else f"{rounded(v)} g"  # noqa: E731
    s, soft = SPLINT, f"{hw.lw_asa_softens:.0f} C"
    rows = [
        ("Rib's tail", f"A thumb, stiff grass, a sleeve on the trailing edge: at a rib {span(q['rib_down'])} down, {span(q['rib_up'])} up", "a few a season",
         "It flies; that bay twists. Seen by sighting along the trailing edge",
         f"From below, bring the halves in line with the edges beside it. Trim a {s['sheet']:.1f} mm balsa splint to the rib's depth; glue it along one side with thin CA, {s['length'] / 2:.0f} mm past the break each way. Over a broken carbon cap, a new piece, {s['lap']:.0f} mm past it each way",
         "Check that it lies in its two seats in the jig", "10-15 min", "rib"),
        ("Film", f"A twig, a thorn, a nail: {one(q['film_point'])} on a sharp point, {one(q['film_stem'])} on a blunt 1 mm stem", "a few a season", "A hole flies. A bay torn open sinks faster and rolls: land",
         "Clear tape on the outside, laid without stretching it", "A tear over 5 cm: cut the bay out, glue new film to its frame, shrink it with the wing in its cradle, and check the twist", "3 min; a new bay 45 min", "film"),
        ("Nose sheet, leading edge", f"A fingertip between riblets, {one(NOSE_PRESS)}; the edge pushed up or down at a rib, {span(q['nose_edge'][::1])}", "1 to 3 a season", "A dent flies. A split softens the wing in twist: no dives. Found by running a finger along it",
         "Thin CA in a split; tape over a hole; then fly slowly", "A dent: a drop of water, then a warm iron through cloth. A hole: a balsa patch, its grain along the span, sanded flush under one ply of glass, the wing in its cradle" + (". In the glass: fill a dent, for no iron lifts it; cloth 20 mm past the patch, threads at 45 deg" if constructions.glass_end(params) else ""), "10-40 min", "nose"),
        ("Trailing-edge strip", f"A knock between two ribs, {one(q['edge_between'])}; the ribs beside it usually go first", "every other season", "It flies, one bay slack. Seen and felt",
         f"Glue {TE_SPLINT:.0f} mm of the same strip under it, its middle on the break. Nothing comes out", "", "10-15 min", "edge"),
        ("Outer wing's spar", f"Landing on its back, a cartwheel: {one(q['tip'])} or more up or down at a tip", "every other season", "The tip can fold in flight. Felt: flex each tip by 1 cm",
         "", "In the cradle, cut the sheet away over each broken cap, epoxy 60 mm of strip in its place, fit new web, close the sheet", "2 h and a night", "tip"),
        ("Root joint", f"Someone leans on a tip, or it lands hard on its back: {one(q['root'])} up or down at a tip", "once in 5 to 10 seasons", "The wing folds. A creak; the tips stand unequal",
         "", "Open the center, make the joint again as in the build, and hang its proof load from it", "5 h and two nights", "root"),
        ("Front wing screw", f"A tip caught fore or aft, about {one(q['tip_caught'])} there", "1 or 2 a season", "Meant to go first: the wing swings on the rear screw. Seen at once",
         "Turn the stub out with a knife's tip; a new nylon screw, snug. Look for cracks round the block", "", "2 min", None),
        ("Propeller, motor", f"The ground under power; the shaft bends at about {one(q['shaft'])} sideways", "1 or 2 pairs of blades a season", "It shakes: stop the motor and glide home", "Both blades, their pins and the elastic", "Weigh them alike. A bent shaft: a new motor, on its plate", "5-10 min; a motor 40 min", None),
        *([("Spinner, the blades' yoke", f"The ground stops a turning blade: about {one(q['hub_glue'])} at its tip turns the spinner loose on the shaft, {one(q['cheek'])} cracks a cheek", "1 or 2 a season", "Thrust fades, the motor races: close the throttle, glide home. A blade that wobbles on its pin: the same",
            "", "Warm the shaft with a soldering iron, push it out with a wire through the nose, scrape both clean, and glue it again. A cracked cheek is not glued: put on the spare print, with new pins", "10 min and a night", None)] if "hub_glue" in q else []),
        ("Pod's shell, hatch", f"A pinch of {one(SHELL_PINCH)}; a hard landing on the nose", "2 to 4 a season", "Nothing: the shell carries no load. If the hatch's tab lets go, the hatch swings open, on its hinge; the cell stays on its velcro", "Tape; for the hatch a turn of tape round the pod", "Fit the spare half, a new hinge or tab", "3 min; a new half 10 min", "shell"),
        ("Pushrod, servo", f"Lifted by the boom, grass on a ruddervator: a rod buckles at {one(q['rod'])}, or {one(q['ruddervator'])} at the ruddervator's rear edge", "once a season", "One ruddervator hangs loose: land at once. Found by wiggling both",
         f"{ROD_SPLINT:.0f} mm of the same rod beside the break, between two guides and 5 mm clear of both, bound with thread and thin CA. Check both throws", "A stripped servo means a new brick", "15 min; a brick 45 min", "rod"),
        ("Horn", f"A knock from the side while the tail is handled, or a rod caught: {one(HORN_KNOCK)} breaks its fin; the foot stays on the skin", "every other season", "One ruddervator hangs loose: land at once. A cracked fin is found by wiggling both",
         "", "Cut the stub flush with the foot and sand it dull. Glue a spare horn on it with slow epoxy, its hole over the hinge, and pull it as in the build. Check both throws: they are a little less. Never pry the foot off: the skin comes with it", "15 min and a night", "horn"),
        ("Hinge tape", "Age, damp, dirt, heat", "once a season", "Flutter, or the ruddervator is lost. A corner lifts", "Peel it off, clean the glass and dry it. New tape on the outer face, the ruddervator straight. Pass: it falls freely", "", "10-15 min", None),
        ("Tail panel, creased", f"A door frame, landing on its back: {one(q['tail_tip'])} at its tip", "once a season", "If the crease folds in flight, control is lost. Felt: the panel gives",
         "Skin whole, panel straight: prick the crease along its length, let thin CA soak in, hold it flat until hard. Pass: as stiff as the other panel", "", "10 min", "crease"),
        ("Tail panel, broken", "The same, harder: the skin is torn or the panel hangs", "every third season", "Control is lost", "",
         "Straighten it on a flat board. Epoxy in the break, one ply of light glass 20 mm past it on both faces, a night between boards. Balance it again. Or the spare panels", "45 min and a night", "panel"),
        ("Pylon, the wing's mount", f"A crash; wear at the screws; heat over {soft}", "once in 10 seasons", "A crack through both sides loses the wing. The wing rocks", "", "CA in the crack, one ply of glass across it; or take it off and fit the spare", "20 min; a new one 1-2 h", "pylon"),
        ("Boom", f"A foot, a door; a pinch of {one(q['boom_pinch'])} under the wing; {one(q['boom_side'])} sideways at the tail", "once in 5 seasons", "Lost in the air. Listen for a rattle when it is tapped", "",
         f"A close-fitting carbon plug, {PLUG:.0f} mm, in slow epoxy, and three turns of glass outside. Sight the tail against the wing before it sets. Or a new boom", "1 h and a night; a new one 2-3 h", "boom"),
        ("Antenna, cell", "The wire bent or broken in a repair of the pod; the cell's lead is pulled, or the cell is dented", "every other season, each", "Lost range is lost control. Found only by the range check", "Throw a dented cell away", "Solder on a wire as long as the first", "20 min", None),
    ]
    keys = ("part", "cause", "often", "then", "field", "home", "time")
    return [dict(zip(keys, r[:7]), grams=None if r[7] is None else float(g[r[7]][0]), ballast=None if r[7] is None else float(g[r[7]][0] * ballast(params, g[r[7]][1]))) for r in rows]


def rounded(v) -> int:
    """A load as it is said: to 1 g under 100, to 10 above."""
    return int(round(v)) if v < 100 else int(round(v / 10) * 10)


def checks(params) -> list:
    """Before each flight, one minute."""
    return ["Sight along both trailing edges from behind. Pass: straight, no bay twisted.",
            "Wiggle each ruddervator. Pass: no looseness, no lifted tape.",
            "Press each tail panel lightly at its tip. Pass: no soft spot.",
            "Flex each wing tip by 1 cm. Pass: no creak.",
            "Tap the boom. Pass: no rattle.",
            "After a hard landing, repeat the range check, and look at the pylon's sides."]


def taking_apart(params) -> list:
    """How each part that is glued to the boom comes off."""
    from feather.cad import tail, wing_mount

    a, b = wing_mount.glue_ring, tail.glue_ring
    return [f"Two rings of glue, {a:g} mm long, hold the pylon on the boom, at its ends; one of {b:g} mm holds the tail adapter, at its front. Nothing between them is glued.",
            f"Warm a ring with hot air until the epoxy gives, about {HOT:.0f} C (judged; it starts to soften at some {hw.lw_pla_softens:.0f}): LW-ASA stands {hw.lw_asa_softens:.0f}. Twist, and draw the part off. If it holds, run a thin blade round the ring; the boom's fibres lie under it, so cut no deeper.",
            "The tail adapter: unhook the rods at the horns first. It comes off to the rear, panels and straps with it. A new one goes on over dry thread, as in the build; do its proof load again.",
            "The pylon: the wing, the tail adapter, the rods, and the guides behind it first. The guides are cut off, and printed again. It comes off to the rear.",
            "The motor mount twists out of its thread. The brick: the shell's top off, the shelf cut free at its four corners, and the foam tape sawn through with a thread. The spinner: warm the shaft with a soldering iron, and push it out with a wire through the nose. The motor comes off with the spinner on: its plate's two screws are behind the spinner's nose holes."]


def notes(params) -> list:
    """What to know of any repair."""
    at_tail, at_edge = ballast(params, params["x_tail"]), ballast(params, params["wing_chords"][0])
    return [f"Weigh each repair. A gram at the tail asks for {at_tail:.1f} g more in the nose, one at the wing's trailing edge for {at_edge:.1f}. Keep glue and tape off the ruddervators behind their hinge: weight there invites flutter.",
            "Repair only with thin CA at the field, and only what does not change the wing's twist. What does goes into its cradle at home.",
            f"Leave it in no hot car. The pylon and the tail adapter stand {hw.lw_asa_softens:.0f} C; the pod, the wing's block and the avionics' mount soften at {hw.lw_pla_softens:.0f} to 60. The epoxy starts to soften there too: under load it creeps, though it lets a part go only near {HOT:.0f}. After a hot day, check that the wing's screws are snug.",
            "In long grass, lift it straight up. Pull it neither forward nor back: the wing is open below, and stems catch the ribs.",
            "Dew on the bare balsa twists the wing for a day. Let it dry in its cradle."]


def kit(params) -> list:
    """[(what, how much)] for the box that goes to the field."""
    from feather.cad import tail, wing_mount

    s = wing_mount.screws
    return [("thin CA and toothpicks", "one bottle"), ("clear tape, 19 mm", "a roll"), ("sharp knife, tweezers, flat screwdriver 3 mm, 240 paper", "one each"),
            (f"balsa splints, {SPLINT['sheet']:.1f} x {SPLINT['depth']:g} x {SPLINT['length']:.0f} mm", "4"), (f"trailing-edge strip, {TE_SPLINT:.0f} mm", "2"), ("rib-cap strip, 60 mm", "2"),
            (f"{tail.rod_diameter:g} mm carbon rod, {ROD_SPLINT:.0f} mm; thread", "2; 1 m"), (f"wing screws, M{s['front']['d']:g} and M{s['rear']['d']:g}", "2 and 1"),
            ("blades, their pins, elastic, adhesive velcro for the cell", "a pair, two, one, two patches"), ("film", "150 x 150 mm")]


def page(params, perf) -> dict | None:
    """All of it, for the package's page; None for a wing that this module does not know."""
    if params["wing_construction"] not in ("A", "A'"):
        return None
    return dict(table=table(params, perf), checks=checks(params), apart=taking_apart(params), notes=notes(params), kit=kit(params), keep=keep(params))


def keep(params) -> str:
    """What stays at home of the tools and the spares."""
    return ("Keep at home: the two halves' jigs, the joining stand and the tip stands, for any repair of the D-box, the spar, a rib or the root. "
            "And the spares: a set of ribs, two tail panels, the prints, four lengths of trailing edge")
