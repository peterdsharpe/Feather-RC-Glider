"""
The build sequence of a design, for the drawing package's notes: `build_sequence(params, perf)` gives its steps, with the
design's own numbers from the modules that size the parts (`feather.cad`), so that every sheet says the same.
"""

import json
import re

import numpy as np

from feather import blades
from feather import constructions as con
from feather import design as d
from feather import geometry as geo
from feather import hardware as hw
from feather import repairs, structure
from feather.analysis.horn import PULL_TEST
from feather.cad import bom, builtup, jig, nesting, pod, tail, wing_mount

MM = 1e3
CG_TOLERANCE = 1.0  # [mm] (judged: about 0.5% of the mean chord of static margin)
LW_ASA_START = "Start at 260 C, 45% flow, 40 mm/s, bed 100 C, fan off, no retraction, the printer closed: it warps where a draft cools it (judged, after ColorFabb's data sheet: 240 to 260 C, bed 90 to 100)"
LW_PLA_START = "Start at 250 C, 45% flow, 40 mm/s, fan off, no retraction (judged, after ColorFabb's data sheet: each printer differs)"
PLA_START = "210 C, 0.15 mm layers, 100% infill (judged)"
TRIAL_RIB = 60.0  # [mm] Behind the spar, where the trial rib's weight hangs (judged: nearer than the tail's end, which folds sideways first); and its stubs of cap
TAIL_TOLERANCE = 1.2  # [mm] Of the root's trailing edge over the boom: half a degree of the wing's angle, the most that its jig passes too (`jig.TWIST`)
GLUE_ROOM = 20.0  # [mm] That the wing's mount is slid aft of its place while the boom gets its glue (judged)
TRIAL_ARM = 60.0  # [mm] From the trial root joint to each support (judged: with no D-box to hold them, longer caps fold sideways first)
WING_PARTS = ("Bench tests", "Trial pieces", "Jig", "D-box and ribs", "Joining the halves", "Proof load", "Film")  # Of a ribbed wing
PARTS = (*WING_PARTS, "Pod and boom", "Tail, hinges and horns", "Linkage", "Gyro", "The cell, in and out", "Balance, then glue the wing's mount", "First flight")  # Of the build, in their order: the linkage before the balance, for it weighs behind the CG
WIND = 0.5  # Of the glide's speed, the most for a first flight (judged: it always makes headway home, and a gust as strong leaves it under the fastest glide checked)
HAND = 1.8  # [m] Over the ground, of a launch (judged)
CLIMBED = 10.0  # [m] From which the throttle is opened beyond the first power's (judged: a fall from a closed throttle takes some 3 m)
LOW_RATE = (15.0, 5.0)  # [deg] Of the elevator, up and down, for the first flights (judged: a 25 deg turn asks some 14 up from the trim at 3 m/s; full up can buckle the D-box above `gentle`, and much down with the motor on dives)
MIX_STEP = 0.5  # [deg] By which the throttle's mix is changed in flight, and the most that it may be raised (the simulator: near the ground 2.5 deg comes down where 1 deg climbs away, 2027-01-01)
FIELD = 150.0  # [m] Clear all round for the first flights (judged: the last 5 m of height take some 64 m straight, and the climb at 45% some 90 m of path)
SWAP_TIME = 25.0  # [s] One cell out and the next in (judged, step by step: 3 + 5 + 7 + 4 + 6)
MARKS = 10.0  # [m] Between the two marks that the first glides are timed over (judged: the glide from the hand is some 23 m, its first 8 m not yet steady)
STICK, SHRINK = 100, 140  # [deg C] of the iron, to tack the film's adhesive and to shrink the film (judged, usual for both; their labels win)


def balance(params) -> dict:
    """The target CG x [mm, aft of the wing root's leading edge] and what sets it: `slide` (forward, aft) [mm] of the wing
    on the boom before its mount is glued, `per_slide` [mm] the CG moves the other way, relative to the wing, for 1 mm of
    it, and `battery` [mm], what the room behind the cell gives, aft."""
    dsn = d.make_design(params)
    masses = {k: float(v.mass) for k, v in dsn.mass_props.items()}
    total, x = sum(masses.values()), float(dsn.mass_props_TOGW.x_cg)
    slid = d.make_design({**params, **{k: params[k] - 1e-3 for k in ("x_nose", "x_tail", "ballast_x") if k in params}})  # The wing 1 mm aft, its mount with it
    return dict(x=x * MM, slide=wing_mount.slide_range(params), per_slide=(x - float(slid.mass_props_TOGW.x_cg)) * MM,
                battery=masses["battery"] / total * geo.battery_room * MM)


def balance_text(params) -> str:
    b = balance(params)
    fore, aft = b["slide"]
    return (f"CG {b['x']:.1f} mm aft of the root's leading edge, +/-{CG_TOLERANCE:g} (judged), the cell against its wall. The wing slides "
            f"{fore:.0f} mm forward to {aft:.0f} mm aft of its drawn place: each mm aft brings the CG {b['per_slide']:.2f} mm forward on "
            f"the wing, so {-aft * b['per_slide']:+.1f} to {fore * b['per_slide']:+.1f} mm; a pad ahead of the cell, up to {geo.battery_room * MM:.0f} mm thick, then "
            f"gives {b['battery']:+.1f} mm")


def screws_text(params) -> str:
    """The wing's two screws, in words."""
    m = wing_mount.layout(params)
    return " and ".join(f"M{wing_mount.screws[k]['d']:g} x {m['sold'][k]:g}{wing_mount.cut_text(m, k)} {where}" for k, where in (("rear", "ahead of the spar"), ("front", "behind the leading edge"))) + ", nylon, from above, with a flat screwdriver"


def hold_text(params) -> str:
    """Where to hold the airplane, and where not (an audit's figures, 2026-12-30)."""
    x0, x1, *_ = wing_mount.layout(params)["hold"]
    return (f"Hold it, and launch it, by the wing's mount: thumb and finger on its flat sides, under the spar, x {x0:.0f} to {x1:.0f}, between the ridges. NOT by the pod (its shell cracks at about {repairs.SHELL_PINCH:.0f} g of pinch), the nose between riblets ({repairs.NOSE_PRESS:.0f} g of a fingertip), "
            "the trailing edge, the ribs' tails or the film. To carry it, the other hand under the spar")


def flight_limits(params, perf) -> dict:
    """The speeds [m/s] not to pass in flight: `checked`, the fastest glide the optimizer trimmed; `dive`, the design's (both `perf`'s); `maneuvering`, the fastest at which full up elevator stays within the
    spar's limit (`structures.full_elevator`; NaN if none); `gentle`, that at which it pulls what buckles the D-box's sheet in bending, past which how stiff the wing is in twist is
    not known (at most `maneuvering`); and `never`, the pilot's: that at which the wing twists off in the bad case (`divergence`: `structures.BAD_CASE`, both at once) over `structure.AEROELASTIC_MARGIN`,
    and no faster than the page's glides are computed. `measured`: [(share of the balsa's stiffness, m/s)], what it may be raised to by the D-box's measured twist, the lift still that far ahead, and never past `dive`."""
    from feather.analysis import performance, structures

    key = json.dumps([params, perf], sort_keys=True, default=lambda v: np.asarray(v).tolist())
    if key not in _LIMITS:
        _LIMITS.clear()
        design, dive, checked = d.make_design(params), float(perf["dive_speed"]), float(max(perf["envelope_speeds"]))
        condition, bad = dict(velocity=perf["speed"], alpha=perf["alpha"], elevator=perf["elevator"]), structures.BAD_CASE
        apart = {share: structures.divergence_speed(design, condition, balsa=share, lift_ahead=bad["lift_ahead"]) for share in (bad["balsa"], 1.0, 1.25)}
        never = min(apart[bad["balsa"]] / structure.AEROELASTIC_MARGIN, dive)
        if never > checked:  # Is there a glide so fast?
            glides = performance.speed_polar(design, speeds=np.geomspace(checked, never, 4))
            never = min(max(np.asarray(glides["speed"])[np.isfinite(glides["sink_rate"])], default=checked), performance.POLAR_REACH * glides["min_sink"]["speed"])
        pull = structures.full_elevator(design)
        most = float(pull["maneuvering_speed"])
        if (sheet := structures.construction_margins(design, perf)["margins"].get("dbox_buckling_1g")) is not None:
            used = np.max((1 - np.asarray(sheet, float)) / (1 + np.asarray(sheet, float)))  # At 1 g (`constructions._margin`'s form)
            gentle = structures.maneuvering_speed(pull["speed"], pull["load_factor"], 1 / used)
        else:
            gentle = most
        never, most, gentle = (float(np.floor(10 * v + 1e-9) / 10) for v in (never, most, np.fmin(gentle, most)))  # As they are printed: a limit is never rounded up
        _LIMITS[key] = dict(checked=checked, dive=dive, maneuvering=most, gentle=gentle, divergence=apart[bad["balsa"]], never=never,
                            measured=[(share, never if share == bad["balsa"] else max(never, float(np.floor(10 * min(v / structure.AEROELASTIC_MARGIN, dive)) / 10))) for share, v in apart.items()])
    return _LIMITS[key]


_LIMITS = {}


def _trims(perf) -> tuple:
    """(speeds [m/s], elevator [deg]) of the design's trimmed glides, slowest first."""
    glides = sorted({(float(v), float(e)) for v, e in [(perf["speed"], perf["elevator"]), *zip(perf["envelope_speeds"], perf["envelope_elevators"]), *zip(np.ravel(perf.get("polar_speeds", [])), np.ravel(perf.get("polar_elevators", [])))]})
    return np.array(glides).T


def trim_clicks(params, perf) -> dict:
    """The transmitter's trim about the glide's, from the design's trimmed glides: `step` [deg of the ruddervators] of a click, the clicks `down` (out of the V) that make it fly 10% faster and `up` that
    make it 10% slower, and `most`, the clicks down to its last trimmed glide."""
    speeds, trims = _trims(perf)
    step, at = float(tail.pushrod_loads(params, perf)["step"]), lambda ratio: float(np.interp(ratio * perf["speed"], speeds, trims))
    return dict(step=step, down=max(1, round((at(1.1) - at(1.0)) / step)), up=max(1, round((at(1.0) - at(0.9)) / step)), most=int((trims.max() - at(1.0)) / step))


def first_trim(params, perf, hands_off=None) -> dict:
    """What the first glides are trimmed for: a `speed` [m/s] clear of the stall, the simulator's faster glide (`hands_off`), or 1.25 times that of least sink; the `elevator` [deg, out of the V] to begin with,
    between the design's own trim there (`ours`) and the simulator's (`theirs`), which has the wing's lift farther aft; and the `LD` there."""
    speed = hands_off["fast"]["speed"] if hands_off else 1.25 * perf["speed"]
    speeds, LDs = np.r_[perf["speed"], perf["envelope_speeds"]], np.r_[perf["LD"], perf["envelope_LD"]]
    ours = float(np.interp(speed, *_trims(perf)))
    theirs = hands_off["fast"]["elevator"] if hands_off else ours
    return dict(speed=float(speed), elevator=(ours + theirs) / 2, ours=ours, theirs=theirs, LD=float(np.interp(speed, *(v[np.argsort(speeds)] for v in (speeds, LDs)))))


def full_throttle_heat(params, perf) -> float:
    """What stays as heat in the motor, the ESC and the leads [W] at full throttle, at the speed of the design's own climb. The one number for it: the notes and the page."""
    from feather.analysis import mission

    s = mission.powertrain(1.0, perf["climb_speed"], battery_resistance=hw.battery(params)["resistance"], folding=blades.of(params))
    return float(s["motor_voltage"] * s["motor_current"] - s["shaft_power"])


def linkage_text(params=None) -> str:
    """What the linkage is, in one line, on every sheet."""
    return "a carbon pushrod a side"


def throw_text(params, perf=None) -> str:
    """The ruddervators' throws and how far the servo moves each pushrod for them, from its center, where the ruddervator is in the plane of its
    fixed panel (`tail.rod_travel`)."""
    into, out = tail.rod_travel(params, 0.0)
    trim = float((perf or {}).get("elevator", np.nan))
    way = f"; the trim for least sink, {abs(trim):.1f} deg {'out of' if trim >= 0 else 'into'} the V, is {abs(tail.rod_slide(params, -trim)):.2f} mm {'aft' if trim >= 0 else 'forward'}" if np.isfinite(trim) else ""
    return (f"+/-{tail.travel(params):.3g} deg from the fixed panel's plane, where the servo is centered: it draws the rod {into:.1f} mm forward to full throw into the V, and pushes it "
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


def rib_joint_shares(params, perf) -> dict:
    """What each rib's joint at the spar uses of each strength at its ultimate moment (`structures.rib_joints`, of the parts as drawn): {strength: by rib}. The one source for the sheet and the page."""
    from feather.analysis import structures

    moments, at = rib_moments(params, perf), [builtup.station(params, float(y)) for y in builtup.rib_stations(params)]
    return structures.rib_joints(params, moments, 3 * moments / np.array([(st.c - st.xs) / MM for st in at]))


def rib_joint(params, perf) -> dict:
    """The most used of `rib_joint_shares`: `share` of its `strength`, `asked`, the factor that a judged glue is to have besides, and `used`, the share of what that leaves."""
    strength, share = max(((k, float(np.max(v))) for k, v in rib_joint_shares(params, perf).items()), key=lambda q: q[1])
    return dict(strength=strength, share=share, asked=hw.joint_margin, used=share * hw.joint_margin)


def trial_joint(params) -> dict:
    """The trial root joint's sizes [mm] and loads [kg]: `into`, how far its plate, `long`, reaches between each stub's caps, `deep`, the plate, `gap`, the glue at each of its edges, as the wing's, `apart`,
    its caps, so that they have that; `needed`, and `breaks`, [(margin, part, strength)], the first to go first, in the trial as in the wing."""
    brace, root = builtup._brace(params), builtup.station(params, 0.0)
    deep, gap = builtup.brace_trial_depth(params), builtup.brace_gap(params)
    apart = deep + 2 * gap
    # Of a straight joint with the swept one's glue on each cap, and as much more as the caps, closer than the wing's on the mean, pull harder at the same moment
    into = brace["bond_area"] / min(brace["thickness"], root.cap_width) * (root.h_web + root.stack) / (apart + root.stack)
    needed = builtup.FITTING_FACTOR * 2 * brace["moment"] / (TRIAL_ARM / MM) / hw.g  # [kg]
    breaks = sorted([(brace["yield_margin"], "the plate", f"its yield, {hw.brace_yield / 1e6:.0f} MPa: it bends and stays bent"), (brace["bond_margin"], "the glue", f"{builtup.BRACE_BOND_STRENGTH / 1e6:.0f} MPa, judged")])
    return dict(into=into, long=2 * into + 1, deep=deep, gap=gap, apart=apart, needed=needed, breaks=breaks)


def trial_joint_note(params) -> str:
    """What the trial root joint should bear, and why, for the root joint's sheet."""
    t, brace = trial_joint(params), builtup._brace(params)
    expected = " and ".join(f"{part} {'at' if k else 'first, at'} about {t['needed'] * margin:.1f} kg (at {strength})" for k, (margin, part, strength) in enumerate(t["breaks"]))
    return (f"The trial joint of the build has a plate as weak as this one, and the same {t['gap']:.1f} mm of glue at each edge, its caps {t['apart']:.2f} mm apart. As they stand a little closer than the wing's do along its arms, it reaches {t['into']:.1f} mm between them, not {brace['arm']:.1f}: so a weight pulls its glue as hard as the wing's, and what goes first in it goes first in the wing. It passes at {t['needed']:.1f} kg, the ultimate load ({brace['moment']:.2f} N m, times {builtup.FITTING_FACTOR:g} for a fitting). "
            f"Expect {expected}. The {builtup.BRACE_BOND_STRENGTH / 1e6:.0f} MPa is a mean over the bond: its ends carry more, so a longer brace would add little")


def _trial_rib_load(params, perf) -> tuple:
    """(what the trial rib must carry [g], the shares of each strength that takes)."""
    from feather.analysis import structures

    most = float(rib_moments(params, perf).max())
    return most / (TRIAL_RIB / MM) / hw.g * 1e3, structures.rib_joints(params, [most] * 2, [most / (TRIAL_RIB / MM)] * 2)


def trial_rib_note(params, perf) -> str:
    """What the trial rib joint should bear, for the rib joint's sheet."""
    grams, share = _trial_rib_load(params, perf)
    return (f"The build's trial rib passes at {np.ceil(grams):.0f} g, {TRIAL_RIB:.0f} mm behind the spar: the most any rib bears at the ultimate load. "
            f"Its caps should lift at their bends at about {grams / share['kink'][1]:.0f} g (judged strengths).")


def _trials(params, sheets, perf=None) -> list:
    """What to try before the wing is built: the judged limits of its shape, and a root joint and a rib's joint loaded until they break."""
    kind, sv, root = params["wing_construction"], con.settings_of(params), builtup.station(params, 0.0)
    built_up, thick, t = kind in ("A", "A'"), builtup._brace(params)["thickness"], trial_joint(params)
    out = []
    if built_up:
        web = nesting.code([p for p in builtup.parts(params) if p.name.startswith("web_") and hasattr(p, "outline")][-1].name)
        riblets = [nesting.code(p.name) for p in builtup.parts(params) if p.group == "riblet"]
        riblets = f", {' and '.join(dict.fromkeys(riblets[::len(riblets) - 1 or 1]))} in 1/{round(0.0254 / sv.riblet_sheet)} in" if riblets else ""
        out += [f"Trial cut, all else hidden: rib 1 with a second tail (R01N, R01T, SR01T) in spare 1/{round(0.0254 / sv.rib_sheet)} in sheet{riblets}, and the shallowest web piece ({web}) in 1/{round(0.0254 / sv.web_sheet)} in low-tack tape on its back. Pass: no piece is crushed, torn or snapped.",
                "If they fail, fit a new blade, tape the sheet's whole back, and use more passes.",
                "If they fail again, cut by hand: the ribs from the sheets 'Ribs, full size', the rest from the mats' drawings (cut/, SVG), printed at full size.",
                f"If only the web snaps, slice it by hand, the tape on: a new blade along a straightedge, across a sheet's grain, as high as {_sheet(sheets, 'Spar schedule')} has it."]
        if not nesting.on_cricuts_list(sv.dbox_sheet * MM):
            out.append(f"Cut one gusset of the D-box's {sv.dbox_sheet * MM:.1f} mm balsa too: it is not on Cricut's list. Pass: a clean edge. If not, cut them by hand from templates/.")
        out += _sheet_test(params) + _glass_coupons(params)
        out.append(f"Sheet a short balsa leading edge, and sand it round to the root's nose gauge (print jig_nose_gauge_00). Pass: no light round it, radius {jig.nose_radius(params, 0.0):.2f} mm.")
    if kind in ("A", "A'", "H"):
        out.append(f"Cut a spare rib tail down to {hw.rib_tail_depth_min * MM:.1f} mm deep, the thinnest of the wing's, and handle it. Pass: it does not split.")
    out += [f"Make a trial root joint, straight. Saw and file its plate from the brace's {thick:g} mm 7075-T6 aluminium, {t['long']:.0f} mm long, edges square. Pass: {t['deep']:.2f} mm deep, as the brace is at its middle.",
            f"Make its two stubs of spar: {TRIAL_ARM + 20:.0f} mm of cap over and under a hardwood strip {root.cap_width:.0f} mm wide and {t['apart']:.2f} deep, which leaves the wing's gap for the glue. The strip stops {t['into']:.1f} mm short of one end.",
            f"Abrade and wipe the plate, and at once lay one ply of {hw.light_glass} over its long edges in slow epoxy: aluminium skins over within minutes. Overnight. Then scuff glass and caps, and wipe them.",
            f"Glue it first as the wing's right half: {t['into']:.1f} mm of the plate between the first stub's caps, {t['gap']:.1f} mm of glue at each edge, a weight over it. Pass: epoxy squeezes out along both edges. Overnight.",
            "Then as its left half, whose caps are closed by then: epoxy on the plate's other end, wiped again, and inside the finished second stub. Slide that on wet, to 1 mm from the first. Overnight.",
            f"Load the trial root joint: supports {TRIAL_ARM:.0f} mm either side of the gap, weight hung from its middle until it gives. Pass: it carries {t['needed']:.1f} kg. Under that, no wing with this joint.",
            f"Note what gave: {t['breaks'][0][1]} should go first, as in the wing ({_sheet(sheets, 'Detail: root joint')}){': bent for good' if t['breaks'][0][1] == 'the plate' else ''}. If {t['breaks'][1][1]} did, find out why: a shiny face, a gap in the glue, a nick."]
    if built_up:
        out += [f"Make a trial rib joint as on {_sheet(sheets, 'Detail: rib joint')}: the trial rib's nose and tail, over and under two {TRIAL_RIB:.0f} mm stubs of spar cap with a stub of web between.",
                "Put its rib caps on with CA, each in one length, over and under the spar caps.",
                f"Glue the nose's flat side to a board's edge, the rib upside down, to {builtup.JOINT_STEP:.0f} mm short of the spar. Put a finger's breadth of tape either side of the tail to keep it from folding over."]
        if perf and "aft_moment_ultimate" in perf:
            grams = np.ceil(_trial_rib_load(params, perf)[0])
            out.append(f"Hang weight from the tail {TRIAL_RIB:.0f} mm behind the spar until the trial rib breaks, and note where. Pass: it carries {grams:.0f} g. Under that, no wing with this joint.")
            out += _trial_fold(params, perf)
    return out


def sheet_swing(params) -> dict:
    """The test of a balsa sheet's stiffness in shear, along which the D-box's rests: a strip of it `wide` by `long` [mm], hung by one end, twists a `bar` of `weight` [g] and that length [mm] to and fro; `time` [s] of
    `swings` of them at the model's shear modulus (the strip's G w t^3 / 3, and what the bar's weight on a strip so wide adds, W w^2 / 12), and `soft`, at that of the bad case; and `mass` [g], what a whole sheet weighs
    as sold. The swings are small, about 10 deg: a strip turned by 90 stretches its edges, and is four times as stiff."""
    from feather.analysis import structures

    t, wide, long, bar, weight, swings = con.settings_of(params).dbox_sheet, 20.0, 400.0, 200.0, 20.0, 10

    def time(share):
        stiff = (share * hw.balsa_shear_modulus * wide / MM * t**3 / 3 + weight / 1e3 * hw.g * (wide / MM) ** 2 / 12) / (long / MM)
        return swings * 2 * np.pi * float(np.sqrt(weight / 1e3 * (bar / MM) ** 2 / 12 / stiff))

    return dict(wide=wide, long=long, bar=bar, weight=weight, swings=swings, time=time(1.0), soft=time(structures.BAD_CASE["balsa"]),
                mass=hw.balsa_density * t * hw.balsa_sheet_length * hw.balsa_sheet_width * 1e3)


def _sheet_test(params) -> list:
    """How to choose the D-box's sheets, as the same balsa can be a quarter softer: by weight, and by a strip's swing."""
    q = sheet_swing(params)
    return [f"Choose the D-box's sheets, {con.settings_of(params).dbox_sheet * MM:.1f} mm: weigh six whole ones, straight in the grain, no dark streaks. Pass: {0.9 * q['mass']:.1f} to {1.1 * q['mass']:.1f} g each.",
            f"Cut a strip {q['wide']:.0f} mm wide off each one's edge. Hang it by its end, {q['long']:.0f} mm free, and tape a {q['bar']:.0f} mm steel rod of {q['weight']:.0f} g, by its middle, across the lower end.",
            f"Turn the rod by 10 deg, no more, and let go. Pass: {q['swings']} swings to and fro in about {q['time']:.0f} s. Slower is softer: over {q['soft']:.0f} s, not for the D-box. Keep the quickest four for it" + (", the best two for the bottom." if con.settings_of(params).dbox_glass == "top" and con.glass_end(params) else "."),
            "Wet a small offcut of each kept sheet, and bend it across its grain round an 8 mm drill's shank. Pass: no crack. Sheet with a mottled face (C-grain) is the stiffest in shear, and the first to crack."]


def _glass_coupons(params) -> list:
    """What to make of the D-box's glass first, if it has any: its weight on a bit of sheet, and its stiffness, by a strip pulled along its threads (that of a ply with its threads at 45 deg
    in shear follows from it: G t = E t / (2 (1 + nu)), nu 0.12 for woven glass)."""
    if not con.glass_end(params):
        return []
    glass, wide, long, load = hw.vtail_skins["glass"], 20.0, 400.0, 2.0
    stretch = load * hw.g * long / (2.24 * glass["shear_modulus"] * glass["thickness"] * wide / MM)
    square = 0.1**2 * 1e3
    return [f"Glass coupon, with the tail's first skins: glass a 100 x 100 mm offcut of the D-box's sheet as the D-box's steps say. Pass: it gains {square * hw.dbox_ply_areal_density:.2f} g, {square * hw.dbox_ply_most:.2f} at most.",
            "Bend that coupon round a 50 mm tube, glass outside, then inside. Scuff it, and iron a strip of the wing's film on it with its adhesive. Pass: nothing lifts, cracks or turns white, and the film tears before it peels.",
            f"From the same batch, a strip of the cloth alone, threads along it, cured on film and trimmed to {wide:.0f} mm wide. Hang 200 g on it, make two marks {long:.0f} mm apart, and add {load:g} kg. Pass: they part by {stretch:.1f} mm at most."]


def _glass_steps(params, sheets) -> dict:
    """{"bottom": steps, "top": steps} to glass the D-box's sheets, those that are glassed: each dry and formed, where it will lie, before it is glued on, so that one too heavy costs a sheet and not a wing."""
    out = dict(bottom=[], top=[])
    for q in builtup.glass_budget(params):
        face, heavy = q["face"], q["area"] * builtup.GLASS_PRESSURE / hw.g
        out[face] = [
            f"Glass for the {face} sheet ({_sheet(sheets, 'Tooling: glass on the D-box')}): cut it along its template (templates/) with a rotary cutter, {bom.cloth('glass')}, threads at 45 deg to the span. Pass: {q['cloth']:.1f} g.",
            f"On the sheet, formed and dry, mark where its glass ends: rib {q['end']:02d}, y {q['y']:.0f} mm. Weigh the sheet to 0.01 g, and write that inside." if q["y"] < builtup.rib_stations(params)[-1] - 1
            else "Weigh the sheet, formed and dry, to 0.01 g, and write that inside.",
            f"Tape release film, 0.05 mm, over the template, the cloth on it. Roll in {q['resin']:.1f} g of laminating epoxy, all at 20 to 25 C, until no thread is white. No solvent in it: it softens the epoxy, and under film cannot leave.",
            f"Lay paper towel on, roll once, lift it, and again with fresh paper. Pass: cloth and resin, without the film, {q['wet']:.1f} g; dull all over, every thread seen, none white.",
            "Lay the sheet on it, outer face down, on the template's line. Rub it down from the spar's edge forward. Cut the film 20 mm outside, and turn all over together.",
            ("Lay it back in the cradle, glass down, its front edge against the shelf." if face == "bottom" else "Lay release film on the frame, and the sheet back on it, glass up, its front edge over the shelf.")
            + f" On it 10 mm of soft foam and {heavy:.1f} kg of sandbags, evenly. Overnight, or 24 h if the hardener is slow.",
            f"Peel the film off, trim the cloth flush with the sheet, a new blade. Pass: the sheet gained {q['gain']:.1f} g, {q['most']:.1f} at most. Heavier, or dry and white in places: make another. Nothing is glued yet.",
            "Warm the glassed sheet, lying free, for 6 h at 50 C, such as in an oven on its lowest, and let it rest a day. What the epoxy shrinks now cannot twist the wing later. Not in the jig, which softens.",
            *(["Scuff the glass's rear 5 mm with 240 paper, dull and no more: the film's adhesive goes there."] if face == "top" else []),
        ]
    if out["bottom"] and out["top"]:
        q = next(q for q in builtup.glass_budget(params) if q["face"] == "top")
        out["top"][:5] = [f"Glass the top sheet as the bottom one, from its own template: cloth {q['cloth']:.1f} g, resin {q['resin']:.1f} g, both once blotted {q['wet']:.1f} g. Mark its end, and weigh the sheet, as before."]
    return out


def _trial_fold(params, perf) -> list:
    """How to load the second trial rib tail at its rear end until it breaks, held as on the wing: the least known of what a hand or the grass does to the wing."""
    loads, s = repairs.rib_loads(params, perf), float(builtup.rib_stations(params)[1])
    down, up = float(loads["edge_down"][1]), float(loads["edge_up"][1])
    ribs, tails = builtup.rib_stations(params), [p for p in builtup.parts(params) if p.group == "rib" and p.name.endswith("_tail")]
    c = np.interp(ribs, np.asarray(geo.wing_stations(params), float) * ribs[-1], np.asarray(geo.wing_chords(params), float))
    # A push on its rear end bends the tail at least as much everywhere as the air does that makes the same moment at the spar: the air's falls off faster
    needed = np.ceil(1e3 / hw.g * np.max(rib_moments(params, perf) / (c * (1 - params["spar_x_over_c"]))))
    return [f"Trial rib tail: glue SR01T, its rib caps on, by its front end and both caps to a block's edge, and a stick of its length to the same edge {s:.0f} mm either side of it.",
            "Glue a piece of the TE strip across the three rear ends, and film along the three top edges, shrunk just taut: they keep the rib upright, as on the wing.",
            f"Stand the block on a scale, weighted so that it cannot tip, and zero it. Push the rib's rear end down until the rib folds or its cap lifts. Pass: it carries {needed:.0f} g, the air's most with its factor.",
            f"Write the load down: the ribs' loads in the table of repairs go with it ({np.floor(down):.0f} g down and {np.floor(up):.0f} up are computed).",
            f"Under {needed:.0f} g: a cap that lifted, abrade and glue anew. Wood that gave: glue each rib's spare tail flat on the first's side once the wing is off the jig ({sum(p.mass() * bom.copies(p) for p in tails) * 1e3:.1f} g). Try a pair so first."]


def _fit_coupon() -> list:
    return [f"Print jig_fit_coupon: five slots, 0 to 0.2 mm wider than the rib sheet, a notch at the 0. Stand the trial rib's tail in each. Pass: the snuggest that takes it without force is the middle one, {jig.FIT:g}.",
            "If it is another, set the slicer's XY compensation of holes by the difference and print the coupon again. Only then print the rest of the jig (jig/printed/)."]


def _twist_text(params) -> str:
    """The twist's tolerance, as light under one end of each rib's tail."""
    return "Pass: each rib on both its seats, or off one by at most " + ", ".join(f"{g:.2f}" for g in jig.twist_light(params)) + f" mm, root to tip ({jig.TWIST[0]:g} deg). The limit is twice that."


def ribs_named(ribs) -> str:
    """As "rib 2", or "ribs 2, 3 and 4"."""
    return f"rib{'s' if len(ribs) > 1 else ''} " + " and ".join(filter(None, (", ".join(map(str, ribs[:-1])), str(ribs[-1]))))


def _bevel(params, sheets) -> list:
    """How the root ribs' edges are sanded to the wing's surface, which leans against them by the dihedral."""
    lean, t = params["wing_dihedral"], jig.rib_sheet(params)
    rib = nesting.code("rib_00_tail")
    return [f"Bevel the two root ribs ({rib} and {rib}L; the spares too): the wing's surface leans {lean:.1f} deg against them. Glue 240 paper on the leaning face of jig_bevel_guide ({_sheet(sheets, 'Detail: root ribs')}).",
            "Ink the rib's long edges with a felt pen. Lay it on a scrap of its own sheet on a flat table, the face that was up on the mat DOWN.",
            f"Rub the guide along the TOP edge, its foot flat on the table. Pass: the last ink has just gone: {t * np.tan(np.radians(lean)):.2f} mm off the lower corner, nothing off the upper.",
            "Turn it over, that face UP. Do the BOTTOM edge the same way. Pass: as before; the two bevels are parallel."]


def _le_strip(params, strips) -> list:
    """The step that readies the leading-edge strip, if it needs one: cracked where it turns too sharply to bend, butted where one length does not reach."""
    (part,) = [p for p in builtup.parts(params) if p.name == "le_strip"]
    steps = [f"Crack the LE strip half through where it turns too sharply to bend ({strips}), with CA in the crack."] if builtup.turns(part) else []
    return steps + ([f"Join the LE strip end to end at a rib, for it is {part.length():.0f} mm long and is sold in {bom.BALSA_LENGTH:.0f}."] if part.length() > bom.BALSA_LENGTH else [])


def _le_rod(params) -> str:
    (part,) = [p for p in builtup.parts(params) if p.name == "le_rod"]
    if builtup.turns(part):
        return "in lengths that butt where the edge turns too sharply to bend it"
    return "in lengths that butt at a rib" if part.length() > bom.CARBON_LENGTH else "in one length: it bends to the edge"


def _wing_ribbed(params, perf, sheets) -> list:
    """[(title, steps)] of `WING_PARTS` from the jig on."""
    kind, box = params["wing_construction"], params["wing_construction"] != "H"
    le, spar = (np.abs(np.diff([f(y) for y in builtup.rib_stations(params)]) / np.diff(builtup.rib_stations(params))) for f in (lambda y: builtup.station(params, y).to_half([0.0, 0.0])[0], lambda y: builtup.station(params, y).x_spar))
    slants, spar = " to ".join(dict.fromkeys(f"{np.degrees(np.arctan(v)):.0f}" for v in (le.min(), le.max()))) + " deg", float(spar.max())  # How far back the leading edge runs, and the spar per mm
    brace, hand, t_rc = builtup._brace(params), _by_hand(params), params["rib_cap_thickness"] * MM
    y0, y1, y2 = builtup.web_span(params)
    i, cant = jig.joining_rib(params), params["wing_dihedral"]
    y_stand = jig.to_airplane(params, float(builtup.rib_stations(params)[i]), jig.datum_z(params))[0]
    bare = sorted({p.name[7:9] for p in builtup.parts(params) if p.name.startswith("gusset_")})  # The ribs outboard of the web
    bare = ribs_named(bare) if bare else ""
    root_joint, strips = _sheet(sheets, "Detail: root joint"), _sheet(sheets, "Detail: edge strips")
    abrade = f"Abrade the inner face of {'all four' if box else 'both'} spar caps over their last {np.ceil(brace['arm']) + 3:.0f} mm at the root with 240 paper, and wipe them with alcohol. Tape over the last {np.floor(brace['arm'] - 1):.0f} mm, the tape's end hanging out at the root to pull it by: the brace is glued there."
    fit = [f"Saw two braces from the {brace['thickness']:g} mm aluminium, and file them alike to the outline on {root_joint} (templates/), their edges square to their faces. Pass: {brace['height']:.2f} mm deep at the middle, square to the edges.",
           f"Abrade both braces and wipe them. At once lay one ply of {hw.light_glass} over each long edge and its corners in slow epoxy, under release film and a weight: it keeps the aluminium off the carbon. Overnight.",
           "Glue each brace to the back of a printed root block (root_block, jig_dummy_block) with slow epoxy, both abraded just before and wiped, their middles in line. The block's back sets its lean. Overnight.",
           "Pull the caps' tape off. Slide each brace in from the root, along the caps, " + ("the top cap dry in its notches" if box else "between two offcuts of cap held on the web") + ". Sand the block where it binds. Pass: it stops with its middle at the root's face.",
           "Hold a multimeter from the brace, in its place, to either cap's abraded end. Pass: no contact.",
           "Keep the better one for the wing. Sand the other until it goes in with one wrap of thin release film taped to it: the dummy. No wax, for the caps are glued there."]
    notch = " through the fence's notch" if box else ""
    slot = [f"In the RIGHT half, scuff and wipe the brace's glass, not through it, and the caps' ends. Set it in slow epoxy, no CA: {builtup.brace_gap(params):.1f} mm at each edge, half of its {2 * brace['arm']:.0f} mm standing out{notch}.",
            f"Its block goes with it, in slow epoxy on the bottom {'sheet and against the LE strip' if box else 'skin'}.",
            "In the LEFT half, put the dummy in its film, with its block, in the same place. No glue touches either, now or later."]
    gusset = "Glue the root gusset (RG) on edge behind the brace, from the web and the caps to the root rib's face."
    shut = sorted({int(p.name[7:9]) for p in builtup.parts(params) if p.name.startswith("gusset_") and p.label.endswith("on the caps' aft edges")})  # Too thick to go between the caps there
    edge = "Their front edge goes between the caps" + (f", at {ribs_named([f'{i:02d}' for i in shut])} on the caps' rear edges" if shut else "")
    corner = [f"Glue the gussets (G) of {bare} from behind, flat in the corners of tail and caps, halfway up, CA along both. {edge}."] if bare else []
    runs = builtup.te_runs(params)
    spliced = [run["last"] for run in runs[:-1]]
    through = ", ".join(f"T{k + 1} through {ribs_named(range(run['first'] + 1, run['last']))}" for k, run in enumerate(runs) if run["last"] > run["first"] + 1).replace(" through", " runs on uncut through", 1)
    if spliced:
        te = [f"Cut the TE strip to the table on {strips}: {len(runs)} lengths, mitred to meet at {ribs_named(spliced)}." + (f" {through}." if through else ""),
              f"At {ribs_named(spliced)} put a slip of {jig.SPLICE_ROOM:g} mm foam tape, film over it, in the rest's pocket, and the splice on it, abraded, slow epoxy on top.",
              f"Lay the strips on the rest and the splice{'s' if len(spliced) > 1 else ''}, abraded there, a touch of CA at each mitre. Pass: the tails' ends touch them."]
    else:
        te = [f"Lay the TE strip on its rest in one length, root to tip, its ends cut to the table on {strips}. No cut at any rib. Pass: the tails' ends touch it."]
    check = "Look along the span under the ribs. " + _twist_text(params) + " If more, find what lifts it."
    scarf = "their" if con.settings_of(params).bottom_covered else "the top ones'"
    caps_on = [f"Cut two rib caps for each rib, in one length each, to the table on {_sheet(sheets, 'Detail: rib joint') if box else strips}. Sand {scarf} aft ends to a scarf.",
               "On a flat table, glue each bottom cap along the middle of its rib tail's lower edge with thin CA" + (", from the rear end to the spar cap's notch. What is ahead of that stays free. Pass: no gap." if box else ". Pass: no gap."),
               f"Tape the root ribs' caps along the middle of their bevels while the CA sets: they have to bend {builtup.root_strip(params)['bow']:.1f} mm sideways. So later the top ones."]
    seats = ["Measure the seats with calipers, from a print's underside to the floor at its open end, against the rib table. Pass: within 0.1 mm. If low, lay clear tape on the floor; if high, sand it."]
    tip = "Glue the tip's gusset flat in its corner with the TE strip."
    mount = wing_mount.layout(params)
    x_front, x_rear = mount["x_front"], mount["x_rear"]
    nick = (f"The right half's root block stands half out, its two screw holes in view. Nick the root edges of both {'sheets' if box else 'skins'} at each hole's middle, {x_front:.1f} and {x_rear:.1f} mm behind the leading edge: the holes go on through there later.")
    lift = "Off the jig, once all of it has cured: slide the root fence away, peel the tapes, and lift the half straight up by the spar at both ends. Draw the left half's dummy out along the caps."
    if box:
        one = len([p for p in builtup.parts(params) if p.group == "dbox"]) == 2  # Top and bottom
        jig_ = [
            f"Lay each mat's sheets side by side, butted and taped, not glued: as many as its legend says (cut/), {hw.cricut_wood[1] * MM:.0f} mm long, a third one cut to {min(nesting.SHEETS) * MM:.0f} wide. No wider: the wood passes under the star wheels.",
            "First cover the back of the web's sheet with low-tack tape where its pieces (W) lie on the mat: cut with them, it carries them.",
            "Cut the parts (cut/). Those whose code begins with S are a spare set of ribs: put them by.",
            f"Cut the D-box's sheets by hand{', each in one length,' if one else ''} on {bom.BALSA_LENGTH:.0f} mm sheets, along their templates (templates/), printed at full size. The tongue at the top ones' root stays on.",
            *_bevel(params, sheets),
            *caps_on,
            abrade,
            *seats,
            "Tape the plan (templates/board_plan.pdf) to a board. Pass: the board is flat to 0.2 mm.",
            "Fix the jig on the plan: the D-box's cradle with packing tape in its trough, the TE rest, and last the root fence, its face on the plane of symmetry.",
        ]
        glass = _glass_steps(params, sheets)
        half = [
            "Bottom D-box sheets first: wet them, lay them in the cradle, front edge against the shelf, sandbags on, and let them dry there. Pass: they lie in it with no force.",
            *glass["bottom"],
            "Tape their front edge to the shelf, short of its notches." + ("" if one else " Glue their joints."),
            f"Rib tails down into their seats, dry, the root rib's face on the fence, leaning {cant:.2f} deg. Each bottom cap's free end lies on the sheet, to {builtup.JOINT_NOSE:.0f} mm behind the LE strip's place (the root's to {builtup.ROOT_STRIP:.0f} mm ahead of the spar cap's).",
            *te,
            check,
            f"Wet the sheet where the spar cap will cross each strip, press the strip in with a thumbnail, and fix it with CA once dry. Pass: flush ({t_rc:.2f} mm).",
            "Slide the bottom spar cap in from the front, over the strips and into the tails' notches, flush with the sheet's aft edge." + (f" {bare[0].upper() + bare[1:]} have no notch: they butt on it." if bare else ""),
            "Glue it on sheet and strips with thin CA, under sandbags. Keep CA off its taped end.",
            f"Then glue the tails with thin CA to the cap and the TE strip, {bom.EDGE_WEIGHT:g} g on each rear end, and keep CA off the seats. The root rib clears the cap: leave it for its gusset.",
            tip,
            "Chamfer the LE strip's lower front corner to the bottom sheet's inside, about 1 mm back from its front face.",
            *_le_strip(params, strips),
            f"Glue the LE strip on the sheet, held to its line with low-tack tape until the glue has set. Pass: its front face is {con.settings_of(params).dbox_sheet * MM:.1f} mm behind the leading edge.",
            f"Glue in the rib noses, each along its bottom cap's front end. The root has none: the block goes there. First sand each front end to the LE strip, which runs back {slants}. Pass: it lies flat on it.",
            *(["Glue in the riblets (RL) like the noses, on the cap, each at its notch in the cradle's shelf (their y: the table after 'Ribs, full size'). Pass: each touches a straightedge laid across two ribs."] if len(builtup.riblet_stations(params)) else []),
            *fit,
            f"Glue the web pieces on the bottom cap with CA, in their numbers' order, plumb against the noses' square ends, from y {y0:.0f} (the brace's end) to {y1:.0f}. A touch of CA in each butt between two: it carries the shear.",
            "Once it has set, pull their tape off upward, before any glue goes on the ribs' ends.",
            f"Medium CA where ribs and riblets end on the web: cut square, they touch it at one corner, and stand {spar * jig.rib_sheet(params):.1f} mm off at the other.",
            *_wedge(params),
            *slot,
            gusset,
            "Top cap into the notches. Right half: slow epoxy on the brace's top edge and 5 mm past its end, CA on the web beyond. Left half: CA on the web only, none within 5 mm of the dummy.",
            "Lay a sandbag on the right half's top cap, over the brace. Pass: epoxy squeezes out along both edges of the brace, at the root and behind it. Overnight, before the next job.",
            *corner,
            f"Glue the top rib caps on with CA, from {builtup.JOINT_NOSE:.0f} mm behind the LE strip over the spar cap to their scarfs, lapped on the TE strip. Press over the seats only. On the left half's root, none on the dummy block. Pass: no gap under any.",
            "Tape the root rib's along the middle of its bevel, as before. Pass: a straightedge across ribs 00 and 01 lies flat on both strips.",
            "Chamfer the LE strip's upper front corner with a sanding block along the span, resting on rib noses and riblets; take nothing off those. Pass: about 1 mm back, so that the top sheet lies without a step.",
            f"Wet the top sheets, form them over the frame under sandbags, and rub them down where a rib cap crosses the spar cap. Let them dry. Pass: at most {t_rc:.2f} mm stands proud there.",
            *glass["top"],
            "Close the box on the jig: glue the top sheets with aliphatic to LE strip, ribs, riblets and cap, on the right half with slow epoxy to the block, front edge taped to the shelf, tongue on the root gusset, sandbags on. Overnight: the cradle sets the twist.",
            lift,
            *_box_twist_steps(params, perf),
            nick,
            "Put the half in soft foam. Trim the two sheets' front edges flush with each other.",
            f"Tape a straightedge along the seam, its edge on it, one length after another. Along it file a groove {hw.cap_stocks[hw.leading_edge_rod]['width'] * MM:g} mm wide and deep with a folded strip of 240 paper.",
            f"Lay the leading edge's carbon rod in the groove dry, taped down every 50 mm, {_le_rod(params)}. Pass: it lies flush along its whole length. If not, file there.",
            "Wick in thin CA between the tapes. Once it has set, peel them, and wick in the rest.",
            f"Try the nose gauges with a {jig.nose_drill(params):.1f} mm drill's shank. Pass: it reaches the bottom of each slot. If not, clear the slot with a needle file.",
            "Then sand the nose round, 240 paper on a soft block, along the span, from both surfaces to the front, until the paper just touches the rod, never into it. Wear a mask: carbon dust.",
            *(["On the glass, sand only the front 2 mm: three strokes go through it. There the strip behind carries the twist; farther back a bare patch wants new glass, 20 mm past it."] if glass["top"] + glass["bottom"] else []),
            "Set each rib's nose gauge (one notch more than the rib's number; turned over for the left half) square to the chord. Pass: no light round it. Radius, root to tip: " + ", ".join(f"{jig.nose_radius(params, y):.2f}" for y in builtup.rib_stations(params)) + " mm.",
        ]
    else:
        ahead = jig.CLEAR + 4
        jig_ = [
            "Hot-wire the nose cores (hotwire/). Keep the lower offcuts: they are the cradles.",
            *_bevel(params, sheets),
            *caps_on,
            *seats,
            "Tape the plan to a board. Pass: the board is flat to 0.2 mm.",
            f"Fix the rail and the TE rest on it; the root fence waits. Set the cradles in line {ahead:.0f} mm AHEAD of their places, lined with release film.",
        ]
        half = [
            f"Join the nose panels in the cradles. Glue the web upright on their aft face from y {y0:.0f} (the brace's end) to {y1:.0f}, CA in each butt. Relieve the foam where the brace stands.",
            *_wedge(params),
            *fit,
            abrade,
            f"Cut the cloth (templates/: {bom.cloth('glass', full=True)}).",
            f"Wet the cloth on film with laminating epoxy, blot it, and lay it in the cradles. Pass: it weighs {hw.glass_ply['areal_density'] / hw.skin_cloths['glass'][0]:.1f} times as much as dry.",
            "Slow epoxy on the bottom cap: lay it on the cloth's lower aft edge, and the nose with its web down on it.",
            *slot,
            "Lay the top cap, epoxied, into its step.",
            "Wrap the cloth round the leading edge to the top cap's aft edge, film over it. A turn of release tape round both caps every 50 mm; sandbags end to end. Overnight: the cradles set the twist.",
            "Trim the aft edges and the root.",
            f"Rib tails down into their seats, dry, the root rib leaning {cant:.2f} deg outboard.",
            *te,
            f"Slide nose and cradles together {ahead:.0f} mm aft to their lines: the ribs' fronts enter between the caps and meet the web. Push the root fence against the root rib, its notch over the brace.",
            check,
            "Only then glue the tails to web, caps and TE strip.",
            tip,
            gusset,
            *corner,
            "Top rib caps on, their aft ends sanded to a scarf and lapped on the TE strip.",
            lift,
            nick,
        ]
    hollow = min(jig.twist_light(params)[k] for k in (0, i))
    first, limit, stick = jig.twist_light(params)[i], jig.TWIST[1] / jig.TWIST[0], box_twist(params)["stick"]
    half.append("Build the other half the same way, on the plan's left pages, with the parts named _L, on a second board. Leave both jigs standing until the film is on.")
    joining = [
        f"Dry-fit the halves: start the left one {hand['way'][0]:.0f} mm out and {hand['way'][1]:.1f} mm {'aft' if hand['way'][1] >= 0 else 'forward'} of home, and slide it onto the brace ALONG ITS SPAR CAPS. Sand the block or file the brace where it binds. Pass: the root ribs meet.",
        f"Choose a flat surface at least {bom.joining_length(params) / MM:.2f} m long, such as a table.",
        f"Lay a straightedge as long along it, across it at each stand, and along both its diagonals, which alone show a twist. Pass: no hollow over {hollow:.2f} mm. If not, shim the stands with paper.",
        f"Set the joining stand (jig_joining_root) at its middle, and a tip stand each side under rib {i:02d}, its middle {y_stand:.1f} mm from the plane of symmetry.",
        "Wipe the left caps' abraded ends with alcohol, now that the dummy is out. Scuff the brace's glass, not through it, and its bare faces, and wipe them just before the glue.",
        "Work slow epoxy, no CA, into the brace's top and bottom edges, a film of it on its faces too. Spread it inside the left caps, round the block, on the left sheets' inside there, and on the root ribs.",
        "Join, standing in the seats: slide the left half on in the hands, then set both down, the root ribs side by side in the joining stand. Clothes-pegs on the root ribs; overnight. Pass: no gap under any rib.",
        f"The twist, first check, the joint cured, the wing on its stands. Pass: no gap over {first:.2f} mm under either end of rib {i:02d}, on either side. Up to {limit * first:.2f}, note the side for the film's shrinking. Over that, make the joint again.",
        f"The halves against each other, whatever the table: tape a light {stick:.0f} mm stick on edge under rib {i:02d}'s bottom cap on each side, against both its ends.",
        f"Sight from one stick to the other. Pass: their ends within {stick * np.sin(np.radians(jig.TWIST[0])):.1f} mm of parallel. Over twice that, make the joint again.",
        f"Drill the wing's two screw holes at the nicks, {x_front:.1f} and {x_rear:.1f} mm behind the leading edge. First prick the bottom sheet there with a pin, to find the block's own holes.",
        "Drill up through them and both sheets, square to the bottom sheet's crease: 2.2 mm in front, 3.2 behind.",
        "Countersink them from above by hand. Pass: each head lies flush, its rim on the block. Thin CA round the edges.",
    ]
    caps = [
        f"Lay the wing right way up on two foam blocks under the spar at rib {hand['i']:02d} each side, y {hand['y']:.0f} mm.",
        "Put an M3 x 20 steel screw down through the block's rear hole, a wide washer and a nut under it, and a loop of cord round it above the washer.",
        f"Proof-load the joint: hang {hand['mass']:.0f} g from the cord for a minute, the limit load. Pass: no creak, and both tips come back to their height. If not, the joint is not to fly.",
    ]
    if box:
        caps.append(("Seal the D-box where it has no glass" if con.glass_end(params) else "Seal the bare D-box") + f": sand it, and brush on one thin coat of clear nitrate dope thinned 1:1. Let it dry in the cradle. Pass: about {builtup.sealer_mass(params) * 1e3:.1f} g on the wing, dry.")
    up = 2 * jig.half_span(params) * np.sin(np.radians(cant)) * np.cos(np.radians(cant))
    aft = f"the {'top sheet' if box else 'glass'}'s aft {builtup.FILM_GLUE_MARGIN:.0f} mm"
    frame = film_frame(params)
    iron = [f"First try the iron and the film on a frame: a stiff stick and {frame['span'] * MM:.0f} mm of the TE strip's carbon, lying flat, {frame['depth'] * MM:.0f} mm apart, a stick between their ends that the strip can pivot on.",
            f"Glue film to those two only, and shrink it as on the wing. Pass: the strip's middle bows in by {frame['bow'] * MM:.1f} mm at most. If it bows more, shrink cooler{film_limit_text(params, perf)}.",
            f"The film's adhesive goes on {aft}, on the TE strip, the root and the tip rib, and in a thin line on the top cap of every rib between: the film keeps them upright. Let it dry.",
            f"Set the iron on scrap: about {STICK} C to stick the film, {SHRINK} C to shrink it (judged; the labels win). Keep it off the jig, whose LW-PLA softens near 60 C{'' if box else ' and whose foam melts'}."]
    cradle = [f"For the shrinking, lay a half in its cradle, sandbags on the nose from its front edge to the spar. The other half's tip stands {up:.0f} mm up: prop it at the tip rib and at mid-span.",
              "Take the TE rest off the board. Lay card and a folded cloth over the ribs' front seats, under the open bays."]
    behind = "Keep the iron behind the spar cap, never over the cradle, and move on after a second or two. Leave the sandbags on until the film is cold."
    if kind == "A'":
        film = [
            *iron[:2],
            iron[3],
            "Bottom film first. Turn the wing over, each D-box on soft foam blocks under the ribs.",
            f"Brush heat-activated adhesive on the bottom sheet's aft {builtup.FILM_GLUE_MARGIN:.0f} mm, over the spar cap, on the TE strip and on the WHOLE length of every bottom rib cap: over the hollow the film pulls off each with {builtup.film_pull(params):.1f} N per m.",
            "Iron the film on the sheet's aft edge, press it into the hollow along each rib, middle first, then on the TE strip. Try it on a spare rib first.",
            "Shrink it as it lies, the bottom up, only until it is flat, keeping 5 mm off the ribs.",
            "Turn the wing back. " + iron[2],
            "Cover the top aft of the spar, both halves, before either is shrunk, each on a folded towel. Stick the film to its frame, then along each rib.",
            *cradle,
            "Shrink the top. " + behind,
            "Finish top and bottom in turns, a little at a time. Sight both halves' ribs in line after each: a twist comes out with heat on the other side.",
        ]
    else:
        film = [
            *iron,
            "Cover the top aft of the spar with Mylar, both halves, before either is shrunk, each on a folded towel, off the jig. Stick the film to its frame, then along each rib. The bottom stays open.",
            "At the root each half's film lies on its own rib's bevel. Trim both in the valley between the two.",
            *cradle,
            "Shrink the two halves in turns, a third of the way each time. " + behind,
        ]
    film.append("The twist, last check, the film cold, weights and cloth off, the TE rest back on its lines: each half in its jig by its own weight. " + _twist_text(params))
    if box:
        film += ["Over the limit, twist that half by hand as far past the design's angle the other way, have it held so, and iron the film tight, off the jig. Let it cool and check again.",
                 "What does not come out in three goes is in the D-box: note it. Trim the airplane for it only if both halves are within the limit."]
    else:
        film.append("Over the limit, shrink the film again with that half held twisted the other way.")
    return list(zip(WING_PARTS[2:], (jig_, half, joining, caps, film)))


def _wedge(params) -> list:
    """The steps for what fills the gap between the caps outboard of the web."""
    (_, y1, y2), (_, y3, grams) = builtup.web_span(params), builtup.web_filler(params)
    if y2 < y1 + 1:
        return []
    a, b = (max(builtup.station(params, y).h_web, 0.0) for y in (y1, y2))
    out = [f"Sand a strip of 1/16 in square balsa to a wedge, {a:.1f} mm high at one end, {b:.1f} at the other, grain along the span. Glue it on the bottom cap from y {y1:.0f} to {y2:.0f}."]
    if y3 > y2:
        out.append(f"From there to y {y3:.0f} the gap is too thin for wood. Fill it, just before the top cap goes on, with slow epoxy thickened with microballoons, flush with the web's top ({grams * 1e3:.2f} g on both halves).")
    return out


def _film_first(params, perf) -> tuple | None:
    """(what gives first as the film pulls harder than assumed, how hard it pulls then over the assumed), by the page's film limits (`make_package.film_limits`)."""
    if not perf or "aft_moment_ultimate" not in perf:
        return None
    from make_package import film_limits

    key = json.dumps([params, perf], sort_keys=True, default=lambda v: np.asarray(v).tolist())
    if key not in _FILM:
        _FILM.clear()
        _FILM[key] = film_limits(params, perf)
    film, words = _FILM[key], dict(rib_cap_wrinkling="the rib caps' factor of 1.5 against wrinkling is gone", te_strip_buckling="the trailing-edge strip buckles", te_strip_tipping="the trailing-edge strip's factor of 1.5 against tipping over is gone", te_strip_strength="the trailing-edge strip breaks")
    reached = [(tension, words[member]) for member, tension in film["limits"] if member in words and tension is not None]
    return (min(reached)[1], min(reached)[0] / film["assumed"]) if reached else None


_FILM = {}


def film_limit_text(params, perf) -> str:
    """What gives first where the frame's strip bows more, and at which bow, to go on a step."""
    first = _film_first(params, perf)
    return f": at {first[1] * film_frame(params)['bow'] * MM:.1f} mm {first[0]}" if first else ""


def _wing_molded(params) -> list:
    brace = builtup._brace(params)
    return ["Hot-wire the cores in three passes: top, bottom, the slot. Join the panels.",
            f"Abrade the caps' inner faces at the root, for the brace. Lay the caps and web in the slot, the web from y {brace['y1']:.0f}: the brace's place stays open.",
            "Bag the skins on the Mylar mold sheets, the cores in their cradles on a flat board, which hold the twist. Cure.",
            "Demold. Trim the TE and the flash.",
            "Epoxy the brace into one half, slide the other onto it along its caps, and join them in their cradles on the V-blocks and the tip stands. Overnight."]


def box_twist(params) -> dict:
    """The twist of a half's closed D-box between two ribs under a known torque, by the stiffness that the wing's divergence
    speed rests on (`structure.wing`'s GJ): `inner` and `outer`, the ribs' numbers, `weight` [g], moved by `arm` [mm] along a
    stick across the outer one, the `stick`'s length [mm], and the `twist` [deg] that this makes. The weight's own place on the
    wing stays, so its bending drops out."""
    ws, y = d.wing_structure_of(params), builtup.rib_stations(params)
    inner, outer, stick, arm, weight = 1, len(y) - 1, 300.0, 200.0, 5.0
    span = np.linspace(y[inner], y[outer], 201)
    compliance = np.trapezoid(1 / np.interp(span, np.asarray(ws["eta"], float) * y[-1], np.asarray(ws["GJ"], float)), span) / MM  # [rad/(N m)]
    return dict(inner=inner, outer=outer, stick=stick, arm=arm, weight=weight, twist=float(np.degrees(weight / 1e3 * hw.g * arm / MM * compliance)))


def film_frame(params) -> dict:
    """The trial of the film's tension: film between a stiff bar and a free length of the trailing-edge strip, 'span' [m] long and 'depth'
    [m] apart, bows the strip's middle in by 'bow' [m] at the assumed tension, and in proportion: a beam held at its ends, 5 T s^4 / (384 EI)."""
    settings, span = con.settings_of(params), 0.15
    strip = hw.cap_stocks[settings.te_strip]
    bow = 5 * hw.mylar_shrink_stress * settings.mylar * span**4 / (384 * hw.carbon_youngs_modulus * strip["height"] * strip["width"] ** 3 / 12)
    return dict(strip=settings.te_strip, span=span, depth=0.15, bow=bow)


def _box_twist_steps(params, perf=None) -> list:
    """How to measure the D-box's stiffness in twist, on which the speed never to exceed rests, and what speed the measured one allows."""
    t = box_twist(params)
    rise, lim = t["stick"] * np.radians(t["twist"]), flight_limits(params, perf) if perf and "envelope_speeds" in perf and "dive_speed" in perf else None
    tip = repairs.loads(params, perf)["tip"] if perf and "aft_moment_ultimate" in perf else None
    weigh = "" if tip is None else f" Each at most {max(0.3, min(3.0, np.floor(10 * (tip / 2 - t['weight'])) / 10)):.1f} g: {tip:.0f} g on the tip break the wing."
    return [f"Measure how stiff the closed D-box is in twist. Lay the half's root end on the table's edge, its nose up to rib {t['inner']:02d} between two soft foam blocks with sandbags on top, the rest standing out free.",
            f"Tape a light stick, {t['stick']:.0f} mm long, along the chord on rib {t['outer']:02d}, marked {t['arm'] / 2:.0f} mm ahead of the spar and as far behind. Tape one like it on rib {t['inner']:02d}, for what the foam gives.{weigh}",
            f"Hang {t['weight']:.0f} g from the outer stick's front mark. Measure how much higher each stick's front end is than its rear. Move the weight to the rear mark, and measure again. Pass: the outer stick's change less the inner's is {rise:.0f} mm at most.",
            *([] if lim is None else ["Write on the wing how fast it may ever fly, by that change: " + ", ".join(f"{v:.1f} m/s up to {rise / share:.0f} mm" if k == 0 else f"{v:.1f} at {rise / share:.0f}" for k, (share, v) in enumerate(lim["measured"]))
               + f", in proportion between, never over the design's {lim['dive']:.1f}. Over {rise / lim['measured'][0][0]:.0f} mm: look for an open seam, and do not dive it."])]


def _tail_skins(params, sheets) -> list:
    """The layup of the V-tail's skins, if it has any."""
    skin = hw.vtail_skins.get(params.get("vtail_skin"))
    if skin is None:
        return []
    name, core = params["vtail_skin"], params.get("vtail_core") or "balsa"
    dry, thick = hw.skin_cloths[name][0], params["vtail_sheet_thickness"] * MM
    a, b = tail.taper_line(params)
    back = f"{a:.1f} mm" if abs(a - b) < 0.05 else f"{a:.1f} (root) to {b:.1f} mm (tip)"
    epoxy = (skin["areal_density"] - dry) / dry
    tip, long = params.get("vtail_tip_sheet_thickness", params["vtail_sheet_thickness"]) * MM, params.get("vtail_nose_length")
    return [f"Cut a {thick:.2g} mm {core} blank for each panel, its rear edge ON the outline's trailing edge, {tail.blank_margin:g} mm over the outline at the front, the root and the tip. Draw the hinge line on it. Two more, for spares.",
            f"Sand the core's rear from both faces, evenly, from a line {back} behind the hinge line to the edge ({_sheet(sheets, 'V-tail panel, full size')}), the block on a strip of tape at the line. Pass: {tail.te_thickness:g} mm thick at the edge.",
            *([f"Sand the core thinner from the boom's axis, {thick:.2g} mm, to the tip, {tip:.2g}, all off its inner face: the block rides on two strips that taper so, one at the front edge and one behind, and the outer face lies flat on the board. Pass: within 0.1 mm at the root, the middle and the tip."] if tip < thick else []),
            *([f"Sand the core's front edge from both faces to a half ellipse {long * MM:.0f} mm long. Pass: it fits a card cut to it."] if long else []),
            f"Cut two plies of {bom.cloth(name)} for each blank, on the bias (threads at +-45 deg to the hinge), {tail.blank_margin:g} mm over its rear edge.",
            f"Wet each ply on a waxed Mylar sheet with laminating epoxy: weigh the cloth, mix {epoxy:.1f} times that, and blot the rest.",
            "Lay the core between two plies, both faces at once, so that it stays flat. Put it between two flat boards that end at the taper's line, soft foam over and under the taper.",
            f"Load the boards evenly with {tail.LAYUP_PRESSURE * np.prod(tail.blank(params)) * 1e-6 / hw.g:.0f} kg a panel, overnight; with boards for one, four nights with the spares. Peel it and weigh it. Pass: {(hw.vtail_cores[core]['density'] * geo.vtail_core_thickness(params, 0.5) + 2 * skin['areal_density']) * 1e3:.0f} g/m^2; much more, and it was too wet.",
            f"Trim the skins to the core at the trailing edge, and take no more off there. Pass: {tail.te_thickness + 2 * skin['thickness'] * MM:.2f} mm thick."]


def _servos(params, perf) -> list:
    """The servos' test, before anything is built: whether they move the rods far and hard enough, and what the brick draws."""
    into, out = tail.rod_travel(params, 0.0)
    _, y, up = tail.rod_passage(params)
    steps = ["Set the brick up by USB (the tool MXUSB-PG02, in the port M.BUS): aircraft type V-Tail-Normal, mounting Horizontal. No cell plugged in, the transmitter off: power from both can damage the brick. Press Save, then Disconnect. Pass: connected again, it still says so.",
             "First the servos, before anything is built: bind the brick to its transmitter, the motor unplugged. Put a multimeter in one lead of a charged cell.",
             "Try the mix, the transmitter's own V-tail mix off. Pass: elevator moves both servos the same way, rudder moves them opposite ways. If each stick moves one servo only, the transmitter has to mix.",
             f"Read the brick's current idle. Pass: about {hw.avionics_current * MM:.0f} mA. Much more means less climb.",
             f"Measure each servo's stroke with calipers, end to end at full travel. Pass: {into + out:.1f} mm or more, what the tail needs ({tail.servo_stroke:g} is assumed: its maker gives none). With less, the tail's throws shrink in proportion.",
             f"Measure where each servo's arm stands: drawn {y:g} mm either side of the middle, {up:.1f} above the boom's axis. Bush its hole to the {tail.wire_diameter:g} mm wire, with CA round a waxed wire."]
    if perf and "dive_speed" in perf:
        steps.append(f"Hang {tail.servo_test_load(params, perf):.0f} g from each arm and run it through the whole stroke, three times. Pass: it lifts it every time. If not, the speed never to exceed is lower, as the square root of what it lifts.")
    return steps


def _straps(params, perf) -> list:
    """The steps for the glass straps that hold the tail on the boom, and their proof load."""
    size, x = tail.strap_sizes(params), tail.strap_stations(params)
    cut = " and ".join(f"{np.ceil(a):.0f} x {b:.0f} mm ({name})" for name, (a, b) in size.items())
    out = [f"Straps, which carry the tail's load: cut two pieces of {bom.cloth('glass')}, {cut}, threads along and across.",
           "Fill the step at each socket's mouth with a thin fillet of epoxy.",
           f"Lay the outer strap from one panel's outer face under the boom to the other's, in laminating epoxy, {x[0] - tail.print_front(params):.0f} to {x[1] - tail.print_front(params):.0f} mm behind the print's front, clear of the hinge's tape. Blot until the weave shows. Pass: no air under it.",
           "Lay the inner strap the same way, from inner face to inner face across the V. Leave the tail hanging free overnight. Keep it out of hot cars: the epoxy softens.",
           "Sight the tail a last time, the straps cured, the wing level with the tray. Pass: both panels stand alike to it. If not, slit the straps along the sockets, warm the ring, turn the adapter, and lay new straps."]
    if perf and "dive_speed" in perf:
        s = tail.strap_margins(params, perf["dive_speed"])
        limit = s["moments"]["flight"] / 1.5 / (params["vtail_panel_span"] - tail.adapter(params)["tab_tip"] / MM) / hw.g * 1e3
        out.append(f"Proof-load the tail, the boom held just ahead of the adapter: {limit:.0f} g on each panel's tip in turn, from inside the V and from outside: the air's most in the design's dive. Pass: nothing cracks or turns.")
    return out


def _pushrods(params, perf, sheets, hands_off=None) -> list:
    """The steps for the pushrods, before the airplane is balanced: the wing's mount still slides on the boom, with the rods in its passages."""
    guides, first = tail.pushrod_guides(params), first_trim(params, perf, hands_off) if perf and "envelope_speeds" in perf else None
    rod = next(p for p in tail.pushrod_parts(params) if p.name == "pushrod_right").length()
    deg, ahead, loose = np.degrees(1 / tail.horn_hole_arm(params)), tail.guide_distances(params), tail.loose_guides(params, GLUE_ROOM)
    step = trim_clicks(params, perf)["step"] if perf and "envelope_speeds" in perf else tail.trim_step * deg
    ahead_of = guides[0, 0] < tail.passage_end(params)  # Of the wing's mount: guide 1 goes on from the front, once the rods are through
    into, out = tail.rod_travel(params, 0.0)
    apart = f" Leave guide{'s' if len(loose) > 1 else ''} {' and '.join(map(str, loose))} loose." if loose else ""  # (The wing's mount slides there)
    apart += " None on the rear face of guide 1." if ahead_of else ""
    return [
        "Fit the linkage before the balance, for it weighs behind the CG. The shell's top stays off, the wing's mount loose on the boom, its tape peeled.",
        f"Cut two {tail.rod_diameter:g} mm carbon rods. Pass: {rod:.0f} mm long.",
        f"Bend the rear wires, a Z each ({_sheet(sheets, 'Detail: tail adapter and linkage')}), and turn them into the horns' holes, from the V's middle outward.",
        f"Slide guides {2 if ahead_of else 1} to {len(guides)} on both rods, in their order on the print's bed, the tall one last, at the rods' rear. Lead the rods from behind through the wing mount's passages" + (", guide 1" if ahead_of else "") + " and the tail cone's two holes.",
        "Scuff both ends of each rod, seal them with thin CA, and let it set: on bare carbon, damp, steel wire rusts.",
        f"Lay each rod's end beside its horn's wire, {tail.rod_lap:.0f} mm of it. Bind them with thread and wet it with thin CA.",
        "Mark the guides' middles on the boom: " + ", ".join(f"{x:.0f}" for x in ahead) + " mm ahead of the tail print's foremost edge.",
        f"Glue the guides on the boom with slow epoxy, at their marks, in line from above.{apart} Pass: the rods slide by a few grams.",
        "Servos centered, trims at zero, V-tail mix on. Tape both ruddervators in the plane of their fixed panels.",
        f"Bend the front wires: a hook through the servo's hole, then a V {tail.adjuster[2]:g} mm high, lying flat. Hook them in, and bind and CA them to the rods as they lie. Peel the tape. Pass: neither ruddervator moves.",
        f"Throws: set {tail.travel(params):.3g} deg either way on the transmitter. Pass: the servo draws the rod {into:.1f} mm forward to full throw into the V, and pushes it {out:.1f} mm aft to full throw out.",
        *([f"Set a low rate too, for the first flights: elevator {LOW_RATE[0]:g} deg up and {LOW_RATE[1]:g} down, the rudder whole."] if hands_off else []),
        "Move the sticks. Pass: up elevator, both into the V; right rudder, the right one down and the left one up.",
        (f"Set the trim for a glide at {first['speed']:.1f} m/s by the sub-trim and a card cut to its angle. Pass: {abs(first['elevator']):.1f} deg {'out of' if first['elevator'] >= 0 else 'into'} the V"
         + (f", between our two models' {first['theirs']:.1f} and {first['ours']:.1f}: the timed glides decide." if hands_off else ".") if first else "Set the glide's trim with the transmitter's sub-trim, by a card on the hinge."),
        *_mix(params, hands_off),
        f"For more trim than the transmitter's (a click is about {step:.2f} deg), squeeze or open the V in the front wire with flat pliers: 0.1 mm is {0.1 * deg:.1f} deg, and it has {tail.adjuster_range:g} mm either way.",
    ]


def _gyro() -> list:
    """The steps for the brick's gyro (SR3X), once the ruddervators move. It works against every turning, about the pitch axis through the elevator's channel and about the yaw axis through the rudder's; it knows no level and holds no
    trim. Sources: Crossover-RX, "MXL-RX62E V3.0" and the MXUSB-PG02's instructions (buzzardmodels.com); MinimumRC, "Gyro Instruction"; RC Groups, thread 4021993. What a sensitivity does to the surfaces is published nowhere."""
    return [
        "The gyro calms gusts, and the airplane flies without it. Turn by the rudder's channel, where it steadies the yaw: mix the aileron stick to the rudder in the transmitter. Pass: that stick moves the ruddervators as the rudder does.",
        "Put channel 5 on a switch with three positions. Pass: the brick's blue light is off, steady, then blinking: gyro off, low and high. As it comes, low is 45% and high 65%.",
        "Gyro on high, motor unplugged, sticks at rest: tip the nose up by hand, quickly. Pass: while it turns, both trailing edges go down. If up, reverse the gyro's Y axis by USB, as on the bench.",
        "Turn the nose quickly to the right. Pass: while it turns, the left trailing edge goes down and the right one up, as with left rudder. If not, reverse the gyro's Z axis the same way.",
        "Switch the gyro off, and keep it off for the balance, the trim and the first flights. Pass: turned by hand, the ruddervators stand still.",
        "Shell's top on, and its screw. Move each ruddervator by hand, lightly, the servos on. Pass: it may give, and does not click.",
    ]


def _mix(params, hands_off=None) -> list:
    """The steps for the throttle's mix to the elevator, if the simulator has flown one (`hands_off`: <design>.hands_off.json). It is not what the climb's trim asks beyond the glide's: past the most
    elevator that any speed asks for at that throttle (`most`) the airplane finds no steady flight, and dives, and the glide's trim may be wrong too. Too little only lifts the nose."""
    if params.get("motor_down") is None or not (hands_off or {}).get("mix"):
        return []
    m = hands_off["mix"]
    return [f"Mix the throttle to the elevator, trailing edges down (out of the V), in proportion: {m['elevator']:g} deg at {m['throttle']:.0%} throttle, and never over {m['elevator'] + MIX_STEP:g}. With more, and a glide trimmed too fast, it dives into the ground in the simulator.",
            f"Spinner and both blades off, low rate on: open to {m['throttle']:.0%}. Pass: both ruddervators go down by that, by the card, and come back. Mark {hands_off['first']['throttle']:.0%} and {m['throttle']:.0%} beside the throttle's stick."]


def static_test(params) -> dict:
    """What the propeller is to pull on the bench, by the model: {"pull" [g], "current" [A], "rpm", "least" [g]}, standing still, full throttle, the cell at its mean voltage; under `least` the blades are worse than the model lets any be."""
    from feather import blades
    from feather.analysis import mission

    at = mission.powertrain(1.0, 0.0, battery_resistance=hw.battery(params)["resistance"], folding=blades.of(params))
    return dict(pull=float(at["thrust"]) / hw.g * 1e3, current=float(at["battery_current"]), rpm=float(at["rpm"]), least=5 * np.floor(0.86 * float(at["thrust"]) / hw.g * 1e3 / 5))


def _propeller(params, sheets) -> list:
    if not params["folding_propeller"]:
        return ["Propeller, once the motor's direction is checked: press it on the shaft."]
    size, buy, test = pod.blades.sizes(params), pod.blades_to_buy(params), static_test(params)
    long = float(size["propeller_diameter"]) / 2 * MM - pod.blade_hinge(params)
    pair = next(p.mass() for p in pod.parts(params) if p.name == "propeller_blade_1") * 2e3
    return [f"Propeller ({_sheet(sheets, 'Detail: propeller')}): measure both blades from the hole's middle to the tip. Pass: {long:.0f} mm, 2 more or less. If they are longer or shorter, print the spinner with its pins as much farther in or out (`propeller_pins`).",
            f"Weigh the blades. Pass: about {pair:.1f} g the pair, and alike to 0.01 g: sand the heavier one's tip.",
            f"Drill the spinner's five holes by hand, {pod.motor_shaft_diameter + 2 * pod.prop_hub_fit:g} mm for the shaft and {pod.blade_pin:g} for the pins. Pass: it slides on the shaft, and the pins want a push.",
            f"Abrade the shaft. Glue the spinner on it with slow epoxy, its rim on {geo.spinner_gap * MM:g} mm of card laid on the motor's plate, no glue near the bell. Overnight. Pass: it turns freely, its rim as far off all round.",
            "Push each blade on its pin, curved face forward, the pin flush with both cheeks, a touch of thin CA on its ends. Pass: the blade falls back by its own weight, and stops level with the disc.",
            "Tie one loop of thin elastic thread: in the groove behind the pins, and across the front of both blades' roots, just outside the cheeks. Pass: it just folds both blades from any angle. Renew it when it slackens.",
            "Turn the propeller by hand, the shell's top laid on. Pass: folded, the blades lie on the shell at every angle, and touch neither each other nor the boom.",
            "Bench test: stand the boom, nose up, in a bottle of sand on a kitchen scale. Goggles on, nobody in the propeller's plane. Run it slowly. Pass: both blades swing out by themselves, and nothing shakes.",
            f"Full throttle for 10 s, the cell half charged, a multimeter's 10 A range in its lead. The scale's reading falls by the pull. Pass: {test['least']:.0f} g or more at about {test['current']:.1f} A; the model has {test['pull']:.0f} g, at {round(test['rpm'], -3):,.0f} rpm.",
            *([f"Only with less pull: the {buy[1]['name']} blades, on the other spinner ({abs(buy[1]['turn'] - buy[0]['turn']):g} deg flatter). Warm the shaft with a soldering iron, and push it out with a {pod.prop_hub_vent:g} mm wire through the nose. Same test; keep the better pair."] if buy else [])]


def _first_flight(params, perf, hands_off=None) -> list:
    """The last checks, the launch, what the first glides ask of the trim, and the limits."""
    x = balance(params)["x"]
    out = [
        "Range check, outdoors, all closed, the cell in, the transmitter in its range-check mode at its manual's distance. Turn the airplane every way, then again with the motor running. Pass: no servo stutters.",
        f"Only if one does: drill a {pod.antenna['hole']:g} mm hole in the shell's left side, just over the joint, {pod.antenna_way_out(params):.0f} mm behind its front edge. Lead the antenna's last {pod.antenna['length']:g} mm out there, aft at 45 deg. Same check.",
        "Failsafe: hold it by its mount, the motor running slowly, and switch the transmitter off. Pass: the motor stops, and stays off. If not, bind again with the throttle closed.",
        *(["Low rate on, for all of this part."] if hands_off else []),
        "Controls, seen from behind, moved at the transmitter, the gyro off. Pass: stick back, both trailing edges up; stick right, the right one down, the left one up; at rest, both at the glide's trim.",
        f"CG once more, with the cell that flies. Pass: {x:.1f} mm aft of the root's leading edge, +/-{CG_TOLERANCE:g}.",
    ]
    if not perf or "envelope_speeds" not in perf:
        return out + ["Wait for calm air. Launch over long grass by the mount, wings level, a little downward, at the glide's speed."]
    first, lim = first_trim(params, perf, hands_off), flight_limits(params, perf)
    speed, reach, clicks = first["speed"], HAND * first["LD"], max(1, round(1.0 / trim_clicks(params, perf)["step"]))
    slow, quick = (MARKS / (k * speed) for k in (0.93, 1.07))
    # Only the limits that lie below the speed never to exceed
    first_pulls = f"until the wing has flown, only under {lim['gentle']:.1f}, where the D-box's sheet stays flat; " if lim["gentle"] < lim["never"] else ""
    pull = f" Full up elevator: {first_pulls}" + (f"over {lim['maneuvering']:.1f}, never, and " if lim["maneuvering"] < lim["never"] else "") + "calm air only."
    mix, power, gusts = (hands_off or {}).get("mix"), (hands_off or {}).get("first"), " or in 4 m/s of wind" if hands_off and not hands_off["climb60"]["wind_4"][0] else ""
    return out + [
        f"Wait for calm air, over long grass, some {FIELD:.0f} m clear all round: smoke drifts, leaves hang still. Pass: wind at most {WIND * speed:.1f} m/s, half the glide's speed (judged).",
        f"Set two marks {MARKS:.0f} m apart, the first {MARKS - 2:.0f} m ahead of you, and film the glides from the side with a phone. In still air {MARKS / speed:.1f} s between them is {speed:.1f} m/s.",
        f"Launch into the wind by the mount, motor off, wings level, nose slightly down: push, no throw. Run at {speed:.1f} m/s in a calm, {(1 - WIND) * speed:.1f} in the most wind. Pass: it lands about {reach:.0f} m ahead, {(1 - WIND) * reach:.0f} in that wind.",
        f"Trim it for {speed:.1f} m/s. Time it only when smoke rises straight up: one glide each way, each from {MARKS - 2:.0f} m before its first mark, and average the two. Pass: {quick:.1f} to {slow:.1f} s, twice.",
        f"Slow, or it stalls: {clicks} clicks down. Fast, or it dives, or it lands before the second mark: {clicks} up. Past {3 * clicks} clicks, look for a wrong CG or a twist.",
        "Turn it, from the same launch: a third of the rudder, and a little up elevator. Pass: it banks gently, and comes level once you let go. If it does not turn, or steepens by itself, look for a twist.",
        "In a glide, if it mushes or a wing drops: rudder centered, the stick a little forward. Once it flies, pull gently, never full.",
        "Land it straight into the wind, motor off, wings level, at this trim, into long grass. Do not hold it off.",
        f"The limits: first flights at most {lim['checked']:.1f} m/s; never over {lim['never']:.1f}, or what the D-box's twist test allows.{pull} Nothing on board measures speed.",
        *([] if params.get("motor_down") is None else [
            *([f"Learn this before any power. Nose high and slow: let go of the stick, leave the throttle; a short dip follows. Nose stays down and speed builds: throttle closed, pull gently, never full, land, {MIX_STEP:g} deg off the mix.",
               f"First power, only with the glide timed so: the same launch, nose level, the motor already at {power['throttle']:.0%} as it leaves the hand, nobody beside the propeller. Pass: it climbs away, its nose at most {5 * np.ceil(power['peak'] / 5):.0f} deg up.",
               "Leave the motor on for 5 s at least, unless it dives: closed sooner, it has no height to glide from. Then close it over 2 s, and land.",
               f"Next flight, leave {power['throttle']:.0%} on for some {5 * round(4 * CLIMBED / power['rise_20s']):.0f} s, to {CLIMBED:.0f} m. It circles by itself. Steer with a third of the rudder at most, and bank no more than 20 deg.",
               f"There, open to {mix['throttle']:.0%} over 5 s, the stick let go. Pass: the nose rises to {5 * np.ceil(mix['peak'] / 5):.0f} deg at most, and settles near {5 * round(mix['nose'] / 5)}. It may bank to 30 deg at first: leave it.",
               f"If the nose went past {5 * np.ceil(mix['peak'] / 5):.0f} deg: let it settle, land as in the next step, then {MIX_STEP:g} deg more mix, {mix['elevator'] + MIX_STEP:g} at most.",
               "After 20 s close it over 2 s. It glides for a minute or more: wide turns, the last 5 m straight into the wind. Feel how warm the motor is before the next climb.",
               f"To climb straight, hold the wings level with the rudder, and ease the stick forward: a third of its low-rate travel, with {mix['elevator']:g} deg of mix never over half. By the rudder alone it stalls. Speed builds: let go."] if mix else []),
            f"Climb at 60% throttle. At full power{gusts} it does not hold itself: let go, it goes over, or past its top speed within seconds.",
            f"Only if a straight climb takes much rudder, and it glides straight, shim the motor: the {pod.shims[0]:g} deg wedge, its thick side (notched) on the side it turns to. Still much rudder: the {pod.shims[-1]:g} deg one.",
            "For that, the plate's two screws out, with a 3 mm driver through the spinner's nose, the wedge behind the plate, the motor's leads through its gap, and the same screws back."]),
        f"Write down the clicks for {speed:.1f} m/s. Later, high up, motor off, in calm air: trim up 2 clicks at a time for the least sink, near {perf['speed']:.1f} m/s. It mushes: 4 down.",
        f"Back to {speed:.1f} m/s before any power, and in wind: at least sink gusts stall it, and the motor lifts its nose too far.",
        "Later, for wind, try the gyro: high up, motor off, on low. Pass: it flies as before, and no surface shakes. If one shakes, off at once, and set a lower sensitivity. In a turn it needs more stick.",
    ]


def _marks(params) -> list:
    """The marks and the tape, on before the airplane is balanced, for they weigh."""
    a, tape = hw.wear_tape, tail.hinge_tape
    return ["Marks, with a fine felt pen: HOLD on both sides of the wing's mount, between its ridges; NO HAND on the pod, at both wings' trailing edges, and on the tail; the CG on the wing's root.",
            f"Clear tape, {tape['thickness']:g} mm, where it touches the ground: {a['tail'][0]:g} x {a['tail'][1]:g} mm under the tail adapter, {a['tips'][0] / 2:g} x {a['tips'][1]:g} over each tip's rear corner. "
            f"Pass: {hw.wear_tape_mass * 1e3:.2f} g in all."]


def print_settings(params, perf=None) -> list:
    """How to print the parts that fly, for the notes: the materials' settings, then each part's place on the bed."""
    heat = f"{full_throttle_heat(params, perf):.1f} W" if perf and "climb_speed" in perf else "several watts"
    box = 4 * (20 - 0.4) * 0.4 * 20 * hw.lw_pla_density * 1e-6
    out = [f"LW-PLA (it foams in the nozzle), 0.4 mm nozzle and line, 0.2 mm layers, foamed to {hw.lw_pla_density / 1e3:.2f} g/cm^3, which every mass here assumes. {LW_PLA_START}",
           f"Check it first: an open box 20 x 20 x 20 mm, one 0.4 mm wall, no floor, must weigh {box:.2f} g; trim the flow, then the temperature. Solid "
           "PLA would make these parts three times as heavy",
           f"LW-ASA, of the same maker, for the wing's mount and the tail adapter, foamed to {hw.lw_asa_density / 1e3:.2f} too: it stands {hw.lw_asa_softens:.0f} C, LW-PLA {hw.lw_pla_softens:.0f} to 60, and a hot car would let either part creep. {LW_ASA_START}. The same box, the same weight. White, not black",
           f"Solid PLA (horns, pushrods' guides): {PLA_START}",
           f"Solid PETG (the motor's plate and mount, the spinner, which ASA serves too: at full throttle motor, ESC and leads give {heat} of heat, and PLA softens near 60 C, PETG near 80): 240 C, bed 80 C, little fan"]
    how = dict(motor_plate="flat; solid", motor_mount="on its ring; solid, no supports", avionics_mount="upside down, on its walls' top edges; walls of two lines, solid; supports under its two collars",
               battery_shelf="upside down, its floor and all rims on the bed; solid, no supports",
               wing_mount="standing on its nose; walls of two lines, the posts and the webs between them solid; 5 mm brim, no supports",
               pod_shell_bottom="standing on its nose edge; one line, no infill, no floor or roof; 5 mm brim",
               pod_shell_top="as the bottom half", pod_tail_cone="on its wide end; one line; 5 mm brim", pod_hatch="on its front edge; one line; 5 mm brim",
               vtail_mount=f"standing on its flat rear end; walls of one line, no infill, its hollows left empty, its walls {tail.adapter(params)['wall']:.1f} mm", vtail_horn="on its foot; solid",
               pushrod_guide="standing on their rear faces, in a row, front to rear; solid")
    if not pod.has_spar_tube(params):
        how["root_block"] = "on its right end; solid, as its dummy (jig/)"
    if params.get("motor_down") is not None:
        how["motor_shim"] = "flat face down, 0.1 mm layers; solid"
    if params["folding_propeller"]:
        how["spinner_yoke"] = "on its nose; solid, walls of 0.4 mm lines, 0.15 mm layers, 5 mm brim, no supports; the one for the second blades likewise"
    return out + ["; ".join(f"{k}: {v}".replace("; ", ", ") for k, v in how.items())]


def _shelf(params) -> list:
    """The cell's shelf over the brick, and the hatch: steps, once the pushrods are in."""
    tape, tab = pod.hinge_tape, pod.hatch_tab
    return [f"Cut the plug off the brick's lead, and solder on the kind that the cells have: {pod.plug_name}, male, its red wire on +. Shrink tube on both joints. Pass: a meter at the plug shows no short.",
            f"Stick the hook halves of the velcro, {pod.velcro['width']:g} mm wide, {_patches(params)} mm long, in the shelf's two pockets, and press the loops on. Pass: together as high as the shelf. If lower, lay tape under the hooks.",
            f"Thread the antenna from ahead through the two eyes on the shelf's left, its last {pod.antenna['length']:g} mm straight, never folded, coiled or cut. The brick's lead goes up on the right, in by the notch.",
            "Shelf on the tray: its cross walls over the ends of the tray's, its front at the motor mount's flange, thin CA at the four corners. Pass: rods and servos move freely.",
            "Lay the hatch in the shell's top. Pass: it lies level on the lip all round, and lifts out freely. If not, sand its edges.",
            f"Seal the print where tape will lie, hatch and shell, with a wipe of thin CA: along the hatch's straight left edge, and on the right {pod.tab_x(params) - pod.battery_bay(params)['x0']:.0f} mm behind the cell's front. Pass: smooth and dry.",
            f"Hinge: {tape['length']:g} mm of {tape['width']:g} mm clear tape along that left edge, half on each, the hatch shut. Pass: it swings over to the left, and falls shut level.",
            f"On the right, under the hatch, rub {tab['film']:g} x {tab['down'] + 2:g} mm of the same tape onto the shell: it stays there, and saves the print.",
            f"Tab: {tab['width']:g} mm of tape from the hatch down onto that film, its last 3 mm folded on itself. Pass: it peels off the film, not off the hatch."]


def _patches(params) -> str:
    """How long the patches of hook and loop are."""
    return " and ".join(f"{b - a:.1f}" for a, b in pod.velcro["patches"])


def cell_steps(params) -> list:
    """The cell out, in and tried: the airplane upright, no tool (`SWAP_TIME` for both)."""
    return ["Each cell, once: lay the loops on the hooks, glue up, and press the cell on, its front against the motor mount. On top a tongue of tape, 5 mm over its rear end, where the leads are. Pass: all stick.",
            f"Charge: to 4.35 V only a cell marked HV, any other to 4.2. The brick takes {hw.brick_voltage[0]:g} to {hw.brick_voltage[1]:g} V. Pass: the charger names the right one.",
            "Out: throttle shut, the airplane upright, on its belly or in a hand at the wing's mount. Turn the propeller level. Peel the tab off, and lay the hatch over to the left. Pass: the cell stands free.",
            "Pull the tongue up: the cell's rear comes off first. Lift it out, the plugs after it. Part the plugs by their bodies, never by the wires. Pass: nothing stays on the plug.",
            "In: fingers clear of the propeller, join the plugs, and lay them in the scoop behind the brick. Pass: the servos center.",
            "Set the cell's front against the motor mount, and press it down for two seconds. Pass: it lies on the shelf, and no wire under it.",
            f"Shut the hatch, draw the tab down onto its film, and rub it. Pass: the hatch lies level all round. Out and in: about {SWAP_TIME:g} s.",
            "Tab lost or worn: one turn of tape round pod and hatch, behind the folded blades. A new tab every 25 changes or so.",
            "Shake test, each new cell or velcro: the hatch open, shake the airplane, upside down too, and tap its nose on a cushion. Pass: the cell does not move."]


def build_sequence(params, perf=None, sheets=None, hands_off=None) -> list:
    """[(title, [steps])] of the whole airplane, in the order to build it, one action a step, with what passes in its last sentences and "[overnight]" before one that ends in a night's wait; `sheets`: {title: number} of the drawings'
    sheets, for the steps that name one (without it, by its title); `hands_off`: what the simulator found of the design (<design>.hands_off.json), if it has. The reasons and margins are on the sheets."""
    sheets = sheets or {}
    ribbed = params["wing_construction"] in ("A", "A'", "H")
    boom = params["x_tail"] * MM - pod.boom_front(params)
    wing = [("Bench tests", _servos(params, perf)), ("Trial pieces", _trials(params, sheets, perf))]
    if ribbed:
        wing[-1][1].extend(_fit_coupon())
        wing += _wing_ribbed(params, perf, sheets)
    else:
        wing.append(("Wing", _wing_molded(params)))
    seat = len(wing) + PARTS.index("Balance, then glue the wing's mount") - len(WING_PARTS) + 1
    b, m, loose = balance(params), wing_mount.layout(params), tail.loose_guides(params, GLUE_ROOM)
    fore, aft = b["slide"]
    toed = tail.moving_ends(params)
    ring = [(tail.adapter(params)["x_front"] - params["x_tail"] * MM) * -1 - k for k in (tail.glue_ring, 0)]  # The tail adapter's glue, ahead of the boom's end [mm]
    out = wing
    out.append(("Pod and boom", [
        f"Boom: {pod.boom_stock(params)}. Cut it from its thick end, dust it off, and seal its ends with CA. Pass: {boom:.1f} mm long.",
        f"Turn one M2 x {pod.motor_bolt_length:g} bolt into the motor by hand, without the plate, and stop at the first touch: the windings stand right behind the holes. Pass: over {(pod.motor_bolt_length - pod.motor_plate) / 0.4 + 0.5:.1f} turns, half a turn more than it will need. If not, file the bolts shorter.",
        f"Bolt the motor to its plate from behind, four M2 x {pod.motor_bolt_length:g} pan heads, NO LONGER ONES. Lead its wires back through a window of the plate.",
        "Tap the motor mount's four holes M2, two ahead, one above, one below: first a 1.6 mm drill, then the tap, by hand and straight. Pass: a nylon screw goes in with two fingers on the driver.",
        "Motor mount on the boom, dry: wrap sewing thread round the boom's end until it goes in snug, against the socket's closed front. Then one drop of thin CA at the socket's rear, no epoxy: it must come off again.",
        "Melt the brass inserts into the wing mount's top with a soldering iron at about 200 C, M2 in front, M3 behind, a drop of thin CA round each. Pass: flush.",
        "From the boom's tail end slide on the avionics mount, tray up, then the shell's tail cone, its wide end ahead, and the wing mount, its narrow nose ahead. Leave cone and wing mount free.",
        "Push the avionics mount against the motor mount's socket, turn its tray level with the two ears beside the motor, and fix it with one drop of CA at its rear.",
        f"Motor's plate on the mount: its two nylon M2 x {pod.plate_screw['length']:g} screws from ahead.",
        f"Brick on the tray, its ends {pod.brick_end:g} mm inside the tray's, on {pod.brick_tape:g} mm foam tape on both floors. Join the motor's leads. Pass: it turns the right way, the propeller off. If not, swap two leads.",
        f"Glue one ply of 25 g/m^2 glass along the belly of the shell's bottom half, outside, {pod.belly_height:g} mm up its sides, behind its screw, with thin epoxy, under film. Pass: no dry spot.",
        f"Shell, bottom half: rear end into the tail cone, front up from below; one nylon M2 x {pod.shell_screw['length']:g} screw from below into the motor mount. Never cut the antenna: it stays inside.",
        f"Shell, top half: its rear end into the cone, its front down over the lip; one nylon M2 x {pod.shell_screw['length']:g} screw from above.",
        "With both halves on and level, tack the cone to the boom with thin CA at its rear edge. Take the top off, and run CA round inside. Glue neither half. Leave the top off until the pushrods are in.",
        *_propeller(params, sheets),
    ]))
    out.append(("Tail, hinges and horns", [
        *_tail_skins(params, sheets),
        f"Cut the panels out (templates/, or {_sheet(sheets, 'V-tail panel, full size')}, 1:1), and part them at the hinge.",
        f"Check each ruddervator's slanting root: {toed[0]:.1f} mm from the boom's axis at the hinge, {toed[1]:.1f} at the trailing edge. Pass: within 0.3 mm. Farther out does no harm; farther in, the two can meet.",
        f"Bevel the ruddervator's leading edge {tail.bevel(params):.3g} deg back from its OUTER face. Pass: {tail.bevel_width(params):.1f} mm at the inner one.",
        ("Trim the skins at the front edge, and round it lightly" if params.get("vtail_nose_length") else "Sand the panels' front edges to a half circle") + ", but not the tabs', and the tips until no longer sharp. Leave the trailing edges, but for whiskers.",
        "Wipe thin epoxy on the bare foam, the bevels' too, the panels apart, before any tape. Overnight. Pass: no drop stands on the hinge's edges.",
        f"Lay both pieces outer face up, {tail.hinge_gap:g} mm apart, and tape them there, on that face only. Pass: the ruddervator falls freely {tail.travel(params):.3g} deg either way.",
        f"Drill the horns' holes to {tail.horn_hole_diameter:g} mm. Pass: the wire turns in them without shake.",
        "Abrade the horns' feet and the skin under them with 240 paper, until both are dull, no more.",
        "Glue the horns with slow epoxy on the inner faces (inside the V), their foot just behind the bevel, the hole over the hinge. Pass: a thin bead comes out all round. Overnight.",
        f"Pull each horn by a loop of thread through its hole, its panel held flat: {PULL_TEST['rod']} g along the rod's line, forward, then aft; then {PULL_TEST['side']} g to either side. Pass: nothing moves or ticks.",
        f"Do the last sanding now, before the tail is glued: make the panels' faces and the print dull, {tail.strap_lap:.0f} mm past the sockets, and the panels' tabs.",
        "Glue the panels' tabs into the adapter's sockets with slow epoxy: the print sets their angles. Overnight.",
        f"Screw the wing on as in step {seat}.1. Turn it level with the brick's tray, and tape its mount to the boom so.",
        f"Slip the adapter on the boom until the boom stands {tail.gap / 2:g} mm out of its rear face, and turn it. Pass: seen from behind, both panels stand alike to the wing.",
        "Push both ruddervators to full throw into the V. Pass: 1 mm or more between their roots. If not, shave the slanting edges with a sharp knife.",
        f"Mark its place on the boom, and take it off. Wind dry sewing thread on the boom's last {ring[0] - 3:.0f} mm, in open turns. Pass: the adapter goes on snug, and does not rock.",
        f"Brush slow epoxy round the boom from {ring[0]:.0f} to {ring[1]:.0f} mm ahead of its end, no more, so that the adapter can come off again. Push it on, turning, to its marks, and sight it as before. Overnight.",
        "Sight the tail again, the ring cured, the wing level with the tray. Pass: both panels stand alike to the wing. If not, warm the ring until it lets go, turn the adapter, and glue it again.",
        *_straps(params, perf),
    ]))
    out.append((f"Linkage: {linkage_text(params)}", [
        *_pushrods(params, perf, sheets, hands_off),
        *_shelf(params),
    ]))
    out.append(("Gyro", _gyro()))
    out.append(("The cell, in and out", cell_steps(params)))
    out.append(("Balance, then glue the wing's mount", [
        "Seat the wing on the pylon, where it lies one way only. " + screws_text(params) + ". Snug, and no more: nylon.",
        f"Check the wing's angle on the boom, {params['wing_twists'][0]:.1f} deg nose up: stand a ruler on the boom at the root's trailing edge. Pass: {wing_mount.tail_height(params)[1]:.1f} mm, +/-{TAIL_TOLERANCE:g}, to its lower side, and no guide or rod touches the wing.",
        f"Hold it and launch it by the wing's mount, thumb and finger on its flat sides under the spar, x {m['hold'][0]:.0f} to {m['hold'][1]:.0f}, between the ridges. Not by the pod, the nose, the trailing edge, the ribs' tails or the film ({_sheet(sheets, 'Detail: wing mount')}).",
        *_marks(params),
        "Put everything on board: rods and guides, the servos centered, the propeller folded, the shell's top on and the hatch shut, the cell against the motor mount.",
        "Measure the CG with two kitchen scales (0.01 g) under the boom, level, supports at xa and xb from the root's leading edge: CG = xa + (xb - xa) Wb / (Wa + Wb). Or on a ruler's edge.",
        f"Slide the mount, wing and all, up to {fore:.0f} mm forward or {aft:.0f} aft: each mm aft brings the CG {b['per_slide']:.2f} mm forward on the wing. Pass: {b['x']:.1f} mm aft of the root's leading edge, +/-{CG_TOLERANCE:g}, the wing square to the tail.",
        f"Only if the slide runs out: a strip of foam, up to {geo.battery_room * MM:.0f} mm thick, ahead of the cell, its loops stuck on anew, brings the CG {b['battery']:.1f} mm aft; nose ballast, glued beside the motor mount's web, forward.",
        "Mark the mount's place and its roll: both its ends on the boom, and one straight line along the boom's side and over the sleeve. Take the wing off.",
        f"Slide the mount {GLUE_ROOM:g} mm aft, spread slow epoxy round the boom, {wing_mount.glue_ring:g} mm wide, just behind the front mark, off the rods, and slide it back. Wipe off what it pushes ahead. Pass: ends at their marks, the line in one, the rods still slide.",
        "At once screw the wing on again, sight it from behind, and turn the mount. Pass: the wing stands alike to both tail panels.",
        f"Warm a drop of slow epoxy, and brush it round the sleeve's rear edge: it draws about {wing_mount.glue_ring:g} mm in. None between the ends, so that the mount can come off again. Leave the wing on until both have set.",
        *([f"Glue guide{'s' if len(loose) > 1 else ''} {' and '.join(map(str, loose))} now, in line with the others."] if loose else []),
        *([f"Make its box, inside {' x '.join(f'{q:.0f}' for q in jig.box_size(params))} mm, with a saddle of soft foam (templates/) under each half at mid-span. Pass: the wing rests on both from leading edge to spar, and nothing else touches it."] if params["wing_construction"] in ("A", "A'") else []),
    ]))
    out.append(("First flight", _first_flight(params, perf, hands_off)))
    return [(title, [f"[overnight] {step}" if _WAITS.search(step) else step for step in steps]) for title, steps in out]


_WAITS = re.compile(r"\bovernight\b|until both have set", re.IGNORECASE)  # In a step after which the glue cures for a night
