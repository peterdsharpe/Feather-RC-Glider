"""
Why the airplane is as it is, for the page's tab Design (explorer/review/decisions.js) and the drawing sheets: the problem that was solved
(`objective`, `requirements`), what each of its limits costs (`Limit.step`), and each decision in short (`short`), at `why-<id>` on the tab.

Most of it is of the optimum, designs/feather_solved.json: the design to build is that airplane with its body moved forward (`optimize.BODY_FORWARD`).
"""

import json
from dataclasses import dataclass
from pathlib import Path

# {group: [id]}: the cards, in the page's order; `short` has their words
CARDS = {
    "Concept and power": ["motor", "motor-choice", "propeller", "battery", "brick", "motor-tilt"],
    "Wing shape": ["span", "chord", "concave-chord", "sweep", "rib-bays", "washout", "dihedral", "airfoils"],
    "Wing structure": ["open-bottom", "dbox", "spar", "spar-position", "ribs", "trailing-edge", "film", "brace", "wing-mount"],
    "Tail and controls": ["vtail", "vtail-angle", "tail-arm", "boom", "vtail-shape", "vtail-panels", "hinge", "tail-cut", "throws", "tail-incidence", "tail-mount", "pushrods", "horns"],
    "Balance, handling, loads": ["cg", "handling", "turn", "load-factor", "dive-speed", "glue", "jig"],
}


def short(params: dict, perf: dict) -> dict:
    """{id: (title, value, the reason in one sentence)} of every decision, from the design's own numbers."""
    from feather import blades, constructions, structure
    from feather import geometry as geo
    from feather import hardware as hw
    from feather.cad import builtup, pod, tail
    from feather.review.tail import cut, mount

    p, q, mm, g, asked = params, perf, 1e3, 1e3, optimum()[2]
    toed, rear = cut(p, q), mount(p, q)
    inches = pod.in_inches(p)
    stock, ribs = constructions.settings_of(p), len(p["wing_station_eta"]) - 1
    share = lambda key: 100 * max((1 - m) / (1 + m) for m in q[key])  # noqa: E731  (`constructions._margin`'s form)
    brace, root, tip = builtup._brace(p), geo.wing_airfoil_at(p, 0.0), geo.wing_airfoil_at(p, 1.0)
    grams = lambda *names: g * sum(q[f"mass_{n}"] for n in names)  # noqa: E731
    climb, tape = grams("motor", "motor_bolts", "propeller", "battery"), p["wing_twists"][-1]
    throw = abs(q["turn_elevator"]) + abs(q["turn_rudder"])
    return {
        "motor": ("Motor or hand launch", f"A motor: {climb:.1f} of {g * q['mass']:.1f} g with its propeller and cell",
                  "It climbs on its own, so no part has to survive a discus launch. No trade between the two was computed."),
        "motor-choice": ("Motor", f"Happymodel EX1103, {hw.motor_kv} rpm/V, {grams('motor'):.2f} g",
                         f"On hand and sold with the receiver; at full throttle the airplane climbs {q['climb_rate']:.2f} m/s on it, where {asked.climb_rate_min:.1f} was asked."),
        "propeller": ("Propeller", f"Folding, {inches[0]:.3g} × {inches[1]:.3g} in, {grams('propeller'):.1f} g with its spinner",
                      f"Small and of low pitch, so that the motor turns fast, where it wastes less; folded it has {1e4 * float(blades.folded_drag_area(p)):.1f} cm² of drag area; the rigid one sold with the motor has {1e4 * hw.propeller_drag_area:.0f}, and no brake to stop it."),
        "battery": ("Cell", f"1S LiPo, {p['battery_capacity'] / 3.6:.0f} mAh, {grams('battery'):.1f} g",
                    f"A size that several makers sell, held while the rest was optimized; one charge climbs {q['total_ascent']:.0f} m at full throttle, where {asked.total_ascent_min:.0f} m was asked."),
        "brick": ("Receiver, speed controller, servos, gyro", f"One board, {hw.brick_name}, {grams('brick'):.1f} g",
                  "On hand, still sold, and light; the servos’ force is not published, and no other was compared."),
        "motor-tilt": ("Motor tilt", f"{p['motor_down']:.0f}° down in front, {p['motor_right']:.0f}° sideways",
                       "The motor stands below the balance point, so level thrust would raise the nose; tilted, its line passes close to that point."),
        "span": ("Span", f"{p['span']:.2f} m along the wing, {p['span'] * geo.np.cosd(p['wing_dihedral']):.2f} m tip to tip",
                 "A longer wing sinks slower straight ahead and faster in the turn; their mean is nearly flat, and a small weight on span picks the shorter side."),
        "chord": ("Area and chords", f"{1e2 * q['wing_area']:.1f} dm², {mm * p['wing_chords'][0]:.0f} mm at the root to {mm * p['wing_chords'][-1]:.0f} mm at the tip",
                  "Low sink asks for area and Reynolds number; the glide ratio asked at twice the least-sink speed holds the area back."),
        "concave-chord": ("Chord distribution", "Never wider outboard, concave, straight between ribs",
                          "The designer’s rule, and nearly free: without it the chord dipped by a few mm at the first rib, to score on the stall limit."),
        "sweep": ("Sweep", f"{p['wing_sweep']:.1f}° of the planform’s straight line", "The optimizer was free to choose it between −20° and 30°; which effect sets it was not isolated."),
        "rib-bays": ("Rib spacing", f"{ribs} bays in each half, a rib every {mm * p['rib_spacing']:.0f} mm",
                     "With fewer ribs the pull of the film tips the trailing-edge strip over between them; more ribs change the sink by less than one start differs from the next."),
        "washout": ("Washout", f"{-tape:.1f}° at the tip as built, {-(tape + q['twist'][-1]):.1f}° at least sink",
                    "Enough for the stall to begin inboard in straight flight, and no more: washout costs sink."),
        "dihedral": ("Dihedral", f"{p['wing_dihedral']:.1f}°, one break at the center", "Only the rudder rolls this airplane, through dihedral; roll control and the spiral near the stall both ask for it."),
        "airfoils": ("Airfoils", f"Root {100 * root.max_thickness():.1f}% thick with {100 * root.max_camber():.1f}% camber, tip {100 * tip.max_thickness():.1f}% and {100 * tip.max_camber():.1f}%",
                     "Both are free sections shaped with the whole airplane; they stand at the smallest nose radius that can be made and, at the tip, at the thinnest rib tail."),
        "open-bottom": ("Wing construction", f"Ribs and a closed nose, film on top only, {grams(*[k.removeprefix('mass_') for k in q if k.startswith('mass_wing_')]):.1f} g",
                        "The lightest and quickest to build of the wings that were compared; their sink differs by less than their models can tell."),
        "dbox": ("D-box sheet", f"{mm * stock.dbox_sheet:.2f} mm balsa, closed at the spar, {grams('wing_dbox'):.1f} g",
                 f"The thinnest sheet sold; it gives the wing its stiffness in twist, and divergence stands just above the {structure.AEROELASTIC_MARGIN * q['dive_speed']:.1f} m/s required."),
        "spar": ("Spar", f"One 0.3 × 3 mm carbon strip top and bottom, a {mm * stock.web_sheet:.2f} mm balsa web between",
                 f"The least stock sold: the caps use {share('wing_cap_compressive_strength'):.0f}% of their strength at the ultimate load, the web {share('wing_web_shear_strength'):.0f}%."),
        "spar-position": ("Spar position", f"{100 * p['spar_x_over_c']:.0f}% of the chord", "Farther forward the lift twists the wing less; farther aft the lower side stays closed and smooth for longer, which saves drag."),
        "ribs": ("Ribs", f"{mm * stock.rib_sheet:.1f} mm balsa, tails tapering to {mm * hw.rib_tail_depth_min:.0f} mm, {mm * p['rib_cap_thickness']:.2f} mm carbon on their edges",
                 f"Hands and grass size them: cut from sheet of half the thickness, one folds under {RUNS['thin_ribs'][0]} to {RUNS['thin_ribs'][1]} g at the trailing edge."),
        "trailing-edge": ("Trailing edge", "0.3 × 3 mm carbon strip, laid flat", "It holds the pull of the film between ribs; a stock size, which was not compared with balsa."),
        "film": ("Film", f"Heat-shrunk Mylar, {1e6 * stock.mylar:.1f} µm", "A stock thickness, taken without a study; it only has to stay taut when the wing bends."),
        "brace": ("Root joint", f"{brace['thickness']:.0f} mm plate of 7075-T6 aluminium, {brace['height']:.1f} mm deep, between the spar caps",
                  "The carbon caps stop at the centerline, so this plate alone carries the root’s bending moment; its glue sizes it."),
        "wing-mount": ("Wing mount", "A printed pylon, two nylon screws, glued to the boom once balanced", "It takes the loads at the spar, and its small front screw breaks first when a tip is caught."),
        "vtail": ("Tail layout", "Upright V", "It sinks the same as a conventional tail and stays out of the grass."),
        "vtail-angle": ("V-tail angle", f"{p['vtail_dihedral']:.1f}° between each panel and the horizontal",
                        "Static margin asks for area × cos² of the angle, roll control for area × sin²; both limits act, and together they fix the area and the angle."),
        "tail-arm": ("Tail arm and volumes", f"{mm * (_tail_arm(p, q)):.0f} mm; tail volumes {q['horizontal_tail_volume']:.3f} horizontal, {q['vertical_tail_volume']:.4f} vertical",
                     "The arm is as long as the boom allows; the volumes follow from static margin and roll control, and neither has a floor of its own."),
        "boom": ("Boom", f"Skyshark tapered carbon tube, {mm * q['boom_length']:.0f} mm, {grams('boom'):.1f} g", "The tube on hand, uncut; a longer one and one stiffer in twist would each sink less; strength does not size it."),
        "vtail-shape": ("Tail area and aspect ratio", f"{2e4 * geo.vtail_panel_area(p):.0f} cm² in two panels, aspect ratio {q['vtail_aspect_ratio']:.0f}",
                        "Roll control sets the area; the aspect ratio stands at its cap, a judged stand-in for flutter."),
        "vtail-panels": ("Tail panels", f"{mm * p['vtail_sheet_thickness']:.0f} mm Rohacell 31 under {g * hw.skin_cloths['glass'][0]:.0f} g/m² glass at ±45°, {grams('vtail'):.1f} g",
                         "Handling sets the core: 2 mm would fly as well, but a push at the tip breaks it sooner."),
        "hinge": ("Hinge line", f"At {' to '.join(f'{100 * h:.0f}' for h in _hinge(p))}% of the chord{', root to tip' if len(_hinge(p)) > 1 else ''}, straight, square to the boom",
                  "The fixed part and the ruddervator each have a chord of their own at the root and at the tip, sized with the airplane; the hinge’s torque on the servos is held." if len(_hinge(p)) > 1
                  else "Inherited from an earlier tail and held; never optimized for this airplane."),
        "tail-cut": ("Ruddervators’ roots", f"Toed in by {toed['angle']:.0f}°: {toed['start'][0]:.1f} mm from the boom’s axis at the hinge, {toed['start'][1]:.1f} at the trailing edge",
                     f"With both up, only their trailing edges come close to each other; cut so, each has {toed['gain']:.1f} cm² more than with a square root, and fills the wake of the tail’s adapter."),
        "tail-mount": ("Rear end of the tail’s adapter", f"Flat, {rear['face']:.0f} mm²", f"Its drag is at most {rear['ways']['toed']['most']:.2f} cm²; a boat-tail over it would weigh {rear['ways']['boat_tail']['mass']:.2f} g, at the worst place for the balance, and cost more sink than it saves."),
        "horns": ("Horns", f"Printed, each glued on the skin by a foot of {tail.horn_foot[0]:.0f} × {tail.horn_foot[1]:.0f} mm", "The foot is wide enough that a knock breaks the horn’s fin before it tears the skin off the foam."),
        "throws": ("Throws", f"±{geo.ruddervator_travel(p):.0f}° for each ruddervator", f"{'Sized with the airplane' if 'vtail_travel' in p else 'No study is on record'}; the design turn uses {throw:.1f}° of it."),
        "tail-incidence": ("Tail incidence", f"{p['vtail_incidence']:.1f}° to the boom".replace("-", "−"), "Set so that the ruddervators stand near neutral in slow flight, where a rudder input then hardly moves the nose up or down."),
        "pushrods": ("Linkage", f"Two 0.7 mm carbon rods in printed guides, {grams('linkages'):.2f} g", "Rods push and pull, so the servos hold no spring force in the glide; buckling sets how close the guides stand."),
        "cg": ("Balance point", f"{mm * q['x_cg']:.1f} mm behind the root’s leading edge", "A newer AeroSandbox leaves the optimum too little static margin, so pod, boom and tail stand farther forward than the optimizer had them."),
        "handling": ("Handling limits", f"Static margin {100 * asked.static_margin_min:.0f}%, speed stability {100 * asked.speed_margin_min:.0f}%, a bank that halves within {-asked.spiral_time_to_double_min:.0f} s, little pitch from rudder",
                     "The pilot should be free to look for thermals, so it is meant to fly with the stick held, and sink was paid for it."),
        "turn": ("Design turn", f"{_bank():.0f}° of bank, {q['turn_radius']:.1f} m radius at {q['turn_speed']:.1f} m/s", "Judged from the 2023 airplane, which climbed best near this bank in a morning thermal."),
        "load-factor": ("Limit load", f"{structure.N_LIMIT:.1f} g, and {structure.FACTOR_OF_SAFETY:.1f} times that before anything breaks", "The utility category of CS-22, a rule for crewed sailplanes, taken by analogy."),
        "dive-speed": ("Dive speed", f"{q['dive_speed']:.1f} m/s", "A formula of CS-22 from wing loading and least drag, not a speed the airplane was found to reach."),
        "glue": ("Glue and growth", f"{grams('glue'):.1f} g", "What glue, joints, tips and small parts are expected to add to the drawn parts; no margin for the unexpected is added."),
        "jig": ("Building jig", "A flat board, a printed cradle, and two printed seats under each rib", "The closed nose locks in whatever twist it is glued with, so it is closed in the jig."),
    }


def _bank() -> float:
    return optimum()[2].turn_bank_angle


def _tail_arm(params: dict, perf: dict) -> float:
    """[m], from the balance point to the tail's aerodynamic center, as the tail volumes have it."""
    import aerosandbox.numpy as np

    from feather import geometry as geo

    return perf["horizontal_tail_volume"] * perf["wing_area"] * perf["wing_mac"] / (2 * geo.vtail_panel_area(params) * np.cosd(params["vtail_dihedral"]) ** 2)


# What other solves gave, as they were recorded when they were run. "now": the whole airplane solved again with today's models, all but the one limit as
# `optimize.WING_A` has it or as said; "earlier": on an earlier version of the design, of which only the differences hold
RUNS = dict(
    # With `rudder_pitch_max` at 1.3 deg: (static margin held, V-tail angle [deg], mean sink [mm/s])
    static_margin=[(0.12, 47.3, 236.3), (0.16, 45.5, 239.4), (0.20, 43.5, 243.0)],
    # (pitch from 10 deg of rudder allowed [deg of elevator], tail incidence [deg], mean sink (`objective`), least sink, sink in the turn, what was minimized (`solver_objective`) [mm/s])
    rudder_pitch=[(1.6, -6.7, 237.9, 183.4, 264.4, 259.4), (1.3, -5.7, 239.4, 187.6, 265.8, 260.7), (1.0, -5.1, 241.2, 185.7, 270.1, 262.5)],
    speed_margin=[(0.05, 238.6), (0.08, 239.4)],  # With `rudder_pitch_max` at 1.3 deg; the first the mean of two starts
    handling=6.7,  # [mm/s] of the mean sink, for all of `optimize.HANDS_OFF`'s limits over those before them
    moved_climbs=(0, 22),  # Of 24 flights in 4 m/s of wind in the simulator, those that climbed by themselves at 60% throttle: the optimum's, and with its body moved forward
    # Earlier. Construction: (name, least sink, sink in the turn [mm/s], mass [g], hours)
    constructions=[("Film on top, bottom open (chosen)", 171, 249, 64.3, 10.4), ("The same, bottom covered", 169, 246, 69.5, 11.5), ("Foam nose, ribs behind it", 172, 246, 72.2, 14.5)],
    # Earlier, each tail sized to the same rules: (name, mean sink over the V's [mm/s], give or take, mass [g], what it does in grass)
    tails=[("V (chosen)", 0, 0, 8.1, "only the roots are low"), ("Conventional", 0, 1.5, 7.7, "the stabilizer lies 26 mm up, and its tips touch before the wing’s"), ("Conventional, half the fin below", 0, 3, 7.6, "certain contact"),
           ("T-tail", 3, 1.5, 9.3, "stays out of it"), ("Inverted V", 1, 3, 8.4, "certain contact without landing legs")],
    core=(-0.4, 61),  # Earlier: what a 2 mm core adds to the sink [mm/s], and the push at a panel's tip that breaks it [g]
    balsa_tail=4,  # [mm/s] Earlier: what bare balsa panels sank more than those of glass over balsa, or of glass or carbon over Rohacell
    bays=[(6, 229.2), (7, 229.4), (8, 229.3)],  # Earlier: (rib bays, mean sink [mm/s])
    thicker_ribs=(0.36, 0.3),  # Earlier: what ribs of 1/16 in and not 1/32 in cost [g], [mm/s]
    dip=(3, 6), proud=(0.7, 2.2),  # Earlier: how far the free chord dipped at the first rib [mm], and how far the twist stood proud of its neighbours' there [deg]
    free_boom=(0.90, 0.99, 2, 3, 50),  # Earlier: the length of a boom that was free [m]; and what no limit on its twist gained [mm/s], and how far it then twisted [deg]
    tail_floor=(0.30, 1, 2),  # Earlier: a floor on the horizontal tail volume, and its cost [mm/s]
    newer_margin=(0.026, 0.05, 3.6, 4.7),  # The optimum's static margin by a newer AeroSandbox, along the trim curve between these speeds [m/s] (`optimize.BODY_FORWARD`)
    old_turn=(22, 26),  # [deg] The 2023 airplane's best bank in a morning thermal, and the one past which its hinges separated the flow (`design.Settings.turn_bank_angle`)
    sweeps=(6, 9),  # [deg] The planform's sweep in solutions with slightly other limits
    slender=5.7,  # [mm/s] Earlier: what the slender tail gained over one of the 2023 tail's aspect ratio
    hinge=(0.50, 0.3, 0.8),  # Earlier: where the hinge went when free, and what it gained [mm/s]
    roll_control=(0.18, 3, 4),  # Earlier: the limit raised from 0.15 to this cost so much [mm/s]
    thin_ribs=(22, 58),  # Earlier: the push at the trailing edge that folds a rib of 1/32 in [g]
    spectra=(61, 2.8),  # Lines with return springs instead of rods: the servo holds so much all through the glide [g], and 30 K moves the ruddervator so far [deg]
    motor_tilt=(0, 12, 9),  # [deg] The simulator's range, and where the nose rose slowest at full power; on an earlier version
    mounts=[("Pylon, two nylon screws (chosen)", 2.7, 0.5, "the small front screw"), ("Pylon, one screw and a pin", 2.6, 0.5, "the pin; nose-up loads pull four times as hard on the one screw"), ("Rubber band", 2.3, 1.4, "nothing, but the wing shifts on its seat")],
)


@dataclass
class Limit:
    """A requirement of `feather.design._problem`: its group and name on the page, what is asked, what the built design has, where the limit comes from and of
    what kind it is, and an easing of it to price, in the multiplier's unit ('step') and in words."""

    group: str
    name: str
    asked: str
    reached: str
    source: str
    kind: str  # rule, asked, physics, stock, judged
    step: float | None = None
    eased: str = ""


def requirements(params: dict, perf: dict, built: dict | None = None) -> dict:
    """{its name in `feather.design._problem`: its row}, each with its `price` [mm/s of sink, straight and in the turn alike] and its `points` for its easing, whether it `acts` at the optimum, and
    whether the built design `missed` it (from `held`, if that was computed)."""
    import numpy as np

    from feather import design as d
    from feather import constructions, structure
    from feather import geometry as geo
    from feather import hardware as hw

    q, mm = perf, 1e3
    _, solved, s = optimum()
    unit = 1e3 * multiplier_unit(solved)  # [mm/s] of sink for a multiplier's own
    built = built or {}
    least = lambda key, limit=0.0, sign=1: None if key not in built.get("spare", {}) else limit + sign * min(built["spare"][key])  # noqa: E731
    say = lambda x, form, unit="": "—" if x is None else f"{x:{form}}{unit}".replace("-", "−")  # noqa: E731
    used = lambda key: f"{100 * max((1 - m) / (1 + m) for m in np.ravel(q[key])):.0f}% used"  # noqa: E731
    spiral = None if not built else np.log(2) / s.spiral_time_to_double_min - min(built["spare"]["spiral"])  # [1/s]
    LD, pull = min([q["LD"], *q["envelope_LD"], q["turn_LD"]]), f"holds {structure.N_ULTIMATE:.2f} g"
    V_D = structure.AEROELASTIC_MARGIN * q["dive_speed"]
    allowed = built_settings().turn_deflection_max
    of = lambda ratios: " and ".join(", ".join(f"{r:g}" for r in sorted({1.0, *ratios})).rsplit(", ", 1))  # noqa: E731
    speeds, modes = f"{of((*s.speed_ratios, *s.objective_speed_ratios))} V₀", f"{of(s.mode_speed_ratios)} V₀"
    top = f"{max(s.speed_ratios):g} V₀"
    eased = lambda x, step, digits=2, unit="": f"{x:.{digits}f} → {x + step:.{digits}f}{unit}"  # noqa: E731
    L = Limit
    P, H, M, A, W, T = "Performance", "Handling", "Airfoil model", "Shape of the wing", "Strength and stiffness of the wing", "Tail and boom"
    grams = lambda force: f"{1e3 * float(force) / hw.g:.0f} g"  # noqa: E731
    tip_least, hinge, cut = geo.vtail_least_chords(params), _hinge(params), geo.vtail_moving_ends(params)[1]  # [m]
    at_root = (1 - geo.vtail_hinge_fraction(params, cut / params["vtail_panel_span"])) * geo.vtail_root_chord(params, cut)
    rows = dict(
        LD=L(P, "Glide ratio in every glide and in the turn", f"≥ {s.LD_min:.0f}", f"{LD:.2f}" + (f" at {top}" if LD == q["envelope_LD"][-1] else ""), "what the designer calls an airplane: usable over a wide speed range", "asked", 0.1, eased(s.LD_min, -0.1, 1)),
        climb_rate=L(P, "Climb at full throttle", f"≥ {s.climb_rate_min:.1f} m/s", f"{q['climb_rate']:.2f} m/s", *(("CS 22.65: 360 m in 4 minutes", "rule") if s.climb_rate_min == 1.5 else ("asked by the designer: he climbs to find thermals, not fast", "asked")), 0.1, eased(s.climb_rate_min, -0.1, 1, " m/s")),
        total_ascent=L(P, "Height climbed on one charge", f"≥ {s.total_ascent_min:.0f} m", f"{q['total_ascent']:.0f} m", "asked by the designer as the least; more counts in the objective", "asked", None),
        climb_current=L(P, "Current from the cell in the climb", f"≤ {hw.esc_current_max:.0f} A", f"{q['climb_current']:.1f} A", "the speed controller’s rating", "stock"),
        battery_current=L(P, "Current from the cell in the climb, with the receiver’s", f"≤ {hw.battery_C_rating:.0f} C", f"{(q['climb_current'] + hw.avionics_current) / q['battery_capacity'] * 3600:.0f} C", "the cell’s rating", "stock"),
        static_margin=L(H, f"Static margin at {speeds}, and in the climb", f"≥ {100 * s.static_margin_min:.0f}%", say(least("static_margin", s.static_margin_min), ".1%"), "asked: to fly with the stick held", "asked", 0.01, eased(100 * s.static_margin_min, -1, 0, "%")),
        speed_margin=L(H, "Speed stability: the same margin from each of these speeds to the next, the wing free to twist", f"≥ {100 * s.speed_margin_min:.0f}%", say(least("speed_margin", s.speed_margin_min), ".1%"), "asked: to fly with the stick held", "asked", 0.01, eased(100 * s.speed_margin_min, -1, 0, "%")),
        rudder_pitch=L(H, "Pitch from 10° of rudder, as elevator, up to 1.4 V₀", f"≤ {s.rudder_pitch_max:.1f}°", say(least("rudder_pitch", s.rudder_pitch_max, -1), ".1f", "°"), "asked: the nose rose with each rudder input in the simulator", "asked", 0.1, eased(s.rudder_pitch_max, 0.1, 1, "°")),
        roll_control=L(H, "Roll by rudder: V<sub>v</sub> B, the fin counted by its side force", f"≥ {s.roll_control_min:.2f}", f"{q['roll_control']:.3f}", "Drela’s rule: 0.1 marginal, 0.2 very effective", "judged", 0.01, eased(s.roll_control_min, -0.01)),
        spiral=L(H, f"Spiral at {modes}", f"halves within {-s.spiral_time_to_double_min:.0f} s", "—" if not built else f"{'halves' if spiral < 0 else 'doubles'} in {np.log(2) / abs(spiral):.1f} s at 0.9 V₀", "asked: to fly with the stick held", "asked", -np.log(2) / s.spiral_time_to_double_min / 2, f"halving within {-s.spiral_time_to_double_min:.0f} → {-2 * s.spiral_time_to_double_min:.0f} s"),
        dutch_roll=L(H, "Damping ratio of the Dutch roll at the same speeds", f"≥ {s.dutch_roll_damping_min}", say(least("dutch_roll", s.dutch_roll_damping_min), ".2f"), "judged, near MIL-F-8785C", "judged", 0.01),
        dutch_roll_decay=L(H, f"Decay rate of the Dutch roll at {modes}", f"≥ {s.dutch_roll_decay_min:.0f} 1/s", say(least("dutch_roll_decay", s.dutch_roll_decay_min), ".1f", " 1/s"), "no wag may grow", "physics"),
        short_period=L(H, "Damping ratio of the short period at V₀", f"≥ {s.short_period_damping_min}", f"{q['short_period_damping']:.2f}", "MIL-F-8785C, level 1, category B", "rule"),
        static_margin_dive=L(H, "Static margin at the dive speed, the boom bending", "≥ 0", f"{100 * q['static_margin_dive']:.0f}%", "CS-22: stable up to the dive speed; the wing taken as rigid", "rule"),
        stall_progression=L(H, "Stall progression, straight flight at 0.9 V₀: damping in roll kept, against NACA TN 713’s marginal wing", f"≥ {s.stall_progression_min:.2f} more", f"{q['stall_criterion']:.2f} more", "NACA TN 713, with a margin judged from a nonlinear lifting line", "judged", 0.01, eased(s.stall_progression_min, -0.01)),
        stall_progression_turn=L(H, "Stall progression in the design turn", "≥ 0", f"{q['turn_stall_criterion']:.2f}", "NACA TN 713’s marginal wing", "judged"),
        stall_margin=L(H, "Lift left at 0.9 V₀, of the airplane’s weight", "≥ 0", say(least("stall_margin"), ".1%"), "it must fly there", "physics"),
        stall_margin_turn=L(H, "Lift left in the turn flown 10% slower, of the weight", "≥ 0", say(least("stall_margin_turn"), ".1%"), "the turn as far above its stall as the glide", "judged"),
        trim_deflection=L(H, "Elevator to trim, glides and climb", f"≤ {s.trim_deflection_max:.0f}°", say(least("trim_deflection", s.trim_deflection_max, -1), ".1f", "°"), "leaves throw to steer with", "judged"),
        turn_deflection=L(H, f"Elevator plus rudder in the {s.turn_bank_angle:.0f}° turn", f"≤ {s.turn_deflection_max + geo.ruddervator_travel(params) - hw.ruddervator_travel:.0f}°", f"{abs(q['turn_elevator']) + abs(q['turn_rudder']):.1f}°", f"judged: {geo.ruddervator_travel(params):.0f}° is the travel" + (f". The built design was allowed {allowed:.0f}°" if allowed != s.turn_deflection_max else ""), "judged", 1.0, eased(s.turn_deflection_max, 1, 0, "°")),
        turn_sideslip=L(H, "Sideslip in the turn", f"≤ {s.turn_sideslip_max:.0f}°", f"{abs(q['turn_sideslip']):.1f}°", "where the model is trusted; no study on record", "judged", 1.0, eased(s.turn_sideslip_max, 1, 0, "°")),
        confidence=L(M, "NeuralFoil’s confidence, every surface, in every glide, both airs, and the turn", f"≥ {s.confidence_min:.1f}", say(least("confidence", s.confidence_min), ".2f"), "AeroSandbox’s advice: below 0.8 do not trust", "judged", 0.01, eased(s.confidence_min, -0.01)),
        design_confidence=L(M, "NeuralFoil’s confidence for the wing at V₀", f"≥ {s.design_confidence_min:.1f}", f"{q['wing_confidence']:.2f}", "AeroSandbox’s advice", "judged"),
        aft_flex_in_range=L(M, "Flex of the ribs’ tails, as a flap", "within ±" + f"{_camber_max():.0f}°", f"{max(abs(x) for x in [*q['camber'], *q['camber_fastest']]):.1f}°", "where the flap model holds", "physics"),
        wing_chords=L(A, "Chords", "≥ 0", f"{mm * min(params['wing_chords']):.0f} mm at least", "keeps the solver in bounds", "physics"),
        wing_chords_concave=L(A, "Chord: never wider outboard, and concave", "d²c/dy² ≤ 0", "holds", "asked", "asked", 0.05, "a bend of 5% of the root’s chord per half-span"),
        leading_edge_radius=L(A, "Radius of the nose, root and tip", f"≥ {mm * hw.leading_edge_radius_min:.1f} mm", f"{mm * min(_nose_radii(params)):.2f} mm", "what sanded balsa keeps", "judged", 0.2, eased(mm * hw.leading_edge_radius_min, -0.2 * mm * hw.leading_edge_radius_min, 1, " mm")),
        airfoil_top_convex=L(A, "No hollow in the upper side", "curvature ≤ 0", "holds", "the film would bridge it", "physics"),
        airfoil_nose_bottom_convex=L(A, "No hollow in the lower side ahead of the spar", "curvature ≥ 0", "holds", "the sheet would lift off it where its glue lets go", "judged"),
        airfoil_surfaces_apart=L(A, "Upper and lower side apart", "> 0", "holds", "a section that can be cut", "physics"),
        wing_rib_tail_depth=L(A, "Depth of the rib tails’ balsa", f"≥ {mm * hw.rib_tail_depth_min:.1f} mm", f"{mm * hw.rib_tail_depth_min:.1f} mm at the tip", "the thinnest that the knife cuts", "judged", 0.04, "1.0 → 0.9 mm"),
        wing_caps_fit=L(A, "Room for the web between the spar caps", "≥ 0", "0 at the tip", "geometry", "physics", 0.1 / (0.05 * mm * params["wing_chords"][-1]), "0.1 mm less"),
        boom_clearance=L(A, "The root’s trailing edge over the pushrods’ guides on the boom", f"≥ {mm * hw.wing_tail_room:.1f} mm", "—" if not built else f"{mm * float(np.min(constructions.root_over_boom(params)[0])):.1f} mm", "geometry", "physics", 0.1, "10% less"),
        mount_screw=L(A, "The wing over the mount’s sleeve at its front screw", f"≥ {mm * hw.wing_front_seat:.1f} mm", "—" if not built else f"{mm * float(constructions.root_over_boom(params)[1]):.1f} mm", "geometry", "physics", 0.1, "10% less"),
        pod_clearance=L(A, "The pod ends ahead of the wing’s mount, with 10 mm to slide", "≥ 0", "—" if not built else f"{mm * least('pod_clearance'):.1f} mm to spare", "geometry", "physics", 0.01, "10 mm less"),
        root_joint=L(W, "Depth for the plate that joins the halves", "as its stress and glue ask", f"{abs(q['root_joint_spare_depth']) * mm:.2f} mm to spare", "ultimate load × 1.15 (CS 22.625) and a margin of 1.25", "rule", 0.1, "0.1 mm less"),
        wing_divergence=L(W, "Divergence speed, by strip theory", f"≥ {structure.DIVERGENCE_SPEED_RATIO * V_D:.1f} m/s", "none" if q["wing_divergence_margin"] > 0.95 else f"{V_D / (1 - q['wing_divergence_margin']) ** 0.5:.1f} m/s", "CS 22.629: 1.2 times the dive speed, and 3% for the method", "rule", 0.06, "1.2 → 1.16 V<sub>D</sub>"),
        wing_divergence_bad_case=L(W, "The same with balsa 25% softer and the lift 3% of the chord ahead", f"≥ {q['dive_speed']:.1f} m/s", f"{structure.AEROELASTIC_MARGIN * q['never_exceed_speed']:.1f} m/s" if "never_exceed_speed" in q else "—", "the dive speed; over 1.2, it is the speed never to exceed", "judged"),
        wing_dbox_shear_buckling=L(W, "D-box sheet in shear at the dive speed", "no buckling", used("wing_dbox_shear_buckling"), "its stiffness is counted up to there", "physics"),
        wing_dbox_buckling_1g=L(W, "D-box sheet in compression", "no buckling at 1 g", used("wing_dbox_buckling_1g"), "its stiffness is counted there", "physics"),
        wing_cap_compressive_strength=L(W, "Spar caps in compression", pull, used("wing_cap_compressive_strength"), "CS 22.337 and 22.303", "rule"),
        wing_cap_buckling_on_web=L(W, "Spar caps buckling on the web", pull, used("wing_cap_buckling_on_web"), "CS 22.337 and 22.303", "rule"),
        wing_web_shear_strength=L(W, "Web in shear", pull, used("wing_web_shear_strength"), "CS 22.337 and 22.303", "rule"),
        wing_web_shear_buckling=L(W, "Web buckling in shear", pull, used("wing_web_shear_buckling"), "CS 22.337 and 22.303", "rule"),
        wing_rib_tail_strength=L(W, "Rib tails in bending", pull, used("wing_rib_tail_strength"), "CS 22.337 and 22.303", "rule"),
        wing_rib_tail_shear=L(W, "Rib tails in shear", pull, used("wing_rib_tail_shear"), "CS 22.337 and 22.303", "rule"),
        wing_rib_cap_wrinkling=L(W, "Rib caps rippling", pull, used("wing_rib_cap_wrinkling"), "CS 22.337 and 22.303, and the film’s pull", "rule"),
        wing_rib_tail_sideways=L(W, "Rib tails folding sideways", pull, used("wing_rib_tail_sideways"), "CS 22.337 and 22.303", "rule"),
        wing_rib_joint_bend=L(W, "Joint of a rib’s tail and the spar", pull + " × 1.5", used("wing_rib_joint_bend"), "CS 22.337 and 22.303, and 1.5 on a judged strength", "rule"),
        wing_covering_taut_1g=L(W, "Film on top", "taut at 1 g", used("wing_covering_taut_1g"), "a slack film is no surface", "physics"),
        wing_te_strip_strength=L(W, "Trailing-edge strip between ribs", "holds the film’s pull", used("wing_te_strip_strength"), "physics", "physics"),
        wing_te_strip_buckling=L(W, "Trailing-edge strip between ribs, buckling", "holds the film’s pull", used("wing_te_strip_buckling"), "physics", "physics"),
        boom_length=L(T, "Length of the boom", f"≤ {mm * s.boom_length_max:.0f} mm", f"{mm * q['boom_length']:.0f} mm", "the tube on hand", "stock", 0.01, "10 mm longer"),
        boom_twist=L(T, f"Twist of the boom under {d.twisting_rudder(params, s):.0f}° of rudder at {top}", f"≤ {s.boom_twist_max:.0f}°", f"{q['boom_twist']:.1f}°", "then 9% of the rudder’s force pitches the airplane", "judged", 1.0, eased(s.boom_twist_max, 1, 0, "°")),
        vtail_aspect_ratio_max=L(T, "Aspect ratio of the tail", f"≤ {s.vtail_aspect_ratio_bounds[1] * geo.vtail_aspect_ratio_2023:.1f}", f"{q['vtail_aspect_ratio']:.1f}", "twice the 2023 tail’s, a stand-in for flutter", "judged", 1 / geo.vtail_aspect_ratio_2023, eased(s.vtail_aspect_ratio_bounds[1] * geo.vtail_aspect_ratio_2023, 1, 1)),
        vtail_aspect_ratio_min=L(T, "Aspect ratio of the tail, at the least", f"≥ {s.vtail_aspect_ratio_bounds[0] * geo.vtail_aspect_ratio_2023:.1f}", f"{q['vtail_aspect_ratio']:.1f}", "keeps the solver in bounds", "judged"),
        vtail_taper=L(T, "Tail no wider at the tip than at the root", "≤ 1", f"{params['vtail_chords'][-1] / params['vtail_chords'][0]:.2f}", "the model does not see how the chord is spread", "judged"),
        vtail_adapter_bearing=L(T, "Sockets of the tail’s adapter, bearing", "the tail stalled at the dive speed × 1.5", f"{100 * q['vtail_adapter_bearing']:.0f}% used", "CS 22.303", "rule", 0.1, "10% more stress"),
        vtail_adapter_cheeks=L(T, "Sockets of the tail’s adapter, their walls", "the tail stalled at the dive speed × 1.5", f"{100 * q['vtail_adapter_cheeks']:.0f}% used", "CS 22.337 and 22.303", "rule"),
        vtail_sheet_strength=L(T, "Tail panels in bending and torsion", "the tail stalled at the dive speed × 1.5", f"{100 * max(q['vtail_sheet_loads']):.0f}% used", "CS 22.337 and 22.303", "rule"),
        vtail_root=L(T, "Room at the tail’s root for the adapter’s tabs", "≥ 0", "holds", "geometry", "physics"),
        vtail_ruddervators_clear=L(T, "Ruddervators clear of each other at full throw", "≥ 1 mm", "holds", "geometry", "physics"),
        vtail_tip_push=L(T, "Push on a tail panel’s tip that breaks it", f"≥ {grams(s.vtail_tip_push_min)}", grams(structure.vtail_tip_push(params)), "a hand, a door frame, a landing on its back", "judged", 0.1, "a tenth less"),
        rudder_force=L(H, "The same, with the force of full rudder over that of 42% of the chord at 25°", f"≥ {s.roll_control_min:.2f}", "—" if "rudder_force" not in q else f"{q['roll_control'] * q['rudder_force']:.3f}", "a small rudder, or one that moves little, turns the airplane less than the fin says", "judged", 0.01, eased(s.roll_control_min, -0.01)),
        servo_stroke=L(T, "Stroke of each servo, full throw to full throw", f"≤ {mm * hw.servo_stroke:.0f} mm", f"{2 * mm * geo.horn_arm(params) * np.sin(np.radians(geo.ruddervator_travel(params))):.1f} mm", "judged from others of its kind, to be measured first", "judged", 0.1, "10% more stroke"),
        horn_clearance=L(T, "Each horn off the fixed part, its ruddervator full up", f"≥ {mm * hw.ruddervator_gap / 2:.1f} mm", f"{mm * float(geo.horn_clearance(params)):.1f} mm", "geometry", "physics", 0.1, "0.05 mm less"),
        linkage_play=L(T, "Play of each ruddervator in its linkage", f"≤ {s.linkage_play_max:g}°", f"{np.degrees(2 * hw.hole_play / geo.horn_arm(params)):.2f}°", "within it nothing holds it against flutter", "judged", 0.1 * s.linkage_play_max, "10% more"),
        vtail_horn_room=L(T, "Ruddervator at its root: room for the bevel, the horn’s foot and the sanded rear", f"≥ {1e3 * (at_root - geo.vtail_horn_room(params)):.0f} mm", f"{1e3 * at_root:.0f} mm", "the foot is glued flat on the skin", "physics"),
        servo_load=L(T, f"Push of each servo: full throw at {top}, the turn’s throw, and the glides’ elevator at the dive speed", f"≤ {hw.servo_force:.1f} N at stall, over {hw.servo_margin:g}", "—" if "servo_loads" not in q else f"{100 * max(q['servo_loads']):.0f}% used", "the servos’ force is not published: judged from others of their kind, to be tested first", "judged", 0.1, "10% more force"),
        vtail_tip_ruddervator=L(T, "Ruddervator at its tip: room for the hinge’s tape and the sanded rear", f"≥ {1e3 * tip_least[0]:.0f} mm", f"{1e3 * (1 - hinge[-1]) * params['vtail_chords'][-1]:.0f} mm", "what can be cut, sanded and taped", "physics"),
        vtail_tip_fixed=L(T, "Fixed part at its tip: room for the rounded front, the tape’s edge on it", f"≥ {1e3 * tip_least[1]:.0f} mm", f"{1e3 * hinge[-1] * params['vtail_chords'][-1]:.0f} mm", "what can be cut, sanded and taped", "physics"),
        tail_reversal=L(T, "Reversal speed of the ruddervators", f"≥ {V_D:.1f} m/s", f"{q['tail_reversal_speed']:.0f} m/s", "CS 22.629", "rule"),
        tail_divergence=L(T, "Divergence of the tail’s panels", f"none up to {V_D:.1f} m/s", "none", "CS 22.629", "rule"),
        tail_roll=L(T, "The tail rolling the boom over", f"none up to {V_D:.1f} m/s", f"{q['tail_roll_divergence_speed']:.0f} m/s", "CS 22.629", "rule"),
        horizontal_tail_volume=L(T, "Horizontal tail volume", "no floor", f"{q['horizontal_tail_volume']:.3f}", "left to the static margin. Sailplanes have 0.3 to 0.6; pitch gusts are not modeled", "judged"),
    )
    missed = {k: min(v) for k, v in built.get("spare", {}).items() if min(v) < -1e-3}
    missed.pop("turn_deflection", None)  # `optimize.MOVED` allowed it more
    out = {}
    for key, row in rows.items():
        if f"multiplier_{key}" not in solved:  # A limit younger than the optimum
            continue
        slope = float(np.sum(np.abs(solved[f"multiplier_{key}"])))
        price = unit * slope * row.step if row.step else None
        out[key] = dict(vars(row), price=price, points=None if price is None else price / (1e3 * point(solved)), acts=unit * slope > 0.05, missed=key in missed)
    return out


def _hinge(params: dict) -> list:
    """The share of the tail's chord ahead of its hinge: at the root and at the tip, or one for both."""
    from feather import geometry as geo

    ends = [float(geo.vtail_hinge_fraction(params, along)) for along in (0.0, 1.0)]
    return ends if abs(ends[1] - ends[0]) > 1e-3 else ends[:1]


def _camber_max() -> float:
    from feather import design as d

    return d.CAMBER_MAX


def _nose_radii(params: dict) -> list:
    """[m] At the root and at the tip."""
    from feather import geometry as geo

    return [float(geo.wing_airfoil_at(params, eta).LE_radius() * geo.wing_chords(params, eta)[0]) for eta in (0.0, 1.0)]


def point(perf: dict, straight: float | None = None) -> float:
    """[m/s] of sink, in the straight glides and in the turn alike, that one point of the objective is worth at an airplane: each half is 50 times a logarithm. `straight`: the
    straight sink, if it is not the one that the airplane was solved for."""
    return 1 / (50 / (straight or perf["objective_sink_rate"]) + 50 / perf["turn_sink_rate"])


def in_points(perf: dict) -> bool:
    """Whether the design was solved with the objective in points (`feather.design.Settings`): an earlier one was a sink rate [m/s]."""
    return "points_straight" in perf


def multiplier_unit(perf: dict) -> float:
    """[m/s] of sink, straight and in the turn alike, that a gain of 1 in the optimum's own objective is: what its multipliers count in."""
    return point(perf) if in_points(perf) else 1.0


# {term of `feather.design._problem`'s objective: (name, what it is, whose wish it is and who sized it, why it has the weight it has)}
TERMS = {
    "straight": ("Sink, straight", "the mean over the airspeeds below", "asked; the split is judged", "Asked: a mix of the sink straight ahead and circling. No split was named, so each has half."),
    "turn": ("Sink, circling", "in the design turn of {bank:.0f}° of bank, at its own best speed", "asked; the split is judged", "The other half. The bank is judged from the 2023 airplane in a morning thermal."),
    "height": ("Height per charge, h", "climbed at full throttle, in still air", "asked; sized by a choice he made", "Asked: 200 m is too little, 400 to 500 m would be good. A smaller cell would have gained 3.4 mm/s of sink for 165 m of height, and he refused it. By the logarithm, each doubling counts the same."),
    "hours": ("Work on the wing, H", "the designer’s own hours, as the optimizer counts them", "asked; sized by a choice he made", "He took a wing with 4% more sink straight and 1% more in the turn, for 6 h less work. That asks for 0.4 points an hour or more; what is over that is judged."),
    "span": ("Span, b", "along the wing", "asked; its size is judged", "Asked: about 1.5 m is liked, for doors and cars, but not as a limit. The sink hardly changes along the span, so a small weight is enough to choose."),
    "divergence": ("Divergence speed, V<sub>div</sub>", "at which the air twists the wing off, over the speed required", "sized by a choice he made", "He gave 0.6 mm/s of sink for a speed 20% higher. That asks for 1.4 points for each factor e, or more. Past a quarter over the speed required it counts less and less."),
    "trim": ("Trim change, Δδ", "of the elevator, from the straight glide to the turn", "asked; its size is judged", "Asked: that the trim changes little. No trade was named."),
    "ballast": ("Ballast", "in the nose", "judged", "So that the balance comes from where things stand."),
    "smoothing": ("Smoothing", "of the outline and the twist from rib to rib, and of the lower side along the ribs", "for the solver", "No wish: it keeps out waves that gain nothing."),
}


def objective(perf: dict) -> dict:
    """What the optimizer makes as small as it can, in points, and each term at the design `perf`; the airspeeds it counts; and the numbers of its unknowns by kind.
    Of an optimum that was solved for an `earlier` objective, it is today's, without the points of its terms."""
    import numpy as np

    import optimize
    from feather import constructions, structure
    from feather import design as d

    p, q, own = optimum()
    earlier = not in_points(q)
    s = optimize.WING_A if earlier else own
    # The divergence speed in the bad case over the dive speed; or, in a design from before, the sound wing's over the one required
    faster = structure.AEROELASTIC_MARGIN * perf["never_exceed_speed"] / perf["dive_speed"] if "never_exceed_speed" in perf else (1 - perf["wing_divergence_margin"]) ** -0.5
    gained = lambda ratio: -s.points_for_divergence * s.divergence_enough * (1 - ratio ** (-1 / s.divergence_enough))  # noqa: E731
    V = {1.0: (perf["speed"], perf["sink_rate"], perf["elevator"])}
    for k in ("envelope", "polar"):
        V |= {round(v / perf["speed"], 3): (v, sink, elevator) for v, sink, elevator in zip(perf[f"{k}_speeds"], perf[f"{k}_sink_rates"], perf[f"{k}_elevators"])}
    change = abs(perf["turn_elevator"] - V[min(V, key=lambda r: abs(r - 1.25))][2])  # [deg], as `_problem` takes it
    # Calm air is ordinary and very smooth alike, and wind ordinary: what the smooth air's glides count is half of the calm (`optimize.POINTS`)
    plain, smooth = np.array(s.objective_weights, dtype=float), np.array(s.extra_objective_weights or s.objective_weights, dtype=float)
    total = plain.sum() + smooth.sum()
    flown = [r for r, w in zip(own.objective_speed_ratios, own.extra_objective_weights or own.objective_weights) if w > 0]
    calmest = dict(zip(flown, perf["robust_sinks"]))
    speeds = [dict(ratio=r, calm=2 * b / total, windy=(a - b) / total, speed=V[r][0], sink=V[r][1], smooth=calmest.get(r)) for r, a, b in sorted(zip(s.objective_speed_ratios, plain, smooth))]
    straight = sum(q["calm"] / 2 * (q["sink"] + (q["smooth"] or q["sink"])) + q["windy"] * q["sink"] for q in speeds)  # [m/s]
    steps = dict(  # {term: (one unit of it, its points)}
        straight=("1 mm/s", 0.1 * (1 - s.objective_turn_weight) / straight), turn=("1 mm/s", 0.1 * s.objective_turn_weight / perf["turn_sink_rate"]),
        height=("50 m less", s.points_for_height * np.log(perf["total_ascent"] / (perf["total_ascent"] - 50))), hours=("1 h", s.points_per_hour), span=("10 cm", 0.1 * s.points_per_span),
        divergence=("10% slower", gained(0.9 * faster) - gained(faster)), trim=("1° more", s.points_for_trim * ((change + 1) ** 2 - change**2)), ballast=("1 g", s.ballast_penalty))
    terms = [dict(key=k, name=name, what=what.format(bank=s.turn_bank_angle), basis=basis, why=why, points=perf.get(f"points_{k}"), unit=steps.get(k, (None, None))[0],
                  costs=steps.get(k, (None, None))[1]) for k, (name, what, basis, why) in TERMS.items()]
    of = {k: [q[k] for q in speeds] for k in ("ratio", "calm", "windy")}
    spread = {k: [float(m := np.average(of["ratio"], weights=of[k])), float(np.average((np.array(of["ratio"]) - m) ** 2, weights=of[k]) ** 0.5), float(sum(of[k]))] for k in ("calm", "windy")}
    free, held = _unknowns(p, own)
    return dict(
        earlier=earlier, terms=terms, total=perf["objective"] if in_points(perf) else None, point=1e3 * point(perf, straight), straight=1e3 * straight, turn_weight=s.objective_turn_weight, references=[*d.SINK_REFERENCE, d.HEIGHT_REFERENCE],
        weights=dict(height=s.points_for_height, hours=s.points_per_hour, span=s.points_per_span, divergence=s.points_for_divergence, enough=s.divergence_enough, trim=s.points_for_trim, ballast=s.ballast_penalty),
        speeds=speeds, spread=spread, air=[9.0, *s.extra_n_crits], bank=s.turn_bank_angle, free=free, held=held, count=sum(n for _, n, _ in free), cap_stock=constructions.settings_of(p).cap_stock,
    )


def _unknowns(p: dict, s) -> tuple:
    """([what, how many numbers, which] that the optimizer chose of the design `p` under `s`, [what was given])."""
    free = lambda key, asked=True: asked and key not in s.held  # noqa: E731
    sides = len(p["wing_airfoil_upper_weights"]), len(p["wing_airfoil_lower_weights"]) - 1
    groups = [
        ("the wing’s outline", [("span", 1), ("dihedral", 1), ("sweep", 1), ("the chord at each rib", len(p["wing_chords"])), *([("the twist at each rib, the root’s being the wing’s angle on the boom", len(p["wing_twists"])), ("the boom’s height under the wing", 1)] if s.free_wing_angle else [("the twist at each rib but the root’s", len(p["wing_twists"]) - 1)])]),
        ("its airfoils", [(f"the shapes of the root’s and the tip’s section, each by {sides[0]} weights above, {sides[1]} below and one at the nose", 2 * (sum(sides) + 1))]),
        ("its structure", [("the spar’s place on the chord", 1), *([("the thickness of the rib caps", 1)] if free("rib_cap_thickness") else [])]),
        ("the tail", [("angle", 1), ("incidence", 1), *([("the chords of the fixed part and of the ruddervator at its root and tip", 4)] if len(_hinge(p)) > 1 else [("the chords at its root and tip", 2)]), ("the panels’ span", 1), ("two sizes of the printed adapter", 2), *([("the thickness of its core", 1)] if free("vtail_sheet_thickness") else []), *([("the ruddervators’ travel", 1)] if "vtail_travel" in p and free("vtail_travel") else []), *([("the horns’ length", 1)] if "horn_arm" in p and free("horn_arm") else [])]),
        ("the balance", [("where the pod and the tail stand on the boom", 2), ("ballast, which it never took" if p["ballast_mass"] < 1e-4 else "ballast", 1), *([("the boom’s thickness", 1)] if free("boom_scale") else [])]),
        ("the power", [*([("the cell’s size", 1)] if free("battery_capacity", s.battery_free) else []), *[(what, 1) for k, what in (("diameter", "the propeller’s diameter"), ("pitch", "its pitch"), ("chord", "its blades’ widest chord")) if free(f"propeller_{k}", s.propeller_free)]]),
    ]
    held = [(free("boom_scale"), "the boom’s tube"), (free("battery_capacity", s.battery_free), "the cell"), (free("propeller_diameter", s.propeller_free), "the propeller"), (free("rib_cap_thickness"), "the thickness of the rib caps"),
            (free("vtail_sheet_thickness"), "the thickness of the tail’s core")]
    given = [what for chosen, what in held if not chosen] + [f"{s.rib_bays} rib bays with {s.riblets_per_bay} riblets each", "one layer in each spar cap", "the hinge, straight and square to the boom" if len(_hinge(p)) > 1 else "the hinge line", "the motor’s tilt", "every sheet and strip"]
    return [[what, sum(n for _, n in parts), [name + (f" ({n})" if n > 1 else "") for name, n in parts]] for what, parts in groups if parts], given


def _drag(changed: dict, params: dict, perf: dict) -> float:
    """[N] By AeroBuildup, of the airplane `changed` in the trim and the wing's shape of `params` at least sink."""
    import aerosandbox as asb
    import aerosandbox.numpy as np

    from feather import design as d
    from feather import transition

    twist, camber = d.flight_shape(d.make_design(params), d.wing_structure_of(params), perf["speed"], perf["alpha"], 1.0)
    airplane = d.deformed_airplane(d.make_design(changed), twist, np.array(perf["deflection"]), camber).with_control_deflections(deflections_deg=dict(Elevator=perf["elevator"]))
    op_point = asb.OperatingPoint(velocity=perf["speed"], alpha_deg=perf["alpha"])
    aero = transition.wing_analysis(changed, model_size="medium")(airplane=airplane, op_point=op_point).run()
    return float(aero["D"])


def _tail_lift(params: dict, perf: dict) -> float:
    """[N] Of the tail, up, at least sink."""
    import aerosandbox as asb

    from feather import transition

    V, alpha, elevator, airplane, _ = _glides(params, perf, (1.0,))[0]
    airplane = airplane.with_control_deflections(deflections_deg=dict(Elevator=elevator))
    return float(transition.wing_analysis(params, model_size="medium")(airplane=airplane, op_point=asb.OperatingPoint(velocity=V, alpha_deg=alpha)).run()["wing_aero_components"][1].L)


def _strip_lines(params: dict, perf: dict) -> dict:
    """What the wing's twist stiffness does with the spar's place and the D-box's sheet, and the trailing-edge strip with the number of ribs: all else held, by the
    optimizer's own strip theory (`structure.divergence_dynamic_pressure`, `structures.te_strip_tipping_factor`)."""
    import numpy as np

    from feather import constructions, structure
    from feather import design as d
    from feather import hardware as hw
    from feather.analysis import structures

    slope, settings = structure.helmbold(perf["wing_aspect_ratio"]), params.get("construction_settings") or {}

    def divergence(**changed):
        q = float(structure.divergence_dynamic_pressure(d.wing_structure_of(dict(params, **changed)), slope))
        return (2 * q / structure.RHO) ** 0.5 if q > 0 else None

    places = np.round(np.arange(0.26, 0.421, 0.02), 2).tolist()
    design_drag = [_drag(dict(params, spar_x_over_c=x), params, perf) for x in places]
    here = _drag(params, params, perf)
    sheets = [t for t in hw.balsa_sheet_stocks if t <= 1.3e-3]
    sec = d.wing_structure_of(params)["section"]
    bays = [4, 5, 6, 7, 8, 9]
    tipping = [min(structures.te_strip_tipping_factor(params["span"] / 2 / n, sec["films"] * sec["film_tension"], float(L), sec["te_strip"]) for L in np.ravel(sec["L_aft"])) for n in bays]
    thicker = constructions.settings_of(params)
    return dict(
        place=dict(x=places, speed=[divergence(spar_x_over_c=x) for x in places], sink=[perf["speed"] * (D - here) / (perf["mass"] * hw.g) for D in design_drag]), sheet=dict(t=sheets, speed=[divergence(construction_settings=dict(settings, dbox_sheet=t)) for t in sheets],
        mass=[float(perf["mass_wing_dbox"] * t / thicker.dbox_sheet) for t in sheets]), required=structure.AEROELASTIC_MARGIN * perf["dive_speed"], speed=divergence(), bays=dict(n=bays, factor=tipping, asked=structures.TE_TIPPING_FACTOR),
    )


def _boom_twist(params: dict, perf: dict) -> dict:
    """The boom's twist [deg] at the optimizer's rudder and at the full travel, by its own method: the tail's moment about the boom at each (`structures.tail_boom`)."""
    from feather import design as d
    from feather import geometry as geo
    from feather.analysis import structures
    from feather.cad import wing_mount

    (solved, _, settings), travel = optimum(), geo.ruddervator_travel(params)
    design, asked = d.make_design(params), d.twisting_rudder(solved, settings)
    boom = {x: structures.tail_boom(design, perf, deflection=x) for x in (asked, travel)}
    torques, index = {x: abs(b["torque"]) for x, b in boom.items()}, boom[asked]["failure_indices"]
    # And its strength with the tail at its stall at the dive speed, as the wing's mount is sized for: the bending's index grows with the moment
    stalled = wing_mount.loads(params, perf["dive_speed"])["pitch"]
    return dict(strength=max(index.values()), stalled=stalled, stalled_strength=max(index["axial_strength"], index["buckling"]) * stalled / boom[asked]["bending_moment"],
        rudder=asked, twist=perf["boom_twist"], travel=travel, at_travel=perf["boom_twist"] * torques[travel] / torques[asked])


def pylon_tails(params: dict, perf: dict) -> dict:
    """
    The pylon behind the wing's seat, as it is, upright to the height of the ribs and closing to an edge, and as it was before, cut by a slope from under the seat down to the boom:
    {name: the drag area [cm^2] of the whole strut between boom and wing by NeuralFoil, slice by slice, in the glide and at the turn's sideslip; the same by Hoerner's data for
    smooth struts and for blunt ends; the blunt area seen from behind [cm^2]; the mass [g] of sides and top behind the seat; its outlines [mm]}. One pair of walls and one plan for both.
    """
    import aerosandbox as asb
    import numpy as np

    from feather import design as d
    from feather import geometry as geo
    from feather import hardware as hw
    from feather import mass
    from feather.cad import builtup, wing_mount

    s, half = wing_mount.layout(params), wing_mount.half_width(params)
    low, high, x0, x1 = geo.boom_z(params) * 1e3 + s["r_out"], s["z_tail"], s["x_aft"], s["x_tail"]
    z = np.linspace(low, high, 9)
    nu, out = asb.Atmosphere().kinematic_viscosity(), {}
    for name, end, top in (("upright", x1 + 0 * z, wing_mount.pylon_wall), ("sloping", x1 - (z - low) / (high - low) * (x1 - x0), wing_mount.seat)):
        rows = []
        for h, e in zip(z, end):
            x = s["x_nose"] + (e - s["x_nose"]) * (1 - np.cos(np.linspace(0, np.pi, 90))) / 2
            w, c = np.r_[0.0, half(x[1:], h)], e - s["x_nose"]
            section = asb.Airfoil(coordinates=np.r_[np.c_[x, w][::-1], np.c_[x, -w][1:]] / c - [s["x_nose"] / c, 0.0]).to_kulfan_airfoil()
            cd = [float(np.ravel(section.get_aero_from_neuralfoil(alpha_deg=a, Re=V * c * 1e-3 / nu, model_size="large")["CD"])[0]) for a, V in ((0.0, perf["speed"]), (abs(perf["turn_sideslip"]), perf["turn_speed"]))]
            friction, t, blunt = 2 * 1.328 / (perf["speed"] * c * 1e-3 / nu) ** 0.5, 2 * w.max() / c, 2 * w[-1]  # Hoerner: of both faces, laminar; a strut's form; and the pressure on its blunt end, as `hw.exposed_drag_areas`' trailing edges
            rows.append((cd[0] * c, cd[1] * c, friction * (1 + 2 * t + 60 * t**4) * c + 0.135 * friction ** (-1 / 3) * (blunt / c) ** (4 / 3) * c, blunt))
        glide, turn, hoerner, blunt = np.trapezoid(rows, z, axis=0) / 100
        # Its walls behind the seat, as `wing_mount.pylon` has them
        x, mid = np.linspace(x0, x1, 200), 0.5 * (low + high)
        tall = np.interp(x, end[::-1], z[::-1]) - low if name == "sloping" else high - low + 0 * x
        sides = 2 * np.trapezoid(tall * wing_mount.pylon_wall * np.hypot(1, np.gradient(half(x, mid), x)), x)
        lid = 2 * np.trapezoid(half(x, low + tall), x) * top * (np.hypot(x1 - x0, high - low) / (x1 - x0) if name == "sloping" else 1.0)
        out[name] = dict(glide=glide, turn=turn, hoerner=hoerner, blunt=blunt if name == "sloping" else 0.0, mass=(sides + lid) * 1e-6 * hw.lw_asa_density, end=np.c_[end, z].tolist(), rear=np.c_[half(end, z), z].tolist())
    # The sleeve: one printed line thick between its rings of glue in place of two, by mass and by the twist that it takes ('thinner' [g], 'twisted': the margins as it is and so thinned); and
    # 'rear' [N mm]: the twist that reaches its rear ring, as it is, and by the sleeve alone, as behind a slope
    load, ring = builtup.FITTING_FACTOR * wing_mount.loads(params, perf["dive_speed"])["roll"] * 1e3, np.pi * (s["r_out"] ** 2 - (s["r_out"] - 1e3 * hw.print_wall_min) ** 2)
    X = np.linspace(s["x_nose"], x0, 20)
    return dict(out, seat=np.c_[X, wing_mount.seat_height(params, X)].tolist(), x_nose=s["x_nose"], x_tail=x1, x_spar=s["x_spar"], boom=[geo.boom_z(params) * 1e3 - s["r_out"], low], top=high, sideslip=abs(perf["turn_sideslip"]),
                twisted=[sum(wing_mount.twist_strength(params, t)) / load for t in (wing_mount.wall, 1e3 * hw.print_wall_min)], thinner=ring * (x1 - s["x_nose"] - 2 * wing_mount.glue_ring) * 1e-6 * hw.lw_asa_density,
                rear=[wing_mount.twist_strength(params)[1], np.pi * (s["r_out"] - wing_mount.wall / 2) ** 2 * wing_mount.wall * hw.lw_asa_strength * 1e-6], built=[1e3 * float(mass.wing_mount(params).mass), 1e4 * float(d.exposed_drag_areas(params)["wing_mount"])], modeled=1e4 * float(d.exposed_drag_areas(params, perf["turn_sideslip"])["wing_mount"]),
                sink_per_area=[0.5 * 1.225 * perf[k] ** 3 * 1e-4 / (perf["mass"] * hw.g) * 1e3 for k in ("speed", "turn_speed")])


SOLVED = Path(__file__).parents[2] / "designs" / "feather_solved.json"  # The optimum; the design to build is it with its body moved forward (`optimize.BODY_FORWARD`)


def optimum() -> tuple:
    """(params, perf, settings) of the optimum: what it was asked, and the multipliers, are its."""
    from feather import design as d

    texts = [SOLVED.with_name(f"{SOLVED.stem}.{k}.json").read_text() for k in ("performance", "settings")]
    return d.load_params(SOLVED), json.loads(texts[0]), d.saved_settings(json.loads(texts[1]))


def built_settings():
    """What the design to build was analyzed with: the optimum's, but for what `optimize.MOVED` allows it."""
    from feather import design as d

    return d.saved_settings(json.loads((SOLVED.parent / "feather.settings.json").read_text()))


def compute(params: dict, perf: dict) -> dict:
    """How far the design and the optimum are from each limit (`held`), the tail's area that each limit asks at each V angle (`tail_map`), and the
    spiral over the wing's dihedral (`dihedral_line`). Some minutes, and 20 GB for the first."""
    solved, solved_perf, settings = optimum()
    return dict(built=held(params, perf, settings), optimum=held(solved, solved_perf, settings), tail=tail_map(solved, solved_perf), dihedral=dihedral_line(solved, solved_perf))


def held(params: dict, perf: dict, settings) -> dict:
    """Of each requirement of `feather.design._problem` under `settings`, at the design's own trims: how far inside it is, in its own unit, each of its
    parts; and the quantities that a performance file of a design that was only analyzed leaves out."""
    import aerosandbox.numpy as np
    from aerosandbox.optimization.opti import _get_sides  # What a requirement compares: AeroSandbox keeps it to itself

    from feather import design as d

    opti, _, outputs = d._problem(settings, params, free=True, guess=perf)
    spare = {}
    for name, requirement in outputs["_requirements"].items():
        _, smaller, larger = _get_sides(requirement)
        spare[name] = larger - smaller
    parts = {**spare, **{k: outputs[k] for k in ("glide_static_margins", "speed_margins", "rudder_pitches")}}
    values = np.array(opti.value(np.concatenate([np.ravel(v) for v in parts.values()]), opti.initial()), dtype=float)  # All at once: each costs the whole model
    ends = np.cumsum([np.size(v) for v in parts.values()])
    found = {k: values[end - np.size(v):end].tolist() for (k, v), end in zip(parts.items(), ends)}
    return dict(spare={k: found.pop(k) for k in spare}, **found, unknowns=int(opti.nx), constraints=int(opti.ng))


def _glides(params: dict, perf: dict, ratios) -> list:
    """(speed, alpha, elevator, airplane as it flies there without deflections, path angle) at the optimizer's glides of `ratios` times the least-sink speed."""
    import aerosandbox.numpy as np

    from feather import design as d

    design, structure = d.make_design(params), d.wing_structure_of(params)
    V = [perf["speed"], *perf["envelope_speeds"], *perf["polar_speeds"]]
    alphas, elevators, gammas = ([perf[k], *perf[f"envelope_{k}s"], *perf[f"polar_{k}s"]] for k in ("alpha", "elevator", "gamma"))
    out = []
    for ratio in ratios:
        i = int(np.argmin(np.abs(np.array(V) / perf["speed"] - ratio)))
        twist, camber = d.flight_shape(design, structure, V[i], alphas[i], 1.0)
        airplane = d.deformed_airplane(design, twist, np.array(perf["deflection"]), camber)
        out.append((V[i], alphas[i], elevators[i], airplane, gammas[i]))
    return out


def tail_map(params: dict, perf: dict, angles=(30, 32, 34, 36, 38, 40, 42, 46, 48, 50, 52, 54, 56, 58, 60), sizes=(0.65, 0.8, 0.9, 1.0, 1.1, 1.25, 1.5)) -> dict:
    """
    Of the optimum with another V-tail: `angles` [deg], `sizes` (its area over the design's, the same shape), and by angle and size (the design's own angle among them) the least
    `static_margin` of the three glides that hold it, the `roll_control` and the `boom_twist` [deg]. All else is held, the balance point and the
    wing's shape in flight too; the elevator trims each glide again. Each by the method of the requirement in `feather.design`.
    """
    import copy

    import aerosandbox as asb
    import aerosandbox.numpy as np

    from feather import design as d
    from feather import geometry as geo
    from feather import transition

    design, analysis = d.make_design(params), transition.wing_analysis(params, model_size="medium")
    cg, glides = list(design.mass_props_TOGW.xyz_cg), _glides(params, perf, (1.0, 1.1, 1.25))
    top = int(np.argmax(perf["envelope_speeds"]))

    def torque(tail):  # Full rudder at the top of the envelope, about the boom [N m]
        alone = asb.Airplane(wings=[tail], xyz_ref=[params["wing_chords"][0], 0, geo.boom_z(params)], s_ref=1, c_ref=1, b_ref=1).with_control_deflections(deflections_deg=dict(Rudder=20.0))
        return abs(float(analysis(airplane=alone, op_point=asb.OperatingPoint(velocity=perf["envelope_speeds"][top], alpha_deg=perf["envelope_alphas"][top])).run()["M_g"][0]))

    def margin(tail, V, alpha, elevator, airplane):
        airplane = copy.copy(airplane)
        airplane.wings, airplane.xyz_ref = [airplane.wings[0], tail], cg

        def run(elevator, step=0.0):
            turned = airplane.with_control_deflections(deflections_deg=dict(Elevator=elevator))
            turned.xyz_ref = cg
            aero = analysis(airplane=turned, op_point=asb.OperatingPoint(velocity=V, alpha_deg=alpha + step)).run()
            return float(aero["CL"]), float(aero["Cm"])

        at = [elevator, elevator + 1.0]
        Cm = [run(e)[1] for e in at]
        for _ in range(3):  # Secants to the trim
            if abs(Cm[1]) < 1e-5 or Cm[1] == Cm[0]:
                break
            at = [at[1], float(np.clip(at[1] - Cm[1] * (at[1] - at[0]) / (Cm[1] - Cm[0]), -25, 25))]
            Cm = [Cm[1], run(at[1])[1]]
        (CL0, Cm0), (CL1, Cm1) = (run(at[1], s) for s in (-1.0, 1.0))
        return -(Cm1 - Cm0) / (CL1 - CL0)

    area, base, asked = geo.vtail_panel_area(params) * 2, torque(design.vtail), perf["roll_control"] / np.sind(params["vtail_dihedral"]) ** 2
    angles = sorted([*angles, params["vtail_dihedral"]])
    out = dict(angles=list(angles), sizes=list(sizes), area=float(area), static_margin=[], roll_control=[], boom_twist=[])
    for angle in angles:
        rows = dict(static_margin=[], roll_control=[], boom_twist=[])
        for size in sizes:
            other = dict(params, vtail_dihedral=float(angle), vtail_chords=(np.array(params["vtail_chords"]) * size**0.5).tolist(), vtail_panel_span=params["vtail_panel_span"] * size**0.5)
            tail = geo.make_vtail(other)
            rows["static_margin"].append(min(margin(tail, *glide[:4]) for glide in glides))
            rows["roll_control"].append(float(asked * size * np.sind(angle) ** 2))  # Its arm and its aspect ratio are held
            rows["boom_twist"].append(float(perf["boom_twist"] * torque(tail) / base))
        for k, v in rows.items():
            out[k].append(v)
    return out


def dihedral_line(params: dict, perf: dict, angles=(0, 3, 6, 9, 12, 15, 18), ratios=(0.9, 1.0, 1.4, 2.0)) -> dict:
    """Of the optimum with another dihedral, all else and its trims held: the `spiral`'s eigenvalue [1/s] at each of `ratios` times the least-sink speed."""
    import aerosandbox as asb

    from feather import design as d
    from feather import transition

    analysis, out = transition.wing_analysis(params, model_size="medium"), dict(angles=[*angles, params["wing_dihedral"]], ratios=list(ratios), spiral=[])
    out["angles"].sort()
    mass = d.make_design(params).mass_props_TOGW
    for angle in out["angles"]:
        row = []
        for V, alpha, elevator, airplane, gamma in _glides(dict(params, wing_dihedral=float(angle)), perf, ratios):
            airplane = airplane.with_control_deflections(deflections_deg=dict(Elevator=elevator))
            airplane.xyz_ref = list(mass.xyz_cg)
            op_point = asb.OperatingPoint(velocity=V, alpha_deg=alpha)
            aero = analysis(airplane=airplane, op_point=op_point).run_with_stability_derivatives()
            row.append(float(d.modes_on_path(airplane, op_point, mass, aero, gamma)["spiral"]["eigenvalue_real"]))
        out["spiral"].append(row)
    return out


def data(params: dict, perf: dict, page: dict, saved: dict | None) -> dict:
    import numpy as np

    from feather import blades, constructions, structure
    from feather import design as d
    from feather import geometry as geo
    from feather import hardware as hw

    saved = saved or {}
    solved, solved_perf, settings = optimum()
    words, mass = short(params, perf), d.make_design(params).mass_props_TOGW
    kept = ("sink_rate", "turn_sink_rate", "x_cg", "static_margin", "roll_control", "turn_elevator", "turn_rudder", "objective_sink_rate", "glide_static_margins", "vtail_dihedral", "horizontal_tail_volume", "vertical_tail_volume")
    return dict(
        cards={group: [dict(id=k, title=words[k][0], value=words[k][1], sentence=words[k][2]) for k in cards] for group, cards in CARDS.items()},
        requirements=requirements(params, perf, saved.get("built")), objective=objective(perf), runs=RUNS,
        multipliers={k: v for k, v in solved_perf.items() if k.startswith("multiplier_")},
        solved={"mean_sink": (solved_perf["objective_sink_rate"] + solved_perf["turn_sink_rate"]) / 2, **{k: solved_perf[k] for k in kept if k in solved_perf}, **{k: solved[k] for k in ("x_nose", "x_tail", "vtail_dihedral", "vtail_incidence")}},
        forward=solved["x_nose"] - params["x_nose"], asked=dict(static_margin=settings.static_margin_min, turn_deflection=settings.turn_deflection_max),
        built=saved.get("built"), optimum=saved.get("optimum"), tail=saved.get("tail"), dihedral=saved.get("dihedral"), lines=_strip_lines(params, perf), boom_twist=_boom_twist(params, perf), pylon_tails=pylon_tails(params, perf),
        z_cg=float(mass.z_cg), motor_z=geo.motor_z(params), boom_z=geo.boom_z(params), tail_arm=_tail_arm(params, perf), fin_effectiveness=float(structure.fin_effectiveness(params)), nose_radii=_nose_radii(params),
        cell_per_100=hw.battery(dict(battery_capacity=360 + params["battery_capacity"]))["mass"] - hw.battery(params)["mass"],
        tail_lift=[_tail_lift(solved, solved_perf), _tail_lift(params, perf)], weight=perf["mass"] * hw.g,
        drag_areas=dict(small=1e4 * (float(d.exposed_drag_area(params)) + hw.pod_excrescence_drag_area + float(blades.folded_drag_area(params))), rigid_propeller=1e4 * hw.propeller_drag_area, folded=1e4 * float(blades.folded_drag_area(params))),
        films=[dict(t=t, mass=m, saved=(hw.mylar_films[constructions.settings_of(params).mylar] - m) * perf["mass_wing_covering"] / (hw.mylar_films[constructions.settings_of(params).mylar] + hw.mylar_adhesive_areal_density)) for t, m in hw.mylar_films.items()],
        tail_moment_of_twist=float(np.sin(np.radians(settings.boom_twist_max))), brace=dict(mass=hw.brace_density, alloy_strength=hw.brace_strength),
    )
