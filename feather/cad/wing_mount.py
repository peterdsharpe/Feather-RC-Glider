"""
How the wing is held on the boom, and where a hand holds the airplane.

The wings of `feather.constructions` (A, A', H, B', B) stand on a printed pylon (`pylon`), held down by two nylon screws from
above: M3 just ahead of the spar, M2 behind the leading edge. Both go through a printed block (`root_block`) that fills the
D-box across the root, glued to its sheets and to the front face of the dihedral brace, whose edges are glued to the spar caps:
what the airplane does to its wing goes into spar and D-box there, and nothing touches the film, the trailing edge or a rib's
tail. The heads are sunk in the block, flush with the top sheet; brass inserts in the pylon take the threads. The pylon's top is the
wing's own lower surface at its dihedral, wide under the spar, where it carries the wing's roll, and narrow ahead: a strut
rounded in front. Behind the spar it goes on as high as it is there, clear of the ribs, and tapers to an upright edge under the plane of symmetry (why: `feather.review.decisions.pylon_tails`). Its sleeve slides on the boom until the airplane balances (`slide_range`), then is
glued, in a ring at each end only, so that it can come off again (`glue_ring`). Two straight holes pass the tail's pushrods. A hand holds the airplane by the pylon
itself, thumb and finger on its flat sides under the spar (`hold`): until 2026-12-31 a fin under the sleeve was the grip.

What it holds, by which part, and what breaks first: `loads`, `margins`. The 2023 wing on its spar tube keeps its saddle (`tube_saddle`).

Units: mm, in geometry axes, as in `feather.cad.pod`; loads in N and N m.
"""

import aerosandbox.numpy as np
import cadquery as cq
import numpy as onp
from scipy.interpolate import PchipInterpolator

from feather import geometry as geo
from feather import hardware as hw
from feather.cad import pod
from feather.cad.parts import SolidPart
from feather.cad.pod import _box, _boom_bore, _rod, boom_radius, clearance, has_spar_tube, linkage_hole, wall
from feather.cad.tail import MM

### The 2023 saddle, for a wing with a spar tube [mm]
saddle_width = 20.0  # Across the side walls; 19.5 mm in 2023
saddle_wall = 1.2
saddle_x = (0.08, 0.75)  # Front and rear, over the root chord
peg_diameter = 3.0  # Rubber-band pegs
peg_overhang = 5.0  # Beyond each side wall
spar_socket_length = 15.0  # Along each spar, from the plane of symmetry
collar_length = 6.0  # Of each collar on the boom, at the ribs

### The screws [mm]: nylon (PA 66), slotted, countersunk (DIN 963), in brass heat-set inserts
# Each: diameter, stress area [mm^2] (ISO 898), head (across, high), insert (across, long), mass [kg] of an insert (judged)
insert_lengths = (4.0, 3.0, 2.0)  # As sold
screws = dict(front=dict(d=2.0, area=2.07, head=(3.8, 1.2), insert=(3.2, 3.0), insert_mass=0.10e-3),
              rear=dict(d=3.0, area=5.03, head=(5.5, 1.65), insert=(4.2, 4.0), insert_mass=0.22e-3))
screw_lengths = (8.0, 10.0, 12.0, 16.0, 20.0, 25.0)  # As sold
nylon_strength = 50e6  # In tension, moist [Pa] (judged: data sheets give 80 dry, 50-60 at 50% humidity)
nylon_shear_strength = 0.6 * nylon_strength  # (judged)
# In the insert, at least: 3 mm (judged), and so much that the screw breaks before its thread strips, 1.5 times over (judged), half of the cylinder at the thread's root holding
screw_engagement = {k: max(3.0, 1.5 * s["area"] * nylon_strength / (onp.pi * 0.8 * s["d"] * 0.5 * nylon_shear_strength)) for k, s in screws.items()}
nylon_density = 1140.0  # [kg/m^3]
insert_grip = 0.5 * hw.lw_asa_strength  # An insert's hold on the foamed plastic round it, in shear [Pa] (judged: half its tension)

### The wing's block [mm]
block_glue = 0.05  # Between it and the sheets, the brace and the leading-edge strip, all round (judged, as the brace's)
block_half = (4.6, 8.0)  # Its half widths, round the front screw and at the spar (judged: a wall round the front head; the roll's arm)
block_behind = 5.0  # From the rear screw's axis to the spar caps' front edge (judged: its head clear of the film's glued edge)
block_ahead = 5.5  # Of the rear screw's axis, solid (judged)
block_flange = 1.0  # Of the flanges between its two solid ends, on the top and the bottom sheet (judged)
carbon_room = (1.6, 0.2)  # At its rear edge, long and deep, for the root ribs' carbon strips over the spar caps (judged)
front_screw_x = hw.wing_mount_front_screw  # Over the root chord

### The pylon [mm]
pylon_front = geo.wing_mount_front  # Of the root chord: its nose behind the wing's (judged)
pylon_tail = hw.wing_pylon_tail * MM  # Behind the spar
pylon_wall = 0.8  # Two extrusion lines (judged)
tail_edge = 2 * hw.print_wall_min * MM  # Of its rear edge: its two sides' outer lines, side by side (one line each from the flats on would save 0.13 g, 0.1 mm/s of sink, and dent)
seat = 1.0  # Of its top, under the wing (judged)
insert_wall = 1.8  # Of the post round each insert, from the seat down to the sleeve (judged)
post_floor = 1.8  # Under each insert; below it a tall pylon is hollow there too (judged)
passage_y = 3.0  # Of the pushrods' passages, either side of the plane of symmetry (judged: clear of the front insert)
on_sleeve = (1.0, 1.6)  # Over the boom's axis, between which the sides, upright above, come in to the sleeve (judged: where its own side leans)
glue_ring = 5.0  # Of the epoxy round the boom, along it, at each end of the sleeve, and none between: warmed, or cut round, it lets go (judged; `margins`)
pylon_slide = geo.wing_mount_slide * MM  # On the boom, either way, before it is glued, to set the CG (judged; `slide_range`)

### Where thumb and finger hold it [mm]
# The pylon's sides stand upright there, a wall outside the pushrods' passages (`half`), from `low` under the boom's axis to where they flare, `flare` high, to
# the seat: straight sides do not squeeze out of the fingers, and the flare rests on them. A web from wall to wall takes the pinch, over the passages, between
# `ahead` of the rear screw's axis and `behind` it, and in a tall pylon one or more over it, so that no side stands higher than `panel` between two; a ridge at each end of it says where, to the eye and the finger (all judged)
hold = dict(half=passage_y + linkage_hole / 2 + pylon_wall, low=2.2, flare=4.5, ahead=10.0, behind=20.0, ridge=0.4, panel=6.0)
pinch_force = 10.0  # [N] (judged: a firm one; a launch by hand pushes with 3 to 5, an audit, 2026-12-30)
pinch_pad = (10.0, 12.0)  # Of a fingertip on the side, twice its mean pressure in its middle (judged)

### What the mount is sized for, besides flight (judged)
handling_force = 1.0  # On a wing's tip, the airplane held by its mount [N]
tip_strike = dict(speed=3.0, stop=0.03)  # A tip that touches first and is stopped within so far [m/s, m]
nose_strike = dict(speed=5.0, stop=0.01)  # A nose-first arrival, stopped by the pod's crush [m/s, m]


def layout(params: dict) -> dict:
    """Where the mount's parts are [mm]: x_front and x_rear of the screws, x_spar (the spar caps' middle in the plane of symmetry), cap
    (their width), x_nose, x_aft (where the wing's seat ends) and x_tail of the pylon, r_out of its sleeve, z_line of the passages'
    axes, hold (x0, x1, z0, z1: the flat that the fingers have on each side) and the z_web of the webs between them, over the passages and higher, z_tail of the top behind the seat, z_insert of each insert's top, insert, the longest of each screw's that stays clear of the boom, and of each screw its head's top, its length and the length as sold: z_head, length, sold."""
    from feather.cad import builtup

    root, brace = builtup.station(params, 0.0), builtup._brace(params)
    c, z_boom = root.c, geo.boom_z(params) * MM
    x_spar = root.x_spar + brace["slope"] * brace["y0"]  # Where the dihedral puts the plane of symmetry
    x = dict(front=front_screw_x * c, rear=x_spar - root.cap_width / 2 - block_behind)
    x_nose = max(pylon_front * c, pod.shell_end(params) + 1.0)
    r_out = boom_radius(params, x_nose) + clearance + wall
    x_tail = x_spar + pylon_tail
    out = dict(x_front=x["front"], x_rear=x["rear"], x_spar=x_spar, cap=root.cap_width, x_nose=x_nose, x_aft=x_spar + root.cap_width / 2 + 0.5,
               x_tail=x_tail, r_out=r_out, z_line=z_boom + float(onp.sqrt((r_out + linkage_hole / 2 + 0.1) ** 2 - passage_y**2)),
               z_head={}, z_seat={}, z_insert={}, insert={}, sold={}, length={})
    for k, s in screws.items():
        top, low = (float(root.to_half(onp.array([[x[k] - root.x_spar + root.xs, f(0.0, x[k] - root.x_spar + root.xs)]]))[0, 1])
                    for f in (root.z_upper, root.z_lower))
        out["z_head"][k], out["z_seat"][k] = top, low
        across = x[k] - root.x_spar + root.xs + s["insert"][0] * onp.linspace(-0.5, 0.5, 9)  # Flat, and nowhere above the seat, which slopes
        out["z_insert"][k] = float(root.to_half(onp.stack([across, root.z_lower(0.0, across)], 1))[:, 1].min())
        out["sold"][k] = next((n for n in screw_lengths if n >= top - low + screw_engagement[k]), screw_lengths[-1])
        out["length"][k] = min(out["sold"][k], float(onp.floor(2 * (top - z_boom - r_out))) / 2)  # Cut short of the sleeve, where the next length sold would reach the boom
        room = out["z_insert"][k] - z_boom - boom_radius(params, x[k]) - clearance
        out["insert"][k] = next((n for n in insert_lengths if n <= min(s["insert"][1], room)), insert_lengths[-1])
    out["hold"] = (x["rear"] - hold["ahead"], x["rear"] + hold["behind"], z_boom - hold["low"], max(out["z_seat"].values()) + 2.0 - hold["flare"])
    x = onp.linspace(out["x_aft"], x_tail, 20) - root.x_spar + root.xs  # From the seat's end on no higher than the root ribs come down, in the plane of symmetry
    out["z_tail"] = float(root.to_half(onp.stack([x, root.z_lower(0.0, x)], 1))[:, 1].min()) / float(onp.cos(onp.radians(params["wing_dihedral"])))
    web, roof = out["z_line"] + linkage_hole / 2 + pylon_wall, min(out["z_seat"]["rear"] - seat, out["z_tail"] - pylon_wall) + pylon_wall / 2
    out["z_web"] = onp.linspace(web, roof, 1 + max(int(onp.ceil((roof - web) / (hold["panel"] + pylon_wall))), 1))[:-1].tolist()
    return out


def tail_height(params: dict) -> tuple:
    """(x, how high) [mm]: where the root's lower side, behind the mount, comes lowest, and there over the boom's skin, in the plane of symmetry: a check with a ruler that the wing stands at its angle on the boom."""
    from feather.cad import builtup

    root = builtup.station(params, 0.0)
    x, z = root.to_half(root.outer_lower[root.outer_lower[:, 0] > root.x_cap_aft]).T
    k = int(onp.argmin(z))
    return float(x[k]), float(z[k] / onp.cos(onp.radians(params["wing_dihedral"]))) - geo.boom_z(params) * MM - boom_radius(params, x[k])


def cut_text(m: dict, which: str) -> str:
    """What to cut a screw to, if it is not used as sold (`layout`'s `m`)."""
    return f", cut to {m['length'][which]:g}" if m["length"][which] < m["sold"][which] else ""


def slide_range(params: dict) -> tuple:
    """How far [mm] the pylon can slide on the boom, forward and aft of its designed place, before it is glued: forward to
    1 mm behind the shell's end."""
    ahead = layout(params)["x_nose"] - pod.shell_end(params) - 1.0
    return float(min(pylon_slide, max(ahead, 0.0))), pylon_slide


##### Loads


def loads(params: dict, dive_speed: float = 10.0) -> dict:
    """
    What the wing and the rest of the airplane do to each other through the mount, each at the most it must hold:
    - 'lift' [N]: the rest hangs from the wing at the ultimate load factor, at x_rest [mm];
    - 'pitch' [N m]: the tail at its stall at `dive_speed` [m/s], times the ultimate factor (as `structure.vtail_adapter_margins`), about the
      rear screw, either way: more than the wing can hold off, as it has no other moment of its own but its section's;
    - 'roll' [N m]: a tip pushed up or down, the airplane held: the spar's ultimate moment at the root, on one side, for more breaks the wing;
    - 'yaw' [N m]: a tip pushed fore or aft with `handling_force`, or caught in a landing (`tip_strike`): the airplane turns about that tip, which
      stops 1 / (1 / m + b^2 / 4 I) of it, and the mount turns the fuselage along with it;
    - 'nose' [N]: the wing goes on forward as the pod stops (`nose_strike`).
    """
    from feather import constructions, mass, structure
    from feather.cad import builtup

    props = mass.make_mass_props(params, geo.make_airplane(params), constructions.wing_structure(params))
    whole = mass.total(props)
    wing = mass.total({k: v for k, v in props.items() if k.startswith("wing_")})
    rest = mass.total({k: v for k, v in props.items() if not k.startswith("wing_")})
    half = params["span"] / 2
    q = 0.5 * structure.RHO * dive_speed**2
    tail = 2 * hw.ultimate_factor * q * hw.vtail_lift_coefficient_max * float(geo.vtail_panel_area(params) * np.cosd(params["vtail_dihedral"]))
    caught = float(1 / (1 / whole.mass + half**2 / whole.Izz)) * tip_strike["speed"] ** 2 / (2 * tip_strike["stop"])  # [N]
    turned = caught * half / float(whole.Izz) * float(rest.Izz)
    return dict(
        lift=structure.N_ULTIMATE * float(rest.mass) * hw.g, x_rest=float(rest.x_cg) * MM,
        pitch=float(tail) * (params["x_tail"] - layout(params)["x_rear"] / MM),
        roll=builtup._brace(params)["moment"], yaw=max(handling_force * half, turned), caught=caught, turned=turned,
        nose=float(wing.mass) * nose_strike["speed"] ** 2 / (2 * nose_strike["stop"]), wing=float(wing.mass),
    )


def twist_strength(params: dict, sleeve: float = wall) -> tuple:
    """The moment about the boom [N mm] that the pylon takes to its front ring of glue, and to its rear one, its sleeve `sleeve` [mm] thick between them: as tubes of thin walls (Bredt) at
    the shear strength, half the tensile, at the least section of each way: round the whole, and, with what the sides have left, round the strut's hollow over the sleeve."""
    s, half, z_boom, out = layout(params), half_width(params), geo.boom_z(params) * MM, []
    r, t = s["r_out"] - wall / 2, min(sleeve, pylon_wall)
    for x0, x1 in ((s["x_front"] + screws["front"]["insert"][0] / 2 + insert_wall, s["hold"][0]), (s["hold"][1], s["x_tail"] - glue_ring)):
        flows = []
        for x in onp.linspace(x0, x1, 15):
            z = onp.linspace(z_boom, s["z_tail"] if x > s["x_aft"] else float(seat_height(params, x)), 30) - pylon_wall / 2
            whole = 2 * onp.trapezoid(half(x, z) - pylon_wall / 2, z) + onp.pi / 2 * r**2
            flows.append(t * whole + min(pylon_wall - t, sleeve) * (whole - onp.pi * r**2))
        out.append(float(2 * min(flows) * 0.5 * hw.lw_asa_strength * 1e-6))
    return tuple(out)


def margins(params: dict, dive_speed: float = 10.0) -> list:
    """
    [dict(case, load, part, stress [N or Pa, as strength], strength, margin)], the least of each case first: strength over load, `builtup.FITTING_FACTOR` on every load.
    The wing turns about the edge of its seat: rolling, about a strip along the pylon's side under the spar, pressed at the foamed plastic's
    strength; pitching, about the seat's front or rear end.
    """
    from feather.cad import builtup

    f, s, q = builtup.FITTING_FACTOR, layout(params), loads(params, dive_speed)
    holds = {k: dict(tension=v["area"] * 1e-6 * nylon_strength, shear=v["area"] * 1e-6 * nylon_shear_strength,
                     insert=onp.pi * v["insert"][0] * s["insert"][k] * 1e-6 * insert_grip) for k, v in screws.items()}
    base = s["x_rear"] - s["x_front"]
    under = s["x_aft"] - (s["x_rear"] - block_ahead)  # Of the seat, that the block and the spar press on
    crush = hw.lw_asa_strength  # The pylon's; the block's LW-PLA holds more
    # Roll: the rear screw's pull R and the strip w wide on the edge, R = crush w under, M = R (half - w / 2)
    a, m = crush * under * 1e-6, f * q["roll"] * 1e3
    w = block_half[1] - float(onp.sqrt(max(block_half[1] ** 2 - 2 * m / a, 0.0)))
    roll = m / (block_half[1] - w / 2)
    lean = f * q["lift"] * (q["x_rest"] - s["x_nose"]) / (s["x_rear"] - s["x_nose"])
    pitch = {"rear": f * q["pitch"] * 1e3 / (s["x_rear"] - s["x_nose"] - 2.0), "front": f * q["pitch"] * 1e3 / (s["x_aft"] - s["x_front"] - 2.0)}
    yaw, nose = f * q["yaw"] * 1e3 / base, f * q["nose"]
    neck = (s["x_tail"] - s["x_nose"]) * pylon_wall  # Of the pylon's two side walls that carry the roll down to the sleeve (half their length) [mm^2]
    brace = builtup._brace(params)
    tongue = 2 * block_half[1] * brace["height"]  # Of the block's glue on the brace [mm^2]
    glued = 2 * (2 * block_half[1] * block_ahead + block_half[0] * 2 * (s["x_rear"] - block_ahead - s["x_front"] + block_half[0]))  # On both sheets [mm^2]
    # The pinch: the side wall between the sleeve and the web, or from web to web or roof, held at both, under a fingertip's middle
    levels = [geo.boom_z(params) * MM + pylon_wall / 2, *s["z_web"], min(s["z_seat"]["rear"] - seat, s["z_tail"] - pylon_wall) + pylon_wall / 2]
    bent = 2 * pinch_force / (pinch_pad[0] * pinch_pad[1]) * (max(onp.diff(levels)) - pylon_wall) ** 2 / 2 / pylon_wall**2 * 1e6  # [Pa]
    r = s["r_out"] - wall
    rings = 2 * onp.pi * r * 2 * glue_ring  # Of its glue on the boom [mm^2]
    rows = [
        ("lift", lean, "rear screw, pulled", holds["rear"]["tension"]),
        ("tail's load, nose up", pitch["front"], "front screw, pulled", holds["front"]["tension"]),
        ("tail's load, nose up", pitch["front"], "front insert", holds["front"]["insert"]),
        ("tail's load, nose down", pitch["rear"], "rear screw, pulled", holds["rear"]["tension"]),
        ("tip pushed up or down", roll, "rear screw, pulled", holds["rear"]["tension"]),
        ("tip pushed up or down", roll, "rear insert", holds["rear"]["insert"]),
        ("tip pushed up or down", roll, "block's glue on the brace", tongue * 1e-6 * 0.5 * hw.lw_pla_strength),
        ("tip pushed up or down", f * q["roll"] / (2 * (s["r_out"] - 0.5 * wall) * 1e-3), "pylon's side walls", neck / 2 * 1e-6 * hw.lw_asa_strength),
        ("tip pushed up or down", f * q["roll"] * 1e3, "sleeve's two glue rings [N mm]", rings * r * 1e-6 * 0.5 * hw.lw_asa_strength),
        ("tip pushed up or down", f * q["roll"] * 1e3, "pylon, twisted to its rings [N mm]", sum(twist_strength(params))),
        ("tip caught or pushed back", yaw, "front screw, sheared", holds["front"]["shear"]),
        ("tip caught or pushed back", yaw, "block's glue on the sheets, front", 2 * (2 * block_half[0]) ** 2 * 1e-6 * hw.balsa_shear_strength),
        ("nose first", nose, "both screws, sheared", holds["front"]["shear"] + holds["rear"]["shear"]),
        ("nose first", nose, "sleeve's two glue rings", rings * 1e-6 * 0.5 * hw.lw_asa_strength),
        ("nose first", nose, "block's glue on the sheets", glued * 1e-6 * hw.balsa_rolling_shear_strength),
        ("proof load from the rear hole", f * builtup.proof_load(params)["mass"] * hw.g, "block's glue on the brace", tongue * 1e-6 * 0.5 * hw.lw_pla_strength),
        ("held by thumb and finger", f * pinch_force, "pylon's side wall, bent", pinch_force * hw.lw_asa_strength / bent),
    ]
    out = [dict(case=c, load=float(l), part=p, strength=float(h), margin=float(h / l)) for c, l, p, h in rows]
    order = {c: min(r["margin"] for r in out if r["case"] == c) for c in {r["case"] for r in out}}
    return sorted(out, key=lambda r: (order[r["case"]], r["case"], r["margin"]))


##### The wing's side


def _to_air(params, points):
    """Points of the right half's frame in the airplane's [mm]."""
    g, p = onp.radians(params["wing_dihedral"]), onp.asarray(points, dtype=float)
    return onp.stack([p[..., 0], p[..., 1] * onp.cos(g) - p[..., 2] * onp.sin(g), p[..., 1] * onp.sin(g) + p[..., 2] * onp.cos(g)], axis=-1)


def _loft(params, half, section):
    """The solid across the root between the outlines `section(station)`, each a list of lines (`_wire`) of points (N, 2) in its station's chord frame, in the plane of symmetry and
    `half` [mm] along each half of the wing."""
    from feather.cad import builtup

    ends = [_wire([_to_air(params, st.to_3d(line, canted=i == 0)) for line in section(st)]) for i, st in enumerate(builtup.station(params, y) for y in (0.0, half))]
    right = cq.Solid.makeLoft(ends, True)
    return cq.Workplane().add(right).union(cq.Workplane().add(right.mirror("XZ")))


def root_block(params: dict) -> cq.Workplane:
    """
    The block in the D-box across the root [mm], in LW-PLA, in one piece, in place of the root ribs' noses: solid round each screw, two flanges on
    the sheets between; its outside the sheets' inside less `block_glue`; behind, it reaches between the spar caps to the front face
    of the brace, to which it is glued before either goes into the wing. The screws' holes are drilled through the sheets from its own.
    """
    from feather.cad import builtup

    s, brace, root = layout(params), builtup._brace(params), builtup.station(params, 0.0)
    built_up = root.kind in ("A", "A'")
    ends = [builtup.station(params, y) for y in (0.0, block_half[0])]  # Behind the leading-edge strip at both ends of its sweep, from the spar
    x_seat = s["x_spar"] + max(float(st.le_square()[1] - st.xs) for st in ends) + 0.5 if built_up else s["x_front"] - block_half[0]
    at = lambda x: x - s["x_spar"]  # From the spar caps' middle, which the block follows  # noqa: E731

    def profile(x0, x1, inset=0.0):
        def section(st):
            return closed(chain(st, [(st.xs + at(x), inset) for x in onp.linspace(x0, x1, 40)]), 40)
        return section

    def closed(outline, n):
        """The outline's lines: its first and last `n` points smooth, the lower and the upper side, and straight edges between."""
        return [outline[:n], *(outline[k:k + 2] for k in range(n - 1, len(outline) - n)), outline[-n:], outline[[-1, 0]]]

    def chain(st, ends):
        """Of (x, inset) from ahead to behind: the outline `inset` inside the block's room between the sheets."""
        up, lo = ([(x, onp.interp(x, *st.inset(st.t_skin + block_glue + inset)[k].T)) for x, inset in ends] for k in (0, 1))
        return onp.array(lo + up[::-1])

    # Behind, it ends on the brace's front face
    lean = onp.arctan(brace["lean"])
    face = onp.array([brace["x"] - brace["forward"] * brace["y0"], 0.0, 0.0])
    z_mid = float(root.to_half(onp.array([root.xs, (root.stack_inner(True, root.xs) + root.stack_inner(False, root.xs)) / 2]))[1]) / onp.cos(onp.radians(params["wing_dihedral"]))
    aft, up = onp.array([onp.cos(lean), 0, onp.sin(lean)]), onp.array([-onp.sin(lean), 0, onp.cos(lean)])
    p = face + [0, 0, z_mid] - aft * (brace["thickness"] / 2 + block_glue)
    x_f, x_r, x_cap = s["x_front"], s["x_rear"], s["x_spar"] - s["cap"] / 2 - block_glue
    front, solid = block_half

    def whole(st):
        """The block's outline from its front to the brace: its rear edge lower for the carbon strips, and, if the brace stands back between the caps, a tongue to it."""
        x_step = x_cap - carbon_room[0]
        body = chain(st, [(st.xs + at(x), 0.0) for x in onp.linspace(x_seat, x_step, 60)] + [(st.xs + at(x), carbon_room[1]) for x in (x_step, x_cap)])
        if p[0] - x_cap < 0.5:  # Too short a one to print: glue
            return closed(body, 60)
        x = st.xs + onp.array([at(x_cap), s["cap"] / 2])
        low, up = st.stack_inner(False, x) + 2 * block_glue, st.stack_inner(True, x) - 2 * block_glue
        half = len(body) // 2
        return closed(onp.vstack([body[:half], onp.stack([x, low], 1), onp.stack([x, up], 1)[::-1], body[half:]]), 60)

    body = _loft(params, solid, whole)  # In one piece, so that no two of its faces nearly coincide
    c, n = (onp.array([onp.cos(a), onp.sin(a)]) for a in onp.radians([params["wing_dihedral"], params["wing_dihedral"] + 90]))  # Along a half, and its normal
    beside = cq.Workplane("YZ", origin=(x_seat - 5, 0, 0)).polyline([tuple(front * c + a * c + b * n) for a, b in ((0, -30), (30, -30), (30, 40), (0, 40))]).close().extrude(x_r - block_ahead - x_seat + 5)
    body = body.cut(beside).cut(beside.mirror("XZ"))  # Narrow ahead of the rear screw
    windows = [(x_f + front, x_r - block_ahead)] + ([(x_seat + 1.5, x_f - front)] if x_f - front > x_seat + 4 else [])
    for a, b in windows:
        body = body.cut(_loft(params, front + 5, profile(a, b, block_flange)))
    behind = cq.Workplane("XZ", origin=(0, 50, 0)).polyline([tuple((p + a * up + b * aft)[[0, 2]]) for a, b in ((-60, 0), (-60, 60), (60, 60), (60, 0))]).close().extrude(100)
    body = body.cut(behind)
    for k, screw in screws.items():
        x, r, (d_head, k_head) = s[f"x_{k}"], screw["d"] / 2 + 0.05, screw["head"]
        body = body.cut(cq.Workplane("XY", origin=(x, 0, -50)).circle(r).extrude(100))
        body = body.cut(cq.Workplane().add(cq.Solid.makeCone(r, d_head / 2 + 0.1 + 3.0, d_head / 2 + 0.1 + 3.0 - r, cq.Vector(x, 0, s["z_head"][k] - d_head / 2 - 0.1 + r))))
    return cq.Workplane().add(max(body.solids().vals(), key=lambda q: q.Volume()))


##### The boom's side


def _wire(lines) -> cq.Wire:
    """A closed wire of `lines` [(N, 3) points, mm], each on from the last: a smooth curve through five points or more, straight edges through fewer."""
    edges = []
    for points in lines:
        points = [cq.Vector(*map(float, p)) for p in points]
        edges += [cq.Edge.makeSpline(points)] if len(points) > 4 else [cq.Edge.makeLine(a, b) for a, b in zip(points, points[1:])]
    return cq.Wire.assembleEdges(edges)


def _wing_lower_cutter(params: dict, side: int) -> cq.Workplane:
    """
    Everything above the lower surface of one half of the wing, from the root to its next cross-section
    [mm]: a ruled loft, as AeroSandbox lofts the wing, of the cross-sections' lower surfaces, each closed
    far above, in the planes in which AeroSandbox draws them (normal to the half's span); inboard, run on to the plane of symmetry and cut there, so that both halves' meet.
    """
    wing = geo.make_wing(params)
    _, xgs, zgs = geo.xsec_frames(wing)
    outlines = []
    for i in (0, 1):
        xsec = wing.xsecs[i]
        lower = xsec.airfoil.to_airfoil().lower_coordinates()  # The station's airfoil (`geometry.wing_airfoil_at`)
        lower = lower[np.argsort(lower[:, 0])]
        xg, zg = xgs[i], zgs[i]
        c = float(xsec.chord) * MM
        local = [(-5.0, lower[0, 1] * c), *((x * c, z * c) for x, z in lower), (c + 5, lower[-1, 1] * c), (c + 5, 60.0), (-5.0, 60.0)]
        origin = np.array(xsec.xyz_le, dtype=float) * MM
        outlines.append(np.array([origin + u * np.array(xg) + w * np.array(zg) for u, w in local]))
    outlines[0] = outlines[0] + (outlines[0] - outlines[1]) * 20.0 / (outlines[1][0, 1] - outlines[0][0, 1])
    wires = [_wire([p[:2], p[1:-3], p[-4:], p[[-1, 0]]]) for p in outlines]
    cutter = cq.Workplane().add(cq.Solid.makeLoft(wires, ruled=True))
    cutter = cutter.intersect(_box(-50, 2000, 0, 2000, -200, 500))
    return cutter.mirror("XZ") if side < 0 else cutter


def _plan(params) -> tuple:
    """(x, half width of the pylon at the seat's height, and below its flare) [mm]: rounded in front, widest under the spar, tapering behind."""
    s = layout(params)
    a, b, x_s, e = s["x_nose"], s["x_front"], s["x_spar"], s["x_tail"]
    front, half = block_half
    knots = onp.array([[0.0, 0.0], [0.06, 0.45], [0.25, 0.8], [1.0, 1.0]]) * [b - a, front]
    x = [*(a + knots[:, 0]), s["x_rear"] - block_ahead, x_s, x_s + 0.3 * (e - x_s), e]
    y = [*knots[:, 1], 0.95 * half, half, 0.78 * half, tail_edge / 2]
    curve = PchipInterpolator(x, y)
    X = onp.unique(onp.r_[a + (b - a) * onp.linspace(0, 1, 14) ** 2, onp.linspace(b, e, 60), curve.solve(hold["half"], extrapolate=False)].round(6))  # And where the flats begin and end
    top = curve(X)
    return X, top, onp.minimum(top, hold["half"])


def half_width(params: dict):
    """f(x, z) [mm]: half the pylon's width over the sleeve: upright up to its flare, then out to the seat's."""
    X, top, low = _plan(params)
    z0, z1 = layout(params)["hold"][3], _flare_top(params)
    return lambda x, z: onp.interp(x, X, low) + onp.interp(x, X, top - low) * onp.clip((onp.asarray(z) - z0) / (z1 - z0), 0, 1)


def _flare_top(params) -> float:
    """z [mm] where the pylon's plan has its full width: clear of its rear edge's upper end."""
    s = layout(params)
    return min(max(s["z_seat"].values()) + 2.0, s["z_tail"] - 0.5)


def seat_height(params: dict, x):
    """z [mm] of the wing's lower surface at x, in the plane of symmetry."""
    from feather.cad import builtup

    root = builtup.station(params, 0.0)
    a = onp.asarray(x, dtype=float) - layout(params)["x_spar"] + root.xs
    return root.to_half(onp.stack([a, root.z_lower(0.0, a)], axis=-1))[..., 1] / onp.cos(onp.radians(params["wing_dihedral"]))


def pylon(params: dict) -> cq.Workplane:
    """
    The pylon [mm], in LW-ASA: a hollow strut with walls of `pylon_wall`, a post round each insert, its top (`seat` thick) the wing's lower
    surface from its nose to just behind the spar, and level from there to its upright rear edge, under the root ribs; the sleeve on the boom; the passages; the webs between the fingers (`hold`).
    It prints standing on its nose, without supports.
    """
    s, z_boom = layout(params), geo.boom_z(params) * MM
    X, top, low = _plan(params)
    wide = X[top > hold["half"] - 1e-6]
    bends = onp.array([wide[0], wide[-1]])  # Where the sides come to the fingers' flats
    wing = [_wing_lower_cutter(params, side) for side in (1, -1)]
    high = z_boom + 40.0
    rise = onp.tan(onp.radians(params["wing_dihedral"]))
    z_seat = _flare_top(params)

    def strut(inset, x0, x1, dz, flared=1):
        """The strut between x0 and x1, less `inset` across its sides, its top dz below the wing; upright all the way if not `flared`."""
        ends = onp.unique(onp.r_[x0, bends[(bends > x0 + 0.5) & (bends < x1 - 0.5)], x1])
        x = [onp.r_[a, X[(X > a + 0.2) & (X < b - 0.2)], b] for a, b in zip(ends, ends[1:])]
        steep = onp.gradient(top, X) ** 2
        wires = []
        foot = [(z_boom + on_sleeve[1] + pylon_wall / 2, 0)] if inset else [(z_boom + on_sleeve[0], 0), (z_boom + on_sleeve[1], 0)]  # Inside, no lower than leaves the sides their wall where they come in
        for z, f in (*foot, (s["hold"][3], 0), (z_seat, 1), (high, 1)):  # Off the sleeve, upright to the flare, and past the seat
            sides = []
            for part in x:
                w = onp.interp(part, X, low + (top - low) * f * flared)
                w = w if z != z_boom + on_sleeve[0] else onp.minimum(w, s["r_out"] - 0.5)  # Into it
                flare = f * flared * onp.interp(part, X, top - low) / (z_seat - s["hold"][3])
                sides.append(onp.stack([part, onp.maximum(w - inset * onp.sqrt(1 + onp.interp(part, X, steep) + flare**2), 0.15), onp.full(len(part), z)], 1))
            back = [q[::-1] * [1, -1, 1] for q in sides[::-1]]
            wires.append(_wire([*sides, [sides[-1][-1], back[0][0]], *back, [back[-1][-1], sides[0][0]]]))
        out = cq.Workplane().add(cq.Solid.makeLoft(wires, True))
        z = s["z_tail"]  # Behind the seat, level along the boom, and as the halves' dihedral across it
        behind = cq.Workplane("YZ", origin=(s["x_aft"], 0, 0)).polyline([(0, z), (30, z + 30 * rise), (30, high + 30), (-30, high + 30), (-30, z + 30 * rise)]).close().extrude(60)
        for cutter in (*wing, behind):
            out = out.cut(cutter.translate((0, 0, -dz * onp.hypot(1, rise))))
        return out

    sleeve = _rod(s["x_nose"], s["x_tail"], 0, z_boom, s["r_out"])
    body = strut(0.0, s["x_nose"], s["x_tail"], 0.0)
    (x0, x1, z0, z1), x2 = s["hold"], float(onp.interp(-pylon_wall - tail_edge / 2, -top[X > s["x_spar"]], X[X > s["x_spar"]]))  # Up to where the sides meet
    after, before = (s[f"x_{k}"] + sign * (screws[k]["insert"][0] / 2 + insert_wall) for k, sign in (("front", 1), ("rear", -1)))  # The posts round the inserts
    pressed = s["x_rear"] - block_ahead  # The flare is solid where the wing's roll presses on it
    web = cq.Workplane().newObject([cq.Compound.makeCompound([_box(x0, x1, -20, 20, z - pylon_wall / 2, z + pylon_wall / 2).val() for z in s["z_web"]])])
    floor = {k: z if (z := s["z_insert"][k] - s["insert"][k] - post_floor) - z_boom - s["r_out"] > 3.0 else -high for k in screws}  # Of each post; a low pylon's stand on the sleeve (judged: under 3 mm, a hollow is not worth its walls)
    nose = s["x_nose"] + 1.5 * pylon_wall if floor["front"] > z_boom else after
    for (*room, post), k in zip(((pylon_wall, nose, pressed, seat, 1, after), (pylon_wall, pressed, s["x_aft"], seat, 0, 2 * s["x_rear"] - before), (pylon_wall, s["x_aft"], x2, pylon_wall, 1, 0)), ("front", "rear", None)):
        hollow = strut(*room).cut(sleeve).cut(web)  # Nothing presses on its top behind the seat
        body = body.cut(hollow if k is None or post == room[1] else hollow.cut(_box(s["x_nose"] - 1 if k == "front" else before, post, -20, 20, floor[k], high)))
    body = body.union(sleeve)
    z2 = z_boom - s["r_out"] + 0.3  # Between the fingers the flat goes on round the sleeve
    corner = [(z_boom + on_sleeve[1], hold["half"]), (z0, hold["half"]), (z2, hold["half"] - z0 + z2)]
    around = cq.Workplane("YZ", origin=(x0, 0, 0)).polyline([(y, z) for z, y in corner] + [(-y, z) for z, y in corner[::-1]]).close().extrude(x1 - x0)
    body = body.union(around)
    for x in (x0, x1):
        w = float(onp.interp(x, X, low)) + hold["ridge"]
        body = body.union(_box(x - pylon_wall / 2, x + pylon_wall / 2, -w, w, z0, z1).cut(_box(x - 1, x + 1, 0.6 - w, w - 0.6, z0 - 1, z1 + 1)))
    for k, screw in screws.items():
        r, n = screw["insert"][0] / 2, s["insert"][k]
        body = body.cut(cq.Workplane("XY", origin=(s[f"x_{k}"], 0, s["z_insert"][k] - n)).circle(r).extrude(n + 20))
        tip = s["z_head"][k] - s["length"][k] - 0.5
        body = body.cut(cq.Workplane("XY", origin=(s[f"x_{k}"], 0, tip)).circle(screw["d"] / 2 + 0.1).extrude(60))
    for y in (passage_y, -passage_y):
        passage = _rod(s["x_nose"] - 1, s["x_tail"] + 1, y, s["z_line"], linkage_hole / 2)
        body = body.cut(passage.rotate((0, y, s["z_line"]), (1, y, s["z_line"]), 90))  # Its seam away from the walls
    return cq.Workplane().add(max(body.cut(_boom_bore(params, s["x_nose"], s["x_tail"])).solids().vals(), key=lambda q: q.Volume()))


def screw_shape(params: dict, which: str) -> cq.Shape:
    """A nylon screw [mm] in its place."""
    s, screw = layout(params), screws[which]
    x, z, n, (d, _) = s[f"x_{which}"], s["z_head"][which], s["length"][which], screw["head"]
    r = screw["d"] / 2
    shank = cq.Solid.makeCylinder(r, n - 0.1, cq.Vector(x, 0, z - n), cq.Vector(0, 0, 1))
    return shank.fuse(cq.Solid.makeCone(r, d / 2, d / 2 - r, cq.Vector(x, 0, z - (d / 2 - r))))


def insert_shape(params: dict, which: str) -> cq.Shape:
    """A brass insert [mm] in its place, its top flush with the lowest of the seat round it."""
    s, screw = layout(params), screws[which]
    d, n = screw["insert"][0], s["insert"][which]
    x, z = s[f"x_{which}"], s["z_insert"][which]
    return cq.Solid.makeCylinder(d / 2, n, cq.Vector(x, 0, z - n)).cut(cq.Solid.makeCylinder(screw["d"] / 2, n, cq.Vector(x, 0, z - n)))


def mount(params: dict) -> cq.Workplane:
    """The wing mount's printed part on the boom [mm]: the `pylon`, or, for a wing with a spar tube, the 2023 `tube_saddle`."""
    return tube_saddle(params) if has_spar_tube(params) else pylon(params)


def parts(params: dict) -> list:
    """The mount's parts besides the pylon (`pod.pod_parts` has that): the root block, screws and inserts."""
    if has_spar_tube(params):
        return []
    s = layout(params)
    block = root_block(params)
    a = onp.radians(-90 - params["wing_dihedral"])  # On its right end, which is square to that half
    turn = onp.array([[1, 0, 0], [0, onp.cos(a), -onp.sin(a)], [0, onp.sin(a), onp.cos(a)]])
    out = [SolidPart(name="root_block", group="printed", material="LW-PLA", density=hw.lw_pla_density, shape=block, mirrored_twin=False, frame="airplane",
                     printed=True, print_placement=pod._bed(block, turn), label="the wing's hard point: in the D-box across the root, glued to the brace")]
    for k, screw in screws.items():
        shape = screw_shape(params, k)
        n = f"M{screw['d']:g}"
        out.append(SolidPart(name=f"wing_screw_{k}", group="fastening", material="nylon", density=nylon_density, shape=shape, mirrored_twin=False,
                             frame="airplane", label=f"{n} x {s['sold'][k]:g} nylon, slotted, countersunk (DIN 963)" + cut_text(s, k)))
        out.append(SolidPart(name=f"wing_insert_{k}", group="fastening", material="brass", density=0, shape=insert_shape(params, k), mirrored_twin=False,
                             frame="airplane", mass_override=screw["insert_mass"], label=f"{n} x {s['insert'][k]:g} heat-set insert, {screw['insert'][0]:g} across"))
    return out


##### The saddle of the wings of before 2026-12-27


def tube_saddle(params: dict) -> cq.Workplane:
    """
    The mount of a wing with a spar tube [mm], in LW-ASA: a saddle on the boom whose top takes the lower surface of both wing
    halves at their dihedral, made of two side walls and three ribs (front, at the spar, rear), each rib
    with a collar on the boom; sockets for the root ends of both tubes (`geometry.spar_ends`), whose foam must be
    relieved around them, as they stand above the wing's lower surface; a rubber-band peg at the front and rear, through the ribs below the boom, to hold the wing
    down; and passages over the boom for the two pushrods.
    """
    c = params["wing_chords"][0] * MM
    x0, x1 = saddle_x[0] * c, saddle_x[1] * c
    z_boom = geo.boom_z(params) * MM
    r_out = boom_radius(params, x0) + clearance + wall
    z_peg = z_boom - r_out - peg_diameter / 2
    z_bottom = z_peg - peg_diameter / 2
    root, end = geo.spar_ends(params)
    root = [float(v) * MM for v in root]
    end = [float(v) * MM for v in end]
    x_spar = root[0]
    s = saddle_width / 2
    t = saddle_wall

    ribs, collars = None, None
    for xr in (x0, x_spar - t / 2, x1 - t):
        rib = _box(xr, xr + t, -s, s, z_bottom, 30)
        collar = _rod(xr + t / 2 - collar_length / 2, xr + t / 2 + collar_length / 2, 0, z_boom, r_out)
        ribs = rib if ribs is None else ribs.union(rib)
        collars = collar if collars is None else collars.union(collar)
    ### Side walls, from the boom's axis up to the wing, on which the wing rests
    walls = _box(x0, x1, -s, s, z_boom, 30).cut(_box(x0 - 1, x1 + 1, -s + t, s - t, z_boom - 1, 31))
    saddle = collars.union(walls).union(ribs)
    for side in (1, -1):
        saddle = saddle.cut(_wing_lower_cutter(params, side))
    ### A web along the spar rib, from the boom up to the spar's axis, to carry the joiner. The spar runs on
    # the airfoil's mean line, above the wing's lower surface, so the web stands into the foam, as the
    # sockets do.
    saddle = saddle.union(_box(x_spar - t / 2, x_spar + t / 2, -s, s, z_boom, root[2]))

    ### Spar joiner: a tube along each half of the spar, from the plane of symmetry
    r_spar = params["spar_diameters"][0] * MM / 2 + clearance
    sockets, bores = None, None
    for side in (1, -1):
        d = cq.Vector(end[0] - root[0], side * (end[1] - root[1]), end[2] - root[2]).normalized()
        start = cq.Vector(*root) - d * 0.5
        tube = cq.Workplane(cq.Plane(origin=start, xDir=(0, 0, 1) if abs(d.z) < 0.9 else (1, 0, 0), normal=d))
        socket = tube.circle(r_spar + wall).extrude(spar_socket_length + 0.5)
        bore = tube.circle(r_spar).extrude(spar_socket_length + 1)
        sockets = socket if sockets is None else sockets.union(socket)
        bores = bore if bores is None else bores.union(bore)
    saddle = saddle.union(sockets)
    return _finish_wing_mount(params, saddle, bores, x0, x1, z_peg, r_out)


def _finish_wing_mount(params, saddle, bores, x0, x1, z_peg, r_out):
    """The saddle with its pegs, the passages for the pushrods, the boom's bore and the spar's (`bores`, or None)."""
    z_boom = geo.boom_z(params) * MM
    s, t = saddle_width / 2, saddle_wall
    pegs = None
    for xp in (x0 + t / 2, x1 - t / 2):  # Through the front and rear ribs
        peg = (
            cq.Workplane("XZ", origin=(0, s + peg_overhang, 0))
            .center(xp, z_peg)
            .circle(peg_diameter / 2)
            .extrude(saddle_width + 2 * peg_overhang)
        )
        pegs = peg if pegs is None else pegs.union(peg)
    saddle = saddle.union(pegs)
    ### Passages for the two pushrods, over the boom, from the servos to the V-tail
    z_line = z_boom + r_out + linkage_hole / 2 + 0.1
    lines = _rod(x0 - collar_length, x1 + collar_length, linkage_hole, z_line, linkage_hole / 2)
    lines = lines.union(_rod(x0 - collar_length, x1 + collar_length, -linkage_hole, z_line, linkage_hole / 2))
    saddle = saddle if bores is None else saddle.cut(bores)
    return saddle.cut(lines).cut(_boom_bore(params, x0 - collar_length, x1 + collar_length))
