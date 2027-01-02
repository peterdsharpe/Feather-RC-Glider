"""The fuselage's and tail's CAD parts (`feather.cad.pod.parts`, `feather.cad.tail.parts`), the pod's shell around
what it holds, the assembly of any lane's parts, and the mass check against the model."""

import json
from pathlib import Path

import numpy as onp
import pytest
from matplotlib.path import Path as Polygon

from feather import design as d
from feather import geometry as geo
from feather import hardware as hw

ROOT = Path(__file__).resolve().parents[1]
FINAL = ("feather", "A_gentle_small")  # Wing A, which Peter picked: the solve of 2026-12-30, and a smaller one, its body 25 mm farther forward than it was solved, for the longer pod


BLADES = dict(propeller_diameter=4.7 * 0.0254, propeller_pitch=2.4 * 0.0254, propeller_chord=13e-3)  # Those chosen, on a design from before there was a choice


def load(name):
    path = ROOT / "designs" / f"{name}.json"
    params = d.load_params(path if path.exists() else ROOT / "tests" / "data" / f"{name}.json")
    return {**params, **BLADES} if params["folding_propeller"] and params.get("propeller_diameter") is None else params


DESIGN_2026 = load("design_2026")
# Changed designs: a cell half as big again on a thick boom, a small one on a thin boom, wing A swept further
CHANGED = {
    "big": {**DESIGN_2026, "battery_capacity": 450e-3 * 3600, "boom_scale": 1.2},
    "small": {**DESIGN_2026, "battery_capacity": 100e-3 * 3600, "boom_scale": 0.7},
    "swept": {**load("feather"), "wing_sweep": 20.0},
}


##### The shell's sections hold what the pod carries (fast: no CAD)


def _section_at(params, x, inset):
    """The pod shell's section at x [m], `inset` [m] inside its outer surface, as a closed polygon in (y, z) [m]: the
    ruled loft between `geometry.pod_xsecs`, point by point at the same angle, as AeroSandbox lofts it."""
    xsecs = geo.pod_xsecs(params)
    xs = [float(s.xyz_c[0]) for s in xsecs]
    k = int(onp.clip(onp.searchsorted(xs, x) - 1, 0, len(xs) - 2))
    f = (x - xs[k]) / (xs[k + 1] - xs[k])
    theta = onp.linspace(0, 2 * onp.pi, 721)[:-1]

    def points(s):
        shrunk = type(s)(xyz_c=onp.array(s.xyz_c, dtype=float), width=float(s.width) - 2 * inset,
                         height=float(s.height) - 2 * inset, shape=s.shape)
        _, y, z = shrunk.get_3D_coordinates(theta)
        return onp.c_[y, z]

    return Polygon((1 - f) * points(xsecs[k]) + f * points(xsecs[k + 1]))


def _circle(yc, zc, r, n=72):
    t = onp.linspace(0, 2 * onp.pi, n, endpoint=False)
    return onp.c_[yc + r * onp.cos(t), zc + r * onp.sin(t)]


def _rectangle(y0, y1, z0, z1, n=20):
    ys, zs = onp.linspace(y0, y1, n), onp.linspace(z0, z1, n)
    return onp.r_[onp.c_[ys, zs * 0 + z0], onp.c_[ys, zs * 0 + z1], onp.c_[ys * 0 + y0, zs], onp.c_[ys * 0 + y1, zs]]


def _contents(params, x_rel):
    """What the pod holds at x_rel [m] aft of x_nose, outlines in (y, z) [m], as feather/cad/pod.py builds them."""
    boom = geo.boom_diameters(params, 0.0)[0] / 2
    c, wall, at = geo.pod_fit_clearance, hw.pod_slot_wall, {k: geo.boom_z(params) + onp.array(v, dtype=float) for k, v in geo.pod_levels(params).items()}
    out = []
    if geo.boom_front <= x_rel <= geo.brick_x + hw.brick_size[0] / 2:  # The motor mount's socket, then the tray's sleeves
        out.append(_circle(0, geo.boom_z(params), boom + c + wall))
    if x_rel <= 1.5e-3:  # The motor's plate
        out.append(_circle(0, geo.motor_z(params), geo.pod_front_radius - hw.pod_shell_thickness - 0.1e-3))
    for L, W, H in hw.battery(params)["shapes"]:  # Each kind of cell on its shelf
        if geo.battery_front <= x_rel <= geo.battery_front + L:
            out.append(_rectangle(-W / 2, W / 2, at["cell"][0], at["cell"][0] + H))
    if abs(x_rel - geo.brick_x) <= hw.brick_size[0] / 2:  # The brick in its tray, whose walls carry the shelf
        y = hw.brick_size[1] / 2 + wall
        out.append(_rectangle(-y, y, at["tray"] - geo.pod_tray, at["shelf"]))
    return out


@pytest.mark.parametrize("name", ["design_2023", "design_2026", *CHANGED])
def test_shell_holds_what_the_pod_carries(name):
    """At every x along the pod, the shell's inside (its sections less the wall) holds the motor's face and the
    boom's socket (the motor mount), the boom's sleeves and the brick in its tray (the avionics mount), and over it every kind of cell; a sharp-cornered box of their size would not (the model's sections before 2026-12-28)."""
    params = CHANGED.get(name) or load(name)
    length = float(geo.pod_size(params)["length"]) - hw.pod_shell_thickness
    for x_rel in onp.r_[0.0, 1e-3, onp.linspace(2e-3, length, 40)]:
        # Corners on the inner surface count as inside: a tolerance of 10 um, for the polygon of the test
        inside = _section_at(params, params["x_nose"] + x_rel, hw.pod_shell_thickness - 1e-5)
        for outline in _contents(params, x_rel):
            assert inside.contains_points(outline).all(), (name, x_rel)


@pytest.mark.parametrize("name", ["design_2023", *FINAL, *CHANGED])
def test_the_shell_is_smooth(name):
    """No corner anywhere: from section to section the top, the bottom and the sides turn by a few degrees, and they are level at the
    front, just inside the spinner's rim, and on the boom, where one wall and the fit are all that stands out; the boat-tail is no steeper
    than its rule."""
    params = CHANGED.get(name) or load(name)
    xsecs = geo.pod_xsecs(params)
    x, z, w, h = onp.array([[float(v) for v in (q.xyz_c[0], q.xyz_c[2], q.width / 2, q.height / 2)] for q in xsecs]).T
    assert onp.all(onp.diff(x) > 0)
    box = geo.pod_box(params)
    for side in (z + h, h - z, w):
        slope = onp.degrees(onp.arctan(onp.diff(side) / onp.diff(x)))
        assert onp.abs(onp.diff(slope)).max() < 12 and abs(slope[0]) < 8 and abs(slope[-1]) < 6.5, name  # deg; 33 to 48 at the corners before
        tail_ = x[:-1] - params["x_nose"] >= float(box["x1"]) - 1e-6
        steepest = onp.degrees(onp.arctan(1.5 * onp.tan(onp.radians(geo.pod_boat_tail_deg))))  # Of a curve that is level at both ends
        assert slope[tail_].min() > -steepest - 0.5, name
    assert (w[0], h[0]) == pytest.approx([geo.pod_front_radius] * 2) and 0.5e-3 < geo.spinner_diameter / 2 - w[0] < 1.6e-3 and xsecs[0].shape == xsecs[-1].shape == 2
    boom = geo.boom_diameters(params, float(box["x3"]) / (params["x_tail"] - params["x_nose"]))[0] / 2
    assert (w[-1], h[-1]) == pytest.approx([boom + geo.pod_fit_clearance + hw.pod_shell_thickness] * 2, abs=0.2e-3)


def test_shell_hugs_its_contents():
    """The box grows only until its farthest corner is on it: a little smaller, and something sticks out."""
    params = DESIGN_2026
    x_rel = geo.brick_x
    inset = hw.pod_shell_thickness + 0.7e-3  # It has `geometry.pod_room` over the cell
    inside = _section_at(params, params["x_nose"] + x_rel, inset)
    assert not all(inside.contains_points(o).all() for o in _contents(params, x_rel))


##### The CAD parts

cq = pytest.importorskip("cadquery")

from feather.cad import assembly, pod, tail, wing_mount  # noqa: E402
from feather.cad.parts import FlatPart, SolidPart, StockPart  # noqa: E402


@pytest.fixture(scope="module", params=[*FINAL, "swept"])
def design(request):
    params = CHANGED.get(request.param) or load(request.param)
    parts = assembly.fuselage_parts(params)
    shapes = {}
    for part in parts:
        for name, shape in assembly.placed(params, part):
            shapes[name] = shape
    return params, parts, shapes


def _simple(outline) -> bool:
    """Whether a closed polygon's edges cross only at their shared corners."""
    p = onp.asarray(outline, dtype=float)
    n = len(p)
    segments = [(p[i], p[(i + 1) % n]) for i in range(n)]

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    for i in range(n):
        for j in range(i + 2, n):
            if i == 0 and j == n - 1:
                continue
            (a, b), (c, e) = segments[i], segments[j]
            if cross(a, b, c) * cross(a, b, e) < 0 and cross(c, e, a) * cross(c, e, b) < 0:
                return False
    return True


def _sanded(params, part):
    """What sanding takes off a tail panel's sheet [mm^3], counted afresh, as areas of its section times its span: the round front edge of the fixed part, the bevel at the hinge
    and, of a skinned core, the taper to the trailing edge, 10 mm long whatever the chord: a quarter of a narrow, thick ruddervator."""
    t, skin = tail.panel_thickness(params), hw.vtail_skins.get(params.get("vtail_skin"))
    t_skin = skin["thickness"] * 1e3 if skin else 0.0
    core, slope = t - 2 * t_skin, onp.tan(onp.radians(tail.bevel(params)))
    _, y_fixed, _ = tail.root_stations(params)
    fixed = "_fixed_" in part.name
    if part.group == "vtail_skin":
        section = part.thickness * (0.4 * t if fixed else slope * t_skin if "_outer" in part.name else slope * core)
    elif fixed:
        section = (2 - onp.pi / 2) * (t / 2) ** 2
    else:
        section = slope * core * (core / 2 + t_skin) + (tail.te_taper * (core - tail.te_thickness) / 2 if skin else 0.0)
    return section * (params["vtail_panel_span"] * 1e3 - (y_fixed if fixed else tail.moving_ends(params)[1 if skin else 0]))


def test_parts_are_valid(design):
    params, parts, _ = design
    names = [p.name for p in parts]
    assert len(names) == len(set(names))
    for part in parts:
        shape = assembly.part_shape(part)
        assert shape.isValid(), part.name
        assert part.mass() > 0, part.name
        if isinstance(part, FlatPart):
            assert part.thickness > 0 and part.area() > 0, part.name
            assert _simple(part.outline), part.name
            assert onp.linalg.det(part.placement[:3, :3]) == pytest.approx(1.0), part.name  # No reflection
            if part.formed is None:
                assert shape.Volume() == pytest.approx(part.area() * part.thickness, rel=1e-6), part.name
            else:  # A panel's, its edges sanded
                assert shape.Volume() == pytest.approx(part.mass() / part.density * 1e9 - _sanded(params, part), rel=0.01), part.name
        elif isinstance(part, StockPart):
            assert min(part.section) > 0 and part.length() > 0, part.name
        else:
            assert len(shape.Solids()) >= 1, part.name
        assert part.frame == "airplane" and not part.mirrored_twin, part.name  # Both sides drawn, in place


# Parts that touch by design: glued faces, and bolts in their holes
TOUCHING = ("motor_bolts", "motor")


def test_no_part_cuts_into_another(design):
    params, parts, shapes = design
    names = sorted(shapes)
    clashes = []
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            if {a, b} <= {"vtail_mount", "vtail_strap_outer", "vtail_strap_inner"}:
                continue  # Cloth laid on a faceted print: test_cad_tail_pod's test_the_straps_carry_the_tail
            if _near(shapes[a], shapes[b]):
                v = shared(shapes[a], shapes[b])
                if v > 0.1:  # mm^3, as where the wing's mount is tested by itself
                    clashes.append((a, b, round(v, 3)))
    assert clashes == [], clashes


def test_pod_holds_its_parts_inside_its_shell(design):
    params, _, shapes = design
    inside = pod.shell_inside(params)
    for name in ("motor_plate", "motor_mount", "avionics_mount", "battery_shelf", "brick", "battery", "battery_plug"):
        assert shapes[name].cut(inside).Volume() < 0.1, name  # mm^3


def test_pushrods_pass_the_mount_and_reach_the_horns(design):
    """Each rod runs level through the wing mount's holes and its guides, and ends in its horn's hole, inside the V, of its own side."""
    params, _, shapes = design
    for side, path in tail.pushrod_paths(params).items():
        horn = shapes[f"vtail_horn_{'right' if side > 0 else 'left'}"]
        assert horn.distance(cq.Vertex.makeVertex(*path[-1])) <= tail.horn_hole_diameter / 2 + 1e-3
        assert side * path[-1][1] > 0
        rod = cq.Wire.makePolygon([cq.Vector(*q) for q in path if q[0] < tail.passage_end(params) + 1])
        for name in ("wing_mount", "avionics_mount", "battery_shelf", "boom", "pod_shell_bottom", "pod_shell_top"):
            if name in shapes:
                assert shapes[name].distance(rod) > tail.rod_diameter / 2 + 0.05, name


@pytest.mark.parametrize("name", FINAL)
def test_pushrods_pass_the_pylon_in_its_holes(name):
    """Two straight holes, from the pylon's nose to its tail, with room round a rod; the servo's end is no longer unheld than the rest."""
    params = load(name)
    mount, m = pod.pod_parts(params)["wing_mount"][0].val(), wing_mount.layout(params)
    (x0, _, x1), y, height = tail.rod_passage(params)
    assert (x0, x1, y) == (m["x_nose"], m["x_tail"], wing_mount.passage_y)
    for side, path in tail.pushrod_paths(params).items():
        level = path[path[:, 0] < x1 + 0.1]
        assert onp.allclose(level[:, 1:], [side * y, m["z_line"]], atol=0.02)
        rod = cq.Solid.makeCylinder(tail.rod_diameter / 2, x1 - x0 + 40, cq.Vector(x0 - 20, *level[0][1:]), cq.Vector(1, 0, 0))
        assert mount.distance(rod) > 0.3
    assert tail._rod_bow(params)["lengths"].max() <= tail.guide_spacing + 0.1


@pytest.mark.parametrize("name", FINAL)
def test_the_mount_slides_with_the_linkage_in(name):
    """The rods, wires and guides are on before the airplane is balanced: the pylon slides its whole range, and `GLUE_ROOM` more for its glue, past all of them but the
    guides that the sequence leaves loose, and past the pod."""
    from feather.drawings import sequence

    params = load(name)
    shapes = {n: s for p in assembly.fuselage_parts(params) if p.name.startswith(("pushrod", "wing_mount", "pod_", "vtail_mount", "vtail_strap", "vtail_horn")) for n, s in assembly.placed(params, p)}
    mount, (fore, aft) = shapes.pop("wing_mount"), wing_mount.slide_range(params)
    assert aft == wing_mount.pylon_slide and (name != "feather" or fore == aft == 10.0)
    loose = [f"pushrod_guide_{k}" for k in tail.loose_guides(params, sequence.GLUE_ROOM)]
    for d_ in (-fore, -fore / 2, 0.0, aft / 2, aft, aft + sequence.GLUE_ROOM):
        moved = mount.translate(cq.Vector(d_, 0, 0))
        for n, s in shapes.items():
            if n not in loose and _near(moved, s):
                assert shared(moved, s) < 0.01, (n, d_)  # mm^3
    if name == "feather":
        assert loose == ["pushrod_guide_1"]  # Between the pod and the pylon, 12 mm apart: glued last
    # A guide in the way would be named
    x0, _, x1 = tail.rod_passage(params)[0]
    assert [k + 1 for k, x in enumerate(tail.pushrod_guides(params)[:, 0]) if x0 - fore - 1.25 < x < x1 + aft + 1.25] == [] or tail.loose_guides(params)


def _near(a, b):
    a, b = a.BoundingBox(), b.BoundingBox()
    return all(p <= q for p, q in ((a.xmin, b.xmax), (b.xmin, a.xmax), (a.ymin, b.ymax), (b.ymin, a.ymax), (a.zmin, b.zmax), (b.zmin, a.zmax)))


@pytest.mark.parametrize("name", FINAL[:1])  # The small one was solved before the pylon needed room to slide
def test_wing_mount_holds_the_wing_at_its_spar_and_nowhere_else(name):
    """The pylon's top is the wing's lower surface from its nose to just behind the spar; the block behind it fills the D-box, against the brace.
    Neither cuts into the wing, and nothing of the mount comes near the film, the trailing edge or, ahead of their jig tabs, the ribs' tails."""
    from feather.cad import builtup

    params = load(name)
    m = wing_mount.layout(params)
    mount = pod.pod_parts(params)["wing_mount"][0]
    assert mount.val().isValid() and len(mount.solids().vals()) == 1
    mount = mount.val()
    mine = {"wing_mount": mount, **{p.name: assembly.part_shape(p) for p in wing_mount.parts(params)}}
    wing = {n: s for q in builtup.parts(params) if q.group in ("spar_cap", "te_strip", "le_strip", "brace", "rib_cap") and (q.group != "rib_cap" or "_00" in q.name)
            for n, s in assembly.placed(params, q)}
    for a, x in mine.items():
        assert x.isValid(), a
        for n, s in {**wing, **{k: v for k, v in mine.items() if k > a}}.items():
            if _near(x, s):
                assert x.intersect(s).Volume() < 0.1, (a, n)  # mm^3
    te = min(s.BoundingBox().xmin for n, s in wing.items() if n.startswith("te_"))
    assert max(x.BoundingBox().xmax for x in mine.values()) < te - 50
    film = m["x_spar"] + m["cap"] / 2 - builtup.FILM_GLUE_MARGIN  # The film's front edge on the spar caps
    for k, screw in wing_mount.screws.items():
        assert m[f"x_{k}"] + screw["head"][0] / 2 < film
        assert m["z_head"][k] - m["length"][k] > geo.boom_z(params) * 1e3 + m["r_out"] - 0.4  # Short of the sleeve
        engaged = min(m["z_insert"][k] - (m["z_head"][k] - m["length"][k]), m["insert"][k])  # One cut short of the boom has less than `screw_engagement`
        strips = onp.pi * 0.8 * screw["d"] * 0.5 * engaged * wing_mount.nylon_shear_strength  # Half of the cylinder at the thread's root
        assert strips > 1.5 * screw["area"] * wing_mount.nylon_strength, (k, engaged)  # The screw breaks before its thread strips
    brace = builtup._brace(params)  # The block ends on its front face, which a thick one has ahead of the caps
    ahead = m["x_spar"] - m["cap"] / 2 - (brace["x"] - brace["forward"] * brace["y0"] - brace["thickness"] / 2)
    assert mine["root_block"].distance(wing["dihedral_brace"]) < 0.15 and mine["root_block"].distance(wing["spar_cap_bottom_1"]) < 0.2 + max(ahead, 0.0)
    # Under each half's bottom cap the pylon's top is the wing's outer lower surface, 0.1 deg over the seat's length being 0.1 mm
    assert m["x_aft"] - m["x_nose"] > 50
    g = onp.radians(params["wing_dihedral"])
    for y in (-5.0, 5.0):
        for x in (m["x_front"] + 6, m["x_rear"] - 6, m["x_spar"]):
            if abs(y) > onp.interp(x, *wing_mount._plan(params)[:2]) - 1:  # Beside the pylon's narrow nose
                continue
            top = cq.Solid.makeBox(0.1, 0.1, 60, cq.Vector(x, y, -20)).intersect(mount).BoundingBox().zmax
            st = builtup.station(params, (abs(y) + top * onp.sin(g)) / onp.cos(g))
            lower = float(st.to_half(onp.array([st.xs + x - st.x_spar, st.z_lower(0.0, st.xs + x - st.x_spar)]))[1])
            assert top == pytest.approx((lower + abs(y) * onp.sin(g)) / onp.cos(g), abs=0.1), (x, y)
    ahead, aft = wing_mount.slide_range(params)
    assert ahead == pytest.approx(10.0, abs=1.1) and aft == 10.0


@pytest.mark.parametrize("name", FINAL[:1])
def test_the_pylon_closes_to_an_upright_edge_under_the_ribs(name):
    """Behind the seat its top is level, clear of the root ribs, and its sides come in to an edge two printed lines wide, with no step."""
    from feather.cad import builtup

    params = load(name)
    m = wing_mount.layout(params)
    mount = pod.pod_parts(params)["wing_mount"][0].val()
    for x in onp.linspace(m["x_aft"] + 1, m["x_tail"] - 0.3, 7):
        top = cq.Solid.makeBox(0.2, 0.1, 60, cq.Vector(x, -0.05, -20)).intersect(mount).BoundingBox().zmax
        assert top == pytest.approx(m["z_tail"], abs=0.03) and top < wing_mount.seat_height(params, x) + 0.03, x
    (rib,) = [s for q in builtup.parts(params) if q.name == "rib_00_tail" for n, s in assembly.placed(params, q) if not n.endswith("_mirror")]
    assert rib.intersect(mount).Volume() < 0.01
    for z in (0.0, 4.0, m["z_tail"] - 0.5):  # Its half width at heights over the sleeve, every 2 mm behind the hold
        x = onp.append(onp.arange(m["hold"][1] + 1, m["x_tail"] - 0.2, 2.0), m["x_tail"] - 0.1)
        half = onp.array([cq.Solid.makeBox(0.1, 20, 0.1, cq.Vector(q, 0, z)).intersect(mount).BoundingBox().ymax for q in x])
        assert onp.all(onp.diff(half) < 1e-3) and onp.all(-onp.diff(half) < 0.5 * onp.diff(x)) and half[-1] == pytest.approx(wing_mount.tail_edge / 2, abs=0.05), (z, half)


@pytest.mark.parametrize("name", FINAL)
def test_wing_mount_holds_every_load(name):
    """Each part under each case, by its own loads; and what breaks first when a tip is caught is a nylon screw."""
    params = load(name)
    rows = wing_mount.margins(params, 11.0)
    assert min(r["margin"] for r in rows) > 1.0 and min(r["margin"] for r in rows if "screw" in r["part"]) > 1.5
    caught = [r for r in rows if r["case"].startswith("tip caught")]
    assert "screw" in caught[0]["part"]
    # The roll's pull on the rear screw, afresh: the moment over the screw's distance to the middle of the strip that is pressed
    q, m = wing_mount.loads(params, 11.0), wing_mount.layout(params)
    (pull,) = [r["load"] for r in rows if r["case"].startswith("tip pushed up") and r["part"] == "rear screw, pulled"]
    strip = pull / (hw.lw_asa_strength * 1e-6 * (m["x_aft"] - m["x_rear"] + wing_mount.block_ahead))
    assert pull * (wing_mount.block_half[1] - strip / 2) * 1e-3 == pytest.approx(1.15 * q["roll"], rel=1e-3)
    # A tip pushed fore or aft: a couple between the screws
    assert next(r["load"] for r in caught) * (m["x_rear"] - m["x_front"]) * 1e-3 == pytest.approx(1.15 * q["yaw"])
    assert q["yaw"] >= 0.5 * params["span"] * wing_mount.handling_force
    # Each of the two rings of glue on the boom holds the roll alone, and is all that has to be cut to take the pylon off
    (rings,) = [r for r in rows if r["part"].startswith("sleeve's two glue rings [")]
    r = m["r_out"] - pod.wall
    assert rings["strength"] == pytest.approx(2 * 2 * onp.pi * r**2 * wing_mount.glue_ring * hw.lw_asa_strength * 0.5e-6) and rings["margin"] > 2 * 1.5
    # And the pylon takes it to them in twist, by both ways together
    (twisted,) = [r for r in rows if r["part"].startswith("pylon, twisted")]
    assert twisted["strength"] == pytest.approx(sum(wing_mount.twist_strength(params))) and twisted["margin"] > 1.5 and twisted["load"] == rings["load"]
    # Round the sleeve alone it would be 2 pi r^2 t of shear; a sleeve of one line takes less than one of two, and at least as much as half the walls
    alone, (thin, whole) = onp.pi * (r + 0.5 * pod.wall) ** 2 * pod.wall * hw.lw_asa_strength * 1e-6, (wing_mount.twist_strength(params, t) for t in (0.4, pod.wall))
    assert min(whole) > alone and all(0.5 * b < a < b for a, b in zip(thin, whole))
    # The joint's proof load hangs from the block's rear hole
    (proof,) = [r for r in rows if r["case"].startswith("proof load")]
    assert proof["margin"] > 10 and "block's glue" in proof["part"]


@pytest.mark.parametrize("name", FINAL)
def test_the_mount_is_where_a_hand_holds_it(name):
    """No fin under it: thumb and finger, 16 mm across, on the pylon's flat sides under the spar, a web between them, clear of the wing, of the pod wherever the mount slides, and of the
    pushrods' passages; and nothing of the airplane is lower than the pod but a folded blade."""
    from feather.drawings import sequence

    params = load(name)
    m = wing_mount.layout(params)
    mount, (x0, x1, z0, z1), half = pod.pod_parts(params)["wing_mount"][0].val(), m["hold"], wing_mount.hold["half"]
    boom, low = geo.boom_z(params) * 1e3, mount.BoundingBox().zmin
    assert low == pytest.approx(boom - m["r_out"], abs=0.05) and low > boom - float(geo.pod_box(params)["bottom"]) * 1e3 + 0.3
    assert x1 - x0 >= 30 and z1 - z0 >= 9 and x0 > pod.shell_end(params) + wing_mount.pylon_slide + 20
    # Under the spar, ahead of the CG: two fingertips 16 mm across, their friction 0.5, keep it from tipping on its tail at a firm pinch
    weight = float(d.make_design(params).mass_props_TOGW.mass) * hw.g
    assert x0 < m["x_spar"] < x1 and 0 < weight * (sequence.balance(params)["x"] - (x0 + x1) / 2) < 2 * 0.5 * wing_mount.pinch_force * (2 / 3 * 8.0)  # [N mm]
    for x in onp.linspace(x0 + 2, x1 - 2, 7):
        for side in (1, -1):
            outside = cq.Solid.makeBox(1.0, 1.0, z1 - z0 - 0.2, cq.Vector(x, half + 0.02 if side > 0 else -half - 1.02, z0 + 0.1))
            assert mount.intersect(outside).Volume() < 1e-3 and mount.distance(outside) < 0.05, (x, side)  # Flat, from end to end
        for z in m["z_web"]:
            web = cq.Solid.makeBox(1.0, 2 * half - 0.1, 0.2, cq.Vector(x, 0.05 - half, z - 0.1))
            assert mount.intersect(web).Volume() > 0.98 * web.Volume(), (x, z)  # From wall to wall
    x = (m["x_rear"] + m["x_spar"]) / 2  # A fingertip that reaches 1 mm under the flat's lower edge: under the wing's skin
    st = __import__("feather.cad.builtup", fromlist=["station"]).station(params, half + 3.0)
    assert z1 - 10.5 - 16 < z0 and float(st.to_half(onp.array([[st.xs, st.z_lower(0.0, st.xs)]]))[0, 1]) > z1 + 1.5
    (row,) = [r for r in wing_mount.margins(params, 11.0) if "thumb" in r["case"]]
    assert row["load"] == pytest.approx(1.15 * 10.0) and row["margin"] > 1.5
    assert "HOLD" in sequence.hold_text(params).upper() and "NOT by the pod" in sequence.hold_text(params)


@pytest.mark.parametrize("angle", (0.0, 2.0, 4.0))
def test_a_nose_up_wing_stands_clear_of_the_boom(angle):
    """At each angle of the wing on the boom, the boom as far below it as the model's requirements ask: nothing of the wing comes nearer to the guides, the rods or the boom than they say; the
    mount is one sound solid that fits the wing and holds its loads; and it weighs, and stands as high in the air, as the model has it."""
    from feather import constructions, mass
    from feather.cad import builtup

    base = load("feather")
    params = {**base, "wing_twists": [t + angle for t in base["wing_twists"]], "vtail_incidence": base["vtail_incidence"] + angle, "motor_down": base["motor_down"] - angle}
    over, seat = constructions.root_over_boom(params)
    params["boom_drop"] = hw.boom_drop + float(max(hw.wing_tail_room - min(over), hw.wing_front_seat - seat))
    over = constructions.root_over_boom(params)[0]
    assert params["boom_drop"] == pytest.approx({0.0: 8.2e-3, 2.0: 13.2e-3, 4.0: 18.2e-3}[angle], abs=0.2e-3)
    wing = {n: s for q in builtup.parts(params) if q.name.startswith(("rib_0", "rib_cap", "te_", "gusset", "spar_cap", "dihedral_brace")) for n, s in assembly.placed(params, q)}
    wing = {n: s for n, s in wing.items() if s.BoundingBox().ymin < 15 and s.BoundingBox().ymax > -15}
    shapes = {n: s for p in assembly.fuselage_parts(params) if p.name.startswith(("pushrod", "wing_mount", "root_block", "boom")) for n, s in assembly.placed(params, p)}
    mount, block = shapes.pop("wing_mount"), shapes.pop("root_block")
    least = {"pushrod_guide": hw.wing_tail_room, "pushrod_r": hw.wing_tail_room + 0.7e-3, "pushrod_l": hw.wing_tail_room + 0.7e-3, "boom": hw.wing_tail_room + 1.7e-3}
    near = 1e3
    for name, shape in shapes.items():
        room = next((v for k, v in least.items() if name.startswith(k)), None)
        if room is not None and shape.BoundingBox().xmin < 1e3 * params["wing_chords"][0]:
            near = min(near, apart := min(q.distance(shape) for q in wing.values()))
            assert apart > 1e3 * room - 0.2, (name, apart)
    x, high = wing_mount.tail_height(params)
    assert x > 1e3 * params["wing_chords"][0] - 6 and high == pytest.approx(1e3 * (min(over) + hw.pushrod_guide_height), abs=0.35)
    # The mount
    m = wing_mount.layout(params)
    assert mount.isValid() and len(mount.Solids()) == 1 and mount.intersect(block).Volume() < 0.1 and max(mount.intersect(s).Volume() for s in wing.values() if _near(mount, s)) < 0.1
    rows = wing_mount.margins(params, 11.0)
    assert min(r["margin"] for r in rows) > 1.3 and min(r["margin"] for r in rows if "thumb" in r["case"]) > 1.5
    assert m["length"] == m["sold"] and len(m["z_web"]) >= 2
    weigh = [mount.Volume() * 1e-9 * hw.lw_asa_density, block.Volume() * 1e-9 * hw.lw_pla_density]  # [kg]
    model = mass.wing_mount(params)
    assert float(model.mass) == pytest.approx(sum(weigh), abs=0.16e-3)
    assert float(model.z_cg) * 1e3 == pytest.approx((weigh[0] * mount.Center().z + weigh[1] * block.Center().z) / sum(weigh), abs=1.2)  # Of 3 g in 67: 0.05 mm of the airplane's
    along = onp.linspace(m["x_nose"], m["x_tail"], 60)
    top = onp.where(along > m["x_aft"], m["z_tail"], wing_mount.seat_height(params, along))
    assert onp.mean(top) - 1e3 * geo.boom_z(params) - m["r_out"] == pytest.approx(1e3 * geo.wing_pylon_height(params) - 2.9, abs=0.4)  # Its height at the rear; the mean is as much lower at each angle


CELLS = ((62.0, 10.5, 6.5), (65.0, 11.5, 7.0), (67.3, 11.8, 6.1), (52.0, 14.3, 6.4))  # [mm] Of 300 mAh, as sold (the third: BETAFPV's)


def test_the_battery_comes_out(design):
    """Each cell sold of its size goes straight up and out of the open pod from against the motor mount, with room behind; it stands out of the opening far enough to be held by its sides; the
    hatch turns over its left side clear of the shell, and the plugs follow."""
    params, _, shapes = design
    bay = pod.battery_bay(params)
    z0 = bay["shelf"]
    for length, width, high in CELLS:
        cell = cq.Solid.makeBox(length, width, 60, cq.Vector(bay["x0"] + 0.01, -width / 2, z0 + 0.01))  # It and all that is above it
        for name in ("pod_shell_top", "pod_shell_bottom", "battery_shelf", "motor_mount", "avionics_mount"):
            assert cell.intersect(shapes[name]).Volume() < 1e-3, (length, name)
        assert bay["x1"] - bay["x0"] - length > 3.0 and z0 + high - bay["sill"] > 4.0
        closed = cq.Solid.makeBox(length, width, high, cq.Vector(bay["x0"], -width / 2, z0))
        assert closed.intersect(shapes["pod_hatch"]).Volume() < 1e-3, length
    x1, half = bay["hatch"][1], 8.0
    fingers = cq.Solid.makeBox(x1 - bay["x0"] - CELLS[1][0] - 1.0, 2 * half, 30, cq.Vector(bay["x0"] + CELLS[1][0] + 0.2, -half, bay["sill"]))  # Behind the longest: a fingertip each side of the lead
    assert fingers.BoundingBox().xlen > 10.0 and fingers.intersect(shapes["pod_shell_top"]).Volume() < 30.0
    plug = shapes["battery_plug"].BoundingBox()
    up = cq.Solid.makeBox(plug.xlen, plug.ylen, 40, cq.Vector(plug.xmin, plug.ymin, plug.zmin + 0.01))
    assert up.intersect(shapes["pod_shell_top"]).Volume() < 1e-3 and up.intersect(shapes["battery_shelf"]).Volume() < 1e-3 and shapes["battery_plug"].distance(shapes["pod_hatch"]) > 2.0
    assert plug.xmin < bay["x0"] + CELLS[1][0] < plug.xmax and bay["hatch"][1] - plug.xmax > 8.0  # It lies under the cell's rear end, its lead behind: it follows the cell out, or is drawn out by the lead
    for angle in (1.0, 5.0, 20.0, 60.0, 110.0, 165.0):
        moved = pod.open_hatch(params, shapes["pod_hatch"], angle)
        assert shared(moved, shapes["pod_shell_top"]) < 0.3, angle  # mm^3: a corner that brushes the lip
    hatch = shapes["pod_hatch"]
    assert hatch.intersect(shapes["pod_shell_top"]).Volume() < 1e-3 and hatch.translate(cq.Vector(0, 0, -0.5)).intersect(shapes["pod_shell_top"]).Volume() > 5.0  # It stands on the opening's edge, all round
    # The tab is out of the folded blades' way, which reach no farther than their length behind their pins
    assert shapes["hatch_tab"].BoundingBox().xmin > max(b.BoundingBox().xmax for b in pod.folded_blades(params).values()) if params["folding_propeller"] else True


def test_the_cell_is_held_on_its_shelf(design):
    """The cell stands against the motor mount's flange and lies on the shelf, two patches of hook and loop in the shelf's pockets under either kind of cell; the shelf on the tray's walls, over the
    brick and the rods, clear of the mount. What holds it all stands a landing on the nose, and the cell pulled off."""
    params, _, shapes = design
    shelf, cell = shapes["battery_shelf"], shapes["battery"]
    assert cell.distance(shapes["motor_mount"]) < 0.01 and cell.distance(shelf) < 0.01 and shelf.distance(shapes["avionics_mount"]) < 0.01 and 0.05 < shelf.distance(shapes["motor_mount"]) < 0.3
    assert cell.distance(shapes["battery_velcro"]) < 1e-3 and shelf.distance(shapes["battery_velcro"]) < 1e-3 and shelf.distance(shapes["brick"]) > 0.3
    flange = shapes["motor_mount"].intersect(cq.Solid.makeBox(1.0, 20, 40, cq.Vector(pod.battery_bay(params)["x0"] - 1.0, -10, cell.BoundingBox().zmin)))
    assert flange.BoundingBox().ylen == pytest.approx(2 * pod.mount_flange, abs=0.01) and flange.BoundingBox().zlen > 4.0  # Behind the cell's front, not only under it
    assert all(pod.velcro["patches"][-1][1] < length for length, *_ in CELLS) and len(pod.velcro_patches(params)) == 2
    (_, ahead), (behind, _) = ([pod.battery_bay(params)["x0"] + v for v in q] for q in pod.velcro["patches"])
    assert ahead < shapes["brick"].BoundingBox().xmin and behind > shapes["brick"].BoundingBox().xmax
    if not pod.has_spar_tube(params):
        rows = pod.margins(params)
        assert min(r["margin"] for r in rows if "pulled off [N]" not in r["part"]) > 1.2
        (thrown,) = [r for r in rows if "pulled off [N]" in r["part"]]  # A landing on its back may part it: the hatch is then 0.6 mm over the cell
        assert thrown["margin"] > 0.85
        low, z = shapes["belly_glass"].BoundingBox(), [v.z for v in shapes["belly_glass"].tessellate(0.05)[0]]
        assert shapes["belly_glass"].distance(shapes["pod_shell_bottom"]) < 1e-3 and low.xlen > 90 and max(z) - min(z) == pytest.approx(pod.belly_height, abs=0.3)


def test_the_antenna_stays_inside(design):
    """Straight along the shell's left wall, all its length, through two eyes on the shelf; as far as there is room for from the carbon, the cell and the plugs. The steps prove it by the range check, and say where it comes out if it fails."""
    from feather.drawings import sequence

    params, _, shapes = design
    _, a, b = pod.antenna_path(params)
    assert onp.linalg.norm(b - a) == pytest.approx(pod.antenna["length"], abs=0.01) and pod.antenna["length"] >= 31.0
    wire = cq.Solid.makeCylinder(pod.antenna["diameter"] / 2, pod.antenna["length"], cq.Vector(*a), cq.Vector(*(b - a)))
    for name in ("pod_shell_top", "pod_shell_bottom", "pod_hatch", "avionics_mount", "battery_shelf"):
        assert wire.distance(shapes[name]) > 0.1, name
    for name in ("boom", "pushrod_left", "pushrod_right", "battery", "battery_plug", "brick_lead", "cell_lead"):
        assert wire.distance(shapes[name]) > 5.0, name  # [mm]: a twentieth of a wave is 6
    held = [x for x in onp.linspace(a[0], b[0], 200) if cq.Solid.makeCylinder(0.9, 0.1, cq.Vector(x, *(a + (b - a) * (x - a[0]) / (b[0] - a[0]))[1:]), cq.Vector(1, 0, 0)).distance(shapes["battery_shelf"]) < 1e-6]
    assert 20 < max(held) - min(held) < pod.antenna["length"]
    steps = " ".join(sequence._first_flight(params, None))
    assert "Range check" in steps and f"{pod.antenna['hole']:g} mm hole" in steps and 40 < pod.antenna_way_out(params) < 90


PRINTED = ("motor_plate", "motor_mount", "avionics_mount", "battery_shelf", "pod_shell_bottom", "pod_shell_top", "pod_tail_cone", "pod_hatch")


def test_the_pods_prints_have_no_warts(design):
    """Each is one valid solid without an edge shorter than 0.1 mm or a face smaller than 0.05 mm^2."""
    _, _, shapes = design
    for name in PRINTED:
        shape = shapes[name]
        assert shape.isValid() and len(shape.Solids()) == 1, name
        assert min(e.Length() for e in shape.Edges()) > 0.1, name
        assert min(f.Area() for f in shape.Faces()) > 0.05, name


@pytest.mark.parametrize("down, right", [(0.0, 0.0), (5.0, 2.0), (12.0, 0.0), (9.0, -4.0), (0.0, 12.0)])
def test_the_motor_mount_at_any_lean(down, right):
    """One clean solid whichever way the motor leans: its ring and ears behind the plate, no more than 2 mm of web in the way of the bolts' heads, its boom's socket the same."""
    params = {**load("feather"), "motor_down": down, "motor_right": right}
    mount, plate = pod.motor_mount(params).val(), pod.motor_plate_part(params).val()
    assert mount.isValid() and len(mount.Solids()) == 1 and min(f.Area() for f in mount.Faces()) > 0.05 and min(e.Length() for e in mount.Edges()) > 0.01
    assert mount.distance(plate) < 1e-3 and mount.intersect(plate).Volume() < 1e-3 and mount.intersect(pod.motor_bolts(params).val()).Volume() < 1e-3
    assert mount.cut(pod.shell_inside(params)).Volume() < 0.05 and mount.intersect(pod.boom(params)).Volume() < 1e-3


def test_the_shell_clears_the_brick(design):
    """The brick stands on its tape, under the shelf's floor and the air over it."""
    _, _, shapes = design
    assert pod.brick_tape == 1.0  # Foam, for the solder joints
    assert shapes["brick"].distance(shapes["avionics_mount"]) < 1e-3 + 0.05 and shapes["brick"].distance(shapes["battery_shelf"]) == pytest.approx(geo.pod_shelf_gap * 1e3, abs=0.06)
    assert shapes["brick"].distance(shapes["pod_shell_top"]) > 0.25


def test_the_spinner_is_one_print_round_the_bell(design):
    """Spinner, yoke and hub are one solid: on the shaft as deep as it is long, clear of the motor's bell; its nose holes let the air in and a 3 mm driver at the plate's screws; the bill names both choices of blades
    and their shops."""
    params, parts, shapes = design
    if not params["folding_propeller"]:
        pytest.skip("a rigid propeller")
    (yoke,) = [p for p in parts if p.name == "spinner_yoke"]
    along = {k: pod.along_shaft(params, shapes[k]) for k in ("motor", "spinner_yoke", "plate_screws", "propeller_pins")}
    shape, bell = along["spinner_yoke"], along["motor"].BoundingBox()
    box = shape.BoundingBox()
    assert yoke.printed and yoke.material == "PETG" and shape.isValid() and len(shape.Solids()) == 1 and yoke.mass() < 2.5e-3
    assert box.xmin < bell.xmin and params["x_nose"] * 1e3 - 1.0 < box.xmax < params["x_nose"] * 1e3  # It encloses the motor
    _, z, x = pod.motor_axis(params)
    shared_ = lambda r, ahead: shape.intersect(cq.Solid.makeCylinder(r, ahead, cq.Vector(x - ahead, 0, z), cq.Vector(1, 0, 0))).Volume()  # noqa: E731
    (shaft, long), (can, high) = (pod.motor_shaft_diameter / 2, hw.motor_length * 1e3), (hw.motor_diameter * 500, pod.motor_can_length)
    assert shared_(shaft + 0.04, long) < 1e-6 < shared_(shaft + 0.06, long)  # Room for the glue
    assert shared_(can + 0.2, high + 0.2) < 1e-6 < shared_(can + 0.2, high + 0.35) and shared_(can + 0.5, high - 1.0) < 1e-6  # And round the bell
    for c in (s.Center() for s in along["plate_screws"].Solids()):  # The nylon screws of the motor's plate, with the propeller turned to them
        driver = cq.Solid.makeCylinder(1.5, 30, cq.Vector(x - 31, 0, z + abs(c.y)), cq.Vector(1, 0, 0))
        assert shape.intersect(driver).Volume() < 1e-6
    air = sum(shape.intersect(cq.Solid.makeCylinder(1.6, 30, cq.Vector(x - 31, r * onp.cos(onp.radians(a)), z + r * onp.sin(onp.radians(a))), cq.Vector(1, 0, 0))).Volume() < 1e-3 for r, a in pod.spinner_holes["at"])
    assert air >= 4 and len(pod.spinner_holes["at"]) * onp.pi / 4 * pod.spinner_holes["diameter"] ** 2 > 50  # [mm^2]: over the 30 of the cooling air's stream
    bill = " ".join(p.label for p in parts if p.group == "propeller")
    if pod.blades_to_buy(params):
        assert "CAM 4.7 x 2.4" in bill and [q["name"] for q in pod.blades_to_buy(params)] == [pod.BLADES[0]["name"], pod.BLADES[1]["name"]]
    assert "steel wire 1.5 mm" in bill and "PETG or ASA" in bill


def test_the_spinner_prints_without_supports():
    """Nose down, no face hangs over by more than the cone's own first layers do, but for short bridges between the plates; no wall is under two 0.4 mm lines but at the elastic's groove; the spinner for the second blades is the same, its
    pins 3 deg off."""
    params = load(FINAL[0])
    yoke = pod._spinner(params).val()
    bed = assembly.move(yoke, pod._bed(yoke, pod.X_UP))
    points, faces = bed.tessellate(0.05)
    v = onp.array([p.toTuple() for p in points])[onp.array(faces)]
    normal = onp.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
    area = onp.linalg.norm(normal, axis=1) / 2
    down = onp.degrees(onp.arccos(onp.clip(-normal[:, 2] / onp.maximum(2 * area, 1e-12), -1, 1)))  # Of each facet's outward normal from straight down
    hangs = (down < 30) & (v[:, :, 2].min(axis=1) > 0.05)
    bridges = v[hangs]
    assert area[hangs].sum() < 120 and bridges[:, :, 2].min() > 3  # The bell's side of the plates is their upper one; the floor between them bridges 4 mm
    assert pod.spinner_wall >= 0.8 and pod.spinner_wall - pod.blade_elastic["diameter"] / 2 >= 0.45 and min(pod.yoke_cheek["thickness"], pod.yoke_floor) >= 1.2
    (other,) = pod.yoke_parts(params)
    assert other.shape.isValid() and len(other.shape.Solids()) == 1 and other.shape.Volume() == pytest.approx(yoke.Volume(), rel=0.02) and other.frame == "own"
    x, z = pod.pin_x(params), pod.motor_axis(params)[1]
    for turn, shape in ((0.0, yoke), (-3.0, other.shape)):
        for side in (1, -1):
            thin, thick = (cq.Solid.makeCylinder(r, 12, cq.Vector(x, side * pod.blade_hinge(params), z - 6), cq.Vector(0, 0, 1)).rotate(cq.Vector(x, 0, z), cq.Vector(x, 1, z), side * turn) for r in (0.73, 0.78))
            assert shape.intersect(thin).Volume() < 1e-3 < 0.2 < shape.intersect(thick).Volume()  # All round each cheek's hole


@pytest.mark.parametrize("down", [0.0, 5.0, 12.0])
def test_the_blades_fold_clear_however_the_motor_leans(down):
    """Stopped at any angle the blades lie back against the pod, clear of the boom and of each other."""
    params = {**load(FINAL[0]), "motor_down": down}
    boom = pod.boom(params)
    for stopped in (0.0, 45.0, 90.0, 135.0):
        a, b = pod.folded_blades(params, stopped).values()
        assert a.distance(b) > 15 and min(a.distance(boom), b.distance(boom)) > 0.3, stopped  # The boom runs just inside the belly
        assert all(-down < pod.fold_angle(params, stopped + turned) < 25 for turned in (0.0, 180.0))


def test_the_elastic_folds_the_blades_from_any_angle(design):
    """It turns each blade aft from 15 deg ahead of the disc, past where the block stops it, to where the blade lies on the shell, and harder than the blade's own weight holds it down."""
    params, _, _ = design
    if not params["folding_propeller"]:
        pytest.skip("a rigid propeller")
    blade, yoke, x = pod._blade(params), pod._spinner(params).val(), pod.pin_x(params)
    at = lambda back: blade.rotate(cq.Vector(x, pod.blade_hinge(params), 0), cq.Vector(x, pod.blade_hinge(params), 1), -back)  # noqa: E731
    assert yoke.intersect(at(0.0)).Volume() < 1e-6 < 0.01 < yoke.intersect(at(-15.0)).Volume()  # Free in the disc, stopped ahead of it
    assert all(yoke.intersect(at(back)).Volume() < 0.01 for back in (15, 40, 65, 80))
    weight = hw.folding_blades_mass / 2 * hw.g * (cq.Shape.centerOfMass(blade).y - pod.blade_hinge(params)) * float(pod.blades.size(params))  # [N mm]
    assert pod.elastic_moment(params, onp.linspace(-15, 85, 21)).min() > weight


def test_what_the_spinner_bears():
    """The blades' pull, by hand from the rpm; the print stands 1.5 times it at the fastest the propeller turns, its glue and pins far more; a stopped blade turns the glue loose before a cheek breaks; stiffer
    plates or pins nearer the bell carry more."""
    params = load(FINAL[0])
    q = pod.propeller_margins(params, 9.84)
    mass, n = hw.folding_blades_mass / 2 * float(pod.blades.size(params)), q["rpm"] * onp.pi / 30
    assert q["pull"] == pytest.approx(mass * n**2 * cq.Shape.centerOfMass(pod._blade(params)).y * 1e-3, rel=0.1) and q["climb_pull"] < 0.85 * q["pull"]
    rows = {r["part"]: r["margin"] for r in q["rows"]}
    assert min(rows.values()) >= 1.5 and sum(m < 3 for m in rows.values()) == 2 and all("plates" in k for k, m in rows.items() if m < 3)
    assert 1.5 * q["strike"]["glue"] < q["strike"]["cheek"]


def test_the_model_has_the_propellers_mass_and_place():
    """The spinner, its pins and glue against `hardware.folding_yoke_mass`, and the folded propeller's center of mass against `blades.center_x`, for the chosen blades and smaller ones."""
    for size in (4.7, 4.0):
        params = {**load(FINAL[0]), "propeller_diameter": size * 0.0254}
        parts = {k: (pod.along_shaft(params, shape), m) for k, (shape, m) in pod.propeller(params).items()}
        parts.update({k: (pod.along_shaft(params, shape), parts[k][1]) for k, shape in pod.folded_blades(params).items()})
        yoke = parts["spinner_yoke"][1] + parts["propeller_pins"][1]
        assert hw.folding_yoke_mass == pytest.approx(yoke, abs=0.06e-3) and hw.folding_yoke_mass > yoke  # The rest: glue
        x = sum(cq.Shape.centerOfMass(shape).x * m for shape, m in parts.values()) / sum(m for _, m in parts.values()) - params["x_nose"] * 1e3
        assert float(pod.blades.center_x(params)) * 1e3 == pytest.approx(x, abs=0.3)


def test_the_blades_fold_back_clear_of_the_pod(design):
    """Stopped at any angle, each blade swings back to within 23 deg of the shaft without touching the shell, the spinner or anything else;
    folded any further it would. The elastic lies clear of what stands still. A shim under the motor only takes the spinner's rim farther from the shell."""
    params, _, shapes = design
    if not params["folding_propeller"]:
        pytest.skip("a rigid propeller")
    fixed = [shapes[k] for k in ("pod_shell_top", "pod_shell_bottom", "pod_hatch", "motor_plate", "plate_screws", "spinner_yoke") if k in shapes]
    for stopped in (0.0, 45.0, 90.0):
        assert all(5 < pod.fold_angle(params, stopped + turned) < 23 for turned in (0.0, 180.0)), stopped  # The lower one lies on the belly, which swells from the leaning motor down to the boom
        for name, blade in pod.folded_blades(params, stopped).items():
            assert blade.isValid() and blade.Volume() == pytest.approx(shapes[name].Volume(), rel=1e-3)
            for other in fixed[:-1] if stopped else fixed:  # The spinner turns with them
                assert blade.intersect(other).Volume() < 0.01, (stopped, name)
            assert 0.1 < min(blade.distance(q) for q in fixed[:3]) < 1.2
    for name in ("blade_elastic_top", "blade_elastic_bottom"):
        if name in shapes:
            assert min(shapes[name].distance(shapes[k]) for k in ("pod_shell_top", "motor_plate")) > 0.5
    for lean in pod.shims:
        rim, shim = geo.spinner_diameter * 500, geo.pod_front_radius * 1e3 - pod.shell_wall - pod.plate_fit
        assert pod.shim_least - onp.tan(onp.radians(lean)) * (rim - shim) > 0.3  # [mm] More than `geometry.spinner_gap`, at its thin side too


def test_the_motor_leans_with_all_that_is_square_to_it(design):
    """The shaft leans from where it meets the plate's face, its height over the boom that of the pod's middle, and leans down in front by the design's angle; plate, spinner and the pod's front are square to it, the spinner's gap even all round;
    the bolts' heads and the shaft's end clear the boom."""
    params, parts, shapes = design
    lean = float(params.get("motor_down") or 0.0)
    assert pod.motor_lean(params) == pytest.approx(lean) and (lean == 9.0 or "motor_down" not in params)
    at = onp.array([params["x_nose"] * 1e3, 0.0, geo.motor_z(params) * 1e3])
    ahead = -onp.asarray(geo.motor_turn(params))[:, 0]
    assert ahead == pytest.approx([-onp.cos(onp.radians(lean)), 0.0, -onp.sin(onp.radians(lean))])
    c = shapes["motor"].Center().toTuple() - at  # On the shaft
    assert onp.linalg.norm(onp.cross(c, ahead)) < 0.01 and c @ ahead > 4
    points = lambda name: onp.array([v.toTuple() for v in shapes[name].tessellate(0.02, 0.1)[0]]) - at  # noqa: E731
    front = {name: (points(name) @ ahead).max() for name in ("motor_plate", "pod_shell_top", "pod_shell_bottom")}
    assert front == pytest.approx({name: 0.0 for name in front}, abs=0.02)
    if params["folding_propeller"]:
        rim = points("spinner_yoke")
        aft = rim[rim @ ahead < (rim @ ahead).min() + 0.01]
        assert (aft @ ahead) == pytest.approx(geo.spinner_gap * 1e3, abs=0.01) and onp.ptp(onp.degrees(onp.arctan2(aft[:, 2], aft[:, 1]))) > 300
    assert shapes["motor_bolts"].distance(shapes["boom"]) > 0.3 and shapes["motor_bolts"].distance(shapes["motor_mount"]) > 0.2
    # The mass model has them where they are
    m = d.make_design(params).mass_props["motor"]
    assert onp.linalg.norm(onp.cross(onp.array([m.x_cg, m.y_cg, m.z_cg], dtype=float) * 1e3 - at, ahead)) < 1e-6 and float(m.z_cg) <= geo.motor_z(params)


def test_the_shims_lean_the_shaft_any_way():
    """Each shim is a wedge of its angle that leaves its thinnest layers, goes on the mount's bosses at every quarter turn, clears the plate's windows, and leaves the plate's own screws thread
    enough; both are printed and in the bill, and neither is in the airplane."""
    from feather.cad import bom, jig
    from feather.drawings import sequence

    params = load("feather")
    x = params["x_nose"] * 1e3
    for part, lean in zip(pod.shim_parts(params), pod.shims):
        s, r = part.shape, geo.pod_front_radius * 1e3 - pod.shell_wall - pod.plate_fit
        assert s.isValid() and len(s.Solids()) == 1 and s.BoundingBox().xmax == pytest.approx(x, abs=0.01)
        thick = [s.intersect(cq.Solid.makeBox(20, 0.1, 40, cq.Vector(x - 20, y, geo.motor_z(params) * 1e3 - 20))).BoundingBox().xlen for y in (-r + 0.3, r - 0.4)]
        assert onp.degrees(onp.arctan((thick[1] - thick[0]) / (2 * r - 0.7))) == pytest.approx(lean, abs=0.05) and min(thick) > 0.55
        grip = pod.plate_screw["length"] - pod.motor_plate - pod.shim_thickness(params, lean)[2]
        assert grip >= 3.0  # [mm] of thread in the mount, as `wing_mount.screw_engagement` asks of M2
        turned = [s.rotate(cq.Vector(0, 0, geo.motor_z(params) * 1e3), cq.Vector(1, 0, geo.motor_z(params) * 1e3), 90 * k) for k in range(4)]
        for t in turned:  # The mount's ring under it all round, the screws' holes open
            for side in (1, -1):
                screw = cq.Solid.makeCylinder(1.0, 30, cq.Vector(x - 20, side * pod.plate_screw_y, geo.motor_z(params) * 1e3), cq.Vector(1, 0, 0))
                assert t.intersect(screw).Volume() < 1e-6
        assert part.frame == "own" and part.printed and part.mass() < 0.15e-3
        # A C: a lead in its middle leaves it through the gap, on the thin side; whole all round but there, and by the ears of both screws
        z, a = geo.motor_z(params) * 1e3, onp.radians(225)
        path = lambda d_, angle: cq.Solid.makeBox(20, r + 5, d_, cq.Vector(x - 15, 0, z - d_ / 2)).rotate(cq.Vector(0, 0, z), cq.Vector(1, 0, z), angle)  # noqa: E731
        assert s.intersect(path(2.5, onp.degrees(a))).Volume() < 1e-6 and 2.5 > 2 * 1.2
        assert all(s.intersect(path(0.5, angle)).Volume() > 0.05 for angle in range(0, 360, 15) if abs(angle - 225) > 14 and angle % 90)
    names = {p.name for p in jig.parts(params)}
    assert {"motor_shim_1deg", "motor_shim_2deg"} <= names and "motor_shim" in " ".join(r["parts"] for r in bom.bom_rows(jig.parts(params)))
    assert not any(p.name.startswith("motor_shim") for p in pod.parts(params)) and pod.shim_parts(load("A_gentle_small")) == []
    last = " ".join(sequence.build_sequence(params, json.loads((ROOT / "designs" / "feather.performance.json").read_text()))[-1][1])
    assert "takes much rudder" in last and "leads through its gap" in last and "thick side (notched) on the side it turns to" in last


def test_the_blades_are_twisted_to_their_pitch():
    """A blade's sections stand at atan(pitch / (2 pi r)) to the propeller's plane; it is widest at a third of the radius, narrow at the
    shank, and reaches the diameter sold. The propeller pulls: turning clockwise from behind, the leading edge is forward."""
    params = load(FINAL[0])
    blade = pod._blade(params)
    x_pin, chords = pod.pin_x(params), {}
    for r in (20.0, 23.6, 28.0, 35.0, 42.0, 49.0):
        cut = blade.intersect(cq.Solid.makeBox(60, 0.02, 60, cq.Vector(x_pin - 30, r - 0.01, geo.motor_z(params) * 1e3 - 30)))
        p = onp.array([v.toTuple() for v in cut.tessellate(0.01)[0]])[:, [0, 2]]
        apart = onp.linalg.norm(p[:, None] - p[None], axis=2)
        a, b = p[onp.array(onp.unravel_index(apart.argmax(), apart.shape))]
        lead, trail = (a, b) if a[1] < b[1] else (b, a)  # The right-hand blade goes down
        chords[r] = apart.max()
        assert lead[0] < trail[0]
        assert onp.degrees(onp.arctan2(trail[0] - lead[0], trail[1] - lead[1])) == pytest.approx(onp.degrees(onp.arctan(2.4 * 25.4 / (2 * onp.pi * r))), abs=1.5), r
    assert max(chords, key=chords.get) == 23.6 and chords[23.6] == pytest.approx(13.0, abs=0.2) and chords[49.0] < 9
    assert blade.BoundingBox().ymax == pytest.approx(4.7 * 25.4 / 2, abs=0.8)


def _facets(solid, longest=3.0):
    """The boxes [mm] (N, 2, 3) of the facets of a solid's surface, each split until no edge is over `longest`, 0.05 wider all round than they are: the surface is in them."""
    points, faces = solid.tessellate(0.03, 0.3)
    todo, done = onp.array([v.toTuple() for v in points])[onp.array(faces)], []
    while len(todo):
        edges = onp.linalg.norm(todo - onp.roll(todo, -1, axis=1), axis=2)
        long = edges.max(axis=1) > longest
        done.append(todo[~long])
        todo, k = todo[long], edges[long].argmax(axis=1)
        i = onp.arange(len(todo))
        p, q, r = todo[i, k], todo[i, (k + 1) % 3], todo[i, (k + 2) % 3]
        todo = onp.vstack([onp.stack([p, (p + q) / 2, r], axis=1), onp.stack([(p + q) / 2, q, r], axis=1)])
    t = onp.vstack(done)
    return onp.stack([t.min(axis=1) - 0.05, t.max(axis=1) + 0.05], axis=1)


def _apart(p, q) -> bool:
    """Whether two solids are surely apart: no facet's box of one meets one of the other's, and neither is inside the other. (The CAD's own distance between two lofts takes 10 s.)"""
    from scipy.spatial import cKDTree

    A, B = p.BoundingBox(), q.BoundingBox()
    for a, b in ((A, B), (B, A)):
        if a.xmin >= b.xmin and a.xmax <= b.xmax and a.ymin >= b.ymin and a.ymax <= b.ymax and a.zmin >= b.zmin and a.zmax <= b.zmax:
            return False
    a, b = _facets(p), _facets(q)
    reach = sum(onp.linalg.norm(onp.ptp(c, axis=1), axis=1).max() / 2 for c in (a, b))
    near = cKDTree(a.mean(axis=1)).sparse_distance_matrix(cKDTree(b.mean(axis=1)), reach, output_type="ndarray")
    a, b = a[near["i"]], b[near["j"]]
    return not onp.any(onp.all((a[:, 0] <= b[:, 1]) & (b[:, 0] <= a[:, 1]), axis=1))


def shared(a, b) -> float:
    """The volume [mm^3] that two shapes share, solid by solid: a boolean of whole compounds whose pieces touch one another comes out null, or crashes OpenCASCADE.
    Solids whose boxes are apart, then those that are themselves apart, are not intersected; an invalid one is mended first, or fails here."""
    total = 0.0
    for p in a.Solids():
        for q in b.Solids():
            if _near(p, q) and not _apart(p, q):
                p_, q_ = (s if s.isValid() else s.fix() for s in (p, q))
                assert p_.isValid() and q_.isValid(), "an invalid solid"
                total += p_.intersect(q_).Volume()
    return total


def _untucked(part, shape, d_):
    """A half of the shell, `d_` [mm] on its way off: its front swings out, past the spinner (`pod.half_tilts`), then it is drawn forward out of the cone, then away."""
    up = {"pod_shell_top": 1, "pod_shell_bottom": -1}[part]
    points = onp.array([v.toTuple() for v in shape.tessellate(0.1)[0]])
    rear = points[points[:, 0] > points[:, 0].max() - 0.5]
    pivot = cq.Vector(rear[:, 0].max(), 0, (rear[:, 2].min() + rear[:, 2].max()) / 2)
    out = shape.rotate(pivot, pivot + cq.Vector(0, 1, 0), min(d_, 8.0) / 8.0 * pod.half_tilts[up] * up)
    return out.translate(cq.Vector(-min(max(d_ - 8.0, 0.0) / 2, pod.half_drawn), 0, up * max(d_ - 16.0, 0.0)))


@pytest.mark.parametrize("name", FINAL)
def test_the_pod_goes_together_in_the_sequences_order(name):
    """Each part of the pod moves into its place, in the build sequence's order and from the side it says, past everything
    already there; with the shell's top off, the brick lifts out and nothing lies over the pushrods, which are in by then."""
    from feather.drawings import sequence

    params = load(name)
    shapes = {n: s for p in assembly.fuselage_parts(params) for n, s in assembly.placed(params, p)}
    tail_, up, down, ahead = (1, 0, 0), (0, 0, 1), (0, 0, -1), tuple(-onp.asarray(geo.motor_turn(params))[:, 0])  # Along the shaft
    length = params["x_tail"] * 1e3 - pod.boom_front(params)
    order = [("avionics_mount", tail_), ("pod_tail_cone", tail_), ("wing_mount", tail_), ("motor_plate", ahead), ("motor", ahead), ("motor_bolts", None), ("plate_screws", ahead), ("brick", up), ("pod_shell_bottom", down),
             ("pushrod_right", None), ("pushrod_left", None), ("pushrod_wire_front_right", None), ("pushrod_wire_front_left", None), ("battery_shelf", up), ("pod_shell_top", up), ("battery_plug", up), ("battery", up), ("pod_hatch", up)]
    there = ["motor_mount", "boom"]
    for part, way in order:
        far = (0.0,) if way is None else (0.0, 0.3, 1.0, 3.0, 8.0, 16.0, 30.0, 45.0) if way != tail_ else (0.0, 1.0, 20.0, 100.0, 0.5 * length, length)
        tucked = part in ("pod_shell_bottom", "pod_shell_top")  # Turned about the end that is tucked in, then drawn out of it
        for d_ in far:
            moved = _untucked(part, shapes[part], d_) if tucked else shapes[part] if way is None else shapes[part].translate(cq.Vector(*(d_ * w for w in way)))
            for other in there:
                if _near(moved, shapes[other]):
                    assert shared(moved, shapes[other]) < 0.05, (part, d_, other)  # mm^3
            if part == "pod_shell_top":  # In the field it comes off with the propeller on
                assert not _near(moved, shapes["spinner_yoke"]) or shared(moved, shapes["spinner_yoke"]) < 0.05, d_
        there.append(part)
    # The same order in words
    steps = " ".join(step for _, steps in sequence.build_sequence(params) for step in steps)
    words = ["Motor mount on the boom", "slide on the avionics mount", "then the shell's tail cone", "and the wing mount", "Motor's plate on the mount", "Brick on the tray", "Shell, bottom half", "Shell, top half",
             "Lead the rods from behind through the wing mount's passages", "Shelf on the tray", "Lay the hatch in the shell's top", "Shell's top on", "In: fingers clear", "Shut the hatch"]
    at = [steps.index(w) for w in words]
    assert at == sorted(at)
    # Both halves of the shell reach the boom behind, and close on each other
    top, bottom, cone, whole = shapes["pod_shell_top"], shapes["pod_shell_bottom"], shapes["pod_tail_cone"], pod.pod_shell(params).val()
    seam = 0.4 * 2 * onp.pi * 9 * pod.tongue_gap + 25.0  # Between the halves and the cone, and the two screws' heads [mm^3]
    assert whole.cut(top).cut(bottom).cut(cone).Volume() < seam
    # Neither half comes off without its screw: straight out it meets the cone
    assert top.translate(cq.Vector(0, 0, 1)).intersect(cone).Volume() > 0.5 and bottom.translate(cq.Vector(0, 0, -1)).intersect(cone).Volume() > 0.5
    # The cone ends as a plain ring, and its holes are closed all round
    ring = cone.intersect(cq.Solid.makeBox(1.0, 50, 50, cq.Vector(pod.shell_end(params) - 1.0, -25, -35)))
    r_in = pod.boom_radius(params, pod.shell_end(params))
    assert ring.Volume() == pytest.approx(onp.pi * ((r_in + pod.shell_wall) ** 2 - r_in**2), rel=0.3)
    x0, _, x1, x2 = pod.tail_cone_range(params)
    assert cone.BoundingBox().xmin + 1 < x1 < x2 < cone.BoundingBox().xmax - 1
    end = cq.Solid.makeBox(0.3, 50, 50, cq.Vector(pod.shell_end(params) - 0.6, -25, -35))
    assert pod.boom(params).distance(whole.intersect(end)) < 2 * pod.clearance


def test_screws_and_wires_are_in_the_bill(design):
    from feather.cad import bom

    params, parts, _ = design
    if pod.has_spar_tube(params):
        pytest.skip("the wing of before 2026-12-27 is glued on its tube's sockets")
    bill = " ".join(r["parts"] + r["stock"] for r in bom.bom_rows(parts))
    for word in ("wing_screw_front", "wing_insert_rear", "root_block", "M3 x", "battery_velcro", "hook and loop", "hatch_hinge", "hatch_tab", "cell_tongue", "BT2.0 plug", "belly_glass", "blade_elastic", "shell_screws", "brick_lead"):
        assert word in bill, word
    assert [r["quantity"] for r in bom.bom_rows(parts) if "blade_elastic" in r["parts"]] == [1]  # One loop, drawn as two arcs
    bought = " ".join(r["parts"] + r["size_mm"] for r in bom.tools(params))
    for word in ("transmitter", "charger", "hobby knife", "2 of", "M2 tap", "small weights"):
        assert word in bought, word
    assert any("slow epoxy" in r["parts"] and "horns" in r["stock"] for r in bom.consumables(params))
    (boom,) = [r for r in bom.bom_rows(parts) if r["group"] == "boom"]
    assert boom["kind"] == "bought"


def test_print_placements(design):
    """Each printed part sits on the bed (lowest point at z = 0), turned without reflection; the horns stand on
    their feet as `tail.vtail_horn_flat` draws them."""
    params, parts, _ = design
    for part in parts:
        if isinstance(part, SolidPart) and part.printed:
            m = part.print_placement
            assert onp.allclose(m[:3, :3] @ m[:3, :3].T, onp.eye(3)) and onp.linalg.det(m[:3, :3]) > 0, part.name
            bed = assembly.move(assembly.part_shape(part), m)
            assert bed.BoundingBox().zmin == pytest.approx(0, abs=1e-6), part.name
    horn = {p.name: p for p in parts}["vtail_horn_right"]
    flat = tail.vtail_horn_flat(params).val().translate(cq.Vector(0, 0, -tail.horn_base(params)))
    on_bed = assembly.move(horn.shape.val(), horn.print_placement)
    assert on_bed.cut(flat).Volume() < 1e-3 * flat.Volume()


def test_mass_check(design):
    """Bought parts carry the model's masses exactly; the shell, boom, tail sheet and adapter match the model's to
    within what each row explains; the whole within 3 %."""
    params, parts, _ = design
    rows = {group: (cad, model) for group, cad, model, _ in assembly.mass_check(params, parts)}
    for group in ("motor", "motor bolts", "brick", "battery"):
        assert rows[group][0] == pytest.approx(rows[group][1], rel=1e-9), group
    for group, tolerance in (("boom", 0.01), ("propeller", 0.02), ("pod shell and hatch", 0.1), ("V-tail sheet (core and skins)", 0.1), ("tail adapter and its straps", 0.2)):
        assert rows[group][0] == pytest.approx(rows[group][1], rel=tolerance), group
    assert rows["V-tail tape hinges"][0] < rows["V-tail tape hinges"][1]
    cad, model = (sum(v[i] for v in rows.values()) for i in (0, 1))
    assert cad == pytest.approx(model, rel=0.03)


def test_balances_where_the_model_does():
    """The parts outside the wing, where the CAD has them, move the airplane's CG by less than 1 mm from the model's, and none by more than half of that: once the model had the mounts and the wires 84 mm too
    far aft, 8 mm of CG. The same with the body slid under the wing: each part goes with what it is fixed to."""
    saved = load("feather")
    for by in (0.0, 0.015):
        params = {**saved, **{k: saved[k] + by for k in ("x_nose", "x_tail", "ballast_x")}}
        balance = assembly.balance_check(params)
        shift, whole = balance.pop("shift"), float(d.make_design(params).mass_props_TOGW.mass)
        assert abs(shift) < 0.7e-3, by  # The wing's own parts differ by 0.7 mm more
        for name, (cad, x, model, x_model) in balance.items():
            assert abs(cad * (x - x_model)) / whole < 0.5e-3, (name, by, x, x_model)
            assert cad == pytest.approx(model, abs=0.7e-3), name


def test_mounts_match_the_model_on_the_2023_design():
    """hardware.pod_mass holds the 2023 design's prints: the CAD's mounts are within 5 % of them there."""
    params = load("design_2023")
    mounts = sum(pod.printed_mass(*pod.pod_parts(params)[k]) for k in ("motor_plate", "motor_mount", "avionics_mount", "battery_shelf", "wing_mount"))
    assert mounts == pytest.approx(hw.pod_mass - assembly.pod_wires_mass, rel=0.05)


def test_assembly_places_wing_half_parts(tmp_path):
    """A wing-half part goes on the right half turned by the dihedral, its twin mirrored on the left; FlatParts are
    extruded and placed; StockParts swept; the STEP holds every instance, named."""
    params = load("feather")
    rib = FlatPart(name="test_rib", group="rib", material="balsa", thickness=0.8, density=96.0,
                   outline=onp.array([(0, 0), (100, 0), (100, 5), (0, 5)], dtype=float),
                   placement=onp.array([[1.0, 0, 0, 0], [0, 0, -1, 300], [0, 1, 0, 0], [0, 0, 0, 1]]))
    cap = StockPart(name="test_cap", group="spar_cap", material="carbon", stock="strip 0.3 x 3 mm", section=(3.0, 0.3),
                    density=1550.0, path=onp.array([(70.0, 0, 5), (70.0, 500, 5), (75.0, 900, 4)]),
                    up=onp.array([(0, 0, 1.0)] * 3))
    instances = dict(sum((assembly.placed(params, p) for p in (rib, cap)), []))
    assert set(instances) == {"test_rib", "test_rib_mirror", "test_cap", "test_cap_mirror"}
    c = instances["test_rib"].Center()
    dihedral = onp.radians(params["wing_dihedral"])
    y = 300 - 0.4  # The rib's mid-plane, along the half's span
    assert (c.x, c.y, c.z) == pytest.approx((50.0, y * onp.cos(dihedral) - 2.5 * onp.sin(dihedral),
                                             y * onp.sin(dihedral) + 2.5 * onp.cos(dihedral)), abs=1e-6)
    m = instances["test_rib_mirror"].Center()
    assert (m.x, m.y, m.z) == pytest.approx((c.x, -c.y, c.z))
    assert instances["test_cap"].Volume() == pytest.approx(cap.length() * 0.9, rel=0.01)
    parts = assembly.fuselage_parts(params) + [rib, cap]
    step = assembly.write_step(assembly.make_assembly(params, parts), tmp_path / "assembly.step")
    imported = cq.importers.importStep(str(step))
    expected = sum(len(assembly.part_shape(p).Solids()) * (2 if p.mirrored_twin else 1) for p in parts)
    assert len(imported.solids().vals()) == expected
