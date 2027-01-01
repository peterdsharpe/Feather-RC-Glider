"""The design package (make_package.py): the 3D view's meshes, the folder, and the analyses at a design's own speeds."""

import ast
import base64
import copy
import dataclasses
import html
import json
import re
from pathlib import Path

import numpy as np
import pytest

import make_explorer
import make_package
import optimize
from feather import design as d
from feather.analysis import structures

ROOT = Path(__file__).resolve().parents[1]
DESIGN = ROOT / "tests" / "data" / "design_2026.json"


@pytest.fixture(scope="module")
def saved():
    return d.load_params(DESIGN), json.loads(DESIGN.with_suffix(".performance.json").read_text())


def test_simplified_outline_keeps_its_shape():
    circle = 20 * np.stack([np.cos(a := np.linspace(0, 2 * np.pi, 400, endpoint=False)), np.sin(a)], axis=1)
    thin = make_package._simplified(circle, 0.05)
    assert 20 < len(thin) < 80
    assert np.ptp(thin, axis=0) == pytest.approx([40, 40], abs=0.1)
    square = np.array([(0, 0), (5, 0), (10, 0), (10, 10), (0, 10), (0, 5)], dtype=float)
    assert {tuple(q) for q in make_package._simplified(square, 0.05)} >= {(0, 0), (10, 0), (10, 10), (0, 10)}


def _unpacked(mesh):
    """[(points [mm], triangles)] of the page's `mesh` (`make_explorer.pack_mesh`)."""
    raw, out = base64.b64decode(mesh["bytes"]), []
    for q in mesh["parts"]:
        points = np.frombuffer(raw, "<u2", 3 * q["n"][0], q["at"][0]).reshape(-1, 3)
        faces = np.frombuffer(raw, "<u2" if q["n"][0] < 65536 else "<u4", q["n"][1], q["at"][1]).reshape(-1, 3).astype(int)
        out.append((1e3 * (np.array(q["low"]) + q["step"] * points), faces))
    return out


def _open_edges(faces):
    """How many of the triangles' edges do not run once each way: none, if they close a body."""
    ways = {}
    for a, b in np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]):
        ways[a, b] = ways.get((a, b), 0) + 1
    return sum(ways.get((b, a), 0) != n for (a, b), n in ways.items())


def _volume(points, faces):
    p, q, r = (points[faces[:, k]] for k in range(3))
    return np.sum(np.cross(p, q) * r) / 6


def test_part_mesh_sits_where_the_cad_puts_it():
    pytest.importorskip("cadquery")
    from feather.cad import assembly
    from feather.cad.parts import FlatPart, StockPart

    params = dict(wing_dihedral=11.0)
    cap = StockPart(name="cap", group="spar_cap", material="carbon", stock="strip", section=(3.0, 0.3), density=1500.0,
                    path=np.array([(80.0, 0, 5), (78, 400, 5), (70, 800, 3)]))
    place = np.array([(1, 0, 0, 0), (0, 0, 1, 200), (0, 1, 0, 0), (0, 0, 0, 1)], dtype=float)
    rib = FlatPart(name="rib", group="rib", material="balsa", thickness=0.8, density=100.0, outline=np.array([(0, 0), (150, 0), (150, 6), (0, 8)], dtype=float), placement=place)
    tabbed = dataclasses.replace(rib, outline=np.array([(0, 0), (40, 0), (40, -9), (44, -9), (44, 0), (150, 0), (150, 6), (0, 8)], dtype=float),
                                 marks=[np.array([(40.0, 0), (44, 0)])])
    band = StockPart(name="band", group="fastening", material="rubber", stock="loop", section=(1.1, 0.8), density=1e3,
                     path=np.array([(0.0, 0, 0), (0, 0, 20), (30, 0, 20), (30, 0, 20)]), mirrored_twin=False, frame="airplane")
    line = dataclasses.replace(band, name="line", section=(0.4,))
    strip = np.stack([[(0, y, 0), (30, y, 4), (60, y, 0), (60, y, -0.4), (30, y, 3.6), (0, y, -0.4)] for y in (0.0, 100, 300)])
    sheet = FlatPart(name="sheet", group="dbox", material="balsa", thickness=0.4, density=100.0, outline=np.array([(0, 0), (300, 0), (300, 60), (0, 60)]), formed=strip)
    points, _ = make_package.part_mesh(params, band)  # Up its own section's axis, and a point twice
    assert np.all(np.isfinite(points)) and np.ptp(points[:, 2]) == pytest.approx(20, abs=1.2)
    for part in (cap, rib):
        points, faces = make_package.part_mesh(params, part)
        box = assembly.placed(params, part)[0][1].BoundingBox()  # The right half's
        assert points.min(axis=0) == pytest.approx([box.xmin, box.ymin, box.zmin], abs=0.3)
        assert points.max(axis=0) == pytest.approx([box.xmax, box.ymax, box.zmax], abs=0.3)
    assert np.ptp(make_package.part_mesh(params, tabbed)[0], axis=0) == pytest.approx(np.ptp(make_package.part_mesh(params, rib)[0], axis=0), abs=1e-6)  # As it flies

    view = make_package.cad_mesh(params, [cap, rib, band, line, sheet])
    json.dumps(view, allow_nan=False)
    assert [(q["name"], q.get("mirror"), q["look"]) for q in view["parts"]] == [("cap", True, "carbon"), ("rib", True, "balsa"), ("band", False, "rubber"), ("line", False, "rubber"), ("sheet", True, "balsa")]
    for part, (points, faces) in zip((cap, rib, band, line, sheet), _unpacked(view)):
        assert points == pytest.approx(make_package.part_mesh(params, part)[0][_nearest(points, make_package.part_mesh(params, part)[0])], abs=0.02), part.name
        assert _open_edges(faces) == 0 and _volume(points, faces) > 0, part.name  # Closed, its faces outward: a section shows what is cut
    assert _volume(*_unpacked(view)[1]) == pytest.approx(150 * 7 * 0.8, rel=1e-3)


def _nearest(points, among):
    return np.argmin(np.linalg.norm(points[:, None] - among[None], axis=2), axis=1)


def test_the_view_of_a_whole_design(gentle):
    """Every part closed and with its row of the bill; the propeller's states move together; and nothing overlaps along x, the
    exploded pod's axis, that did not before."""
    pytest.importorskip("cadquery")
    from feather import drawings
    from feather.cad import bom, package

    params, _ = gentle
    parts, _ = drawings.package_parts(params)
    flown = [p for p in parts if not package.is_tooling(p)]
    if not any(getattr(p, "state", None) for p in flown):  # Until the propeller has both: a stand-in for the folded one
        for p in [p for p in flown if "blade" in p.name]:
            p.state = "open"
            flown.append(copy.copy(p))
            flown[-1].state = "folded"
    rows = bom.bom_rows(parts)
    view = make_package.cad_mesh(params, flown, rows)
    assert len(view["parts"]) == len(flown) and len(view["bytes"]) < 2e6  # A part each, in under 2 MB
    for q, (points, faces) in zip(view["parts"], _unpacked(view)):
        if q["name"] != "film_top":  # A surface
            assert _open_edges(faces) == 0 and _volume(points, faces) > 0, q["name"]
        assert rows[int(q["row"]) - 1]["group"] == next(p.group for p in flown if p.name == q["name"]), q["name"]
    blades = [q for q in view["parts"] if q["name"].startswith("propeller_blade")]
    assert all(q["explode"][2] == 0 for q in view["parts"] if q["name"].startswith("blade_elastic"))  # It goes with them, ahead
    assert {q["state"] for q in blades} == {"open", "folded"} and len({tuple(q["explode"]) for q in blades}) == 1
    assert {q["place"] for q in view["parts"]} == {"wing", "boom", "pod", "tail"}


# Of each part by its name: the group that it is shown with, its place, and its look
SEEN = [
    (r"rib_\d+_(nose|tail)$|riblet_", "Ribs and riblets", "wing", "balsa"), (r"rib_(cap|joint)_", "Ribs and riblets", "wing", "carbon"),
    (r"spar_cap_|le_rod|te_(strip|splice)_", "Spar, leading and trailing edge", "wing", "carbon"), (r"dihedral_brace", "Spar, leading and trailing edge", "wing", "aluminium"),
    (r"web_|le_strip|.*gusset|root_fillet", "Spar, leading and trailing edge", "wing", "balsa"), (r"dbox_", "D-box sheets", "wing", "balsa"), (r"film_", "Film", "wing", "film"),
    (r"vtail_(fixed|ruddervator)_(left|right)$", "V-tail", "tail", "foam"), (r"vtail_(.*_skin|strap_.*)$", "V-tail", "tail", "glass"), (r"vtail_hinge_tape_", "V-tail", "tail", "film"),
    (r"vtail_horn_", "Printed parts", "tail", "print"), (r"vtail_mount", "Printed parts", "tail", "foamed print"),
    (r"pushrod_guide_", "Printed parts", "boom", "print"), (r"pushrod_wire_", "Boom and pushrods", "boom", "steel"), (r"pushrod_|boom$", "Boom and pushrods", "boom", "carbon"),
    (r"wing_mount", "Printed parts", "boom", "foamed print"), (r"root_block", "Printed parts", "wing", "foamed print"),
    (r"motor_(plate|mount)", "Printed parts", "pod", "print"), (r"avionics_mount|battery_shelf", "Printed parts", "pod", "foamed print"), (r"pod_|belly_glass", "Pod shell", "pod", "foamed print"), (r"hatch_", "Pod shell", "pod", "film"),
    (r"wing_screw_", "Screws, inserts and elastic", "wing", "plastic"), (r"wing_insert_", "Screws, inserts and elastic", "boom", "brass"),
    (r".*_screws", "Screws, inserts and elastic", "pod", "plastic"), (r"motor_bolts", "Screws, inserts and elastic", "pod", "steel"),
    (r"blade_elastic_", "Screws, inserts and elastic", "pod", "rubber"), (r"battery_velcro", "Motor, battery and electronics", "pod", "soft foam"), (r"cell_tongue", "Motor, battery and electronics", "pod", "film"),
    (r"motor$", "Motor, battery and electronics", "pod", "aluminium"), (r"brick$", "Motor, battery and electronics", "pod", "board"), (r"battery$", "Motor, battery and electronics", "pod", "cell"),
    (r"propeller_blade_|antenna_sleeve|battery_plug", "Motor, battery and electronics", "pod", "plastic"), (r"spinner_yoke", "Motor, battery and electronics", "pod", "print"), (r"propeller_pins", "Motor, battery and electronics", "pod", "steel"),
    (r"brick_lead|cell_lead|antenna$", "Motor, battery and electronics", "pod", "wire"),
]


def test_each_part_has_its_group_place_and_look():
    """Of the design's CAD, by `SEEN`; and what the view does not know is an error, not a guess."""
    pytest.importorskip("cadquery")
    from feather import drawings
    from feather.cad import package

    parts, _ = drawings.package_parts(d.load_params(ROOT / "designs" / "feather.json"))
    flown = [p for p in parts if not package.is_tooling(p)]
    assert {p.name: make_package.in_view(p) for p in flown} == {p.name: next((q[1:] for q in SEEN if re.match(q[0], p.name)), "add it to SEEN") for p in flown}
    for change in (dict(group="strap"), dict(material="unobtainium")):
        with pytest.raises(ValueError, match="add it to IN_VIEW or LOOKS"):
            make_package.in_view(dataclasses.replace(flown[0], **change))


def test_the_viewer_uses_what_the_bundle_has():
    """explorer/viewer.js takes from three.js just what vendor/three-entry.js exports, and knows each look that the parts have."""
    viewer, entry = (make_explorer.SOURCE / "viewer.js").read_text(), (make_explorer.SOURCE / "vendor" / "three-entry.js").read_text()
    exported = {n for names in re.findall(r"export \{(.*?)\}", entry, re.S) for n in re.findall(r"\w+", names)}
    assert set(re.findall(r"\bT\.([A-Z]\w+)", viewer)) == exported
    looks = set(re.findall(r"^    '?([\w ]+)'?: \{ color:", viewer, re.M))
    assert set(make_package.LOOKS.values()) <= looks


def _slab(**boxes):
    """The 3D view's data of boxes, {name: (low corner, high corner) [m]}; of none, one slab, 200 x 600 x 10 mm."""
    faces = [(0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5), (0, 4, 5), (0, 5, 1), (2, 3, 7), (2, 7, 6), (0, 2, 6), (0, 6, 4), (1, 5, 7), (1, 7, 3)]
    boxes = boxes or dict(slab=((0, -0.3, 0), (0.2, 0.3, 0.01)))
    return make_explorer.pack_mesh([dict(name=name, group="g", look="balsa", points=np.array([(x, y, z) for x in (a[0], b[0]) for y in (a[1], b[1]) for z in (a[2], b[2])]),
                                         faces=faces, explode=(0, 0, 0)) for name, (a, b) in boxes.items()])


def test_a_picture_of_the_view(tmp_path):
    """make_renders.py draws the parts where they are, and leaves the rest of the picture transparent."""
    import make_renders

    try:
        make_renders.browser()
    except SystemExit:
        pytest.skip("No Chromium here")
    image = pytest.importorskip("PIL.Image")
    (tmp_path / "slab.png").write_bytes(make_renders.render(_slab(), dict(slab=dict(view="top", width=300, height=150, ortho=True)))["slab"])
    alpha = np.asarray(image.open(tmp_path / "slab.png"))[:, :, 3] > 250
    rows, columns = np.flatnonzero(alpha.any(axis=1)), np.flatnonzero(alpha.any(axis=0))
    assert np.ptp(columns) / np.ptp(rows) == pytest.approx(3, rel=0.03) and np.ptp(columns) == pytest.approx(300 / 1.1, abs=4)


# A viewer of `mesh` in a browser, moved by the events that a hand makes: `hand` gives them; `at(point)` is where a point [mm] shows [px]
HAND = """(() => {
  const mesh = %s, el = document.createElement('div'), out = {};
  document.body.append(el); el.style.width = '420px'; document.body.style.background = '#fff';
  const v = new FeatherViewer(el, mesh), st = v.stage, pane = v.stageEl, box = () => pane.getBoundingClientRect(), key = k => pane.dispatchEvent(new KeyboardEvent('keydown', { key: k, bubbles: true }));
  Object.assign(pane.style, { height: '300px', minHeight: 0 }); v.resized();
  let time = 0;
  const rest = (n = 200) => { do { v.tick(time += 16); } while (v.frame && --n > 0 && (cancelAnimationFrame(v.frame), true)); };
  const at = p => { const q = st.seen(p, v.here); return [(1 + q.x) / 2 * st.size[0], (1 - q.y) / 2 * st.size[1]]; };
  const send = (type, [x, y], buttons, o) => pane.dispatchEvent(new PointerEvent(type, { clientX: box().left + x, clientY: box().top + y, buttons, button: buttons === 2 ? 2 : 0, pointerId: 1, pointerType: 'mouse', bubbles: true, cancelable: true, ...o }));
  const drag = ([x, y], [dx, dy], buttons = 1, each = () => {}) => { send('pointerdown', [x, y], buttons); for (let k = 1; k <= 20; k++) { send('pointermove', [x + dx * k / 20, y + dy * k / 20], buttons); rest(1); each(); } send('pointerup', [x + dx, y + dy], buttons); };
  const wheel = ([x, y], dy, n = 1) => { for (let k = 0; k < n; k++) pane.dispatchEvent(new WheelEvent('wheel', { clientX: box().left + x, clientY: box().top + y, deltaY: dy, cancelable: true })); };
  const click = p => { const t = performance.now(); while (performance.now() - t < 360); send('pointerdown', p, 1); send('pointerup', p, 0, { button: 0 }); rest(); }; // (Slower than a double click)
  const point = (x, y, z) => new THREE.Vector3(x, y, z), away = (p, q) => Math.hypot(p[0] - q[0], p[1] - q[1]);
  rest();
  %s
  v.dispose();
  return out;
})()"""


def _by_hand(mesh, script):
    import make_renders

    try:
        make_renders.browser()
    except SystemExit:
        pytest.skip("No Chromium here")
    return make_renders.evaluate(HAND % (json.dumps(mesh).replace("</", "<\\/"), script), "--window-size=900,900")


@pytest.mark.parametrize("ortho", [False, True])
def test_the_view_turns_about_what_it_is_held_at(ortho):
    """At the left wingtip: a drag with the right button and the wheel keep what is under the pointer under it; a turn leaves it where it is, through 90 deg and
    over the top, also if it begins while the wheel's motion still runs; then the keys turn about it too, and so does a drag that begins near it, on nothing."""
    seen = _by_hand(_slab(wing=((0, -0.7, 0), (0.15, 0.7, 0.01)), pod=((-0.2, -0.02, -0.05), (-0.05, 0.02, -0.01))), """
  let tip = point(75, -690, 10); const start = (v.actions.ortho(%s), rest(), at(tip));
  drag(start, [-80, -40], 2); out.moved = away(at(tip), [start[0] - 80, start[1] - 40]);
  let p = at(tip).map(Math.round), worst = 0; tip = st.pick(p[0] / st.size[0] * 2 - 1, 1 - 2 * p[1] / st.size[1]).point; // (The wheel's events are at whole pixels)
  const held = () => { worst = Math.max(worst, away(at(tip), p)); };
  wheel(p, -240, 4); for (let k = 0; k < 9; k++) { rest(1); held(); } out.zoomed = worst; // Not yet at rest
  worst = 0; p = at(tip); const az = v.here.az, rate = 200 / st.size[1];
  out.near = v.here.distance;
  drag(p, [90 / rate, 30], 1, held); out.turned = [worst, Math.abs(v.here.az - az)];
  drag(p, [20, 200], 1, held); out.above = [worst, v.here.el];
  key('ArrowLeft'); key('ArrowDown'); for (let k = 0; k < 9; k++) { rest(1); held(); } rest(); out.keys = [worst, v.here.el];
  const beside = st.seen(point(75, -700, 5), v.here).x < st.seen(tip, v.here).x ? -25 : 25; drag([p[0] + beside, p[1]], [40, -40], 1); out.beside = away(at(tip), p);
  const g = v.goal; out.about = g.about.distanceTo(tip);
  wheel(at(tip), -240, 40); rest(); out.closest = v.here.distance;""" % json.dumps(ortho))
    assert max(seen["moved"], seen["zoomed"], seen["turned"][0], seen["above"][0], seen["keys"][0]) < 0.5, seen
    assert seen["turned"][1] == pytest.approx(90, abs=1.5) and seen["above"][1] == 90 and seen["keys"][1] == 80
    assert seen["about"] < 25 and seen["closest"] < 3.1, seen


def test_a_click_goes_through_what_is_faint():
    """Clicks at one place go from the shell to the core in it and round again. Beside the selected core the shell is drawn as faint as the card's slider says, and a
    click or a turn goes through it; Escape brings all back step by step, and a part selected first and hidden uncovers the core."""
    seen = _by_hand(_slab(shell=((-0.05, -0.03, -0.03), (0.05, 0.03, 0.03)), core=((-0.02, -0.01, -0.01), (0.02, 0.01, 0.01)), wing=((0.2, -0.7, 0), (0.35, 0.7, 0.01))), """
  const name = () => v.selected && v.selected.part.name, q = x => el.querySelector(x), slide = x => { q('[data-do=others]').value = x; q('[data-do=others]').dispatchEvent(new Event('input', { bubbles: true })); rest(); };
  const pixel = p => { const c = v.picture(1), d = c.getContext('2d').getImageData(Math.round(p[0]), Math.round(p[1]), 1, 1).data; return [...d].slice(0, 3); };
  v.select(st.items[0]); v.actions.focus(v.selected); rest(); v.select(null); rest();
  const mid = at(point(0, 0, 0)), by = at(point(0, 25, 25));
  const clicks = []; for (let k = 0; k < 3; k++) { click(mid); clicks.push(name()); }
  out.clicks = clicks;
  out.solid = [st.pick(0, 0).item.part.name, pixel(mid)];
  v.select(st.items[1]); slide(0.4); out.faint = [st.pick(0, 0).item.part.name, pixel(mid), pixel(by), st.others];
  out.about = v.find(0, 0).point.length(); // On the core, not on the shell
  slide(0); out.gone = [pixel(by), pixel([5, 150]), st.through(2 * by[0] / st.size[0] - 1, 1 - 2 * by[1] / st.size[1]).length]; slide(0.4);
  key('Escape'); out.first = [name(), st.others]; key('Escape'); out.second = [name(), st.whole];
  v.select(st.items[0]); key('h'); out.hidden = [st.pick(0, 0).item.part.name, q('[data-do=show]').hidden]; key('Escape'); out.third = [st.pick(0, 0).item.part.name, q('[data-do=show]').hidden];
  v.single(p => p.name === 'core'); rest(); out.alone = [st.pick(0, 0).item.part.name, st.others < 0.3, q('[data-do=show]').hidden]; key('Escape'); out.together = [st.whole, q('[data-do=show]').hidden];""")
    assert seen["clicks"] == ["shell", "core", "shell"]
    assert seen["solid"][0] == "shell" and seen["faint"][0] == "core" and seen["faint"][3] == pytest.approx(0.16)
    assert seen["solid"][1] != seen["faint"][1] and seen["about"] < 25
    blank = np.array(seen["gone"][1])
    assert seen["gone"][0] == seen["gone"][1] and seen["gone"][2] == 0 and 5 < np.abs(np.array(seen["faint"][2]) - blank).max() < 60  # The shell tints the page a little
    assert seen["first"] == ["core", 1] and seen["second"] == [None, None]
    assert seen["hidden"] == ["core", False] and seen["third"] == ["shell", True]
    assert seen["alone"] == ["core", True, False] and seen["together"] == [None, True]


def _simulator(folder, built=True):
    """A simulator (`make_package.SIMULATOR`) whose module is a stand-in without a graphics card: tests/data/simulator_standin.js."""
    folder.mkdir()
    (folder / "page").symlink_to(ROOT / "sim" / "page")
    if built:
        (folder / "dist").mkdir()
        (folder / "dist" / "app.js").write_text((ROOT / "tests" / "data" / "simulator_standin.js").read_text())
        (folder / "dist" / "app_bg.wasm").write_bytes(b"\0asm\1\0\0\0")
        (folder / "dist" / "unpack.js").write_text("window.featherUnpacker = () => Object.assign(async (name, bytes) => bytes.slice(1), { end() {} });")
        (folder / "assets" / "far").mkdir(parents=True)
        (folder / "assets" / "world-a.pack").write_bytes(b"_heights")
        (folder / "assets" / "far" / "b.bin").write_bytes(bytes(range(256)) * 10)
    return folder


def test_the_simulator_as_scripts(tmp_path, monkeypatch):
    """Each of the simulator's files as scripts of at most SCRIPT_BYTES, which together say it again."""
    monkeypatch.setattr(make_package, "SIMULATOR", _simulator(tmp_path / "sim"))
    monkeypatch.setattr(make_package, "SCRIPT_BYTES", 1000)
    about = make_package.simulator(tmp_path)
    parts = {name: (size, scripts) for name, size, scripts, _ in about["parts"]}
    assert parts["far/b.bin"] == (2560, 3) and parts["app.wasm.gz"][1] == 1 and parts["unpack"][1] == 1 and about["bytes"] == sum(q[0] for q in parts.values())
    texts = [(tmp_path / "feather-sim" / "far" / f"b.bin.{k}.js").read_text() for k in range(3)]
    found = [re.fullmatch(r'FEATHER_SIM\.put\("far/b\.bin",(\d),"(.*)"\)', q) for q in texts]
    assert [q[1] for q in found] == ["0", "1", "2"] and b"".join(base64.b64decode(q[2]) for q in found) == bytes(range(256)) * 10
    (tmp_path / "sim" / "assets" / "far" / "b.bin").write_bytes(b"new")
    marks = [{q[0]: q[3] for q in a["parts"]} for a in (about, make_package.simulator(tmp_path))]
    assert [name for name in marks[0] if marks[0][name] != marks[1][name]] == ["far/b.bin"]  # The others need not be loaded anew
    monkeypatch.setattr(make_package, "SIMULATOR", _simulator(tmp_path / "none", built=False))
    with pytest.raises(SystemExit, match="would lose the tab"):  # A package that has it, in a checkout that has not built it
        make_package.simulator(tmp_path)
    assert make_package.simulator(tmp_path / "none") is None


FLY = """
const frames = n => new Promise(done => { const step = () => (n-- > 0 ? requestAnimationFrame(step) : done()); step(); });
const wait = s => new Promise(done => setTimeout(done, 1000 * s));
const key = (k, type = 'keydown') => document.dispatchEvent(new KeyboardEvent(type, { key: k, bubbles: true }));
const $ = q => document.querySelector(q);
async function fly() {
  const out = {};
  document.querySelector('[role=tab][aria-controls=fly]').click();
  out.before = { loaded: !!window.FeatherSimulator, says: $('#fly [data-say]').textContent };
  // A browser that refuses a shader, and one that shows nothing: no dead scene, but a way out
  out.fails = [];
  for (const how of ['refused', 'blank']) {
    window.standInFails = how; $('#fly [data-start]').click();
    for (let k = 0; k < 200 && !$('[data-copy]'); k++) await wait(0.05);
    out.fails.push([$('#fly [data-say]').textContent, $('[data-copy]').dataset.copy, !!$('.fly.flying')]); $('[data-copy]').remove();
  }
  window.standInFails = 'lost'; $('#fly [data-start]').click(); for (let k = 0; k < 200 && $('#fly [data-start]').hidden; k++) await wait(0.05); out.lost_early = [$('#fly [data-say]').textContent, $('#fly [data-start]').textContent, !!$('[data-copy]')];
  Explorer.TABS.fly($('#fly'));
  // A file that does not come, and a tab that is left, while the simulator is being made: nothing of it is left
  window.standInFails = null; const made = window.standIn, append = document.head.append;
  document.head.append = function (s) { s.src = s.src.replace('b.bin', 'gone'); append.call(this, s); }; $('#fly [data-start]').click(); await wait(1); delete document.head.append; out.missing = [$('#fly [data-say]').textContent, !$('#fly [data-start]').hidden];
  $('#fly [data-start]').click(); $('.fly').viewer.dispose(); await wait(1); out.left_early = window.standIn === made && !$('.fly.flying'); Explorer.TABS.fly($('#fly'));
  $('#fly [data-start]').click();
  for (let k = 0; k < 200 && !$('.fly.flying'); k++) await wait(0.05);
  if (!$('.fly.flying')) throw new Error($('#fly').textContent);
  const flight = $('.fly').viewer, sim = window.standIn;
  out.level = sim.level;
  out.files = Object.fromEntries([...sim.files].map(([k, v]) => [k, v.length]));
  key(' '); key(' ', 'keyup'); await frames(3); key('ArrowRight'); key('ArrowDown'); await wait(1); out.keys = sim.sticks.slice(); key('ArrowRight', 'keyup'); key('ArrowDown', 'keyup'); await wait(1); out.let_go = sim.sticks.slice();
  out.instruments = $('.pfd .line').textContent;
  key('p'); out.space = [flight.paused]; key(' '); out.space.push(flight.paused, flight.controls.motor); key(' ', 'keyup'); key('t'); out.gyro = [flight.helped]; key('t'); out.gyro.push(flight.helped); flight.help(2);
  key('f'); await wait(0.5); const card = $('.forces'), box = card.getBoundingClientRect(); out.forces = [card.innerText, sim.forced, box.top >= $('.tell').getBoundingClientRect().bottom && box.bottom <= $('.sticks').getBoundingClientRect().top];
  $('.forces [data-wall=shear]').click(); out.chosen = [sim.forced, JSON.parse(localStorage.getItem('feather-sim.prefs')).wall]; key('f'); out.forces_gone = !$('.forces');
  sim.slow = true; await wait(1); out.slow = $('.slow').textContent; $('.slow button').click(); await wait(1); out.slow_again = !!$('.slow');
  flight.sheet('settings'); out.picture = $('[data-now]').textContent; $('[data-picture=medium]').click(); out.own = [sim.own, JSON.parse(localStorage.getItem('feather-sim.prefs')).picture]; $('[data-picture=""]').click(); flight.shut(); flight.pause(false);

  // The diagrams share the height that there is; each says its value, open or folded; the map keeps the pilot's own zoom
  for (const p of flight.panes) { p.open(true); p.canvas.el.click(); } await wait(0.5); // With all that they teach, too
  const rail = $('.rail'), heights = () => flight.panes.map(p => p.canvas.h);
  out.least = [rail.classList.contains('more'), heights().every((h, k) => h === flight.panes[k].h[0])]; for (const p of flight.panes) p.canvas.el.click(); for (const p of flight.panes.slice(3, 6)) p.open(false); await wait(0.5);
  out.fits = [rail.scrollHeight <= rail.clientHeight, flight.panes.every(p => p.canvas.h >= p.h[0] && p.canvas.h <= p.h[1]), heights().some((h, k) => h > flight.panes[k].h[0]), flight.panes.every(p => p.head.textContent && p.head.textContent === p.value.textContent)];
  $('[data-map="1.4"]').click(); out.zoomed = JSON.parse(localStorage.getItem('feather-sim.prefs')).map; $('[data-map="0"]').click(); out.auto = JSON.parse(localStorage.getItem('feather-sim.prefs')).map;
  const far = [0, 1, 2, 3].map(() => { flight.last += 100; return flight.reach('far', [0, 1], [3], [0, 2])[1]; }); flight.last += 1e5; out.reach = [far, flight.reach('far', [0, 1], [3], [0, 2])[0]];

  // The keys are the flight's again once a panel is closed; the stall lesson brings its own help and its diagram; in the hand there is no speed
  $('.bar [data-sheet=settings]').focus(); flight.sheet('settings'); flight.shut(); flight.pause(false); out.focus = document.activeElement === flight.stage;
  flight.teach('stall'); await frames(20); out.stall = [flight.helped, flight.prefs.help, $('.tell').textContent]; key(' '); key(' ', 'keyup'); await frames(20); out.span = !!flight.t.span; flight.act('leave'); out.left = flight.helped; key(' '); key(' ', 'keyup'); await frames(3);

  // A transmitter that no one has set up: axis 2 turns, axis 0 (its other way round) is the elevator, axis 3 the throttle
  const axes = [0.1, 0, 0, -0.9], pad = { id: 'Transmitter (Vendor: 1)', connected: true, mapping: '', axes, buttons: [] };
  navigator.getGamepads = () => [pad];
  await frames(3); out.unknown = sim.sticks.slice();
  flight.sheet('settings'); $('[data-setup]').click();
  const move = async (k, v, rest) => { axes[k] = v; await wait(1.2); if (rest != null) { axes[k] = rest; await wait(1.2); } };
  await wait(2.4); await move(0, -0.8, 0.1); await move(2, 1, 0); await move(3, 0.9, -0.9); await wait(0.5);
  for (const [k, v] of [[0, 0.9], [2, -1], [3, 0.9], [3, -0.9]]) await move(k, v); axes[0] = 0.1; axes[2] = 0; await frames(3);
  out.asked = $('.sheet .hint') && $('.sheet .hint').textContent;
  $('[data-ready]').click(); flight.shut(); flight.pause(false);
  axes[0] = -0.8; axes[2] = -1; axes[3] = 0; await frames(4); out.pad = sim.sticks.slice();
  axes[0] = 0.1; axes[2] = 0; axes[3] = -0.9; await frames(4); out.pad_rest = sim.sticks.slice();
  out.saved = Object.keys(JSON.parse(localStorage.getItem('feather-sim.devices')));

  flight.teach('glide'); await frames(2); out.lesson = $('.tell').textContent; key(' '); key(' ', 'keyup'); sim.low = true; await wait(6); out.judged = $('.middle').textContent;
  flight.sheet('debrief'); out.debrief = $('.sheet').textContent; flight.shut();
  key('m'); out.full = $('.fly').classList.contains('full'); key('Escape'); out.left_full = $('.fly').classList.contains('full');
  sim.lost = true; await wait(1.5); out.lost = [$('#fly [data-say]').textContent, $('#fly [data-start]').textContent];
  sessionStorage.setItem('so far', JSON.stringify(out)); $('#fly [data-start]').click(); // It loads the page again, and starts by itself
  await new Promise(() => {});
}
async function left(out) {
  for (let k = 0; k < 200 && !$('.fly.flying'); k++) await wait(0.05);
  const flight = $('.fly').viewer, sim = window.standIn;
  out.simpler = sim.level; out.once = localStorage.getItem('feather-sim.once');
  key(' '); key(' ', 'keyup'); await frames(3);
  const drawn = sim.drawn;
  document.querySelector('[role=tab][aria-controls=summary]').click(); await wait(1); out.away = sim.drawn - drawn < 5 && flight.paused;
  await wait(61); out.freed = sim.freed; out.again = !!$('#fly [data-start]');
  return out;
}
const soFar = JSON.parse(sessionStorage.getItem('so far'));
(soFar ? left(soFar) : fly()).catch(e => ({ error: String(e && e.stack || e) })).then(out => { document.body.append(Object.assign(document.createElement('pre'), { id: 'found', textContent: JSON.stringify(out) })); });
"""


def _in_tab_fly(script, tmp_path, monkeypatch, served=False):
    """What `script` puts into <pre id="found"> of the page whose tab "Fly" has a stand-in for the module; a function, for each visit of the same visitor."""
    import functools
    import http.server
    import subprocess
    import threading

    import make_renders

    pytest.importorskip("plotly")
    try:
        browser = make_renders.browser()
    except SystemExit:
        pytest.skip("No Chromium here")
    monkeypatch.setattr(make_package, "SIMULATOR", _simulator(tmp_path / "sim"))
    (tmp_path / "analysis").mkdir()
    V = [2.1, 2.4, 2.8, 3.5, 4.5]
    data = _page_data()
    data["designs"]["x"]["polar"] = dict(speed=V, sink_rate=[0.23, 0.18, 0.2, 0.31, 0.6], LD=[9, 13, 14, 11, 7.5], CL=[0.98, 0.76, 0.55, 0.35, 0.21], elevator=[4, 5, 6, 6, 7])
    (tmp_path / "analysis" / "page.json").write_text(json.dumps(data))
    page = make_package.write_page(tmp_path)
    card = "<script>Object.defineProperty(navigator, 'gpu', { value: { requestAdapter: async () => ({ info: { vendor: 'nvidia' }, limits: { maxTextureDimension2D: 16384 }, __proto__: GPUAdapter.prototype }) } });" \
           "window.GPUAdapter = class { async requestDevice() { let lose; return { lost: new Promise(done => { lose = done; }), lose }; } };" \
           "window.requestAnimationFrame = f => setTimeout(() => f(performance.now()), 16); window.cancelAnimationFrame = clearTimeout;</script>"  # (The browser draws nothing in virtual time)
    page.write_text(page.read_text().replace("<head>", "<head>" + card).replace("</body>", f"<script>{script}</script></body>"))
    address = page.as_uri()
    if served:
        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(http.server.SimpleHTTPRequestHandler, directory=tmp_path))
        threading.Thread(target=server.serve_forever, daemon=True).start()
        address = f"http://127.0.0.1:{server.server_port}/{page.name}"

    def visit():
        run = subprocess.run([browser, "--headless", "--no-sandbox", "--enable-unsafe-swiftshader", f"--user-data-dir={tmp_path}/profile", "--window-size=1400,900", "--virtual-time-budget=200000", "--dump-dom", address],
                             capture_output=True, text=True, timeout=300)
        found = re.search(r'<pre id="found">(.*?)</pre>', run.stdout, re.S)
        assert found, run.stderr[-2000:]
        seen = json.loads(html.unescape(found[1]))
        return seen

    return visit


def test_the_tab_fly(tmp_path, monkeypatch):
    """The tab in a browser, on a stand-in for the module: nothing loads before Start; keys and a transmitter that is set up here move
    the sticks; a lesson is judged; and a tab that is left stands still, then frees the graphics card."""
    seen = _in_tab_fly(FLY, tmp_path, monkeypatch)()
    assert "error" not in seen, seen["error"]
    assert not seen["before"]["loaded"] and "MB" in seen["before"]["says"]
    assert seen["files"] == {"world-a.bin": 7, "far/b.bin": 2560}  # The module's own bytes are gone from it
    for (says, error, flying), what in zip(seen["fails"], ("Validation Error", "one color")):
        assert "Edge may work" in says and "Chrome " in says and what in error and "Mozilla" in error and not flying
    assert seen["least"] == [True, True] and seen["fits"] == [True] * 4 and 5 < seen["zoomed"] < 100 and seen["auto"] is None
    assert 1 == seen["reach"][0][0] < seen["reach"][0][1] < seen["reach"][0][3] < 2.1 and seen["reach"][1] == 0  # Gently, and no farther than the most
    assert seen["focus"] and seen["stall"][:2] == [1, 2] and "prevents stalls" in seen["stall"][2] and seen["span"] and seen["left"] == 2
    assert "graphics driver stopped" in seen["lost_early"][0] and seen["lost_early"][1:] == ["Reload the page", False]
    assert "did not load" in seen["missing"][0] and seen["missing"][1] and seen["left_early"]
    assert "settings are kept" in seen["lost"][0] and seen["lost"][1] == "Reload the page" and seen["simpler"] == "medium" and seen["once"] == "{}"
    assert seen["level"] == ""  # No level of the visitor's own: the module finds one
    assert "plug it in" in seen["slow"] and not seen["slow_again"]  # Said once
    assert "1200 × 700" in seen["picture"] and "nvidia" in seen["picture"] and seen["own"] == ["medium", "medium"]
    assert seen["keys"][:2] == [1, 1] and seen["let_go"][:2] == [0, 0]
    assert "launch" in seen["instruments"] and "sea" in seen["instruments"]
    assert seen["space"] == [True, False, False] and seen["gyro"] == [1, 0]  # Space goes on, without the motor; T: damped, none
    assert all(q in seen["forces"][0] for q in ("10 cm of the curtain: 0.2 N", "+680", "−20", "5 Pa", "16%")) and seen["forces"][1:] == [["lift", "pressure"], True]
    assert seen["chosen"] == [["lift", "shear"], "shear"] and seen["forces_gone"]
    assert seen["unknown"][:2] == [0, 0] and "Move every stick" in seen["asked"]
    assert seen["pad"] == pytest.approx([1, -1, 0.5], abs=0.03) and seen["pad_rest"] == pytest.approx([0, 0, 0], abs=0.03)
    assert seen["saved"] == ["Transmitter (Vendor: 1)"]
    assert "First glide" in seen["lesson"] and "Glided" in seen["judged"] and "asked: at least 14 m" in seen["judged"]
    assert "Mean airspeed" in seen["debrief"] and seen["full"] and not seen["left_full"]
    assert seen["away"] and seen["freed"] and seen["again"]


def test_a_second_visit_loads_no_file_again(tmp_path, monkeypatch):
    """Over http the browser keeps the simulator's files, and the page says so; from a folder (above) it cannot."""
    visit = _in_tab_fly("""(async () => {
  const $ = q => document.querySelector(q), until = async f => { for (let k = 0; k < 3000 && !f(); k++) await fetch('README.txt?' + k); }; // (The browser's time stands still only while it loads)
  location.hash = 'tab=fly'; await until(() => $('[data-say]')); const first = performance.now(); await until(() => /still here/.test($('[data-say]').textContent) || performance.now() > first + 300); const says = $('[data-say]').textContent;
  $('[data-start]').click(); await until(() => $('.fly.flying'));
  const keys = async () => (await (await caches.open('feather-sim')).keys()).length; let n = 0; await until(() => { keys().then(q => { n = q; }); return n > 2; });
  return { says, flying: !!$('.fly.flying'), asked: performance.getEntriesByType('resource').map(r => r.name).filter(n => /feather-sim.*[.]js/.test(n)).length };
})().catch(e => ({ error: String(e) })).then(out => document.body.append(Object.assign(document.createElement('pre'), { id: 'found', textContent: JSON.stringify(out) })));""", tmp_path, monkeypatch, served=True)
    first, second = visit(), visit()
    assert first["flying"] and "Downloads" in first["says"] and first["asked"] > 3
    assert second["flying"] and "still here" in second["says"] and second["asked"] == 2  # The page's own code, and the files' reader


def _page_data():
    """The least that a page.json has."""
    x = dict(name="x", note="</script>", package=dict(what_if=[["Drag of the wing’s airfoils, +20%", "", 0.25, 2.0, None]]), params=dict(folding_propeller=True), geometry=dict(wing=[dict(le=[0, 0.75, 0])]),
             mass=dict(total=0.0704), performance=dict(sink_rate=0.2, climb_rate=1.66))
    return dict(order=["x"], designs=dict(x=x), built="")


@pytest.mark.parametrize("window", [(1700, 1000), (390, 844), (844, 390)])
def test_the_view_full_screen(window):
    """Over the whole page (no click by a person here, so the browser keeps its own full screen back, as an iPhone does): the airplane
    beside its controls, all in the window; folded, the airplane has it all; and Escape gives back the size and the page's place, the view as it was turned."""
    import make_renders

    try:
        make_renders.browser()
    except SystemExit:
        pytest.skip("No Chromium here")
    style = re.search(r"<style>(.*?)</style>", (make_explorer.SOURCE / "page.html").read_text(), re.S)[1]
    seen = make_renders.evaluate("""(() => {
      const [mesh, css] = %s, make = (tag, o) => { const e = Object.assign(document.createElement(tag), o); document.body.append(e); return e; };
      make('style', { textContent: css });
      make('div').style.height = '500px';
      const el = make('div'), v = new FeatherViewer(el, mesh), $ = q => el.querySelector(q), out = {};
      make('div').style.height = '3000px';
      const box = q => { const r = $(q).getBoundingClientRect(); return [r.left, r.top, r.right, r.bottom]; };
      const look = name => (out[name] = { stage: box('.stage'), top: box('.top'), panel: box('.panel'), close: box('[data-do=full]'), about: box('.about'), canvas: [v.canvas.width / v.ratio, v.canvas.height / v.ratio],
        camera: [v.goal.az, v.goal.el, v.goal.distance, ...v.goal.at.toArray()], scroll: scrollY, on: document.elementFromPoint(innerWidth / 2, 2).closest('.viewer') === el });
      scrollTo(0, 400); v.turn(40, 10); v.select(v.stage.items[0]);
      look('page');
      $('[data-do=full]').click(); $('[data-do=full]').click(); look('untouched');
      $('[data-do=full]').click(); look('full');
      v.turn(-70, 5); $('[data-view=top]').click(); $('[data-do=fold]').click(); look('folded');
      $('[data-do=fold]').click(); $('[data-do=explode]').dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape', bubbles: true })); look('left');
      out.window = [innerWidth, innerHeight];
      return out;
    })()""" % json.dumps([_slab(), style]).replace("</", "<\\/"), f"--window-size={window[0]},{window[1]}")
    page, untouched, full, folded, left, size = (seen[k] for k in ("page", "untouched", "full", "folded", "left", "window"))
    assert size == list(window)

    def inside(box, of):
        return box[0] >= of[0] and box[1] >= of[1] and box[2] <= of[2] and box[3] <= of[3] and box[2] > box[0] and box[3] > box[1]

    def apart(a, b):
        return a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1]

    def area(box):
        return (box[2] - box[0]) * (box[3] - box[1])

    for state in (full, folded):
        assert state["on"] and inside(state["close"], [0, 0, *size]) and inside(state["about"], state["stage"]) and apart(state["about"], state["close"])
    assert full["canvas"] == pytest.approx([full["stage"][2] - full["stage"][0], full["stage"][3] - full["stage"][1]], abs=3)
    assert all(inside(full[k], [0, 0, *size]) for k in ("stage", "top", "panel"))
    assert apart(full["stage"], full["top"]) and apart(full["stage"], full["panel"]) and apart(full["top"], full["panel"])
    assert area(full["stage"]) > 0.45 * size[0] * size[1] and area(folded["stage"]) > 0.9 * size[0] * size[1]
    assert {k: left[k] for k in ("stage", "canvas", "scroll", "on")} == {k: page[k] for k in ("stage", "canvas", "scroll", "on")} and not left["on"]
    assert untouched["camera"] == pytest.approx(page["camera"]) and page["scroll"] == 400
    assert left["camera"][:2] == pytest.approx(folded["camera"][:2]) and left["camera"][:2] != pytest.approx(page["camera"][:2])  # Seen from where it was turned to


def test_page_is_one_offline_file(tmp_path, monkeypatch):
    monkeypatch.setattr(make_package, "SIMULATOR", _simulator(tmp_path / "sim", built=False))
    (tmp_path / "analysis").mkdir()
    (tmp_path / "cut").mkdir()
    (tmp_path / "cut" / "mat 1.svg").write_text("<svg/>")
    (tmp_path / "analysis" / "page.json").write_text(json.dumps(_page_data()))
    pytest.importorskip("plotly")
    html = make_package.write_page(tmp_path).read_text()
    assert "three.js r188" in html and "Copyright © 2010-2026 three.js authors" in html and "window.FeatherViewer" in html
    assert not re.search(r"/\*(PLOTLY|THREE|VIEWER|DATA|APP|PACKAGE)\*/", html)
    assert not re.search(r"<(script|link|img)[^>]*(src|href)=[\"']?https?:", html)
    assert html.count("<main>") == html.count("</main>") == 1
    shown = json.loads(re.search(r"window\.FEATHER = (\{.*?\});</script>", html, re.S)[1])
    assert shown["designs"]["x"]["note"] == "</script>"
    assert shown["designs"]["x"]["package"]["files"]["cut"] == ["cut/mat 1.svg"]
    before_scripts = html[: html.index("<script>")]  # What a slow line and a shared link show first
    line = "A peak-performance, 1.50 m, 70 g RC motor-glider"
    assert "<!--" not in html[: html.index("<style>")] and "<title>Feather by Peter Sharpe</title>" in html and f'name="description" content="{line}"' in html
    assert 'property="og:image" content="https://' in before_scripts
    top = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", html[html.index("<main>") : html.index('<div role="tablist"')])).strip()
    assert top == f"Feather by Peter Sharpe {line}" and "<a " not in html[html.index("<main>") : html.index('<div role="tablist"')]  # Its name and one line, then the tabs
    assert shown["designs"]["x"]["package"]["picture"] is None  # None in the folder


def test_the_site_of_a_package(tmp_path, monkeypatch):
    """make_site.py: a copy with the large files zipped, whose page knows them, and the same each time; none of a package that names this computer."""
    import make_site

    image = pytest.importorskip("PIL.Image")
    pytest.importorskip("plotly")
    monkeypatch.setattr(make_package, "SIMULATOR", _simulator(tmp_path / "sim", built=False))
    package = tmp_path / "x"
    for path, text in {"cad/assembly.step": "ISO", "cad/parts/rib/rib_00.step": "ISO", "cad/masses.txt": "", "analysis/avl/x.avl": "", "analysis/page.json": json.dumps(_page_data()),
                       "README.txt": f"from {Path.home()}/x.json"}.items():
        (package / path).parent.mkdir(parents=True, exist_ok=True)
        (package / path).write_text(text)
    (package / "drawings").mkdir()
    image.new("RGBA", (40, 30), "red").save(package / "drawings" / "sheet_01.png")
    monkeypatch.setattr(make_site.make_review_pdf, "make", lambda package: (package / "design-review.pdf").write_text("%PDF"))
    monkeypatch.setattr(make_site.make_figures, "plot_airplane", lambda package, path: image.new("RGB", (160, 70)).save(path))
    with pytest.raises(SystemExit, match="names a folder of this computer"):
        make_site.make(package, tmp_path / "site")
    (package / "README.txt").write_text("from x.json")
    files = lambda: {str(q.relative_to(tmp_path / "site")): q.read_bytes() for q in make_site.make(package, tmp_path / "site").rglob("*") if q.is_file()}
    first = files()
    html = first["index.html"].decode()
    assert set(first) == {".nojekyll", "README.txt", "index.html", "feather.jpg", "design-review.pdf", "cad/assembly.zip", "cad/parts.zip", "cad/masses.txt", "analysis/avl.zip", "analysis/page.json", "drawings/sheet_01.png"}
    assert '"picture":{"src":"feather.jpg","width":160,"height":70}' in html and f'"zip":"{make_site.ALL}"' in html and '"cad/parts.zip"' in html
    assert (package / "cad" / "assembly.step").exists() and sorted(q.name for q in tmp_path.iterdir()) == ["sim", "site", "x"]
    (package / "cad" / "assembly.step").touch()  # A new date alone is nothing to upload
    assert files() == first
    with pytest.raises(SystemExit, match="something else"):  # Whose files would be lost
        make_site.make(package, package)


def test_the_site_is_pushed_to_its_branch(tmp_path):
    """make_site.publish: a commit on the branch for each change, none where there is none, and the checkout as it was."""
    import subprocess

    import make_site

    git = lambda *args, at="here": subprocess.run(["git", "-c", "user.name=x", "-c", "user.email=x@x", *args], cwd=tmp_path / at, check=True, capture_output=True, text=True).stdout.strip()
    site = tmp_path / "site"
    for folder in ("there", "here", "site"):
        (tmp_path / folder).mkdir()
    git("init", "--bare", at="there")
    git("init"), git("config", "user.name", "x"), git("config", "user.email", "x@x"), git("remote", "add", "origin", str(tmp_path / "there"))
    git("commit", "--allow-empty", "-m", "code")
    (site / ".gitignore").write_text("*.html")  # Nothing is left out
    (site / "index.html").write_text("one")
    first = make_site.publish(site, tmp_path / "here")
    assert first and make_site.publish(site, tmp_path / "here") is None
    (site / "index.html").write_text("two")
    (site / ".gitignore").unlink()
    second = make_site.publish(site, tmp_path / "here")
    assert git("log", "--format=%H", make_site.BRANCH, at="there").split() == [second, first]
    assert git("show", f"{second}:index.html", at="there") == "two" and git("ls-tree", "--name-only", second, at="there") == "index.html"
    assert git("status", "--porcelain") == "" and git("branch", "--list", make_site.BRANCH) == ""


def test_other_wings_come_from_their_files(tmp_path):
    numbers = dict(sink_rate=0.17, turn_sink_rate=0.25, mass=0.064, build_hours=10.7)
    for name, kind in (("own", "A"), ("other", "H")):
        (tmp_path / f"{name}.json").write_text(json.dumps(dict(wing_construction=kind)))
        (tmp_path / f"{name}.performance.json").write_text(json.dumps(dict(numbers, span=1.5)))
    others = make_package.other_wings([tmp_path / "own.json", tmp_path / "other.json"], "of the round before")
    assert others["designs"] == [dict(numbers, name="own", construction="A"), dict(numbers, name="other", construction="H")]
    assert others["note"] == "of the round before"


def test_a_folder_of_other_things_is_kept(tmp_path):
    pytest.importorskip("plotly")
    pytest.importorskip("cadquery")
    (tmp_path / "notes.txt").write_text("mine")
    with pytest.raises(SystemExit):
        make_package.make(DESIGN, tmp_path)
    assert (tmp_path / "notes.txt").read_text() == "mine"


def test_analyses_follow_the_design_s_own_speeds(saved):
    """A design trimmed at a fourth speed: the boom's angle of attack at 2 V0 and the stall from the slowest speed, which
    took `Settings().speed_ratios`' three speeds before, whatever the design flew."""
    params, perf = saved
    dsn = d.make_design(params)
    more = dict(perf)
    n = len(np.ravel(perf["envelope_twists"])) // len(perf["envelope_speeds"])
    twists = np.reshape(np.ravel(perf["envelope_twists"]), (-1, n))
    for key in ("envelope_speeds", "envelope_alphas"):  # The third speed again, a little slower
        v = np.ravel(perf[key])
        more[key] = [v[0], v[1], (v[1] + v[2]) / 2, v[2]]
    more["envelope_twists"] = np.vstack([twists[:2], twists[1:2], twists[2:]]).tolist()
    assert structures.tail_boom(dsn, more)["alpha"] == pytest.approx(structures.tail_boom(dsn, perf)["alpha"], abs=1e-6)
    more.setdefault("turn_speed", 1.05 * perf["speed"])  # Not saved with this design
    if "turn_twist" in perf:
        assert make_explorer._stall(dsn, more)["straight"]["speed"] == pytest.approx(min(perf["envelope_speeds"]))


def test_full_elevator_reaches_the_limit_load_at_the_maneuvering_speed():
    dsn = d.make_design(d.load_params(ROOT / "tests" / "data" / "A_h1_b4_x.json"))
    coarse = structures.full_elevator(dsn, speeds=[3.0, 4.0, 5.0, 6.0])
    assert np.all(np.diff(coarse["load_factor"]) > 0)
    speed = coarse["maneuvering_speed"]
    assert 4 < speed < 5  # Between the two speeds whose loads stand on either side of the limit
    assert structures.full_elevator(dsn, speeds=[speed])["load_factor"][0] == pytest.approx(structures.N_LIMIT_MIN, rel=0.01)
    assert np.isnan(structures.full_elevator(dsn, speeds=[2.0, 3.0])["maneuvering_speed"])  # Never past it


def test_dive_twist_is_each_dive_s_own():
    """At the dive speed and each dive's angle of attack: the first at no lift, the second at 1 g; far more than in a glide."""
    dsn = d.make_design(d.load_params(ROOT / "tests" / "data" / "A_h1_b4_x.json"))
    twist = structures.dive_twist(dsn, dict(dive_speed=10.0, dive_alphas=[-2.8, -2.6]))
    ws = d.wing_structure_of(dsn.params)
    glide = d.elastic_twist(dsn, ws, 2.3, 6.7, 1.0)
    for name, alpha, n in (("no_lift", -2.8, 0.0), ("one_g", -2.6, 1.0)):
        assert twist[name] == pytest.approx(d.elastic_twist(dsn, ws, 10.0, alpha, n))
        assert twist[name][0] == 0 and twist[name][-1] < -5 * abs(glide[-1])


def test_the_page_s_joint_and_linkage():
    """The root joint's two margins, both with the fitting factor, and the pushrods' loads, as the page quotes them."""
    pytest.importorskip("cadquery")
    params = d.load_params(ROOT / "tests" / "data" / "A_h1_b4_x.json")
    j = make_package.joint(params)
    assert j["plate_margin"] == pytest.approx(j["plate_strength"] / (j["fitting_factor"] * j["stress"])) and j["plate_margin"] >= 1.25
    assert j["bond_margin"] >= 1.5
    s = make_package.linkage(params, dict(elevator=5.0, envelope_speeds=[2.0, 4.5], dive_speed=10.0))
    assert 0 < s["glide"] < s["full"] < s["buckling"] and s["strap_margin"] >= 1.5 and s["needed_stroke"] == pytest.approx(s["stroke"]) and s["play"] < 0.5
    json.dumps(s)


@pytest.fixture(scope="module")
def gentle():
    data = ROOT / "tests" / "data"
    return d.load_params(data / "A_gentle_small.json"), json.loads((data / "A_gentle_small.performance.json").read_text())


def test_the_turn_s_stall_speed(gentle):
    """Where the inner wing's first section stalls with just the lift the turn needs: faster than by the lift going with
    the speed squared, as a slower turn is a tighter one, and slower than the turn itself."""
    params, perf = gentle
    stall = make_explorer._stall(d.make_design(params), perf)["turn_stall"]
    squared = perf["turn_speed"] * min(perf["envelope_speeds"]) / perf["speed"] / (1 + perf["turn_stall_lift_margin"]) ** 0.5
    assert squared < stall["speed"] < perf["turn_speed"]
    assert stall["half"] == "inner" and 0.7 < stall["eta"] < 0.95


def test_slow_modes_say_what_the_eigenvalues_do():
    perf = dict(speed=2.3, envelope_speeds=[2.1, 4.6])
    air = dict(speed=[2.0, 2.1, 2.3, 2.5, 2.7, 9.0], spiral_eigenvalue=[1.4, 0.3, -0.5, 0.01, -0.2, 5.0],
               phugoid_eigenvalue=[-0.4, -0.2, -0.3, 0.9, -0.3, None], phugoid_damping=[0.2, 0.1, 0.4, None, 0.5, None],
               static_margin=[0.3, 0.1, 0.08, 0.05, 0.06, 0.1])
    least = dict(speed=[2.3], spiral_eigenvalue=[-0.01], phugoid_eigenvalue=[-0.3], phugoid_damping=[0.4])
    found = make_package.slow_modes(dict(performance=perf, stability_over_speed=dict(polar=air), stability_at_min_sink=dict(polar=least)))
    grows = {(q["mode"], q["below"]): q for q in found["air"]["polar"]["grows"]}
    assert set(grows) == {("spiral", False), ("divergence", False), ("spiral", True)}  # 0.01 1/s is neutral; past the charts, nothing
    assert grows["spiral", False]["speeds"] == [2.1]
    assert grows["divergence", False]["speeds"] == [2.5]  # A real root is no swoop
    assert grows["divergence", False]["static_margin"] == 0.05
    assert grows["spiral", True]["time_to_double"] == pytest.approx(np.log(2) / 1.4)
    assert found["air"]["polar"]["at_min_sink"]["modes"] == dict(spiral="neutral", phugoid="dies out")


def test_sizes_take_one_source_for_the_least_sink(tmp_path, monkeypatch):
    from feather.analysis import performance

    keys = dict(turn_sink_rate=0.25, mass=0.064, total_ascent=400, build_hours=11, sink_rate=0.2)
    for name, span in (("large", 1.6), ("small", 1.4)):
        (tmp_path / f"{name}.json").write_text("{}")
        (tmp_path / f"{name}.performance.json").write_text(json.dumps(dict(keys, span=span)))
    monkeypatch.setattr(performance, "speed_polar", lambda params: dict(min_sink=dict(sink_rate=0.170)))
    own = dict(name="large", performance=dict(keys, span=1.6), polar=dict(min_sink=dict(sink_rate=0.169)))
    paths = [tmp_path / "large.json", tmp_path / "small.json"]
    rows = make_package.sizes(paths, own, log=lambda _: None)
    assert [(r["name"], r["own"], r["sink_rate"]) for r in rows] == [("small", False, 0.170), ("large", True, 0.169)]
    with pytest.raises(SystemExit):
        make_package.sizes(paths[1:], own, log=lambda _: None)


def test_more_current_costs_time_and_height(gentle):
    _, perf = gentle
    costs = make_package.more_current(perf, dict(cheapest=dict(climb_rate=0.75, battery_current=1.12)))
    assert costs["minutes"] > 0 and 0 < costs["height"] < perf["total_ascent"]
    assert make_package.more_current(perf, dict(cheapest=dict(climb_rate=0.75, battery_current=1.12)), extra=0.0)["height"] == 0


def test_build_twist_asks_for_rudder(gentle):
    from feather.analysis import performance

    params, _ = gentle
    twist = make_package.build_twist(params, performance.optimum(params, "min_sink"))
    assert 0.3 < twist["rudder"] < 3 and 0.3 < twist["sideslip"] < 3
    assert abs(twist["sink_more"]) < 0.01 and abs(twist["sink_more_up"]) < 0.01


def test_hours_left_out_are_counted_from_the_parts():
    minutes = dict(rib=[4, ""], tab_removal=[1, ""], rib_cap=[2, ""])
    bom = [dict(group="rib", parts=f"rib_0{k}_{end}", quantity=2.0) for k in range(6) for end in ("nose", "tail")]
    bom.append(dict(group="brace", parts="te_splice_01 .. te_splice_04 (4)", quantity=8.0))
    bom.append(dict(group="rib_cap", parts="rib_joint_00", quantity=2.0))
    rows = make_package.hours_left_out(dict(construction="A", hours=dict(counts=dict(rib=11.0), minutes=minutes)), bom)
    counts = {what.split(":")[0]: (n, each) for what, n, each in rows}
    assert counts["A second root rib"] == (1, 9) and counts["A splice under a joint of the trailing-edge strip"][0] == 8
    assert counts["A joint strip under the bottom spar cap, at each rib"][0] == 2
    assert make_package.hours_left_out(dict(construction="H"), bom) == []


def test_every_requirement_has_words(gentle):
    """What the optimizer can ask, and each member of the wing, has words on the page; and a page that would show a variable's name is not written."""
    tree = ast.parse((ROOT / "feather" / "design.py").read_text())
    calls = [q for q in ast.walk(tree) if isinstance(q, ast.Call) and (ast.unparse(q.func) == "requirements.update" or any(k.arg == "design_confidence" for k in q.keywords))]
    names = {k.arg for q in calls for k in q.keywords if k.arg} | {k.value for q in calls for w in q.keywords if w.arg is None for v in ast.walk(w.value) if isinstance(v, ast.Dict) for k in v.keys}
    names |= {q.slice.value for q in ast.walk(tree) if isinstance(q, ast.Subscript) and ast.unparse(q.value) == "requirements" and isinstance(q.slice, ast.Constant)}
    assert {"root_joint", "spiral", "wing_chords_concave", "vtail_aspect_ratio_max", "wing_divergence"} <= names and len(names) > 50
    params, perf = gentle
    members = structures.construction_margins(d.make_design(params), perf)["margins"]
    data = dict(performance={f"multiplier_{k}": 0.0 for k in [*names, *(f"wing_{m}" for m in members), "wing_cap_compressive_strength_at_cap_ends"]}, construction=dict(members=dict(margins=members)))
    assert make_package.unnamed(data) == []
    data["performance"]["multiplier_flux_capacitor"] = 0.0
    data["construction"]["members"]["margins"] = {**members, "gluon_field": 0.5}
    assert make_package.unnamed(data) == ["flux_capacitor", "gluon_field"]


def test_the_weakest_part_sets_the_limit_load():
    """The load factor and the speed for full up elevator are those of the weakest part that carries a pull-up, the root joint and the wing's mount included."""
    def pull(joint=1.6, mount=2.0, web=0.0):
        full = dict(speed=[2.0, 4.0, 6.0, 8.0], load_factor=[1.0, 4.0, 9.0, 16.0])
        return make_package.pull_up(dict(
            structure=dict(full_elevator=full), construction=dict(members=dict(margins=dict(web_shear_strength=[web, 0.5], cap_buckling_on_web=[0.6, None]))),
            package=dict(limits=dict(n_limit=5.3), joint=dict(plate_margin=1.25, plate_asked=1.25, bond_margin=joint, bond_asked=1.5), mount=dict(lift=dict(margin=mount)))))

    held = pull()
    assert held["limit_load"] == 5.3 and held["speed"] == 4.6  # 2 * 5.3**0.5 is 4.604: as it is printed, and never rounded up
    assert held["members"][0]["share"] == pytest.approx(1.0)
    assert pull(web=-0.002)["limit_load"] == 5.3  # Within the optimizer's tolerance
    short, broken = pull(joint=1.2), pull(joint=0.75)
    assert short["limit_load"] == pytest.approx(5.3 * 0.8) and short["members"][0] == dict(name="the root joint’s glue", share=pytest.approx(1.25), broken=False)
    assert broken["limit_load"] == pytest.approx(2.65) and broken["members"][0]["broken"] and broken["speed"] == 3.2
    assert pull(mount=0.5)["limit_load"] == pytest.approx(2.65) and pull(web=-1 / 3)["limit_load"] == pytest.approx(2.65)
    assert make_package.pull_up(dict(package={})) is None


def test_the_stall_caps_a_gust():
    """A gust lifts the wing no more than its stall lets it: the airplane is light, and the formula of a sharp gust alone gives several times that."""
    perf = dict(CL=0.77, speed=2.34, wing_aspect_ratio=8.7, mass=0.067, wing_area=0.254)
    loads = dict(distance_from_root=np.array([0.0, 0.3, 0.6]), CL_max=np.array([1.0, 1.0, 1.0]), CL=np.array([0.77, 0.77, 0.7]))
    strong, weak = (structures.limit_load_factor(perf, loads, gust_velocity=v) for v in (3.0, 0.2))
    assert strong["n_gust"] == strong["n_stall"] == pytest.approx(4 / 0.77) and 1 < weak["n_gust"] < weak["n_stall"]
    assert strong["n_limit"] == max(strong["n_stall"], structures.N_LIMIT_MIN) and strong["gust_velocity"] == 3.0


def test_the_page_s_mount_is_its_weakest_row():
    pytest.importorskip("cadquery")
    params = d.load_params(ROOT / "tests" / "data" / "A_h1_b4_x.json")
    mount = make_package.mount(params, dict(dive_speed=10.0))
    assert mount["lift"]["case"] == "lift" and mount["worst"]["margin"] <= mount["lift"]["margin"]
    assert mount["worst"]["margin"] == pytest.approx(mount["worst"]["strength"] / mount["worst"]["load"])


def test_errors_together_are_worse_than_each(gentle):
    """Each row of `what_if` against the finished design, all of them at once, and the model's numbers back in place after."""
    from feather import hardware as hw
    from feather.analysis import performance

    params, perf = gentle
    kept = [copy.copy(v) for v in (hw.exposed_drag_areas, hw.folding_propeller_drag_area, hw.pod_excrescence_drag_area, hw.step_drag_coefficient)]
    at = performance.optimum(params, "min_sink")
    made = make_package.what_if(params, perf, at)
    rows = {what: sink for what, _, sink, *_ in made}
    assert [hw.exposed_drag_areas, hw.folding_propeller_drag_area, hw.pod_excrescence_drag_area, hw.step_drag_coefficient] == kept
    worse = {k: v - at["sink_rate"] for k, v in rows.items()}
    together, small = worse.pop(make_package.ALL_AT_ONCE), worse["Drag of the small parts, twice as much"]
    # The parts' drag power over the weight, as the sink it adds
    area = sum(kept[0].values()) + kept[1] + kept[2]
    assert small == pytest.approx(0.5 * 1.225 * at["speed"] ** 3 * area / (perf["mass"] * 9.81), rel=0.25)
    parts = [worse["Drag of the wing’s airfoils, +20%"], small, worse["A wing twice as heavy as the sum of its parts"], worse["Drag of the open bottom's step, high end of its range"]]
    assert together == pytest.approx(sum(parts), rel=0.2) and together > max(parts)
    # As little lift as was measured on the E387: it stalls faster, by the root of the lift, and the row says so beside the speeds flown
    less, milder = (next(q for q in made if q[0] == what) for what in (make_package.LOW_LIFT_ROW, "Maximum lift of the wing’s airfoils, −10%"))
    low = make_package.low_lift(made, perf, at)
    assert "−28%" in less[0] and low == dict(share=0.66 / 0.92, stall=less[3], turn_stall=less[4], speed=at["speed"], turn_speed=perf["turn_speed"])
    assert low["stall"] / milder[3] == pytest.approx((0.9 / low["share"]) ** 0.5, rel=0.04) and low["turn_stall"] > low["stall"] and less[2] > milder[2]
    assert make_package.low_lift([], perf, None) is None


def test_the_page_says_how_far_the_balance_was_moved():
    """The final design's CG stands ahead of its optimum's by what moving the body gives; a design without an optimum beside it has no such row."""
    design = ROOT / "designs" / "feather.json"
    moved = make_package.balance_moved(design, json.loads(design.with_suffix(".performance.json").read_text()))
    assert 0.5 * optimize.BODY_FORWARD < moved["forward"] < optimize.BODY_FORWARD and 0 < moved["margin"] < 0.16
    assert make_package.balance_moved(ROOT / "designs" / "design_2023.json", {}) is None


def test_lift_farther_forward_diverges_sooner(gentle):
    """As the root of the arm that it twists the wing by, or less: the swept spar's bending sheds load all the same."""
    params, perf = gentle
    at = {k: perf[k] for k in ("speed", "alpha", "elevator")}
    ahead, same = (make_package.lift_ahead(params, at, by=x) for x in (0.03, 0.0))
    assert 0.6 < ahead["divergence_speed"] / same["divergence_speed"] < 0.95


def test_the_glides_that_hold_the_modes():
    perf = dict(speed=2.4, alpha=6.0, elevator=7.0, envelope_speeds=[2.1, 4.7], envelope_alphas=[8.0, 2.0], envelope_elevators=[6.0, 10.0], gamma=-5.0, envelope_gammas=[-6.0, -9.0])
    assert make_explorer.held_glides(perf) == dict(speed=[2.1, 2.4, 4.7], alpha=[8.0, 6.0, 2.0], elevator=[6.0, 7.0, 10.0], gamma=[-6.0, -5.0, -9.0])


def test_soft_balsa_diverges_sooner(gentle, monkeypatch):
    """The page's divergence speed with softer balsa: its own method's, and the dive speed itself at the share it names."""
    from feather import hardware as hw

    params, perf = gentle
    kept, at = (hw.balsa_shear_modulus, hw.balsa_youngs_modulus), {k: perf[k] for k in ("speed", "alpha", "elevator")}
    soft = make_package.soft_balsa(params, perf, at)
    assert (hw.balsa_shear_modulus, hw.balsa_youngs_modulus) == kept

    def speed(share):
        for name, modulus in zip(("balsa_shear_modulus", "balsa_youngs_modulus"), kept):
            monkeypatch.setattr(hw, name, share * modulus)
        return structures.wing_aeroelasticity(d.make_design(params), dict(velocity=at["speed"], alpha=at["alpha"], elevator=at["elevator"]))["divergence_speed"]

    # As the root of the stiffness, or more: the swept spar's bending sheds load, and gets no softer
    assert 0.75 < soft["divergence_speed"] / speed(1.0) <= 0.75**0.5 + 0.005
    assert speed(soft["at_dive_speed"]) == pytest.approx(perf["dive_speed"], rel=0.005)


def test_film_limits_are_where_the_margins_end(gentle, monkeypatch):
    from feather import hardware as hw

    params, perf = gentle
    film = make_package.film_limits(params, perf)
    assert film["assumed"] == hw.mylar_shrink_stress and film["film"] in hw.mylar_films
    limits = dict(film["limits"])
    assert limits["covering_taut_1g"] < film["assumed"] < limits["rib_cap_wrinkling"] < limits["rib_cap_wrinkling_limit"]  # The design flies between
    for member, sign in (("covering_taut_1g", 1), ("rib_cap_wrinkling", -1)):
        for step in (-1, 1):  # Just under it and just over it
            monkeypatch.setattr(hw, "mylar_shrink_stress", limits[member] * (1 + 0.01 * step))
            assert np.sign(np.min(structures.construction_margins(d.make_design(params), perf)["margins"][member])) == sign * step
    assert make_package.film_limits({**params, "wing_construction": "B"}, perf) is None


def test_box_twist_is_the_model_s(gentle):
    """The build's trial of the closed D-box: the twist of a uniform tube is T L / GJ, and the box's lies between its two ends'."""
    pytest.importorskip("cadquery")
    from feather.cad import builtup
    from feather.drawings import sequence

    params, perf = gentle
    t, ws = sequence.box_twist(params), d.wing_structure_of(params)
    y = builtup.rib_stations(params)
    torque, length = t["weight"] / 1e3 * 9.81 * t["arm"] / 1e3, (y[t["outer"]] - y[t["inner"]]) / 1e3
    assert np.degrees(torque * length / ws["GJ"][0]) < t["twist"] < np.degrees(torque * length / ws["GJ"][-1])
    assert torque / 2 < 0.5 * float(np.min(2 * ws["section"]["cell_area"] * ws["section"]["dbox_shear_buckling_flow"]))  # Far from buckling its sheet
    steps = next(steps for title, steps in sequence.build_sequence(params, perf) if title == "D-box and ribs")
    k = next(i for i, s in enumerate(steps) if s.startswith("Measure how stiff the closed D-box"))
    assert steps[k - 1].startswith("Off the jig") and f"is {300 * np.radians(t['twist']):.0f} mm at most" in steps[k + 2]


def test_hands_off_summary_counts_the_flights_that_stayed():
    """Of the small pushes in calm air (the very smooth air is another air) and of the gusts' runs, how many flew on by themselves; and the saved design has its own."""
    import hands_off_summary as h

    trim = dict(speed=3.0, sink=0.22, elevator=4.61, rudder=0.0)
    calm = {"bank +5": dict(fails=None), "speed -0.3": dict(fails="does not come back"), "very smooth": dict(fails=None)}
    state = {"trim": trim, "calm": calm, "wind 2": dict(stay=3, sink=0.25, flights=[0] * 8), "wind 4": dict(stay=0, sink=0.5, flights=[0] * 8)}
    out = h.summary({k: state for k in h.STATES})
    assert out["fast"] == dict(trim, calm=[1, 2], wind_2=[3, 8], wind_4=[0, 8], sink_2=0.25, sink_4=0.5)
    assert h.summary({k: state for k in h.STATES} | {"mix": dict(elevator=2.0)})["mix"] == dict(elevator=2.0)
    saved = json.loads((ROOT / "designs" / "feather.hands_off.json").read_text())
    perf = json.loads((ROOT / "designs" / "feather.performance.json").read_text())
    assert set(saved) == {*h.STATES, "mix", "first"} and saved["glide"]["speed"] == pytest.approx(perf["speed"], rel=0.02)  # Of this design, not of another
