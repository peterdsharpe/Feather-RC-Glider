"""The design package (make_package.py): the 3D view's meshes, the folder, and the analyses at a design's own speeds."""

import base64
import copy
import dataclasses
import json
import re
from pathlib import Path

import numpy as np
import pytest

import make_explorer
import make_package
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


def test_the_viewer_uses_what_the_bundle_has():
    """explorer/viewer.js takes from three.js just what vendor/three-entry.js exports, and knows each look that the parts have."""
    viewer, entry = (make_explorer.SOURCE / "viewer.js").read_text(), (make_explorer.SOURCE / "vendor" / "three-entry.js").read_text()
    exported = {n for names in re.findall(r"export \{(.*?)\}", entry, re.S) for n in re.findall(r"\w+", names)}
    assert set(re.findall(r"\bT\.([A-Z]\w+)", viewer)) == exported
    looks = set(re.findall(r"^    '?([\w ]+)'?: \{ color:", viewer, re.M))
    assert set(make_package.LOOKS.values()) | {"plastic"} <= looks


def _slab():
    """The 3D view's data of one slab, 200 x 600 x 10 mm."""
    box = np.array([(x, y, z) for x in (0, 0.2) for y in (-0.3, 0.3) for z in (0, 0.01)])
    faces = [(0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5), (0, 4, 5), (0, 5, 1), (2, 3, 7), (2, 7, 6), (0, 2, 6), (0, 6, 4), (1, 5, 7), (1, 7, 3)]
    return make_explorer.pack_mesh([dict(name="slab", group="g", look="balsa", points=box, faces=faces, explode=(0, 0, 0))])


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


def test_page_is_one_offline_file(tmp_path):
    (tmp_path / "analysis").mkdir()
    (tmp_path / "cut").mkdir()
    (tmp_path / "cut" / "mat 1.svg").write_text("<svg/>")
    (tmp_path / "analysis" / "page.json").write_text(json.dumps(_page_data()))
    pytest.importorskip("plotly")
    html = make_package.write_page(tmp_path).read_text()
    assert "three.js r188, MIT License" in html and "window.FeatherViewer" in html
    assert not re.search(r"/\*(PLOTLY|THREE|VIEWER|DATA|APP|PACKAGE)\*/", html)
    assert not re.search(r"<(script|link|img)[^>]*(src|href)=[\"']?https?:", html)
    assert html.count("<main>") == html.count("</main>") == 1
    shown = json.loads(re.search(r"window\.FEATHER = (\{.*?\});</script>", html, re.S)[1])
    assert shown["designs"]["x"]["note"] == "</script>"
    assert shown["designs"]["x"]["package"]["files"]["cut"] == ["cut/mat 1.svg"]
    before_scripts = html[: html.index("<script>")]  # What a slow line and a shared link show first
    assert "<!--" not in html[: html.index("<style>")] and "<title>Feather: a 1.50 m, 70 g RC motor-glider</title>" in html
    assert all(q in before_scripts for q in ("about 0.20 m/s", "It has not been built or flown yet", "about 0.25 m/s", 'property="og:image" content="https://'))
    assert '<img class="hero"' not in html  # No picture in the folder


def test_the_site_of_a_package(tmp_path, monkeypatch):
    """make_site.py: one zip with the large files zipped, whose page knows them; and none of a package that names this computer."""
    import zipfile

    import make_site

    image = pytest.importorskip("PIL.Image")
    pytest.importorskip("plotly")
    package = tmp_path / "x"
    for path, text in {"cad/assembly.step": "ISO", "cad/parts/rib/rib_00.step": "ISO", "cad/masses.txt": "", "analysis/avl/x.avl": "", "analysis/page.json": json.dumps(_page_data()),
                       "README.txt": f"from {Path.home()}/x.json"}.items():
        (package / path).parent.mkdir(parents=True, exist_ok=True)
        (package / path).write_text(text)
    (package / "drawings").mkdir()
    image.new("RGBA", (40, 30), "red").save(package / "drawings" / "sheet_01.png")
    monkeypatch.setattr(make_site.make_figures, "plot_airplane", lambda package, path: image.new("RGB", (160, 70)).save(path))
    with pytest.raises(SystemExit, match="names a folder of this computer"):
        make_site.make(package, tmp_path / "feather.zip")
    (package / "README.txt").write_text("from x.json")
    with zipfile.ZipFile(make_site.make(package, tmp_path / "feather.zip")) as z:
        names = {q for q in z.namelist() if not q.endswith("/")}
        html = z.read("feather/index.html").decode()
    assert names == {f"feather/{q}" for q in ("README.txt", "index.html", "feather.jpg", "cad/assembly.zip", "cad/parts.zip", "cad/masses.txt", "analysis/avl.zip", "analysis/page.json", "drawings/sheet_01.png")}
    assert '<img class="hero" src="feather.jpg" width="160" height="70"' in html and '"zip":"feather.zip"' in html and '"cad/parts.zip"' in html
    assert (package / "cad" / "assembly.step").exists() and sorted(q.name for q in tmp_path.iterdir()) == ["feather.zip", "x"]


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
    assert counts["A rib"] == (1, 9) and counts["A splice under a joint of the trailing-edge strip"][0] == 8
    assert counts["A joint strip under the bottom spar cap, at each rib"][0] == 2
    assert make_package.hours_left_out(dict(construction="H"), bom) == []


def test_soft_balsa_diverges_sooner(gentle, monkeypatch):
    """The page's divergence speed with softer balsa: its own method's, and the dive speed itself at the share it names."""
    from feather import hardware as hw

    params, perf = gentle
    kept, at = hw.balsa_shear_modulus, {k: perf[k] for k in ("speed", "alpha", "elevator")}
    soft = make_package.soft_balsa(params, perf, at)
    assert hw.balsa_shear_modulus == kept

    def speed(share):
        monkeypatch.setattr(hw, "balsa_shear_modulus", share * kept)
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
    assert 0.04 < t["slower"][0.1] < 0.08 and t["slower"][0.4] > 1 - 1.4**-0.5
    steps = next(steps for title, steps in sequence.build_sequence(params, perf) if title == "D-box and ribs")
    k = next(i for i, s in enumerate(steps) if s.startswith("Measure how stiff the closed D-box"))
    assert steps[k - 1].startswith("Off the jig") and f"is {300 * np.radians(t['twist']):.0f} mm at most" in steps[k + 2]
