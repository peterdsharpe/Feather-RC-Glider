"""The drawing package (feather.drawings) and the bill of materials (feather.cad.bom): every sheet renders legibly
(no overlapping or clipped text, a title block saying sheet n of N) for the stand-in designs and for changed ones,
long lists paginate, a construction without a part skips its sheet, and the BOM merges and counts parts."""

import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.collections  # noqa: E402
import matplotlib.text  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from feather import design as d  # noqa: E402
from feather import drawing  # noqa: E402
from feather import geometry as geo  # noqa: E402
from feather import drawings as dr  # noqa: E402
from feather.cad import bom  # noqa: E402
from feather.cad import wing  # noqa: E402
from feather.cad.parts import FlatPart, SolidPart, StockPart  # noqa: E402
from feather.drawings import details, sequence, standin  # noqa: E402
from test_drawing import text_overlaps  # noqa: E402

DATA = Path(__file__).resolve().parent / "data"
ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def close_figures():
    """Closes the figures a test kept open (it runs after monkeypatch has restored plt.close)."""
    yield
    plt.close("all")


def load(name, **changes):
    src = ROOT / "designs/feather.json" if name == "A" else DATA / f"{name}.json"
    params = d.load_params(src)
    params.update(changes)
    return params, json.loads(src.with_suffix(".performance.json").read_text()), src


def with_tip(params):
    """`params` with a thicker tip airfoil of its own (`geometry.wing_airfoil_at`): its upper weights 1.3 times the
    root's, its lower weights 0.7 times."""
    return dict(params,
                wing_tip_airfoil_upper_weights=(1.3 * np.asarray(params["wing_airfoil_upper_weights"], dtype=float)).tolist(),
                wing_tip_airfoil_lower_weights=(0.7 * np.asarray(params["wing_airfoil_lower_weights"], dtype=float)).tolist(),
                wing_tip_airfoil_leading_edge_weight=params["wing_airfoil_leading_edge_weight"],
                wing_tip_airfoil_TE_thickness=params["wing_airfoil_TE_thickness"])


def render(params, perf, path, monkeypatch, **kwargs):
    """make_package's figures, kept open, and its paths."""
    figures = []
    monkeypatch.setattr(plt, "close", figures.append)
    parts, stand = dr.package_parts(params)
    paths = dr.make_package(params, perf, parts, path, standin_parts=stand, **kwargs)
    pages = [f for f in figures if f.get_axes() and any(t.get_text().startswith("sheet ") for t in f.findobj(matplotlib.text.Text))]
    return paths, pages, parts


def texts(fig):
    return [t.get_text() for t in fig.findobj(matplotlib.text.Text) if t.get_text().strip()]


def clipped(fig):
    """Texts that run off the page."""
    r = fig.canvas.get_renderer()
    W, H = fig.bbox.width, fig.bbox.height
    out = []
    for t in fig.findobj(matplotlib.text.Text):
        if t.get_text().strip():
            b = t.get_window_extent(r)
            if b.x0 < -1 or b.y0 < -1 or b.x1 > W + 1 or b.y1 > H + 1:
                out.append(t.get_text())
    return out


def outside_border(fig):
    """Lines, patches and texts (as clipped) that reach outside the sheet's border by more than 1.5 pixels."""
    from matplotlib.transforms import Bbox

    fig.canvas.draw()  # Lays out the leaders' arrows
    r = fig.canvas.get_renderer()
    ax = fig.axes[0]
    W, H = fig.get_size_inches()
    (x0, y0), (x1, y1) = ax.transData.transform([(dr.BORDER, dr.BORDER), (W - dr.BORDER, H - dr.BORDER)])
    artists = list(ax.lines) + list(ax.patches) + list(ax.collections) + [t for t in ax.texts if t.get_text().strip()]
    artists += [t.arrow_patch for t in ax.texts if getattr(t, "arrow_patch", None) is not None]
    out = []
    for a in artists:
        if not a.get_visible():
            continue
        b = (a.get_datalim(ax.transData).transformed(ax.transData) if isinstance(a, matplotlib.collections.Collection)
             else a.get_window_extent(r))
        clips = [a.get_clip_box(), a.get_clip_path()] if a.get_clip_on() else []  # A Rectangle clips by its box
        for clip in clips:
            if clip is not None and b is not None:
                b = Bbox.intersection(b, clip if isinstance(clip, Bbox) or hasattr(clip, "x0")
                                      else clip.get_fully_transformed_path().get_extents())
        if b is None:
            continue
        if b.x0 < x0 - 1.5 or b.y0 < y0 - 1.5 or b.x1 > x1 + 1.5 or b.y1 > y1 + 1.5:
            out.append(a.get_text() if hasattr(a, "get_text") else repr(a))
    return out


def struck_texts(fig):
    """Texts that a view's edge, a line or a filled patch runs through or hides: the sheet is drawn with its letters and without, and each text's
    place must be of one plain color without them, and change with them. Not seen: slanted texts, whose boxes take in what is beside them, and what
    a label's own white backing (`Sheet.dimension`, `Sheet.leader`) covers."""
    shown = [t for t in fig.findobj(matplotlib.text.Text) if t.get_text().strip() and t.get_visible() and t.get_rotation() % 90 < 0.01]
    alphas = [t.get_alpha() for t in shown]
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    boxes = [matplotlib.text.Text.get_window_extent(t, r) for t in shown]  # Without leaders
    lettered = np.asarray(fig.canvas.buffer_rgba())[..., :3].astype(int)
    for t in shown:
        t.set_alpha(0)
    fig.canvas.draw()
    pixels = np.asarray(fig.canvas.buffer_rgba())[..., :3].astype(int)
    for t, alpha in zip(shown, alphas):
        t.set_alpha(alpha)
    out = []
    for t, b in zip(shown, boxes):
        trim = [0.2 * min(b.width, b.height)] * 2  # The line's height has room above and below its letters
        trim = [1.0, trim[0]] if t.get_rotation() % 180 < 0.01 else [trim[0], 1.0]
        x0, x1 = (int(round(v)) for v in (b.x0 + trim[0], b.x1 - trim[0]))
        y0, y1 = (int(round(pixels.shape[0] - v)) for v in (b.y1 - trim[1], b.y0 + trim[1]))
        under, over = (q[max(y0, 0):y1, max(x0, 0):x1].reshape(-1, 3) for q in (pixels, lettered))
        if len(under) and ((np.abs(under - np.median(under, axis=0)).max(axis=1) > 60).sum() > 3 or np.abs(over - under).max() < 60):
            out.append(t.get_text())
    return out


def test_struck_texts():
    """The check itself: it finds the text that a line crosses and those wholly or half under a patch, and not the clear ones."""
    page = dr.Page("Trial")
    page.text((1, 7), "clear")
    page.text((1, 6), "crossed")
    page.line([[0.9, 6.03], [2, 6.06]])
    page.text((1, 5), "hidden")
    page.polygon([[0.8, 4.8], [3, 4.8], [3, 5.3], [0.8, 5.3]], fill="#e8c0a0", zorder=5)
    page.text((1, 4), "half hidden")
    page.polygon([[1.3, 3.8], [3, 3.8], [3, 4.3], [1.3, 4.3]], fill="#e8c0a0", zorder=5)
    page.polygon([[0.8, 2.8], [3, 2.8], [3, 3.3], [0.8, 3.3]], fill="#e8c0a0")
    page.text((1, 3), "on a plain part", zorder=6)
    assert struck_texts(page.fig) == ["crossed", "hidden", "half hidden"]


def crossing_leaders(fig):
    """Pairs of leader lines (the callouts' arrows) on `fig` that cross."""
    segs = [(np.asarray(t.xy, float), np.asarray(t.get_position(), float)) for t in fig.axes[0].texts
            if getattr(t, "arrow_patch", None) is not None and t.get_text().strip()]  # Point to the text's corner

    def orient(p, q, r):
        return np.sign((q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0]))

    return [(i, j) for i, (a, b) in enumerate(segs) for j, (c, e) in enumerate(segs[i + 1:], i + 1)
            if orient(a, b, c) * orient(a, b, e) < 0 and orient(c, e, a) * orient(c, e, b) < 0]


@pytest.mark.parametrize("name, changes", [
    ("A", {}),
    ("A", dict(wing_sweep=20.0, rib_spacing=0.12)),  # A changed design: swept, ribs far apart
    ("A", dict(tip=True)),  # A tip airfoil of its own
    ("A", dict(stock=True)),
])
def test_package_legible(name, changes, tmp_path, monkeypatch):
    changes = dict(changes)
    tip = changes.pop("tip", False)
    stock = changes.pop("stock", False)
    params, perf, src = load(name, **changes)
    params = with_tip(params) if tip else params
    if stock:  # Built of stock: 4 rib bays of 6 riblets, a second cap layer to mid-span, a skinned foam tail; the CG far aft
        params.update(cap_ends=[0.5], rib_spacing=params["span"] / 8, riblet_spacing=params["span"] / 56, boom_scale=1.0,
                      vtail_core="rohacell", vtail_skin="glass", vtail_sheet_thickness=1.5e-3)
        params.pop("cap_layers", None)
    paths, pages, parts = render(params, perf, tmp_path / name, monkeypatch, png=False)
    assert paths[0].suffix == ".pdf" and paths[0].stat().st_size > 50_000
    n = len(pages)
    titles = []
    for i, fig in enumerate(pages):
        t = texts(fig)
        assert f"sheet {i + 1} of {n}" in t
        assert any(s.startswith("Units mm") for s in t)
        assert any(s.startswith("Scale ") for s in t)
        assert text_overlaps(fig) == [], (i + 1, text_overlaps(fig)[:5])
        assert clipped(fig) == [], (i + 1, clipped(fig)[:5])
        assert outside_border(fig) == [], (i + 1, outside_border(fig)[:5])
        assert struck_texts(fig) == [], (i + 1, struck_texts(fig)[:5])
        titles.append(t)
    flat = [" ".join(t) for t in titles]
    kind = params["wing_construction"]
    if stock:
        sheets = {w: next(s for s in flat if w in s) for w in ("V-tail panel at 1:1", "Bill of materials", "Notes: ", "Wing half plan (")}
        assert all("1.5 mm rohacell core, glass skins at +-45 deg" in sheets[w] for w in ("V-tail panel at 1:1", "Notes: "))
        bill = " ".join(s for s in flat if "Bill of materials" in s)
        assert all(w in bill for w in ("rohacell", "1.5 mm sheet", "25 g/m^2 E-glass, style 106", "nitrate dope", "slow epoxy", "foam tape"))
        half = params["span"] / 2e-3
        assert "D-box joints" not in sheets["Wing half plan ("] and f"cap layers end at y {half / 2:.1f}" in sheets["Wing half plan ("]
        assert "riblets: 24 a half" in sheets["Wing half plan ("]
    assert any("Foam:" in s for s in flat) == (kind in ("H", "B'", "B"))  # The foam sheet only where there is foam
    assert any("Ribs at 1:1" in s for s in flat) == (kind in ("A", "A'", "H"))
    for word in ("Wing half plan", "Section at the root", "Spar schedule", "Bill of materials", "Mass and CG", "Notes"):
        assert any(word in s for s in flat), word
    # Every rib of the rule (lane cad-builtup's) is in the rib table and on a 1:1 sheet
    if kind in ("A", "A'", "H"):
        ribs = dr.rib_rows(params, parts)
        assert [r["y"] for r in ribs] == pytest.approx(standin.rib_stations(params), abs=0.1)
        drawn = [s for s in flat if "Ribs at 1:1" in s]
        for r in ribs:
            assert any(f"Rib {r['n']}  y {r['y']:.1f}" in s for s in drawn)


def test_pngs_and_pagination(tmp_path, monkeypatch):
    """Ribs 12 mm apart: the rib table and the 1:1 ribs run on to more sheets; a PNG per sheet."""
    params, perf, _ = load("A", rib_spacing=0.012)
    paths, pages, parts = render(params, perf, tmp_path / "dense", monkeypatch)
    assert len(paths) == 1 + len(pages)
    assert all(p.exists() and p.stat().st_size > 10_000 for p in paths)
    n_ribs = len(dr.rib_rows(params, parts))
    assert n_ribs == len(standin.rib_stations(params)) > 60
    flat = [" ".join(texts(f)) for f in pages]
    assert sum("Ribs at 1:1" in s for s in flat) >= 3
    table = " ".join(s for s in flat if "Rib table" in s)
    assert all(f" {r['n']} " in f" {table} " for r in dr.rib_rows(params, parts))


def test_rib_table_has_the_seats_to_measure():
    """The rib table's seats: where the jig has them, and their floors' heights over the board, at the ends that calipers reach."""
    from feather.cad import jig

    params, _, _ = load("A")
    rows = dr.rib_rows(params, [p for p in standin.parts(params) if p.group == "rib"])
    assert len(rows) == len(jig.seats(params))
    for i in (0, 1, len(rows) // 2, len(rows) - 1):
        r, (front, rear) = rows[i], jig.seats(params)[i]
        assert r["seats"] == (front, rear)
        for x, h in zip((front[0], rear[1]), r["seat_heights"]):
            low = jig.lower_edge(params, r["y"], x) - jig.board_z(params)
            assert low - 0.02 < h < low + 0.35 and h > 8  # The front one where the cap comes out from under the D-box's sheet, 0.3 mm deep


def _simple(poly):
    """Whether a closed polygon has no two non-adjacent edges crossing."""
    p = np.asarray(poly, float)
    n = len(p)
    edges = [(p[i], p[(i + 1) % n]) for i in range(n)]

    def cross(a, b, c, d):
        def orient(p, q, r):
            return np.sign((q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0]))
        return orient(a, b, c) * orient(a, b, d) < 0 and orient(c, d, a) * orient(c, d, b) < 0

    return not any(cross(*edges[i], *edges[j]) for i in range(n) for j in range(i + 2, n) if not (i == 0 and j == n - 1))


@pytest.mark.parametrize("name", ["A", "A_gentle_small"])
def test_standin_ribs_valid(name):
    """The stand-in ribs: simple counterclockwise outlines, inside the section above the board."""
    params, _, _ = load(name)
    for p in standin.parts(params):
        if p.group != "rib":
            continue
        assert _simple(p.outline), p.name
        assert p.area() > 0 and bom.describe(p)[0] == "cut"
        y = float(p.placement[1, 3])
        x, zu, zl = wing.section(params, y / (params["span"] / 2 * 1e3))
        u, v = p.outline.T
        assert np.all(v <= np.interp(u, x, zu) + 1e-6)
        assert np.all(v >= standin.board_z(params) - 1e-6)


def test_bom_rows(tmp_path):
    square = np.array([[0, 0], [10, 0], [10, 5], [0, 5]], float)
    parts = [
        FlatPart(name="rib_01", group="rib", material="balsa", thickness=1.0, density=100.0, outline=square),
        FlatPart(name="rib_02", group="rib", material="balsa", thickness=1.0, density=100.0, outline=square.copy()),
        FlatPart(name="rib_03", group="rib", material="balsa", thickness=1.0, density=100.0, outline=2 * square),
        StockPart(name="cap", group="spar_cap", material="carbon", stock="strip 0.3 x 3 mm", section=(3.0, 0.3),
                  density=1000.0, path=np.array([[0, 0, 0], [0, 100, 0]], float)),
        SolidPart(name="motor", group="motor", material="bought", density=0, shape=None, mass_override=4.49e-3,
                  mirrored_twin=False, frame="airplane"),
    ]
    rows = bom.bom_rows(parts)
    assert [r["group"] for r in rows] == ["rib", "rib", "spar_cap", "motor"]
    assert rows[0]["quantity"] == 4 and rows[0]["parts"] == "rib_01 .. rib_02 (2)"  # Two parts, each with a twin
    assert rows[0]["mass_each_g"] == pytest.approx(50 * 1e-9 * 100 * 1e3)
    assert rows[0]["mass_total_g"] == pytest.approx(4 * rows[0]["mass_each_g"])
    assert rows[1]["size_mm"] == "20.0 x 10.0"
    assert rows[2]["kind"] == "stock" and rows[2]["size_mm"] == "L 100.0" and rows[2]["quantity"] == 2
    assert rows[3]["kind"] == "bought" and rows[3]["quantity"] == 1 and rows[3]["mass_total_g"] == pytest.approx(4.49)
    assert bom.total_mass(rows) == pytest.approx(sum(p.mass() * bom.copies(p) for p in parts) * 1e3)
    path = bom.write_csv(rows, tmp_path / "bom.csv")
    lines = path.read_text().splitlines()
    assert lines[0].split(",") == list(bom.COLUMNS) and len(lines) == 5


def test_mass_check_rows():
    """The mass sheet's rows: every mass model item, the CAD groups mapped to them; the stand-ins' web and film agree."""
    params, _, _ = load("A")
    parts, _ = dr.package_parts(params)
    rows = dr.mass_check_rows(params, parts)
    by = {r[0]: r for r in rows}
    if "spar_cap" in by:  # The CAD lanes' own checks (merged): their groups, every model item's mass among them
        model = sum(d.make_design(params).mass_props[k].mass for k in d.make_design(params).mass_props)
        joint = float(by["brace"][2])  # The brace's row has the joint's allowance, which the glue's holds too
        assert (sum(float(r[2]) for r in rows if r[2]) - joint) * 1e-3 == pytest.approx(float(model), rel=0.001)
        for item in ("web", "film", "spar_cap"):
            # The web's: the brace in its place at the root, a wider wedge outboard
            assert abs(float(by[item][3].rstrip("%"))) < (15 if item == "web" else 2), by[item]
    else:  # The stand-ins: the mass model's items by name
        assert set(d.make_design(params).mass_props) <= set(by)
        for item in ("wing_web", "wing_covering", "wing_spar_caps"):
            assert abs(float(by[item][3].rstrip("%"))) < 2, by[item]
    text = dr.mass_report(params, parts)
    assert text.splitlines()[0].startswith("item") and "total" in text


def test_general_arrangement_in_mm():
    """The general arrangement, alone and as the package's first sheet, is dimensioned in mm."""
    params, perf, _ = load("A")
    sheet, n = drawing.general_arrangement(params, perf, mass_table=False)
    t = texts(sheet.fig)
    span = params["span"] * 1e3 * np.cos(np.radians(params["wing_dihedral"]))  # Drawn between the leading edge's tips, which the twist moves by tenths
    assert any(q.isdigit() and abs(int(q) - span) < 1 for q in t)
    assert not any("Mass breakdown" in s for s in t)
    plt.close(sheet.fig)


def test_sections_label_the_station_airfoil():
    """The sections sheets name each station's airfoil, the root's and the tip's apart, when the design has a tip airfoil
    of its own; the general arrangement says the airfoil is blended. Without one, neither text changes."""
    params, perf, _ = load("A")
    params = {k: v for k, v in params.items() if not k.startswith("wing_tip_airfoil")}
    tip = with_tip(params)
    root, middle, end = (f"{100 * geo.wing_airfoil_at(tip, e).max_thickness():.1f}% thick" for e in (0.0, 0.5, 1.0))
    flat = [" ".join(texts(pg.fig)) for pg in dr.sheet_sections(tip, perf, {"parts": []})]
    assert f"Airfoil: the root's (eta 0), {end}" not in flat[0] and f"Airfoil: the root's (eta 0), {root}" in flat[0]
    assert f"Airfoil: at eta 0.500, blended linearly from the root's (eta 0, {root}" in flat[1]
    assert f"to the tip's (eta 1, {end}" in flat[2] and "Airfoil: at eta 0.950" in flat[2]
    assert not any("Airfoil:" in s for s in (" ".join(texts(pg.fig)) for pg in dr.sheet_sections(params, perf, {"parts": []})))
    for p, words, absent in ((tip, ("Blended linearly", f"to the tip's airfoil, {end},"), "The same airfoil"),
                             (params, ("The same airfoil",), "Blended")):
        sheet, _ = drawing.general_arrangement(p, perf, mass_table=False)
        t = texts(sheet.fig)
        assert all(any(w in s for s in t) for w in words) and not any(absent in s for s in t), words
        plt.close(sheet.fig)


def test_pod_sheet_draws_printed_parts(tmp_path, monkeypatch):
    """The pod sheet draws the fuselage lane's printed parts (here feather.cad.pod's mounts) with callouts."""
    from feather.cad import pod

    params, perf, _ = load("A")
    parts, stand = dr.package_parts(params)
    parts += [SolidPart(name=k, group="printed", material="LW-PLA", density=rho, shape=shape, printed=True,
                        mirrored_twin=False, frame="airplane") for k, (shape, rho) in pod.pod_parts(params).items()]
    figures = []
    monkeypatch.setattr(plt, "close", figures.append)
    dr.make_package(params, perf, parts, tmp_path / "pod", standin_parts=stand, png=False)
    (fig,) = [f for f in figures if any("Pod at 1:1" in t for t in texts(f))]
    t = " ".join(texts(fig))
    assert "motor_mount (LW-PLA, printed)" in t and "wing_mount" in t
    assert text_overlaps(fig) == [] and clipped(fig) == []


def test_judged_constants():
    """The notes' judged numbers: every one marked so in the code (`JUDGED_WORDS`) that the construction uses, none that it does not."""
    names = lambda kind: {f"{m}.{n}" for m, n, _, _ in dr.judged_constants(kind)}  # noqa: E731
    a, h, b = names("A"), names("H"), names("B")
    for key in ("cad.nesting.GAP", "constructions.build.nesting", "cad.builtup.FILM_GLUE_MARGIN", "cad.wing_mount.pylon_wall",
                "constructions.Settings.riblet_depth", "drawings.STATION_TOL", "hardware.step_drag_coefficient", "hardware.mylar_shrink_stress",
                "hardware.exposed_drag_areas", "hardware.wing_joint_mass", "hardware.avionics_current", "hardware.balsa_rolling_shear_modulus"):
        assert key in a, key
    assert not {"hardware.mylar_films", "hardware.foam_shear_to_compressive", "hardware.carbon_tissue"} & a  # Published, or another wing's
    assert not any(k.startswith(("cad.cores", "cad.hotwire")) for k in a) and "drawings.FOAM_MARGIN" not in a
    assert {"cad.hotwire.kerf", "cad.cores.cloth_trim", "cad.builtup.BOARD_ROOM"} <= h and "cad.jig.CRADLE_INFILL" not in h
    assert "cad.builtup.BOARD_ROOM" not in b and "cad.jig.SEAT" in a and "cad.jig.SEAT" not in b
    assert all(dr.JUDGED_WORDS.search(note) for _, _, _, note in dr.judged_constants("A"))
    assert len(dr.to_check_rows("A")) == len(dr.TO_CHECK)  # Each is still in the code, and still marked judged


def test_riblets_and_notes(tmp_path, monkeypatch):
    """The plan draws every riblet and tables them; the notes table the judged numbers to check, and the model's glue; the
    general arrangement's all-up mass is the mass sheet's model total; the pod sheet draws no tooling and its
    leaders do not cross."""
    params, perf, _ = load("A")
    paths, pages, parts = render(params, perf, tmp_path / "A", monkeypatch, png=False)
    flat = [" ".join(texts(f)) for f in pages]
    riblets = dr.riblet_rows(parts)
    if any(p.group == "riblet" for p in parts):
        assert len(riblets) == sum(p.group == "riblet" for p in parts) > 0
        table = " ".join(s for s in flat if "Riblet table" in s)
        for r in riblets:
            assert f"{r['y']:.1f}" in table and f"{r['x1'] - r['x0']:.1f}" in table
    notes = " ".join(s for s in flat if "Notes: " in s or "Notes (continued)" in s)
    # The judged numbers to check, in words and with the source's values; no module's or variable's name; a long one runs on to a second line
    assert all(row[0][:36] in notes and row[1] in notes for row in dr.to_check_rows("A")) and "0.25 deg; 0.5 at the most" in notes
    assert not re.search(r"\b(cad|hw|hardware|constructions|feather)\.[a-z_]", notes), "a code name"
    # The steps name the sheets by their numbers
    assert "'Ribs, full size'" in notes and sum("Ribs, full size" in texts(f) for f in pages) > 1  # (Several sheets: by their title)
    for title in ("Detail: edge strips", "Detail: root joint", "Detail: root ribs", "V-tail panel, full size"):
        number = next(k + 1 for k, f in enumerate(pages) if title in texts(f))
        assert re.search(rf"sheet\s+{number}\b", notes), title
    assert 'the sheet "' not in " ".join(notes.split())
    # The static margin is said to be the design speed's, where it is given
    given = [s for s in flat if re.search(rf"{100 * perf['static_margin']:.1f}%\s+(MAC|of the mean chord)", s)]
    assert len(given) == 3 and all("design speed" in s for s in given)
    if any(p.name.startswith("gusset_") for p in parts):
        assert "Gussets at rib" in next(s for s in flat if "Spar schedule" in s)
    from feather import repairs
    sheet = " ".join(" ".join(s.split()) for s in flat if "Repairs: what breaks" in s or "Repairs (continued)" in s)  # The table runs on
    assert all(r["part"].replace(",", "").split()[0] in sheet for r in repairs.table(params, perf)) and "Before each flight" in " ".join(s for s in flat if "Repairs" in s)
    glue = dr._model_masses(params)["glue"] * 1e3
    mass = " ".join(next(s for s in flat if "Mass and CG" in s).split())
    assert f"glue, the expected growth, {glue:.2f} g" in mass
    total = dr.model_total(params, parts) * 1e3
    assert any(f"{total:.1f} g" in s for s in flat[:1]), "the general arrangement's all-up mass"
    assert f"The model's is {total:.2f} g" in mass
    (pod,) = [f for f in pages if any("Pod at 1:1" in t for t in texts(f))]
    assert not any("jig_" in t for t in texts(pod))
    assert crossing_leaders(pod) == []
    if any(p.group.startswith("jig_joining") for p in parts):
        assert any("joining the halves" in s and "jig_joining_root" in s and "jig_tip_stand (the left half's)" in s for s in flat)


@pytest.mark.parametrize("name", ["A", "A_gentle_small"])
def test_build_sequence(name):
    """The build sequence covers the whole airplane, in an order that can be built: the D-box closed before it leaves the jig, the halves joined in seats as the jig's, the linkage in before the balance, and
    that before the wing's mount is glued; it says the same numbers as the parts; and each step is short, with what passes at its end."""
    from feather.cad import builtup, jig, tail, wing_mount
    from feather.drawings import sequence

    params, perf, _ = load(name)
    stages = sequence.build_sequence(params, perf)
    assert [t.partition(":")[0] for t, _ in stages] == list(sequence.PARTS)
    part = {t.partition(":")[0]: (k + 1, steps) for k, (t, steps) in enumerate(stages)}
    text = [step for _, steps in stages for step in steps]

    def at(words):
        (k,) = [i for i, step in enumerate(text) if words in step]
        return k

    def in_order(*words):
        found = [at(w) for w in words]
        assert found == sorted(found) and len(set(found)) == len(found), list(zip(words, found))

    # One action a step: short, with what passes in its last sentences, and no reasons in numbers (those are on the sheets)
    words = [len(step.removeprefix("[overnight] ").split()) for step in text]
    assert np.mean(np.array(words) <= 40) > 0.88 and max(n for n, s in zip(words, text) if "The twist, " not in s) <= 50 and max(words) <= 60
    assert all(step.endswith(".") and step.count("Pass: ") <= 1 and "{" not in step for step in text)
    assert not any(w in step for step in text for w in ("margin", "MPa", "N mm", "washout"))
    assert sum("Pass: " in step for step in text) > 60
    # The servos before anything is built: the one test that can stop the design (Peter's reviewer, 2026-12-30)
    in_order("Set the brick up by USB", "First the servos", "Try the mix", "Read the brick's current idle", "Measure each servo's stroke", "from each arm", "Trial cut, all else hidden", "Make a trial root joint", "Glue it first as the wing's right half", "Then as its left half", "Load the trial root joint", "until the trial rib breaks", "until the rib folds",
             "Print jig_fit_coupon", "Bevel the two root ribs", "glue each bottom cap", "Measure the seats", "Fix the jig on the plan", "Bottom D-box sheets first", "Rib tails down", "Look along the span", "Slide the bottom spar cap", "Then glue the tails", "Glue in the rib noses", "straightedge laid across two ribs", "Saw two braces", "Abrade both braces", "Hold a multimeter from the brace", "Set it in slow epoxy, no CA",
             "Top cap into the notches", "Lay a sandbag on the right half's top cap", "straightedge across ribs 00 and 01", "Close the box on the jig", "Off the jig", "Measure how stiff the closed D-box", "Then sand the nose round", "Dry-fit the halves",
             "Join, standing in the seats", "The twist, first check", "The halves against each other", "Drill the wing's two screw holes", "Proof-load the joint", "Seal the bare D-box", "First try the iron and the film on a frame",
             "Cover the top aft", "Shrink the two halves in turns", "The twist, last check", "Motor mount on the boom", "Shell, top half", "Bevel the ruddervator", "Sand the panels' front edges", "Wipe thin epoxy on the bare foam", "Lay both pieces outer face up", "Glue the panels' tabs", "Screw the wing on", "Wind dry sewing thread on the boom", "Brush slow epoxy round the boom",
             "Straps, which carry", "Proof-load the tail", "Fit the linkage before the balance", "Mark the guides' middles", "Glue the guides on the boom", "Servos centered", "Throws: ", "Set the trim for a glide", "Cut the plug off the brick's lead", "Shelf on the tray", "Lay the hatch in the shell's top", "Hinge: ", "Tab: ", "The gyro calms gusts", "Put channel 5", "tip the nose up by hand", "Turn the nose quickly to the right", "Switch the gyro off", "Shell's top on", "Each cell, once", "Out: throttle shut", "In: fingers clear", "Shut the hatch", "Shake test", "Seat the wing", "Marks, with a fine felt pen", "Clear tape, ", "Put everything on board", "Measure the CG",
             "Slide the mount, wing and all", "its roll", "spread slow epoxy round the boom", "alike to both tail panels", "round the sleeve's rear edge", "Range check", "Failsafe", "Controls, seen from behind", "CG once more", "Wait for calm air", "Launch into the wind",
             "Trim it for", "Slow, or it stalls", "Turn it, from the same launch", "a wing drops", "Land it straight", "The limits", "trim up 2 clicks", "try the gyro")
    # What is covered later is abraded, wiped and chamfered while it can be reached
    in_order("Abrade the inner face of all four spar caps", "Slide the bottom spar cap", "lower front corner", "upper front corner", "Close the box on the jig")
    assert f"leaning {params['wing_dihedral']:.2f} deg" in text[at("Rib tails down")] and "no CA, into the brace's top and bottom edges" in text[at("Work slow epoxy")]
    assert "notch in the cradle's shelf" in text[at("Glue in the riblets")]
    assert f"{builtup._brace(params)['height']:.2f} mm deep at the middle" in text[at("Saw two braces")]
    # The balance
    b = sequence.balance(params)
    assert b["x"] == pytest.approx(float(d.make_design(params).mass_props_TOGW.x_cg) * 1e3)
    assert 0.4 < b["per_slide"] < 0.9 and b["slide"] == wing_mount.slide_range(params)
    # The wing moved aft by the slide, all else in place: the CG relative to the wing, by the model's own masses
    masses = d.make_design(params).mass_props
    wing = sum(float(m.mass) for k, m in masses.items() if k.startswith("wing_"))
    assert 0.02 < 1 - b["per_slide"] - wing / sum(float(m.mass) for m in masses.values()) < 0.13  # Its glue and its mount go with it
    assert all(f"{b['x']:.1f} mm aft of the root's leading edge" in text[at(w)] for w in ("Slide the mount, wing and all", "CG once more"))
    assert all(f"{x:.0f}" in text[at("Mark the guides' middles")] for x in tail.guide_distances(params)) and ("loose" in text[at("Glue the guides on the boom")]) == bool(tail.loose_guides(params, sequence.GLUE_ROOM)) == any(re.match(r"Glue guides? [\d and]+ now", t) for t in text)
    # The joint is proved at the limit load's moment, and a trial joint breaks above the ultimate moment times the fitting factor
    proof, brace = builtup.proof_load(params), builtup._brace(params)
    assert proof["mass"] * 9.81 / 2 * proof["y"] * 1e-3 * 1.5 == pytest.approx(brace["moment"]) and f"{proof['mass'] * 1e3:.0f} g" in text[at("Proof-load the joint")] and "block's rear hole" in text[at("Proof-load the joint") - 1]
    kg = float(re.search(r"it carries ([\d.]+) kg", text[at("Load the trial root joint")])[1])
    note = sequence.trial_joint_note(params)
    first = re.search(r"Expect the (plate|glue) first", note)[1]
    promised = {part: float(re.search(rf"the {part} (?:first, )?at about ([\d.]+) kg", note)[1]) for part in ("plate", "glue")}
    assert kg * 9.81 / 2 * sequence.TRIAL_ARM * 1e-3 == pytest.approx(builtup.FITTING_FACTOR * brace["moment"], rel=0.03)
    assert promised["plate"] / kg == pytest.approx(brace["yield_margin"], rel=0.05) and "stays bent" in note  # Aluminium: it bends for good before it breaks
    # The glue's force is the moment over the caps' distance, which is the wing's: so what goes first is the same
    t, root = sequence.trial_joint(params), builtup.station(params, 0.0)
    assert f"{t['apart']:.2f} deep, which leaves the wing's gap for the glue" in text[at("Make its two stubs of spar")] and t["apart"] - t["deep"] == pytest.approx(2 * builtup.brace_gap(params))
    glue = kg * 9.81 / 2 * sequence.TRIAL_ARM / (t["apart"] + root.stack) / (t["into"] * min(brace["thickness"], root.cap_width))  # [MPa]
    assert glue == pytest.approx(builtup.FITTING_FACTOR * brace["force"] / brace["bond_area"], rel=0.03)
    assert all(f"{t['gap']:.1f} mm " in s for s in (text[at("Glue it first as the wing's right half")], text[at("Set it in slow epoxy, no CA")], note))
    assert promised["glue"] / kg == pytest.approx(brace["bond_margin"], rel=0.05) and f"the {first} should go first, as in the wing" in text[at("Note what gave")]
    assert first == ("plate" if brace["yield_margin"] <= brace["bond_margin"] else "glue")
    assert f"{builtup.brace_trial_depth(params):.2f} mm deep, as the brace is at its middle" in text[at("Make a trial root joint")]  # As weak as the real plate at its weakest
    assert f"margin {brace['bond_margin']:.2f}" in builtup.brace_note(params)
    assert float(re.search(r"at least ([\d.]+) m long", text[at("Choose a flat surface")])[1]) >= params["span"] and "the top sheet's aft 5 mm" in text[at("The film's adhesive")]
    # The linkage
    into, out = (float(v) for v in re.search(r"draws the rod ([\d.]+) mm .* pushes it ([\d.]+) mm", text[at("Throws: ")]).groups())
    assert (into, out) == pytest.approx(tail.rod_travel(params, 0.0), abs=0.051) and into + out <= tail.servo_stroke
    assert f"as in step {part[sequence.PARTS[-2]][0]}.1" in text[at("Screw the wing on")] and part[sequence.PARTS[-2]][1][0].startswith("Seat the wing")
    q = tail.pushrod_loads(params, perf)  # One load of the servos' test, friction in it
    assert f"Hang {tail.servo_test_load(params, perf):.0f} g" in text[at("from each arm")] and tail.servo_test_load(params, perf) >= 1.5 * (max(q["full"], q["dive"]) + q["friction"]) / 9.81e-3
    # The gyro's check by hand: nose up asks for down elevator, nose right for left rudder, as the sticks' check has them (out of the V is down)
    assert "both into the V; right rudder, the right one down and the left one up" in text[at("Move the sticks")]
    assert "both trailing edges go down" in text[at("tip the nose up by hand")] and "the left trailing edge goes down and the right one up" in text[at("Turn the nose quickly to the right")]
    # No mix from the throttle before the simulator has flown one
    leans = "motor_down" in params
    assert not any("Mix the throttle" in s for s in text) and leans == any("shim the motor" in s for s in text)
    # The twist has a number, and is checked before any glue, joined, and covered
    light = jig.twist_light(params)
    assert all(", ".join(f"{g:.2f}" for g in light) in text[at(w)] for w in ("Look along the span", "last check")) and jig.TWIST == (0.25, 0.5)
    hollow = float(re.search(r"no hollow over ([\d.]+) mm", text[at("Lay a straightedge as long along it")])[1])
    assert hollow == pytest.approx(min(light[k] for k in (0, jig.joining_rib(params))), abs=0.006) and hollow < 0.5
    assert "softens near 60 C" in text[at("Set the iron")] and "never over the cradle" in text[at("Shrink the two halves")]
    # What a builder's review asked for (2026-12-31): no sanding once the tail is in glue, a night after each gluing, and the tail sighted after each
    in_order("Glue the horns with slow epoxy on the inner faces", "Pull each horn", "Do the last sanding now", "Glue the panels' tabs", "Screw the wing on", "Brush slow epoxy round the boom", "Sight the tail again", "Lay the inner strap", "Sight the tail a last time", "Proof-load the tail")
    assert not any("Sand" in step or "sanding" in step for step in part["Tail, hinges and horns"][1][part["Tail, hinges and horns"][1].index(text[at("Glue the panels' tabs")]):])
    assert all(step.startswith("[overnight] ") == bool(re.search("overnight|both have set", step, re.IGNORECASE)) for step in text)
    assert all(text[at(w)].startswith("[overnight]") for w in ("Glue the horns with slow epoxy on the inner faces", "Glue the panels' tabs", "Brush slow epoxy round the boom", "Lay the inner strap", "Glue each brace to the back", "Close the box on the jig", "Join, standing in the seats"))
    assert f"{sequence.PULL_TEST['rod']} g along the rod's line, forward, then aft" in text[at("Pull each horn")] and sequence.PULL_TEST["rod"] >= tail.servo_test_load(params, perf)
    # The wing's screw holes: marked while the block shows them, and drilled there
    m = wing_mount.layout(params)
    in_order("Nick the root edges", "Join, standing in the seats", "Drill the wing's two screw holes at the nicks")
    assert all(f"{m['x_front']:.1f} and {m['x_rear']:.1f} mm behind the leading edge" in text[at(w)] for w in ("Nick the root edges", "Drill the wing's two screw holes"))
    in_order("Tap the motor mount's four holes", "Motor mount on the boom", "Motor's plate on the mount")
    in_order("Along it file a groove", "carbon rod in the groove dry", "Then sand the nose round")
    from feather import repairs
    assert 3 * bom.EDGE_WEIGHT < min(repairs.rib_loads(params, perf)["edge_down"]) and f"{bom.EDGE_WEIGHT:g} g on each rear end" in text[at("Then glue the tails")]
    assert "on the top cap of every rib between" in text[at("The film's adhesive")] and 0 < builtup.film_line_mass(params) < 0.05e-3  # Under what would go in the mass model
    # What gives as the film pulls harder than assumed is what the page's limits say
    from make_package import film_limits
    over = [tension for member, tension in film_limits(params, perf)["limits"] if tension and member.startswith(("te_strip", "rib_cap_wrinkling")) and member != "rib_cap_wrinkling_limit"]
    bow = re.search(r"at ([\d.]+) mm the (rib caps|trailing-edge strip)'s factor of 1.5", text[at("Glue film to those two only")])
    assert float(bow[1]) == pytest.approx(min(over) / film_limits(params, perf)["assumed"] * sequence.film_frame(params)["bow"] * 1e3, abs=0.06)
    # The first flight, by the design's own numbers, and the page's limits
    last, t, lim, first = part["First flight"][1], sequence.trim_clicks(params, perf), sequence.flight_limits(params, perf), sequence.first_trim(params, perf)
    v, LD = first["speed"], first["LD"]
    assert len(last) == (20 if leans else 17) and 1.2 * perf["speed"] < v < lim["checked"] and f"at {v:.1f} m/s" in last[7] and f"most {v / 2:.1f} m/s" in last[5]
    assert lim["checked"] == max(perf["envelope_speeds"]) and lim["dive"] == perf["dive_speed"] and f"at most {lim['checked']:.1f} m/s" in last[13] and f"never over {lim['never']:.1f}" in last[13]
    assert f"{(1 - sequence.WIND) * v:.1f} in the most wind" in last[7] and f"{sequence.HAND * LD:.0f} m ahead, {(1 - sequence.WIND) * sequence.HAND * LD:.0f} in that wind" in last[7]  # The air meets it as fast in both
    quick, slow = (float(q) for q in re.search(r"Pass: ([\d.]+) to ([\d.]+) s, twice", last[8]).groups())  # The speed is timed, not guessed
    assert 0.9 * v < sequence.MARKS / slow < v < sequence.MARKS / quick < 1.1 * v and 0.1 < t["step"] < 0.5


def test_the_first_flights_take_the_simulator_s_trims():
    """With what the simulator found of the design: the first glides are trimmed for its faster glide, between its trim and the design's; the throttle's mix is the one it has flown, and is added to only if the nose goes very high. The speed never to exceed is the bad case's, and the D-box's twist test can raise it, never past the design's."""
    from feather import structure
    from feather.analysis import structures
    from feather.drawings import sequence

    params, perf, src = load("A")
    found = json.loads(src.with_suffix(".hands_off.json").read_text())
    text = [s for _, steps in sequence.build_sequence(params, perf, hands_off=found) for s in steps]
    words = [len(step.removeprefix("[overnight] ").split()) for step in text]
    assert np.mean(np.array(words) <= 40) > 0.88 and max(n for n, s in zip(words, text) if "The twist, " not in s) <= 50
    mix, m = next(s for s in text if "Mix the throttle" in s), found["mix"]
    assert f"{m['elevator']:g} deg at 60% throttle, and never over {m['elevator'] + sequence.MIX_STEP:g}" in mix and 0 < m["elevator"] + sequence.MIX_STEP < m["too_much"]
    # Past the most elevator that any steady climb at this throttle asks for, it dives (the simulator, 2027-01-01): the glide's trim, the mix, and an error of the trim stay under it together
    first = sequence.first_trim(params, perf, found)
    assert found["fast"]["elevator"] + m["elevator"] + m["trim_off"] <= m["most"] and m["trim_off"] > 1.5 + first["ours"] - first["theirs"]  # Whichever of the two models has the trim right
    assert first["theirs"] < first["elevator"] < first["ours"] and any(f"{first['elevator']:.1f} deg out of the V, between our two models'" in s for s in text)
    # Power only after the glide is timed, turned, saved and landed; near the ground little of it, and at once; the mix is judged from higher up
    first_flights = ("Low rate on", "Trim it for", "Slow, or it stalls", "Turn it, from the same launch", "a wing drops", "Land it straight", "The limits", "Learn this before any power", "First power",
                     "Leave the motor on", "Next flight, leave", "There, open to", "If the nose went past", "After 20 s", "To climb straight", "Back to 3.0 m/s before any power", "try the gyro")
    order = [text.index(next(s for s in text if w in s)) for w in first_flights]
    step = {w: text[k] for w, k in zip(first_flights, order)}
    assert order == sorted(order) and f"already at {found['first']['throttle']:.0%}" in step["First power"] and found["first"]["throttle"] < m["throttle"] and found["first"]["lowest"] > 1
    # Slow under power it saves itself, and would fall with the throttle closed; only in a dive is it closed
    assert "leave the throttle" in step["Learn this before any power"] and "speed builds: throttle closed" in step["Learn this before any power"] and "throttle" not in step["a wing drops"]
    assert f"settles near {5 * round(m['nose'] / 5)}" in step["There, open to"] and f"{m['elevator'] + sequence.MIX_STEP:g} at most" in step["If the nose went past"] and m["peak"] <= 35
    # The most stick that a straight climb may take, on top of the trim and the mix, is short of the dive
    assert found["fast"]["elevator"] + m["elevator"] + sequence.LOW_RATE[1] / 2 < m["most"] - 1
    low = next(s for s in text if s.startswith("Set a low rate too"))  # Enough up for the design's turn from there
    assert f"{sequence.LOW_RATE[0]:g} deg up" in low and sequence.LOW_RATE[0] > first["ours"] - perf["turn_elevator"]
    assert not any("1 deg more" in s for s in text)
    assert any("before any power, and in wind" in s for s in text)
    climb = next(s for s in text if s.startswith("Climb at 60% throttle"))
    assert "At full power" in climb and "does not hold itself" in climb and ("in 4 m/s of wind" in climb) == (found["climb60"]["wind_4"][0] == 0)
    # Never faster than
    lim, condition = sequence.flight_limits(params, perf), dict(velocity=perf["speed"], alpha=perf["alpha"], elevator=perf["elevator"])
    assert lim["divergence"] == pytest.approx(structures.divergence_speed(d.make_design(params), condition, **structures.BAD_CASE))
    assert lim["checked"] <= lim["never"] <= lim["divergence"] / structure.AEROELASTIC_MARGIN and lim["never"] < lim["dive"]
    shares, speeds = zip(*lim["measured"])
    assert shares[0] == structures.BAD_CASE["balsa"] and speeds[0] == lim["never"] and list(speeds) == sorted(speeds) and speeds[-1] <= lim["dive"]
    full = structures.full_elevator(d.make_design(params))
    sheet = np.asarray(structures.construction_margins(d.make_design(params), perf)["margins"]["dbox_buckling_1g"])
    assert np.interp(lim["gentle"], full["speed"], full["load_factor"]) == pytest.approx(1 / np.max((1 - sheet) / (1 + sheet)), rel=0.05) and lim["gentle"] < lim["maneuvering"]
    told = next(s for s in text if "Full up elevator: " in s)
    assert (f"only under {lim['gentle']:.1f}" in told) == (lim["gentle"] < lim["never"]) and (f"over {lim['maneuvering']:.1f}, never" in told) == (lim["maneuvering"] < lim["never"])  # No limit above the speed never to exceed
    mark = next(s for s in text if s.startswith("Write on the wing how fast"))
    rise = 300 * np.radians(sequence.box_twist(params)["twist"])
    assert f"{speeds[0]:.1f} m/s up to {rise / shares[0]:.0f} mm" in mark and all(f"{v:.1f} at {rise / share:.0f}" in mark for share, v in lim["measured"][1:])
    assert not any(f"{lim['dive']:.1f} m/s" in s for s in text)  # The design's own is no speed to fly at


def _wing_steps(params):
    from feather.drawings import sequence

    return [step for title, steps in sequence.build_sequence(params) if title in sequence.WING_PARTS for step in steps]


def test_build_sequence_of_the_covered_bottom_and_the_foam_nose():
    """A': the bottom film goes on and is shrunk with the wing on its back, where the iron reaches it, before the top. H: the
    caps are on the nose before the glass that covers them, and the ribs come after both."""

    def order(name, *words):
        steps = _wing_steps(d.load_params(ROOT / "tests" / "data" / f"{name}.json"))
        at = [next(i for i, s in enumerate(steps) if w in s) for w in words]
        assert at == sorted(at) and len(set(at)) == len(at), (words, at)

    order("A1_h1_b5_thincaps", "glue each bottom cap", "Turn the wing over", "Shrink it as it lies, the bottom up", "Cover the top aft of the spar")
    order("H_h1_b5_x", "Glue the web upright", "Slow epoxy on the bottom cap", "Wrap the cloth round the leading edge", "Rib tails down", "Top rib caps")


def test_build_sequence_of_a_glassed_box(tmp_path):
    """The D-box's glass in the build: each sheet is glassed after it is formed and before it is glued on, weighed against its budget, with two coupons first, no dope under it, and a sheet of its own; no step is long."""
    from feather.cad import builtup

    p = d.load_params(Path(__file__).parents[1] / "designs" / "feather.json")
    bare = dict(sequence.build_sequence(p))
    for face in ("top", "both"):
        q = {**p, "dbox_skin_end": 6 / (len(builtup.rib_stations(p)) - 1), "construction_settings": {**p["construction_settings"], "dbox_glass": face}}
        steps = dict(sequence.build_sequence(q))
        new = [s for s in steps["D-box and ribs"] if s not in bare["D-box and ribs"] and "Hang 5 g" not in s and "twist test" not in s]
        assert max(len(s.split()) for s in new) <= 50 and sum("lass coupon" in s or "that coupon" in s or "cloth alone" in s for s in steps["Trial pieces"]) == 3 and any("where it has no glass" in s for s in steps["Proof load"])
        at = lambda words: next(i for i, s in enumerate(steps["D-box and ribs"]) if words in s)  # noqa: E731
        top = builtup.glass_budget(q)[0]
        weigh = [i for i, s in enumerate(steps["D-box and ribs"]) if "the sheet gained" in s]
        assert at("Wet the top sheets") < weigh[-1] < at("Close the box") and len(weigh) == (2 if face == "both" else 1) and (face == "top" or at("Bottom D-box sheets first") < weigh[0] < at("Rib tails down"))
        assert f"gained {top['gain']:.1f} g, {top['most']:.1f} at most" in steps["D-box and ribs"][weigh[-1]]
        ctx = dict(parts=builtup.parts(q), sheets={}, standin=False)
        pages = details.sheet_jig_section(q, None, ctx)
        pages[1].fig.canvas.draw()  # Its texts take their places
        assert [page.title for page in pages] == ["Tooling: section through the jig", "Tooling: glass on the D-box"] and not text_overlaps(pages[1].fig)
    assert not any("lass coupon" in s for s in bare["Trial pieces"]) and any("swings to and fro" in s for s in bare["Trial pieces"])


@pytest.mark.parametrize("chords, joints", [("saved", None), ("straight", []), ("round", "every")])
def test_build_sequence_of_one_some_or_no_splices(chords, joints):
    """The steps name the trailing edge's joints, where a length runs on uncut, and no splice where there is none; the leading edge's strip is cracked only where it must be."""
    from feather.cad import builtup
    from feather.drawings import sequence

    p = d.load_params(ROOT / "designs" / "feather.json")
    eta, c = np.asarray(p["wing_station_eta"]), np.asarray(p["wing_chords"])
    if chords == "straight":
        p.update(wing_chords=np.interp(eta, [0, 1], c[[0, -1]]), wing_twists=0 * eta)
    elif chords == "round":
        p.update(wing_chords=c[0] * np.sqrt(1 - 0.75 * eta**2))
    if joints is None:
        joints = [q["rib"] for q in builtup.te_splices(p)]
    elif joints == "every":
        joints = list(range(1, len(builtup.rib_stations(p)) - 1))
    text = " ".join(_wing_steps(p))
    assert ("splice" in text) == bool(joints) and ("in one length, root to tip" in text) == (not joints) and "Crack the LE strip" not in text
    if joints:
        assert f"{len(joints) + 1} lengths, mitred to meet at {sequence.ribs_named(joints)}." in text and f"At {sequence.ribs_named(joints)} put a slip of" in text
        assert ("runs on uncut through rib" in text) == (len(joints) < len(builtup.rib_stations(p)) - 2)
    assert "Crack the LE strip" in " ".join(_wing_steps(d.load_params(ROOT / "tests" / "data" / "A_h1_b4_x.json")))  # It turns by 6 deg


def test_one_number_for_each_quantity(tmp_path, monkeypatch):
    """The sheets agree: root chord, boom as cut, V-tail's dihedral, the linkage, the web's height."""
    from feather.cad import builtup, pod

    params, perf, _ = load("A")
    _, pages, parts = render(params, perf, tmp_path / "A", monkeypatch, png=False)
    flat = [" ".join(texts(f)) for f in pages]
    chord = f"{params['wing_chords'][0] * 1e3:.1f}"
    assert chord in flat[0] and chord in next(s for s in flat if "Wing half plan (" in s)
    (boom,) = [p for p in parts if p.name == "boom"]
    cut = re.search(r"boom, as cut, ([\d.]+)", flat[0])[1]
    assert float(cut) == pytest.approx(boom.shape.BoundingBox().xlen, abs=0.11)  # (A box is a little loose)
    assert any(f"cut to {cut} mm" in s or cut in s for s in flat if "Bill of materials" in s)
    assert f"{params['vtail_dihedral']:.2f}" in flat[0]
    assert not any("pull-pull" in s for s in flat) and any("a carbon pushrod a side" in s for s in flat)
    spar = next(s for s in flat if "Spar schedule" in s)
    y0, y1, _ = builtup.web_span(params)
    assert f"{builtup.station(params, y0).h_web:.2f}-" in spar and "wedge" in spar
    rows = {r["parts"]: r["size_mm"] for r in bom.bom_rows(parts) if r["group"] == "web"}
    assert all(rows[p.name].split(" x ")[1] in spar for p in parts if p.group == "web" and p.name in rows and isinstance(p, FlatPart))  # Heights as cut
    joint = next(s for s in flat if "Detail: root joint" in s)
    assert f"the web starts here, y {y0:.1f}" in joint and f"the web starts at y {y0:.1f}" in " ".join(spar.split())
    pod_sheet, shell = next(s for s in flat if "Pod at 1:1" in s), [p.shape.val().BoundingBox() for p in parts if p.name.startswith(("pod_shell", "pod_tail_cone"))]
    shell = max(q.xmax for q in shell) - min(q.xmin for q in shell)
    printed = float(re.search(r"shell ([\d.]+)", pod_sheet)[1])
    assert printed == pytest.approx(pod.shell_end(params) - params["x_nose"] * 1e3, abs=0.15) and printed < shell + 0.1  # (A meshed shape's box is looser)
    assert all("Feather: built-up wing, open bottom" in s and "Feather A" not in s for s in flat)  # Its plain name, in every title block
    for word in ("Detail: wing mount", "Detail: root joint", "Detail: pod across", "Detail: tail adapter and linkage", "Tooling: section through the jig"):
        assert any(word in s for s in flat), word
