"""Tests of the hot-wired foam (feather.cad.cores) and its templates and cut files (feather.cad.hotwire)."""

import copy
import csv
import re

import numpy as np
import pytest

from feather import design as d
from feather import geometry as geo
from feather.cad import cores, hotwire
from feather.cad import wing as wing_cad

STANDINS = "/home/psharpe/gh/Feather-RC-Glider/.scratch/cad-2026-12-28/standins/"


def _load(name):
    return d.load_params(f"{STANDINS}{name}_standin.json")


def _changed():
    """B' with a swept, twisted planform, wider ribs, and cap layers that end before the tip."""
    p = copy.deepcopy(_load("B1_xps"))
    p["wing_sweep"] = 20.0
    p["rib_spacing"] = 0.12
    p["wing_twists"] = [0.0, -0.5, -1.0, -1.5, -2.0, -2.5]
    p["cap_layers"] = [3, 3, 3, 2, 2, 2, 1, 1, 1, 0, 0]
    return p


def _rods():
    """B with rod caps (bundled side by side)."""
    p = copy.deepcopy(_load("B_xps"))
    p["construction_settings"] = {"cap_stock": "rod 0.7 mm", "foam": "XPS"}
    p["cap_layers"] = [3, 3, 3, 3, 2, 2, 2, 2, 1, 1, 1]
    return p


def _tip(name="B1_xps"):
    """A stand-in with a thicker tip airfoil of its own (`geometry.wing_airfoil_at`): its upper weights 1.3 times the
    root's, its lower weights 0.7 times."""
    p = copy.deepcopy(_load(name))
    p["wing_tip_airfoil_upper_weights"] = (1.3 * np.asarray(p["wing_airfoil_upper_weights"], dtype=float)).tolist()
    p["wing_tip_airfoil_lower_weights"] = (0.7 * np.asarray(p["wing_airfoil_lower_weights"], dtype=float)).tolist()
    p["wing_tip_airfoil_leading_edge_weight"] = p["wing_airfoil_leading_edge_weight"]
    p["wing_tip_airfoil_TE_thickness"] = p["wing_airfoil_TE_thickness"]
    return p


DESIGNS = {"H": _load("H_strip"), "B'": _load("B1_xps"), "B": _load("B_xps"), "changed": _changed(), "rods": _rods(),
           "tip": _tip(), "H tip": _tip("H_strip")}


def _simple(poly) -> bool:
    """Whether a closed polygon's edges cross only at shared vertices of neighbours."""
    a = poly
    b = np.roll(poly, -1, axis=0)
    n = len(a)

    def orient(p, q, r):
        return np.sign((q[..., 0] - p[..., 0]) * (r[..., 1] - p[..., 1]) - (q[..., 1] - p[..., 1]) * (r[..., 0] - p[..., 0]))

    i, j = np.triu_indices(n, 2)
    keep = ~((i == 0) & (j == n - 1))
    i, j = i[keep], j[keep]
    o1, o2 = orient(a[i], b[i], a[j]), orient(a[i], b[i], b[j])
    o3, o4 = orient(a[j], b[j], a[i]), orient(a[j], b[j], b[i])
    return not np.any((o1 * o2 < 0) & (o3 * o4 < 0))


def _area(p):
    return 0.5 * float(np.dot(p[:, 0], np.roll(p[:, 1], -1)) - np.dot(p[:, 1], np.roll(p[:, 0], -1)))


def test_panels_are_the_breaks():
    p = DESIGNS["B'"]
    y = cores.panels(p)
    half = p["span"] / 2 * 1e3
    assert len(y) == len(p["wing_station_eta"]) - 1
    assert y[0][0] == 0 and y[-1][1] == pytest.approx(half)
    assert all(a[1] == b[0] for a, b in zip(y[:-1], y[1:]))


def test_cap_layers_follow_builtup_rule():
    p = DESIGNS["changed"]
    eta = np.asarray(wing_cad.stations(p))
    y = eta * p["span"] / 2 * 1e3
    # Layer 3 ends midway between stations 2 and 3; none is left midway between stations 8 and 9
    mid = (y[2] + y[3]) / 2
    assert cores.cap_layers_at(p, mid - 0.01) == 3 and cores.cap_layers_at(p, mid + 0.01) == 2
    assert cores.cap_layers_at(p, (y[8] + y[9]) / 2 + 0.01) == 0
    assert cores.cap_size(p, 2) == pytest.approx((3.0, 0.6))


def test_layers_agree_where_the_design_ends_them():
    """Of a design that says where each cap layer ends (params["cap_ends"]), the slots, the jig's seats (rods, whose
    bundle's width counts them) and the drawings' sections and strips have the layers that `builtup` lays, on both sides of
    each end; the slot of a hot-wire panel holds those at its root."""
    from feather.cad import builtup, jig
    from feather.drawings import standin

    p = {k: v for k, v in DESIGNS["rods"].items() if k != "cap_layers"} | dict(cap_ends=[0.62, 0.33])
    half, rod = p["span"] / 2 * 1e3, 0.7
    assert builtup.cap_layer_ends(p) == pytest.approx([half, 0.62 * half, 0.33 * half])
    for eta, n in ((0.0, 3), (0.329, 3), (0.331, 2), (0.619, 2), (0.621, 1), (1.0, 1)):
        y = eta * half
        assert builtup.layers_at(p, y) == cores.cap_layers_at(p, y) == n
        assert jig.spar_member_width(p, y) == pytest.approx(n * rod, rel=0.04)  # The model's rods, smoothly one high
        assert float(standin._model(p, y)["cap_layers"][0]) == n
    strips = [q for q in standin.parts(p) if q.group == "spar_cap"]
    assert sorted({round(float(q.path[-1, 1]) / half, 6) for q in strips}) == [0.33, 0.62, 1.0]
    for k, (y0, _) in enumerate(cores.panels(p)):
        assert cores.panel_cap(p, k)[0] == pytest.approx(rod * builtup.layers_at(p, y0))


@pytest.mark.parametrize("name", list(DESIGNS))
def test_section_layers_valid(name):
    p = DESIGNS[name]
    half = p["span"] / 2 * 1e3
    for y in np.linspace(0, half, 9):
        layers = cores.section_layers(p, y)
        (xu, zu), (xl, zl) = (q.T for q in cores._outer(p, y))
        assert {g for g, _, _ in layers} == {"core", "skin", "slot"}
        for group, _, poly in layers:
            assert _area(poly) > 0, (group, y)  # Counterclockwise, positive
            assert _simple(poly), (group, y)
            # Inside the outer section, to 0.1 mm: the ruled surface between a twisted panel's ends departs from
            # wing.section's by up to 0.08 mm near the trailing edge, and the skins' straight bridges aft of the core
            # from a reflexed lower surface by as much
            tol = 0.1
            inside = (poly[:, 1] <= np.interp(poly[:, 0], xu, zu) + tol) & (poly[:, 1] >= np.interp(poly[:, 0], xl, zl) - tol)
            assert inside.all(), (group, y)
        cores_ = [poly for g, _, poly in layers if g == "core"]
        slot = [poly for g, _, poly in layers if g == "slot"][0]
        # The cores and the slot meet but do not overlap: their areas add up to the hull they share
        for core in cores_:
            from matplotlib.path import Path

            inside = Path(slot).contains_points(core, radius=-1e-6)
            assert not inside.any(), y


def test_molded_section_is_the_ruled_wing():
    """Midway along a panel, the as-cut section (the ruled surface) is the outer section inset by the skin."""
    for name in ("changed", "tip"):
        _molded_section_is_the_ruled_wing(DESIGNS[name])


def _molded_section_is_the_ruled_wing(p):
    t = cores.skin_thickness(p)
    for i, (y0, y1) in enumerate(cores.panels(p)):
        y = (y0 + y1) / 2
        (x, zu), (xl, zl) = (q.T for q in cores._outer(p, y))
        upper = cores.section_layers(p, y)[0][2]  # The front core
        top = upper[upper[:, 1] > (np.interp(upper[:, 0], x, zu) + np.interp(upper[:, 0], xl, zl)) / 2]
        top = top[(top[:, 0] > x[0] + 2) & (top[:, 0] < cores.slot_at(p, i, cores._curves(p, y)).x_front - 0.1)]
        # Each point's distance to the outer surface, the skin's thickness to 0.01 mm
        xf = np.linspace(x[0], x[-1], 20000)
        surface = np.column_stack([xf, np.interp(xf, x, zu)])
        dist = np.array([np.min(np.linalg.norm(surface - q, axis=1)) for q in top])
        # A panel of linear chord c and twist theta is not quite ruled (z goes as c theta, quadratic along it): the cut
        # departs from it midway by up to |dc dtheta| |x/c - x_spar| / 4; and with a tip airfoil, by |dc dz| / 4, dz
        # the change of the unit-chord ordinate along the panel
        dc = abs(np.diff(np.interp([y0, y1], wing_cad.stations(p) * p["span"] / 2e-3, wing_cad.chord(p, wing_cad.stations(p))))[0])
        dtheta = np.radians(abs(np.diff(wing_cad.twist(p, np.array([y0, y1]) / (p["span"] / 2e-3)))[0]))
        u = np.linspace(0, 1, 201)
        dz = np.max(np.abs(np.diff([geo.wing_airfoil_at(p, y_ / (p["span"] / 2e-3)).upper_coordinates(u)[:, 1] for y_ in (y0, y1)], axis=0)))
        assert np.max(np.abs(dist - t)) < 0.002 + dc * (dtheta * p["spar_x_over_c"] + dz) / 4


def test_templates_are_each_stations_airfoil():
    """Each panel's root and tip outlines are their own stations' airfoils (`geometry.wing_airfoil_at`), so the
    templates differ; midway, the ruled cut departs from the model's blended section by |dc dz| / 4 (0.07 mm here)."""
    p = DESIGNS["tip"]
    hs = p["span"] / 2 * 1e3
    u = (1 - np.cos(np.linspace(0, np.pi, cores.section_points))) / 2
    flat = dict(p, wing_twists=[0.0] * len(p["wing_twists"]))  # Untwisted: vertex k at chord fraction u[k]
    worst = 0.0
    for i, (y0, y1) in enumerate(cores.panels(p)):
        for y in (y0, y1):
            upper, lower = cores._outer(flat, y)
            c = float(wing_cad.chord(p, y / hs))
            af = geo.wing_airfoil_at(p, y / hs)
            assert np.allclose(upper[:, 1], af.upper_coordinates(u)[:, 1] * c, atol=1e-9)
            assert np.allclose(lower[:, 1], af.lower_coordinates(u)[:, 1] * c, atol=1e-9)
        ends = [np.vstack(cores._outer(p, y)) for y in (y0, y1)]
        mid = np.vstack(cores._outer(p, (y0 + y1) / 2))
        departure = np.max(np.linalg.norm((ends[0] + ends[1]) / 2 - mid, axis=1))
        dc = abs(float(wing_cad.chord(p, y1 / hs)) - float(wing_cad.chord(p, y0 / hs)))
        dz = max(np.max(np.abs(geo.wing_airfoil_at(p, y1 / hs).upper_coordinates(u)[:, 1] - geo.wing_airfoil_at(p, y0 / hs).upper_coordinates(u)[:, 1])),
                 np.max(np.abs(geo.wing_airfoil_at(p, y1 / hs).lower_coordinates(u)[:, 1] - geo.wing_airfoil_at(p, y0 / hs).lower_coordinates(u)[:, 1])))
        assert departure <= dc * dz / 4 + 1e-6, i
        worst = max(worst, departure)
    assert 0.03 < worst < 0.1
    root, tip = (cores.matched(p, 0)["envelope"][0][k] for k in (0, 1))
    th = [np.ptp(poly[:, 1]) / np.ptp(poly[:, 0]) for poly in (root, tip)]
    assert th[1] > th[0] * 1.05  # The panel's tip template is the thicker blend's
    # Without a tip airfoil, the sections are the root airfoil's, exactly
    q = DESIGNS["B'"]
    upper, _ = cores._outer(q, 300.0)
    c = float(wing_cad.chord(q, 300.0 / (q["span"] / 2e-3)))
    assert np.array_equal(upper[:, 1], geo.make_wing_airfoil(q).upper_coordinates(u)[:, 1] * c)


def test_core_ends_no_thinner_than_its_edge():
    for p in (DESIGNS["B'"], DESIGNS["changed"], DESIGNS["tip"]):
        for i, _ in enumerate(cores.panels(p)):
            polys, ranges = cores.matched(p, i)["core_aft"]
            for f in (0, 0.5, 1):
                end = cores.segment((1 - f) * polys[0] + f * polys[1], ranges["end"])
                assert np.ptp(end[:, 1]) >= cores.core_edge_min(p) - 0.01


def test_too_thin_for_an_aft_core_raises():
    p = copy.deepcopy(DESIGNS["rods"])
    p["construction_settings"]["foam"] = "EPS"  # Its 1.5 mm beads: the core may end no thinner
    with pytest.raises(ValueError, match="too thin for a hot-wired aft core"):
        cores.section_layers(p, p["span"] / 2 * 1e3)


def test_mass_check():
    for name, tol in (("B'", {"skin": 0.02, "core": 0.15}), ("B", {"skin": 0.02, "core": 0.15}),
                      ("H", {"skin": 0.05, "core": 0.05})):
        rec = cores.mass_reconciliation(DESIGNS[name])["core"]
        for group, cad, model in cores.mass_check(DESIGNS[name]):
            # The molded core ends at one chord fraction along the half (`core_end_index`): the stand-ins' from 41%
            # chord, the model's foam aft of it is not cut (`mass_reconciliation` says how much)
            aft = sum(m for cause, m in rec.items() if cause.startswith("aft of the core's end")) if group == "core" else 0
            assert cad + aft == pytest.approx(model, rel=tol[group]), (name, group)


@pytest.mark.parametrize("name", list(DESIGNS))
def test_mass_differences_explained(name):
    """Every cause of a difference between the CAD's masses and the model's, quantified, leaves under 1% of it."""
    p = DESIGNS[name]
    rec = cores.mass_reconciliation(p)
    for group, cad, model in cores.mass_check(p):
        assert abs(rec[group]["residual"]) < 0.01 * model, (group, rec[group])
    assert cores.mass_notes(p)[0].startswith("core: CAD")


def test_ruled_solid_volume():
    p = DESIGNS["H"]
    y0, y1 = cores.panels(p)[1]
    polys = cores.matched(p, 1)["core"][0]
    solid = cores.ruled_solid(polys, y0, y1)
    assert solid.isValid()
    assert wing_cad.volume(solid) == pytest.approx(cores._ruled_volume(polys) * (y1 - y0), rel=1e-4)


@pytest.mark.parametrize("name", ["H", "B'", "changed", "rods", "tip"])
def test_cuts_clear_the_core_by_the_kerf(name, tmp_path):
    p = DESIGNS[name]
    k = hotwire._kerf(p)
    for i, _ in enumerate(cores.panels(p)):
        c = hotwire.cuts(p, i)
        datum = np.array([c["block"]["x0"], c["block"]["z0"]])
        X, _, Z = c["block"]["size"]
        polys, _ = cores.matched(p, i)[hotwire._outline_name(p)]
        for end in (0, 1):
            core = polys[end] - datum
            a, b = core, np.roll(core, -1, axis=0)
            for name_ in ("top", "bottom"):
                path = c[name_][end]
                assert len(c[name_][0]) == len(c[name_][1])
                # Distance from each point of the path to the core's outline
                ab = b - a
                ap = path[:, None, :] - a[None]
                f = np.clip(np.sum(ap * ab, axis=2) / np.maximum(np.sum(ab * ab, axis=1), 1e-12), 0, 1)
                dist = np.linalg.norm(ap - f[..., None] * ab, axis=2).min(axis=1)
                assert dist.min() > k * 0.9, (name_, i, end)
                assert (path[:, 0] >= -1e-9).all() and (path[:, 0] <= X + 1e-9).all()
                assert (path[:, 1] >= 0).all() and (path[:, 1] <= Z).all()
    files = hotwire.write_cuts(p, tmp_path)
    passes = 2 if p["wing_construction"] == "H" else 3
    assert len(files) == passes * len(cores.panels(p))
    rows = [r for r in csv.reader(line for line in open(files[0]) if not line.startswith("#"))]
    assert rows[0] == ["X", "Y", "U", "V"] and all(len(r) == 4 for r in rows[1:])


def test_templates():
    p = DESIGNS["B'"]
    t = hotwire.templates(p)
    assert len(t) == 2 * len(cores.panels(p))
    for part in t:
        assert _area(part.outline) > 0 and _simple(part.outline)
        assert part.placement is not None and np.allclose(part.placement[:3, :3] @ [1, 0, 0], [1, 0, 0])


def test_parts_build():
    p = DESIGNS["B'"]
    parts = cores.parts(p)
    groups = {q.group for q in parts}
    assert groups == {"core", "skin", "foam_block", "skin_pattern", "mold_sheet"}
    for q in parts:
        if q.group in ("core", "skin"):
            assert q.shape.isValid(), q.name
        if q.group in ("skin_pattern", "mold_sheet"):
            assert _simple(q.outline) and q.area() > 0
    # The pattern without its trim margin is the skin's area (its volume over its thickness) within 1%
    for side in ("skin_upper", "skin_lower"):
        solid = sum(wing_cad.volume(q.shape) for q in parts if q.group == "skin" and q.name.endswith(side))
        y, lo, hi = cores._develop(p, side, ("outer", "bridge_out"), (1, 1) if side == "skin_upper" else (-1, -1))
        bare = abs(_area(cores._pattern_outline(y, lo, hi, 0.0)))
        assert bare == pytest.approx(solid / cores.skin_thickness(p), rel=0.01)
    assert cores.parts(_load("A_strip")) == [] and cores.section_layers(_load("A_strip"), 0.0) == []


def _read_cut(path):
    """A cut file's block header (span, chord, depth, x0, z0) [mm] and its root and tip paths in the wing half's (x, z)."""
    lines = open(path).read().splitlines()
    block = next(line for line in lines if line.startswith("# Block:"))
    m = re.search(r", ([\d.]+) \(span.* x ([\d.]+) \(X, chord\) x ([\d.]+) \(Y, depth\).* x = (-?[\d.]+), z = (-?[\d.]+) mm",
                  block)
    span, chord, depth, x0, z0 = (float(v) for v in m.groups())
    rows = np.array([[float(v) for v in line.split(",")] for line in lines if line and line[0] in "-0123456789"])
    return (span, chord, depth, x0, z0), rows[:, :2] + [x0, z0], rows[:, 2:] + [x0, z0]


def _distance(points, poly):
    """Each point's distance to an open polyline."""
    a, b = poly[:-1], poly[1:]
    ab, ap = b - a, points[:, None, :] - a[None]
    f = np.clip(np.sum(ap * ab, axis=2) / np.maximum(np.sum(ab * ab, axis=1), 1e-12), 0, 1)
    return np.linalg.norm(ap - f[..., None] * ab, axis=2).min(axis=1)


@pytest.mark.parametrize("name", ["H", "B'", "B", "changed", "tip", "H tip"])
def test_panels_meet_at_joints(name, tmp_path):
    """Each panel's root path in its cut files is the previous panel's tip path (one section of the wing) to 0.05 mm:
    the surfaces, and (B', B) the core's aft end; H's aft face at the web holds each panel's own caps, so not it."""
    p = DESIGNS[name]
    hotwire.write_cuts(p, tmp_path)
    for i in range(1, len(cores.panels(p))):
        y = cores.panels(p)[i][0]
        c = cores._curves(p, y)
        x_front = min(cores.slot_at(p, j, c).x_front for j in (i - 1, i))
        for n, pass_ in ((1, "top"), (2, "bottom")):
            _, _, tip = _read_cut(tmp_path / f"panel{i}_{n}_{pass_}.csv")
            _, root, _ = _read_cut(tmp_path / f"panel{i + 1}_{n}_{pass_}.csv")
            tip, root = tip[1:-1], root[1:-1]  # Not the lead-in and lead-out, at each block's own edges
            assert np.ptp(tip[:, 0]) == pytest.approx(np.ptp(root[:, 0]), abs=0.05), (i, pass_)  # The airfoil's span
            if p["wing_construction"] == "H":
                assert _distance(tip[tip[:, 0] < x_front - 1], root).max() < 0.05, (i, pass_)
                assert _distance(root[root[:, 0] < x_front - 1], tip).max() < 0.05, (i, pass_)
            else:
                assert _distance(tip, root).max() < 0.05 and _distance(root, tip).max() < 0.05, (i, pass_)


@pytest.mark.parametrize("name", ["H", "B'"])
def test_block_sizes_agree(name, tmp_path, monkeypatch):
    """Every block's size, in the cut files' headers, the parts, the templates and the foam sheet, is `foam_block`'s."""
    from feather import drawings

    p = DESIGNS[name]
    blocks = [cores.foam_block(p, i) for i in range(len(cores.panels(p)))]
    for i, b in enumerate(blocks):
        X, Y, Z = b["size"]
        assert Y == pytest.approx(cores.panels(p)[i][1] - cores.panels(p)[i][0])  # Its faces the panel's ends
        for path in hotwire.write_cuts(p, tmp_path):
            if path.name.startswith(f"panel{i + 1}_"):
                assert _read_cut(path)[0] == pytest.approx((round(Y, 1), X, Z, b["x0"], b["z0"]))
    labels = {q.name: q.label for q in cores.parts(p) if q.group == "foam_block"}
    for i, b in enumerate(blocks):
        X, Y, Z = b["size"]
        assert f"{Y:.1f} x {X:.0f} x {Z:.0f} mm" in labels[f"panel{i + 1}_block"]
    for t in hotwire.templates(p):
        X, _, Z = blocks[int(re.match(r"panel(\d+)_", t.name).group(1)) - 1]["size"]
        assert (t.outline >= 0).all() and (t.outline <= [X, Z]).all(), t.name
    tables = []
    table = drawings._table
    monkeypatch.setattr(drawings, "_table", lambda page, xy, header, rows, title=None: (
        tables.append((header, rows)), table(page, xy, header, rows, title))[1])
    drawings.sheet_foam(p, None, None)
    header, rows = next(t for t in tables if "block L x W x H" in t[0])
    col = header.index("block L x W x H")
    assert [r[col] for r in rows] == [f"{b['size'][1]:.1f} x {b['size'][0]:.0f} x {b['size'][2]:.0f}" for b in blocks]
    import matplotlib.pyplot as plt

    plt.close("all")
