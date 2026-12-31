"""The wing's planform (`feather.geometry`): chords and twists at its breaks, about one straight, unswept spar.

Each station's leading edge is f c ahead of the spar and its trailing edge (1 - f) c behind, with straight edges
between the breaks: so the spar runs at f of every rib, and the panels between breaks are ruled surfaces.
"""

import json
from pathlib import Path

import aerosandbox as asb
import aerosandbox.numpy as np
import numpy as onp
import pytest

from feather import design as d
from feather import geometry as geo
from feather import structure

DATA = Path(__file__).parent / "data"
DESIGNS = Path(__file__).parent.parent / "designs"
SAVED_2026 = d.load_params(DATA / "design_2026.json")
# The 2026 design's chords about a straight spar at 30% of every chord, as a new design has them (the saved design
# keeps its straight trailing edge, `wing_line_x_over_c` 1.0, as it was optimized before 2026-12-27)
DESIGN_2026 = {k: v for k, v in SAVED_2026.items() if k != "wing_line_x_over_c"}


def hot_wired() -> dict:
    """The 2026 design cut as three ruled panels a side, with 3 deg of washout and the spar at 35%."""
    params = geo.resample_wing(DESIGN_2026, [0, 0.5, 0.85, 1])
    params.update(wing_twists=[0.0, -1.0, -2.0, -3.0], spar_x_over_c=0.35)
    return params


def section_points(wing: asb.Wing, x_over_c: float) -> onp.ndarray:
    """The point at `x_over_c` of each section's (twisted) chord line, (n, 3) [m]."""
    return onp.array([wing._compute_xyz_of_WingXSec(i, x_nondim=x_over_c, z_nondim=0) for i in range(len(wing.xsecs))], dtype=float)


def distance_from_line(points: onp.ndarray) -> onp.ndarray:
    """The distance of each point from the straight line through the first and the last [m]."""
    direction = (points[-1] - points[0]) / onp.linalg.norm(points[-1] - points[0])
    return onp.linalg.norm(onp.cross(points - points[0], direction), axis=1)


@pytest.mark.parametrize("params", [DESIGN_2026, hot_wired()], ids=["design_2026", "hot_wired"])
def test_spar_straight_unswept_and_at_f_of_every_station(params):
    wing = geo.make_wing(params)
    f = params["spar_x_over_c"]
    spar = section_points(wing, f)
    assert distance_from_line(spar).max() < 1e-6  # Straight, through every (twisted) section
    assert onp.ptp(spar[:, 0]) < 1e-9  # Unswept
    assert spar[0, 0] == pytest.approx(f * params["wing_chords"][0])
    # In the planform, f of every chord is ahead of the spar
    chords = onp.array([float(x.chord) for x in wing.xsecs])
    untwisted = geo.make_wing({**params, "wing_twists": [0.0] * len(params["wing_twists"])})
    x_le = onp.array([float(x.xyz_le[0]) for x in untwisted.xsecs])
    assert onp.allclose((spar[:, 0] - x_le) / chords, f)
    # And the spar's root and end, as the CAD and the drawing take them, lie on that line in the planform
    for end in geo.spar_ends(params):
        assert float(end[0]) == pytest.approx(spar[0, 0])


def test_edges_straight_between_breaks():
    params = hot_wired()
    eta = geo.wing_stations(params)
    breaks = geo.wing_breaks(params)
    assert set(breaks) <= set(eta)  # The analysis grid holds the breaks
    assert len(eta) > len(breaks)  # And the grid between them
    wing = geo.make_wing({**params, "wing_twists": [0.0] * 4})
    for edge in (0.0, 1.0):
        points = section_points(wing, edge)
        for a, b in zip(breaks[:-1], breaks[1:]):
            panel = points[(eta >= a - 1e-9) & (eta <= b + 1e-9)]
            assert len(panel) >= 2
            assert distance_from_line(panel).max() < 1e-9
        # And kinked at the inner breaks: three panels, not one straight edge
        assert distance_from_line(points).max() > 1e-4
    assert onp.allclose(geo.wing_chords(params, breaks), params["wing_chords"])


def test_migration_of_the_old_planform():
    old = dict(DESIGN_2026)
    for key in ("wing_station_eta", "wing_chords", "wing_twists", "spar_x_over_c"):
        del old[key]
    old.update(wing_root_chord=0.2, wing_taper=0.4, wing_rounding=0.47)
    new = geo.migrate_planform(old, shift=0.05)
    assert new["wing_line_x_over_c"] == 1.0  # The old straight trailing edge
    eta = onp.asarray(new["wing_station_eta"])
    assert onp.allclose(eta, onp.asarray(geo.wing_stations({})))  # The old cross-sections
    chord = 0.2 * (1 - 0.4 * eta - 0.47 * (1 - onp.sqrt(1 - eta**2)))
    assert onp.allclose(new["wing_chords"], chord)
    assert new["wing_twists"] == [0.0] * len(eta)
    assert new["spar_x_over_c"] == 0.3
    assert not {"wing_root_chord", "wing_taper", "wing_rounding"} & set(new)
    for key in ("x_nose", "x_tail", "ballast_x"):
        assert new[key] == pytest.approx(old[key] - 0.05)
    # By default it is exact: the leading edge where it was (the trailing edge straight at the root's), and the
    # body where it was
    default = geo.migrate_planform(old)
    assert onp.allclose(onp.asarray(geo.wing_leading_edge_x(default, chord, eta)), 0.2 - chord)
    wing = geo.make_wing(default)
    assert onp.allclose([float(x.xyz_le[0] + x.chord) for x in wing.xsecs], 0.2)
    for key in ("x_nose", "x_tail", "ballast_x"):
        assert default[key] == old[key]


def test_swept_spar_is_straight():
    """With `wing_sweep`, the spar stays one straight line at f of every chord, swept back by that angle."""
    params = {**hot_wired(), "wing_sweep": 5.0}
    wing = geo.make_wing({**params, "wing_twists": [0.0] * 4})
    f = params["spar_x_over_c"]
    spar = section_points(wing, f)
    assert distance_from_line(spar).max() < 1e-9
    y = spar[:, 1] / np.cosd(params["wing_dihedral"])  # Along the wing's own plane
    assert onp.allclose(onp.diff(spar[:, 0]) / onp.diff(y), np.tand(5.0))
    eta = geo.wing_stations(params)
    assert onp.allclose(onp.asarray(geo.spar_x(params, eta)), spar[:, 0])


@pytest.mark.parametrize(
    "path",
    [*sorted(p for folder, names in ((DESIGNS, "*"), (DATA, "design_2026"), (DATA, "option_*")) for p in folder.glob(f"{names}.json") if "." not in p.stem)],
    ids=lambda p: p.stem,
)
def test_saved_designs_are_migrated(path):
    params = d.load_params(path)
    assert not {"wing_root_chord", "wing_taper", "wing_rounding"} & set(params)
    n = len(params["wing_station_eta"])
    assert len(params["wing_chords"]) == len(params["wing_twists"]) == n
    assert len(params["spar_diameters"]) == len(geo.wing_stations(params))
    assert params["wing_station_eta"][0] == 0 and params["wing_station_eta"][-1] == 1


def test_washout_through_make_wing():
    params = dict(DESIGN_2026)
    n = len(params["wing_station_eta"])
    params["wing_twists"] = list(onp.linspace(0, -3, n))
    elastic = onp.linspace(0, 0.5, n)
    wing = geo.make_wing(params, twist=elastic)
    assert onp.allclose([float(x.twist_deg) for x in wing.xsecs], onp.linspace(0, -3, n) + elastic)
    # Washed out, the tip's trailing edge stands up, by (1 - f) c sin(3 deg) above the spar
    f, c_tip = params["spar_x_over_c"], params["wing_chords"][-1]
    rise = section_points(geo.make_wing(params), 1.0)[-1] - section_points(geo.make_wing(params), f)[-1]
    assert rise[2] == pytest.approx((1 - f) * c_tip * np.sind(3) * np.cosd(params["wing_dihedral"]), rel=1e-3)
    # It unloads the tips: less lift at the same angle of attack, and the airplane flies
    op_point = asb.OperatingPoint(velocity=3.0, alpha_deg=4.0)
    lift = [
        float(asb.AeroBuildup(asb.Airplane(wings=[geo.make_wing(p)]), op_point, model_size="small").run()["CL"])
        for p in (DESIGN_2026, params)
    ]
    assert 0.8 * lift[0] < lift[1] < lift[0]


def test_roughness():
    params = hot_wired()
    params.update(wing_chords=[0.2, 0.15, 0.1, 0.05], wing_twists=[0.0, -1.0, -2.0, -3.0])
    assert onp.allclose(geo.wing_roughness(params), 0)  # Straight across the breaks
    params.update(wing_chords=[0.2, 0.16, 0.1, 0.05], wing_twists=[0.0, 0.0, -2.0, -3.0])
    chord, twist = geo.wing_roughness(params)
    assert chord == pytest.approx(((0.1 - 0.32 + 0.2) ** 2 + (0.05 - 0.2 + 0.16) ** 2) / 0.2**2)
    assert twist == pytest.approx((-2.0) ** 2 + 1.0**2)


def test_resample_wing():
    params = geo.resample_wing(DESIGN_2026, [0, 0.4, 0.8, 1])
    eta = geo.wing_stations(params)
    assert onp.allclose(eta, onp.union1d(geo.wing_stations({}), [0.4, 0.8]))
    assert onp.allclose(params["wing_chords"], onp.interp([0, 0.4, 0.8, 1], DESIGN_2026["wing_station_eta"], DESIGN_2026["wing_chords"]))
    assert geo.spar_end(params) == geo.spar_end(DESIGN_2026)
    old_eta, old_d = geo.wing_stations(DESIGN_2026), onp.array(DESIGN_2026["spar_diameters"])
    new_d = onp.array(params["spar_diameters"])
    assert new_d[onp.isclose(eta, 0.4)] == old_d[onp.searchsorted(old_eta, 0.4) - 1]  # The tube that runs there
    assert onp.all(onp.diff(new_d[new_d > 0]) <= 0)  # Still stepped down


def test_casadi_and_floats_agree():
    """In an asb.Opti problem, with the planform's parameters as variables, the functions give the same numbers."""
    params = hot_wired()
    opti = asb.Opti()
    symbolic = dict(params)
    for key in ("wing_chords", "wing_twists"):
        symbolic[key] = opti.variable(init_guess=onp.array(params[key]))
    symbolic["spar_x_over_c"] = opti.variable(init_guess=params["spar_x_over_c"])
    for function in (
        geo.wing_chords,
        geo.wing_twists,
        geo.spar_x,
        lambda p: geo.wing_roughness(p)[0],
        lambda p: geo.wing_roughness(p)[1],
        lambda p: geo.make_wing(p).area(),
        lambda p: geo.make_wing(p).aerodynamic_center()[0],
        lambda p: structure.wing(p)["depth"],
        lambda p: structure.wing(p)["EI"],
        lambda p: structure.twist(structure.wing(p), 10.0, -0.1, 0.8, 1.0, 5.0),
    ):
        expression = function(symbolic)
        assert np.is_symbolic(expression)
        assert onp.allclose(onp.ravel(opti.value(expression, opti.initial())), onp.ravel(onp.asarray(function(params), dtype=float)))


def test_optimization_builds_and_iterates():
    """design._problem builds with the planform free, and IPOPT takes an iteration (about 3 min)."""
    import optimize

    guess = json.loads((DATA / "design_2026.performance.json").read_text())
    settings = optimize.SETTINGS
    opti, design, outputs = d._problem(settings, SAVED_2026, free=True, guess=guess)
    assert np.is_symbolic(design.params["wing_chords"]) and np.is_symbolic(design.params["spar_x_over_c"])
    sol = opti.solve(
        max_iter=1,
        behavior_on_failure="return_last",
        verbose=False,
        options={"ipopt.hessian_approximation": "limited-memory"},
    )
    stats = sol.stats()
    assert stats["iter_count"] == 1 and stats["return_status"] == "Maximum_Iterations_Exceeded"
    chords = onp.asarray(sol(design.params["wing_chords"]), dtype=float)
    assert onp.all(onp.isfinite(chords)) and onp.all(chords > 0)
    assert sol(design.params["wing_twists"])[0] == 0  # The root's twist is the datum
    assert onp.isfinite(sol(outputs["sink_rate"]))


def test_chord_bends_are_zero_or_less_for_a_concave_chord():
    """The slopes over eta, uneven stations and all: straight is zero, a tip longer than its bay leads to is above it."""
    bends = lambda chords, eta: geo.chord_bends(dict(wing_chords=chords, wing_station_eta=eta))  # noqa: E731
    assert bends([0.2, 0.18, 0.12], [0, 0.25, 1.0]) == pytest.approx([-0.4, 0.0])
    assert np.all(bends([0.2, 0.2, 0.18, 0.1], [0, 0.3, 0.6, 1.0]) <= 1e-12)
    assert bends([0.2, 0.19, 0.17, 0.16], [0, 1 / 3, 2 / 3, 1.0])[-1] > 0
    assert bends([0.2, 0.21, 0.17], [0, 0.5, 1.0])[0] > 0  # It grows outward
