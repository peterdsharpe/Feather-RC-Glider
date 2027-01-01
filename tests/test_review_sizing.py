"""What sizes each part, and the flutter model behind it (feather/review/sizing.py, feather/analysis/flutter.py)."""
import json
from pathlib import Path

import numpy as np
import pytest

from feather import design as d
from feather import review, structure
from feather.analysis import flutter
from feather.cad import tail
from feather.review import sizing

DESIGN = Path(__file__).parents[1] / "designs" / "feather.json"


@pytest.fixture(scope="module")
def params():
    return d.load_params(DESIGN)


def test_goland_wing():
    found = flutter.goland()
    assert found["speed"] == pytest.approx(found["exact_speed"], rel=0.02)
    assert found["frequency"] == pytest.approx(found["exact_frequency"], rel=0.03)


def test_the_hinge_moment_is_glauerts(params):
    """In steady flow the strip's moment about the hinge is that of the linkage's loads (`structure.hinge_moment_coefficient`, on the flap's chord)."""
    hinge = params["vtail_hinge_fraction"]
    _, _, Ka, R, _, S0 = flutter.strip_air(0.5, hinge, 1.0, 1.0)
    assert 2 * (R[2] * S0[2] - Ka[2, 2]) == pytest.approx(-structure.hinge_moment_coefficient(hinge) * (1 - hinge) ** 2, rel=1e-3)


def test_the_frame_weighs_what_the_airplane_does(params):
    frame, props = flutter.Airplane(params), d.make_design(params).mass_props_TOGW
    move = np.zeros((frame.M.shape[0], 6))
    for place, master, T in frame.T:
        if np.array_equal(T, np.eye(6)):
            move[6 * master : 6 * master + 6] = flutter._carried(place - np.array([float(v) for v in props.xyz_cg]))
    whole = move.T @ frame.M @ move
    assert whole[2, 2] == pytest.approx(float(props.mass), rel=0.01)
    assert abs(whole[2, 4] / whole[2, 2]) < 2e-3  # [m], of the CG
    for k, inertia in ((3, props.Ixx), (4, props.Iyy), (5, props.Izz)):
        assert whole[k, k] == pytest.approx(float(inertia), rel=0.03)
    assert np.max(np.abs(frame.K[:-2, :-2] @ move[:-2])) < 1e-3  # Moved as a rigid body, nothing bends
    rod = sizing.rod_stiffness(params, json.loads(DESIGN.with_name("feather.performance.json").read_text()))
    speeds = np.arange(1.0, 16.0, 1.0)
    assert flutter.onset(speeds, frame.roots(speeds, rod)) is None
    assert flutter.onset(speeds, frame.roots(speeds, 0.0))[0] < 3


def test_shear_centre():
    """A box whose top and bottom carry the bending, its front and its web alike: in the middle. With the bending in the caps alone: 2 A / (S t_w / t + h)."""
    L, h = 1.0, 0.1
    front = np.linspace(h, -h, 41)
    wall = np.vstack([np.c_[np.linspace(0, -L, 401), np.full(401, h)], np.c_[np.full(41, -L), front][1:], np.c_[np.linspace(-L, 0, 401), np.full(401, -h)][1:]])
    length = np.hypot(*np.diff(wall, axis=0).T)
    flat = np.abs(np.diff(wall[:, 1])) < 1e-12
    assert sizing.shear_centre(wall, [0, *(length * flat), 0], length, 2 * h) == pytest.approx(0.5, abs=1e-3)
    assert sizing.shear_centre(wall, [1, *(1e-9 * length), 1], length, 2 * h) == pytest.approx(2 * L * 2 * h / (length.sum() + 2 * h), rel=1e-3)


def test_held_by():
    check = lambda kind, used, price=None: dict(kind=kind, used=used, price=price)  # noqa: E731
    assert sizing.held_by([check("strength", 0.2)], "stock") == ["stock"]
    assert sizing.held_by([check("strength", 0.5), check("stiffness", 0.97)], "stock") == ["stiffness", "stock"]
    assert sizing.held_by([check("strength", 0.9, price=1e-4)], None) == ["strength"]
    assert sizing.held_by([check("strength", 0.6)], None) == ["handling"]


def test_saved(params):
    saved = review.saved("sizing", params)
    assert saved["needed"] and max(saved["needed"].values()) < 0.02 * saved["rod"]


def test_balance_cures_the_free_tail_where_it_moves(params):
    """A balanced ruddervator does not swing with the boom's twist, if its weight is out where the panel moves as much; next to the horn it is not."""
    speeds = np.arange(1.0, 12.0, 0.5)
    onset = lambda at: flutter.onset(speeds, flutter.Airplane(params, balance=1.0, at_span=at).roots(speeds, 0.0))  # noqa: E731
    assert onset(0.5) is None and onset(0.1)[0] < 4
