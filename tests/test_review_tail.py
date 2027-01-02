"""The tail's small decisions (feather/review/tail.py) and the finite elements behind its horns (feather/analysis/horn.py)."""
import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("cadquery")

from feather import design as d  # noqa: E402
from feather import hardware as hw  # noqa: E402
from feather import repairs, review  # noqa: E402
from feather.analysis import horn  # noqa: E402
from feather.cad import tail  # noqa: E402
from feather.review import tail as topic  # noqa: E402

DESIGN = Path(__file__).parents[1] / "designs" / "feather.json"


@pytest.fixture(scope="module")
def built():
    return d.load_params(DESIGN), json.loads(DESIGN.with_name("feather.performance.json").read_text())


def test_a_brick_bends_as_a_plate_does():
    """Patch and bending: one layer of bricks as thin as the horn's foot, clamped at one end, gives what beam theory does."""
    import scipy.linalg

    n, size, E = 10, (1.0, 1.0, 0.3), horn.MATERIALS[horn.PLA][0]
    K, N = horn._brick(size, horn.PLA)[0], 4 * (n + 1)
    whole = np.zeros((3 * N, 3 * N))
    for k in range(n):
        nodes = np.array([4 * (k + (a > 0)) + 2 * (c > 0) + (b > 0) for a, b, c in horn._CORNERS])
        dofs = (3 * nodes[:, None] + np.arange(3)).ravel()
        whole[np.ix_(dofs, dofs)] += K
    assert np.allclose(whole @ np.tile([1.0, 0, 0], N), 0, atol=1e-6) and scipy.linalg.eigvalsh(K).min() > -1e-6
    F = np.zeros(3 * N)
    F[3 * np.arange(4 * n, N) + 2] = 0.25
    give = np.linalg.solve(whole[12:, 12:], F[12:]).reshape(-1, 3)[-4:, 2].mean()
    assert give == pytest.approx(n**3 / (3 * E * size[2] ** 3 / 12), rel=0.1)


@pytest.fixture(scope="module")
def solved(built):
    made = horn.ways(built[0])
    return {k: (horn.solve(made[k], fine=1.5), made[k]) for k in ("foot", "narrow")}


def test_the_foot_carries_the_knock_as_by_hand(solved):
    """A stiff foot on foam: the knock's moment about the skin over the foot's section modulus, and the forces in balance across the foam under it."""
    for r, made in solved.values():
        arm = made["arm"] - made["depth"]
        foam = horn.peaks(r, horn.KNOCK)["foam"]
        by_hand = arm / (made["length"] * made["width"] ** 2 / 6)
        assert 0.7 * by_hand < foam < 3.5 * by_hand  # The foot and the skins bend: the edge of a wide one carries less, its middle more
        # The shear across the whole panel, at the clamp's side of the horn, is the force itself
        y = np.unique(r["y"][r["y"] > made["width"] / 2 + 4])[0]
        cut = (r["y"] == y) & (r["material"] == horn.FOAM)
        through = float(np.sum(r["stress"][cut][:, 1, 1] * r["size"][cut, 0] * r["size"][cut, 2]))
        for x, along, size, stress in r["skins"]:
            k = np.isclose(along, y)
            through += float(np.sum(stress[k][:, 1, 1] * size[k, 0])) * hw.vtail_skins["glass"]["thickness"] * 1e3
        assert through == pytest.approx(-1.0, abs=0.12)


def test_a_knock_breaks_the_fin_before_the_skin_comes_off(built, solved):
    params, perf = built
    wide, narrow = (horn.loads_at_failure(solved[k][0], params) for k in ("foot", "narrow"))
    assert wide["knock"]["foam"] > 1.4 * wide["knock"]["fin"] and wide["knock"]["foam"] > 1.4 * narrow["knock"]["foam"]
    rod = min(min(v["foam"], v["skin"]) for k, v in wide.items() if k.startswith("rod"))
    link = tail.pushrod_loads(params, perf)
    assert rod > 4 * max(horn.SERVO_STALL, link["dive_full"]) and rod > 2 * link["buckling"]
    # The pulls in the build are as hard as a stalled servo, and under a third of what breaks anything
    assert horn.PULL_TEST["rod"] * hw.g / 1e3 == pytest.approx(horn.SERVO_STALL, rel=0.05) and horn.PULL_TEST["rod"] >= tail.servo_test_load(params, perf)
    assert horn.PULL_TEST["side"] * hw.g / 1e3 < min(wide["knock"].values()) / 3


def test_what_was_computed_is_what_is_drawn(built, solved):
    """The saved study, by the finer grid, is of today's horn, and the repairs' sheet says its load."""
    params, _ = built
    saved = review.saved("tail", params)
    assert set(saved["ways"]) == set(horn.WAYS)
    coarse = horn.loads_at_failure(solved["foot"][0], params)["knock"]
    for k, v in saved["ways"]["foot"]["fails"]["knock"].items():
        assert v == pytest.approx(coarse[k], rel=0.2), k
    assert repairs.HORN_KNOCK * hw.g / 1e3 == pytest.approx(saved["ways"]["foot"]["fails"]["knock"]["fin"], rel=0.03)
    assert saved["unbonded"]["foot"] > 2 * saved["unbonded"]["narrow"]


def test_a_fairing_never_pays(built):
    """The flat face: a boat-tail weighs more than even the most drag that the face can have is worth, a cone more than it saves by Hoerner's rule; and its size is the print's."""
    params, perf = built
    m = topic.mount(params, perf)
    rear = [f for f in tail.vtail_mount(params).val().Faces() if f.normalAt().x > 0.999 and f.Center().x > params["x_tail"] * 1e3 - 0.6]
    held = np.pi * m["boom"][0] ** 2 + 2 * (tail.panel_thickness(params) + tail.slot_clearance) * params["vtail_tab_depth"] * 1e3  # The boom's and the tabs' holes in it
    assert sum(f.Area() for f in rear) == pytest.approx(m["face"] - held, rel=0.02)
    gram = 0.8  # [mm/s] of sink, about, with the same wing
    for k, drag in (("cone", "drag"), ("boat_tail", "most")):
        saves = 1e3 * m["sink_per_area"] * (m["ways"]["toed"][drag] - m["ways"][k][drag])
        assert saves < gram * (1 + m["ballast"]) * m["ways"][k]["mass"]
    assert m["boundary"] > 0.8 * m["high"]  # The boom's air, slowed, covers the face


def test_the_toed_in_cut_clears_as_drawn(built):
    params, perf = built
    c = topic.cut(params, perf)
    a, b = (tail.vtail_panel(params, side, tail.travel(params)).val().Solids()[1] for side in (1, -1))
    assert c["gap"] == pytest.approx(a.distance(b), abs=0.02) and c["gap"] > 2 * tail.gap - 0.05
    assert c["touch"] > tail.travel(params) + 3 and c["gain"] == pytest.approx((c["start"][1] - c["start"][0]) * c["chord"] / 200)
    assert c["corner"]["frequency"] > 1000 and c["corner"]["bend"] < 0.01
