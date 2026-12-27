"""Every saved design is a physical airplane: its airfoil's surfaces do not cross, and its spar fits.

An optimizer finds whatever the model leaves open: the 2026 built-up design of 2026-12-27 morning had a
lower surface 2.8% of the chord above its upper one, and NeuralFoil scored it at 0.93 confidence.
"""

from pathlib import Path

import numpy as np
import pytest

from feather import design as d
from feather import geometry as geo
from feather import structure

DESIGNS = sorted(
    path
    for path in (Path(__file__).parent.parent / "designs").glob("*.json")
    if not path.name.endswith(".performance.json") and path.stem not in ("trades", "compare")
)


@pytest.fixture(scope="module", params=DESIGNS, ids=[path.stem for path in DESIGNS])
def params(request):
    return d.load_params(request.param)


def test_airfoil_surfaces_do_not_cross(params):
    airfoil = d.make_design(params).wing.xsecs[0].airfoil
    thickness = np.array(airfoil.local_thickness(x_over_c=np.linspace(0.01, 0.99, 99)), dtype=float)
    assert thickness.min() > 0, f"the surfaces cross: thickness {thickness.min():+.4f} of the chord"


def test_spar_fits(params):
    """Where the spar really runs (`geometry.spar_x`: on a new design one straight line), at whatever fraction of
    each section's chord that falls in the wing as built (`geometry.make_wing`)."""
    wing = geo.make_wing(params)
    x_spar = np.asarray(geo.spar_x(params, geo.wing_stations(params)), dtype=float)
    x_over_c = np.array(
        [(xs - float(x.xyz_le[0])) / (float(x.chord) * np.cos(np.radians(float(x.twist)))) for xs, x in zip(x_spar, wing.xsecs)]
    )
    chord = np.array([float(x.chord) for x in wing.xsecs])
    depth = np.array([float(x.airfoil.local_thickness(f)) for x, f in zip(wing.xsecs, x_over_c)]) * chord
    cover = np.array(structure.wing(params)["cover"], dtype=float)
    room = depth - np.array(params["spar_diameters"]) - 2 * cover
    has_spar = np.array(params["spar_diameters"]) > 0
    assert np.all(room[has_spar] >= -1e-6), f"the spar stands out of the wing by {-room[has_spar].min() * 1e3:.2f} mm"
