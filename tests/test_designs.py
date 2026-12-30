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

ROOT = Path(__file__).parent.parent
DESIGNS = [*sorted(p for p in (ROOT / "designs").glob("*.json") if "." not in p.stem),  # Not <name>.performance.json or .settings.json
           *(ROOT / "tests" / "data" / f"{name}.json" for name in ("design_2026", "option_cast_foam_ascent_300", "option_foam_core_ascent_300"))]


@pytest.fixture(scope="module", params=DESIGNS, ids=[path.stem for path in DESIGNS])
def params(request):
    return d.load_params(request.param)


def test_airfoil_surfaces_do_not_cross(params):
    """At every station, as cut: a design may have a tip airfoil of its own (`geometry.wing_airfoil_at`), and the section that the air sees
    under an open bottom (`constructions.air_section`) is the film alone aft of the spar."""
    for airfoil in geo.wing_airfoil_at(params, geo.wing_stations(params)):
        thickness = np.array(airfoil.local_thickness(x_over_c=np.linspace(0.01, 0.99, 99)), dtype=float)
        assert thickness.min() > 0, f"the surfaces cross: thickness {thickness.min():+.4f} of the chord"


def _with_tip(params, thickness_ratio):
    """`params` with a tip airfoil of its own: the root's camber line, its thickness times `thickness_ratio`."""
    up, lo = np.array(params["wing_airfoil_upper_weights"]), np.array(params["wing_airfoil_lower_weights"])
    out = dict(params)
    out.update(wing_tip_airfoil_upper_weights=((up + lo) / 2 + thickness_ratio * (up - lo) / 2).tolist(),
               wing_tip_airfoil_lower_weights=((up + lo) / 2 - thickness_ratio * (up - lo) / 2).tolist(),
               wing_tip_airfoil_leading_edge_weight=params["wing_airfoil_leading_edge_weight"],
               wing_tip_airfoil_TE_thickness=params["wing_airfoil_TE_thickness"])
    return out


def test_tip_airfoil(params):
    """
    A design without a tip airfoil has one airfoil, the very same object at every station; a tip airfoil equal
    to the root's builds the same wing; a thicker one leaves the root's station as it was, and each other station's
    airfoil is the blend of the two by its eta. A design with a tip airfoil of its own is taken without it.
    """
    params = {k: v for k, v in params.items() if not k.startswith("wing_tip_airfoil_")}
    eta = geo.wing_stations(params)
    airfoils = geo.wing_airfoil_at(params, eta)
    assert all(a is airfoils[0] for a in airfoils) and airfoils[0].name == geo.make_wing_airfoil(params).name

    def wing(p):
        ws = d.wing_structure_of(p)
        mass = sum(m for m, _ in ws["parts"].values())
        return np.ravel(np.asarray(ws["EI"], dtype=float)), np.ravel(np.asarray(mass, dtype=float))

    EI, mass = wing(params)
    EI_same, mass_same = wing(_with_tip(params, 1.0))
    assert np.allclose(EI_same, EI, rtol=1e-12, atol=0) and np.allclose(mass_same, mass, rtol=1e-12, atol=0)

    thicker = _with_tip(params, 1.3)
    EI_tip, mass_tip = wing(thicker)
    assert EI_tip[0] == pytest.approx(EI[0], rel=1e-12) and mass_tip[0] == pytest.approx(mass[0], rel=1e-12)
    assert np.all(EI_tip[1:] > EI[1:]) and np.all(mass_tip[1:] > mass[1:])
    x = np.linspace(0.05, 0.95, 19)
    root, tip = (np.asarray(geo.wing_airfoil_at(thicker, e).local_thickness(x), dtype=float) for e in (0.0, 1.0))
    assert np.all(tip > root)
    for e, a in zip(eta, geo.wing_airfoil_at(thicker, eta)):
        assert np.allclose(np.asarray(a.local_thickness(x), dtype=float), (1 - e) * root + e * tip, rtol=1e-9, atol=1e-12)


def test_spar_fits(params):
    """Where the spar really runs (`geometry.spar_x`: on a new design one straight line), at whatever fraction of
    each section's chord that falls in the wing as built (`geometry.make_wing`). A spar of caps on a web fits if the web has room between them."""
    if d.is_2026_construction(params):
        assert np.all(np.asarray(d.wing_structure_of(params)["section"]["h_web"], dtype=float) > 0)
        return
    wing = geo.make_wing(params)
    x_spar = np.asarray(geo.spar_x(params, geo.wing_stations(params)), dtype=float)
    x_over_c = np.array(
        [(xs - float(x.xyz_le[0])) / (float(x.chord) * np.cos(np.radians(float(x.twist_deg)))) for xs, x in zip(x_spar, wing.xsecs)]
    )
    chord = np.array([float(x.chord) for x in wing.xsecs])
    depth = np.array([float(x.airfoil.local_thickness(f)) for x, f in zip(wing.xsecs, x_over_c)]) * chord
    cover = np.array(structure.wing(params)["cover"], dtype=float)
    room = depth - np.array(params["spar_diameters"]) - 2 * cover
    has_spar = np.array(params["spar_diameters"]) > 0
    assert np.all(room[has_spar] >= -1e-6), f"the spar stands out of the wing by {-room[has_spar].min() * 1e3:.2f} mm"
