"""Smoke tests of the CAD of the wing half and of its molds, on the 2023 design."""

import copy

import pytest

from feather import design as d
from feather import geometry as geo
from feather import hardware as hw
from feather.cad import molds as molds_cad
from feather.cad import wing as wing_cad

params = d.load_params("designs/design_2023.json")


def test_wing_half_volume_matches_aerosandbox():
    solid = wing_cad.wing_half_solid(params, spar_bore=False)
    assert solid.isValid()
    expected = geo.make_wing(params).volume() / 2 * 1e9  # mm^3
    assert wing_cad.volume(solid) == pytest.approx(expected, rel=0.02)
    bb = solid.BoundingBox()
    assert bb.ymin == pytest.approx(0, abs=1e-3)
    assert bb.ymax == pytest.approx(params["span"] / 2 * 1e3, abs=1e-2)
    assert bb.xmax == pytest.approx(params["wing_root_chord"] * 1e3, abs=1e-2)


def test_wing_half_has_spar_bore():
    without = wing_cad.volume(wing_cad.wing_half_solid(params, spar_bore=False))
    with_bore = wing_cad.wing_half_solid(params)
    assert with_bore.isValid()
    root, end = wing_cad.spar_axis(params)
    bore = 3.14159 / 4 * (hw.spar_outer_diameter * 1e3) ** 2 * ((end - root) ** 2).sum() ** 0.5  # mm^3
    assert without - wing_cad.volume(with_bore) == pytest.approx(bore, rel=0.05)
    assert wing_cad.check_spar_fits(params) >= 0.5


def test_spar_that_does_not_fit_raises():
    thin = copy.deepcopy(params)
    thin["wing_airfoil_upper_weights"] = [0.3 * w for w in thin["wing_airfoil_upper_weights"]]
    thin["wing_airfoil_lower_weights"] = [0.3 * w for w in thin["wing_airfoil_lower_weights"]]
    with pytest.raises(ValueError, match="spar does not fit"):
        wing_cad.check_spar_fits(thin)


def test_mold_pieces_are_valid_and_fit_the_bed():
    molds = molds_cad.make_molds(params)
    pieces = molds.upper + molds.lower
    assert len(molds.upper) >= 2 and len(molds.lower) >= 2  # The half-span is longer than the bed
    assert not set(molds.upper_splits) & set(molds.lower_splits)  # Staggered
    for piece in pieces:
        assert piece.isValid()
        assert len(piece.Solids()) == 1
        assert molds_cad.fits_bed(piece)
    assert 500 < molds_cad.mass(molds) < 5000  # g
