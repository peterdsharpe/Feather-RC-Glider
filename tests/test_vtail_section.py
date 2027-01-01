"""The V-tail's section (`geometry.vtail_section`): the sheet as the CAD sands it, by its thickness, its edges and its chord; and its lift, as plates like it were measured."""

from pathlib import Path

import aerosandbox as asb
import casadi as cas
import numpy as np
import pytest

from feather import design as d
from feather import geometry as geo

PARAMS = d.load_params(Path(__file__).parents[1] / "designs" / "feather.json")


@pytest.mark.parametrize("chord", [0.04, 0.061])
def test_is_the_sheet_that_the_cad_sands(chord):
    from feather.review import evidence

    x = np.linspace(0.02, 0.98, 97)
    section, cut = geo.vtail_section(PARAMS, chord), evidence.flat_panel(PARAMS, chord)
    assert section.local_thickness(x) == pytest.approx(cut.local_thickness(x), abs=0.01)
    assert np.mean(np.abs(section.local_thickness(x) - cut.local_thickness(x))) < 2e-3
    assert section.max_camber() == pytest.approx(0, abs=1e-9)
    # A nose sanded to a point further back takes off in front only; a thinner sheet is thinner
    sharper, thinner = geo.vtail_section({**PARAMS, "vtail_nose_length": 6e-3}, chord), geo.vtail_section({**PARAMS, "vtail_sheet_thickness": 2e-3}, chord)
    assert sharper.local_thickness(0.02) < 0.7 * section.local_thickness(0.02) and sharper.local_thickness(0.5) == pytest.approx(section.local_thickness(0.5), abs=3e-3)
    assert thinner.max_thickness() == pytest.approx(section.max_thickness() * 2.054 / 3.054, rel=0.05)


def test_moves_smoothly_with_the_chord():
    """Its slope, for the optimizer: by CasADi as by differences."""
    c = cas.MX.sym("c")
    weights = geo.vtail_section(PARAMS, c).upper_weights
    slope = cas.Function("slope", [c], [cas.jacobian(weights, c)])
    for at in (0.035, 0.05, 0.07):
        high, low = (np.asarray(geo.vtail_section(PARAMS, at + step).upper_weights, dtype=float) for step in (1e-6, -1e-6))
        assert np.ravel(slope(at)) == pytest.approx((high - low) / 2e-6, rel=1e-3, abs=1e-2)


def test_lifts_as_measured():
    """Okamoto, Yasuda and Azuma's plate 5% thick near Re 10,000 (`hardware.vtail_section_n_crit`): its lift within 0.05 to 14 deg, so no fall behind the stall."""
    section = geo.tail_airfoil({**PARAMS, "vtail_chords": [0.061] * 6})
    measured = {2.0: 0.18, 4.1: 0.395, 5.0: 0.49, 6.3: 0.595, 8.0: 0.60, 10.0: 0.60, 12.2: 0.61, 14.0: 0.65}
    lift = section.get_aero_from_neuralfoil(alpha_deg=np.array(list(measured)), Re=1e4, model_size="medium", xtr_lower=0.3, n_crit=11.0)["CL"]  # Whatever the wing's
    assert lift == pytest.approx(np.array(list(measured.values())), abs=0.05)
    assert isinstance(section, asb.Airfoil) and section.max_thickness() == pytest.approx(0.03, abs=1e-3)  # Its outline, for areas and masses


def test_boom_is_held_by_the_pylon():
    from feather.cad import wing_mount

    assert geo.wing_mount_end(PARAMS) * 1e3 == pytest.approx(wing_mount.layout(PARAMS)["x_tail"], abs=1.0)


def test_a_core_sanded_thinner_toward_the_tip():
    """Each station's section and strength are its own thickness's; the panel weighs its mean; nothing changes where the tip is as thick as the root."""
    from feather import structure

    same, thin = ({**PARAMS, "vtail_tip_sheet_thickness": t} for t in (3e-3, 1.5e-3))
    q = 60.0
    for key, loads in structure.vtail_sheet_loads(PARAMS, q).items():
        assert loads == pytest.approx(structure.vtail_sheet_loads(same, q)[key], rel=1e-12)
        assert np.all(structure.vtail_sheet_loads(thin, q)[key][1:] > loads[1:])
    assert structure.tail_panel_reversal_dynamic_pressure(thin, 3e-3) < structure.tail_panel_reversal_dynamic_pressure(PARAMS, 3e-3)
    assert structure.vtail_areal_density(PARAMS) == pytest.approx(PARAMS["vtail_areal_density"]) and structure.vtail_areal_density(thin) < structure.vtail_areal_density(same) - 0.015
    tip = geo.make_vtail(thin).xsecs[0].airfoil.stations[-1]
    assert tip.max_thickness() == pytest.approx(1.554e-3 / PARAMS["vtail_chords"][-1], rel=0.08)
