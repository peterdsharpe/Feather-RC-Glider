"""
Where the flow under the wing turns turbulent, in every analysis with NeuralFoil.

An open-bottomed wing (constructions A and H, `feather.constructions`) has a sharp backward-facing step at the spar. The
shear layer off it probably turns turbulent before it reattaches (judged, 75%; no measurement at this step), so the lower
side is taken as turbulent from the spar on: NeuralFoil's `xtr_lower`. Left free, it stays laminar there to the trailing edge.

AeroSandbox's analyses take one `xtr_lower` for the whole airplane, the V-tail too. So:

- `wing_analysis` makes every analysis of the airplane: for AeroBuildup and the lifting lines, with a `section_model` that
  trips the lower side of the wing's sections at the spar, leaves the other wings' free, and gives the V-tail's cut from sheet their own
  n_crit, lift and drag, as measured (`section_model`); the vortex lattice and `asb.AeroelasticAnalysis`, which take no `section_model`,
  trip every wing at the spar;
- the wing's sections analyzed alone have the transition themselves (`OpenBottomAirfoil`).

An analysis made without `wing_analysis` leaves the wing's flow laminar, silently.
"""

import functools
import inspect

import aerosandbox as asb
import aerosandbox.numpy as np

from feather import hardware as hw

WING, TAIL = "Wing", "V-tail"  # The names of the two (`geometry.make_wing`, `make_vtail`), by which a `section_model` knows their sections


def has_open_bottom(params: dict) -> bool:
    """Whether the wing's bottom is open behind the spar (constructions A and H)."""
    return params.get("wing_construction") in ("A", "H")


def has_sheet_tail(params: dict) -> bool:
    """Whether the V-tail's panels are cut from sheet (the designs of `feather.constructions`; the 2023 one's are printed)."""
    return params.get("wing_construction") in ("A", "A'", "H", "B'", "B")


def _as_measured(aero: dict, is_tail=1.0) -> dict:
    """NeuralFoil's `aero` of a tail's section, its lift and drag by the measurement (`hardware.vtail_section_lift`); `is_tail`: 0 leaves a strip as it is."""
    lift, drag = (1 + is_tail * (f - 1) for f in (hw.vtail_section_lift, hw.vtail_section_drag))
    return {**aero, "CL": aero["CL"] * lift, "CM": aero["CM"] * lift, "CD": aero["CD"] * drag}


class TailSection(asb.KulfanAirfoil):
    """`airfoil`, a section of a V-tail cut from sheet, analyzed alone: with its own n_crit, lift and drag (`hardware.vtail_section_n_crit`), whatever the analysis asks."""

    def __init__(self, airfoil: asb.KulfanAirfoil):
        super().__init__(name="V-tail's sheet", **airfoil.kulfan_parameters)

    def get_aero_from_neuralfoil(self, *, xtr_lower=None, n_crit=None, **kwargs):
        return _as_measured(super().get_aero_from_neuralfoil(n_crit=hw.vtail_section_n_crit, **kwargs))


class OpenBottomAirfoil(asb.KulfanAirfoil):
    """`airfoil`, a section of an open-bottomed wing, its lower side turbulent from `xtr_lower` (x/c) on."""

    def __init__(self, airfoil: asb.KulfanAirfoil, xtr_lower):
        super().__init__(name=airfoil.name, **airfoil.kulfan_parameters)
        self.xtr_lower = xtr_lower

    def get_aero_from_neuralfoil(self, **kwargs):
        return super().get_aero_from_neuralfoil(**kwargs, xtr_lower=self.xtr_lower)


def section_model(params: dict, correction=None):
    """
    The `section_model` of AeroBuildup and the lifting lines for the airplane of `params`: NeuralFoil, with the wing's lower side
    turbulent from `lower_transition` on, and the other wings' free (or as the analysis has it); a V-tail cut from sheet as such
    plates were measured (`hardware.vtail_section_n_crit`). With `correction`, a function
    `correction(aero, wing_name=, chord=)` of NeuralFoil's dict that returns the dict to use (`analysis.performance.airfoil_error`).
    """
    xtr_wing = lower_transition(params)

    def model(airfoil, *, wing_name, xtr_lower, n_crit, **inputs):
        is_tail = (np.asarray(wing_name) == TAIL) * float(has_sheet_tail(params))
        aero = _as_measured(airfoil.get_aero_from_neuralfoil(
            xtr_lower=np.where(wing_name == WING, xtr_wing, xtr_lower), n_crit=np.where(is_tail, hw.vtail_section_n_crit, n_crit), **inputs), is_tail)
        return aero if correction is None else correction(aero, wing_name=wing_name, chord=inputs["chord"])

    return model


def lower_transition(params: dict):
    """The wing's `xtr_lower`: the spar's x/c (a number or a design variable) if its bottom is open, else 1."""
    return params["spar_x_over_c"] if has_open_bottom(params) else 1.0


def wing_analysis(params: dict, method=asb.AeroBuildup, correction=None, **kwargs):
    """`method`, one of AeroSandbox's analyses of an airplane at an operating point, for the airplane of `params` or a part
    of it: with the wing's lower side turbulent from `lower_transition` on, and the tail's free (`section_model`; with
    `correction`, NeuralFoil's results corrected so). Analyses that take no `section_model` trip every wing."""
    if "section_model" in inspect.signature(method).parameters:
        return functools.partial(method, section_model=section_model(params, correction), **kwargs)
    if correction is not None:
        raise TypeError(f"{method.__name__} takes no `section_model`, so no correction of NeuralFoil's results.")
    return functools.partial(method, xtr_lower=lower_transition(params), **kwargs)
