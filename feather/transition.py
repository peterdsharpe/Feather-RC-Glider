"""
Where the flow under the wing turns turbulent, in every analysis with NeuralFoil.

An open-bottomed wing (constructions A and H, `feather.constructions`) has a sharp backward-facing step at the spar. The
shear layer off it probably turns turbulent before it reattaches (judged, 75%; no measurement at this step), so the lower
side is taken as turbulent from the spar on: NeuralFoil's `xtr_lower`. Left free, it stays laminar there to the trailing edge.

AeroSandbox's analyses take one `xtr_lower` for the whole airplane, the V-tail too, and its blend of two stations' airfoils
drops an airfoil's own. So:

- `wing_analysis` makes every analysis of the airplane, with the wing's `xtr_lower`;
- the V-tail's sections (`TailSection`) stay free, with their own n_crit and their lift and drag by measurement (`hardware.vtail_section_n_crit`), and beside an open
  bottom raise an error in an analysis that was not made so, which would silently leave the wing's flow laminar;
- the wing's sections analyzed alone have the transition themselves (`OpenBottomAirfoil`).
"""

import copy
import functools

import aerosandbox as asb
import aerosandbox.numpy as np
import numpy as onp
from aerosandbox.aerodynamics.aero_3D.airfoil_stack import _AirfoilStack

from feather import hardware as hw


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


class TailSection(asb.Airfoil):
    """The V-tail's section, with its own n_crit, lift and drag (`hardware.vtail_section_n_crit`), and a free lower side, whatever the analysis takes for the rest of the airplane.
    `stations`: the `asb.KulfanAirfoil` at each of the tail's cross-sections, which `OpenBottomBuildup` takes; other analyses, which would not blend two stations' own methods, take `airfoil`, the panel's mean,
    all along. `outline`, a plain airfoil, stands for it in areas and masses. `beside_open_bottom`: an analysis that forgets the wing's transition is an error."""

    def __init__(self, airfoil: asb.KulfanAirfoil, stations: list, outline: asb.Airfoil, beside_open_bottom: bool = False):
        super().__init__(name="V-tail's sheet", coordinates=outline.coordinates)
        self.airfoil, self.stations, self.beside_open_bottom = airfoil, stations, beside_open_bottom

    def get_aero_from_neuralfoil(self, *, xtr_lower=None, n_crit=None, **kwargs):
        if xtr_lower is None and self.beside_open_bottom:  # AeroSandbox leaves out the default, 1
            raise ValueError("This analysis leaves the flow under the open-bottomed wing laminar: use `transition.wing_analysis`.")
        return _as_measured(self.airfoil.get_aero_from_neuralfoil(n_crit=hw.vtail_section_n_crit, **kwargs))


class OpenBottomAirfoil(asb.KulfanAirfoil):
    """`airfoil`, a section of an open-bottomed wing, its lower side turbulent from `xtr_lower` (x/c) on."""

    def __init__(self, airfoil: asb.KulfanAirfoil, xtr_lower):
        super().__init__(name=airfoil.name, **airfoil.kulfan_parameters)
        self.xtr_lower = xtr_lower

    def get_aero_from_neuralfoil(self, **kwargs):
        return super().get_aero_from_neuralfoil(**kwargs, xtr_lower=self.xtr_lower)


class _TransitionStack(_AirfoilStack):
    """`stack`, the airfoils of an airplane's strips, those at `is_free` a `TailSection`'s."""

    def __init__(self, stack: _AirfoilStack, is_free):
        self.__dict__.update(stack.__dict__)
        self._is_free = onp.asarray(is_free, dtype=float)

    def _get_lift_with_derivatives(self, *args, **kwargs):
        return None  # AeroSandbox's shortcut round the method below, which it then calls

    def get_aero_from_neuralfoil(self, *, xtr_lower, n_crit=9.0, **kwargs):
        is_free = self._is_free[self._indices]  # `take` picks the strips
        if not onp.any(is_free):
            return super().get_aero_from_neuralfoil(xtr_lower=xtr_lower, n_crit=n_crit, **kwargs)
        own = lambda wing, tail: is_free * tail + (1 - is_free) * wing  # noqa: E731
        return _as_measured(super().get_aero_from_neuralfoil(xtr_lower=own(xtr_lower, 1.0), n_crit=own(n_crit, hw.vtail_section_n_crit), **kwargs), is_free)


class SharedDragBuildup(asb.AeroBuildup):
    """
    AeroBuildup that also gives each wing's share of the induced drag that the wings cause each other: `shared_induced_drag` [N] of
    each of its "wing_aero_components", in the Trefftz plane, as its `sectional_D_induced` has it beside the wing's own. By Munk,
    two wings have equal shares of what they cause each other; a tail that pushes down gives the wing a gain.
    """

    def _wings_aerodynamics(self, wings, strips=None):
        strips = self._get_wing_strips(wings) if strips is None else strips
        components = super()._wings_aerodynamics(wings, strips)
        if len(wings) > 1:
            circulation = np.concatenate([np.array(list(c.sectional_circulations)) for c in components])
            drag = self.op_point.atmosphere.density() * circulation * (strips.drag_influence @ circulation)
            for component, columns in zip(components, strips.slices):
                component.shared_induced_drag = np.sum(drag[columns], axis=0)
        return components


class OpenBottomBuildup(SharedDragBuildup):
    """
    `SharedDragBuildup` with the wing's `xtr_lower`, and the V-tail's `TailSection`s as they are. `asb.AeroBuildup` gives
    the same, but calls such an airfoil's own method apart from the other strips', for both halves of the airplane also in
    symmetric flight: the optimizer's Jacobian then took more memory than a workstation has. Here all strips stay in one
    call. (Its `_get_wing_strips` is private to AeroSandbox; tests/test_transition.py tells if it changes.)
    """

    def _get_wing_strips(self, wings):
        plain, free = [], []
        for wing in wings:
            free.append(isinstance(wing.xsecs[0].airfoil, TailSection))
            if free[-1]:
                wing = copy.copy(wing)
                wing.xsecs = [copy.copy(xsec) for xsec in wing.xsecs]
                for xsec, airfoil in zip(wing.xsecs, wing.xsecs[0].airfoil.stations, strict=True):
                    xsec.airfoil = airfoil
            plain.append(wing)
        strips = super()._get_wing_strips(plain)
        if strips is not None:
            sizes = [s.stop - s.start for s in strips.slices]
            strips.airfoils = _TransitionStack(strips.airfoils, onp.repeat(free, sizes))
        return strips


def lower_transition(params: dict):
    """The wing's `xtr_lower`: the spar's x/c (a number or a design variable) if its bottom is open, else 1."""
    return params["spar_x_over_c"] if has_open_bottom(params) else 1.0


def wing_analysis(params: dict, method=asb.AeroBuildup, **kwargs):
    """`method`, one of AeroSandbox's analyses of an airplane at an operating point, for the airplane of `params` or a part
    of it: with the wing's lower side turbulent from `lower_transition` on, and the tail's free."""
    if method is asb.AeroBuildup:
        method = OpenBottomBuildup if has_open_bottom(params) or has_sheet_tail(params) else SharedDragBuildup
    return functools.partial(method, xtr_lower=lower_transition(params), **kwargs)
