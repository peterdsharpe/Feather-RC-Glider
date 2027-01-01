"""
Where the flow under the wing turns turbulent, in every analysis with NeuralFoil.

An open-bottomed wing (constructions A and H, `feather.constructions`) has a sharp backward-facing step at the spar. The
shear layer off it probably turns turbulent before it reattaches (judged, 75%; no measurement at this step), so the lower
side is taken as turbulent from the spar on: NeuralFoil's `xtr_lower`. Left free, it stays laminar there to the trailing edge.

AeroSandbox's analyses take one `xtr_lower` for the whole airplane, the V-tail too, and its blend of two stations' airfoils
drops an airfoil's own. So:

- `wing_analysis` makes every analysis of the airplane, with the wing's `xtr_lower`;
- the V-tail beside an open bottom has an airfoil that stays free (`FreeTransitionAirfoil`), and that raises an error in an
  analysis that was not made so, which would silently leave the wing's flow laminar;
- the wing's sections analyzed alone have the transition themselves (`OpenBottomAirfoil`).
"""

import copy
import functools

import aerosandbox as asb
import aerosandbox.numpy as np
import numpy as onp
from aerosandbox.aerodynamics.aero_3D.airfoil_stack import _AirfoilStack


def has_open_bottom(params: dict) -> bool:
    """Whether the wing's bottom is open behind the spar (constructions A and H)."""
    return params.get("wing_construction") in ("A", "H")


class FreeTransitionAirfoil(asb.Airfoil):
    """`airfoil`, with a free lower side whatever the analysis takes for the rest of the airplane."""

    def __init__(self, airfoil: asb.Airfoil):
        super().__init__(name=airfoil.name, coordinates=airfoil.coordinates)
        self.airfoil = airfoil

    def get_aero_from_neuralfoil(self, *, xtr_lower=None, **kwargs):
        if xtr_lower is None:  # AeroSandbox leaves out the default, 1
            raise ValueError("This analysis leaves the flow under the open-bottomed wing laminar: use `transition.wing_analysis`.")
        return self.airfoil.get_aero_from_neuralfoil(**kwargs)


class OpenBottomAirfoil(asb.KulfanAirfoil):
    """`airfoil`, a section of an open-bottomed wing, its lower side turbulent from `xtr_lower` (x/c) on."""

    def __init__(self, airfoil: asb.KulfanAirfoil, xtr_lower):
        super().__init__(name=airfoil.name, **airfoil.kulfan_parameters)
        self.xtr_lower = xtr_lower

    def get_aero_from_neuralfoil(self, **kwargs):
        return super().get_aero_from_neuralfoil(**kwargs, xtr_lower=self.xtr_lower)


class _TransitionStack(_AirfoilStack):
    """`stack`, the airfoils of an airplane's strips, those at `is_free` with a free lower side."""

    def __init__(self, stack: _AirfoilStack, is_free):
        self.__dict__.update(stack.__dict__)
        self._is_free = onp.asarray(is_free, dtype=float)

    def get_aero_from_neuralfoil(self, *, xtr_lower, **kwargs):
        is_free = self._is_free[self._indices]  # `take` picks the strips
        return super().get_aero_from_neuralfoil(xtr_lower=is_free + (1 - is_free) * xtr_lower, **kwargs)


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
    `SharedDragBuildup` with the wing's `xtr_lower`, and the lower sides of `FreeTransitionAirfoil`s free. `asb.AeroBuildup` gives
    the same, but calls such an airfoil's own method apart from the other strips', for both halves of the airplane also in
    symmetric flight: the optimizer's Jacobian then took more memory than a workstation has. Here all strips stay in one
    call. (Its `_get_wing_strips` is private to AeroSandbox; tests/test_transition.py tells if it changes.)
    """

    def _get_wing_strips(self, wings):
        plain, free = [], []
        for wing in wings:
            free.append(isinstance(wing.xsecs[0].airfoil, FreeTransitionAirfoil))
            if free[-1]:
                wing = copy.copy(wing)
                wing.xsecs = [copy.copy(xsec) for xsec in wing.xsecs]
                for xsec in wing.xsecs:
                    xsec.airfoil = xsec.airfoil.airfoil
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
        method = OpenBottomBuildup if has_open_bottom(params) else SharedDragBuildup
    return functools.partial(method, xtr_lower=lower_transition(params), **kwargs)
