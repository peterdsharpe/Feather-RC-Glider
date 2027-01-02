"""
The wing's construction, section by section: stiffness, mass, the constraints that size each member, the
section the air sees, and Peter's hands-on hours to build it (campaign of 2026-12-27).

Five constructions (`CONSTRUCTIONS`):

- "A", built up, free-flight style: Cricut-cut balsa ribs (grain along the chord), carbon
  caps on their tails; stock carbon spar caps, stacked and staggered, on a continuous vertical-grain balsa
  web; a 1/64 in balsa D-box over riblets; a carbon trailing-edge strip; heat-shrunk Mylar on the top aft
  of the spar; the bottom open aft of the spar.
- "A'": as A, with Mylar on the bottom too, glued to every rib.
- "H", hybrid: a hot-wired foam nose (leading edge to spar) under one ply of glass, the caps and web at its
  aft face, and an aft section as A (open bottom).
- "B'", molded sandwich: a hot-wired core, carbon tissue both sides, vacuum-bagged on Mylar sheets, with the
  caps and web in a slot at the spar; "B": the same with one ply of glass a side.

Every function takes the wing's stations as arrays (`chord` [m], root to tip), the airfoil (an
`asb.KulfanAirfoil`, its weights numbers or CasADi expressions), discrete stock choices (`Settings`) and the
continuous design variables (a dict, `initial_variables`):

    rib_spacing        [m]  between ribs (A, A', H)
    riblet_spacing     [m]  between the riblets, the D-box's ribs of thinner balsa, holed (A, A'); the ribs count as riblets
    cap_layers         [-]  layers of cap stock in each spar cap, at each station (a relaxed integer); or, where a
                            design has them, params["cap_ends"] [-]: where each layer above the first ends, as a
                            fraction of the half-span (`cap_layers_of_ends` gives the layers at the stations)
    dbox_skin_end      [-]  where the D-box's stronger skin (`Settings.dbox_sheet_inboard`, `dbox_glass`) ends, as a fraction of
                            the half-span, in a design whose settings have one; 'skin_share' at the stations follows from it
    rib_cap_thickness  [m]  of the carbon caps on the rib tails (A, A', H)

Everything evaluates with floats and inside an `asb.Opti` problem: aerosandbox.numpy throughout, no branch
on a symbolic value, smooth maxima and minima.

Strength is checked at the ultimate load, stability where the member's stiffness is counted. The D-box
skin of A buckles below the ultimate load, so there the caps alone carry the moment; its stiffness counts at
1 g, where it must not buckle (as `structure.wing`). Sources of the material data are in
`feather.hardware`; of the methods, at each function. "Judged" marks a number that is an estimate.
"""

from dataclasses import dataclass

import aerosandbox as asb
import aerosandbox.numpy as np
import numpy as onp
from scipy.special import comb

from feather import geometry as geo
from feather import hardware as hw

CONSTRUCTIONS = ("A", "A'", "H", "B'", "B")
_BUILT_UP = ("A", "A'")
_RIBBED = ("A", "A'", "H")  # An aft section of ribs under Mylar
_MOLDED = ("B'", "B")
_XI = onp.linspace(0, 0.98, 25)  # Along the aft section, spar (0) to trailing edge (1); the last 2% carry nothing
_N_NOSE = 31
NU_AIR = 1.5e-5  # Kinematic viscosity of air [m^2/s]
X_SPAR = 0.3  # The spar's chord fraction when none is given (the designs' params["spar_x_over_c"]): napkin.py's


@dataclass
class Settings:
    """The discrete choices of a construction: stock sizes and materials (`feather.hardware`)."""

    construction: str = "A"
    cap_stock: str = "strip 0.3 x 3 mm"  # `hw.cap_stocks`
    dbox_sheet: float = hw.balsa_sheet_stocks[0]  # 1/64 in
    # From the root to params["dbox_skin_end"] the D-box can have a stronger skin (`_skin`): a thicker sheet, which the CAD and the build's steps do not
    # know (`built_as_drawn`), or a ply of light glass at 45 deg on the outside of the "top", the "bottom" or "both", in place of the dope. The ply ends at a rib
    dbox_sheet_inboard: float | None = None
    dbox_glass: str | None = None
    rib_sheet: float = hw.balsa_sheet_stocks[3]  # 1/16 in: of 1/32 in, a rib folds sideways under 22 to 58 g at the trailing edge (`structures.rib_beams`)
    riblet_sheet: float = hw.balsa_sheet_stocks[1]  # 1/32 in: the riblets', and the gussets'
    web_sheet: float = hw.balsa_sheet_stocks[1]  # 1/32 in, vertical grain
    riblet_depth: float = 1.5e-3  # Of the balsa above and below a riblet's hole, its grain along it (judged: a knife cuts a strip so narrow, and fingers hold it)
    riblet_hole: float = 1.5e-3  # The least height of that hole (judged: the knife turns in it)
    mylar: float = 7.5e-6  # Film thickness, `hw.mylar_films`
    te_strip: str = "strip 0.3 x 3 mm"  # Carbon trailing edge (A, A', H), laid flat: stiff in the chord's plane
    te_joined: bool = True  # The halves' aft sections glued to each other at the center; if not, strip, film and root ribs' tails end free there (`structure.flexibility`)
    le_strip_area: float = (1 / 16 * 0.0254) ** 2  # A hard balsa strip the D-box wraps, sanded round (judged)
    foam: str = "EPS"  # `hw.foam_cores` (H, B', B)
    panels_per_half: int = 5  # Hot-wire panels in each half (H, B', B)

    @property
    def bottom_covered(self):
        return self.construction != "A" and self.construction != "H"

    @property
    def skin(self):  # Of the foam: H's nose, the molded wings
        return hw.carbon_tissue if self.construction == "B'" else hw.glass_ply


def initial_variables(n_stations: int) -> dict:
    """A starting point for the continuous design variables (napkin.py's sizes)."""
    return dict(
        rib_spacing=0.05,
        riblet_spacing=0.025,
        cap_layers=onp.linspace(2, 1, n_stations),
        rib_cap_thickness=0.1e-3,
    )


##### Small smooth helpers


def _trap(f, x):
    """The trapezoidal integral of `f` (a vector, possibly CasADi) over the fixed points `x`."""
    dx = onp.diff(x)
    return np.sum((f[1:] + f[:-1]) / 2 * dx)


def _smooth_max(values, relative_softness=0.02):
    """
    A smooth maximum of a list of same-shaped arrays, elementwise: a log-sum-exp whose softness is a small
    fraction of the values' mean magnitude, so that it works at any scale; above the maximum by at most
    `relative_softness` ln(len(values)) of that mean.
    """
    scale = relative_softness * (sum(values[i] ** 2 for i in range(len(values))) / len(values) + 1e-30) ** 0.5
    top = sum(values) / len(values)
    return top + scale * np.log(sum(np.exp((v - top) / scale) for v in values))


def _margin(capacity, demand, floor):
    """
    (capacity - demand) / (capacity + demand + floor), a member's margin for the optimizer: >= 0 where it holds, 0
    where it just holds (as 1 - demand / capacity), and between -1 and 1 however small an iterate makes the member
    or however big its load, where 1 - demand / capacity runs to minus infinity as the capacity vanishes (round 12
    of 2026-12-27 ran into constraint violations of 1e6 that way). `floor`, a small fixed amount in the units of
    both, keeps it finite where both vanish, as at the tip. The demand counts by its size (smoothly): the members are
    symmetric (caps, webs, rib tails and skins alike top and bottom), so a load that an iterate reverses loads the
    other face as much; with its sign, a negative demand had taken the margin past -1 and +1. A demand well below the
    floor counts as none, so that a member with no load holds even with no capacity (the tip, where the moment and
    the shear vanish, and the cap layers may end).
    """
    load = (demand**2 + floor**2) ** 0.5 - floor
    capacity = (capacity + (capacity**2 + floor**2) ** 0.5) / 2  # Its positive part, smoothly: none is negative
    return (capacity - load) / (capacity + load + floor)


def _smooth_min(values, relative_softness=0.02):
    return -_smooth_max([-v for v in values], relative_softness)


def _sigmoid(x):
    """A smooth step from 0 to 1, in the form that cannot overflow: 1 / (1 + exp(-x)) has the derivative
    exp(-x) / (1 + exp(-x))^2, inf / inf past x of about -709 (a rib tail's gate where an iterate shrinks the tip's aft
    section to nothing, in round 12)."""
    return 0.5 * (1 + np.tanh(x / 2))


def _softplus(x, softness):
    """A smooth max(x, 0), in the form that cannot overflow: log(1 + exp(x / softness)) is inf past x / softness of
    about 709 (5 mm of depth at a softness of 0.01 mm, or a rib 36 times its riblets' spacing)."""
    return np.fmax(x, 0) + softness * np.log(1 + np.exp(-np.fabs(x) / softness))


def _arc(x, z):
    """Integrals over a surface z(x) at unit chord: length, and the first and second moments of z, x along it."""
    ds = ((x[1:] - x[:-1]) ** 2 + (z[1:] - z[:-1]) ** 2) ** 0.5
    zm = (z[1:] + z[:-1]) / 2
    xm = (x[1:] + x[:-1]) / 2
    return dict(S0=np.sum(ds), S1=np.sum(zm * ds), S2=np.sum(zm**2 * ds), Sx=np.sum(xm * ds))


def _open_rib_tail(airfoil, chord, settings: Settings, variables: dict, x_spar=X_SPAR, x_aft=None) -> dict:
    """
    What shapes the lower edge of an open bottom's rib (`rib_edge`), at unit chord: where it leaves the airfoil's lower side (x_aft,
    z_aft, slope_aft, turning by curve_aft per chord, the wing depth_aft deep), over what length it bends, where it ends (x_end), and its depths at the bend's end and there (depth, end); its
    slope at the bend's end, and by how much it turns (turn).
    """
    te = hw.cap_stocks[settings.te_strip]
    x_aft = x_spar + hw.cap_stocks[settings.cap_stock]["width"] / 2 / chord if x_aft is None else x_aft
    x_end = 1 - te["width"] / chord
    end = (max(hw.rib_tail_depth_min, te["height"]) + 2 * variables["rib_cap_thickness"]) / chord
    bend, h = hw.rib_edge_bend / chord, 1e-4
    at = np.array([x_aft - h, x_aft, x_aft + h, x_aft + bend - h, x_aft + bend, x_aft + bend + h])
    top, bottom = airfoil.upper_coordinates(at)[:, 1], airfoil.lower_coordinates(at)[:, 1]
    top_slope, slope_aft = (top[5] - top[3]) / (2 * h), (bottom[2] - bottom[0]) / (2 * h)
    length = x_end - x_aft - bend
    # The depth where a parabola from the airfoil's lower side meets the straight fall in depth, tangent to both
    depth = (top[4] - bottom[1] - bend / 2 * (slope_aft + top_slope - end / length)) / (1 + bend / (2 * length))
    slope = top_slope + (depth - end) / length
    curve_aft = (2 * bottom[1] - bottom[0] - bottom[2]) / h**2
    return dict(x_aft=x_aft, z_aft=bottom[1], curve_aft=curve_aft, depth_aft=top[1] - bottom[1], slope_aft=slope_aft, bend=bend, x_end=x_end, length=length, depth=depth, end=end,
                slope=slope, turn=slope_aft - slope)


def rib_edge(airfoil, x, chord, settings: Settings, variables: dict, x_spar=X_SPAR, x_aft=None):
    """
    The lower edge of an open bottom's ribs (A, H) at the points `x`, at unit chord: z on the chord line's axes. To the D-box's aft
    edge, which is the spar cap's (`x_aft`; if not given, of a cap one strip or rod wide), it is the airfoil's lower side. Behind it no
    air follows that side, and the rib is structure only: its depth under the film falls in proportion to the distance from the
    trailing-edge strip's front, to the least that its end needs: balsa as deep as a cut tail survives (`hw.rib_tail_depth_min`), or
    as the strip is thick, between the two rib caps. A load at the end bends the tail in the same proportion, so its caps carry an
    even force. Between the two the edge bends evenly over `hw.rib_edge_bend`, where a corner would pull the bottom rib cap off it.
    Over the trailing-edge strip, where no rib is, the depth falls on to the trailing edge's thickness.
    """
    q = _open_rib_tail(airfoil, chord, settings, variables, x_spar, x_aft)
    upper, u = airfoil.upper_coordinates(x)[:, 1], x - q["x_aft"]
    parabola = upper - (q["z_aft"] + q["slope_aft"] * u - q["turn"] * u**2 / (2 * q["bend"]))
    straight = q["end"] + (q["depth"] - q["end"]) * (q["x_end"] - x) / q["length"]
    tail = np.fmax(np.where(u < q["bend"], parabola, straight), q["end"])  # (Never less: the requirement rib_tail_depth)
    strip = airfoil.TE_thickness + (q["end"] - airfoil.TE_thickness) * (1 - x) / (1 - q["x_end"])
    return np.where(u > 0, upper - np.fmin(tail, strip), airfoil.lower_coordinates(x)[:, 1])


def profile(airfoil, x_spar=X_SPAR, chord=None, settings: Settings = None, variables: dict = None) -> dict:
    """
    The airfoil's geometry at unit chord, for the sections: the nose (leading edge to spar) and aft (spar to
    trailing edge) arcs of each surface (`_arc`), the solid nose and whole section (area 'A', first moment
    'Q' and second moment 'I0' of z about the chord line, 'Ax' of x), the surfaces at the spar, the highest
    point of the nose, the thickness along it, and that along the aft section at `_XI`. With a list of airfoils, one at each
    station (`geometry.wing_airfoil_at`), each of these is an array along the stations (`geometry.per_station`).
    With the `chord` [m] (at each station), and the construction's `settings` and `variables`, the lower side behind the spar is
    that of the ribs as they are cut: `rib_edge`'s if the bottom is open.
    """
    own_edge = chord is not None and not settings.bottom_covered
    if own_edge and np.length(chord) > 1:  # Its end is in millimetres: another shape at each chord
        airfoils = airfoil if isinstance(airfoil, (list, tuple)) else [airfoil] * np.length(chord)
        return geo.per_station(lambda s: profile(s[0], x_spar, s[1], settings, variables), [(a, chord[i]) for i, a in enumerate(airfoils)])
    if isinstance(airfoil, (list, tuple)):
        return geo.per_station(lambda a: profile(a, x_spar, chord, settings, variables), airfoil)
    if own_edge and np.ndim(chord):
        chord = chord[0]

    def lower(x):
        return rib_edge(airfoil, x, chord, settings, variables, x_spar) if own_edge else airfoil.lower_coordinates(x)[:, 1]

    # The leading edge a constant 0, not 0 times a variable x_spar: the airfoil's class function goes as sqrt(x)
    # there, and its derivative times 0 is NaN
    xn = np.concatenate([np.array([0.0]), x_spar * onp.asarray(np.cosspace(0, 1, _N_NOSE), dtype=float)[1:]])
    xa = x_spar + (1 - x_spar) * _XI
    xf = np.concatenate([xn, xa[1:], np.array([1.0])])  # x_spar may be a variable: aerosandbox.numpy
    n_full = _N_NOSE + len(_XI)
    zun, zln = airfoil.upper_coordinates(xn)[:, 1], airfoil.lower_coordinates(xn)[:, 1]
    xa_full = np.concatenate([xa, np.array([1.0])])
    zua, zla = airfoil.upper_coordinates(xa_full)[:, 1], lower(xa_full)
    zuf, zlf = airfoil.upper_coordinates(xf)[:, 1], lower(xf)

    def solid(x, zu, zl):
        return dict(
            A=_trap(zu - zl, x),
            Q=_trap((zu**2 - zl**2) / 2, x),
            I0=_trap((zu**3 - zl**3) / 3, x),
            Ax=_trap(x * (zu - zl), x),
        )

    thickness_aft = [zua[i] - zla[i] for i in range(len(_XI))]
    thickness_nose = [zun[i] - zln[i] for i in range(_N_NOSE)]
    return dict(
        x_spar=x_spar,
        nose_upper=_arc(xn, zun),
        nose_lower=_arc(xn, zln),
        aft_upper=_arc(xa_full, zua),
        aft_lower=_arc(xa_full, zla),
        nose=solid(xn, zun, zln),
        whole=solid(xf, zuf, zlf),
        aft=solid(xa_full, zua, zla),
        z_spar_upper=zun[-1],
        z_spar_lower=zln[-1],
        depth=zun[-1] - zln[-1],
        z_nose_top=_smooth_max([zun[i] for i in range(_N_NOSE)], 0.005),
        z_aft_top=_smooth_max([zua[i] for i in range(len(_XI))], 0.005),
        thickness_aft=thickness_aft,
        thickness_nose=thickness_nose,
        # Heights of the rib's outline (a cambered rib's bounding box on the sheet), whole and aft of the spar
        z_range=_smooth_max([zuf[i] for i in range(n_full)], 0.005) + _smooth_max([-zlf[i] for i in range(n_full)], 0.005),
        z_range_aft=_smooth_max([zua[i] for i in range(len(_XI))], 0.005) + _smooth_max([-zla[i] for i in range(len(_XI))], 0.005),
        z_mid_aft=[(zua[i] + zla[i]) / 2 for i in range(len(_XI))],
        aft_length=1 - x_spar,
        **(dict(rib_tail=_open_rib_tail(airfoil, chord, settings, variables, x_spar)) if own_edge else {}),
    )


def _riblet_area(prof, c, settings: Settings) -> tuple:
    """(area [m^2], its centroid [-] along the chord) of a riblet, less its hole, in a chord c: what the sheets and the leading-edge strip leave of the nose; `Settings.riblet_depth`
    stays above and below the hole, which is where that leaves it `riblet_hole` high (a smooth step)."""
    sv, along = settings, onp.asarray(np.cosspace(0, 1, _N_NOSE), dtype=float)
    balsa = []
    for thickness in prof["thickness_nose"]:
        depth = _softplus(thickness * c - 2 * sv.dbox_sheet, 0.1e-3)
        hole = depth - 2 * sv.riblet_depth
        balsa.append(depth - hole * _sigmoid((hole - sv.riblet_hole) / 0.1e-3))
    steps = [((balsa[i] + balsa[i + 1]) / 2 * (b - a), (a + b) / 2) for i, (a, b) in enumerate(zip(along, along[1:]))]  # (Over the spar's distance)
    area = sum(h for h, _ in steps)
    return _softplus(area * prof["x_spar"] * c - sv.le_strip_area, 1e-6), prof["x_spar"] * sum(h * x for h, x in steps) / area


##### Sections


def _sum_bending(elements):
    """The neutral axis [m] and EI [N m^2] about it of elements given as (EA, EQ, EI0) about the chord line."""
    EA = sum(e[0] for e in elements) + 1e-6  # A micronewton: finite where no element is left (no cap layers at a tip)
    EQ = sum(e[1] for e in elements)
    EI0 = sum(e[2] for e in elements)
    z_na = EQ / EA
    return z_na, EI0 - EQ * z_na


def _sheet(E, t, arcs, c):
    """A sheet of thickness t on the arcs (at unit chord) of a section of chord c, as (EA, EQ, EI0)."""
    return (E * t * c * sum(a["S0"] for a in arcs), E * t * c**2 * sum(a["S1"] for a in arcs),
            E * t * c**3 * sum(a["S2"] for a in arcs))


_FACES = dict(top="nose_upper", bottom="nose_lower")  # Of the D-box, and their arcs in `profile`


def _skin(settings: Settings, share=0.0) -> dict:
    """
    The skin of the D-box of A and A' where the stronger one covers `share` of a station (`_covered`): its balsa 'sheet' [m], and of the 'top' and the 'bottom'
    the stiffness along the span 'Et', that in shear 'Gt' [N/m], and the share 'ply' that has glass. The ply's own (`hw.vtail_skins`) add to the sheet's, at the
    sheet's middle; on its outside it encloses more, which would add some 15% to GJ at the root of a wing with both faces glassed, and more outboard. Its 148 N/mm in
    shear are 157 by the weight of its fibres from the 8 GPa that [PC] gives woven glass at 45 deg, half of it fibre (performance-composites.com, read 2027-01-01).
    """
    sheet, ply = settings.dbox_sheet, hw.vtail_skins["glass"]
    if settings.dbox_sheet_inboard is not None:
        sheet = sheet + share * (settings.dbox_sheet_inboard - sheet)
    out = dict(sheet=sheet)
    for face in ("top", "bottom"):
        on = share if settings.dbox_glass in (face, "both") else 0.0
        out[face] = dict(ply=on, Et=hw.balsa_youngs_modulus * sheet + on * ply["youngs_modulus"] * ply["thickness"],
                         Gt=hw.balsa_shear_modulus * sheet + on * ply["shear_modulus"] * ply["thickness"])
    return out


_NOSE = 1 - onp.cos(onp.linspace(0, onp.pi / 2, 21))  # Of the D-box's walls: x over the spar's, denser where the nose is round
_ALONG = range(5, 21, 3)  # Where along them each sheet's strain is taken, from a twentieth of the way to the spar


def nose_cell(airfoil, chord, x_spar, settings: Settings, stack, cap_area, cap_width, skin_share=0.0) -> dict:
    """
    The D-box of A and A' at a station, as thin walls (each sheet at its own mid-line; the web, square to the chord, at the spar; spar caps
    `stack` [m] high and `cap_width` wide; `skin_share` as `_skin` has it), and what ties the trailing-edge strip to it. One sum round the walls gives all of it:

    - 'GJ' [N m^2], Bredt and Batho's: the walls' compliance ds / (G t) is none where the caps back the sheets;
    - 'EI' [N m^2] for a load square to the chord line, of a wing that is free to bend fore and aft as well. The sheets rise from the nose to the spar, so
      the cell bends about an axis that leans with them: EI is the second moment less the product moment's square over the fore-and-aft one, half of
      the second moment alone;
    - 'shear_center' [chords behind the leading edge]: where a load bends the cell and does not twist it. Warping w, the axial displacement [m^2] per
      unit of twist rate, runs round the walls as twice the area swept less the slip of their shear; the shear center is the pole about which the walls'
      axial stiffness makes w square to every bending (Trefftz). It lies far ahead of the web because the sheets, whose grain runs along the span,
      carry most of the bending: the shear that feeds them runs round the nose. With caps alone it would be the web's, less a few hundredths of the chord.
    - 'strip_...': the trailing-edge strip is stretched as the wing bends and warps, since the taut film between it and the spar is a shear web, whose G t
      is a third of the sheets'. Of its force N [N] (`structure.strip_force`) and the bending moment M: 'strip_bending' b and 'strip_own' a, the
      strain of the cell's plane where the strip is being -(b M + a N); 'strip_warping' [m^2], by how much N' takes from the torque on the cell;
      'strip_slip' [m^2/N], the film's compliance in shear.
    - 'top_strain' and 'bottom_strain' of the sheets, each at `_ALONG`, and 'film_strain' (at the spar, where the film is glued): how much they shorten, per M and
      per N.

    Against finite elements of the walls with the wing's taper, sweep and airfoils, and every section free to warp: GJ within 1%, the twist at the tip at
    1 g within 0.03 deg. `tests/test_constructions.py` has such a check.
    """
    sv, c = settings, chord
    te = hw.cap_stocks[sv.te_strip]
    E, G, skin = hw.balsa_youngs_modulus, hw.balsa_shear_modulus, _skin(sv, skin_share)
    t = skin["sheet"]
    Et, Gt = (np.concatenate([skin["bottom"][k] * onp.ones(len(_NOSE) - 1), skin["top"][k] * onp.ones(len(_NOSE) - 1)]) for k in ("Et", "Gt"))
    x = np.concatenate([onp.zeros(1), x_spar * _NOSE[1:]])
    zu, zl, n = airfoil.upper_coordinates(x)[:, 1], airfoil.lower_coordinates(x)[:, 1], len(_NOSE)
    # From the spar forward along the bottom, and back along the top
    x, z = c * np.concatenate([x[::-1], x[1:]]), c * np.concatenate([zl[::-1], zu[1:]])

    def steps(v):  # Over each node, from the middle of the wall before it to that of the one behind
        return np.concatenate([v[1:2] - v[0:1], (v[2:] - v[:-2]) / 2, v[-1:] - v[-2:-1]])

    dx, dz = steps(x), steps(z)
    ds = (dx**2 + dz**2) ** 0.5
    ends = onp.r_[0.0, onp.ones(2 * n - 3), 0.0]  # The walls end at the web, on its line
    x, z = x + ends * dz / ds * t / 2, z - dx / ds * t / 2  # Inward
    dx, dz, xm, zm = x[1:] - x[:-1], z[1:] - z[:-1], (x[1:] + x[:-1]) / 2, (z[1:] + z[:-1]) / 2
    ds = (dx**2 + dz**2) ** 0.5
    h_web = z[-1] - z[0] - t - 2 * stack
    x_s = x_spar * c
    swept = (x[:-1] - x_s) * dz - z[:-1] * dx  # About the web's foot on the chord line: twice the area of each wall's sector
    backed = _softplus(ds[-1] - cap_width / 2, 1e-4) / ds[-1]  # Of the last wall of each sheet, what lies ahead of the cap
    slip = ds / Gt * np.concatenate([np.reshape(backed, (1,)), onp.ones(2 * n - 4), np.reshape(backed, (1,))])
    twice_area, compliance = np.sum(swept), np.sum(slip) + _softplus(h_web, 1e-4) / (G * sv.web_sheet)
    rate = twice_area / compliance
    w = np.concatenate([onp.zeros(1), np.cumsum(swept - rate * slip)])

    # What carries axial load: the sheets, the caps, and the leading edge's rod and strip
    rod = hw.cap_stocks[hw.leading_edge_rod]["area"] * hw.carbon_youngs_modulus + E * sv.le_strip_area
    EA_cap = hw.carbon_youngs_modulus * cap_area
    z_caps = np.array([z[0] + (t + stack) / 2, z[-1] - (t + stack) / 2])
    EA = np.concatenate([Et * ds, np.array([EA_cap, EA_cap, rod])])
    at = [np.concatenate([xm, np.array([x_s, x_s, x[n - 1]])]), np.concatenate([zm, z_caps, z[n - 1:n]]),
          np.concatenate([(w[1:] + w[:-1]) / 2, np.array([w[0], w[-1], w[n - 1]])])]
    total = np.sum(EA)
    x0, z0, w0 = (np.sum(EA * v) / total for v in at)
    xe, ze, we = at[0] - x0, at[1] - z0, at[2] - w0
    Ixx, Izz, Ixz = np.sum(EA * xe**2), np.sum(EA * ze**2) + np.sum(Et * ds * dz**2) / 12, np.sum(EA * xe * ze)
    Ixw, Izw, det = np.sum(EA * xe * we), np.sum(EA * ze * we), Ixx * Izz - Ixz**2
    fzz, fxz, fxx = Ixx / det, -Ixz / det, Izz / det  # Curvatures per moment
    pole_x, pole_z = fzz * Izw + fxz * Ixw, fxz * Izw + fxx * Ixw  # How far the shear center lies behind the web's foot, and under it

    # The film to the trailing-edge strip, in straight lengths along the upper side
    xi = onp.linspace(0, 1, 9)
    xf = x_spar + (1 - te["width"] / 2 / c - x_spar) * xi
    zf = airfoil.upper_coordinates(xf)[:, 1] * c
    xf = xf * c
    dxf, dzf = xf[1:] - xf[:-1], zf[1:] - zf[:-1]
    films = (2 if sv.bottom_covered else 1) * hw.mylar_shear_modulus * sv.mylar
    dx_te, dz_te = xf[-1] - x0, zf[-1] - z0
    w_te = w[-1] + np.sum((xf[:-1] - x_s) * dzf - zf[:-1] * dxf) - w0 - pole_x * dz_te - pole_z * dx_te
    bx, bz = fxz * dz_te + fxx * dx_te, fzz * dz_te + fxz * dx_te  # Curvatures per force in the strip

    def strain(x, z):
        return ((x - x0) * fxz + (z - z0) * fzz, 1 / total + (x - x0) * bx + (z - z0) * bz)

    top, bottom = ([strain(x[n - 1 + side * i], z[n - 1 + side * i]) for i in _ALONG] for side in (1, -1))
    return dict(
        GJ=rate * twice_area, EI=1 / fzz, shear_center=x_spar + pole_x / c, h_web=h_web, area=(twice_area**2) ** 0.5 / 2,
        strip_bending=bz, strip_own=1 / total + bx * dx_te + bz * dz_te, strip_warping=-w_te,
        strip_slip=np.sum((dxf**2 + dzf**2) ** 0.5) / films,
        top_strain=([q[0] for q in top], [q[1] for q in top]), bottom_strain=([q[0] for q in bottom], [q[1] for q in bottom]),
        film_strain=strain(x_s, z[-1]),
    )


def nose_cells(airfoil, chord, x_spar, settings: Settings, *caps) -> dict:
    """`nose_cell` at each station, of one airfoil or a list, as `profile`; a chord that is one number gives numbers."""
    if np.length(chord) == 1 and not isinstance(airfoil, (list, tuple)):
        first = lambda v: v[0] if np.ndim(v) else v  # noqa: E731
        return nose_cell(airfoil, first(chord), x_spar, settings, *(first(v) for v in caps))
    n = np.length(chord)
    airfoils = airfoil if isinstance(airfoil, (list, tuple)) else [airfoil] * n
    return geo.per_station(lambda s: nose_cell(s[0], s[1], x_spar, settings, *s[2:]), [(a, chord[i], *(v[i] for v in caps)) for i, a in enumerate(airfoils)])


def _plate(t, ply=0.0) -> dict:
    """A balsa sheet `t` thick as a plate, with the share `ply` of a ply of glass at 45 deg on one face: its stiffnesses in bending [N m], 'along' the grain, 'across' it
    and 'D3' (Poisson's terms left out, which add to it), each about the two layers' own neutral plane, and 'stretch_across' [N/m]."""
    glass = hw.vtail_skins["glass"]

    def bending(balsa, other):
        a, b = balsa * t, ply * other * glass["thickness"]
        return balsa * t**3 / 12 + b * glass["thickness"] ** 2 / 12 + a * b / (a + b) * ((t + glass["thickness"]) / 2) ** 2

    E_T = hw.balsa_transverse_ratio * hw.balsa_youngs_modulus
    return dict(along=bending(hw.balsa_youngs_modulus, glass["youngs_modulus"]), across=bending(E_T, glass["youngs_modulus"]),
                D3=2 * bending(hw.balsa_shear_modulus, glass["shear_modulus"]), stretch_across=E_T * t + ply * glass["youngs_modulus"] * glass["thickness"])


def _shear_buckling_flow(D_width, D_length, width, D3=None):
    """The shear flow [N/m] at which a long strip `width` wide, its edges simply supported, buckles, specially
    orthotropic (Seydel; Lekhnitskii): 4 (D_w^3 D_l)^(1/4) (8.125 + 5.045 / theta) / width^2, theta = sqrt(D_w D_l) / D_3
    >= 1, of balsa's plate stiffnesses across it and along it [N m], D_3 = 2 G t^3 / 12, whose ratio to them is balsa's, or
    `D3`. Glass on the sheet (`_plate`) leaves theta at 1.16 or more."""
    theta = (hw.balsa_transverse_ratio**0.5) * hw.balsa_youngs_modulus / (2 * hw.balsa_shear_modulus) if D3 is None else (D_width * D_length) ** 0.5 / D3
    return 4 * (D_width**3 * D_length) ** 0.25 * (8.125 + 5.045 / theta) / width**2


def _dbox_shear_buckling_flow(t, width, riblet_spacing, ply=0.0):
    """
    The shear flow [N/m] at which a flat panel of the D-box's sheet (and `ply`, `_plate`) buckles, `riblet_spacing` long (its grain, spanwise)
    and `width` wide, simply supported: the long strip's (`_shear_buckling_flow`) for the spacing alone and for the width
    alone, joined as (N_a^1.3 + N_b^1.3)^(1/1.3). Within -8% and +4% of a double sine series over spacings of 10-500 mm
    and widths of 20-100 mm, at any thickness (tests/test_constructions.py). The curvature, left out, adds: on the top
    sheet (radius about half the chord) about 2% with riblets a third of the width apart, up to 4 times the flow without riblets.
    """
    D = _plate(t, ply)
    by_spacing = _shear_buckling_flow(D["along"], D["across"], riblet_spacing, D["D3"])
    by_width = _shear_buckling_flow(D["across"], D["along"], width, D["D3"])
    return (by_spacing**1.3 + by_width**1.3) ** (1 / 1.3)


def _te_scallop(settings, variables):
    """The trailing-edge strip, laid flat, bows forward between ribs under the films' pull, as a continuous beam on
    supports s apart (each bay clamped by its neighbours): w s^4 / (384 EI) at mid-bay [m], w = films T."""
    te = hw.cap_stocks[settings.te_strip]
    films = 2 if settings.bottom_covered else 1
    T = hw.mylar_shrink_stress * settings.mylar
    return films * T * variables["rib_spacing"] ** 4 / (384 * hw.carbon_youngs_modulus * te["height"] * te["width"] ** 3 / 12)


def air_chords(chord, settings: Settings, variables: dict):
    """
    The chords that the air sees: less the trailing edge's scallop between ribs (`_te_scallop`; A, A', H), 8/15 of its
    mid-bay depth on average over a bay (the clamped beam's 16 xi^2 (1 - xi)^2). As c / (1 + scallop / c), which is
    c - scallop to second order and stays positive however far apart an iterate puts its ribs.
    """
    if settings.construction not in _RIBBED:
        return chord
    return chord / (1 + 8 / 15 * _te_scallop(settings, variables) / chord)


def _te_strip_buckling_load(EI, rib_spacing, film_tension, L_aft):
    """
    The compression [N] at which the trailing-edge strip buckles out of its plane between ribs, held by the films:
    EI k^2 + T coth(k L) / k, at its least over half-waves pi / k no longer than the bay. The first term is the strip's own
    (Euler). The second is the films' (`film_tension` T [N/m], of all of them): a membrane L deep, fixed at the spar and
    the ribs, whose edge the strip lifts by sin(k y), holds it by T k coth(k L) per unit length (Laplace's equation: the
    chordwise tension's T / L, and the spanwise tension's part, which is most of it for short waves). In a bay longer than
    a half-wave (2 EI k^3 = T, where the two balance), k is that, as if a whole number of them fitted: at most a little low.
    """
    k_bay, k_free = np.pi / rib_spacing, (film_tension / (2 * EI)) ** (1 / 3)
    k = k_free + _softplus(k_bay - k_free, 0.05 * k_free)
    return EI * k**2 + film_tension / (k * np.tanh(k * L_aft))


def _rib_tail_EI(settings, variables, prof, c):
    """The bending stiffness [N m^2] of a rib tail at each of `_XI`: its two carbon caps on its top and bottom edges,
    inside the section's depth d, and the balsa between them (grain along the chord), d - 2 t_c deep. Each cap adds
    its own w t_c^3 / 12, so that where the section is too thin for balsa between them (toward the trailing edge, where
    free-flight ribs' caps meet) the stiffness is that of the two caps bonded, never zero."""
    t_rc = variables["rib_cap_thickness"]
    out = []
    for i in range(len(_XI)):
        d = prof["thickness_aft"][i] * c
        balsa = _softplus(d - 2 * t_rc, 1e-5)
        out.append(hw.balsa_youngs_modulus * settings.rib_sheet * balsa**3 / 12
                   + 2 * hw.carbon_youngs_modulus * hw.rib_cap_width * t_rc * (((d - t_rc) / 2) ** 2 + t_rc**2 / 12))
    return out


def _rib_tail_beam(settings, variables, prof, c, EI, moments):
    """
    A rib tail as a beam under the bending moments `moments` [N m] at the first of `_XI` (as many as are given), with
    `EI` its stiffness there (`_rib_tail_EI`): the force [N] in each of its carbon caps, one in tension and the other in
    compression, and the shear flow [N/m] in the balsa halfway between those places. The shear flow at the middle of the
    depth is the slope along the rib of all the force F = M Q / EI above it (Q: E times the first moment of the cap and of
    the balsa's upper half), which is V Q / EI in a beam of one depth (Jourawski), and in one that tapers counts the part of
    the shear that its sloping caps carry. The glue line under a cap carries about as much or less, the slope of the cap's own force.
    """
    t_rc = variables["rib_cap_thickness"]
    L = prof["aft_length"] * c
    cap, half = [], []
    for i in range(len(moments)):
        d = prof["thickness_aft"][i] * c
        Q_cap = hw.carbon_youngs_modulus * hw.rib_cap_width * t_rc * (d - t_rc) / 2
        Q_balsa = hw.balsa_youngs_modulus * settings.rib_sheet * _softplus(d - 2 * t_rc, 1e-5) ** 2 / 8
        cap.append(moments[i] * Q_cap / EI[i])
        half.append(moments[i] * (Q_cap + Q_balsa) / EI[i])
    flow = [(half[i] - half[i + 1]) / ((_XI[i + 1] - _XI[i]) * L) for i in range(len(moments) - 1)]
    return cap, flow


def _balsa_edge_stiffness():
    """
    The stiffness of the edge of a balsa sheet, its grain along the edge, against a ripple w sin(m x) across it: the
    pressure is this [Pa] times m w (the half-plane in plane stress; Lekhnitskii, "Theory of Elasticity of an Anisotropic
    Body"): 1 / (a11 b1 b2 (b1 + b2)), with b1, b2 the roots of a11 b^4 - (2 a12 + a66) b^2 + a22 = 0, the rates at which the
    ripple dies out with depth over m. E / 2 of an isotropic sheet; 41 MPa of this balsa.
    """
    a11 = 1 / hw.balsa_youngs_modulus
    a22, a66 = a11 / hw.balsa_transverse_ratio, 1 / hw.balsa_shear_modulus
    product, squares = (a22 / a11) ** 0.5, (a66 - 2 * 0.3 * a11) / a11  # Poisson's ratio 0.3, whose part is 2%
    return 1 / (a11 * product * (squares + 2 * product) ** 0.5)


def _cap_wrinkling_load(EI, sheet):
    """
    The compression [N] at which a thin cap of stiffness `EI` [N m^2] ripples off, or into, the edge of the balsa `sheet` [m]
    thick that it is glued to: EI m^2 + K sheet / m at its least over the ripples m, K the edge's stiffness
    (`_balsa_edge_stiffness`), that is (3 / 2^(2/3)) (K sheet)^(2/3) EI^(1/3), times 0.5 / 0.91, the allowance for faces that
    are not quite flat in Hoff and Mautner's practical coefficient over their theory's (as `face_wrinkling`). For
    0.13 mm of carbon on 1/32 in balsa, half-waves of 3.7 mm that die out within about 0.7 mm of the edge. Of a sheet thicker
    than the cap is wide, only the balsa under the cap counts: a little low, as what is beside it helps.
    """
    return 0.5 / 0.91 * 3 / 2 ** (2 / 3) * (_balsa_edge_stiffness() * min(sheet, hw.rib_cap_width)) ** (2 / 3) * EI ** (1 / 3)


def _bottom_cap_pull(sec, variables, moment):
    """
    How hard the bottom cap of a rib of A pulls off its tail's lower edge where the two turn behind the spar, and what holds it there
    [N/m]: the strip carries the tail's `moment` [N m] past the spar cap as a couple with the top rib cap. Its force times its turn, of
    the airfoil's lower side, of the edge's even bend over b (`rib_edge`), and of its own way out from under the D-box's sheet, over `hw.rib_cap_ramp`, is spread along it as
    along a beam on the balsa's edge (Hetenyi), of decay k: the greatest of those in the bend's front half. It is held by
    the balsa across its grain (judged strength). `analysis.structures.rib_joints` has the same of the strip as it is drawn.
    """
    sv, tail, c = sec["settings"], sec["profile"]["rib_tail"], sec["chord"]
    sheet, t_rc = sv.dbox_sheet, variables["rib_cap_thickness"]
    t = np.fmin(t_rc, sheet / 3)  # As the CAD has it where it crosses the spar cap (`cad.builtup.Station.over_spar`)
    force = moment / np.fmax(tail["depth_aft"] * c - 2 * sheet + t, 1e-4)
    k = (_balsa_edge_stiffness() * sv.rib_sheet / (4 * hw.carbon_youngs_modulus * hw.rib_cap_width * t**3 / 12)) ** (1 / 3)
    b, out = hw.rib_edge_bend, (sheet - t) / hw.rib_cap_ramp
    near = lambda u: np.exp(-k * u) * np.cos(k * u)  # noqa: E731
    pulls = [out * k / 2 * np.exp(-k * u) * (np.cos(k * u) + np.sin(k * u)) + tail["turn"] / (2 * b) * (2 - near(u) - near(b - u)) + tail["curve_aft"] / c / 2 * near(u)
             for u in (0.0, b / 4, b / 2)]
    return force * _smooth_max(pulls), sv.rib_sheet * hw.balsa_cross_grain_strength


def _rib_tail_gate(L_aft, width):
    """At each of `_XI`, 1 on the rib tail and 0 on the trailing-edge strip, which covers the last `width` [m] of the
    aft length `L_aft` [m] (smoothly, over 1% of it): the rib ends at the strip, and over the strip's width the strip
    is the structure, far stiffer than a rib's feather edge would be."""
    end = 1 - width / L_aft
    return [_sigmoid((end - _XI[i]) / 0.01) for i in range(len(_XI))]


def _aft_moment_shape(i, tip_share=0.0):
    """The aft section's moment at `_XI[i]` per unit moment M0 at the spar: under a load that falls linearly from
    the spar to zero at the trailing edge, (1 - xi)^3; the share `tip_share` of M0 that comes instead as a load at
    the trailing edge (the films' chordwise share of a bay's load, brought by the trailing-edge strip to the rib
    tails' ends: `section`), (1 - xi)."""
    return (1 - tip_share) * (1 - _XI[i]) ** 3 + tip_share * (1 - _XI[i])


def _aft_load_integral(D_list, L, gate=None, tip_share=0.0):
    """The turn [rad] of an aft section's chord line (the trailing edge's deflection over the aft length L) per unit
    aft moment per unit span [N m/m]: a cantilever from the spar whose stiffness per unit span is D at `_XI`, under
    the moment `_aft_moment_shape`, by the unit-load method, delta / L = L int M(xi) (1 - xi) / D dxi. Under the
    linear load alone with D uniform, M0 L / (5 D): 0.8 of the trailing edge's own rotation, napkin.py's
    M0 L / (4 D). `gate` (`_rib_tail_gate`), if given, ends it at the trailing-edge strip."""
    integrand = [_aft_moment_shape(i, tip_share) * (1 - _XI[i]) / D_list[i] * (1 if gate is None else gate[i])
                 for i in range(len(_XI))]
    return L * sum((integrand[i] + integrand[i + 1]) / 2 * (_XI[i + 1] - _XI[i]) for i in range(len(_XI) - 1))


def section(airfoil, chord, settings: Settings, variables: dict, x_spar=X_SPAR, length_factors=None,
            trailing_edge_x=0.0) -> dict:
    """
    The wing's section at each station, built as `settings.construction` says, of `airfoil` (one for all stations,
    or a list, one at each: `geometry.wing_airfoil_at`). `length_factors` ("spar", "leading_edge", "trailing_edge";
    1 if not given): each spanwise member's length per unit span at the stations, along its own line, as
    `wing_structure` finds them on a swept planform; `trailing_edge_x` [m], the trailing edge's place at the stations
    (straight and unswept if not given), sets the films' pull along it. Returns a dict of arrays at the stations:

    - 'EI' [N m^2]: in bending at 1 g, of all that carries it there; 'EI_ultimate' and 'z_na_ultimate' [m], of
      what is left at the ultimate load (A, A': the caps alone, the D-box having buckled); 'z_na' [m], the
      neutral axis above the chord line at 1 g (not of A, A', whose axis leans: `nose_cell`);
    - 'GJ' [N m^2]: Bredt and Batho's closed cell (Roark, Table 10.7), the nose cell closed by the web
      (A, A', H) or the whole skin (B', B); of A and A', 'cell' has the rest of its sums (`nose_cell`);
    - 'parts': for each part, (mass per length [kg/m], chordwise centroid [-]); 'mass_per_length' and
      'x_centroid' of their sum;
    - 'aft_compliance' [rad per N m/m]: the turn of the aft section's chord line (spar to trailing edge: the
      trailing edge's deflection over the aft length) per unit aft moment per unit span about the spar
      (`_aft_load_integral`), for a load-dependent camber change; 'covering_te_rotation' [rad]: the same turn,
      trailing edge up positive, that the Mylar's shrink tension alone makes (A, H: the film on top only bends
      the rib tails, as Mylar is tight on one face only);
    - and what `constraints` needs.
    """
    c = chord
    sv = settings
    kind = sv.construction
    if kind not in CONSTRUCTIONS:
        raise ValueError(f"Unknown construction {kind!r}; one of {CONSTRUCTIONS}")
    prof = profile(airfoil, x_spar, c, sv, variables)
    cap = hw.cap_stocks[sv.cap_stock]
    n = variables["cap_layers"]
    E_c, G_b = hw.carbon_youngs_modulus, hw.balsa_shear_modulus
    ones = 1 + 0 * c
    lf = length_factors or {}
    f_spar, f_le, f_te = (lf.get(k, 1.0) * ones for k in ("spar", "leading_edge", "trailing_edge"))
    # Skin over the caps: the D-box sheet (A, A'), the ply on the nose (H) or the molded skin (B', B)
    skin = sv.skin
    share = variables.get("skin_share", 0.0)  # Of the D-box's stronger skin, where the settings have one (`variables_of`)
    dbox_skin = _skin(sv, share)
    t_skin = dbox_skin["sheet"] if kind in _BUILT_UP else skin["thickness"]
    # A cap's height and width: strips stack (n high, one wide); rods bundle side by side (one high, n wide), as
    # many as a fraction of one rod's height while n < 1, smoothly, so that a cap the solve does not want has none
    if cap.get("bundled", False):
        rods_high = np.softmin(n, 1.0, softness=0.05)
        stack, cap_width = cap["height"] * rods_high, cap["width"] * n / rods_high
    else:
        stack, cap_width = n * cap["height"], cap["width"] * ones
    z_cap_top = prof["z_spar_upper"] * c - t_skin - stack / 2
    z_cap_bottom = prof["z_spar_lower"] * c + t_skin + stack / 2
    h_web = prof["depth"] * c - 2 * t_skin - 2 * stack  # Between the stacks' inner faces
    A_cap = n * cap["area"]
    I_cap_own = E_c * cap_width * stack**3 / 12  # Of one cap, bonded, about its own centroid
    caps = [(E_c * A_cap, E_c * A_cap * z, E_c * A_cap * z**2 + I_cap_own) for z in (z_cap_top, z_cap_bottom)]

    nose_arcs = [prof["nose_upper"], prof["nose_lower"]]
    all_arcs = nose_arcs + [prof["aft_upper"], prof["aft_lower"]]
    film_density = hw.mylar_films[sv.mylar] + hw.mylar_adhesive_areal_density
    parts = dict(
        spar_caps=(2 * n * cap["mass_per_length"] * f_spar, x_spar * ones),
        web=(hw.balsa_density * sv.web_sheet * h_web * f_spar, x_spar * ones),
    )
    out = dict(construction=kind, settings=sv, chord=c, profile=prof, cap=cap, cap_layers=n, A_cap=A_cap,
               z_cap_top=z_cap_top, z_cap_bottom=z_cap_bottom, h_web=h_web, t_skin=t_skin, stack=stack, cap_width=cap_width)

    # The nose cell's area and its shear path (web included), for Bredt and Batho
    cell_area = prof["nose"]["A"] * c**2
    web_path = h_web / (G_b * sv.web_sheet)
    nose_arc = (prof["nose_upper"]["S0"] + prof["nose_lower"]["S0"]) * c

    if kind in _BUILT_UP:
        t = t_skin
        cell = nose_cells(airfoil, c, x_spar, sv, stack, A_cap, cap_width, *([share] if "skin_share" in variables else []))
        EI, GJ, cell_area = cell["EI"], cell["GJ"], cell["area"]
        z_na_u, EI_u = _sum_bending(caps)
        s, a = variables["rib_spacing"], variables["riblet_spacing"]
        riblets_per_bay = _softplus(s / a - 1, 0.05)
        rib_area = (prof["nose"]["A"] + prof["aft"]["A"]) * c**2
        riblet_area, riblet_x = _riblet_area(prof, c, sv)
        parts.update(
            # Its sheet, and the dope that seals it, or the glass
            dbox=((hw.balsa_density * t + hw.dbox_sealer_areal_density) * nose_arc
                  + (hw.dbox_ply_areal_density - hw.dbox_sealer_areal_density) * c * sum(dbox_skin[face]["ply"] * prof[arc]["S0"] for face, arc in _FACES.items()),
                  (prof["nose_upper"]["Sx"] + prof["nose_lower"]["Sx"]) / (prof["nose_upper"]["S0"] + prof["nose_lower"]["S0"]) * ones),
            leading_edge=((hw.balsa_density * sv.le_strip_area + hw.cap_stocks[hw.leading_edge_rod]["mass_per_length"]) * f_le, 0.005 * ones),
            ribs=(hw.balsa_density * sv.rib_sheet * rib_area / s,
                  (prof["nose"]["Ax"] + prof["aft"]["Ax"]) / (prof["nose"]["A"] + prof["aft"]["A"]) * ones),
            riblets=(hw.balsa_density * sv.riblet_sheet * riblet_area * riblets_per_bay / s, riblet_x),
        )
        # The sheet's panels end at riblets or ribs, whichever are closer together
        panel = _smooth_min([a + 0 * c, s + 0 * c], 0.02)
        out.update(cell=cell, riblets_per_bay=riblets_per_bay, cell_area=cell_area,
                   dbox_shear_buckling_flow=_smooth_min([_dbox_shear_buckling_flow(t, x_spar * c, panel, dbox_skin[face]["ply"]) for face in _FACES], 0.005)
                   if sv.dbox_glass in ("top", "bottom") else _dbox_shear_buckling_flow(t, x_spar * c, panel, dbox_skin["top"]["ply"]),
                   dbox_buckling_stress=_dbox_buckling_stress(t, x_spar * c, _nose_radius(airfoil, x_spar) * c, panel, dbox_skin["top"]["ply"]))
    elif kind == "H":
        foam = hw.foam_cores[sv.foam]
        E_f = 2 * foam["shear_modulus"] * 1.3  # Isotropic, nu 0.3
        glass = _sheet(skin["youngs_modulus"], skin["thickness"], nose_arcs, c)
        core = (E_f * prof["nose"]["A"] * c**2, E_f * prof["nose"]["Q"] * c**3, E_f * prof["nose"]["I0"] * c**4)
        z_na, EI = _sum_bending(caps + [glass, core])
        z_na_u, EI_u = z_na, EI  # The ply holds to the ultimate load (constraint 'nose_skin_wrinkling')
        GJ = 4 * cell_area**2 / (nose_arc / (skin["shear_modulus"] * skin["thickness"]) + web_path)
        parts.update(
            nose_core=(foam["density"] * prof["nose"]["A"] * c**2, prof["nose"]["Ax"] / prof["nose"]["A"] * ones),
            nose_skin=(skin["areal_density"] * nose_arc,
                       (prof["nose_upper"]["Sx"] + prof["nose_lower"]["Sx"]) / (prof["nose_upper"]["S0"] + prof["nose_lower"]["S0"]) * ones),
            ribs=(hw.balsa_density * sv.rib_sheet * prof["aft"]["A"] * c**2 / variables["rib_spacing"],
                  prof["aft"]["Ax"] / prof["aft"]["A"] * ones),
        )
        out.update(core_youngs_modulus=E_f, foam=foam)
    else:  # Molded: B', B
        foam = hw.foam_cores[sv.foam]
        E_f = 2 * foam["shear_modulus"] * 1.3
        faces = _sheet(skin["youngs_modulus"], skin["thickness"], all_arcs, c)
        w = prof["whole"]
        core = (E_f * w["A"] * c**2, E_f * w["Q"] * c**3, E_f * w["I0"] * c**4)
        z_na, EI = _sum_bending(caps + [faces, core])
        z_na_u, EI_u = z_na, EI  # The faces hold to the ultimate load (constraint 'face_wrinkling')
        perimeter = sum(a["S0"] for a in all_arcs) * c
        GJ = 4 * (w["A"] * c**2) ** 2 / (perimeter / (skin["shear_modulus"] * skin["thickness"]))
        parts.update(
            core=(foam["density"] * w["A"] * c**2, w["Ax"] / w["A"] * ones),
            skins=(skin["areal_density"] * perimeter, sum(a["Sx"] for a in all_arcs) / sum(a["S0"] for a in all_arcs) * ones),
        )
        out.update(core_youngs_modulus=E_f, foam=foam)

    L_aft = prof["aft_length"] * c
    if kind in _RIBBED:
        s = variables["rib_spacing"]
        te = hw.cap_stocks[sv.te_strip]
        films = 2 if sv.bottom_covered else 1
        upper_aft, lower_aft = prof["aft_upper"], prof["aft_lower"]
        parts.update(
            rib_caps=(2 * hw.carbon_density * hw.rib_cap_width * variables["rib_cap_thickness"] * L_aft / s,
                      (x_spar + 1) / 2 * ones),
            trailing_edge=(te["mass_per_length"] * f_te, 0.99 * ones),
            covering=(film_density * (upper_aft["S0"] + (lower_aft["S0"] if sv.bottom_covered else 0)) * c,
                      (upper_aft["Sx"] + (lower_aft["Sx"] if sv.bottom_covered else 0))
                      / (upper_aft["S0"] + (lower_aft["S0"] if sv.bottom_covered else 0)) * ones),
        )
        EI_tail = _rib_tail_EI(sv, variables, prof, c)
        gate = _rib_tail_gate(L_aft, te["width"])
        # Between ribs the films carry the aft load two ways: spanwise to the rib tails along their length, and
        # chordwise to the spar and the trailing-edge strip. Of a bay L long and s wide under equal tension both ways,
        # the first mode's chordwise share is s^2 / (s^2 + L^2); the strip's part of it, the moment over L, comes to
        # the rib tails as a load at their ends (`_aft_moment_shape`), and the strip bends between them in its weak
        # direction (laid flat, E b h^3 / 12) as a continuous beam, by w s^4 / (720 EI) on average across a bay, a
        # further turn of the chord line over L. On design_2026's root (240 mm) at napkin sizes, the share is 0.08 at
        # 50 mm and 0.76 at 300 mm; the end loads raise the rib tails' compliance 13% and 120%, and the strip adds 0.1%
        # and 80% of theirs (with 0.004 and 5 mm of forward scallop, `te_scallop`).
        chordwise = s**2 / (s**2 + L_aft**2)
        EI_te = E_c * te["width"] * te["height"] ** 3 / 12
        aft_compliance = (_aft_load_integral([e / s for e in EI_tail], L_aft, gate, tip_share=chordwise)
                          + chordwise * s**4 / (720 * EI_te * L_aft**2))
        # The film's shrink tension T, on top only, pulls along the upper surface: cut at xi, the rib tail
        # carries T s in compression and the moment T s (its half depth) [A, H]; on both faces it cancels.
        T = hw.mylar_shrink_stress * sv.mylar
        curvature = [(0 if sv.bottom_covered else 1) * T * s * (prof["thickness_aft"][i] * c / 2) / EI_tail[i] * gate[i]
                     for i in range(len(_XI))]
        # The chord line's turn, the trailing edge's deflection over L (as `_aft_load_integral`): L int kappa (1 - xi)
        covering_te_rotation = L_aft * sum((curvature[i] * (1 - _XI[i]) + curvature[i + 1] * (1 - _XI[i + 1])) / 2
                                           * (_XI[i + 1] - _XI[i]) for i in range(len(_XI) - 1))
        # The films' spanwise pull closes on the spar and the trailing-edge strip, in compression: at the tip each takes
        # half of films T L_aft (the end rib spreads it); inboard, the films' pull on the slanted edge adds to the strip's or
        # takes from it, by films T per unit of x that the edge moves (a sheared-back tip puts its inboard part in tension)
        x_te = trailing_edge_x + 0 * c
        te_compression = films * T * (L_aft[-1] / 2 - (x_te[-1] - x_te))
        out.update(EI_rib_tail=EI_tail, film_tension=T, films=films, te_scallop=_te_scallop(sv, variables), te_strip=te,
                   rib_tail_gate=gate, tip_share=chordwise, te_compression=te_compression,
                   te_buckling_load=_te_strip_buckling_load(EI_te, s, films * T, L_aft))
    else:
        E_s, t_s = skin["youngs_modulus"], skin["thickness"]
        # The skins about the core, the core, and where the core runs out the skins bonded as a laminate (2 t_s thick)
        D = [E_s * t_s * (prof["thickness_aft"][i] * c) ** 2 / 2 + out["core_youngs_modulus"] * (prof["thickness_aft"][i] * c) ** 3 / 12
             + E_s * (2 * t_s) ** 3 / 12 for i in range(len(_XI))]
        aft_compliance = _aft_load_integral(D, L_aft)
        covering_te_rotation = 0 * c

    mass = sum(m for m, _ in parts.values())
    out.update(
        EI=EI, **({} if kind in _BUILT_UP else dict(z_na=z_na)), EI_ultimate=EI_u, z_na_ultimate=z_na_u, GJ=GJ, parts=parts, mass_per_length=mass,
        x_centroid=sum(m * x for m, x in parts.values()) / mass, aft_compliance=aft_compliance,
        covering_te_rotation=covering_te_rotation, L_aft=L_aft,
    )
    return out


def _nose_radius(airfoil, x_spar):
    """The upper nose's radius of curvature at unit chord, from its sag at mid-panel (`structure.airfoil_section`); with a
    list of airfoils, at each station."""
    if isinstance(airfoil, (list, tuple)):
        return geo.per_station(lambda a: dict(r=_nose_radius(a, x_spar)), airfoil)["r"]
    xs = np.array([0.0, x_spar / 2, x_spar])
    zu = airfoil.upper_coordinates(xs)[:, 1]
    sag = zu[1] - (zu[0] + zu[2]) / 2
    return x_spar**2 / (8 * _softplus(sag, 1e-4) + 1e-6)


def _dbox_buckling_stress(t, width, radius, riblet_spacing, ply=0.0):
    """
    The compressive stress [Pa] at which the D-box's top sheet buckles between riblets `riblet_spacing` apart
    (its loaded edges), its unloaded edges at the leading edge and the spar `width` apart, curved to `radius`.
    Flat, a simply supported orthotropic plate (Timoshenko and Gere, Sec. 9.11, Poisson terms left out) buckles at
    pi^2 t^2 / 12 [E_L (m / a)^2 + 4 G_LT / b^2 + E_T (a / m)^2 / b^4] at its least over the half-waves m. Over a
    continuous m that least is the long plate's, pi^2 t^2 / (6 b^2) (sqrt(E_L E_T) + 2 G_LT), as
    `structure.sheet_buckling_stress`; a panel shorter than b (E_L / E_T)^(1/4) buckles in one half-wave, which adds
    pi^2 t^2 / 12 (sqrt(E_L) / a - sqrt(E_T) a / b^2)^2. So the sum, with that term's positive part (smooth), is
    exact for short and long panels, and a little low between whole numbers of half-waves. Plus 0.3 of the
    orthotropic cylinder's stress, which allows for imperfections (Bruhn, C9). The grain runs spanwise. With `ply` (`_plate`) it is the same
    of the two layers' stiffnesses (t^3 E / 12 is D), as the balsa's stress at the strain at which they buckle.
    """
    D, E_L = _plate(t, ply), hw.balsa_youngs_modulus
    a, b = riblet_spacing, width
    short = _softplus(D["along"]**0.5 / a - D["across"]**0.5 * a / b**2, 0.01 * D["along"]**0.5 / b)
    flat = np.pi**2 * ((2 * (D["along"] * D["across"]) ** 0.5 + 2 * D["D3"]) / b**2 + short**2)
    glass = hw.vtail_skins["glass"]
    return (flat + 0.3 * 2 / radius * (D["along"] * D["stretch_across"]) ** 0.5) / (t + ply * glass["youngs_modulus"] * glass["thickness"] / E_L)


##### Constraints


def constraints(sec: dict, variables: dict, moment_1g, moment_ultimate, shear_ultimate, aft_moment_ultimate,
                torque_dive=None, strip_force_1g=None) -> dict:
    """
    The constraints on the section `sec` (`section`), each named after the effect it guards, as arrays at the
    stations that must be >= 0: each member's margin (`_margin`), so that its demand over its capacity is
    (1 - g) / (1 + g); and caps_fit, the room left for the web over 5% of the chord. Loads at the stations: the
    bending moments [N m] at 1 g and at the ultimate load (positive: the top in compression), the shear [N] at
    the ultimate load, and the aft section's moment about the spar per unit span at the ultimate load [N m/m]
    (positive: trailing edge up, as the aft load of a cambered section); the torque on the D-box at the dive
    speed [N m] (`structure.torque`), without which A's and A''s dbox_shear_buckling is left out; and the force in the
    trailing-edge strip at 1 g (`structure.strip_force`), which takes its part of the bending off A's and A''s D-box.
    """
    kind = sec["construction"]
    sv = sec["settings"]
    prof = sec["profile"]
    c = sec["chord"]
    E_c, E_b = hw.carbon_youngs_modulus, hw.balsa_youngs_modulus
    strip_force_1g = 0 * moment_1g if strip_force_1g is None else strip_force_1g
    out = {}

    # Caps, at the ultimate load: the outer fibre of the top stack, in compression
    z_outer = sec["z_cap_top"] + sec["stack"] / 2 - sec["z_na_ultimate"]
    # (Over EI plus a nanonewton square metre: where the rounded caps end the caps' EI is 0, and their force 0 / 0)
    sigma_cap = moment_ultimate * E_c * z_outer / (sec["EI_ultimate"] + 1e-9)
    out["cap_compressive_strength"] = _margin(
        hw.carbon_compressive_strength * sec["EI_ultimate"], moment_ultimate * E_c * z_outer, hw.carbon_compressive_strength * 1e-4
    )
    # Caps' stability on the web: a beam on an elastic foundation (Hetenyi), P_cr = 2 sqrt(k EI), the
    # foundation the vertical-grain web, k = E_L t_w / (h_w / 2), against the stack's force at the ultimate load.
    # Sideways the D-box sheet or the skin holds the cap.
    # The web between the stacks: it must have room (`caps_fit`); where an iterate gives it none, the formulas below
    # see a sliver of it, so that they stay finite
    h_web = np.fmax(sec["h_web"], 1e-5)
    out["caps_fit"] = sec["h_web"] / (0.05 * c)
    k = E_b * sv.web_sheet / (h_web / 2)
    EI_stack = E_c * sec["cap_width"] * sec["stack"] ** 3 / 12
    P_cap = sigma_cap * sec["A_cap"]
    # (k EI plus a micronewton squared: where the rounded caps end, a stack of none, sqrt(0) has no derivative, and the
    # whole-layer design's solve stopped at its first iterate on a NaN)
    out["cap_buckling_on_web"] = _margin(2 * (k * EI_stack + 1e-12) ** 0.5, P_cap, 1e-3)

    # Web: shear strength along the grain, and the shear buckling of a long strip with its grain across it
    t_w, h_w = sv.web_sheet, h_web
    tau = shear_ultimate / (t_w * h_w)
    out["web_shear_strength"] = _margin(hw.balsa_shear_strength * t_w * np.fmax(sec["h_web"], 0), shear_ultimate, 1e-3)
    N_cr = _shear_buckling_flow(E_b * t_w**3 / 12, hw.balsa_transverse_ratio * E_b * t_w**3 / 12, h_w)
    out["web_shear_buckling"] = _margin(N_cr, tau * t_w, 1e-3)

    if kind in _BUILT_UP:
        # The D-box's top sheet at 1 g, where its stiffness is counted. It is pulled at the nose and pressed at the spar; a
        # plate so loaded buckles as under the mean of its compression: half of the largest if that falls to zero across
        # it (k = 7.8 against 4), and under less than that if it turns to tension (EN 1993-1-5, Table 4.1)
        pressed = [_softplus(E_b * (moment_1g * m + strip_force_1g * n), 1e3) for m, n in zip(*sec["cell"]["top_strain"])]
        out["dbox_buckling_1g"] = _margin(sec["dbox_buckling_stress"], sum(pressed) / len(pressed), 1.0)
        # Its top and bottom sheets in shear at the dive speed, up to which GJ is counted: the closed cell's flow
        # T / (2 A) (Bredt and Batho, as GJ) in both, over panels between riblets or ribs, as if both were flat: the bottom
        # nearly is, so it buckles first
        if torque_dive is not None:
            out["dbox_shear_buckling"] = _margin(sec["dbox_shear_buckling_flow"], torque_dive / (2 * sec["cell_area"]), 0.1)
    if kind in _RIBBED:
        # Rib tails at the ultimate aft moment: the outer fibres' strain, against the first to fail of balsa in
        # bending (its modulus of rupture over E_L, 0.6%) and carbon in compression (1.1%). M(xi) as in
        # `_aft_load_integral` (`_aft_moment_shape`, with the trailing-edge strip's share at the rib's end).
        eps_allow = min(hw.balsa_bending_strength / E_b, hw.carbon_compressive_strength / E_c)
        s = variables["rib_spacing"]
        margins = [
            _margin(eps_allow * sec["EI_rib_tail"][i],
                    aft_moment_ultimate * s * _aft_moment_shape(i, sec["tip_share"]) * (prof["thickness_aft"][i] * c / 2), 1e-9)
            for i in range(len(_XI) - 3)  # To 90% of the aft section, where the load still is
        ]
        out["rib_tail_strength"] = _smooth_min(margins)
        # The same beam's balsa in shear, to the same place (`_rib_tail_beam`)
        cap_force, flow = _rib_tail_beam(sv, variables, prof, c, sec["EI_rib_tail"],
                                         [aft_moment_ultimate * s * _aft_moment_shape(i, sec["tip_share"]) for i in range(len(margins))])
        out["rib_tail_shear"] = _smooth_min([_margin(hw.balsa_shear_strength * sv.rib_sheet, q, 1.0) for q in flow])
        # The cap in compression, by the bending and by the film's pull, which its rib alone holds off the trailing-edge
        # strip: all of the top film's on the top cap where the bottom is open, half of both films' where it is not. It
        # must not ripple on the balsa's edge (`_cap_wrinkling_load`)
        I_cap = hw.rib_cap_width * variables["rib_cap_thickness"] ** 3 / 12
        largest = _smooth_max([(f**2 + 1e-3**2) ** 0.5 for f in cap_force]) + sec["film_tension"] * s
        out["rib_cap_wrinkling"] = _margin(_cap_wrinkling_load(E_c * I_cap, sv.rib_sheet), largest, 1e-3)
        # Nor may it fold sideways with the tail: a strip on an elastic foundation, P = 2 sqrt(k E I) (Hetenyi), of its
        # width alone (the balsa, and the other cap in tension, only help), k the taut film's on both sides, 2 E t / s.
        # The top one, as the aft load bends the tail up: the only one that an open bottom's film holds. The film is
        # taut where the aft load is largest, in the dive, whose lift is about 1 g (`covering_taut_1g`); at the stall's
        # ultimate lift it is slack inboard, but the aft load is a third (`analysis.structures.rib_beams` has both)
        k_film = 2 * hw.mylar_youngs_modulus * sv.mylar / s
        EI_sideways = E_c * variables["rib_cap_thickness"] * hw.rib_cap_width**3 / 12
        out["rib_tail_sideways"] = _margin(2 * (k_film * EI_sideways) ** 0.5, largest, 1e-3)
        # The rib tails are nowhere shallower than a cut tail survives (`hw.rib_tail_depth_min`) between the grooves of its two caps.
        # An open bottom's have a depth of their own, which falls to that (`rib_edge`) if it is no less where the fall begins. Under a
        # covered bottom they have the airfoil's, all the way to the trailing-edge strip (`rib_tail_gate`): the in-plane loads alone
        # let the optimizer thin it to the two caps bonded.
        # Geometric, as caps_fit: as a margin (depth - h_min) / (depth + h_min), h_min / depth its "demand over capacity"
        if sv.bottom_covered:
            gate, h_min = sec["rib_tail_gate"], hw.rib_tail_depth_min + 2 * variables["rib_cap_thickness"]
            out["rib_tail_depth"] = _smooth_min([gate[i] * _margin(prof["thickness_aft"][i] * c, h_min, 1e-5) + (1 - gate[i])
                                                 for i in range(len(_XI))])
        else:
            tail = prof["rib_tail"]
            out["rib_tail_depth"] = _margin(tail["depth"] * c, tail["end"] * c, 1e-5)
            if kind == "A":
                pull, holds = _bottom_cap_pull(sec, variables, aft_moment_ultimate * s)
                out["rib_joint_bend"] = _margin(holds / hw.joint_margin, pull, 1.0)
        # The covering on top stays taut while its shrink pre-strain exceeds the bending strain at 1 g
        # (for A and A', at the spar: behind it the film's shear leads the strain down to the trailing edge's)
        if kind in _BUILT_UP:
            at_spar = sec["cell"]["film_strain"]
            eps_bend = moment_1g * at_spar[0] + strip_force_1g * at_spar[1]
        else:
            eps_bend = moment_1g * (prof["z_aft_top"] * c - sec["z_na"]) / sec["EI"]
        out["covering_taut_1g"] = _margin(hw.mylar_shrink_stress / hw.mylar_youngs_modulus, eps_bend, 1e-9)
        # The trailing-edge strip, laid flat, carries the films' pull between ribs as a continuous beam: at most
        # w s^2 / 12 over its section modulus in the chord's plane, t b^2 / 6
        te = sec["te_strip"]
        sigma_te = sec["films"] * sec["film_tension"] * s**2 / 12 / (te["height"] * te["width"] ** 2 / 6)
        out["te_strip_strength"] = _margin(hw.carbon_compressive_strength, sigma_te, 1.0) * (1 + 0 * c)  # At every station
        # And the films' spanwise pull along it, which buckles it out of its plane (where it is in compression: the
        # load's positive part), as if a bay carried its largest compression throughout
        out["te_strip_buckling"] = _margin(sec["te_buckling_load"], _softplus(sec["te_compression"], 0.05), 0.01)
    if kind == "H" or kind in _MOLDED:
        # Face wrinkling of the skin on the foam at the ultimate load (Hoff and Mautner; Allen, "Analysis and
        # Design of Structural Sandwich Panels", 1969): sigma_wr = 0.5 (E_f E_c G_c)^(1/3)
        skin, foam = sv.skin, sec["foam"]
        z_top = (prof["z_nose_top"] * c) - sec["z_na_ultimate"]
        sigma_face = moment_ultimate * skin["youngs_modulus"] * z_top / sec["EI_ultimate"]
        sigma_wr = 0.5 * (skin["youngs_modulus"] * sec["core_youngs_modulus"] * foam["shear_modulus"]) ** (1 / 3)
        out["nose_skin_wrinkling" if kind == "H" else "face_wrinkling"] = _margin(sigma_wr, sigma_face, 1.0)
    if kind in _MOLDED:
        # Core shear in the aft section at the spar: the aft load's shear V = 3 M0 / L (the linear load of
        # `_aft_load_integral`), over the sandwich's depth (tau = V / d)
        d0 = prof["thickness_aft"][0] * c
        out["core_shear"] = _margin(sec["foam"]["shear_strength"] * sec["L_aft"] * d0, 3 * aft_moment_ultimate, 1e-3)
        # No floor on the core's thickness aft: a foam's modulus and strength fall where it is only a few cells
        # thick [hardware: AND], but the core's work is done where it is thick (the faces' wrinkling at the nose's
        # top, the core's shear at the spar, above); toward the trailing edge the core is cut thin and the skins bond
        # into a laminate beyond it, as bagged wings are built, and the aft section's stiffness there is the skins'
        # (`section`'s aft_compliance prices it)
    return out


##### The section the air sees


def _kulfan_basis(x, n_weights, N1=0.5, N2=1.0):
    """The Kulfan surface's linear map from its weights to z at the points x (the class function times the
    Bernstein polynomials), as asb.KulfanAirfoil computes it."""
    N = n_weights - 1
    C = x**N1 * (1 - x) ** N2
    return onp.stack([C * comb(N, i) * x**i * (1 - x) ** (N - i) for i in range(n_weights)], axis=1)


_X_FIT = (1 - onp.cos(onp.linspace(0, onp.pi, 81)[1:-1])) / 2


def _fit(target, airfoil, weights=None):
    """Kulfan weights of a surface of `airfoil`'s order, the (weighted) least-squares fit to `target` (z at `_X_FIT`,
    net of the airfoil's own leading- and trailing-edge terms): linear in the target, a fixed matrix, CasADi-ready."""
    B = _kulfan_basis(_X_FIT, np.length(airfoil.upper_weights))
    W = onp.ones_like(_X_FIT) if weights is None else weights
    return np.dot(onp.linalg.pinv(B * W[:, None]) * W[None, :], target)


# The thickness fit weighs the aft 45% ten times the rest: a section that is film-thin there (A, H) would otherwise
# undershoot by 0.14% of the chord and cross. So weighted, on design_2026 the surfaces cross by at most 0.015% of the
# chord (0.03 mm at the root, a few film thicknesses), and the nose's thickness is within 0.3% of the chord.
_THICKNESS_FIT_WEIGHTS = 1 + 9 / (1 + onp.exp(-(_X_FIT - 0.55) / 0.02))


def _refit(airfoil, z_upper, z_lower, name):
    """The KulfanAirfoil of the same order nearest the surfaces `z_upper`, `z_lower` (at `_X_FIT`): the upper
    surface and the thickness fitted (`_fit`). The airfoil itself comes back exactly."""
    n_w = np.length(airfoil.upper_weights)
    le = airfoil.leading_edge_weight * _X_FIT * (1 - _X_FIT) ** (n_w + 0.5)
    w_upper = _fit(z_upper - le - _X_FIT * airfoil.TE_thickness / 2, airfoil)
    w_thickness = _fit(z_upper - z_lower - _X_FIT * airfoil.TE_thickness, airfoil, _THICKNESS_FIT_WEIGHTS)
    return asb.KulfanAirfoil(
        name=name,
        upper_weights=w_upper,
        lower_weights=w_upper - w_thickness,
        leading_edge_weight=airfoil.leading_edge_weight,
        TE_thickness=airfoil.TE_thickness,
    )


def membrane_kept_fraction(rib_spacing, chord, x_spar=X_SPAR):
    """
    The fraction of the rib's departure from a straight line (spar to trailing edge) that heat-shrunk film keeps,
    averaged across a bay between ribs `rib_spacing` apart. Under equal tension both ways and no pressure
    difference, the film's deflection w satisfies Laplace's equation; a departure shaped as a half sine along
    the aft length L decays into the bay as cosh(pi (y - s/2) / L) / cosh(pi s / (2 L)), whose mean is
    tanh(pi s / (2 L)) / (pi s / (2 L)). Hepperle assumed 40% kept mid-bay at wide spacing (precedents.md);
    at 50 mm on a 240 mm chord, 90% is kept mid-bay and 93% on average. (The pressure difference's own sag,
    dp s^2 / (8 T), is 0.05 mm at twice the min-sink speed, napkin.py: left out.)
    """
    k = np.pi * rib_spacing / (2 * (1 - x_spar) * chord)
    return np.tanh(k) / k


def air_section(airfoil, chord, settings: Settings, variables: dict, x_spar=X_SPAR):
    """
    The airfoil the air sees at a station of chord `chord` (a number or a scalar expression), a KulfanAirfoil
    of the same order, its surfaces fitted (`_fit_surface`) to:

    - A, H (open bottom): the upper surface aft of the spar is the film, sagged across the bay toward the
      straight line from spar to trailing edge (`membrane_kept_fraction`); the lower surface is the D-box's (or
      the nose's) to the spar, then the film's underside. The flow under the wing leaves the spar's step
      (the full depth) and reattaches on the film, as behind a backward-facing step, about 7 step heights on
      (Eaton and Johnston, AIAA J. 19, 1981, for turbulent reattachment; laminar is longer): the lower surface
      is faired from the ribs' lower edge (`rib_edge`) to the film over that length, the separated region taken as solid.
      The airfoil's own lower side behind the spar enters nowhere.
    - A' (bottom covered): both films sagged across the bay, as above.
    - B', B (molded on Mylar): the airfoil itself.
    """
    kind = settings.construction
    if kind in _MOLDED:
        return airfoil
    x = _X_FIT
    zu = airfoil.upper_coordinates(x)[:, 1]
    zl = airfoil.lower_coordinates(x)[:, 1]
    f = membrane_kept_fraction(variables["rib_spacing"], chord, x_spar)
    aft = (x > x_spar) * 1.0
    zs = airfoil.upper_coordinates(np.array([x_spar, 1.0]))[:, 1]
    line_u = zs[0] + (zs[1] - zs[0]) * (x - x_spar) / (1 - x_spar)
    zu_air = zu + aft * (1 - f) * (line_u - zu)
    if settings.bottom_covered:
        zls = airfoil.lower_coordinates(np.array([x_spar, 1.0]))[:, 1]
        line_l = zls[0] + (zls[1] - zls[0]) * (x - x_spar) / (1 - x_spar)
        zl_air = zl + aft * (1 - f) * (line_l - zl)
    else:
        film = zu_air - settings.mylar / chord
        step = zs[0] - airfoil.lower_coordinates(np.array([x_spar]))[0, 1]
        reattach = 7 * step
        blend = _sigmoid(8 * ((x - x_spar) / reattach - 0.5))
        edge = rib_edge(airfoil, x, chord, settings, variables, x_spar)
        zl_air = edge + blend * (film - edge)
    return _refit(airfoil, zu_air, zl_air, f"{airfoil.name} as built ({kind})")


def rib_drag_coefficients(airfoil, chord, speed, settings: Settings, variables: dict, x_spar=X_SPAR) -> tuple:
    """
    The drag that an open bottom (A, H) adds to the section the air sees (`air_section`), as a section drag
    coefficient on the chord: (the ribs', the step's). Zero where the bottom is covered or molded (A', B', B), where only the films' sag shows
    the ribs.

    - The rib tails' exposed faces: both faces of each rib below the film, in laminar skin friction (Blasius, mean
      C_f = 1.328 / sqrt(Re_L) over the aft length L, at `speed`), 2 C_f (aft area) / (s c).
    - The step behind the spar, h deep: the shear along the separated bubble, which `air_section`'s fairing leaves
      out, `hardware.step_drag_coefficient` h / c.
    """
    if settings.construction not in ("A", "H"):
        return 0 * chord, 0 * chord
    prof = profile(airfoil, x_spar, chord, settings, variables)
    L = (1 - x_spar) * chord
    cf = 1.328 / (speed * L / NU_AIR) ** 0.5
    return 2 * cf * prof["aft"]["A"] * chord / variables["rib_spacing"], hw.step_drag_coefficient * prof["depth"]


def rib_drag_coefficient(*args, **kwargs):
    """The sum of `rib_drag_coefficients`."""
    return sum(rib_drag_coefficients(*args, **kwargs))


##### Peter's hands-on hours

# Minutes of Peter's own hands-on time per unit of each task. Gluing counts and cure does not; Cricut files are
# ours (nested cut files), but loading a mat, changing sheets, weeding and cleaning up count; machine runs of
# more than 5-10 min do not (a Cricut mat of balsa: many passes, 15-30 min), short ones that need him do (a
# hot-wire pass of 1-2 min). From builders' reports: labels D (stated), S (a search's
# snippet), I or "judged" (ours).
TASK_MINUTES = dict(
    setup=(90, "per wing: print the plan, true the building board, measure the jig's seats and fix it (judged)"),
    cricut_mat=(10, "per mat: tape sheets on, load, unload, weed, sort the parts (judged)"),
    rib=(4, "per rib: free it, sand its edges, seat it in the jig, glue to web, D-box and TE (judged)"),
    rib_cap=(2, "per cap: cut a carbon strip to length, sand, glue on the rib's edge (judged; Joyner's practice)"),
    riblet=(2, "per riblet, one for both sheets: free it and its hole, seat it, glue it to the LE strip, the bottom sheet, the cap and the web (judged)"),
    cap_layer=(8, "per layer of spar cap: cut, sand 220 grit [R&G], glue on with its end staggered (judged)"),
    web_piece=(3, "per web piece (one sheet's width of span): glue to the caps and its neighbour (judged)"),
    dbox_m=(40, "per m of span: wet and form the 1/64 in sheet, glue to LE, riblets and caps, top and bottom (judged)"),
    dbox_cut=(5, "per sheet of the D-box: cut by hand along its full-size template, in one length of a 36 in sheet (judged)"),
    dbox_step=(5, "per joint in the D-box's sheet where its thickness changes, at a rib: taper the thicker one's inside over some 10 mm, glue (judged)"),
    dbox_ply=(20, "per sheet of the D-box that is glassed (a face of a half): cut its ply on the bias, weigh it, wet it out on film, blot it to weight, lay sheet and film on the jig under bags; the next day peel, trim and weigh (judged; "
                  "two at once, on an evening of the tail's skins, whose resin, rollers and scale are out: alone it is some 15 min an evening more)"),
    dbox_ply_m2=(40, "per m^2 of that ply: roll and blot (judged)"),
    dbox_ply_trial=(10, "per wing: that ply's two coupons, made with the tail's first skin (judged)"),
    le_m=(20, "per m: glue the LE strip, sand it round (judged)"),
    te_m=(10, "per m: glue the carbon TE strip to the rib tails (judged)"),
    sanding_m2=(60, "per m^2 of planform: sand the frame true before covering (judged)"),
    cover_panel=(30, "per film panel (a surface of a half wing): cut, adhesive on the frame's edges, lay on (judged)"),
    cover_m2=(60, "per m^2 of film: iron down, shrink, trim (judged; ~2-5 h a 1.9 m wing, build-hours.md I)"),
    cover_rib=(1, "per rib, bottom film: iron it to the rib's concave edge [materials.md 11] (judged)"),
    join=(60, "per wing: dihedral brace, join the halves, tips (judged)"),
    hotwire_setup=(10, "per hot-wire panel: block, pin the templates, align (judged)"),
    hotwire_pass=(2, "per pass: the cut itself, 1-2 min a panel's surface (build-hours.md S: ~1 min per 12 in chord)"),
    slot=(10, "per panel: cut the spar slot, fit the caps and web (judged)"),
    panel_joint=(10, "per joint between hot-wire panels: glue the cores into a half (judged)"),
    ply_half=(30, "per half wing: cut and lay one ply of glass on the nose, wet out, peel ply (judged)"),
    ply_m2=(40, "per m^2 of ply (judged)"),
    bag_half=(90, "per half wing: Mylar mold sheets, release, cloth, resin, bag, vacuum (judged; F3K molded wing ~6 h total, build-hours.md D)"),
    bag_m2=(30, "per m^2 of skin (judged)"),
    demold_half=(30, "per half wing: demold, trim the trailing edge and the flash (judged)"),
    le_finish_m=(80, "per m of LE: fill and sand a bagged leading edge (Kahug DLG, 2 h for both LEs of ~1.5 m: build-hours.md D)"),
    nose_finish_m=(40, "per m of LE: sand and fill the glassed foam nose (judged: half the bagged LE)"),
    template_m=(0, "templates are Cricut-cut from our files: counted in mats"),
)


def _span_integral(f, eta, half_span):
    """Of f along both halves [... m]."""
    return 2 * half_span * _trap(f, onp.asarray(eta, dtype=float))


def build(eta, chord, half_span, airfoil, settings: Settings, variables: dict, x_spar=X_SPAR) -> dict:
    """
    Peter's hands-on hours to build the wing (both halves; `airfoil` one for all stations, or one at each), its parts count, and the Cricut mats of balsa
    (12 x 24 in, three sheets of 4 in a mat, the grain along the 24 in): continuous in the design variables, so
    the optimizer can trade hours. Returns 'hours' (the total), 'breakdown' {task: hours}, 'parts' {kind:
    count}, 'n_parts' and 'cricut_mats' (fractional; `cricut_mats_packed` counts whole mats by packing).
    """
    kind = settings.construction
    sv = settings
    prof = profile(airfoil, x_spar, chord, settings, variables)
    eta = onp.asarray(eta, dtype=float)
    span = 2 * half_span
    planform_area = _span_integral(chord, eta, half_span)
    count, minutes, parts = {}, {}, {}

    def task(name, n):
        count[name] = n
        minutes[name] = TASK_MINUTES[name][0] * n

    task("setup", 1)
    task("join", 1)
    mat_area = 3 * hw.balsa_sheet_width * hw.cutting_mat[1]
    nesting = 0.7  # Of a mat's area that nested parts fill, grain respected (judged; `cricut_mats_packed` checks it)
    cut_area = 0  # Of the balsa parts' bounding boxes [m^2]
    if kind in _RIBBED:
        s = variables["rib_spacing"]
        n_ribs = span / s + 1
        rib_box_height = (prof["z_range_aft"] if kind == "H" else prof["z_range"]) * chord
        rib_length = (1 - x_spar if kind == "H" else 1) * chord
        # One rib (nose and tail, cut apart at the web) per s of span
        cut_area = cut_area + _span_integral(rib_length * (rib_box_height + 2e-3) / s, eta, half_span)
        task("rib", n_ribs)
        task("rib_cap", 2 * n_ribs)
        task("te_m", span)
        task("cover_panel", 2 * (2 if sv.bottom_covered else 1))
        film_area = _span_integral((prof["aft_upper"]["S0"] + (prof["aft_lower"]["S0"] if sv.bottom_covered else 0)) * chord,
                                   eta, half_span)
        task("cover_m2", film_area)
        if sv.bottom_covered:
            task("cover_rib", n_ribs)
        parts.update(ribs=n_ribs * (1 if kind == "H" else 2), rib_caps=2 * n_ribs, trailing_edge=2,
                     films=2 * (2 if sv.bottom_covered else 1))
    if kind in _BUILT_UP:
        a = variables["riblet_spacing"]
        n_riblets = span / s * _softplus(s / a - 1, 0.05)
        cut_area = cut_area + _span_integral(x_spar * chord * (prof["z_range"] * chord + 2e-3), eta, half_span) * n_riblets / span
        task("riblet", n_riblets)
        task("dbox_m", span)
        dbox_sheets = 2 * 2 * half_span / hw.balsa_sheet_length  # Top and bottom (fractional)
        task("dbox_cut", dbox_sheets)
        if "skin_share" in variables:
            share = variables["skin_share"] + 0 * eta
            if sv.dbox_sheet_inboard is not None:
                task("dbox_step", 4)
            if sv.dbox_glass:  # (Of the sanding and doping that the glass saves, none is counted here)
                faces = [arc for face, arc in _FACES.items() if sv.dbox_glass in (face, "both")]
                task("dbox_ply", 2 * len(faces))
                task("dbox_ply_trial", 1)
                task("dbox_ply_m2", _span_integral(share * sum(prof[arc]["S0"] for arc in faces) * chord, eta, half_span))
        task("le_m", span)
        task("sanding_m2", planform_area)
        parts.update(riblets=n_riblets, dbox_sheets=dbox_sheets, leading_edge=2)
    if kind == "H" or kind in _MOLDED:
        panels = 2 * sv.panels_per_half
        passes = 2 if kind == "H" else 3  # Top and bottom; the molded core also split at the spar for the web
        task("hotwire_setup", panels)
        task("hotwire_pass", passes * panels)
        task("slot", panels)
        task("panel_joint", panels - 2)
        parts.update(foam_panels=panels * (1 if kind == "H" else 2), templates=2 * panels)
    if kind == "H":
        ply_area = _span_integral((prof["nose_upper"]["S0"] + prof["nose_lower"]["S0"]) * chord, eta, half_span)
        task("ply_half", 2)
        task("ply_m2", ply_area)
        task("nose_finish_m", span)
        parts.update(plies=2)
    if kind in _MOLDED:
        skin_area = _span_integral((prof["aft_upper"]["S0"] + prof["aft_lower"]["S0"] + prof["nose_upper"]["S0"]
                                    + prof["nose_lower"]["S0"]) * chord, eta, half_span)
        task("bag_half", 2)
        task("bag_m2", skin_area)
        task("demold_half", 2)
        task("le_finish_m", span)
        parts.update(skins=4)
    # Spar: the caps' layers (each a strip from the root to where it stops), and the web, in pieces of one
    # sheet's width (the grain runs up it)
    layers_root = variables["cap_layers"][0]
    task("cap_layer", 2 * 2 * layers_root)
    web_pieces = span / hw.balsa_sheet_width
    task("web_piece", web_pieces)
    h_web = prof["depth"] * chord
    cut_area = cut_area + _span_integral(h_web + 2e-3, eta, half_span)  # Each piece's span lies across the grain
    parts.update(cap_layers=2 * 2 * layers_root, web_pieces=web_pieces)
    mats = cut_area / (nesting * mat_area)
    task("cricut_mat", mats)
    breakdown = {name: m / 60 for name, m in minutes.items()}
    return dict(hours=sum(breakdown.values()), breakdown=breakdown, parts=parts, n_parts=sum(parts.values()),
                cricut_mats=mats, counts=count)


def cricut_mats_packed(eta, chord, half_span, airfoil, settings: Settings, variables: dict,
                       x_spar=X_SPAR, gap: float = 2e-3) -> dict:
    """
    Whole Cricut mats of balsa for the wing, by packing (numbers only, for reports; `build` estimates them
    smoothly): each part's bounding box, its grain along the sheet's 24 in, packed first-fit-decreasing into
    shelves across 4 in sheets, three sheets a mat, a mat per stock thickness. Returns {thickness: (parts,
    sheets, mats)} and the total of mats under 'total'.
    """
    kind = settings.construction
    eta = onp.asarray(eta, dtype=float)
    chord = onp.asarray(chord, dtype=float)
    prof = profile(airfoil, x_spar, chord, settings, variables)

    def at(value, y):  # A profile's value at `y` along the half-span [m]: one for all, or between the stations'
        return float(onp.interp(y / half_span, eta, onp.broadcast_to(onp.ravel(onp.asarray(value, dtype=float)), eta.shape)))

    parts = {}  # thickness: list of (length along the grain, height across it)
    if kind in _RIBBED:
        s = float(variables["rib_spacing"])
        y = onp.linspace(0, half_span, max(2, int(round(half_span / s)) + 1))  # As the CAD's ribs and riblets
        for yi, c in zip(y, onp.interp(y / half_span, eta, chord)):
            length = (1 - x_spar if kind == "H" else 1) * c
            height = at(prof["z_range_aft"] if kind == "H" else prof["z_range"], yi) * c
            parts.setdefault(settings.rib_sheet, []).extend([(length, height)] * 2)  # Both halves
        if kind in _BUILT_UP:
            per_bay = max(int(round(float(y[1]) / float(variables["riblet_spacing"]))) - 1, 0)
            for yi, c in zip(y[:-1], onp.interp(y[:-1] / half_span, eta, chord)):
                parts.setdefault(settings.riblet_sheet, []).extend([(x_spar * c, at(prof["z_range"], yi) * c)] * 2 * per_bay)  # Both halves
    # Web pieces: a sheet's width of span each, their grain up the depth
    y = onp.arange(0, half_span, hw.balsa_sheet_width) + hw.balsa_sheet_width / 2
    for yi, c in zip(y, onp.interp(y / half_span, eta, chord)):
        parts.setdefault(settings.web_sheet, []).extend([(at(prof["depth"], yi) * c, hw.balsa_sheet_width - gap)] * 2)
    out, total = {}, 0
    for t, boxes in parts.items():
        sheets = []  # Each a list of shelves [height, length used]
        for length, height in sorted(boxes, key=lambda b: -b[1]):
            placed = False
            for shelves in sheets:
                for shelf in shelves:
                    if shelf[0] >= height and shelf[1] + length + gap <= hw.cutting_mat[1]:
                        shelf[1] += length + gap
                        placed = True
                        break
                if not placed and sum(sh[0] + gap for sh in shelves) + height <= hw.balsa_sheet_width:
                    shelves.append([height, length + gap])
                    placed = True
                if placed:
                    break
            if not placed:
                sheets.append([[height, length + gap]])
        mats = int(onp.ceil(len(sheets) / 3))
        out[t] = (len(boxes), len(sheets), mats)
        total += mats
    out["total"] = total
    return out


##### Where each layer of a spar cap ends


def _covered(end, eta):
    """
    What a strip from the root to the fraction `end` of the half-span covers of the stations `eta`: the integral from 0
    to `end` of each station's hat function (1 there, falling linearly to 0 at its neighbours), and each hat's value at
    `end`, the weights that interpolate linearly there. Both from u, the fraction of each panel that the strip covers.
    The integrals' first derivatives (the hats) are continuous, so no smoothing is needed; they sum to `end`, also
    past the root and the tip, where an iterate may be (u is not clipped there), so that their slope never vanishes.
    """
    h = onp.diff(eta)
    inner = onp.arange(len(h))
    u = np.clip((end - eta[:-1]) / h, onp.where(inner > 0, 0.0, -onp.inf), onp.where(inner < len(h) - 1, 1.0, onp.inf))
    zero, one = onp.zeros(1), onp.ones(1)
    integrals = np.concatenate([h * (u - u**2 / 2), zero]) + np.concatenate([zero, h * u**2 / 2])
    return integrals, np.concatenate([one, u]) - np.concatenate([u, zero])


def cap_layers_of_ends(ends, eta):
    """
    The layers in each spar cap at the stations `eta`, for stiffness, mass and hours: the first, which runs to the tip,
    and of each other the share of the station's hat function that lies inboard of its end (`_covered`). So the
    trapezoidal rule gives each strip's mass exactly, wherever it ends in its panel; a layer whose end goes to the root
    fades from the first station, its mass falling in proportion to its length to the last.
    """
    eta = onp.asarray(eta, dtype=float)
    whole = _covered(1.0, eta)[0]
    return onp.ones(len(eta)) + sum(_covered(ends[i], eta)[0] / whole for i in range(np.length(ends)))


def cap_ends_built(params: dict):
    """Where each layer that is built ends, as fractions of the half-span, the first (1, the tip) first: of
    params["cap_ends"], those that leave a strip longer than it is wide (numbers only, for the CAD and the drawings)."""
    ends = onp.sort(onp.asarray(params["cap_ends"], dtype=float))[::-1]  # (In order but for a solver's tolerance)
    width = hw.cap_stocks[settings_of(params).cap_stock]["width"]
    return onp.concatenate([[1.0], ends[ends * params["span"] / 2 > width]])


# The requirements at a layer's end (`cap_end_constraints`): those that the layer helps, just outboard of it, and those
# that it hurts (it takes its thickness from the web's depth), just inboard
_HELPED_BY_LAYERS = ("cap_compressive_strength", "cap_buckling_on_web", "web_shear_buckling", "dbox_buckling_1g",
                     "covering_taut_1g", "nose_skin_wrinkling", "face_wrinkling")
_HURT_BY_LAYERS = ("caps_fit", "web_shear_strength")


def root_joint_depth(airfoil, sec: dict, moment_ultimate, spar_slope, dihedral, x_spar=X_SPAR):
    """
    How much deeper [m] than it must be the plate is that joins the halves at the root (`cad.builtup._brace`), which stands on edge between the spar
    caps: at least 0 holds. `sec` is the section with the root first, `airfoil` the root's, `moment_ultimate` [N m] the root's, `spar_slope` the spar line's
    dx/dy in plan and `dihedral` in degrees. Its glue on the caps sets how long its arms are. Over them the caps close in on it, by the angle between the
    wing's two sides at the spar: once across its thickness, and once as the swept spar crosses it. Held by nothing until 2026-12-31, when the lower
    side, free of the ribs, steepened from 0.13 to 0.22 and left 1.1 mm of 1.8, two thirds of the strength asked.
    """
    def root(value):
        return value[0] if np.length(value) > 1 else value

    c, h, stack = root(sec["chord"]), root(sec["h_web"]), root(sec["stack"])
    w, t = hw.cap_stocks[sec["settings"].cap_stock]["width"], hw.brace_plate_max
    x = np.array([x_spar - w / 2 / c, x_spar + w / 2 / c])
    top, bottom = ((z[1] - z[0]) * c / w for z in (airfoil.upper_coordinates(x)[:, 1], airfoil.lower_coordinates(x)[:, 1]))
    wedge = ((bottom - top) ** 2 + 1e-6) ** 0.5
    across = ((spar_slope + np.sind(dihedral) * (top + bottom) / 2) ** 2 + 1e-6) ** 0.5  # Of the spar line over the plate, which leans with the caps
    arm = hw.joint_margin * hw.fitting_factor * moment_ultimate / np.fmax(h + stack, 1e-4) / hw.brace_bond_strength / w
    off = np.softmax(across * arm / 2 - (t - w) / 2, 0.0, softness=5e-5)  # Where its ends leave the caps
    arm = arm + off**2 / (across * w)
    depth = h - 2 * hw.brace_glue - wedge * (across * arm / 2 + t / 2) - 0.05e-3  # (The last: what sliding in along the caps costs the CAD's, 0.02 to 0.06 mm)
    return depth - (6 * hw.brace_margin * hw.fitting_factor * moment_ultimate / (hw.brace_strength * t)) ** 0.5


def cap_end_constraints(params: dict, ws: dict, moment_1g, shear_1g, n_ultimate, strip_force_1g=None) -> dict:
    """
    The constraints (`constraints`, >= 0) at the end of each cap layer above the first (params["cap_ends"]), named
    "..._at_cap_ends": every one that the caps' layers enter, on the side of the end where it is the harder to meet.
    The stations count a layer that ends near them in part (`cap_layers_of_ends`), and the drop itself lies between
    them. Of the wing `ws` (`wing_structure`), under its bending moment [N m] and shear [N] at 1 g at the stations, times
    `n_ultimate` at the ultimate load. The section at an end is the wing's own there (its chord, and its airfoil's
    blend); the shear is linear between the stations, and the moment its integral, as `structure.bending_moment` has it.
    """
    ends = params["cap_ends"]
    n = np.length(ends)
    if n == 0:
        return {}
    eta, chords, variables = onp.asarray(ws["eta"], dtype=float), ws["chord"], variables_of(params)
    integrals, hats = zip(*(_covered(ends[i], eta) for i in range(n)))
    airfoils = [geo.wing_airfoil_at(params, ends[i]) for i in range(n)]
    chord = np.array([np.sum(hat * chords) for hat in hats])
    shear = np.array([np.sum(hat * shear_1g) for hat in hats])
    strip_force = None if strip_force_1g is None else np.array([np.sum(hat * strip_force_1g) for hat in hats])
    if "skin_share" in variables:  # Of the D-box's stronger skin there
        variables["skin_share"] = np.array([np.sum(hat * variables["skin_share"]) for hat in hats])
    moment = moment_1g[0] - ws["spar_length_factor"] * ws["half_span"] * np.array([np.sum(i * shear_1g) for i in integrals])

    def at(layers):
        sec = section(airfoils, chord, ws["settings"], {**variables, "cap_layers": layers}, params["spar_x_over_c"])
        return constraints(sec, variables, moment, n_ultimate * moment, n_ultimate * shear, 0 * chord, strip_force_1g=strip_force)

    outboard, inboard = at(onp.arange(n) + 1.0), at(onp.arange(n) + 2.0)
    # A layer that has gone (its end at the root) asks for no room: what it hurts counts by its share of the root's
    # station, which fades there, and holds (a margin of 1) without it (not 0, which would repeat the bound on its end)
    present = np.array([i[0] for i in integrals]) / _covered(1.0, eta)[0][0]
    return {**{f"{k}_at_cap_ends": outboard[k] for k in _HELPED_BY_LAYERS if k in outboard},
            **{f"{k}_at_cap_ends": 1 - present * (1 - inboard[k]) for k in _HURT_BY_LAYERS}}


def skin_end_constraints(params: dict, ws: dict, moment_1g, torque_dive, strip_force_1g) -> dict:
    """
    The D-box's two requirements on its sheet (`constraints`, >= 0) just outboard of where its stronger skin ends (params["dbox_skin_end"]), named
    "..._at_skin_end": the stations beside it count that skin in part (`_covered`). The loads there lie between the stations', linearly.
    """
    if not has_stronger_skin(params):
        return {}
    hat = _covered(params.get("dbox_skin_end", 1.0), onp.asarray(ws["eta"], dtype=float))[1]
    at = lambda v: np.array([np.sum(hat * v)])  # noqa: E731
    variables = {**variables_of(params), "skin_share": onp.zeros(1)}
    variables["cap_layers"] = at(variables["cap_layers"])
    sec = section([geo.wing_airfoil_at(params, params.get("dbox_skin_end", 1.0))], at(ws["chord"]), ws["settings"], variables, params["spar_x_over_c"])
    moment = at(moment_1g)
    found = constraints(sec, variables, moment, 0 * moment, 0 * moment, 0 * moment, at(torque_dive), at(strip_force_1g))
    bare = 1 - variables_of(params)["skin_share"][-1]  # Of the tip's station: none is left outboard where the stronger skin runs to the tip, and the margin is 1
    return {f"{k}_at_skin_end": 1 - bare * (1 - found[k]) for k in ("dbox_buckling_1g", "dbox_shear_buckling")}


##### The wing, for feather.design and feather.mass


VARIABLES = ("rib_spacing", "riblet_spacing", "cap_layers", "rib_cap_thickness")


def settings_of(params: dict) -> Settings:
    """The construction's discrete choices: params["wing_construction"], and params["construction_settings"]."""
    return Settings(construction=params["wing_construction"], **(params.get("construction_settings") or {}))


def has_stronger_skin(params: dict) -> bool:
    """Whether the D-box has another skin from the root to params["dbox_skin_end"] (`_skin`)."""
    sv = settings_of(params)
    if sv.dbox_glass not in (None, "top", "bottom", "both"):
        raise ValueError(f"Glass on the D-box's {sv.dbox_glass!r}: one of 'top', 'bottom' and 'both'")
    return sv.construction in _BUILT_UP and (sv.dbox_sheet_inboard is not None or sv.dbox_glass is not None)


def built_as_drawn(params: dict) -> None:
    """Stops what draws, cuts or explains the wing of a design with a choice that only the sizing knows: nothing may leave it out silently."""
    sv = settings_of(params)
    if (sv.construction in _BUILT_UP and sv.dbox_sheet_inboard is not None) or not sv.te_joined:
        raise NotImplementedError(f"The CAD, the drawings and the build's steps have no D-box with a thicker sheet inboard ({sv.dbox_sheet_inboard=}) and no halves apart at the trailing edge ({sv.te_joined=})")
    glass_end(params)


def glass_end(params: dict) -> int | None:
    """The number of the rib at which the D-box's glass ends (0, the root: there is none), or None if the design has none. ValueError where params["dbox_skin_end"] is between two ribs:
    a solve that leaves it free is a guide; hold it at k over the number of bays, and solve again."""
    if not has_stronger_skin(params) or settings_of(params).dbox_glass is None:
        return None
    bays = max(2, int(round(params["span"] / 2 / float(params["rib_spacing"]))) + 1) - 1  # As `cad.builtup.rib_stations`
    end = float(params.get("dbox_skin_end", 1.0))
    k = int(round(min(max(end, 0.0), 1.0) * bays))
    if abs(k / bays - end) * params["span"] / 2 > 1e-3:
        raise ValueError(f"The D-box's glass is to end at a rib: dbox_skin_end {end:.4f} is {abs(k / bays - end) * params['span'] / 2 * 1e3:.0f} mm from the nearest, {k}/{bays} = {k / bays:.4f}")
    return k


def variables_of(params: dict) -> dict:
    """The construction's continuous design variables, from params (a list, as a saved design's, as an array); the caps'
    layers at the stations from where they end, if the design says so (params["cap_ends"], `cap_layers_of_ends`)."""
    if "cap_ends" in params:
        params = {**params, "cap_layers": cap_layers_of_ends(params["cap_ends"], geo.wing_stations(params))}
    skin = {}
    if has_stronger_skin(params):
        eta = onp.asarray(geo.wing_stations(params), dtype=float)
        skin = dict(skin_share=_covered(params.get("dbox_skin_end", 1.0), eta)[0] / _covered(1.0, eta)[0])
    return skin | {k: onp.asarray(params[k], dtype=float) if isinstance(params[k], (list, tuple)) else params[k] for k in VARIABLES}


def wing_structure(params: dict) -> dict:
    """
    The right half of the wing at its stations (`geometry.wing_stations`), built as params["wing_construction"]
    says: the dict that `feather.structure`'s loads and deformation take (as `structure.wing` returns it), its
    parts named "wing_..." for `feather.mass`, with the construction's `section` under 'section' and its
    `Settings` under 'settings'.
    """
    sv = settings_of(params)
    eta = geo.wing_stations(params)
    chord = geo.wing_chords(params)
    half_span = params["span"] / 2
    # The spanwise members' lengths per unit span: the spar on the planform's straight line, swept by wing_sweep; the
    # leading and trailing edges at slopes that the chord's taper adds to it, per station (the mean of the panels' on
    # either side). Each member weighs its own length; the spar's bending moment is about its own axis
    # (`structure.bending_moment`)
    tan_sweep = np.tand(params.get("wing_sweep", 0.0))
    f_line = geo.wing_line_x_over_c(params)
    dy = onp.diff(onp.asarray(eta, dtype=float)) * half_span
    slope = (chord[1:] - chord[:-1]) / dy
    taper = np.concatenate([slope[:1], (slope[1:] + slope[:-1]) / 2, slope[-1:]])
    factors = dict(
        spar=(1 + tan_sweep**2) ** 0.5,
        leading_edge=(1 + (tan_sweep - f_line * taper) ** 2) ** 0.5,
        trailing_edge=(1 + (tan_sweep + (1 - f_line) * taper) ** 2) ** 0.5,
    )
    sec = section(geo.wing_airfoil_at(params, eta), chord, sv, variables_of(params), params["spar_x_over_c"], factors,
                  trailing_edge_x=geo.wing_leading_edge_x(params, chord, eta) + chord)
    return dict(
        eta=eta,
        y=eta * half_span,
        half_span=half_span,
        chord=chord,
        twists=geo.wing_twists(params),
        wing_sweep=params.get("wing_sweep", 0.0),
        EI=sec["EI"],
        GJ=sec["GJ"],
        **(dict(shear_center_x_over_c=sec["cell"]["shear_center"]) if "cell" in sec else {}),
        parts={f"wing_{name}": part for name, part in sec["parts"].items()},
        spar_x_over_c=params["spar_x_over_c"],
        spar_length_factor=factors["spar"],
        section=sec,
        settings=sv,
    )


def wing_lower_side(params: dict, eta: float, x_over_c, x_aft=None):
    """
    (z, corners): the wing's lower side as it is built at the fraction `eta` of the half-span, z over the chord at `x_over_c`: the
    airfoil's, and behind the spar of an open bottom the ribs' (`rib_edge`, `x_aft` its), with the places where that changes: where it
    leaves the airfoil's, where its bend ends, and the trailing-edge strip's front.
    """
    airfoil = geo.wing_airfoil_at(params, float(eta))
    if params["wing_construction"] not in ("A", "H"):
        return airfoil.lower_coordinates(x_over_c)[:, 1], onp.zeros(0)
    sv, chord = settings_of(params), float(onp.ravel(geo.wing_chords(params, eta))[0])
    x_aft = params["spar_x_over_c"] + hw.cap_stocks[sv.cap_stock]["width"] / 2 / chord if x_aft is None else x_aft
    return (rib_edge(airfoil, x_over_c, chord, sv, variables_of(params), params["spar_x_over_c"], x_aft),
            onp.array([x_aft, x_aft + hw.rib_edge_bend / chord, 1 - hw.cap_stocks[sv.te_strip]["width"] / chord]))


def root_over_boom(params: dict) -> tuple:
    """
    How high the wing's root stands over what runs under it [m], in the plane of symmetry, at its built-in angle: (its lower side behind the pylon over the tops of the pushrods' guides, at
    places from there to the trailing-edge strip's front, where a nose-up root is lowest; its lower side at the mount's front screw over the sleeve). `design` asks `hardware.wing_tail_room` and
    `hardware.wing_front_seat` of them.
    """
    chord, f, airfoil = params["wing_chords"][0], params["spar_x_over_c"], geo.wing_airfoil_at(params, 0.0)
    sv, t = settings_of(params), params["wing_twists"][0]
    first, last = f + hw.wing_pylon_tail / chord, 1 - hw.cap_stocks[sv.te_strip]["width"] / chord
    aft = first + (last - first) * onp.linspace(0, 1, 5)
    front = np.array([hw.wing_mount_front_screw])

    def over_axis(x, z):  # The boom's, turned about the spar, and where the halves meet
        return (z * np.cosd(t) - (x - f) * np.sind(t)) * chord / np.cosd(params["wing_dihedral"]) - geo.boom_z(params)

    lower = rib_edge(airfoil, aft, chord, sv, variables_of(params), f) if sv.construction in ("A", "H") else airfoil.lower_coordinates(aft)[:, 1]
    boom = geo.boom_diameters(params, (geo.wing_mount_front * chord - params["x_nose"]) / (params["x_tail"] - params["x_nose"]))[0] / 2
    return over_axis(aft, lower) - boom - hw.pushrod_guide_height, over_axis(front, airfoil.lower_coordinates(front)[:, 1])[0] - boom - geo.pod_fit_clearance - hw.pod_slot_wall


def rib_drag_area(params: dict, speed) -> tuple:
    """
    The drag areas [m^2] under an open bottom (A, H; zero otherwise), both halves, at `speed` [m/s]: of the rib tails'
    exposed faces, and of the step behind the spar (`rib_drag_coefficients` on each station's chord, along the span).
    """
    sv = settings_of(params)
    if sv.construction not in ("A", "H"):
        return 0.0, 0.0
    eta = geo.wing_stations(params)
    chord = geo.wing_chords(params)
    parts = rib_drag_coefficients(geo.wing_airfoil_at(params, eta), chord, speed, sv, variables_of(params), params["spar_x_over_c"])
    return tuple(_span_integral(cd * chord, eta, params["span"] / 2) for cd in parts)  # Both halves

