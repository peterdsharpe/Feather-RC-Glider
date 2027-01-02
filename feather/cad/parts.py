"""
The parts of Feather's CAD package (`make_cad.py`), as every module of `feather.cad` returns them: what the solid
model, the cut files, the drawing package, the bill of materials and the mass check each need from a part.

Three kinds:

- `FlatPart`: cut from sheet (balsa, Mylar, glass or carbon cloth, template stock) on the Cricut or by hand: its
  outline in its own plane, its thickness, its grain, and where it sits in the wing.
- `StockPart`: a length of stock (a carbon strip or rod, a balsa strip, a tube): its cross-section and the path it
  follows.
- `SolidPart`: anything else, as a CadQuery shape (printed parts, foam cores, bought parts, tip blocks).

Units: millimeters for every length and shape, kg/m^3 for densities, kg for masses. Frames:

- the wing half's frame (`feather.cad.wing`): x aft along the root chord, y outboard along the surface before the
  dihedral, z up, origin at the root leading edge;
- the airplane's frame: `feather.geometry`'s axes (x aft, y right, z up, origin at the wing root leading edge);
- a flat part's own plane (u, v), which `placement` (a 4 x 4 transform, mm) takes to the frame named by `frame`.

Each part says which frame its shape or placement is in (`frame`: "wing_half", "airplane", or "own" for a part
not placed). `feather.cad.package` mirrors wing-half parts to the left half and turns both by the dihedral.
"""

from dataclasses import dataclass, field, replace

import numpy as np

MM = 1e3  # Millimeters per meter


def _polygon_area(points: np.ndarray) -> float:
    """The signed area [mm^2] of a closed polygon (counterclockwise positive), by the shoelace formula."""
    x, y = np.asarray(points, dtype=float).T
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


@dataclass
class FlatPart:
    """A part cut from sheet: its outline in its own plane (u, v) [mm]."""

    name: str  # Unique within a design, e.g. "rib_07_nose"
    group: str  # What it is, for the BOM and the mass check: "rib", "riblet", "web", "dbox", "film", "skin", ...
    material: str  # "balsa", "mylar", "glass", "carbon_tissue", "template", ...
    thickness: float  # [mm]
    density: float  # [kg/m^3]
    outline: np.ndarray  # (N, 2) closed polygon, counterclockwise [mm]; the first point not repeated
    holes: list = field(default_factory=list)  # Each (M, 2), clockwise [mm]
    grain: tuple | None = (1.0, 0.0)  # Unit vector of the grain or the fibres in (u, v); None if isotropic
    quantity: int = 1  # Identical copies (both halves count: a part of the right half has a mirror twin)
    mirrored_twin: bool = True  # Whether the left half has a mirror image of it (False for a part on the center)
    marks: list = field(default_factory=list)  # Polylines (K, 2) [mm] to score or draw: spar line, stations
    label: str = ""  # Text to draw on it (its name, station, grain arrow's caption)
    placement: np.ndarray | None = None  # 4 x 4 [mm]: (u, v, 0) to `frame`; the sheet's back face at w = 0
    frame: str = "wing_half"
    # A sheet formed to a curved surface in the wing (a D-box sheet, a film): its 3-D sections in `frame` [mm], a list
    # of (M, 3) rows across it, with `placement` None, or, of a sheet that is cut flat and
    # sanded to a shape (a V-tail panel), the flat sheet's; `feather.cad.builtup.formed_shape` makes its shape
    formed: list | None = None
    cut_by: object = None  # A CadQuery Shape in `frame` that takes a bite out of it once it is in place (a screw's head, an outline to trim to)
    mean_thickness: float | None = None  # [mm] Of a sheet that is sanded to a taper over its face, as `formed` has it, or trimmed once it is on: what it weighs in the end, spread over `outline`
    # Of a part whose edges are sanded to a slant (the root rib's): how far its lower face's outline (w = 0) lies off `outline`, its upper face's [mm]
    slant: tuple | None = None

    def as_cut(self) -> "FlatPart":
        """The part as its sheet is cut, square, before its edges are sanded to their `slant`: room for both faces' outlines."""
        if self.slant is None:
            return self
        from feather.cad import builtup  # Here, as it imports this module

        upper = np.asarray(self.outline, dtype=float)
        both = builtup._bool("fuse", builtup._face(upper), builtup._face(upper + self.slant))
        return replace(self, outline=builtup._outlines(both)[0], slant=None)

    def area(self) -> float:
        """[mm^2], the outline less its holes."""
        return abs(_polygon_area(self.outline)) - sum(abs(_polygon_area(h)) for h in self.holes)

    def mass(self) -> float:
        """[kg] of one copy."""
        return self.area() * (self.mean_thickness or self.thickness) * 1e-9 * self.density


@dataclass
class StockPart:
    """A length of stock along a path [mm]."""

    name: str
    group: str  # "spar_cap", "le_strip", "te_strip", "rib_cap", "boom", ...
    material: str
    stock: str  # As sold, e.g. "strip 0.3 x 3 mm", "rod 0.5 mm", "1/16 in sq balsa"
    section: tuple  # (width, height) [mm] of a rectangle, or (diameter,) of a round
    density: float  # [kg/m^3]
    path: np.ndarray  # (N, 3) polyline in `frame` [mm]: where the section's center runs
    up: np.ndarray | None = None  # (N, 3) unit vectors of the section's height direction along the path
    heights: np.ndarray | None = None  # (N,) the section's height along the path, of a strip sanded to a taper [mm]
    ends: np.ndarray | None = None  # (2, 3) of a flat strip: the normals of the planes its ends are cut to (None: square)
    cut_by: object = None  # As `FlatPart`'s
    quantity: int = 1
    mirrored_twin: bool = True
    frame: str = "wing_half"
    label: str = ""

    def length(self) -> float:
        """[mm] along the path."""
        return float(np.sum(np.linalg.norm(np.diff(np.asarray(self.path, dtype=float), axis=0), axis=1)))

    def section_area(self) -> float:
        """[mm^2]"""
        return float(np.pi * self.section[0] ** 2 / 4) if len(self.section) == 1 else float(self.section[0] * self.section[1])

    def mass(self) -> float:
        """[kg] of one copy, as sanded."""
        volume = self.length() * self.section_area()
        if self.heights is not None:
            steps = np.linalg.norm(np.diff(np.asarray(self.path, dtype=float), axis=0), axis=1)
            volume = self.section[0] * float(np.sum(steps * (self.heights[:-1] + self.heights[1:]) / 2))
        return volume * 1e-9 * self.density


@dataclass
class SolidPart:
    """Any other part, as a CadQuery shape [mm] in `frame`."""

    name: str
    group: str  # "core", "printed", "bought", "tip_block", ...
    material: str
    density: float  # [kg/m^3]; 0 for a bought part whose mass is `mass_override`
    shape: object  # A cadquery Shape or Workplane
    quantity: int = 1
    mirrored_twin: bool = True
    frame: str = "wing_half"
    printed: bool = False  # Made on the 3D printer: written as STL, in `print_placement`
    print_placement: np.ndarray | None = None  # 4 x 4 [mm]: from `frame` to the printer's bed (z up, on z = 0)
    mass_override: float | None = None  # [kg], for bought parts and parts printed at partial infill
    label: str = ""

    def volume(self) -> float:
        """[mm^3]"""
        shape = self.shape.val() if hasattr(self.shape, "val") else self.shape
        return float(shape.Volume())

    def mass(self) -> float:
        """[kg] of one copy."""
        return self.mass_override if self.mass_override is not None else self.volume() * 1e-9 * self.density
