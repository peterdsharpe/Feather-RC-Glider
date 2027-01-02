"""
Feather's drawing package: one multi-sheet PDF (and a PNG per sheet) of a design, generated from its params and
from the parts of the CAD package (`feather.cad.parts` types, mm), to review and to build from.

Sheets, in order (a construction without a part skips its sheet; long lists run on to more sheets):
     1  General arrangement (`feather.drawing`'s sheet, letter portrait)
     2  Wing half plan: LE, TE, spar, ribs, panel breaks, cap layer ends, web and D-box joints; the rib table
     3  Ribs at 1:1 (A, A', H)
     4  Sections at the root, mid-span and tip, with details at a larger scale
     5  Spar schedule: cap layers, their ends and stagger; web pieces
     6  Foam panels and blocks (H, B', B)
     7  V-tail panel at 1:1
     8  Pod at 1:1: motor, brick, battery on its shelf, the CG
     9  Details to work from: the wing's mount, the root joint, the tail adapter and the linkage
    10  Tooling: the building board plan, a section through the jig, the jig parts (A, A', H), the joining jig
    11  Bill of materials (`feather.cad.bom`)
    12  Mass and CG: CAD against the mass model, group by group
    13  Notes: materials, adhesives, build sequence (`feather.drawings.sequence`), the judged numbers to check
    14  Repairs: what breaks, at what load, and what to do (`feather.repairs`; A, A')

Every sheet has a title block (design, construction, sheet n of N, scale, units mm, date, the params file and
the git commit). Sizes: letter landscape, letter portrait (the general arrangement) or tabloid landscape (11 x 17
in) where a 1:1 or 2:1 view needs it; each sheet's block says which.

The parts' sources: `package_parts(params)` takes them from the CAD lanes' modules (feather.cad.builtup, cores,
hotwire, jig, pod, tail) where they exist, and otherwise from `feather.drawings.standin`; `section_layers` the
same. Run:
    python -m feather.drawings <design.json> [out_dir]
"""

import datetime
import importlib
import os
import re
import subprocess
import sys
import textwrap
from fractions import Fraction
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

from feather import constructions as con  # noqa: E402
from feather import design as d  # noqa: E402
from feather import drawing  # noqa: E402
from feather import geometry as geo  # noqa: E402
from feather import hardware as hw  # noqa: E402
from feather import repairs  # noqa: E402
from feather.cad import bom  # noqa: E402
from feather.cad import nesting  # noqa: E402
from feather.cad import wing  # noqa: E402
from feather.cad.parts import FlatPart, SolidPart, StockPart  # noqa: E402
from feather.drawings import sequence, standin  # noqa: E402

MM = 1e3
IN = 25.4  # mm per inch
LETTER = (11.0, 8.5)  # Landscape [in]
PORTRAIT = (8.5, 11.0)
TABLOID = (17.0, 11.0)
PAGE_NAMES = {LETTER: "letter landscape", PORTRAIT: "letter portrait", TABLOID: "tabloid landscape (11 x 17 in)"}
BORDER = 0.3  # [in]
EDGE = 0.5  # Content's margin [in]
BLOCK = (3.7, 1.15)  # Title block [in]
REPOSITORY = "github.com/peterdsharpe/Feather-RC-Glider"  # On each sheet: where its design and code are
LINE, CHAR, FONT = drawing.LINE, drawing.CHAR, drawing.FONT_SIZE
DIM, THIN, OUTLINE = drawing.DIM, drawing.THIN, drawing.OUTLINE
REDUCE = [1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10, 15, 20]  # Drafting scales 1:n
ENLARGE = [10, 8, 5, 4, 3, 2, 1]  # n:1
GAP = 8.0  # Between drawn parts at 1:1 [mm] (layout)
COLORS = dict(rib="#e8c98f", riblet="#d9b46a", web="#c9a26b", dbox="#f0dca8", le_strip="#b8894a", spar_cap="#333333",
              rib_cap="#555555", te_strip="#444444", brace="#cdd3da", printed="#e8c0a0", film="#4a90d9", core="#c8e6c9", skin="#8fbc8f", template="#dddddd")
CONSTRUCTION = drawing.WING_2026
PLAIN = dict(dbox="D-box sheets", le_strip="leading-edge strip", printed="screw block", spar_cap="spar caps", brace="dihedral brace", rib="ribs", rib_cap="rib caps", riblet="riblets",
             film="film", te_strip="trailing-edge strip", web="spar web", glue="growth: glue, joints, small parts", core="foam core", skin="skin")  # The parts' groups in words
RIBBED, FOAM = ("A", "A'", "H"), ("H", "B'", "B")
POD_REACH = 30.0  # [mm] Ahead of the motor's face, the pod sheet draws (the spinner; layout)


##### Judged numbers in the code

# The modules whose judged numbers `judged_constants` lists (the notes: those of `TO_CHECK`), and the constructions that use each (None:
# every one). feather.cad.molds is not in the package.
JUDGED_MODULES = dict(constructions=None, hardware=None, structure=None, **{f"cad.{m}": None for m in ("parts", "wing", "builtup", "jig", "nesting", "bom", "wing_mount",
                                                                     "assembly", "pod", "tail", "package")},
                      **{"cad.cores": FOAM, "cad.hotwire": FOAM, "drawings": None, "drawings.sequence": None, "drawings.standin": None})
JUDGED_USE = {  # (module, name or its prefix): the constructions that use a judged number of a module every one uses
    ("constructions", "Settings.riblet_depth"): ("A", "A'"), ("constructions", "Settings.le_strip_area"): ("A", "A'"),
    ("constructions", "Settings.rib_tab_height"): RIBBED,
    ("constructions", "TASK_MINUTES"): (),  # The page's hours show each task's
    ("hardware", "dbox_sealer_areal_density"): ("A", "A'"), ("hardware", "carbon_tissue"): ("B'",), ("hardware", "foam_shear_to_compressive"): FOAM, ("hardware", "mylar_"): RIBBED, ("cad.builtup", "TAB_"): RIBBED, ("cad.builtup", "RIB_CAP_SCARF"): RIBBED,
    ("cad.builtup", "FILM_GLUE_MARGIN"): RIBBED, ("cad.builtup", "DEPTH_MIN"): RIBBED,
    ("cad.jig", "CRADLE_FLOOR"): ("B'", "B"), ("cad.jig", "CRADLE_INFILL"): ("A", "A'"), ("cad.jig", "WEB_SQUARE"): ("A", "A'"),
    ("cad.jig", "FENCE_"): RIBBED, ("cad.jig", "POCKET_"): RIBBED, ("cad.jig", "JOIN_"): RIBBED, ("cad.jig", "V_ARM"): ("B'", "B"),
    ("cad.jig", "V_WIDTH"): ("B'", "B"), ("cad.jig", "TIP_STAND_"): ("B'", "B"), ("cad.jig", "RAIL_"): RIBBED, ("cad.jig", "REST_"): RIBBED, ("cad.jig", "LIP"): RIBBED,
    ("cad.jig", "GAUGE_"): RIBBED, ("cad.jig", "FIT"): RIBBED, ("cad.jig", "_TAB_LENGTH"): RIBBED,
    ("drawings", "STATION_TOL"): RIBBED,
}


JUDGED_WORDS = re.compile(r"judged|estimat|assumption|assumed|from memory", re.IGNORECASE)  # What marks a number that no source or test backs


def _source_judged(path) -> list[tuple[str, str, str]]:
    """(name, value, comment) of each assignment of a number in a module's source (with a numeric literal) whose own
    comments, the comment lines just above it, or the '###' heading of its block (with '(judged') have one of
    `JUDGED_WORDS`. Names in a class or function are dotted."""
    import ast
    import io
    import tokenize

    src = Path(path).read_text()
    lines = src.splitlines()
    comments = {}
    for tok in tokenize.generate_tokens(io.StringIO(src).readline):
        if tok.type == tokenize.COMMENT:
            comments[tok.start[0]] = tok.string.lstrip("#").strip()

    def above(n):
        """The comment lines just above line n, and the '###' heading of its block (no blank line between)."""
        own, k = [], n - 1
        while k >= 1 and lines[k - 1].strip().startswith("#"):
            own.insert(0, comments.get(k, ""))
            k -= 1
        head = None
        for j in range(n - 1, 0, -1):
            s = lines[j - 1].strip()
            if not s:
                break
            if s.startswith("###"):
                head = comments.get(j, "")
                break
        return own, head

    out = []

    def visit(node, prefix):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.ClassDef)):
                visit(child, prefix + child.name + ".")
                continue
            target = (child.targets[0] if isinstance(child, ast.Assign) and len(child.targets) == 1 else
                      child.target if isinstance(child, ast.AnnAssign) and child.value is not None else None)
            if not isinstance(target, ast.Name):
                if not isinstance(child, (ast.Assign, ast.AnnAssign)):
                    visit(child, prefix)
                continue
            numeric = any(isinstance(c, ast.Constant) and type(c.value) in (int, float) for c in ast.walk(child.value))
            if not numeric or (prefix and child.value.lineno != child.value.end_lineno):  # A long value in a function is no number
                continue
            mine = " ".join(comments[k] for k in range(child.lineno, child.value.end_lineno + 1) if k in comments)
            own, head = above(child.lineno)
            own = " ".join(own)
            of_mine, of_own = JUDGED_WORDS.search(mine), JUDGED_WORDS.search(own)
            if of_mine or of_own or (head is not None and "(judged" in head.lower()):
                note = mine if of_mine else "; ".join(s for s in (mine, own if of_own else head) if s)
                out.append((prefix + target.id, ast.unparse(child.value) if child.value.lineno != child.value.end_lineno
                            else ast.get_source_segment(src, child.value), note))

    visit(ast.parse(src), "")
    return out


def judged_constants(kind: str, standin_parts: bool = False) -> list[tuple[str, str, str, str]]:
    """(module, name, value as in the source, comment) of every judged number of the code that construction `kind`
    uses: `_source_judged` over JUDGED_MODULES, less what JUDGED_USE gives to other constructions."""
    root = Path(__file__).resolve().parents[1]
    out = []
    for mod, kinds in JUDGED_MODULES.items():
        if (kinds is not None and kind not in kinds) or (mod == "drawings.standin" and not standin_parts):
            continue
        rel = mod.replace(".", "/")
        path = root / (rel + "/__init__.py" if (root / rel).is_dir() else rel + ".py")
        if not path.exists():
            continue
        for name, value, note in _source_judged(path):
            rules = [(len(n), ks) for (m, n), ks in JUDGED_USE.items() if m == mod and name.startswith(n)]
            if rules and kind not in max(rules, key=lambda r: r[0])[1]:  # The longest matching name or prefix rules
                continue
            out.append((mod, name, value, note))
    return out


# The judged numbers that whoever builds or flies the airplane can measure or act on, for the notes; the others stay in the code. (module, name),
# what it is, its value as text (from the source's), why that, what to do about it
TO_CHECK = (
    ("hardware", "servo_stroke", "the servos' stroke, at the least", lambda v: f"{v * MM:g} mm, assumed", "not published; Spektrum's like it give 7 to 9", "measure it: the bench tests say how much the tail needs"),
    ("cad.pod", "yoke_bell_gap", "round the motor's bell and ahead of it, in the spinner", lambda v: f"{v[0]:g} and {v[1]:g} mm", "the bell's shape is not published", "turn the spinner on the shaft by hand before you glue it"),
    ("cad.pod", "motor_bolt_length", "the motor's bolts, under the head", lambda v: f"{v:g} mm", "a longer one can touch the windings", "measure the depth of the motor's holes"),
    ("cad.pod", "antenna", "the receiver's antenna", lambda v: f"{v['length']:g} mm", "a quarter wave at 2.4 GHz; not published", "measure it; never cut it"),
    ("cad.jig", "BED", "the printer's bed", lambda v: " x ".join(f"{q:g}" for q in v) + " mm", "a common size", "if yours is smaller, the jig must be split again"),
    ("cad.jig", "FIT", "a jig pocket wider than the rib's sheet", lambda v: f"{v:g} mm", "foamed plastic comes out differently on each printer", "print the fit coupon first"),
    ("cad.bom", "CARBON_LENGTH", "carbon strip and rod, as sold", lambda v: f"{v:g} mm", "the usual length", "if yours is shorter, count the pieces again"),
    ("cad.bom", "SPOILAGE", "stock bought beyond what the parts take", lambda v: f"{v:.0%}", "room for spoiled pieces", "buy more if it is your first balsa wing"),
    ("hardware", "brace_bond_strength", "slow epoxy on abraded carbon and aluminium, in shear", lambda v: f"{v / 1e6:g} MPa", "a third of a good epoxy's data sheet: a hand-made joint", "load the trial root joint before you build the wing"),
    ("cad.tail", "bond_strength", "epoxy on sanded carbon or glass, at the tail", lambda v: f"{v / 1e6:g} MPa", "set low", "proof-load the tail"),
    ("cad.wing_mount", "nylon_strength", "the wing's nylon screws, in tension", lambda v: f"{v / 1e6:g} MPa", "data sheets give 80 dry, 50 to 60 in moist air", "snug, no more; change a screw that has stretched"),
    ("cad.wing_mount", "tip_strike", "a landing on a wing's tip", lambda v: f"{v['speed']:g} m/s, stopped in {v['stop'] * MM:g} mm", "a load that the wing mount is checked for", "a much harder one breaks the front screw first: carry spares"),
    ("cad.wing_mount", "nose_strike", "a landing on the nose", lambda v: f"{v['speed']:g} m/s, stopped in {v['stop'] * MM:g} mm", "a load that the wing mount is checked for", "after a harder one look at the mount and its glue"),
    ("cad.wing_mount", "handling_force", "a push on a wing's tip, fore or aft ONLY", lambda v: f"{v:g} N ({v / hw.g * 1e3:.0f} g)", "a load that the wing mount is checked for", "up or down is another matter: next row"),
    ("cad.jig", "TWIST", "a rib's angle off the plan's", lambda v: f"{v[0]:g} deg; {v[1]:g} at the most", "1 to 2 deg of twist from the build was ruled out", "each rib's gauge (rib table): the light under it"),
    ("drawings.sequence", "CG_TOLERANCE", "the CG, either way", lambda v: f"{v:g} mm", "about 0.5% of the mean chord of static margin", "slide the wing until it balances there"),
    ("cad.pod", "velcro", "the battery's two patches of hook and loop", lambda v: " and ".join(f"{b - a:.1f}" for a, b in v["patches"]) + f" x {v['width']:g} mm", "a maker's figures for its strength; its height under the cell is a guess", "measure it engaged; shake it: the battery may not move"),
    ("cad.pod", "plug", "the battery's two plugs, joined", lambda v: " x ".join(f"{q:g}" for q in v["size"]) + " mm", "each from its seller's page; how deep they join is a guess", "they must lie in the scoop, clear of the hatch"),
    ("cad.tail", "LAYUP_PRESSURE", "on the tail's skins while they cure", lambda v: f"{round(v / hw.g / 10, -1):.0f} g on each cm^2", "a guess", "weigh the books; try it on an offcut"),
    ("cad.tail", "hinge_gap", "between tail and ruddervator", lambda v: f"{v:g} mm", "the tape bridges it", "the ruddervator must fall freely"),
    ("hardware", "hole_play", "a hole wider than the wire in it", lambda v: f"{v * MM:g} mm", "the tail's free play comes from it", "drill to the wire; no shake"),
    ("cad.tail", "trim_step", "a click of trim moves the rod", lambda v: f"{v:g} mm", "0.5% of the servos' stroke", "watch a ruddervator over 10 clicks"),
    ("cad.tail", "adjuster_range", "what the front wire's V gives", lambda v: f"{v:g} mm either way", "a guess", "try it on a spare wire first"),
)


def to_check_rows(kind: str, standin_parts: bool = False) -> list[list[str]]:
    """[what, value, why, what to do] of each number of TO_CHECK that construction `kind` uses, its value from `judged_constants`."""
    values = {(mod, name): value for mod, name, value, _ in judged_constants(kind, standin_parts)}
    return [[what, text(eval(values[mod, name], {"dict": dict})), why, do]  # (The source's own literals)
            for mod, name, what, text, why, do in TO_CHECK if (mod, name) in values]


##### Sources of the parts

def _lane(name):
    try:
        return importlib.import_module(f"feather.cad.{name}")
    except ImportError:
        return None


def package_parts(params: dict) -> tuple[list, bool]:
    """Every part of the design from the CAD lanes' modules, and whether any came from the stand-ins."""
    out, stand = [], False
    builtup, cores, hotwire, jig, pod, tail = (_lane(n) for n in ("builtup", "cores", "hotwire", "jig", "pod", "tail"))
    wing_parts = []
    if builtup is not None and hasattr(builtup, "parts"):
        wing_parts += builtup.parts(params)
    if cores is not None and hasattr(cores, "parts") and params["wing_construction"] in FOAM:
        wing_parts += cores.parts(params)
    if hotwire is not None and hasattr(hotwire, "templates") and params["wing_construction"] in FOAM:
        wing_parts += hotwire.templates(params)
    if not wing_parts:
        wing_parts = [p for p in standin.parts(params) if p.frame == "wing_half"]
        stand = True
    out += wing_parts
    if jig is not None and hasattr(jig, "parts"):
        out += jig.parts(params)
    fuselage = [m.parts(params) for m in (pod, tail) if m is not None and hasattr(m, "parts")]
    if fuselage:
        out += [p for ps in fuselage for p in ps]
    else:
        out += [p for p in standin.parts(params) if p.frame == "airplane"]
        stand = True
    return out, stand


def section_layers(params: dict, y: float) -> list:
    """(group, material, polygon (x, z) [mm]) at span y [mm]: builtup's and cores' if they exist, else stand-ins. Not the
    foam's empty slot, which the caps and the web fill."""
    mods = [m for m in (_lane("builtup"), _lane("cores")) if m is not None and hasattr(m, "section_layers")]
    if not mods:
        return standin.section_layers(params, y)
    return [layer for m in mods for layer in m.section_layers(params, y) if layer[1] != "empty"]


##### Pages

class Page(drawing.Sheet):
    """One sheet: drawing.Sheet's primitives on a page of `size` [in], with a border and a title block."""

    def __init__(self, title: str, size=LETTER, scale: str = "as noted", sheet: drawing.Sheet | None = None):
        if sheet is None:
            super().__init__(size)
        else:  # A sheet drawn already (the general arrangement)
            self.__dict__.update(sheet.__dict__)
        self.title, self.size, self.scale = title, size, scale
        self.ax.add_patch(mpatches.Rectangle((BORDER, BORDER), size[0] - 2 * BORDER, size[1] - 2 * BORDER,
                                             fc="none", ec="k", lw=OUTLINE))
        self.notes_y = None

    @property
    def top(self):
        return self.size[1] - EDGE

    @property
    def bottom(self):
        """Lowest y [in] that content may use (above the title block's band)."""
        return BORDER + BLOCK[1] + 0.15

    @property
    def width(self):
        return self.size[0] - 2 * EDGE

    def heading(self, s, sub=""):
        self.text((EDGE, self.top - 0.1), s, size=12, weight="bold")
        if sub:
            self.text((EDGE, self.top - 0.32), sub)

    def title_block(self, n, total, meta, left=False):
        w, h = (2.95, BLOCK[1]) if left else BLOCK  # The general arrangement's notes start 3.35 in from the left
        x0 = BORDER if left else self.size[0] - BORDER - w
        y0 = BORDER
        self.ax.add_patch(mpatches.Rectangle((x0, y0), w, h, fc="w", ec="k", lw=OUTLINE, zorder=8))
        for k in (1, 2):
            self.line([[x0, y0 + h - (0.25 + (k - 1) * 0.2)], [x0 + w, y0 + h - (0.25 + (k - 1) * 0.2)]], lw=THIN, zorder=9)
        x = x0 + 0.06
        name, sheet = meta["name"], f"sheet {n} of {total}"
        self.text((x, y0 + h - 0.17), name, size=min(10.0, (w - 0.12) / (len(name) * 0.6 / 72)), weight="bold", zorder=9)
        self.text((x0 + w - 0.06, y0 + h - 0.39), sheet, size=7, ha="right", zorder=9)
        room = w - 0.2 - (len(sheet) * 7) * 0.6 / 72  # For the title beside it
        self.text((x, y0 + h - 0.39), self.title, size=min(8, room / (len(self.title) * 0.6 / 72)), weight="bold", zorder=9)
        rows = [
            _fit(f"Design file {meta['design']}", int((w - 0.12) / CHAR)),
            f"Scale {self.scale}; {PAGE_NAMES[tuple(self.size)]}",
            f"Units mm.  {meta['date']}",
            REPOSITORY,
            f"at git {meta['commit']}",
        ]
        for i, r in enumerate(rows):
            self.text((x, y0 + h - 0.58 - i * LINE * 0.95), r, size=FONT - 0.5, zorder=9)
        if meta.get("standin") and self.title != "General arrangement":
            self.text((x0 + w, y0 + h + 0.06), "STAND-IN PARTS: NOT FOR BUILDING", ha="right", color="r", weight="bold")


def _fit(s, n):
    return s if len(s) <= n else "..." + s[-(n - 3):]


def git_commit(repo: Path = Path(__file__).resolve().parents[2]) -> str:
    """The commit that the code is at, "-dirty" if changed since. A copy without .git (on a cluster) has it from FEATHER_GIT."""
    if "FEATHER_GIT" in os.environ:
        return os.environ["FEATHER_GIT"]
    try:
        sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=repo, capture_output=True, text=True,
                             check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=repo,
                               capture_output=True, text=True).stdout.strip()
        return sha + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _columns(rows, widths) -> list[list[str]]:
    """The rows of a table as lines of text, each cell set left in its column and wrapped at its width [characters]."""
    out = []
    for row in rows:
        cells = [textwrap.wrap(str(c), w) or [""] for c, w in zip(row, widths)]
        out.append(["  ".join((c[k] if k < len(c) else "").ljust(w) for c, w in zip(cells, widths)).rstrip() for k in range(max(map(len, cells)))])
    return out


def _table(page, xy, header, rows, title=None, words=()):
    """A monospaced table, columns padded to their widest entry (numbers set right; the columns `words`, by index, left);
    returns its bottom y [in]."""
    cols = list(zip(*([header] + rows))) if rows else [[h] for h in header]
    widths = [max(len(str(c)) for c in col) for col in cols]
    x, y = xy
    if title:
        page.text((x, y), title, weight="bold")
        y -= LINE
    fmt = lambda r: "  ".join(str(c).ljust(w) if k in words else str(c).rjust(w) for k, (c, w) in enumerate(zip(r, widths)))  # noqa: E731
    page.text((x, y), fmt(header), weight="bold")
    y -= LINE
    if rows:
        page.text((x, y), "\n".join(fmt(r) for r in rows))
    return y - LINE * len(rows)


def _table_width(header, rows):
    cols = list(zip(*([header] + rows)))
    return (sum(max(len(str(c)) for c in col) for col in cols) + 2 * (len(header) - 1)) * CHAR


def _paginate(rows, per_page):
    return [rows[i:i + per_page] for i in range(0, max(len(rows), 1), per_page)]


def _choose(extent_mm, room_in, scales=REDUCE):
    """The largest scale 1:n (n in `scales`) at which `extent_mm` (w, h) fits `room_in` (w, h): (n, in/mm)."""
    for n in scales:
        s = 1 / (IN * n)
        if extent_mm[0] * s <= room_in[0] and extent_mm[1] * s <= room_in[1]:
            return n, s
    return scales[-1], 1 / (IN * scales[-1])


def _enlarge(extent_mm, room_in):
    """The largest scale n:1 (n in ENLARGE) at which `extent_mm` fits `room_in`: (n, in/mm); 1:1 at least."""
    for n in ENLARGE:
        s = n / IN
        if extent_mm[0] * s <= room_in[0] and extent_mm[1] * s <= room_in[1]:
            return n, s
    return _choose(extent_mm, room_in)[0], _choose(extent_mm, room_in)[1]


def _scale_text(n, enlarge=False):
    return f"{n:g}:1" if enlarge and n != 1 else f"1:{n:g}"


##### Geometry of the parts

def to_frame(part: FlatPart, uv) -> np.ndarray:
    """(N, 3) points of a flat part's (u, v) in its frame [mm] (by its placement; (u, 0, v) if it has none)."""
    uv = np.asarray(uv, dtype=float)
    if part.placement is None:
        return np.stack([uv[:, 0], 0 * uv[:, 0], uv[:, 1]], axis=1)
    h = np.concatenate([uv, np.zeros((len(uv), 1)), np.ones((len(uv), 1))], axis=1) @ np.asarray(part.placement).T
    return h[:, :3]


def _of(parts, *groups, kind=None):
    return [p for p in parts if p.group in groups and (kind is None or isinstance(p, kind))]


STATION_TOL = 3.0  # [mm]: rib pieces closer than this in y are one station (judged: under the 10 mm least spacing)


def rib_xz(part: FlatPart, uv) -> np.ndarray:
    """
    A rib's points as drawn [mm]: its true shape, x along the chord and z up its plane, in the wing half's frame where
    the plane is the frame's (x, z) at the rib's y. A rib whose u runs along x and v up (canted or not: the root rib is
    canted by the dihedral) is drawn from (u, v) about its placement's origin, true shape; any other is projected on (x, z).
    """
    uv = np.asarray(uv, dtype=float)
    P = None if part.placement is None else np.asarray(part.placement, dtype=float)
    if P is not None and abs(P[0, 0]) > 0.99 and P[2, 1] > 0.9:
        z = P[2, 3] + (0 if part.slant is None else part.thickness * np.cross(P[:3, 0], P[:3, 1])[2])  # Of the face that the outline is on
        return np.stack([P[0, 3] + P[0, 0] * uv[:, 0], z + uv[:, 1]], axis=1)
    return to_frame(part, uv)[:, [0, 2]]


def rib_stations_of(parts) -> list[tuple[float, list]]:
    """The rib parts grouped by station (pieces within STATION_TOL in y): [(y [mm], [parts])], root to tip."""
    ribs = sorted(((float(np.mean(to_frame(p, p.outline)[:, 1])), p) for p in _of(parts, "rib", kind=FlatPart)),
                  key=lambda t: t[0])
    out = []
    for y, p in ribs:
        if out and y - out[-1][2] < STATION_TOL:
            out[-1][1].append(p)
            out[-1][2] = y
        else:
            out.append([y, [p], y])
    return [(round(y, 1), pieces) for y, pieces, _ in out]


def _snap_stations(params, stations):
    """The stations' y to the rib rule's (builtup.rib_stations, else the stand-ins'), where within STATION_TOL: a
    canted root rib's mean y is off its station."""
    mod = _lane("builtup")
    rule = np.asarray(mod.rib_stations(params) if mod is not None and hasattr(mod, "rib_stations")
                      else standin.rib_stations(params), dtype=float)
    out = []
    for y, pieces in stations:
        k = int(np.argmin(np.abs(rule - y)))
        out.append((round(float(rule[k]), 1) if abs(rule[k] - y) < STATION_TOL else y, pieces))
    return out


def _tabs(points_xz, tol=0.05):
    """The jig tabs of a rib piece in (x, z) [mm]: [(x_center, width)] of the runs of edges on its lowest z."""
    z0 = points_xz[:, 1].min()
    on = points_xz[:, 1] < z0 + tol
    n = len(points_xz)
    out = []
    for i in range(n):
        j = (i + 1) % n
        if on[i] and on[j]:
            a, b = sorted((points_xz[i, 0], points_xz[j, 0]))
            if b - a > 0.2:
                out.append(((a + b) / 2, b - a))
    return out, z0


def rib_rows(params, parts) -> list[dict]:
    """Each rib station: number, y, chord, twist, the board's z, the tabs' heights [mm]."""
    b2 = params["span"] / 2 * MM
    rows = []
    for i, (y, pieces) in enumerate(_snap_stations(params, rib_stations_of(parts))):
        xs, zu, zl = wing.section(params, min(y / b2, 1.0))
        tabs = []
        feet = [_tabs(rib_xz(p, p.outline)) for p in pieces]
        zb = min(z0 for _, z0 in feet)
        for t, z0 in feet:
            tabs += t if z0 < zb + 0.05 else []  # The pieces that stand on the board (a nose lies on the D-box's sheet)
        heights = [float(np.interp(x, xs, zl) - zb) for x, _ in sorted(tabs)]
        rows.append(dict(n=i, y=y, chord=float(wing.chord(params, min(y / b2, 1.0))), twist=float(wing.twist(params, min(y / b2, 1.0))),
                         x_le=float(xs[0]), tabs=sorted(tabs), tab_heights=heights, board_z=zb, pieces=pieces))
    return rows


def _mid_plane_y(part: FlatPart) -> float:
    """y [mm] of a flat part's mid-plane: its placement's back face (w = 0) moved half its thickness along w."""
    P = np.asarray(part.placement, float)
    return float(P[1, 3] + np.cross(P[:3, 0], P[:3, 1])[1] * part.thickness / 2)


def riblet_rows(parts) -> list[dict]:
    """Each riblet (FlatPart of group 'riblet'), root to tip: name, y of its mid-plane, its x from and to (wing half
    frame), length along x and greatest height [mm], and the part."""
    rows = []
    for p in _of(parts, "riblet", kind=FlatPart):
        if p.placement is None:
            continue
        xz = rib_xz(p, p.outline)
        rows.append(dict(name=p.name, y=_mid_plane_y(p), x0=float(xz[:, 0].min()), x1=float(xz[:, 0].max()),
                         height=float(np.ptp(xz[:, 1])), part=p))
    return sorted(rows, key=lambda r: r["y"])


def _table_sheets(pages, page, y_top, note, header, rows, cont_title):
    """`rows` in as many columns as fit the page's width from `y_top` down, then on more sheets titled `cont_title`:
    each sheet's tables under `note`. Returns the last page and the y [in] under its tables."""
    w = _table_width(header, rows) + 0.3
    ncol = max(1, int(page.width // w))
    note = textwrap.wrap(note, int(page.width / CHAR * FONT / (FONT - 0.5)))
    head = (len(note) + 0.5) * LINE
    per = max(1, int((y_top - head - page.bottom - LINE) / LINE))
    if len(rows) <= per * ncol:  # One sheet: balance the columns
        per = -(-len(rows) // ncol)
    else:  # The first sheet's columns as deep as fit; the next sheets' deeper
        first = rows[:per * ncol]
        per_next = max(1, int((page.top - 0.5 - head - page.bottom - LINE) / LINE))
        chunks = _paginate(first, per) + _paginate(rows[per * ncol:], per_next)
    chunks = _paginate(rows, per) if len(rows) <= per * ncol else chunks
    bottom = y_top
    for k in range(0, len(chunks), ncol):
        if k:
            page = Page(cont_title, LETTER, "none")
            page.heading(cont_title)
            pages.append(page)
            y_top = page.top - 0.5
        page.text((EDGE, y_top), "\n".join(note), size=FONT - 0.5)
        for c, chunk in enumerate(chunks[k:k + ncol]):
            bottom = min(bottom, _table(page, (EDGE + c * w, y_top - head), header, chunk))
    return page, bottom


def _stock_ends(p: StockPart):
    y = np.asarray(p.path)[:, 1]
    return float(y.min()), float(y.max())


def _flat_span(p: FlatPart):
    """y range [mm] of a spanwise flat part (web, D-box, film): by its placement, or (a sheet developed flat, with no
    placement) from its first formed section to its last, or by its u, which such parts run along the span."""
    if p.placement is not None:
        y = to_frame(p, p.outline)[:, 1]
    elif p.formed is not None:
        y = np.array([np.asarray(s, float)[:, 1].mean() for s in (p.formed[0], p.formed[-1])])
    else:
        y = np.asarray(p.outline, float)[:, 0]
    return float(y.min()), float(y.max())


def _model_masses(params) -> dict:
    """The mass model's items [kg]: `feather.mass` (its 'wing_...' parts integrated as the model does)."""
    return {k: float(v.mass) for k, v in d.make_design(params).mass_props.items()}


GROUP_MODEL = dict(  # CAD part group -> the mass model's item (the wing's by construction)
    spar_cap="wing_spar_caps", web="wing_web", dbox="wing_dbox", le_strip="wing_leading_edge", rib="wing_ribs",
    riblet="wing_riblets", rib_cap="wing_rib_caps", te_strip="wing_trailing_edge", film="wing_covering",
)


def _model_item(group, kind):
    if group in GROUP_MODEL:
        return GROUP_MODEL[group]
    if group == "core":
        return "wing_nose_core" if kind == "H" else "wing_core"
    if group == "skin":
        return "wing_nose_skin" if kind == "H" else "wing_skins"
    return group


##### Sheets

def model_total(params, parts) -> float:
    """The mass model's all-up mass [kg], as the mass sheet gives it: `mass_totals`' (lane fix-data) where it exists."""
    totals = globals().get("mass_totals")
    if totals is not None:
        return totals(params, parts)["model_g"] * 1e-3
    return float(d.make_design(params).mass_props_TOGW.mass)


def sheet_general(params, perf, ctx):
    perf = dict(perf, mass=model_total(params, ctx["parts"]))  # The mass sheet's total
    sheet, n = drawing.general_arrangement(params, perf, title=ctx["meta"]["name"], subtitle=ctx["meta"]["design"], mass_table=False, parts=ctx["parts"])
    page = Page("General arrangement", PORTRAIT, f"1:{n:g}", sheet=sheet)
    page.block_left = True
    # Under the notes, right of the title block: under the table that it explains, it runs into a short wing's tail
    page.text((3.35, EDGE + 4.5 * LINE), "The overall properties are the optimizer's own trim,\nat its design speed. The design page (index.html)\n"
              "flies the finished airplane again: at the speed that\nsinks it least, and at every other. The static\n"
              "margin here is that of the design speed; the page\nhas the least of all speeds, which is lower.", size=FONT - 1)
    return [page]


def _plan_view(page, params, origin, s):
    """Maps the wing half's (x, y) [mm] to the sheet: y right, x down from `origin` [in]; s [in/mm]."""
    return lambda x, y: np.stack([origin[0] + s * np.asarray(y, float), origin[1] - s * np.asarray(x, float)], axis=-1)


def _outline_xy(params, n=60):
    """LE and TE of the half as built (twisted sections, wing half frame) [mm]: y, x_le, x_te."""
    b2 = params["span"] / 2 * MM
    eta = np.union1d(np.asarray(geo.wing_stations(params), float), np.linspace(0, 1, n))
    le, te = [], []
    for e in eta:
        x, _, _ = wing.section(params, e)
        le.append(x[0])
        te.append(x[-1])
    return eta * b2, np.array(le), np.array(te)


def sheet_plan(params, perf, ctx):
    parts = ctx["parts"]
    b2 = params["span"] / 2 * MM
    y, le, te = _outline_xy(params)
    ribs = rib_rows(params, parts)
    x_lo, x_hi = le.min(), te.max()
    room = (LETTER[0] - 2 * EDGE - 1.8, 2.6)
    n, s = _choose((b2, x_hi - x_lo), room)
    page = Page("Wing half plan", LETTER, f"1:{n:g}")
    page.heading("Wing half plan (right half; the left is its mirror image)",
                 f"Scale 1:{n:g}, mm. Plan of the half on the building board, before the dihedral: x aft from the root LE, "
                 "y outboard along the surface.")
    origin = (EDGE + 1.0, page.top - 1.05 + s * x_lo)
    P = _plan_view(page, params, origin, s)
    page.polygon(np.concatenate([P(le, y), P(te[::-1], y[::-1])]), lw=OUTLINE, zorder=3, fill="none")
    eta = np.asarray(geo.wing_stations(params), float)
    xs = np.asarray(geo.spar_x(params, eta), float) * MM
    page.line(P(xs, eta * b2), color="k", lw=THIN, ls=(0, (8, 2, 1, 2)), zorder=4)
    page.text(P(xs[0], 0) + [0.12, -0.12], "spar", va="center", size=FONT - 1, zorder=6, bbox=dict(fc="w", ec="none", pad=0.5))  # Behind its line, clear of the chord's dimension
    # Ribs, labeled where there is room
    last = -1e9
    for r in ribs:
        xr = wing.section(params, min(r["y"] / b2, 1))[0]
        page.line(P(np.array([xr[0], xr[-1]]), np.array([r["y"], r["y"]])), color="0.25", lw=THIN, zorder=4)
        q = P(xr[0], r["y"])
        if q[0] - last > 0.16 or r is ribs[-1]:
            page.text(q + [0, 0.05], f"{r['n']}", ha="center", va="bottom", size=FONT - 1.5, zorder=9, bbox=dict(fc="w", ec="none", pad=0.3))
            last = q[0]
    if ribs:
        page.text(P(x_lo, 0) + [-0.15, 0.05], "rib", ha="right", va="bottom", size=FONT - 1.5)
    # Riblets: each a short line at its plane, over its chordwise extent
    riblets = riblet_rows(parts)
    for r in riblets:
        page.line(P(np.array([r["x0"], r["x1"]]), np.array([r["y"], r["y"]])), color=COLORS["riblet"], lw=OUTLINE,
                  zorder=5)
    # Panel breaks
    breaks = geo.wing_breaks(params) * b2
    y_dim = P(x_hi, 0)[1] - 0.35
    for yb in breaks[1:-1]:
        xb = wing.section(params, yb / b2)[0]
        page.line(P(np.array([xb[0], xb[-1]]), np.array([yb, yb])), color="k", lw=THIN, ls=(0, (3, 2)), zorder=4)
    # Ordinates of the breaks along y, below the TE
    for yb in breaks:
        a = P(x_hi, yb)
        page.line([a - [0, 0.03], [a[0], y_dim + 0.02]], color=DIM, lw=THIN)
        page.text((a[0], y_dim), f"{yb:.0f}", rotation=90, ha="center", va="top", size=FONT - 0.5)
    page.text((EDGE, y_dim), "panel breaks, y:", va="top", size=FONT - 0.5)
    legend = []
    # Spar cap layer ends and the D-box's joints (the web's, many, are on the spar schedule)
    marks = []
    for p in _of(parts, "spar_cap", kind=StockPart):
        _, y1 = _stock_ends(p)
        marks.append(("cap", y1, p))
    callouts = {}
    for _, y1, p in marks:
        if y1 < b2 - 1:
            callouts.setdefault(round(y1, 1), []).append((p.label or p.name).split(":")[0])
    for k, (y1, labels) in enumerate(sorted(callouts.items())):
        q = P(float(geo.spar_x(params, y1 / b2)) * MM, y1)
        page.ax.plot(*q, marker="|", ms=9, color="k", zorder=6)
        legend.append(f"| cap layers end at y {y1:.1f}: " + ", ".join(sorted(set(labels))))
    joints = sorted({round(a, 1) for a, _ in map(_flat_span, _of(parts, "dbox", kind=FlatPart)) if a > b2 / 100})  # The first pieces start at the root, canted
    for j in joints:
        page.ax.plot(*P(wing.section(params, j / b2)[0][0], j), marker="+", ms=4, color="k", mew=THIN * 1.5, zorder=6)
    if joints:
        legend.append("+ D-box joints at y " + ", ".join(f"{j:.1f}" for j in joints))
    gussets = [p for p in _of(parts, "brace", kind=FlatPart) if p.name.startswith("gusset_")]
    if gussets:
        for p in gussets:
            q = np.array([(p.placement @ np.array([u, v, 0.0, 1.0]))[:2] for u, v in p.outline])
            page.polygon(P(q[:, 0], q[:, 1]), fill=COLORS["le_strip"], lw=THIN, zorder=5)
        legend.append("triangles behind the spar: gussets of the rib tails outboard of the web, at ribs " + ", ".join(str(n) for n in sorted({int(p.name.split("_")[1]) for p in gussets})) + " (on the spar schedule, enlarged)")
    if riblets:
        legend.append(f"- (light brown, ahead of the spar) riblets: {len(riblets)} a half, ribs of the D-box alone; "
                      "their table is after the ribs, full size")
    legend = [ln for item in legend for ln in textwrap.wrap(item, int(page.width / CHAR), subsequent_indent="    ")]
    page.text((EDGE, y_dim - 0.45), "\n".join(legend))
    # Dimensions: half-span, root and tip chords, the tip's LE offset, the spar at the root
    page.dimension(P(x_lo, 0), P(x_lo, b2), 0.45, f"{b2:.1f} half-span along the surface")
    page.dimension(P(le[0], 0), P(te[0], 0), -0.25, f"{te[0] - le[0]:.1f}")
    page.dimension(P(le[-1], b2), P(te[-1], b2), 0.25, f"{te[-1] - le[-1]:.1f}")
    if abs(le[-1] - le[0]) > 0.5:
        page.dimension(P(le[0], b2), P(le[-1], b2), 0.6, f"{le[-1] - le[0]:.1f}")
        page.line([P(le[0], 0), P(le[0], b2) + [0.65, 0]], color=DIM, lw=THIN, ls=(0, (2, 2)))
    # Rib table, as many columns as fit, then more sheets
    pages = [page]
    y_top = y_dim - 0.6 - LINE * len(legend)
    if ribs:
        header = ["rib", "y", "chord", "twist", "x LE", "tab x", "tab h", "gauge", "tabs"]
        light, tol = _lane("jig").twist_light(params), _lane("jig").TWIST
        rows = [[r["n"], f"{r['y']:.1f}", f"{r['chord']:.1f}", f"{r['twist']:+.2f}", f"{round(r['x_le'], 1) + 0.0:.1f}",
                 "/".join(f"{x - r['x_le']:.0f}" for x, _ in r["tabs"]), "/".join(f"{h:.1f}" for h in r["tab_heights"]),
                 *(f"{g:.2f}" for g in light[r["n"]])] for r in ribs]
        note = (f"Rib table [mm, deg]: y of the rib's plane; twist nose-up about the spar; tab x from the rib's LE; tab h "
                f"from the rib's lower edge to the board (z = {ribs[-1]['board_z']:.2f}); rib 0 leans {params['wing_dihedral']:.2f} deg outboard. "
                f"The twist may be off by {tol[0]:g} deg at any rib, by {tol[1]:g} at the most (judged): gauge and tabs, how wide a wedge of light {tol[0]:g} deg opens at the one end of the rib's incidence gauge, and between its two tabs.")
        _table_sheets(pages, page, y_top, note, header, rows, "Wing half plan: rib table (continued)")
    return pages


def _riblet_table(params, parts, pages, page, y_top):
    """The riblets' table, a row a station, under the last ribs from `y_top` down if it fits there, else on a sheet of its own."""
    riblets = riblet_rows(parts)
    if not riblets:
        return
    sv = con.settings_of(params)
    header = ["riblet", "y", "x from", "x to", "length", "height", "hole"]

    def hole(p):
        return " x ".join(f"{v:.1f}" for v in np.ptp(rib_xz(p, p.holes[0]), axis=0)) if p.holes else "none"

    rows = [["".join(c for c in r["name"] if c.isdigit()), f"{r['y']:.1f}", f"{r['x0']:.1f}", f"{r['x1']:.1f}", f"{r['x1'] - r['x0']:.1f}", f"{r['height']:.2f}", hole(r["part"])] for r in riblets]
    note = (f"Riblet table [mm]: x{bom.copies(riblets[0]['part'])} each (L and R). x from the root's leading edge: they run from the "
            f"leading-edge strip to the web, notched for the spar caps, or to the caps' front edges outboard of it. {sv.riblet_sheet * MM:.3g} balsa, grain along x, in one piece from sheet to sheet. Hole: as long and as high, "
            f"{sv.riblet_depth * MM:.3g} of balsa above and below it. Height: of the piece as cut, its curve included.")
    ncol = max(1, int(page.width // (_table_width(header, rows) + 0.3)))
    if y_top - page.bottom < (-(-len(rows) // ncol) + 6) * LINE:
        page = Page("Ribs: riblet table", LETTER, "none")
        page.heading("Riblet table")
        pages.append(page)
        y_top = page.top - 0.5
    _table_sheets(pages, page, y_top, note, header, rows, "Ribs: riblet table (continued)")


def sheet_ribs(params, perf, ctx):
    ribs = rib_rows(params, ctx["parts"])
    if not ribs:
        return []
    boxes = []
    for r in ribs:
        pts = np.concatenate([rib_xz(p, p.outline) for p in r["pieces"]])
        boxes.append((pts.min(0), pts.max(0)))
    widest = max(b[1][0] - b[0][0] for b in boxes) + 2 * GAP + 20
    size = LETTER if widest / IN <= LETTER[0] - 2 * EDGE else TABLOID
    pages, page = [], None
    sv = con.settings_of(params)
    x_cursor, y_cursor, row_h = None, None, 0
    s = 1 / IN
    sub = (f"{sv.rib_sheet * MM:.3g} mm ({Fraction(round(sv.rib_sheet / 0.0254 * 64), 64)} in) balsa, grain along the chord (arrow). "
           "Each rib as it stands on the building board (dashed): its tabs' feet on the board.\nRib 0 is drawn as it is cut, its strips where they lie once its edges are beveled (Detail: root ribs).")
    builtup = _lane("builtup")
    if sv.construction in ("A", "A'") and builtup is not None and hasattr(builtup, "station"):
        # The nose's front: the LE strip's aft face (its seat), from the airfoil's LE along the chord
        seat = [float(builtup.station(params, r["y"]).le_square()[1]) for r in ribs]
        sub += (f"\nEach rib's nose starts {min(seat):.2f}" + (f" to {max(seat):.2f}" if max(seat) - min(seat) > 0.005 else "")
                + f" mm aft of the airfoil's leading edge, along its chord: the seat of the {sv.le_strip_area ** 0.5 * MM:.2f} mm "
                f"square LE strip inside the {sv.dbox_sheet * MM:.3g} mm D-box."
                "\nBlack along the edges: the rib caps, the top one on over the spar into the nose's edge. Red: the joint strip under the bottom one (Detail: rib joint).")

    def new_page():
        pg = Page("Ribs, full size", size, "1:1")
        pg.heading("Ribs at 1:1 (check: the scale bar is 50 mm)", sub)
        bar = np.array([pg.size[0] - EDGE - 50 * s, pg.top - 0.15])
        pg.line([bar, bar + [50 * s, 0]], lw=OUTLINE * 1.5)
        for t in (0, 50 * s):
            pg.line([bar + [t, -0.03], bar + [t, 0.03]], lw=THIN)
        pg.text(bar + [25 * s, 0.05], "50 mm", ha="center", va="bottom")
        pages.append(pg)
        return pg

    for r, (lo, hi) in zip(ribs, boxes):
        w, h = (hi[0] - lo[0]) * s, (hi[1] - lo[1]) * s
        title = (f"Rib {r['n']}  y {r['y']:.1f}" + (f"  leans {params['wing_dihedral']:.2f} deg" if r["n"] == 0 else "") + f"  twist {r['twist']:+.2f} deg  x{bom.copies(r['pieces'][0])} (L and R)")
        need_w, need_h = max(w + 0.8, len(title) * CHAR + 0.6), h + 0.85
        if page is None or x_cursor + need_w > page.size[0] - EDGE:
            if page is not None:
                y_cursor -= row_h
            x_cursor, row_h = EDGE, 0
            if page is None or y_cursor - need_h < page.bottom:
                page = new_page()
                y_cursor = page.top - 0.55 - LINE * max(sub.count("\n") - 1, 0)
        origin = np.array([x_cursor + 0.45 - lo[0] * s, y_cursor - 0.5 - hi[1] * s])
        Q = lambda pts: origin + s * np.asarray(pts)  # noqa: E731
        for p in r["pieces"]:
            page.polygon(Q(rib_xz(p, p.as_cut().outline)), lw=THIN * 1.5, fill=COLORS["rib"], zorder=3)
            for hole in p.holes:
                page.polygon(Q(rib_xz(p, hole)), lw=THIN, fill="w", zorder=4)
            for m in p.marks:
                page.line(Q(rib_xz(p, m)), color=DIM, lw=THIN, zorder=4)
        zb = r["board_z"]
        page.line(Q([[lo[0] - 3, zb], [hi[0] + 3, zb]]), color=DIM, lw=THIN, ls=(0, (4, 2)), zorder=2)
        # Grain arrow along the chord, above the rib
        a = Q([lo[0] + 0.55 * (hi[0] - lo[0]), hi[1]]) + [0, 0.12]
        page.ax.annotate("", xy=a + [0.5, 0], xytext=a, arrowprops=dict(arrowstyle="-|>", lw=THIN, color="k"))
        page.text(a + [0.55, 0], "grain", va="center", size=FONT - 1)
        page.text(Q([lo[0], hi[1]]) + [0, 0.36], title, weight="bold", size=FONT)
        page.dimension(Q([lo[0], zb]), Q([hi[0], zb]), -0.12, f"{hi[0] - lo[0]:.1f}", text_side=1)
        xsp = float(geo.spar_x(params, min(r["y"] / (params["span"] / 2 * MM), 1))) * MM
        if lo[0] < xsp < hi[0]:
            page.line(Q([[xsp, zb], [xsp, hi[1] + 1]]), color=DIM, lw=THIN, ls=(0, (6, 2, 1, 2)), zorder=5)
            page.dimension(Q([lo[0], hi[1]]), Q([xsp, hi[1]]), 0.1, f"spar {xsp - lo[0]:.1f}")
        for p in _of(ctx["parts"], "rib_cap", kind=StockPart):  # The carbon on its edges
            if p.name.startswith((f"rib_cap_{r['n']:02d}_", f"rib_joint_{r['n']:02d}")):
                page.line(Q(np.asarray(p.path)[:, [0, 2]] / [1.0, np.asarray(r["pieces"][0].placement)[2, 1]]), color="#b03030" if "joint" in p.name else "k", lw=OUTLINE, zorder=6)
        for (xt, wt), ht in zip(r["tabs"], r["tab_heights"]):
            page.dimension(Q([xt + wt / 2, zb]), Q([xt + wt / 2, zb + ht]), -0.12, f"{ht:.1f}")
        x_cursor += need_w
        row_h = max(row_h, need_h)
    _riblet_table(params, ctx["parts"], pages, page, y_cursor - row_h - 0.1)
    return pages


def _layer_thickness(params, group, y, parts=(), material=None):
    """The model's thickness (or size) of a layer at span y [mm], as text; of a group the model does not size, its
    flat parts' material and thickness (`parts`)."""
    sv = con.settings_of(params)
    m = standin._model(params, y)
    f = standin._scalar
    if group == "spar_cap":
        return f"{f(m['cap_layers']):.3g} layer{'' if round(f(m['cap_layers']), 2) == 1 else 's'} of {sv.cap_stock}: {f(m['cap_width']) * MM:.2f} wide x {f(m['stack']) * MM:.2f} high"
    if group == "web":
        builtup = _lane("builtup")
        if builtup is None:
            return f"{sv.web_sheet * MM:.3g} balsa, grain vertical, {f(m['h_web']) * MM:.2f} high"
        h = builtup.station(params, y).h_web
        if y > builtup.web_span(params)[1]:
            return f"wedge of 1/16 in sq balsa, grain spanwise, {h:.2f} high"
        return f"{sv.web_sheet * MM:.3g} balsa, grain vertical, {h:.2f} high"
    if group == "dbox":
        return f"{sv.dbox_sheet * MM:.3g} balsa, grain spanwise"
    if group == "skin":
        return f"{sv.skin['thickness'] * MM:.3g} ({'carbon tissue' if sv.construction == chr(66) + chr(39) else 'glass ply'})"
    if group == "film":
        return f"Mylar {sv.mylar * 1e6:.1f} um (drawn thicker)"
    if group == "te_strip":
        te = hw.cap_stocks[sv.te_strip]
        return f"carbon {sv.te_strip}, laid flat ({te['width'] * MM:.2g} x {te['height'] * MM:.2g})"
    if group == "le_strip" and material == "carbon":
        return "rod " + "; ".join(f"{p.section[0]:.3g} dia" for p in _of(parts, group, kind=StockPart) if p.material == "carbon")
    if group == "printed":
        return "; ".join(" x ".join(f"{v:.1f}" for v in bom.extent(p.shape.val() if hasattr(p.shape, "val") else p.shape)) for p in parts if p.name == "root_block")
    if group == "le_strip":
        return f"balsa {sv.le_strip_area ** 0.5 * MM:.2f} sq, sanded round"
    if group == "rib":
        return f"{sv.rib_sheet * MM:.3g} balsa"
    if group == "riblet":
        return f"{sv.riblet_sheet * MM:.3g} balsa, {sv.riblet_depth * MM:.3g} deep above and below its hole"
    if group == "rib_cap":
        return f"carbon {hw.rib_cap_width * MM:.2g} x {params['rib_cap_thickness'] * MM:.2g}"
    if group == "core":
        return f"{sv.foam} foam, {hw.foam_cores[sv.foam]['density']:.0f} kg/m^3"
    flat = sorted({round(p.thickness, 3) for p in _of(parts, group, kind=FlatPart) if p.material == material})
    return "; ".join(f"{t:.3g} thick" for t in flat)


def _layer_name(group, material) -> str:
    """A section's layer in words: the part, and what it is of."""
    part = {("le_strip", "carbon"): "nose rod", ("printed", "LW-PLA"): "screw block"}.get((group, material), {**PLAIN, "rib": "rib", "riblet": "riblet", "rib_cap": "rib cap",
            "spar_cap": "spar cap", "dbox": "D-box sheet"}.get(group, group))
    return f"{part} ({dict(mylar='Mylar').get(material, material)}{', printed' if group == 'printed' else ''})"


def _draw_layers(page, layers, Q, window=None):
    for group, material, poly in layers:
        poly = np.asarray(poly, float)
        lw = THIN * (0.6 if group == "film" else 1)
        patch = page.ax.add_patch(mpatches.Polygon(Q(poly), closed=True, fc=COLORS["spar_cap" if (group, material) == ("le_strip", "carbon") else group] if group in COLORS else "#cccccc", ec="k", lw=lw,
                                                   zorder=3 if group in ("core", "rib", "dbox") else 4))
        if window is not None:
            patch.set_clip_path(window)


def _airfoil_text(airfoil) -> str:
    return f"{float(airfoil.max_thickness()):.1%} thick, {float(airfoil.max_camber()):.1%} camber"


def _station_airfoil_note(params, eta) -> str:
    """The airfoil of the section at fraction `eta` of the half-span (`geometry.wing_airfoil_at`), as text, for a design
    with a tip airfoil of its own: the root's and the tip's labeled apart, and a station between them as their blend."""
    root, tip = geo.make_wing_airfoil(params), geo.wing_airfoil_at(params, 1.0)
    if eta == 0:
        return f"Airfoil: the root's (eta 0), {_airfoil_text(root)}."
    if eta == 1:
        return f"Airfoil: the tip's (eta 1), {_airfoil_text(tip)}."
    return (f"Airfoil: at eta {eta:.3f}, blended linearly from the root's (eta 0, {_airfoil_text(root)}) to the tip's "
            f"(eta 1, {_airfoil_text(tip)}): {_airfoil_text(geo.wing_airfoil_at(params, eta))}.")


def _inside_point(poly, a, b):
    """A point inside the closed polygon `poly` (N, 2), midway along its extent within x of [a, b], halfway through its
    uppermost thickness there."""
    x = (max(a, poly[:, 0].min()) + min(b, poly[:, 0].max())) / 2
    p, q = poly, np.roll(poly, -1, axis=0)
    k = (p[:, 0] <= x) != (q[:, 0] <= x)
    z = np.sort(p[k, 1] + (x - p[k, 0]) / (q[k, 0] - p[k, 0]) * (q[k, 1] - p[k, 1]))
    return np.array([x, (z[-1] + z[-2]) / 2])


def _surface(params, layers, outer) -> np.ndarray:
    """The section's outer surface as built, (N, 2) [mm]: from the trailing edge over the top, round the nose and back along the
    bottom; under an open-bottomed wing (A, H), only as far as its nose's skin or sheet goes."""
    x, upper, lower = (np.asarray(v, dtype=float) for v in outer)
    if params["wing_construction"] in ("A", "H"):
        end = max(np.asarray(p, float)[:, 0].max() for g, _, p in layers if g in ("dbox", "skin", "spar_cap"))
        lower = np.append(lower[x < end], np.interp(end, x, lower))
        return np.vstack([np.stack([x, upper], 1)[::-1], np.stack([np.append(x[x < end], end), lower], 1)])
    return np.vstack([np.stack([x, upper], 1)[::-1], np.stack([x, lower], 1), [[x[-1], upper[-1]]]])


def sheet_sections(params, perf, ctx):
    b2 = params["span"] / 2 * MM
    pages = []
    for label, frac in (("root", 0.0), ("mid-span", 0.5), ("tip", 0.95)):
        where = "near the tip" if label == "tip" else f"at the {label}"  # (The last is cut a little inboard, where the section is whole)
        y = frac * b2
        layers = section_layers(params, y)
        outer = wing.section(params, frac)
        x0, x1 = outer[0][0], outer[0][-1]
        z0, z1 = outer[2].min(), outer[1].max()
        page = Page(f"Section {where}", TABLOID, "")
        room = (page.width - 0.3, 2.3)
        n, s = _enlarge((x1 - x0, z1 - z0), room)
        enl = s * IN >= 1
        page.scale = f"{_scale_text(n, enl)}; details as marked"
        page.heading(f"Section {where}, y = {y:.1f} (scale {_scale_text(n, enl)}; details as marked)",
                     "As built, in the rib's plane: x aft, z up. Film and skins are thinner than the line: their thickness is in the table."
                     + (" Aft of the spar the bottom is open." if params["wing_construction"] in ("A", "H") else "")
                     + (f"\n{_station_airfoil_note(params, frac)}" if geo.has_tip_airfoil(params) else ""))
        drop = 0.15 if geo.has_tip_airfoil(params) else 0.0  # Under the airfoil's line
        origin = np.array([EDGE + 0.15 - s * x0, page.top - 0.75 - drop - s * z1])
        Q = lambda p, o=origin, s=s: o + s * np.asarray(p)  # noqa: E731
        surface = _surface(params, layers, outer)
        page.line(Q(surface), lw=THIN, zorder=2)
        _draw_layers(page, layers, Q)
        page.dimension(Q([x0, z0]), Q([x1, z0]), -0.15, f"{x1 - x0:.1f} chord", text_side=1)
        # Details: LE, spar, TE
        xs = float(geo.spar_x(params, frac)) * MM
        depth = np.interp(xs, outer[0], outer[1]) - np.interp(xs, outer[0], outer[2])
        win_w = float(np.clip(0.05 * (x1 - x0), 5.0, 12.0))
        half = max(4.0, 0.45 * depth)
        windows = [("LE", x0 - 0.5, x0 + win_w), ("spar", xs - half, xs + half), ("TE", x1 - win_w, x1 + 0.5)]
        top_y = Q([0, z0])[1] - 0.75
        box_w, box_h = (page.width - 3 * 1.9) / 3, top_y - page.bottom - 0.3
        groups_seen, lowest = [], top_y
        for k, (name, a, b) in enumerate(windows):
            zz = (np.interp(np.clip([a, b], x0, x1), outer[0], outer[2]).min() - 1,
                  np.interp(np.linspace(max(a, x0), min(b, x1), 50), outer[0], outer[1]).max() + 1)
            nk, sk = _enlarge((b - a, zz[1] - zz[0]), (box_w, box_h))
            bx = EDGE + k * (box_w + 1.9)
            o = np.array([bx - sk * a, top_y - sk * zz[1]])
            Qk = lambda p, o=o, sk=sk: o + sk * np.asarray(p)  # noqa: E731
            rect = mpatches.Rectangle(Qk([a, zz[0]]), sk * (b - a), sk * (zz[1] - zz[0]), fc="none", ec=DIM, lw=THIN,
                                      ls=(0, (4, 2)))
            page.ax.add_patch(rect)
            lowest = min(lowest, top_y - sk * (zz[1] - zz[0]))
            page.line(Qk(surface), lw=THIN, zorder=2)
            page.ax.lines[-1].set_clip_path(rect)
            _draw_layers(page, layers, Qk, window=rect)
            page.text(Qk([a, zz[1]]) + [0, 0.1], f"Detail {name} ({_scale_text(nk, True)})" + ("; the depth is at the spar's middle" if name == "spar" else ""), weight="bold")
            # Mark the window on the full section
            page.ax.add_patch(mpatches.Rectangle(Q([a, zz[0]]), s * (b - a), s * (zz[1] - zz[0]), fc="none", ec=DIM,
                                                 lw=THIN, ls=(0, (2, 1)), zorder=6))
            page.text(Q([a, zz[1]]) + [0, 0.03], name, size=FONT - 1.5, va="bottom")
            # Callouts of the layers in view, right of the box
            ty = top_y - 0.05
            done, callouts = set(), []
            for group, material, poly in layers:
                poly = np.asarray(poly, float)
                inside = poly[(poly[:, 0] >= a) & (poly[:, 0] <= b)]
                if (group, material) in done or len(inside) == 0:
                    continue
                done.add((group, material))
                if (group, material) not in groups_seen:
                    groups_seen.append((group, material))
                callouts.append((Qk(_inside_point(poly, a, b)), _layer_name(group, material)))
            _callouts(page, callouts, bx + sk * (b - a) + 0.15, ty)
            if name == "spar":
                zt, zl = np.interp(xs, outer[0], outer[1]), np.interp(xs, outer[0], outer[2])
                page.dimension(Qk([a, zl]), Qk([a, zt]), 0.15, f"{zt - zl:.2f}")
        rows = [[_layer_name(g, m), _layer_thickness(params, g, y, ctx["parts"], m)] for g, m in groups_seen]
        _table(page, (EDGE, lowest - 0.4), ["part", "its size here [mm]"], rows, words=(0, 1))
        pages.append(page)
    return pages


def sheet_spar(params, perf, ctx):
    parts = ctx["parts"]
    caps = _of(parts, "spar_cap", kind=StockPart)
    webs = sorted(_of(parts, "web", kind=FlatPart), key=_flat_span)
    if not caps and not webs:
        return []
    b2 = params["span"] / 2 * MM
    page = Page("Spar schedule", LETTER, "")
    n, s = _choose((b2, 1), (page.width - 1.6, 10))
    page.scale = f"1:{n:g} along the span"
    sv = con.settings_of(params)
    page.heading(f"Spar schedule: caps of {sv.cap_stock} carbon, web of {sv.web_sheet * MM:.3g} mm balsa (grain vertical)",
                 f"Span axis at 1:{n:g}; " + ("layer 1 lies against the skin and is the longest; each layer from the root to its end." if len(caps) > 2 else "one layer a cap, from the root to its end."))
    x_root = EDGE + 1.3
    yc = page.top - 0.75 - 0.14 * len(caps) / 2

    def face(p):
        return "top" if ("top" in p.name or "upper" in p.name) else "bottom" if ("bottom" in p.name or "lower" in p.name) \
            else ("top" if np.mean(np.asarray(p.path)[:, 2]) > 0 else "bottom")

    rows = []
    for f, sign in (("top", 1), ("bottom", -1)):
        mine = sorted([p for p in caps if face(p) == f], key=lambda p: -p.length())
        for k, p in enumerate(mine):
            y0, y1 = _stock_ends(p)
            yy = yc + sign * (0.12 + 0.14 * (len(mine) - 1 - k))  # Layer 1 outermost, against the skin
            page.line([[x_root + s * y0, yy], [x_root + s * y1, yy]], lw=2.2, color="0.2")
            page.text((x_root + s * y1 + 0.05, yy), f"{y1:.1f}", va="center", size=FONT - 1)
            page.text((x_root - 0.05, yy), f"{f} L{k + 1}", ha="right", va="center", size=FONT - 1)
            nxt = _stock_ends(mine[k + 1])[1] if k + 1 < len(mine) else None
            rows.append([f, k + 1, p.stock, f"{y0:.1f}", f"{y1:.1f}", f"{p.length():.1f}",
                         "" if nxt is None else f"{y1 - nxt:.1f}", f"{p.mass() * 1e3:.3f}", p.name])
    page.line([[x_root, yc], [x_root + s * b2, yc]], color=DIM, lw=THIN, ls=(0, (8, 2, 1, 2)))
    page.dimension([x_root, yc - 0.15 - 0.14 * len(caps) / 2 - 0.1], [x_root + s * b2, yc - 0.15 - 0.14 * len(caps) / 2 - 0.1],
                   -0.15, f"{b2:.1f} half-span", text_side=-1)
    # Web pieces as boxes along the span
    yw = yc - 0.75 - 0.14 * len(caps) / 2
    below = 0  # Labels that stand under their boxes
    for k, p in enumerate(webs):
        y0, y1 = _flat_span(p)
        page.ax.add_patch(mpatches.Rectangle((x_root + s * y0, yw), s * (y1 - y0), 0.25, fc=COLORS["web"], ec="k", lw=THIN))
        label = nesting.code(p.name)  # The pieces of web; the wedge outboard of them below
        if s * (y1 - y0) > (len(label) + 1) * CHAR * (FONT - 1.5) / FONT:  # Inside its box, if it fits
            page.text((x_root + s * (y0 + y1) / 2, yw + 0.125), label, ha="center", va="center", size=FONT - 1.5)
        else:  # Below a narrow box, staggered so that neighbours do not collide
            page.text((x_root + s * (y0 + y1) / 2, yw - 0.07 - 0.11 * (below % 2)), label, ha="center", va="top", size=FONT - 1.5)
            below += 1
    if webs:
        page.text((x_root - 0.05, yw + 0.125), "web", ha="right", va="center", size=FONT - 1)
    for p in _of(parts, "web", kind=StockPart):
        y0, y1 = _stock_ends(p)
        page.polygon([[x_root + s * y0, yw], [x_root + s * y1, yw + 0.09], [x_root + s * y1, yw + 0.16], [x_root + s * y0, yw + 0.25]],
                     fill=COLORS["le_strip"], lw=THIN)
        page.text((x_root + s * (y0 + y1) / 2, yw + 0.125), "wedge", ha="center", va="center", size=FONT - 1.5)
    header = ["face", "layer", "stock", "from y", "to y", "length", "stagger", "mass g", "part"]
    if any(r[6] for r in rows):  # More than one layer a cap
        title = "Cap layers [mm] (stagger: to the next layer's end)"
    else:
        header, rows, title = [h for h in header if h != "stagger"], [r[:6] + r[7:] for r in rows], "Caps [mm]"
    y_t = yw - 0.3 - 0.11 * (below > 1)
    bottom = _table(page, (EDGE, y_t), header, rows, title=title)
    wrows = []
    for k, p in enumerate(webs):
        y0, y1 = _flat_span(p)
        heights = bom.end_heights(p)
        wrows.append([nesting.code(p.name), f"{y0:.1f}", f"{y1:.1f}", "{:.2f}-{:.2f}".format(*heights), f"{p.thickness:.3g}", f"{p.mass() * 1e3:.3f}", p.name])
    for p in _of(parts, "web", kind=StockPart):
        y0, y1 = _stock_ends(p)
        wrows.append(["wedge", f"{y0:.1f}", f"{y1:.1f}", f"{p.heights[0]:.2f}-{p.heights[-1]:.2f}", f"{p.section[0]:.3g}", f"{p.mass() * 1e3:.3f}", p.name])
    if wrows:
        wx = EDGE + _table_width(header, rows) + 0.5
        if wx + _table_width(["piece", "from y", "to y", "height", "t", "mass g", "part"], wrows) > page.size[0] - EDGE:
            wx, y_t = EDGE, bottom - 0.2
        _table(page, (wx, y_t), ["piece", "from y", "to y", "height", "t", "mass g", "part"], wrows,
               title="Web pieces [mm] (grain up); height: inner end-outer end")
    builtup = _lane("builtup")
    if builtup is not None:
        y0, y1, y2 = builtup.web_span(params)
        b = builtup._brace(params)
        text = (f"y is the board plan's, along the half. At the spar's height the plane of symmetry crosses it at y {b['y0']:.1f}, as the root leans: "
                f"the web starts at y {y0:.1f}, where the dihedral brace's arm of {b['arm']:.1f} ends, and stops at y {y1:.1f}, "
                + (f"where it would be under {builtup.WEB_DEPTH_MIN:g} mm deep, too shallow to cut and handle with its grain "
                   f"upright (judged). From there to y {y2:.1f} a strip of 1/16 in square balsa, grain along the span, sanded "
                   "to a wedge, fills the gap between the caps" + (f"; beyond it, to y {builtup.web_filler(params)[1]:.1f}, thickened epoxy. " if builtup.web_filler(params)[2] else ". ") if y2 > y1 + 1 else "the caps' end. ")
                + f"{builtup.web_note(params)}. Brace: {builtup.brace_note(params)}.")
        text = textwrap.wrap(text, int(page.width / CHAR) - 6)
        page.text((EDGE, page.bottom + (len(text) - 0.8) * LINE), "\n".join(text))
        _gusset_detail(page, params, parts, y_t - LINE * (len(wrows) + 2) if wx == EDGE else bottom, page.bottom + (len(text) + 0.2) * LINE)
    return [page]


def _gusset_detail(page, params, parts, y_top, y_bottom):
    """The gussets of the first rib that has them (`builtup._tail_gussets`), enlarged, between y_top and y_bottom [in] at the left:
    in plan, the top cap and the sheet off."""
    from feather.cad import builtup

    gussets = [p for p in _of(parts, "brace", kind=FlatPart) if p.name.startswith("gusset_")]
    if not gussets:
        return
    i = int(gussets[0].name[7:9])
    y, end = float(builtup.rib_stations(params)[i]), params["span"] / 2 * MM
    shown = [p for p in gussets if int(p.name[7:9]) == i]
    ys = np.array([y - 12.0, min(y + 12.0, end)])
    sts = [builtup.station(params, q) for q in ys]
    x0, x1 = min(st.x_spar for st in sts) - 3.0, builtup.station(params, y).x_spar + 13.0
    n, s = _enlarge((24.0, x1 - x0), (4.2, y_top - y_bottom - 0.55))
    o = np.array([EDGE + 0.5, y_top - 0.42])
    P = lambda q: o + s * np.stack([np.asarray(q, float)[..., 1] - ys[0], x0 - np.asarray(q, float)[..., 0]], axis=-1)  # noqa: E731  # y right, x down
    page.text((EDGE, y_top - 0.2), f"Gussets at rib {i:02d}, plan, {_scale_text(n, True)} (top cap and sheet off, leading edge up)", weight="bold")
    half = np.sqrt(con.settings_of(params).le_strip_area) * MM / 2

    def band(a, b, ends=ys):
        q = [builtup.station(params, v) for v in ends]
        return P([[st.x_spar + d, v] for v, st, d in ((ends[0], q[0], a), (ends[1], q[1], a), (ends[1], q[1], b), (ends[0], q[0], b))])

    w = sts[0].cap_width / 2
    page.polygon(band(-w, w), fill="#9a9a9a", lw=THIN, zorder=2)
    fill_to = builtup.web_span(params)[2]
    if fill_to > ys[0] + 1:
        page.polygon(band(-half, half, np.array([ys[0], min(ys[1], fill_to)])), fill=COLORS["le_strip"], lw=THIN, zorder=3)
    t = builtup.station(params, y).t_rib
    y0 = y - (t if y > end - 1 else t / 2)
    x_tail = builtup.station(params, y).x_spar + w
    page.polygon(P([[x_tail, y0], [x1, y0], [x1, y0 + t], [x_tail, y0 + t]]), fill=COLORS["rib"], lw=THIN, zorder=4)
    for p in shown:
        q = np.array([(p.placement @ np.array([u, v, 0.0, 1.0]))[:2] for u, v in p.outline])
        page.polygon(P(q), fill="#d9a050", lw=OUTLINE, zorder=5)
    x_note = P([x0, ys[1]])[0] + 0.15
    page.leader(P([sts[1].x_spar - 0.8 * w, ys[1] - 0.3]), (x_note, P([x0, 0])[1] - 0.35), "bottom cap")
    if fill_to > ys[1] - 3:
        page.leader(P([builtup.station(params, ys[1] - 3).x_spar, ys[1] - 3]), (x_note, P([x0, 0])[1] - 0.05), "wedge")  # The wedge is the higher of the two: no crossing
    page.text(P([x1 - 0.5, y0 + t]) + [0.08, 0], "rib's tail")
    thick = {}  # The ribs of each thickness
    for p in gussets:
        thick.setdefault(f"{p.thickness:.2g}", []).append(p.name[7:9])
    page.text((EDGE, y_bottom), f"Flat, halfway up the tail, {builtup.TAIL_GUSSET:g} along it and along the caps: "
              + "; ".join(f"{k} thick at rib{'s' if len(set(v)) > 1 else ''} {', '.join(sorted(set(v)))}" for k, v in thick.items()), size=FONT - 0.5)


def sheet_foam(params, perf, ctx):
    if params["wing_construction"] not in FOAM:
        return []
    cores = _lane("cores")
    b2 = params["span"] / 2 * MM
    if cores is not None and hasattr(cores, "panels"):
        panels = cores.panels(params)
    else:
        br = geo.wing_breaks(params) * b2
        panels = list(zip(br[:-1], br[1:]))
    page = Page("Foam panels and blocks", LETTER, "")
    sv = con.settings_of(params)
    page.heading(f"Foam: {len(panels)} hot-wire panels a half, {sv.foam} ({hw.foam_cores[sv.foam]['density']:.0f} kg/m^3)",
                 "Each panel ruled between its root and tip sections; cut files in hotwire/, templates in templates/.")
    y, le, te = _outline_xy(params)
    n, s = _choose((b2, te.max() - le.min()), (page.width - 0.6, 2.0))
    page.scale = f"1:{n:g} (plan); sections 1:{n:g}"
    origin = (EDGE + 0.3, page.top - 0.95 + s * le.min())
    P = _plan_view(page, params, origin, s)
    page.polygon(np.concatenate([P(le, y), P(te[::-1], y[::-1])]), fill="none", zorder=3)
    eta = np.asarray(geo.wing_stations(params), float)
    page.line(P(np.asarray(geo.spar_x(params, eta), float) * MM, eta * b2), lw=THIN, ls=(0, (8, 2, 1, 2)), zorder=4)
    cores_at = {}

    def core_polys(yy):
        if yy not in cores_at:
            cores_at[yy] = [np.asarray(poly, float) for g, _, poly in section_layers(params, yy) if g == "core"]
        return cores_at[yy]

    rows = []
    for k, (y0, y1) in enumerate(panels):
        for yy in (y0, y1):
            xx = wing.section(params, yy / b2)[0]
            page.line(P(np.array([xx[0], xx[-1]]), np.array([yy, yy])), lw=THIN, zorder=4)
        mid = P(np.interp((y0 + y1) / 2, y, le) + 0.15 * np.interp((y0 + y1) / 2, y, te - le), (y0 + y1) / 2)
        page.text(mid, f"P{k + 1}", ha="center", va="center", size=FONT - 0.5)
        secs = [wing.section(params, yy / b2) for yy in (y0, y1)]
        if not core_polys(y0) + core_polys(y1) or not hasattr(cores, "foam_block"):
            continue
        W, L, H = cores.foam_block(params, k)["size"]  # The block of the cut files and templates
        rows.append([f"P{k + 1}", f"{y0:.1f}", f"{y1:.1f}", f"{secs[0][0][-1] - secs[0][0][0]:.1f}",
                     f"{secs[1][0][-1] - secs[1][0][0]:.1f}", f"{secs[1][0][0] - secs[0][0][0]:+.1f}",
                     f"{float(wing.twist(params, y0 / b2)):+.2f}/{float(wing.twist(params, y1 / b2)):+.2f}",
                     f"{L:.1f} x {W:.0f} x {H:.0f}"])
    page.dimension(P(le.min(), 0), P(le.min(), b2), 0.3, f"{b2:.1f}")
    header = ["panel", "root y", "tip y", "root c", "tip c", "LE shift", "twist r/t", "block L x W x H"]
    bottom = _table(page, (EDGE, P(te.max(), 0)[1] - 0.45), header, rows,
                    title="Panels [mm, deg]; block L x W x H: span x chord x depth, the cores' extent plus "
                          f"{cores.block_margin[0]:g} on the chord, {cores.block_margin[1]:g} above and below (judged)"
                          if rows else None)
    # Every panel end's core section, side by side from root to tip
    sections = {yy: cores_at[yy] for yy in sorted(cores_at) if cores_at[yy]}
    if sections:
        spans = {yy: np.concatenate(q) for yy, q in sections.items()}
        z = np.concatenate(list(spans.values()))[:, 1]
        gap = 0.3
        n2, s2 = _enlarge((sum(np.ptp(p[:, 0]) for p in spans.values()), np.ptp(z)),
                          (page.width - 0.5 - gap * (len(spans) - 1), bottom - page.bottom - 0.8))
        page.scale = f"1:{n:g} (plan); sections {_scale_text(n2, s2 * IN >= 1)}"
        x0 = EDGE + 0.2
        for yy, polys in sections.items():
            o = np.array([x0 - s2 * spans[yy][:, 0].min(), bottom - 0.5 - s2 * z.max()])
            for q in polys:
                page.polygon(o + s2 * q, lw=THIN, fill=COLORS["core"])
            page.text((x0, o[1] + s2 * z.min() - 0.08), f"y {yy:.1f}", va="top", size=FONT - 1)
            x0 += s2 * np.ptp(spans[yy][:, 0]) + gap
        page.text((EDGE, bottom - 0.2), f"Core sections at every panel end ({_scale_text(n2, s2 * IN >= 1)}; "
                  "x aft, z up)", weight="bold")
    return [page]


def sheet_vtail(params, perf, ctx):
    tail = _lane("tail")
    if tail is None or not hasattr(tail, "outlines"):
        return []
    out = tail.outlines(params)
    pts = np.concatenate([np.asarray(v, float) for v in out.values()])
    size = LETTER if np.ptp(pts[:, 1]) / IN < LETTER[0] - 2 * EDGE - 1.0 else TABLOID
    page = Page("V-tail panel, full size", size, "1:1")
    s = 1 / IN
    t = tail.panel_thickness(params)
    t_tip = tail.panel_thickness(params, tail.planform(params)[0][-1])
    page.heading(f"V-tail panel at 1:1 (right; the left is its mirror image): {t:.2f} mm thick" + ("" if t - t_tip < 0.01 else f" at the boom's axis, {t_tip:.2f} at the tip"),
                 "Panel's flat frame: X aft from the root LE (down the sheet), Y along the span from the boom's axis (right).\n"
                 f"Sheet: {geo.vtail_sheet_text(params)}. Hinge: tape on the outer face only.")
    o = np.array([EDGE + 0.55, page.top - 1.2 + s * pts[:, 0].min()])  # Under the breakpoints' Y, and those under the heading
    P = lambda x, y: np.stack([o[0] + s * np.asarray(y, float), o[1] - s * np.asarray(x, float)], -1)  # noqa: E731
    for name, poly in out.items():
        poly = np.asarray(poly, float)
        page.polygon(P(poly[:, 0], poly[:, 1]), fill=COLORS["rib"] if name == "fixed" else "#f4e4c0", lw=THIN * 1.5)
    ys, x_le, chord = (np.asarray(a, float) for a in tail.planform(params))
    h, xmax = float(tail.hinge_x(params)), pts[:, 0].max()
    front = float(np.interp(0.62 * ys[-1], ys, x_le))  # Of the fixed part, where its words stand
    for name, x in (("fixed", front + 0.8 * (h - front)), ("ruddervator", h + 0.22 * (xmax - h))):  # Either side of the hinge
        page.text(P(x, 0.62 * ys[-1]), name, ha="center", va="center", size=FONT - 0.5, zorder=6)
    page.line([P(h, 0), P(h, ys[-1] + 3)], lw=THIN, ls=(0, (8, 2, 1, 2)), zorder=5)
    page.text(P(h, ys[-1] + 4), "hinge", va="center", size=FONT - 1)
    y_tab, y_fixed, y_moving = tail.root_stations(params)
    y_hinge, _ = tail.moving_ends(params)
    hx, hy = tail.horn_station(params)  # hx is where the foot starts, aft of the hinge
    fx, fy, _ = tail.horn_foot
    page.polygon(P(*tail.horn_plan(params).T), fill="#999999", lw=THIN, zorder=6)
    horn = f"horn foot {fx:g} x {fy:g}; its hole, {tail.horn_hole_diameter:g} dia,\nis over the hinge, {tail.horn_hole_arm(params):.3g} from the taped outer face"
    at = P(xmax + 5, hy + 10)  # Under the panel, however slim that is; the taper's beside it
    page.leader(P(hx + fx / 2, hy), at, horn)
    x_strap = [v - params["x_tail"] * MM + h for v in tail.strap_stations(params)]
    y_strap = y_fixed + tail.strap_lap
    page.line(P(np.array([x_strap[0], x_strap[0], x_strap[1], x_strap[1]]), np.array([y_fixed, y_strap, y_strap, y_fixed])), color="#2080a0", lw=1.0, ls=(0, (4, 2)), zorder=6)
    page.leader(P(x_strap[0] + 6, y_strap), P(x_strap[0] + 4, y_strap + 14), f"glass straps, both faces:\nto Y {y_strap:.1f}")
    page.text(P(front + 0.36 * (h - front), 0.62 * ys[-1]), "sand the front edges and tips round; not the tab's" if not params.get("vtail_nose_length") else f"core's front edge sanded to a half ellipse {params['vtail_nose_length'] * MM:g} long,\nbefore the skins; not the tab's", ha="center", va="center", size=FONT - 0.5, zorder=6)
    skinned = hw.vtail_skins.get(params.get("vtail_skin")) is not None
    if skinned:  # The core's taper, before the skins: from the hinge, as the blank's other edges are cut off later
        a, b = tail.taper_line(params)
        thick = f"{params['vtail_sheet_thickness'] * MM:.1f} thick" if t - t_tip < 0.01 else "its full thickness"
        page.line(P([h + a, h + b], [y_moving, ys[-1]]), color="#b03030", lw=THIN * 1.5, ls=(0, (6, 2)), zorder=6)
        at = at + [CHAR * max(map(len, horn.split("\n"))) + 0.4, 0]
        y_t = (at[0] - 0.15 - o[0]) / s
        page.leader(P(h + float(np.interp(y_t, [y_moving, ys[-1]], [a, b])), y_t), at,
                    f"core sanded, before the skins, from {thick} at this line\nto {tail.te_thickness:g} at the edge; the line is behind the hinge by {a:.1f}"
                    + ("" if abs(a - b) < 0.05 else f"\nat the ruddervator's root, {b:.1f} at the tip"))
    page.dimension(P(xmax, y_tab), P(xmax, ys[-1]), -1.25, f"{ys[-1] - y_tab:.1f}", text_side=1)
    page.dimension(P(np.interp(y_moving, ys, x_le), y_moving), P(np.interp(y_moving, ys, x_le + chord), y_moving),
                   -(s * (y_moving - y_tab) + 0.42), f"{np.interp(y_moving, ys, chord):.1f} at Y {y_moving:.1f}")
    page.dimension(P(x_le[-1], ys[-1]), P(x_le[-1] + chord[-1], ys[-1]), -0.2, f"{chord[-1]:.1f}")
    # The outline's breakpoints (the planform's stations): their Y above the LE, X in the table
    for yy, xl in zip(ys[1:], x_le[1:]):
        a = P(xl, yy)
        page.line([a + [0, 0.03], a + [0, 0.2]], color=DIM, lw=THIN)
        page.text(a + [0, 0.23], f"{yy:.1f}", rotation=90, ha="center", va="bottom", size=FONT - 1.5)
    page.text(P(x_le[0], ys[1]) + [-0.12, 0.23], "breakpoints, Y:", ha="right", va="bottom", size=FONT - 1.5)
    tab = np.asarray(out["fixed"], float)[:, 0]  # The piece as cut, as the bill has it: from its front, short of the hinge's gap
    page.dimension(P(tab.min(), y_tab), P(tab.max(), y_tab), -0.15, f"{np.ptp(tab):.1f}")
    x_name = -np.inf
    for yy, name in ((y_tab, "tab root"), (y_fixed, "fixed root"), (y_moving, "ruddervator root, rear")):
        page.line([P(pts[:, 0].min() - 4, yy), P(xmax + 4, yy)], color=DIM, lw=THIN, ls=(0, (2, 2)))
        x_name = max(P(0, yy)[0], x_name + 0.12)  # Beside its neighbour, where their lines are closer than their letters are high
        page.text((x_name, P(xmax + 5, yy)[1]), name, rotation=90, ha="center", va="top", size=FONT - 1.5, zorder=6, bbox=dict(fc="w", ec="none", pad=0.3))  # Under the panel, at its line's foot
    a = tail.adapter(params)
    rows = [["tab root / fixed root, Y", f"{y_tab:.2f} / {y_fixed:.2f}"], ["ruddervator root, Y: at the hinge / at the rear", f"{y_hinge:.2f} / {y_moving:.2f}"],
            ["hinge gap", f"{tail.hinge_gap:g}"], ["bevel, back from the outer face", f"{tail.bevel(params):.3g} deg, {tail.bevel_width(params):.2f} at the inner"],
            ["travel", f"+/- {tail.travel(params):.3g} deg"],
            *([["blank over the outline: front, root, tip / trailing edge", f"{tail.blank_margin:g} / 0"]] if skinned else []),
            ["adapter bore radius / wall / outer radius", f"{a['bore_radius']:.2f} / {a['wall']:.2f} / {a['outer_radius']:.2f}"],
            ["adapter socket across cheeks", f"{a['socket_thickness']:.2f}"],
            ["adapter x front / back (airplane)", f"{a['x_front']:.1f} / {a['x_back']:.1f}"],
            ["dihedral / incidence", f"{params['vtail_dihedral']:.2f} / {params['vtail_incidence']:+.2f} deg"]]
    _table(page, (EDGE, page.bottom + LINE * (len(rows) + 1)), ["V-tail", "mm"], rows)
    brk = [[f"{yy:.1f}", f"{xl:.1f}", f"{xl + c:.1f}", f"{c:.1f}", f"{h - xl:.1f}", f"{xl + c - h:.1f}"]
           for yy, xl, c in zip(ys, x_le, chord)]
    x_brk = EDGE + _table_width(["V-tail", "mm"], rows) + 0.6
    _table(page, (x_brk, page.bottom + LINE * (len(brk) + 4)), ["Y", "X front", "X rear", "chord", "front-hinge", "hinge-rear"],
           brk, title="Outline's breakpoints [mm]; straight between them")
    page.text((x_brk, page.bottom + LINE * 1.2), f"Y 0 is the boom's axis: the chord there, {chord[0]:.1f}, is the "
              "general arrangement's root chord;\nthe panel itself starts at the tab root.", size=FONT - 0.5)
    return [page]


def sheet_pod(params, perf, ctx):
    from scipy.spatial import ConvexHull

    pod = _lane("pod")
    if pod is None or not hasattr(pod, "avionics_layout"):
        return []
    dsn = d.make_design(params)
    fus = dsn.airplane.fuselages[0]
    outline = drawing._fuselage_outline(fus, 2) * MM
    x_nose = params["x_nose"] * MM
    root = wing.section(params, 0.0)
    x_end = root[0][-1] + 5
    x_lo = x_nose - POD_REACH
    # The printed and bought parts of the fuselage lane in the pod's range (no tooling: the tooling sheets draw it):
    # their silhouettes (hulls), with callouts in a column at the right
    solids = []
    for p in ctx["parts"]:
        if not (isinstance(p, SolidPart) and p.frame == "airplane" and p.shape is not None and _flies(p)):
            continue
        shape = p.shape.val() if hasattr(p.shape, "val") else p.shape
        bb = shape.BoundingBox()
        if bb.xmax < x_lo or bb.xmin > x_end:
            continue
        verts = np.array([[v.x, v.z] for v in shape.tessellate(0.5)[0]])
        solids.append((verts[ConvexHull(verts).vertices],
                       f"{p.name} ({p.material}{', printed' if p.printed else ''}): " + " x ".join(f"{v:.1f}" for v in bom.extent(shape))))
    page = Page("Pod, full size", TABLOID, "1:1")
    s = 1 / IN
    page.heading("Pod at 1:1, side view (airplane frame: x aft from the wing root LE, z up)",
                 "The cell always stands against the motor mount, so the CG repeats; dashed: the room behind it. The wing's place on the boom sets the CG (notes). Parts by their names in the bill and the files.")
    zs = outline[outline[:, 0] <= x_end][:, 2]
    m = dsn.mass_props_TOGW
    x_cg, z_cg = m.x_cg * MM, m.z_cg * MM
    o = np.array([EDGE + 0.8 - s * x_nose, page.top - 1.5 - s * max(zs.max(), z_cg + 10)])
    Q = lambda p: o + s * np.asarray(p)  # noqa: E731
    # The view stops short of the callouts (broken there if the root chord runs on)
    x_text = page.size[0] - EDGE - (max([len(t) for _, t in solids], default=0) + 4) * CHAR - 0.1
    x_cut = min(x_end, (x_text - 0.3 - o[0]) / s)
    window = mpatches.Rectangle(Q([x_lo, -1e3]), s * (x_cut - x_lo), s * 2e3, transform=page.ax.transData)
    keep = outline[:, 0] <= x_end
    page.polygon(Q(outline[keep][:, [0, 2]]), lw=THIN * 1.5, fill="#f2f2f2", zorder=2)
    page.ax.patches[-1].set_clip_path(window)
    page.polygon(Q(np.concatenate([np.stack([root[0], root[2]], 1), np.stack([root[0], root[1]], 1)[::-1]])),
                 lw=THIN * 1.5, fill=COLORS["rib"], zorder=3)
    page.ax.patches[-1].set_clip_path(window)
    cg_in_view = x_cg + 3 < x_cut
    z_low = min(zs.min(), root[2].min()) - 4  # Below the bodies, for the dimensions
    if x_cut < x_end:
        zr = (root[2].min() - 3, root[1].max() + 3)
        page.line(Q([[x_cut, zr[0]], [x_cut, zr[1]]]), lw=THIN, ls=(0, (6, 2)), zorder=6)
        page.text(Q([x_cut, geo.boom_z(params) * MM - 7]) + [-0.03, 0], f"view broken: the\nroot chord runs\non to x {root[0][-1]:.1f}"
                  + ("" if cg_in_view else f";\nthe CG lies beyond it, at x {x_cg:.1f}, z {z_cg:.1f}"),
                  ha="right", va="top", size=FONT - 1, zorder=8, bbox=dict(fc="w", ec="none", pad=0.5))
    lay = pod.avionics_layout(params)
    for name, (a, b, c, e) in lay.items():
        page.polygon(Q([[a, c], [b, c], [b, e], [a, e]]), lw=THIN, fill="#d0d0ff" if name == "battery" else "#ffd0d0", zorder=4)
    named = lambda name, x, z: page.text(Q([x, z]), name, ha="center", va="center", size=FONT - 1, zorder=8, bbox=dict(fc="#d0d0ff" if name == "battery" else "#ffd0d0", ec="none", pad=0.3))  # noqa: E731
    a, b, c, e = lay["brick"]
    named("brick", (a + b) / 2, (c + e) / 2)
    a, b, c, e = lay["battery"]
    bay = pod.battery_bay(params)
    page.polygon(Q([[a, c], [bay["x1"], c], [bay["x1"], e], [a, e]]), lw=THIN, fill="none", zorder=5)
    page.ax.patches[-1].set_linestyle((0, (3, 2)))
    shown, taken = [], []
    for hull, label in solids:
        if not hull[:, 0].min() < x_cut:  # Beyond where the view is broken
            continue
        page.polygon(Q(hull), lw=THIN, fill="none", zorder=5)
        page.ax.patches[-1].set_linestyle((0, (4, 1)))
        page.ax.patches[-1].set_clip_path(window)
        ends = max(hull[:, 0].min(), x_lo), min(hull[:, 0].max(), x_cut)
        at = [ends[0] + f * (ends[1] - ends[0]) for f in (0.5, 0.35, 0.65, 0.2, 0.8)]
        x_in = next((x for x in at if all(abs(x - q) > 4 for q in taken)), at[0])  # In its middle, or off it where another's dot is
        taken.append(x_in)
        shown.append((hull[:, 1].mean(), Q([x_in, _hull_top(hull, x_in)]), Q([x_in, -_hull_top(hull * [1, -1], x_in)]), label))
    a, b, c, e = lay["battery"]
    lines = [*taken, *(x_nose + float(geo.pod_box(params)[k]) * MM for k in ("x0", "x1", "x2"))]  # The leaders' feet, and the sections' lines
    named("battery", max(np.linspace(a + 7, b - 7, 60), key=lambda x: min(abs(x - q) for q in lines)), (c + e) / 2)
    # The shell: its cross-sections (geometry.pod_xsecs) where its curves begin and end, its length and its greatest height
    box = geo.pod_box(params)
    xs_ = []
    for x_rel in (0.0, *(float(box[k]) * MM for k in ("x0", "x1", "x2", "x3"))):
        zq, half, high, e = (float(v) for v in pod.shell_curves(params, x_nose + x_rel))
        xs_.append((x_nose + x_rel, zq, 2 * half, 2 * high, e))
    printed = [p for p in ctx["parts"] if p.name in ("pod_shell_bottom", "pod_shell_top", "pod_tail_cone")]
    x_shell = [min(p.shape.val().BoundingBox().xmin for p in printed), max(float(np.max([v.x for v in p.shape.val().tessellate(0.02)[0]])) for p in printed)] \
        if printed else [xs_[0][0], xs_[-1][0]]
    # The higher half's numbers above the view, on their tops; the lower half's under it, on their bottoms
    shown.sort(key=lambda q: -q[0])
    half = len(shown) - len(shown) // 2
    y_list = page.top - 0.6
    _balloons(page, [(top, label) for _, top, _, label in shown[:half]], page.top - 0.55, x_text, y_list)
    y_low = Q([0, min(z_low, min((h[:, 1].min() for h, _ in solids), default=z_low))])[1]  # Under all of it
    fixed = [Q([x, 0])[0] for x in (x_nose, 0.0, *([x_cg] if cg_in_view else []), a, bay["x1"], x_shell[1])]
    _balloons(page, [(low, label) for _, _, low, label in shown[half:]], y_low - 0.35, x_text, y_list - 1.4 * LINE * half, first=half + 1, clear=fixed)
    drop = Q([0, z_low])[1] - y_low + 0.55  # The dimensions go under that row
    zm = geo.motor_z(params) * MM
    on_shaft = lambda points: Q(pod.shaft_points(params, [(x_nose + a, 0, zm + b) for a, b in points])[:, [0, 2]])  # From the plate, along the shaft and across it  # noqa: E731
    long, r = hw.motor_length * MM, hw.motor_diameter * MM / 2
    page.polygon(on_shaft([(-long, -r), (0, -r), (0, r), (-long, r)]), lw=THIN, fill="#cccccc", zorder=4)
    if pod.motor_lean(params):  # The thrust's line, past the CG
        line = on_shaft([(-geo.spinner_length * MM - 1.5, 0), ((x_cg - 11 - x_nose if cg_in_view else 100.0), 0)])
        page.line(line, color="#b03030", lw=THIN * 1.5, ls=(0, (10, 2, 2, 2)), zorder=7)
        past = (z_cg - (zm + (x_cg - x_nose) * np.tan(np.radians(params["motor_down"])))) * np.cos(np.radians(params["motor_down"]))
        page.text(on_shaft([(-x_nose - 14, 0)])[0] + [0, 0.12 + LINE], f"thrust line, {params['motor_down']:g} deg down in front:\nit passes {abs(past):.0f} {'above' if past < 0 else 'under'} the CG", ha="right", size=FONT - 1, color="#b03030", zorder=8)
    if cg_in_view:
        page.cg_symbol(Q([x_cg, z_cg]))
    page.dimension(Q([x_nose, z_low]), Q([0, z_low]), -drop - 0.15, f"motor face to wing LE {-x_nose:.1f}", text_side=1)
    if cg_in_view:
        page.dimension(Q([0, z_low]), Q([x_cg, z_low]), -drop - 0.15, f"CG {x_cg:.1f}", text_side=1)
    page.dimension(Q([a, z_low]), Q([bay["x1"], z_low]), -drop - 0.5, f"cell {b - a:.1f}, room {bay['x1'] - b:.1f}", text_side=1)
    shell_long = x_shell[1] - xs_[0][0]
    big = max(range(len(xs_)), key=lambda k: (round(xs_[k][3], 3), k))  # The tallest, the aftmost of equals
    for k, (xq, zq, wq, hq, _) in enumerate(xs_):
        if k != big:  # That one's height is dimensioned
            page.line(on_shaft([(0, zq - hq / 2 - zm), (0, zq + hq / 2 - zm)]) if k == 0 else Q([[xq, zq - hq / 2], [xq, zq + hq / 2]]), color=DIM, lw=THIN, ls=(0, (6, 2, 1, 2)), zorder=6)
        page.text(Q([xq, zq + hq / 2]) + [0, 0.04], f"S{k + 1}", ha="center", va="bottom", size=FONT - 1.5, zorder=7, bbox=dict(fc="w", ec="none", pad=0.3))
    page.dimension(Q([xs_[0][0], z_low]), Q([x_shell[1], z_low]), -drop - 0.8, f"shell {shell_long:.1f}",
                   text_side=1)
    xq, zq, wq, hq, _ = xs_[big]
    page.dimension(Q([xq, zq - hq / 2]), Q([xq, zq + hq / 2]), -s * (x_shell[1] - xq) - 0.25, f"{hq:.1f}", text_side=1)  # Behind the pod
    z_shell = [f(q[1] + e * q[3] / 2 for q in xs_) for f, e in ((min, -1), (max, 1))]
    rows = [["shell as printed: length / width / height, S1's top to S2's bottom", f"{shell_long:.1f} / "
             f"{max(q[2] for q in xs_):.1f} / {z_shell[1] - z_shell[0]:.1f}"],
            ["battery", f"{hw.battery(params)['capacity'] / 3.6:.0f} mAh 1S, {' x '.join(f'{float(v) * MM:.1f}' for v in hw.battery(params)['size'])}"],
            ["brick (RX, ESC, servos)", " x ".join(f"{v * MM:.2f}" for v in hw.brick_size)],
            ["CG x, z", f"{x_cg:.1f}, {z_cg:.1f}"],
            *([["motor's shaft: down in front / to the right; shims, either way", f"{params['motor_down']:g} / {params.get('motor_right') or 0:g} deg; " + " and ".join(f"{v:g}" for v in pod.shims) + " deg"]]
              if params.get("motor_down") is not None else []),
            ["hatch's opening: x; long; over the boom's axis", f"{bay['hatch'][0]:.1f} .. {bay['hatch'][1]:.1f}; {bay['hatch'][1] - bay['hatch'][0]:.1f}; {bay['sill'] - geo.boom_z(params) * MM:.1f}"],
            ["neutral point x; static margin, at the design speed", f"{perf['x_np'] * MM:.1f}; {perf['static_margin']:.1%} MAC"]]
    _table(page, (EDGE, page.bottom + LINE * (len(rows) + 1)), ["pod", "mm"], rows)
    srows = [[f"S{k + 1}", f"{xq:.1f}", f"{xq - xs_[0][0]:.1f}", f"{zq:.1f}", f"{wq:.1f}", f"{hq:.1f}", f"{e:g}"]
             for k, (xq, zq, wq, hq, e) in enumerate(xs_)]
    _table(page, (EDGE + _table_width(["pod", "mm"], rows) + 0.6, page.bottom + LINE * (len(srows) + 3.4)),
           ["section", "x", "from S1", "z center", "width", "height", "shape"], srows,
           title="Shell's cross-sections [mm] (shape: 2 is an ellipse, 4 nearer a rectangle); smooth curves between")
    page.text((EDGE + _table_width(["pod", "mm"], rows) + 0.6, page.bottom + LINE * 0.8), f"The shell ends on the boom at S{len(xs_)} with its whole wall. Its halves part level, {pod.parting:g} over the boom's axis.", size=FONT - 0.5)
    return [page]


def sheet_tooling(params, perf, ctx):
    parts = ctx["parts"]
    jig = [p for p in parts if p.group.startswith(("jig", "board", "gauge", "cradle", "comb", "rail"))
           or (isinstance(p, SolidPart) and p.printed and p.frame != "airplane")]
    jig = [p for p in jig if p.group != "jig_board_plan"]  # Drawn here itself
    ribs = rib_rows(params, parts)
    if not jig and not ribs:
        return []
    b2 = params["span"] / 2 * MM
    y, le, te = _outline_xy(params)
    page = Page("Tooling: board plan and jig", LETTER, "")
    n, s = _choose((b2, te.max() - le.min()), (page.width - 0.8, 2.4))
    page.scale = f"1:{n:g} (plan)"
    page.heading("Tooling: the building board plan (overview; full size in templates/) and the jig parts",
                 f"Plan at 1:{n:g}. Each rib stands on its two tabs on the board (z = {ribs[-1]['board_z']:.2f} in the wing "
                 "half frame) at its station; the printed jig holds it there." if ribs else "")
    origin = (EDGE + 0.4, page.top - 0.85 + s * le.min())
    P = _plan_view(page, params, origin, s)
    page.polygon(np.concatenate([P(le, y), P(te[::-1], y[::-1])]), fill="none", zorder=3)
    eta = np.asarray(geo.wing_stations(params), float)
    page.line(P(np.asarray(geo.spar_x(params, eta), float) * MM, eta * b2), lw=THIN, ls=(0, (8, 2, 1, 2)), zorder=4)
    for r in ribs:
        xr = wing.section(params, min(r["y"] / b2, 1))[0]
        page.line(P(np.array([xr[0], xr[-1]]), np.array([r["y"], r["y"]])), color="0.4", lw=THIN, zorder=4)
        for xt, wt in r["tabs"]:
            half = max(1.5, 0.02 / s)  # Drawn at least 0.02 in wide
            page.polygon(P(np.array([xt - wt / 2, xt + wt / 2, xt + wt / 2, xt - wt / 2]),
                           r["y"] + np.array([-1, -1, 1, 1]) * half),
                         fill="k", lw=THIN, zorder=5)
    page.dimension(P(le.min(), 0), P(le.min(), b2), 0.3, f"{b2:.1f}")
    page.text(P(te.max(), 0) + [0, -0.2], "black: jig tabs' feet on the board; gray: ribs; dash-dot: spar", size=FONT - 1)
    header = ["parts", "kind", "material", "size", "qty"]
    rows = [[_part_names(r["parts"]), r["kind"], r["material"], r["size_mm"], r["quantity"]] for r in bom.bom_rows(jig)]
    pages = [page]
    if not rows:
        page.text((EDGE, P(te.max(), 0)[1] - 0.5), "Jig parts: none in this parts list (lane cad-tooling: feather.cad.jig).")
        return pages + _sheet_joining(params, parts)
    y_top = P(te.max(), 0)[1] - 0.5
    first = max(1, int((y_top - page.bottom) / LINE) - 3)
    per = int((page.top - 0.6 - page.bottom) / LINE) - 3
    wide = _table_width(header, rows) + 0.4
    ncol = max(1, int((page.width + 0.4) / wide))
    chunks = [rows[:first * ncol]] + _paginate(rows[first * ncol:], per * ncol) if len(rows) > first * ncol else [rows]
    for k, chunk in enumerate(chunks):
        if k:
            page = Page("Tooling: jig parts (continued)", LETTER, "none")
            page.heading("Jig parts (continued)")
            pages.append(page)
            y_top = page.top - 0.6
        if not k:
            page.text((EDGE, y_top), "Jig parts (STL files in jig/printed/; identical parts in one row)", weight="bold")
            y_top -= LINE
        for c, part in enumerate(_paginate(chunk, -(-len(chunk) // ncol))):
            _table(page, (EDGE + c * wide, y_top), header, part, words=(0, 1, 2))
    return pages + _sheet_joining(params, parts)


def _sheet_joining(params, parts) -> list:
    """The tooling in the airplane's frame (the joining V-blocks and tip stands): a front view (y right, z up) of
    each solid's silhouette (its faces' triangles, filled: a V-block's notch shows), at a scale that fits, with its
    box's width and height and a callout."""
    from matplotlib.collections import PolyCollection

    solids = [p for p in parts if isinstance(p, SolidPart) and p.frame == "airplane" and not _flies(p) and p.shape is not None]
    if not solids:
        return []
    views = []
    for p in solids:
        shape = p.shape.val() if hasattr(p.shape, "val") else p.shape
        verts, tris = shape.tessellate(0.5)
        verts, tris = np.array([v.toTuple() for v in verts]), np.asarray(tris, int)
        size = " x ".join(f"{v:.1f}" for v in np.ptp(verts, axis=0))
        lo, hi = verts.min(axis=0), verts.max(axis=0)
        for side in (1, -1) if p.mirrored_twin else (1,):
            where = "" if not p.mirrored_twin else f" (the {'right' if side > 0 else 'left'} half's)"
            at = f"x {lo[0]:.1f} to {hi[0]:.1f}, y " + (f"{side * (lo[1] + hi[1]) / 2:+.1f} at the middle" if p.mirrored_twin else "0 at the middle")
            views.append((verts * [1, side, 1], tris, f"{p.name}{where}:\n{p.material}, printed, {size} (x y z); {at}"))
    pts = np.concatenate([v for v, _, _ in views])
    page = Page("Tooling: joining the halves", TABLOID, "")
    ribbed = params["wing_construction"] in RIBBED
    how = ("The halves stand on their jig tabs: both root ribs' in the joining stand's pockets, the tip ribs' on the stands, at the\n"
           f"dihedral ({params['wing_dihedral']:.2f} deg each side). A gap under a tab is twist. Cut the tabs off only when the joint has cured."
           if ribbed else
           f"The halves' datum planes lie on the V-blocks' top faces, at the dihedral ({params['wing_dihedral']:.2f} "
           "deg each side), meeting in the plane of symmetry; the tip stands carry them farther out.")
    page.text((EDGE, page.top - 0.1), "Tooling: joining the halves (x aft from the root's leading edge, y right, z up)", size=12, weight="bold")
    page.text((EDGE, page.top - 0.32), how)
    room = (page.width - 1.2, 2.6)
    n, s = _choose(np.ptp(pts[:, 1:], axis=0), room)
    n2, s2 = _choose((np.ptp(pts[:, 1]), np.ptp(pts[:, 0])), (page.width - 1.2, 2.6))
    n, s = (n, s) if n >= n2 else (n2, s2)
    page.scale = f"1:{n:g}"
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    mid = page.size[0] / 2
    front = np.array([mid, page.top - 1.0 - s * hi[2]])  # y right, z up: seen from behind
    plan = np.array([mid, front[1] + s * lo[2] - 1.15 + s * min(lo[0], 0.0)])  # y right, x down
    F = lambda q: front + s * np.asarray(q)[..., [1, 2]]  # noqa: E731
    T = lambda q: plan + s * np.stack([np.asarray(q)[..., 1], -np.asarray(q)[..., 0]], axis=-1)  # noqa: E731
    shown = []
    for verts, tris, label in views:
        for M in (F, T):
            page.ax.add_collection(PolyCollection([M(verts[t]) for t in tris], facecolors="#bbbbbb", edgecolors="#bbbbbb",
                                                  linewidths=0.2, alpha=0.6, zorder=3))
        shown.append((F(verts[np.argmax(verts[:, 2])]), label.replace("\n", " ")))
    if ribbed:  # The halves' undersides and the tabs' feet, as they stand
        builtup = _lane("builtup")
        g, zb = np.radians(params["wing_dihedral"]), builtup.board_z(params)
        b2 = params["span"] / 2 * MM
        for side in (1, -1):
            wing_line = [[0, side * (y * np.cos(g)), y * np.sin(g)] for y in (0.0, b2)]
            page.line(F(wing_line), lw=OUTLINE, zorder=5)
            for tab in builtup.tabs(params):
                y = tab["y"]
                a = [0, side * (y * np.cos(g) - zb * np.sin(g)), y * np.sin(g) + zb * np.cos(g)]
                b = [0, side * y * np.cos(g), y * np.sin(g)]
                if y == 0:  # The root rib leans by the dihedral on the board: it stands upright here, beside its twin
                    t = con.settings_of(params).rib_sheet * MM / 2
                    a, b = [0, side * t, zb / np.cos(g)], [0, side * t, 0]
                page.line(F([a, b]), color=DIM, lw=THIN * 1.5, zorder=5)
        y_, le, te = _outline_xy(params)
        for side in (1, -1):
            for x in (le, te):
                page.line(T(np.stack([x, side * y_ * np.cos(g), 0 * x], axis=1)), color=DIM, lw=THIN, zorder=2)
    page.text(F(np.array([0, lo[1] + 40, hi[2]])) + [0.15, 0.12], f"From behind, 1:{n:g}", weight="bold")  # Right of the first stand, 40 wide, and of its balloon
    page.text((EDGE, T(np.array([lo[0], 0, 0]))[1] + 0.12), f"From above, 1:{n:g}", weight="bold")
    page.dimension(F(np.array([0, lo[1], lo[2]])), F(np.array([0, hi[1], lo[2]])), -0.2, f"{hi[1] - lo[1]:.1f}", text_side=1)
    page.dimension(F(np.array([0, hi[1], lo[2]])), F(np.array([0, hi[1], hi[2]])), -0.2, f"{hi[2] - lo[2]:.1f}", text_side=1)
    _balloons(page, shown, page.top - 0.7, EDGE, page.bottom + 1.4 * LINE * (len(shown) - 1), pitch=0.4)
    return [page]


def _hull_top(hull, x) -> float:
    """The z of the top of a convex hull at x."""
    p, q = hull, np.roll(hull, -1, axis=0)
    k = (np.minimum(p[:, 0], q[:, 0]) <= x + 1e-9) & (np.maximum(p[:, 0], q[:, 0]) >= x - 1e-9)
    dx = np.where(np.abs(q[k, 0] - p[k, 0]) < 1e-9, np.inf, q[k, 0] - p[k, 0])
    return float(np.max(np.where(np.isinf(dx), np.maximum(p[k, 1], q[k, 1]), p[k, 1] + (x - p[k, 0]) / dx * (q[k, 1] - p[k, 1]))))


def _balloons(page, shown, y_row, x_list, y_list, pitch=0.24, first=1, clear=()):
    """Numbered callouts of [(point, label)]: the numbers, from `first`, in a row at y_row over or under their points, `pitch` apart at the least and off
    the lines at x `clear`, each with a leader to its own, matched so that no two leaders cross; the labels in a list at (x_list, y_list), in the
    numbers' order."""
    from scipy.optimize import linear_sum_assignment

    if not shown:
        return
    n = len(shown)
    right = x_list - 0.4 if x_list > page.size[0] / 2 else page.size[0] - EDGE  # The list beside the view, or under it
    xs = np.arange(EDGE + pitch / 2, right, pitch)
    xs = [x for x in xs if all(abs(x - c) > 0.13 for c in clear)]
    cost = np.array([[np.hypot(x - p[0], y_row - p[1]) for x in xs] for p, _ in shown])
    order, taken = linear_sum_assignment(cost)  # The least total length: uncrossing two would shorten them
    order = order[np.argsort(taken)]
    slots = np.stack([np.sort(np.array(xs)[taken]), np.full(n, y_row)], axis=1)
    for k in range(n):
        point, label = shown[order[k]]
        page.ax.annotate(f"{k + first}", xy=point, xytext=slots[k], family=page.font, size=FONT, ha="center", va="center", zorder=7,
                         bbox=dict(boxstyle="circle,pad=0.2", fc="w", ec="k", lw=THIN),
                         arrowprops=dict(arrowstyle="-", color="k", lw=THIN, shrinkA=0, shrinkB=0))
        page.ax.plot(*point, "o", ms=1.8, color="k", zorder=6)
        page.text((x_list, y_list - 1.4 * LINE * k), f"{k + first:2d}  {label}")


def _callouts(page, shown, x_text, y_top):
    """Callouts [(point, label)] in a column at x_text from y_top down, each leader matched to a slot so that their
    total length is least: then no two cross (uncrossing two would shorten them)."""
    from scipy.optimize import linear_sum_assignment

    slots = [np.array([x_text, y_top - 2 * LINE * k]) for k in range(len(shown))]
    cost = np.array([[np.linalg.norm(a - b + [0, LINE / 2]) for b in slots] for a, _ in shown])  # To the leader's end
    for i, j in zip(*linear_sum_assignment(cost)):
        page.leader(shown[i][0], slots[j], shown[i][1])


def _part_names(names: str) -> str:
    """A bill's merged names, "a_1_top .. a_1_bottom (2)", as "a_1_top .. bottom (2)": what they share said once."""
    if " .. " not in names:
        return names
    a, b = names.rsplit(" (", 1)[0].split(" .. ")
    a, b = (b, a) if a.startswith(b) else (a, b)
    p, q = a.split("_"), b.split("_")
    k = next((k for k, (u, v) in enumerate(zip(p, q)) if u != v), len(p))
    return f"{a} .. {'_'.join(q[k:])} ({names.rsplit(' (', 1)[1]}"


def sheet_bom(params, perf, ctx):
    rows = bom.bom_rows(ctx["parts"])
    header = ["parts", "kind", "material", "stock", "size", "qty", "each g", "total g"]
    table = [[_part_names(r["parts"]), r["kind"], r["material"], r["stock"], r["size_mm"], r["quantity"], f"{r['mass_each_g']:.3f}", f"{r['mass_total_g']:.2f}"] for r in rows]
    # The stock's words in the room that the other columns leave, on as many lines as they take
    room = int(LETTER[0] / CHAR - 2 * EDGE / CHAR - _table_width([h if k != 3 else "" for k, h in enumerate(header)], [[c if k != 3 else "" for k, c in enumerate(r)] for r in table]) / CHAR)
    table = [[ln if k == 3 else c if first else "" for k, c in enumerate(r)] for r in table
             for first, ln in [(i == 0, w) for i, w in enumerate(textwrap.wrap(r[3], room) or [""])]]
    pages = []
    probe = Page("Bill of materials", LETTER, "none")
    per = int((probe.top - 0.6 - probe.bottom) / LINE) - 2
    plt.close(probe.fig)
    chunks = _paginate(table, per)
    for k, chunk in enumerate(chunks):
        page = Page("Bill of materials" + (" (continued)" if k else ""), LETTER, "none")
        page.heading("Bill of materials" + (f" ({k + 1} of {len(chunks)})" if len(chunks) > 1 else ""),
                     "Quantities in the whole airplane (both halves); size: flat parts' outline box, stock lengths, solids' box [mm].")
        bottom = _table(page, (EDGE, page.top - 0.6), header, chunk, words=(0, 1, 2, 3))
        if k == len(chunks) - 1:
            last = bottom
            flying = bom.total_mass(rows, use="flown")
            page.text((EDGE, bottom - 0.1), f"Total of the parts listed: {bom.total_mass(rows):.2f} g; of those that fly "
                      f"(not tooling): {flying:.2f} g", weight="bold")
            t = mass_totals(params, ctx["parts"])
            page.text((EDGE, bottom - 0.1 - LINE), f"The {flying:.2f} g are as cut. As built they are the mass check's {t['cad_flown_g']:.2f} g: the ribs' jig tabs come off"
                      + (f", and {t['sealer_g']:.2f} g of dope goes on the D-box" if t["sealer_g"] else ""))
        pages.append(page)
    used, tools = ([[r["parts"], r["size_mm"], r["stock"]] for r in rows_] for rows_ in (bom.consumables(params), bom.tools(params)))
    note = f"For the flown parts, the spares, the trial root joint and the jig, with {bom.SPOILAGE:.0%} and at least one more for spoilage (judged), but for what is bought whole. Sizes [mm]."
    if last - page.bottom > LINE * 16:  # Under the bill's end, where some of it fits
        y = last - 0.55
    else:
        page = Page("Bill of materials: stock to buy", LETTER, "none")
        page.heading("Bill of materials: stock to buy")
        pages.append(page)
        y = page.top - 0.6
    lists = [("Stock to buy", ("what", "how many", "of", "what the parts take"), [[r["parts"], str(r["quantity"]), r["size_mm"], r["stock"]] for r in bom.stock_to_buy(params, ctx["parts"])]),
             ("Spares, made while the tools are out: in no mass of the airplane", ("what", "how many", "size", "from"), [[r["parts"], str(r["quantity"]), r["size_mm"], r["stock"]] for r in bom.spares(params, ctx["parts"])]),
             ("Used up in building (what stays on the airplane is in the model's glue" + (", but for the D-box's sealer)" if params["wing_construction"] in ("A", "A'") else ")"), ("to buy", "how much", "", "for"), [[a, b, "", c] for a, b, c in used]),
             ("Tools", ("tools", "how many", "", "for"), [[a, b, "", c] for a, b, c in tools])]
    for title, head, rows in lists:  # Each column as wide as its longest entry, up to 46 characters; the last takes the rest
        wide = [min(46, max(len(r[k]) for r in [head, *rows])) for k in range(3)]
        at = np.cumsum([0, *(w + 3 if w else 0 for w in wide)])
        room = [*wide, int(page.width / CHAR) - at[3] - 6]
        for k, row in enumerate([(title, "", "", ""), head, *rows]):
            cells = [[title]] + [[""]] * 3 if not k else [textwrap.wrap(c, max(w, 1)) or [""] for c, w in zip(row, room)]
            n = max(map(len, cells))
            if y - LINE * (n + (2 if k < 2 else 0)) < page.bottom:
                page = Page("Bill of materials: to buy (continued)", LETTER, "none")
                page.heading("Bill of materials: what is used up, and the tools" if title != lists[0][0] else "Bill of materials: stock to buy (continued)")
                pages.append(page)
                y = page.top - 0.5
            for j in range(n):
                for x, c in zip(at, cells):
                    if j < len(c) and c[j]:
                        page.text((EDGE + x * CHAR + (0.1 if j and x == 0 else 0), y), c[j], weight="bold" if k < 2 else "normal")
                y -= LINE
            if not k and title == lists[0][0]:
                page.text((EDGE, y), note)
                y -= 1.5 * LINE
        y -= LINE
    return pages


def _flies(p) -> bool:
    from feather.cad.package import is_tooling  # (Here: the package imports this module)

    return not is_tooling(p)


def mass_check_rows(params, parts) -> list:
    """
    (item, CAD g, model g, difference %, note) for each group: from the CAD lanes' own mass checks where they exist
    (builtup.mass_check, cores.mass_check, assembly.mass_check: they know which parts fly and how each maps to the
    model), else (stand-in parts) `generic_mass_rows`; the mass model's items no lane covers follow.
    """
    rows, covered = [], set()
    lanes = [("builtup", lambda m: m.mass_check(params)), ("cores", lambda m: m.mass_check(params)),
             ("assembly", lambda m: m.mass_check(params, [p for p in parts if p.frame == "airplane"]))]
    for name, call in lanes:
        mod = _lane(name)
        if mod is None or not hasattr(mod, "mass_check") or (name == "assembly" and not hasattr(mod, "fuselage_parts")):
            continue
        for row in call(mod):
            group, cad, model = row[:3]
            note = row[3] if len(row) > 3 else ""
            diff = "" if (not model or model < 1e-9 or cad is None) else f"{(cad - model) / model:+.1%}"
            rows.append([str(group), "" if cad is None else f"{cad * 1e3:.3f}", "" if model is None else f"{model * 1e3:.3f}",
                         diff, str(note)])
        covered.add(name)
    if not rows:
        return generic_mass_rows(params, parts)
    model = _model_masses(params)
    for item in ("glue", "ballast"):  # The model's allowances, in no CAD part
        if item in model:
            rows.append([item, "", f"{model[item] * 1e3:.3f}", "", "the model's allowance"])
    return rows


def generic_mass_rows(params, parts) -> list:
    """(item, CAD g, model g, difference %, note) for each mass model item and each CAD group (parts that fly)."""
    parts = [p for p in parts if _flies(p)]
    kind = params["wing_construction"]
    model = _model_masses(params)
    cad = {}
    for p in parts:
        item = _model_item(p.group, kind)
        cad[item] = cad.get(item, 0.0) + p.mass() * bom.copies(p)
    # The ribs fly without their jig tabs (cut off after building): less each tab, its width by its height from the
    # board to the section's lower surface
    for r in rib_rows(params, parts):
        p = r["pieces"][0]
        tabs = sum(w * h for (_, w), h in zip(r["tabs"], r["tab_heights"]))
        cad["wing_ribs"] -= tabs * p.thickness * 1e-9 * p.density * bom.copies(p)
    rows = []
    for item in list(model) + [k for k in cad if k not in model]:
        mm, cc = model.get(item), cad.get(item)
        diff = "" if (mm is None or cc is None or mm < 1e-9) else f"{(cc - mm) / mm:+.1%}"
        rows.append([item, "" if cc is None else f"{cc * 1e3:.3f}", "" if mm is None else f"{mm * 1e3:.3f}", diff,
                     MASS_REASONS.get(item, "") if diff and abs(float(diff.rstrip("%"))) > 2 else ""])
    return rows


MASS_REASONS = dict(
    wing_ribs="the CAD ribs are discrete (whole ribs at their stations, with their notches and seats; counted without "
              "their jig tabs, which are cut off); the model's are continuous in the spacing (section area / s)",
    wing_riblets="discrete in CAD, round(s / riblet spacing) - 1 a bay; continuous in the model",
)


def _over(row) -> bool:
    return bool(row[3]) and abs(float(row[3].rstrip("%"))) > 2


def _why(row) -> str:
    return row[4] or MASS_REASONS.get(row[0], "not explained here: see the CAD lane's own mass check")


def mass_totals(params: dict, parts: list) -> dict:
    """
    The package's mass totals [g], one source for the README, masses.txt, bom.csv and the drawings:
    cad_flown_g, the CAD's flown parts as built (`mass_check_rows`' CAD column: the ribs with their jig tabs cut off,
    tooling and patterns left out); model_g, the mass model's all-up mass (`feather.mass`, glue and ballast
    included); and, to explain them, cad_as_cut_g, the flown parts as cut (`package.is_tooling` False; the BOM's
    rows, the ribs with their tabs), and model_rows_g, the sum of `mass_check_rows`' model column; and cad_all_up_g,
    the CAD's all-up mass: its flown parts, and the model's glue and ballast less the brace and the wing's screws, which the CAD
    draws and the model counts in its glue; and sealer_g, the dope on a bare D-box, in cad_flown_g but in no part.
    """
    from feather.cad import builtup, package

    rows = mass_check_rows(params, parts)
    flown = [p for p in parts if not package.is_tooling(p)]
    model = _model_masses(params)
    cad = sum(float(r[1]) for r in rows if r[1])
    in_glue = sum(p.mass() * bom.copies(p) for p in flown if p.group in ("brace", "fastening"))
    return dict(cad_flown_g=cad, cad_all_up_g=cad + (model.get("glue", 0.0) + model.get("ballast", 0.0) - in_glue) * 1e3,
                model_g=float(d.make_design(params).mass_props_TOGW.mass) * 1e3,
                cad_as_cut_g=sum(p.mass() * bom.copies(p) for p in flown) * 1e3,
                sealer_g=builtup.sealer_mass(params) * 1e3 if params["wing_construction"] in ("A", "A'") else 0.0,
                model_rows_g=sum(float(r[2]) for r in rows if r[2]))


def mass_report(params: dict, parts: list) -> str:
    """The mass check as text (the package's masses.txt): `mass_check_rows`, the totals (`mass_totals`) and what
    the rows' sums leave out or count twice, and each difference over 2% explained (the lanes' own notes)."""
    rows = mass_check_rows(params, parts)
    t = mass_totals(params, parts)
    w = max(len(r[0]) for r in rows)
    lines = [f"{'item'.ljust(w)}  {'CAD g':>9}  {'model g':>9}  CAD/model - 1"]
    lines += [f"{r[0].ljust(w)}  {r[1]:>9}  {r[2]:>9}  {r[3]}" for r in rows]
    lines.append(f"{'total'.ljust(w)}  {t['cad_flown_g']:9.3f}  {t['model_g']:9.3f}")
    lines.append(f"CAD total: the flown parts as built. As cut (the BOM's rows, the ribs with their jig tabs) they weigh "
                 f"{t['cad_as_cut_g']:.3f} g: {t['cad_as_cut_g'] - (t['cad_flown_g'] - t['sealer_g']):.3f} g of tabs and of whatever "
                 f"the rows leave out; the D-box's sealer, {t['sealer_g']:.3f} g, is in the total and in no part.")
    lines.append(f"CAD all up: {t['cad_all_up_g']:.3f} g, the flown parts with the model's glue and ballast, less the brace and the wing's "
                 f"screws, which the model counts in its glue: {t['cad_all_up_g'] - t['model_g']:+.3f} g on the model's.")
    model = _model_masses(params)
    extra = f"model total: feather.mass's all-up mass (its items sum to {sum(model.values()) * 1e3:.3f} g)."
    diff = t["model_rows_g"] - t["model_g"]
    if abs(diff) > 5e-4:
        joint = hw.wing_joint_mass[params["wing_construction"]] * 1e3 if any(r[0] == "brace" for r in rows) else 0.0
        extra += (f" The model column sums to {t['model_rows_g']:.3f} g, {diff:+.3f} g: the brace's row takes the "
                  f"joint's allowance ({joint:.3f} g, hardware.wing_joint_mass), which the model counts in its glue"
                  + (f"; {diff - joint:+.3f} g otherwise" if abs(diff - joint) > 5e-3 else "") + ".")
    lines += textwrap.wrap(extra, 116)
    lane_notes = {}
    builtup = _lane("builtup")
    if builtup is not None and hasattr(builtup, "mass_reasons"):
        lane_notes.update(builtup.mass_reasons(params))
    for _, text in _lane_mass_notes(params):
        for ln in text:
            head, _, why = ln.partition(": ")
            lane_notes.setdefault(head.strip(), why)
    lines.append("Differences over 2%, and why:")
    lines += [f"{r[0]}: {r[4] or lane_notes.get(r[0]) or MASS_REASONS.get(r[0], 'not explained')}" for r in rows if _over(r)]
    return "\n".join(lines) + "\n"


def sheet_mass(params, perf, ctx):
    rows = mass_check_rows(params, ctx["parts"])
    page = Page("Mass and CG", LETTER, "none")
    page.heading("Mass and CG: the drawn parts against the mass that the design was sized with, item by item",
                 "Model: the design's own estimate of each item, from its size along the span.\nCAD: the drawn parts, both halves; the ribs less their jig tabs. Blank: not in that source.")
    cad_total = sum(float(r[1]) for r in rows if r[1])
    model = d.make_design(params).mass_props_TOGW
    shown = [["\n".join(textwrap.wrap(PLAIN.get(r[0], r[0]), 44)), *r[1:4]] for r in rows]
    shown = [[ln, *(q[1:] if k == 0 else [""] * 3)] for q in shown for k, ln in enumerate(q[0].split("\n"))]  # Long names on two lines
    bottom = _table(page, (EDGE, page.top - 0.65), ["item", "CAD g", "model g", "CAD/model - 1"], shown, words=(0,))
    over = [r for r in rows if _over(r)]
    t = mass_totals(params, ctx["parts"])
    lines = [f"Totals: the CAD's parts {cad_total:.2f} g. With the model's glue, {(_model_masses(params).get('glue', 0)) * 1e3:.2f} g, and ballast, less the brace and the wing's screws, which that glue holds, "
             f"the CAD's all-up mass is {t['cad_all_up_g']:.2f} g. The model's is {t['model_g']:.2f} g: the airplane's mass on the other sheets. (The bill adds up its own rows, without the glue.)",
             f"CG (model): x {model.x_cg * MM:.1f}, z {model.z_cg * MM:.1f} mm; neutral point x {perf['x_np'] * MM:.1f} mm; static margin {perf['static_margin']:.1%} of the mean chord "
             "at the design speed. The design page has the least of all speeds, which is lower.",
             *_allowances(params)]
    notes = _lane_mass_notes(params)
    x_why = EDGE + _table_width(["item", "CAD g", "model g", "CAD/model - 1"], shown) + 0.4  # The reasons go beside the table
    room = int((page.size[0] - EDGE - x_why) / CHAR) - 6
    why = []
    if over:
        why.append("Differences over 2%, and why:")
        below = [r[0] for r in over if notes and not r[4]]
        why += [f"- {PLAIN.get(r[0], r[0])}: {_why(r)}" for r in over if r[0] not in below]
        if below:
            why.append(f"- {', '.join(PLAIN.get(k, k) for k in below)}: next")
    if ctx["standin"]:
        why.append("Stand-in parts (no CAD lane's module yet): simplified, and some groups (riblets, rib caps) missing.")
    for title, text in notes:
        why += ["", f"{title}:", *(f"- {ln}" for ln in text)]
    pages, y = [page], bottom - 0.15
    for ln in [w for ln in lines for w in textwrap.wrap(ln, int((x_why - 0.3 - EDGE) / CHAR), subsequent_indent="  ")]:  # Under the table, the reasons beside both
        page.text((EDGE, y), ln)
        y -= LINE
    x, y = x_why, page.top - 0.65
    for ln in [w for ln in why if ln for w in (textwrap.wrap(ln, room, subsequent_indent="  ") or [""])]:
        if y < page.bottom + LINE:
            page = Page("Mass and CG (continued)", LETTER, "none")
            page.heading("Mass and CG (continued)")
            pages.append(page)
            x, y = EDGE, page.top - 0.5
        page.text((x, y), ln)
        y -= LINE
    return pages


def _lane_mass_notes(params) -> list:
    """[(title, lines)]: the CAD lanes' own explanations of their mass checks (builtup.mass_reasons of the differences
    over 2%, cores.mass_notes)."""
    out = []
    builtup, cores = _lane("builtup"), _lane("cores")
    if builtup is not None and hasattr(builtup, "mass_reasons") and hasattr(builtup, "mass_check"):
        why = builtup.mass_reasons(params)
        out.append(("Wing structure", [f"{PLAIN.get(g, g)}: {why[g]}" for g, cad, model in builtup.mass_check(params)
                                                             if g in why and abs(cad - model) > 0.02 * model]))
    if cores is not None and hasattr(cores, "mass_notes") and params["wing_construction"] in FOAM:
        out.append(("Foam cores and skins", list(cores.mass_notes(params))))
    return out


def _allowances(params) -> list:
    """The mass model's allowances that no CAD part has, with their values (feather.mass, feather.hardware)."""
    kind = params["wing_construction"]
    model = _model_masses(params)
    wing_g = sum(v for k, v in model.items() if k.startswith("wing_")) * 1e3
    out = [f"In the airplane's mass and in no drawn part: glue, the expected growth, {model['glue'] * 1e3:.2f} g = {hw.wing_glue_fraction[kind]:.0%} of the wing's "
           f"{wing_g:.2f} g + {hw.wing_joint_mass[kind] * 1e3:.2f} g at the wing's joint + {hw.airframe_extras_mass * 1e3:.2f} g of small parts in the pod and the tail + {hw.wear_tape_mass * 1e3:.2f} g of clear tape where it touches the ground. "
           "Weigh each part as you go"]
    out.append(f"Ballast {model.get('ballast', 0.0) * 1e3:.2f} g. The mass has no margin beyond the glue")
    return out


def sheet_notes(params, perf, ctx):
    sv = con.settings_of(params)
    kind = sv.construction
    page = Page("Notes", LETTER, "none")
    page.heading("Notes: materials, adhesives, build sequence, numbers to check")
    mats = [f"Balsa {hw.balsa_density:.0f} kg/m^3 (ribs {sv.rib_sheet * MM:.3g} mm, web {sv.web_sheet * MM:.3g} mm"
            + (f", riblets and gussets {sv.riblet_sheet * MM:.3g} mm, D-box {sv.dbox_sheet * MM:.3g} mm" if kind in ("A", "A'") else "") + ")",
            f"Spar caps: carbon {sv.cap_stock}; trailing edge: carbon {sv.te_strip}" if kind in RIBBED else f"Spar caps: carbon {sv.cap_stock}",
            ]
    core, skin = params.get("vtail_core") or "balsa", hw.vtail_skins.get(params.get("vtail_skin"))
    mats.append(f"V-tail {geo.vtail_sheet_text(params)}"
                + (f": core {hw.vtail_cores[core]['density']:.0f} kg/m^3, each skin one ply of {bom.cloth(params['vtail_skin'], full=True)}, {skin['areal_density'] * 1e3:.0f} g/m^2 as cured"
                   if skin else ""))
    if kind in RIBBED:
        mats.append(f"Mylar film {sv.mylar * 1e6:.1f} um, heat-shrunk; rib caps carbon {hw.rib_cap_width * MM:.2g} x "
                    f"{params['rib_cap_thickness'] * MM:.2g} mm")
    if kind in FOAM:
        mats.append(f"Foam {sv.foam} {hw.foam_cores[sv.foam]['density']:.0f} kg/m^3; skin one ply of {bom.cloth('carbon_tissue' if kind == chr(66) + chr(39) else 'glass', full=True)}, "
                    f"{sv.skin['areal_density'] * 1e3:.0f} g/m^2 and {sv.skin['thickness'] * MM:.3g} mm as cured")
    adhesives = ["Thin CA: caps to web, ribs to caps, rib caps; aliphatic (Titebond) for balsa joints" + (" and the D-box's sheets" if kind in ("A", "A'") else ""),
                 f"Slow epoxy, abraded surfaces: the dihedral brace to the caps, whose bond carries the wing ({_lane('builtup').brace_note(params)})" + ("; and the bottom rib caps' front ends to the joint strips" if kind in ("A", "A'") else ""),
                 *(["Laminating epoxy for the skins" + (" (vacuum-bagged on Mylar)" if kind not in RIBBED else "")] if skin or kind in FOAM else []),
                 *([f"Heat-activated adhesive under the film (its {hw.mylar_adhesive_areal_density * 1e3:.0f} g/m^2 is in the film's mass)"] if kind in RIBBED else [])]
    if kind in ("A", "A'"):
        adhesives.append(f"One thin coat of clear nitrate dope on the bare D-box, {hw.dbox_sealer_areal_density * 1e3:.0f} g/m^2 dry (judged): "
                         f"{_lane('builtup').sealer_mass(params) * 1e3:.2f} g, in the D-box's mass")
    check, widths = to_check_rows(kind, ctx["standin"]), (44, 28, 46, 40)
    if perf and "aft_moment_ultimate" in perf and kind in ("A", "A'"):  # What the wing bears the other way, beside the row on fore and aft
        q, k = repairs.loads(params, perf), next(k for k, row in enumerate(check) if row[0].startswith("a push on a wing's tip"))
        check.insert(k + 1, ["a push on a wing's tip, up or down", f"{repairs.rounded(q['tip'])} g break the outer spar, {repairs.rounded(q['root'])} g the root joint", "computed, from the spar's and the joint's own margins", "never lift or press it by a tip"])
    judged = [head := _columns([["what", "value", "why", "what to do"]], widths)[0], *_columns(check, widths)]
    if ctx["standin"]:
        judged.append(f"Stand-in parts (feather.drawings.standin; the CAD lanes' modules absent): tabs {standin.TAB_WIDTH:g} mm "
                      f"wide at {standin.TAB_X[0]:.0%} and {standin.TAB_X[1]:.0%} chord (H: 15% and 85% of the tail); no "
                      "notches or seats. NOT FOR BUILDING.")
    pages = [page]
    y = page.top - 0.5
    for title, items in (("Materials", mats), ("Adhesives (judged: usual practice)", adhesives),
                         ("Printing the parts that fly", sequence.print_settings(params, perf)),
                         *((f"Build sequence {n + 1}: {title}", [f"{n + 1}.{i + 1} {step}" for i, step in enumerate(steps)])
                           for n, (title, steps) in enumerate(sequence.build_sequence(params, perf, ctx.get("sheets"), ctx.get("hands_off")))),
                         ("Judged, not measured: what to check yourself", judged)):
        for j, it in enumerate([None] + items):
            lines = [title] if it is None else it if isinstance(it, list) else textwrap.wrap(it, int(page.width / CHAR) - 8)
            if y - LINE * len(lines) < page.bottom:  # Run on to another sheet
                page = Page(f"Notes: {title[0].lower() + title[1:]}", LETTER, "none")
                page.heading(f"Notes: {title[0].lower() + title[1:]}" + (" (continued)" if it is not None else ""))
                pages.append(page)
                y = page.top - 0.5
            for k, ln in enumerate(lines):
                page.text((EDGE + (0.15 if k and not isinstance(it, list) else 0), y), ln, weight="bold" if it is None or it is head else "normal")
                y -= LINE
        y -= 0.5 * LINE
    return pages


def sheet_repairs(params, perf, ctx):
    """What breaks, at what load, what then, and how to repair it (`feather.repairs`)."""
    if params["wing_construction"] not in ("A", "A'") or "aft_moment_ultimate" not in perf or "stall_alpha" not in perf:
        return []
    title = "Repairs: what breaks, at what load, and what to do"
    page = Page("Repairs", TABLOID, "none")
    page.heading(title, "Loads in grams on a kitchen scale, computed; how often (in a season of about 40 outings), times and what a break does in flight are judged.")
    pages, y, chars = [page], page.top - 0.6, int(page.width / CHAR)
    widths = [15, 0, 13, 32, 54, 54, 14, 11]
    widths[1] = chars - sum(widths) - 2 * (len(widths) - 1)
    added = lambda r: "0" if r["grams"] is None else f"{r['grams']:.2f}" + (f" + {r['ballast']:.2f}" if r["ballast"] > 0.05 else "")  # noqa: E731
    rows = [["what", "what breaks it", "how often", "what then", "at the field", "at home", "time", "adds [g]"],
            *([r["part"], r["cause"], r["often"], r["then"], r["field"] or "Do not fly", r["home"], r["time"], added(r)] for r in repairs.table(params, perf))]
    listed = [("Before each flight", repairs.checks(params)), ("What is glued to the boom, and how it comes off", repairs.taking_apart(params)), ("Any repair", repairs.notes(params)),
              ("In the airplane's box", ["; ".join(f"{what} ({n})" for what, n in repairs.kit(params)), repairs.keep(params)])]
    blocks = [(k == 0, c) for k, c in enumerate(_columns(rows, widths))]
    blocks.append((False, ["Adds: what the repair weighs, and after a + the nose ballast it asks for."]))
    for head, items in listed:
        blocks.append((True, ["", head]))
        blocks += [(False, textwrap.wrap("- " + it, chars - 4, subsequent_indent="  ")) for it in items]
    for bold, lines in blocks:
        if y - LINE * len(lines) < page.bottom:
            page = Page("Repairs (continued)", TABLOID, "none")
            page.heading("Repairs (continued)")
            pages.append(page)
            y = page.top - 0.5
        for ln in lines:
            page.text((EDGE, y), ln, weight="bold" if bold else "normal")
            y -= LINE
        y -= 0.35 * LINE
    return pages


def sheet_details(params, perf, ctx):
    """The detail sheets (`feather.drawings.details`), of the CAD lanes' parts."""
    if ctx["standin"]:
        return []
    from feather.drawings import details  # (Here: it draws with this module's pages)

    return [page for f in (details.sheet_pod_sections, details.sheet_propeller, details.sheet_wing_mount, details.sheet_root_joint, details.sheet_rib_joint, details.sheet_edge_strips, details.sheet_tail_linkage, details.sheet_jig_section)
            for page in f(params, perf, ctx)]


SHEETS = [sheet_general, sheet_plan, sheet_ribs, sheet_sections, sheet_spar, sheet_foam, sheet_vtail, sheet_pod,
          sheet_details, sheet_tooling, sheet_bom, sheet_mass, sheet_notes, sheet_repairs]


def make_package(params: dict, perf: dict, parts: list, path, source: str = "<params>", standin_parts: bool = False,
                 png: bool = True, hands_off: dict | None = None) -> list[Path]:
    """
    Draws the design's package from its `params`, its `perf` (`feather.design.analyze`'s outputs) and its `parts`
    (every module's, mm), and writes `path` (.pdf) and a PNG per sheet beside it (<stem>_<nn>.png). Returns the paths.
    `source`: the params file, named in the title blocks; `standin_parts`: whether the parts are stand-ins (the notes
    say so); `hands_off`: what the simulator found of the design (<design>.hands_off.json), for the steps.
    """
    path = Path(path).with_suffix(".pdf")
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = dict(design=Path(source).stem if source != "<params>" else "design", name=drawing.plain_name(params),
                date=datetime.date.today().isoformat(),
                commit=git_commit(), standin=standin_parts)
    ctx = dict(parts=parts, meta=meta, standin=standin_parts, hands_off=hands_off)
    pages = []
    for f in SHEETS:
        ctx["sheets"] = {p.title: k + 1 for k, p in reversed(list(enumerate(pages)))}  # The first of each title, for the notes, which come last
        pages += f(params, perf, ctx)
    out = [path]
    with PdfPages(path) as pdf:
        for i, page in enumerate(pages):
            page.title_block(i + 1, len(pages), meta, left=getattr(page, "block_left", False))
            pdf.savefig(page.fig)
            if png:
                p = path.with_name(f"{path.stem}_{i + 1:02d}.png")
                page.fig.savefig(p, dpi=drawing.DPI)
                out.append(p)
            plt.close(page.fig)
    return out


def main(argv=None):
    import json

    argv = sys.argv[1:] if argv is None else argv
    src = Path(argv[0])
    out_dir = Path(argv[1]) if len(argv) > 1 else Path("build/drawings")
    params = d.load_params(src)
    perf_path = src.with_suffix(".performance.json")
    perf = json.loads(perf_path.read_text()) if perf_path.exists() else d.analyze(params)[1]
    parts, stand = package_parts(params)
    for p in make_package(params, perf, parts, out_dir / src.stem, source=str(src), standin_parts=stand):
        print(p)


if __name__ == "__main__":
    main()
