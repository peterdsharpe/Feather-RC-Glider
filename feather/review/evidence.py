"""
How good the aerodynamic methods are where Feather flies: NeuralFoil against XFoil on the wing's own sections, both against UIUC's wind tunnel at
the lowest Reynolds numbers that it measured, and the lifting line of the wing's induced drag against AVL and a vortex lattice. `compute` needs
XFoil (`validation.XFOIL_COMMAND`), AVL (`AVL_COMMAND`), and the network for the tunnel's data.
"""

import io
import os
import re
import tempfile
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import aerosandbox as asb
import numpy as np

from feather import design as d
from feather import geometry as geo
from feather import hardware as hw
from feather import transition
from feather.analysis import validation
from feather.review import aero

AVL_COMMAND = os.environ.get("AVL", "avl")  # https://web.mit.edu/drela/Public/web/avl/, 3.40
LSAT = "https://m-selig.ae.illinois.edu/pd/pub/lsat/volume{:02d}.zip"  # Selig and others, Summary of Low-Speed Airfoil Data, volumes 1 to 6
ALPHAS = np.arange(-4.0, 14.01, 0.25)
SPEEDS = (1.85, 2.33, 3.3, 4.7)  # [m/s] For `scatter`: the inner tip in the turn, least sink, and two of the speeds that the optimizer checked


def both(airfoil, Re: float, n_crit: float = 9.0, xtr_lower: float = 1.0, alphas=ALPHAS) -> tuple:
    """The polars of XFoil and of NeuralFoil as the design uses it ("medium"), at the angles at which XFoil converges."""
    r = validation.compare_airfoil(airfoil, Re, re_factors=(1.0,), n_crits=(n_crit,), alphas=alphas, xtr_lower=xtr_lower)[0]
    return r["xfoil"], r["neuralfoil_medium"]


def to_stall(CL) -> slice:
    """The points from the lowest lift up to the first maximum after which it falls by 5%, as `performance.stall` takes it."""
    CL = np.asarray(CL, dtype=float)
    past = np.flatnonzero(CL < np.maximum.accumulate(CL) - 0.05 * np.abs(np.maximum.accumulate(CL)))
    past = past[CL[past] > 0.3]
    return slice(0, int(np.argmax(CL[: past[0] if len(past) else len(CL)])) + 1)


def drag_at(polar: dict, cl, alpha, within: float = np.inf) -> np.ndarray:
    """The drag at each lift `cl`, where the polar's lift curve passes it nearest to the angle `alpha` [deg]: it can pass it more than once, where the
    lift jumps as the laminar bubble closes. NaN where it never does `within` so many degrees."""
    x, CL, CD = (np.asarray(polar[k], dtype=float) for k in ("alpha", "CL", "CD"))
    out = []
    for c, a in zip(np.atleast_1d(cl), np.atleast_1d(alpha)):
        i = np.flatnonzero((CL[:-1] - c) * (CL[1:] - c) <= 0)
        i = i[np.diff(x)[i] < 1.01]  # Not across angles at which XFoil did not converge
        if not len(i):
            out.append(np.nan)
            continue
        part = (c - CL[i]) / np.where(CL[i + 1] == CL[i], 1, CL[i + 1] - CL[i])
        k = int(np.argmin(np.abs(x[i] + part * np.diff(x)[i] - a)))
        near = abs(x[i[k]] + part[k] * (x[i[k] + 1] - x[i[k]]) - a) <= within
        out.append(CD[i[k]] + part[k] * (CD[i[k] + 1] - CD[i[k]]) if near else np.nan)
    return np.array(out)


def each(function, cases) -> list:
    """`function` of each case, a few XFoils at once."""
    with ThreadPoolExecutor(int(os.environ.get("XFOILS", 3))) as pool:
        return list(pool.map(function, cases))


##### On Feather's own sections


class _Record(transition._TransitionStack):
    """`stack`, which keeps what NeuralFoil was last asked of its strips, and its answer."""

    def __init__(self, stack, last: dict):
        self.__dict__.update(stack.__dict__)
        self._last = last

    def _get_lift_with_derivatives(self, *args, **kwargs):
        return None  # As `performance._ErringStack`

    def get_aero_from_neuralfoil(self, **kwargs):
        aero_ = super().get_aero_from_neuralfoil(**kwargs)
        self._last.update(i=self._indices, alpha=kwargs["alpha_deg"], Re=kwargs["Re"], cl=aero_["CL"], cd=aero_["CD"])
        return aero_


def strips_of(design, glide: dict, bank: float = 0.0) -> tuple:
    """What NeuralFoil gives of the strips of (the wing, the V-tail) in a trimmed glide, as AeroBuildup asks it: angle of attack [deg], Reynolds number, c_l and
    c_d; with each strip's place along the half-span (negative: the left half) and the sink rate that its drag makes [m/s]. In a straight glide the left half's are
    the right one's."""
    op, airplane, *_ = aero.flow(design, glide, bank)
    last, kept = {}, {}

    class Recording(transition.OpenBottomBuildup):
        def _get_wing_strips(self, wings):
            strips = super()._get_wing_strips(wings)
            strips.airfoils = _Record(strips.airfoils, last)
            kept["strips"] = strips
            return strips

    parts, strips = transition.wing_analysis(design.params, Recording, model_size="medium")(airplane, op).run()["wing_aero_components"], kept["strips"]
    along = np.array(op.compute_freestream_velocity_geometry_axes(), dtype=float)
    n_wing = len(parts[0].sectional_loads)
    found = {k: np.asarray(last[k], dtype=float) for k in ("alpha", "Re", "cl", "cd")}
    out = []
    for first, part, span, dihedral in ((0, parts[0], design.params["span"] / 2, "wing_dihedral"), (n_wing, parts[1], design.params["vtail_panel_span"], "vtail_dihedral")):
        own = (last["i"] >= first) & (last["i"] < first + len(part.sectional_loads))
        i = np.asarray(last["i"])[own]
        xyz = np.array([part.sectional_loads[k - first][1] for k in i], dtype=float)
        speed = np.linalg.norm(along + np.array(op.compute_rotation_velocity_geometry_axes(xyz)), axis=1)
        drag = 0.5 * float(op.atmosphere.density()) * speed**2 * np.asarray(strips.area)[i] * found["cd"][own]
        both_halves = 1 if bank else 2
        out.append(dict({k: v[own] for k, v in found.items()}, eta=(xyz[:, 1] + float(design.mass_props_TOGW.y_cg)) / span / np.cos(np.radians(design.params[dihedral])),
                        sink=both_halves * drag * speed / (design.mass_props_TOGW.mass * 9.81)))
    return tuple(out)


def with_xfoil(design, glides: dict) -> dict:
    """{glide: its strips of the wing, and straight ahead of the tail, each with the `ratio` of XFoil's drag to NeuralFoil's at the c_l and the Reynolds number that it flies at,
    each code at its own angle for that lift, XFoil's within 2 deg of the strip's (past that it is another branch, stalled); and `more`, what XFoil's drag would add to the sink rate [m/s] over the strips where it is known}. The flaps (the
    wing's aft flex, a third of a degree, and the ruddervators) are in the lift, not in the sections compared."""
    x, stations = transition.lower_transition(design.params), geo.wing_stations(design.params)

    def ratio(case):
        section, Re, n_crit, lower, cl, alpha = case
        xf, nf = both(section, Re, n_crit, lower, np.arange(0.0, 11.01, 0.25))
        return float((drag_at(xf, cl, alpha, within=2) / drag_at(nf, cl, alpha, within=2))[0])

    out = {}
    for name, (glide, bank, n_crit) in glides.items():
        wing, tail = strips_of(design, glide, bank)
        nearest = [design.air_sections[int(np.argmin(np.abs(stations - abs(e))))] for e in wing["eta"]]
        out[name] = dict(
            wing=dict(wing, ratio=each(ratio, [(s, Re, n_crit, x, cl, a) for s, Re, cl, a in zip(nearest, wing["Re"], wing["cl"], wing["alpha"])])),
            **({} if bank else dict(tail=dict(tail, ratio=each(ratio, [(geo.vtail_section(design.params, float(design.vtail.mean_aerodynamic_chord())), Re, hw.vtail_section_n_crit, 1.0, abs(cl), abs(a)) for Re, cl, a in zip(tail["Re"], tail["cl"], tail["alpha"])])))))  # Symmetric
        for part in out[name].values():
            r = np.array(part["ratio"])
            known = np.isfinite(r)
            part.update(known=float(np.sum(part["sink"][known]) / np.sum(part["sink"])), total=float(np.sum(part["sink"])), more=float(np.sum(((r - 1) * part["sink"])[known])))
    return out


def scatter(design) -> list:
    """NeuralFoil and XFoil at many points: five of the wing's sections, at the Reynolds numbers between its slowest and its fastest strip, in
    ordinary and very smooth air, from no lift to just past the stall. [eta, Re, n_crit, alpha, XFoil's c_l and c_d, NeuralFoil's]"""
    x, stations, chords = transition.lower_transition(design.params), geo.wing_stations(design.params), d.air_chords(design.params)
    cases = [(int(np.argmin(np.abs(stations - eta))), V, n_crit) for eta in (0.0, 0.3, 0.55, 0.8, 1.0) for V in SPEEDS for n_crit in (9.0, 11.0)]

    def points(case):
        i, V, n_crit = case
        Re = float(asb.OperatingPoint(velocity=V).reynolds(chords[i]))
        xf, nf = both(design.air_sections[i], Re, n_crit, x, np.arange(-3, 12.01, 0.5))
        part = to_stall(xf["CL"])
        return [[float(stations[i]), Re, n_crit, *map(float, q)] for q in zip(*(p[part] for p in (xf["alpha"], xf["CL"], xf["CD"], nf["CL"], nf["CD"])))]

    return sum(each(points, cases), [])


def flat_panel(params: dict, chord: float) -> asb.Airfoil:
    """The V-tail's panel as it is cut (feather.cad.tail): flat, its nose round, its rear sanded off over the last 10 mm."""
    from feather.cad import tail

    half, rear, edge = geo.vtail_sheet_thickness(params) / 2 / chord, 1 - tail.te_taper / 1e3 / chord, tail.te_thickness / 2e3 / chord + (geo.vtail_sheet_thickness(params) - params["vtail_sheet_thickness"]) / 2 / chord
    a = np.linspace(0, np.pi / 2, 14)
    x = np.concatenate([half * (1 - np.cos(a)), np.linspace(half, rear, 40)[1:], np.linspace(rear, 1, 12)[1:]])
    z = np.concatenate([half * np.sin(a), np.full(39, half), np.linspace(half, edge, 12)[1:]])
    return asb.Airfoil("V-tail panel", coordinates=np.concatenate([np.stack([x, z], 1)[::-1], np.stack([x, -z], 1)[1:]]))


def tail_panel(design, glide: dict) -> dict:
    """The design's stand-in for the V-tail's panels, `geometry.vtail_airfoil`, against the panel as it is cut, in XFoil and in NeuralFoil, at the mean chord and its Reynolds
    number in the straight `glide`; and what the panel's drag would add to the sink rate [m/s] at the strips' lift, over the `known` share of the tail's drag that
    the panel can carry by XFoil."""
    _, strips = strips_of(design, glide)
    chord, Re = float(design.vtail.mean_aerodynamic_chord()), float(np.median(strips["Re"]))
    angles, panel = np.arange(0.0, 12.01, 0.5), flat_panel(design.params, chord)
    found = {name: dict(zip(("xfoil", "neuralfoil"), both(a, Re, alphas=angles))) for name, a in (("model", geo.vtail_airfoil), ("panel", panel))}
    ratio = drag_at(found["panel"]["xfoil"], np.abs(strips["cl"]), np.zeros(len(strips["cl"]))) / drag_at(found["model"]["xfoil"], np.abs(strips["cl"]), np.abs(strips["alpha"]))
    known = np.isfinite(ratio)
    sheet = geo.vtail_sheet_thickness(design.params) / np.array(design.params["vtail_chords"])
    return dict(Re=Re, chord=chord, thickness=[float(sheet.min()), float(sheet.max())], model=float(geo.vtail_airfoil.max_thickness()), cl=[float(np.min(np.abs(strips["cl"]))), float(np.max(np.abs(strips["cl"])))],
                known=float(np.sum(strips["sink"][known]) / np.sum(strips["sink"])), more=float(np.sum(((ratio - 1) * strips["sink"])[known])), total=float(np.sum(strips["sink"])),
                polars={name: {code: {k: q[k].round(5) for k in ("alpha", "CL", "CD")} for code, q in pair.items()} for name, pair in found.items()})


##### In the wind tunnel


def _runs(text: str, kind: str):
    """(airfoil, comment, Reynolds number, rows) of each run in one of LSAT's files of lift or drag."""
    for block in re.split(r"(?=Airfoil:)", text)[1:]:
        name, comment = block.splitlines()[0][8:].strip(), re.search(r"Comment:(.*)", block)
        for run in re.split(r"Average Reynolds #:", block)[1:]:
            lines = run.split("\n")
            rows = [[float(x) for x in line.split()[:3]] for line in lines if re.match(r"\s*-?\d+\.\d+\s+-?\d+\.\d+\s+-?\d+\.\d{4}", line)]
            yield name, comment.group(1).strip() if comment else "", float(lines[1]), np.array(rows)


def tunnel_runs(Re_max: float = 65e3) -> list:
    """UIUC's drag polars of plain airfoils, no flap and no trip, whose coordinates AeroSandbox has."""
    known = {re.sub(r"(sm)?$", "", re.sub(r"[^a-z0-9]", "", q.stem.lower()), count=1): q.stem for q in sorted(Path(asb.__path__[0]).glob("geometry/airfoil/airfoil_database/*.dat"))}
    out = []
    for volume in range(1, 7):
        with urllib.request.urlopen(urllib.request.Request(LSAT.format(volume), headers={"User-Agent": "Mozilla/5.0"})) as reply:
            files = zipfile.ZipFile(io.BytesIO(reply.read()))
        for path in files.namelist():
            if not re.search(r"DRAG\d+\.TXT$|_drag\.dat$|_drg\.txt$", path) or "/xls" in path:
                continue
            for name, comment, Re, rows in _runs(files.read(path).decode("latin1"), "drag"):
                key = re.sub(r"[^a-z0-9]", "", re.sub(r" \(.*\)$| f[np]0(\.4)?$", "", name).lower())
                plain = re.match(r"clean", comment, re.I) and not re.search(r"trip|sealed|gurney", comment, re.I) and re.search(r"flap = (-?[\d.]+)", comment + " flap = 0", re.I).group(1).rstrip("0").rstrip(".") in ("", "0", "-0.4")
                if plain and key in known and Re < Re_max and len(rows) > 5:
                    out.append(dict(name=name, airfoil=known[key], Re=Re, alpha=rows[:, 0], CL=rows[:, 1], CD=rows[:, 2], volume=volume))
    return out


def against_tunnel() -> list:
    """Each run with XFoil's and NeuralFoil's drag at the lift of each of its points up to 90% of its highest."""
    def compare(run):
        airfoil = asb.Airfoil(run["airfoil"]).to_kulfan_airfoil()
        xf, nf = both(airfoil, run["Re"])
        order = np.argsort(run["alpha"])
        alpha, CL, CD = (run[k][order] for k in ("alpha", "CL", "CD"))
        use = (CL > 0.2) & (CL < 0.9 * np.max(CL)) & (np.arange(len(CL)) < np.argmax(CL))
        highest = {k: float(np.max(q["CL"])) for k, q in (("xfoil", xf), ("neuralfoil", nf))}
        return dict(name=run["name"], volume=run["volume"], Re=run["Re"], thickness=float(airfoil.max_thickness()), camber=float(airfoil.max_camber()), alpha=alpha, CL=CL, CD=CD,
                    used=use.astype(float), xfoil=drag_at(xf, CL, alpha), neuralfoil=drag_at(nf, CL, alpha), CL_max=dict(tunnel=float(np.max(CL)), **highest),
                    polars={k: {q: p[q].round(5) for q in ("alpha", "CL", "CD")} for k, p in (("xfoil", xf), ("neuralfoil", nf))} if run["name"] in SHOWN else None)

    return each(compare, tunnel_runs())


SHOWN = ("Goe 417a", "AG12", "AG16", "E387 (C)")  # Whose polars are drawn


##### The wing in three dimensions


def _avl(wing, op, CL: float, Cl: float, xyz_ref, strips: int = 4) -> dict:
    """AVL on `wing` alone in the flight `op`, at the lift coefficient `CL` and the rolling moment `Cl` (body axes), which a roll rate makes: it acts as the twist of
    `handling.induced_drag`, from tip to tip. With `strips` a panel between two stations: the induced drag coefficient in the Trefftz plane, and along the
    right half y [m] and c c_l [m]."""
    wing.analysis_specific_options = {asb.AVL: dict(wing_level_spanwise_spacing=False, chordwise_resolution=10)}
    for xsec in wing.xsecs:
        xsec.analysis_specific_options = {asb.AVL: dict(spanwise_resolution=strips, spanwise_spacing="uniform")}
    with tempfile.TemporaryDirectory() as folder:
        out = asb.AVL(asb.Airplane(wings=[wing], xyz_ref=list(xyz_ref)), op, avl_command=AVL_COMMAND, working_directory=folder, timeout=60).run(run_command=f"a c {CL:.6f}\nr rm {Cl:.6f}\nx\nfs strips.txt")
        text = (Path(folder) / "strips.txt").read_text().split("Surface # 2")[0]
    rows = np.array([[float(x) for x in line.split()] for line in text.splitlines() if re.match(r"\s*\d+(\s+-?\d*\.\d+(E[+-]?\d+)?){14}\s*$", line)])
    return dict(CL=float(out["CL"]), CDi=float(out["CDff"]), y=rows[:, 2], ccl=rows[:, 6])


def in_three_dimensions(design, glides: dict) -> dict:
    """The induced drag of the wing alone, bent and twisted as it flies, at the lift and the rolling moment that it carries, as its span efficiency on the span from
    tip to tip: by the design's lifting line, AVL, and, straight ahead, AeroSandbox's vortex lattice."""
    p, out = design.params, {}
    flat, mass = p["span"] * np.cos(np.radians(p["wing_dihedral"])), design.mass_props_TOGW
    for name, (glide, bank, _) in glides.items():
        op, airplane, twist, camber = aero.flow(design, glide, bank)
        wing = geo.make_wing(p, twist=twist, deflection=d.bend(d.wing_structure_of(p), mass.mass * 9.81), airfoils=design.air_sections, camber=camber, air_chords=d.air_chords(p))
        q, s = float(op.dynamic_pressure()), float(wing.area())
        in_trim = transition.wing_analysis(p, model_size="medium")(airplane, op).run()["wing_aero_components"][0]
        CL, Cl = float(in_trim.L) / q / s, -float(in_trim.M_g[0]) / q / s / float(wing.span())
        line, mine = aero.loading(design, glide, bank, strips_per_panel=4), aero.build_up(design, glide, bank)["e"]

        def e(CL, CDi):
            return CL**2 * s / (np.pi * flat**2 * CDi)

        avl = _avl(wing, op, CL, Cl, mass.xyz_cg)

        def lattice(alpha):
            at = op.copy()
            at.alpha_deg = alpha
            r = asb.VortexLatticeMethod(asb.Airplane(wings=[wing]), at, spanwise_resolution=4, chordwise_resolution=8).run()
            return float(r["CL"]), float(r["CD"])

        if not bank:  # At the same lift, which is nearly linear in the angle
            (low, _), (high, _) = lattice(0.0), lattice(5.0)
            vlm = lattice(5 * (CL - low) / (high - low))
        out[name] = dict(speed=float(op.velocity), CL=CL, lifting_line=mine, avl=e(avl["CL"], avl["CDi"]), vortex_lattice=None if bank else e(*vlm),
                         load=dict(avl=dict(eta=avl["y"] / (flat / 2), ccl=avl["ccl"]), line=dict(eta=line["eta"], ccl=line["cl"] * line["chord"])))
    return out


def sections_at_the_lifting_lines_lift(design, glide: dict, bank: float = 0.0, flight_Re: bool = False) -> float:
    """The sink rate [m/s] that the wing sections' drag would make at the lift coefficients of the lifting line, which fall off at the tips, and the Reynolds numbers of
    the air that each meets. AeroBuildup, in the design's drag, has neither: no fall toward the tips, and in a turn every section at the airplane's own speed
    (`flight_Re`)."""
    line, stations = aero.loading(design, glide, bank), geo.wing_stations(design.params)
    nu = float(asb.Atmosphere().kinematic_viscosity())
    eta = np.abs(line["eta"])
    near = np.abs(stations[:, None] - eta).argmin(axis=0)
    angles, speed = np.arange(-4.0, 12.01, 0.25), np.asarray(line["Re"]) * nu / line["chord"]
    cd = []
    for i, cl, chord, Re in zip(near, line["cl"], line["chord"], line["Re"]):
        nf = design.air_sections[i].get_aero_from_neuralfoil(alpha_deg=angles, Re=glide["speed"] * chord / nu if flight_Re else Re, xtr_lower=transition.lower_transition(design.params), model_size="medium")
        cd.append(drag_at(dict(alpha=angles, CL=nf["CL"], CD=nf["CD"]), cl, 4.0)[0])
    edges = np.unique(np.round(np.concatenate([[0], np.cumsum(np.repeat(np.diff(stations) / 2, 2))]), 9))
    width = np.interp(eta, (edges[1:] + edges[:-1]) / 2, np.diff(edges)) * design.params["span"] / 2
    assert abs(np.sum(width) / design.params["span"] - 1) < 1e-6
    return float(np.sum(0.5 * asb.Atmosphere().density() * speed**3 * line["chord"] * width * np.array(cd)) / (design.mass_props_TOGW.mass * 9.81))


def compute(params: dict, perf: dict) -> dict:
    design = d.make_design(params)
    bank = d.Settings().turn_bank_angle
    glides = dict(min_sink=(aero.design_glide(perf), 0.0, 9.0), turn=(aero.design_glide(perf, "turn_"), bank, 9.0))
    fastest = {k: perf[f"envelope_{k}s"][-1] for k in ("speed", "alpha", "elevator", "gamma", "sink_rate")}
    return dict(three=in_three_dimensions(design, {**glides, "fastest": (fastest, 0.0, 9.0)}), strips=with_xfoil(design, glides), panel=tail_panel(design, glides["min_sink"][0]), scatter=scatter(design), tunnel=against_tunnel())


def spread(ratio) -> dict:
    """Of many ratios: the median, and the range of the middle 80%."""
    ratio = np.asarray(ratio, dtype=float)
    ratio = ratio[np.isfinite(ratio)]
    return dict(median=float(np.median(ratio)), low=float(np.percentile(ratio, 10)), high=float(np.percentile(ratio, 90)), n=len(ratio))


LIKE_FEATHER = "Goe 417a"  # The tunnel's section nearest to Feather's in thickness and camber
THIN = 0.075  # Thickness over the chord under which a section of the tunnel's counts as like Feather's


def statistics(saved: dict) -> dict:
    """NeuralFoil's drag over XFoil's at the same angle below 90% of the highest lift, and its lift less XFoil's; and in the tunnel, each code's drag over the
    measured at the same lift, and its highest lift over the measured, of all runs, of those at Re 40,000, and of those of `THIN` airfoils."""
    eta, Re, n_crit, alpha, CL, CD, CL_nf, CD_nf = np.array(saved["scatter"]).T
    polar = np.cumsum(np.concatenate([[0], np.diff(alpha) < 0]))
    use = (CL > 0.2) & np.array([CL[i] < 0.9 * np.max(CL[polar == polar[i]]) for i in range(len(CL))])
    runs = [{k: np.array(v, dtype=float) if isinstance(v, list) else v for k, v in run.items()} for run in saved["tunnel"]]
    groups = dict(all=runs, low=[r for r in runs if r["Re"] < 45e3], thin=[r for r in runs if r["thickness"] < THIN])
    like = [r for r in runs if r["name"] == LIKE_FEATHER]
    ratios = np.concatenate([r["neuralfoil"][r["used"] > 0] / r["CD"][r["used"] > 0] for r in like])
    return dict(like=dict(name=LIKE_FEATHER, thickness=like[0]["thickness"], camber=like[0]["camber"], Re=like[0]["Re"], low=float(np.nanmin(ratios)), high=float(np.nanmax(ratios))), codes=dict(drag=spread(CD_nf[use] / CD[use]), lift=spread((CL_nf - CL)[use])), thin=THIN,
                tunnel={g: dict(runs=len(rs), airfoils=sorted({r["name"] for r in rs}), **{code: dict(
                    drag=spread(np.concatenate([r[code][r["used"] > 0] / r["CD"][r["used"] > 0] for r in rs])), CL_max=spread([r["CL_max"][code] / r["CL_max"]["tunnel"] for r in rs]))
                    for code in ("neuralfoil", "xfoil")}) for g, rs in groups.items()})


def data(params: dict, perf: dict, page: dict, saved: dict | None) -> dict | None:
    if saved is None:
        return None
    design = d.make_design(params)
    glides = dict(min_sink=(aero.design_glide(perf), 0.0), turn=(aero.design_glide(perf, "turn_"), d.Settings().turn_bank_angle))
    highest = {name: {code: float(np.max(np.array(q["CL"])[to_stall(q["CL"])])) for code, q in pair.items()} for name, pair in saved["panel"]["polars"].items()}
    return dict(saved, statistics=statistics(saved), panel_highest=highest, lifting_lines_lift={k: dict(own=aero.build_up(design, *q)["sink"]["wing_profile"], there=sections_at_the_lifting_lines_lift(design, *q),
                                                   flight_Re=sections_at_the_lifting_lines_lift(design, *q, flight_Re=True)) for k, q in glides.items()})
