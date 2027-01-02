"""The airplane's mass, part by part: what each item of the mass model is, where its number comes from and how sure it is, what it is made of in the CAD, where it balances,
and where else the page has it (explorer/review/parts.js)."""

import base64
import re

import numpy as np

from feather import blades
from feather import design as d
from feather import geometry as geo
from feather import hardware as hw

GROUPS = {"wing": "Wing", "tail": "Tail", "control": "Control and radio", "propulsion": "Propulsion", "body": "Pod and boom", "allowance": "Allowances"}
# The mass model's items (`feather.mass`): group, its parts in the CAD (group/name of the bill's rows), the step that builds it in (of `drawings.sequence`), its sheets
# (their titles), whether the table of what sizes the structure has it, and its decisions (`feather.review.decisions`)
ITEMS = {
    "wing_spar_caps": ("wing", r"spar_cap/", r"^Slide the bottom spar cap", (r"Spar schedule", r"Detail: root joint"), True, ("spar", "spar-position")),
    "wing_web": ("wing", r"web/", r"^Glue the web pieces", (r"Spar schedule", r"Section at the root"), True, ("spar",)),
    "wing_dbox": ("wing", r"dbox(_ply)?/", r"^Bottom D-box sheets first", (r"Section at the root", r"Wing half plan"), True, ("dbox",)),
    "wing_leading_edge": ("wing", r"le_strip/", r"^Glue the LE strip", (r"Detail: edge strips",), False, ("airfoils",)),
    "wing_ribs": ("wing", r"rib/", r"^Then glue the tails", (r"^Ribs, full size",), True, ("ribs", "rib-bays")),
    "wing_riblets": ("wing", r"riblet/", r"^Glue in the riblets", (r"Wing half plan",), False, ("rib-bays",)),
    "wing_rib_caps": ("wing", r"rib_cap/", r"^Cut two rib caps", (r"Detail: rib joint",), True, ("ribs",)),
    "wing_trailing_edge": ("wing", r"te_strip/", r"^Cut the TE strip", (r"Detail: edge strips",), True, ("trailing-edge",)),
    "wing_covering": ("wing", r"film/", r"^Cover the top aft", (r"Wing half plan",), True, ("film", "open-bottom")),
    "vtail": ("tail", r"(vtail_panel|vtail_skin|hinge)/", r"^Cut a .* blank for each panel", (r"V-tail panel",), True, ("vtail-panels", "vtail-shape", "vtail")),
    "vtail_mount": ("tail", r"(vtail_strap/|printed/vtail_mount)", r"^Glue the panels' tabs", (r"Detail: tail adapter",), True, ()),
    "linkages": ("control", r"(linkage/|printed/(vtail_horn|pushrod_guide))", r"^Cut two 0\.7 mm carbon rods", (r"Detail: tail adapter",), False, ("pushrods", "throws")),
    "brick": ("control", r"(bought/brick|wiring/antenna$)", r"^Brick on the tray", (r"^Pod, full size", r"Detail: pod across"), False, ("brick",)),
    "battery": ("propulsion", r"bought/battery$", r"^Out: throttle shut", (r"^Pod, full size", r"Detail: pod across"), False, ("battery",)),
    "motor": ("propulsion", r"bought/motor$", r"^Bolt the motor to its plate", (r"^Pod, full size", r"Detail: propeller"), False, ("motor-choice", "motor-tilt", "motor")),
    "motor_bolts": ("propulsion", r"bought/motor_bolts", r"^Turn one M2 x 4 bolt", (r"^Pod, full size",), False, ()),
    "propeller": ("propulsion", r"propeller/", r"^Propeller \(sheet", (r"Detail: propeller",), False, ("propeller",)),
    "pod": ("body", r"(printed/(motor_|avionics_|battery_shelf|wing_mount|root_block)|bought/battery_plug|wiring/(brick_lead|cell_lead))", r"^Motor mount on the boom", (r"^Pod, full size", r"Detail: wing mount"), True, ("wing-mount",)),
    "pod_shell": ("body", r"printed/pod_", r"^Shell, bottom half", (r"^Pod, full size", r"Detail: pod across"), False, ()),
    "boom": ("body", r"boom/", r"^Boom: ", (r"General arrangement",), True, ("boom", "tail-arm")),
    "glue": ("allowance", r"(brace|fastening)/", r"^Join, standing", (r"Mass and CG", r"Detail: root joint"), False, ("glue", "brace")),
    "ballast": ("allowance", r"$^", r"^Only if the slide runs out", (), False, ("cg",)),
}
SMALL_PARTS = hw.wing_screws_mass + hw.pod_fastenings_mass + hw.boom_glue_mass  # [kg] As `feather.mass` has them in its glue
BUZZARD, AVIATION = ("https://www.buzzardmodels.com/4gram1spro-brick", "its seller’s page"), ("https://www.modelaviation.com/balsa", "balsa’s grades")


def _texts(params: dict, page: dict) -> dict:
    """{item: (what it is, where the mass comes from: 'weighed', "maker's figure", 'computed' or 'judged', and in words, its source (address, name) or None, its standard error [kg], why
    that much, and what it shares that error with or None)}"""
    settings, mass = page["construction"]["settings"], {q["name"]: q["mass"] for q in page["mass"]["parts"]}
    strip, rod = hw.cap_stocks[settings["cap_stock"]], hw.cap_stocks[hw.leading_edge_rod]
    battery, mm = hw.battery(params), lambda x, n=2: f"{1e3 * x:.{n}f} mm"
    area = mass["vtail"] / params["vtail_areal_density"]
    wing_area = np.trapezoid(params["wing_chords"], geo.wing_breaks(params)) * params["span"]
    wing = sum(m for k, m in mass.items() if k.startswith("wing_"))
    by_strip = hw.carbon_density * strip["area"] / strip["mass_per_length"] - 1
    balsa = (0.15, "A sheet sold as 6 lb/ft³ weighs from 5 to 7, and the D-box, ribs, riblets and web can come from one batch, so their errors add up (judged). Weigh the sheets before cutting", "balsa")
    carbon = (0.10, f"The strip’s sellers list {1e3 * strip['mass_per_length']:.1f} g/m; its section at {hw.carbon_density:.0f} kg/m³ would weigh {100 * by_strip:.0f}% more. Spar caps and trailing edge are of the same strip (judged)", "strip")
    foamed = (0.15, f"Foamed filament prints at {hw.lw_pla_density:.0f} kg/m³ at its lightest, and heavier if the nozzle is cooler, so the error is more likely upward. All foamed prints share it (judged)", "foamed prints")
    sheet = f"the sheet’s volume at {hw.balsa_density:.0f} kg/m³ (6 lb/ft³, light rib stock)"
    from feather.cad import pod

    inches, bought, hinged = pod.in_inches(params), pod.blades_to_buy(params), float(hw.folding_blades_mass * blades.size(params))
    named = f" ({bought[0]['name'].rpartition(' in')[0].replace(' x ', ' × ')} in)" if bought else ""
    skin = hw.vtail_skins[params["vtail_skin"]] if params.get("vtail_skin") else dict(areal_density=0)
    shell = hw.pod_shell_thickness
    return {
        "wing_spar_caps": (f"The spar’s two flanges, above and below the web: pultruded carbon {settings['cap_stock']}, one layer each, from root to tip.", "computed", f"The strip’s length times its listed {1e3 * strip['mass_per_length']:.1f} g/m", None, *carbon),
        "wing_web": (f"Balsa {mm(settings['web_sheet'])} thick between the spar’s caps, its grain upright, and a wedge of hard balsa at the root.", "computed", f"Computed: {sheet}", AVIATION, *balsa),
        "wing_dbox": (f"The closed nose of the wing: balsa sheet {mm(settings['dbox_sheet'])} (1/64 in) thick, above and below, from the leading edge to the spar. It makes the wing stiff in twist." + (f" One ply of 25 g/m² glass, its threads at 45°, lies on {'both sheets' if settings['dbox_glass'] == 'both' else 'the ' + settings['dbox_glass'] + ' one'} from the root to {100 * params['dbox_skin_end']:.0f}% of the half-span." if settings.get("dbox_glass") else ""), "computed", f"Computed: {sheet}, and a coat of dope of {1e3 * hw.dbox_sealer_areal_density:.0f} g/m² (judged)" + (f", or glass and resin of {1e3 * hw.dbox_ply_areal_density:.0f}, as builders weigh it" if settings.get("dbox_glass") else ""), AVIATION, *balsa),
        "wing_leading_edge": (f"A strip of hard balsa, 1.59 mm square, in the D-box’s front corner, and a carbon {hw.leading_edge_rod} let in along the nose against dents.", "computed", f"The strip’s volume at {hw.balsa_density:.0f} kg/m³, and the rod’s listed {1e3 * rod['mass_per_length']:.2f} g/m", None, 0.15, "Hard balsa is denser than the sheet assumed (judged)", None),
        "wing_ribs": (f"Balsa ribs, {mm(settings['rib_sheet'])} (1/16 in) thick, one every {1e3 * params['rib_spacing']:.0f} mm. Each is a nose ahead of the spar and a tail behind it.", "computed", f"Computed: {sheet}. The model spreads the ribs evenly along the span; the CAD has whole ribs with their notches", AVIATION, *balsa),
        "wing_riblets": (f"Ribs of the D-box alone, balsa {mm(settings['riblet_sheet'])} (1/32 in) thick, one piece each, with a lightening hole where the nose is deep enough; one every {1e3 * params['riblet_spacing']:.0f} mm between the ribs. They keep the top and the bottom sheet from buckling.", "computed", f"Computed: {sheet}", AVIATION, *balsa),
        "wing_rib_caps": (f"Carbon strips, {1e3 * hw.rib_cap_width:.1f} × {1e3 * params['rib_cap_thickness']:.2f} mm, glued along the top and bottom edges of each rib behind the spar.", "computed", f"The strips’ volume at {hw.carbon_density:.0f} kg/m³", None, 0.50, "The CAD draws more than the model counts: the caps run on along the noses", None),
        "wing_trailing_edge": ("The wing’s rear edge: pultruded carbon strip 0.3 × 3 mm, lying flat, in three lengths a side.", "computed", f"The strip’s length times its listed {1e3 * strip['mass_per_length']:.1f} g/m", None, *carbon),
        "wing_covering": (f"Heat-shrunk Mylar film, {1e6 * settings['mylar']:.1f} µm, on the top behind the spar only. The bottom is open.", "computed", f"The film’s {1e3 * hw.mylar_films[settings['mylar']]:.1f} g/m² (Model Aviation, “Covering Materials for FF”) and {1e3 * hw.mylar_adhesive_areal_density:.0f} g/m² of adhesive (judged), times the area covered", None, 0.10, "The adhesive is judged, and the margins that wrap round the edges are not counted", None),
        "vtail": (f"Two flat panels, each a fixed part and a ruddervator on a tape hinge: {params['vtail_core'].capitalize()} {mm(params['vtail_sheet_thickness'], 0)} thick with one layer of 25 g/m² glass cloth on each face.", "computed", f"Its {1e4 * area:.0f} cm² times {1e3 * params['vtail_areal_density']:.0f} g/m²: core, two skins with as much resin as cloth, and {1e3 * hw.vtail_fittings_areal_density:.0f} g/m² for hinge tape and glue (judged). That is {10 * params['vtail_areal_density']:.2f} g/dm², against {wing * 10 / wing_area:.2f} for the wing", None, 0.08, f"How much resin stays in a hand layup (the skins are {2 * 1e3 * skin['areal_density'] * area:.1f} g of it)", None),
        "vtail_mount": ("The printed sleeve that holds the tail’s two panels on the boom’s end, in foamed ASA, and two glass straps laid over it from panel to panel.", "computed", f"The drawn volume at {hw.lw_asa_density:.0f} kg/m³, and the straps’ cloth and resin", None, *foamed),
        "linkages": ("Two carbon rods, 0.7 mm thick, that push and pull the ruddervators, with their wire ends, printed guides along the boom, and the horns on the ruddervators.", "computed", "The CAD’s parts when their number was set, and their glue", None, 0.10, "Rods and wires are stock. The prints and the glue are small", None),
        "brick": ("The receiver, the motor’s speed controller (5 A), two linear servos and a 3-axis gyro in one unit: Crossover-RX MXL-RX62E-G. Order the version with the gyro (-G), in your transmitter’s protocol. The build calls it the brick.", "weighed", "Weighed. Its maker gives 4.28 g; its seller 4.32 g, with the power lead", BUZZARD, 0.03e-3 / mass["brick"], "The spread of those three figures", None),
        "battery": (f"One lithium-polymer cell (1S) of {battery['capacity'] / 3.6:.0f} mAh, about {' × '.join(f'{1e3 * q:.0f}' for q in battery['size'])} mm. Several makers sell this size.", "maker’s figure", "A straight line through the listed or weighed masses of 26 cells of 100 to 600 mAh: 0.64 g, and 24.7 g for each Ah", None, 0.71e-3 / mass["battery"], "The scatter of those cells about the line (root mean square). Weigh the cell before you buy a second", None),
        "motor": (f"Happymodel EX1103, a brushless motor of {hw.motor_kv} rpm/V, {1e3 * hw.motor_diameter:.1f} mm across and {1e3 * hw.motor_length:.0f} mm long with its shaft. It drives the propeller directly. Its resistance, with the controller and the leads, is taken as {hw.motor_resistance} Ω.", "weighed", "Weighed, with its three wires", BUZZARD, 0.05e-3 / mass["motor"], "The scale’s last digit, and how long the wires are cut (judged)", None),
        "motor_bolts": ("Four M2 × 4 pan-head screws of steel that hold the motor on its plate.", "weighed", "Weighed: 0.075 g each", None, 0.05, "Another make’s heads (judged)", None),
        "propeller": (f"Two folding blades, {inches[0]:.3g} × {inches[1]:.3g} in{named}, on steel pins in one print that is spinner, yoke and hub, glued on the motor’s shaft. The blades fold back in the glide.", "judged",
                      f"The blades’ {1e3 * hinged:.1f} g are HyperFlight’s listed 1.8 g for a pair of 5.5 × 3.3 in, in proportion to the area, as no seller gives a smaller pair’s mass; the print, its pins and its glue are computed", None, 0.10, "A moulded pair this small may weigh a few tenths of a gram more or less. Weigh it", None),
        "pod": ("What holds the motor, the electronics and the wing on the boom, and the wires between them. Six prints: the motor’s plate and its mount, the tray for the brick, the shelf over it for the cell, the pylon under the wing, and the block inside the wing that the pylon is screwed to.", "computed", f"An earlier set of prints, with {1e3 * hw.mounts_growth_mass:.1f} g for a taller pylon and its block, a shelf for this cell, and {1e3 * hw.pod_wires_mass:.2f} g for the battery’s plug and its joints", None, *foamed),
        "pod_shell": (f"The printed fairing round the motor’s mount, the brick and the cell, in foamed PLA, {mm(shell, 1)} thick, in two halves with a tail cone, and a hatch on top for the cell.", "computed", f"Its outer area times {mm(shell, 1)} of {hw.lw_pla_density:.0f} kg/m³, and {1e3 * hw.pod_shell_fittings_mass:.1f} g of lips and tongues", None, *foamed),
        "boom": (f"A Skyshark Zero Air tapered carbon tube, as sold {1e3 * hw.boom_length_max:.0f} mm long, {mm(hw.boom_outer_diameter_front, 1)} across in front and {mm(hw.boom_outer_diameter_rear, 1)} at the tail.", "weighed", "Weighed: 7.0 g for the whole tube. Its maker gives 7.5 g, kite shops 6.8 to 7", ("https://www.skysharktubes.com/pt-series.html", "its maker’s page"), 0.03, "Between one tube and the next, by what the shops list", None),
        "glue": ("What the parts above leave out, as a builder can expect it: glue, the joint of the wing’s halves, screws and small parts, tape. It is not a margin for surprises: none is added.", "judged", f"Judged: {100 * hw.wing_glue_fraction[params['wing_construction']]:.0f}% of the wing’s parts for glue (some six joints a rib of 10 mg each), and allowances for the joint and for the small parts", None, 0.40, "An allowance for what is not drawn is the least sure of all (judged)", None),
        "ballast": ("Lead in the nose. The optimizer may add it, and has left it at nothing.", "computed", "The optimizer’s own variable", None, 0.0, "", None),
    }


def _pieces(params: dict, page: dict, mine: dict) -> dict:
    """{item: [(name of a CAD part or in words, mass [kg], whether the CAD draws it)]} of the items that are sums of unlike things."""
    mass, kind = {q["name"]: q["mass"] for q in page["mass"]["parts"]}, params["wing_construction"]
    wing = sum(m for k, m in mass.items() if k.startswith("wing_"))
    area, core = mass["vtail"] / params["vtail_areal_density"], hw.vtail_cores[params["vtail_core"]]["density"] * params["vtail_sheet_thickness"]
    skins = 2 * hw.vtail_skins[params["vtail_skin"]]["areal_density"] if params.get("vtail_skin") else 0.0
    drawn = [(r["parts"], 1e-3 * r["mass_total_g"], True) for r in mine["pod"] if r["mass_total_g"] > 0.05]
    ply = sum(1e-3 * r["mass_total_g"] for r in page["package"]["bom"] if r["group"] == "dbox_ply")
    sealer, hinged = 1e-3 * page["package"]["totals"]["sealer_g"], float(hw.folding_blades_mass * blades.size(params))
    return dict(
        pod=[*drawn, ("more in the model than in the CAD", mass["pod"] - sum(m for _, m, _ in drawn), False)],
        glue=[("glue in the wing", wing * hw.wing_glue_fraction[kind], False), ("the joint of the wing’s halves, and its tips", hw.wing_joint_mass[kind], False),
              ("small parts of pod and tail, and their glue", SMALL_PARTS, False), ("tape where it touches the ground", hw.wear_tape_mass, False)],
        vtail=[("core", area * core, True), ("skins, with their resin", area * skins, True), ("hinge tape and glue", area * hw.vtail_fittings_areal_density, False)],
        propeller=[("propeller_blades", hinged, True), ("spinner_yoke", mass["propeller"] - hinged, True)],
        wing_dbox=[("sheet", mass["wing_dbox"] - sealer - ply, True), *([("glass", ply, True)] if ply else []), ("dope", sealer, False)],
    )


def _centers(page: dict) -> list:
    """Of each part of the 3D view: (the bill's row, its share of that row's mass, its center of volume [m], both halves together)."""
    raw, out = base64.b64decode(page["mesh"]["bytes"]), []
    for p in page["mesh"]["parts"]:
        if p.get("row") is None or p.get("state") == "open":  # (The blades, folded as in the glide)
            continue
        (n, m), (a, b) = (map(int, p[k]) for k in ("n", "at"))
        points = np.frombuffer(raw, "<u2", 3 * n, a).reshape(-1, 3) * p["step"] + np.array(p["low"])
        q = points[np.frombuffer(raw, "<u2" if n < 65536 else "<u4", m, b).reshape(-1, 3)]
        size = np.linalg.norm(np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]), axis=1) if p["look"] == "film" else np.einsum("ij,ij->i", q[:, 0], np.cross(q[:, 1], q[:, 2]))
        center = size @ (q.mean(axis=1) if p["look"] == "film" else q.sum(axis=1) / 4) / size.sum()
        if p.get("mirror"):
            center[1] = 0.0
        out.append((int(p["row"]) - 1, center))
    return out


def sold_as(row: dict, stock: list) -> list:
    """The lines of the stock to buy that a row of the bill is made from."""
    what, thick = re.sub(r" \([^()]*mm\)$", "", row["stock"]), re.match(r"([\d.]+) mm sheet", row["stock"])
    material = {"mylar": "Mylar", "tape": "clear polypropylene tape"}.get(row["material"], row["material"])
    if thick:
        n = float(thick[1])
        found = [k for k, r in enumerate(stock) if r["parts"].startswith(material) and re.search(r" ([\d.]+) (mm|um)", r["parts"]) and
                 abs(float((t := re.search(r" ([\d.]+) (mm|um)", r["parts"]))[1]) * (1e-3 if t[2] == "um" else 1) - n) < 0.006]
    elif row["kind"] == "printed":
        found = [k for k, r in enumerate(stock) if r["parts"] == f"{row['material']} filament"]
    elif row["parts"] in ("brick_lead", "cell_lead"):
        found = [k for k, r in enumerate(stock) if r["parts"].startswith("hook-up wire")]
    else:
        found = [k for k, r in enumerate(stock) if (name := r["parts"].removesuffix(", a pair")) in what or name.startswith(row["material"]) and what.removeprefix(row["material"] + " ") in name]
    return found


def _sum(rows: list) -> tuple:
    """(mass, center) of [(mass, (x, y, z))]"""
    m = sum(q[0] for q in rows)
    return m, sum(q[0] * np.asarray(q[1], dtype=float) for q in rows) / m


def data(params: dict, perf: dict, page: dict, saved: dict | None) -> dict:
    """'groups' {id: title}; 'items', one of each of the mass model's (kg, m); 'band', the standard error of mass and CG; 'inertia' about the CG [kg m^2]; 'cad', the CAD's own mass and
    CG; 'moves', what a gram does to the CG by where it is; and 'sink_per_gram' [m/s]."""
    from feather.drawings import sequence

    pk, total, cg = page["package"], page["mass"]["total"], np.array(page["mass"]["cg"])
    flown = [(k, r) for k, r in enumerate(pk["bom"]) if r["use"] == "flown"]
    texts, centers = _texts(params, page), _centers(page)
    belongs = {name: [k for k, r in flown if re.match(q[1], f"{r['group']}/{r['parts']}")] for name, q in ITEMS.items()}
    if lost := [r["parts"] for k, r in flown if sum(k in rows for rows in belongs.values()) != 1]:
        raise ValueError(f"The bill's {', '.join(lost)} are of no item of the mass model, or of two: see ITEMS in {__name__}")
    pieces = _pieces(params, page, {name: [pk["bom"][k] for k in rows] for name, rows in belongs.items()})
    steps = [(a + 1, b + 1, s.removeprefix("[overnight] ")) for a, (_, some) in enumerate(pk["sequence"]) for b, s in enumerate(some)]
    items = []
    for q in page["mass"]["parts"]:
        group, _, step, sheets, sized, why = ITEMS[q["name"]]
        what, source, basis, url, share, doubt, shared = texts[q["name"]]
        rows = belongs[q["name"]]
        drawn = []
        for k in rows:
            of = [c for row, c in centers if row == k]
            drawn.append((1e-3 * pk["bom"][k]["mass_total_g"], np.mean(of, axis=0)))
        cad = _sum(drawn) if drawn else None
        items.append(dict(
            q, group=group, what=what, source=source, basis=basis, url=url, error=share * q["mass"], doubt=doubt, shared=shared, bom=rows, stock=sorted({s for k in rows for s in sold_as(pk["bom"][k], pk["stock"])}),
            step=next(((a, b) for a, b, s in steps if step and re.search(step, s)), None), sheets=[k for k, (_, title) in enumerate(pk["sheets"]) if any(re.search(s, title) for s in sheets)],
            sized=sized, why=why, pieces=pieces.get(q["name"]), cad=cad and dict(mass=cad[0], x=cad[1][0], z=cad[1][2])))

    ### The band: independent errors by their squares, those of one cause added up first
    causes = {}
    for q in items:
        causes.setdefault(q["shared"] or q["name"], []).append((q["error"], q["error"] * (q["x"] - cg[0]) / total))
    band = np.sqrt(sum(np.sum(rows, axis=0) ** 2 for rows in causes.values()))

    ### The CAD's own balance: its parts where they are drawn, and what it does not draw where the model has it
    by = {q["name"]: q for q in items}
    wing = _sum([(q["mass"], (q["x"], 0, q["z"])) for q in items if q["name"].startswith("wing_")])[1]
    left = {name: m for name, m, _ in pieces["glue"]}
    brace, small = (sum(1e-3 * pk["bom"][k]["mass_total_g"] for k in by["glue"]["bom"] if pk["bom"][k]["group"] == g) for g in ("brace", "fastening"))
    middle = (params["x_nose"] + params["wing_chords"][0]) / 2
    tip = geo.wing_leading_edge_x(params, params["wing_chords"][-1], 1.0) + params["wing_chords"][-1]
    sealer = 1e-3 * pk["totals"]["sealer_g"]
    at = lambda q: (q["x"], 0, q["z"])  # noqa: E731
    undrawn = [(sealer, at(by["wing_dbox"]["cad"])), (left["glue in the wing"], wing), (max(hw.wing_joint_mass[params["wing_construction"]] - brace, 0), (params["wing_chords"][0] / 2, 0, 0)),
               (max(SMALL_PARTS - small, 0), (middle, 0, geo.boom_z(params))), (hw.wear_tape_masses["tail"], (params["x_tail"], 0, geo.boom_z(params))), (hw.wear_tape_masses["tips"], (tip, 0, by["wing_trailing_edge"]["z"])),
               (pieces["vtail"][2][1] - sum(1e-3 * r["mass_total_g"] for _, r in flown if r["group"] == "hinge"), at(by["vtail"])), (max(by["linkages"]["mass"] - by["linkages"]["cad"]["mass"], 0), at(by["linkages"]["cad"]))]
    drawn = _sum([(q["cad"]["mass"], at(q["cad"])) for q in items if q["cad"]] + undrawn)
    balance = sequence.balance(params)
    shifts = sorted(((q["name"], ((q["cad"]["mass"] * (q["cad"]["x"] - cg[0]) - q["mass"] * (q["x"] - cg[0])) / total)) for q in items if q["cad"] and q["name"] not in ("glue", "vtail", "wing_ribs", "wing_dbox")), key=lambda q: -abs(q[1]))

    masses = d.make_design(params).mass_props_TOGW
    places = [("the nose", params["x_nose"]), ("the cell", by["battery"]["x"]), ("the wing’s trailing edge at the root", params["wing_chords"][0]), ("the tail", by["vtail"]["x"])]
    rows = {r[0]: r[2] for r in pk["what_if"]}
    return dict(
        groups=GROUPS, items=items, band=dict(mass=band[0], x=band[1]), inertia={k: float(getattr(masses, k)) for k in ("Ixx", "Iyy", "Izz", "Ixz")},
        cad=dict(mass=drawn[0], x=drawn[1][0], z=drawn[1][2], shifts=shifts[:4], slide=1e-3 * np.array(balance["slide"]), per_slide=balance["per_slide"], cell=geo.battery_room),
        moves=[dict(where=where, x=x, shift=1e-3 * (x - cg[0]) / (total + 1e-3), ballast=(x - cg[0]) / (cg[0] - params["x_nose"])) for where, x in places], wing_chord=perf["wing_mac"],
        sink_per_gram=(rows["All-up mass +5 g"] - rows["All-up mass -3 g"]) / 8 if "All-up mass +5 g" in rows else None,
    )
