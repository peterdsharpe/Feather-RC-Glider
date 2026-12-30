# Feather

by Peter Sharpe

Feather is a small electric motor-glider, designed for the lowest sink rate it can reach in still air. It
climbs on a tiny motor, then glides with the motor off, to stay up long on calm mornings and to work weak,
low thermals.

The 2023 design had a 1 m span and an estimated 60 g ([history](#history-the-2023-design)). In 2026 the
design is redone from a clean sheet by numerical optimization, with everything free that can lower the sink
rate: span, planform, airfoil, tail, structure, how the wing is built, and the propeller. Nothing of the
2026 design is built yet.

## Why a motor-glider this small

Small RC gliders are usually thrown, javelin-style (hand-launch gliders), or spun by a wing tip
(discus-launch gliders). A discus launch goes far higher, to about 70 m for the best pilots, but it loads
the airframe to about 30 g, which makes the wing and boom heavier and rules out light tails such as a
V-tail. Feather gets its height from a motor instead. Nothing has to survive a launch, so the airframe can
be as light as gliding allows.

It is built around Buzzard Models' [4gram 1S PRO-BRICK](https://www.buzzardmodels.com/4gram1spro-brick)
combo: one board with a receiver, a 5 A ESC and two linear servos, an EX1103 6000 kV motor, and a 1S
150 mAh battery.

## What it is optimized for

The objective is the minimum still-air sink rate, of an airplane that still flies well. The requirements
(`Settings` in [feather/design.py](feather/design.py)) are:

- **Glide:** L/D of at least 6 at 0.9, 1.4 and 2 times the minimum-sink speed and in a 25° thermalling turn.
  The glide is trimmed by the ruddervators alone (Feather has no ailerons), within 10° of their throw
  (15° in the turn), and the trim moves the same way as the speed.
- **Stability:** static margin at least 8%, and at least 0 at the dive speed; spiral time to double at
  least 20 s; Dutch-roll damping ratio at least 0.1; roll control (Vv·B) at least 0.15; sideslip in the
  turn within 10°.
- **Climb:** at least 1.5 m/s on the motor (as CS-22 asks of powered sailplanes), within the ESC's current;
  and at least 200 m of climb per charge in still air.
- **Structure:** strength at the load factor 5.3 with a factor of safety of 1.5 (CS-22, Utility); the
  ruddervators free of control reversal, and the boom free of the tail rolling it over, up to 1.2 times the
  dive speed. Wing flutter and divergence are checked afterwards.
- **Buildable airfoils and confidence:** limits on thickness, trailing-edge thickness and leading-edge
  radius; NeuralFoil's confidence at least 0.9 at the design point and 0.8 elsewhere.

At a Reynolds number of about 30,000, an airfoil optimized at one point tends to a cusped polar, good at that
point only (Drela, "Pros and Cons of Airfoil Optimization", 1998). So the objective can instead be the mean
sink rate over a band of speeds around the design speed (`Settings.objective_speed_ratios`).

## How the design is computed

- **Aerodynamics:** AeroSandbox 4.5.0's AeroBuildup, with NeuralFoil ("medium") for the airfoils, on the
  wing as it deforms in flight: bent by its load and twisted by its pitching moment, by strip theory, with
  the twist an unknown of the optimization.
- **Structure** ([feather/structure.py](feather/structure.py)): each member as big as its governing
  requirement demands, and no smaller than the thinnest stock sold. A stepped carbon spar is sized by the
  ultimate load, sharing it with the wing's own structure (foam, or a balsa D-tube). The boom is sized by
  stiffness, and the V-tail's sheet by control reversal.
- **Mass** ([feather/mass.py](feather/mass.py)): each part, from the measured masses of the parts on hand
  and sourced material data ([feather/hardware.py](feather/hardware.py)), plus the growth to expect for
  glue, joints and small parts.
- **Propulsion** ([feather/propulsion.py](feather/propulsion.py)): the battery, ESC and motor, with
  propeller data from the UIUC Propeller Data Site.
- **Solver:** IPOPT through CasADi (AeroSandbox's `Opti`), first with a limited-memory Hessian, then
  polished with the exact one. Optima differ by start by a percent or two, so each candidate is the best of
  several starts.

The ways to build the wing (`hardware.WING_CONSTRUCTIONS`):

| Construction | What it is |
|---|---|
| `built_up` | Balsa ribs every 2 in on the carbon spar, a balsa D-tube nose, Polyspan covering |
| `foam_core` | EPS foam (16 kg/m³) cut with a hot wire, under tissue in water-based polyurethane, with a balsa trailing edge |
| `xps_core` | The same in Foamular 150 XPS (23 kg/m³), the foam a CNC hot-wire cutter is usually set up for |
| `cast_foam` | Polyurethane pour foam (43 kg/m³), cast around the spar in 3D-printed molds (the 2023 plan) |

Each is optimized with the rigid GWS 5×3 in propeller and with a folding one (HyperFlight's 5.5×3.3 in
blades in a 25.5 mm spinner). The V-tail is flat sheet: balsa, or a sandwich of a balsa or Rohacell core
under glass or carbon skins.

## Status

The candidates are being re-optimized with corrected masses (December 2026): a folding propeller as it can
be bought, measured coverings, and the expected growth for glue and joints. A folding propeller is chosen.
The construction of the wing is still open between the built-up wing and a hot-wire foam core. The
comparison will be here, and in the [design explorer](#the-design-explorer).

## Using the code

The code is Python 3.13 with [uv](https://docs.astral.sh/uv/):

```bash
uv sync                                    # AeroSandbox and the rest
uv sync --extra cad --extra explorer --group dev   # with CadQuery, plotly and pytest
```

| Command | What it does |
|---|---|
| `uv run python optimize.py --workers 7` | Optimizes every construction with each propeller, from [designs/start.json](designs/start.json), and saves the best as [designs/design_2026.json](designs/design_2026.json). Add `--trades` for what the requirements cost. |
| `uv run --extra explorer python make_explorer.py analyze` | Runs every analysis that the design explorer shows, for each design in [designs/](designs). |
| `uv run --extra explorer python make_explorer.py build` | Writes the design explorer, `build/explorer/feather-explorer.html`. |
| `uv run --extra cad python make_cad.py designs/design_2026.json` | Makes the CAD in `build/cad/`: the wing, molds or templates, printed parts, the tail's cutting template, and AVL and XFLR5 files. |
| `uv run --extra cad --extra explorer python make_package.py designs/<name>.json <folder>` | Makes the whole design package of a wing of the December 2026 constructions: a page that explains the design (`index.html`), the drawings, the CAD, the cut and print files, the jig and the numbers. Takes about 15 minutes. |
| `uv run python make_renders.py <package> <folder>` | Draws pictures of a package's 3D view, without a window: the whole airplane, top, front, side, pod, wing root, tail and exploded, on white and transparent. Needs a Chromium. |
| `uv run python make_figures.py` | Makes the figures in [figures/](figures). |
| `uv run python -m feather.analysis.structures designs/design_2026.json` | Prints the loads, stresses and aeroelastic margins of a design. |
| `uv run pytest` | Runs the tests. |

Each optimization holds about 8–12 GB and runs for minutes to an hour, so run `optimize.py` and
`make_explorer.py analyze` on a machine with many cores, not on a shared one.

### The design explorer

One HTML page, opened offline, to view and compare the designs: the drawing sheet, the mass breakdown, the
speed and circling polars, stability and control, the climb on the motor, the structure, a 3D view with an
exploded view, and the trades.

## Repository layout

| Path | What it holds |
|---|---|
| [feather/](feather) | The design: geometry, hardware data with its sources, mass, structure, propulsion, and the optimization problem ([design.py](feather/design.py)) |
| [feather/analysis/](feather/analysis) | Analyses of a design: performance, stability, the climb and mission, structures, and checks against XFoil and other methods |
| [feather/cad/](feather/cad) | CadQuery models: the wing, its molds, the pod, the tail, the assembly |
| [designs/](designs) | Each design's parameters, `<name>.json`, and what the model computes for it, `<name>.performance.json` |
| [explorer/](explorer) | The design explorer's page and script, and the design package's (`package.html`, `package.js`), which builds on them; the 3D view of both (`viewer.js`), on three.js (`vendor/`, bundled: `three-entry.js` says how) |
| [historical_weights/](historical_weights) | Wing mass against span of 28 RC gliders, and a power-law fit |
| [docs/history/](docs/history) | The 2023 design |
| [tests/](tests) | The tests |

## History: the 2023 design

The 2023 design had a 1 m span, a cast-foam wing and a printed V-tail, and was estimated at 60 g.

![The 2023 design](docs/history/feather-2023.png)

([PDF](docs/history/feather-2023.pdf))

Its wing was to be cast in polyurethane foam in 3D-printed PETG molds, sanded to 1000 grit and waxed. The
first casting under-expanded: light and rigid, with a promising surface, but hard to release. The second
used PVA release over the wax, which worked, but too much foam forced the mold halves apart against about
40 lb of weights, so the shape was wrong and the wing heavy, about 35 g. A third casting was to split the
difference in foam and clamp the mold shut. Re-analyzed in 2026 with the current model, the 2023 design
sinks at about 0.34 m/s.

![The first casting](docs/history/2023-expanding-foam-attempt.jpg)
