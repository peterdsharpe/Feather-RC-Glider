# Feather

by Peter Sharpe

Feather is a small electric RC glider, designed to sink as slowly as possible in still air. It climbs on a tiny
motor, then glides with the propeller folded, on calm mornings and in weak thermals close to the ground.

![Feather, drawn from its CAD: a V-tailed glider with a balsa and film wing](figures/feather.jpg)

**Nothing of this design has been built or flown yet.** Every number below is computed.

**[The design's page](https://peterdsharpe.github.io/Feather-RC-Glider/)** has the airplane in 3D, the drawings, the CAD, the files to cut and
print, the build in steps, and the analysis.

| | |
|---|---|
| Span | 1.49 m along the wing, 1.46 m from tip to tip |
| Wing | 0.245 m², aspect ratio 9.1, 195 mm of chord at the root and 93 mm at the tip, 3.8% to 2.7% thick |
| All-up mass | 67 g |
| Least sink, straight | about 0.18 m/s, at 2.3 m/s |
| Least sink in a 25° turn | about 0.26 m/s, with a radius of 2.0 m |
| Best glide | 14 : 1, at 2.8 m/s |
| Climb | 1.7 m/s at full throttle; about 450 m in all from one charge at 60% throttle |
| Power | EX1103 6000 kV motor, folding 5.5 × 3.3 in propeller, one 300 mAh LiPo cell |
| Control | The motor, and two ruddervators on the V-tail; nothing moves on the wing |
| Work | About 15 hands-on hours for the wing; the tail and the pod are not estimated |

The wing is built up: Cricut-cut balsa ribs and a closed nose of thin balsa sheet (the D-box) on a spar of
carbon strips, with film on the top only. Behind the spar, the bottom is open. That saves a second film and the
work of putting it on. The V-tail is a foam sandwich under glass, on a tapered carbon boom, and the pod is
printed.

![Mass by part: the wing 16.1 g, the V-tail 9.9 g, the motor and propeller 9.5 g, and so on](figures/mass.png)

## Why a motor

Small RC gliders are usually thrown, or spun by a wing tip and released. Such a discus launch goes high, but it
loads the airframe to about 30 g, and that costs weight. With a motor, no part has to survive a launch. The
motor comes with Buzzard Models' [4gram 1S PRO-BRICK](https://www.buzzardmodels.com/4gram1spro-brick): one board
with a receiver, a speed controller, and two servos.

## What it is optimized for

A numerical optimizer sizes the whole airplane at once: planform, airfoils, twist, tail, structure, and balance.
It makes one number as small as it can. Apart from small terms that keep the wing's outline and twist smooth, that is
the sum of:

- half the sink rate in straight glides, averaged from 0.9 to 1.4 times the speed of least sink, in ordinary and
  in very smooth air. An airfoil tuned to a single point would be good only there.
- half the sink rate in a 25° turn, since thermals are circled in.
- 1 mm/s for each hands-on hour that the wing takes to build.
- 0.7 mm/s for each 10 cm of span, because a shorter wing is easier to carry and store.

The last two are preferences. They are weights and not limits, so each has a price, and the best design moves when
the physics models improve. The figure shows why the span needs so little weight: a longer wing sinks slower
straight ahead and faster in the turn, and the mean of the two hardly changes above 1.4 m. (Its designs are from the
round before the last corrections of mass and drag.)

![Sink rate against span: falling in straight glides, rising in the turn, flat in the mean](figures/span.png)

Limits are kept for what makes it fly, hold together, and be buildable (`Settings` in
[feather/design.py](feather/design.py)):

- **Glide:** a glide ratio of at least 6 from 0.9 to 2 times the speed of least sink, and in the turn.
- **Stability and control:** a static margin of at least 8% at each speed checked, enough roll from the tail alone, and
  a stall that starts inboard in straight flight.
- **Climb:** at least 1.5 m/s, and 300 m from one charge at full throttle.
- **Strength:** 5.3 g with a factor of safety of 1.5, and no divergence below 1.2 times the dive speed (10.2 m/s).
- **Stock that is sold:** sheets, strips, the boom, and the cell come in the sizes that shops have.

## How it is computed

- **Aerodynamics:** [AeroSandbox](https://github.com/peterdsharpe/AeroSandbox) 5.0 (not released yet), with NeuralFoil
  for the airfoils, on the wing as it bends and twists in flight. The flow under the wing is taken as turbulent behind
  the spar, where the bottom opens.
- **Structure:** each spar cap, web, rib, and strip against its own ways to fail, along the span
  ([feather/constructions.py](feather/constructions.py)).
- **Mass:** weighed parts where they are on hand, else geometry times density, and an allowance of 3.4 g for glue, joints,
  and small parts. Data and sources are in [feather/hardware.py](feather/hardware.py).
- **Propulsion:** a motor and battery model, with UIUC's measurements of similar propellers, 9 in across.

## How sure it is

![Sink rate against speed: the final design with its uncertainty, in ordinary and very smooth air, and the 2023 design](figures/glide.png)

| What | Why it is uncertain | What to do first |
|---|---|---|
| Airfoil drag | The wing flies at a Reynolds number of about 27,000, where NeuralFoil's error is not known. With 20% more drag, the least sink is 0.20 m/s | Time glides in calm air |
| Servos | Their force is not published. Each must push 60 g over 6.6 mm; that is 1.5 times the computed load | Hang the weight on them before building anything |
| Root joint | The strengths of its carbon plate and glue are estimates | Load a trial joint until it breaks |
| Wing twist in a dive | It diverges at 12.3 m/s, just above the 12.2 m/s asked. Balsa 25% softer lowers that to 10.4 m/s | Measure the finished D-box in twist |
| Pitch stability | The static margin was held at the speeds checked. Near 2.6 m/s, between two of them, it falls to about 4%. At 2.8 to 2.9 m/s the nose can drift off its trim, by the model at most 0.5° | Correct early, with small inputs |
| Weight | 5 g more costs 4 mm/s. One weighed wing of this size came out twice as heavy as the sum of its parts; that would cost 11 mm/s | Weigh every part |
| Motor heat, tail flutter, and landing loads | Mostly not computed | Climb in short bursts, and dive in small steps |

The open bottom's drag is an estimate too, but over its likely range the least sink changes by about 5 mm/s. The
[design's page](https://peterdsharpe.github.io/Feather-RC-Glider/#tab=assumptions) has the full list, with the flying limits and the build in steps.

## Using the code

The code is Python, run with [uv](https://docs.astral.sh/uv/):

```bash
uv sync --extra cad --extra explorer --group dev   # CadQuery for the CAD, plotly for the page, pytest
```

| Command | What it does |
|---|---|
| `uv run python make_package.py designs/feather_A.json build/feather-A` | Makes the design package: a page that explains the design (`index.html`, start there), drawings, CAD, files to cut and print, the building jig, and the numbers. About 40 minutes |
| `uv run python optimize.py` | Optimizes the design again from the saved one, and prints how the two compare. About 35 minutes, on a machine with memory to spare |
| `uv run python make_site.py build/feather-A build/feather.zip` | Makes the public copy of that package, one zip of about 130 MB, half of it the flight simulator. It needs a Chromium |
| `uv run python make_figures.py build/feather-A` | Makes this page's figures. The picture of the airplane needs a Chromium |
| `uv run pytest tests/test_designs.py` | Runs one file of tests. All of them together take hours |

### Publishing the page

The page and its files are too large for Git, so they go to a GitHub release, and
[a workflow](.github/workflows/pages.yml) puts them on the web from there. For a new design, commit and push it, make its
package and its zip as above, and publish a release with that zip:

```bash
gh release create v2.0 build/feather.zip --title "Feather A" --notes "The design package: unzip it, and open index.html."
```

To go back to an older one, mark its release as the latest (`gh release edit <tag> --latest`) and run the workflow by hand
(`gh workflow run pages.yml`).

## Repository layout

| Path | What it holds |
|---|---|
| [designs/](designs) | The final design, `feather_A.json`, with what the model computes for it (`.performance.json`) and the settings it was optimized with (`.settings.json`); and the 2023 design |
| [feather/](feather) | The model: geometry, hardware, mass, structure, propulsion, and the optimization problem ([design.py](feather/design.py)) |
| [feather/analysis/](feather/analysis) | Analyses of a finished design: glides, stability, climb, structure, and checks against other methods |
| [feather/cad/](feather/cad), [feather/drawings/](feather/drawings) | The CAD, in CadQuery, and the drawings |
| [make_explorer.py](make_explorer.py), [explorer/](explorer) | The package's page: the analyses behind it, and its HTML, charts, and 3D view |
| [sim/](sim) | The flight simulator of the page's tab Fly, in Rust and JavaScript. Its [README](sim/README.md) says how it is built: before `make_package.py`, which takes it along if it is there |
| [historical_weights/](historical_weights) | Wing mass against span of 28 RC gliders |
| [tests/](tests) | The tests; `tests/data/` has older designs that they use |

The code can also model other ways to build the wing (covered on both sides, with a foam nose, or molded), which were
compared before this one was chosen.

## The 2023 design

The first Feather had a span of 1 m, a wing of cast foam, and a printed V-tail. Two wings were cast in 3D-printed molds:
one would not release cleanly, and the other got too much foam, which forced the mold open and made it heavy. By
today's model, that design would weigh 73 g and sink at 0.34 m/s, more than the drawing's own estimates.

![The 2023 design](docs/history/feather-2023.png)

([One-page PDF](docs/history/feather-2023.pdf), and a [photo of the first casting](docs/history/2023-expanding-foam-attempt.jpg).)
