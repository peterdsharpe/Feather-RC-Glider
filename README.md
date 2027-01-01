# Feather

by Peter Sharpe

Feather is a small electric RC glider, designed to sink as slowly as possible in still air. It climbs on a tiny
motor, then glides with the propeller folded, on calm mornings and in weak thermals close to the ground.

![Feather, drawn from its CAD: a V-tailed glider with a balsa and film wing](figures/feather.jpg)

**[The design's page](https://peterdsharpe.github.io/Feather-RC-Glider/)** has the airplane in 3D, the drawings, the CAD, the files to cut and
print, the build in steps, and the analysis.

| | |
|---|---|
| Span | 1.49 m along the wing, 1.45 m from tip to tip |
| Wing | 0.254 m², aspect ratio 8.7, 210 mm of chord at the root and 91 mm at the tip, 4.2% to 3.1% thick |
| All-up mass | 67 g |
| Least sink, straight | about 0.19 m/s, at 2.3 m/s |
| Least sink in a 25° turn | about 0.27 m/s, with a radius of 1.9 m |
| Best glide | 13 : 1, at 2.8 m/s |
| Climb | 1.5 m/s at full throttle; about 390 m in all from one charge at 60% throttle |
| Power | EX1103 6000 kV motor, its shaft 9° down in front, folding 5.5 × 3.3 in propeller, one 300 mAh LiPo cell |
| Control | The motor, and two ruddervators on the V-tail; nothing moves on the wing |
| Work | About 18 hands-on hours for the wing; the tail and the pod are not estimated |

The wing is built up: Vinyl-cutter-cut balsa ribs and a closed nose of thin balsa sheet (the D-box) on a spar of
carbon strips, with film on the top only. Behind the spar, the bottom is open. That saves a second film and the
work of putting it on. The V-tail is a foam sandwich under glass, on a tapered carbon boom, and the pod is
printed.

![Mass by part: the wing 17.5 g, the motor and propeller 9.5 g, the pod 8.7 g, the V-tail 8.3 g, and so on](figures/mass.png)

## Why a motor

Small RC gliders are usually thrown, or spun by a wing tip and released. Such a discus launch goes high, but it
loads the airframe to about 30 g, and that costs weight. With a motor, no part has to survive a launch. The
motor comes with Buzzard Models' [4gram 1S PRO-BRICK](https://www.buzzardmodels.com/4gram1spro-brick): the motor, and
one board with a receiver, a speed controller, and two servos (the Crossover-RX MXL-RX62E, here “the brick”).

## What it is optimized for

A numerical optimizer sizes the whole airplane at once: planform, airfoils, twist, tail, structure, and balance.
It makes one number as small as it can. Apart from small terms that keep the wing's outline and twist smooth, that is
the sum of:

- half the sink rate in straight glides, averaged from 0.9 to 1.4 times the speed of least sink, in ordinary and
  in very smooth air. An airfoil tuned to a single point would be good only there.
- half the sink rate in a 25° turn, since thermals are circled in.
- 1 mm/s for each hands-on hour that the wing takes to build.
- 0.7 mm/s for each 10 cm of span, because a shorter wing is easier to carry and store.

The last two are preferences. They are tilts rather than hard constraints, and the best design moves when
the physics models improve. The figure shows why the span needs so little weight: a longer wing sinks slower
straight ahead and faster in the turn, and the mean of the two hardly changes above 1.4 m. (Its designs are from
before the limits on handling and the last corrections of mass and drag.)

![Sink rate against span: falling in straight glides, rising in the turn, flat in the mean](figures/span.png)

Key design constraints (`Settings` in
[feather/design.py](feather/design.py)):

- **Glide:** a glide ratio of at least 6 from 0.9 to 2 times the speed of least sink, and in the turn.
- **Handling:** it is to fly with the sticks held, so that the pilot can look for thermals. The static margin was held at
  16%; the airplane comes back to its trimmed speed; a bank left alone fades, except close to the stall; a wag of the tail dies out within a swing;
  rudder hardly moves the nose up or down; and the stall starts inboard in straight flight. These limits cost about
  9 mm/s of sink in the glide and 16 mm/s in the turn.
- **Climb:** at least 1.5 m/s, and 300 m from one charge at full throttle.
- **Strength:** 5.3 g with a factor of safety of 1.5, and no divergence below 1.2 times the dive speed (10.1 m/s).
- **Stock that is sold:** sheets, strips, the boom, and the cell come in the sizes that shops have.

## How it is computed

- **Aerodynamics:** [AeroSandbox](https://github.com/peterdsharpe/AeroSandbox) 5.0 (not released yet), with NeuralFoil
  for the airfoils, on the wing as it bends and twists in flight. The flow under the wing is taken as turbulent behind
  the spar, where the bottom opens.
- **Structure:** each spar cap, web, rib, and strip against its own ways to fail, along the span
  ([feather/constructions.py](feather/constructions.py)).
- **Mass:** weighed parts where they are on hand, else geometry times density, and an allowance of 3.6 g for glue, joints,
  and small parts. Data and sources are in [feather/hardware.py](feather/hardware.py).
- **Propulsion:** a motor and battery model, with UIUC's measurements of similar propellers, 9 in across.

## How sure it is

![Sink rate against speed: the final design with its uncertainty, in ordinary and very smooth air, and the 2023 design](figures/glide.png)

| What | Why it is uncertain | What to do first |
|---|---|---|
| Airfoil drag | The wing flies at a Reynolds number of about 28,000, where NeuralFoil's error is not known. With 20% more drag, the least sink is 0.21 m/s | Time glides in calm air |
| Servos | Their force is not published. Each must push 30 g over 6.7 mm; that is at least 1.5 times the computed load | Hang the weight on them before building anything |
| Root joint | The strength of its glue is an estimate | Load a trial joint until it breaks |
| Wing twist in a dive | It diverges at 12.4 m/s, just above the 12.1 m/s asked. With balsa 25% softer, and the lift 3% of the chord farther forward, that is 8.4 m/s: so never faster than 6.9 m/s | Measure the finished D-box in twist |
| Balance | How much margin is left at a CG depends on the model. Where the optimizer put it, 109 mm behind the root's leading edge, a newer AeroSandbox leaves 3 to 5% at 3.6 to 4.7 m/s; at 100 mm, where the design has it, at least 8% in ordinary air. In very smooth air the older one gives 4% at worst | Balance it at 100 mm; later, move the CG aft in small steps |
| Flying by itself | In the simulator, with the sticks held for a minute in a wind of 2 m/s, it kept a glide at 3 m/s and a climb at 60% throttle, each with a trim of its own, in 24 of 24 flights, and a 25° turn in 21. In 4 m/s it kept the climb in 22, the glide in 16, and the turn in 1. At full throttle it goes out of control, and at its least sink gusts stall it | Trim for 3 m/s in wind, and climb at 60% |
| Weight | 5 g more costs 4 mm/s of sink. One weighed wing of this size came out twice as heavy as the sum of its parts; that would cost 13 mm/s | Weigh every part |
| Motor heat, tail flutter, and landing loads | Mostly not computed | Climb in short bursts, and dive in small steps |

The open bottom's drag is an estimate too, but over its likely range the least sink changes by about 4 mm/s. The
[design's page](https://peterdsharpe.github.io/Feather-RC-Glider/#tab=assumptions) has the full list, with the flying limits and the build in steps.

## Using the code

The code is Python, run with [uv](https://docs.astral.sh/uv/):

```bash
uv sync --extra cad --extra explorer --group dev   # CadQuery for the CAD, plotly for the page, pytest
```

| Command | What it does |
|---|---|
| `uv run python make_package.py designs/feather.json build/feather` | Makes the design package: a page that explains the design (`index.html`, start there), drawings, CAD, files to cut and print, the building jig, and the numbers. About 40 minutes |
| `uv run python optimize.py` | Optimizes the design again from the saved one, and prints how the two compare. About 35 minutes, on a machine with memory to spare |
| `uv run python make_site.py build/feather build/feather.zip` | Makes the public copy of that package, one zip of about 130 MB, half of it the flight simulator. It needs a Chromium |
| `uv run python make_figures.py build/feather` | Makes this page's figures. The picture of the airplane needs a Chromium |
| `uv run pytest tests/test_designs.py` | Runs one file of tests. All of them together take hours |

### Publishing the page

The page and its files are too large for Git, so they go to a GitHub release, and
[a workflow](.github/workflows/pages.yml) puts them on the web from there. For a new design, commit and push it, make its
package and its zip as above, and publish a release with that zip:

```bash
gh release create v2.0 build/feather.zip --title "Feather" --notes "The design package: unzip it, and open index.html."
```

To go back to an older one, mark its release as the latest (`gh release edit <tag> --latest`) and run the workflow by hand
(`gh workflow run pages.yml`).

## Repository layout

| Path | What it holds |
|---|---|
| [designs/](designs) | The final design, `feather.json`, with what the model computes for it (`.performance.json`), its settings (`.settings.json`), and the optimum it was made of, `feather_solved.json`, whose body stands 14 mm farther aft; and the 2023 design |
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

## License

The code is under the [MIT license](LICENSE). The design is under [CC BY 4.0](LICENSE-CC-BY-4.0.txt): the files in `designs/`, the
pictures, and all that the design package holds (CAD, drawings, and files to print and cut). Build it, change it, and share
it, and name Peter Sharpe and this repository. Others' work keeps its own license: the data and pictures that the simulator loads
([sim/CREDITS.md](sim/CREDITS.md)), and three.js ([explorer/vendor/](explorer/vendor)).
