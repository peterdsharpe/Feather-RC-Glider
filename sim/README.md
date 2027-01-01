# The flight simulator

Feather in a real valley, in a tab of the design's page: a rigid body with a flexing wing in an air that has wind, turbulence and thermals, drawn by
WebGPU. Rust, compiled to WebAssembly.

| Where | What |
|---|---|
| `flight/` | The flight, without a browser: the airplane, the air, the ground, the telemetry. Its axes and units are at the head of `flight/src/lib.rs`. How far it can be trusted: `flight/VALIDATION.md` |
| `render/` | The picture: `renderer.rs` makes a frame; what stands in the world are `Layer`s (`frame.rs`), a file each |
| `shaders/` | WGSL. It has no imports: a shader is a list of these files (`wgsl!` in `render/src/gpu.rs`), and `common.wgsl` and `world.wgsl` come first |
| `pack/` | The files' coder: what each holds is known, so that they are half of what zip makes of them. The page unpacks them in workers (`page/unpack.js`) |
| `app/` | What JavaScript sees (`Simulator`), and the cameras |
| `tables/`, `world/` | Python: the airplane's aerodynamic tables from `designs/feather.json`, and the air's pressure and friction on its surface (`flow.py`); the valley from swisstopo's open data |
| `page/` | The tab: controls, instruments, settings, sound, lessons |
| `dev/` | `shot.py`: a picture and the numbers from this machine's GPU, without the page. `index.html`: the module alone. `tab.py`: pictures of the page's tab. `pace.py`: how many frames a second a visitor gets, what each pass costs, and what the start is spent on; `firefox.py`: the same pace in Firefox, also with a card made slower |
| `assets/` | What the Python writes and the module loads. Not in `master`: built, or taken out of the page's `feather-sim/` (branch `gh-pages`), whose scripts carry them as base64 |

```bash
sim/build.sh fast      # seconds: for looking at a change. Without "fast": for publishing
cargo test --workspace # from sim/: the flight's checks, and every shader parsed and validated
PY=python # One that has playwright
$PY sim/dev/shot.py out.jpg --view chase --weather '{"hour": 18}' --fly 5
# The tab, in the page of a design package that is there already: build/feather/index.html opens from its folder, without a server
sim/build.sh && uv run --extra explorer python make_package.py designs/feather.json build/feather --page-only
$PY sim/dev/tab.py build/feather 'flight.throwIt(); await wait(3)' out.jpg
# Does a design fly hands off, in calm air and in wind? Any design's file, several side by side; its head says what it needs
sim/tables/hands_off.py designs/feather.json --out result.json
# After a change of the design, the first four in this order: its tables (head of sim/tables/aero.py), its steady flight for the page's diagrams (a minute, below), the gains of the help
# (`search` in app/src/assist.rs) with MIX of hands_off.py, its looks (sim/tables/model.py), its surface's flow (sim/tables/flow.py), and flight/VALIDATION.md (sim/tables/check.py)
cd sim && cargo run --release -p flight --example polars -- tables/out/flight-tables.bin > assets/page-polars.json
# What the Python wrote, smaller and into assets/; of a file there, the .bin again
cargo run --release -p pack -- tables/out/*.bin world/out/*.bin assets && cargo run --release -p pack -- assets/air-wind.pack world/out
```

The valley's files (`assets/world-*`) come from `world/`, on a machine with 32 GB of memory and 30 GB of disk: `python fetch.py` (17 GB from swisstopo, into `raw/`), then
`heights.py`, `materials.py`, `clumps.py`, `colors.py`, `cover.py`, `stones.py` and `props.py`, in that order; they write to `out/`, whose `.bin` files `pack` then makes smaller and whose others go to `assets/` as they are (`world.json` too: the origin from `heights.py`, the through road's axis from `cover.py`). Python needs geopandas, pyogrio,
rasterio, scipy, scikit-image, numba, pillow (12 or later, for AVIF), opencv-python-headless and fast-simplification.
The pilot (`assets/pilot*`) is Peter Sharpe, at his own request: `pilot_face.py` fits a head to his photos, `pilot_skin.py` takes its skin from them (both are given the photos' folder; the photos are
in no repository), and `pilot.py` adds his body, clothes, hair and glasses (`pilot_hair.py`). They need mediapipe and matplotlib besides, 2 GB of memory and some ten minutes.
The trees (`plants-trees.bin`): `trees.py`, ten minutes and 6 GB from swisstopo, format at its head; what they and the
meadow look like has no files, it is grown when the simulator starts.

### The page's part

`make_package.py` puts the module and every file of `assets/` into `feather-sim/` of the package as scripts that carry them as text, since a page
opened from a folder may not fetch; `make_site.py` takes them along. `page/fly.js` is in the page itself: the picture, the button, the loading.
The simulator is made while its files still arrive (`load` there, `Renderer::new`): `make_package.py` has them in the order in which they are waited for, and workers unpack them
(`page/unpack.js`).
The rest of `page/` comes with the module: `controls.js` (keys, mouse, touch, joysticks and their setting up), `instruments.js`, `sound.js`,
`lessons.js`, `flight.js` (the loop and what the pilot asks for), `keys.js` (the drawn keyboard, which the first flight opens with), `sheets.js` (weather, settings, lessons, debrief), and `forces.js` (the card of the forces' view, whose arrows, curtains and colors are in `app/src/forces.rs`). The help with the
sticks is in the module (`app/src/assist.rs`), as it acts between two pictures. `page/still.jpg` is a picture of `shot.py`.

Light has real units: illuminance in klx, luminance in kcd/m². Depth is reversed. Positions in shaders are relative to the camera.
