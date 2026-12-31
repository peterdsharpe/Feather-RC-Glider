# The flight simulator

Feather in a real valley, in a tab of the design's page: a rigid body with a flexing wing in an air that has wind, turbulence and thermals, drawn by
WebGPU. Rust, compiled to WebAssembly.

| Where | What |
|---|---|
| `flight/` | The flight, without a browser: the airplane, the air, the ground, the telemetry. Its axes and units are at the head of `flight/src/lib.rs` |
| `render/` | The picture: `renderer.rs` makes a frame; what stands in the world are `Layer`s (`frame.rs`), a file each |
| `shaders/` | WGSL. It has no imports: a shader is a list of these files (`wgsl!` in `render/src/gpu.rs`), and `common.wgsl` and `world.wgsl` come first |
| `app/` | What JavaScript sees (`Simulator`), and the cameras |
| `tables/`, `world/` | Python: the airplane's aerodynamic tables from `designs/feather_A.json`; the valley from swisstopo's open data |
| `page/` | The tab: controls, instruments, settings, sound, lessons |
| `dev/` | `shot.py`: a picture and the numbers from this machine's GPU, without the page. `index.html`: the module alone |
| `assets/` | What the Python writes and the module loads. Not in git: built, or taken from the last release |

```bash
sim/build.sh fast      # seconds: for looking at a change. Without "fast": for publishing
cargo test --workspace # from sim/: the flight's checks, and every shader parsed and validated
/home/psharpe/gh/aerozoo-talk/.venv/bin/python sim/dev/shot.py out.png --view chase --weather '{"hour": 18}' --fly 5
```

The valley's files (`assets/world-*`) come from `world/`, on a machine with 64 GB of memory: `python fetch.py` (36 GB from swisstopo, into `raw/`), then
`heights.py`, `materials.py`, `colors.py`, `cover.py` and `props.py`, in that order; they write to `out/`.

Light has real units: illuminance in klx, luminance in kcd/m². Depth is reversed. Positions in shaders are relative to the camera.
