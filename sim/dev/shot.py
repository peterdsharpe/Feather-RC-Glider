"""Pictures and numbers of the simulator from this machine's GPU (dev/chrome.py), for looking at a change:

    PY=/home/psharpe/gh/aerozoo-talk/.venv/bin/python
    $PY sim/dev/shot.py out.png [--view chase] [--weather '{"hour": 18}'] [--fly 5] [--do 'sim.look(1, 0, 1)'] [--size 1920x1080] [--frames 24]

draws `--frames` frames (so that what builds up over time has done so) after flying on for `--fly` seconds, saves the picture, and prints the
telemetry that is not zero, the console's messages, the milliseconds a frame takes, and the GPU's by pass. Several pictures of one run: repeat `--then 'JS' next.png`.
`window.still = true` in the JS holds the moment (with `sim.set_still(true)` the frames are averaged: a reference for the picture in motion).
A GPU with little to do runs slowly: for its real times, `--busy 4` draws each frame so many times over."""
import argparse, functools, http.server, json, sys, threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from chrome import chrome  # noqa: E402

SIM = Path(__file__).resolve().parents[1]


class Quiet(http.server.SimpleHTTPRequestHandler):
    extensions_map = {**http.server.SimpleHTTPRequestHandler.extensions_map, ".wasm": "application/wasm", ".js": "text/javascript"}

    def log_message(self, *a):
        pass

    def do_GET(self):  # The files there are, as the page's own list would have them
        if self.path != "/assets/list.json":
            return super().do_GET()
        folder = Path(self.directory) / "assets"
        body = json.dumps([str(p.relative_to(folder)) for p in sorted(folder.rglob("*")) if p.is_file()] if folder.is_dir() else []).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()


def serve(folder=SIM):
    server = http.server.ThreadingHTTPServer(("0.0.0.0", 0), functools.partial(Quiet, directory=str(folder)))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server.server_address[1]


DRAW = """async n => { let t = performance.now(), waits = []; for (let i = 0; i < n; i++) { await new Promise(requestAnimationFrame); if (!window.still) sim.advance(1 / 60); sim.draw(window.still ? 0 : 1 / 60); const now = performance.now(); waits.push(now - t); t = now; }
  waits.sort((a, b) => a - b); return waits[Math.floor(waits.length / 2)]; }"""


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("out")
    a.add_argument("--view", default="chase")
    a.add_argument("--weather", default="{}")
    a.add_argument("--fly", type=float, default=0.0)
    a.add_argument("--do", default="")
    a.add_argument("--size", default="1920x1080")
    a.add_argument("--frames", type=int, default=24)
    a.add_argument("--busy", type=int, default=0)
    a.add_argument("--level", help="low, medium, high or ultra")
    a.add_argument("--alone", action="store_true", help="no other picture is made meanwhile: for times")
    a.add_argument("--intel", action="store_true", help="on the graphics in the processor")
    a.add_argument("--least", action="store_true", help="a device with only the limits that WebGPU promises, and no features")
    a.add_argument("--then", nargs=2, action="append", default=[], metavar=("JS", "PNG"))
    a = a.parse_args()
    width, height = map(int, a.size.split("x"))
    port, said = serve(), []
    with chrome(width=width, height=height, alone=a.alone, intel=a.intel) as browser:
        page = browser.new_context(viewport=dict(width=width, height=height)).new_page()
        page.on("console", lambda m: said.append(f"{m.type}: {m.text}"[:1500]))
        page.on("pageerror", lambda e: said.append(f"error: {e}"[:1500]))
        page.goto(f"http://localhost:{port}/dev/index.html?still{f'&level={a.level}' if a.level else ''}{'&least' if a.least else ''}")
        page.wait_for_function("window.ready || window.failed", timeout=60000)
        if failed := page.evaluate("window.failed"):
            sys.exit(f"{failed}\n" + "\n".join(said))
        page.evaluate(f"sim.set_weather({json.dumps(a.weather)}); sim.set_view({json.dumps(a.view)}); sim.times(); {a.do}; sim.advance({a.fly})")
        for script, out in [("", a.out), *a.then]:
            if script:
                page.evaluate(script)
            wait = page.evaluate(DRAW, a.frames)
            page.screenshot(path=out)
            if a.busy:
                page.evaluate("async n => { for (let i = 0; i < 60; i++) { await new Promise(requestAnimationFrame); for (let k = 0; k < n; k++) sim.draw(1 / 60); } }", a.busy)
            print(f"{out}: {wait:.1f} ms a frame. {page.evaluate('sim.times()')}")
        print({k: round(v, 3) for k, v in page.evaluate("read()").items() if v})
    print("\n".join(dict.fromkeys(said)) or "nothing on the console")


if __name__ == "__main__":
    main()
