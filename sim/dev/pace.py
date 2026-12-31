"""What a visitor gets from the tab Fly of a package on this machine: frames a second in each 5 s of a flight, the level and size that the page
settles on, and the time of each pass on the GPU.

    /home/psharpe/gh/aerozoo-talk/.venv/bin/python sim/dev/pace.py build/feather-A-fly [--intel] [--size 2560x1440] [--level low] [--seconds 25]"""
import argparse, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from chrome import LOOK, chrome  # noqa: E402
from shot import serve  # noqa: E402

COUNT = """async () => {
  const gaps = [], busy = [], end = performance.now() + 5000, own = {};
  let last = performance.now(), cpu = 0;
  for (const f of ['advance', 'draw']) {  // The module's own time on the processor
    own[f] = flight.sim[f];
    flight.sim[f] = function (...a) { const t = performance.now(), got = own[f].apply(this, a); cpu += performance.now() - t; return got; };
  }
  while (performance.now() < end) { const now = await new Promise(requestAnimationFrame); gaps.push(now - last); last = now; busy.push(cpu); cpu = 0; }
  for (const f in own) delete flight.sim[f];
  const at = (x, q) => x.sort((a, b) => a - b)[Math.floor(q * (x.length - 1))].toFixed(1);
  return `${(gaps.length / 5).toFixed(0)} a second; between two: ${at(gaps, 0.5)} ms, 1 in 20 over ${at(gaps, 0.95)}, longest ${at(gaps, 1)}; processor ${at(busy, 0.5)} ms; ${(p => `${p.level}, ${p.width} x ${p.height}, ${p.changes} changes`)(JSON.parse(flight.sim.pace()))}, canvas ${flight.canvas.width} x ${flight.canvas.height}`;
}"""


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("package", type=Path)
    a.add_argument("--intel", action="store_true")
    a.add_argument("--size", default="2560x1440")
    a.add_argument("--level", help="as the visitor's own setting")
    a.add_argument("--seconds", type=int, default=25)
    a.add_argument("--shot", help="a picture at the end, .jpg")
    a = a.parse_args()
    width, height = map(int, a.size.split("x"))
    said, port = [], serve(a.package.resolve())
    with chrome(width=width, height=height, alone=True, intel=a.intel) as browser:
        page = browser.new_context(viewport=dict(width=width, height=height)).new_page()
        page.on("console", lambda m: said.append(f"{m.type}: {m.text}"[:500]))
        page.on("pageerror", lambda e: said.append(f"error: {e}"[:500]))
        page.goto(f"http://localhost:{port}/index.html#tab=fly")
        page.click("[data-start]", timeout=20000)
        start = page.evaluate("performance.now()")
        page.wait_for_function("document.querySelector('.fly.flying')", timeout=170000)
        print("the start [ms]: " + page.evaluate("performance.getEntriesByType('mark').filter(m => m.name.startsWith('feather')).map(m => `${m.name.slice(8)} ${Math.round(m.startTime)}`).join(', ')"))
        print(f"{(page.evaluate('performance.now()') - start) / 1000:.1f} s from the button to the flight")
        page.evaluate("window.flight = document.querySelector('.fly').viewer; flight.act('full')")
        print(page.evaluate("flight.sim.pace()"))
        if a.level:
            page.evaluate(f"flight.prefs.picture = '{a.level}'; flight.sim.hold_pace('{a.level}', 1)")
        page.evaluate("flight.throwIt()")
        devtools = page.context.new_cdp_session(page)
        devtools.send("Performance.enable")

        def spent():  # By Chrome's own account [s]
            return {m["name"]: m["value"] for m in devtools.send("Performance.getMetrics")["metrics"] if m["name"] in ("Timestamp", "ScriptDuration", "LayoutDuration", "RecalcStyleDuration", "TaskDuration")}

        before = spent()
        for _ in range(a.seconds // 5):
            print(page.evaluate(COUNT))
        now = spent()
        print("of each second the page's thread was at [ms]: " + ", ".join(f"{k[:-8].lower()} {1000 * (v - before[k]) / (now['Timestamp'] - before['Timestamp']):.0f}" for k, v in now.items() if k != "Timestamp"))
        page.evaluate("flight.sim.times()")  # From now on by pass, which costs a little
        page.wait_for_timeout(1500)
        print(page.evaluate("flight.sim.times()"))
        low, high = page.evaluate(LOOK)
        if a.shot:
            page.screenshot(path=a.shot, quality=85)
    print("\n".join(dict.fromkeys(said)) or "nothing on the console")
    if high - low < 8 or any("WebGPU: " in s for s in said):
        sys.exit(f"The picture is wrong: green from {low} to {high}, or the errors above")


if __name__ == "__main__":
    main()
