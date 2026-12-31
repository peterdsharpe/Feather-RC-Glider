"""Pictures of the tab Fly as a visitor has it, on this machine's GPU (dev/chrome.py): the page of a design package with the simulator in it
(make_package.py, --page-only for a change of sim/page or of the module).

    /home/psharpe/gh/aerozoo-talk/.venv/bin/python sim/dev/tab.py build/feather-A [--size 1280x720] [--dark] [--full] [--phone] [--file] 'JS' out.jpg ['JS' out.jpg ...]

starts the simulator, then runs each script (`flight` is the page's; it may await) and takes a picture after half a second."""
import argparse, os, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from chrome import LOOK, chrome  # noqa: E402
from shot import serve  # noqa: E402


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("package", type=Path)
    a.add_argument("shots", nargs="+", metavar="JS PNG")
    a.add_argument("--size", default="1280x720")
    a.add_argument("--dark", action="store_true")
    a.add_argument("--full", action="store_true")
    a.add_argument("--intel", action="store_true", help="on the graphics in the processor")
    a.add_argument("--phone", action="store_true", help="as a touch screen")
    a.add_argument("--file", action="store_true", help="opened from its folder, not from a server")
    a = a.parse_args()
    width, height = map(int, a.size.split("x"))
    said, port = [], serve(a.package.resolve())
    with chrome(width=width, height=height, intel=a.intel) as browser:
        page = browser.new_context(viewport=dict(width=width, height=height), color_scheme="dark" if a.dark else "light", has_touch=a.phone, is_mobile=a.phone).new_page()
        page.on("console", lambda m: said.append(f"{m.type}: {m.text}"[:1500]))
        page.on("pageerror", lambda e: said.append(f"error: {e} {e.stack}"[:1500]))
        folder = f"file://wsl.localhost/{os.environ.get('WSL_DISTRO_NAME', 'Ubuntu')}{a.package.resolve()}"
        page.goto(f"{folder if a.file else f'http://localhost:{port}'}/index.html#tab=fly")
        try:
            page.click("[data-start]", timeout=20000)
            page.wait_for_function("document.querySelector('.fly.flying') || !document.querySelector('.fly progress')", timeout=90000)
            page.evaluate("window.flight = document.querySelector('.fly').viewer")
            if a.full:
                page.evaluate("flight.act('full')")
            low, high = page.evaluate(LOOK)
            if high - low < 8:
                sys.exit(f"The canvas has one color: green from {low} to {high}")
            for script, out in zip(a.shots[::2], a.shots[1::2]):
                got = page.evaluate(f"(async () => {{ const wait = s => new Promise(r => setTimeout(r, 1000 * s)); {script} }})()")
                page.wait_for_timeout(500)
                page.screenshot(path=out, **(dict(quality=80) if out.endswith(".jpg") else {}))
                print(out, got if got is not None else "")
        finally:
            print("\n".join(dict.fromkeys(said)) or "nothing on the console")


if __name__ == "__main__":
    main()
