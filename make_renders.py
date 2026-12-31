"""
Pictures of a design from its 3D view: the page's own scene (explorer/viewer.js), drawn without a window.

    uv run python make_renders.py <package or page.json> <out_dir> [view ...]

reads the meshes in the analysis/page.json of a design package (make_package.py) and writes out_dir/<view>.png for each of
`VIEWS` (or those named), and <view>-transparent.png, the same without a background. It needs a Chromium: the one that
`FEATHER_BROWSER` names, else one on the path, else one that playwright installed. A graphics card is not needed.
"""

import argparse
import base64
import functools
import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import make_explorer as explorer

# Each picture's view (`VIEWS` of explorer/viewer.js), its size [px], and what else `FeatherViewer.stills` takes
VIEWS = dict(
    hero=dict(view="iso", width=2400, height=1350),
    top=dict(view="top", width=2400, height=1500, ortho=True),
    front=dict(view="front", width=2400, height=800, ortho=True),
    side=dict(view="side", width=2400, height=800, ortho=True),
    pod=dict(view="pod", width=2000, height=1300),
    wing_root=dict(view="root", width=2000, height=1300),
    tail=dict(view="tail", width=2000, height=1300),
    horns=dict(view="horns", width=2000, height=1300),
    exploded=dict(view="iso", width=2400, height=1500, explode=1),
)
LIGHT = "#ffffff"


def browser() -> str:
    """The path of a Chromium."""
    playwright = sorted(Path.home().glob(".cache/ms-playwright/chromium*/chrome-*/chrome*"))
    found = [os.environ.get("FEATHER_BROWSER"), *map(shutil.which, ("chrome-headless-shell", "chromium", "chromium-browser", "google-chrome")),
             *(str(p) for p in reversed(playwright) if p.name in ("chrome", "chrome-headless-shell"))]
    path = next(filter(None, found), None)
    if path is None:
        raise SystemExit("No Chromium found: name one in FEATHER_BROWSER")
    return path


def render(mesh: dict, shots: dict, dark: bool = False) -> dict:
    """{name: PNG bytes} of `shots` (as `VIEWS`, and `background`, a color; without one it is transparent) of a page's `mesh`."""
    data = json.dumps([mesh, shots, dark], separators=(",", ":")).replace("</", "<\\/")
    return {name: base64.b64decode(url.split(",")[1]) for name, url in evaluate(f"FeatherViewer.stills(...{data})").items()}


def evaluate(expression: str, *flags) -> dict:
    """The object that a JavaScript `expression` gives on a page with the viewer, in a browser with `flags`."""
    source = explorer.SOURCE
    script = f"""const out = document.createElement('pre'); document.body.append(out);
      try {{ out.textContent = JSON.stringify({expression}); }} catch (e) {{ out.textContent = JSON.stringify({{ error: String(e) }}); }}"""
    with tempfile.TemporaryDirectory() as tmp:
        page = Path(tmp) / "stills.html"
        page.write_text("<!DOCTYPE html><meta charset='utf-8'><body>" + "".join(
            f"<script>{text}</script>" for text in ((source / "vendor" / "three.min.js").read_text(), (source / "viewer.js").read_text(), script)))
        run = subprocess.run([browser(), "--headless", "--no-sandbox", "--enable-unsafe-swiftshader", f"--user-data-dir={tmp}/profile", *flags, "--dump-dom", page.as_uri()],
                             capture_output=True, text=True, timeout=1200)
    found = re.search(r"<pre>(\{.*?\})</pre>", run.stdout, re.S)
    if found is None:
        raise RuntimeError(f"The browser drew nothing: {run.stderr[-2000:]}")
    result = json.loads(found[1])
    if "error" in result:
        raise RuntimeError(result["error"])
    return result


def write(source: Path, out: Path, names=(), log=functools.partial(print, flush=True)) -> list:
    """The pictures of the package or page.json at `source`, in `out`; returns their paths."""
    data = json.loads((source / "analysis" / "page.json" if source.is_dir() else source).read_text())
    mesh = data["designs"][data["order"][0]]["mesh"]
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    for name in names or VIEWS:  # One at a time: a picture is large, and a browser's answer is one string
        for path, picture in render(mesh, {f"{name}.png": dict(VIEWS[name], background=LIGHT), f"{name}-transparent.png": VIEWS[name]}).items():
            (out / path).write_bytes(picture)
            paths.append(out / path)
        log(out / f"{name}.png")
    return paths


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0].strip())
    parser.add_argument("source", type=Path, help="a design package's folder, or its analysis/page.json")
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("views", nargs="*", metavar="view", help=f"of {', '.join(VIEWS)} (default: all)")
    args = parser.parse_args()
    if unknown := set(args.views) - set(VIEWS):
        parser.error(f"no such view: {', '.join(sorted(unknown))}")
    write(args.source, args.out_dir, args.views)
