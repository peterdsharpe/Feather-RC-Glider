"""
The public copy of a design package: the zip that .github/workflows/pages.yml puts on the web, and that a visitor can download.

    uv run python make_site.py build/feather build/feather.zip

The package (make_package.py) stays as it is, but for its design review as a PDF, which needs a Chromium too (make_review_pdf.py). In the copy the large CAD files are zipped, the drawings' pictures have fewer
colors, and the page has a picture of the airplane, drawn from the package's 3D view, which needs a Chromium (make_renders.py).
The zip goes to a GitHub release and never into Git: README.md, "Publishing the page".
"""

import argparse
import json
import shutil
import tempfile
from pathlib import Path

from PIL import Image

import make_figures
import make_package
import make_review_pdf

ZIPPED = ("cad/assembly.step", "cad/parts", "analysis/avl")  # Large, or many small files that go together


def make(package: Path, target: Path) -> Path:
    """The site of the design package at `package`, as the zip `target`, in which all is in one folder of the zip's own name."""
    if str(Path.home()) in (package / "README.txt").read_text():
        raise SystemExit(f"{package} names a folder of this computer, on its drawings too: make it again with today's make_package.py")
    make_review_pdf.make(package)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        site = Path(tmp) / target.stem
        shutil.copytree(package, site)
        for name in ZIPPED:
            path = site / name
            shutil.make_archive(path.with_suffix(""), "zip", path.parent, path.name)
            shutil.rmtree(path) if path.is_dir() else path.unlink()
        for path in [*site.glob("drawings/*.png"), *site.glob("cut/*.png")]:  # Line drawings in flat colors: 64 are enough
            Image.open(path).convert("RGB").quantize(64, dither=Image.Dither.NONE).save(path, optimize=True)
        make_figures.plot_airplane(package, site / make_package.PICTURE)
        page = site / "analysis" / "page.json"
        data = json.loads(page.read_text())
        data["designs"][data["order"][0]]["package"]["zip"] = target.name
        page.write_text(json.dumps(data, allow_nan=False, separators=(",", ":")))
        make_package.write_page(site)
        return Path(shutil.make_archive(target.with_suffix(""), "zip", tmp, site.name))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0].strip())
    parser.add_argument("package", type=Path, help="a design package's folder")
    parser.add_argument("zip", type=Path, help="the .zip to write")
    args = parser.parse_args()
    path = make(args.package, args.zip)
    print(f"{path}: {path.stat().st_size / 1e6:.0f} MB")
