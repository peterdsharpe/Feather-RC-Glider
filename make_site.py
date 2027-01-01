"""
Publishes a design package's page: makes its public copy, and pushes that to the branch `gh-pages`, which GitHub shows on the web.

    uv run python make_site.py build/feather                     # Makes the copy, and pushes what has changed
    uv run python make_site.py build/feather --to build/site     # Only makes it, to look at

The package (make_package.py) stays as it is, but for its design review as a PDF, which needs a Chromium too (make_review_pdf.py). In the copy the large CAD files are zipped, the drawings' pictures have fewer
colors, and the page has a picture of the airplane, drawn from the package's 3D view, which needs a Chromium (make_renders.py).
The same files always make the same copy, so that a push uploads only what is new.
"""

import argparse
import json
import os
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path

from PIL import Image

import make_figures
import make_package
import make_review_pdf

ROOT = Path(__file__).parent
ZIPPED = ("cad/assembly.step", "cad/parts", "analysis/avl")  # Large, or many small files that go together
BRANCH = "gh-pages"
ALL = f"https://github.com/peterdsharpe/Feather-RC-Glider/archive/refs/heads/{BRANCH}.zip"  # GitHub zips a branch for who asks for it


def _zip(path: Path):
    """`path`, a file or a folder, replaced by a zip of it, without the dates, which would make it another file each time."""
    with zipfile.ZipFile(path.with_suffix(".zip"), "w") as z:
        for file in sorted(q for q in path.rglob("*") if q.is_file()) if path.is_dir() else [path]:
            z.writestr(zipfile.ZipInfo(str(file.relative_to(path.parent))), file.read_bytes(), zipfile.ZIP_DEFLATED, 9)
    shutil.rmtree(path) if path.is_dir() else path.unlink()


def make(package: Path, site: Path) -> Path:
    """The public copy of the design package at `package`, in the folder `site`, which it replaces."""
    if str(Path.home()) in (package / "README.txt").read_text():
        raise SystemExit(f"{package} names a folder of this computer, on its drawings too: make it again with today's make_package.py")
    if site.exists() and not (site / ".nojekyll").exists():
        raise SystemExit(f"{site} is something else than a copy made here: give a new folder")
    make_review_pdf.make(package)
    shutil.rmtree(site, ignore_errors=True)
    shutil.copytree(package, site)
    (site / ".nojekyll").touch()  # GitHub shows the files as they are
    for name in ZIPPED:
        _zip(site / name)
    for path in [*site.glob("drawings/*.png"), *site.glob("cut/*.png")]:  # Line drawings in flat colors: 64 are enough
        Image.open(path).convert("RGB").quantize(64, dither=Image.Dither.NONE).save(path, optimize=True)
    make_figures.plot_airplane(package, site / make_package.PICTURE)
    page = site / "analysis" / "page.json"
    data = json.loads(page.read_text())
    data["designs"][data["order"][0]]["package"]["zip"] = ALL
    page.write_text(json.dumps(data, allow_nan=False, separators=(",", ":")))
    make_package.write_page(site)
    return site


def publish(site: Path, repository: Path = ROOT) -> str | None:
    """The folder `site` as the next commit of the branch, pushed. Gives the commit; None where nothing has changed. No checkout is touched."""

    def git(*args: str, **env: str) -> str:
        return subprocess.run(["git", *args], cwd=site, check=True, stdout=subprocess.PIPE, text=True, env=os.environ | {"GIT_DIR": folder} | env).stdout.strip()

    folder = subprocess.run(["git", "rev-parse", "--absolute-git-dir"], cwd=repository, check=True, capture_output=True, text=True).stdout.strip()
    last = git("ls-remote", "origin", f"refs/heads/{BRANCH}").split("\t")[0]
    if last:
        git("fetch", "--quiet", "origin", last)
    with tempfile.TemporaryDirectory() as tmp:
        own = dict(GIT_INDEX_FILE=f"{tmp}/index", GIT_WORK_TREE=str(site.resolve()))
        git("add", "--all", "--force", ".", **own)
        tree = git("write-tree", **own)
    if last and git("rev-parse", f"{last}^{{tree}}") == tree:
        return None
    commit = git("commit-tree", tree, *(["-p", last] if last else []), "-m", f"The page, made at {git('rev-parse', '--short', 'HEAD')}")
    git("push", "--quiet", "origin", f"{commit}:refs/heads/{BRANCH}")
    return commit


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0].strip())
    parser.add_argument("package", type=Path, help="a design package's folder")
    parser.add_argument("--to", type=Path, help="only make the copy, in this folder")
    args = parser.parse_args()
    if args.to:
        print(make(args.package, args.to))
    else:
        with tempfile.TemporaryDirectory(dir=args.package.parent) as tmp:
            commit = publish(make(args.package, Path(tmp) / "site"))
        print(f"Pushed {commit[:7]}: {make_package.SITE} shows it in a minute or two" if commit else "Nothing has changed")
