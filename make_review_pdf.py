"""
The design tabs of a package's page as one document, design-review.pdf, for a reader who prints it or marks it up.

    uv run python make_review_pdf.py <package>

needs a Chromium (make_renders.py). The page then links to it. Nothing is written twice: the document is the page's own tabs, every fold
open, drawn at the width of the paper (explorer/review/print.js).
"""

import argparse
import re
import subprocess
import tempfile
from pathlib import Path

import make_package
import make_renders

NAME = "design-review.pdf"


def make(package: Path) -> Path:
    out = package / NAME
    with tempfile.TemporaryDirectory() as tmp:
        run = subprocess.run(
            [make_renders.browser(), "--headless", "--no-sandbox", "--enable-unsafe-swiftshader", f"--user-data-dir={tmp}/profile", "--window-size=900,1200",
             "--virtual-time-budget=60000", "--run-all-compositor-stages-before-draw", "--no-pdf-header-footer", "--generate-pdf-document-outline",
             f"--print-to-pdf={out.resolve()}", f"{(package / 'index.html').resolve().as_uri()}#print=1"],
            capture_output=True, text=True, timeout=1200)
    if not out.exists():
        raise RuntimeError(f"The browser printed nothing: {run.stderr[-2000:]}")
    # No date, so that the same page prints the same file, and a push uploads it only when it has changed (make_site.py)
    out.write_bytes(re.sub(rb"(?<=Date \(D:)\d{14}", b"20000101000000", out.read_bytes()))
    make_package.write_page(package)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0].strip())
    parser.add_argument("package", type=Path, help="a design package's folder")
    path = make(parser.parse_args().package)
    print(f"{path}: {path.stat().st_size / 1e6:.1f} MB")
