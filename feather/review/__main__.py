"""python -m feather.review compute TOPIC ... | page PACKAGE: see the package's docstring."""

import argparse
import importlib
import json
from pathlib import Path

import make_explorer
import make_package
from feather import design as d
from feather import review

DESIGN = Path(__file__).parents[2] / "designs" / "feather.json"

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("what", choices=("compute", "page"))
parser.add_argument("names", nargs="+", help="topics to compute, or the package whose page to write again")
parser.add_argument("--design", type=Path, default=DESIGN)
args = parser.parse_args()
params, perf = d.load_params(args.design), json.loads(args.design.with_name(f"{args.design.stem}.performance.json").read_text())
if args.what == "compute":
    review.SAVED.mkdir(parents=True, exist_ok=True)
    for topic in args.names:
        data = make_explorer.jsonable(importlib.import_module(f"feather.review.{topic}").compute(params, perf))
        path = review.SAVED / f"{topic}.json"
        path.write_text(json.dumps(dict(design=review.key(params), data=data), allow_nan=False, separators=(",", ":")) + "\n")
        print(path)
else:
    out = Path(args.names[0])
    page = json.loads((file := out / "analysis" / "page.json").read_text())
    own = page["designs"][page["order"][0]]
    own["review"] = make_explorer.jsonable(review.collect(params, perf, own))
    file.write_text(json.dumps(page, allow_nan=False, separators=(",", ":")))
    print(make_package.write_page(out))
