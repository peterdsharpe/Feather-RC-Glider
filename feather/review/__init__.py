"""
What a design review asks of the airplane: how it was sized, why it is as it is, and the numbers to cross-check it with. The page shows it
(explorer/review/*.js, each on one topic), and the drawings take their reasons from it.

Each topic is a module here with

    data(params, perf, page, saved) -> dict     Quick (seconds), from the finished design: `page` is the package's own analyses
                                                (`make_explorer.analyze_one`), `saved` what its `compute` left, or None
    compute(params, perf) -> dict               If it has one: what takes minutes or more, for a cluster. Kept in designs/review/<topic>.json

    python -m feather.review compute sweeps     # Writes designs/review/sweeps.json
    python -m feather.review page build/feather # Puts today's `data` of every topic into a package made before, and writes its page again

A saved file is of one design: it has the key of its parameters, and another design's is refused.
"""

import hashlib
import importlib
import json
import pkgutil
from pathlib import Path

SAVED = Path(__file__).parents[2] / "designs" / "review"
TOPICS = sorted(m.name for m in pkgutil.iter_modules(__path__) if m.name != "__main__")


def key(params: dict) -> str:
    """Short and the same for the same design, whichever way it was loaded."""
    import numpy as np

    plain = {k: v if isinstance(v, (str, dict, type(None))) else np.array(v, dtype=float).round(12).tolist() for k, v in params.items()}
    return hashlib.sha1(json.dumps(plain, sort_keys=True).encode()).hexdigest()[:12]


def saved(topic: str, params: dict) -> dict | None:
    path = SAVED / f"{topic}.json"
    if not path.exists():
        return None
    data = json.loads(path.read_text())
    if data["design"] != key(params):
        raise SystemExit(f"{path} is of another design: run `python -m feather.review compute {topic}` for this one")
    return data["data"]


def collect(params: dict, perf: dict, page: dict) -> dict:
    """{topic: its data}"""
    return {topic: importlib.import_module(f"feather.review.{topic}").data(params, perf, page, saved(topic, params)) for topic in TOPICS}
