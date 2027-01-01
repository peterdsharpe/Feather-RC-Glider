"""The design review's topics (feather/review): each gives plain numbers for the final design, and its saved file is of that design."""
import json
from pathlib import Path

import pytest

from feather import design as d
from feather import review

DESIGN = Path(__file__).parents[1] / "designs" / "feather.json"


def test_a_saved_file_is_of_its_design(tmp_path, monkeypatch):
    monkeypatch.setattr(review, "SAVED", tmp_path)
    params = d.load_params(DESIGN)
    assert review.saved("x", params) is None
    (tmp_path / "x.json").write_text(json.dumps(dict(design=review.key(params), data=dict(a=1))))
    assert review.saved("x", params) == dict(a=1)
    with pytest.raises(SystemExit):
        review.saved("x", dict(params, wing_dihedral=params["wing_dihedral"] + 0.1))


def test_every_saved_file_is_of_the_final_design():
    params = d.load_params(DESIGN)
    for path in review.SAVED.glob("*.json"):
        assert review.saved(path.stem, params) is not None
