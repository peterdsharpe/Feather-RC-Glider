"""Smoke test of the drawing sheet: it renders, legibly, for the 2023 design and for a modified one."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.text
import pytest

ROOT = Path(__file__).resolve().parents[1]

from feather import design as d
from feather import drawing


def text_overlaps(fig) -> list:
    """Pairs of texts on `fig` whose boxes overlap by more than 1 pixel each way."""
    renderer = fig.canvas.get_renderer()
    boxes = [
        (t.get_text(), matplotlib.text.Text.get_window_extent(t, renderer).padded(-1))  # Without leaders
        for t in fig.findobj(matplotlib.text.Text)
        if t.get_text().strip() and t.get_visible()
    ]
    return [
        (a, b)
        for i, (a, box_a) in enumerate(boxes)
        for b, box_b in boxes[i + 1:]
        if box_a.overlaps(box_b)
    ]


def modified() -> dict:
    params = d.load_params(ROOT / "designs" / "design_2023.json")
    params.update(vtail_chords=[1.2 * c for c in params["vtail_chords"]], wing_dihedral=8.0, **d.kulfan_parameters("sd7037"))
    return params


@pytest.mark.parametrize(
    "name, params",
    [
        ("design_2023", d.load_params(ROOT / "designs" / "design_2023.json")),
        ("modified", modified()),
    ],
)
def test_make_drawing(name, params, tmp_path, monkeypatch):
    figures = []
    monkeypatch.setattr(plt, "close", figures.append)  # Keep the figure, to check it
    # The 2023 design's analysis, for the tables only (an analysis takes minutes)
    perf = json.loads((ROOT / "designs" / "design_2023.performance.json").read_text())
    paths = drawing.make_drawing(params, tmp_path / name, subtitle=name, perf=perf)
    assert [p.suffix for p in paths] == [".png", ".pdf"]
    for p in paths:
        assert p.stat().st_size > 10_000
    (fig,) = figures
    assert tuple(fig.get_size_inches()) == drawing.PAGE
    assert text_overlaps(fig) == []
    texts = " ".join(t.get_text() for t in fig.findobj(matplotlib.text.Text))
    assert f"{params['wing_dihedral']:.1f}°" in texts
