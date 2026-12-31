"""The flight simulator's daylight against published clear-sky models (sim/tables/sky_light.py)."""

import importlib.util
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location("sky_light", Path(__file__).parents[1] / "sim/tables/sky_light.py")
sky_light = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sky_light)


def test_the_light_on_the_ground_is_that_of_clear_air():
    """Direct light, the sky's, and both together lie between two models' or within 15 % of the nearer, from 5 to 65 degrees of sun."""
    air = sky_light.Air()
    for elevation, (*direct, sky_a, sky_b) in sky_light.REFERENCE.items():
        sine = np.sin(np.radians(elevation))
        beam, sky = air.light(elevation)
        both = [direct[0] * sine + sky_a, direct[1] * sine + sky_b]
        for name, value, models in (("direct", beam, direct), ("sky", sky, (sky_a, sky_b)), ("both", beam * sine + sky, both)):
            assert 0.85 * min(models) < value < 1.15 * max(models), (elevation, name, value, models)
