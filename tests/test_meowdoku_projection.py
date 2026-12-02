"""Article 262a5e39 section 3: projection geometry apart from the lens prescription (server side).

Reads the same table of cases as tests/meowdoku_projection_check.mjs. Imports
no server module, so it collects under any interpreter.
"""
import json
import math
import sys
from pathlib import Path

import pytest

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "examples")]
from meowdoku.marble_projection import (PROJECTIONS, half_field_limit, image_circle_radius,
                                        image_radius, field_angle, gate_fields)
from meowdoku.marble_camera_back import BACK_SCHEMA, BACK_PRESETS, apply_camera_back

CASES = json.loads((Path(__file__).with_name("meowdoku_projection_cases.json")).read_text(encoding="utf-8"))


def test_family_list_matches_the_page():
    assert PROJECTIONS == ("rectilinear", "equidistant", "equisolid", "stereographic", "orthographic")


@pytest.mark.parametrize("case", CASES["forward"], ids=lambda c: f"{c['projection']}-{c['theta_degrees']}")
def test_closed_form_and_inverse(case):
    theta = math.radians(case["theta_degrees"])
    radius = image_radius(case["projection"], theta, case["focal_length_m"])
    assert radius == pytest.approx(case["radius_m"], rel=1e-9)
    assert field_angle(case["projection"], radius, case["focal_length_m"]) == pytest.approx(theta, rel=1e-9)


@pytest.mark.parametrize("projection", PROJECTIONS)
def test_each_family_is_one_to_one_up_to_its_own_limit(projection):
    limit, closed = half_field_limit(projection)
    last = -1.
    for step in range(401):
        if step == 400 and not closed:
            break
        radius = image_radius(projection, limit * step / 400, .015)
        assert radius > last
        last = radius
    assert (image_circle_radius(projection, .015) == math.inf) is (not closed)
    with pytest.raises(ValueError, match="positive and finite"):
        image_radius(projection, .1, 0.)


@pytest.mark.parametrize("gate", CASES["gates"], ids=lambda g: f"{g['projection']}-{g['gate_width_m']}")
def test_gate_fields_are_three_separate_numbers(gate):
    fields = gate_fields(gate["projection"], gate["gate_width_m"], gate["gate_height_m"], gate["focal_length_m"])
    for key in ("image_circle_radius_m", "horizontal_degrees", "vertical_degrees", "diagonal_degrees"):
        if gate[key] is None:
            assert fields[key] is None
        else:
            assert fields[key] == pytest.approx(gate[key], rel=1e-9)


def test_domains_refuse_what_they_cannot_map():
    for projection, degrees in CASES["refuse_forward"]:
        with pytest.raises(ValueError):
            image_radius(projection, math.radians(degrees), .015)
    for projection, radius, focal in CASES["refuse_inverse"]:
        with pytest.raises(ValueError):
            field_angle(projection, radius, focal)
    with pytest.raises(ValueError, match="unknown projection"):
        image_radius("fisheye", .1, .015)


def test_page_module_is_exported_and_published():
    root = Path(__file__).resolve().parents[1]
    assert '"marble_projection.js"' in (root / "examples/meowdoku/web_export.py").read_text(encoding="utf-8")
    assert "marble_projection.js " in (root / "tools/publish_marble_studio_product.py").read_text(encoding="utf-8")


def test_resolved_camera_is_the_rectilinear_family():
    width, height = BACK_PRESETS["film_6x6"]
    back = dict(schema=BACK_SCHEMA, key="film_6x6", width_m=width, height_m=height, fit="center_crop")
    selection = dict(focal_length_m=.015)
    for aspect in (1., 1.5, 2.):
        # A tripod camera focused at 110 mm: the rectilinear law applies at the lens-to-film distance v.
        camera = apply_camera_back(dict(fov_degrees=77., lens_selection=selection, focus_distance_m=.11, aperture_radius_m=.001), back, aspect)
        gate = camera["sensor_gate"]
        assert camera["image_distance_m"] == pytest.approx(.015 * .11 / (.11 - .015))
        fields = gate_fields("rectilinear", gate["width_m"], gate["height_m"], camera["image_distance_m"])
        assert fields["vertical_degrees"] == pytest.approx(camera["fov_degrees"])
        assert fields["diagonal_degrees"] > fields["horizontal_degrees"] and fields["diagonal_degrees"] < 180
