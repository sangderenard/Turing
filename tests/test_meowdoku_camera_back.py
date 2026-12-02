"""Physical back geometry and thin-lens conjugates survive the real still/live camera validation path.

The camera is a tripod camera: a lens of focal length f focused at axial distance u
stands v = f u / (u - f) from the film, and the field, magnification and film light
follow v at every focus.
"""
import json
import math
import sys
from pathlib import Path

import pytest

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "examples")]
from meowdoku.marble_camera_back import BACK_SCHEMA, BACK_PRESETS, camera_back, sensor_gate, apply_camera_back, ring_focus
from meowdoku.marble_lens_contract import apply_lens_selection, SELECTION_SCHEMA, SPECTRAL_ROOT
from meowdoku.marble_photo import decode_upload, PhotoError
from meowdoku.marble_live import update_live
from tests.test_meowdoku_marble_photo import photo_payload, _wire
from tests.test_meowdoku_marble_live import fake_jobs


def back(key="full_frame"):
    width, height = BACK_PRESETS[key]
    return dict(schema=BACK_SCHEMA, key=key, width_m=width, height_m=height, fit="center_crop")


def lens(f=.05):
    return dict(schema=SELECTION_SCHEMA, key=None, source_sha256=None,
                focal_length_m=f, f_number=8., sensor_height_m=.024)


def camera(f=.05, focus=.11):
    return apply_lens_selection(dict(fov_degrees=18., focus_distance_m=focus, aperture_radius_m=.002), lens(f))


def image_distance(f, u=.11):
    return f * u / (u - f)


@pytest.mark.parametrize("key", BACK_PRESETS)
@pytest.mark.parametrize("aspect", [.5, 1., 1.5, 2., 10.])
def test_crop_fits_inside_back_without_stretch(key, aspect):
    chosen = back(key)
    gate = sensor_gate(chosen, aspect)
    assert gate["width_m"] <= chosen["width_m"] + 1e-15
    assert gate["height_m"] <= chosen["height_m"] + 1e-15
    assert gate["width_m"] / gate["height_m"] == pytest.approx(aspect)
    assert min(abs(gate["width_m"] - chosen["width_m"]), abs(gate["height_m"] - chosen["height_m"])) < 1e-15
    c = camera(.1)
    result = apply_camera_back(c, chosen, aspect)
    # Shader ray slopes are exactly the physical cropped gate over the lens-to-film distance.
    v = image_distance(.1)
    slope = math.tan(math.radians(result["fov_degrees"]) / 2)
    assert result["image_distance_m"] == pytest.approx(v)
    assert slope == pytest.approx(gate["height_m"] / (2 * v))
    assert slope * aspect == pytest.approx(gate["width_m"] / (2 * v))
    assert result["film_irradiance_ratio"] == pytest.approx(math.pi * c["aperture_radius_m"] ** 2 / v ** 2)
    assert result["aperture_radius_m"] == c["aperture_radius_m"]
    assert result["focus_distance_m"] == c["focus_distance_m"]


def test_default_identity_and_back_fov_are_resolution_independent():
    c = camera()
    resolved = apply_camera_back(c, None)
    assert apply_camera_back(resolved, None) == resolved
    assert math.tan(math.radians(resolved["fov_degrees"]) / 2) == pytest.approx(.024 / (2 * image_distance(.05)))
    assert resolved["working_f_number"] == pytest.approx(image_distance(.05) / (2 * c["aperture_radius_m"]))
    first = apply_camera_back(c, back("aps_c"))
    assert first["fov_degrees"] < resolved["fov_degrees"]
    for edge in (128, 256, 512, 4096, 32768):
        result = apply_camera_back({**c, "resolution": edge, "tile_edge": 256}, back("aps_c"))
        assert result["sensor_gate"] == first["sensor_gate"]
        assert result["fov_degrees"] == first["fov_degrees"]
        assert result["resolution"] == edge
    assert apply_camera_back(first, first["camera_back"]) == first
    assert apply_camera_back(first, None) == resolved
    assert apply_camera_back(apply_lens_selection(first, lens()), None) == resolved


def test_original_lens_anchor_prevents_repeated_crop_and_clear_restores_framing():
    original = dict(fov_degrees=18., focus_distance_m=.11, aperture_radius_m=.002)
    c = apply_camera_back(original, back("aps_c"))
    assert apply_camera_back(c, back("aps_c")) == c
    cleared = apply_camera_back(c, None)
    assert cleared == apply_camera_back(original, None)
    assert cleared["back_reference_fov_degrees"] == pytest.approx(18)
    f = .024 / (2 * math.tan(math.radians(9)))
    assert cleared["focal_length_m"] == pytest.approx(f)
    assert cleared["image_distance_m"] == pytest.approx(image_distance(f))


@pytest.mark.parametrize("change", [{"width_m":True}, {"width_m":float("nan")}, {"width_m":10**400},
    {"height_m":0}, {"width_m":.3}, {"key":"unknown"}, {"fit":"stretch"}, {"extra":1}, {"schema":"v0"}])
def test_malformed_or_spoofed_back_rejected(change):
    with pytest.raises(ValueError):
        camera_back({**back(), **change})


def test_custom_and_wide_field_bounds():
    custom = {**back(), "key":"custom", "width_m":.3, "height_m":.001}
    assert sensor_gate(custom)["height_m"] == .001
    # No housing or projection limit lies at 100 degrees: the gate's slope is finite.
    wide = apply_camera_back(camera(.012), back("large_4x5"))
    assert math.tan(math.radians(wide["fov_degrees"]) / 2) == pytest.approx(.095 / (2 * image_distance(.012)))
    six = apply_camera_back(camera(.015), back("film_6x6"))
    assert 100 < six["fov_degrees"] < 180
    assert math.tan(math.radians(six["fov_degrees"]) / 2) == pytest.approx(.028 / image_distance(.015))
    # Nothing nearer than the focal length can be focused.
    with pytest.raises(ValueError, match="cannot focus at 50.00 mm"):
        apply_camera_back(camera(.05, .05), None)


def test_extension_moves_the_focus_range_and_the_lens_with_it():
    # 50 mm of extension on a 50 mm lens: v runs from 100 mm, so focus reaches no farther than 100 mm.
    extended = {**camera(.05, .09), "lens_extension_m": .05}
    result = apply_camera_back(extended, None)
    assert result["image_distance_m"] == pytest.approx(image_distance(.05, .09))
    assert result["lens_extension_m"] == .05
    with pytest.raises(ValueError, match="cannot focus farther than 100.00 mm"):
        apply_camera_back({**extended, "focus_distance_m": .11}, None)
    assert ring_focus(.05, .1, .05) == math.inf
    assert ring_focus(.05, .09, .05) == pytest.approx(.05 * (image_distance(.05, .09) - .05) / (image_distance(.05, .09) - .1))
    assert ring_focus(.05, .3, 0) == .3


def test_compound_lens_keeps_its_own_film():
    compound = dict(optical_mode="compound-manifest-four-group", fov_degrees=17.4, focus_distance_m=.3,
                    aperture_radius_m=.01, back_reference_fov_degrees=12., image_distance_m=1.)
    result = apply_camera_back(compound, None)
    assert result["fov_degrees"] == 17.4 and "image_distance_m" not in result and "back_reference_fov_degrees" not in result
    with pytest.raises(ValueError, match="own physical film"):
        apply_camera_back(compound, back())


def test_still_wire_preserves_back_and_original_pixel_choices(photo_payload):
    store, digest, vertices, normals, ids = photo_payload
    for edge in (128, 256, 512, 768, 1024, 2048, 4096):
        c = {**camera(), "resolution":edge, "camera_back":back("aps_c"), "sensor_gate":{"height_m":9}}
        result = decode_upload(_wire(digest, vertices, normals, ids, camera=c), store)[3]["camera"]
        assert result["resolution"] == edge
        assert result["sensor_gate"]["height_m"] == .0157
        assert result["fov_degrees"] == pytest.approx(math.degrees(2 * math.atan(.0157 / (2 * image_distance(.05)))))
        assert result["camera_back"] == back("aps_c")
    with pytest.raises(PhotoError):
        decode_upload(_wire(digest, vertices, normals, ids, camera={**c, "camera_back":{**back(), "width_m":9}}), store)


def test_live_wire_uses_existing_shader_viewport_aspect(photo_payload):
    store, digest, vertices, normals, ids = photo_payload
    c = {**camera(), "resolution":256, "camera_back":back()}
    config = decode_upload(_wire(digest, vertices, normals, ids, camera=c, transport="fixed:3",
        live=dict(session_id="a"*32, aspect=2.01)), store)[3]
    aspect = config["live"]["aspect"]
    assert config["camera"]["sensor_gate"] == sensor_gate(back(), aspect)


def test_live_back_edits_clear_and_invalid_edit_preserve_prior_control(tmp_path):
    jobs, digest, directory = fake_jobs(tmp_path)
    jobs.spectral_root = SPECTRAL_ROOT
    update_live(jobs, digest, {"revision":1, "camera":{"camera_back":back("aps_c")}})
    path = directory / "live-control.json"
    first = path.read_bytes()
    chosen = json.loads(first)["camera"]
    assert chosen["sensor_gate"]["height_m"] == .0157
    with pytest.raises(PhotoError):
        update_live(jobs, digest, {"revision":2, "camera":{"camera_back":{**back(), "height_m":.1}}})
    assert path.read_bytes() == first
    update_live(jobs, digest, {"revision":2, "camera":{"camera_back":None, "fov_degrees":18}})
    cleared = json.loads(path.read_bytes())["camera"]
    # The bare 18 degree field is the lens at infinity; at its focus the field is narrower.
    assert cleared["back_reference_fov_degrees"] == pytest.approx(18)
    assert math.tan(math.radians(cleared["fov_degrees"]) / 2) == pytest.approx(.024 / (2 * cleared["image_distance_m"]))
    assert "sensor_gate" not in cleared and "camera_back" not in cleared


def test_six_by_six_on_fifteen_mm_reaches_still_and_live(photo_payload, tmp_path):
    """The field the page sends for a 6 x 6 back on a 15 mm lens focused at 110 mm passes both request paths."""
    store, digest, vertices, normals, ids = photo_payload
    v = image_distance(.015)
    wide = math.degrees(2 * math.atan(.028 / v))
    assert wide > 116
    c = {**camera(.015), "resolution": 256, "camera_back": back("film_6x6"), "fov_degrees": wide}
    still = decode_upload(_wire(digest, vertices, normals, ids, camera=c), store)[3]["camera"]
    assert still["fov_degrees"] == pytest.approx(wide)
    assert math.tan(math.radians(still["fov_degrees"]) / 2) == pytest.approx(still["sensor_gate"]["height_m"] / (2 * v))
    jobs, live_digest, directory = fake_jobs(tmp_path)
    jobs.spectral_root = SPECTRAL_ROOT
    update_live(jobs, live_digest, {"revision": 1, "camera": {
        "lens_selection": lens(.015), "camera_back": back("film_6x6"), "fov_degrees": wide, "focus_distance_m": .11}})
    live = json.loads((directory / "live-control.json").read_text(encoding="utf-8"))["camera"]
    assert math.tan(math.radians(live["fov_degrees"]) / 2) == pytest.approx(live["sensor_gate"]["height_m"] / (2 * v))
    assert live["sensor_gate"]["width_m"] <= .056 + 1e-15 and live["fov_degrees"] < 180
    with pytest.raises(PhotoError, match="below 180 degrees"):
        update_live(jobs, live_digest, {"revision": 2, "camera": {"fov_degrees": 180}})


def test_projection_family_keeps_film_slope_and_reports_its_own_fields():
    from meowdoku.marble_projection import gate_fields
    fish = apply_camera_back({**camera(.015, .5), "lens_projection": "equidistant"}, back("film_6x6"))
    v = image_distance(.015, .5)
    # fov_degrees stays the film's slope angle: the shader turns it back into film coordinates.
    assert math.tan(math.radians(fish["fov_degrees"]) / 2) == pytest.approx(.028 / v)
    assert fish["projection_fields"] == gate_fields("equidistant", .056, .056, v)
    assert fish["projection_fields"]["vertical_degrees"] == pytest.approx(math.degrees(.056 / v))
    assert apply_camera_back(fish, fish["camera_back"]) == fish
    ortho = apply_camera_back({**camera(.015, .5), "lens_projection": "orthographic"}, back("film_6x6"))
    assert ortho["projection_fields"]["vertical_degrees"] is None
    assert "projection_fields" not in apply_camera_back(camera(), None)
    with pytest.raises(ValueError, match="unknown lens projection"):
        apply_camera_back({**camera(), "lens_projection": "pinhole"}, None)
    with pytest.raises(ValueError, match="sphere about its pupil"):
        apply_camera_back({**camera(), "lens_projection": "stereographic", "lens_tilt": [.1, 0]}, None)
    with pytest.raises(ValueError, match="its own projection"):
        apply_camera_back({"optical_mode": "compound-four-group", "fov_degrees": 20., "focus_distance_m": .3,
                           "lens_projection": "equisolid"}, None)


def test_still_and_live_carry_projection_and_clear_it_and_the_extension(photo_payload, tmp_path):
    store, digest, vertices, normals, ids = photo_payload
    c = {**camera(.015, .5), "resolution": 256, "lens_projection": "equisolid"}
    still = decode_upload(_wire(digest, vertices, normals, ids, camera=c), store)[3]["camera"]
    assert still["lens_projection"] == "equisolid" and still["projection_fields"]["projection"] == "equisolid"
    plain = decode_upload(_wire(digest, vertices, normals, ids, camera={**c, "lens_projection": "rectilinear"}), store)[3]["camera"]
    assert "lens_projection" not in plain and "projection_fields" not in plain
    with pytest.raises(PhotoError, match="sphere about its pupil"):
        decode_upload(_wire(digest, vertices, normals, ids, camera={**c, "lens_tilt": [.1, 0]}), store)
    jobs, live_digest, directory = fake_jobs(tmp_path)
    jobs.spectral_root = SPECTRAL_ROOT
    read = lambda: json.loads((directory / "live-control.json").read_text(encoding="utf-8"))["camera"]
    update_live(jobs, live_digest, {"revision": 1, "camera": {"lens_selection": lens(.05), "focus_distance_m": .09,
                                                              "lens_projection": "equidistant", "lens_extension_m": .05}})
    assert read()["lens_projection"] == "equidistant" and read()["lens_extension_m"] == .05
    # The page states both on every update; zero and rectilinear clear them.
    update_live(jobs, live_digest, {"revision": 2, "camera": {"lens_projection": "rectilinear", "lens_extension_m": 0,
                                                              "focus_distance_m": .11}})
    cleared = read()
    assert "lens_projection" not in cleared and "projection_fields" not in cleared and "lens_extension_m" not in cleared
    assert cleared["image_distance_m"] == pytest.approx(image_distance(.05))


def test_fresh_export_contains_back_module():
    source = (Path(__file__).resolve().parents[1]/"examples/meowdoku/web_export.py").read_text(encoding="utf-8")
    assert '"marble_camera_back.js"' in source
