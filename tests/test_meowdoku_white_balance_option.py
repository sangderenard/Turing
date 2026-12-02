"""White balance is a camera field (colour audit 2026-12-02, step 9)."""
import pathlib
import pytest
from examples.meowdoku.marble_photo import PhotoError, _camera_config, _CAMERA_POSE_FIELDS

ROOT = pathlib.Path(__file__).resolve().parents[1]
BASE = {"eye_m": [0, 0, .07], "target_m": [0, 0, .18], "focus_distance_m": .11, "fov_degrees": 18, "aperture_radius_m": .002}


def test_as_shot_is_the_default_and_not_written():
    assert "white_balance" not in _camera_config(dict(BASE), 256, ROOT)
    assert "white_balance" not in _camera_config({**BASE, "white_balance": "as_shot"}, 256, ROOT)


def test_reference_is_carried_and_poses_may_carry_it():
    assert _camera_config({**BASE, "white_balance": "reference"}, 256, ROOT)["white_balance"] == "reference"
    assert "white_balance" in _CAMERA_POSE_FIELDS


def test_unknown_white_balance_is_refused():
    with pytest.raises(PhotoError, match="white_balance"):
        _camera_config({**BASE, "white_balance": "auto"}, 256, ROOT)


def test_page_offers_the_control():
    web = ROOT / "examples" / "meowdoku" / "web"
    assert 'id="photo-white-balance"' in (web / "marble_studio.html").read_text(encoding="utf-8")
    assert "white_balance:'reference'" in (web / "marble_studio.js").read_text(encoding="utf-8")
