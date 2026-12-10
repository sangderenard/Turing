"""Calibration round-up (2026-12-02): the Studio's calibration modes come from Spectral's registry.

Needs a Spectral checkout whose camera_software/calibration_modes.py has the Studio modes (paired
Spectral review); STUDIO_SPECTRAL_ROOT points at it, otherwise the live Spectral root is used.
"""
import os
import pathlib

import pytest

from examples.meowdoku import marble_photo
from examples.meowdoku.marble_photo import PhotoError, calibration_modes, SPECTRAL_ROOT

ROOT = pathlib.Path(__file__).resolve().parents[1]
SPECTRAL = pathlib.Path(os.environ.get("STUDIO_SPECTRAL_ROOT", SPECTRAL_ROOT))


def _modes():
    registry = SPECTRAL / "camera_software" / "calibration_modes.py"
    if "calibration_modes_manifest" not in registry.read_text(encoding="utf-8"):
        pytest.skip("this Spectral root predates the Studio calibration modes")
    return calibration_modes(SPECTRAL)


def test_modes_are_the_registry_studio_surface():
    served = _modes()
    assert served["schema"] == "studio-calibration-modes-v1"
    keys = [mode["calibration_mode"] for mode in served["modes"]]
    assert "studio-per-light" in keys and "studio-exposure" in keys
    assert all(mode["surface"] == "marble-studio" and mode["scene"]["routine"] for mode in served["modes"])


def test_jobs_accept_only_registered_modes():
    _modes()
    saved = {"digest": "a" * 64, "geometry_sha256": "b" * 64, "physical": {"radius-mm": 10}}
    config = lambda **kw: marble_photo._config({"object_digest": saved["digest"], "transport": "fixed:3", **kw}, saved, SPECTRAL)[0]
    assert config(calibration_mode="studio-lines")["calibration_mode"] == "studio-lines"
    assert "calibration_mode" not in config()
    for bad in ("off", 3, ""):
        with pytest.raises(PhotoError, match="calibration_mode must be one of"):
            config(calibration_mode=bad)


def test_tile_contract_is_loaded_once_per_root(monkeypatch):
    # 588ae938 moved the decorator to calibration_modes and left _tile_contract uncached
    # (review 21575f9f, codex): a repeated lookup of one root must execute marble_tiles.py once.
    marble_photo._tile_contract.cache_clear()
    executed = []
    real = marble_photo.importlib.util.spec_from_file_location
    def counting(name, path, *args, **kwargs):
        if name == "studio_source_tile_contract":
            executed.append(path)
        return real(name, path, *args, **kwargs)
    monkeypatch.setattr(marble_photo.importlib.util, "spec_from_file_location", counting)
    first = marble_photo._tile_contract(str(SPECTRAL))
    assert marble_photo._tile_contract(str(SPECTRAL)) is first
    assert len(executed) == 1
