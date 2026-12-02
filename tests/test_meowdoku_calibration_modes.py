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
    source = (ROOT / "examples" / "meowdoku" / "marble_photo.py").read_text(encoding="utf-8")
    assert '"calibration_mode": calibration_mode' in source
    # The job check is the registry's key set.
    known = {mode["calibration_mode"] for mode in calibration_modes(SPECTRAL)["modes"]}
    assert "studio-lines" in known and "off" not in known

