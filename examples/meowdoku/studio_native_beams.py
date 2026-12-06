"""Current Studio laser segment readout from the existing Spectral T5 tracer."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

from .marble_photo import PhotoError, decode_upload, MAX_UPLOAD_BYTES

MAX_BEAM_UPLOAD_BYTES = MAX_UPLOAD_BYTES


def native_beam_response(raw: bytes, saved_objects, spectral_root: Path) -> bytes:
    if len(raw) > MAX_BEAM_UPLOAD_BYTES:
        raise PhotoError("Studio beam scene exceeds the preview upload limit", 413)
    vertices, material_ids, pbr, config, _ = decode_upload(
        raw, saved_objects, spectral_root)
    if config.get("transport") != "fixed:3" or not config.get("fixtures"):
        raise PhotoError("Native Studio beams need the RGB fixture scene")
    candidates = config["fixtures"].get("optics_receiver_candidates")
    if not isinstance(candidates, list):
        raise PhotoError("Native Studio beams need identified laser emitters")
    with tempfile.TemporaryDirectory(prefix="studio-native-beams-") as folder:
        root = Path(folder)
        np.savez(root / "scene.npz", vertices=vertices, material_ids=material_ids,
                 pbr=pbr)
        (root / "config.json").write_text(
            json.dumps(config, allow_nan=False), encoding="utf-8")
        command = [sys.executable, "-m",
                   "camera_designer.studio_beam_preview_worker",
                   str(root / "scene.npz"), str(root / "config.json"),
                   str(root / "result.json")]
        env = dict(os.environ, SPECTRAL_TENSOR_BACKEND="abstract")
        try:
            process = subprocess.run(
                command, cwd=spectral_root, env=env,
                capture_output=True, text=True, timeout=35,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
        except subprocess.TimeoutExpired as error:
            raise PhotoError("Native Studio beam transport timed out", 503) from error
        result_path = root / "result.json"
        if not result_path.is_file():
            raise PhotoError(
                f"Native Studio beam worker exited {process.returncode}: "
                f"{process.stderr[-400:]}", 503)
        result = json.loads(result_path.read_text(encoding="utf-8"))
        if process.returncode or result.get("ok") is not True:
            raise PhotoError(str(result.get("error", "Native Studio beam transport failed")), 503)
    result["version"] = 1
    return json.dumps(result, allow_nan=False).encode("utf-8")
