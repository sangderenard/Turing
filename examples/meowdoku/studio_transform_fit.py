"""Fit and retain native gimbal scans for the saved Studio object."""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

from .studio_transport_store import manifest_for_run, transform_for_run

_DIGEST = re.compile(r"[0-9a-f]{64}\Z")
_RUN = re.compile(r"[0-9]{13}-[0-9a-f]{32}\Z")
_MODEL = re.compile(r"clear-sphere-[0-9a-f]{64}\.json\Z")
_POINT_MODEL = re.compile(r"point-kernel-[0-9a-f]{64}\.json\Z")


def _native_calibration(request: dict, spectral_root: Path, *, timeout: int,
                        output_limit: int,
                        module: str = "camera_designer.studio_clear_sphere_calibration") -> dict:
    with tempfile.TemporaryDirectory(prefix="studio-sphere-query-") as temporary:
        request_path = Path(temporary) / "request.json"
        request_path.write_text(json.dumps(request, allow_nan=False), encoding="utf-8")
        command = [sys.executable, "-m", module, str(request_path)]
        try:
            process = subprocess.run(command, cwd=spectral_root, capture_output=True,
                                     text=True, timeout=timeout,
                                     creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
        except subprocess.TimeoutExpired as error:
            raise ValueError("native optical model query timed out") from error
    if len(process.stdout) > output_limit:
        raise ValueError("native optical model result exceeds limit")
    try:
        result = json.loads(process.stdout)
    except ValueError as error:
        raise ValueError(f"native optical model worker failed: {process.stderr[-300:]}") from error
    if process.returncode or result.get("ok") is not True:
        raise ValueError(str(result.get("error", "native optical model worker failed")))
    return result


def _saved_at(path: Path) -> float:
    """When an immutable model file was first written (UTC epoch seconds).

    Model files are content-addressed and never rewritten, so the file time is
    the save time; keeping it out of the record keeps identical fits deduplicated.
    """
    return path.stat().st_mtime


def _newest_first(models: list[dict]) -> list[dict]:
    return sorted(models, key=lambda model: (model["saved_at"], model["id"]), reverse=True)


def models_for_object(root: Path, digest: str) -> list[dict]:
    if not _DIGEST.fullmatch(digest):
        raise ValueError("invalid saved object digest")
    folder = Path(root) / digest / "models"
    if not folder.is_dir():
        return []
    models = []
    for path in sorted(folder.iterdir(), reverse=True):
        if not path.is_file() or not _MODEL.fullmatch(path.name) or path.stat().st_size > 65536:
            continue
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != path.name[13:-5]:
            continue
        try:
            record = json.loads(raw)
            if (record.get("object_digest") != digest or
                    record.get("schema") != "studio-clear-sphere-index-v1"):
                continue
            models.append({"id": path.stem, "record": record, "saved_at": _saved_at(path)})
        except (ValueError, TypeError, KeyError):
            continue
    return _newest_first(models)


def model_for_object(root: Path, digest: str, model_id: str) -> bytes:
    if not _DIGEST.fullmatch(digest) or not _MODEL.fullmatch(model_id + ".json"):
        raise ValueError("invalid optical model path")
    path = Path(root) / digest / "models" / (model_id + ".json")
    raw = path.read_bytes()
    if len(raw) > 65536 or hashlib.sha256(raw).hexdigest() != model_id[13:]:
        raise ValueError("optical model checksum mismatch")
    record = json.loads(raw)
    if (record.get("object_digest") != digest or
            record.get("schema") != "studio-clear-sphere-index-v1"):
        raise ValueError("optical model belongs to another object")
    return raw


def fit_clear_sphere_model(root: Path, digest: str, request: dict,
                           spectral_root: Path) -> dict:
    if not _DIGEST.fullmatch(digest) or not isinstance(request, dict):
        raise ValueError("invalid saved object or fit request")
    runs = request.get("runs")
    knots = request.get("knot_wavelengths_nm")
    if (not isinstance(runs, list) or not 1 <= len(runs) <= 64
            or any(not isinstance(name, str) or not _RUN.fullmatch(name) for name in runs)
            or len(set(runs)) != len(runs)):
        raise ValueError("select 1..64 distinct saved scan runs")
    if (not isinstance(knots, list) or not 2 <= len(knots) <= 16
            or any(type(value) not in (int, float) or not math.isfinite(value)
                   or not 375 <= value <= 780 for value in knots)
            or len(set(knots)) != len(knots)):
        raise ValueError("select 2..16 distinct visible wavelength knots in nm")
    folders = []
    manifest_hashes = {}
    for name in runs:
        try:
            raw_manifest = manifest_for_run(root, digest, name)
        except FileNotFoundError as error:
            raise ValueError("selected scan does not belong to saved object") from error
        manifest = json.loads(raw_manifest)
        if (manifest.get("transform") or {}).get("schema") not in (
                "studio-boundary-points-graph-v2", "studio-boundary-point-edges-v3"):
            raise ValueError("clear sphere fit needs native entrance and exit point graphs")
        if ((manifest.get("receipt") or {}).get("boundary") or {}).get("exact_sphere_radius_m") is None:
            raise ValueError("clear sphere fit needs exact-sphere native scans")
        transform_for_run(root, digest, name)
        manifest_hashes[name] = hashlib.sha256(raw_manifest).hexdigest()
        folders.append(str(Path(root) / digest / "runs" / name))
    result = _native_calibration({"run_folders": folders, "knot_wavelengths_nm": knots},
                                 spectral_root, timeout=120, output_limit=65536)
    record = result["record"]
    if record.get("object_digest") != digest:
        raise ValueError("native fit returned another saved object")
    from .studio_clear_sphere_index import StudioClearSphereIndex
    StudioClearSphereIndex.from_record(record)
    source_runs = record["source_runs"]
    if (len(source_runs) != len(runs) or
            {item["run"]: item["manifest_sha256"] for item in source_runs} != manifest_hashes):
        raise ValueError("native fit lost its selected scan provenance")
    raw = json.dumps(record, allow_nan=False, sort_keys=True,
                     separators=(",", ":")).encode("utf-8")
    if len(raw) > 65536:
        raise ValueError("native clear sphere fit record exceeds limit")
    model_id = "clear-sphere-" + hashlib.sha256(raw).hexdigest()
    destination = Path(root) / digest / "models"
    destination.mkdir(parents=True, exist_ok=True)
    path = destination / (model_id + ".json")
    if not path.exists():
        with tempfile.NamedTemporaryFile(dir=destination, prefix="." + model_id + "-",
                                         suffix=".tmp", delete=False) as stream:
            stream.write(raw)
            temporary = Path(stream.name)
        try:
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
    return {"id": model_id, "record": record, "saved_at": _saved_at(path)}


def query_clear_sphere_model(root: Path, digest: str, request: dict,
                             spectral_root: Path) -> dict:
    if not isinstance(request, dict):
        raise ValueError("invalid clear sphere view request")
    model_id = request.get("model_id")
    if not isinstance(model_id, str):
        raise ValueError("select a saved clear sphere model")
    record = json.loads(model_for_object(root, digest, model_id))
    rays = request.get("direction_local")
    frequencies = request.get("frequency_hz")
    if (not isinstance(rays, list) or not 1 <= len(rays) <= 4096
            or not isinstance(frequencies, list) or len(frequencies) != len(rays)):
        raise ValueError("clear sphere view batch needs 1..4096 rays")
    result = _native_calibration({"action": "view", "record": record,
                                  "origin_local_m": request.get("origin_local_m"),
                                  "direction_local": rays, "frequency_hz": frequencies},
                                 spectral_root, timeout=20, output_limit=2_000_000)
    if (result.get("object_digest") != digest or
            any(not isinstance(result.get(key), list) or len(result[key]) != len(rays)
                for key in ("valid", "glass_hit", "exit_point_local_m",
                            "exit_direction_local"))):
        raise ValueError("native view query lost its saved object or ray count")
    return result


def point_models_for_object(root: Path, digest: str) -> list[dict]:
    """List compact, immutable general point-transport records for one object."""
    if not _DIGEST.fullmatch(digest):
        raise ValueError("invalid saved object digest")
    folder = Path(root) / digest / "models"
    if not folder.is_dir():
        return []
    out = []
    for path in sorted(folder.iterdir(), reverse=True):
        if not path.is_file() or not _POINT_MODEL.fullmatch(path.name) or path.stat().st_size > 65536:
            continue
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != path.name[13:-5]:
            continue
        try:
            record = json.loads(raw)
            if (record.get("object_digest") == digest and
                    record.get("schema") == "studio-boundary-point-kernel-v1"):
                out.append({"id": path.stem, "record": record, "saved_at": _saved_at(path)})
        except (ValueError, TypeError, KeyError):
            continue
    return _newest_first(out)


def point_model_for_object(root: Path, digest: str, model_id: str) -> bytes:
    if not _DIGEST.fullmatch(digest) or not _POINT_MODEL.fullmatch(model_id + ".json"):
        raise ValueError("invalid point transport model path")
    path = Path(root) / digest / "models" / (model_id + ".json")
    raw = path.read_bytes()
    if len(raw) > 65536 or hashlib.sha256(raw).hexdigest() != model_id[13:]:
        raise ValueError("point transport model checksum mismatch")
    record = json.loads(raw)
    if (record.get("object_digest") != digest or
            record.get("schema") != "studio-boundary-point-kernel-v1"):
        raise ValueError("point transport model belongs to another object")
    return raw


def build_point_kernel_model(root: Path, digest: str, request: dict,
                             spectral_root: Path) -> dict:
    """Build one general branch-preserving model from owned native scans."""
    if not _DIGEST.fullmatch(digest) or not isinstance(request, dict):
        raise ValueError("invalid saved object or point transport request")
    runs = request.get("runs")
    if (not isinstance(runs, list) or not 1 <= len(runs) <= 64
            or any(not isinstance(name, str) or not _RUN.fullmatch(name) for name in runs)
            or len(set(runs)) != len(runs)):
        raise ValueError("select 1..64 distinct saved scan runs")
    widths = {key: request.get(key) for key in (
        "point_width_m", "direction_width_rad", "relative_frequency_width",
        "support_radius")}
    if (any(type(value) not in (int, float) or not math.isfinite(value) or value <= 0
            for value in widths.values())
            or widths["direction_width_rad"] >= math.pi
            or type(request.get("neighbors")) is not int
            or not 1 <= request["neighbors"] <= 64):
        raise ValueError("point transport needs finite widths and 1..64 neighbors")
    folders = []
    manifest_hashes = {}
    for name in runs:
        raw_manifest = manifest_for_run(root, digest, name)
        manifest = json.loads(raw_manifest)
        if (manifest.get("transform") or {}).get("schema") not in (
                "studio-boundary-points-graph-v2", "studio-boundary-point-edges-v3"):
            raise ValueError("point transport needs native entrance and exit point scans")
        transform_for_run(root, digest, name)
        manifest_hashes[name] = hashlib.sha256(raw_manifest).hexdigest()
        folders.append(str(Path(root) / digest / "runs" / name))
    result = _native_calibration(
        {"run_folders": folders, **widths, "neighbors": request["neighbors"]},
        spectral_root, timeout=120, output_limit=65536,
        module="camera_designer.studio_boundary_point_lookup")
    record = result["record"]
    probe = record.get("differential_probe")
    if (record.get("schema") != "studio-boundary-point-kernel-v1"
            or record.get("object_digest") != digest
            or record.get("neighbors") != request["neighbors"]
            or any(record.get(key) != value for key, value in widths.items())
            or {item["run"]: item["manifest_sha256"] for item in record["source_runs"]}
            != manifest_hashes
            or len(record["source_runs"]) != len(runs)
            or record.get("measured_edges", 0) < 1
            or not isinstance(probe, dict)
            or type(probe.get("sampled_edges")) is not int
            or type(probe.get("supported_edges")) is not int
            or not 0 <= probe["supported_edges"] <= probe["sampled_edges"] <= 128):
        raise ValueError("native point transport lost its selected scan provenance")
    raw = json.dumps(record, allow_nan=False, sort_keys=True,
                     separators=(",", ":")).encode("utf-8")
    if len(raw) > 65536:
        raise ValueError("point transport model record exceeds limit")
    model_id = "point-kernel-" + hashlib.sha256(raw).hexdigest()
    destination = Path(root) / digest / "models"
    destination.mkdir(parents=True, exist_ok=True)
    path = destination / (model_id + ".json")
    if not path.exists():
        with tempfile.NamedTemporaryFile(dir=destination, prefix="." + model_id + "-",
                                         suffix=".tmp", delete=False) as stream:
            stream.write(raw)
            temporary = Path(stream.name)
        try:
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
    return {"id": model_id, "record": record, "saved_at": _saved_at(path)}


def query_point_kernel_model(root: Path, digest: str, request: dict,
                             spectral_root: Path) -> dict:
    """Batch measured point exits from one immutable object-owned model."""
    if not isinstance(request, dict) or not isinstance(request.get("model_id"), str):
        raise ValueError("select a saved point transport model")
    record = json.loads(point_model_for_object(root, digest, request["model_id"]))
    runs = record.get("source_runs")
    if (not isinstance(runs, list) or not 1 <= len(runs) <= 64
            or any(not isinstance(item, dict) or not isinstance(item.get("run"), str)
                   or not _RUN.fullmatch(item["run"]) for item in runs)):
        raise ValueError("point model has invalid scan provenance")
    points = request.get("point_local_m")
    directions = request.get("direction_local")
    frequencies = request.get("frequency_hz")
    mode = request.get("mode", "measured")
    if (not isinstance(points, list) or not 1 <= len(points) <= 256
            or not isinstance(directions, list) or len(directions) != len(points)
            or not isinstance(frequencies, list) or len(frequencies) != len(points)
            or request.get("side", "entrance") not in ("entrance", "exit")
            or mode not in ("measured", "differential")):
        raise ValueError("point model query needs 1..256 paired shell rays")
    result = _native_calibration({
        "action": "predict" if mode == "differential" else "query", "record": record,
        "run_folders": [str(Path(root) / digest / "runs" / item["run"]) for item in runs],
        "point_local_m": points, "direction_local": directions,
        "frequency_hz": frequencies, "side": request.get("side", "entrance")},
        spectral_root, timeout=120, output_limit=8_000_000,
        module="camera_designer.studio_boundary_point_lookup")["result"]
    offsets = result.get("offsets")
    if (not isinstance(offsets, list) or len(offsets) != len(points) + 1
            or offsets[0] != 0 or type(offsets[-1]) is not int
            or not 0 <= offsets[-1] <= 100000
            or len(result.get("exit_point_local_m", [])) != offsets[-1]
            or len(result.get("exit_direction_local", [])) != offsets[-1]
            or (mode == "differential" and any(
                len(result.get(key, [])) != offsets[-1]
                for key in ("phase_space_jacobian", "optical_path_delta_m",
                            "optical_path_fit_rms_m", "phase_fit_rms_cycles")))):
        raise ValueError("native point model returned invalid branch offsets")
    return result


def validate_point_kernel_model(root: Path, digest: str, request: dict,
                                spectral_root: Path) -> dict:
    """Score an immutable point model against a separate owned native scan."""
    if not isinstance(request, dict) or not isinstance(request.get("model_id"), str):
        raise ValueError("select a saved point transport model")
    record = json.loads(point_model_for_object(root, digest, request["model_id"]))
    runs = record.get("source_runs")
    if (not isinstance(runs, list) or not 1 <= len(runs) <= 64
            or any(not isinstance(item, dict) or not _RUN.fullmatch(str(item.get("run", "")))
                   for item in runs)):
        raise ValueError("point model has invalid scan provenance")
    holdout = request.get("holdout_run")
    if not isinstance(holdout, str) or not _RUN.fullmatch(holdout):
        raise ValueError("select a saved held-out scan")
    if holdout in {item["run"] for item in runs}:
        raise ValueError("held-out scan must not be a training run")
    manifest_for_run(root, digest, holdout)
    transform_for_run(root, digest, holdout)
    sample_limit = request.get("sample_limit", 256)
    if type(sample_limit) is not int or not 1 <= sample_limit <= 1024:
        raise ValueError("held-out sample limit must be 1..1024")
    result = _native_calibration({
        "action": "validate", "record": record,
        "run_folders": [str(Path(root) / digest / "runs" / item["run"]) for item in runs],
        "holdout_folder": str(Path(root) / digest / "runs" / holdout),
        "sample_limit": sample_limit}, spectral_root, timeout=120,
        output_limit=65536, module="camera_designer.studio_boundary_point_lookup")["result"]
    if (result.get("schema") != "studio-point-model-heldout-v1"
            or result.get("model_object_digest") != digest
            or result.get("holdout_run") != holdout
            or type(result.get("sampled_edges")) is not int
            or type(result.get("supported_edges")) is not int
            or not 0 <= result["supported_edges"] <= result["sampled_edges"] <= sample_limit
            or not isinstance(result.get("support_fraction"), (int, float))
            or not 0 <= result["support_fraction"] <= 1
            or any(value is not None and (not isinstance(value, (int, float))
                                           or not math.isfinite(value) or value < 0)
                   for value in (result.get("exit_point_rms_m"),
                                 result.get("exit_direction_rms_rad"),
                                 result.get("optical_path_rms_m"),
                                 result.get("phase_rms_cycles")))):
        raise ValueError("native held-out score is invalid")
    return result


def map_point_kernel_camera(root: Path, digest: str, request: dict,
                            spectral_root: Path) -> dict:
    """Map a bounded camera image tile through the saved native shell model."""
    if not isinstance(request, dict) or not isinstance(request.get("model_id"), str):
        raise ValueError("select a saved point transport model")
    record = json.loads(point_model_for_object(root, digest, request["model_id"]))
    runs = record.get("source_runs")
    if (not isinstance(runs, list) or not 1 <= len(runs) <= 64
            or any(not isinstance(item, dict) or not isinstance(item.get("run"), str)
                   or not _RUN.fullmatch(item["run"]) for item in runs)):
        raise ValueError("point model has invalid scan provenance")
    origin, directions, frequencies = (request.get(key) for key in
                                       ("origin_local_m", "direction_local", "frequency_hz"))
    if (not isinstance(directions, list) or not 1 <= len(directions) <= 256
            or not isinstance(frequencies, list) or len(frequencies) != len(directions)
            or not isinstance(origin, list) or len(origin) != 3
            or any(not isinstance(v, (int, float)) or not math.isfinite(v) for v in origin)
            or any(not isinstance(row, list) or len(row) != 3 or any(
                not isinstance(v, (int, float)) or not math.isfinite(v) for v in row)
                for row in directions)
            or any(not isinstance(v, (int, float)) or not math.isfinite(v) or v <= 0
                   for v in frequencies)):
        raise ValueError("camera map needs 1..256 finite ray directions and frequencies")
    result = _native_calibration({
        "action": "camera_map", "record": record,
        "run_folders": [str(Path(root) / digest / "runs" / item["run"]) for item in runs],
        "origin_local_m": origin, "direction_local": directions,
        "frequency_hz": frequencies}, spectral_root, timeout=120,
        output_limit=8_000_000,
        module="camera_designer.studio_boundary_point_lookup")["result"]
    offsets = result.get("offsets")
    if (not isinstance(offsets, list) or len(offsets) != len(directions) + 1
            or offsets[0] != 0 or any(type(v) is not int or v < 0 for v in offsets)
            or any(a > b for a, b in zip(offsets, offsets[1:]))
            or offsets[-1] > 100000
            or len(result.get("shell_hit", [])) != len(directions)
            or len(result.get("exit_point_local_m", [])) != offsets[-1]
            or len(result.get("exit_direction_local", [])) != offsets[-1]
            or len(result.get("transfer_re_im", [])) != offsets[-1]
            or len(result.get("sample_weight", [])) != offsets[-1]
            or any(not isinstance(pair, list) or len(pair) != 2 or any(
                not isinstance(value, (int, float)) or not math.isfinite(value)
                for value in pair) for pair in result.get("transfer_re_im", []))
            or any(not isinstance(value, (int, float)) or not math.isfinite(value)
                   or value <= 0 for value in result.get("sample_weight", []))):
        raise ValueError("native camera map returned invalid branch offsets")
    return {"schema": "studio-point-camera-map-v1", **result}
