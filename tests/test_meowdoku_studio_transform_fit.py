"""The gimbal fit keeps native point graph ownership and scan provenance."""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from meowdoku.studio_transform_fit import (fit_clear_sphere_model,
                                           model_for_object, models_for_object,
                                           query_clear_sphere_model,
                                           build_point_kernel_model,
                                           point_model_for_object, point_models_for_object,
                                           query_point_kernel_model, validate_point_kernel_model,
                                           map_point_kernel_camera)


@pytest.mark.parametrize("schema,rows", [
    ("studio-boundary-points-graph-v2",
     b'{"entrance_points":[[0,0,-1]],"exit_points":[[0,0,1]],"edges":[[0,0]]}\n'),
    ("studio-boundary-point-edges-v3",
     b'{"entrance_point_local_m":[0,0,-1],"exit_point_local_m":[0,0,1],"entrance_observation":0,"exit_observation":1,"source_root":0}\n'),
])
def test_gimbal_fit_verifies_points_and_saves_immutable_coefficients(tmp_path, monkeypatch, schema, rows):
    digest = "a" * 64
    run = "1796620000000-" + "b" * 32
    folder = tmp_path / digest / "runs" / run
    folder.mkdir(parents=True)
    (folder / "transform-rows.jsonl").write_bytes(rows)
    manifest = {"schema": "studio-object-native-history-v1",
                "receipt": {"object_digest": digest, "scene_digest": "c" * 64,
                            "gimbal_pose": {"yaw_deg": 0},
                            "boundary": {"exact_sphere_radius_m": .01}},
                "transform": {"schema": schema,
                              "file": "transform-rows.jsonl", "bytes": len(rows),
                              "sha256": hashlib.sha256(rows).hexdigest()}}
    (folder / "manifest.json").write_text(json.dumps(manifest))
    record = {"schema": "studio-clear-sphere-index-v1", "object_digest": digest,
              "sphere_radius_m": .01, "boundary_radius_m": .011,
              "frequency_hz": [4.6e14, 6.6e14], "n_real": [1.48, 1.52],
              "measurements": 32, "holdout": {"exit_point_rms_m": 1e-6},
              "source_runs": [{"run": run, "scene_digest": "c" * 64,
                               "gimbal_pose": {"yaw_deg": 0},
                               "manifest_sha256": hashlib.sha256(
                                   (folder / "manifest.json").read_bytes()).hexdigest()}]}

    def native_fit(command, **kwargs):
        request = json.loads(Path(command[-1]).read_text())
        if request.get("action") == "view":
            assert request["record"] == record
            assert request["direction_local"] == [[0, 0, 1]]
            return SimpleNamespace(returncode=0, stdout=json.dumps({
                "ok": True, "object_digest": digest, "valid": [True],
                "glass_hit": [True], "exit_point_local_m": [[0, 0, .011]],
                "exit_direction_local": [[0, 0, 1]]}), stderr="")
        assert request == {"run_folders": [str(folder)],
                           "knot_wavelengths_nm": [450, 650]}
        return SimpleNamespace(returncode=0, stdout=json.dumps({"ok": True,
                                                                  "record": record}), stderr="")

    monkeypatch.setattr("meowdoku.studio_transform_fit.subprocess.run", native_fit)
    request = {"runs": [run], "knot_wavelengths_nm": [450, 650]}
    model = fit_clear_sphere_model(tmp_path, digest, request, tmp_path)
    assert model["record"] == record
    assert models_for_object(tmp_path, digest) == [model]
    assert json.loads(model_for_object(tmp_path, digest, model["id"])) == record
    view = query_clear_sphere_model(tmp_path, digest, {"model_id": model["id"],
        "origin_local_m": [0, 0, -.03], "direction_local": [[0, 0, 1]],
        "frequency_hz": [5e14]}, tmp_path)
    assert view["valid"] == [True]
    assert view["exit_point_local_m"] == [[0, 0, .011]]
    assert fit_clear_sphere_model(tmp_path, digest, request, tmp_path) == model
    with pytest.raises(ValueError, match="does not belong"):
        fit_clear_sphere_model(tmp_path, "d" * 64, request, tmp_path)
    (folder / "transform-rows.jsonl").write_bytes(rows + b"tampered")
    with pytest.raises(ValueError, match="checksum"):
        fit_clear_sphere_model(tmp_path, digest, request, tmp_path)


def test_gimbal_fit_refuses_missing_point_graph(tmp_path):
    digest = "a" * 64
    run = "1796620000000-" + "b" * 32
    folder = tmp_path / digest / "runs" / run
    folder.mkdir(parents=True)
    (folder / "manifest.json").write_text(json.dumps({
        "schema": "studio-object-native-history-v1",
        "receipt": {"object_digest": digest},
        "transform": {"schema": "studio-boundary-input-to-exit-points-v1"}}))
    with pytest.raises(ValueError, match="entrance and exit point graphs"):
        fit_clear_sphere_model(tmp_path, digest, {"runs": [run],
                                                    "knot_wavelengths_nm": [450, 650]}, tmp_path)


def test_point_model_keeps_owned_scan_points_and_provenance(tmp_path, monkeypatch):
    digest = "a" * 64
    run = "1796620000000-" + "b" * 32
    folder = tmp_path / digest / "runs" / run
    folder.mkdir(parents=True)
    rows = (b'{"entrance_point_local_m":[0,0,-1],"exit_point_local_m":[0,0,1],'
            b'"entrance_observation":0,"exit_observation":1,"source_root":0}\n')
    (folder / "transform-rows.jsonl").write_bytes(rows)
    manifest = {"schema": "studio-object-native-history-v1",
                "receipt": {"object_digest": digest, "scene_digest": "c" * 64,
                            "gimbal_pose": {"yaw_deg": 0}},
                "transform": {"schema": "studio-boundary-point-edges-v3",
                              "file": "transform-rows.jsonl", "bytes": len(rows),
                              "sha256": hashlib.sha256(rows).hexdigest()}}
    (folder / "manifest.json").write_text(json.dumps(manifest))
    settings = {"point_width_m": .0015, "direction_width_rad": .08,
                "relative_frequency_width": .02, "neighbors": 16, "support_radius": 2.0}
    record = {"schema": "studio-boundary-point-kernel-v1", "object_digest": digest,
              "source_runs": [{"run": run, "scene_digest": "c" * 64,
                               "gimbal_pose": {"yaw_deg": 0},
                               "manifest_sha256": hashlib.sha256(
                                   (folder / "manifest.json").read_bytes()).hexdigest()}],
              "measured_edges": 1, "entrance_states": 1,
              "differential_probe": {"sampled_edges": 1, "supported_edges": 0},
              **settings}
    heldout = "1796620000001-" + "d" * 32
    heldout_folder = tmp_path / digest / "runs" / heldout
    heldout_folder.mkdir(parents=True)
    (heldout_folder / "transform-rows.jsonl").write_bytes(rows)
    (heldout_folder / "manifest.json").write_text(json.dumps(manifest))

    def native_build(command, **kwargs):
        assert command[-2] == "camera_designer.studio_boundary_point_lookup"
        request = json.loads(Path(command[-1]).read_text())
        if request.get("action") == "validate":
            assert request["record"] == record
            assert request["run_folders"] == [str(folder)]
            assert request["holdout_folder"] == str(heldout_folder)
            return SimpleNamespace(returncode=0, stdout=json.dumps({"ok": True,
                "result": {"schema": "studio-point-model-heldout-v1",
                           "model_object_digest": digest, "holdout_run": heldout,
                           "sampled_edges": 1, "supported_edges": 1,
                           "support_fraction": 1.0, "exit_point_rms_m": .0001,
                           "exit_direction_rms_rad": .01,
                           "optical_path_rms_m": .000001,
                           "phase_rms_cycles": .2}}), stderr="")
        if request.get("action") == "camera_map":
            assert request["record"] == record
            assert request["run_folders"] == [str(folder)]
            assert request["origin_local_m"] == [0, 0, -2]
            return SimpleNamespace(returncode=0, stdout=json.dumps({"ok": True,
                "result": {"shell_hit": [True], "offsets": [0, 1],
                           "exit_point_local_m": [[0, 0, 1]],
                           "exit_direction_local": [[0, 0, 1]],
                           "transfer_re_im": [[.8, .1]],
                           "sample_weight": [1.]}}), stderr="")
        if request.get("action") in ("query", "predict"):
            assert request["record"] == record
            assert request["run_folders"] == [str(folder)]
            assert request["point_local_m"] == [[0, 0, -1]]
            assert request["side"] == "exit"
            result = {"offsets": [0, 1],
                    "exit_point_local_m": [[0, 0, 1]],
                    "exit_direction_local": [[0, 0, 1]]}
            if request["action"] == "predict":
                result["phase_space_jacobian"] = [
                    [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]]
                result["optical_path_delta_m"] = [.03]
                result["optical_path_fit_rms_m"] = [1e-6]
                result["phase_fit_rms_cycles"] = [1.7]
            return SimpleNamespace(returncode=0, stdout=json.dumps({
                "ok": True, "result": result}), stderr="")
        assert request == {"run_folders": [str(folder)], **settings}
        return SimpleNamespace(returncode=0,
                               stdout=json.dumps({"ok": True, "record": record}), stderr="")

    monkeypatch.setattr("meowdoku.studio_transform_fit.subprocess.run", native_build)
    request = {"runs": [run], **settings}
    model = build_point_kernel_model(tmp_path, digest, request, tmp_path)
    assert point_models_for_object(tmp_path, digest) == [model]
    assert json.loads(point_model_for_object(tmp_path, digest, model["id"])) == record
    assert build_point_kernel_model(tmp_path, digest, request, tmp_path) == model
    queried = query_point_kernel_model(tmp_path, digest, {
        "model_id": model["id"], "point_local_m": [[0, 0, -1]],
        "direction_local": [[0, 0, 1]], "frequency_hz": [5e14],
        "side": "exit"}, tmp_path)
    assert queried["exit_point_local_m"] == [[0, 0, 1]]
    differential = query_point_kernel_model(tmp_path, digest, {
        "model_id": model["id"], "point_local_m": [[0, 0, -1]],
        "direction_local": [[0, 0, 1]], "frequency_hz": [5e14],
        "side": "exit", "mode": "differential"}, tmp_path)
    assert len(differential["phase_space_jacobian"]) == 1
    assert differential["optical_path_delta_m"] == [.03]
    camera = map_point_kernel_camera(tmp_path, digest, {
        "model_id": model["id"], "origin_local_m": [0, 0, -2],
        "direction_local": [[0, 0, 1]], "frequency_hz": [5e14]}, tmp_path)
    assert camera["schema"] == "studio-point-camera-map-v1"
    assert camera["exit_point_local_m"] == [[0, 0, 1]]
    assert camera["transfer_re_im"] == [[.8, .1]]
    assert camera["sample_weight"] == [1.]
    quality = validate_point_kernel_model(tmp_path, digest, {
        "model_id": model["id"], "holdout_run": heldout}, tmp_path)
    assert quality["support_fraction"] == 1.0
    assert quality["exit_point_rms_m"] == .0001
    with pytest.raises(ValueError, match="must not be a training run"):
        validate_point_kernel_model(tmp_path, digest, {
            "model_id": model["id"], "holdout_run": run}, tmp_path)
    model_path = tmp_path / digest / "models" / (model["id"] + ".json")
    original_model = model_path.read_bytes()
    model_path.write_bytes(original_model + b" ")
    assert point_models_for_object(tmp_path, digest) == []
    with pytest.raises(ValueError, match="checksum"):
        point_model_for_object(tmp_path, digest, model["id"])
    model_path.write_bytes(original_model)
    with pytest.raises(FileNotFoundError):
        build_point_kernel_model(tmp_path, "d" * 64, request, tmp_path)
    (folder / "transform-rows.jsonl").write_bytes(rows + b"tampered")
    with pytest.raises(ValueError, match="checksum"):
        build_point_kernel_model(tmp_path, digest, request, tmp_path)


@pytest.mark.parametrize("prefix,schema,listing", [
    ("clear-sphere-", "studio-clear-sphere-index-v1", models_for_object),
    ("point-kernel-", "studio-boundary-point-kernel-v1", point_models_for_object),
])
def test_saved_models_list_newest_first_with_save_time(tmp_path, prefix, schema, listing):
    """Saved fits are listed by save time, not by content hash (issue bdfe7c76)."""
    import os
    digest = "a" * 64
    folder = tmp_path / digest / "models"
    folder.mkdir(parents=True)
    saved = []
    for index in range(2):
        raw = json.dumps({"schema": schema, "object_digest": digest, "index": index},
                         sort_keys=True, separators=(",", ":")).encode("utf-8")
        model_id = prefix + hashlib.sha256(raw).hexdigest()
        (folder / (model_id + ".json")).write_bytes(raw)
        saved.append(model_id)
    # The newer save gets the smaller hash, so hash order would list it last.
    older, newer = sorted(saved, reverse=True)
    os.utime(folder / (older + ".json"), (1_700_000_000, 1_700_000_000))
    os.utime(folder / (newer + ".json"), (1_800_000_000, 1_800_000_000))
    listed = listing(tmp_path, digest)
    assert [model["id"] for model in listed] == [newer, older]
    assert [model["saved_at"] for model in listed] == [1_800_000_000, 1_700_000_000]
