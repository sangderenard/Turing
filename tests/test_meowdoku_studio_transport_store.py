"""Completed native scan receipts are loaded only for the selected saved object."""
import hashlib
import json

import pytest

from meowdoku.studio_transport_store import runs_for_object, manifest_for_run, transform_for_run


@pytest.mark.parametrize("schema,rows", [
    ("studio-boundary-input-to-exit-points-v1",
     b'{"entrance_angles_rad":[0,0],"incidence_angles_rad":[0,0],"wavelength_nm":532,"exit_points":[[0,0,1]]}\n'),
    ("studio-boundary-points-graph-v2",
     b'{"entrance_points":[[0,0,-1]],"exit_points":[[0,0,1]],"edges":[[0,0]],"wavelength_nm":532}\n'),
    ("studio-boundary-point-edges-v3",
     b'{"entrance_point_local_m":[0,0,-1],"exit_point_local_m":[0,0,1],"entrance_observation":0,"exit_observation":1,"source_root":0}\n'),
])
def test_gimbal_run_listing_and_receipt_ownership(tmp_path, schema, rows):
    digest = "a" * 64
    run = "1796620000000-" + "b" * 32
    folder = tmp_path / digest / "runs" / run
    folder.mkdir(parents=True)
    receipt = {"schema": "studio-object-native-history-v1",
               "receipt": {"object_digest": digest, "scene_digest": "c" * 64},
               "counts": {"roots": 2, "records": 4, "transitions": 2}}
    (folder / "transform-rows.jsonl").write_bytes(rows)
    receipt["transform"] = {"schema": schema,
                            "file": "transform-rows.jsonl", "bytes": len(rows),
                            "sha256": hashlib.sha256(rows).hexdigest(),
                            "rows": 1, "exit_points": 1}
    if schema in ("studio-boundary-points-graph-v2", "studio-boundary-point-edges-v3"):
        receipt["transform"].update(entrance_points=1, edges=1,
                                    unpaired_exit_points=0)
    raw = json.dumps(receipt).encode()
    (folder / "manifest.json").write_bytes(raw)
    assert runs_for_object(tmp_path, digest)[0]["counts"]["transitions"] == 2
    assert manifest_for_run(tmp_path, digest, run) == raw
    assert runs_for_object(tmp_path, digest)[0]["transform"]["exit_points"] == 1
    if schema in ("studio-boundary-points-graph-v2", "studio-boundary-point-edges-v3"):
        assert runs_for_object(tmp_path, digest)[0]["transform"]["edges"] == 1
    assert transform_for_run(tmp_path, digest, run) == (folder / "transform-rows.jsonl", len(rows))
    (folder / "transform-rows.jsonl").write_bytes(rows + b"tamper")
    with pytest.raises(ValueError, match="checksum"):
        transform_for_run(tmp_path, digest, run)
    (folder / "transform-rows.jsonl").write_bytes(rows)
    receipt["transform"]["schema"] = "studio-boundary-points-graph-v3"
    (folder / "manifest.json").write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match="no paired optical transform"):
        transform_for_run(tmp_path, digest, run)
    del receipt["transform"]["schema"]
    (folder / "manifest.json").write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match="no paired optical transform"):
        transform_for_run(tmp_path, digest, run)
    assert runs_for_object(tmp_path, "d" * 64) == []
    with pytest.raises(ValueError):
        manifest_for_run(tmp_path, digest, "../other")
