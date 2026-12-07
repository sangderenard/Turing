"""Completed native scan receipts are loaded only for the selected saved object."""
import json

import pytest

from meowdoku.studio_transport_store import runs_for_object, manifest_for_run


def test_gimbal_run_listing_and_receipt_ownership(tmp_path):
    digest = "a" * 64
    run = "1796620000000-" + "b" * 32
    folder = tmp_path / digest / "runs" / run
    folder.mkdir(parents=True)
    receipt = {"schema": "studio-object-native-history-v1",
               "receipt": {"object_digest": digest, "scene_digest": "c" * 64},
               "counts": {"roots": 2, "records": 4, "transitions": 2}}
    raw = json.dumps(receipt).encode()
    (folder / "manifest.json").write_bytes(raw)
    assert runs_for_object(tmp_path, digest)[0]["counts"]["transitions"] == 2
    assert manifest_for_run(tmp_path, digest, run) == raw
    assert runs_for_object(tmp_path, "d" * 64) == []
    with pytest.raises(ValueError):
        manifest_for_run(tmp_path, digest, "../other")
