"""The native measured sphere index enters Turing's real interpolant."""
import numpy as np
import pytest

from examples.meowdoku.studio_clear_sphere_index import StudioClearSphereIndex


def _record():
    return {"schema": "studio-clear-sphere-index-v1",
            "object_digest": "a" * 64,
            "frequency_hz": [4.e14, 5.e14, 6.e14],
            "n_real": [1.48, 1.50, 1.52],
            "source_runs": [{"run": "1796630000000-" + "b" * 32,
                             "scene_digest": "c" * 64,
                             "manifest_sha256": "d" * 64,
                             "gimbal_pose": {"yawDegrees": 45., "pitchDegrees": 10.}}]}


def test_native_coefficient_record_is_batch_evaluated_with_coverage_mask():
    model = StudioClearSphereIndex.from_record(_record())
    value, valid = model.evaluate(np.array([4.e14, 4.5e14, 5.5e14, 6.e14, 6.1e14]))
    np.testing.assert_allclose(value.data[:4], [1.48, 1.49, 1.51, 1.52], atol=1e-15)
    assert valid.data.tolist() == [True, True, True, True, False]
    assert model.source_runs[0]["gimbal_pose"]["yawDegrees"] == 45.


def test_clear_sphere_record_refuses_missing_provenance_and_bad_spectrum():
    record = _record()
    record["source_runs"] = []
    with pytest.raises(ValueError, match="coefficients"):
        StudioClearSphereIndex.from_record(record)
    record = _record()
    record["frequency_hz"][1] = record["frequency_hz"][0]
    with pytest.raises(ValueError, match="coefficients"):
        StudioClearSphereIndex.from_record(record)
