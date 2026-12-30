import numpy as np
import pytest

from examples.meowdoku.house_hdr_linear_denoise import reconstruct_sensor


def test_linear_reconstruction_preserves_constant_field_and_supported_glint():
    field = np.full((15, 15, 3), 2.0)
    variance = np.full_like(field, 0.02)
    estimates = np.stack((field * 0.9, field * 1.1))
    result, mask = reconstruct_sensor(field, estimates, variance)
    np.testing.assert_allclose(result, field)
    assert not mask.any()

    estimates[:, 7, 7] *= 5
    mean = estimates.mean(axis=0)
    result, mask = reconstruct_sensor(mean, estimates, variance)
    assert mask[7, 7]
    np.testing.assert_array_equal(result[7, 7], mean[7, 7])
    np.testing.assert_allclose(np.delete(result.reshape(-1, 3), 112, axis=0), 2)


def test_linear_reconstruction_refuses_evidence_for_a_different_exposure():
    frame = np.ones((3, 3, 3))
    with pytest.raises(ValueError, match="do not reproduce"):
        reconstruct_sensor(frame, np.stack((frame, frame * 2)), frame)
