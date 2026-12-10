"""Live Studio air is admitted only for the native fixed:3 sensor scene."""
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'examples'))
from meowdoku.marble_photo import PhotoError, _config


def test_live_rgb_sensor_keeps_authored_scattering_medium():
    saved = {'digest': 'a' * 64, 'geometry_sha256': 'b' * 64,
             'physical': {'radius-mm': 25}}
    fixture = {'vertices': [0, 0, 0, 1, 0, 0, 0, 1, 0],
               'material_ids': [0], 'pbr': [0] * 16}
    medium = {'schema': 'studio.participating-medium.v1',
              'sigma_t_m_inv': .4, 'bounds_m': [[0, 0, 0], [1, 1, 1]],
              'single_scattering_albedo': .8, 'asymmetry_g': 0,
              'kernel_radius_m': .04}
    scene = {'object_digest': saved['digest'], 'transport': 'fixed:3',
             'fixtures': fixture, 'camera': {'resolution': 128},
             'live': {'session_id': 'c' * 32, 'history_samples': 8, 'aspect': 1},
             'participating_medium': medium}
    admitted, _ = _config(scene, saved)
    assert admitted['participating_medium'] == medium
    with pytest.raises(PhotoError, match='requires a native T5'):
        _config({key: value for key, value in scene.items() if key != 'live'}, saved)
    with pytest.raises(PhotoError, match='requires a native T5'):
        _config({**scene, 'client_intersections': True}, saved)
