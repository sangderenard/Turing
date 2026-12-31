"""The House shutter's settings file: the Studio request's own rules, and what reaches the Spectral worker."""

import importlib.util
import json
from pathlib import Path
import struct
import sys
from types import ModuleType

import numpy as np
import pytest

from examples.meowdoku.house_photo_settings import check_photo_settings, photo_settings
from examples.meowdoku.marble_photo import PhotoError


OWNER = 'photo_studio/studio_camera'


def test_only_the_named_camera_and_the_given_names_change(tmp_path):
    assert photo_settings(tmp_path, OWNER) == {}
    (tmp_path / 'photo-settings.json').write_text(json.dumps({OWNER: {'max_bounces': 12}}), encoding='utf-8')
    assert photo_settings(tmp_path, OWNER) == {'max_bounces': 12}
    assert photo_settings(tmp_path, 'photo_studio/oblique_camera') == {}


def test_null_leaves_the_value_to_the_camera(tmp_path):
    asked = {'max_bounces': None, 'gamma': 2.0, 'caustic_photons': {'rays': None},
             'camera': {'focus_distance_m': None, 'aperture_radius_m': .003}}
    assert check_photo_settings(asked) == {'gamma': 2.0, 'camera': {'aperture_radius_m': .003}}
    assert check_photo_settings({'camera': {'focus_distance_m': None}}) == {}
    (tmp_path / 'photo-settings.json').write_text(json.dumps({OWNER: None}), encoding='utf-8')
    assert photo_settings(tmp_path, OWNER) == {}


@pytest.mark.parametrize('settings,said', [
    ({'camera': {'eye_m': None}}, 'eye_m'),
    ({'max_bounces': 201}, 'max_bounces'),
    ({'max_bounce': 4}, 'max_bounce'),
    ({'film_response': {'version': 1, 'centers_nm': [650, 550, 300], 'sigmas_oct': [.06, .06, .06]}}, 'centers_nm'),
    ({'camera': {'eye_m': [0, 0, 0]}}, 'eye_m'),
    ({'camera': {'optical_mode': 'compound-prescription', 'aperture_radius_m': .002}}, 'prescription'),
    ({'camera': {'optical_mode': 'compound-four-group'}}, 'aperture_radius_m'),
    ({'camera_estimator': 'phong'}, 'camera_estimator'),
    ({'emitter_sampling': {'ray_budget': 1}}, 'ray_budget'),
    ({'caustic_photons': {'rays': 1}}, 'rays'),
    ({'samples_per_output_pixel': 0}, 'samples_per_output_pixel'),
    ({'gpu_rows_per_dispatch': 0}, 'gpu_rows_per_dispatch'),
])
def test_a_wrong_setting_is_named(settings, said):
    with pytest.raises(PhotoError, match=said):
        check_photo_settings(settings)


@pytest.mark.parametrize('focus,found,used', [(None, 3.25, 3.25), (None, None, 4.9), (1.5, 3.25, 1.5)])
def test_the_shutter_hands_its_settings_to_the_worker(monkeypatch, tmp_path, focus, found, used):
    source = Path(__file__).resolve().parents[1] / 'examples/meowdoku/house_camera_exposure.py'
    spec = importlib.util.spec_from_file_location('camera_row_settings', source)
    row = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(row)
    asked = {'max_bounces': 9, 'exposure_seconds': 75, 'caustic_photons': {'rays': 131072},
             'emitter_sampling': {'ray_budget': 4096}, 'camera_visible': True,
             'camera': {'resolution': 1024, 'aperture_radius_m': .003, 'white_balance': 'reference'}}
    if focus is not None:
        asked['camera']['focus_distance_m'] = focus
    (tmp_path / 'camera-heads.txt').write_text(OWNER + '\n', encoding='utf-8')
    (tmp_path / 'photo-settings.json').write_text(json.dumps({OWNER: asked}), encoding='utf-8')
    monkeypatch.setenv('NODUS_HOUSE_CAMERA_PACKAGE', str(tmp_path))
    for name in ('ESTIMATOR', 'RESOLUTION', 'SECONDS', 'OPTICAL_SECONDS', 'EMITTER_BUDGET'):
        monkeypatch.delenv('NODUS_HOUSE_SPECTRAL_' + name, raising=False)
    monkeypatch.setattr(row, 'camera_from_package', lambda *_: ('board', {
        'focal_length_m': .024, 'focus_distance_m': 4.9, 'aperture_radius_m': .0625}, None))
    monkeypatch.setattr(row, 'capture_geometry', lambda *args, **kwargs: (
        np.zeros((1, 3, 3)), np.array([0]), np.zeros((1, 16)), None, 1, None))
    searched = []
    monkeypatch.setattr(row, '_autofocus', lambda *args: searched.append(args) or dict(focus_distance_m=found))
    worker = ModuleType('camera_designer.marble_preview_worker')
    seen = {}

    def run(payload, config, output, *, seconds, packaged_house):
        seen.update(json.loads(config.read_text(encoding='utf-8')), seconds=seconds)
        output.mkdir()
        (output / 'image.png').write_bytes(b'png')
        np.savez(output / 'image.npz', linear_rgb=np.ones((1, 1, 3)))
        return dict(state='complete', sensor_sites=3, image='image.png', hdr='image.npz')

    worker.run = run
    monkeypatch.setitem(sys.modules, worker.__name__, worker)
    shutter = np.zeros(39, dtype='<f8')
    shutter[:4] = [1346914640, 41, 16, 9]
    shutter[9], shutter[13] = 1., 53.
    reply = row.live_studio_hdr(struct.pack('<II', shutter.size, 0) + shutter.tobytes())
    ticket, width, height, size = struct.unpack_from('<QIII', reply)
    assert (ticket, width, height) == (41, 1024, 576)
    assert json.loads(reply[20:20 + size])['photo_settings'] == asked
    assert seen['seconds'] == 75 and seen['max_bounces'] == 9 and seen['camera_visible'] is True
    assert seen['caustic_photons'] == {'rays': 131072}
    assert seen['gpu_rows_per_dispatch'] == 16
    assert seen['emitter_sampling'] == dict(version=1, seed=42, ray_budget=4096, refresh_each_sweep=False)
    camera = seen['camera']
    assert (camera['aperture_radius_m'], camera['white_balance'], camera['focus_distance_m']) == (.003, 'reference', used)
    assert len(searched) == (focus is None)


def test_null_leaves_a_retouch_value_to_the_card(monkeypatch, tmp_path):
    import io
    from examples.meowdoku.house_hdr_retouch import retouch_photo

    exposure = io.BytesIO()
    np.savez(exposure, linear_srgb_exposure=np.linspace(0, 1, 48, dtype=np.float32).reshape(4, 4, 3),
             color_profile_json=json.dumps({}))
    record = json.dumps({'camera': OWNER}).encode()
    packet = struct.pack('<QIII', 7, 4, 4, len(record)) + record + exposure.getvalue()
    for name in ('NODUS_HOUSE_CAMERA_CARD', 'NODUS_HOUSE_SPECTRAL_RECEIPTS', 'NODUS_HOUSE_CAMERA_PACKAGE'):
        monkeypatch.delenv(name, raising=False)
    pictures = []
    for settings in ({}, {'saturation': None, 'linear_denoise': None}):
        (tmp_path / 'retouch.json').write_text(json.dumps(settings), encoding='utf-8')
        monkeypatch.setenv('NODUS_HOUSE_SPECTRAL_RETOUCH', str(tmp_path / 'retouch.json'))
        pictures.append(retouch_photo(packet))
    assert struct.unpack_from('<QII', pictures[0]) == (7, 4, 4) and pictures[0] == pictures[1]


def test_a_prescription_opens_as_wide_as_its_own_glass():
    from camera_designer.lens_prescription import Prescription, Surface

    lens = Prescription('t', 'T', 'singlet', (Surface(radius=.5, thickness=.01, glass='N-BK7', semi_diameter=.065, stop=True),
                                              Surface(radius=-.5, thickness=.48, semi_diameter=.065)), 4., .05).to_dict()
    camera = {'optical_mode': 'compound-prescription', 'prescription': lens, 'aperture_radius_m': .0625}
    assert row_settings(camera)['aperture_radius_m'] == .0625
    with pytest.raises(PhotoError, match='aperture_radius_m'):
        row_settings({**camera, 'aperture_radius_m': .07})


def row_settings(camera):
    return check_photo_settings({'camera': camera})['camera']
