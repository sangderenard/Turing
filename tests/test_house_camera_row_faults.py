"""Exercise the camera row byte interface without loading native kernels."""

import importlib.util
import json
from pathlib import Path
import struct
import sys
from types import ModuleType

import numpy as np
import pytest


@pytest.fixture
def row():
    source = Path(__file__).resolve().parents[1] / 'examples/meowdoku/house_camera_exposure.py'
    spec = importlib.util.spec_from_file_location('camera_row', source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def receipt(row, packet):
    reply = row.camera_tick(packet)
    size, = struct.unpack_from('<I', reply)
    assert len(reply) == 4 + size
    return json.loads(reply[4:])


@pytest.mark.parametrize('packet', [b'{', b'\xff', b'null', b'[]', b'42'])
def test_bad_packet_preserves_exposure(row, packet):
    active = (7, {}, object(), (5,), False)
    row._active = active
    result = receipt(row, packet)
    assert result['state'] == 'fault' and result['ticket'] is None
    assert row._active is active


def test_failed_cancel_releases_ticket_and_keeps_camera(row, monkeypatch):
    def exposure(*args, **kwargs):
        try:
            yield (5,), 0
        finally:
            if kwargs['sensor_resolution'] == 32:
                raise RuntimeError('cleanup failed')

    scene = ModuleType('camera_designer.studio_t5_scene')
    scene.begin_native_t5_sensor = exposure
    monkeypatch.setitem(sys.modules, scene.__name__, scene)
    monkeypatch.setenv('NODUS_HOUSE_CAMERA_PACKAGE', '.')
    monkeypatch.setattr(row, '_prepare', lambda *args, **kwargs: ((), {}, {}))

    def send(action, ticket, camera='front', resolution=32):
        return receipt(row, json.dumps(dict(action=action, ticket=ticket, camera=camera,
                                            resolution=resolution)).encode())

    assert send('capture', 1)['state'] == 'tracing'
    assert send('cancel', 2)['state'] == 'refused'
    assert send('cancel', 1) == dict(ticket=1, state='fault', detail='cleanup failed')
    assert send('capture', 2, camera='other')['state'] == 'refused'
    assert send('capture', 2, resolution=64)['state'] == 'tracing'
    assert send('cancel', 2)['state'] == 'canceled'


@pytest.mark.parametrize('estimator,resolution,overflow,accepted', [
    ('gpu-caustic', '128', None, True),
    ('native-t5', '6', 0, True),
    ('native-t5', '6', 1, False),
    ('native-t5', '6', None, False),
    ('native-t5', None, 0, False),
])
def test_house_shutter_selects_host_estimator(row, monkeypatch, tmp_path, estimator, resolution, overflow, accepted):
    (tmp_path / 'camera-heads.txt').write_text('front\n', encoding='utf-8')
    monkeypatch.setenv('NODUS_HOUSE_CAMERA_PACKAGE', str(tmp_path))
    monkeypatch.delenv('NODUS_HOUSE_SPECTRAL_ESTIMATOR', raising=False)
    monkeypatch.delenv('NODUS_HOUSE_SPECTRAL_EMITTER_BUDGET', raising=False)
    if estimator == 'native-t5':
        monkeypatch.setenv('NODUS_HOUSE_SPECTRAL_ESTIMATOR', estimator)
        monkeypatch.setenv('NODUS_HOUSE_SPECTRAL_EMITTER_BUDGET', '256')
    monkeypatch.delenv('NODUS_HOUSE_SPECTRAL_RESOLUTION', raising=False)
    if resolution:
        monkeypatch.setenv('NODUS_HOUSE_SPECTRAL_RESOLUTION', resolution)
    monkeypatch.setattr(row, 'camera_from_package', lambda *_: ('camera board', {
        'focal_length_m': 0.5, 'focus_distance_m': 4.9, 'aperture_radius_m': 0.0625,
    }, None))
    monkeypatch.setattr(row, 'capture_geometry', lambda *args, **kwargs: (
        np.zeros((1, 3, 3)), np.array([0]), np.zeros((1, 16)), None, 1, None,
    ))
    monkeypatch.setattr(row, '_autofocus', lambda *args: dict(focus_distance_m=None))
    worker = ModuleType('camera_designer.marble_preview_worker')
    called = []

    def run(payload, config, output, *, seconds, packaged_house):
        settings = json.loads(config.read_text(encoding='utf-8'))
        assert packaged_house and settings['camera_estimator'] == estimator
        assert settings['emitter_sampling']['ray_budget'] == (256 if estimator == 'native-t5' else 32768)
        camera = settings['camera']
        assert camera['resolution'] == int(resolution)
        assert camera['focus_distance_m'] == 4.9 and camera['aperture_radius_m'] == 0.0625
        if estimator == 'native-t5':
            assert camera['optical_mode'] == 'analytical'
        called.append(settings)
        output.mkdir()
        (output / 'image.png').write_bytes(b'png')
        np.savez(output / 'image.npz', linear_rgb=np.ones((1, 1, 3)))
        native_slice = dict(sensor_roots=3)
        if overflow is not None:
            native_slice['overflow'] = {'connections': overflow}
        return dict(state='complete', sensor_sites=3, image='image.png', hdr='image.npz', native_t5_slices=[native_slice])

    worker.run = run
    monkeypatch.setitem(sys.modules, worker.__name__, worker)
    shutter = np.zeros(39, dtype='<f8')
    shutter[:4] = [1346914640, 41, 6, 6]
    shutter[9], shutter[13] = 1.0, 5.724810452223496
    reply = row.live_studio_hdr(struct.pack('<II', shutter.size, 0) + shutter.tobytes())
    if accepted:
        ticket, width, height, size = struct.unpack_from('<QIII', reply)
        assert (ticket, width, height) == (41, int(resolution), int(resolution))
        metadata = json.loads(reply[20:20 + size])
        assert metadata['estimator'] == ('marble-studio-gpu' if estimator == 'gpu-caustic' else estimator)
        assert reply[20 + size:].startswith(b'PK')
    else:
        assert reply == struct.pack('<QII', 41, 0, 0)
    assert bool(called) == bool(resolution)
