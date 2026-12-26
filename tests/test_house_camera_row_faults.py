"""Exercise the camera row byte interface without loading native kernels."""

import importlib.util
import json
from pathlib import Path
import struct
import sys
from types import ModuleType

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
