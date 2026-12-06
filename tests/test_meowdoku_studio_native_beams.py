"""Laser identities survive the Studio photo packet admission boundary."""
import hashlib
import json
import struct

import numpy as np
import pytest

from meowdoku.marble_photo import decode_upload, PhotoError


class NoLibrary:
    def get(self, digest):
        raise AssertionError('inline Studio preview must not read the object library')


def packet(fixtures):
    vertices = np.asarray([[[0., 0., 1.], [1., 0., 0.], [0., 1., 0.]]], np.float32)
    normals = np.asarray([[[0., 0., 1.]] * 3], np.float32)
    ids = np.asarray([0], np.uint32)
    packed = np.empty(1, dtype=[('positions', '<f4', (9,)),
                                ('normals', '<f4', (9,)), ('id', '<u4')])
    packed['positions'] = vertices.reshape(1, 9)
    packed['normals'] = normals.reshape(1, 9)
    packed['id'] = ids
    pbr = [.9, .9, .9, .5, 0., 0., 1.52, 1.,
           0., 0., 0., 0., 0., 0., 0., 0.]
    tables = {name: {'stride': 16, 'data': pbr}
              for name in ('pbr', 'phong', 'enamel', 'texstack')}
    snapshot = {'v': 1, 'name': 'Beam subject',
                'generator': 'meowdoku-marble-object-v1',
                'design': {'base-shape': 'marble', 'kind': 'cat_eye', 'seed': 5},
                'materials': {'index': {'glass': 0},
                              'extra': {'coated': 0, 'paintA': 0, 'paintB': 0},
                              'tables': tables},
                'physical': {'radius-mm': 25},
                'derived': {'massKg': .02},
                'geometry_sha256': hashlib.sha256(packed.tobytes()).hexdigest()}
    config = json.dumps({'object_snapshot': snapshot, 'exposure_seconds': 1,
                         'transport': 'fixed:3', 'fixtures': fixtures}).encode()
    return (b'MRP1' + struct.pack('<III', len(config), 1, 0) + config +
            vertices.astype('<f4').tobytes() + normals.astype('<f4').tobytes() +
            ids.astype('<u4').tobytes())


def test_native_beam_laser_material_identity_is_admitted():
    material = [.3, .3, .3, .5, 0., 0., 1.5, 1.,
                0., 2., 0., 0., 0., 0., 0., 0.]
    fixtures = {
        'vertices': [0., 0., .2, 0., 1., .2, 0., 0., 1.2],
        'material_ids': [0], 'pbr': material,
        'emissive_material_ids': [0],
        'optics_receiver_candidates': [
            {'material': 0, 'receiver': 'laser:test', 'frame_gain': True}],
    }
    config = decode_upload(packet(fixtures), NoLibrary())[3]
    assert config['fixtures']['optics_receiver_candidates'] == fixtures['optics_receiver_candidates']
    bad = {**fixtures, 'optics_receiver_candidates': [
        {'material': 0, 'receiver': 'laser:bad/id', 'frame_gain': True}]}
    with pytest.raises(PhotoError, match='laser emitter identities'):
        decode_upload(packet(bad), NoLibrary())
