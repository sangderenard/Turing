"""Laser identities survive the Studio photo packet admission boundary."""
import hashlib
import json
import struct

import numpy as np
import pytest

from meowdoku.marble_photo import decode_upload, PhotoError
from meowdoku.studio_native_beams import _subject_custody


class NoLibrary:
    def get(self, digest):
        raise AssertionError('inline Studio preview must not read the object library')


def packet(fixtures, **options):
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
                         'transport': 'fixed:3', 'fixtures': fixtures, **options}).encode()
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


def test_scan_packet_admits_table_light_and_rigid_object_pose():
    fixtures = {'vertices': [0., 0., .2, 0., 1., .2, 0., 0., 1.2],
                'material_ids': [0],
                'pbr': [.3, .3, .3, .5, 0., 0., 1.5, 1., 0., 2., 0., 0., 0., 0., 0., 0.],
                'emissive_material_ids': [0], 'table_light_material_ids': [0]}
    pose = {'mountId': 'subject-post', 'heldObjectOffsetDegrees': [30, 0, 0]}
    rotation = [[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]]
    config = decode_upload(packet(fixtures, object_rotation=rotation, gimbal_pose=pose), NoLibrary())[3]
    assert config['fixtures']['table_light_material_ids'] == [0]
    assert config['object_rotation'] == rotation and config['gimbal_pose'] == pose
    with pytest.raises(PhotoError, match='proper rigid frame'):
        decode_upload(packet(fixtures, object_rotation=[[2,0,0],[0,1,0],[0,0,1]]), NoLibrary())
    with pytest.raises(PhotoError, match='table light emitter identities'):
        decode_upload(packet({**fixtures, 'table_light_material_ids': [1]}), NoLibrary())


def test_held_subject_removes_only_its_native_geometry_and_media():
    vertices = np.ones((1, 3, 3), np.float32)
    ids = np.array([0], np.int32)
    fixtures = {'vertices': [0., 0., 0.] * 3, 'material_ids': [0]}
    config = {'fixtures': fixtures, 'sphere_coverage': 'exact',
              'analytic_spheres': {'spheres': []}, 'boundary_media': {'pairs': []},
              'optical_media': {'records': []}, 'region_media': {'regions': []},
              'canonical_volume_optics': {'records': []},
              'material_authoring': {'rows': []},
              'participating_medium': {'extinction': 0.4}}
    placed = _subject_custody(vertices, ids, config, True)
    assert placed == (vertices, ids, config)
    held_vertices, held_ids, held = _subject_custody(vertices, ids, config, False)
    assert held_vertices.shape == (0, 3, 3) and held_ids.shape == (0,)
    assert held['fixtures'] is fixtures
    assert held['participating_medium'] is config['participating_medium']
    assert held['sphere_coverage'] == 'mesh'
    assert not {'analytic_spheres', 'boundary_media', 'optical_media',
                'region_media', 'canonical_volume_optics', 'material_authoring'} & held.keys()
    assert config['sphere_coverage'] == 'exact'
    with pytest.raises(PhotoError, match='subject custody'):
        _subject_custody(vertices, ids, config, 'false')
