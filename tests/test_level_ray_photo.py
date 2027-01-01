"""A whole level before the ray camera: no photo studio in it, its screens as light, and a moment its own recorder kept."""
import struct
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from examples.meowdoku.house_archive_exposure import recorded_moment  # noqa: E402
from examples.meowdoku.house_camera_exposure import capture_geometry, screen_light  # noqa: E402

EYE = np.array([0., 0., 5.])


@pytest.fixture
def level(tmp_path):
    """Two parts of one triangle each: a metre across, and a millimetre across beside it."""
    package = tmp_path / 'level.render'
    package.mkdir()
    shape = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], np.float32)
    vertices = np.zeros((6, 6), np.float32)
    vertices[:3, :3], vertices[3:, :3], vertices[:, 5] = shape, shape * .001, 1
    vertices.tofile(package / 'geometry.f32')
    np.ones((2, 16), np.float32).tofile(package / 'pbr.f32')
    part = 'instance {} 3 {} {} 0 0 0 0 {} 0 0 1 0 0 0 1 0 0 0 1'
    (package / 'studio-property.sdl.txt').write_text('\n'.join((part.format(0, 0, 0, 0), part.format(3, 1, 1, 2))) + '\n', encoding='utf-8')
    (package / 'blueprint-geometry-groups.txt').write_text('"all"\n', encoding='utf-8')
    np.zeros(2).tofile(package / 'blueprint-geometry-group-members.f64')
    return package


def packet(number, base, poses, meshes, vertices=6, count=2):
    body = struct.pack('<4I3Q2I', 0x31444753, 1, int(not base), count, number, base, vertices, len(poses), len(meshes))
    body += b''.join(struct.pack('<2I', which, 1) + np.asarray(pose, '<f4').tobytes() for which, pose in poses)
    return body + b''.join(struct.pack('<IIQ', first, len(mesh), number) + np.asarray(mesh, '<f4').tobytes() for first, mesh in meshes)


@pytest.fixture
def log(tmp_path):
    """Three packets: everything; the first part moved a metre up; its mesh bent."""
    up = np.eye(4)
    up[3, 1] = 1
    bent = np.zeros((3, 6))
    bent[:, :3] = [[0, 0, 0], [3, 0, 0], [0, 3, 0]]
    folder = tmp_path / 'geometry-log' / 'geometry-7'
    folder.mkdir(parents=True)
    head = struct.pack('<4sIQ', b'SGAR', 1, 7)
    body, index = head, head
    for number, base, poses, meshes in ((7, 0, [(0, np.eye(4)), (1, np.eye(4))], []), (8, 7, [(0, up)], []), (9, 8, [], [(0, bent)])):
        index += struct.pack('<3Q', number, len(body), 7)
        data = packet(number, base, poses, meshes)
        body += struct.pack('<Q', len(data)) + data
    (folder / 'packets.sgd').write_bytes(body)
    (folder / 'packets.index').write_bytes(index)
    return folder.parent


def test_a_level_without_a_studio_is_taken_whole_and_only_whole(level):
    triangles, ids, _, _, _, _ = capture_geometry(level, 'level', all_house=True)
    assert len(triangles) == 2 and ids.tolist() == [0, 1]
    with pytest.raises(ValueError, match='Bright Studio'):
        capture_geometry(level, 'level')


def test_what_no_pixel_can_show_is_left_out(level):
    triangles, ids, *_ = capture_geometry(level, 'level', all_house=True, seen_from=(EYE, .001))
    assert ids.tolist() == [0]
    near = capture_geometry(level, 'level', all_house=True, seen_from=(np.array([2., 0., .1]), .001))[1]
    assert near.tolist() == [0, 1]


def test_a_screen_gives_off_its_picture(level):
    picture = np.zeros((2, 3, 3))
    picture[0, 0], picture[1, 2] = (8, 0, 0), (0, 4, 0)
    screen = dict(picture=picture, corner=(-1.5, 2, 0), across=(3, 0, 0), down=(0, -2, 0))
    triangles, ids, pbr, _, _, _ = capture_geometry(level, 'level', all_house=True, screens=[screen])
    lit, light = triangles[2:], pbr[ids[2:], 8:11]
    assert len(lit) == 8                                     # a dark run of two cells is one face
    normal = np.cross(lit[:, 1] - lit[:, 0], lit[:, 2] - lit[:, 0])
    assert (normal[:, 2] > 0).all()                          # seen from +z, where down x across points
    first = (lit[..., 0].max(1) < -.49) & (lit.mean(1)[:, 1] > 1)
    last = (lit[..., 0].min(1) > .49) & (lit.mean(1)[:, 1] < 1)
    assert np.allclose(light[first], (8, 0, 0)) and np.allclose(light[last], (0, 4, 0), atol=.2)
    assert not light[~first & ~last].any()
    assert np.isclose(np.linalg.norm(normal, axis=1).sum() / 2, 6)


def test_a_bent_screen_brings_its_own_faces():
    faces = np.array([[[0, 0, 0], [1, 0, 0], [0, 1, 1]], [[1, 0, 0], [1, 1, 1], [0, 1, 1]]], float)
    lit, materials, shown = screen_light(np.array([[[1., 0, 0], [0, 0, 1.]]]), triangles=faces, cells=[(0, 1), (0, 0)])
    assert np.allclose(lit, faces) and np.allclose(materials[shown, 8:11], [(0, 0, 1), (1, 0, 0)])


def test_the_recorders_newest_moment_has_every_change(level, log):
    frame = recorded_moment(log, level, EYE, (0, 0, -1))
    assert frame.poses[0][3, 1] == 1 and np.allclose(frame.poses[1], np.eye(4)) and list(frame.mesh_updates) == [0]
    triangles = capture_geometry(level, 'level', all_house=True, archived_frame=frame)[0]
    assert np.allclose(triangles[0], [[0, 1, 0], [3, 1, 0], [0, 4, 0]])
    assert not recorded_moment(log, level, EYE, (0, 0, -1), before=8).mesh_updates
    assert recorded_moment(log, level, EYE, (0, 0, -1), before=7).poses[0][3, 1] == 0


def test_another_packages_recording_is_refused(level, log):
    with (level / 'geometry.f32').open('ab') as more:
        more.write(bytes(24))
    with pytest.raises(ValueError, match='another package'):
        recorded_moment(log, level, EYE, (0, 0, -1))


def test_a_dark_picture_keeps_its_colours_beside_a_bright_lamp():
    picture = np.array([[[.030, .032, .036], [.045, .048, .052], [1., 1., .9]]], np.float32)
    triangles, material, which = screen_light(picture, (0, 0, 0), (3, 0, 0), (0, -1, 0))
    shown = material[which[::2], 8:11]
    assert len(np.unique(which)) == 3
    assert np.abs(np.cbrt(shown) - np.cbrt(picture[0])).max() < .012
