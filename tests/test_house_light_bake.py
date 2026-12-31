"""The House shutter's light-bake styles: their settings, the scene they trace and the lasers it holds."""

import numpy as np
import pytest

pytest.importorskip('camera_designer.light_bake')
from examples.meowdoku import house_camera_exposure as shutter, house_light_bake as bake  # noqa: E402
from examples.meowdoku.house_photo_settings import check_photo_settings, panel_settings, with_panel  # noqa: E402
from examples.meowdoku.marble_photo import PhotoError  # noqa: E402


def test_a_panel_sets_a_style_over_the_camera_file():
    panel, retouch = panel_settings(['photo_setting camera_estimator "light-bake"', 'photo_setting light_bake.style "beams"',
                                     'photo_setting max_bounces null', 'photo_setting retouch.exposure 1.0'])
    assert panel == {'camera_estimator': 'light-bake', 'light_bake': {'style': 'beams'}} and retouch == {'exposure': 1.0}
    assert with_panel(check_photo_settings({'light_bake': {'rays': 5000}}), panel)['light_bake'] == {'style': 'beams', 'rays': 5000}


@pytest.mark.parametrize('wrong', [{'style': 'sepia'}, {'rays': 12}, {'level': -1}, {'brightness': {'lamp:a': 'x'}},
                                   {'look': {'outlines': 1}}, {'camera': 1}])
def test_a_wrong_setting_is_named(wrong):
    with pytest.raises(PhotoError, match='light_bake'):
        check_photo_settings({'light_bake': wrong})


def test_a_camera_may_look_straight_down():
    camera = dict(eye_m=[1., 3., 2.], target_m=[1., 0., 2.], fov_degrees=60., resolution=64)
    right, up, ahead = bake._view(camera).axes()
    assert np.allclose(right, (1, 0, 0)) and np.allclose(up, (0, 0, -1)) and np.allclose(ahead, (0, -1, 0))


def _package(folder):
    """A dark room: a floor, a glass block of a named glass, a photo lamp in the next room and a laser."""
    floor = [[[0, 0, 0], [0, 0, 2], [2, 0, 0]], [[2, 0, 0], [0, 0, 2], [2, 0, 2]]]
    a, b, c, d = (.9, .4, .9), (1.1, .4, .9), (1., .4, 1.1), (1., .6, 1.)
    block = [[a, b, c], [a, d, b], [b, d, c], [c, d, a]]
    lamp = [[[0, 2, 0], [.1, 2, 0], [0, 2, .1]]]
    corners = np.array(floor + block + lamp, np.float32).reshape(-1, 3)
    np.c_[corners, np.zeros_like(corners)].astype('<f4').tofile(folder / 'geometry.f32')
    pbr = np.zeros((3, 16), np.float32)
    pbr[:, :3], pbr[:, 3], pbr[:, 6], pbr[:, 7] = .5, .5, 1.5, 1.
    pbr[1, 5], pbr[1, 7], pbr[2, 8:11] = 1., 0., 3.
    pbr.tofile(folder / 'pbr.f32')
    frame = '0 0 0 0 0 0 0 0 1 0 0 0 1 0 0 0 1'
    (folder / 'studio-property.sdl.txt').write_text('\n'.join((
        'photo_room 0 3 0 2 0 2 1 1 .5', 'studio_lamp "studio/key" "tungsten_3200k" 1 1',
        f'instance 0 6 0 {frame}', f'instance 6 12 1 {frame}', 'photo_medium "BK7"',
        f'instance 18 3 2 {frame}', 'emitter_surface "tungsten_3200k" "studio/key"',
        'photo_laser "dark/bench/laser" "dark" "laser_532nm_green" 1.0 0.2 0.5 1 1 0 0 0.0035',
        'photo_laser "other/laser" "other" "laser_532nm_green" 1.0 0.2 0.5 1 1 0 0 0.0035')) + '\n', encoding='utf-8')
    (folder / 'blueprint-geometry-groups.txt').write_text('"all"\n', encoding='utf-8')
    (folder / 'blueprint-geometry-rooms.txt').write_text('"all" "dark"\n', encoding='utf-8')
    np.zeros(3, '<f8').tofile(folder / 'blueprint-geometry-group-members.f64')


def test_a_scene_holds_its_own_rooms_laser_and_its_glass(tmp_path):
    _package(tmp_path)
    lasers, media, named, groups = {}, [], [], {}
    triangles, ids, pbr, *_ = shutter.capture_geometry(tmp_path, 'dark/camera', named_sources=named, source_groups=groups,
                                                       lasers=lasers, media=media)
    (material, (group, source)), = lasers.items()
    assert group == 'dark/bench/laser' and source['profile'] == 'laser_532nm_green' and source['material'] == material
    assert material not in groups and len(named) == 1     # the lamps' filament states do not know a laser
    face = triangles[ids == material].astype(float)
    turned = np.cross(face[:, 1] - face[:, 0], face[:, 2] - face[:, 0])
    assert (turned[:, 0] > 0).all() and np.isclose(.5 * np.linalg.norm(turned, axis=1).sum(), np.pi * .00175 ** 2, rtol=.01)
    assert media == [dict(part='part-1', start=2, count=4, medium={'glass': 'BK7'})]
    config = bake._job(triangles, ids, pbr, named, groups, lasers, media, 4, 4096)
    assert {r['receiver'] for r in config['fixtures']['optics_receiver_candidates']} == {'lamp:studio/key', 'laser:dark/bench/laser'}
    plain, *_ = shutter.capture_geometry(tmp_path, 'dark/camera')
    assert len(plain) == len(triangles) - 32


@pytest.mark.parametrize('style', bake.LOOKS)
def test_every_style_is_drawn_from_traced_light(tmp_path, style):
    pytest.importorskip('_spectral_kernels')
    _package(tmp_path)
    lasers, media, named, groups = {}, [], [], {}
    triangles, ids, pbr, *_ = shutter.capture_geometry(tmp_path, 'dark/camera', named_sources=named, source_groups=groups,
                                                       lasers=lasers, media=media)
    camera = dict(eye_m=[1., 1.6, 2.6], target_m=[1., .4, 1.], fov_degrees=50., resolution=128)
    done = bake.expose(camera, triangles, ids, pbr, .01, tmp_path / 'shot.png', settings={'style': style, 'rays': 4096},
                       named_sources=named, source_groups=groups, lasers=lasers, bodies=media)
    picture = np.load(tmp_path / 'shot.npz')['linear_srgb_exposure']
    assert done['light_bake']['rays'] >= 4096 and done['light_bake']['volume_bodies'] == ['part-1']
    assert picture.shape == (128, 128, 3) and picture.max() > .2
    assert (picture.max(2) == 0.).any() == (style == 'beams')     # only the beams stand on plain black
