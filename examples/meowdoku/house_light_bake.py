"""The House shutter's light-bake styles: the firing camera's own scene, its light drawn as rays.

The scene is the one every other House exposure gets, so any placed or carried camera can take any style. Spectral's
light bake (docs/LIGHT_BAKES.md) traces the camera's scene from every lit surface and draws what the camera sees.

STYLES
  bench    the lit parts, clear glass with drawn edges, and the light in the air
  diagram  the light over faint parts and glass outlines; light landed on surfaces is left out
  beams    the light alone, on black
A body of a named medium is marched from the inside (T1.2, docs/VOLUME_MARCH.md), so its volume rays are in every style.
"""

import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import numpy as np

from examples.meowdoku.marble_photo import PhotoError, _number

ESTIMATOR = 'light-bake'
LOOKS = {'bench': {}, 'diagram': dict(surface=0.), 'beams': dict(surface=0., fill=0.)}
LOOK_LIMITS = {'fill': 1., 'surface': 10., 'smooth_px': 32., 'bloom': 1.}
BROADBAND_LANES = 12
#: where a source's middling beams stand on the picture's 0 to 1 scale before its shoulder
LEVEL = 1.6


#: a drawn picture is already toned: the retouch card shows it as it is, unless the camera's own settings say otherwise
RETOUCH = dict(normalization='manual', tone_curve='linear', linear_denoise=False)


def check(value):
    """The light_bake settings, or a PhotoError that names the wrong one."""
    if not isinstance(value, dict) or set(value) - {'style', 'rays', 'level', 'brightness', 'look'}:
        raise PhotoError('light_bake takes style, rays, level, brightness and look')
    if value.get('style', 'bench') not in LOOKS:
        raise PhotoError('light_bake.style must be ' + ', '.join(LOOKS))
    if type(value.get('rays', 4096)) is not int or not 4096 <= value.get('rays', 4096) <= 10 ** 10:
        raise PhotoError('light_bake.rays must be a whole number from 4096 to 10000000000')
    _number(value.get('level', LEVEL), 0., 1e4, 'light_bake.level')
    for name in ('brightness', 'look'):
        if not isinstance(value.get(name, {}), dict):
            raise PhotoError(f'light_bake.{name} must be an object')
    for source, times in value.get('brightness', {}).items():
        _number(times, 0., 1e6, f'light_bake.brightness.{source}')
    for name, number in value.get('look', {}).items():
        if name not in LOOK_LIMITS:
            raise PhotoError('light_bake.look takes ' + ', '.join(LOOK_LIMITS))
        _number(number, 0., LOOK_LIMITS[name], f'light_bake.look.{name}')
    return value


def _view(camera):
    from camera_designer.beam_diagram import PerspectiveView

    eye, target = np.asarray(camera['eye_m'], float), np.asarray(camera['target_m'], float)
    ahead = (target - eye) / np.linalg.norm(target - eye)
    # Looking straight up or down, the house's back wall is the top of the picture.
    level = math.hypot(ahead[0], ahead[2]) > 1e-6
    size = int(camera['resolution'])
    return PerspectiveView(tuple(eye), tuple(target), float(camera['fov_degrees']), size, size,
                           up=(0., 1., 0.) if level else (0., 0., -1.))


def _job(triangles, ids, pbr, named_sources, source_groups, lasers, bodies, max_bounces, ray_budget):
    """The beam worker's config of a captured House scene: every surface that shines is a source."""
    named_sources = [*named_sources, *(source for _, source in lasers.values())]
    named = {source['material'] for source in named_sources}
    shining = {int(k) for k in np.unique(ids) if pbr[k, 8:11].any()}
    receivers = [dict(material=k, receiver='laser:' + lasers[k][0] if k in lasers else
                      'lamp:' + source_groups.get(k, f'surface-{k}')) for k in sorted(shining | named)]
    if not receivers:
        raise ValueError('Nothing in this camera\'s scene is lit')
    config = {
        'transport': 'fixed:3', 'max_bounces': max_bounces, '_packaged_geometry': True,
        'emitter_sampling': dict(version=1, seed=42, ray_budget=ray_budget, refresh_each_sweep=False),
        'fixtures': dict(pbr=np.asarray(pbr, np.float32).reshape(-1).tolist(), optics_receiver_candidates=receivers)}
    if named_sources:
        config['fixtures']['emitter_profiles'] = dict(version=1, records=named_sources)
        config['beam_bands'] = dict(broadband_lanes=BROADBAND_LANES)
    if bodies:
        config['fixtures']['volume_bodies'] = bodies
    return config


def expose(camera, triangles, ids, pbr, seconds, output, *, settings, named_sources=(), source_groups=None, lasers=None,
           bodies=(), max_bounces=8, ray_budget=4096):
    """Trace the scene for `seconds`, or for light_bake.rays, and draw it: <output>.png, its linear picture in
    <output>.npz for the retouch card, and what was done. `lasers` and `bodies` are capture_geometry's."""
    from PIL import Image
    from camera_designer.light_bake import LightBake
    from camera_designer.light_bake_picture import exposed, picture, srgb

    style, rays = settings.get('style', 'bench'), settings.get('rays')
    config = _job(triangles, np.asarray(ids), pbr, named_sources, source_groups or {}, lasers or {}, list(bodies),
                  max_bounces, ray_budget)
    scene = dict(fixture_vertices=np.asarray(triangles, np.float32), fixture_material_ids=np.asarray(ids, np.int32),
                 vertices=np.zeros((0, 3, 3), np.float32), material_ids=np.zeros(0, np.int32),
                   pbr=np.zeros((0, 16), np.float32))
    began = time.monotonic()
    with TemporaryDirectory() as scratch:
        bake = LightBake.create(Path(scratch) / 'shutter.lightbake', scene, config)
        sources, brightness = bake.meta['sources'], settings.get('brightness', {})
        if unknown := sorted(set(brightness) - set(sources)):
            raise ValueError(f"No source {', '.join(unknown)} here; there is {', '.join(sources)}")
        ready = time.monotonic()
        bake.trace(**(dict(seconds=seconds) if rays is None else dict(rays=rays)), ray_budget=ray_budget,
                   chunk_bursts=8, gpu=not bodies)
        traced = time.monotonic()
        bake.add_view('shutter', _view(camera))
        film = bake.develop('shutter')
        # One gain for the whole scene over what each source really emits, so they keep their strengths beside each other.
        own = {source: float(brightness.get(source, 1.)) * bake.source_mean_beta.get(source, 0.) for source in sources}
        top = exposed(bake, film, own).max(2)
        if not top.any():
            raise RuntimeError('No light crossed this camera\'s picture')
        gain = settings.get('level', LEVEL) / float(np.percentile(top[top > .02 * top.max()], 90))
        linear = np.asarray(picture(bake, 'shutter', film, {source: times * gain for source, times in own.items()},
                                    **{**LOOKS[style], **settings.get('look', {})}), np.float32)
        count = int(film['roots'])
        lanes = list(bake.meta['lanes_um'])
    output = Path(output)
    Image.fromarray((srgb(linear) * 255 + .5).astype(np.uint8)).save(output)
    hdr = output.with_suffix('.npz')
    np.savez_compressed(hdr, linear_srgb_exposure=linear, color_profile_json=np.asarray(json.dumps(
        {'space': 'linear sRGB', 'source': 'light bake picture'})))
    return dict(state='complete', sensor_sites=linear.shape[0] * linear.shape[1], image=output.name, hdr=hdr.name,
                light_bake=dict(style=style, rays=count, sources=sources, gain=gain, lanes_um=lanes,
                                strengths=dict(own),
                                volume_bodies=[body['part'] for body in bodies],
                                seconds=dict(prepare=ready - began, trace=traced - ready, draw=time.monotonic() - traced)))
