"""Marble Studio's autofocus (web/marble_autofocus.js) at the House shutter.

Nine Gaussian-weighted rays measure the scene's depth. The focus distances that hold the most of those rays' weight
within one pixel of blur are the candidates, and the contrast of a test frame at each chooses among them. The rays go
through the native tracer and the test frames through the photo's own worker. Its limits are the Studio's: straight rays
to the first surface, so it does not follow refraction through glass.
"""

import math

import numpy as np

FOCUS_MAX_M = 10.     # marble_lens_controls.js
PREVIEW = 160         # the longer side of the frame the contrast is read from
FOCUS_PASSES = 16     # a test frame's worker passes, the same for every distance so their noise is alike
MAX_BLUR = 1 + 1e-9   # pixels


def autofocus_samples():
    return [dict(u=.5 + x * .3, v=.5 + y * .3, weight=math.exp(-((x * .3)**2 + (y * .3)**2) / (2 * .28**2)))
            for y in (-1, 0, 1) for x in (-1, 0, 1)]


def _pixel_scale(camera, height):
    """marble_studio_dof.js dofParameters: pixels per unit tangent, for a camera that does not say where its lens stood."""
    return height / (2 * math.tan(math.radians(camera['fov_degrees']) / 2))


def _tilt(sample, camera, aspect):
    """dofFocusAt: the focal plane's distance on the axis over its distance along this sample."""
    shift, tilt = camera.get('tilt_shift', (0., 0.)), camera.get('lens_tilt', (0., 0.))
    t = math.tan(math.radians(camera['fov_degrees']) / 2)
    x, y = 2 * sample['u'] - 1 + shift[0], 2 * (1 - sample['v']) - 1 + shift[1]
    return max(.005, 1 - x * t * aspect * math.tan(tilt[1]) - y * t * math.tan(tilt[0]))


def autofocus_coverage(samples, camera, focus, height, aspect):
    scale = camera['aperture_radius_m'] * _pixel_scale(camera, height)
    covered = sum(s['weight'] for s in samples
                  if abs(scale * (_tilt(s, camera, aspect) / focus - 1 / s['depth'])) <= MAX_BLUR)
    total = sum(s['weight'] for s in samples)
    return covered / total if total else 0.


def autofocus_candidates(samples, camera, *, height, aspect, nearest, farthest=FOCUS_MAX_M):
    if not samples or not 0 < nearest <= farthest:
        raise ValueError('No measurable focus range.')
    if not camera['aperture_radius_m'] > 0:
        raise ValueError('A pinhole has no focus search.')
    low, high = 1 / farthest, 1 / nearest
    band = 1 / (camera['aperture_radius_m'] * _pixel_scale(camera, height))
    points = {low, high}
    for s in samples:
        d = _tilt(s, camera, aspect)
        points.update(max(low, min(high, q)) for q in (
            (1 / s['depth'] - band) / d, (1 / s['depth'] + band) / d, 1 / s['depth'] / d))
    points = sorted(points)
    points += [(a + b) / 2 for a, b in zip(points, points[1:])]
    ranked = [dict(focus=1 / q, coverage=autofocus_coverage(samples, camera, 1 / q, height, aspect)) for q in points]
    best = max(c['coverage'] for c in ranked)
    return sorted((c for c in ranked if c['coverage'] >= best - 1e-12), key=lambda c: c['focus'])


def autofocus_contrast(image):
    """The Gaussian-weighted squared luminance gradient of an 8-bit frame."""
    height, width = image.shape[:2]
    if height < 3 or width < 3:
        raise ValueError('Invalid focus feedback image.')
    light = image[..., :3] @ np.array([.2126, .7152, .0722])
    y, x = np.mgrid[1:height - 1, 1:width - 1]
    weight = np.exp(-((x / width - .5)**2 + (y / height - .5)**2) / (2 * .28**2))
    gradient = (light[1:-1, 2:] - light[1:-1, :-2])**2 + (light[2:, 1:-1] - light[:-2, 1:-1])**2
    return float((weight * gradient).sum() / weight.sum())


def search(samples, camera, *, height, aspect, nearest, contrasts):
    """The Studio's search: every candidate, then two refinements between the best one and its neighbours.

    `contrasts` takes focus distances and returns their test frames' contrast. None when no frame has any."""
    own = camera['focus_distance_m']
    candidates = autofocus_candidates(samples, camera, height=height, aspect=aspect, nearest=nearest)
    best, new = None, candidates
    for refinement in range(3):
        for candidate, contrast in zip(new, contrasts([c['focus'] for c in new]), strict=True):
            if best is None or contrast > best['contrast'] or (
                    contrast == best['contrast'] and abs(candidate['focus'] - own) < abs(best['focus'] - own)):
                best = dict(candidate, contrast=contrast)
        if refinement == 2:
            break
        order = sorted(1 / c['focus'] for c in candidates)
        q = 1 / best['focus']
        at = order.index(q)
        new = [dict(focus=f, coverage=autofocus_coverage(samples, camera, f, height, aspect))
               for f in (2 / (n + q) for n in order[max(0, at - 1):at] + order[at + 1:at + 2])]
        new = [c for c in new if c['coverage'] >= best['coverage'] - 1e-12
               and all(c['focus'] != known['focus'] for known in candidates)]
        if not new:
            break
        candidates = candidates + new
    return dict(best, frames=len(candidates)) if best['contrast'] > 0 else None


def camera_basis(camera):
    forward = np.asarray(camera['target_m'], np.float64) - np.asarray(camera['eye_m'], np.float64)
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, camera.get('up_m', (0., 1., 0.)))
    right /= np.linalg.norm(right)
    return right, np.cross(right, forward), forward


def measure_depths(tracer, camera, aspect):
    """The samples whose ray met a surface, with its distance along the camera's axis."""
    right, up, forward = camera_basis(camera)
    shift = camera.get('tilt_shift', (0., 0.))
    t = math.tan(math.radians(camera['fov_degrees']) / 2)
    samples = autofocus_samples()
    eye = np.asarray(camera['eye_m'], np.float64)
    rays = np.array([forward + (2 * s['u'] - 1 + shift[0]) * t * aspect * right + (1 - 2 * s['v'] + shift[1]) * t * up
                     for s in samples])
    rows = tracer.trace_pipeline(np.tile(eye, (len(rays), 1)), rays / np.linalg.norm(rays, axis=1)[:, None],
                                 max_bounces=1)['segs']
    first = {int(row[6]): float((row[3:6] - eye) @ forward) for row in rows[rows[:, 7] == 0]}
    return [dict(s, depth=first[k]) for k, s in enumerate(samples) if first.get(k, 0.) > 0]


def focus_photo(camera, triangles, ids, pbr, bounds, *, aspect, height, nearest, expose):
    """The focus distance for this photo, with what the search measured; `focus_distance_m` is None when it found none.

    `height` is the finished photo's, in pixels: the size at which blur is counted. `expose(distances)` takes their test frames."""
    from camera_designer.studio_t5_scene import create_native_t5_tracer
    from examples.meowdoku.house_camera_exposure import native_scene

    measured = dict(method='studio-gaussian-rangefinder-contrast', focus_distance_m=None)
    tracer = create_native_t5_tracer(*native_scene(triangles, ids, pbr, bounds))
    try:
        samples = measure_depths(tracer, camera, aspect)
    finally:
        tracer.stop_pipeline()
    measured['depths_m'] = [round(s['depth'], 4) for s in samples]
    if not samples:
        return measured
    best = search(samples, camera, height=height, aspect=aspect, nearest=nearest,
                  contrasts=lambda distances: [autofocus_contrast(image) for image in expose(distances)])
    if best is not None:
        measured.update(focus_distance_m=best['focus'], coverage=best['coverage'], contrast=best['contrast'],
                        frames=best['frames'])
    return measured
