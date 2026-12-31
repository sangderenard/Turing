"""The House shutter's settings: ``photo-settings.json`` in the house package, read before every exposure.

The file maps a camera's identity to its settings, as ``camera-media.json`` does. Every name is one the Studio's
photo request or its Spectral worker already takes, and is checked by that request's own rules. A name that is
null or left out is the camera's to decide. The firing camera owns its pose and its framing, so those are refused here.
"""

import json
import os
from pathlib import Path

from examples.meowdoku.marble_photo import SPECTRAL_ROOT, PhotoError, _camera_config, _number, exposure_controls


EXPOSURE = frozenset(('exposure_seconds', 'exposure_substeps', 'exposure_iso', 'highlight_clip_percent', 'transport',
                      'film_response', 'gamma', 'max_bounces', 'bounce_mode'))
SAMPLING = frozenset(('samples_per_output_pixel', 'oversampling', 'tiled', 'caustic_photons', 'exposure_convergence',
                      'exposure_pixel_interest', 'direct_lighting_mis', 'manifold_nee', 'spectral_camera_experiment'))
SHUTTER = frozenset(('camera_estimator', 'emitter_sampling', 'camera_visible', 'progressive_still',
                     'gpu_rows_per_dispatch', 'light_bake'))
CAMERA = frozenset(('resolution', 'optical_mode', 'prescription', 'aperture_radius_m', 'focus_distance_m',
                    'aperture_blades', 'aperture_rotation_radians', 'tilt_shift', 'lens_tilt', 'lens_extension_m',
                    'lens_projection', 'compound_focal_length_m', 'compound_zoom', 'compound_glass', 'white_balance'))


def _names(value, allowed, what):
    if not isinstance(value, dict):
        raise PhotoError(f'{what} must be an object')
    if unknown := sorted(set(value) - allowed):
        raise PhotoError(f'{what} does not take ' + ', '.join(unknown))


def _decided(value):
    """The settings without their nulls, which are the camera's to decide."""
    if not isinstance(value, dict):
        return value
    kept = {name: _decided(item) for name, item in value.items() if item is not None}
    return {name: item for name, item in kept.items() if item != {} or value[name] == {}}


def _camera(value, spectral_root):
    _names(value, CAMERA, 'camera')
    resolution = value.get('resolution')
    if resolution is not None and (type(resolution) is not int or not 1 <= resolution <= 32768):
        raise PhotoError('camera.resolution must be an integer from 1 to 32768')
    mode = value.get('optical_mode', 'analytical')
    if mode != 'analytical' and 'aperture_radius_m' not in value:
        raise PhotoError(f'{mode} needs its own camera.aperture_radius_m')
    prescribed = mode == 'compound-prescription'
    if prescribed != ('prescription' in value):
        raise PhotoError('camera.prescription and optical_mode compound-prescription go together')
    plain = {name: item for name, item in value.items() if name != 'prescription'}
    if prescribed:
        from camera_designer.lens_prescription import Prescription

        plain['optical_mode'] = 'analytical'
        try:
            glass = Prescription.from_dict(value['prescription'])
        except (ValueError, TypeError, KeyError) as error:
            raise PhotoError(f'camera.prescription: {error}') from None
        # A prescription opens as wide as its own front glass, not as wide as the analytical lens may.
        _number(plain.pop('aperture_radius_m'), 1e-5, glass.surfaces[0].semi_diameter, 'camera.aperture_radius_m')
    checked = _camera_config(plain, resolution, spectral_root)
    result = {name: checked.get(name, value[name]) for name in plain}
    if prescribed:
        result.update(optical_mode=mode, prescription=value['prescription'],
                      aperture_radius_m=value['aperture_radius_m'])
    elif mode != 'analytical':
        # The compound lens sets its own field.
        result.update({name: checked[name] for name in ('fov_degrees', 'compound_focal_length_m')})
    return result


def check_photo_settings(value, spectral_root=SPECTRAL_ROOT):
    """Return one camera's settings as the shutter uses them, or say which one is wrong."""
    _names(value, EXPOSURE | SAMPLING | SHUTTER | {'camera'}, 'photo settings')
    if isinstance(value.get('camera'), dict):
        _names(value['camera'], CAMERA, 'camera')
    value = _decided(value)
    result = {}
    if value.keys() & EXPOSURE:
        controls = exposure_controls({'transport': 'fixed:3', 'max_bounces': 4, **value})
        result.update({name: controls[name] for name in value.keys() & EXPOSURE})
    if value.get('camera_estimator', 'gpu-caustic') not in ('gpu-caustic', 'native-t5', 'light-bake'):
        raise PhotoError('camera_estimator must be gpu-caustic, native-t5 or light-bake')
    if 'light_bake' in value:
        from examples.meowdoku.house_light_bake import check
        check(value['light_bake'])
    for name in ('camera_visible', 'progressive_still', 'direct_lighting_mis'):
        if type(value.get(name, False)) is not bool:
            raise PhotoError(f'{name} must be a boolean')
    if 'emitter_sampling' in value:
        _names(value['emitter_sampling'], {'ray_budget', 'seed'}, 'emitter_sampling')
        for name, low, high in (('ray_budget', 128, 65536), ('seed', 0, 2147483647)):
            number = value['emitter_sampling'].get(name, low)
            if type(number) is not int:
                raise PhotoError(f'emitter_sampling.{name} must be a whole number')
            _number(number, low, high, f'emitter_sampling.{name}')
    if 'camera' in value:
        result['camera'] = _camera(value['camera'], Path(spectral_root))
    result.update({name: value[name] for name in value.keys() & (SAMPLING | SHUTTER)})
    try:
        if 'gpu_rows_per_dispatch' in value:
            from camera_designer.studio_dispatch_guard import manual_rows
            manual_rows(value['gpu_rows_per_dispatch'])
        if 'caustic_photons' in value:
            from camera_designer.studio_caustic_photons import settings
            settings(value, default_on=True)
        if 'exposure_convergence' in value:
            from camera_designer.studio_exposure_loops import settings
            settings(value, streamed=False)
        if 'exposure_pixel_interest' in value:
            from camera_designer.studio_sensor_interest import settings
            settings(value)
        if value.keys() & {'samples_per_output_pixel', 'oversampling', 'tiled'}:
            from camera_designer.marble_tiles import tile_plan
            tile_plan({'transport': 'fixed:3', **value})
    except (ValueError, TypeError) as error:
        raise PhotoError(str(error)) from None
    return result


def panel_settings(lines):
    """The photo rack's control units, as the firing head's packet gives them: ``photo_setting <name> <json>`` a line,
    a dotted name reaching into an object or a list. Returns the shutter's settings and the retouch card's."""
    result = {}
    for line in lines:
        _, name, text = line.split(' ', 2)
        value = json.loads(text)
        if value is None:
            continue
        *path, last = name.split('.')
        place = result
        for key in path:
            place = place.setdefault(key, {})
        place[last] = value
    if film := result.get('film_response'):
        # The film's six numbers go together: one that is not set is the Studio's own.
        own = exposure_controls({'transport': 'fixed:3', 'max_bounces': 4})['film_response']
        result['film_response'] = {'version': 1, **{
            key: [film.get(key, {}).get(str(k), value) for k, value in enumerate(own[key])]
            for key in ('centers_nm', 'sigmas_oct')}}
    retouch = result.pop('retouch', {})
    return result, retouch


def with_panel(settings, panel, spectral_root=SPECTRAL_ROOT):
    """The camera's settings with what its control units say over them, checked together."""
    if not panel:
        return settings
    merged = {**settings, **panel}
    for name in settings.keys() & panel.keys():
        if isinstance(settings[name], dict) and isinstance(panel[name], dict):
            merged[name] = {**settings[name], **panel[name]}
    return check_photo_settings(merged, spectral_root)


def photo_settings(package, owner, spectral_root=SPECTRAL_ROOT):
    """The firing camera's settings, or none when the file does not name it."""
    path = Path(os.environ.get('NODUS_HOUSE_PHOTO_SETTINGS') or Path(package) / 'photo-settings.json')
    if not path.is_file():
        return {}
    cameras = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(cameras, dict):
        raise PhotoError('Photo settings must be keyed by camera identity')
    return {} if cameras.get(owner) is None else check_photo_settings(cameras[owner], spectral_root)
