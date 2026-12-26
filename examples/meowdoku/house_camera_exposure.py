"""Expose the as-built Bright Studio from one camera in a house package."""

import argparse
import io
import json
import math
import os
from pathlib import Path
import shlex
import struct
import sys
from tempfile import TemporaryDirectory

import numpy as np


def camera_from_package(package, owner, detents):
    for line in (package / 'camera-heads.txt').read_text(encoding='utf-8').splitlines():
        name, board, *pose = shlex.split(line)
        if name == owner:
            break
    else:
        raise ValueError(f'No placed camera named {owner}')
    eye, forward = np.asarray(pose, np.float64).reshape(2, 3)
    header, shape, *rows = (package / 'camera-optics.txt').read_text(encoding='utf-8').splitlines()
    counts = tuple(map(int, shape.split()))
    if header != 'studio-camera-optics-v1' or len(rows) != math.prod(counts):
        raise ValueError('Invalid house camera optics table')
    if detents is None:
        # The placed head's starting detents in rack_camera.
        detents = (0, counts[1] // 2, 0, counts[3] // 2)
    row = np.ravel_multi_index(detents, counts)
    focal, focus, _, gate_w, gate_h, image_distance, pupil, irradiance = map(float, rows[row].split())
    field = math.degrees(2 * math.atan(min(gate_w, gate_h) / (2 * image_distance)))
    return board, dict(eye_m=eye, target_m=eye + focus * forward,
                       fov_degrees=field, focal_length_m=focal / 1000,
                       focus_distance_m=focus,
                       aperture_radius_m=pupil), irradiance


def capture_geometry(package, owner, subject=None, full_lamps=False):
    vertices = np.memmap(package / 'geometry.f32', dtype='<f4', mode='r').reshape(-1, 6)
    pbr = np.fromfile(package / 'pbr.f32', dtype='<f4').reshape(-1, 16)
    low = high = None
    placements = []
    lamps = {}
    subject_fields = None
    camera_instances = set()

    def instance_runs(record):
        count = int(record[15])
        runs = np.asarray(record[16:16 + 2 * count], int).reshape(-1, 2)
        return {index for first, size in runs for index in range(first, first + size)}

    with (package / 'studio-property.sdl.txt').open(encoding='utf-8') as property_file:
        for line in property_file:
            kind, _, fields = line.partition(' ')
            if kind == 'photo_room':
                floor, ceiling, left, right, back, front, stage_x, stage_z, table_height, *_ = map(float, fields.split())
                low = np.asarray([left, floor, back], np.float32)
                high = np.asarray([right, ceiling, front], np.float32)
            elif kind == 'studio_lamp':
                group, profile, full, level = shlex.split(fields)
                lamps[group] = (profile, float(full) * (1. if full_lamps else float(level)))
            elif kind == 'instance':
                placements.append([fields.split(), None])
            elif kind == 'emitter_surface':
                placements[-1][1] = shlex.split(fields)
            elif kind == 'photo_subject':
                record = shlex.split(fields)
                if record[0] == owner:
                    camera_instances.update(instance_runs(record))
                if record[0] == subject and record[2] == 'front' and float(record[3]) == 0.:
                    subject_fields = record
    if low is None or not placements or not lamps:
        raise ValueError('The package has no authored Bright Studio')
    # photo_room is the clearance for placing stands, not the scene bounds.
    # Keep the authored room geometry outside that rectangle, including its paper sweep.
    room = owner.split('/', 1)[0]
    groups = [shlex.split(line)[0] for line in
              (package / 'blueprint-geometry-groups.txt').read_text(encoding='utf-8').splitlines()]
    owned_groups = {group for group, location in
                    (shlex.split(line) for line in
                     (package / 'blueprint-geometry-rooms.txt').read_text(encoding='utf-8').splitlines())
                    if location == room}
    members = np.fromfile(package / 'blueprint-geometry-group-members.f64', dtype='<f8')
    if not owned_groups or len(members) != len(placements) or not np.isin(members, np.arange(len(groups))).all():
        raise ValueError('The camera room is missing its packaged geometry ownership')
    room_geometry = np.isin(members, [i for i, group in enumerate(groups) if group in owned_groups])
    subject_runs = set()
    aim = None
    if subject is not None:
        if subject_fields is None:
            raise ValueError(f'No front-facing studio subject named {subject}')
        bottom = np.asarray(subject_fields[9:12], np.float32)
        top = np.asarray(subject_fields[12:15], np.float32)
        subject_runs = instance_runs(subject_fields)
        center = (bottom + top) / 2
        offset = np.asarray([stage_x, floor + table_height + center[1] - bottom[1], stage_z]) - center
        aim = center + offset

    batches, ids, material_rows = [], [], list(pbr)
    material_copies = {}
    for index, (fields, source) in enumerate(placements):
        # The analytical camera already supplies the entrance pupil. Its own
        # drawable glass and barrel would otherwise intercept its film rays.
        if index in camera_instances:
            continue
        first, count, material = map(int, fields[:3])
        if count == 0:
            continue
        translation = np.asarray(fields[8:11], np.float32)
        axes = np.asarray(fields[11:20], np.float32).reshape(3, 3)
        triangles = (vertices[first:first + count, :3] @ axes + translation).reshape(-1, 3, 3)
        if index in subject_runs:
            triangles += offset
        if not room_geometry[index] and index not in subject_runs:
            # Keep complete faces from other groups only if they overlap the bay.
            intersects = ((triangles.min(axis=1) <= high) & (triangles.max(axis=1) >= low)).all(axis=1)
            triangles = triangles[intersects]
            if not len(triangles):
                continue
        if source is not None and source[1] in lamps:
            profile, group = source
            expected_profile, gain = lamps[group]
            if profile != expected_profile:
                raise ValueError(f'{group}: the surface and lamp profiles disagree')
            key = (material, group)
            if key not in material_copies:
                material_copies[key] = len(material_rows)
                emission = pbr[material].copy()
                # The house package already carries the Studio PBR light color.
                # Its lamp's authored dimmer multiplies that emission at the surface.
                emission[8:11] *= gain
                material_rows.append(emission)
            material = material_copies[key]
        batches.append(triangles)
        ids.append(np.full(len(triangles), material, np.int32))
    if not material_copies:
        raise ValueError('No Bright Studio lamp surfaces overlap the bay')
    triangles = np.concatenate(batches)
    ids = np.concatenate(ids)
    positions = triangles.reshape(-1, 3)
    bounds = (positions.min(axis=0), positions.max(axis=0))
    return triangles, ids, np.asarray(material_rows), bounds, len(material_copies), aim


def scene_from_package(package, owner, subject=None, full_lamps=False):
    from camera_designer.scene_builder import append_saved_studio_mesh_to_gpu_scene
    from camera_designer.spectral_sensor_basis import FIXED3_WAVELENGTHS_NM

    wavelengths = np.asarray(FIXED3_WAVELENGTHS_NM) / 1000
    triangles, ids, material_rows, bounds, emitters, aim = capture_geometry(
        package, owner, subject, full_lamps=full_lamps)
    empty = (np.empty((0, 16), np.float32), np.empty((0, 16), np.float32),
             np.empty((0, 12), np.float32), np.empty((0, 3, 3), np.float32),
             np.empty((0, 8), np.float32), {}, bounds, np.empty((0, 12), np.float32))
    scene = append_saved_studio_mesh_to_gpu_scene(
        empty, triangles, ids, material_rows, scale_m=1., center_m=(0., 0., 0.),
        wavelengths_um=wavelengths, spectral_emission_rgb=True)
    return scene, wavelengths, emitters, aim


def _prepare(package, owner, detents, subject=None, full_lamps=False):
    from camera_designer.studio_native_emitters import native_emissive_sources

    board, camera, irradiance = camera_from_package(package, owner, detents)
    scene, wavelengths, emitters, aim = scene_from_package(package, owner, subject, full_lamps=full_lamps)
    if aim is not None:
        camera['target_m'] = aim
    roots = native_emissive_sources(scene, wavelengths)
    return (scene, wavelengths, None, roots), dict(camera=camera, film_response=None,
        max_bounces=2, exposure_weight=irradiance, seed=42), dict(
        camera=owner, board=board, triangles=len(scene[3]), emitters=emitters, subject=subject)


def _photo(product, receipt):
    from PIL import Image
    from camera_designer.marble_color_profile import render_linear_srgb, sensor_to_linear_srgb

    image, native_receipt = product
    lit_pixels = int(np.count_nonzero(image.max(axis=-1)))
    if not lit_pixels:
        raise RuntimeError('The camera returned an empty exposure')
    linear, _ = sensor_to_linear_srgb(image)
    display, white = render_linear_srgb(linear)
    png = io.BytesIO()
    Image.fromarray(display).save(png, format='PNG')
    return dict(receipt, lit_pixels=lit_pixels, normalization_white=white, **native_receipt), png.getvalue()


# A Python row loads this module separately for each row instance. The row
# owns one camera's exposure until it reaches T5 or receives cancel.
_active = None
_owner = None


def _camera_tick(command):
    global _active, _owner
    action = command['action']
    ticket = command['ticket']
    result = dict(ticket=ticket)
    png = b''
    if action == 'capture' and _active is None:
        from camera_designer.studio_t5_scene import begin_native_t5_sensor

        package = Path(os.environ['NODUS_HOUSE_CAMERA_PACKAGE'])
        owner = command['camera']
        if _owner is not None and _owner != owner:
            return dict(result, state='refused', camera=_owner), png
        args, settings, receipt = _prepare(package, owner, command.get('detents'),
                                           command.get('subject'), full_lamps=command.get('full_lamps', False))
        exposure = begin_native_t5_sensor(*args, sensor_resolution=command['resolution'], **settings)
        eligible, _ = next(exposure)
        _owner = owner
        _active = (ticket, receipt, exposure, eligible, command.get('retain_sensor', False))
        result.update(receipt, state='tracing', eligible=eligible)
    elif _active is None or _active[0] != ticket:
        result.update(state='refused')
    elif action == 'cancel':
        try:
            _active[2].close()
        finally:
            _active = None
        result.update(state='canceled')
    elif action == 'tick':
        _, receipt, exposure, eligible, retain_sensor = _active
        stage = command['stage']
        if stage not in eligible:
            result.update(state='refused', eligible=eligible)
        else:
            try:
                eligible, work = exposure.send(stage)
            except StopIteration as finished:
                _active = None
                result, png = _photo(finished.value, dict(receipt, ticket=ticket, state='ready'))
                if retain_sensor:
                    sensor = np.asarray(finished.value[0], dtype='<f4')
                    result.update(png_bytes=len(png), sensor_shape=sensor.shape)
                    png += sensor.tobytes()
            except Exception:
                _active = None
                exposure.close()
                raise
            else:
                _active = (ticket, receipt, exposure, eligible, retain_sensor)
                result.update(state='tracing', stage=stage, work=work, eligible=eligible)
    else:
        result.update(state='refused')
    return result, png


def camera_tick(packet):
    """NODUSPYROW 2: U8 command -> length-prefixed JSON receipt and optional PNG."""
    ticket = None
    try:
        command = json.loads(packet)
        if not isinstance(command, dict):
            raise ValueError('Expected a camera command object')
        ticket = command.get('ticket')
        result, png = _camera_tick(command)
    except (KeyError, ValueError, OSError, RuntimeError) as error:
        result, png = dict(ticket=ticket, state='fault', detail=str(error)), b''
    receipt_bytes = json.dumps(result).encode('utf-8')
    return struct.pack('<I', len(receipt_bytes)) + receipt_bytes + png


def studio_gpu_photo(options):
    from camera_designer.marble_preview_worker import run

    board, camera, _ = camera_from_package(options.package, options.camera, options.detents)
    triangles, ids, pbr, _, emitters, aim = capture_geometry(
        options.package, options.camera, options.subject, full_lamps=options.full_lamps)
    if aim is not None:
        camera['target_m'] = aim
    camera = {key: value.tolist() if isinstance(value, np.ndarray) else value for key, value in camera.items()}
    camera['resolution'] = options.resolution
    config = dict(camera=camera, camera_visible=False, transport='fixed:3',
                  surface_transport='studio-pbr-mixture-v1', camera_estimator='gpu-caustic',
                  triangle_budget=max(300000, len(triangles) + 1024), max_bounces=4,
                  fixtures=dict(vertices=triangles.ravel().tolist(), material_ids=ids.tolist(),
                                pbr=pbr.ravel().tolist()),
                  emitter_sampling=dict(version=1, seed=42, ray_budget=32768, refresh_each_sweep=False))
    with TemporaryDirectory() as path:
        scratch = Path(path)
        config_path, payload = scratch / 'camera.json', scratch / 'subject.npz'
        config_path.write_text(json.dumps(config), encoding='utf-8')
        np.savez(payload, vertices=np.empty((0, 3, 3), np.float32),
                 material_ids=np.empty(0, np.int32), pbr=np.empty((0, 16), np.float32))
        status = run(payload, config_path, scratch / 'exposure', seconds=options.seconds)
        if not status.get('image'):
            raise RuntimeError(f'Studio GPU exposure returned no photo: {status.get("state")}')
        options.output.write_bytes((scratch / 'exposure' / status['image']).read_bytes())
        if status.get('hdr'):
            hdr = scratch / 'exposure' / status['hdr']
            options.output.with_suffix(hdr.suffix).write_bytes(hdr.read_bytes())
    return dict(camera=options.camera, board=board, subject=options.subject, triangles=len(triangles),
                emitters=emitters, estimator='marble-studio-gpu', status=status)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('package', type=Path)
    parser.add_argument('camera', help='placed owner identity from camera-heads.txt')
    parser.add_argument('output', type=Path, help='output PNG')
    parser.add_argument('--spectral', required=True, type=Path)
    parser.add_argument('--native-module-dir', type=Path)
    parser.add_argument('--detents', type=int, nargs=4)
    parser.add_argument('--subject', help='front-facing photo_subject to place on the stage')
    parser.add_argument('--resolution', type=int, default=64)
    parser.add_argument('--studio-gpu', action='store_true', help='use the Marble Studio GPU photo worker')
    parser.add_argument('--seconds', type=float, default=20., help='duration of the Studio GPU exposure')
    parser.add_argument('--full-lamps', action='store_true', help='use the Bright Studio’s full lamp levels')
    options = parser.parse_args()
    sys.path.insert(0, str(options.spectral.resolve()))
    if options.native_module_dir is not None:
        sys.path.insert(0, str(options.native_module_dir.resolve()))
    if options.studio_gpu:
        print(json.dumps(studio_gpu_photo(options)))
        return
    from camera_designer.studio_t5_scene import render_native_t5_sensor

    args, settings, receipt = _prepare(options.package, options.camera, options.detents,
                                       options.subject, full_lamps=options.full_lamps)
    product = render_native_t5_sensor(*args, sensor_resolution=options.resolution, **settings)
    receipt, png = _photo(product, receipt)
    options.output.write_bytes(png)
    print(json.dumps(receipt))


if __name__ == '__main__':
    main()
