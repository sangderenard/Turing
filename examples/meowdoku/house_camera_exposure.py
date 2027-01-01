"""Expose the as-built Bright Studio from one camera in a house package."""

import argparse
import io
import json
import math
import os
from pathlib import Path
import shlex
import shutil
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


def nearest_focus(package):
    """The nearest focus stop of the shutter's lens, from the package's optics table."""
    _, shape, *rows = (package / 'camera-optics.txt').read_text(encoding='utf-8').splitlines()
    counts = tuple(map(int, shape.split()))
    return min(float(rows[np.ravel_multi_index((0, k, 0, counts[3] // 2), counts)].split()[1]) for k in range(counts[1]))


def screen_light(picture, corner=None, across=None, down=None, triangles=None, cells=None):
    """A screen that is on, as the light it is: faces, the materials they have, and which has which.

    `picture` (rows, columns, 3) is the light each cell gives off. A flat screen's first cell is at `corner`, and the picture goes
    `across` and `down` from there; it is seen from the side `down` x `across` points to. A bent one brings its own `triangles`,
    and the cell (row, column) each of them shows."""
    picture = np.asarray(picture, np.float32)
    rows, columns = picture.shape[:2]
    # Equal colours share a material: 48 steps a channel, so that a picture does not bring one for each of its cells. The steps
    # are even to the eye (cube root of light): even steps of light leave the dark colours of a picture three or four to choose from.
    light = picture.reshape(-1, 3) if triangles is None else picture[tuple(np.asarray(cells, int).T)]
    top = max(float(light.max()), 1e-9)
    steps, shown = np.unique(np.round(np.cbrt(np.maximum(light, 0) / top) * 47).astype(int), axis=0, return_inverse=True)
    shown = shown.ravel()
    if triangles is None:
        corner, across, down = (np.asarray(v, np.float64) for v in (corner, across, down))
        # What is of one colour along a row is one face.
        of = shown.reshape(rows, columns)
        starts = np.ones((rows, columns), bool)
        starts[:, 1:] = of[:, 1:] != of[:, :-1]
        row, left = np.nonzero(starts)
        right = np.append(left[1:], columns)
        right[right == 0] = columns

        def at(i, k):
            return corner + (k / columns)[:, None] * across + ((row + i) / rows)[:, None] * down

        triangles = np.stack([np.stack([at(0, left), at(1, left), at(1, right)], 1),
                              np.stack([at(0, left), at(1, right), at(0, right)], 1)], 1).reshape(-1, 3, 3)
        shown = np.repeat(of[row, left], 2)
    material = np.zeros((len(steps), 16), np.float32)
    material[:, 3] = material[:, 7] = 1.
    material[:, 6] = 1.5
    material[:, 8:11] = (steps / 47) ** 3 * top
    return np.asarray(triangles, np.float32), material, shown


def capture_geometry(package, owner, subject=None, full_lamps=False, *, live_order=None, lamp_levels=None,
                     named_sources=None, source_groups=None, archived_frame=None, ownership_package=None,
                     part_offsets=None, all_house=False, lasers=None, media=None, screens=(),
                     seen_from=None):
    """`all_house` takes the whole package: a level need then have no Bright Studio in it, and is lit by what shines in it and by
    the sky. `screens` are the pictures that are on (`screen_light`). `seen_from` (eye, angle) leaves out the parts that are
    smaller than that angle from there: a level has tens of thousands of chip legs and screws that no pixel of the photo can show. `lasers` receives {material: (group, named source)} of the lasers that shine in this scene, whose beams it then
    holds; `media`
    receives the scene's bodies of a named glass, as the light bake's volume_bodies."""
    if archived_frame is not None:
        if subject is not None or package != archived_frame.package:
            raise ValueError('An archived frame uses the retained package and instance poses')
    vertices = np.memmap(package / 'geometry.f32', dtype='<f4', mode='r').reshape(-1, 6)
    pbr = np.fromfile(package / 'pbr.f32', dtype='<f4').reshape(-1, 16)
    low = high = None
    placements = []
    beams = []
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
                placements.append([fields.split(), None, None])
            elif kind == 'emitter_surface':
                placements[-1][1] = shlex.split(fields)
            elif kind == 'photo_medium':
                placements[-1][2], = shlex.split(fields)
            elif kind == 'photo_laser':
                beams.append(shlex.split(fields))
            elif kind == 'photo_subject':
                record = shlex.split(fields)
                if record[0] == owner:
                    camera_instances.update(instance_runs(record))
                if record[0] == subject and record[2] == 'front' and float(record[3]) == 0.:
                    subject_fields = record
    studio = low is not None and bool(lamps)
    if not placements or not (studio or all_house):
        raise ValueError('The package has no authored Bright Studio')
    # photo_room is the clearance for placing stands, not the scene bounds.
    # Keep the authored room geometry outside that rectangle, including its paper sweep.
    room = owner.split('/', 1)[0]
    groups = [shlex.split(line)[0] for line in
              (package / 'blueprint-geometry-groups.txt').read_text(encoding='utf-8').splitlines()]
    rooms = package / 'blueprint-geometry-rooms.txt'
    if studio and not rooms.is_file() and archived_frame is not None and ownership_package is not None:
        for index_name in ('blueprint-geometry-groups.txt', 'blueprint-geometry-group-members.f64'):
            if (ownership_package / index_name).read_bytes() != (package / index_name).read_bytes():
                raise ValueError('The room ownership index does not match the archived scene')
        rooms = ownership_package / rooms.name
    owned_groups = {group for group, location in
                    (shlex.split(line) for line in
                     rooms.read_text(encoding='utf-8').splitlines())
                    if location == room} if studio else set(groups)
    members = np.fromfile(package / 'blueprint-geometry-group-members.f64', dtype='<f8')
    if not owned_groups or len(members) != len(placements) or not np.isin(members, np.arange(len(groups))).all():
        raise ValueError('The camera room is missing its packaged geometry ownership')
    room_geometry = np.isin(members, [i for i, group in enumerate(groups) if group in owned_groups])
    subject_runs = set()
    aim = None
    posed_subject = []
    if live_order is not None:
        subject_runs = {i for first, count in live_order['parts'] for i in range(first, first + count)}
        if subject_runs and max(subject_runs) >= len(placements):
            raise ValueError('The live photo subject does not belong to this package')
        if lamp_levels is None:
            raise ValueError('The shutter did not carry the Studio light levels')
    if lamp_levels is not None:
        if set(lamp_levels) != set(lamps):
            raise ValueError('The shutter did not carry the Studio light levels')
        for group, (profile, _) in lamps.items():
            if profile != lamp_levels[group][0]:
                raise ValueError(f'{group}: the resolved lamp profile changed')
        lamps = lamp_levels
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
    for index, (fields, source, medium) in enumerate(placements):
        # The analytical camera already supplies the entrance pupil. Its own
        # drawable glass and barrel would otherwise intercept its film rays.
        if index in camera_instances:
            continue
        first, count, material = map(int, fields[:3])
        records = vertices[first:first + count]
        if archived_frame is not None:
            records = archived_frame.mesh_updates.get(first, records)
            count = len(records)
        if count == 0:
            continue
        translation = np.asarray(fields[8:11], np.float32)
        axes = np.asarray(fields[11:20], np.float32).reshape(3, 3)
        triangles = (records[:, :3] @ axes + translation).reshape(-1, 3, 3)
        pose = live_order['stands'].get(int(fields[3])) if live_order is not None else None
        if pose is None and archived_frame is not None:
            pose = archived_frame.poses[int(fields[3])]
            if not pose[:3, :3].any():
                continue
        if pose is not None:
            triangles = triangles @ pose[:3, :3] + pose[3, :3]
        if part_offsets and index in part_offsets:
            triangles += part_offsets[index]
        if seen_from is not None:
            least, most = triangles.min(axis=(0, 1)), triangles.max(axis=(0, 1))
            away = np.linalg.norm(np.clip(seen_from[0], least, most) - seen_from[0])
            if np.linalg.norm(most - least) < seen_from[1] * away:
                continue
        if index in subject_runs:
            if live_order is None:
                triangles += offset
            else:
                place = live_order['subject']
                staged = triangles @ place[:3, :3] + place[3, :3]
                posed_subject.append(staged.reshape(-1, 3))
                batches.append(staged)
                ids.append(np.full(len(staged), material, np.int32))
        if not all_house and not room_geometry[index] and (index not in subject_runs or live_order is not None):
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
                if named_sources is not None:
                    from camera_designer.studio_named_emitters import KEYS, named_emitter
                    if profile in KEYS:
                        definition, _ = named_emitter(profile)
                        named_sources.append(dict(material=material_copies[key], profile=profile,
                                                  revision=definition['revision'], gain=gain, filter=None))
                        if source_groups is not None:
                            source_groups[material_copies[key]] = group
            material = material_copies[key]
        if medium is not None and media is not None and len(triangles) == count // 3:
            media.append(dict(part=f'part-{index}', start=sum(map(len, batches)), count=len(triangles),
                              medium={'glass': medium}))
        batches.append(triangles)
        ids.append(np.full(len(triangles), material, np.int32))
    if lasers is not None:
        from camera_designer.studio_named_emitters import named_emitter
        for group, laser_room, profile, gain, *numbers in beams:
            if not all_house and laser_room != room:
                continue
            face, direction, diameter = np.asarray(numbers[:3], float), np.asarray(numbers[3:6], float), float(numbers[6])
            definition, _ = named_emitter(profile)
            material = len(material_rows)
            row = np.zeros(16, np.float32)
            row[:3] = definition['preview_chromaticity']
            row[3] = row[7] = 1.
            row[8:11] = row[:3] * float(gain)
            material_rows.append(row)
            lasers[material] = group, dict(material=material, profile=profile, revision=definition['revision'],
                                           gain=float(gain), filter=None)
            # The beam leaves the declared circle of the laser's face, just clear of it.
            side = np.cross(direction, np.eye(3)[np.argmin(np.abs(direction))])
            side /= np.linalg.norm(side)
            turn = np.arange(33) * 2 * np.pi / 32
            rim = (face + direction * 1e-5 + .5 * diameter * (np.cos(turn)[:, None] * side
                                                              + np.sin(turn)[:, None] * np.cross(direction, side)))
            batches.append(np.stack([np.broadcast_to(face + direction * 1e-5, (32, 3)), rim[:-1], rim[1:]],
                                    1).astype(np.float32))
            ids.append(np.full(32, material, np.int32))
    if not batches:
        raise ValueError('No house geometry overlaps the camera scene')
    if not material_copies and not all_house:
        raise ValueError('No Bright Studio lamp surfaces overlap the bay')
    for screen in screens:
        lit, light, shown = screen_light(**screen)
        batches.append(lit)
        ids.append((shown + len(material_rows)).astype(np.int32))
        material_rows += list(light)
    triangles = np.concatenate(batches)
    ids = np.concatenate(ids)
    positions = triangles.reshape(-1, 3)
    bounds = (positions.min(axis=0), positions.max(axis=0))
    if posed_subject:
        placed = np.concatenate(posed_subject)
        aim = (placed.min(axis=0) + placed.max(axis=0)) / 2
    return triangles, ids, np.asarray(material_rows), bounds, len(material_copies), aim


def native_scene(triangles, ids, material_rows, bounds):
    """The native tracer's scene, and its wavelengths, for captured geometry."""
    from camera_designer.scene_builder import append_saved_studio_mesh_to_gpu_scene
    from camera_designer.spectral_sensor_basis import FIXED3_WAVELENGTHS_NM

    wavelengths = np.asarray(FIXED3_WAVELENGTHS_NM) / 1000
    empty = (np.empty((0, 16), np.float32), np.empty((0, 16), np.float32),
             np.empty((0, 12), np.float32), np.empty((0, 3, 3), np.float32),
             np.empty((0, 8), np.float32), {}, bounds, np.empty((0, 12), np.float32))
    scene = append_saved_studio_mesh_to_gpu_scene(
        empty, triangles, ids, material_rows, scale_m=1., center_m=(0., 0., 0.),
        wavelengths_um=wavelengths, spectral_emission_rgb=True)
    return scene, wavelengths


def scene_from_package(package, owner, subject=None, full_lamps=False):
    triangles, ids, material_rows, bounds, emitters, aim = capture_geometry(
        package, owner, subject, full_lamps=full_lamps)
    return *native_scene(triangles, ids, material_rows, bounds), emitters, aim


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


def _shoe_flash(camera, triangles, ids, pbr):
    from engine_mesh import build_engine_mesh, material_table, merge_engine_meshes
    from flash_parts import camera_flash
    from studio_room_parts import studio_camera_head

    unit = camera_flash(power_stops=-4.)
    body = studio_camera_head(shoe_flash=unit)
    graph = body.build_graph()
    pupil = next(node for node in graph['nodes'] if node['identity'] == 'studio-camera.front_glass')
    graph['nodes'] = [node for node in graph['nodes'] if node['identity'].startswith('camera-flash')]
    graph['edges'] = [edge for edge in graph['edges']
                      if edge['a'].startswith('camera-flash') and edge['b'].startswith('camera-flash')]
    mesh = merge_engine_meshes(list(build_engine_mesh(graph)))
    flash_triangles = mesh.tri_vertices()
    start, end = mesh.part_ranges[mesh.part_names.index('node_camera-flash_window')]
    window = flash_triangles[start:end]
    front = np.isclose(window[:, :, 2], window[:, :, 2].min()).all(axis=1)
    if not np.any(front):
        raise ValueError('The hot-shoe flash has no forward emitting face')
    materials = material_table()['pbr']
    material = len(pbr) + len(materials)
    aperture = materials[mesh.material_ids[start]].copy()
    aperture[5] = 0.
    aperture[8:11] = 0.
    flash_ids = mesh.material_ids + len(pbr)
    flash_ids[start:end][front] = material
    eye = np.asarray(camera['eye_m'])
    forward = np.asarray(camera['target_m']) - eye
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0., 1., 0.])
    right /= np.linalg.norm(right)
    basis = np.array([right, np.cross(right, forward), -forward])
    flash_triangles = (flash_triangles - pupil['reference_position']) @ basis + eye
    return (np.concatenate((triangles, flash_triangles)), np.concatenate((ids, flash_ids)),
            np.concatenate((pbr, materials, aperture[None, :])),
            material)


def _sky_boundary(elevation, azimuth):
    """Integrate House Rayleigh, aerosol and ozone terms for outgoing camera rays."""
    import sympy
    from atmosphere import INPUTS, equations, radiance

    law = sympy.lambdify(sympy.symbols(INPUTS, real=True), [e.rhs for e in equations()], 'math', cse=True)
    elevation, azimuth = np.radians([elevation, azimuth])
    sun_y = math.sin(elevation)
    azimuth_cosines = np.cos(np.linspace(0., math.pi, 129))
    altitudes = np.linspace(0., 1., 97) ** 2 * math.pi / 2.
    sky = np.empty((len(altitudes), len(azimuth_cosines), 3), np.float32)
    for j, altitude in enumerate(altitudes):
        view_y = math.sin(altitude)
        nu = view_y * sun_y + math.cos(altitude) * math.cos(elevation) * azimuth_cosines
        for i, cosine in enumerate(np.clip(nu, -1., 1.)):
            sky[j, i] = radiance(law, view_y, sun_y, float(cosine))
    return np.maximum(sky, 0.), np.array([math.sin(azimuth), 0., math.cos(azimuth)], np.float32)


def _studio_render(camera, triangles, ids, pbr, seconds, output, *, named_sources=(), filament_frames=(),
                   sweeps_per_second=60, camera_visible=False, flash_material=None, flash_interval=None,
                   sky_boundary=None, estimator='gpu-caustic', emitter_budget=32768, settings=None, passes=None, frames=None,
                   direct_lighting_mis=False):
    """Expose through the photo's Spectral worker. `passes` ends each frame at a sample count instead of at `seconds`;
    `frames` receives every camera pose's picture."""
    from camera_designer.marble_preview_worker import run

    camera = {key: value.tolist() if isinstance(value, np.ndarray) else value for key, value in camera.items()}
    if estimator == 'native-t5':
        camera.setdefault('optical_mode', 'analytical')
        if camera['optical_mode'] != 'analytical' or sky_boundary is not None:
            raise ValueError('The native House exposure requires analytical optics without a sky boundary')
    config = dict(camera=camera, camera_visible=camera_visible, transport='fixed:3',
                  surface_transport='studio-pbr-mixture-v1', camera_estimator=estimator,
                  max_bounces=4,
                  gpu_rows_per_dispatch=min(64, max(1, 16384 // int(camera['resolution']))),
                  fixtures=dict(pbr=pbr.ravel().tolist()),
                  emitter_sampling=dict(version=1, seed=42, ray_budget=emitter_budget, refresh_each_sweep=False))
    if direct_lighting_mis:
        config['direct_lighting_mis'] = True
    if named_sources:
        config['fixtures']['emitter_profiles'] = dict(version=1, records=named_sources)
    if filament_frames:
        config['fixtures']['emissive_material_ids'] = sorted(
            set(np.unique(ids[np.any(pbr[ids, 8:11] > 0, axis=1)]).tolist())
            | {source['material'] for source in named_sources}
            | ({flash_material} if flash_material is not None else set()))
        states = []
        for start, end, sources in filament_frames:
            surface = config['fixtures']['pbr']
            if flash_interval is not None and flash_interval[0] <= start < flash_interval[1]:
                material_rows = pbr.copy()
                material_rows[flash_material, 8:11] = flash_interval[2]
                surface = material_rows.ravel().tolist()
            states.append(dict(t0=start, t1=end, pbr=surface, emitter_profiles=dict(version=1, records=sources)))
        config['exposure_state_frames'] = states
        config['exposure_substeps'] = max(math.ceil(seconds * sweeps_per_second), len(filament_frames) * 4)
    if settings:
        # photo-settings.json: the shutter has already taken the camera, the time and the shutter's own switches from it.
        config['emitter_sampling'].update(settings.get('emitter_sampling', {}))
        config.update({name: value for name, value in settings.items()
                       if name not in ('camera', 'exposure_seconds', 'emitter_sampling', 'camera_estimator',
                                       'camera_visible', 'progressive_still')})
    with TemporaryDirectory() as path:
        scratch = Path(path)
        config_path, payload = scratch / 'camera.json', scratch / 'subject.npz'
        config_path.write_text(json.dumps(config), encoding='utf-8')
        sky = {} if sky_boundary is None else dict(zip(('sky_radiance', 'sky_azimuth'), sky_boundary))
        np.savez(payload, vertices=np.empty((0, 3, 3), np.float32),
                 material_ids=np.empty(0, np.int32), pbr=np.empty((0, 16), np.float32),
                 fixture_vertices=np.asarray(triangles, np.float32), fixture_material_ids=np.asarray(ids, np.int32),
                 **sky)
        status = run(payload, config_path, scratch / 'exposure', seconds=seconds, packaged_house=True,
                     **({} if passes is None else dict(max_epochs=passes)))
        if frames is not None:
            from PIL import Image
            for frame in status['frames']:
                with Image.open(scratch / 'exposure' / frame['image']) as image:
                    frames.append(image.convert('RGB'))
        if estimator == 'native-t5':
            slices = status.get('native_t5_slices')
            if not slices or any(item.get('sensor_roots') != 0 and
                                 (not item.get('overflow') or any(item['overflow'].values())) for item in slices):
                raise RuntimeError('Native T5 exposure lacks a clean overflow receipt')
        if not status.get('image'):
            raise RuntimeError(f'Studio {estimator} exposure returned no photo: {status.get("state")}')
        output.write_bytes((scratch / 'exposure' / status['image']).read_bytes())
        if status.get('hdr'):
            hdr = scratch / 'exposure' / status['hdr']
            output.with_suffix(hdr.suffix).write_bytes(hdr.read_bytes())
    return status


def _autofocus(package, camera, triangles, ids, pbr, bounds, vertical_fov, aspect, height, named_sources):
    from PIL import Image
    from examples.meowdoku.house_autofocus import FOCUS_PASSES, PREVIEW, focus_photo

    # The search is the Studio's, for its analytical lens.
    lens = {name: value for name, value in camera.items()
            if name not in ('optical_mode', 'prescription') and not name.startswith('compound_')}
    side = lens['resolution'] = 256
    # The worker takes a sequence of cameras near its origin, so the test frames see the scene from the eye.
    eye = np.asarray(lens['eye_m'], np.float64)
    lens.update(eye_m=[0., 0., 0.], target_m=(np.asarray(lens['target_m']) - eye).tolist())
    lens = {'aperture_blades': 0, 'aperture_rotation_radians': 0., **lens}
    near = np.asarray(triangles, np.float64) - eye
    width, tall = (max(3, round(PREVIEW * length / max(1., aspect))) for length in (aspect, 1.))

    x, y = side * (1 - width / PREVIEW) / 2, side * (1 - tall / PREVIEW) / 2

    def expose(distances):
        images = []
        with TemporaryDirectory() as temp:
            for first in range(0, len(distances), 32):
                poses = [{**lens, 'focus_distance_m': focus} for focus in distances[first:first + 32]]
                _studio_render(poses[0], near, ids, pbr, 3600., Path(temp) / 'focus.png', named_sources=named_sources,
                               settings=dict(camera_poses=poses, animation=False), passes=FOCUS_PASSES, frames=images)
        return [np.asarray(image.resize((width, tall), Image.Resampling.BOX, box=(x, y, side - x, side - y)), np.float64)
                for image in images]

    return focus_photo({**camera, 'fov_degrees': vertical_fov}, triangles, ids, pbr, bounds, aspect=aspect,
                       height=height, nearest=nearest_focus(package), expose=expose)


def studio_gpu_photo(options):
    board, camera, _ = camera_from_package(options.package, options.camera, options.detents)
    triangles, ids, pbr, _, emitters, aim = capture_geometry(
        options.package, options.camera, options.subject, full_lamps=options.full_lamps)
    if aim is not None:
        camera['target_m'] = aim
    camera['resolution'] = options.resolution
    status = _studio_render(camera, triangles, ids, pbr, options.seconds, options.output)
    return dict(camera=options.camera, board=board, subject=options.subject, triangles=len(triangles),
                emitters=emitters, estimator='marble-studio-gpu', status=status)


def live_studio_photo(packet):
    """Free-running camera card. Consume a shutter and return ticket, shape and RGB."""
    return _live_studio_photo(packet, return_hdr=False)


def live_studio_hdr(packet):
    """Send the completed sensor archive to the rack's HDR retouch card."""
    return _live_studio_photo(packet, return_hdr=True)


def _filament_schedule(timeline, named_sources, source_groups, *, visible_subset=False):
    duration, *lines = timeline.splitlines()
    duration = float(duration)
    if not 0 < duration <= 4.:
        raise ValueError('Invalid firing camera exposure interval')
    slices = []
    for line in lines:
        name, *values = line.split()
        if name == 'slice':
            start = float(values[0])
            if not 0 <= start < duration or (start <= slices[-1][0] if slices else start != 0):
                raise ValueError('Invalid firing camera slice boundary')
            slices.append((start, {}))
        else:
            temperature, gain = map(float, values)
            if not slices or name in slices[-1][1]:
                raise ValueError('Unmatched Fresnel in camera slice')
            slices[-1][1][name] = dict(temperature_k=temperature, gain=gain)
    groups = set(source_groups.values())
    if not slices or any(not groups <= states.keys() or (not visible_subset and states.keys() != groups)
                         for _, states in slices):
        raise ValueError('Incomplete Fresnel state for a camera slice')
    return [
        (start, end, [{**source, **states[source_groups[source['material']]]} for source in named_sources])
        for (start, states), end in zip(slices, [*(start for start, _ in slices[1:]), duration], strict=True)]


def _spectral_sampling_controls(lamp_lines):
    controls = [row for row in lamp_lines if row[0] == 'spectral_sampling']
    if not controls:
        return False, False
    if len(controls) != 1 or len(controls[0]) != 2 or controls[0][1] not in ('0', '1', '2', '3'):
        raise ValueError('Invalid firing camera spectral sampling controls')
    flags = int(controls[0][1])
    return bool(flags & 1), bool(flags & 2)


def _live_studio_photo(packet, *, return_hdr):
    from PIL import Image

    count, head = struct.unpack_from('<II', packet)
    words = np.frombuffer(packet, dtype='<f8', count=count, offset=8)
    ticket, width, height = map(int, words[1:4])
    failure = struct.pack('<QII', ticket, 0, 0)
    if width == height == 0:
        return failure  # The desk can send a staging order without opening the shutter.
    try:
        package = Path(os.environ['NODUS_HOUSE_CAMERA_PACKAGE'])
        owners = [shlex.split(line)[0] for line in (package / 'camera-heads.txt').read_text(encoding='utf-8').splitlines()]
        owner = owners[head]
        board, camera, _ = camera_from_package(package, owner, None)
        parts, stands = map(int, words[37:39])
        first_stand = 39 + 2 * parts
        end = first_stand + 17 * stands
        mode = float(words[-1]) if count == end + 1 else 0.
        floor_shot, player_view = mode == 1., mode in (2., 3., 4.)
        player_preset = {3.: (768, 45.), 4.: (1024, 90.)}.get(mode)
        if words[0] != 1346914640. or not (width > 0 and height > 0) or (
                count != end and not (floor_shot or player_view)):
            raise ValueError('Malformed House shutter order')
        from examples.meowdoku.house_photo_settings import panel_settings, photo_settings, with_panel

        capture = packet[8 + count * 8:].decode('utf-8').splitlines(keepends=True)
        panel, retouch = panel_settings(line for line in capture if line.startswith('photo_setting '))
        capture = ''.join(line for line in capture if not line.startswith('photo_setting '))
        settings = with_panel(photo_settings(package, 'player-camera' if player_preset else owner), panel)
        optics = settings.get('camera', {})
        estimator = settings.get('camera_estimator', os.environ.get('NODUS_HOUSE_SPECTRAL_ESTIMATOR', 'gpu-caustic'))
        resolution_setting = optics.get('resolution', os.environ.get('NODUS_HOUSE_SPECTRAL_RESOLUTION'))
        emitter_budget = 32768
        if estimator == 'native-t5':
            budget_setting = settings.get('emitter_sampling', {}).get(
                'ray_budget', os.environ.get('NODUS_HOUSE_SPECTRAL_EMITTER_BUDGET'))
            if not resolution_setting or not budget_setting or player_preset:
                raise ValueError('Native House exposure needs explicit sensor and emitter budgets and no player preset')
            resolution = int(resolution_setting)
            emitter_budget = int(budget_setting)
            if not 1 <= resolution <= 4096:
                raise ValueError('Unsupported native Spectral sensor resolution')
            if not 128 <= emitter_budget <= 65536:
                raise ValueError('Unsupported native Spectral emitter budget')
        elif estimator in ('gpu-caustic', 'light-bake'):
            resolution = (player_preset[0] if player_preset and 'resolution' not in optics
                          else int('512' if resolution_setting is None else resolution_setting))
            if resolution not in (128, 256, 512, 768, 1024, 2048, 4096):
                raise ValueError('Unsupported Spectral sensor resolution')
        else:
            raise ValueError(f'Unsupported House Spectral estimator: {estimator}')
        order = dict(parts=words[39:first_stand].astype(int).reshape(-1, 2), subject=words[21:37].reshape(4, 4),
                     stands={int(row[0]): row[1:].reshape(4, 4) for row in words[first_stand:end].reshape(-1, 17)})
        timed_capture, _, archive_text = capture.partition('archive_slices\n')
        lamp_text, _, timeline = timed_capture.partition('fresnel_slices ')
        lamp_lines = [shlex.split(line) for line in lamp_text.splitlines() if line.strip()]
        direct_lighting_mis, manifold_nee = _spectral_sampling_controls(lamp_lines)
        if manifold_nee:
            raise ValueError('This House geometry export has no authored manifold boundary ownership')
        shoe = next((float(row[1]) for row in lamp_lines if row[0] == 'shoe_sync'), None)
        levels = {group: (profile, float(level)) for group, profile, level in
                  (row for row in lamp_lines if row[0] not in ('shoe_sync', 'spectral_sampling'))}
        if floor_shot:
            group = 'photo_studio/underlight/modifier'
            levels[group] = (levels[group][0], 0.)
        named_sources = []
        source_groups = {}
        lasers, media = {}, []
        eye, direction = words[4:7], words[7:10]
        dusk = os.environ.get('NODUS_HOUSE_PLAYER_DUSK') if player_view else None
        if estimator == 'light-bake' and dusk:
            raise ValueError('The light bake has no sky boundary')
        triangles, ids, pbr, bounds, emitters, _ = capture_geometry(
            package, owner, live_order=order, lamp_levels=levels,
            named_sources=named_sources, source_groups=source_groups,
            all_house=player_view, **(dict(lasers=lasers, media=media) if estimator == 'light-bake' else {}))
        sky_boundary = None
        if dusk:
            elevation, azimuth = map(float, dusk.split(','))
            if not (-6. <= elevation < 0. and 0. <= azimuth < 360.):
                raise ValueError('Dusk requires civil twilight elevation and a compass azimuth')
            sky_boundary = _sky_boundary(elevation, azimuth)
        filament_frames = (
            _filament_schedule(timeline, named_sources, source_groups, visible_subset=player_view)
            if timeline else []
        )
        aspect = width / height
        field = math.tan(math.radians(float(words[13])) / 2) * max(1., aspect)
        camera.update(eye_m=eye, target_m=eye + direction,
                      fov_degrees=math.degrees(2 * math.atan(field)), resolution=resolution,
                      white_balance=os.environ.get('NODUS_HOUSE_SPECTRAL_WHITE_BALANCE', 'as_shot'))
        camera.update(optics)
        crop_w = min(resolution, max(1, round(resolution * aspect)))
        crop_h = min(resolution, max(1, round(resolution / aspect)))
        machine_seconds = filament_frames[-1][1] if filament_frames else None
        optical_seconds = settings.get('exposure_seconds', os.environ.get('NODUS_HOUSE_SPECTRAL_OPTICAL_SECONDS'))
        if machine_seconds is None:
            if optical_seconds is not None and 'exposure_seconds' not in settings:
                raise ValueError('Optical slice exposure requires the machine-timed shutter')
            seconds = float(settings.get('exposure_seconds', os.environ.get('NODUS_HOUSE_SPECTRAL_SECONDS', '30')))
        else:
            seconds = float(optical_seconds) if optical_seconds is not None else machine_seconds
        if player_preset and 'exposure_seconds' not in settings:
            seconds = player_preset[1]
        if not 0 < seconds <= 3600:
            raise ValueError('Spectral exposure must be in (0, 3600] seconds')
        optical_frames = filament_frames
        if machine_seconds is not None and seconds != machine_seconds:
            optical_frames = [(start * seconds / machine_seconds, end * seconds / machine_seconds, sources)
                              for start, end, sources in filament_frames]
            # Close the final slice on the requested optical shutter boundary.
            start, _, sources = optical_frames[-1]
            optical_frames[-1] = (start, seconds, sources)
        held_slice = None
        steady_player_still = player_preset is not None and len(filament_frames) == 1 and not archive_text and shoe is None
        progressive_still = settings.get(
            'progressive_still', os.environ.get('NODUS_HOUSE_SPECTRAL_PROGRESSIVE_STILL') == '1')
        # A light bake holds its scene still: one filament state, the flash as its mean over the shutter.
        progressive_still = progressive_still or estimator == 'light-bake'
        if filament_frames and (steady_player_still or progressive_still):
            # This is the same held-slice exposure used for consecutive stills.
            # The firing camera supplies both the scene and the filament state.
            start, end, named_sources = filament_frames[0]
            held_slice = [start, end]
            optical_frames = []
        autofocus = None
        if 'focus_distance_m' not in optics and estimator != 'light-bake':  # its view is a pinhole's
            autofocus = _autofocus(package, camera, triangles, ids, pbr, bounds, float(words[13]), aspect, crop_h,
                                   filament_frames[0][2] if filament_frames else named_sources)
            if autofocus['focus_distance_m'] is not None:
                camera['focus_distance_m'] = autofocus['focus_distance_m']
        flash = flash_material = flash_interval = None
        if shoe is not None:
            from flash_pack_law import ready_pulse

            if machine_seconds is None or not 0 <= shoe < machine_seconds:
                raise ValueError('Shoe sync lies outside the firing shutter')
            triangles, ids, pbr, flash_material = _shoe_flash(camera, triangles, ids, pbr)
            pulse = ready_pulse(-4.)
            pulse_end = shoe + len(pulse) * .0001
            if pulse_end >= machine_seconds:
                raise ValueError('The shutter closes during the shoe flash')
            ratio = seconds / machine_seconds
            # The spectral gain is referenced to the Studio's 650 W key at gain 16.
            gain = float(np.mean(pulse) / (650. / 16.))
            frames = optical_frames or [(0., seconds, named_sources)]
            optical_frames = []
            start_flash, end_flash = shoe * ratio, pulse_end * ratio
            for start, finish, sources in frames:
                points = sorted({start, finish, *(t for t in (start_flash, end_flash) if start < t < finish)})
                for left, right in zip(points, points[1:]):
                    optical_frames.append((left, right, sources))
            flash_interval = (start_flash, end_flash, gain)
            flash = dict(contact='ISO 518 X sync', start_s=shoe, end_s=pulse_end,
                         optical_energy_j=sum(pulse) * .0001, spectrum='neutral flash approximation',
                         power_stops=-4.)
            if held_slice is not None:
                # Linear transport through a held scene can integrate the pulse before
                # tracing. The packet still carries its shutter-relative timing and energy.
                average_gain = gain * (pulse_end - shoe) / machine_seconds
                pbr[flash_material, 8:11] = average_gain
                optical_frames = []
                flash_interval = None
                flash.update(integration='held-scene pulse energy', average_gain=average_gain)
        if os.environ.get('NODUS_HOUSE_PHOTO_TRACE'):
            print(f'[spectral shutter] rendering ticket {ticket} at {resolution}, floor={floor_shot}, shoe={shoe}', flush=True)
        with TemporaryDirectory() as temp:
            output = Path(temp) / 'spectral.png'
            if estimator == 'light-bake':
                from examples.meowdoku.house_light_bake import RETOUCH, expose

                status = expose(camera, triangles, ids, pbr, seconds, output, settings=settings.get('light_bake', {}),
                                named_sources=named_sources, source_groups=source_groups, lasers=lasers, bodies=media,
                                max_bounces=settings.get('max_bounces', 8),
                                ray_budget=settings.get('emitter_sampling', {}).get('ray_budget', 4096))
                retouch = {**RETOUCH, **retouch}
            else:
                status = _studio_render(camera, triangles, ids, pbr, seconds, output, named_sources=named_sources,
                                        filament_frames=optical_frames,
                                        camera_visible=settings.get(
                                            'camera_visible', os.environ.get('NODUS_HOUSE_CAMERA_HOUSING') == '1'),
                                        flash_material=flash_material, flash_interval=flash_interval,
                                        sky_boundary=sky_boundary, estimator=estimator, emitter_budget=emitter_budget,
                                        settings=settings, direct_lighting_mis=direct_lighting_mis)
            if status.get('state') != 'complete' or not status.get('sensor_sites'):
                raise RuntimeError(f'Spectral exposure did not finish: {status.get("state")}')
            metadata = dict(ticket=ticket, camera=owner, board=board,
                            estimator='marble-studio-gpu' if estimator == 'gpu-caustic' else estimator,
                            triangles=len(triangles), emitters=emitters, width=crop_w, height=crop_h,
                            lamps={name: dict(profile=profile, emission_gain=gain)
                                   for name, (profile, gain) in levels.items()},
                            named_emitters=named_sources,
                            status=status)
            metadata.update(floor_shot=floor_shot, shoe_flash=flash, photo_settings=settings, retouch_settings=retouch,
                            autofocus=autofocus)
            if direct_lighting_mis:
                metadata['spectral_sampling'] = {'direct_lighting_mis': True}
            if player_view:
                metadata['player_shutter_pose'] = dict(eye_m=eye.tolist(), direction=direction.tolist(),
                                                       vertical_fov_degrees=float(words[13]), aspect=aspect)
            if player_preset:
                metadata['card'] = 'player-camera'
                metadata['player_preset'] = 'detail' if mode == 4. else 'standard'
            if dusk:
                metadata['sky'] = dict(source='House atmosphere law', transport='spectral ray boundary',
                                       elevation_deg=elevation, azimuth_deg=azimuth)
            if filament_frames:
                metadata['fresnel_slices'] = filament_frames
                metadata['machine_shutter_seconds'] = machine_seconds
                metadata['optical_exposure_seconds'] = seconds
                metadata['optical_slice_intervals'] = [(start, end) for start, end, _ in optical_frames]
                if held_slice is not None:
                    metadata['held_machine_slice'] = held_slice
            if archive_text:
                archived_slices = []
                for line in archive_text.splitlines():
                    start, stream, sequence, tick, *pose = line.split()
                    values = list(map(float, pose))
                    if len(values) != 6 or not all(map(math.isfinite, values)):
                        raise ValueError('Invalid archived shutter pose')
                    archived_slices.append(dict(machine_start=float(start), source_stream=int(stream),
                                                sequence=int(sequence), tick=int(tick), eye_m=values[:3],
                                                direction=values[3:]))
                metadata['archived_slices'] = archived_slices
                metadata['archived_photo_order'] = {
                    'parts': order['parts'].tolist(), 'subject': order['subject'].tolist(),
                    'stands': {str(key): pose.tolist() for key, pose in order['stands'].items()},
                    'optics': {name: camera[name] for name in ('fov_degrees', 'focus_distance_m',
                                                              'focal_length_m', 'aperture_radius_m', 'white_balance')},
                    'aspect': aspect,
                }
            hdr = output.with_suffix('.npz')
            if return_hdr:
                record = json.dumps(metadata).encode('utf-8')
                return struct.pack('<QIII', ticket, crop_w, crop_h, len(record)) + record + hdr.read_bytes()
            x, y = (resolution - crop_w) // 2, (resolution - crop_h) // 2
            with Image.open(output) as image:
                result = image.convert('RGB').crop((x, y, x + crop_w, y + crop_h))
                receipt_dir = os.environ.get('NODUS_HOUSE_SPECTRAL_RECEIPTS')
                if receipt_dir:
                    receipt = Path(receipt_dir)
                    receipt.mkdir(parents=True, exist_ok=True)
                    result.save(receipt / f'{ticket}.png')
                    if hdr.exists():
                        shutil.copyfile(hdr, receipt / f'{ticket}.npz')
                    (receipt / f'{ticket}.json').write_text(json.dumps(metadata), encoding='utf-8')
                return struct.pack('<QII', ticket, crop_w, crop_h) + result.tobytes()
    except Exception as error:
        print(f'[spectral shutter] ticket {ticket}: {error}', file=sys.stderr, flush=True)
        return failure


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
