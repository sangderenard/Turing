"""The spectral camera's view of a frame exported by Nodus archive replay."""

import argparse
from contextlib import nullcontext
from dataclasses import dataclass
import json
from pathlib import Path
import re
import shlex
import struct
import subprocess
from tempfile import TemporaryDirectory

import numpy as np


@dataclass(frozen=True)
class ArchivedFrame:
    package: Path
    reference: tuple
    take_frame: tuple
    eye: np.ndarray
    direction: np.ndarray
    poses: np.ndarray
    mesh_updates: dict


def assembler_motion_offsets(package, subject, position):
    """Apply the placed assembler's measured hx/hz to its authored gantry parts."""
    gantry = {'beam', 'belt', 'truck_left', 'truck_right'}
    head = {'carriage', 'head', 'tool_pick', 'tool_solder', 'tool_print', 'tool_drill'}
    parts = {}
    placements = []
    with (package / 'studio-property.sdl.txt').open(encoding='utf-8') as records:
        for line in records:
            if line.startswith('instance '):
                placements.append(line.split()[1:])
            elif line.startswith('map_projectile_part ') and subject in line:
                _, index, part, _ = shlex.split(line)
                owner, _, name = part.partition('/assembler.')
                if owner.split('@', 1)[0] == subject and name in gantry | head | {'board'}:
                    parts.setdefault(name, []).append(int(index))
    if not gantry | head | {'board'} <= parts.keys():
        raise ValueError('The retained scene lacks the authored moving assembler parts')

    def placement_center(name):
        instance = placements[parts[name][0]]
        axes = np.asarray(instance[11:20], dtype=np.float64).reshape(3, 3)
        return np.asarray(instance[5:8], dtype=np.float64) @ axes + np.asarray(instance[8:11], dtype=np.float64)

    delta = placement_center('board') - placement_center('head')
    dx, dz = delta[[0, 2]] + np.asarray(position, dtype=np.float64)[:2]
    return {index: (dx if name in head else 0., 0., dz)
            for name in gantry | head for index in parts[name]}


def load_frame(directory, archive):
    identity, reference, frame, eye, direction = (directory / 'frame.txt').read_text().splitlines()
    if not re.fullmatch(r'[a-f0-9]{64}', identity):
        raise ValueError('Invalid retained render package identity')
    stream, sequence, vertices = map(int, reference.split())
    if stream <= 0 or sequence < stream or vertices <= 0:
        raise ValueError('Invalid retained geometry reference')
    package = archive.parent / 'geometry-log' / 'packages' / identity
    if (package / 'geometry.f32').stat().st_size != vertices * 24:
        raise ValueError('Retained geometry has a different vertex layout')
    eye = np.array(eye.split(), dtype=np.float64)
    direction = np.array(direction.split(), dtype=np.float64)
    if eye.shape != (3,) or not np.isfinite(eye).all() or direction.shape != (3,) or not np.isclose(
            direction @ direction, 1., atol=1e-6, rtol=0):
        raise ValueError('Invalid retained camera pose')
    poses = np.fromfile(directory / 'poses.f32', dtype='<f4').reshape(-1, 4, 4)
    if not len(poses) or not np.isfinite(poses).all():
        raise ValueError('Invalid retained instance poses')
    updates = {}
    header = struct.Struct('<IIQ')
    with (directory / 'mesh-ranges.bin').open('rb') as source:
        while record := source.read(header.size):
            first, count, _ = header.unpack(record)
            if first + count > vertices:
                raise ValueError('Retained mesh range exceeds geometry allocation')
            raw = source.read(count * 24)
            if len(raw) != count * 24:
                raise ValueError('Truncated retained mesh range')
            updates[first] = np.frombuffer(raw, dtype='<f4').reshape(-1, 6)
    return ArchivedFrame(package, (stream, sequence), tuple(map(int, frame.split())),
                         eye, direction, poses, updates)


def recorded_moment(log, package, eye, direction, *, before=None):
    """What a level's own recorder holds of its newest moment, or of the last one written by `before` (a packet's number).

    `log` is a geometry-log folder. Each packet says what changed since the one before it (data_dish.h); a keyframe says
    everything, so the moment is the last keyframe and what came after."""
    stream = max(Path(log).glob('geometry-*/packets.index'), key=lambda path: path.stat().st_mtime).parent
    head, change, piece = struct.Struct('<4I3Q2I'), np.dtype([('pose', '<u4'), ('mode', '<u4'), ('matrix', '<f4', 16)]), struct.Struct('<IIQ')
    index = np.fromfile(stream / 'packets.index', dtype='<u8')[2:]
    index = index[:len(index) // 3 * 3].reshape(-1, 3)
    chosen = len(index) - 1 if before is None else int(np.searchsorted(index[:, 0], before, 'right')) - 1
    if chosen < 0:
        raise ValueError('The level has recorded nothing by then')
    poses, updates = None, {}
    with (stream / 'packets.sgd').open('rb') as packets:
        for sequence, offset, _ in index[int(np.searchsorted(index[:, 0], index[chosen, 2])):chosen + 1].tolist():
            packets.seek(offset)
            packet = packets.read(struct.unpack('<Q', packets.read(8))[0])
            magic, _, _, count, number, _, vertices, moved, meshes = head.unpack_from(packet)
            if magic != 0x31444753 or number != sequence:
                raise ValueError('The level\'s recording is not one of its geometry')
            if poses is None:
                poses = np.zeros((count, 4, 4), np.float32)
            at = head.size
            for which, matrix in zip(*(np.frombuffer(packet, change, moved, at)[k] for k in ('pose', 'matrix'))):
                poses[which] = matrix.reshape(4, 4)
            at += moved * change.itemsize
            for _ in range(meshes):
                first, length, _ = piece.unpack_from(packet, at)
                at += piece.size
                updates[first] = np.frombuffer(packet, '<f4', length * 6, at).reshape(-1, 6)
                at += length * 24
    if (Path(package) / 'geometry.f32').stat().st_size != vertices * 24:
        raise ValueError('The recording is of another package')
    return ArchivedFrame(Path(package), (int(index[0, 0]), int(index[chosen, 0])), (0, 0, 0),
                         np.asarray(eye, float), np.asarray(direction, float), poses, updates)


def expose_take(*, exporter, archive, take, first, count, camera_package, owner,
                seconds, resolution, fps, card, capacity_bytes, shutter=None, sweeps_per_second=60,
                progressive_stills=False, motion=None):
    """Render consecutive stills from one retained take and commit the clip to its card."""
    from examples.meowdoku.house_camera_exposure import _studio_render, camera_from_package, capture_geometry
    from examples.meowdoku.house_camera_media import save_mode, store_capture
    from examples.meowdoku.marble_photo import _display_metadata, _retonemap_linear, retouch_settings
    from src.common.tensors.abstraction import AbstractTensor
    from src.common.tensors.compression.containers.avi import MJPEGAVIWriter
    from src.common.tensors.compression.jpeg.frame import encode_jfif

    if first < 0 or not 2 <= count <= 120 or not 0 < fps <= 120:
        raise ValueError('Supply 2–120 consecutive frames and a positive playback rate')
    if not 0 < seconds <= 3600 or resolution not in (128, 256, 512, 768, 1024, 2048, 4096):
        raise ValueError('Invalid exposure duration or spectral sensor resolution')
    if not 10 <= sweeps_per_second <= 60:
        raise ValueError('Choose 10 to 60 sensor sweeps per optical second')
    owner_path = Path(owner)
    if owner_path.is_absolute() or owner_path.drive or '..' in owner_path.parts:
        raise ValueError('Invalid card owner')
    _, optics, _ = camera_from_package(camera_package, owner, None)
    recipe = camera_package / 'retouch.json'
    retouch = retouch_settings(json.loads(recipe.read_text(encoding='utf-8')) if recipe.is_file() else {})
    lamp_levels = None
    order = None
    width = height = resolution
    if shutter:
        lamp_levels = {name: (source['profile'], source['emission_gain']) for name, source in shutter['lamps'].items()}
        if photo_order := shutter.get('archived_photo_order'):
            order = {'parts': photo_order['parts'], 'subject': np.asarray(photo_order['subject']),
                     'stands': {int(key): np.asarray(value) for key, value in photo_order['stands'].items()}}
            optics.update(photo_order['optics'])
            aspect = photo_order['aspect']
            width = min(resolution, max(1, round(resolution * aspect)))
            height = min(resolution, max(1, round(resolution / aspect)))
    records = []
    display = None
    display_sites = None
    mode = save_mode(camera_package, owner, default='processed')
    coded_width, coded_height = (width + 7) // 8 * 8, (height + 7) // 8 * 8
    with TemporaryDirectory() as workspace:
        workspace = Path(workspace)
        clip = workspace / 'clip.avi'
        files = {}
        retained_bytes = 0
        encoder = nullcontext()
        if mode != 'raw':
            files['clip.avi'] = clip
            encoder = MJPEGAVIWriter(clip, width=coded_width, height=coded_height, fps=fps)
        with encoder as writer:
            for ordinal in range(first, first + count):
                with TemporaryDirectory(dir=workspace) as frame_workspace:
                    exported = Path(frame_workspace) / 'source'
                    subprocess.run([str(exporter), str(archive), str(take), str(ordinal), str(exported)], check=True)
                    frame = load_frame(exported, archive)
                staged_motion = motion[ordinal - first] if motion is not None else None
                offsets = (assembler_motion_offsets(frame.package, shutter['motion_subject'], staged_motion['position'])
                           if staged_motion is not None else None)
                named_sources = []
                triangles, ids, pbr, _, _, _ = capture_geometry(
                    frame.package, owner, archived_frame=frame, lamp_levels=lamp_levels,
                    named_sources=named_sources, ownership_package=camera_package, live_order=order,
                    part_offsets=offsets)
                camera = {**optics, 'eye_m': frame.eye,
                          'target_m': frame.eye + optics['focus_distance_m'] * frame.direction,
                          'resolution': resolution, 'white_balance': 'as_shot'}
                png = workspace / f'frame-{ordinal:06d}.png'
                optical_frames = ()
                if shutter and shutter.get('fresnel_slices'):
                    start = shutter['archived_slices'][ordinal]['machine_start']
                    states = next((sources for t0, t1, sources in shutter['fresnel_slices'] if t0 <= start < t1), None)
                    if states is None:
                        raise ValueError('Archive slice has no matching shutter light state')
                    if [s['material'] for s in states] != [s['material'] for s in named_sources]:
                        raise ValueError('The archived light surfaces do not match the shutter')
                    if progressive_stills:
                        named_sources = states
                    else:
                        optical_frames = [(0., seconds, states)]
                status = _studio_render(camera, triangles, ids, pbr, seconds, png, named_sources=named_sources,
                                        filament_frames=optical_frames, sweeps_per_second=sweeps_per_second)
                if status.get('state') != 'complete' or not status.get('sensor_sites'):
                    raise RuntimeError(f'Archived exposure {ordinal} did not complete')
                linear_path = png.with_suffix('.npz')
                record = {'ordinal': ordinal, 'frame_order': frame.take_frame[2],
                          'geometry_reference': frame.reference, 'render_package': frame.package.name,
                          'eye_m': frame.eye.tolist(), 'direction': frame.direction.tolist(),
                          'sensor_sites': status['sensor_sites']}
                if staged_motion is not None:
                    record['fabricator_motion'] = staged_motion
                if writer is not None:
                    with np.load(linear_path, allow_pickle=False) as hdr:
                        linear = hdr['linear_srgb_exposure']
                        if display is None:
                            reference = _display_metadata(linear, retouch)['effective_white']
                            display = {**retouch, 'normalization': 'manual', 'normalization_white': reference}
                            display_sites = status['sensor_sites']
                        if progressive_stills:
                            # The progressive worker stores a running sum. Normalize its display
                            # for variable sample throughput, leaving the raw exposure intact.
                            linear = linear * (display_sites / status['sensor_sites'])
                        pixels = _retonemap_linear(linear, display, colorimetric=True)
                    x, y = (resolution - width) // 2, (resolution - height) // 2
                    pixels = pixels[y:y + height, x:x + width]
                    if (coded_width, coded_height) != (width, height):
                        pixels = np.pad(pixels, ((0, coded_height - height), (0, coded_width - width), (0, 0)))
                    writer.append_frame(encode_jfif(AbstractTensor.get_tensor(pixels)))
                if mode != 'processed':
                    retained_bytes += linear_path.stat().st_size
                    files[linear_path.name] = linear_path
                    record['linear_hdr'] = linear_path.name
                if retained_bytes + (clip.stat().st_size if writer is not None else 0) > capacity_bytes:
                    raise OSError('The capture exceeds the camera card capacity')
                records.append(record)
        return store_capture(Path(card) / owner_path, capacity_bytes, {
            'ticket': take, 'camera': owner, 'frames': records, 'fps': fps,
            'optical_exposure_seconds': seconds, 'width': coded_width, 'height': coded_height,
            'sensor_crop': (width, height), 'save_mode': mode, 'sweeps_per_second': sweeps_per_second,
            'progressive_stills': progressive_stills, 'retouch_display': display,
        }, files)


def expose_shutter(receipt, *, archive, count, first, motion_trace=None, motion_first_tick=None, **settings):
    """Use only the paired samples returned by the actual firing camera."""
    shutter = json.loads(receipt.read_bytes())
    if shutter.get('camera') != settings['owner']:
        raise ValueError('The shutter ticket belongs to another camera')
    archive_states = shutter.get('archived_slices', ())
    slices = []
    if archive_states:
        # A geometry reference remains current until the camera receives a
        # newer one. Filament changes can expose additional stills in that held view.
        starts = sorted({item['machine_start'] for item in archive_states}
                        | {state[0] for state in shutter.get('fresnel_slices', ())})
        cursor = 0
        for start in starts:
            while cursor + 1 < len(archive_states) and archive_states[cursor + 1]['machine_start'] <= start:
                cursor += 1
            slices.append({**archive_states[cursor], 'machine_start': start})
    motion = None
    if motion_trace:
        from bisect import bisect_right

        trace = json.loads(motion_trace.read_bytes())
        samples, dt = trace['samples'], float(trace['dt'])
        if not trace.get('completed') or not samples or not 0 < dt <= 1:
            raise ValueError('The motion trace must come from a completed Fabricator order')
        ticks = [sample['tick'] for sample in samples]
        if any(after <= before for before, after in zip(ticks, ticks[1:])):
            raise ValueError('Fabricator samples must have increasing machine ticks')
        if not shutter.get('archived_photo_order') or not 0 <= first < len(slices):
            raise ValueError('Fabricator replay needs its staged photo order and an archived scene sample')
        shutter['motion_subject'] = trace['subject']
        start = ticks[0] if motion_first_tick is None else motion_first_tick
        end = start + (count - 1) / (dt * settings['fps'])
        if start < ticks[0] or end > ticks[-1]:
            raise ValueError('The requested clip extends beyond the completed job trace')
        motion = [samples[bisect_right(ticks, start + i / (dt * settings['fps'])) - 1] for i in range(count)]
        slices = [slices[first]] * count
        first = 0
    if not 0 <= first < first + count <= len(slices):
        raise ValueError(f'Shutter recorded only {len(slices)} paired archive slices')
    shutter['archived_slices'] = slices
    take = shutter['ticket']
    with TemporaryDirectory(prefix='shutter-take-', dir=archive.parent) as spool:
        spool = Path(spool)
        folder = spool / f'take-{take}'
        folder.mkdir()
        # Use Nodus's existing VCR frame index layouts with the camera's own
        # graph-timed references. The native reader checks every pairing.
        with (folder / 'camera.frames').open('wb') as pose, (folder / 'geometry.frames').open('wb') as geometry:
            pose.write(struct.pack('<4sIQ', b'VCPF', 1, take))
            geometry.write(struct.pack('<4sIQ', b'VCGF', 1, take))
            for ordinal, item in enumerate(slices):
                tick = item['tick']
                pose.write(struct.pack('<QQ6dII', ordinal, tick, *item['eye_m'], *item['direction'], 0, 0))
                geometry.write(struct.pack('<QQQQ', ordinal, tick, item['source_stream'], item['sequence']))
        return expose_take(archive=spool, take=take, first=first, count=count, shutter=shutter, motion=motion, **settings)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('exporter', 'archive', 'camera-package', 'card'):
        parser.add_argument(f'--{name}', required=True, type=Path)
    parser.add_argument('--owner', required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--take', type=int)
    source.add_argument('--shutter-receipt', type=Path)
    for name in ('first', 'count', 'resolution', 'fps', 'capacity-bytes'):
        parser.add_argument(f'--{name}', required=True, type=int)
    parser.add_argument('--seconds', required=True, type=float)
    parser.add_argument('--sweeps-per-second', default=60, type=int)
    parser.add_argument('--progressive-stills', action='store_true')
    parser.add_argument('--motion-trace', type=Path)
    parser.add_argument('--motion-first-tick', type=int)
    options = vars(parser.parse_args())
    receipt = options.pop('shutter_receipt')
    if receipt:
        options.pop('take')
        print(expose_shutter(receipt, **options))
    else:
        if options.pop('motion_trace') or options.pop('motion_first_tick') is not None:
            parser.error('Fabricator motion replay needs --shutter-receipt')
        print(expose_take(**options))


if __name__ == '__main__':
    main()
