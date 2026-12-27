"""Folder-backed removable media for a House camera."""

import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from uuid import uuid4

from examples.meowdoku.deploy.file_lock import acquire_lock, release_lock


SAVE_MODES = ('raw', 'processed', 'both')


def save_mode(package, owner, *, default):
    """Read the firing camera's software setting from its package."""
    if package is None:
        return default
    settings = Path(package) / 'camera-media.json'
    if not settings.is_file():
        return default
    configured = json.loads(settings.read_text(encoding='utf-8'))
    if not isinstance(configured, dict):
        raise ValueError('Camera media settings must be keyed by camera identity')
    mode = configured.get(owner, default)
    if mode not in SAVE_MODES:
        raise ValueError(f'{owner}: choose raw, processed or both for camera storage')
    return mode


def store_exposure(card, capacity_bytes, capture, *, hdr, png, mode='both'):
    """Commit one whole capture, or refuse it without replacing older captures."""
    files = {}
    if mode in ('raw', 'both'):
        files['exposure.npz'] = hdr
    if mode in ('processed', 'both'):
        files['image.png'] = png
    return store_capture(card, capacity_bytes, {**capture, 'save_mode': mode}, files)


def store_capture(card, capacity_bytes, capture, files):
    """Reserve and publish all of a still or clip's bytes or staged files together."""
    if capacity_bytes <= 0:
        raise ValueError('Camera card capacity must be positive')
    if not files:
        raise ValueError('The capture has no card files')
    card = Path(card)
    card.mkdir(parents=True, exist_ok=True)
    lock = acquire_lock(card / '.card.lock')
    if lock is None:
        raise OSError('Camera card is busy')
    try:
        used = sum(path.stat().st_size for path in card.rglob('*') if path.is_file())
        name = f"capture-{capture['ticket']}-{uuid4().hex}"
        receipt = json.dumps({**capture, 'camera_card': {
            'capacity_bytes': capacity_bytes, 'used_before_bytes': used,
        }}).encode('utf-8')
        if 'receipt.json' in files or any(Path(name).name != name or name in ('', '.', '..') for name in files):
            raise ValueError('Invalid camera media filename')
        sizes = {name: data.stat().st_size if isinstance(data, Path) else len(data)
                 for name, data in files.items()}
        needed = sum(sizes.values()) + len(receipt)
        if used + needed > capacity_bytes:
            raise OSError(f'Camera card full: {max(0, capacity_bytes - used)} bytes free, {needed} needed')
        with TemporaryDirectory(prefix='.pending-', dir=card) as staging:
            bundle = Path(staging) / name
            bundle.mkdir()
            for filename, data in files.items():
                target = bundle / filename
                if isinstance(data, Path):
                    copyfile(data, target)
                    if target.stat().st_size != sizes[filename]:
                        raise OSError(f'Camera capture changed while copying {filename}')
                else:
                    target.write_bytes(data)
            (bundle / 'receipt.json').write_bytes(receipt)
            bundle.rename(card / name)
        return card / name
    finally:
        release_lock(lock)
