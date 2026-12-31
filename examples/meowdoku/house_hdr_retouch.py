"""Completed Marble Studio HDR retouch on the House compute rack."""

import io
import json
import os
from pathlib import Path
import struct
import sys

import numpy as np
from PIL import Image

from examples.meowdoku.house_camera_media import save_mode, store_exposure
from examples.meowdoku.house_hdr_linear_denoise import reconstruct_exposure
from examples.meowdoku.marble_photo import _display_metadata, _retonemap_linear, retouch_settings


def retouch_photo(packet):
    """Receive the camera's completed HDR handoff and return RGB for its ticket."""
    header_size = struct.calcsize('<QII')
    ticket, width, height = struct.unpack_from('<QII', packet)
    if width == 0 and height == 0:
        return packet[:header_size]
    try:
        metadata_size, = struct.unpack_from('<I', packet, header_size)
        metadata_start = header_size + struct.calcsize('<I')
        hdr_start = metadata_start + metadata_size
        receipt = json.loads(packet[metadata_start:hdr_start])
        hdr = memoryview(packet)[hdr_start:]
        settings_path = os.environ.get('NODUS_HOUSE_SPECTRAL_RETOUCH')
        package = os.environ.get('NODUS_HOUSE_CAMERA_PACKAGE')
        if not settings_path and package:
            bundled = Path(package) / 'retouch.json'
            if bundled.is_file():
                settings_path = bundled
        settings = json.loads(Path(settings_path).read_text(encoding='utf-8')) if settings_path else {}
        settings = {name: value for name, value in settings.items() if value is not None}  # null: the card's own
        settings.update(receipt.get('retouch_settings', {}))  # the firing camera's control units
        params = retouch_settings(settings)
        use_denoise = settings.get('linear_denoise', True)
        if type(use_denoise) is not bool:
            raise ValueError('linear_denoise must be a boolean')
        with np.load(io.BytesIO(hdr), allow_pickle=False) as exposure:
            linear = exposure['linear_srgb_exposure']
            if 'color_profile_json' not in exposure:
                raise ValueError('Completed exposure has no color profile')
            if use_denoise and 'linear_denoise_version' in exposure:
                result = reconstruct_exposure(exposure, json.loads(exposure['color_profile_json'].item()))
                if result is not None:
                    linear, receipt['linear_denoise'] = result
        if linear.ndim != 3 or linear.shape[2] != 3 or width > linear.shape[1] or height > linear.shape[0]:
            raise ValueError('Completed exposure does not cover the requested frame')
        pixels = _retonemap_linear(linear, params, colorimetric=True)
        x, y = (pixels.shape[1] - width) // 2, (pixels.shape[0] - height) // 2
        crop = pixels[y:y+height, x:x+width]
        card = os.environ.get('NODUS_HOUSE_CAMERA_CARD')
        destination = os.environ.get('NODUS_HOUSE_SPECTRAL_RECEIPTS')
        if card or destination:
            receipt['retouch_params'] = params
            receipt['retouch_display_transform'] = _display_metadata(linear, params)
        if card:
            # The receipt identifies the head that actually opened the shutter.
            card_address = receipt.get('card', receipt['camera'])
            head = Path(card_address)
            if head.is_absolute() or '..' in head.parts or head.drive:
                raise ValueError('Invalid camera card address')
            mode = save_mode(package, card_address, default='both')
            png = io.BytesIO()
            if mode != 'raw':
                Image.fromarray(crop).save(png, format='PNG')
            store_exposure(Path(card) / head, int(os.environ['NODUS_HOUSE_CAMERA_CARD_BYTES']),
                           receipt, hdr=hdr, png=png.getvalue(), mode=mode)
        elif destination:
            folder = Path(destination)
            folder.mkdir(parents=True, exist_ok=True)
            (folder / f'{ticket}.npz').write_bytes(hdr)
            Image.fromarray(crop).save(folder / f'{ticket}.png')
            (folder / f'{ticket}.json').write_text(json.dumps(receipt), encoding='utf-8')
        return packet[:header_size] + crop.tobytes()
    except Exception as error:
        print(f'[rack HDR retouch] ticket {ticket}: {error}', file=sys.stderr, flush=True)
        return struct.pack('<QII', ticket, 0, 0)
