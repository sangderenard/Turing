"""The photo rack's native dimmer pack and the three Fresnel filament chips."""

import ctypes
import math
import os
from pathlib import Path
import shlex

import numpy as np


class _Chip:
    def __init__(self, library, entry, fields, lanes):
        self.library = ctypes.CDLL(str(library))
        self.run = getattr(self.library, entry)
        self.run.argtypes = (ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_int32))
        self.run.restype = None
        self.fields = {name: np.full(lanes, value, dtype=np.float64) for name, value in fields.items()}
        addresses = [value.ctypes.data for value in self.fields.values()]
        self.buffers = (ctypes.c_void_p * len(addresses))(*addresses)

    def step(self):
        self.run(self.buffers, None)


def _dimmer():
    root = Path(os.environ["NODUS_HOUSE_DIMMER_PRODUCT"])
    product = root / "dimmer_row.nodus_buffer_abi.txt"
    records = [shlex.split(line) for line in product.read_text(encoding="utf-8").splitlines()]
    names = {record[1]: record[2] for record in records if record[0] == "COLUMN"}
    fields = {names[record[1]]: 0. for record in records if record[0] == "BUFFER"}
    for name, value in {"mode": 1., "curve": 1., "load_ohm": 1e6, "rated_a": 10., "breaker_s": 30.}.items():
        fields[name] = value
    entry, = (record[1] for record in records if record[0] == "ENTRY")
    return _Chip(root / "dimmer_row.dll", entry, fields, 4)


def _filament():
    manifest = Path(os.environ["NODUS_HOUSE_FILAMENT_PRODUCT"])
    records = [line.split() for line in manifest.read_text(encoding="utf-8").splitlines()]
    fields = {record[3]: 0. for record in records if record[0] in ("input", "output")}
    for record in records:
        if record[0] == "value":
            fields[record[1]] = float(record[2])
    library, = (line.removeprefix("dll ") for line in manifest.read_text(encoding="utf-8").splitlines()
                if line.startswith("dll "))
    entry, = (record[1] for record in records if record[0] == "entry")
    return _Chip(Path(library), entry, fields, 1)


class _PhotoPack:
    groups = ("photo_studio/key_left", "photo_studio/key_right", "photo_studio/background")

    def __init__(self):
        self.dimmer = _dimmer()
        self.filaments = [_filament() for _ in self.groups]
        self.law_dt = float(self.filaments[0].fields["dt"][0])
        self.dimmer.fields["load_ohm"][:len(self.groups)] = [
            lamp.fields["lamp_resistance_cold_ohm"][0] for lamp in self.filaments]
        self.previous_tick = None

    def step(self, tick, dt, drives):
        if ((self.previous_tick is not None and tick <= self.previous_tick)
                or not 0. < dt <= 1. or not set(self.groups) <= drives.keys()):
            return b""
        self.previous_tick = tick
        steps = math.ceil(dt / self.law_dt)
        dimmer = self.dimmer.fields
        dimmer["level"][:3] = [drives[group][1] for group in self.groups]
        dimmer["line_v"][:3] = [drives[group][0] for group in self.groups]
        dimmer["dt"][:] = dt / steps
        for _ in range(steps):
            self.dimmer.step()
            dimmer["heat"][:] = dimmer["heat_next"]
            dimmer["tripped"][:] = dimmer["tripped_next"]
            for index, chip in enumerate(self.filaments):
                fields = chip.fields
                volts = dimmer["output_v"][index]
                fields["lamp_voltage_v"][0] = volts
                fields["dt"][0] = dt / steps
                chip.step()
                if fields["lamp_current_a"][0] > 0.:
                    dimmer["load_ohm"][index] = volts / fields["lamp_current_a"][0]
                fields["filament_temperature_k"][0] = fields["filament_temperature_k_next"][0]
        return "".join(
            f"{group} {chip.fields['filament_temperature_k'][0]:.9g} "
            f"{drives[group][2] * chip.fields['light_relative'][0]:.9g}\n"
            for group, chip in zip(self.groups, self.filaments, strict=True)
        ).encode("utf-8")


_pack = None


def drive_fresnels(packet):
    """Advance the lamp laws by the published graph tick and return their optical state."""
    global _pack
    if not packet:
        return b""
    lines = packet.decode("utf-8").splitlines()
    tick, dt = lines[0].split()
    drives = {group: (float(volts), float(level), float(full))
              for group, volts, level, full in (shlex.split(line) for line in lines[1:])}
    if _pack is None:
        _pack = _PhotoPack()
    return _pack.step(int(tick), float(dt), drives)
