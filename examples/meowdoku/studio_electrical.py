"""Resolve a Studio exposure tick through the placed MachineSim electrical graph."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import sys

MAX_REQUEST_BYTES = 16_384


class ElectricalError(ValueError):
    pass


def electrical_response(body: bytes) -> bytes:
    if len(body) > MAX_REQUEST_BYTES:
        raise ElectricalError("Studio electrical request is too large")
    value = json.loads(body, parse_constant=lambda _: (_ for _ in ()).throw(ElectricalError("Nonfinite number")))
    if not isinstance(value, dict) or value.get("version") != 1 or not isinstance(value.get("parts"), list):
        raise ElectricalError("Expected a versioned Studio electrical scene")
    items = value["parts"]
    if len(items) > 6:
        raise ElectricalError("The programmer accepts a supply and at most four lasers")
    root = Path(os.environ.get("ENGINE_TOY_ROOT") or Path(__file__).resolve().parents[3] / "engine_toy").resolve()
    if not (root / "studio_parts.py").is_file():
        raise ElectricalError("MachineSim light-table parts are unavailable")
    if str(root) not in sys.path:
        sys.path.append(str(root))
    from light_table_parts import LIGHT_TABLE_PARTS, stage_programmer
    from studio_parts import VARIANTS
    from light_table_scene import Placement, programmed_state_at_tick

    builders = {**LIGHT_TABLE_PARTS, **VARIANTS}
    placements = []
    channels = {}
    pots = {}
    seen = set()
    public_ids = {}
    for item in items:
        if not isinstance(item, dict):
            raise ElectricalError("Malformed electrical placement")
        name, key = item.get("id"), item.get("part")
        if not isinstance(name, str) or not name or len(name) > 40 or name in seen or key not in builders:
            raise ElectricalError("Unknown or duplicate electrical placement")
        seen.add(name)
        at, rotation = item.get("at_m"), item.get("rotation")
        if not isinstance(at, list) or len(at) != 3 or not all(isinstance(v, (int, float)) and math.isfinite(v) and abs(v) <= 100 for v in at):
            raise ElectricalError("Invalid Machine placement position")
        if not isinstance(rotation, list) or len(rotation) != 3 or any(not isinstance(row, list) or len(row) != 3 or any(not isinstance(v, (int, float)) or not math.isfinite(v) for v in row) for row in rotation):
            raise ElectricalError("Invalid Machine placement rotation")
        if key == "bench-supply":
            if any(p.name == "supply" for p in placements):
                raise ElectricalError("Only one bench supply may feed the programmer")
            name = "supply"
        elif key == "laser-module" or key.startswith("laser-module/"):
            channel = len(channels)
            if channel >= 4:
                raise ElectricalError("The programmer has four laser outputs")
            level = item.get("level")
            if not isinstance(level, (int, float)) or not math.isfinite(level) or not 0 <= level <= 1:
                raise ElectricalError("Laser supply pot must be between zero and one")
            internal = f"laser-{channel}"
            public_ids[internal] = name
            name = internal
            channels[channel] = name
            pots[channel] = float(level)
        else:
            raise ElectricalError("Only the supply and lasers belong in the electrical solve")
        placements.append(Placement(name, builders[key](), tuple(at), tuple(tuple(row) for row in rotation)))
    if not channels:
        return b'{"version":1,"gains":{},"currents_a":{}}'
    if not any(p.name == "supply" for p in placements):
        return json.dumps({"version": 1, "gains": {public_ids[name]: 0.0 for name in channels.values()},
                           "currents_a": {public_ids[name]: 0.0 for name in channels.values()}, "unpowered": True}).encode()
    at = value.get("programmer_at_m")
    if not isinstance(at, list) or len(at) != 3 or not all(isinstance(v, (int, float)) and math.isfinite(v) and abs(v) <= 100 for v in at):
        raise ElectricalError("Invalid stage programmer position")
    placements.append(Placement("programmer", stage_programmer(len(channels)), tuple(at)))
    try:
        _, currents, gains = programmed_state_at_tick(placements, channels, pots)
    except ValueError as error:
        raise ElectricalError(str(error)) from error
    return json.dumps({"version": 1, "gains": {public_ids[channels[k]]: v for k, v in gains.items()},
                       "currents_a": {public_ids[channels[k]]: v for k, v in currents.items()}}).encode()
