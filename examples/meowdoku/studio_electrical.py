"""Resolve a Studio exposure tick through the placed MachineSim electrical graph."""
from __future__ import annotations

import json
import math
import os
from functools import lru_cache
from pathlib import Path
import sys

MAX_REQUEST_BYTES = 16_384


class ElectricalError(ValueError):
    pass


@lru_cache(maxsize=32)
def _compiled_scene(key: str):
    """Reuse the Machine graph and mesh while only its pots change."""
    specs, channel_names, programmer_at, pot_names, pose_active = json.loads(key)
    from light_table_parts import LIGHT_TABLE_PARTS, stage_programmer
    from studio_parts import VARIANTS
    from light_table_scene import Placement, compose_programmed_lasers

    builders = {**LIGHT_TABLE_PARTS, **VARIANTS}
    placements = [Placement(name, builders[part](output_enabled=output_enabled)
                            if part == "bench-supply" else builders[part](), tuple(at),
                            tuple(tuple(row) for row in rotation))
                  for name, part, at, rotation, output_enabled in specs]
    placements.append(Placement("programmer", stage_programmer(len(channel_names)),
                                tuple(programmer_at)))
    channels = {int(channel): name for channel, name in channel_names.items()}
    pots = {int(channel): name for channel, name in pot_names.items()}
    # Each placed Machine's origin is its standing surface. Keep the cable
    # centreline one jacket radius above the lowest supporting desk/table
    # instead of letting free-space sag bury it beneath that surface.
    support_y_m = min([float(at[1]) for _, _, at, _, _ in specs] + [float(programmer_at[1])]) + 0.002
    doc = compose_programmed_lasers(placements, channels, pot_channels=pots,
                                    floor_y_m=support_y_m)
    cable_names = {*([] if pose_active else ["bench-feed"]),
                   *(f"laser-{channel}-lead" for channel in channels),
                   *(f"pot-{channel}-lead" for channel in pots)}
    return doc, _cable_mesh(doc, cable_names)


def _cable_mesh(doc, cable_names):
    from engine_mesh import build_engine_mesh
    from studio_materials import entry as studio_material
    mesh, moving = build_engine_mesh(doc)
    if any(any(name.startswith((f"edge_{member}_", f"node_{member}_"))
               for member in cable_names) for name in moving.part_names):
        raise ElectricalError("Programmer cables unexpectedly entered the moving mesh")
    graph_material = {prefix + row["identity"].replace("/", "_").replace(".", "_"): row["material"]
                      for prefix, rows in (("edge_", doc["edges"]), ("node_", doc["nodes"]))
                      for row in rows}
    vertices, materials = [], []
    triangles = mesh.tri_vertices()
    for name, (start, end) in zip(mesh.part_names, mesh.part_ranges):
        if not any(name.startswith((f"edge_{member}_", f"node_{member}_"))
                   for member in cable_names):
            continue
        material = graph_material.get(name)
        if material is None:
            raise ElectricalError(f"Machine cable mesh {name} has no graph material")
        studio = studio_material(material)["studio"]
        if studio not in ("metal_copper", "black_gloss_paint"):
            raise ElectricalError(f"Machine cable material {material} has no Studio cable row")
        vertices.extend(round(float(v), 8) for v in triangles[start:end].reshape(-1))
        materials.extend([studio] * (end - start))
    if not vertices or len(vertices) != 9 * len(materials):
        raise ElectricalError("Machine cable mesh is empty or incomplete")
    lengths = {name: next(edge["cable_length_m"] for edge in doc["edges"]
                          if edge["identity"] == f"{name}/{name}.run")
               for name in sorted(cable_names)}
    return {"vertices_m": vertices, "materials": materials, "lengths_m": lengths}


def pose_mixer_response(body: bytes) -> bytes:
    """Turn saved programmer knob fractions into wired Machine joint commands."""
    if len(body) > MAX_REQUEST_BYTES:
        raise ElectricalError("Studio pose mixer request is too large")
    value = json.loads(body, parse_constant=lambda _: (_ for _ in ()).throw(ElectricalError("Nonfinite number")))
    if not isinstance(value, dict) or value.get("version") != 1 or not isinstance(value.get("parts"), list):
        raise ElectricalError("Expected a versioned pose mixer scene")
    knobs = value.get("knobs")
    if not isinstance(knobs, dict) or set(knobs) != {"gimbal-yaw", "gimbal-pitch", "post-height"} or any(
            isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or not 0 <= v <= 1
            for v in knobs.values()):
        raise ElectricalError("Pose mixer needs three knob fractions from zero to one")
    root = Path(os.environ.get("ENGINE_TOY_ROOT") or Path(__file__).resolve().parents[3] / "engine_toy").resolve()
    if not (root / "studio_parts.py").is_file():
        raise ElectricalError("MachineSim light-table parts are unavailable")
    if str(root) not in sys.path:
        sys.path.append(str(root))
    from light_table_parts import LIGHT_TABLE_PARTS, stage_programmer
    from studio_parts import VARIANTS
    from light_table_scene import Placement, compose_programmed_poses

    builders = {**LIGHT_TABLE_PARTS, **VARIANTS}
    placements, targets, seen = [], {}, set()
    supply_seen = False
    for item in value["parts"]:
        if not isinstance(item, dict):
            raise ElectricalError("Malformed pose mixer placement")
        name, key, at, rotation = (item.get(field) for field in ("id", "part", "at_m", "rotation"))
        if (not isinstance(name, str) or not name or len(name) > 40 or name in seen or key not in builders
                or not isinstance(at, list) or len(at) != 3 or any(
                    isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or abs(v) > 100
                    for v in at)
                or not isinstance(rotation, list) or len(rotation) != 3 or any(
                    not isinstance(row, list) or len(row) != 3 or any(
                        isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)
                        for v in row) for row in rotation)):
            raise ElectricalError("Invalid pose mixer Machine placement")
        seen.add(name)
        if key == "bench-supply":
            if supply_seen:
                raise ElectricalError("Pose mixer has two supplies")
            supply_seen = True
            output_enabled = item.get("output_enabled", True)
            if type(output_enabled) is not bool:
                raise ElectricalError("Bench output switch must be boolean")
            name = "supply"
        elif key == "gimbal-mount":
            if "gimbal" in targets:
                raise ElectricalError("Pose mixer has two gimbals")
            targets["gimbal"] = name
        elif key == "post-mount" or key.startswith("post-mount/"):
            if "post" in targets:
                raise ElectricalError("Pose mixer has two posts")
            targets["post"] = name
        else:
            raise ElectricalError("Pose mixer only connects the supply, gimbal and post")
        machine = builders[key](output_enabled=output_enabled) if key == "bench-supply" else builders[key]()
        placements.append(Placement(name, machine, tuple(at), tuple(tuple(row) for row in rotation)))
    if not targets:
        raise ElectricalError("Pose mixer needs a connected mount")
    at = value.get("programmer_at_m")
    if not isinstance(at, list) or len(at) != 3 or any(
            isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or abs(v) > 100 for v in at):
        raise ElectricalError("Invalid pose mixer programmer position")
    placements.append(Placement("programmer", stage_programmer(), tuple(at)))
    try:
        doc = compose_programmed_poses(placements, targets, knobs,
                                       floor_y_m=min(p.at_m[1] for p in placements) + .002)
        cables = _cable_mesh(doc, {"bench-feed", *(f"pose-{role}-lead" for role in targets)})
    except ValueError as error:
        raise ElectricalError(str(error)) from error
    return json.dumps({"version": 1, "signals": doc["pose_signals"], "cables": cables}).encode()


def electrical_response(body: bytes) -> bytes:
    if len(body) > MAX_REQUEST_BYTES:
        raise ElectricalError("Studio electrical request is too large")
    value = json.loads(body, parse_constant=lambda _: (_ for _ in ()).throw(ElectricalError("Nonfinite number")))
    if not isinstance(value, dict) or value.get("version") != 1 or not isinstance(value.get("parts"), list):
        raise ElectricalError("Expected a versioned Studio electrical scene")
    items = value["parts"]
    if len(items) > 10:
        raise ElectricalError("The programmer accepts a supply, four lasers and four remote pots")
    root = Path(os.environ.get("ENGINE_TOY_ROOT") or Path(__file__).resolve().parents[3] / "engine_toy").resolve()
    if not (root / "studio_parts.py").is_file():
        raise ElectricalError("MachineSim light-table parts are unavailable")
    if str(root) not in sys.path:
        sys.path.append(str(root))
    from light_table_parts import LIGHT_TABLE_PARTS
    from studio_parts import VARIANTS
    from light_table_scene import programmed_steady_gains

    builders = {**LIGHT_TABLE_PARTS, **VARIANTS}
    specs = []
    channels = {}
    pots = {}
    remote = []
    seen = set()
    public_ids = {}
    supply_seen = False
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
            if supply_seen:
                raise ElectricalError("Only one bench supply may feed the programmer")
            supply_seen = True
            output_enabled = item.get("output_enabled", True)
            if type(output_enabled) is not bool:
                raise ElectricalError("Bench output switch must be boolean")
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
        elif key == "convenience-pot":
            target, level = item.get("pot_for"), item.get("level")
            if target is not None and (not isinstance(target, str) or not target or len(target) > 40):
                raise ElectricalError("Remote pot must name a laser")
            if not isinstance(level, (int, float)) or not math.isfinite(level) or not 0 <= level <= 1:
                raise ElectricalError("Remote pot setting must be between zero and one")
            remote.append((name, target, key, at, rotation, float(level)))
            continue
        else:
            raise ElectricalError("Only the supply and lasers belong in the electrical solve")
        specs.append((name, key, at, rotation, output_enabled if key == "bench-supply" else None))
    if not channels:
        return b'{"version":1,"gains":{},"currents_a":{}}'
    if not supply_seen:
        return json.dumps({"version": 1, "gains": {public_ids[name]: 0.0 for name in channels.values()},
                           "currents_a": {public_ids[name]: 0.0 for name in channels.values()}, "unpowered": True}).encode()
    pot_channels, remote_values = {}, {}
    for name, target, key, position, rotation, level in remote:
        if target is None:
            continue
        channel = next((ch for ch, internal in channels.items() if public_ids[internal] == target), None)
        if channel is None or channel in pot_channels:
            raise ElectricalError(f"Remote pot {name} needs its own enabled laser channel")
        internal = f"remote-pot-{channel}"
        specs.append((internal, key, position, rotation, None))
        pot_channels[channel] = internal
        remote_values[channel] = level
    at = value.get("programmer_at_m")
    if not isinstance(at, list) or len(at) != 3 or not all(isinstance(v, (int, float)) and math.isfinite(v) and abs(v) <= 100 for v in at):
        raise ElectricalError("Invalid stage programmer position")
    try:
        pose_active = value.get("pose_active", False)
        if type(pose_active) is not bool:
            raise ElectricalError("Pose cable presence must be boolean")
        doc, cables = _compiled_scene(json.dumps((specs, channels, at, pot_channels, pose_active)))
        currents, gains = programmed_steady_gains(doc, pots, remote_values)
    except ValueError as error:
        raise ElectricalError(str(error)) from error
    return json.dumps({"version": 1, "gains": {public_ids[channels[k]]: v for k, v in gains.items()},
                       "currents_a": {public_ids[channels[k]]: v for k, v in currents.items()},
                       "cables": cables}).encode()
