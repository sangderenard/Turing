"""Lower a Marble Studio property and its exported assets to the SDL shell."""

from __future__ import annotations

import argparse
import hashlib
import ipaddress
import itertools
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

from src.compiler import studio_phong_shaders


def _glsl(source: str) -> str:
    source = re.sub(r"^precision .*;\n", "", source, flags=re.MULTILINE)
    source = re.sub(r"\b(?:highp|mediump|lowp)\s+", "", source)
    return source.replace("#version 300 es", "#version 430 core", 1)


def _replace(source: str, anchor: str, replacement: str) -> str:
    if source.count(anchor) != 1:
        raise ValueError(f"Studio shader transport changed at {anchor!r}")
    return source.replace(anchor, replacement)


def _outdated_firmware():
    """The Nodus tools still run by rows outside the machine barrier: in the house, outdated, unsupported firmware.
    Every machine row is now a Nodus catalogue row and the shell declares none (shell_has_no_rows.cmake refuses
    one), so no tool runs outside the barrier."""
    return set()


def _machine_faults(health):
    """Each faulted machine's findings, firmware first, and every part of a faulted machine."""
    outdated = _outdated_firmware()
    faults, parts = {}, set()
    for machine in health:
        stale = [source for source in machine["firmware"]
                 if source in outdated or any(tool.endswith(".") and source.startswith(tool) for tool in outdated)]
        findings = [{"part": source, "issue": "Firmware outdated, unsupported"} for source in stale]
        findings += machine["findings"]
        if findings:
            faults[machine["machine"]] = findings
            parts.update(machine["parts"])
    return faults, parts


def _fault_tint(records, base, stride, table):
    """A faulted machine's material record: its colour pulled to red by its own brightness."""
    record = list(records[base:base+stride])
    offset = {"pbr": 0, "phong": 4}.get(table)
    if offset is not None:
        r, g, b = record[offset:offset+3]
        light = .2126*r + .7152*g + .0722*b
        record[offset:offset+3] = [min(1., .4*r + .6*max(light, .35)), .3*g, .3*b]
    return record


def object_address(part: str) -> tuple[str, str, str]:
    """A part's object, its object's class (the maker) and its field in that class, read from the part's own name.

    The house names every part by its nesting, place/object/maker.part (``office/desk_chair/desk-chair.frame``):
    the segment holding the maker's dot ends the object, and what follows the dot is the part. This reads that
    order and adds none. A name with no maker's dot is a part of its parent, whose last segment is its class."""
    segments = part.split("/")
    for k in range(len(segments)-1, -1, -1):
        if "." in segments[k]:
            maker, head = segments[k].split(".", 1)
            return "/".join(segments[:k]), maker, "/".join([head, *segments[k+1:]])
    if len(segments) < 2:
        return "", segments[0], segments[0]
    # A manufactured object's segment carries its unit (``name@make:model:version:L<lot>:B<batch>:SN<serial>``,
    # engine_toy/manufacture.py): the object keeps the whole segment, its class is the name before the unit.
    return "/".join(segments[:-1]), segments[-2].partition("@")[0], segments[-1]


def _class_field_name(name: str) -> str:
    """A class or field name in the native table document's quoted-token format."""
    if not any(ch.isspace() or ch in '"\\' for ch in name):
        return name
    return '"' + name.replace("\\", "\\\\").replace('"', '\\"') + '"'


class ObjectRegister:
    """The house's objects as class tables: one table class per maker, each field a part, its column the instance
    record of that part in every object of the class (-1 where an object has no such part). Classes, fields and
    objects keep the order the house first names them in."""

    def __init__(self):
        self.classes: dict[str, tuple[dict[str, int], dict[str, dict[str, int]]]] = {}

    def place(self, part: str, instance: int) -> None:
        obj, maker, field = object_address(part)
        if not maker.strip() or any(ch in part for ch in "\x00\r\n"):
            raise ValueError(f"Invalid object part identity {part!r}")
        fields, objects = self.classes.setdefault(maker, ({}, {}))
        parts = objects.setdefault(obj, {})
        name, again = field, 1
        while name in parts:  # the same part placed again in one object: its next placement, in order
            again += 1
            name = f"{field}#{again}"
        fields.setdefault(name, len(fields))
        parts[name] = instance

    def table_class(self, maker: str) -> str:
        fields, objects = self.classes[maker]
        return "\n".join(["nodus.table-class.v1", f"class {_class_field_name(maker)}",
                          *(f"field {_class_field_name(name)} int32 {len(objects)}" for name in fields),
                          # what every object may show, and its revision (machines/object_store.h)
                          f"field @texture uint64 {len(objects)}",
                          f"field @texture_revision int64 {len(objects)}"]) + "\n"

    def columns(self, maker: str):
        import numpy as np
        fields, objects = self.classes[maker]
        table = np.full((len(fields), len(objects)), -1, dtype="<i4")
        for column, parts in enumerate(objects.values()):
            for name, instance in parts.items():
                table[fields[name], column] = instance
        return table

    def write(self, out, add, quoted, units=()) -> None:
        folder = out / "objects"
        folder.mkdir(exist_ok=True)
        for index, (maker, (fields, objects)) in enumerate(self.classes.items()):
            (folder / f"{index}.class").write_text(self.table_class(maker), encoding="utf-8", newline="\n")
            self.columns(maker).tofile(folder / f"{index}.i32")
            add("map_object_class", index, quoted(maker), len(objects), len(fields))
            for column, obj in enumerate(objects):
                add("map_object", index, column, quoted(obj))
        # Each manufactured object's unit record (engine_toy/manufacture.py): its identity is the object's path, which
        # carries the unit's own code; the record is the object store's copy of the accounting.
        named = {obj for _, objects in self.classes.values() for obj in objects}
        for unit in units:
            if unit["object"] not in named:
                raise ValueError(f"Unit {unit['serial']} is of {unit['object']!r}, which is no object of the house")
            add("map_unit", quoted(unit["object"]), quoted(unit["make"]), quoted(unit["model"]),
                quoted(unit["version"]), quoted(unit["lot"]), quoted(unit["batch"]), unit["serial"],
                repr(float(unit["made"])), quoted(unit["made_by"]), quoted(unit["order"]))


def _mesh_measure(coordinates, frame, cache, key):
    """A mesh's area (m2) and, when it is closed, its volume (m3; 0 when open), in the world: its vertices (consecutive
    triangles) through its instance's frame. A frame that is a rotation leaves both as they are in the mesh's own
    coordinates, so those are measured once per mesh."""
    import numpy as np
    rotation = bool(np.allclose(frame @ frame.T, np.eye(3), atol=1e-6))
    if rotation and key in cache:
        return cache[key]
    corners = np.asarray(coordinates, dtype=np.float64).reshape(-1, 3, 3)
    world = corners if rotation else corners @ frame
    cross = np.cross(world[:, 1] - world[:, 0], world[:, 2] - world[:, 0])
    area = float(.5 * np.linalg.norm(cross, axis=1).sum())
    # closed: every edge (its two vertices, compared at 0.1 mm) is shared by exactly two triangles
    _, ids = np.unique(np.round(world.reshape(-1, 3) / 1e-4).astype(np.int64), axis=0, return_inverse=True)
    ids = ids.reshape(-1, 3)
    edges = np.concatenate([ids[:, [0, 1]], ids[:, [1, 2]], ids[:, [2, 0]]])
    edges.sort(axis=1)
    _, counts = np.unique(edges, axis=0, return_counts=True)
    closed = len(world) > 3 and bool(np.all(counts == 2))
    volume = abs(float(np.einsum("ij,ij->i", world[:, 0], np.cross(world[:, 1], world[:, 2])).sum()) / 6.) if closed else 0.
    if rotation:
        cache[key] = area, volume
    return area, volume


def _package_material_library(out, data, material_ids, assignments):
    """The material library's two files: every bridge material (its render record, the material under its coat, its
    physics) and every drawn instance's material, triangles, area and volume (house/material_library.h)."""
    import numpy as np
    physics = data.get("material_physics")
    if not physics:
        raise ValueError("The export carries no material physics: the material library has nothing to load")
    names = sorted(physics)
    index = {name: k for k, name in enumerate(names)}
    substrate_of = {}
    for name, profile in physics.items():
        under = name
        if profile["coat"]:
            under = next((n for n in names if physics[n]["substance"] == profile["substance"] and not physics[n]["coat"]),
                         name)
        substrate_of[name] = under
    with (out / "material-library.txt").open("w", encoding="utf-8") as lines:
        for name in names:
            p = physics[name]
            numbers = [*p["numbers"], *(p["coat_numbers"] or [0.] * 16), p["coat_m"],
                       *((p["fluid"] or {}).get("numbers") or [0.] * 10),
                       *((p["granular"] or {}).get("numbers") or [0.] * 11),
                       float(bool(p["coat"])), float(bool(p["fluid"])), float(bool(p["granular"]))]
            if len(numbers) != 57:
                raise ValueError(f"Material {name} has {len(numbers)} physics numbers, not 57")
            # a material the Phong shader does not draw (an optical glass, drawn by the optics) has no render record: -1
            render = material_ids[p["studio"]] if p["studio"] else -1
            lines.write(f"{json.dumps(name)} {render} {index[substrate_of[name]]} {float(p['coat_m'])!r} "
                        f"{len(numbers)} {' '.join(repr(float(v)) for v in numbers)}\n")
    record = np.dtype([("instance", "<u4"), ("first", "<u4"), ("triangles", "<u4"), ("material", "<u4"),
                       ("coat_m", "<f8"), ("area_m2", "<f8"), ("volume_m3", "<f8")])
    rows = np.zeros(len(assignments), dtype=record)
    for k, (instance, first, triangles, bridge, area, volume) in enumerate(assignments):
        if bridge not in index:
            raise ValueError(f"Instance {instance} is made of {bridge!r}, which has no material physics")
        rows[k] = (instance, first, triangles, index[bridge], physics[bridge]["coat_m"], area, volume)
    rows.tofile(out / "material-assignments.bin")


def _add_engine_finishes(finishes, assets):
    """A model's own finish (engine_mesh.Material) becomes a material after the installed ones: the matte grey, with its records."""
    import numpy as np

    index, tables = assets["material_index"], assets["materials"]
    for key, finish in finishes.items():
        if key in index or not key.startswith("engine_sim_"):
            raise ValueError(f"Duplicate or invalid Engine Sim finish {key}")
        neutral = index["reference_gray18_matte"]
        index[key] = tables["pbr"]["records"]
        for name, table in tables.items():
            stride = table["floats_per_record"]
            row = table["data"][neutral*stride:(neutral+1)*stride]
            if name in finish:
                values = finish[name]
                if len(values) != (16 if name == "pbr" else 8) or len(values) > stride or not np.isfinite(values).all():
                    raise ValueError(f"Invalid {name} record for {key}")
                row[:len(values)] = values
            table["data"].extend(row)
            table["records"] += 1


def _package_emissive_lights(placements, coordinates, assets, add):
    """Run Marble Studio's mesh-light registration on the placed triangles."""
    import numpy as np

    pbr = assets["materials"]["pbr"]
    stride = pbr["floats_per_record"]
    material_ids = assets["material_index"]
    faces = []
    for offset, count, name, motion, axes, placement, *details in placements:
        if motion == "@resident":
            continue
        material = material_ids[name]
        if not any(value > 0 for value in pbr["data"][material*stride+8:material*stride+11]):
            continue
        device = details[3] if len(details) > 3 else None
        group = details[5] if len(details) > 5 else device
        profile = (details[7] if len(details) > 7 else None) or name
        triangles = coordinates[offset:offset+count].reshape(-1,3,3) @ np.asarray(axes) + placement
        faces.extend([*triangle, material, device, profile, group or "House"] for triangle in triangles.tolist())
    module = Path(__file__).resolve().parents[2] / "examples/meowdoku/web/studio_phong_lights.js"
    script = """
import {readFileSync} from 'node:fs';
const {studioPhongEmissiveMeshLights: register} = await import(process.argv[1]);
const {faces,pbr} = JSON.parse(readFileSync(0,'utf8'));
for (const face of faces) {
  if (face[4]) face.lightGroup = face[4];
  face.emissionProfile = face[5];
  face.triangleGroup = face[6];
}
console.log(JSON.stringify({full:register(faces,pbr), grouped:register(faces,pbr,{budget:0})}));
"""
    process = subprocess.run(
        ["node", "--input-type=module", "-e", script, module.as_uri()],
        input=json.dumps({"faces": faces, "pbr": {"data": pbr["data"], "stride": stride}}),
        encoding="utf-8", stdout=subprocess.PIPE, check=True,
    )
    catalog = json.loads(process.stdout)
    for key, label in (("full", "emissive_light"), ("grouped", "grouped_emissive_light")):
        for light in catalog[key]:
            add(label, *light["pos"], *light["color"], light["area"]*light["strength"],
                json.dumps(light["profile"]), json.dumps(light["triangleGroup"]))


def _package_camera_optics(optics, out, spectral_root=None):
    from examples.meowdoku.marble_camera_back import BACK_PRESETS, BACK_SCHEMA, apply_camera_back
    from examples.meowdoku.marble_lens_contract import (
        PUPIL_RADIUS_MAX_M, SELECTION_SCHEMA, SENSOR_HEIGHT_M, SPECTRAL_ROOT, apply_lens_selection, lens_catalog)

    columns = ("focal_mm","focus_m","f_numbers","backs")
    # A named lens is a product of the lens collection. As on the lens itself, its iris stops at its widest opening
    # and its focus ring at its nearest distance, whatever the dial asks for beyond them.
    names = optics.get("lenses") or [None]*len(optics["focal_mm"])
    root = spectral_root or Path(os.environ.get("SPECTRAL_ANALYZER_ROOT", SPECTRAL_ROOT))
    products = {row["key"]:row for row in lens_catalog(root)["profiles"]} if any(names) else {}
    lenses = {}
    for focal, name in zip(optics["focal_mm"],names,strict=True):
        product = products[name]["controls"] if name else {}
        opening = product.get("aperture",{})
        if name and abs(product["focal_length"]["default"]*1000-focal) > 1e-9:
            raise ValueError(f"the {name} lens is not a {focal} mm lens")
        lenses[focal] = (name,product.get("focus_distance",{}).get("minimum") or 0.,
                         [stop for stop in sorted(optics["f_numbers"])
                          if (opening.get("minimum") or 0) <= stop <= (opening.get("maximum") or math.inf)
                          and focal/2000/stop <= PUPIL_RADIUS_MAX_M])
    with (out / "camera-optics.txt").open("w", encoding="utf-8") as target:
        target.write("studio-camera-optics-v1\n")
        target.write(" ".join(str(len(optics[column])) for column in columns) + "\n")
        for focal, focus, iris, back_key in itertools.product(*(optics[column] for column in columns)):
            name, nearest, stops = lenses[focal]
            iris = next((stop for stop in stops if stop >= iris),stops[-1])
            focus = max(focus,nearest)
            lens = {"schema":SELECTION_SCHEMA,"key":name,
                    "source_sha256":products[name]["source_sha256"] if name else None,
                    "focal_length_m":focal/1000,"f_number":iris,"sensor_height_m":SENSOR_HEIGHT_M}
            camera = apply_lens_selection({"focus_distance_m":focus},lens,root)
            width, height = BACK_PRESETS[back_key]
            back = {"schema":BACK_SCHEMA,"key":back_key,"width_m":width,"height_m":height,"fit":"center_crop"}
            camera = apply_camera_back(camera,back,aspect=width/height)
            row = (focal,focus,iris,width,height,camera["image_distance_m"],
                   camera["aperture_radius_m"],camera["film_irradiance_ratio"])
            target.write(" ".join(map(str,row)) + "\n")

    # The shell consumes the same rectilinear lens pass as Marble Studio.
    # Only the GLSL dialect changes when the machine is lowered.
    shader = Path(__file__).resolve().parents[2] / "examples/meowdoku/web/marble_studio_dof.js"
    source = shader.read_text(encoding="utf-8")
    for name, ext in (("VERTEX","vert"),("FRAGMENT","frag")):
        match = re.search(rf"\bconst {name}=`([^`]+)`;",source)
        if match is None:
            raise ValueError(f"Missing Studio DOF {name.lower()} shader")
        shader_source = _glsl(match[1])
        if name == "FRAGMENT":
            # A capture lends the lens pass a padded sensor tile in full-frame coordinates.
            shader_source = _replace(shader_source,"uniform vec2 uSize;","""uniform vec2 uSize;
uniform vec2 uOutputOrigin;
uniform vec4 uInputTile;
uniform bool uLinearFilm;
vec2 inputUv(vec2 uv) { return (uv*uSize-uInputTile.xy)/uInputTile.zw; }""")
            shader_source = _replace(shader_source,"vec2 uv=gl_FragCoord.xy/uSize;",
                                     "vec2 uv=(gl_FragCoord.xy+uOutputOrigin)/uSize;")
            shader_source = _replace(shader_source,"floor(gl_FragCoord.xy)",
                                     "floor(gl_FragCoord.xy+uOutputOrigin)")
            for sampler, coordinate in (("uDepth","uv"),("uColor","uv"),("uColor","q")):
                lookup = f"texture({sampler},{coordinate})"
                shader_source = _replace(shader_source,lookup,f"texture({sampler},inputUv({coordinate}))")
            shader_source = _replace(shader_source,"c=max(c*uGain,vec3(0.0));",
                                     "c=max(c*uGain,vec3(0.0));\n  if(uLinearFilm)return c;")
        (out / f"studio-camera-dof.{ext}.glsl").write_text(shader_source, encoding="utf-8")


def _portal_path(link):
    """The two walkable ends and the distance between them, in connection order."""
    if link["kind"] not in ("stair", "lift"):
        return ()
    path = link["path_m"]
    start, end = link.get("approaches_m", (path[0], path[-1]))
    points = [start, *path, end]
    return (*start, *end, sum(math.dist(a, b) for a, b in zip(points, points[1:])))


def _package_map_machine(data, out: Path, origin: Path | None, product: Path | None, add, quoted) -> None:
    from src.compiler.machine_product import load_machine_origin
    from src.compiler.machine_studio_map_product import compile_map_product, write_map_origin

    machine = data["map_machine"]
    board = machine["board"]
    circuit = machine["circuit"]
    chip, = (chip for card in circuit["boards"] for chip in card["chips"]
             if chip["kind"] == "nodus" and chip["settings"].get("class") == "MapState")
    if origin is None:
        origin = write_map_origin(data["living_map"], out / "map-build" / "origin")
    if product is None:
        product = compile_map_product(chip, out / "map-build")
    route, = (route for route in data["rest_routes"]
              if route["chip"] == board.removesuffix("_board") + "_rest")
    program = json.loads((product / "nodus-compiled-table.json").read_text(encoding="utf-8"))
    fields = program["program"]["fields"]
    pin_sizes = {pin["name"]: pin["signal"]["lanes"] * pin["signal"]["frame"] for pin in chip["pins"]}
    occupancy = chip["settings"].get("occupants")
    occupant_fields = {}
    if occupancy:
        capacity, identity_bytes = occupancy["capacity"], occupancy["identity_bytes"]
        occupant_fields = {"occupant_count": ("int64", 1), "occupant_room": ("int64", capacity),
                           "occupant_identity": ("int64", capacity * identity_bytes),
                           "occupant_selected": ("int64", 1), "occupant_seek": ("int64", 1),
                           "occupant_flags": ("int64", capacity),
                           "occupant_feet": ("float64", capacity * 3)}
        occupant_fields.update({name: ("int64", 1) for name in
                                ("monitor_floor", "monitor_floors", "monitor_follow", "monitor_zoom", "monitor_pan_x",
                                 "monitor_pan_y", "panel_command", "panel_value", "panel_result")})
        types = {"int64": "i64", "float64": "f64"}
        state_pins = {p["name"]: p["signal"]["element"] for p in chip["pins"] if p["direction"] == "state"}
        if any(state_pins.get(name) != types[storage] for name, (storage, _) in occupant_fields.items()):
            raise ValueError("Map occupant fields differ from the placed chip's state pins")
    expected = {f["name"]: f["shape"][0] for f in fields} | {
        name: size for name, (_, size) in occupant_fields.items()}
    if any(f["dtype"] != "i64" for f in fields) or expected != pin_sizes:
        raise ValueError("Compiled map table fields differ from the placed chip's pins")
    if program["table"] != chip["settings"]["table"]:
        raise ValueError("Compiled map table differs from the placed map chip")
    record = load_machine_origin(origin)
    model = json.loads((origin / record["presentation"]["model"]["path"]).read_text(encoding="utf-8"))
    if model != data["living_map"]:
        raise ValueError("Compiled house topology differs from the property")
    package = out / "map-machine"
    package.mkdir(exist_ok=True)
    shutil.copyfile(origin / record["network"]["canvas"]["path"], package / "Traversal.canvas")
    runtime_product = package / "product"
    shutil.copytree(product, runtime_product, dirs_exist_ok=True)
    class_file = package / "MapState.table-class.txt"
    class_file.write_text(
        f"nodus.table-class.v1\nclass {chip['settings']['class']}\n"
        + "".join(f"field {field['name']} int64 {field['shape'][0]}\n" for field in fields)
        + "".join(f"field {name} {storage} {size}\n" for name, (storage, size) in occupant_fields.items()),
        encoding="utf-8",
    )
    loopback = route["interface"]["loopback"]
    add("map_machine", quoted(circuit["name"]), quoted(board), quoted(chip["name"]),
        quoted("map-machine/Traversal.canvas"), quoted("map-machine/MapState.table-class.txt"),
        quoted("map-machine/product/nodus-row-tool-product.receipt"),
        quoted(route["interface"]["ip"]), route["game_port"], quoted(loopback))
    if items := data.get("inventory_parts"):
        from .abstract_ui_tools import EntityInventory, Hotbar

        owner = board.rsplit("/", 1)[0]
        firmware, = (part for card in circuit["boards"] if card["name"] == "inventory"
                     for part in card["chips"])
        hotbar = Hotbar.from_inventory(EntityInventory(f"{owner}/inventory", owner))
        add("map_inventory_board", quoted(f"{owner}/inventory_board"), quoted(firmware["source"]),
            len(items), len(hotbar.slots), firmware["settings"]["actors"])
    for endpoint in route["manifest"]["endpoints"]:
        if endpoint["method"] == "GET" and endpoint["from"].startswith(chip["name"] + "."):
            add("map_read", quoted(endpoint["path"]), quoted(endpoint["from"].split(".", 1)[1]))
    rooms = [region["identity"] for region in model["regions"]]
    if len(model["tracks"]) > pin_sizes["sources"]:
        raise ValueError("House traversal count exceeds the compiled map table capacity")
    add("map_spawn", quoted(data["walk"]["spawn"]["floor"]))
    if occupancy:
        console, = (chip for card in circuit["boards"] if card["name"] == "front_panel"
                    for chip in card["chips"] if chip["name"] == "panel_io")
        add("map_occupancy", capacity, identity_bytes, len(data["map_display"]["levels"]), quoted(console["source"]))
        for person in data["map_occupants"]:
            add("map_occupant", quoted(person["identity"]), quoted(person["room"]),
                int(person.get("local_player", False)), *person["eye_m"])
    for room in rooms:
        add("map_place", quoted(room))
        for surface in data["walk"]["floor_surfaces"][room]:
            polygon = surface["polygon_m"]
            add("map_surface", *polygon[0], *polygon[1], *polygon[-1])
    connections = {link["id"]: link for link in data["walk"]["connections"]}
    for edge in model["tracks"]:
        link = connections[edge["relationship"]]
        waypoint = link["path_m"][-1] if link["kind"] == "stair" else link["threshold_m"]
        add("map_edge", quoted(edge["relationship"]), quoted(edge["source"]), quoted(edge["target"]), *waypoint, *_portal_path(link))


def write_faceplate_cache(data, target):
    """Cache the geometry and action destinations once for both mesh levels."""
    panels = data.get("faceplates", {})
    actions = [dict(action) for action in data.get("machine_actions", ())]
    for owner, regions in panels.items():
        for region in regions:
            if interaction := region.get("interaction"):
                action = {"source":region["id"], "owner":owner, **interaction}
                if region.get("machine"):
                    action.update(machine=region["machine"], command=region["action"])
                if binding := region.get("board_control"):
                    action["board_control"] = binding
                actions.append(action)
    for link in data["walk"]["connections"]:
        if door := link.get("door"):
            actions.append({"source":door["part"],"type":"door","destination":link["id"]})
    for door in data.get("cabinet_doors", ()):
        actions.append({"source":door["name"],"type":"door","destination":door["name"]})
    target.write_text(json.dumps({"schema":"machine-sim.faceplate-cache.v1","default_detail":"high",
                                  "panels":panels,"actions":actions},separators=(",",":")),encoding="utf-8")


def _package_table_modes(data, add, quoted):
    for setting in data.get("table_run_modes", ()):
        add("map_table_mode", quoted(setting["owner"]), quoted(setting["table"]),
            quoted(setting["mode"]))


def _package_face_controls(faceplates, shifted_controls, retrofit_controls, add, quoted):
    for owner, regions in faceplates.items():
        for control in regions:
            if control["role"] != "control":
                continue
            add("face_control", quoted(owner), quoted(control["id"]), quoted(control["label"]),
                quoted(control.get("machine", "")), quoted(control.get("action", "")), int(control["drag"]),
                *control["center"], *control["right"], *control["up"], *control["normal"], *control["half"],
                int(control.get("rear", False)), *control["face_center"], *control["face_half"],
                int(bool(control.get("control_positions"))),shifted_controls.get(control["id"],0),
                retrofit_controls.get(control["id"],-1))


def photo_subjects(faceplates, binders, parts):
    """What the photo desk can order a square-on photograph of: each side of a machine that carries controls or
    connectors, and each rack's front and back as one elevation.  `parts` is every drawn instance: its part's
    identity, its instance record, and its box in the house.

    A subject is its name, its title, which side, the side's bearing (yaw 0 looks along +z), the middle and half size
    of the face, the box of the whole, and the instance records that draw it as (first, count) runs."""
    import numpy as np

    records = {}
    for identity, record, low, high in parts:
        # a part belongs to every owner its path passes through; a machine's serial (name@maker:model:...) is not its name
        identity = re.sub(r"(?<=[^/])@[^/]*", "", identity)
        end = identity.rfind("/")
        while end > 0:
            records.setdefault(identity[:end], []).append((record, low, high, identity))
            end = identity.rfind("/", 0, end)

    def subject(name, title, side, yaw, corners, drawn):
        low, high = np.min([d[1] for d in drawn], axis=0), np.max([d[2] for d in drawn], axis=0)
        right = np.asarray((math.cos(math.radians(yaw)), 0., -math.sin(math.radians(yaw))))
        normal = np.asarray((math.sin(math.radians(yaw)), 0., math.cos(math.radians(yaw))))
        across, up, out = corners @ right, corners[:, 1], corners @ normal
        middle = right*(across.min()+across.max())/2 + normal*out.max()
        middle[1] = (up.min()+up.max())/2
        runs = []
        for record in sorted({d[0] for d in drawn}):
            if runs and sum(runs[-1]) == record:
                runs[-1][1] += 1
            else:
                runs.append([record, 1])
        return {"name": name, "title": title, "side": side, "yaw": yaw, "middle": middle.tolist(),
                "half": [float(np.ptp(across))/2, float(np.ptp(up))/2], "low": low.tolist(), "high": high.tolist(),
                "runs": runs}

    def sides(regions):
        """The level sides of a machine: bearing -> the corners of every face on it, and whether it is its back."""
        faces = {}
        for region in regions:
            normal = region["normal"]
            if abs(normal[1]) > .02:
                continue
            yaw = round(math.degrees(math.atan2(normal[0], normal[2]))) % 360
            center, right, up = (np.asarray(region[key]) for key in ("center", "right", "up"))
            face_right = np.asarray((math.cos(math.radians(yaw)), 0., -math.sin(math.radians(yaw))))
            corners, _ = faces.setdefault(yaw, ([], []))
            corners += [center+right*region["half"][0]*a+up*region["half"][1]*b for a in (-1, 1) for b in (-1, 1)]
            # the panel the control is on, at the control's own depth
            panel = np.asarray(region["face_center"], dtype=float)
            panel += np.asarray(normal)*np.dot(center-panel, normal)
            corners += [panel+face_right*region["face_half"][0]*a+np.asarray((0., region["face_half"][1]*b, 0.))
                        for a in (-1, 1) for b in (-1, 1)]
            faces[yaw][1].append(bool(region.get("rear")))
        return faces

    subjects = []
    for owner, regions in faceplates.items():
        if not (drawn := records.get(owner)):
            continue
        title = owner.rpartition("/")[2].replace("_", " ").replace("-", " ")
        level = sides(regions)
        for yaw, (corners, rear) in sorted(level.items()):
            side = "rear" if all(rear) else "front" if not any(rear) else f"{yaw}"
            subjects.append(subject(owner, title, side, yaw, np.asarray(corners), drawn))
        # A machine that is worked and wired only from its back still has a front to look at: as large, on its other side.
        if len(level) == 1 and all(next(iter(level.values()))[1]):
            (back, (corners, _)), = level.items()
            yaw = (back+180) % 360
            normal = np.asarray((math.sin(math.radians(yaw)), 0., math.cos(math.radians(yaw))))
            corners = np.asarray(corners)
            foremost = max(float(np.dot(np.where(normal > 0., high, low), normal)) for _, low, high, _ in drawn)
            subjects.append(subject(owner, title, "front", yaw, corners+normal*(foremost-corners@normal)[:, None], drawn))
    for binder in binders:
        rack = binder["rack"]
        scopes = {"rack", *(machine["identity"] for machine in binder["machines"])}
        # the elevation of the old rack photographs: the rack and what is mounted in it, without its side panels
        drawn = [d for d in records.get(rack, ()) if d[3][len(rack)+1:].partition("/")[0] in scopes and ".side_binder" not in d[3]]
        if not drawn:
            continue
        fronts = {}
        for machine in binder["machines"]:
            for yaw, (_, rear) in sides(faceplates.get(f"{rack}/{machine['identity']}", ())).items():
                fronts[yaw] = fronts.get(yaw, 0) + sum(not r for r in rear)
        if not fronts:
            continue
        yaw = max(fronts, key=fronts.get)
        low, high = np.min([d[1] for d in drawn], axis=0), np.max([d[2] for d in drawn], axis=0)
        box = np.asarray([[(low, high)[i][0], (low, high)[j][1], (low, high)[k][2]]
                          for i in (0, 1) for j in (0, 1) for k in (0, 1)])
        subjects.append(subject(rack, binder["title"], "front", yaw, box, drawn))
        subjects.append(subject(rack, binder["title"], "rear", (yaw+180) % 360, box, drawn))
    return subjects


def standing_room(subject, floors):
    """The room a machine's side is worked from: the one with floor a step or so in front of it, or "" for none."""
    import numpy as np

    out = np.asarray((math.sin(math.radians(subject["yaw"])), 0., math.cos(math.radians(subject["yaw"]))))
    for distance in (.65, .8, 1., 1.25, 1.5):          # where the pather stands to face an object
        at = np.asarray(subject["middle"]) + out * distance
        found = []
        for room, surfaces in floors.items():
            for surface in surfaces:
                polygon = np.asarray(surface["polygon_m"], dtype=float)
                corner, edges = polygon[0], np.stack((polygon[1] - polygon[0], polygon[-1] - polygon[0]))
                if abs(np.linalg.det(edges[:, [0, 2]])) < 1e-9:
                    continue
                share = np.linalg.solve(edges[:, [0, 2]].T, (at - corner)[[0, 2]])
                height = at[1] - (corner + share @ edges)[1]
                if share.min() >= 0 and share.max() <= 1 and -.05 <= height <= 2.5:
                    found.append((height, room))
        if found:
            return min(found)[1]
    return ""


def _package_photo_subjects(subjects, add, quoted, floors=None):
    for s in subjects:
        add("photo_subject", quoted(s["name"]), quoted(s["title"]), quoted(s["side"]), s["yaw"], *s["middle"], *s["half"],
            *s["low"], *s["high"], len(s["runs"]), *(value for run in s["runs"] for value in run),
            quoted(standing_room(s, floors or {})))


def _package_dt_law(circuit, out, *, driver, law, lanes, scalar_outputs, state_width, control_width, program):
    """Lower the installed board's pin traces to a Nodus table and bind records."""
    chips = {chip["name"]: chip for board in circuit["boards"] for chip in board["chips"]}
    fields = {}
    port_fields = {}
    for board in circuit["boards"]:
        for trace in board["traces"]:
            writer = trace["writer"]
            source, pin_name = writer.split(".", 1)
            signal = next(pin["signal"] for pin in chips[source]["pins"] if pin["name"] == pin_name)
            if signal["element"] != "f64":
                raise ValueError(f"{writer}: native law trace requires float64 storage")
            width = 1 if source == law and pin_name in scalar_outputs else lanes
            fields[writer] = ("float64", width * signal["lanes"] * signal["frame"])
            for pin in (writer, *trace["readers"]):
                if pin in port_fields:
                    raise ValueError(f"{pin}: dt board pin connects to multiple fields")
                port_fields[pin] = writer
    fields.update({
        "state": ("uint8", 8 * lanes * state_width),
        "controls": ("uint8", 8 * lanes * control_width),
        "reset": ("int64", 1),
        "step_s": ("float64", 1),
        "peak_speed": ("float64", 1),
    })
    sources = Path(__file__).with_name("machine_desktop_runtime")
    name = circuit["name"]
    table_class = f"{name}.table-class.txt"
    table = f"{name}.machine-table.txt"
    (out / table_class).write_text("\n".join([
        "nodus.table-class.v1", f"class {name}",
        *(f"field {key} {dtype} {width}" for key, (dtype, width) in fields.items()),
    ]) + "\n", encoding="utf-8")
    (out / table).write_text("\n".join([
        "nodus.machine-table.v1", f"machine {name}", "frame 1",
        f"class ./{table_class}",
        f"socket {driver}", f"socket {law}",
        *(f"bind {law} {port} {port_fields[law + '.' + port]}"
          for port in (pin["name"] for pin in chips[law]["pins"])),
        "output state state",
    ]) + "\n", encoding="utf-8")
    shutil.copy2(sources / program, out)
    return table, program


def _package_dt_system(out, controls):
    program = "dt_board.py"
    table_class = "dt-system.table-class.txt"
    (out / table_class).write_text(
        "nodus.table-class.v1\nclass dt-system\n"
        "field reset int64 1\nfield step_s float64 1\nfield peak_speed float64 1\n"
        "field window_s float64 1\nfield step_limit_s float64 1\nfield next_dt_s float64 1\n",
        encoding="utf-8")
    table = "dt-system.machine-table.txt"
    defaults = {key: value for key, _, value, *_ in controls}
    (out / table).write_text(
        f"nodus.machine-table.v1\nmachine dt-system\nframe 1\nclass ./{table_class}\nsocket timing\n"
        f"value window_s {defaults['dt_window']:.17g}\n"
        f"value step_limit_s {defaults['dt_max_step']:.17g}\noutput next_dt next_dt_s\n",
        encoding="utf-8")
    shutil.copy2(Path(__file__).with_name("machine_desktop_runtime") / program, out)
    return table, program


def _package_cable_kernels(boards, out, add, quoted):
    for placement, circuit in boards.items():
        for card in circuit["boards"]:
            for chip in card["chips"]:
                products = chip["settings"].get("cable_products", ())
                seen = set()
                for folder in products:
                    source = Path(folder).resolve()
                    product = json.loads((source / "nodus-row-tool-product.json").read_text(encoding="utf-8"))
                    abi = product["buffer_abi"]
                    columns = {b["ssa_value_id"]: b for b in abi["buffers"]}
                    width = columns[abi["arguments"][0]]["shape"][0]
                    buffers = [columns[i] for i in (*abi["arguments"], *abi["outputs"])]
                    expected = list(zip(
                        ("delta", "rest", "enabled", "mobility", "axes", "correction"),
                        ([width, 3], [width, 1], [width, 1], [width, 1], [3, 1], [width, 3]),
                        ("input",)*5 + ("output",)))
                    if (not product["loadable"] or abi["backend"] != "llvm" or abi["extent_dtype"] != "i32"
                            or abi["symbol"] != "cable_projection" or type(width) is not int
                            or width < 1 or width > 1_000_000 or width in seen
                            or any(b["dtype"] != "f64" for b in buffers)
                            or [(b["column"], b["shape"], b["role"]) for b in buffers] != expected):
                        raise ValueError(f"{source} is not a retained fixed cable projection product")
                    seen.add(width)
                    dest = out / "compute" / "line-droop" / str(width)
                    for artifact in product["artifacts"]:
                        file = (source / artifact["path"]).resolve()
                        rel = file.relative_to(source)
                        data = file.read_bytes()
                        if len(data) != artifact["bytes"] or hashlib.sha256(data).hexdigest() != artifact["sha256"]:
                            raise ValueError(f"Cable projection artifact changed at {file}")
                        target = dest / rel
                        target.parent.mkdir(parents=True, exist_ok=True)
                        target.write_bytes(data)
                    library, = (a["path"] for a in product["artifacts"] if a["kind"] == "native-library")
                    for name in ("nodus-row-tool-product.json", product["adoption_receipt"]):
                        (dest / name).write_bytes((source / name).read_bytes())
                    add("map_compute_cable_kernel", quoted(placement), width,
                        quoted((dest / library).relative_to(out).as_posix()))


def _package_compute(rack, out, programs, ray_receipt, add, quoted, inventory_parts=(), map_server="", origin=None):
    pins = {}
    plugs = {member: part["part"] for part in inventory_parts if part.get("lead") for member in part["members"]}
    add("map_compute_rack", quoted(rack["identity"]))
    _package_cable_kernels(rack["boards"], out, add, quoted)
    if matrix := rack.get("video_matrix"):
        buffers = [matrix["buffers"][feed] for feed in ("player", "studio")]
        if map_video := matrix.get("map_video"):
            if (map_video["format"] != "DVI-D" or not map_server or
                    not map_video["from"].startswith(map_server.rsplit("/", 1)[0] + "/")):
                raise ValueError("Map video must originate on the House Map Server's DVI output")
            if not map_video["to"].startswith(matrix["board"].rsplit("/", 1)[0] + "/"):
                raise ValueError("Map DVI must connect to the placed Video Mixer")
            buffers.append(matrix["buffers"]["map"])
        slime_video = matrix.get("slime_video") if rack.get("slime", {}).get("law") else None
        if slime_video:
            buffers.append(matrix["buffers"]["slime"])
        settings = [part["circuit"]["boards"][0]["chips"][0]["settings"] for part in buffers]
        if any(setting != settings[0] for setting in settings) or settings[0]["slots"] < 2 or settings[0]["keep"] != 0:
            raise ValueError("Live video requires matching lossless double buffers")
        add("map_video_matrix", quoted(matrix["board"]), *(quoted(part["board"]) for part in buffers[:2]),
            settings[0]["slots"])
        if tv := matrix.get("tv_video"):
            if (tv["format"] != "DVI-D" or tv["pixels"] != [640, 360]
                    or not tv["from"].startswith(matrix["board"].rsplit("/", 1)[0]+"/")
                    or not tv["to"].startswith(tv["board"].rsplit("/", 1)[0]+"/")):
                raise ValueError("Lab TV DVI must run from the Video Mixer to the placed TV")
            add("map_video_lab_tv", quoted(tv["board"]), quoted(plugs[tv["jacket"]]))
            # The TV's picture reaches the Phong raster row as frames on its own port (the house builder's video wiring).
        if map_video:
            add("map_video_console_buffer", quoted(buffers[2]["board"]), quoted(plugs[map_video["jacket"]]))
        if vcr := matrix.get("vcr_video"):
            phong, = (name for name, card in rack["boards"].items() if card["name"] == "phong-renderer")
            if (vcr["format"] != "DVI-D"
                    or not vcr["from"].startswith(phong.rsplit("/", 1)[0]+"/")
                    or not vcr["to"].startswith(vcr["board"].rsplit("/", 1)[0]+"/")):
                raise ValueError("Lab VCR DVI must connect Phong to the placed recorder")
            add("map_video_lab_vcr", quoted(vcr["board"]), quoted(plugs[vcr["jacket"]]))
        if slime_video:
            slime = rack["slime"]
            core, geometry = (slime[key] for key in ("slime-core", "slime-geometry"))
            mixer_owner = slime["mixer"].rsplit("/", 1)[0]+"/"
            if (slime_video["format"] != "DVI-D" or slime_video["pixels"] != [640, 360]
                    or not slime_video["from"].startswith(mixer_owner)
                    or not slime_video["to"].startswith(matrix["board"].rsplit("/", 1)[0]+"/")):
                raise ValueError("Slime DVI must connect the DT rack mixer to the house Video Mixer")
            local_video = slime.get("video")
            if (not local_video or local_video["format"] != "DVI-D" or local_video["pixels"] != [640, 360]
                    or not local_video["from"].startswith(geometry.rsplit("/", 1)[0]+"/")
                    or not local_video["to"].startswith(mixer_owner)):
                raise ValueError("Slime Geometry must feed the placed DT rack mixer")
            add("map_video_slime_buffer", quoted(matrix["buffers"]["slime"]["board"]),
                quoted(plugs[slime_video["jacket"]]))
            links = {(link["from"].split("/")[0],link["to"].split("/")[0]):link for link in slime["links"]}
            for index, pair in ((0,("slime-core", "slime-geometry")), (2,("dt-system", "slime-core")),
                                (3,("slime-core", "dt-system"))):
                link = links.get(pair)
                if not link or link["slots"] < 2 or link["medium"] != "lc-simplex":
                    raise ValueError(f"Missing placed optical connection {pair[0]} -> {pair[1]}")
                add("map_slime_fiber", index, quoted(plugs[link["jacket"]]), link["slots"],
                    link.get("delay_frames", 0))
            law = slime["law"]
            (out/"slime").mkdir(exist_ok=True)
            for key in ("library", "llvm"):
                name = Path(law[key]).name
                _package_static_file(origin/"slime"/name, out/"slime"/name)
            add("map_slime_core", quoted(core), quoted(geometry), quoted("slime/"+law["library"]),
                quoted(law["entry"]), *law["ports"])
            # The slime scene fiber to the Phong board's slime input.
            phong = [placement for placement, machine in rack.get("boards", {}).items()
                     if machine["name"] == "phong-renderer"]
            if phong:
                _cable(add, quoted, geometry, "slime_scene", phong[0], "scene 2", "bytes 8 slots 4 medium fiber")
            if particles := slime.get("particles"):
                for key in ("library", "llvm"):
                    _package_static_file(origin/"slime"/particles[key], out/"slime"/Path(particles[key]).name)
                add("map_slime_particles", quoted("slime/"+Path(particles["library"]).name),
                    quoted(particles["entry"]), particles["batch"], *particles["ports"])
            if circuit := slime.get("circuit"):
                table, program = _package_dt_law(
                    circuit, out, driver="controller", law="slime-law",
                    lanes=particles["batch"] if particles else 25, scalar_outputs={"reset_vx"},
                    state_width=5, control_width=12, program="slime_dt_chip.py")
                add("map_slime_dt_board", quoted(table), quoted(program))
            table, program = _package_dt_system(out, slime["controls"])
            add("map_dt_system", quoted(slime["dt-system"]), quoted(table), quoted(program),
                int(slime["local_clock"]))
            # The DT mixer's video to the Phong board's DVI receiver: the slime DVI cable, plugged.
            phong_board = [placement for placement, machine in rack.get("boards", {}).items()
                           if machine["name"] == "phong-renderer"]
            if phong_board:
                _cable(add, quoted, slime["mixer"], "window_video", phong_board[0], "DVI in",
                       "bytes 24 slots 2 medium dvi", "slime DVI")
            add("map_dt_video", *(quoted(item) for item in
                (slime["rack"], slime["mixer"], slime["buffers"]["player"], slime["buffers"]["studio"],
                 plugs[slime["video"]["jacket"]])))
            for key, _label, default, low, high, step in slime["controls"]:
                add("map_slime_dial", quoted(key), default, low, high, step)
    for placement, machine in rack["boards"].items():
        chips = [chip for card in machine["boards"] for chip in card["chips"]]
        # The material library: its board's chips are its rows, in stack order (Nodus house/material_library.h).
        if machine["name"] == "material-library":
            add("map_material_library", quoted(placement), *(quoted(chip["source"]) for chip in chips))
            continue
        phong = machine["name"] == "phong-renderer"
        chip = next(chip for chip in chips if chip["name"] == ("shade" if phong else "native"))
        supply = ("mains",) if placement in rack.get("fabricated", ()) else ()
        add("map_compute_board", quoted(placement), quoted(chip["source"]), *supply)
        # A board of programmed row chips on the machine (the Phong renderer's still spool): its chips' rows, in stack order.
        for card in machine["boards"]:
            if card["name"] == "still_spool":
                add("map_compute_still_spool", quoted(placement), *(quoted(c["source"]) for c in card["chips"]))
        if "device" in chip["settings"]:
            add("map_compute_worker", quoted(placement), chip["settings"]["device"])
        orders = tuple(connector["name"] for connector in machine["connectors"] if connector["name"].startswith("order_"))
        if orders:
            add("map_compute_orders", len(orders))
        owner = placement.rsplit("/", 1)[0]
        for connector in machine["connectors"]:
            pin, = (p for member in chips for p in member["pins"]
                    if f"{member['name']}.{p['name']}" == connector["pin"])
            pins[f"{owner}/{connector['part']}"] = (placement, pin["direction"], pin["name"])
    for wire in rack["links"]:
        source, output, output_pin = pins[wire["from"]]
        sink, entrance, input_pin = pins[wire["to"]]
        if wire.get("medium") == "lc-simplex":
            if (output, entrance, wire["wire"], wire["keep"]) != ("out", "in", "abstract-tensor", 0):
                raise ValueError(f"Invalid compute fiber {wire['cable']}")
            add("map_compute_fiber", quoted(source), quoted(sink), int(wire["slots"]),
                quoted(output_pin), quoted(input_pin), quoted(plugs.get(wire["cable"], "")))
            continue
        if (output, entrance, wire["wire"], wire["lanes"], wire["keep"]) != (
                "out", "in", "abstract-tensor", 8, 0):
            raise ValueError(f"Invalid compute cable {wire['cable']}")
        add("map_compute_phong_work" if input_pin == "gpu_work_in" else "map_compute_link",
            quoted(source), quoted(sink), int(wire["slots"]))
    if panel := rack.get("light_panel"):
        source, output, output_pin = pins[panel["from"]]
        target, entrance, input_pin = pins[panel["to"]]
        if (output, output_pin, entrance, input_pin) != ("out","controls","in","controls"):
            raise ValueError("Light's DB-25 must connect the control panel to its chamber board")
        controls = panel["controls"]
        if len(controls) != 8 or [panel["pins"][str(pin)] for pin in range(1,9)] != [row[0] for row in controls]:
            raise ValueError("Light's DB-25 signal assignments differ from the servo channels")
        servo = panel["servo"]
        if tuple(servo["outputs"]) != ("position_next",):
            raise ValueError("Light's servo output contract changed")
        add("map_compute_light_panel",quoted(source),quoted(target),int(panel["slots"]),
            quoted(servo["library"]),quoted(servo["entry"]),*servo["inputs"])
        for key, _label, low, high, initial, step in controls:
            add("map_compute_light_adjustable",quoted(key),low,high,initial,step)
    if programs or ray_receipt:
        package = out / "compute"
        package.mkdir(exist_ok=True)
    if programs:
        for source in programs:
            target = package / source.name
            if target.resolve() != source.resolve():
                shutil.copy2(source, target)
        add("map_compute_spring", *(quoted(f"compute/{source.name}") for source in programs))
    if ray_receipt:
        product = json.loads(ray_receipt.read_text(encoding="utf-8"))
        if product["schema"] != "nodus.spectral-ray-bvh-vulkan.v1":
            raise ValueError("Expected the authored Spectral BVH adaptation receipt")
        source = ray_receipt.parent / Path(product["spirv"]).name
        data = source.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        if digest != product["spirv_sha256"] or not product["original_sha256"].startswith("c4c823b095706d0c"):
            raise ValueError("Spectral BVH artifact or its source identity differs from the installed firmware")
        (package / source.name).write_bytes(data)
        shutil.copy2(ray_receipt, package / ray_receipt.name)
        add("map_compute_ray_bvh", quoted(f"compute/{source.name}"))


def _package_rest_routes(data, out, product, add, quoted):
    edges = data.get("rest_work", ())
    if not edges:
        return
    directory = out / "rest-route"
    directory.mkdir(exist_ok=True)
    service, = {edge["rest_work"]["service"] for edge in edges}
    if product is None:
        from .nodus_canvas_kpn import CanvasDocument, CanvasModule, CanvasNode, serialize_canvas

        topology = directory / "RestRoute.canvas"
        canvas = CanvasDocument(modules=[CanvasModule(label=service)], nodes=[CanvasNode(0, 0)])
        topology.write_text(serialize_canvas(canvas), encoding="utf-8")
        library_path = ""
    else:
        topology, library = product
        for source in (topology, library):
            target = directory / source.name
            if source.resolve() != target.resolve():
                shutil.copy2(source, target)
        library_path = f"rest-route/{library.name}"
    add("map_rest_service", quoted(service), quoted(f"rest-route/{topology.name}"), quoted(library_path))
    for route in data["rest_routes"]:
        interface = route["interface"]
        address, local_port = interface["loopback"].rsplit(":", 1)
        if not ipaddress.ip_address(address).is_loopback or not 1 <= int(local_port) <= 65535:
            raise ValueError(f"{route['chip']}: expected a localhost endpoint")
        add("map_rest_route", int(ipaddress.IPv4Address(interface["ip"])), route["game_port"],
            int(local_port), len(route["manifest"]["endpoints"]))
    for edge in edges:
        work = edge["rest_work"]
        direction = work["direction"]
        card = work["card"]
        ends = (card, service) if direction == "request" else (service, card)
        if direction not in ("request", "reply") or (edge["a"], edge["b"]) != ends or edge["keep"]:
            raise ValueError(f"{edge['identity']}: invalid RestRoute FIFO")
        add("map_rest_wire", quoted(card), direction, int(edge["slots"]))


def _stage_law_table(table, package):
    package.mkdir(exist_ok=True)
    lines = []
    for line in table.read_text(encoding="utf-8").splitlines():
        if line.startswith("class "):
            source = table.parent / line.removeprefix("class ")
            shutil.copy2(source, package / source.name)
            line = f"class ./{source.name}"
        elif line.startswith("stage "):
            stage, clock, steps, batch, law = line.split(maxsplit=4)
            source = table.parent / law
            law_rows = []
            for record in source.read_text(encoding="utf-8").splitlines():
                if record.startswith("dll "):
                    binary = source.parent / record.removeprefix("dll ")
                    shutil.copy2(binary, package / binary.name)
                    record = f"dll ./{binary.name}"
                law_rows.append(record)
            (package / source.name).write_text("\n".join(law_rows) + "\n", encoding="utf-8")
            line = f"{stage} {clock} {steps} {batch} ./{source.name}"
        lines.append(line)
    destination = package / table.name
    destination.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return destination


def _map_state_place(data):
    """The map machine's MapState table, as a cable end's place: the chip's table on its machine, "<machine>/<chip>"."""
    circuit = data["map_machine"]["circuit"]
    chip, = (chip for card in circuit["boards"] for chip in card["chips"]
             if chip["kind"] == "nodus" and chip["settings"].get("class") == "MapState")
    return f"{circuit['name']}/{chip['name']}"


def _cable(add, quoted, source, output, sink, entrance, contract, name=None):
    """A cable the house declares: Nodus lays it by its ends' places and port names (nodus_headless_lay_cable).
    A named cable has a plug the house can pull and reseat."""
    def place(name):   # a table the shell mounts answers to its house name as its identity
        return name if "|" in name else "@" + name
    add("map_cable", quoted(f"{place(source)}.*:{output} > {place(sink)}.*:{entrance}"), quoted(contract),
        *((quoted(name),) if name else ()))


def _package_room_timing(data, source, out, add, quoted):
    if not (timing := data.get("room_timing")):
        return
    from tempfile import TemporaryDirectory
    import pcb
    import timing_card

    card = pcb.machine_from_record(timing["circuit"])
    with TemporaryDirectory(dir=out) as staging:
        product, _ = timing_card.build(card, staging, installed=True)
        destination = _stage_law_table(Path(product["table"]), out / "room-timing")
    add("map_room_timing", quoted(timing["clock"]), quoted(timing["card"]),
        quoted(timing["room"]), quoted(destination.relative_to(out).as_posix()))
    # The House Clock's cables (machines/house_clock.cpp's pins, machines/timing_gates.cpp's): the player's place in,
    # the room card's clock out. The house's time faculty, invisible like every board's clock. Clock samples are 16
    # bytes (machines/board_timing_card.h ClockSample).
    clock_contract = "bytes 16 slots 4 medium invisible"
    _cable(add, quoted, _map_state_place(data), "player_place", timing["clock"], "player_place",
           "bytes 8 slots 4 medium invisible")
    _cable(add, quoted, timing["clock"], "room_realtime", timing["card"], "room_realtime", clock_contract)
    if timers := timing.get("desk_timers"):
        if set(timers) != {"integrity", "breakage"}:
            raise ValueError("The Blueprint Desk needs both structural timers")
        for kind in ("integrity", "breakage"):
            timer = timers[kind]
            add("map_desk_timing", kind, quoted(timer["card"]), quoted(timing["desk_room"]), timer["seconds"])
            _cable(add, quoted, timing["clock"], {"integrity": "structural_clock", "breakage": "breakage_clock"}[kind],
                   timer["card"], "room_realtime", clock_contract)
            if product := timer.get("firmware"):
                target = Path("desk-firmware") / kind
                shutil.copytree(source / product, out / target, dirs_exist_ok=True,
                                ignore=shutil.ignore_patterns("compiler-work", "*.pdb", "*.lib"))
                board = data["blueprint_machine"]["structural_cards"][kind]
                add("map_desk_firmware", quoted(board),
                    quoted((target / "nodus-row-tool-product.receipt").as_posix()))


def _package_heavens(heavens, out, add, quoted, cloud_card):
    """The heavens' ephemeris, atmosphere and cloud law tables, and the property's starting place on Earth."""
    from tempfile import TemporaryDirectory
    import atmosphere
    import clouds
    import heavens as heavens_law

    with TemporaryDirectory(dir=out) as staging:
        product = heavens_law.build(heavens_law.machine(), staging)
        destination = _stage_law_table(Path(product["table"]), out / "heavens")
        air = atmosphere.build(Path(staging) / "atmosphere")
        sky = _stage_law_table(Path(air["sky"]["table"]), out / "heavens-sky")
        sunlight = _stage_law_table(Path(air["sunlight"]["table"]), out / "heavens-sunlight")
        cloud = _stage_law_table(Path(clouds.build(Path(staging) / "clouds")["table"]), out / "heavens-clouds")
    add("map_heavens", quoted(destination.relative_to(out).as_posix()), heavens["heading_deg"],
        heavens["latitude_deg"], heavens["longitude_deg"], heavens["rated_sun_sine"])
    add("map_heavens_atmosphere", quoted(sky.relative_to(out).as_posix()),
        quoted(sunlight.relative_to(out).as_posix()), atmosphere.VIEW_STEPS)
    # The cloud board, and the roof station's cloud card it asks (a cabled socket, by its board's identity).
    add("map_heavens_clouds", quoted(cloud.relative_to(out).as_posix()), quoted(cloud_card), clouds.BASE_M)
    # The sky, its texture and the clouds into the sky's object in the house's register (the shell's 'heavens-sky'
    # class), whose changes reach every machine that needs objects: the newest of each, invisible.
    latest = "bytes 8 slots 2 keep 2 type abstract-tensor dtype 16 medium invisible"
    _cable(add, quoted, "Heavens atmosphere", "texture to objects", "heavens-sky", "sky_texture", latest)
    _cable(add, quoted, "Heavens clouds", "sky to objects", "heavens-sky", "sky", latest)
    _cable(add, quoted, "Heavens clouds", "texture to objects", "heavens-sky", "clouds", latest)
    if face := heavens.get("vane_face"):
        add("weather_vane", *face, heavens["heading_deg"], heavens["latitude_deg"], heavens["longitude_deg"])


def _package_render_timing(data, out, add, quoted):
    if not (timing := data.get("render_timing")):
        return
    from tempfile import TemporaryDirectory
    import pcb
    import timing_card

    card = pcb.machine_from_record(timing["circuit"])
    with TemporaryDirectory(dir=out) as staging:
        product, _ = timing_card.build(card, staging, installed=True)
        destination = _stage_law_table(Path(product["table"]), out / "render-timing")
    add("map_render_timing", quoted(timing["card"]), quoted(destination.relative_to(out).as_posix()))


def _package_render_cables(data, camera, phong, add, quoted):
    """Lay the seated camera fibers and the Phong chassis's timing ribbon."""
    timing = data.get("render_timing", {})
    card = timing.get("card")
    status = "bytes 8 slots 2 type abstract-tensor dtype 16 medium fiber"
    orders = "bytes 40 slots 4 medium fiber"
    ribbon = "bytes 40 slots 4 medium ribbon"
    if frame_link := timing.get("frame_link"):
        camera_body = camera.removesuffix(".main")
        phong_body = phong.removesuffix(".main")
        fiber = {part["jacket"].rpartition("/")[2]: part for part in data["fiber_backbone"]}
        leads = {part["part"]: part for part in data["inventory_parts"] if part.get("lead")}
        for name, output_pin, sink, input_pin, suffix, size, data_type in (
                ("camera_status", "status", phong, "camera", "camera.flange", 8, " type abstract-tensor dtype 16"),
                ("frame_orders", "frame_orders", card, "request", "render_request.flange", 40, "")):
            line = fiber.get(name, {})
            jacket = line.get("jacket", "")
            plug = jacket + ".tx"
            policy = line.get("fifo", {})
            members = leads.get(plug, {}).get("members", ())
            if (line.get("from") != f"{camera_body}.{output_pin}.flange" or
                    line.get("to") != f"{phong_body}.{suffix}" or
                    line.get("transport") != "nodus-fifo" or
                    jacket not in members or jacket + ".rx" not in members or
                    policy.get("keep") != 0 or policy.get("slots", 0) < 1):
                raise ValueError(f"Render cable {name} needs its fitted LC plugs and FIFO")
            add("map_view_fiber", quoted(name), quoted(plug), policy["slots"], policy["keep"])
            _cable(add, quoted, camera, output_pin, sink, input_pin,
                   f"bytes {size} slots {policy['slots']}{data_type} medium fiber", name)
        if (frame_link.get("from") != f"{card}.J_IO" or
                frame_link.get("to") != f"{phong_body}.frame_header" or
                frame_link.get("transport") != "ribbon" or
                frame_link.get("jacket") != f"{phong_body}.frame_ribbon.run_0" or
                (policy := frame_link.get("fifo", {})).get("keep") != 0 or policy.get("slots", 0) < 1):
            raise ValueError("The render timing card's ribbon must terminate at the Phong frame input")
        _cable(add, quoted, card, "frame", phong, "frame",
               f"bytes 40 slots {policy['slots']} medium ribbon")
        return
    # Retain the routes in property manifests exported before the harness was fitted.
    _cable(add, quoted, camera, "status", phong, "camera", status)
    if card:
        _cable(add, quoted, camera, "frame_orders", card, "request", orders)
        _cable(add, quoted, card, "frame", phong, "frame", ribbon)
    else:
        _cable(add, quoted, camera, "frame_orders", phong, "frame", orders)


def _package_tone_tables(data, out, table, add, quoted):
    placed = data.get("tone_generators", ())
    if not placed or table is None:
        return
    destination = _stage_law_table(table, out / "tone-generator")
    for board in placed:
        placement = board["board"]
        owner = placement.rsplit("/", 1)[0]
        chip, = (chip for card in board["circuit"]["boards"] for chip in card["chips"]
                 if chip["source"] == "crt_tone_source.oscillator")
        inputs = {pin["name"] for pin in chip["pins"] if pin["direction"] == "in"}
        add("map_tone", quoted(owner), quoted(placement), quoted(destination.relative_to(out).as_posix()))
        regions = [region for region in data["faceplates"][owner]
                   if region.get("board_control", {}).get("placement") == placement]
        if {region["board_control"]["pin"] for region in regions} != inputs:
            raise ValueError(f"{placement}: tone faceplate differs from its PCB contacts")
        for region in regions:
            add("map_tone_control", quoted(owner), quoted(region["board_control"]["pin"]),
                quoted(region["setting"]), region.get("control_step", 1), len(region.get("control_positions", ())))


def _package_house_electrical(electric, native, out, add, quoted):
    if electric["schema"] != "house-electrical-v1":
        raise ValueError("Invalid house electrical service contract")
    for role, kernel in electric["kernels"].items():
        name=Path(kernel["library"]).name
        library=native/name
        if library != out/name:
            shutil.copyfile(library,out/name)
        add("house_power_kernel",role,quoted(name),quoted(kernel["entry"]))
        for field,value in kernel["inputs"].items():
            add("house_power_input",role,field,value)
        for field in kernel["outputs"]:
            add("house_power_output",role,field)
        for output,source in kernel.get("passthrough",{}).items():
            add("house_power_passthrough",role,output,source)
    add("house_power_service",electric["utility_amps"])
    for panel in electric["panels"]:
        add("house_power_panel",panel["id"],quoted(panel["label"]),*panel["position"],
            *panel["half"],*panel["normal"],panel["amps"])
        if panel.get("service_only"):
            add("house_power_direct",panel["id"])
    by_panel = {p["id"]:"utility" for p in electric["panels"] if p.get("service_only")}
    for feeder in electric.get("feeders",()):
        if feeder["panel"]:
            if feeder["panel"] in by_panel:
                raise ValueError("Panel has more than one supply")
            by_panel[feeder["panel"]] = feeder["id"]
        elif not feeder.get("capped") or not feeder.get("termination"):
            raise ValueError("Unterminated panel feed")
        cable = feeder.get("cable", {})
        loop = sum(c["resistance_ohm"] for c in cable.get("conductors", ())
                   if c["service_role"] in ("line", "neutral"))
        add("house_power_feeder",quoted(feeder["id"]),quoted(feeder["label"]),
            quoted(feeder["panel"]),feeder["feed"],loop,
            quoted(cable.get("gauge","")), quoted(cable.get("insulation","")), cable.get("cable_length_m",0.))
    for device in electric["controls"]:
        add("house_power_control",device["id"],quoted(device["label"]),*device["position"],
            *device["half"],*device["normal"])
    for branch in electric["branches"]:
        add("house_power_branch",quoted(branch["id"]),quoted(branch["label"]),branch["panel"],
            quoted(branch["room"]),by_panel[branch["panel"]] if by_panel else branch["feed"],branch["amps"],branch["meter_w"],quoted(branch["card"]))
        if branch.get("gfci"):
            add("house_power_gfci",quoted(branch["id"]),branch["gfci"])
    for scope, branch in electric["light_branches"].items():
        add("house_power_light",quoted(scope),quoted(branch))
    for transformer in electric.get("transformers", ()):
        add("house_power_transformer",quoted(transformer["id"]),quoted(transformer["room"]),
            quoted(transformer["branch"]),*transformer["position"],*transformer["half"],*transformer["normal"],
            transformer["rated_v"],transformer["rated_a"],transformer["efficiency"],quoted(transformer["card"]))
    for rack in electric.get("racks", ()):
        add("house_power_rack", quoted(rack["id"]), quoted(rack["branch"]))
        for field,value in rack["parameters"].items():
            add("house_power_rack_parameter", quoted(field), value)
        for outlet in rack["outlets"]:
            add("house_power_rack_outlet", outlet["index"], quoted(outlet["owner"]), outlet["admittance"])


def _package_sodium_luminaires(data, out, add, quoted):
    lamps = data.get("sodium_luminaires", ())
    if not lamps:
        return
    import sys
    engine = Path(os.environ.get("ENGINE_TOY_ROOT", Path(__file__).resolve().parents[3]/"engine_toy"))
    sys.path.insert(0, str(engine))
    from light_thermal import _compile
    from sodium_lamp_law import stage_laws

    directory = out/"sodium-luminaire"
    for stage, equations in stage_laws().items():
        product = _compile(equations, "sodium_s55_"+stage, directory/stage)
        add("map_sodium_law", quoted(stage), quoted(product.library_path.relative_to(out).as_posix()),
            quoted(product.name), len(product.input_names), *map(quoted, product.input_names),
            len(product.output_names), *map(quoted, product.output_names))
    for lamp in lamps:
        add("map_sodium_luminaire", quoted(lamp["group"]), quoted(lamp["profile"]), quoted(lamp["branch"]),
            quoted(lamp["room"]), *lamp["sensor"])
        for name, value in lamp["law"]["params"].items():
            add("map_sodium_parameter", quoted(lamp["group"]), quoted(name), value)


def _package_projectile_boards(data, out, products, add, quoted):
    boards=data.get("projectile_boards", ())
    if not boards:
        return
    import sys
    engine=Path(os.environ.get("ENGINE_TOY_ROOT",Path(__file__).resolve().parents[3]/"engine_toy"))
    sys.path.insert(0,str(engine))
    from projectile_machine import write_controller,write_flight_profiles,write_projectile_clock
    from projectiles import ProjectileField
    from projectile_laws import compile_law
    kinds={entry["kind"]:entry for entry in boards}
    if len(boards)!=5 or set(kinds)!={"trigger","trajectory","impact","tumble","area"}:
        raise ValueError("The projectile controller needs its five placed boards")
    batch=kinds["trigger"]["batch"]
    if not isinstance(batch,int) or batch<2 or any(b["batch"]!=batch for b in boards):
        raise ValueError("The projectile boards must share a batch width")
    directory=write_controller(out/"projectile",batch)
    add("map_projectile_trigger_board",quoted(kinds["trigger"]["board"]),quoted("projectile/trigger.settings"))
    terminal_profiles=write_flight_profiles(directory,data.get("material_physics",{}),
                                            max_flight_s=ProjectileField.max_flight_s)
    add("map_projectile_flight_settings",quoted("projectile/flight.settings"))
    for name,key,profile in terminal_profiles:
        add("map_projectile_material",quoted(name),quoted(key),profile.toughness_j_m3,
            profile.yield_strength_pa,profile.hardness_pa,profile.density_kg_m3,profile.ductility,
            profile.ricochet_angle_deg,int(profile.shell_wall_m is not None),profile.shell_wall_m or 0.)
    for kind in ("trajectory","impact","tumble","area"):
        declaration=kinds[kind]
        chip,=(chip for board in declaration["circuit"]["boards"] for chip in board["chips"] if chip["kind"]=="sympy")
        law=chip["name"]
        add("map_projectile_law_board",quoted(declaration["board"]),quoted(kind),quoted(law),batch,
            quoted(f"projectile/{law}.class.txt"),quoted("projectile/batch.settings"))
        expected_inputs={pin["name"] for pin in chip["pins"] if pin["direction"]=="in"}
        expected_outputs={pin["name"] for pin in chip["pins"] if pin["direction"]=="out"}
        for width in (1,batch):
            target=directory/f"{kind}-b{width}"
            target.mkdir(parents=True,exist_ok=True)
            if products is None:
                product=compile_law(law,target,batch=width)
                manifest=Path(product["manifest"])
            else:
                folder=products/(f"{law}-b1" if width==1 else f"{kind}-b{width}")
                manifest=folder/f"{law}.law-row.txt"
            rows=manifest.read_text(encoding="utf-8").splitlines()
            if not rows or rows[0]!="nodus.cpu-law-row.v1":
                raise ValueError(f"Invalid projectile law manifest {manifest}")
            fields={}; inputs=[]; outputs=[]; aliases=[]
            for line in rows[1:]:
                key,_,value=line.partition(" ")
                if key in ("input","output"):
                    index,feed,column,role=value.split()
                    if int(index)!=len(inputs)+len(outputs) or index!=feed or role!="sample":
                        raise ValueError(f"Invalid projectile law buffer {line}")
                    (inputs if key=="input" else outputs).append(column)
                elif key=="passthrough":
                    aliases.append(tuple(value.split()))
                elif key in ("law","dll","entry","batch"):
                    fields[key]=value
                else:
                    raise ValueError(f"Unsupported projectile law declaration {line}")
            if fields.get("law")!=law or int(fields["batch"])!=width or set(inputs)!=expected_inputs or \
                set(outputs)|{name for name,_ in aliases}!=expected_outputs:
                raise ValueError(f"Projectile law product does not match {law} board pins")
            source=manifest.parent/Path(fields["dll"]).name
            dll=target/source.name
            if source.resolve()!=dll.resolve():
                _package_static_file(source,dll)
            add("map_projectile_kernel",quoted(law),width,quoted(dll.relative_to(out).as_posix()),
                quoted(fields["entry"]),len(inputs),*map(quoted,inputs),len(outputs),*map(quoted,outputs),
                len(aliases),*(f"{quoted(dst)} {quoted(src)}" for dst,src in aliases))

    ray_product = Path(products) / "posed-ray" if products is not None else None
    if ray_product is not None and ray_product.is_dir():
        import ast
        import inspect
        from engine_rays import RayMesh, ray_triangle_columns

        manifest = json.loads((ray_product/"nodus-row-tool-product.json").read_text(encoding="utf-8"))
        receipt = ray_product/"nodus-row-tool-product.receipt"
        if (manifest.get("schema") != "nodus-turing-row-tool-product-v1"
                or not manifest.get("loadable") or manifest.get("backend") != "llvm"
                or manifest.get("row_entry") != "ray_triangle_columns" or not receipt.is_file()):
            raise ValueError("The posed projectile query requires a compiled native ray-row receipt")
        authored = ast.parse((ray_product/"authored-source.py").read_text(encoding="utf-8"))
        actual = next(node for node in authored.body
                      if isinstance(node, ast.FunctionDef) and node.name == "ray_triangle_columns")
        expected = ast.parse(inspect.getsource(ray_triangle_columns)).body[0]
        if ast.dump(actual) != ast.dump(expected):
            raise ValueError("The posed projectile row does not retain the actual Engine Sim ray law")
        columns = manifest["columns"]
        width = columns[0]["shape"][0]
        declarations = [
            *[(name, "input", "f64", [width,3]) for name in ("v0","e1","e2")],
            *[(name, "input", "f64", [3]) for name in ("origin","direction")],
            ("t_min","input","f64",[]),
            ("t","output","f64",[width]),("mask","output","bool",[width]),
        ]
        if (not isinstance(width,int) or width<1 or
              [(column["name"],column["role"],column["dtype"],column["shape"])
               for column in columns] != declarations):
            raise ValueError("The posed projectile ray row has the wrong column ABI")
        target = directory/"posed-ray"
        shutil.copytree(ray_product,target,dirs_exist_ok=True,
                        ignore=shutil.ignore_patterns("compiler-work","*.pdb","*.lib"),
                        copy_function=_package_static_file)
        t_min = inspect.signature(RayMesh.hits).parameters["t_min"].default
        add("map_projectile_ray_product",
            quoted((target/receipt.name).relative_to(out).as_posix()),width,repr(float(t_min)))
        write_projectile_clock(directory)
        add("map_projectile_clock_settings",quoted("projectile/clock.settings"))

        classification_product = Path(products)/"impact_classification_columns"
        if classification_product.is_dir():
            from ballistics import impact_classification_columns
            name="impact_classification_columns"
            manifest=json.loads((classification_product/"nodus-row-tool-product.json").read_text(encoding="utf-8"))
            receipt=classification_product/"nodus-row-tool-product.receipt"
            authored=ast.parse((classification_product/"authored-source.py").read_text(encoding="utf-8"))
            expected=ast.parse(inspect.getsource(impact_classification_columns)).body[0]
            actual=next(node for node in authored.body if isinstance(node,ast.FunctionDef) and node.name==name)
            inputs=list(inspect.signature(impact_classification_columns).parameters)
            outputs=[("mode","i64"),("perforated","bool"),("ricocheted","bool"),
                     *[(column,"f64") for column in ("penetration_depth","energy_spent","fluid_energy_after",
                       "speed_after","yaw_after","tumble_after","integrity_after")],("disrupted","bool")]
            columns=[(column["name"],column["role"],column["dtype"],column["shape"]) for column in manifest["columns"]]
            if (manifest.get("schema")!="nodus-turing-row-tool-product-v1" or not manifest.get("loadable")
                    or manifest.get("backend")!="llvm" or manifest.get("row_entry")!=name or not receipt.is_file()
                    or ast.dump(actual)!=ast.dump(expected)
                    or columns!=[(column,"input","f64",[]) for column in inputs]
                            +[(column,"output",dtype,[]) for column,dtype in outputs]):
                raise ValueError("The native projectile classification product does not match the authored law")
            target=directory/name
            shutil.copytree(classification_product,target,dirs_exist_ok=True,
                            ignore=shutil.ignore_patterns("compiler-work","*.pdb","*.lib"),
                            copy_function=_package_static_file)
            add("map_projectile_classification_product",quoted((target/receipt.name).relative_to(out).as_posix()))

        preparation_product=Path(products)/"prepare_impact_geometry_columns-v3"
        if preparation_product.is_dir() and (preparation_product/"nodus-row-tool-product.receipt").is_file():
            import ballistics
            import engine_rays
            name="prepare_impact_geometry_columns"
            manifest=json.loads((preparation_product/"nodus-row-tool-product.json").read_text(encoding="utf-8"))
            receipt=preparation_product/"nodus-row-tool-product.receipt"
            authored=ast.parse((preparation_product/"authored-source.py").read_text(encoding="utf-8"))
            functions=[getattr(ballistics,function) for function in ("resisting_thickness_columns","impact_path_lengths",
                "impact_incidence","impact_direction_after","_dot","_unit","_reflect")]
            functions.extend((engine_rays.impact_path_from_ray,engine_rays.prepare_impact_geometry_columns))
            actual={node.name:node for node in authored.body if isinstance(node,ast.FunctionDef)}
            expected={function.__name__:ast.parse(inspect.getsource(function)).body[0] for function in functions}
            inputs=[("crossed_m","f64",[]),("segment_direction","f64",[3]),("projectile_velocity","f64",[3]),
                ("normal","f64",[3]),("has_shell","bool",[]),("shell_wall_m","f64",[])]
            outputs=[(column,"f64",[]) for column in ("resisting","fluid_path","incidence_cos","incidence_angle",
                "direction_x","direction_y","direction_z","reflected_x","reflected_y","reflected_z")]
            columns=[(column["name"],column["role"],column["dtype"],column["shape"]) for column in manifest["columns"]]
            if (manifest.get("schema")!="nodus-turing-row-tool-product-v1" or not manifest.get("loadable")
                    or manifest.get("backend")!="llvm" or manifest.get("row_entry")!=name
                    or actual.keys()!=expected.keys() or any(ast.dump(actual[key])!=ast.dump(node) for key,node in expected.items())
                    or columns!=[(column,"input",dtype,shape) for column,dtype,shape in inputs]
                            +[(column,"output",dtype,shape) for column,dtype,shape in outputs]):
                raise ValueError("The native projectile preparation product does not match the authored ray and impact laws")
            target=directory/name
            shutil.copytree(preparation_product,target,dirs_exist_ok=True,
                            ignore=shutil.ignore_patterns("compiler-work","*.pdb","*.lib"),
                            copy_function=_package_static_file)
            add("map_projectile_preparation_product",quoted((target/receipt.name).relative_to(out).as_posix()))


def _package_mv_backbone(data, out, add, quoted):
    """The estate's 12.47 kV backbone: its port law and compiled solve (engine_toy mv_backbone_model), and the
    city's source at its service point."""
    if not (record := data.get("mv_backbone")) or not record.get("spans"):
        return
    turing = Path(__file__).resolve().parents[2]
    engine = Path(os.environ.get("ENGINE_TOY_ROOT", turing.parent / "engine_toy"))
    sys.path.insert(0, str(engine))
    try:
        import mv_backbone_model
        package = mv_backbone_model.write_package(record, out / "mv-backbone")
    finally:
        sys.path.pop(0)
    add("map_mv_backbone", quoted(package.relative_to(out).as_posix()))
    # Which building each transformer serves: the shell gives each building under its own can its own power
    # machine below it.
    for transformer in record.get("transformers", ()):
        if transformer.get("serves"):
            add("map_mv_serves", quoted(transformer["id"]), quoted(transformer["serves"]))
    city = record.get("city", {})
    add("map_mv_city", float(record["line_kv"]), float(city.get("short_circuit_mva", 100.)),
        float(city.get("x_over_r", 10.)))


def _package_static_file(source, destination):
    """Share immutable package inputs on the same drive, including across install moves."""
    destination = Path(destination)
    pending = destination.with_name(destination.name+".packaging")
    pending.unlink(missing_ok=True)
    try:
        try:
            os.link(source,pending)
        except OSError:
            shutil.copy2(source,pending)
        pending.replace(destination)
    finally:
        pending.unlink(missing_ok=True)
    return os.fspath(destination)


def write_browser_render_scene(lines, destination: Path) -> None:
    """Publish the authored raster inputs without the house's machine graph."""
    raster_records = {
        "nodus.machine-studio-property.v1", "sun", "emissive_light", "grouped_emissive_light",
        "material", "vertices", "instance", "emitter_surface", "mesh_detail",
        "minimum", "maximum", "phong_led", "light_mesh_center", "lab_tv", "hdr_monitor",
        "blueprint_screen", "wall_projector", "monitor", "monitor_roster", "light_profile_display",
        "map_avatar_pose", "resident", "studio_set", "light_pose",
    }
    with destination.open("w", encoding="utf-8", newline="\n") as stream:
        for line in lines:
            if line.partition(" ")[0] in raster_records:
                stream.write(line + "\n")


def _package_avatar_reward(out, manifest, add, quoted):
    """Install the certified game-design reward CPU product once for all carriers."""
    manifest=Path(manifest).resolve()
    product=json.loads(manifest.read_text(encoding="utf-8"))
    inputs=("alive","confirmed_hits","discount","future_value","hit_penalty","hit_reward",
            "received_hits","seconds","survival_rate")
    outputs=("step_reward","training_target")
    library=Path(product["library"])
    if (tuple(product["inputs"])!=inputs or tuple(product["outputs"])!=outputs or
        not product["entry"] or library.is_absolute() or library.name!=str(library)):
        raise ValueError("Avatar reward product does not match the authored law ABI")
    package=out/"avatar-reward"
    package.mkdir(parents=True,exist_ok=True)
    target=package/library
    shutil.copyfile(manifest.parent/library,target)
    shutil.copyfile(manifest,package/"avatar-reward-product.json")
    add("map_avatar_reward_law",quoted(target.relative_to(out).as_posix()),quoted(product["entry"]),
        len(inputs),*map(quoted,inputs),len(outputs),*map(quoted,outputs))


def _package_plants(plantings, owners, next_pose, out, product, add):
    """Two poses a plant segment (its stem and its leaf), and the records its table is laid from (engine_toy plant_objects.py)."""
    turing = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(Path(os.environ.get("ENGINE_TOY_ROOT", turing.parent / "engine_toy"))))
    try:
        import plant_law
        import plant_objects

        package = out / "plant-law"
        if product is None:
            plant_law.compile_law(package)
        else:
            package.mkdir(parents=True, exist_ok=True)
            manifest = json.loads((Path(product) / "plant-law-product.json").read_text(encoding="utf-8"))
            for name in ("plant-law-product.json", manifest["library"]):
                shutil.copyfile(Path(product) / name, package / name)
        lines = [plant_objects.law_record(package, base=out)]
        for planting in plantings:
            poses = {}
            for p, plant in enumerate(planting["plants"]):
                for k, segment in enumerate(plant):
                    for body in ("stem", "leaf"):
                        if taken := [part for part in segment[body] if part in owners]:
                            raise ValueError(f"Plant parts that already move: {taken[:3]}")
                        poses[p, k, body] = next_pose
                        owners.update(dict.fromkeys(segment[body], next_pose))
                        next_pose += 1
            lines += plant_objects.records(planting["owner"], [(-1, plant) for plant in planting["plants"]],
                                           lambda *key: poses[key], **planting.get("care", {}))
        for line in lines:
            add(*line.split(" ", 1))
    finally:
        sys.path.pop(0)
    return next_pose


def _package_photo_desk(data, add, quoted):
    """The Bright Studio's photo desk (engine_toy/photo_desk.py): its card, its studio's free floor and set, the lens
    that stands there, and every monitor glass a row can draw on, all in the house's metres."""
    if desk := data.get("photo_desk"):
        add("map_photo_desk", quoted(desk["board"]))
        add("photo_room", *(desk["room"][key] for key in (
            "floor", "ceiling", "left", "right", "back", "front", "stage_x", "stage_z", "table_height",
            "table_width", "table_depth", "aside_x", "aside_z")))
        if lens := desk.get("lens"):
            add("photo_lens", *(lens[key] for key in (
                "shortest_mm", "longest_mm", "gate_width_mm", "gate_height_mm", "nearest_m")))
    for lamp in data.get("studio_lamps", ()):
        add("studio_lamp", json.dumps(lamp["group"]), json.dumps(lamp["profile"]), lamp["full"], lamp["level"])
    for laser in data.get("studio_lasers", ()):
        add("photo_laser", quoted(laser["group"]), quoted(laser["room"]), quoted(laser["profile"]), laser["gain"],
            *laser["face_m"], *laser["direction"], laser["diameter_m"])
    if rack := data.get("photo_rack"):          # its card, then each switch's lamp and the sync output that fires it
        add("map_photo_rack", quoted(rack["board"]))
        for lamp in rack["lamps"]:
            add("photo_rack_lamp", json.dumps(lamp["group"]), lamp["output"])
        for group, channel in rack.get("fresnel_channels", {}).items():
            add("photo_rack_fresnel", quoted(group), channel)
    for camera in data.get("camera_wifi", ()):  # the card its spool runs on, and whether the player carries it
        add("map_camera_wifi", quoted(camera["owner"]), quoted(camera["board"]), int(camera["carried"]))
    if units := data.get("photo_settings"):     # the rack's control units, and the cameras their selector names
        for unit in units["units"]:
            add("map_photo_settings", quoted(unit["board"]), quoted(unit["selector"]))
            for control in unit["controls"]:
                positions = control["positions"]
                add("photo_setting", quoted(unit["board"]), quoted(control["field"]), quoted(control["name"]),
                    control["start"], *control["range"], int(control["whole"]), len(positions),
                    *(json.dumps(json.dumps(value)) for value in positions))
            for knob in unit["knobs"]:          # turned as the diagnostic bench's knobs are
                add("map_bench_scalar", quoted(unit["board"]), quoted(knob["identity"]), quoted(knob["field"]),
                    knob["step"], knob["kind"])
        for camera in units["cameras"]:
            add("photo_setting_camera", quoted(camera))
    for screen in data.get("panel_screens", ()):
        add("panel_screen", quoted(screen["identity"]), *screen["center"], *screen["right"], *screen["up"],
            *screen["half"], *screen["pixels"], quoted(screen.get("shows", "")))


def _package_spectral_camera(out, add, quoted):
    source_dir = Path(__file__).resolve().parents[2] / "examples" / "meowdoku"
    folder = out / "spectral-camera"
    folder.mkdir(exist_ok=True)
    cards = (
        ("house_camera_exposure", "camera.spectral", "Studio spectral exposure",
         "live_studio_hdr", "shutter", "completed HDR"),
        ("house_hdr_retouch", "hdr.retouch", "Marble Studio HDR retouch",
         "retouch_photo", "completed HDR", "image"),
        ("house_fresnel_chips", "fresnel.chips", "Studio Fresnel chips",
         "drive_fresnels", "drives", "filament state"),
    )
    descriptors = []
    for module, identity, label, call, input_pin, output_pin in cards:
        source = source_dir / f"{module}.py"
        if not source.is_file():
            raise FileNotFoundError(source)
        descriptor = folder / f"{module}.pyrow"
        descriptor.write_text("\n".join((
            "NODUSPYROW 2", "MODE INTERPRETED", f'TOOL_ID "nodus.studio.{identity}"',
            f"TOOL_NAME {quoted(label)}", f"SOURCE {quoted(source.as_posix())}",
            f'MODULE "_nodus_{module}"', f"CALLABLE {quoted(call)}",
            f"INPUT {quoted(input_pin)} bytes", f"OUTPUT {quoted(output_pin)} bytes",
        )) + "\n", encoding="utf-8")
        descriptors.append(quoted(descriptor.relative_to(out).as_posix()))
    add("map_studio_spectral_photo", *descriptors)


def _package_studio_units(units, placements, assets, light_scopes, owners, shifted_controls, next_pose, add, quoted):
    """One pose a movable studio unit, and the light groups that move with it.  A pose is relative: identity is as built."""
    unit_poses = set()
    for unit in units:
        if taken := [part for part in unit["members"] if part in owners]:
            raise ValueError(f"Studio unit {unit['unit']} has parts that already move: {taken[:3]}")
        add("studio_set", quoted(unit["unit"]), next_pose, *unit["at"], unit["yaw_deg"])
        owners.update(dict.fromkeys(unit["members"], next_pose))
        # a face control names its pose in its own face_control line
        shifted_controls.update(dict.fromkeys(unit["members"], next_pose))
        unit_poses.add(next_pose)
        next_pose += 1
    if not units:
        return next_pose
    pbr = assets["materials"]["pbr"]
    stride = pbr["floats_per_record"]
    groups = {}
    # The same emitting meshes and group names as _package_emissive_lights.
    for _, _, name, part, _, _, *details in placements:
        material = assets["material_index"][name]
        if part == "@resident":
            continue
        scope = details[3] if len(details) > 3 else None
        if scope in light_scopes:      # a named photographic emitter (house_power_light)
            groups.setdefault(scope, set()).add(owners.get(part, 0))
        if any(value > 0 for value in pbr["data"][material*stride+8:material*stride+11]):
            group = details[5] if len(details) > 5 else scope
            groups.setdefault(group or "House", set()).add(owners.get(part, 0))
    for group, poses in groups.items():
        if not poses & unit_poses:
            continue
        if len(poses) != 1:
            raise ValueError(f"Light group {group} is split between poses {sorted(poses)}")
        # json.dumps: the light lines' own spelling of a group
        add("light_pose", json.dumps(group), *poses)
    return next_pose


def _package_studio_cords(cords, owners, next_pose, add, quoted):
    """Two poses a stand's floor cord, one for each of its straight runs: the photo desk lays the cord to where the stand is."""
    for cord in cords:
        first = next_pose
        for link in cord["links"]:
            if not link or any(part in owners for part in link):
                raise ValueError(f"The floor cord of {cord['stand']} is empty or already moves")
            owners.update(dict.fromkeys(link, next_pose))
            next_pose += 1
        if next_pose != first + 2:
            raise ValueError(f"The floor cord of {cord['stand']} needs two links")
        add("studio_cord", quoted(cord["stand"]), first, first + 1, *cord["anchor"], *cord["foot"], *cord["elbow"])
    return next_pose


def _package_avatar_poses(data, owners, next_pose, add, avatar_bodies=None):
    """Reserve projector-owned body resources for MapState's actual occupant slots."""
    resident = data.get("resident", {}).get("placement")
    occupants = data.get("map_occupants", ())
    if not resident or resident not in owners or not occupants or not data.get("map_machine"):
        return next_pose
    state_chip, = (chip for board in data["map_machine"]["circuit"]["boards"] for chip in board["chips"]
                   if chip["kind"] == "nodus" and chip["settings"].get("class") == "MapState")
    capacity = state_chip["settings"]["occupants"]["capacity"]
    if len(occupants) > capacity:
        raise ValueError("Avatar bodies exceed the map's occupant slots")
    projector = data["resident_rack"]["avatar_projector"].rsplit("/", 1)[0]
    body = [placement for placement in data["placements"] if placement[3] == resident]
    if not body:
        raise ValueError("The Avatar Projector has no authored body mesh")
    for slot in range(capacity):
        person = occupants[slot] if slot < len(occupants) else None
        if person and person["identity"] == "Resident":
            continue  # The existing Resident pose carries yaw and stance already.
        owner = f"@avatar-slot/{slot}"
        owners[owner] = next_pose
        add("map_avatar_pose", slot, next_pose, int(bool(person and person.get("local_player"))))
        next_pose += 1
        if avatar_bodies is not None:
            roster = iter(avatar_bodies.items())
            name, member_mesh = next(roster)
            _place_avatar_body(data, projector, name, slot, owner, member_mesh)
            for variant, (name, meshes) in enumerate(roster):
                guest_owner = f"@avatar-slot/{name}/{slot}"
                owners[guest_owner] = next_pose
                add("map_avatar_guest_pose", slot, variant, next_pose)
                next_pose += 1
                _place_avatar_body(data, projector, name, slot, guest_owner, meshes)
            continue
        for placement in body:
            # Share the exact geometry ranges. Only the pose, presentation group,
            # and resource identity differ. The slot's room belongs to MapState.
            copy = list(placement)
            copy[3] = owner
            copy[11] = owner
            copy[14] = f"{projector}/body-slot-{slot}/{placement[14].rsplit('/', 1)[-1]}"
            data["placements"].append(copy)
    return next_pose


def _place_avatar_body(data, projector, name, slot, owner, meshes):
    for offset, count, material, region in meshes:
        # Match the Resident's existing hit and circulation declarations for
        # the shared humanoid regions. Decorative tails have no such binding.
        region_name = f"resident-avatar.{region}" if region else "presentation"
        identity = f"{projector}/body-slot-{slot}/{name}/{material}/{region_name}"
        data["placements"].append([
            offset, count, material, owner, ((1,0,0),(0,1,0),(0,0,1)), (0,0,0),
            -1, 0, None, None, False, owner, [], None, identity, None,
        ])


def _package_avatar_circulation_law(out, add, quoted):
    """Build the shared certified fictional circulation transport product."""
    engine = Path(__file__).resolve().parents[3] / "engine_toy"
    if str(engine) not in sys.path:
        sys.path.insert(0, str(engine))
    from avatar_circulation_law import compile_law
    package = out / "avatar-circulation"
    product = compile_law(package)
    library = Path(product["dll"])
    if product["batch"] != 64 or set(product["outputs"]) != {"transfer", "system_pressure", "is_unconscious"}:
        raise ValueError("Circulation product disagrees with the native transport ABI")
    add("map_avatar_circulation_law", quoted(library.relative_to(out).as_posix()), quoted(product["entry"]),
        len(product["inputs"]), *map(quoted, product["inputs"]), len(product["outputs"]), *map(quoted, product["outputs"]))

def _package_avatar_circulation(data, add, quoted):
    """Retain the one authored body-local conduit network for all avatar poses."""
    regions=set()
    identities=set()
    junctions={}
    for line in data.get("avatar_circulation_lines",()):
        region=line["region"].rsplit("/",1)[-1]
        identity=line["identity"]
        kind=line["class"]
        first,last=line["from"],line["to"]
        a,b=tuple(line["start_m"]),tuple(line["end_m"])
        diameter=float(line["diameter_m"])
        if (region not in data.get("avatar_hit_groups",{}) or not identity or identity in identities
                or kind not in ("arterial","venous","exchange","pump") or not first or not last or first==last
                or len(a)!=3 or len(b)!=3 or not all(math.isfinite(v) for v in (*a,*b,diameter))
                or diameter<=0 or math.dist(a,b)<=0):
            raise ValueError(f"Invalid authored avatar circulation line {identity}")
        for name,point in ((first,a),(last,b)):
            if junctions.setdefault(name,point)!=point:
                raise ValueError(f"Avatar circulation junction {name} has inconsistent coordinates")
        identities.add(identity)
        regions.add(region)
        add("map_avatar_vessel",quoted(region),quoted(identity),quoted(kind),quoted(first),quoted(last),
            diameter,*a,*b)
    if regions and regions!=set(data["avatar_hit_groups"]):
        raise ValueError("Every authored avatar body region needs a circulation binding")
    return regions


def _package_chicken_flock(flock, placements, owners, next_pose, out, learning_table, add, quoted):
    turing = Path(__file__).resolve().parents[2]
    engine = Path(os.environ.get("ENGINE_TOY_ROOT", turing.parent / "engine_toy"))
    nodus = Path(os.environ.get("NODUS_ROOT", turing.parent / "nodus"))
    sys.path.insert(0, str(engine))
    try:
        from chicken_ecology import layout, law_piece
        from chicken_flock import STEP_S, reference_product, write_controller

        hens = len(flock["hens"])
        agents, world = layout(hens)
        members = []
        for hen in flock["hens"]:
            parts = [row[14] for row in placements if len(row)>14 and isinstance(row[14], str)
                     and row[14].startswith(hen["owner"] + "/")]
            if not parts or any(p in owners for p in parts):
                raise ValueError(f"No free mesh group for {hen['owner']}")
            members.append(parts)
        if learning_table is None:
            product = reference_product(out / "chicken-carrier-build", nodus, turing, birds=agents)
            learning_table = Path(product["machine_table"])
        law_piece(world[0])
        descriptor, schema = write_controller(out, hens)
    finally:
        sys.path.pop(0)
    package = out / "chicken-flock" / "carrier"
    shutil.copytree(learning_table.parent, package, dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns("module_library", "*.pdb", "*.lib"))
    add("map_chicken_flock", quoted(flock["carrier"]), quoted((package / learning_table.name).relative_to(out).as_posix()),
        quoted(descriptor.relative_to(out).as_posix()), quoted(schema.relative_to(out).as_posix()),
        STEP_S, int(flock["free_roam"]), agents, *flock["origin_m"])
    for hen, parts in zip(flock["hens"], members, strict=True):
        owners.update(dict.fromkeys(parts, next_pose))
        add("map_chicken_pose", next_pose, *hen["spawn_xz_m"])
        next_pose += 1
    for tool, source in (("nodus", "chicken_flock_in"), ("nodus", "chicken_flock_out"), ("python", "chicken_flock:controller")):
        add("map_chip", quoted(tool), quoted(source))
    return next_pose


def lower_property(manifest: Path, assets_dir: Path, out: Path, *,
                   map_origin: Path | None = None, map_product: Path | None = None,
                   compute_programs: tuple[Path, Path] | None = None,
                   ray_receipt: Path | None = None,
                   rest_route: tuple[Path, Path] | None = None,
                   tone_table: Path | None = None, learning_table: Path | None = None,
                   avatar_learning_table: Path | None = None,
                   chicken_learning_table: Path | None = None,
                   avatar_reward_product: Path | None = None,
                   plant_law: Path | None = None,
                   projectile_products: Path | None = None,
                   standalone_walk: bool = False,
                   spectral_camera: bool = False,
                   avatar_bodies: Path | None = None,
                   pose_owners: dict[str, int] | None = None) -> Path:
    import numpy as np

    manifest, assets_dir, out = (path.resolve() for path in (manifest, assets_dir, out))
    data = json.loads(manifest.read_text(encoding="utf-8"))
    machine_faults, fault_parts = _machine_faults(data.get("machine_health", ()))
    if tone_table is None and data.get("tone_table"):
        tone_table=manifest.parent/data["tone_table"]
    shop = data.get("property_services", {}).get("engine_shop")
    if shop:
        data["placements"].extend(shop["output_mesh"])
    blueprint = data.get("blueprint_machine")
    projector = blueprint and blueprint.get("wall_projector")
    view_rack = data.get("view_rack")
    phong_glyphs = data.get("phong_glyphs")
    walk = data["walk"]
    for lamp in data.get("sodium_luminaires", ()):
        if lamp["room"] not in walk["floor_surfaces"]:
            raise ValueError(f"Unplaced sodium luminaire: {lamp['group']}")
        data.setdefault("geometry_group_rooms", {})[lamp["group"]]=lamp["room"]
    if (data["schema"], walk["schema"]) != ("machine-sim.studio-property.v1", "engine-toy.house-walk-v1"):
        raise ValueError("Expected an enclosed Machine Sim Studio property")
    assets = json.loads((assets_dir / "assets.json").read_text(encoding="utf-8"))
    avatar_templates, avatar_geometry = None, []
    if avatar_bodies is not None:
        if standalone_walk or not all(data.get(key) for key in ("resident", "resident_rack", "map_occupants", "map_machine")):
            raise ValueError("Woodland bodies need the authored House MapState and Avatar Projector")
        from src.compiler.studio_avatar_bodies import prepare_avatar_bodies

        avatar_templates, avatar_geometry = prepare_avatar_bodies(
            avatar_bodies.resolve(), data["float_count"], assets)
    _add_engine_finishes(data.get("engine_finishes", {}), assets)
    if data.get("sodium_luminaires") and "sodium_arc_envelope" not in assets["material_index"]:
        # Append the spectral material from the canonical material exporter.
        # The installed asset table's other row identities are retained.
        from examples.meowdoku.web_export import studio_assets
        canonical=studio_assets()
        source=canonical["material_index"]["sodium_arc_envelope"]
        assets["material_index"]["sodium_arc_envelope"]=assets["materials"]["pbr"]["records"]
        for name, table in assets["materials"].items():
            other=canonical["materials"][name]
            stride=table["floats_per_record"]
            if other["floats_per_record"]!=stride:
                raise ValueError("Sodium emitter material stride differs from installed material catalogue")
            table["data"].extend(other["data"][source*stride:(source+1)*stride])
            table["records"]+=1
    out.mkdir(parents=True, exist_ok=True)
    if fabricated := data.get("fabricated_boards"):
        (out / "fabricated-boards.json").write_text(
            json.dumps(fabricated, indent=1, sort_keys=True) + "\n", encoding="utf-8"
        )
    if data.get("house_plan") == "house-plan.json":
        source = manifest.parent / "house-plan.json"
        if source != out / source.name:
            shutil.copy2(source, out / source.name)
    if product := data.get("emissive_importance_product"):
        shutil.copytree(manifest.parent/product, out/"emissive-importance",
                        dirs_exist_ok=True, ignore=shutil.ignore_patterns("compiler-work", "*.pdb", "*.lib"))
    if data.get("workbench_panels") == "workbench":
        shutil.copytree(manifest.parent/"workbench",out/"workbench",dirs_exist_ok=True)
    if curtains := data.get("curtain_poses"):
        name = "curtain-poses.npz"
        if curtains["file"] != name:
            raise ValueError("Unexpected curtain pose product")
        shutil.copyfile(manifest.parent / name, out / name)
        (out / "curtain-poses.json").write_text(json.dumps(curtains, indent=2),encoding="utf-8")
    if optics := data.get("camera_optics"):
        _package_camera_optics(optics,out)
    if heads := data.get("camera_heads"):
        with (out/"camera-heads.txt").open("w",encoding="utf-8") as target:
            for head in heads:
                pose_firmware = [chip for board in head["circuit"]["boards"] for chip in board["chips"]
                                 if chip["source"] == "nodus.studio.camera.head"]
                if len(pose_firmware) != 1:
                    raise ValueError(f"Camera head {head['board']} needs exactly one pose firmware chip")
                numbers = " ".join(str(value) for value in (*head["eye"],*head["direction"]))
                target.write(f'{json.dumps(head["owner"])} {json.dumps(head["board"])} {numbers}\n')
    # Marble Studio's material program, built from spectral-analyzer here,
    # not read from the web export (studio_phong_shaders.py).
    vert, studio_frag = studio_phong_shaders.studio_sources()
    # Adapt the vertex transport for instancing. The Phong material, emission,
    # optical and shadow evaluations stay in the Studio shader.
    vert = _replace(vert, "void main() {", """layout(location = 8) in mat4 aPlacement;
layout(location = 12) in int aMotion;
uniform samplerBuffer uPoseRows;
void main() {
    int row = aMotion * 4;
    mat4 pose = mat4(texelFetch(uPoseRows, row), texelFetch(uPoseRows, row + 1),
                     texelFetch(uPoseRows, row + 2), texelFetch(uPoseRows, row + 3));
    mat4 model = pose * aPlacement;
    vec4 worldPoint = model * vec4(aPos, 1.0);""")
    vert = vert.replace("uMV  * vec4(aPos, 1.0)", "uMV * worldPoint")
    vert = vert.replace("mat3(uMV) * aNorm", "mat3(uMV * model) * aNorm")
    vert = vert.replace("vPosObj     = aPos", "vPosObj     = worldPoint.xyz")
    vert = vert.replace("uMVP * vec4(aPos, 1.0)", "uMVP * worldPoint")
    vert = _replace(vert, "void main() {", "layout(location=15) in float aEmitterGain;\nflat out float vEmitterGain;\nvoid main() {\n    vEmitterGain = aEmitterGain;")
    light = data.get("compute_rack", {}).get("light")
    if light:
        vert = _replace(vert, "void main() {", """layout(location=14) in int aLightSurface;
uniform vec3 uLightHull, uLightCenter;
uniform float uLightHullAmount;
flat out int vLightSurface;
out vec3 vLightLocal;
void main() {""")
        vert = _replace(vert, "vec4 worldPoint = model * vec4(aPos, 1.0);", """
    vLightSurface = aLightSurface;
    vLightLocal = aPos;
    vec3 hullPoint = aPos;
    if (aLightSurface == 1) {
        vec3 fromCenter = aPos - uLightCenter;
        float angle = atan(fromCenter.y, fromCenter.x);
        hullPoint = uLightCenter + fromCenter * (1.0 + uLightHullAmount*(0.16*sin(3.0*angle+uLightHull.x)
                                                    + 0.09*cos(5.0*angle+uLightHull.y)));
        hullPoint.z += uLightHullAmount*0.007*sin(4.0*angle+uLightHull.z);
    }
    vec4 worldPoint = model * vec4(hullPoint, 1.0);""")
    if phong_glyphs:
        vert = _replace(vert, "void main() {", """layout(location=13) in int aPhongSegment;
uniform int uPhongDigits[30];
uniform int uPhongLedOn;
void main() {""")
        vert = _replace(vert, "vMatId      = aMatId;", """vMatId      = aMatId;
    if (aPhongSegment >= 0 && (uPhongDigits[aPhongSegment/8] & (1 << (aPhongSegment%8))) != 0)
        vMatId = uPhongLedOn;""")
    # Shadow map, transmission and premultiplied glass, as Marble Studio
    # compiles it; the native blend ONE, ONE_MINUS_SRC_ALPHA is that contract.
    frag = studio_frag
    # The property sun uses the same directional adaptation as
    # studioPhongDirectionalSource() in studio_phong_lights.js.
    frag = _replace(frag, "void main() {", "uniform int uStudioSunIndex;\nuniform vec3 uStudioSunDirection;\nvoid main() {")
    # The heavens' sky light: the atmosphere board's irradiance from above and below, mixed by the normal, times the
    # open sky above the surface (a top-down depth map of the house: under a roof it is dark).
    frag = _replace(frag, "void main() {", """uniform bool uSkyLight;
uniform bool uStudioAlbedoOnly;
uniform sampler2DArray uSkyShadow;
uniform mat4 uSkyShadowMatrix;
uniform vec3 uSkyUpView, uSkyIrradianceUp, uSkyIrradianceDown;
uniform vec2 uSkyShadowTexel;
float skyOpenness() {
    if (!uShadowEnabled) return 1.0;
    vec4 c = uSkyShadowMatrix * vec4(vPosObj, 1.0);
    vec3 p = c.xyz / max(c.w, 1e-6) * 0.5 + 0.5;
    if (p.x <= 0.0 || p.x >= 1.0 || p.y <= 0.0 || p.y >= 1.0) return 1.0;
    float open = 0.0;
    for (int y = -2; y <= 2; ++y)
        for (int x = -2; x <= 2; ++x) {
            float depth = texture(uSkyShadow, vec3(p.xy + vec2(float(x), float(y)) * uSkyShadowTexel * 3.0, 0.0)).r;
            open += p.z - 0.002 <= depth ? 1.0 : 0.0;
        }
    return open / 25.0;
}
void main() {""")
    anchor = "    float diffuse_weight = 1.0;"
    frag = _replace(frag, anchor, "    if (uSkyLight) col += base * mix(uSkyIrradianceDown, uSkyIrradianceUp, "
                    "0.5 + 0.5 * dot(N, uSkyUpView)) * skyOpenness();\n" + anchor)
    anchor = "        // Spot cone: a light with a direction"
    frag = _replace(frag, anchor, "        if(i==uStudioSunIndex){L=uStudioSunDirection;"
                    "Lcol=uLightColor[i]*uLightIntensity[i]*uLightCalibration;}\n" + anchor)
    if data.get("light_profile_display"):
        frag = _replace(frag, "void main() {", """uniform float uLightFalloffPower[MAX_LIGHTS];
uniform int uLightProfileMaterial;
uniform sampler2D uLightProfileFrame;
uniform vec3 uLightProfileCenter, uLightProfileRight, uLightProfileUp, uLightProfileNormal;
vec3 lightProfileEmission(int material) {
    vec3 delta = vPosObj - uLightProfileCenter;
    if (material != uLightProfileMaterial || abs(dot(delta,uLightProfileNormal)) > .001)
        return vec3(0.0);
    vec2 uv = vec2(.5+dot(delta,uLightProfileRight),.5-dot(delta,uLightProfileUp));
    if (any(lessThan(uv,vec2(0.0))) || any(greaterThan(uv,vec2(1.0)))) return vec3(0.0);
    return texture(uLightProfileFrame,uv).rgb;
}
void main() {""")
        frag = _replace(frag, "        vec3  Lcol  =",
            "        if (uLightFalloffPower[i] != 2.0) atten_r2 = pow(atten_r2, 0.5*uLightFalloffPower[i]);\n"
            "        vec3  Lcol  =")
    if data.get("map_display", {}).get("roster"):
        frag = _replace(frag, "void main() {", """uniform int uMonitorMaterial;
uniform sampler2D uMonitorBlueprint, uMonitorOverlay, uMonitorRoster;
uniform vec3 uMonitorCenter, uMonitorRight, uMonitorUp, uMonitorNormal;
uniform vec3 uRosterCenter, uRosterRight, uRosterUp, uRosterNormal;
uniform vec4 uMonitorCrop;
uniform vec2 uMonitorInset;
vec2 displayUv(vec3 center, vec3 right, vec3 up, vec3 normal) {
    vec3 delta = vPosObj - center;
    if (abs(dot(delta, normal)) > .001) return vec2(-1.0);
    return vec2(.5 + dot(delta, right), .5 - dot(delta, up));
}
bool onDisplay(vec2 uv) {
    return all(greaterThanEqual(uv, vec2(0.0))) && all(lessThanEqual(uv, vec2(1.0)));
}
vec3 monitorEmission(int material) {
    if (material != uMonitorMaterial) return vec3(0.0);
    vec2 uv = displayUv(uMonitorCenter, uMonitorRight, uMonitorUp, uMonitorNormal);
    if (onDisplay(uv)) {
        uv = (uv-vec2(.5))/uMonitorInset + vec2(.5);
        if (!onDisplay(uv)) return vec3(.013, .025, .046);
        uv = uMonitorCrop.xy + uv*uMonitorCrop.zw;
        vec4 overlay = texture(uMonitorOverlay, uv);
        return mix(texture(uMonitorBlueprint, uv).rgb, overlay.rgb, overlay.a);
    }
    uv = displayUv(uRosterCenter, uRosterRight, uRosterUp, uRosterNormal);
    return onDisplay(uv) ? texture(uMonitorRoster, uv).rgb : vec3(0.0);
}
void main() {""")
        frag = _replace(frag, "vec3  emit_mix = emit_dir + emit_dif;",
                        "vec3  emit_mix = emit_dir + emit_dif + monitorEmission(id);")
    elif data.get("map_display"):
        frag = _replace(frag, "void main() {", """uniform int uMonitorMaterial;
uniform sampler2D uMonitorBlueprint;
uniform sampler2D uMonitorLabel;
uniform vec3 uMonitorCenter, uMonitorRight, uMonitorUp, uMonitorNormal;
uniform vec2 uMonitorPlayer;
vec3 monitorEmission(int material) {
    vec3 delta = vPosObj - uMonitorCenter;
    if (material != uMonitorMaterial || abs(dot(delta, uMonitorNormal)) > .001) return vec3(0.0);
    vec2 uv = vec2(.5 + dot(delta, uMonitorRight), .5 - dot(delta, uMonitorUp));
    if (any(lessThan(uv, vec2(0.0))) || any(greaterThan(uv, vec2(1.0)))) return vec3(0.0);
    vec2 pixel = uv * vec2(textureSize(uMonitorBlueprint, 0));
    vec2 offset = pixel - uMonitorPlayer;
    vec3 color = texture(uMonitorBlueprint, uv).rgb;
    if (length(offset) < 7.0) color = vec3(.11, .83, 1.0);
    vec2 label = (offset - vec2(10.0, -15.0)) / vec2(textureSize(uMonitorLabel, 0));
    if (all(greaterThanEqual(label, vec2(0.0))) && all(lessThanEqual(label, vec2(1.0)))) {
        color = mix(color * .34, vec3(.86, .97, 1.0), texture(uMonitorLabel, label).r);
    }
    return color;
}
void main() {""")
        frag = _replace(frag, "vec3  emit_mix = emit_dir + emit_dif;",
                        "vec3  emit_mix = emit_dir + emit_dif + monitorEmission(id);")
    if data.get("light_profile_display"):
        anchor = "vec3  emit_mix = emit_dir + emit_dif"
        frag = _replace(frag, anchor, anchor + " + lightProfileEmission(id)")
    if data.get("hdr_monitors"):
        frag = _replace(frag, "void main() {", """uniform int uRackMonitorMaterial;
uniform sampler2D uRackLinearFrame, uRackHdrFrame;
uniform vec3 uRackLinearCenter, uRackLinearRight, uRackLinearUp, uRackLinearNormal;
uniform vec3 uRackHdrCenter, uRackHdrRight, uRackHdrUp, uRackHdrNormal;
vec3 rackImage(sampler2D frame, vec3 center, vec3 right, vec3 up, vec3 normal) {
    vec3 delta = vPosObj - center;
    vec2 uv = vec2(.5 + dot(delta, right), .5 - dot(delta, up));
    if (abs(dot(delta, normal)) > .001 || any(lessThan(uv, vec2(0.0))) ||
        any(greaterThan(uv, vec2(1.0)))) return vec3(0.0);
    return texture(frame, uv).rgb;
}
vec3 rackMonitorEmission(int material) {
    if (material != uRackMonitorMaterial) return vec3(0.0);
    return rackImage(uRackLinearFrame, uRackLinearCenter, uRackLinearRight, uRackLinearUp, uRackLinearNormal) +
           rackImage(uRackHdrFrame, uRackHdrCenter, uRackHdrRight, uRackHdrUp, uRackHdrNormal);
}
void main() {""")
        anchor = "vec3  emit_mix = emit_dir + emit_dif"
        # Avoid feeding the preceding capture back into the sensor through the displays.
        rack_emission = "rackMonitorEmission(id)"
        if view_rack:
            rack_emission = "(uCapturePass == 0 ? rackMonitorEmission(id) : vec3(0.0))"
        frag = _replace(frag, anchor, anchor + " + " + rack_emission)
    if data.get("lab_tv"):
        frag = _replace(frag, "void main() {", """uniform int uLabTvMaterial;
uniform bool uLabTvEnabled;
uniform sampler2D uLabTvFrame;
uniform vec3 uLabTvCenter, uLabTvRight, uLabTvUp, uLabTvNormal;
vec3 labTvEmission(int material) {
    if (!uLabTvEnabled || material != uLabTvMaterial) return vec3(0.0);
    vec3 delta = vPosObj - uLabTvCenter;
    vec2 uv = vec2(.5 + dot(delta, uLabTvRight), .5 + dot(delta, uLabTvUp));
    if (abs(dot(delta, uLabTvNormal)) > .001 || any(lessThan(uv, vec2(0.0))) ||
        any(greaterThan(uv, vec2(1.0)))) return vec3(0.0);
    return pow(texture(uLabTvFrame, uv).rgb, vec3(2.2));
}
void main() {""")
        anchor = "vec3  emit_mix = emit_dir + emit_dif"
        frag = _replace(frag, anchor, anchor + " + labTvEmission(id)")
    if blueprint:
        frag = _replace(frag, "void main() {", """uniform int uBlueprintMaterial;
uniform sampler2D uBlueprintFrame;
uniform vec3 uBlueprintCenter, uBlueprintRight, uBlueprintUp, uBlueprintNormal;
vec3 blueprintEmission(int material) {
    vec3 delta = vPosObj - uBlueprintCenter;
    if (material != uBlueprintMaterial || abs(dot(delta, uBlueprintNormal)) > .002) return vec3(0.0);
    vec2 uv = vec2(.5 + dot(delta, uBlueprintRight), .5 - dot(delta, uBlueprintUp));
    if (any(lessThan(uv, vec2(0.0))) || any(greaterThan(uv, vec2(1.0)))) return vec3(0.0);
    return texture(uBlueprintFrame, uv).rgb;
}
void main() {""")
        anchor = "vec3  emit_mix = emit_dir + emit_dif"
        frag = _replace(frag, anchor, anchor + " + blueprintEmission(id)")
    if projector:
        frag = _replace(frag, "void main() {", """uniform sampler2D uWallFrame;
uniform bool uWallLiveVideo;
vec3 wallProjectionColor() {
    vec4 clip = uShadowMatrices[1] * vec4(vPosObj, 1.0);
    if (clip.w <= 0.0 || abs(clip.z) >= clip.w) return vec3(0.0);
    vec2 uv = .5 + .5 * (clip.xy / clip.w) * vec2(1.0, -1.0);
    if (any(lessThan(uv, vec2(0.0))) || any(greaterThan(uv, vec2(1.0)))) return vec3(0.0);
    if (uWallLiveVideo) uv.y = 1.0 - uv.y;
    return texture(uWallFrame, uv).rgb;
}
void main() {""")
        frag = _replace(frag, "        float NdotL =", "        if (i == 1) Lcol *= wallProjectionColor();\n        float NdotL =")
        frag = _replace(frag, "        visibility = light_shadow_visibility(i, N, L);",
            "        visibility = light_shadow_visibility(i, N, L);\n"
            "        if (i == 1) visibility = clamp((visibility - .18) / .82, 0.0, 1.0);")
    if view_rack:
        # The native Camera uses the Studio depth comparison and 110-degree
        # point-light faces from the persistent WebGL exposure lane.
        frag = _replace(frag, "void main() {", """uniform int uCapturePass, uCaptureCount, uCaptureFixedCount;
uniform bool uCapturePointShadows;
uniform sampler2DArray uCaptureFixedMaps, uCapturePointMaps;
uniform mat4 uCaptureShadowMatrices[2];
uniform vec2 uCaptureShadowPlanes;
uniform vec2 uCaptureShadowTexel;
uniform sampler2DArray uLivePointShadowMaps;
uniform int uLiveFirstPoint;
uniform vec3 uLiveLightPosition[100];
uniform vec2 uLiveShadowPlanes;
uniform float uLiveShadowTexel;
uniform float uPanelShadowRadius = 1.0;
float studioCompareDepth(sampler2DArray atlas, vec2 uv, int layer, float depth, float bias,
                         float texel, vec2 planes) {
    // The nine comparisons stay on the map's own texels and are weighted by where the point lies among them (a quadratic
    // B-spline, whose weights sum to one), so an edge is smooth instead of a stair of texels.
    float size = texel*uPanelShadowRadius;
    vec2 cell = floor(uv/size), at = uv/size - cell;
    vec2 weight[3] = vec2[3](.5*(1.0-at)*(1.0-at), .75-(at-.5)*(at-.5), .5*at*at);
    float visible = 0.0;
    for (int y=-1;y<=1;++y) for (int x=-1;x<=1;++x) {
        float sampleDepth = texture(atlas, vec3((cell+vec2(x,y)+.5)*size, layer)).r;
        if (planes.x > 0.0) sampleDepth = planes.x*planes.y/(planes.y-sampleDepth*(planes.y-planes.x));
        visible += weight[x+1].x*weight[y+1].y*(depth-bias <= sampleDepth ? 1.0 : 0.0);
    }
    return visible;
}
float studioPointVisibility(sampler2DArray atlas, vec3 N, vec3 L, vec3 light,
                            int layer, vec2 planes, float texel) {
    vec3 ray = vPosObj - light;
    vec3 magnitude = abs(ray);
    float distance = max(max(magnitude.x, magnitude.y), magnitude.z);
    if (distance <= planes.x || distance >= planes.y) return 1.0;
    vec3 forward;
    if (magnitude.x >= max(magnitude.y, magnitude.z)) {
        forward = vec3(sign(ray.x), 0, 0);
        layer += ray.x >= 0.0 ? 0 : 1;
    } else if (magnitude.y >= magnitude.z) {
        forward = vec3(0, sign(ray.y), 0);
        layer += ray.y >= 0.0 ? 2 : 3;
    } else {
        forward = vec3(0, 0, sign(ray.z));
        layer += ray.z >= 0.0 ? 4 : 5;
    }
    vec3 up = abs(forward.y) > .5 ? vec3(0,0,1) : vec3(0,1,0);
    vec3 side = cross(up,-forward);
    vec3 vertical = cross(-forward,side);
    vec2 uv = .5 + vec2(dot(ray,side),dot(ray,vertical)) * (.5 * .7002075382 / distance);
    float bias = mix(.0015,.0045,1.0-max(dot(N,L),0.0));
    return studioCompareDepth(atlas,uv,layer,distance,bias,texel,planes);
}
float captureVisibility(int light, vec3 N, vec3 L) {
    if (light >= uCaptureFixedCount) {
        if (!uCapturePointShadows) return 1.0;
        return studioPointVisibility(uCapturePointMaps,N,L,uLiveLightPosition[light],6*(light-uCaptureFixedCount),
                                     uCaptureShadowPlanes,uCaptureShadowTexel.y);
    }
    vec4 clip = uCaptureShadowMatrices[light] * vec4(vPosObj,1.0);
    if (clip.w <= 0.0) return 1.0;
    vec3 projected = .5 + .5 * clip.xyz / clip.w;
    if (any(lessThanEqual(projected,vec3(0))) || any(greaterThanEqual(projected,vec3(1)))) return 1.0;
    float bias = mix(.00025,.00065,1.0-max(dot(N,L),0.0));
    return studioCompareDepth(uCaptureFixedMaps,projected.xy,light,projected.z,bias,
                              uCaptureShadowTexel.x,vec2(0));
}
void main() {""")
        frag = _replace(frag, "    for (int i = 0; i < n; ++i) {",
            "    for (int i = 0; i < n; ++i) {\n        if (uCapturePass < 0 || "
            "(uCapturePass > 0 && (i+1 < uCapturePass || i+1 >= uCapturePass+uCaptureCount))) continue;")
        anchor = "        bool diffuse_sample = true;"
        frag = _replace(frag, anchor, "        if (uCapturePass > 0) visibility = captureVisibility(i,N,L);\n"
            "        bool livePoint = uCapturePass == 0 && uLiveFirstPoint > 0 && i >= uLiveFirstPoint;\n"
            "        if (livePoint) visibility = studioPointVisibility(uLivePointShadowMaps,N,L,uLiveLightPosition[i],\n"
            "            6*(i-uLiveFirstPoint),uLiveShadowPlanes,uLiveShadowTexel);\n"
            "        float body_visibility = (uCapturePass > 0 || livePoint) ? visibility : 1.0;\n" + anchor)
        for term in ("tr_acc += Lcol", "sss_acc += Lcol", "remit_acc += Lcol"):
            frag = _replace(frag, term, term + " * body_visibility")
        frag = _replace(frag, "    float emit_lum =", "    if (uCapturePass > 0) emit_mix = vec3(0.0);\n    float emit_lum =")
        frag = _replace(frag, "if (uThermalEmission && vGroupId > 0)", "if (uCapturePass <= 0 && uThermalEmission && vGroupId > 0)")
        frag = _replace(frag, "scatter_mask * 0.025", "(uCapturePass <= 0 ? scatter_mask * 0.025 : 0.0)")
    if light:
        frag = _replace(frag, "void main() {", """flat in int vLightSurface;
in vec3 vLightLocal;
uniform vec3 uLightCenter;
uniform float uLightRadius;
uniform float uLightTemperature[48];
float lightTemperature() {
    vec3 delta = vLightLocal-uLightCenter;
    float a = 16.0 * fract(atan(delta.y,delta.x)/6.28318530718 + 1.0);
    float r = 2.0 * clamp(length(delta)/max(.001,uLightRadius), 0.0, 1.0);
    int i = int(a), j = (i+1)%16, b = min(int(r),1);
    float inner = mix(uLightTemperature[b*16+i], uLightTemperature[b*16+j], fract(a));
    float outer = mix(uLightTemperature[(b+1)*16+i], uLightTemperature[(b+1)*16+j], fract(a));
    return mix(inner, outer, r-float(b));
}
void main() {""")
        gate = " && uCapturePass <= 0" if view_rack else ""
        anchor = "    float emit_lum ="
        frag = _replace(frag, anchor, "    if (vLightSurface == 1" + gate + ") emit_mix += thermal_emission(lightTemperature());\n" + anchor)
        anchor = "    float metallic = mat_metallic (id);"
        frag = _replace(frag, anchor, "    if (vLightSurface == 2) albedo *= vec3(.78, .91, 1.0);\n" + anchor)
        frag = _replace(frag, "    float alpha = opacity;", "    if (vLightSurface == 2) opacity = max(opacity, .07);\n    float alpha = opacity;")
    # A diagnostic view of the same material IDs and geometry. The default
    # uniform value leaves all normal lighting and display passes intact.
    anchor = "    float metallic = mat_metallic (id);"
    frag = _replace(frag, anchor, """    if (uStudioAlbedoOnly) {
        float coverage = clamp(mat_opacity(id), 0.0, 1.0);
        FragColor = vec4(albedo * coverage, coverage);
        return;
    }
""" + anchor)
    frag = _replace(frag, "void main() {", "flat in float vEmitterGain;\nuniform bool uUseEmitterGain;\nvoid main() {")
    frag = _replace(frag, "vec3  spec_dir =", "if (uUseEmitterGain) emit_dim *= vEmitterGain;\n    vec3  spec_dir =")
    (out / "studio.vert.glsl").write_text(vert, encoding="utf-8")
    (out / "studio.frag.glsl").write_text(frag, encoding="utf-8")
    # The browser adapter consumes the same authored stages through Turing's
    # existing GLSL project compiler. Retain the binding manifest for upload.
    from src.compiler.glsl_project_ir import compile_glsl_project_to_webgl
    browser_shaders = out / "browser-shaders"
    browser_shaders.mkdir(exist_ok=True)
    for filename, source, stage in (("studio.vert.glsl", vert, "vertex"),
                                    ("studio.frag.glsl", frag, "fragment")):
        shader = compile_glsl_project_to_webgl(source, source_name=filename, stage_hint=stage)
        (browser_shaders / (filename + ".json")).write_text(
            json.dumps(shader.manifest(), indent=2), encoding="utf-8")
        if shader.complete:
            (browser_shaders / filename).write_text(shader.source, encoding="utf-8")
    # The live shaders ride beside Studio Phong: the desktop text as authored,
    # the browser's from the same source through the same translation. The
    # raster row takes them as optional, so a package made from a
    # spectral-analyzer tree without them carries Studio Phong alone.
    for filename, (source, stage) in studio_phong_shaders.live_sources().items():
        (out / filename).write_text(source, encoding="utf-8")
        shader = compile_glsl_project_to_webgl(source, source_name=filename, stage_hint=stage)
        (browser_shaders / (filename + ".json")).write_text(
            json.dumps(shader.manifest(), indent=2), encoding="utf-8")
        if shader.complete:
            (browser_shaders / filename).write_text(shader.source, encoding="utf-8")

    def add(tag, *values):
        lines.append(" ".join((tag, *(str(v) for v in values))))

    def quoted(value):
        return json.dumps(str(value), ensure_ascii=False)

    lines = ["nodus.machine-studio-property.v1"]
    # Every chip on a board of a machine (its source): the only programming the house builder lets run (owner,
    # 2026-12-19); a table holding any other programming is paused (nodus tools/house_build pause_non_chips).
    for kind, source in sorted({tuple(chip) for machine in data.get("machine_health", ()) for chip in machine.get("chips", ())}):
        add("map_chip", quoted(kind), quoted(source))
        if kind=="nodus" and source=="data_dish":
            add("map_chip", quoted("nodus"), quoted("tcp_byte_stream"))
    _package_projectile_boards(data,out,projectile_products,add,quoted)
    if data.get("map_machine"):
        _package_map_machine(data, out, map_origin, map_product, add, quoted)
        if clearance := data.get("edit_clearance"):
            add("map_edit_clearance",quoted(clearance))
        if curtains := data.get("curtain_poses"):
            with np.load(manifest.parent / curtains["file"],allow_pickle=False) as archive:
                has_fabric_card = any(key.startswith("config-") for key in archive.files)
            if has_fabric_card:
                from tools.build_spring_nodus_row import stage_native_law

                library,entry = stage_native_law(out/"curtain-fabric")
                add("map_curtain_solver",quoted(library.relative_to(out).as_posix()),quoted(entry))
        _package_tone_tables(data, out, tone_table, add, quoted)
        if hal := data.get("hal_panel"):
            add("map_hal_panel",quoted(hal["board"]),quoted(hal["seat"]))
            if model := hal.get("model_service"):
                add("map_hal_model_service",quoted(hal["board"]),
                    *(quoted(model[key]) for key in ("python","runner","llama","model_directory",
                                                     "state_directory","hermes_home","account","device")),
                    int(model["port"]),int(model["context"]))
            card=hal["board"].removesuffix(".main")+".net"
            service,=(item for item in data["rest_routes"] if item["chip"]==card+"_rest")
            endpoint=service["interface"]
            add("map_hal_route",quoted(card),int(ipaddress.IPv4Address(endpoint["ip"])),
                service["game_port"],int(endpoint["loopback"].rsplit(":",1)[1]))
            add("map_resident_cable",quoted("hal_nn"),quoted(hal["lead"]))
            # The panel's DB25 lead to the Resident's NN receiver: plugged, sized by the two DB25 ports.
            if resident_rack := data.get("resident_rack"):
                _cable(add, quoted, hal["board"], "DB25", resident_rack["resident"] + ".nn_input", "DB25",
                       "slots 4 medium db25", "hal_nn")
            for key,button in hal["keys"].items():
                # The operator touches the outer face, not the middle of the lens.
                x,y,z=button["at"]
                add("learning_control",quoted("hal."+key),x,y,z+(.006 if key=="mode" else .005))
                add("map_hal_led",quoted(key),quoted(button["mode"]))
        for field,prefix in (("shop_controls","shop."),("source_handles","feed.")):
            for key,at in data.get(field,{}).items():
                add("learning_control",quoted(prefix+key),*at)
        if rack := data.get("learning_rack"):
            if learning_table is None:
                turing = Path(__file__).resolve().parents[2]
                engine = Path(os.environ.get("ENGINE_TOY_ROOT", turing.parent / "engine_toy"))
                sys.path.insert(0, str(engine))
                try:
                    from learning_chips import reference_product
                    product = reference_product(out/"learning-build",
                        Path(os.environ.get("NODUS_ROOT", turing.parent/"nodus")), turing)
                    learning_table = Path(product["machine_table"])
                finally:
                    sys.path.pop(0)
            package = out/"learning"
            shutil.copytree(learning_table.parent, package, dirs_exist_ok=True,
                            ignore=shutil.ignore_patterns("module_library", "*.pdb", "*.lib"))
            add("map_learning",quoted(rack["owner"]),quoted("learning/"+learning_table.name))
            for action,position in rack["actions"].items():
                # The two front keys extend 6 mm in front of the actuator centre.
                add("learning_control",quoted(action),*position[:2],position[2]+.006)
        if racks := data.get("avatar_learning_racks"):
            if avatar_learning_table is None:
                turing=Path(__file__).resolve().parents[2]
                engine=Path(os.environ.get("ENGINE_TOY_ROOT",turing.parent/"engine_toy"))
                sys.path.insert(0,str(engine))
                try:
                    from avatar_learning import reference_product
                    product=reference_product(out/"avatar-learning-build",Path(os.environ.get("NODUS_ROOT",turing.parent/"nodus")),turing)
                    avatar_learning_table=Path(product["machine_table"])
                finally:
                    sys.path.pop(0)
            package=out/"avatar-learning"
            shutil.copytree(avatar_learning_table.parent,package,dirs_exist_ok=True,
                            ignore=shutil.ignore_patterns("module_library","*.pdb","*.lib"))
            occupants={person["identity"] for person in data.get("map_occupants",())}
            for rack in racks:
                if rack["identity"] not in occupants:raise ValueError("An avatar NN has no native map occupant")
                add("map_avatar_learning",quoted(rack["identity"]),quoted(rack["owner"]),quoted("avatar-learning/"+avatar_learning_table.name))
            if avatar_reward_product is None:
                turing=Path(__file__).resolve().parents[2]
                engine=Path(os.environ.get("ENGINE_TOY_ROOT",turing.parent/"engine_toy"))
                sys.path.insert(0,str(engine))
                try:
                    from avatar_learning import compile_game_reward
                    reward_directory=out/"avatar-reward-build"
                    compile_game_reward(reward_directory)
                    avatar_reward_product=reward_directory/"avatar-reward-product.json"
                finally:
                    sys.path.pop(0)
            _package_avatar_reward(out,avatar_reward_product,add,quoted)
        if programmer := data.get("chip_programmer"):
            canvas = programmer["canvas"]
            if Path(canvas).name != canvas:
                raise ValueError(f"Invalid programmer canvas path {canvas}")
            shutil.copyfile(manifest.parent / canvas, out / canvas)
            add("map_programmer", quoted(programmer["board"]), quoted(canvas), quoted(programmer["prefix"]),
                programmer["capacity"], programmer["loan_ticks"], programmer["port"], programmer["host_id"],
                int(programmer["adopt"]))
            notebooks = [programmer["notebook"]] if programmer.get("notebook") else []
            for notebook in [*notebooks, *programmer.get("board_notebooks", ())]:
                paths = [Path(notebook[key]) for key in ("source", "request", "contract")]
                socket = [Path(notebook[key]) for key in ("socket_table","socket_class")] if "socket_table" in notebook else []
                for path in [*paths,*socket]:
                    if path.is_absolute() or ".." in path.parts:
                        raise ValueError(f"Invalid workbench notebook path {path}")
                    target = out / path
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(manifest.parent / path, target)
                package = [quoted(path.as_posix()) for path in paths]
                if "board" in notebook:
                    add("map_programmer_board_notebook",quoted(notebook["label"]),quoted(notebook["board"]),*package)
                    if socket:
                        add("map_socketed_board",quoted(notebook["board"]),quoted(socket[0].as_posix()))
                else:
                    add("map_programmer_notebook",*package)
            if math_notebook := programmer.get("math_notebook"):
                path = Path(math_notebook)
                if path.is_absolute() or ".." in path.parts:
                    raise ValueError(f"Invalid math notebook path {path}")
                (out / path).parent.mkdir(parents=True,exist_ok=True)
                shutil.copyfile(manifest.parent / path,out / path)
                add("map_programmer_math_notebook",quoted(path.as_posix()))
        if card := data.get("property_services",{}).get("generator",{}).get("card"):
            # the generator panel's card: Engine Sim's generator set as a Python chip on the house canvas
            paths = [Path(card[key]) for key in ("class", "descriptor")]
            for path in paths:
                if path.is_absolute() or ".." in path.parts:
                    raise ValueError(f"Invalid generator card package path {path}")
                target = out / path
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(manifest.parent / path, target)
            add("map_generator_card", quoted(card["board"]), *(quoted(path.as_posix()) for path in paths))
        if cell := data.get("dyno_cell"):
            # the dyno desk's console card: Engine Sim on the garage's two drums as a Python chip on the house canvas
            card = cell["card"]
            paths = [Path(card[key]) for key in ("class", "descriptor")]
            for path in paths:
                if path.is_absolute() or ".." in path.parts:
                    raise ValueError(f"Invalid dyno cell card package path {path}")
                target = out / path
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(manifest.parent / path, target)
            add("map_dyno_cell", quoted(card["board"]), *(quoted(path.as_posix()) for path in paths))
        _package_photo_desk(data, add, quoted)
        if spectral_camera:
            if not data.get("photo_desk") or not data.get("camera_heads"):
                raise ValueError("Spectral camera packaging requires the Photo Desk and placed camera heads")
            _package_spectral_camera(out, add, quoted)
        if plant := data.get("cat_plant"):
            # the estate plant's control panel card, and the pad-mount that steps it up onto the backbone
            card = plant["card"]
            paths = [Path(card[key]) for key in ("class", "descriptor")]
            for path in paths:
                if path.is_absolute() or ".." in path.parts:
                    raise ValueError(f"Invalid plant card package path {path}")
                target = out / path
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(manifest.parent / path, target)
            add("map_plant", quoted(card["board"]), *(quoted(path.as_posix()) for path in paths),
                quoted(plant["room"]), quoted(plant["transformer"]), float(plant["rated_w"]),
                float(plant["rated_hz"]), float(plant["rated_phase_v"]))
        if (controller := data.get("energy_controller")) and controller.get("card"):
            # the energy controller's strategy card, the contract it starts from, and the plant it dispatches
            card, terms = controller["card"], controller["contract"]
            paths = [Path(card[key]) for key in ("class", "descriptor")]
            for path in paths:
                if path.is_absolute() or ".." in path.parts:
                    raise ValueError(f"Invalid energy strategy package path {path}")
                target = out / path
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(manifest.parent / path, target)
            add("map_energy_controller", quoted(card["board"]), *(quoted(path.as_posix()) for path in paths),
                quoted(controller["room"]), *(float(terms[key]) for key in (
                    "service_rate", "fuel_price", "offer_rate", "offer_kw", "refill_l", "registered_l_per_kwh")),
                float(controller["plant_kw"]), float(controller["day_tank_l"]))
        if order := data.get("fabricator_panel_order"):
            paths = [Path(order[key]) for key in ("class", "descriptor", "manifest")]
            assembler = order.get("assembler")
            assembler_paths = [Path(path) for path in assembler["files"]] if assembler else []
            for path in paths + assembler_paths:
                if path.is_absolute() or ".." in path.parts:
                    raise ValueError(f"Invalid Fabricator Server package path {path}")
                target = out / path
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(manifest.parent / path, target)
            add("map_panel_order", quoted(order["board"]), *(quoted(path.as_posix()) for path in paths))
            if assembler:
                add("map_assembler_job", quoted(assembler["board"]), *(quoted(path.as_posix()) for path in assembler_paths))
        for motion in data.get("sheet_motion", ()):
            jobs = motion.get("jobs", ())
            phases = [phase for job in jobs for phase in job["phases"]] if jobs else motion["phases"]
            paths = [motion["class"], motion["descriptor"], *(phase["file"] for phase in phases)]
            for name in paths:
                path = Path(name)
                if path.is_absolute() or ".." in path.parts:
                    raise ValueError(f"Invalid sheet motion package path {name}")
                target = out / path
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(manifest.parent / path, target)
            board = quoted(motion["board"])
            add("map_sheet_motion", board, quoted(motion["class"]), quoted(motion["descriptor"]),
                quoted(motion["source"]), motion["stock"], motion.get("filament",0))
            if jobs:
                for i,job in enumerate(jobs):
                    add("map_sheet_job", board, i, quoted(job["name"]), quoted(job["label"]),
                        job["stock"], job.get("filament",0))
                    for phase in job["phases"]:
                        add("map_sheet_phase", board, quoted(phase["name"]), quoted(phase["file"]),
                            phase["duration"], len(phase["origin"]), *phase["origin"], i)
            else:
                for phase in phases:
                    add("map_sheet_phase", board, quoted(phase["name"]), quoted(phase["file"]),
                        phase["duration"], len(phase["origin"]), *phase["origin"])
        _package_rest_routes(data, out, rest_route, add, quoted)
        if blueprint:
            link = blueprint["fiber"]
            if (link["transport"] != "nodus-fifo" or not link["duplex"] or
                not link["from"].startswith(blueprint["board"].rsplit("/", 1)[0] + "/") or
                not link["to"].startswith(data["map_machine"]["board"].rsplit("/", 1)[0] + "/")):
                raise ValueError("Blueprint fiber must connect the actual Blueprint and Walk / Collide machines")
            add("map_blueprint", quoted(blueprint["board"]), quoted(data["living_map"]["identity"]))
            # The Blueprint fiber, from the publisher to Walk / Collide's LC receiver (the shell's board of that name).
            _cable(add, quoted, blueprint["board"], "fiber", "Walk / Collide LC receiver", "fiber",
                   "bytes 8 slots 4 type abstract-tensor dtype 16 medium fiber")
            interior = [chip for card in blueprint["circuit"]["boards"] for chip in card["chips"]
                        if chip["name"] == "interior_design"]
            if interior:
                add("map_object_store", quoted(f"{blueprint['board'].rsplit('/', 1)[0]}/interior_design"),
                    quoted(interior[0]["source"]))
                # The interior design layer's changes to the Phong board's objects input: every object's delta, a
                # faculty cable, invisible.
                phong = [placement for placement, machine in data.get("compute_rack", {}).get("boards", {}).items()
                         if machine["name"] == "phong-renderer"]
                if phong:
                    _cable(add, quoted, "Object directory", "changes", phong[0], "objects",
                           "bytes 8 slots 64 type abstract-tensor dtype 16 medium invisible")
            if projector:
                if (projector["format"] != "DVI-D" or
                    not projector["from"].startswith(blueprint["board"].removesuffix(".main") + ".dvi.") or
                    not projector["to"].startswith(projector["board"].removesuffix(".input") + ".dvi.")):
                    raise ValueError("DVI-D must connect the Blueprint board to the placed ceiling projector")
                add("map_blueprint_video", quoted(projector["board"]))
                # The projector's picture reaches the Phong raster row as frames on its own port (the house builder's
                # video wiring), from the matrix's projector output.
                if buffer := projector.get("buffer"):
                    board, = buffer["circuit"]["boards"]
                    chip, = board["chips"]
                    settings = chip["settings"]
                    if (not buffer["board"].startswith(projector["board"].rsplit("/", 1)[0] + "/")
                            or chip["source"] != "nodus.canvas_row"
                            or settings["slots"] < 1 or settings["keep"] != 0):
                        raise ValueError("The projector's DVI tensor stream needs a placed lossless buffer board")
                    add("map_blueprint_video_buffer", quoted(buffer["board"]), settings["slots"])
                # The DVI-D cable from the Blueprint board into the projector's buffer, or its input when it has none.
                dvi = "bytes 8 slots 4 type abstract-tensor dtype 16 medium dvi"
                if buffer:
                    _cable(add, quoted, blueprint["board"], "frame", buffer["board"], "frame_in", dvi)
                else:
                    _cable(add, quoted, blueprint["board"], "frame", projector["board"], "frame", dvi)
        if (walking := data.get("walk_machine")) and not standalone_walk:
            card, = walking["circuit"]["boards"]
            chip, = (chip for chip in card["chips"] if chip["name"] == "walk")
            add("map_walk_board", quoted(walking["board"]), quoted(chip["source"]))
            # The walker's poses to the Phong board's poses input (machines/walk_collide.h, machines/phong_board.cpp):
            # ordered pose tensors for every moving part.
            phong = [placement for placement, machine in data.get("compute_rack", {}).get("boards", {}).items()
                     if machine["name"] == "phong-renderer"]
            if phong:
                _cable(add, quoted, walking["board"], "poses", phong[0], "poses",
                       "bytes 8 slots 2 keep 0 type abstract-tensor dtype 16 medium invisible")
            if ai := walking.get("ai"):
                source = ai["board"].removesuffix(".main") + ".control_out."
                target = walking["board"].removesuffix(".walk_board") + ".ai_input."
                receiver = ai.get("receiver_board")
                links = [(ai["fiber"], source, target)]
                if receiver:
                    owner = data["game_io"]["part"].rsplit("/", 1)[0]
                    if receiver != f"{owner}/game-io.board":
                        raise ValueError("The AI receiver must be on the placed Game I/O board")
                    panel = receiver.removesuffix(".board")
                    links = [(ai["fiber"], source, panel + ".ai_in."),
                             (ai["receiver_fiber"], panel + ".ai_out.", target)]
                for link, origin, destination in links:
                    if (link["transport"] != "nodus-fifo" or not link["from"].startswith(origin) or
                            not link["to"].startswith(destination)):
                        raise ValueError("AI control fibers must connect the authored AI, Game I/O and Walk ports")
                add("map_walk_ai", quoted(ai["board"]), *((quoted(receiver),) if receiver else ()))
            if resident_rack := data.get("resident_rack"):
                resident, avatar = (resident_rack[key] for key in ("resident", "avatar_projector"))
                bridge = resident_rack["bridge"]
                service = resident_rack.get("service_board")
                from ipaddress import IPv4Address
                wire = {link["jacket"].rsplit("/", 1)[-1]: link for link in data["fiber_backbone"]}
                links = [("resident_order", resident, walking["board"]),
                         ("resident_receipt", walking["board"], resident),
                         ("resident_avatar", walking["board"], avatar)]
                if service:
                    links.extend([("resident_service_request", resident, service),
                                  ("resident_service_response", service, resident)])
                for name, a, b in links:
                    link = wire[name]
                    if (link["transport"] != "nodus-fifo" or not link["duplex"] or
                            not link["from"].startswith(a.rsplit("/", 1)[0] + "/") or
                            not link["to"].startswith(b.rsplit("/", 1)[0] + "/")):
                        raise ValueError(f"Incorrect resident rack optical link {name}")
                    add("map_resident_cable", quoted(name), quoted(link["jacket"] + ".tx"))
                card, = (route["chip"].removesuffix("_rest") for route in data["rest_routes"]
                         if route["interface"] == bridge)
                add("map_resident_rack", quoted(resident), quoted(avatar), quoted(card),
                    int(IPv4Address(bridge["ip"])), int(bridge["loopback"].rsplit(":", 1)[1]))
                # The Resident's cables to Walk / Collide, by place and port name; their bytes are the ports' declared
                # records. The three fibre cables have plugs the rack pulls and reseats.
                walker = walking["board"]
                _cable(add, quoted, resident, "order", walker, "resident_order", "slots 4 medium fiber", "resident_order")
                _cable(add, quoted, walker, "resident_receipt", resident, "receipt", "slots 4 medium fiber",
                       "resident_receipt")
                _cable(add, quoted, walker, "avatar_pose", avatar, "pose", "slots 4 medium fiber", "resident_avatar")
                _cable(add, quoted, "Avatar Projector board", "avatar pose", walker, "avatar pose", "slots 4")
                if service:
                    # The Resident's service requests to the SpeakToMe Bridge and its responses back (tensor handles),
                    # and the Bridge's work orders to its RestRoute card and the replies (RestOrder, 24 bytes).
                    tensor = "bytes 8 slots 4 type abstract-tensor dtype 16 medium fiber"
                    _cable(add, quoted, resident, "service_request", service, "request", tensor,
                           "resident_service_request")
                    _cable(add, quoted, service, "response", resident, "service_response", tensor,
                           "resident_service_response")
                    work = {(w["rest_work"]["card"], w["rest_work"]["direction"]): w for w in data.get("rest_work", ())}
                    route, = {w["rest_work"]["service"] for w in work.values()}
                    _cable(add, quoted, service, "route_request", route, f"orders_{card}",
                           f"bytes 24 slots {int(work[(card, 'request')]['slots'])} medium ethernet")
                    _cable(add, quoted, route, f"replies_{card}", service, "route_reply",
                           f"bytes 24 slots {int(work[(card, 'reply')]['slots'])} medium ethernet")
                if data.get("map_machine"):
                    _cable(add, quoted, _map_state_place(data), "resident place", walker, "Resident place", "slots 4")
                    _cable(add, quoted, walker, "Resident move", _map_state_place(data), "resident moves", "slots 64")
                if service:
                    paths = [Path(resident_rack[key]) for key in ("class", "descriptor")]
                    for path in paths:
                        if path.is_absolute() or ".." in path.parts:
                            raise ValueError(f"Invalid SpeakToMe Bridge package path {path}")
                        target = out / path
                        target.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copyfile(manifest.parent / path, target)
                    add("map_resident_service", quoted(service), *(quoted(path.as_posix()) for path in paths))
        if view_rack:
            boards = (blueprint["board"], data["walk_machine"]["board"], view_rack["camera"], view_rack["geometry-filter"])
            desk, walk_box, camera, filter_box = (board.rsplit("/", 1)[0]+"/" for board in boards)
            fiber = {x["jacket"].split("/")[-1]: x for x in data["fiber_backbone"]}
            leads = {part["part"]: part for part in data["inventory_parts"] if part.get("lead")}
            # The boards' places, as the shell's view rack names their tables (studio_view_rack.cpp).
            places = {desk: desk + "geometry_index", walk_box: walk_box + "pose_output",
                      camera: view_rack["camera"], filter_box: view_rack["geometry-filter"]}

            def view_fiber(line, tx, out_pin, rx, in_pin):
                link = fiber[line]
                plug = link["jacket"] + ".tx"
                fifo = link["fifo"]
                if (link["transport"] != "nodus-fifo" or not link["from"].startswith(tx) or
                        not link["to"].startswith(rx) or not link["from"].endswith(f".{out_pin}.flange") or
                        not link["to"].endswith(f".{in_pin}.flange") or
                        link["jacket"] not in leads[plug]["members"] or
                        fifo["slots"] < 1 or fifo["keep"] != 0):
                    raise ValueError(f"Incorrect resident rack optical link {line}")
                add("map_view_fiber", quoted(line), quoted(plug), fifo["slots"], fifo["keep"])
                _cable(add, quoted, places[tx], out_pin, places[rx], in_pin,
                       f"bytes 8 slots {fifo['slots']} keep {fifo['keep']} type abstract-tensor dtype 16 medium fiber",
                       line)

            view_fiber("geometry_bounds", desk, "bounds", filter_box, "bounds")
            view_fiber("geometry_pose", walk_box, "view_pose", filter_box, "pose")
            view_fiber("camera_view", camera, "view", filter_box, "view")
            view_fiber("camera_plan", filter_box, "plan", camera, "plan")
            view_fiber("camera_backup", desk, "backup", camera, "backup")
            view_fiber("walk_override", filter_box, "override", walk_box, "geometry_override")
            view_fiber("camera_groups", camera, "groups", filter_box, "group_mask")
            view_fiber("shadow_views", camera, "shadow_views", filter_box, "shadow_views")
            view_fiber("shadow_masks", filter_box, "shadow_masks", camera, "shadow_masks")
            view_fiber("emissive_importance", filter_box, "importance", camera, "importance")
            # The House Clock's room proximity to the filter: the house's time faculty, invisible.
            if timing := data.get("room_timing"):
                _cable(add, quoted, timing["clock"], "room_proximity", places[filter_box], "room_proximity",
                       "bytes 8 slots 4 type abstract-tensor dtype 16 medium invisible")
            # The poses the filter answers, back to the walker's pose output: pose data, no jacket of its own.
            _cable(add, quoted, places[camera], "geometry_pose", places[walk_box], "camera_pose",
                   "bytes 8 slots 8 type abstract-tensor dtype 16 medium invisible")
            # Walk / Collide's walker to the camera: sent every tick, it advances only when the walker moved.
            _cable(add, quoted, data["walk_machine"]["board"], "walker", places[camera], "walker",
                   "bytes 8 slots 2 keep 0 type abstract-tensor dtype 16 medium invisible", "walker")
            if data.get("compute_rack", {}).get("video_matrix", {}).get("vcr_video"):
                _cable(add, quoted, data["walk_machine"]["board"], "bake camera", places[camera], "bake walker",
                       "bytes 8 slots 4 keep 0 type abstract-tensor dtype 16 medium invisible", "bake camera")
            add("map_view_rack", quoted(view_rack["camera"]), quoted(view_rack["geometry-filter"]))
        if rack := data.get("compute_rack"):
            _package_compute(rack, out, compute_programs, ray_receipt, add, quoted, data.get("inventory_parts", ()),
                             data.get("map_machine", {}).get("board", ""), manifest.parent)
            matrix = rack.get("video_matrix", {})
            # The matrix's map input and its projector output are frames (8-byte handles) on the house builder's video
            # wiring: the raster's map feed in, the projector's picture out to the raster.
            if light:
                thermal = light["thermal"]
                if tuple(thermal["outputs"]) != ("temperature_next",):
                    raise ValueError("Light thermal output contract changed")
                products = [thermal]
                if panel := rack.get("light_panel"):
                    products.append(panel["servo"])
                for product in products:
                    path = Path(product["library"])
                    source = manifest.parent / path
                    target = out / path
                    target.parent.mkdir(parents=True, exist_ok=True)
                    if source.resolve() != target.resolve():
                        shutil.copy2(source, target)
                add("map_compute_light", quoted(light["card"]), quoted(light["ip"]), light["loopback"],
                    light["map_seed"], quoted(thermal["library"]), quoted(thermal["entry"]), *thermal["inputs"])
                # Light's Ethernet board to its card on the RestRoute: work orders out, replies back (RestOrder, 24
                # bytes), on the slots the house gave its RestRoute FIFOs.
                work = [edge["rest_work"] | {"slots": edge["slots"]} for edge in data.get("rest_work", ())]
                light_board = next((placement for placement, machine in rack["boards"].items()
                                    if any(chip["source"] == "nodus.studio.light"
                                           for card in machine["boards"] for chip in card["chips"])), None)
                if work and light_board:
                    service, = {w["service"] for w in work}
                    slots = {(w["card"], w["direction"]): int(w["slots"]) for w in work}
                    card = light["card"]
                    _cable(add, quoted, light_board, "route_order", service, f"orders_{card}",
                           f"bytes 24 slots {slots[(card, 'request')]} medium ethernet")
                    _cable(add, quoted, service, f"replies_{card}", light_board, "route_reply",
                           f"bytes 24 slots {slots[(card, 'reply')]} medium ethernet")
            if phong_glyphs:
                link, = (fiber for fiber in data["fiber_backbone"] if fiber["jacket"].endswith("/phong_view"))
                if (not link["from"].startswith(camera) or link["transport"] != "nodus-fifo" or
                    not any(link["to"] == board.removesuffix(".main")+".view.flange" for board in rack["boards"])):
                    raise ValueError("The Camera fiber must terminate on the placed Phong renderer")
                renderer = link["to"].rsplit(".", 2)[0] + "."
                places[renderer] = next(board for board in rack["boards"]
                                        if link["to"] == board.removesuffix(".main")+".view.flange")
                view_fiber("phong_view", camera, "phong", renderer, "view")
                view_fiber("phong_studio_view", camera, "phong_studio", renderer, "studio_view")   # the studio head's feed
                view_fiber("phong_importance", camera, "phong_importance", renderer, "importance")
                _package_render_cables(data, places[camera], places[renderer], add, quoted)
                add("map_compute_phong_glyphs", *phong_glyphs)
                images = [(route, endpoint) for route in data.get("rest_routes", ())
                          for endpoint in route["manifest"]["endpoints"]
                          if route["manifest"]["machine"] == "phong-renderer" and endpoint["path"] == "/images/spool"]
                if images:
                    (route, endpoint), = images
                    if (endpoint["method"], endpoint["type"], endpoint["to"]) != ("PUT", "i64", "resolve.image_3"):
                        raise ValueError("Phong Ethernet image spool must feed input 3")
                    interface = route["interface"]
                    add("map_compute_phong_network", quoted(route["chip"].removesuffix("_rest")),
                        quoted(interface["ip"]), int(interface["loopback"].rsplit(":", 1)[1]))
        _package_table_modes(data, add, quoted)
        _package_room_timing(data, manifest.parent, out, add, quoted)
        _package_render_timing(data, out, add, quoted)
    physics = data["native_physics"]
    if physics["abi"] != "f64-input-output-arrays":
        raise ValueError("Unsupported compiled world physics ABI")
    library = manifest.parent / physics["library"]
    if library.parent != out:
        shutil.copyfile(library, out / library.name)
    add("physics", quoted(library.name), quoted(physics["entry"]))
    for name in physics["inputs"]:
        add("input", name, physics["defaults"].get(name, 0))
    for name in physics["outputs"]:
        add("output", name)

    if (electric := data.get("house_electrical")) and electric.get("kernels"):
        _package_house_electrical(electric,manifest.parent/"native",out,add,quoted)
        _package_sodium_luminaires(data,out,add,quoted)
    _package_mv_backbone(data, out, add, quoted)

    surfaces = [surface for room in walk["floor_surfaces"].values() for surface in room]
    surfaces.extend(walk.get("terrain_surfaces", ()))
    surface_parts = {s["part"] for s in surfaces}
    for link in walk["connections"]:
        if link["kind"] == "stair":
            surfaces.extend(link["treads"])
            surface_parts.update(s["part"] for s in link["treads"])
            surface_parts.update(link["risers"])
    owners = dict(pose_owners or {})
    if any(not part or type(pose) is not int or pose < 1 for part, pose in owners.items()):
        raise ValueError("Placed pose owners must name a part and a positive pose index")
    service_pointer_poses = {}
    next_pose = max(owners.values(), default=0) + 1  # pose 0 is the identity for every static object
    if (flock := data.get("chicken_flock")) and not standalone_walk:
        next_pose = _package_chicken_flock(flock, data["placements"], owners, next_pose, out,
                                          chicken_learning_table, add, quoted)
    if shop:
        recipes = shop.get("recipes")
        for recipe in recipes or [shop]:
            owners[recipe["bay"]] = next_pose
            if recipes:
                if not any(row[3] == recipe["bay"] and "engine-sim-bake" in row[12] for row in shop["output_mesh"]):
                    raise ValueError(f"Engine shop recipe {recipe['engine']} is missing its Engine Sim mesh")
                add("engine_shop_recipe", next_pose, quoted(recipe["engine"]), quoted(recipe["label"]), quoted(recipe["output"]))
            else:
                add("engine_shop_output", next_pose, quoted(recipe["output"]))
            next_pose += 1
        for machine in shop["stations"]:
            station = (quoted(machine["label"]), *machine["position"], *machine["normal"], *machine["half"])
            if not recipes:
                add("engine_shop_station", *station, len(machine["requires"]), *(quoted(part) for part in machine["requires"]),
                    len(machine["produces"]), *(quoted(part) for part in machine["produces"]))
                continue
            if not machine["work"]:
                add("engine_shop_selector", *station)
                continue
            add("engine_shop_station", *station, 0, 0)
            for recipe in recipes:
                work = machine["work"][recipe["engine"]]
                add("engine_shop_work", quoted(recipe["engine"]), len(work["requires"]),
                    *(quoted(part) for part in work["requires"]), len(work["produces"]),
                    *(quoted(part) for part in work["produces"]))
    generator=data.get("property_services",{}).get("generator",{})
    if generator.get("engine"):
        if not generator.get("bake") or not generator.get("card"):
            raise ValueError("This property's generator has no Engine Sim bay or panel card")
        baked=[row for row in data["placements"]
               if row[11]==generator["bake"] and "engine-sim-bake" in row[12]]
        if not baked or not any(row[3]==generator["flywheel"] for row in baked):
            raise ValueError("The installed generator is missing its Engine Sim mesh or crank group")
        owners[generator["flywheel"]]=next_pose
        add("generator_engine",next_pose,*generator["shaft_at"],*generator["crank_axis"],quoted(generator["engine"]))
        next_pose+=1
    for link in walk["connections"]:
        door = link.get("door")
        if not door:
            continue
        track = door.get("track")
        initial, opened = (door["openness"], 1) if track else (door["current_deg"], door["limits_deg"][1])
        add("door", quoted(link["id"]), *link["threshold_m"], link["clear_width_m"],
            initial, opened, int(door.get("lock", {}).get("locked", False)))
        if track:
            add("track", next_pose, len(door["panels"]), len(track))
            for row in track:
                add("sample", *(value for hinge in row for value in hinge))
            for members in door["panels"]:
                owners.update(dict.fromkeys(members, next_pose))
                next_pose += 1
        else:
            add("hinge", next_pose, *door["axis"], *door["hinge_m"])
            owners.update(dict.fromkeys([door["part"], *door["members"]], next_pose))
            next_pose += 1
    vane = data.get("property_services", {}).get("weather", {}).get("heavens", {}).get("vane")
    if vane and vane["members"]:
        # the weather vane's cross and arrow: one pose, turned about the mast by Walk / Collide to the heading
        add("vane_pose", next_pose, *vane["pivot"], vane["heading_deg"])
        owners.update(dict.fromkeys(vane["members"], next_pose))
        next_pose += 1
    for door in data.get("cabinet_doors", ()):
        right, up, normal = door["axes"]
        add("door",quoted(door["name"]),*door["center"],door["width_m"],door["initial_deg"],door["open_deg"],0)
        add("hinge",next_pose,*(-value for value in up),*door["hinge"])
        add("cabinet_leaf",*right,*up,*normal,door["height_m"],int(door.get("paper_service",False)))
        owners.update(dict.fromkeys(door["members"],next_pose))
        next_pose += 1
    chassis_poses = []
    shifted_controls = {}
    retrofit_controls = {}
    inventory_images = {}
    if data.get("map_machine"):
        from .abstract_ui_tools import InventoryItem, portable_control_permissions

        items = data.get("inventory_parts", ())
        indexes = {entry["part"]: index for index, entry in enumerate(items)}
        part_poses = []
        if workbench := data.get("inventory_workbench"):
            add("inventory_workbench", *workbench)
        if notebook := data.get("workbench_notebook"):
            add("workbench_notebook", *notebook)
        if terminal := data.get("fabricator_terminal"):
            add("fabricator_terminal",*terminal["keyboard"],*terminal["monitor"])
        if circuit := data.get("workbench_circuit"):
            add("workbench_circuit", *circuit["position"])
            for part in circuit["types"]:
                add("circuit_part",quoted(part["key"]),quoted(part["label"]),quoted(part["value"]),*part["size"])
                for pad,x,y in part["pads"]:
                    add("circuit_pad",quoted(pad),x,y)
            for line in circuit["source"].splitlines():
                add("circuit_seed",quoted(line))
        if sketchbook := data.get("workbench_panel_sketchbook"):
            add("panel_sketchbook",*sketchbook["position"],quoted(sketchbook["machine"]),quoted(sketchbook["label"]))
            for identity,offset in sketchbook["offsets"].items():
                add("panel_offset",quoted(identity),*offset)
            for face in sketchbook["faces"]:
                add("panel_drawing",quoted(face["name"]),*(v for xy in face["outline"] for v in xy))
                for window in face["windows"]:
                    add("panel_window",*(v for xy in window for v in xy))
                for hole in face["holes"]:
                    add("panel_hole",*hole)
                for fitting in face["fittings"]:
                    add("panel_fitting",quoted(fitting["id"]),quoted(fitting["label"]),*fitting["center"],
                        *fitting["half"],int(fitting["round"]))
        for index, entry in enumerate(items):
            part_poses.append(next_pose)
            item = InventoryItem(identity=f"held:{entry['part']}", entity=entry["part"],
                                 name=entry["label"], is_tool=entry["tool"])
            add("inventory_part", quoted(item.entity), quoted(item.name), next_pose, int(item.is_tool),
                *entry["position"], *entry["normal"], entry["radius"],
                int(entry.get("requires_tool", not item.is_tool)), int(entry.get("lead", False)),
                quoted(entry.get("power_target", "")))
            if entry.get("handheld_camera"):
                add("map_inventory_camera", quoted(item.entity))
            if preview_placements := entry.get("preview_placements"):
                key = tuple(preview_placements)
                preview = inventory_images.setdefault(key, f"inventory/{index}.pir")
                add("inventory_image", index, quoted(preview))
            elif preview := entry.get("preview"):
                target = out / preview
                target.parent.mkdir(parents=True, exist_ok=True)
                if target.resolve() != (manifest.parent / preview).resolve():
                    shutil.copyfile(manifest.parent / preview, target)
                add("inventory_image", index, quoted(preview))
            for grip in entry.get("grips", ()):
                add("inventory_grip", index, *grip["position"], *grip["normal"], grip["radius"])
            if entry.get("override_socket") or entry.get("override_card"):
                offset = entry.get("override_socket",{}).get("card_offset_m",(0.,0.,0.))
                add("inventory_override",index,quoted(entry["override_interface"]),quoted(entry.get("fabrication_key","")),
                    int(bool(entry.get("override_socket"))),*offset)
            if material := entry.get("construction_material"):
                count = entry["construction_quantity"]
                if type(count) is not int or count <= 0:
                    raise ValueError(f"Invalid construction stock for {entry['part']}")
                add("construction_material", index, quoted(material), count)
                if fastener := entry.get("fastener"):
                    add("construction_fastener",index,quoted(json.dumps(fastener)))
            if tool := entry.get("construction_tool"):
                add("construction_tool",index,quoted(tool["kind"]),tool["head_standout_mm"])
            if entry.get("workpiece"):
                add("inventory_workpiece", index, *entry["rest_origin"])
            if bounds := entry.get("portable_bounds"):
                add("inventory_portable",index,*bounds[0],*bounds[1],quoted(entry.get("interaction_tool","")))
                if data.get("seated_text"):
                    for identity, control, allowed in portable_control_permissions(entry):
                        add("map_player_permission", quoted(identity), quoted(control), allowed)
                if wall := entry.get("portable_wall"):
                    add("inventory_portable_wall",index,*wall)
            if game_item := entry.get("game_item"):
                kind, mode, loaded = game_item["kind"], game_item["mode"], game_item["loaded"]
                if (
                    not entry.get("portable_bounds") or kind not in ("pistol", "case", "slug", "primer", "filler")
                    or not isinstance(mode, str) or bool(mode) != (kind in ("pistol", "case", "slug"))
                    or len(mode.encode("utf-8")) >= 32 or "\0" in mode or type(loaded) is not bool
                    or (loaded and kind != "pistol")
                ):
                    raise ValueError(f"Invalid game inventory item for {entry['part']}")
                add("inventory_game_item", index, quoted(kind), quoted(mode), int(loaded))
            if entry.get("output_item") and entry.get("programmer_socket"):
                add("inventory_programmer_socket",index,entry["programmer_socket"],indexes[entry["pickup_bin"]])
            elif entry.get("output_item"):
                add("inventory_output_item",index,indexes[entry["pickup_bin"]],quoted(entry["fabrication_key"]))
                if entry.get("print_template"):
                    add("inventory_print_template",index)
                if producer := entry.get("output_producer"):
                    add("inventory_output_producer",index,quoted(producer),quoted(entry.get("output_recipe", "")))
            if entry.get("chassis"):
                if schedule := entry.get("open_schedule"):
                    add("inventory_open_schedule",index,quoted(schedule))
                chassis_poses.append((index,next_pose,entry["members"]))
                add("inventory_chassis", index, *entry["rest_origin"], *entry["target_half"],
                    *(indexes[part] for part in entry["release"]))
            else:
                owners.update(dict.fromkeys(entry["members"], next_pose))
                if parent := entry.get("bench_parent"):
                    add("inventory_service", index, indexes[parent], int(entry.get("cover", False)),
                        *(indexes[part] for part in entry.get("release", ())))
                if board := entry.get("chip_board"):
                    add("inventory_chip_seat",index,indexes[entry["panel_cover"]] if entry.get("panel_cover") else -1,
                        quoted(board),quoted(entry["machine_owner"]))
                elif cover := entry.get("panel_cover"):
                    add("inventory_panel_board",index,indexes[cover],quoted(entry["fabrication_key"]),
                        quoted(entry["machine_owner"]),int(entry.get("rear_board",False)))
            if entry.get("output_bin"):
                add("inventory_output_bin",index)
                if socket := entry.get("programmer_socket"):
                    add("inventory_programmer_socket",index,socket)
            next_pose += 1
        for crystal in data.get("timing_crystals", ()):
            add("timing_crystal", *(quoted(crystal[key]) for key in ("board", "reference", "frequency")))
        if tower := data.get("office_tower"):
            add("office_tower",*tower)
        if bulletin := data.get("office_bulletin"):
            add("office_bulletin",quoted(bulletin["folder_env"]),*bulletin["face"])
        if (controller := data.get("energy_controller")) and controller.get("face"):
            add("energy_controller_face",*controller["face"])
        if office := data.get("office_stock"):
            add("office_stock",indexes[office["mail"]],*office["position"])
            if computer := office.get("computer"):
                add("office_computer",*computer)
            for entry in office["entries"]:
                add("stock_entry",indexes[entry["chassis"]],*(quoted(entry[key])
                    for key in ("key","description","typical","bin")))
        for index,entry in enumerate(items):
            if booklet := entry.get("booklet"):
                owners.update(dict.fromkeys(booklet["members"],next_pose))
                add("inventory_case_booklet",index,next_pose,quoted(booklet["machine"]),
                    *booklet["position"],*booklet["pivot"],*booklet["right"],*booklet["up"],
                    *booklet["normal"],*booklet["half"])
                next_pose += 1
            if entry.get("plate_mount"):
                add("inventory_plate_mount",index)
            if plate := entry.get("pcb_plate"):
                add("inventory_pcb_plate",index,indexes[plate])
            if option := entry.get("mount_variant"):
                add("inventory_mount_variant",index,indexes[option["plate"]],next_pose,quoted(option["key"]))
                owners.update(dict.fromkeys(option["members"],next_pose))
                next_pose += 1
            for fitting in entry.get("fittings",()):
                add("inventory_shift_fitting",index,next_pose,*fitting["offset"],quoted(fitting.get("name","")),
                    int(fitting.get("requires_revised_plate",False)))
                owners.update(dict.fromkeys(fitting["members"],next_pose))
                shifted_controls.update(dict.fromkeys(fitting["members"],next_pose))
                next_pose += 1
            for route in entry.get("harness_variants",()):
                revised = set(route["revised"])
                add("inventory_harness_variant",index,next_pose,
                    *(value for plate in route["plates"] for value in (indexes[plate],int(plate in revised))))
                if model := route.get("model"):
                    add("inventory_harness_model",index,quoted(model))
                    owners[model] = next_pose
                for grip in route["grips"]:
                    add("inventory_harness_grip",index,*grip["position"],*grip["normal"],grip["radius"])
                owners.update(dict.fromkeys(route["members"],next_pose))
                next_pose += 1
        for index, entry in enumerate(items):
            if mount := entry.get("knob_mount"):
                if mount.get("requires_revised_plate"):
                    retrofit_controls[entry["part"]] = index
                original = part_poses[index]
                fitting = shifted_controls.get(entry["part"],0)
                owners[entry["part"]] = original
                shaft,cap = next_pose,next_pose+1
                owners[mount["shaft"]],owners[mount["print"]] = shaft,cap
                next_pose += 2
                pointer = 0
                if mount["pointer"]:
                    pointer = next_pose
                    owners[mount["pointer"]] = pointer
                    service_pointer_poses[mount["pointer"]] = pointer
                    next_pose += 1
                add("inventory_knob_mount",index,indexes[mount["board"]],indexes.get(mount["plate"],-1),
                    shaft,cap,pointer,fitting,mount["seat_depth"],quoted(mount["revision"]),
                    int(mount.get("requires_revised_plate",False)))
    for binder in data.get("rack_binders", ()):
        right, up, normal = binder["axes"]
        centre = [p+n*binder["half"][2] for p,n in zip(binder["position"], normal, strict=True)]
        add("rack_binder", quoted(binder["rack"]), owners.get(binder["part"], 0),
            *centre, *right, *up, *normal, *binder["half"][:2])
        add("rack_manual_title",quoted(binder.get("title",binder["rack"])))
        if picture := binder.get("front_image"):
            add("rack_front_image",quoted(picture))
        for machine in binder.get("machines", ()):
            add("rack_manual_machine",quoted(machine["identity"]),quoted(machine["label"]))
        for finding in binder.get("inspection", ()):
            add("rack_inspection", quoted(finding["owner"]), quoted(finding["part"]), quoted(finding["issue"]))
        for machine, findings in machine_faults.items():
            if machine.startswith(binder["rack"] + "/"):
                for finding in findings:
                    if finding["issue"].startswith("Firmware"):
                        add("rack_inspection", quoted(machine[len(binder["rack"])+1:]), quoted(finding["part"]),
                            quoted(finding["issue"]))
    if monitor := data.get("map_display"):
        if parts := monitor.get("knob_parts"):
            for part in parts:
                owners[part] = next_pose
            add("monitor_knob_pose", next_pose)
            next_pose += 1
    for regions in data.get("faceplates", {}).values():
        for control in regions:
            if pointer := control.get("pointer"):
                pose = service_pointer_poses.get(pointer)
                if pose is None:
                    pose = owners[pointer] = next_pose
                    next_pose += 1
                add("light_panel_pose",pose,quoted(control["action"]),*control["center"],*control["normal"])
    layers = list(data.get("work_photo_selectors", ()))
    if data.get("compute_rack") and data.get("faceplates"):
        engine = Path(os.environ.get("ENGINE_TOY_ROOT", Path(__file__).resolve().parents[3] / "engine_toy"))
        sys.path.insert(0, str(engine))
        try:
            from rack_photo_regions import panel_layers
            layers.extend(panel_layers(data, {layer["layer"] for layer in layers}))
        finally:
            sys.path.pop(0)
    for layer in layers:
        name, pose = quoted(layer["layer"]), owners[layer["pointer"]]
        add("map_photo_state", quoted(layer["board"]), name, quoted(layer["field"]),
            layer.get("kind", "switch"), layer.get("step", 1), len(layer["poses"]), layer.get("initial", 0))
        for key, matrix in enumerate(layer["poses"]):
            add("map_photo_key", name, key, *layer["center"], *layer["half"], 1, pose, *matrix)
    if tone_table:
        for segment in data.get("tone_segments", ()):
            part = segment["part"]
            owners[part] = next_pose
            add("tone_segment", next_pose, quoted(part.rsplit("/", 1)[0]), segment["slot"], segment["segment"])
            next_pose += 1
    chassis_base_poses = set()
    if wifi := data.get("printer_wifi"):
        owners[wifi["antenna"]] = next_pose
        add("printer_wifi_antenna",next_pose,wifi["travel_m"])
        next_pose += 1
    if not standalone_walk:
        for field, record in (("printer_wifi","map_printer_wifi"),("paper_printer_wifi","map_paper_wifi")):
            if wifi := data.get(field):
                add(record,wifi["slots"],*(quoted(plug) for plug in wifi["plugs"]))
                for board in wifi["boards"]:
                    path = Path(board["descriptor"])
                    if path.is_absolute() or ".." in path.parts:
                        raise ValueError("Invalid printer Wi-Fi board package")
                    (out / path).parent.mkdir(parents=True,exist_ok=True)
                    shutil.copyfile(manifest.parent / path,out / path)
                    add(record+"_board",quoted(board["owner"]),quoted(path.as_posix()))
                if laser := wifi.get("laser"):
                    path = Path(laser["descriptor"])
                    if path.is_absolute() or ".." in path.parts:
                        raise ValueError("Invalid office laser board package")
                    (out / path).parent.mkdir(parents=True,exist_ok=True)
                    shutil.copyfile(manifest.parent / path,out / path)
                    add("map_paper_laser",quoted(laser["owner"]),quoted(path.as_posix()),
                        int(laser.get("separator_pad",False)))
                    add("paper_output",quoted(wifi["tray"]))
                    catalogue = manifest.parent / "blueprint-library" / "paper-catalogue.json"
                    if catalogue.is_file():
                        for sheet in json.loads(catalogue.read_bytes()):
                            document = Path(sheet["document"])
                            if document.name != sheet["document"] or document.suffix != ".svg":
                                raise ValueError("Invalid printable schematic")
                            add("paper_sheet",quoted(sheet["label"]),quoted((Path("blueprint-library") / document).as_posix()),
                                int("construction" in sheet))
                            if construction := sheet.get("construction"):
                                for material, count in construction["materials"].items():
                                    if not material or type(count) is not int or count <= 0:
                                        raise ValueError("Invalid construction sheet material requirement")
                                    add("paper_material", quoted(material), count)
                                add("paper_tool", quoted(construction["required_tool"]))
                                for part in construction["parts"]:
                                    add("paper_ghost_box", *part["at_m"], *part["half_m"])
    receivers = data.get("game_io", {}).get("ai_receivers", ()) if data.get("map_machine") else ()
    if receivers:
        if len(receivers) != 2 or {plug["actor"] for plug in receivers} != {"resident", "player"}:
            raise ValueError("Game I/O needs distinct resident and player receiver plugs")
        for plug in receivers:
            part = plug["part"]
            if not plug["inserted"] or part in owners:
                raise ValueError("Game I/O receiver plugs must have unique seated parts")
            owners[part] = next_pose
            next_pose += 1
    for index,pose,members in chassis_poses:
        poses = sorted({owners.setdefault(part,pose) for part in members})
        if pose in poses:
            chassis_base_poses.add(pose)
        add("inventory_chassis_poses",index,*poses)
    resident = data.get("resident", {}).get("placement")
    if resident and data.get("resident_rack") and not standalone_walk:
        owners[resident] = next_pose
        add("resident", next_pose)
        next_pose += 1
        next_pose = _package_avatar_poses(data, owners, next_pose, add, avatar_templates)
    if (plants := data.get("plants")) and data.get("map_machine") and not standalone_walk:
        next_pose = _package_plants(plants, owners, next_pose, out, plant_law, add)
    garden = data.get("garden_play") if data.get("map_machine") else None
    terrain = {}
    if garden:
        soil = garden["wheelbarrow"]
        add("garden_soil", quoted(garden["shovel"]["part"]), soil["capacity_l"], soil["initial_l"])
        for stratum in garden.get("ground_strata", ()):
            # what the lot's ground is made of by depth: depth, material, vein and the vein's share (house_terrain)
            add("ground_stratum", *stratum)
        for material, numbers in enumerate(garden.get("ground_soils", ())):
            # the material's numbers for packing (excavation_water.GROUND_SOIL)
            add("ground_soil", material, *numbers)
        if backfill := garden.get("ground_backfill"):
            add("ground_backfill", *backfill)
        if meter := garden.get("water_meter"):
            add("irrigation_controls", *garden["programmer"], *meter["position"], *soil["position"],
                meter["regulated_kpa"], meter["min_kpa"], meter["rated_l_s"], meter["flow_coefficient"],
                soil["slots"])
            for name, profile in soil["profiles"].items():
                add("irrigation_profile", quoted(name), profile["capacity_mm"], profile["infiltration_mm_s"],
                    profile["drain_mm_s"])
            for slot, board in soil.get("boards", {}).items():
                add("irrigation_soil_board", int(slot), quoted(board))
            for number, region in garden["regions"].items():
                if region["identity"] in meter["regions"]:
                    add("irrigation_region", int(number), region["nozzle_l_s_at_100_kpa"])
            data["placements"].extend(garden.get("unseated_meshes", ()))
            for slot in garden["slots"]:
                owners[slot["part"]] = next_pose
                add("irrigation_slot", next_pose, slot["number"] if slot["installed"] else 0)
                next_pose += 1
        blocks = []
        for surface in walk.get("terrain_surfaces", ()):
            part = surface["part"]
            if part not in garden["terrain"]:
                continue
            terrain[part] = owners[part] = next_pose
            next_pose += 1
            polygon = surface["polygon_m"]
            bounds = tuple((min(p[axis] for p in polygon), max(p[axis] for p in polygon)) for axis in (0, 2))
            blocks.append((garden["terrain"][part], bounds))
            add("garden_block", quoted(part), terrain[part], polygon[0][1], *(v for pair in bounds for v in pair),
                garden["terrain"][part])
        if erosion := garden.get("erosion"):
            name = Path(erosion["library"]).name
            shutil.copyfile(manifest.parent / "native" / name, out / name)
            if tuple(erosion["outputs"]) != ("flux",):
                raise ValueError("Invalid yard erosion kernel output")
            add("garden_flux", quoted(name), quoted(erosion["entry"]),
                *(erosion["inputs"].index(field) for field in ("height_a", "height_b", "spacing")))
            for i, (region, a) in enumerate(blocks):
                for j in range(i + 1, len(blocks)):
                    peer, b = blocks[j]
                    if peer != region:
                        continue
                    for axis in (0, 1):
                        shared = min(a[1-axis][1], b[1-axis][1]) - max(a[1-axis][0], b[1-axis][0])
                        touching = min(abs(a[axis][0] - b[axis][1]), abs(b[axis][0] - a[axis][1])) < 1e-6
                        if touching and shared > 1e-6:
                            spacing = abs(sum(a[axis]) - sum(b[axis])) * .5
                            add("garden_erosion_edge", i, j, spacing, shared * spacing)
    if (press := data.get("wall_press")) and data.get("map_machine"):
        turing = Path(__file__).resolve().parents[2]
        engine = Path(os.environ.get("ENGINE_TOY_ROOT", turing.parent / "nogodsnomasters" / "engine_toy"))
        if not (engine / "house_wall_press.py").is_file():
            engine = turing.parent / "engine_toy"
        if (engine / "house_wall_press.py").is_file():
            nodus = Path(os.environ.get("NODUS_ROOT", turing.parent / "nodus")).resolve()
            add("wall_press_worker", *(quoted(value) for value in
                (sys.executable,(engine / "house_wall_press.py").resolve(),assets_dir,turing,nodus,
                 os.environ.get("NODUS_HEADLESS_LIB",""))),walk["site"]["grade_y_m"])
            (out / "wall-press-authoring.json").write_text(json.dumps(press.get("authoring_inputs",{})), encoding="utf-8")
            (out / "wall-press-layout.json").write_text(json.dumps(press["controls"]),encoding="utf-8")
            for control in press["controls"]:
                add("wall_press_target", quoted(control["key"]), quoted(control["label"]),
                    control["axis"], control["plane"], *control["low"], *control["high"], control["sign"],
                    control["forward"], control["inward"], int(control.get("has_opening",False)))
                if runtime := control.get("runtime"):
                    add("wall_press_soil",runtime["speed"],runtime["soil_start"],runtime["cavity"],
                        runtime["saved_heave"],runtime["area"],*(runtime["lawn"] or (0.,0.,0.,0.)))
                for part, anchor, mode in itertools.chain(
                    ((part,0.,0) for part in control["members"]),
                    ((part,anchor,1) for part, anchor in control["slabs"].items()),
                    ((part,0.,2) for part in control["terrain"]),
                ):
                    if part not in owners:
                        owners[part] = next_pose
                        next_pose += 1
                    add("wall_press_member", owners[part], mode, anchor)
            for index in range(48):
                tile = list(press["tile"])
                tile[3] = f"wall-press/press-soil-{index}/press-soil.tile"
                owners[tile[3]] = next_pose
                data["placements"].append(tile)
                add("wall_press_tile", next_pose)
                add("surface", -.5,.5,-.5, .5,.5,-.5, -.5,.5,.5, next_pose)
                add("box", next_pose, 1, 0,0,0, .5,.5,.5, 1,0,0,0,1,0,0,0,1, 1, 1)
                next_pose += 1
        for site in press.get("excavations", ()):
            axis,sign,plane=site["axis"],site["sign"],site["plane"]
            cross=2-axis
            across=site["across"]/site["columns"]
            height=site["rise"]*site["layers"]
            add("excavation_site",quoted(site["wall"]),site["layers"],site["packing"],site["cavity"],site["grade"])

            def part(name, center, size, *, moving=False, turf=False, support=False):
                nonlocal next_pose
                mesh=list(press["tile" if turf else "excavation_tile"])
                if moving:
                    mesh[3]=f'@excavation/{site["wall"]}/{name}'
                    pose=owners[mesh[3]]=next_pose
                    next_pose+=1
                    add("box",pose,int(support),0,0,0,.5,.5,.5,1,0,0,0,1,0,0,0,1,1,1)
                else:
                    pose=0
                    # a static excavation part has no pose; it is still the part it is
                    mesh += [None] * (15 - len(mesh))
                    mesh[14] = f'excavation/{site["wall"]}/{name}'
                    mesh[4]=[[s if i==j else 0. for j in range(3)] for i,s in enumerate(size)]
                    mesh[5]=center
                    add("box",0,int(support),*center,*(s*.5 for s in size),1,0,0,0,1,0,0,0,1,1,1)
                if support:
                    x,y,z=(0.,.5,0.) if moving else (center[0],center[1]+size[1]*.5,center[2])
                    a,b=(.5,.5) if moving else (size[0]*.5,size[2]*.5)
                    add("surface",x-a,y,z-b,x+a,y,z-b,x-a,y,z+b,pose)
                data["placements"].append(mesh)
                return pose

            def box_at(along,y,side,d,h,w):
                center,size=[0.]*3,[0.]*3
                center[axis],center[1],center[cross]=plane+sign*along,y,site["left"]+side
                size[axis],size[1],size[cross]=d,h,w
                return center,size

            depth=site["depth"]*site["depth_cells"]
            floor=site["floor"]
            part("floor",*box_at(depth*.5,floor-.12,site["across"]*.5,depth,.24,site["across"]),support=True)
            part("ceiling",*box_at(depth*.5,floor+height+.16,site["across"]*.5,depth,.32,site["across"]+.48))
            part("end",*box_at(depth+.12,floor+height*.5,site["across"]*.5,.24,height,site["across"]+.48))
            for index,side in enumerate((-.12,site["across"]+.12)):
                part(f"side-{index}",*box_at(depth*.5,floor+height*.5,side,depth,height,.24))
            for depth_index in range(site["depth_cells"]):
                for column in range(site["columns"]):
                    for level in range(site["layers"]):
                        center,size=box_at((depth_index+.5)*site["depth"],floor+(level+.5)*site["rise"],
                                           (column+.5)*across,site["depth"],site["rise"],across)
                        pose=part(f"cell-{depth_index}-{column}-{level}",center,size,moving=True)
                        add("excavation_cell",pose,*center,*size)
            left,right,back,front=site["lawn"]
            dx,dz=(right-left)/3,(front-back)/3
            for i in range(3):
                for j in range(3):
                    x,z=left+(i+.5)*dx,back+(j+.5)*dz
                    pose=part(f"spoil-{i}-{j}",(x,0.,z),(dx,1.,dz),moving=True,turf=True,support=True)
                    add("excavation_spoil",pose,x,z,dx,dz,min(i+1,3-i)*min(j+1,3-j))
    if (travel := data.get("go_to")) and data.get("map_machine"):
        add("map_go_to", quoted(travel["board"]), quoted(travel["revision"]))
    for board in data.get("player_seat_boards", ()):
        add("map_player_seat_board", quoted(board["board"]), board["reserved"], board["public"])
    if data.get("seated_text"):
        if not data.get("map_machine") or not data.get("player_seat_boards") or not data.get("seated_safe"):
            raise ValueError("Seated text requires the fitted map, Player and Safe machines")
        add("map_player_journeys")
        add("map_retain_player_inventory")
        add("map_seated_safe", quoted(data["seated_safe"]))
        shutil.copyfile(manifest.parent / "safe-cabinet.machine.json", out / "safe-cabinet.machine.json")
    if (reader := data.get("joystick_reader")) and data.get("map_machine"):
        add("map_joystick_reader",quoted(reader["board"]),quoted(reader["game_io_board"]))
    if (antenna := data.get("antenna_driver")) and data.get("map_machine"):
        add("map_antenna_driver",quoted(antenna["board"]))
    if data.get("map_machine"):
        for kind in ("av","data"):
            if dish := data.get(kind+"_dish"):
                add("map_"+kind+"_dish",quoted(dish["board"]))

    if (game_io := data.get("game_io")) and data.get("map_machine"):
        add("map_game_io",quoted(game_io["part"]))
        for card in game_io["cards"]:
            owners[card]=next_pose
            next_pose+=1
        add("game_io",*game_io["at"],*(owners[card] for card in game_io["cards"]))
        for plug in receivers:
            add("game_receiver", quoted(plug["actor"]), owners[plug["part"]], *plug["at"])
    if (weather := data.get("property_services", {}).get("weather")) and data.get("map_machine"):
        boards=weather.get("boards", {})
        if boards:
            access=weather["access"]
            add("roof_weather", *access["bottom"], *access["top"], *access["from"], *access["to"],
                *(quoted(boards[stage]) for stage in ("cloud","sun","season","moon")))
            if heavens := weather.get("heavens"):
                _package_heavens(heavens, out, add, quoted, boards["cloud"])
    if data.get("map_machine") and not standalone_walk:
        terrain_links = [fiber for fiber in data.get("fiber_backbone", ()) if fiber.get("updates")]
        if terrain_links:
            updates = [fiber["updates"] for fiber in terrain_links]
            publishers = {record["publisher"] for record in updates}
            if (len(publishers) != 1 or not all(publishers) or len(updates) != 3 or
                {record["service"] for record in updates} != {"pond", "irrigation", "soil"} or
                len({record["receiver"] for record in updates}) != 3):
                raise ValueError("Terrain geometry needs one publisher and three placed receivers")
            add("map_terrain_geometry", quoted(publishers.pop()))
            for fiber, record in zip(terrain_links, updates, strict=True):
                if (fiber.get("transport") != "nodus-fifo" or not fiber.get("from") or not fiber.get("to") or
                    (record.get("payload"),record.get("bytes")) not in {("terrain-region-v1",192),("terrain-region-v2",832)} or
                    type(record.get("slots")) is not int or not 1 <= record["slots"] <= 16 or
                    record.get("keep") != record["slots"] or not record["receiver"]):
                    raise ValueError("Terrain geometry must use a drop-oldest inline snapshot FIFO")
                add("map_terrain_fiber", quoted(record["service"]), quoted(record["receiver"]), record["slots"])
    if (pond := data.get("pond")) and data.get("map_machine"):
        for name in (pond["water"],pond["jet"]):
            owners[name]=next_pose
            next_pose+=1
        add("pond_service",owners[pond["water"]],owners[pond["jet"]],*pond["origin"],pond["length"],
            pond["initial"],pond["capacity"],pond["area"],pond["angle"],
            *pond["controls"]["shutoff"],*pond["controls"]["program"])
        if clock := pond.get("clock_input"):
            add("map_pond_clock",quoted(clock["part"]))
            add("pond_clock_input",*clock["at"])
        fields={"valve":("gate","angle"),"pipe":("pressure","aperture","length"),
                "water":("volume","flow","dt","capacity")}
        if level := pond.get("float"):
            owners[level["ball"]]=next_pose
            next_pose+=1
            add("map_pond_float",quoted(level["source"]),quoted(level["coil"]))
            add("pond_float",owners[level["ball"]],level["low"],level["high"],level["length"])
            fields["float"]=("volume","low","high","closed_loop")
        for index,(stage,inputs) in enumerate(fields.items()):
            kernel=pond["kernels"][stage]
            name=Path(kernel["library"]).name
            shutil.copyfile(manifest.parent/"native"/name,out/name)
            add("pond_kernel",index,quoted(name),quoted(kernel["entry"]),quoted(pond["boards"].get(stage,"")),
                *(kernel["inputs"].index(field) for field in inputs))
    pond_terrain = data.get("pond_excavation") if data.get("map_machine") and not standalone_walk else None
    if pond_terrain:
        region = pond_terrain
        origin, dimensions, spacing = region["origin"], region["dimensions"], region["spacing"]
        if (not all(type(n) is int and n > 0 for n in dimensions) or len(dimensions) != 3 or
            math.prod(dimensions) > 3072 or not .1 <= spacing <= 2.):
            raise ValueError("Invalid pond excavation lattice")
        floor_pose = owners[region["floor_part"]] = next_pose
        next_pose += 1
        add("pond_terrain", region["site"], floor_pose, *origin, *dimensions, spacing, *region["center"],
            region["intake_radius"], region["pore_fraction"], region["spill_steps"], region["terrain_strength_pa"])
        if spill := region.get("spill_control"):
            add("pond_spill_control", *spill["position"])
        for kind in ("water", "soil"):
            timing = region.get("timing", {}).get(kind, {})
            interval, step = timing.get("interval_s", .125), timing.get("step_s", .125)
            if not .125 <= interval <= 10. or not 0. <= step <= .5:
                raise ValueError(f"Invalid {kind} terrain update cadence or numerical step")
            add("pond_timing", kind, interval, step)
            if button := region.get("timing_controls", {}).get(kind):
                add("pond_timing_control",kind,*button["position"])
        x,y,z = region["center"]
        reach = region["intake_radius"] * .7071
        add("box",floor_pose,1,x,y-.02,z,reach,.02,reach,1,0,0,0,1,0,0,0,1,1,1)
        # The bottom out to the step on the basin's side, on the tile's pose: it goes when the pond is dug.
        for bottom in walk.get("pond_floor") or [
                {"polygon_m":[[x+i*reach,y,z+j*reach] for i,j in ((-1,-1),(1,-1),(1,1),(-1,1))]}]:
            polygon = bottom["polygon_m"]
            add("surface", *polygon[0], *polygon[1], *polygon[-1], floor_pose)
        for kind, inputs, outputs in (
            ("balance", ("pore_water_l","free_water_l","pore_capacity_l","incoming_l","infiltration_limit_l",
                         "drainage_limit_l","free_capacity_l"),("pore_next_l","free_next_l","spill_l","drained_l")),
            ("collapse", ("donor_mass","donor_water_l","donor_pore_capacity_l","receiver_mass","gravity_open",
                          "exposed","saturation_limit","motion_limit","packing"),
                         ("moved_mass","moved_water_l","packed_height")),
            ("port", ("source_l","room_l","head_m","area_m2","dt_s","open_fraction","closed_permeability",
                      "backing_permeability"),("transfer_l","port_permeability")),
        ):
            if kind not in region["laws"] and kind=="port":
                continue
            law = region["laws"][kind]
            library = Path(law["library"]).name
            shutil.copyfile(manifest.parent/"native"/library,out/library)
            add("pond_terrain_law",kind,quoted(library),quoted(law["entry"]),
                *(law["inputs"].index(name) for name in inputs),*(law["outputs"].index(name) for name in outputs))
        if press := region["laws"].get("press"):
            # packs `lanes` cells of soil a call (excavation_water.soil_press); the values in the ground machine's order
            library = Path(press["library"]).name
            shutil.copyfile(manifest.parent/"native"/library,out/library)
            add("ground_press_law",quoted(library),quoted(press["entry"]),press["lanes"],
                *(press["inputs"].index(name) for name in (
                    "solid","packing","room","settle","resting_pa","past_pa","void_ratio","compression_index",
                    "densest_void_ratio","loose_packing","water_l","cell_l","friction_rad","cohesion_pa","distance_m","rise_m","cell_m",
                    "contact_pa","contact_radius_m","depth_m")),
                *(press["outputs"].index(name) for name in (
                    "solid_next","packing_next","pushed_on","water_next_l","water_on_l","height","reach")))
        tile = data["wall_press"]["excavation_tile"]
        for i in range(math.prod(dimensions)):
            for layer, material in (("soil",tile[2]),("water","marble_clear_glass")):
                mesh = list(tile)
                mesh[2], mesh[3] = material, f"pond/terrain-{i}/pond-terrain.{layer}"
                owners[mesh[3]] = next_pose
                data["placements"].append(mesh)
                next_pose += 1
            add("pond_terrain_cell",next_pose-2,next_pose-1)
            add("box",next_pose-2,1,0,0,0,.5,.5,.5,1,0,0,0,1,0,0,0,1,1,1)
        # One frame per physical three-length bundle, using the same unit box
        # instances as the terrain. The construction ledger places each set.
        for item,entry in enumerate(data.get("inventory_parts",())):
            if entry.get("construction_material")!="raw-pine":
                continue
            if entry["construction_quantity"]!=3 or len(entry["members"])!=3:
                raise ValueError("A tunnel frame needs two posts and one cap")
            pine=next(p for p in data["placements"] if p[3]==entry["part"])
            for member in ("left","right","cap"):
                mesh=list(tile)
                mesh[2],mesh[3]=pine[2],f"wall-press/shoring-{item}/shoring.{member}"
                if len(mesh)>13:
                    mesh[13]=pine[13]
                owners[mesh[3]]=next_pose
                data["placements"].append(mesh)
                add("box",next_pose,0,0,0,0,.5,.5,.5,1,0,0,0,1,0,0,0,1,1,0)
                next_pose+=1
            add("tunnel_lumber",item,next_pose-3,next_pose-2,next_pose-1)
        for leaf in region.get("quadrants",()):
            add("pond_quadrant",leaf["key"],leaf["x"],leaf["z"],leaf["size"])
        if layout := data.get("pond_aquarium_layout"):
            add("pond_aquarium", int(layout["installed"]), layout.get("shell_allowable_pa", 80000.),
                *(value for corner in layout["chamber_clearance_m"] for value in corner),
                *(value for corner in layout["entrance_clearance_m"] for value in corner),
                *layout["anchor_m"], *layout["approach_m"], owners.get("pond_aquarium/entry_hatch/leaf", 0))
            if stack:=layout.get("stack"):
                roles=("top","bottom","lock","column","plunger")
                members={**stack["ports"],**stack["motion"]}
                if layout["installed"] and set(members)!=set(roles):
                    raise ValueError("Incomplete airlock pose set")
                for role in ("lock","column","plunger"):
                    if role in members:
                        owners[members[role]]=next_pose
                        next_pose+=1
                add("aquarium_stack",layout["section"]["radius_m"],layout["section"]["height_m"],
                    stack["radius"],stack["storeys"]*stack["pitch"],stack["collar"],stack["piston_radius"],
                    stack["stroke"],stack["aperture"],stack["seal"],stack["grate"],
                    *(owners[members[tag]] if tag in members else 0 for tag in roles),
                    *(v for tag in ("raise","lower") for v in stack["controls"].get(tag,(0.,0.,0.))))
    if blueprint and (cards := blueprint.get("structural_cards")):
        if set(cards)-{"planner"} != {"integrity", "breakage"} or not all(cards.values()):
            raise ValueError("Invalid Blueprint Desk structural card sockets")
        add("pond_structure_cards",quoted(cards["integrity"]),quoted(cards["breakage"]))
        if plans:=blueprint.get("room_plans"):
            add("desk_planner",quoted(cards["planner"]),*plans["button"])
            for plan in plans["rooms"]:
                add("desk_room",plan["key"],quoted(plan["label"]),*plan["colour"],*plan["low"],*plan["high"])
                for box in plan["boxes"]:
                    add("desk_projection",box["kind"],*box["center"],*box["half"])
                for job in plan["jobs"]:
                    add("desk_job",quoted(job["label"]),quoted(job["material"]),job["count"])
    if pond_terrain and (press:=data.get("wall_press")):
        # Keep irrigation's already editable plots on their existing soil controls.
        for box in walk["collision_boxes"]:
            part=box["part"]
            if (box.get("role") not in {"yard-grade","yard-soil"} or part in owners or
                not part.startswith("site/house-site.") or not part.endswith(("_soil","_turf"))):
                continue
            terrain[part]=owners[part]=next_pose
            add("grade_slab",next_pose,int(box["role"]=="yard-grade"),*box["center_m"],*box["half_extent_m"])
            next_pose+=1
        # Spare mesh instances, unrelated to lot area. Only touched columns split.
        for i in range(384):
            for layer,name in enumerate(("tile","excavation_tile")):
                mesh=list(press[name])
                mesh[3]=f"yard/grade-{i}/grade.{name}"
                owners[mesh[3]]=next_pose
                data["placements"].append(mesh)
                add("surface",-.5,.5,-.5,.5,.5,-.5,-.5,.5,.5,next_pose)
                add("box",next_pose,1,0,0,0,.5,.5,.5,1,0,0,0,1,0,0,0,1,1,1)
                next_pose+=1
            add("grade_piece",next_pose-2,next_pose-1)
    for link in walk["connections"]:
        if lift := link.get("lift"):
            car_pose, gate_pose, west_pose, east_pose = range(next_pose, next_pose + 4)
            owners.update(dict.fromkeys(lift["car_members"], car_pose))
            owners[lift["gate"]]=gate_pose
            owners.update(zip(lift["leaves"], (west_pose, east_pose)))
            terrain[link["car"]]=car_pose
            add("map_freight_lift",car_pose,gate_pose,west_pose,east_pose,
                *(coordinate for point in lift["controls_m"] for coordinate in point),quoted(lift["controller"]))
            engine = Path(os.environ.get("ENGINE_TOY_ROOT", Path(__file__).resolve().parents[3] / "engine_toy"))
            sys.path.insert(0, str(engine))
            try:
                from freight_lift_control import write_controller
                write_controller(out)
            finally:
                sys.path.pop(0)
            add("map_freight_board",quoted(lift["controller"]))
            add("map_chip",quoted("nodus"),quoted("freight_control_in"))
            add("map_chip",quoted("nodus"),quoted("freight_control_out"))
            add("map_chip",quoted("python"),quoted("freight_lift_control:step"))
            next_pose += 4
    next_pose = _package_studio_units(data.get("studio_units", ()), data["placements"], assets,
                                      data.get("house_electrical", {}).get("light_branches", {}),
                                      owners, shifted_controls, next_pose, add, quoted)
    next_pose = _package_studio_cords(data.get("studio_cords", ()), owners, next_pose, add, quoted)
    for surface in surfaces:
        polygon = surface["polygon_m"]
        add("surface", *polygon[0], *polygon[1], *polygon[-1], terrain.get(surface["part"], 0))
    if meter := (data.get("compute_rack") or {}).get("cable_meter"):
        if len(meter) != 12 or len(set(meter)) != 12 or any(part in owners for part in meter):
            raise ValueError("The cable worker needs twelve independent LED poses")
        first = next_pose
        for part in meter:
            owners[part] = next_pose
            next_pose += 1
        add("map_compute_cable_meter", *range(first, next_pose))
    add("poses", next_pose)

    boxes = walk["collision_boxes"]
    for box in boxes:
        add("box", owners.get(box["part"], 0), int(box["part"] in surface_parts),
            *box["center_m"], *box["half_extent_m"], *(x for axis in box["axes"] for x in axis),
            box.get("walk_radius_scale", 1), int(box.get("walk_support", True)))
    if data.get("map_machine"):
        for i, entry in enumerate(data.get("inventory_parts",())):
            if bounds := entry.get("portable_bounds"):
                low, high = bounds
                add("box",part_poses[i],0,*((a+b)*.5 for a,b in zip(low,high)),
                    *((b-a)*.5 for a,b in zip(low,high)),1,0,0,0,1,0,0,0,1,1,1)
    lot = walk["site"]["lot_m"]
    lowest = min(s["polygon_m"][0][1] for s in surfaces)
    if pond_terrain:
        lowest = min(lowest, pond_terrain["origin"][1])
    add("minimum", min(p[0] for p in lot), lowest - .30,
        min(p[1] for p in lot))
    add("maximum", max(p[0] for p in lot),
        max(b["center_m"][1] + sum(abs(a[1]) * r for a, r in zip(b["axes"], b["half_extent_m"]))
            for b in boxes) + 3, max(p[1] for p in lot))
    camera = walk["camera"]["first_person"]
    add("camera", *camera["eye_m"], *camera["target_m"], camera["fov_degrees"], camera["eye_height_m"])
    rates = assets["studioPlayer"]["control_policy"]
    add("controls", 2.1, rates["run_multiplier"], 3.6, rates["look_sensitivity"])

    add("sun", *data["sun"]["direction"], *data["sun"]["color_linear"])
    material_ids = assets["material_index"]
    with (out / "inventory-materials.txt").open("w", encoding="utf-8") as catalogue:
        for name, material in material_ids.items():
            catalogue.write(f"{json.dumps(name)} {material}\n")

    if phong_glyphs:
        add("phong_led", material_ids["rack_led_blue"])
    if screen := data.get("light_profile_display"):
        add("light_profile_display", material_ids["display_screen"], *screen["pixels"], *screen["center"],
            *screen["right"], *screen["up"], *screen["normal"])
    if tv := data.get("lab_tv"):
        add("lab_tv", material_ids["display_screen"], *tv["pixels"], *tv["center"], *tv["right"],
            *tv["up"], *tv["normal"])
    for layer, monitor in data.get("hdr_monitors", {}).items():
        add("hdr_monitor", layer, material_ids["display_screen"], *monitor["pixels"], *monitor["center"],
            *monitor["right"], *monitor["up"], *monitor["normal"])
    if blueprint:
        monitor = blueprint["screen"]
        add("blueprint_screen", material_ids["display_screen"], *monitor["pixels"], *monitor["center"],
            *monitor["right"], *monitor["up"], *monitor["normal"])
        for item in blueprint["controls"]:
            add("blueprint_control", item["action"], *item["center"], *item["half"])
        if projector:
            add("wall_projector", *projector["pixels"], *projector["lens"], *projector["target"], *projector["half"])
        src_library = manifest.parent / "blueprint-library"
        library = out / "blueprint-library"
        if src_library != library:
            shutil.copytree(src_library, library, dirs_exist_ok=True,copy_function=_package_static_file)
            shutil.copy2(manifest.parent / "blueprint-projection.bmp", out / "blueprint-projection.bmp")
        (out / "fiber-backbone.json").write_text(json.dumps(data["fiber_backbone"], indent=2), encoding="utf-8")
        cards = json.loads((library / "catalog.json").read_text(encoding="utf-8"))
        with (library / "cards.txt").open("w", encoding="utf-8", newline="\n") as stream:
            for card in cards:
                bounds = " x ".join(f"{value:g}" for value in card["bounds_m"])
                details = [f"{card['parts']} parts   |   Bounds {bounds} m"]
                if card["ports"]:
                    details.append("Ports: " + ", ".join(card["ports"]))
                materials = sorted(card["materials"], key=card["materials"].get, reverse=True)[:6]
                details.append("Materials: " + ", ".join(materials))
                for circuit in card["circuits"]:
                    for board in circuit["boards"]:
                        status = ("layout unavailable" if "layout_error" in board else
                                  f"{board['unrouted']} unrouted")
                        details.append(f"{board['board']}: {', '.join(board['chips'])}   ({status})")
                values = [card["title"], card["identity"], card["room"], card["drawing"], *details]
                stream.write(" ".join(quoted(value) for value in values) + "\n")
    _package_face_controls(data.get("faceplates", {}), shifted_controls, retrofit_controls, add, quoted)
    from .abstract_ui_terminal import package_terminals
    package_terminals(data, add, quoted)
    write_faceplate_cache(data,out/"faceplates.json")
    if monitor := data.get("map_display"):
        add("monitor", material_ids["display_screen"], *monitor["pixels"], *monitor["center"],
            *monitor["right"], *monitor["up"], *monitor["normal"])
        for level in monitor["levels"]:
            add("monitor_level", *level)
        if roster := monitor.get("roster"):
            add("monitor_roster", *roster["pixels"], *roster["center"], *roster["right"], *roster["up"], *roster["normal"])
            for control in monitor["controls"]:
                add("monitor_control", control["action"], *control["center"], *control["half"])
        names = ("map-screen.bmp",) if roster else ("map-screen.bmp", "map-player.bmp")
        for name in names:
            if manifest.parent != out:
                shutil.copy2(manifest.parent / name, out / name)
    # Independent Studio records let the pin voltages change one lens without
    # changing other instances of its stock material. The shader stays shared.
    lamp_slots={}
    for key in data.get("hal_panel",{}).get("keys",{}):
        for name,table in assets["materials"].items():
            stride=table["floats_per_record"]
            records=table["data"]
            slot=len(records)//stride
            if lamp_slots.setdefault(key,slot)!=slot:
                raise ValueError("Inconsistent Studio lamp material slots")
            src=material_ids["rack_led_blue"]*stride
            records.extend(records[src:src+stride])
            if name=="pbr":
                for i,colour in enumerate(("red","green","blue")):
                    template=material_ids["rack_led_"+colour]*stride
                    records[slot*stride+8+i]=records[template+8+i]
    # A faulted machine is a broken system: every one of its parts draws in a red-tinted copy of its material.
    fault_slots={}
    for _,_,name,part,*_ in data["placements"]:
        if part in fault_parts and (material := material_ids[name]) not in fault_slots:
            for table_name,table in assets["materials"].items():
                stride=table["floats_per_record"]
                slot=len(table["data"])//stride
                if fault_slots.setdefault(material,slot)!=slot:
                    raise ValueError("Inconsistent Studio fault material slots")
                table["data"].extend(_fault_tint(table["data"],material*stride,stride,table_name))
    for name, table in assets["materials"].items():
        np.asarray(table["data"], dtype="<f4").tofile(out / f"{name}.f32")
        add("material", name, len(table["data"]))
    pbr = assets["materials"]["pbr"]
    geometry = manifest.with_name("studio-property.f32")
    coordinates = np.memmap(geometry, mode="r", dtype="<f4")
    if coordinates.size != data["float_count"]:
        raise ValueError("Incomplete Studio property geometry")
    if avatar_geometry:
        coordinates = np.concatenate([coordinates, *avatar_geometry])
    _package_emissive_lights(data["placements"], coordinates, assets, add)
    # One geometry range per shape, with each authored placement in a separate
    # instance record. The SDL shell uploads each range exactly once.
    shapes = {}
    bounds = []
    visibility_layout = []
    visibility_groups = {}
    visibility_members = []
    occluders = []
    vertex_count = 0
    sheet_meshes = {item["sheet_mesh"]["part"]:item["sheet_mesh"]
                    for item in data.get("inventory_parts",()) if "sheet_mesh" in item}
    mounted_models = set(data.get("mounted_mesh_models",data.get("mounted_pcb_models",())))
    print_catalogue = []
    print_parts = data.get("printer_meshes",{})
    inventory_placements = {index for selection in inventory_images for index in selection}
    image_ranges = {}
    register = ObjectRegister()
    instance_records = 0
    inventory_instances = {}
    inventory_pose_set = set(part_poses) if data.get("seated_text") else set()
    avatar_hit_groups=data.get("avatar_hit_groups",{})
    avatar_circulation_regions=_package_avatar_circulation(data,add,quoted)
    if avatar_circulation_regions:
        _package_avatar_circulation_law(out,add,quoted)
    resident_slot=next((index for index,person in enumerate(data.get("map_occupants",()))
                        if person["identity"]=="Resident"),None)
    library_assignments, shape_measures = [], {}
    photo_parts = []
    with (out / "geometry.f32").open("wb") as geometry_out:
        def mesh_range(offset, count, *, reservation=0, owner=None):
            nonlocal vertex_count
            if offset < 0 or count <= 0 or count % 9 or offset + 2 * count > coordinates.size:
                raise ValueError("Invalid Studio mesh range")
            key = offset, count, owner
            if key not in shapes:
                positions = coordinates[offset:offset + count].reshape(-1, 3)
                vertices = np.empty((count // 3, 6), dtype="<f4")
                vertices[:, :3] = positions
                vertices[:, 3:] = coordinates[offset + count:offset + 2 * count].reshape(-1, 3)
                vertices.tofile(geometry_out)
                if reservation:
                    if reservation < len(vertices) or reservation % 3:
                        raise ValueError("Sheet mesh does not fit its cutter tray")
                    np.zeros((reservation-len(vertices),6),dtype="<f4").tofile(geometry_out)
                low, high = positions.min(axis=0), positions.max(axis=0)
                shapes[key] = vertex_count, positions.mean(axis=0), (low+high)*.5, (high-low)*.5
                vertex_count += reservation or len(vertices)
            return shapes[key]

        handles={feed["selector"]+suffix:feed["id"]
                 for feed in data.get("house_electrical",{}).get("feeders",[])
                 for suffix in (".grip",".blade_-1",".blade_1")}
        keys={button["part"]:key for key,button in data.get("hal_panel",{}).get("keys",{}).items()}
        if data.get("projectile_boards"):
            from ballistics import ATMOSPHERIC_PRESSURE_PA, declared_terminal_profile, inferred_fluid
            terminal_profiles={name:declared_terminal_profile(name) for name in data.get("material_physics",{})}
        for placed, (offset, count, name, part, axes, translation, *readout) in enumerate(data["placements"]):
            if resident and part == resident and part not in owners:
                continue
            sheet = sheet_meshes.get(part)
            pcb_room = (3 << (count//9).bit_length()) if part in mounted_models else 0
            if sheet:
                first,center,mid,half = mesh_range(offset,count,reservation=sheet["capacity"],owner=part)
            elif pcb_room:
                first,center,mid,half = mesh_range(offset,count,reservation=pcb_room,owner=(part,name,False))
            else:
                first,center,mid,half = mesh_range(offset,count)
            detail = readout[2] if len(readout) > 2 else None
            if str(placed) in print_parts:
                mesh_offset,mesh_count = detail if detail else (offset,count)
                mesh_first,*_ = mesh_range(mesh_offset,mesh_count)
                print_catalogue.append([print_parts[str(placed)],mesh_first,mesh_count//3,axes])
            material = material_ids[name]
            if part in fault_parts:
                material = fault_slots[material]
            base = material * pbr["floats_per_record"]
            transmission, opacity = pbr["data"][base + 5], pbr["data"][base + 7]
            opaque = opacity >= .999 and transmission <= 0
            add("instance", first, count // 3, material, owners.get(part, 0),
                int(opaque), *center, *translation,
                *(value for axis in axes for value in axis), *readout[:2])
            if len(readout)>7 and readout[5] and readout[7] and any(pbr["data"][base+8:base+11]):
                add("emitter_surface", quoted(readout[7]), quoted(readout[5]))
            if glass := data.get("optical_media", {}).get(readout[9] if len(readout) > 9 else None):
                add("photo_medium", quoted(glass))      # what fills the part just drawn
            # The part this mesh is: the export writes every placement's part identity after its material
            # profile; a placement that carries none is named by its owner.
            identity = readout[8] if len(readout) > 8 and readout[8] else part
            if not identity:
                raise ValueError(f"Placement {placed} ({name}) names no part: every mesh is a part or belongs to one")
            register.place(identity, instance_records)
            pose = owners.get(part)
            if pose in inventory_pose_set:
                inventory_instances.setdefault(pose, instance_records)
            avatar_slot=(int(part.rsplit("/",1)[-1]) if part and part.startswith("@avatar-slot/")
                         else resident_slot if resident and part==resident else None)
            if avatar_slot is None:    # a person is not part of the machine that casts their body
                box = np.asarray(axes)
                box_middle, box_half = mid @ box + translation, half @ np.abs(box)
                photo_parts.append((identity, instance_records, box_middle-box_half, box_middle+box_half))
            if avatar_slot is not None and avatar_hit_groups and not (
                part.startswith("@avatar-slot/") and identity.endswith("/presentation")
            ):
                region=identity.rsplit("/",1)[-1]
                group=avatar_hit_groups.get(region)
                if group and group["zone"] in ("core","limb") and 0 < float(group["weight"]) <= 1:
                    add("map_avatar_hit_group",instance_records,avatar_slot,quoted(group["zone"]),float(group["weight"]))
                else:
                    raise ValueError(f"Missing authored avatar hit group for {identity}")
                if avatar_circulation_regions:
                    pose=owners.get(part,0)
                    if region not in avatar_circulation_regions or pose<=0:
                        raise ValueError(f"Avatar circulation has no physical pose for {identity}")
                    add("map_avatar_vessel_part",instance_records,avatar_slot,pose,quoted(region))
            # What the instance is made of, for the material library: its bridge material (the export writes it after the
            # part's identity), its triangles, its area and, closed, its volume, in the world (the instance's frame).
            bridge = readout[9] if len(readout) > 9 and readout[9] else None
            if data.get("projectile_boards"):
                add("map_projectile_part", instance_records, quoted(identity), quoted(bridge or ""))
                terminal=terminal_profiles.get(bridge)
                fluid=inferred_fluid(identity,terminal[0]) if terminal is not None else None
                add("map_projectile_fluid",instance_records,int(fluid is not None),
                    fluid.density_kg_m3 if fluid else 0.,fluid.drag_coefficient if fluid else 0.,
                    fluid.pressure_pa if fluid else ATMOSPHERIC_PRESSURE_PA)
            if bridge is not None:
                area, volume = _mesh_measure(coordinates[offset:offset + count], np.asarray(axes), shape_measures,
                                             (offset, count))
                library_assignments.append((instance_records, first, count // 9, bridge, area, volume))
            instance_records += 1
            if part in handles:
                add("transfer_throw",quoted(handles[part]))
            if part in keys:
                add("hal_indicator",quoted(keys[part]),lamp_slots[keys[part]])
            if sheet:
                positions = coordinates[offset:offset + count].reshape(-1,3) @ np.asarray(sheet["axes"]).T
                add("sheet_mesh", owners[part], first, sheet["capacity"],
                    *(value for axis in sheet["axes"] for value in axis),
                    *positions.min(axis=0), *positions.max(axis=0))
            if pcb_room:
                add("mounted_mesh",owners[part],quoted(name),0,first,pcb_room)
            if detail:
                dense_offset,dense_count = detail
                dense_room = (3 << (dense_count//9).bit_length()) if pcb_room else 0
                dense_first,_,dense_mid,dense_half = mesh_range(
                    *detail,reservation=dense_room,owner=(part,name,True) if pcb_room else None)
                add("mesh_detail",dense_first,dense_count//3)
                if dense_room:
                    add("mounted_mesh",owners[part],quoted(name),1,dense_first,dense_room)
                low = np.minimum(mid-half,dense_mid-dense_half)
                high = np.maximum(mid+half,dense_mid+dense_half)
                mid,half = (low+high)*.5,(high-low)*.5
            if placed in inventory_placements:
                frame = np.asarray(axes)
                transform = np.eye(4,dtype="<f4")
                transform[:3,:3] = frame.T
                transform[:3,3] = translation
                center = mid @ frame + translation
                scale = half @ np.abs(frame)
                image_ranges[placed] = (
                    dense_first if detail else first, (detail[1] if detail else count)//3, material,
                    transform.ravel(order="F"), center-scale, center+scale,
                )
            if len(readout) > 1 and readout[1] == 1:
                # A ray probe uses one triangle from the same mounted mesh the
                # raster reads from the drive. Keep it in the mesh's local frame.
                sample_offset,sample_count = detail or (offset,count)
                triangles = coordinates[sample_offset:sample_offset+sample_count].reshape(-1, 3, 3)
                signed_volume = np.einsum("ij,ij->i", triangles[:,0], np.cross(triangles[:,1],triangles[:,2]))
                if abs(signed_volume.sum()) < 1e-9:
                    raise ValueError("Light's installed hull must enclose a volume")
                mass_center = np.einsum("i,ij->j", signed_volume, triangles.sum(axis=1))/(4*signed_volume.sum())
                radius = np.linalg.norm(triangles-mass_center,axis=2).max()
                add("light_mesh_center", *mass_center, radius)
                normal = np.cross(triangles[:,1]-triangles[:,0], triangles[:,2]-triangles[:,0])
                area = np.linalg.norm(normal, axis=1)
                sample = triangles[np.argmax(np.where(area > 1e-7,
                                                       triangles[:,:,2].mean(axis=1), -np.inf))]
                add("map_compute_light_sample", *sample.ravel())
            if view_rack:
                group = readout[5] if len(readout) > 5 else (readout[3] if len(readout) > 3 else part)
                group = group or "House"
                labels = readout[6] if len(readout) > 6 else []
                if group not in visibility_groups:
                    visibility_groups[group] = (len(visibility_groups),set())
                group_id, group_labels = visibility_groups[group]
                group_labels.update(labels)
                visibility_members.append(group_id)
                frame = np.asarray(axes)
                world_center = mid @ frame + translation
                radius = np.linalg.norm(half @ np.abs(frame))
                pose = owners.get(part,0)
                visibility_layout.append([first,count//3,dense_first if detail else 0,
                                          dense_count//3 if detail else 0,pose,material,*translation,
                                          *(value for axis in axes for value in axis)])
                # A negative lane identifies a translating assembly. Other
                # moving parts keep the existing conservative bound policy.
                bounds.append([*world_center, radius, float(-pose if pose in chassis_base_poses else bool(pose))])
                if (len(readout) > 4 and readout[4] and opaque and count == 108 and
                        np.all(half > 0) and np.linalg.det(frame) > 0):
                    # The origin and local corners come from the same float
                    # vertices and instance transform uploaded by the renderer.
                    occluders.append([*world_center, *(half[:,None]*frame).ravel()])
        _package_material_library(out, data, material_ids, library_assignments)
        if law := data.get("brake_wear"):
            add("map_brake_wear", repr(float(law["wear_per_stroke"])), repr(float(law["shortfall_deg_per_wear"])))
            if "elongation" in law:
                add("map_brake_ductility", repr(float(law["thickness_m"])), repr(float(law["nose_radius_m"])),
                    repr(float(law["elongation"])), repr(float(law["elongation_spread"])))
                for x,y,radius in law["bend_stations"]:
                    add("map_brake_bend", repr(float(x)), repr(float(y)), repr(float(radius)))
        if curtains := data.get("curtain_poses"):
            with np.load(manifest.parent / curtains["file"],allow_pickle=False) as archive:
                baked = {}
                for track in curtains["tracks"]:
                    if "pull" not in track:
                        continue  # Older exports already include the static posed panels.
                    key = track["vertices"]
                    # A rigid track (the studio's accordion divider) carries its own faces.
                    triangles = archive[f"triangles-{key}" if f"triangles-{key}" in archive.files else "triangles"]
                    if key not in baked:
                        positions = archive[key]
                        points = positions[:,triangles]
                        edges_a = points[:,:,1] - points[:,:,0]
                        edges_b = points[:,:,2] - points[:,:,0]
                        normals = np.cross(edges_a,edges_b)
                        shared = np.zeros_like(positions)
                        for corner in triangles.T:
                            np.add.at(shared,(slice(None),corner),normals)
                        lengths = np.linalg.norm(shared,axis=2,keepdims=True)
                        if not np.isfinite(positions).all() or np.any(lengths<=0):
                            raise ValueError("Curtain frames require finite, nondegenerate cloth triangles")
                        shared /= lengths
                        front = np.concatenate((positions+.0004*shared,shared),axis=2)
                        back = np.concatenate((positions-.0004*shared,-shared),axis=2)
                        # The shell reads float32 frames, whatever precision the bake carries.
                        frames = np.concatenate((front[:,triangles],back[:,triangles[:,::-1]]),axis=1).astype("<f4")
                        name = f"curtain-{len(baked)}.f32"
                        frames.tofile(out / name)
                        baked[key] = name,frames.reshape(len(frames),-1,6)
                    name,frames = baked[key]
                    opened,closed = track["open_frame"],track["close_frame"]
                    if not 0 < opened < closed or closed+1 != len(frames):
                        raise ValueError("Curtain bake is missing its opening or closing interval")
                    initial = opened if track["opened"] else 0
                    positions = frames[initial,:,:3]
                    axes,at = track["axes"],track["center_m"]
                    first,count = vertex_count,len(positions)
                    material = material_ids[track["material"]]
                    base = material * pbr["floats_per_record"]
                    opaque = pbr["data"][base + 7] >= .999 and pbr["data"][base + 5] <= 0
                    frames[initial].tofile(geometry_out)
                    add("instance",first,count,material,0,int(opaque),*positions.mean(axis=0),*at,
                        *(lane for axis in axes for lane in axis),-1,0)
                    add("curtain",quoted(name),track["fps"],opened,closed,initial,*track["pull"]["center_m"])
                    if dial := track.get("dial"):
                        add("curtain_dial",quoted(dial),*track["amounts"])
                    if f"config-{key}" in archive:
                        rail = track["rail"]
                        scope = rail.rpartition("/")[0]
                        socket = indexes[scope+"/draw-curtain.card_socket"]
                        topology = f"{name}.topology"
                        target = f"{name}.rail"
                        archive[f"config-{key}"].astype("<f8").tofile(out / topology)
                        rail_frames = archive[f"rail-{key}"].reshape(len(frames),-1,3)
                        np.concatenate((rail_frames,archive[key]),axis=2).astype("<f8").tofile(out / target)
                        triangle_file = f"{name}.faces"
                        triangles.astype("<u4").tofile(out / triangle_file)
                        add("curtain_override",socket,quoted(topology),quoted(target),quoted(triangle_file),
                            len(triangles),archive[f"rail-{key}"].shape[2]*archive[f"rail-{key}"].shape[3])
                    vertex_count += count
                    if view_rack:
                        group = track["rail"].rpartition("/")[0]
                        if group not in visibility_groups:
                            visibility_groups[group] = (len(visibility_groups),set())
                        visibility_members.append(visibility_groups[group][0])
                        motion = frames[...,:3].reshape(-1,3)
                        world = motion @ np.asarray(axes) + at
                        mid = (world.min(axis=0)+world.max(axis=0))*.5
                        bounds.append([*mid,float(np.linalg.norm(world-mid,axis=1).max()),1.])
                        visibility_layout.append([first,count,0,0,0,material,*at,
                                                  *(lane for axis in axes for lane in axis)])
    _package_photo_subjects(photo_subjects(data.get("faceplates", {}), data.get("rack_binders", ()), photo_parts), add, quoted,
                            data["walk"]["floor_surfaces"])
    register.write(out, add, quoted, data.get("units", ()))
    if data.get("seated_text"):
        add("map_text_instances", instance_records)
        for item, pose in enumerate(part_poses):
            if pose in inventory_instances:
                add("map_text_item_instance", item, inventory_instances[pose])
    # The records cabinet and the stock it holds (engine_toy/house_stock.py): the database the house builder lays
    # (nodus/tools/house_build/build_records.cpp) and the mill that certifies each heat of stock.
    if records := data.get("records"):
        add("map_records_cabinet", quoted(records["machine"]), quoted(records["part"]))
        families = ("metal", "wood", "wafer", "filament", "wire", "laminate")
        for material in records["materials"]:
            add("map_stock_material", quoted(material["key"]), quoted(material["form"]), quoted(material["supplier"]),
                quoted(material["descr"]), families.index(material["family"]), repr(float(material["composition_spread"])),
                len(material["composition"]),
                *(f"{quoted(symbol)} {float(fraction)!r}" for symbol, fraction in material["composition"]),
                *(f"{float(p)!r} {float(v)!r}" for p, v in zip(material["prop"], material["spread"])))
        dimensions = ("thickness", "width", "length", "leg_a", "leg_b", "side", "wall", "diameter", "mass_kg")
        for form in records.get("forms", ()):
            add("map_stock_form", quoted(form["key"]), quoted(form["material"]), quoted(form["form"]),
                quoted(form["unit"]), quoted(form["grade"]), quoted(form["marking"]),
                *(repr(float(form["dimensions"].get(name, 0.))) for name in dimensions))
        for item in records["stock"]:
            arrival = (quoted(item["material"]), quoted(item["heat"]), quoted(item["batch"]),
                       repr(float(item["quantity"])), repr(float(item["received"])))
            if records.get("forms"):
                arrival += (quoted(item["form"]), quoted(item["object"]))
            add("map_stock", *arrival)
    # Each fabricator that makes units (engine_toy/manufacture.py): who it is, how it marks what it makes, the products
    # its output row can issue a unit of, and which of its card's jobs makes which product.
    for fabricator in data.get("fabricators", ()):
        add("map_fabricator", quoted(fabricator["identity"]), quoted(fabricator["name"]), quoted(fabricator["marking"]))
        for product in fabricator["products"]:
            add("map_product", quoted(fabricator["identity"]), quoted(product["key"]), quoted(product["make"]),
                quoted(product["model"]), quoted(product["version"]), quoted(product["lot"]), quoted(product["revision"]))
        for job in fabricator["jobs"]:
            add("map_job_product", quoted(fabricator["identity"]), quoted(job["job"]), quoted(job["product"]))
        for stock in fabricator.get("stock", ()):
            add("map_fabricator_stock", quoted(fabricator["identity"]), quoted(stock["lane"]), repr(float(stock["count"])))
        for recipe in fabricator.get("recipes", ()):
            add("map_fabricator_recipe", quoted(fabricator["identity"]), quoted(recipe["product"]), repr(float(recipe["seconds"])),
                quoted(recipe["cost_lane"]), len(recipe["requires"]),
                *(f"{quoted(lane)} {float(count)!r}" for lane, count in recipe["requires"]),
                len(recipe["produces"]),
                *(f"{quoted(lane)} {float(count)!r}" for lane, count in recipe["produces"]))
    for selection, path in inventory_images.items():
        target = out / path
        target.parent.mkdir(parents=True, exist_ok=True)
        parts = [image_ranges[placed] for placed in selection]
        low = np.min([part[4] for part in parts],axis=0)
        high = np.max([part[5] for part in parts],axis=0)
        with target.open("wb") as preview:
            preview.write(struct.pack("<4sI6f",b"PIR1",len(parts),*low,*high))
            for first,count,material,transform,_,_ in parts:
                preview.write(struct.pack("<III16f",first,count,material,*transform))
    add("vertices", vertex_count)
    if blueprint:
        mesh_bytes = (out / "geometry.f32").stat().st_size
        slide_bytes = (out / "blueprint-projection.bmp").stat().st_size
        with (out / "blueprint-map.txt").open("w", encoding="utf-8", newline="\n") as stream:
            stream.write(f"{quoted(data['living_map']['identity'])} {mesh_bytes} {slide_bytes}\n")
            for person in data["map_occupants"]:
                eye = " ".join(str(v) for v in person["eye_m"])
                stream.write(f"spawn {quoted(person['identity'])} {quoted(person['room'])} "
                             f"{int(person.get('local_player', False))} {eye}\n")
            stream.write("collision\n")
            stream.writelines(line + "\n" for line in lines if line.startswith(("box ", "surface ")))
    if view_rack:
        np.asarray(bounds, dtype="<f8").tofile(out / "blueprint-geometry-bounds.f64")
        np.asarray(occluders, dtype="<f8").tofile(out / "blueprint-geometry-occluders.f64")
        np.asarray(visibility_layout, dtype="<f8").tofile(out / "blueprint-geometry-layout.f64")
        shutil.copy2(Path(__file__).with_name("machine_desktop_runtime") / "studio_sampled_visibility.py", out)
        with (out / "blueprint-geometry-groups.txt").open("w", encoding="utf-8") as stream:
            for group,(_,labels) in visibility_groups.items():
                stream.write(" ".join(map(quoted,(group,*sorted(labels))))+"\n")
        np.asarray(visibility_members,dtype="<f8").tofile(out / "blueprint-geometry-group-members.f64")
        with (out / "blueprint-geometry-rooms.txt").open("w", encoding="utf-8") as stream:
            for group, room in data.get("geometry_group_rooms", {}).items():
                if group in visibility_groups:
                    stream.write(f"{quoted(group)} {quoted(room)}\n")
        with (out / "blueprint-geometry-excluded-labels.txt").open("w", encoding="utf-8") as stream:
            for label in data.get("geometry_excluded_labels", []):
                stream.write(quoted(label)+"\n")
    target = out / "studio-property.sdl.txt"
    if print_catalogue:
        (out / "printer-catalogue.json").write_text(json.dumps(print_catalogue,ensure_ascii=False),encoding="utf-8")
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_browser_render_scene(lines, out / "render-scene.sdl.txt")
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("assets_dir", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--map-origin", type=Path)
    parser.add_argument("--map-product", type=Path)
    parser.add_argument("--compute-spring", type=Path, nargs=2, metavar=("CPU_LIBRARY", "VULKAN_SPIRV"))
    parser.add_argument("--compute-ray-bvh", type=Path, metavar="SPECTRAL_RECEIPT")
    parser.add_argument("--projectile-products", type=Path, metavar="CERTIFIED_LAW_DIRECTORY")
    parser.add_argument("--rest-route", type=Path, nargs=2, metavar=("CANVAS", "NATIVE_LIBRARY"))
    parser.add_argument("--learning-table", type=Path, metavar="MACHINE_TABLE")
    parser.add_argument("--avatar-learning-table",type=Path,metavar="MACHINE_TABLE")
    parser.add_argument("--chicken-learning-table", type=Path, metavar="MACHINE_TABLE")
    parser.add_argument("--avatar-reward-product",type=Path,metavar="PRODUCT_MANIFEST")
    parser.add_argument("--plant-law", type=Path, metavar="LAW_FOLDER", help="plant_law.py's compiled law; compiled here without it")
    parser.add_argument("--tone-table", type=Path, metavar="MACHINE_TABLE")
    parser.add_argument("--standalone-walk", action="store_true")
    parser.add_argument("--avatar-bodies", type=Path, metavar="WOODLAND_KIT",
                        help="Place the approved member and guest bodies on the Avatar Projector")
    parser.add_argument("--spectral-camera", action="store_true", help="Fit Spectral shutter, HDR retouch and Fresnel rows")
    args = parser.parse_args()
    print(os.fspath(lower_property(args.manifest, args.assets_dir, args.out,
                                  map_origin=args.map_origin, map_product=args.map_product,
                                  compute_programs=args.compute_spring, ray_receipt=args.compute_ray_bvh,
                                  projectile_products=args.projectile_products,
                                  rest_route=args.rest_route, tone_table=args.tone_table, learning_table=args.learning_table,
                                  avatar_learning_table=args.avatar_learning_table,
                                  chicken_learning_table=args.chicken_learning_table,
                                  avatar_reward_product=args.avatar_reward_product, plant_law=args.plant_law,
                                  standalone_walk=args.standalone_walk, spectral_camera=args.spectral_camera,
                                  avatar_bodies=args.avatar_bodies)))


if __name__ == "__main__":
    main()
