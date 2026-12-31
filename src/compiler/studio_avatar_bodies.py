"""Place the authored Woodland avatar kit in Marble Studio's geometry stream."""

import json
import re
import struct
from collections import defaultdict

import numpy as np


_TABLE_PRODUCTS = {"phong": "phong_compat", "texstack": "texture_stack"}
_BONE_REGIONS = {"Hips": "pelvis", "Chest": "torso", "Head": "head", "Tail": None}
for _side, _name in (("L", "left"), ("R", "right")):
    for _joint, _region in (("Shoulder", "arm"), ("Paw", "hand"), ("Hip", "leg"), ("Ankle", "foot")):
        _BONE_REGIONS[f"{_joint}.{_side}"] = f"{_name}_{_region}"


def _rotation(quaternion):
    x, y, z, w = quaternion
    return np.asarray([
        [1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
        [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
        [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)],
    ])


def _read_body(path, identity):
    """Read the rigid-part format emitted by the woodland mesh authoring tool."""
    raw = path.read_bytes()
    magic, version, size, json_size, json_tag = struct.unpack_from("<4sIII4s", raw)
    if (magic, version, size, json_tag) != (b"glTF", 2, len(raw), b"JSON"):
        raise ValueError(f"Invalid Woodland mesh container {path}")
    body = json.loads(raw[20:20+json_size])
    binary_size, binary_tag = struct.unpack_from("<I4s", raw, 20+json_size)
    binary = memoryview(raw)[28+json_size:]
    if binary_tag != b"BIN"+bytes(1) or len(binary) != binary_size:
        raise ValueError(f"Invalid Woodland mesh buffer {path}")
    if (body["asset"]["generator"] != "SpeakToMe woodland guests" or
            body["extras"] != {"id": identity, "up": "+Y", "front": "+Z", "floor": 0} or
            body["scenes"][body["scene"]]["nodes"] != [0]):
        raise ValueError(f"Unexpected Woodland rig {path}")

    def accessor(index, kind, component, width):
        item = body["accessors"][index]
        view = body["bufferViews"][item["bufferView"]]
        if (item["type"], item["componentType"], view["buffer"]) != (kind, component, 0):
            raise ValueError(f"Unexpected Woodland mesh accessor in {path}")
        dtype = np.dtype("<f4" if component == 5126 else "<u2")
        count = item["count"] * width
        within = item.get("byteOffset", 0)
        if "byteStride" in view or within + count*dtype.itemsize > view["byteLength"]:
            raise ValueError(f"Unexpected Woodland mesh layout in {path}")
        values = np.frombuffer(binary, dtype, count, offset=view.get("byteOffset", 0)+within)
        return values.reshape(-1, width) if width > 1 else values

    parts = defaultdict(list)

    def visit(index, parent_position, parent_rotation, region):
        node = body["nodes"][index]
        name = node["name"]
        position = parent_position + parent_rotation @ node["translation"]
        rotation = parent_rotation @ _rotation(node.get("rotation", (0, 0, 0, 1)))
        region = _BONE_REGIONS.get(name, region)
        if "mesh" in node:
            for primitive in body["meshes"][node["mesh"]]["primitives"]:
                attributes = primitive["attributes"]
                indices = accessor(primitive["indices"], "SCALAR", 5123, 1)
                xyz = accessor(attributes["POSITION"], "VEC3", 5126, 3)[indices]
                normals = accessor(attributes["NORMAL"], "VEC3", 5126, 3)[indices]
                if primitive.get("mode", 4) != 4 or len(xyz) % 3:
                    raise ValueError(f"Expected Woodland triangles in {path}")
                parts[primitive["material"], region].append((xyz @ rotation.T + position, normals @ rotation.T))
        for child in node.get("children", ()):
            visit(child, position, rotation, region)

    visit(0, np.zeros(3), np.eye(3), None)
    if not parts:
        raise ValueError(f"No authored Woodland parts in {path}")
    return body["materials"], parts


def prepare_avatar_bodies(root, offset, assets):
    """Read the approved kit in roster order, sharing each shape across seats."""
    from examples.meowdoku.web_export import _spectral

    roster = json.loads((root / "meshes" / "roster.json").read_bytes())
    models = [("member", root / "member" / "member.glb")]
    ids = {"member"}
    for guest in roster:
        identity = guest["id"]
        if not re.fullmatch(r"[a-z][a-z0-9-]*", identity) or identity in ids or guest["asset"] != identity+".glb":
            raise ValueError(f"Invalid Woodland roster identity {identity!r}")
        ids.add(identity)
        models.append((identity, root / "meshes" / guest["asset"]))
    if len(models) < 2:
        raise ValueError("A Woodland kit needs guest bodies")
    _, _, material_database = _spectral()
    material_db = material_database()
    material_names = {}
    chunks, templates = [], {}
    for identity, path in models:
        materials, parts = _read_body(path, identity)
        templates[identity] = []
        for (material, region), batches in parts.items():
            surface = materials[material]["pbrMetallicRoughness"]
            rgba = tuple(surface["baseColorFactor"])
            key = rgba, surface["roughnessFactor"], surface["metallicFactor"]
            if key not in material_names:
                name = f"woodland-avatar-{len(material_names)}"
                if name in assets["material_index"]:
                    raise ValueError(f"Duplicate Studio material {name}")
                material_names[key] = name
                material_db.register(name, {"albedo_rgb": rgba[:3], "opacity": rgba[3],
                                            "roughness": key[1], "metallic": key[2]})
            material_name = material_names[key]
            xyz, normals = zip(*batches)
            xyz = np.concatenate(xyz).astype("<f4").ravel()
            normals = np.concatenate(normals).astype("<f4").ravel()
            if not (np.isfinite(xyz).all() and np.isfinite(normals).all()):
                raise ValueError(f"Invalid Woodland vertex or normal in {path}")
            templates[identity].append((offset, xyz.size, material_name, region))
            chunks.extend((xyz, normals))
            offset += 2*xyz.size
    tensors = material_db.build_tensors()
    material_ids = assets["material_index"]
    first = assets["materials"]["pbr"]["records"]
    for index, name in enumerate(material_names.values(), first):
        material_ids[name] = index
    for name, table in assets["materials"].items():
        rows = tensors[_TABLE_PRODUCTS.get(name, name)]
        if rows.shape != (len(material_names), table["floats_per_record"]) or table["records"] != first:
            raise ValueError(f"Woodland material product disagrees with Studio's {name} table")
        table["data"].extend(rows.ravel().tolist())
        table["records"] += len(rows)
    return templates, chunks
