"""Bake independent, parameter-indexed Studio Phong sensor regions.

Each key supplies a complete Studio request. The incumbent Phong host owns
scene resolution and rendering; this module requests sensor windows that are
cropped after the full-camera lens pass. It stores their pixels with the
parameter values that selected them. The output is target-neutral so web and
native hosts can use the same images and order.
"""
from __future__ import annotations

import hashlib
import io
import json
import math
from pathlib import Path

from .studio_agent import product_bytes

SCHEMA = "turing.studio-phong-animation-regions.v1"
BLENDS = {"replace", "source-over", "add"}


def _rectangle(value, width, height):
    if (not isinstance(value, dict) or set(value) != {"x", "y", "width", "height"} or
            any(type(v) is not int for v in value.values()) or
            value["x"] < 0 or value["y"] < 0 or value["width"] < 1 or value["height"] < 1 or
            value["x"] + value["width"] > width or value["y"] + value["height"] > height):
        raise ValueError("Each animation rectangle must fit the full sensor")
    return dict(value)


def _request(value, width, height):
    if (not isinstance(value, dict) or value.get("operation") != "phong" or
            not isinstance(value.get("phong"), dict) or
            value["phong"].get("width") != width or value["phong"].get("height") != height or
            "sensor_window" in value["phong"]):
        raise ValueError("Each key needs a complete Phong request at the base raster size")
    return value


def bake_phong_animation_regions(host, *, base_request, layers, output, storage_size=None, base_product=None):
    """Write base PNG, cropped key images, and one ordered animation map.

    layers: [{id, parameters: [column], blend, keys: [{at: {column: value},
             request: complete Studio Phong request, regions: [sensor rect],
             opacity?: 0..1}]}]. A layer may have multiple regions; layers
    composite in declaration order. Key selection and time pacing belong to
    the consumer, using the named machine columns. No geometry or light state
    is inferred from a parameter value.
    """
    phong = base_request.get("phong") if isinstance(base_request, dict) else None
    if not isinstance(phong, dict):
        raise ValueError("A base Phong request is required")
    width, height = phong.get("width"), phong.get("height")
    if any(type(v) is not int or not 16 <= v <= 2048 for v in (width, height)):
        raise ValueError("Base raster dimensions must be 16..2048")
    _request(base_request, width, height)
    stored_width, stored_height = storage_size or (width, height)
    if (any(type(v) is not int or v < 1 for v in (stored_width, stored_height)) or
            width % stored_width or height % stored_height or
            width // stored_width != height // stored_height):
        raise ValueError("Storage dimensions must divide the sensor by one integer scale")
    scale = width // stored_width
    if not isinstance(layers, list) or not layers:
        raise ValueError("At least one animation layer is required")
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("The animation bake destination must be empty")
    output.mkdir(parents=True, exist_ok=True)
    image_dir = output / "images"
    image_dir.mkdir()

    def image(product, size):
        data = product_bytes({k: v for k, v in product.items() if k != "machine_page"}, content_type="image/png")
        if scale != 1:
            from PIL import Image
            with Image.open(io.BytesIO(data)) as source:
                if source.size != size:
                    raise ValueError("Phong capture dimensions differ from the sensor window")
                resized = source.resize((size[0] // scale, size[1] // scale), Image.Resampling.BOX)
                buffer = io.BytesIO()
                resized.save(buffer, format="PNG")
                data = buffer.getvalue()
        digest = hashlib.sha256(data).hexdigest()
        relative = f"images/{digest}.png"
        path = output / relative
        if not path.exists():
            path.write_bytes(data)
        return {"path": relative, "sha256": digest}

    full = {"x": 0, "y": 0, "width": width, "height": height}
    base = image(base_product if base_product is not None else
                 host.render({**base_request, "phong": {**base_request["phong"], "sensor_window": full}}),
                 (width, height))
    result = {"schema": SCHEMA, "sensor": {"width": stored_width, "height": stored_height,
              "origin": "top-left"}, "render_sensor": {"width": width, "height": height},
              "render_scale": scale, "base": base, "layers": []}
    seen_layers = set()
    for layer in layers:
        if (not isinstance(layer, dict) or set(layer) != {"id", "parameters", "blend", "keys"} or
                not isinstance(layer["id"], str) or not layer["id"] or layer["id"] in seen_layers or
                layer["blend"] not in BLENDS or not isinstance(layer["parameters"], list) or
                not layer["parameters"] or len(set(layer["parameters"])) != len(layer["parameters"]) or
                not all(isinstance(p, str) and p for p in layer["parameters"]) or
                not isinstance(layer["keys"], list) or not layer["keys"]):
            raise ValueError("An animation layer needs a unique id, parameters, blend and keys")
        seen_layers.add(layer["id"])
        keyed = set()
        out_layer = {"id": layer["id"], "parameters": list(layer["parameters"]),
                     "blend": layer["blend"], "keys": []}
        for key in layer["keys"]:
            at = key.get("at") if isinstance(key, dict) else None
            regions = key.get("regions") if isinstance(key, dict) else None
            opacity = key.get("opacity", 1) if isinstance(key, dict) else 1
            if (not isinstance(at, dict) or set(at) != set(layer["parameters"]) or
                    any(type(v) not in (int, float) or not math.isfinite(v) for v in at.values()) or
                    not isinstance(regions, list) or not regions or
                    type(opacity) not in (int, float) or not math.isfinite(opacity) or not 0 <= opacity <= 1):
                raise ValueError("Each key needs finite parameter values, regions and opacity")
            identity = tuple(at[p] for p in layer["parameters"])
            if identity in keyed:
                raise ValueError("Animation keys must be unique within a layer")
            keyed.add(identity)
            request = _request(key.get("request"), width, height)
            patches = []
            for raw in regions:
                rect = _rectangle(raw, width, height)
                if any(rect[k] % scale for k in ("x", "y", "width", "height")):
                    raise ValueError("Animation rectangles must align with the storage pixel grid")
                cropped = {**request, "phong": {**request["phong"], "sensor_window": rect}}
                stored_rect = {k: v // scale for k, v in rect.items()}
                patches.append({"rect": stored_rect, "image": image(host.render(cropped),
                                                                   (rect["width"], rect["height"]))})
            out_layer["keys"].append({"at": dict(at), "opacity": opacity, "patches": patches})
        result["layers"].append(out_layer)
    (output / "animation.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result

