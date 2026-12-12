"""The animation map retains independent crop requests and layer order."""
import base64
import hashlib
import io
import json
import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
from meowdoku.studio_phong_bake import bake_phong_animation_regions


def test_multiple_regions_and_overlapping_layers(tmp_path):
    class Host:
        def __init__(self):
            self.windows = []

        def render(self, request):
            window = request["phong"]["sensor_window"]
            self.windows.append(window)
            data = io.BytesIO()
            Image.new("RGB", (window["width"], window["height"]), (240, 120, 40)).save(data, "PNG")
            blob = data.getvalue()
            return {"content_type": "image/png", "encoding": "base64",
                    "sha256": hashlib.sha256(blob).hexdigest(),
                    "blob": base64.b64encode(blob).decode()}

    host = Host()
    request = {"operation": "phong", "phong": {"width": 32, "height": 24}}
    first = {"x": 0, "y": 0, "width": 12, "height": 8}
    second = {"x": 16, "y": 4, "width": 12, "height": 12}
    overlap = {"x": 8, "y": 4, "width": 12, "height": 8}
    result = bake_phong_animation_regions(host, base_request=request,
        layers=[
            {"id": "needle", "parameters": ["deflection"], "blend": "replace",
             "keys": [{"at": {"deflection": 0.5}, "request": request, "regions": [first, second]}]},
            {"id": "lamp", "parameters": ["temperature_k"], "blend": "source-over",
             "keys": [{"at": {"temperature_k": 2800}, "request": request,
                       "regions": [overlap], "opacity": 0.75}]},
        ], output=tmp_path / "bake", storage_size=(16, 12))
    assert host.windows == [{"x": 0, "y": 0, "width": 32, "height": 24}, first, second, overlap]
    assert [layer["id"] for layer in result["layers"]] == ["needle", "lamp"]
    assert [patch["rect"] for patch in result["layers"][0]["keys"][0]["patches"]] == [
        {"x": 0, "y": 0, "width": 6, "height": 4},
        {"x": 8, "y": 2, "width": 6, "height": 6}]
    assert result["layers"][1]["keys"][0]["opacity"] == 0.75
    assert json.loads((tmp_path / "bake" / "animation.json").read_text()) == result
    for layer in result["layers"]:
        for key in layer["keys"]:
            for patch in key["patches"]:
                with Image.open(tmp_path / "bake" / patch["image"]["path"]) as image:
                    assert image.size == (patch["rect"]["width"], patch["rect"]["height"])

