"""The House render cables lower from their fitted chassis and connectors."""

from copy import deepcopy
import json

import pytest

from src.compiler.machine_studio_property_target import _package_render_cables


CAMERA = "lab/resident/camera/camera.main"
PHONG = "lab/compute/phong/phong-renderer.main"
TIMING = PHONG.removesuffix(".main") + ".render_timing"


def _package(data):
    lines = []
    _package_render_cables(data, CAMERA, PHONG, lambda *line: lines.append(line), json.dumps)
    return lines


def test_render_cables_keep_their_physical_endpoints_and_fifo():
    camera, phong = CAMERA.removesuffix(".main"), PHONG.removesuffix(".main")
    fiber = [{"jacket": f"house_fiber/{name}", "transport": "nodus-fifo",
              "from": f"{camera}.{output}.flange", "to": f"{phong}.{sink}.flange",
              "fifo": {"slots": slots, "keep": 0}}
             for name, output, sink, slots in (("camera_status", "status", "camera", 2),
                                              ("frame_orders", "frame_orders", "render_request", 4))]
    data = {"fiber_backbone": fiber,
            "inventory_parts": [{"part": line["jacket"] + ".tx", "lead": True,
                                 "members": [line["jacket"] + suffix for suffix in ("", ".tx", ".rx")]}
                                for line in fiber],
            "render_timing": {"card": TIMING, "frame_link": {
                "transport": "ribbon", "from": TIMING + ".J_IO", "to": phong + ".frame_header",
                "jacket": phong + ".frame_ribbon.run_0", "fifo": {"slots": 4, "keep": 0}}}}

    records = _package(data)
    assert records == [
        ("map_view_fiber", '"camera_status"', '"house_fiber/camera_status.tx"', 2, 0),
        ("map_cable", f'"@{CAMERA}.*:status > @{PHONG}.*:camera"',
         '"bytes 8 slots 2 type abstract-tensor dtype 16 medium fiber"', '"camera_status"'),
        ("map_view_fiber", '"frame_orders"', '"house_fiber/frame_orders.tx"', 4, 0),
        ("map_cable", f'"@{CAMERA}.*:frame_orders > @{TIMING}.*:request"',
         '"bytes 40 slots 4 medium fiber"', '"frame_orders"'),
        ("map_cable", f'"@{TIMING}.*:frame > @{PHONG}.*:frame"', '"bytes 40 slots 4 medium ribbon"'),
    ]

    missing = deepcopy(data)
    missing["inventory_parts"][1]["members"].remove("house_fiber/frame_orders.rx")
    with pytest.raises(ValueError, match="frame_orders needs its fitted LC plugs"):
        _package(missing)

    data["render_timing"]["frame_link"]["to"] = PHONG
    with pytest.raises(ValueError, match="ribbon must terminate at the Phong frame input"):
        _package(data)


def test_old_manifest_retains_existing_render_routes():
    assert _package({"render_timing": {"card": TIMING}}) == [
        ("map_cable", f'"@{CAMERA}.*:status > @{PHONG}.*:camera"',
         '"bytes 8 slots 2 type abstract-tensor dtype 16 medium fiber"'),
        ("map_cable", f'"@{CAMERA}.*:frame_orders > @{TIMING}.*:request"', '"bytes 40 slots 4 medium fiber"'),
        ("map_cable", f'"@{TIMING}.*:frame > @{PHONG}.*:frame"', '"bytes 40 slots 4 medium ribbon"'),
    ]
