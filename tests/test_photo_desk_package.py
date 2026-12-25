"""The photo desk's package lines: its card, its studio, its lens, and the monitor glass a row draws on."""

from src.compiler.machine_studio_property_target import _package_photo_desk


def test_the_package_lines():
    lines = []
    data = {"photo_desk": {"board": "card", "room": {k: i for i, k in enumerate((
        "floor", "ceiling", "left", "right", "back", "front", "stage_x", "stage_z", "table_height", "table_width",
        "table_depth", "aside_x", "aside_z"))}, "lens": {"shortest_mm": 28, "longest_mm": 85, "gate_width_mm": 36,
                                                         "gate_height_mm": 24, "nearest_m": .45}},
        "panel_screens": [{"identity": "g", "center": [1, 2, 3], "right": [1, 0, 0], "up": [0, 1, 0],
                           "half": [.2, .1], "pixels": [960, 600]}]}
    _package_photo_desk(data, lambda *v: lines.append(v), lambda s: f'"{s}"')
    assert lines == [("map_photo_desk", '"card"'), ("photo_room", *range(13)), ("photo_lens", 28, 85, 36, 24, .45),
                     ("panel_screen", '"g"', 1, 2, 3, 1, 0, 0, 0, 1, 0, .2, .1, 960, 600, '""')]
