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


def test_the_cameras_spools_settings_and_lasers():
    lines = []
    _package_photo_desk({
        "photo_desk": None,
        "camera_wifi": [{"owner": "studio/handheld", "board": "studio/handheld/wifi", "carried": True}],
        "photo_settings": {"cameras": ["studio/camera", "studio/handheld"], "units": [{
            "board": "rack/light", "selector": "camera_identity", "controls": [
                {"field": "light_bake_style", "name": "light_bake.style", "start": 0, "whole": False,
                 "positions": ["bench", "diagram"], "range": [0, 1]},
                {"field": "max_bounces", "name": "max_bounces", "start": 4, "whole": True, "positions": [], "range": [1, 200]}],
            "knobs": [{"identity": "rack/light.knob_style", "field": "light_bake_style", "step": 2, "kind": "switch"},
                      {"identity": "rack/light.knob_bounces", "field": "max_bounces", "step": 1., "kind": "add"}]}]},
        "studio_lasers": [{"group": "dark/laser", "room": "dark", "profile": "laser_532nm_green", "gain": 1.,
                           "face_m": [1, 2, 3], "direction": [0, 0, 1], "diameter_m": .0035}],
    }, lambda *v: lines.append(v), lambda s: f'"{s}"')
    assert ("map_camera_wifi", '"studio/handheld"', '"studio/handheld/wifi"', 1) in lines
    assert ("map_photo_settings", '"rack/light"', '"camera_identity"') in lines
    assert ("photo_setting", '"rack/light"', '"max_bounces"', '"max_bounces"', 4, 1, 200, 1, 0) in lines
    assert ("map_bench_scalar", '"rack/light"', '"rack/light.knob_style"', '"light_bake_style"', 2, "switch") in lines
    assert ("map_bench_scalar", '"rack/light"', '"rack/light.knob_bounces"', '"max_bounces"', 1., "add") in lines
    style, = (line for line in lines if line[:3] == ("photo_setting", '"rack/light"', '"light_bake_style"'))
    assert style[8:] == (2, r'"\"bench\""', r'"\"diagram\""')
    assert [line[1] for line in lines if line[0] == "photo_setting_camera"] == ['"studio/camera"', '"studio/handheld"']
    assert ("photo_laser", '"dark/laser"', '"dark"', '"laser_532nm_green"', 1., 1, 2, 3, 0, 0, 1, .0035) in lines
