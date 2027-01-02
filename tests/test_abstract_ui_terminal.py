"""The native projection must preserve the installed application's glass and controls."""
import json

import pytest

from src.compiler.abstract_ui_terminal import package_terminals, terminals


def panel(glass, shows):
    return dict(identity=glass, center=[1, 2, 3], right=[1, 0, 0], up=[0, 1, 0],
                half=[.24, .15], shows=shows)


def test_photo_controls_share_identity_and_destination_with_the_installed_board():
    data = dict(panel_screens=[panel("desk", "photo_desk"), panel("other", "")],
                photo_desk={"board": "camera"}, faceplates={"board": [
                    dict(id="print", label="SHOOT", role="control", machine="photo_desk", action="shoot"),
                    dict(id="gain", label="GAIN", role="control", machine="synth", action="gain")]})
    desk, other = terminals(data)
    assert desk.focus.to_data()["routes"] == ["game", "terminal"]
    assert desk.window.children[-1].identity == "print"
    assert dict(desk.window.children[-1].properties)["destination"] == "shoot"
    assert not any(c.identity == "print" for c in other.window.children)
    records = []
    package_terminals(data, lambda *items: records.append(items), json.dumps)
    assert [r[-1] for r in records if r[0] == "map_terminal"] == [5, 4]
    assert [r[2:6] for r in records if r[0] == "terminal_widget" and r[5] == '"shoot"'] == [
        ('"print"', '"action"', '"SHOOT"', '"shoot"')]
    for r in records:
        if r[0] == "terminal_widget":
            x, y, w, h = r[-4:]
            assert 0 <= x < x+w <= 1 and 0 <= y < y+h <= 1


def test_inverse_shader_basis_and_explicit_panel_half_extents():
    desk, tv = terminals(dict(panel_screens=[panel("desk", "")],
                              lab_tv=dict(center=[1, 2, 3], right=[0, 0, -2], up=[0, 5, 0])))
    assert desk.half == (.24, .15)
    assert tv.right == (0, 0, -1) and tv.half == (.25, .1)
    assert tv.source == "lab_tv"
    assert list(terminals({})) == []


def test_invalid_basis_and_duplicate_glass_are_rejected():
    broken = panel("unwired", "")
    broken["right"] = [0, 0, 0]
    with pytest.raises(ValueError):
        list(terminals({"panel_screens": [broken]}))
    with pytest.raises(ValueError, match="Duplicate terminal glass"):
        package_terminals({"panel_screens": [panel("same", "")] * 2}, lambda *items: None, json.dumps)
