"""The export's object register: the house's own part names make its class tables."""

import numpy as np
import pytest

from src.compiler.machine_studio_property_target import ObjectRegister, object_address


@pytest.mark.parametrize("part, address", [
    ("office/desk_chair/desk-chair.frame", ("office/desk_chair", "desk-chair", "frame")),
    ("scope/wire/harness.x_deflection_voltage.tube/0", ("scope/wire", "harness", "x_deflection_voltage.tube/0")),
    ("rack/fume_ducting/hood_duct_1_rib_5", ("rack/fume_ducting", "fume_ducting", "hood_duct_1_rib_5")),
    ("yard", ("", "yard", "yard")),
])
def test_a_part_is_addressed_by_its_own_name(part, address):
    assert object_address(part) == address


def test_maker_with_spaces_preserves_exact_identity_in_class_and_directory(tmp_path):
    import json
    import shlex

    register = ObjectRegister()
    register.place("Service cabinet/Map server_support/Map server.slide_left", 12)
    records = []
    register.write(tmp_path, lambda *row: records.append(row), json.dumps)
    lines = (tmp_path / "objects/0.class").read_text().splitlines()
    assert shlex.split(lines[1]) == ["class", "Map server"]
    assert records[0] == ("map_object_class", 0, '"Map server"', 1, 1)
    assert records[1] == ("map_object", 0, 0, '"Service cabinet/Map server_support"')
    assert np.fromfile(tmp_path / "objects/0.i32", dtype="<i4").tolist() == [12]
    with pytest.raises(ValueError):
        register.place("cabinet/maker\nfield extra.part", 13)


def test_every_placed_part_lands_in_exactly_one_cell_of_its_class():
    parts = ["office/desk_chair/desk-chair.frame", "office/desk_chair/desk-chair.back",
             "lab/desk_chair/desk-chair.frame", "lab/receiver/av-receiver.screen_AUDIO IN_top",
             "office/desk_chair/desk-chair.frame"]
    register = ObjectRegister()
    for instance, part in enumerate(parts):
        register.place(part, instance)
    placed = np.concatenate([register.columns(maker).ravel() for maker in register.classes])
    assert sorted(placed[placed >= 0].tolist()) == list(range(len(parts)))
    chairs = register.columns("desk-chair")
    assert chairs.shape == (3, 2)                      # frame, back, frame#2; two chairs, in the order named
    assert chairs[:, 1].tolist() == [2, -1, -1]        # the lab chair has a frame only
    assert '"screen_AUDIO IN_top"' in register.table_class("av-receiver")
