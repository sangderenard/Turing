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
