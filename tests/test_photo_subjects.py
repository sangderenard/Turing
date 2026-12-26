"""The photo desk's subjects: each side of a machine that carries controls, and each rack's elevation."""

import pytest
import numpy as np

from src.compiler.machine_studio_property_target import photo_subjects


def region(at, normal=(0., 0., 1.), rear=False):
    right = [normal[2], 0., -normal[0]]
    return {"center": at, "normal": list(normal), "right": right, "up": [0., 1., 0.], "half": [.01, .01],
            "face_center": [5., 1., 2.], "face_half": [.24, .05], "rear": rear}


def part(identity, record, low, high):
    return identity, record, np.asarray(low, dtype=float), np.asarray(high, dtype=float)


PARTS = [part("lab/rack_a/rack/post.left", 0, (4.7, 0, 1.5), (4.8, 2, 2)),
         part("lab/rack_a/amp@Studio:amp:1:Lx:B0:SN7/amp.case", 1, (4.76, .95, 1.5), (5.24, 1.05, 2)),
         part("lab/rack_a/amp@Studio:amp:1:Lx:B0:SN7/amp.knob", 2, (4.9, .98, 2), (4.95, 1.02, 2.02)),
         part("lab/amplifier/other.case", 3, (0, 0, 0), (9, 9, 9)),
         part("lab/rack_a/rack/post.right", 4, (5.2, 0, 1.5), (5.3, 2, 2)),
         part("lab/rack_a/rack/rack.side_binder", 5, (6., 0, 1.5), (6.1, 2, 2))]
FACES = {"lab/rack_a/amp": [region([4.92, 1., 2.02]), region([5.1, 1., 1.5], (0., 0., -1.), True)]}
BINDERS = [{"rack": "lab/rack_a", "title": "Rack A", "machines": [{"identity": "amp", "label": "Amp"}]}]


def test_a_machine_is_shot_from_each_side_it_is_worked_from():
    front, rear = photo_subjects(FACES, [], PARTS)
    assert (front["side"], front["yaw"], rear["side"], rear["yaw"]) == ("front", 0, "rear", 180)
    assert front["runs"] == rear["runs"] == [[1, 2]]                 # its serial is not its name, and no other machine's part
    assert np.allclose(front["middle"], (5., 1., 2.02)) and np.allclose(front["half"], (.24, .05))
    assert np.allclose(rear["middle"], (5., 1., 1.5))
    assert np.allclose(front["low"], (4.76, .95, 1.5)) and np.allclose(front["high"], (5.24, 1.05, 2.02))


def test_a_machine_worked_only_from_its_back_has_a_front_to_look_at():
    rear, front = photo_subjects({"lab/rack_a/amp": FACES["lab/rack_a/amp"][1:]}, [], PARTS)
    assert (rear["side"], rear["yaw"], front["side"], front["yaw"]) == ("rear", 180, "front", 0)
    assert np.allclose(front["middle"], (5., 1., 2.02)) and np.allclose(front["half"], rear["half"])


def test_a_rack_is_one_elevation_front_and_back_without_its_side_panels():
    front, rear = photo_subjects(FACES, BINDERS, PARTS)[2:]
    assert (front["name"], front["title"], front["yaw"], rear["yaw"]) == ("lab/rack_a", "Rack A", 0, 180)
    assert front["runs"] == [[0, 3], [4, 1]]
    assert np.allclose(front["half"], (.3, 1.)) and np.allclose(front["middle"], (5., 1., 2.02))


def test_a_floor_cord_takes_two_poses():
    from src.compiler.machine_studio_property_target import _package_studio_cords

    cord = {"stand": "key_left", "anchor": [1., 0., 2.], "foot": [3., 0., 2.], "elbow": [2., 0., 3.],
            "links": [["a/jacket", "a/end"], ["b/jacket"]]}
    owners, lines = {"door": 4}, []
    assert _package_studio_cords([cord], owners, 7, lambda *words: lines.append(words), lambda text: f'"{text}"') == 9
    assert owners == {"door": 4, "a/jacket": 7, "a/end": 7, "b/jacket": 8}
    assert lines == [("studio_cord", '"key_left"', 7, 8, 1., 0., 2., 3., 0., 2., 2., 0., 3.)]
    with pytest.raises(ValueError):
        _package_studio_cords([cord], owners, 9, lambda *words: None, str)


def test_the_room_a_machine_is_worked_from():
    from src.compiler.machine_studio_property_target import standing_room

    def floor(x0, z0, x1, z1, y=0.):
        return {"polygon_m": [[x0, y, z0], [x1, y, z0], [x1, y, z1], [x0, y, z1]]}

    floors = {"cellar": [floor(0, 0, 9, 9, -2.)], "lab": [floor(4, 2, 6, 6)], "hall": [floor(0, 0, 9, 1.5)]}
    front, rear = photo_subjects(FACES, [], PARTS)
    assert standing_room(front, floors) == "lab"        # the lab's floor, not the cellar's under it
    assert standing_room(rear, floors) == "hall"
    assert standing_room({"yaw": 0., "middle": [50., 1., 50.]}, floors) == ""
