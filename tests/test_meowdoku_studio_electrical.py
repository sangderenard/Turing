"""The Studio electrical route uses placed Machine cables for light and mesh."""
import json
import os
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "examples"))
from meowdoku.studio_electrical import electrical_response, pose_mixer_response  # noqa: E402


def test_placed_supply_pot_and_cable_mesh_change_together(monkeypatch):
    engine = Path(os.environ.get("ENGINE_TOY_ROOT") or ROOT.parent / "engine_toy")
    if not (engine / "studio_parts.py").is_file():
        pytest.skip("MachineSim light-table checkout is not beside Turing")
    monkeypatch.setenv("ENGINE_TOY_ROOT", str(engine))
    identity = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
    laser = {"id": "green", "part": "laser-module/laser_532nm_green",
             "at_m": [0, .3, 0], "rotation": identity, "level": .3}
    scene = {"version": 1, "programmer_at_m": [1, .3, 0], "parts": [laser]}
    result = lambda: json.loads(electrical_response(json.dumps(scene).encode()))
    assert result()["gains"] == {"green": 0.0}
    scene["parts"].insert(0, {"id": "bench", "part": "bench-supply",
                                 "at_m": [-.5, .3, 0], "rotation": identity})
    first = result()
    assert 0.29 < first["gains"]["green"] < .31
    assert len(first["cables"]["vertices_m"]) == 9 * len(first["cables"]["materials"])
    assert set(first["cables"]["materials"]) == {"metal_copper"}
    # The actual Machine cable mesh stays above the standing surface; free
    # sag previously buried its midpoint under the tabletop.
    assert min(first["cables"]["vertices_m"][1::3]) >= .3 - 1e-6
    laser["level"] = .8
    laser["at_m"][0] = .4
    second = result()
    assert second["gains"]["green"] > first["gains"]["green"]
    assert second["cables"]["lengths_m"]["laser-0-lead"] != first["cables"]["lengths_m"]["laser-0-lead"]
    assert second["cables"]["vertices_m"] != first["cables"]["vertices_m"]
    scene["pose_active"] = True
    shared_feed = result()
    assert "bench-feed" not in shared_feed["cables"]["lengths_m"]
    scene["pose_active"] = False
    remote = {"id": "trim", "part": "convenience-pot", "pot_for": "green",
              "at_m": [.3, .3, .2], "rotation": identity, "level": .5}
    scene["parts"].append(remote)
    trimmed = result()
    assert .39 < trimmed["gains"]["green"] < .41
    assert "pot-0-lead" in trimmed["cables"]["lengths_m"]
    assert len(trimmed["cables"]["materials"]) > len(second["cables"]["materials"])
    remote["level"] = .25
    adjusted = result()
    assert .19 < adjusted["gains"]["green"] < .21
    assert adjusted["cables"]["vertices_m"] == trimmed["cables"]["vertices_m"]
    remote["at_m"][0] += .2
    moved = result()
    assert moved["cables"]["lengths_m"]["pot-0-lead"] != adjusted["cables"]["lengths_m"]["pot-0-lead"]
    scene["parts"][0]["output_enabled"] = False
    off = result()
    assert off["gains"] == {"green": 0.0}
    assert off["cables"]["lengths_m"] == moved["cables"]["lengths_m"]


def test_pose_mixer_commands_follow_knobs_and_routed_machine_cables(monkeypatch):
    engine = Path(os.environ.get("ENGINE_TOY_ROOT") or ROOT.parent / "engine_toy")
    if not (engine / "studio_parts.py").is_file():
        pytest.skip("MachineSim light-table checkout is not beside Turing")
    monkeypatch.setenv("ENGINE_TOY_ROOT", str(engine))
    identity = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
    scene = {"version": 1, "programmer_at_m": [1, .3, 0],
             "knobs": {"gimbal-yaw": .5, "gimbal-pitch": .5, "post-height": .5},
             "parts": [
                 {"id": "bench", "part": "bench-supply", "at_m": [-.5, .3, 0], "rotation": identity},
                 {"id": "subject-gimbal", "part": "gimbal-mount", "at_m": [0, .3, .5], "rotation": identity},
                 {"id": "subject-post", "part": "post-mount", "at_m": [0, .3, -.5], "rotation": identity}]}
    result = lambda: json.loads(pose_mixer_response(json.dumps(scene).encode()))
    first = result()
    signals = {signal["field"]: signal for signal in first["signals"]}
    assert signals["jointYaw"]["value"] == 0 and signals["jointPitch"]["value"] == 0
    assert signals["jointYaw"]["target"] == "subject-gimbal"
    assert set(first["cables"]["lengths_m"]) == {"bench-feed", "pose-gimbal-lead", "pose-post-lead"}
    scene["knobs"]["gimbal-yaw"] = 1
    scene["parts"][1]["at_m"][0] += .2
    second = result()
    assert next(signal["value"] for signal in second["signals"] if signal["field"] == "jointYaw") == 180
    assert second["cables"]["lengths_m"]["pose-gimbal-lead"] != first["cables"]["lengths_m"]["pose-gimbal-lead"]
    scene["parts"][0]["output_enabled"] = False
    off = result()
    assert off["signals"] == []
    assert off["cables"]["lengths_m"] == second["cables"]["lengths_m"]
