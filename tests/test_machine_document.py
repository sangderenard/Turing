"""The machine document and its rules, both backends.

One action script goes through the web page's rules (MACHINE_DOCUMENT_RULES_JS, in Node) and through the desktop
shell's (machine_shell --actions, when MACHINE_SHELL names a built shell); the page state each leaves must be the same.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from src.compiler.abstract_ui_machine_page import machine_page_model
from src.compiler.machine_document import (
    MACHINE_DOCUMENT_RULES_JS, machine_document, quantum_and_limits, write_document_text)


def _bench():
    """A small bench with every kind of node the rules treat differently."""
    front = [
        {"id": "gen/g.knob_coarse", "role": "control", "label": "COARSE", "law_column": "frequency",
         "control_step": 1, "box_px": [10, 10, 30, 30]},
        {"id": "gen/g.knob_fine", "role": "control", "label": "FINE", "law_column": "frequency",
         "control_step": 0.01, "box_px": [40, 10, 60, 30]},
        {"id": "gen/g.readout", "role": "readout", "setting": "frequency", "integer_digits": 5,
         "decimal_digits": 2, "unit": "Hz", "box_px": [70, 10, 140, 30]},
        {"id": "gen/g.knob_gain", "role": "control", "label": "GAIN", "law_column": "gain", "control_step": 1.06,
         "control_multiplicative": True, "box_px": [10, 40, 30, 60]},
        {"id": "gen/g.knob_wave", "role": "control", "label": "WAVE", "law_column": "waveform",
         "control_positions": ["sine", "square", "triangle"], "control_sweep_deg": 90, "box_px": [40, 40, 60, 60]},
        {"id": "gen/g.knob_wave.label", "role": "label", "of": "gen/g.knob_wave", "box_px": [35, 62, 65, 70]},
        {"id": "gen/g.pointer_wave", "role": "pointer", "of": "gen/g.knob_wave", "box_px": [49, 45, 51, 50]},
        {"id": "gen/g.disk", "role": "media", "label": "DISK", "setting": "sample", "accepts": ["audio"],
         "box_px": [70, 40, 140, 60]},
        {"id": "gen/g.output", "role": "connector", "connector": "BNC", "carries": "out", "flow": "out",
         "label": "OUT", "box_px": [10, 80, 20, 90]},
        {"id": "gen/g.ground", "role": "connector", "connector": "binding-post", "carries": "ground", "flow": None,
         "label": "GND", "box_px": [30, 80, 40, 90]},
        {"id": "dev/d.input", "role": "connector", "connector": "BNC", "carries": "in_a", "flow": "in",
         "label": "IN A", "box_px": [50, 80, 60, 90]},
        {"id": "dev/d.input_b", "role": "connector", "connector": "BNC", "carries": "in_b", "flow": "in",
         "closure": "in_a", "label": "IN B", "box_px": [70, 80, 80, 90]},
        {"id": "dev/d.jack", "role": "jack", "connector": "BNC", "input": "signal", "label": "CH1",
         "box_px": [90, 80, 100, 90]},
        {"id": "dev/d.ground", "role": "connector", "connector": "binding-post", "carries": "ground", "flow": None,
         "label": "GND", "box_px": [110, 80, 120, 90]},
        # two rectangles overlapping: the later one routes
        {"id": "dev/d.knob_level", "role": "control", "label": "LEVEL", "law_column": "level", "control_step": 0.5,
         "box_px": [130, 80, 150, 100]},
        {"id": "dev/d.knob_trim", "role": "control", "label": "TRIM", "law_column": "trim", "control_step": 0.1,
         "box_px": [140, 85, 160, 105]},
        # a cabinet door over LEVEL and TRIM (and DEV's ground post), its pull beside it
        {"id": "cab/c.door_glass", "role": "door", "setting": "door_closed", "box_px": [105, 75, 165, 110]},
        {"id": "cab/c.door_pull", "role": "door-handle", "of": "cab/c.door_glass", "setting": "door_closed",
         "box_px": [168, 75, 174, 110]},
    ]
    back = [
        {"id": "gen/g.power", "role": "connector", "connector": "IEC", "carries": None, "flow": None,
         "label": "MAINS", "box_px": [10, 10, 30, 30]},
        {"id": "dev/d.power", "role": "connector", "connector": "IEC", "carries": None, "flow": None,
         "label": "MAINS", "box_px": [40, 10, 60, 30]},
        {"id": "dev/d.output", "role": "connector", "connector": "BNC", "carries": "dev_out", "flow": "out",
         "label": "DEV OUT", "box_px": [70, 10, 80, 20]},
    ]
    bench = {"identity": "test-bench", "label": "Test bench", "instances": {"gen": "g", "dev": "d", "cab": "c"},
             "settings": {"gen/frequency": 440.0, "gen/gain": 1.0, "gen/waveform": 0.0, "gen/sample": None,
                          "dev/level": 1.0, "dev/trim": 0.0, "cab/door_closed": 1.0},
             "cables": [{"identity": "c1", "from": "gen/g.output", "to": "dev/d.input", "carries": "out"},
                        {"identity": "c2", "from": "dev/d.output", "to": "dev/d.jack", "carries": "dev_out"}]}
    views = [{"name": "front", "image": "front.png", "width": 200, "height": 120, "regions": front},
             {"name": "back", "image": "back.png", "width": 200, "height": 120, "regions": back, "scroll": True}]
    return machine_page_model(bench, views)


SCRIPT = """
# the cabinet starts closed: what it covers takes no action until it opens
adjust dev/d.knob_trim 5
# its pull does not open it (the pull is for closing an open door); TRIM stays sealed
door cab/c.door_pull
adjust dev/d.knob_trim 5
door cab/c.door_glass
# open, the glass does not close it again
door cab/c.door_glass
# carry and borrow on a shared setting, then its readout's limit
adjust gen/g.knob_fine 7
adjust gen/g.knob_fine 95
adjust gen/g.knob_coarse -3
adjust gen/g.knob_fine -3
adjust gen/g.knob_coarse 200000
adjust gen/g.knob_coarse -300000
adjust gen/g.knob_gain 5
adjust gen/g.knob_gain -2
select gen/g.knob_wave cycle
select gen/g.knob_wave cycle
select gen/g.knob_wave cycle
select gen/g.knob_wave 10
select gen/g.knob_wave -1
adjust dev/d.knob_trim 3
# unplug, then a cable the other way round; a socket already cabled; a refused pair; a cancel
patch dev/d.input
patch dev/d.input_b
patch dev/d.jack
patch gen/g.output
patch dev/d.input_b
patch dev/d.input
patch gen/g.ground
patch dev/d.ground
patch gen/g.ground
patch gen/g.power
patch dev/d.power
patch dev/d.input
patch dev/d.input
patch dev/d.jack
patch dev/d.jack
patch dev/d.output
load gen/g.disk tone330.wav
# closed again by its pull: TRIM and the ground post refuse
door cab/c.door_pull
adjust dev/d.knob_trim 4
patch dev/d.ground
show machine-page:test-bench/view/back
"""


def _node(tmp: Path, rules: str, model: dict, script: str) -> dict:
    harness = r"""
const fs = require("fs"), vm = require("vm");
const [rules, modelPath, scriptPath] = process.argv.slice(2);
vm.runInThisContext(fs.readFileSync(rules, "utf8"));
const model = JSON.parse(fs.readFileSync(modelPath, "utf8"));
const nodes = new Map();
for (const v of model.views) for (const n of v.nodes) if (n.role !== "pointer") nodes.set(n.id, n);
const state = {settings: {...model.settings}, cables: model.cables.map(c => ({...c})), view: model.views[0].identity,
               pending: null, doors: Object.fromEntries([...nodes.values()].filter(n => n.role === "door").map(n => [n.id, n.interaction.destination])),
               ...machineQuantumAndLimits([...nodes.values()])};
for (const line of fs.readFileSync(scriptPath, "utf8").split(/\r?\n/)) {
  if (!line.trim() || line.startsWith("#")) continue;
  const [type, source, arg] = line.trim().split(/\s+/);
  const node = nodes.get(source), destination = type === "show" ? source : node.interaction.destination;
  const parameters = type === "load" ? {name: arg} : arg === "cycle" ? {cycle: true} : {delta: Number(arg)};
  applyMachineAction(state, id => nodes.get(id), {source, type, destination, parameters}, () => {});
}
const settings = {}, media = {};
for (const [k, v] of Object.entries(state.settings)) {
  if (typeof v === "number") settings[k] = v; else media[k] = (v && v.name) || "";
}
console.log(JSON.stringify({settings, media, cables: state.cables.map(c => [c.from, c.to]), view: state.view,
                            pending: state.pending || "", doors: state.doors, quantum: state.quantum, limits: state.limits}));
"""
    (tmp / "rules.js").write_text(rules, encoding="utf-8")
    (tmp / "model.json").write_text(json.dumps(model), encoding="utf-8")
    (tmp / "script.txt").write_text(script, encoding="utf-8")
    (tmp / "harness.js").write_text(harness, encoding="utf-8")
    out = subprocess.run(["node", str(tmp / "harness.js"), str(tmp / "rules.js"), str(tmp / "model.json"),
                          str(tmp / "script.txt")], capture_output=True, text=True, check=True)
    return json.loads(out.stdout)


def test_the_document_arranges_the_page_nodes_as_owners():
    doc = machine_document(_bench())
    owners = {o["id"]: o for o in doc["owners"]}
    assert set(owners) == {"global", "gen", "dev", "cab"}
    assert {c["id"] for c in owners["gen"]["controls"]} == {
        "gen/g.knob_coarse", "gen/g.knob_fine", "gen/g.knob_gain", "gen/g.knob_wave", "gen/g.disk"}
    assert [s["id"] for s in owners["gen"]["outputs"]] == ["gen/g.output"]
    assert {s["id"] for s in owners["dev"]["inputs"]} == {
        "dev/d.input", "dev/d.input_b", "dev/d.jack", "dev/d.ground", "dev/d.power"}
    kinds = {(s["kind"], s.get("of") or s.get("id")) for s in owners["gen"]["shaders"]}
    assert ("switch", "gen/g.knob_wave") in kinds and ("medium", "gen/g.disk") in kinds
    assert ("readout", "gen/g.readout") in kinds and ("label", "gen/g.knob_wave") in kinds
    assert not any(s.get("role") == "pointer" for o in doc["owners"] for s in o["shaders"])
    assert owners["global"]["shaders"] == [{"kind": "cables"}]
    assert {c["id"] for c in owners["cab"]["controls"]} == {"cab/c.door_glass", "cab/c.door_pull"}
    assert {(a["type"], a["destination"]) for a in owners["cab"]["actions"]} == {("door", "cab/door_closed")}
    # a scrolled view (a rack's interior) says so to both hosts
    assert [v["scroll"] for v in doc["views"]] == [False, True]
    assert {(a["type"], a["destination"]) for a in owners["global"]["actions"]} == {
        ("show", "machine-page:test-bench/view/front"), ("show", "machine-page:test-bench/view/back")}


def test_the_page_and_the_document_derive_the_same_steps_and_limits(tmp_path):
    if not shutil.which("node"):
        pytest.skip("node is not installed")
    model = _bench()
    quantum, limits = quantum_and_limits(model)
    web = _node(tmp_path, MACHINE_DOCUMENT_RULES_JS, model, "")
    assert web["quantum"] == quantum
    assert {k: tuple(v) for k, v in web["limits"].items()} == limits


def test_a_door_opens_by_its_glass_and_closes_by_its_pull_only(tmp_path):
    if not shutil.which("node"):
        pytest.skip("node is not installed")
    script = """
door cab/c.door_pull
adjust dev/d.knob_trim 1
door cab/c.door_glass
adjust dev/d.knob_trim 2
door cab/c.door_glass
adjust dev/d.knob_trim 4
door cab/c.door_pull
adjust dev/d.knob_trim 8
door cab/c.door_pull
adjust dev/d.knob_trim 16
"""
    web = _node(tmp_path, MACHINE_DOCUMENT_RULES_JS, _bench(), script)
    # the pull refused while closed (1 sealed); the glass opened (2), refused while open (4 still moves); the pull
    # closed (8 sealed) and was refused again while closed (16 sealed)
    assert web["settings"]["dev/trim"] == 0.6
    assert web["settings"]["cab/door_closed"] == 1


def test_a_refused_door_action_keeps_the_cable_end_already_picked(tmp_path):
    if not shutil.which("node"):
        pytest.skip("node is not installed")
    # each refused door action falls between the two ends of a cable; both cables must still be made
    script = """
patch dev/d.input
patch gen/g.output
door cab/c.door_pull
patch dev/d.input_b
door cab/c.door_glass
patch gen/g.ground
door cab/c.door_glass
patch dev/d.ground
"""
    web = _node(tmp_path, MACHINE_DOCUMENT_RULES_JS, _bench(), script)
    assert web["cables"] == [["dev/d.output", "dev/d.jack"], ["gen/g.output", "dev/d.input_b"],
                             ["gen/g.ground", "dev/d.ground"]]
    assert web["pending"] == "" and web["settings"]["cab/door_closed"] == 0


def test_the_shell_applies_an_action_script_as_the_web_page_does(tmp_path):
    if not shutil.which("node"):
        pytest.skip("node is not installed")
    shell = os.environ.get("MACHINE_SHELL")
    if not shell or not Path(shell).exists():
        pytest.skip("MACHINE_SHELL does not name a built machine_shell")
    model = _bench()
    web = _node(tmp_path, MACHINE_DOCUMENT_RULES_JS, model, SCRIPT)
    document = write_document_text(machine_document(model), tmp_path / "bench.document.txt",
                                   images={"front": "front.png", "back": "back.png"})
    assert [line.endswith(" scroll") for line in document.read_text(encoding="utf-8").splitlines()
            if line.startswith("view ")] == [False, True]
    desktop = tmp_path / "bench.desktop.txt"
    desktop.write_text(f"nodus.machine-desktop.v1\nbench unused\ndocument {document.as_posix()}\n", encoding="utf-8")
    out = subprocess.run([shell, str(desktop), f"--actions={tmp_path / 'script.txt'}"], capture_output=True,
                         text=True, check=True)
    native = json.loads(out.stdout.strip().splitlines()[-1])
    for key in ("settings", "media", "cables", "view", "pending", "doors"):
        assert native[key] == web[key], key
    # the script did what it says: the patches made and refused
    assert ["dev/d.output", "dev/d.jack"] in web["cables"]       # the jack's end clicked first
    assert ["gen/g.output", "dev/d.input_b"] in web["cables"] and ["dev/d.ground", "gen/g.ground"] in web["cables"]
    assert len(web["cables"]) == 3                               # two unplugged; the refused pairs made none
    assert web["settings"]["gen/frequency"] == 0.0 and web["settings"]["gen/waveform"] == 1
    assert web["settings"]["dev/trim"] == 0.3
    assert web["media"]["gen/sample"] == "tone330.wav" and web["view"].endswith("/back")
    # the door: TRIM moved only while it was open; it ends closed, the ground cable left alone
    assert web["doors"] == {"cab/c.door_glass": "cab/door_closed"} and web["settings"]["cab/door_closed"] == 1
