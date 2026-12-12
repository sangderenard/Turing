import json

import pytest

from src.compiler.abstract_ui_machine_page import machine_page_nodes, project_machine_page

REGIONS = [
    {"id": "gen/tone.knob_fine", "role": "control", "label": "FINE", "law_column": None,
     "setting": "frequency", "control_step": 0.01, "box_px": [10, 10, 30, 30]},
    {"id": "gen/tone.knob_wave", "role": "control", "label": "WAVE", "setting": "waveform",
     "control_positions": ["sine", "square"], "control_sweep_deg": 120, "box_px": [40, 10, 60, 30]},
    {"id": "gen/tone.knob_wave.label", "role": "label", "of": "gen/tone.knob_wave", "box_px": [40, 32, 60, 38]},
    {"id": "gen/tone.readout", "role": "readout", "setting": "frequency", "integer_digits": 5,
     "decimal_digits": 2, "unit": "Hz", "box_px": [0, 0, 8, 8]},
    {"id": "gen/tone.output", "role": "connector", "connector": "BNC", "carries": "output",
     "flow": "out", "label": "OUTPUT", "normal_m": [0, 0, 1], "box_px": [70, 10, 80, 20]},
    {"id": "scope/amp.ch1_jack", "role": "jack", "input": "signal", "connector": "BNC",
     "label": "CH1", "box_px": [70, 40, 80, 50]},
]
BENCH = {"identity": "bench", "label": "Bench", "instances": {"gen": {"kind": "tone"}},
         "settings": {"gen/frequency": 440.0, "gen/waveform": 0},
         "cables": [{"identity": "c1", "from": "gen/tone.output", "to": "scope/amp.ch1_jack", "carries": "output"}]}
VIEW = {"name": "front", "image": "front.png", "width": 100, "height": 60, "regions": REGIONS}


def test_nodes_declare_interaction_and_destination():
    nodes = {n["id"]: n for n in machine_page_nodes(VIEW, BENCH["settings"])}
    assert nodes["gen/tone.knob_fine"]["interaction"] == {"type": "adjust", "destination": "gen/frequency"}
    assert nodes["gen/tone.knob_wave"]["interaction"] == {"type": "select", "destination": "gen/waveform"}
    assert nodes["gen/tone.output"]["interaction"] == {"type": "patch", "destination": "gen/tone.output"}
    assert nodes["scope/amp.ch1_jack"]["interaction"]["type"] == "patch"
    assert nodes["gen/tone.readout"]["destination"] == "gen/frequency"
    assert "interaction" not in nodes["gen/tone.knob_wave.label"]
    assert nodes["gen/tone.output"]["box"] == [70.0, 10.0, 80.0, 20.0] and "normal_m" not in nodes["gen/tone.output"]


def test_a_control_must_name_a_bench_setting():
    with pytest.raises(KeyError):
        machine_page_nodes(VIEW, {"gen/waveform": 0})


def test_a_cable_must_end_on_a_socket_in_some_view():
    bad = {**BENCH, "cables": [{"identity": "c", "from": "gen/tone.output", "to": "nowhere", "carries": "x"}]}
    with pytest.raises(KeyError):
        project_machine_page(bad, [VIEW])
    # a law wire a cord carries (its ends are law ports, not sockets) is wiring, not drawn
    ridden = {**BENCH, "cables": [{"identity": "cord#supply", "from": "strip.outlet_0#supply",
                                   "to": "gen/tone.power_inlet#supply", "carries": "v", "rides": "cord"}]}
    project_machine_page(ridden, [VIEW])


def test_document_carries_the_model_and_system_root():
    ui = project_machine_page(BENCH, [VIEW])
    kinds = [p.language for p in ui.packets]
    assert kinds == ["html", "css", "json", "javascript"]
    script = ui.packets[-1].source
    assert script.startswith("// abstract-ui:system-root") and "abstractUISystemTimer.connect(actionEdges)" in script
    model = json.loads(ui.packets[2].source)
    assert model["views"][0]["identity"] == "machine-page:bench/view/front"
    assert model["cables"][0]["to"] == "scope/amp.ch1_jack"
    assert "<html" in ui.document().lower()


def test_a_runtime_attaches_through_the_model():
    ui = project_machine_page(BENCH, [VIEW], runtime="bench_page.js")
    assert ui.model["runtime"] == "bench_page.js"
    script = next(p.source for p in ui.packets if p.language == "javascript")
    # every applied action reaches the runtime's listeners after the bench takes it
    assert "page.listeners.forEach(listen => listen(action))" in script
    assert "runtime" not in project_machine_page(BENCH, [VIEW]).model
