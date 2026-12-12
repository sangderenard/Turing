"""The machine product origin (docs/MACHINE_PRODUCT_CONTRACT.md): written once,
every file verified by hash on load, laws read back exactly, IO derived."""
import json

import pytest
import sympy as sp

from src.compiler.application_product import ExecutionProduct, ProductFile, TargetProduct
from src.compiler.machine_product import (
    add_machine_target, law_equations, load_machine_origin, write_machine_origin,
)
from src.compiler.machine_web_target import runtime_package

x, y, phase, phase_next, drive = sp.symbols("x y phase phase_next drive")
TONE = (sp.Eq(phase_next, sp.Mod(phase + 440 * sp.Symbol("dt"), 1)),
        sp.Eq(y, sp.Piecewise((sp.sin(2 * sp.pi * phase), phase < 0.5), (0, True))))
SPEAKER = (sp.Eq(drive, 2 * x),)
PNG = b"\x89PNG\r\n\x1a\n" + b"\0" * 8


def kinds():
    tone = {"stages": [{"stage": "tone.tone", "run": "sample"}], "parameters": {"phase": 0.0},
            "state": {"phase": "phase_next"}, "previous": {}, "lookups": {}, "media": {},
            "sockets": {"out": {"column": "y", "flow": "out"}}, "audio": [], "displays": [],
            "meters": [], "screen": None, "power": "power"}
    speaker = {"stages": [{"stage": "speaker.speaker", "run": "frame"}], "parameters": {},
               "state": {}, "previous": {}, "lookups": {}, "media": {},
               "sockets": {"in": {"column": "x", "flow": "in"}}, "audio": ["drive"], "displays": [],
               "meters": [], "screen": None, "power": None}
    return {"tone-generator": tone, "speaker": speaker}


def origin(root):
    return write_machine_origin(
        root, identity="bench", label="Bench", frame=8, canvas="CANVAS V4\n",
        contacts={"tone/out": [0, 0], "speaker/in": [1, 0]}, modules=["tone", "speaker"], kinds=kinds(),
        laws={("tone-generator", "tone.tone"): TONE, ("speaker", "speaker.speaker"): SPEAKER},
        instances={"tone": "tone-generator", "speaker": "speaker"},
        settings={"tone/phase": 0.25, "dt": 1e-3},
        model={"identity": "bench", "settings": {}, "cables": []},
        views=[{"name": "front", "width": 4, "height": 2, "image": PNG, "regions": []}],
        audio=[{"placement": "speaker", "column": "drive", "channel": "left"}])


def test_origin_round_trip(tmp_path):
    origin(tmp_path)
    record = load_machine_origin(tmp_path)
    assert law_equations(tmp_path, record, "tone-generator", "tone.tone") == TONE
    assert law_equations(tmp_path, record, "speaker", "speaker.speaker") == SPEAKER
    io = {r["capability"]: r for r in record["io"]}
    assert io["audio_output"]["channels"] == [{"placement": "speaker", "column": "drive", "channel": "left"}]
    assert io["display_double_buffer"]["views"] == [{"name": "front", "width": 4, "height": 2}]
    package = runtime_package(record)
    assert package["shared_values"] == {"dt": 1e-3}
    assert package["audio"] == [{"column": "speaker__drive", "channel": "left"}]
    assert "steps" not in package          # which laws run is the canvas's
    assert package["stages"]["tone.tone"] == {"module": "tone", "stage": "tone", "run": "sample"}
    assert record["network"]["modules"] == ["tone", "speaker"]


def test_a_changed_file_is_refused(tmp_path):
    record = origin(tmp_path)
    law = tmp_path / record["kinds"]["speaker"]["stages"][0]["law"]["path"]
    law.write_text(sp.srepr([sp.Eq(drive, 3 * x)]), encoding="utf-8")
    with pytest.raises(ValueError, match="does not match"):
        load_machine_origin(tmp_path)


def test_audio_must_be_a_kinds_column(tmp_path):
    with pytest.raises(ValueError, match="not an audio column"):
        write_machine_origin(
            tmp_path, identity="b", label="b", frame=8, canvas="", contacts={}, modules=["tone"], kinds=kinds(),
            laws={("tone-generator", "tone.tone"): TONE, ("speaker", "speaker.speaker"): SPEAKER},
            instances={"tone": "tone-generator"}, settings={}, model={}, views=[],
            audio=[{"placement": "tone", "column": "y", "channel": "left"}])


def test_texel_stage_declares_its_batch(tmp_path):
    bad = kinds()
    bad["speaker"]["stages"] = [{"stage": "speaker.speaker", "run": "texel"}]
    bad["speaker"]["screen"] = {"draw": {}}
    with pytest.raises(ValueError, match="batch rows"):
        write_machine_origin(
            tmp_path, identity="b", label="b", frame=8, canvas="", contacts={}, modules=["speaker"], kinds=bad,
            laws={("tone-generator", "tone.tone"): TONE, ("speaker", "speaker.speaker"): SPEAKER},
            instances={"speaker": "speaker"}, settings={}, model={}, views=[])


def test_a_target_is_recorded(tmp_path):
    origin(tmp_path)
    (tmp_path / "targets" / "web").mkdir(parents=True)
    (tmp_path / "targets" / "web" / "index.html").write_text("<!DOCTYPE html>", encoding="utf-8")
    add_machine_target(tmp_path, "web", TargetProduct(ExecutionProduct(
        "machine-web-runtime", ProductFile.from_root(tmp_path, "targets/web/index.html"))))
    record = json.loads((tmp_path / "machine-product.json").read_text(encoding="utf-8"))
    assert record["targets"]["web"]["execution"]["kind"] == "machine-web-runtime"
    load_machine_origin(tmp_path)


ROW = "def gain_row(x, g, acc):\n    y = x * g\n    return y, acc + y\n"


def row_kinds(**stage):
    k = kinds()
    k["speaker"]["stages"] = [{"stage": "speaker.gain", "run": "frame", "host": "tool",
                               "row": {"entry": "gain_row", "inputs": ["x", "g", "acc"], "outputs": ["drive", "acc_next"],
                                       "lanes": 8, "state": {"acc": "acc_next"}}, **stage}]
    return k


def row_origin(root, kinds_):
    return write_machine_origin(
        root, identity="bench", label="Bench", frame=8, canvas="CANVAS V4\n",
        contacts={"tone/out": [0, 0], "speaker/in": [1, 0]}, modules=["tone", "speaker"], kinds=kinds_,
        laws={("tone-generator", "tone.tone"): TONE, ("speaker", "speaker.gain"): ROW},
        instances={"tone": "tone-generator", "speaker": "speaker"}, settings={"dt": 1e-3},
        model={"identity": "bench", "settings": {}, "cables": []},
        views=[{"name": "front", "width": 4, "height": 2, "image": PNG, "regions": []}])


def test_a_row_stage_is_kept_as_its_source(tmp_path):
    from src.compiler.machine_product import row_source
    row_origin(tmp_path, row_kinds())
    record = load_machine_origin(tmp_path)          # the row's source file verified by hash with the rest
    stage = record["kinds"]["speaker"]["stages"][0]
    assert "law" not in stage and stage["row"]["entry"] == "gain_row"
    assert row_source(tmp_path, record, "speaker", "speaker.gain") == ROW


@pytest.mark.parametrize("change, why", [
    ({"run": "sample"}, "runs once a tick"),
    ({"host": "gpu"}, "is not one of"),
    ({"row": {"entry": "gain_row", "inputs": ["x"], "outputs": ["drive"], "lanes": 8, "state": {"acc": "acc_next"}}},
     "state pairs"),
])
def test_a_row_stage_is_refused_when_malformed(tmp_path, change, why):
    with pytest.raises(ValueError, match=why):
        row_origin(tmp_path, row_kinds(**change))


def test_a_kind_schedule_is_checked(tmp_path):
    k = kinds()
    k["speaker"]["schedule"] = {"class": "background", "period_s": 0.01, "deadline_s": float("inf")}
    origin_kinds = k
    write_machine_origin(
        tmp_path, identity="bench", label="Bench", frame=8, canvas="CANVAS V4\n",
        contacts={"tone/out": [0, 0], "speaker/in": [1, 0]}, modules=["tone", "speaker"], kinds=origin_kinds,
        laws={("tone-generator", "tone.tone"): TONE, ("speaker", "speaker.speaker"): SPEAKER},
        instances={"tone": "tone-generator", "speaker": "speaker"}, settings={"dt": 1e-3},
        model={"identity": "bench", "settings": {}, "cables": []},
        views=[{"name": "front", "width": 4, "height": 2, "image": PNG, "regions": []}])
    k["speaker"]["schedule"] = {"class": "urgent", "period_s": 0.01, "deadline_s": 0.01}
    with pytest.raises(ValueError, match="schedule class"):
        write_machine_origin(
            tmp_path, identity="bench", label="Bench", frame=8, canvas="CANVAS V4\n",
            contacts={"tone/out": [0, 0], "speaker/in": [1, 0]}, modules=["tone", "speaker"], kinds=k,
            laws={("tone-generator", "tone.tone"): TONE, ("speaker", "speaker.speaker"): SPEAKER},
            instances={"tone": "tone-generator", "speaker": "speaker"}, settings={"dt": 1e-3},
            model={"identity": "bench", "settings": {}, "cables": []},
            views=[{"name": "front", "width": 4, "height": 2, "image": PNG, "regions": []}])
