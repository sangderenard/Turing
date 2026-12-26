"""assets.json's light-table catalogue leaves out engine_toy's instruments.

Ticket 5b3be593, case cac38ba043ce451bb6e2c3fe6e19a917: instruments made the
live assets.json 669 MB, and no browser module reads them.
"""
from __future__ import annotations

import copy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "examples")]

import json  # noqa: E402

import pytest  # noqa: E402

from meowdoku.web_export import (  # noqa: E402
    ASSETS_JSON_BUDGET_BYTES, assets_json_text, browser_light_table_parts)


def _catalog() -> dict:
    part = {"key": "laser", "bodies": [{"emitter": True}], "ports": [],
            "triangles": {"vertices_m": [0.0] * 9, "normals": [0.0] * 9, "body": [0]}}
    return {"schema": "engine_toy.light-table-studio-parts.v1", "unit": "m", "bench": {"w": 1},
            "parts": [part], "programmer": {"machine": "desk"},
            "instruments": [{"key": "scope", "triangles": {"vertices_m": [1.0] * 9}, "graph": {"n": 1}}]}


def test_instruments_are_left_out():
    assert "instruments" not in browser_light_table_parts(_catalog())


def test_every_other_key_passes_through_unchanged():
    catalog = _catalog()
    expected = {key: value for key, value in copy.deepcopy(catalog).items() if key != "instruments"}
    assert browser_light_table_parts(catalog) == expected


def test_the_catalogue_given_is_not_modified():
    catalog = _catalog()
    before = copy.deepcopy(catalog)
    browser_light_table_parts(catalog)
    assert catalog == before


def test_a_catalogue_without_instruments_is_returned_whole():
    catalog = _catalog()
    del catalog["instruments"]
    assert browser_light_table_parts(catalog) == catalog


def test_export_assets_uses_the_browser_catalogue():
    source = (ROOT / "examples" / "meowdoku" / "web_export.py").read_text(encoding="utf-8")
    assert 'assets["lightTableParts"] = browser_light_table_parts(studio_part_catalog(include_instruments=False))' in source
    assert 'assets["lightTableParts"] = studio_part_catalog()' not in source


def test_assets_within_budget_are_the_plain_json_text():
    assets = {"meshes": {"a": [1.0, 2.0]}, "lightTableParts": browser_light_table_parts(_catalog())}
    assert assets_json_text(assets) == json.dumps(assets)


def test_assets_exactly_at_the_budget_pass():
    assets = {"meshes": "x" * 10}
    size = len(json.dumps(assets))
    assert assets_json_text(assets, budget=size) == json.dumps(assets)


def test_non_ascii_assets_are_counted_in_escaped_utf8_bytes_at_the_boundary():
    assets = {"meshes": "é猫" * 10}
    text = json.dumps(assets)
    size = len(text.encode("utf-8"))
    assert size == len(text)  # escaped: every character is one byte
    assert assets_json_text(assets, budget=size) == text
    with pytest.raises(ValueError) as caught:
        assets_json_text(assets, budget=size - 1)
    assert f"{size:,} bytes" in str(caught.value)


def test_assets_over_the_budget_fail_and_name_the_largest_key():
    assets = {"meshes": "x" * 10, "lightTableParts": {"instruments": "y" * 500}}
    size = len(json.dumps(assets))
    with pytest.raises(ValueError) as caught:
        assets_json_text(assets, budget=size - 1)
    message = str(caught.value)
    assert f"{size:,} bytes" in message
    assert message.index("lightTableParts") < message.index("meshes")


def test_the_budget_holds_the_present_assets_with_room_and_refuses_the_live_regression():
    assert 35_000_000 * 1.5 < ASSETS_JSON_BUDGET_BYTES < 669_000_000 // 4


def test_export_assets_writes_through_the_budget():
    source = (ROOT / "examples" / "meowdoku" / "web_export.py").read_text(encoding="utf-8")
    assert '(out / "assets.json").write_text(assets_json_text(assets), encoding="utf-8")' in source
    assert '(out / "assets.json").write_text(json.dumps(assets)' not in source
