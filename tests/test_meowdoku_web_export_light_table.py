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

from meowdoku.web_export import browser_light_table_parts  # noqa: E402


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
    assert 'assets["lightTableParts"] = browser_light_table_parts(studio_part_catalog())' in source
    assert 'assets["lightTableParts"] = studio_part_catalog()' not in source
