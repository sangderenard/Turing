"""The shell's text atlas: ascii_diff stream-atlas rows, on one baseline."""

from __future__ import annotations

import numpy as np

from src.compiler.machine_text_atlas import bake_text_atlas, document_characters


def _read(description):
    lines = description.read_text(encoding="utf-8").splitlines()
    fields = {line.split(" ", 1)[0]: line.split(" ", 1)[1] for line in lines if not line.startswith("glyph ")}
    w, h = map(int, fields["cell"].split())
    rows = np.frombuffer(open(fields["rows"], "rb").read(), np.uint8).reshape(-1, h, w)
    glyphs = {chr(int(line.split()[1])): int(line.split()[2]) for line in lines if line.startswith("glyph ")}
    return rows, glyphs, int(fields["ascent"])


def test_the_document_characters_include_its_escaped_fields():
    chars = document_characters("control a b front 0 0 1 1 adjust x 1 0 % % COARSE%20%E2%88%92 %\n")
    assert "−" in chars and "C" in chars and "0" in chars and "…" in chars


def test_glyphs_share_a_baseline_and_stream_atlas_rows(tmp_path):
    rows, glyphs, ascent = _read(bake_text_atlas("aAg-_x▣", tmp_path / "atlas.u8"))
    assert "▣" not in glyphs                 # no outline in the font: left out
    ink_bottom = lambda c: np.nonzero(rows[glyphs[c]].max(axis=1) > 128)[0].max()
    # glyphs sitting on the baseline end on the same row, just above the ascent line; a descender goes below it
    assert ink_bottom("a") == ink_bottom("A") == ink_bottom("x")
    assert ascent - 3 <= ink_bottom("a") < ascent
    assert ink_bottom("g") > ascent and ink_bottom("_") >= ascent
    # the hyphen stays at x-height rather than being centred into the cell
    assert np.nonzero(rows[glyphs["-"]].max(axis=1) > 128)[0].mean() < ascent
