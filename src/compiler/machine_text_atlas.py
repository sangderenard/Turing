"""The desktop shell's text, baked into an ascii_diff stream atlas.

The stream atlas (``src/rendering/ascii_diff``) holds one row per glyph, each row the glyph's cell flattened
(``offset = y * cell_w + x``, as ``stream_atlas.frag`` reads it). ``bake_text_atlas`` builds one with ascii_diff's
own baker (``charset_ops.obtain_charset``) and font (``consola.ttf``), for every character the machine document
can show plus printable ASCII, with the glyphs on one baseline so the cells read as text. The bytes are the atlas
rows as they are, so the same file is also a ``cell_w`` x ``cell_h * count`` image, one glyph under the next.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from fontTools.ttLib import TTFont
from PIL import ImageFont

from src.rendering.ascii_diff.charset_ops import obtain_charset

FONT = Path(__file__).resolve().parents[1] / "rendering" / "ascii_diff" / "consola.ttf"
#: the atlas's font size in pixels; the shell scales its cells to the size each text is drawn at
SIZE = 32
#: what the shell itself writes besides the document's strings: digits and signs of readouts and settings, the
#: ellipsis that cuts a long label, and the separators and marks of the bar, the status line and the badges
SHELL_TEXT = "0123456789+-.,:%/()[]=_ −…·▣♪"


def document_characters(document_text: str) -> str:
    """Every character that the document file can put on the screen (its fields are percent-escaped)."""
    from urllib.parse import unquote
    chars = set(SHELL_TEXT) | {chr(c) for c in range(32, 127)}
    for line in document_text.splitlines():
        for field in line.split(" "):
            chars.update(unquote(field))
    return "".join(sorted(c for c in chars if c.isprintable()))


def bake_text_atlas(characters: str, out: Path, *, size: int = SIZE, font: Path = FONT) -> Path:
    """Writes ``<out>`` (the atlas rows, uint8) and ``<out>.txt`` (its description); returns the description.

    The description's lines are ``font <name>``, ``cell <w> <h>``, ``ascent <pixels below the cell's top>``,
    ``size <pixels>``, ``rows <file>`` and one ``glyph <codepoint> <row>`` per glyph. A character the font has no
    outline for is left out; the shell leaves its cell blank."""
    with TTFont(str(font)) as face:
        cmap = face.getBestCmap()
    charset = "".join(c for c in characters if ord(c) in cmap and (c == " " or not c.isspace()))
    _fonts, charset, masks, cell_w, cell_h = obtain_charset([str(font)], size, 0, preset_charset=charset,
                                                            baseline=True)
    ascent, _descent = ImageFont.truetype(str(font), size).getmetrics()
    rows = np.stack([mask.ravel() for mask in masks]).astype(np.uint8)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(rows.tobytes())
    description = out.with_name(out.name + ".txt")
    lines = [f"font {font.name}", f"cell {cell_w} {cell_h}", f"ascent {ascent}", f"size {size}", f"rows {out.as_posix()}"]
    lines += [f"glyph {ord(c)} {k}" for k, c in enumerate(charset)]
    description.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return description
