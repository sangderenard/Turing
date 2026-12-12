"""The machine product's desktop target: the origin as our desktop shell runs it.

The shell (``machine_desktop_runtime/machine_shell.cpp``) is our program with Nodus linked in: it builds in the Nodus
tree as a host (Nodus ``NODUS_HOSTS``) and runs the bench's canvas inside itself. This writer reads the origin and
nothing else (docs/MACHINE_PRODUCT_CONTRACT.md) and writes the desktop product into ``out``:

    bench/                    every kind's machine table and law rows, and the bench file (tools/build_machine_bench)
    views/                    the origin's photographs
    exec-rows.txt             the host's declared exec rows: the media decoder (FFmpeg, stdin to raw values)
    <identity>.document.txt   the machine document (machine_document.py): the page model the web page embeds,
                              as the owner tree the shell presents and routes input through
    <identity>.desktop.txt    nodus.machine-desktop.v1: what the shell reads (machine_shell.cpp's header)

A drive (and a medium the bench starts with) decodes a picture to PICTURE_LINES x PICTURE_PIXELS, its channels R, G,
B and alpha (an image without alpha opaque) (the lookup resamples it to the frame store's
grid, as the web's does) and a sound to stereo float32 at the bench's rate.

    python -m src.compiler.machine_desktop_target <origin> <out> [--ffmpeg PATH] [--core PATH]...
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
from typing import Any

from src.compiler.abstract_ui_machine_page import machine_page_model
from src.compiler.machine_document import machine_document, write_document_text
from src.compiler.machine_text_atlas import bake_text_atlas, document_characters
from src.compiler.machine_product import load_machine_origin

SCHEMA = "nodus.machine-desktop.v1"
PICTURE_LINES, PICTURE_PIXELS = 192, 256
DEFAULT_FFMPEG = "C:/Windows/System32/ffmpeg.exe"


def exec_rows(ffmpeg: str, work: Path, rate: float) -> str:
    """The media decoder as host-declared exec rows: each reads a file's bytes on stdin and writes raw values."""
    common = ["-hide_banner", "-loglevel", "error", "-i", "pipe:0"]
    rows = {
        "exec.media.image": [*common, "-frames:v", "1", "-vf", f"scale={PICTURE_PIXELS}:{PICTURE_LINES}",
                             "-pix_fmt", "gbrapf32le", "-f", "rawvideo", "pipe:1"],
        "exec.media.sound": [*common, "-vn", "-f", "f32le", "-ac", "2", "-ar", str(int(rate)), "pipe:1"],
        "exec.media.rgba": [*common, "-frames:v", "1", "-pix_fmt", "rgba", "-f", "rawvideo", "pipe:1"],
    }
    lines = []
    for row, arguments in rows.items():
        lines += [f"row {row}", f"name {row}", f"program {ffmpeg}", *(f"argument {a}" for a in arguments),
                  f"directory {work.as_posix()}", ""]
    return "\n".join(lines)


def build_desktop_target(origin: str | Path, out: str | Path, *, ffmpeg: str = DEFAULT_FFMPEG,
                         core: tuple[str, ...] = (), rate: float = 48000.0,
                         nodus_root: str | Path | None = None) -> dict[str, Any]:
    from tools.build_machine_bench import build as build_bench

    origin, out = Path(origin), Path(out).resolve()
    record = load_machine_origin(origin)
    out.mkdir(parents=True, exist_ok=True)
    bench = build_bench(origin, out / "bench", rate=rate, nodus_root=nodus_root)
    # every other network (the rack's power) is a canvas of its own the shell runs on its own, at its own speed
    canvases = {name: build_bench(origin, out / "bench", rate=rate, canvas=name, nodus_root=nodus_root)
                for name in (record.get("networks") or {})}
    work = out / "work"
    work.mkdir(exist_ok=True)
    # The decoder ships with the product: the vendored FFmpeg build is copied in, and the rows run that copy.
    vendor = out / "vendor"
    vendor.mkdir(exist_ok=True)
    decoder = vendor / Path(ffmpeg).name
    shutil.copyfile(ffmpeg, decoder)
    (out / "exec-rows.txt").write_text(exec_rows(decoder.as_posix(), work, rate), encoding="utf-8")
    lines = [SCHEMA, f"bench {bench['bench']}", f"rate {float(rate)!r}", f"exec {(out / 'exec-rows.txt').as_posix()}"]
    lines += [f"canvas {name} {Path(c['bench']).as_posix()}" for name, c in canvases.items()]
    # a column one canvas writes and another reads: the shell carries its latest value across, as it sets a setting
    lines += [f"crossing {c['placement']} {c['column']} {c['from']} {c['to']}" for c in record.get("crossings") or ()]
    # The product's own files are its core: a decoder row never works inside them, only in `work`.
    protected = (out / "bench", out / "views", vendor, *(Path(c) for c in core))
    lines += [f"core {Path(c).resolve().as_posix()}" for c in protected]
    (out / "views").mkdir(exist_ok=True)
    drives: dict[str, dict[str, Any]] = {}
    views, images = [], {}
    for view in record["presentation"]["views"]:
        image = out / "views" / Path(view["image"]["path"]).name
        shutil.copyfile(origin / view["image"]["path"], image)
        images[view["name"]] = image.as_posix()
        regions = json.loads((origin / view["regions"]["path"]).read_text(encoding="utf-8"))
        views.append({"name": view["name"], "width": view["width"], "height": view["height"],
                      "scroll": bool(view.get("scroll")), "image": image.as_posix(), "regions": regions})
        for region in regions:
            if region["role"] == "media":
                placement = region["id"].split("/", 1)[0]
                drives[placement] = {"sound": region.get("setting") if "audio" in (region.get("accepts") or ()) else None,
                                     "picture": region.get("picture") or (region.get("setting") if "image" in (
                                         region.get("accepts") or ()) else None)}
    # The presentation: the same page model the web page embeds, arranged as the machine document
    model = machine_page_model(json.loads((origin / record["presentation"]["model"]["path"]).read_text(
        encoding="utf-8")), views)
    document = write_document_text(machine_document(model), out / f"{record['identity']}.document.txt", images=images)
    lines.append(f"document {document.as_posix()}")
    text = bake_text_atlas(document_characters(document.read_text(encoding="utf-8")), out / "text-atlas.u8")
    lines.append(f"text {text.as_posix()}")
    for placement, d in drives.items():
        lines.append(f"media {placement} {d['sound'] or '-'} {d['picture'] or '-'} {PICTURE_LINES} {PICTURE_PIXELS}")
        kind = record["kinds"][record["instances"][placement]]
        for medium, spec in (kind.get("media") or {}).items():
            for field, what in (spec.get("sets") or {}).items():
                lines.append(f"sets {placement} {field} {what}")
    desktop = out / f"{record['identity']}.desktop.txt"
    desktop.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"desktop": str(desktop), "bench": bench, "canvases": canvases, "drives": sorted(drives)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("origin")
    parser.add_argument("out")
    parser.add_argument("--ffmpeg", default=DEFAULT_FFMPEG)
    parser.add_argument("--core", action="append", default=[])
    args = parser.parse_args()
    print(build_desktop_target(args.origin, args.out, ffmpeg=args.ffmpeg, core=tuple(args.core)))


if __name__ == "__main__":
    main()
