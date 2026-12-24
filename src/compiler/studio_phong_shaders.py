"""The Studio Phong material shaders, built natively from spectral-analyzer.

Marble Studio draws with spectral-analyzer's ``base_material`` shaders plus
three switches: the shadow-map path, transmission and the premultiplied glass
contract.  This module builds exactly that program from the spectral-analyzer
sources, through the same GLSL project translation the web export uses, so
the native shell does not read anything the web export wrote and its text
matches what Marble Studio compiles.

The returned sources are desktop GLSL 4.30; callers apply their own
instancing and display patches on top.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# Defines Marble Studio compiles in, and the stage at which each is added.
# PLUCK_SHADOW_MAP goes into the 430 source before translation
# (web_export.export_shadow_fragment); TRANSMISSION and PREMULTIPLIED_GLASS
# are added to the translated text (marble_studio.js, studio_phong_frame.js).
SOURCE_DEFINES = ("PLUCK_SHADOW_MAP",)
STUDIO_DEFINES = ("PLUCK_TRANSMISSION", "PLUCK_PREMULTIPLIED_GLASS")


def spectral_root() -> Path:
    root = os.environ.get("SPECTRAL_ANALYZER_ROOT")
    path = Path(root).resolve() if root else ROOT.parent / "spectral-analyzer"
    if not (path / "csrc" / "shaders" / "base_material.frag.glsl").is_file():
        raise RuntimeError(f"spectral-analyzer shaders are required at {path}")
    return path


def _define(source: str, names: tuple[str, ...]) -> str:
    version = re.match(r"#version [^\n]*\n", source)
    if not version:
        raise ValueError("Studio shader has no #version line")
    lines = "".join(f"#define {name} 1\n" for name in names)
    return source[:version.end()] + lines + source[version.end():]


def _translate(source: str, name: str, stage: str) -> str:
    from src.compiler.glsl_project_ir import compile_glsl_project_to_webgl
    translated = compile_glsl_project_to_webgl(source, source_name=name, stage_hint=stage)
    if not translated.complete:
        report = "\n".join(item.format() for item in translated.diagnostics)
        raise RuntimeError(f"{name} translation is incomplete:\n{report}")
    return translated.source


def desktop(source: str) -> str:
    """WebGL 2 text back to desktop GLSL 4.30 (precision qualifiers dropped)."""
    source = re.sub(r"^precision .*;\n", "", source, flags=re.MULTILINE)
    source = re.sub(r"\b(?:highp|mediump|lowp)\s+", "", source)
    return source.replace("#version 300 es", "#version 430 core", 1)


def webgl_sources(root: Path | None = None) -> tuple[str, str]:
    """The vertex and fragment text exactly as Marble Studio compiles them."""
    shaders = (root or spectral_root()) / "csrc" / "shaders"
    vertex = _translate((shaders / "base_material.vert.glsl").read_text(encoding="utf-8"),
                        "base_material_vertex", "vertex")
    fragment = (shaders / "base_material.frag.glsl").read_text(encoding="utf-8")
    fragment = _translate(_define(fragment, SOURCE_DEFINES), "base_material_fragment_shadow", "fragment")
    return vertex, _define(fragment, STUDIO_DEFINES)


def studio_sources(root: Path | None = None) -> tuple[str, str]:
    """The Marble Studio program as desktop GLSL 4.30."""
    vertex, fragment = webgl_sources(root)
    return desktop(vertex), desktop(fragment)


#: The live shaders (base, cartoon with its ink pass, the lamp block fill and
#: the screens): written fresh beside ``base_material`` in spectral-analyzer.
#: They are not variants of Studio Phong and take no defines. (file, stage)
LIVE_SHADERS = (
    ("live_base.vert.glsl", "vertex"), ("live_base.frag.glsl", "fragment"),
    ("live_cel.frag.glsl", "fragment"), ("live_cel_ink.frag.glsl", "fragment"),
    ("live_fullscreen.vert.glsl", "vertex"), ("live_lamps.frag.glsl", "fragment"),
    ("live_screen.vert.glsl", "vertex"), ("live_screen_copy.frag.glsl", "fragment"),
    ("live_screen_linear.frag.glsl", "fragment"), ("live_screen_layers.frag.glsl", "fragment"),
)


def live_sources(root: Path | None = None) -> dict[str, tuple[str, str]]:
    """The live shaders as desktop GLSL 4.30: ``{file name: (text, stage)}``.

    The desktop text is the authored source as it is; the browser's comes from
    the same source through the GLSL project translation, at the caller.
    Empty when the spectral-analyzer tree does not hold all of them (a tree
    from before they were written): a package then carries Studio Phong alone.
    """
    shaders = (root or spectral_root()) / "csrc" / "shaders"
    if not all((shaders / name).is_file() for name, _ in LIVE_SHADERS):
        return {}
    return {name: ((shaders / name).read_text(encoding="utf-8"), stage) for name, stage in LIVE_SHADERS}
