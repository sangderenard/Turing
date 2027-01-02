"""The terminal's window manager. One AbstractUI tree per installed glass.

The application owns its pixels. Its command bar reuses the actions fitted to
its machine. Both hit testing and drawing use the same normalized rectangles.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

from .abstract_ui_control_focus import ControlFocusPolicy
from .abstract_ui_primitives import UIPrimitive, bbox, div, input_


@dataclass(frozen=True)
class Terminal:
    glass: str
    source: str
    center: tuple
    right: tuple
    up: tuple
    half: tuple
    window: UIPrimitive
    focus: ControlFocusPolicy


def desktop(glass, title, buttons=()):
    """A maximized application, system strip and an optional row of local commands."""
    root = f"{glass}/desktop"
    controls = []
    for index, (identity, label, action) in enumerate(buttons):
        controls.append(input_(identity, interaction="activate", destination=action, value=label,
                               input_kind="button", bbox=bbox(index / len(buttons), .91, 1 / len(buttons), .09)))
    return div(root,
               div(root + "/title", text=title, bbox=bbox(0, 0, .63, .075)),
               input_(root + "/window", interaction="activate", destination="window.toggle",
                      value="F11  MAXIMIZE", input_kind="button", bbox=bbox(.63, 0, .17, .075)),
               input_(root + "/leave", interaction="activate", destination="window.leave",
                      value="CTRL+Q  EXIT", input_kind="button", bbox=bbox(.80, 0, .20, .075)),
               div(root + "/surface", surface=glass, bbox=bbox(0, .075, 1, .835 if controls else .925)),
               *controls, bbox=bbox(0, 0, 1, 1))


def _unit(axis):
    length = math.hypot(*axis)
    if not math.isfinite(length) or length <= 0:
        raise ValueError("A terminal needs a finite screen basis")
    return tuple(x / length for x in axis), length


def terminals(data):
    """Project the very same placements used by the Studio screen shaders."""
    commands = [(c["id"], c["label"], c["action"]) for group in data.get("faceplates", {}).values()
                for c in group if c.get("role") == "control" and c.get("machine") == "photo_desk"
                and c.get("action")]
    def make(screen, source, glass, title, buttons=()):
        right, sx = _unit(screen["right"])
        up, sy = _unit(screen["up"])
        half = tuple(screen.get("half", (.5 / sx, .5 / sy)))
        if len(half) != 2 or min(half) <= 0 or not all(map(math.isfinite, half)):
            raise ValueError(f"Invalid screen extent on {glass}")
        return Terminal(glass, source, tuple(screen["center"]), right, up, half,
                        desktop(glass, title, buttons),
                        ControlFocusPolicy(glass, None, routes=("game", "terminal"),
                                           switch_action="use-monitor"))
    for screen in data.get("panel_screens", ()):
        glass = screen["identity"]
        app = screen.get("shows", "")
        title = app or glass.split("/")[-1].split(".")[0]
        yield make(screen, "panel", glass, title.replace("_", " ").replace("-", " ").upper(),
                   commands if app == "photo_desk" and data.get("photo_desk") else ())
    for name, source, title in (("lab_tv", "lab_tv", "LAB TV"),
                                ("light_profile_display", "light_profile", "LIGHT PROFILE"),
                                ("map_display", "console_overlay", "HOUSE MAP")):
        if screen := data.get(name):
            yield make(screen, source, name, title)
    if roster := (data.get("map_display") or {}).get("roster"):
        yield make(roster, "console_roster", "monitor_roster", "ROSTER")
    for layer, screen in data.get("hdr_monitors", {}).items():
        yield make(screen, {"linear": "hdr_linear", "hdr": "hdr_display"}[layer],
                   "hdr_monitor/" + layer, layer.upper() + " MONITOR")
    if screen := (data.get("blueprint_machine") or {}).get("screen"):
        yield make(screen, "blueprint", "blueprint_screen", "BLUEPRINT")


def package_terminals(data, add, quoted):
    """Emit the layout as normal machine-studio-property records for the native lay."""
    seen = set()
    for app in terminals(data):
        if app.glass in seen:
            raise ValueError("Duplicate terminal glass " + app.glass)
        seen.add(app.glass)
        add("map_terminal", quoted(app.glass), quoted(app.source), *app.center, *app.right, *app.up,
            *app.half, len(app.window.children))
        for item in app.window.children:
            p, r = dict(item.properties), item.bbox
            role = "surface" if "surface" in p else "action" if item.archetype == "input" else "text"
            add("terminal_widget", quoted(app.glass), quoted(item.identity), quoted(role),
                quoted(p.get("value", p.get("text", ""))), quoted(p.get("destination", "")),
                r.x, r.y, r.width, r.height)
