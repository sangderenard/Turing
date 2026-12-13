"""The machine document: a bench's page model arranged as an owner tree, the
one description both presentation backends read.

The arrangement is spectral-analyzer's control graph (`controls.py`,
`camera_software/control_layout.py`). The bench is the global owner; each
machine (placement) is an object owner under it. Every owner has the same
five peer axes, and none of them owns another:

  controls   the knobs, switches and drives a user turns or loads
  actions    the action edges those controls and the view tabs issue
             (source, type, destination), as ABSTRACT_UI_ACTION_EDGES.md
             counts them
  shaders    what is drawn from bench state over the photograph: labels,
             switch pointers, readouts, speaker cones, a drive's medium,
             the screen; the global owner draws the cables
  inputs     sockets a cable feeds (a jack; a connector flowing in; a
             ground post, which has no direction)
  outputs    sockets that feed a cable

Rectangles are also the click routes (control_layout.py): a point goes to
the last interactive node of its view, in the view's node order, whose
rectangle holds it, which is the stacking order the web page's layer gives
the same nodes.

The nodes are `machine_page_nodes`' own, so the web page (which embeds the
page model) and the desktop shell (which reads this document's text form,
`write_document_text`) cannot describe different machines. The rules an
action follows are written once, `MACHINE_DOCUMENT_RULES_JS`, and the shell
implements the same rules (`machine_shell.cpp`, apply_action); the parity
check replays one action script through both.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Mapping
from urllib.parse import quote

MACHINE_DOCUMENT_SCHEMA = "machine-document.v1"
AXES = ("controls", "actions", "shaders", "inputs", "outputs")
#: roles a user acts on, in the order the web page routes them
INTERACTIVE = ("control", "media", "connector", "jack")


def _owner_of(identity: str) -> str:
    return identity.split("/", 1)[0] if "/" in identity else "global"


def quantum_and_limits(model: Mapping[str, Any]) -> tuple[dict[str, float], dict[str, tuple[float, float]]]:
    """The finest additive step among the controls sharing a setting (carry
    is plain arithmetic on it), and the range a readout can show (a setting
    with a readout stays inside it): the page's own derivation."""
    quantum: dict[str, float] = {}
    limits: dict[str, tuple[float, float]] = {}
    for view in model["views"]:
        for node in view["nodes"]:
            interaction = node.get("interaction") or {}
            d = interaction.get("destination")
            if interaction.get("type") == "adjust" and not node.get("control_multiplicative"):
                step = float(node.get("control_step") if node.get("control_step") is not None else 1)
                quantum[d] = min(quantum.get(d, math.inf), step)
            if node["role"] == "readout":
                top = 10.0 ** node["integer_digits"] - 10.0 ** -node["decimal_digits"]
                limits[node["destination"]] = (0.0, top)
    return quantum, limits


def machine_document(model: Mapping[str, Any]) -> dict[str, Any]:
    """The owner tree of a page model (`machine_page_model`)."""
    owners: dict[str, dict[str, Any]] = {"global": {"id": "global", "scope": "global", "parent": "",
                                                    **{axis: [] for axis in AXES}}}
    for placement in model.get("instances", {}):
        owners[placement] = {"id": placement, "scope": "object", "parent": "global", **{axis: [] for axis in AXES}}

    def owner(identity: str) -> dict[str, Any]:
        o = _owner_of(identity)
        if o not in owners:
            raise KeyError(f"{identity!r} belongs to no machine of the bench ({o!r})")
        return owners[o]

    views = []
    for view in model["views"]:
        views.append({"name": view["name"], "identity": view["identity"], "image": view["image"],
                      "width": view["width"], "height": view["height"], "scroll": bool(view.get("scroll"))})
        owners["global"]["controls"].append({"id": view["identity"], "role": "tab", "label": view["name"]})
        owners["global"]["actions"].append({"source": view["identity"], "type": "show",
                                            "destination": view["identity"]})
        for order, node in enumerate(view["nodes"]):
            role = node["role"]
            if role == "pointer":       # the photograph's own pointer; a switch's position is drawn on its knob
                continue
            entry = {**node, "view": view["name"], "order": order}
            o = owner(node["id"])
            if role in ("control", "media", "door", "door-handle"):
                o["controls"].append(entry)
                if node.get("control_positions"):
                    o["shaders"].append({"kind": "switch", "of": node["id"], "view": view["name"],
                                         "box": node["box"]})
                if role == "media":
                    o["shaders"].append({"kind": "medium", "of": node["id"], "view": view["name"],
                                         "box": node["box"]})
            elif role in ("connector", "jack"):
                flow = "in" if role == "jack" else node.get("flow")
                o["outputs" if flow == "out" else "inputs"].append(entry)
            else:
                o["shaders"].append({"kind": role, **entry})
            if node.get("interaction"):
                o["actions"].append({"source": node["id"], **node["interaction"]})
    owners["global"]["shaders"].append({"kind": "cables"})
    quantum, limits = quantum_and_limits(model)
    return {"schema": MACHINE_DOCUMENT_SCHEMA, "identity": model["identity"], "label": model["label"],
            "views": views, "settings": dict(model["settings"]), "cables": [dict(c) for c in model["cables"]],
            "quantum": quantum, "limits": limits, "owners": list(owners.values())}


def _q(value: Any) -> str:
    """One field of the text form: percent-escaped, `%` for absent."""
    if value is None or value == "":
        return "%"
    return quote(str(value), safe="/:._")


def _num(value: Any) -> str:
    return repr(float(value))


def write_document_text(document: Mapping[str, Any], path: str | Path, *, images: Mapping[str, str]) -> Path:
    """The document as lines the shell reads (`machine_shell.cpp`, read_document).
    `images` maps a view's name to the image file the shell loads."""
    lines = [MACHINE_DOCUMENT_SCHEMA, f"label {_q(document['label'])}"]
    for v in document["views"]:
        lines.append(f"view {_q(v['name'])} {_q(v['identity'])} {int(v['width'])} {int(v['height'])} "
                     f"{_q(images[v['name']])}" + (" scroll" if v.get("scroll") else ""))
    for name, value in document["settings"].items():
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            lines.append(f"setting {_q(name)} {_num(value)}")
        else:
            lines.append(f"setting {_q(name)} %")
    for c in document["cables"]:
        lines.append(f"cable {_q(c.get('identity'))} {_q(c['from'])} {_q(c['to'])} {_q(c.get('carries'))}")
    for d, q in document["quantum"].items():
        lines.append(f"quantum {_q(d)} {_num(q)}")
    for d, (lo, hi) in document["limits"].items():
        lines.append(f"limit {_q(d)} {_num(lo)} {_num(hi)}")
    for o in document["owners"]:
        lines.append(f"owner {_q(o['id'])} {o['scope']} {_q(o['parent'])}")
        for c in o["controls"]:
            if c["role"] == "tab":
                continue
            x0, y0, x1, y1 = c["box"]
            i = c.get("interaction") or {}
            positions = ",".join(quote(str(p), safe="") for p in c.get("control_positions") or ()) or "%"
            lines.append(" ".join((
                "control", _q(o["id"]), _q(c["id"]), _q(c["view"]), str(c["order"]),
                _num(x0), _num(y0), _num(x1), _num(y1), i.get("type", "%"), _q(i.get("destination")),
                _num(c.get("control_step") if c.get("control_step") is not None else 1),
                "1" if c.get("control_multiplicative") else "0",
                _num(c.get("control_sweep_deg") or 0), positions, _q(c.get("label")),
                _q(",".join(c.get("accepts") or ())), c["role"])))
        for axis in ("inputs", "outputs"):
            for s in o[axis]:
                x0, y0, x1, y1 = s["box"]
                flow = "in" if s["role"] == "jack" else s.get("flow")
                lines.append(" ".join((
                    "socket", _q(o["id"]), axis, _q(s["id"]), _q(s["view"]), str(s["order"]),
                    _num(x0), _num(y0), _num(x1), _num(y1), s["role"], _q(flow), _q(s.get("connector")),
                    _q(s.get("carries")), _q(s.get("closure")), _q(s.get("label")))))
        for sh in o["shaders"]:
            if sh["kind"] == "cables":
                lines.append(f"shader {_q(o['id'])} cables")
                continue
            x0, y0, x1, y1 = sh["box"]
            extra = ""
            if sh["kind"] == "label":
                extra = _q(sh.get("of"))
            elif sh["kind"] in ("switch", "medium"):
                extra = _q(sh["of"])
            elif sh["kind"] == "readout":
                extra = f"{_q(sh['destination'])} {int(sh['integer_digits'])} {int(sh['decimal_digits'])} {_q(sh.get('unit'))}"
            elif sh["kind"] == "driver":
                audio = sh.get("audio") or {}
                extra = f"{_q(sh['destination'])} {_q(audio.get('channel'))}"
            elif sh["kind"] == "screen":
                extra = _q(sh.get("shape"))
            lines.append(" ".join(("shader", _q(o["id"]), sh["kind"], _q(sh.get("id") or sh.get("of")),
                                   _q(sh["view"]), _num(x0), _num(y0), _num(x1), _num(y1), extra)).rstrip())
        for a in o["actions"]:
            lines.append(f"action {_q(o['id'])} {_q(a['source'])} {a['type']} {_q(a['destination'])}")
    path = Path(path)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


#: The action rules, once: the web page's bench state applies an action with
#: these, and the shell's apply_action is the same rules in C++. `state` =
#: {settings, cables, view, pending, serial, quantum, limits, doors (a door's id -> its setting, closed when not 0)}; `nodeOf(id)` gives a
#: node; `say(text)` reports a refused patch.
MACHINE_DOCUMENT_RULES_JS = r"""
function canPatch(a, b) {
  const ground = n => n.carries === "ground";
  if (ground(a) || ground(b)) return ground(a) && ground(b) ? true : "ground posts join only ground posts";
  if (a.connector !== b.connector) return `${a.connector} does not mate with ${b.connector}`;
  const flow = n => n.role === "jack" ? "in" : n.flow;
  if (flow(a) === flow(b)) return `both are ${flow(a) || "unmarked"}: a cable runs from an output to an input`;
  return true;
}
// the finest additive step among the controls sharing a setting (carry is plain arithmetic on it), and the range a
// readout can show (a setting with a readout stays inside it); quantum_and_limits is the same derivation in Python
function machineQuantumAndLimits(nodes) {
  const quantum = {}, limits = {};
  for (const node of nodes) {
    const d = node.interaction?.destination;
    if (node.interaction?.type === "adjust" && !node.control_multiplicative)
      quantum[d] = Math.min(quantum[d] ?? Infinity, node.control_step ?? 1);
    if (node.role === "readout") {
      const top = Math.pow(10, node.integer_digits) - Math.pow(10, -node.decimal_digits);
      limits[node.destination] = [0, top];
    }
  }
  return {quantum, limits};
}
// the closed door a node lies behind (its centre inside the door's region, in its view), if any
function machineSealedBy(state, nodeOf, id) {
  const n = nodeOf(id); if (!n || !n.box) return null;
  const cx = (n.box[0] + n.box[2]) / 2, cy = (n.box[1] + n.box[3]) / 2;
  for (const [door, setting] of Object.entries(state.doors || {})) {
    const d = nodeOf(door), closed = Number(state.settings[setting]) !== 0;
    if (closed && d && door !== id && d.view === n.view && cx >= d.box[0] && cx <= d.box[2] && cy >= d.box[1] && cy <= d.box[3]) return d;
  }
  return null;
}
function applyMachineAction(state, nodeOf, action, say) {
  const p = action.parameters || {};
  if (action.type === "door") {
    // the glass opens a closed door, the pull closes an open one; from the other side the action is refused
    const role = nodeOf(action.source)?.role, closed = Number(state.settings[action.destination]) !== 0;
    if ((role === "door" && !closed) || (role === "door-handle" && closed)) {
      say(closed ? "the cabinet door is already closed" : "the cabinet door is already open");
      return;
    }
    state.settings[action.destination] = closed ? 0 : 1;
    state.pending = null;
    return;
  }
  if (action.type !== "show" && machineSealedBy(state, nodeOf, action.source)) {
    say("the cabinet door is closed");
    return;
  }
  if (action.type === "adjust") {
    const node = nodeOf(action.source), step = node.control_step ?? 1, v = Number(state.settings[action.destination]);
    let next = node.control_multiplicative ? v * Math.pow(step, p.delta) : v + step * p.delta;
    const q = state.quantum[action.destination];
    if (!node.control_multiplicative && q) next = Math.round(next / q) * q;
    const [lo, hi] = state.limits[action.destination] || [-Infinity, Infinity];
    state.settings[action.destination] = Math.min(hi, Math.max(lo, Number(next.toPrecision(12))));
  } else if (action.type === "select") {
    const node = nodeOf(action.source), n = node.control_positions.length;
    const at = Math.round(Number(state.settings[action.destination]) || 0);
    state.settings[action.destination] = p.cycle ? (at + 1) % n : Math.min(n - 1, Math.max(0, at + p.delta));
  } else if (action.type === "load") {
    state.settings[action.destination] = {...p};
  } else if (action.type === "show") {
    state.view = action.destination;
  } else if (action.type === "patch") {
    const socket = action.destination, cable = state.cables.find(c => c.from === socket || c.to === socket);
    if (!state.pending) {
      if (cable) { state.cables.splice(state.cables.indexOf(cable), 1); }   // unplug
      else state.pending = socket;
    } else if (state.pending === socket) {
      state.pending = null;
    } else if (cable) {
      say(`${nodeOf(socket).label || socket} already has a cable`);
      state.pending = null;
    } else {
      const a = nodeOf(state.pending), b = nodeOf(socket), ok = canPatch(a, b);
      if (ok === true) {
        const [from, to] = a.flow === "in" || a.role === "jack" ? [b, a] : [a, b];
        state.serial = (state.serial || 0) + 1;
        state.cables.push({identity: `patch_${state.serial}`, from: from.id, to: to.id, carries: from.carries});
      } else say(ok);
      state.pending = null;
    }
  }
}
"""

__all__ = ["AXES", "MACHINE_DOCUMENT_RULES_JS", "MACHINE_DOCUMENT_SCHEMA", "machine_document",
           "quantum_and_limits", "write_document_text"]
