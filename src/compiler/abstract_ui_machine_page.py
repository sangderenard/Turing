"""AbstractUI projection of a machine page: a photographed machine (or a bench
of machines) as a stateful web interface.

Inputs are neutral data. Each view is one Studio machine page: its photograph
and the regions mapped onto it (`studio_machine_page.js`: controls, pointers,
label regions, sockets, readouts, media drives, screens, each with `box_px`
in the cropped picture). The bench model names every setting with its
starting value and every cable (engine_toy `machine_page_model`).

Every interactive region becomes a node that declares only an interaction
type and a destination (ABSTRACT_UI_DIV_DATA_MAP.md, the omnipotent event
host convention):

  control, continuous   adjust  -> <placement>/<setting or law column>
  control, positions    select  -> the same
  media drive           load    -> <placement>/<setting>
  socket or jack        patch   -> the socket's own identity
  view tab              show    -> the view's identity

One delegated host turns pointer, wheel and keyboard input into issued
actions; the system timer delivers them to the action-edge table
(`update(actions)`, ABSTRACT_UI_ACTION_EDGES.md), which counts each edge and
hands the batch to the bench state, the only writer of settings and cables.
Presentation (readouts, switch pointers, label values, cables) is drawn from
that state after each delivery. The photograph has no cables in it: cables
are bench state, drawn by the page from socket to socket, so patching is a
page operation.
"""

from __future__ import annotations

import json
from typing import Any, Mapping, Sequence

from .abstract_ui import AbstractUI, AbstractUIPacket, javascript_with_system_root
from .abstract_ui_actions import system_action_mezzanine_model
from .machine_document import MACHINE_DOCUMENT_RULES_JS

MACHINE_PAGE_SCHEMA = "abstract-ui-machine-page-v0"

#: region roles a page draws, and the interaction each interactive one declares
_INTERACTIONS = {"media": "load", "connector": "patch", "jack": "patch"}
_ROLES = {"control", "pointer", "label", "connector", "jack", "readout", "screen", "media", "driver",
          "door", "door-handle",
          # drawn by baked textures (state as baked texture laws): a page places them, no action
          "meter", "indicator", "digit-slot", "annunciator"}


def _placement(identity: str) -> str:
    return identity.split("/", 1)[0] if "/" in identity else ""


def _setting_name(placement: str, name: str) -> str:
    return f"{placement}/{name}" if placement else name


def machine_page_nodes(view: Mapping[str, Any], settings: Mapping[str, Any]) -> list[dict]:
    """The view's regions as page nodes: interactive ones with their
    interaction; a control or drive naming a setting the bench lacks is refused."""
    nodes = []
    for region in view["regions"]:
        role = region["role"]
        if role not in _ROLES:
            raise ValueError(f"machine page region {region['id']!r} has unknown role {role!r}")
        node = {k: v for k, v in region.items() if k not in ("normal_m",)}
        node["box"] = [float(v) for v in node.pop("box_px")]
        placement = _placement(region["id"])
        if role == "control":
            name = region.get("setting") or region.get("law_column")
            if not name:
                raise ValueError(f"control {region['id']!r} names no setting")
            destination = _setting_name(placement, name)
            kind = "select" if region.get("control_positions") else "adjust"
        elif role == "media":
            destination, kind = _setting_name(placement, region["setting"]), "load"
        elif role in ("door", "door-handle"):
            # a cabinet door, its cabinet's setting (closed 1, open 0): closed, it
            # covers its region (darkened, the cables behind it sealed) and nothing
            # under it takes an action; a click on it opens it, and the open
            # door's pull closes it
            destination, kind = _setting_name(placement, region["setting"]), "door"
        elif role in _INTERACTIONS:
            destination, kind = region["id"], _INTERACTIONS[role]
        else:
            if role == "readout":
                node["destination"] = _setting_name(placement, region["setting"])
            elif role == "driver":
                # a speaker cone: moved by its band's envelope; a woofer also names
                # the column the page plays on its channel
                node["destination"] = _setting_name(placement, region["column"])
                if region.get("audio"):
                    node["audio"] = {**region["audio"],
                                     "column": _setting_name(placement, region["audio"]["column"])}
            nodes.append(node)
            continue
        if kind != "patch" and destination not in settings:
            raise KeyError(f"{region['id']!r} sets {destination!r}, which the bench does not have")
        node["interaction"] = {"type": kind, "destination": destination}
        nodes.append(node)
    return nodes


def machine_page_model(bench: Mapping[str, Any], views: Sequence[Mapping[str, Any]], *,
                       runtime: str | None = None) -> dict[str, Any]:
    """The page model of a bench: what the web page embeds and the machine
    document (machine_document.py) is arranged from, so both backends read
    the same nodes."""
    identity = str(bench["identity"])
    root = f"machine-page:{identity}"
    settings = dict(bench["settings"])
    view_data = []
    for view in views:
        name = str(view["name"])
        view_data.append({"identity": f"{root}/view/{name}", "name": name,
                          "image": str(view["image"]), "width": int(view["width"]),
                          "height": int(view["height"]), "scroll": bool(view.get("scroll")),
                          "nodes": machine_page_nodes(view, settings)})
    sockets = {n["id"] for v in view_data for n in v["nodes"] if n["role"] in ("connector", "jack")}
    for cable in bench.get("cables", ()):
        if cable.get("rides"):
            # a law wire an electrical cord carries between two parts' law ports (a power cord's supply and
            # admittance): in the wiring, not drawn; the cord it rides is the thing in the picture
            continue
        for end in (cable["from"], cable["to"]):
            if end not in sockets:
                raise KeyError(f"cable {cable['identity']!r} ends on {end!r}, no socket in any view")
    return {
        "schema": MACHINE_PAGE_SCHEMA,
        "identity": root,
        "label": str(bench.get("label", identity)),
        "instances": dict(bench.get("instances", {})),
        "settings": settings,
        "cables": [dict(c) for c in bench.get("cables", ())],
        "views": view_data,
        "action_mezzanine": system_action_mezzanine_model(root),
        **({"runtime": str(runtime)} if runtime else {}),
    }


def project_machine_page(bench: Mapping[str, Any], views: Sequence[Mapping[str, Any]], *,
                         title: str | None = None, runtime: str | None = None) -> AbstractUI:
    """The AbstractUI object for a bench: `bench` = {identity, label,
    instances, settings, cables}; `views` = [{name, image, width, height,
    regions}] (image: a URL the page loads, a data: URL for a single file).

    `runtime`, when given, is the URL of an ES module whose `attach(page)`
    runs the bench's laws from the page: `page` = {model, bench, nodes,
    present, status, media, listeners}. Every applied action is passed to
    each function in `listeners` after the bench state takes it; a loaded
    medium's file is `media.get(destination)`; the runtime may write live
    values into `bench.settings` and call `present()`."""
    model = machine_page_model(bench, views, runtime=runtime)
    root = model["identity"]
    model_json = json.dumps(model, separators=(",", ":")).replace("</", "<\\/")
    prefix = f"{root}:machine-page"
    packets = (
        AbstractUIPacket(f"{prefix}:html", "html", MACHINE_PAGE_HTML, "text/html", "structure"),
        AbstractUIPacket(f"{prefix}:css", "css", MACHINE_PAGE_CSS, "text/css", "presentation",
                         (f"{prefix}:html",)),
        AbstractUIPacket(f"{prefix}:model", "json", model_json, "application/json", "model"),
        AbstractUIPacket(f"{prefix}:script", "javascript",
                         javascript_with_system_root(MACHINE_DOCUMENT_RULES_JS + MACHINE_PAGE_JAVASCRIPT,
                                                     timer_identity=f"{root}/timer"),
                         "text/javascript", "behavior", (f"{prefix}:html", f"{prefix}:model")),
    )
    return AbstractUI(root, model, packets, title=title or model["label"])


MACHINE_PAGE_HTML = """<main class="machine-page" data-machine-page>
  <header class="mp-bar"><h1 data-mp-title title="diagnostics (`)"></h1><nav class="mp-tabs" data-mp-tabs></nav>
    <span class="mp-status" data-mp-status></span></header>
  <div class="mp-body">
    <section class="mp-stage" data-mp-stage></section>
    <div class="mp-zoom" data-mp-zoom hidden aria-hidden="true"></div>
    <aside class="mp-side" data-mp-diagnostics hidden>
      <section class="mp-figures" data-mp-figures></section>
      <details class="mp-errors" data-mp-errors-box hidden open><summary>Errors <span data-mp-error-count></span></summary><ol data-mp-errors></ol></details>
      <section class="mp-inspect" data-mp-inspect><p>Point at a control, socket or drive.</p></section>
      <details class="mp-cables" open><summary>Cables</summary><ol data-mp-cables></ol></details>
      <details class="mp-actions"><summary>Registered actions</summary><div data-mp-actions></div></details>
    </aside>
  </div>
  <input type="file" accept="image/*" hidden data-mp-file>
</main>"""

MACHINE_PAGE_CSS = """
:root{color-scheme:dark;--mp-accent:#ffb340;--mp-in:#4fc3ff;--mp-out:#ffd24f;--mp-gnd:#9be27a}
*{box-sizing:border-box}body{margin:0;background:#1d1b18;color:#ece6dc;font:14px/1.4 system-ui,sans-serif}
.mp-bar{display:flex;align-items:center;gap:16px;padding:10px 16px;background:#26231f;border-bottom:1px solid #3a352e}
.mp-bar h1{font-size:16px;margin:0;font-weight:600}.mp-status{margin-left:auto;color:#b9b0a2;font-size:12px}
.mp-tabs{display:flex;gap:6px}.mp-tabs button{background:#353028;color:inherit;border:1px solid #4a443a;border-radius:6px;padding:4px 12px;cursor:pointer}
.mp-tabs button[aria-pressed=true]{background:var(--mp-accent);color:#1d1b18;border-color:var(--mp-accent)}
.mp-body{display:flex;gap:16px;padding:16px;align-items:flex-start}
.mp-stage{flex:1 1 auto;min-width:0}.mp-view{position:relative;max-width:100%;margin:0 auto}
.mp-view[hidden]{display:none}
.mp-scroller{max-height:calc(100vh - 96px);overflow-y:auto;overscroll-behavior:contain}
.mp-scroller:has(> .mp-view[hidden]){display:none}.mp-scroller > .mp-view{max-width:none!important}.mp-view img{display:block;width:100%;height:auto;user-select:none;-webkit-user-drag:none}
.mp-layer{position:absolute;inset:0}.mp-layer svg{position:absolute;inset:0;width:100%;height:100%;pointer-events:none;overflow:visible}
.mp-node{position:absolute;border-radius:4px;outline:none;container-type:size}
.mp-node[data-interaction]{cursor:pointer}.mp-node[data-interaction]:hover,.mp-node[data-interaction]:focus-visible{box-shadow:0 0 0 2px var(--mp-accent)}
.mp-node[data-role=control]{border-radius:50%;cursor:ns-resize}
.mp-node.turning{box-shadow:0 0 0 2px var(--mp-accent)}
.mp-turn{position:absolute;z-index:5;display:flex;container-type:size;transform:translate(-50%,-100%)}
.mp-turn.below{transform:translateX(-50%)}.mp-turn[hidden]{display:none}
.mp-turn button{flex:1 1 0;min-width:0;padding:0;font:700 70cqh/1 system-ui,sans-serif;color:#1d1b18;background:var(--mp-accent);
  border:1px solid #1d1b18;border-radius:50%;cursor:pointer;touch-action:manipulation;user-select:none;-webkit-user-select:none}
.mp-node[data-role=connector],.mp-node[data-role=jack]{border-radius:50%}
.mp-node.normalled{box-shadow:0 0 0 1px currentColor;outline:1px dashed currentColor;outline-offset:3px}
.mp-node.patch-pending{box-shadow:0 0 0 3px var(--mp-accent),0 0 12px var(--mp-accent)}
.mp-node.plugged::after{content:"";position:absolute;inset:18%;border-radius:50%;border:2px solid currentColor;opacity:.9}
.mp-node[data-flow=in]{color:var(--mp-in)}.mp-node[data-flow=out]{color:var(--mp-out)}.mp-node[data-carries=ground]{color:var(--mp-gnd)}
.mp-node[data-role=label]{display:flex;align-items:center;justify-content:center;color:#f2eee6;overflow:hidden;
  text-align:center;pointer-events:none;white-space:nowrap}
.mp-node[data-role=label] span{font:600 72cqh/1 system-ui,sans-serif;letter-spacing:.02em;overflow:hidden;text-overflow:ellipsis;max-width:100%}
.mp-node[data-role=readout]{display:flex;align-items:center;justify-content:flex-end;
  background:linear-gradient(#a9b49a,#97a387);color:#1e241a;white-space:pre;
  border-radius:2px;box-shadow:inset 0 0 6px rgba(0,0,0,.45);pointer-events:none;overflow:hidden}
.mp-node[data-role=readout] span{font:700 calc(var(--mp-fit) * 100cqh)/1 "Consolas","DejaVu Sans Mono",monospace}
.mp-node[data-role=readout] small{font:600 calc(var(--mp-fit) * 40cqh)/1 system-ui,sans-serif;margin-left:.3em;align-self:flex-end;padding-bottom:14cqh}
.mp-node[data-role=readout] > :last-child{margin-right:6cqw}
.mp-node[data-role=media] .mp-medium{position:absolute;left:8%;bottom:8%;font:22cqh/1 system-ui;color:#2a2620;white-space:nowrap;overflow:hidden;max-width:84%}
.mp-node[data-role=screen]{border-radius:6px;pointer-events:none}.mp-node[data-role=screen] canvas{width:100%;height:100%;border-radius:6px}
.mp-node[data-role=screen][data-shape=round],.mp-node[data-role=screen][data-shape=round] canvas{border-radius:50%}
.mp-node[data-role=driver]{border-radius:50%;pointer-events:none;box-shadow:0 0 0 1px rgba(255,210,79,.0);transition:transform 40ms linear}
.mp-node[data-role=driver] .mp-audio{position:absolute;right:-4%;top:-4%;font:700 max(10px,9cqh)/1 system-ui,sans-serif;color:#141414;
  background:var(--mp-out);border-radius:999px;padding:.25em .5em}
.mp-node[data-role=door]{z-index:3;border-radius:2px;background:rgba(8,10,12,.62);
  -webkit-backdrop-filter:brightness(.55) saturate(.6);backdrop-filter:brightness(.55) saturate(.6);transition:opacity .35s}
.mp-node[data-role=door].open{opacity:0;pointer-events:none}.mp-node[data-role=door-handle]{z-index:4}
.mp-node[data-role=door-handle][hidden]{display:none}
.mp-switch{position:absolute;left:50%;top:50%;width:3px;height:42%;background:var(--mp-accent);transform-origin:50% 100%;border-radius:2px;pointer-events:none}
.mp-bar h1{cursor:pointer}
.mp-zoom{position:fixed;bottom:12px;right:12px;width:min(24vw,280px);aspect-ratio:4/3;overflow:hidden;z-index:15;pointer-events:none;
  border-radius:10px;border:2px solid var(--mp-accent);background:#141414;box-shadow:0 6px 18px rgba(0,0,0,.6)}
.mp-zoom.left{right:auto;left:12px}.mp-zoom[hidden]{display:none}
.mp-zoom .mp-view{position:absolute;margin:0}
.mp-side{position:fixed;right:12px;top:56px;bottom:12px;width:300px;overflow:auto;z-index:20;display:flex;flex-direction:column;gap:12px;
  background:rgba(38,35,31,.94);border-radius:8px;padding:8px}
.mp-side[hidden]{display:none}.mp-figures{font-size:12px;color:#b9b0a2}
.mp-errors{font:11px/1.35 ui-monospace,monospace;color:#ff9b8a}.mp-errors[hidden]{display:none}.mp-errors li{white-space:pre-wrap;word-break:break-word;margin:0 0 6px}
.mp-side section,.mp-side details{background:#26231f;border:1px solid #3a352e;border-radius:8px;padding:10px 12px}
.mp-inspect h2{font-size:14px;margin:0 0 6px}.mp-inspect dl{display:grid;grid-template-columns:auto 1fr;gap:2px 10px;margin:0;font-size:12px}
.mp-inspect dt{color:#a39a8b}.mp-inspect dd{margin:0;word-break:break-all}
.mp-side summary{cursor:pointer;font-weight:600}.mp-side ol{margin:8px 0 0;padding-left:20px;font-size:12px}
.mp-side li button{margin-left:6px;font-size:11px;background:none;color:#e57a5a;border:1px solid #6a3b2d;border-radius:4px;cursor:pointer}
.action-edge-row{display:grid;grid-template-columns:1fr auto;gap:6px;font-size:11px;padding:2px 4px;border-radius:4px}
.action-edge-row.recent{background:rgba(255,179,64,.25)}.edge-count{color:#a39a8b}
.mp-cable-tag{font:600 13px system-ui,sans-serif;fill:#ffd24f;paint-order:stroke;stroke:#141414;stroke-width:3px}
.mp-cable{fill:none;stroke-linecap:round;stroke-width:5;stroke:#141414}.mp-cable-core{fill:none;stroke-width:1.5;stroke-linecap:round;opacity:.9}
@media (max-width:900px){.mp-side{left:12px;width:auto}}
"""

MACHINE_PAGE_JAVASCRIPT = r"""
const model = JSON.parse(document.getElementById("abstract-ui-model").textContent);
const $ = selector => document.querySelector(selector);
const el = (tag, className, text) => { const e = document.createElement(tag); if (className) e.className = className; if (text != null) e.textContent = text; return e; };
const actor = "pointer.primary";

// ---- bench state: the only writer of settings and cables (applied from the timer's delivery)
const bench = {
  settings: {...model.settings},
  cables: model.cables.map(c => ({...c})),
  view: model.views[0]?.identity,
  pending: null,
  doors: Object.fromEntries(model.views.flatMap(v => v.nodes).filter(n => n.role === "door").map(n => [n.id, n.interaction.destination])),
  quantum: {},          // the finest step among the controls sharing a setting: carry is plain arithmetic on it
  limits: {},
  apply(action) { applyMachineAction(this, id => nodes.get(id), action, status); }
};

// ---- action-edge table, clocked by the system timer
const actionEdges = {
  identity: model.action_mezzanine.action_edges.identity, time: 0,
  recentWindow: model.action_mezzanine.action_edges.recent_window * 1000,
  rows: new Map(), element: null,
  register(source, type, destination) {
    const identity = `${source}::${type}->${destination}`;
    if (!this.rows.has(identity)) {
      const row = {identity, source, type, destination, count: 0, lastIssuedAt: null, element: null};
      this.rows.set(identity, row);
      if (this.element) this.appendRow(row);
    }
    return identity;
  },
  bind(element) { this.element = element; this.rows.forEach(row => this.appendRow(row)); },
  appendRow(row) {
    const e = el("div", "action-edge-row"); e.dataset.actionEdge = row.identity;
    e.append(el("span", "edge-cell", `${row.source.split("/").pop()} · ${row.type} → ${row.destination}`), el("span", "edge-count", "0"));
    row.element = e; this.element.append(e);
  },
  update(actions) {
    actions.forEach(action => {
      const row = this.rows.get(action.edge);
      if (!row) throw new Error(`Issued action names an unknown edge: ${action.edge}`);
      row.count += 1; row.lastIssuedAt = action.issued_at;
      bench.apply(action);
      page.listeners.forEach(listen => listen(action));
    });
    this.rows.forEach(row => {
      if (!row.element) return;
      row.element.classList.toggle("recent", row.lastIssuedAt !== null && this.time - row.lastIssuedAt <= this.recentWindow);
      row.element.lastChild.textContent = String(row.count);
    });
    if (actions.length) present();
  }
};
abstractUISystemTimer.connect(actionEdges);
function issue(source, type, destination, parameters) {
  const edge = actionEdges.register(source, type, destination);
  abstractUISystemTimer.issue({actor, source, type, destination, edge, parameters, issued_at: performance.now()});
}

// ---- projection: one layer of nodes over each photograph
const nodes = new Map(), elements = new Map(), zoomElements = new Map();
$("[data-mp-title]").textContent = model.label;
const pct = (v, total) => `${(100 * v / total).toFixed(4)}%`;
// One view's photograph and its layer of nodes. The stage's copy is the interactive one; the zoom panel's copy
// (live: present() paints both) is a picture only, so it carries no identity, interaction or focus.
function project(view, into, live) {
  const frame = el("div", "mp-view"); frame.dataset.view = view.identity;
  frame.style.aspectRatio = `${view.width} / ${view.height}`; frame.style.maxWidth = live ? `${view.width}px` : "none";
  const img = el("img"); img.src = view.image; img.alt = live ? `${model.label}, ${view.name}` : "";
  const layer = el("div", "mp-layer");
  layer.append(document.createElementNS("http://www.w3.org/2000/svg", "svg"));
  layer.firstChild.setAttribute("viewBox", `0 0 ${view.width} ${view.height}`);
  frame.append(img, layer);
  if (view.scroll && live) {          // a rack's interior: at the stage's width, scrolled through its height
    const scroller = el("div", "mp-scroller"); scroller.append(frame); into.append(scroller);
  } else into.append(frame);
  const doors = [];   // drawn over everything else: the cables and the nodes behind a closed door
  for (const node of view.nodes) {
    if (node.role === "pointer") continue;            // the photograph's own pointer; a switch's position is drawn on its knob
    if (live) nodes.set(node.id, {...node, view: view.identity});
    const e = el("div", "mp-node"); e.dataset.role = node.role;
    const [x0, y0, x1, y1] = node.box;
    Object.assign(e.style, {left: pct(x0, view.width), top: pct(y0, view.height), width: pct(x1 - x0, view.width), height: pct(y1 - y0, view.height)});
    if (node.flow) e.dataset.flow = node.flow; if (node.carries) e.dataset.carries = node.carries;
    if (node.shape) e.dataset.shape = node.shape;     // a round tube's screen is cropped to its faceplate
    if (node.role === "jack") e.dataset.flow = "in";
    // a readout's digits, point and unit (about two digits wide) fit its width and height:
    // the font is a share of the window's height, limited by its width (a digit is .62 em)
    if (node.role === "readout") {
      const cells = node.integer_digits + node.decimal_digits + 1 + 2, aspect = (x1 - x0) / (y1 - y0);
      e.style.setProperty("--mp-fit", String(Math.min(0.62, 0.84 * aspect / (cells * 0.62))));
    }
    if (live) {
      e.dataset.identity = node.id;
      if (node.interaction) {
        e.dataset.interaction = node.interaction.type; e.dataset.destination = node.interaction.destination;
        e.tabIndex = 0; e.setAttribute("aria-label", node.label || node.id);
        actionEdges.register(node.id, node.interaction.type, node.interaction.destination);
      }
    }
    if (node.role === "control" && node.control_positions) e.append(el("i", "mp-switch"));
    if (node.role === "media") e.append(el("span", "mp-medium"));
    if (node.role === "screen" && live) e.append(el("canvas"));   // the zoom shows the photograph's screen
    if (node.role === "driver" && node.audio) e.append(el("span", "mp-audio", `♪ ${node.audio.channel === "left" ? "L" : "R"}`));
    if (node.role === "door") doors.push(e); else layer.append(e);
    (live ? elements : zoomElements).set(node.id, e);
  }
  layer.append(...doors);
  return frame;
}
for (const view of model.views) {
  const tab = el("button", null, view.name); tab.dataset.identity = view.identity;
  tab.dataset.interaction = "show"; tab.dataset.destination = view.identity;
  actionEdges.register(view.identity, "show", view.identity);
  $("[data-mp-tabs]").append(tab);
  project(view, $("[data-mp-stage]"), true);
  project(view, $("[data-mp-zoom]"), false);
}
Object.assign(bench, machineQuantumAndLimits([...nodes.values()]));
actionEdges.bind($("[data-mp-actions]"));

// ---- presentation, from bench state
const fmt = v => typeof v === "number" ? (Math.abs(v) >= 1e4 || (Math.abs(v) < 1e-2 && v !== 0) ? v.toExponential(3) : String(Number(v.toPrecision(6)))) : String(v ?? "—");
function present() {
  document.querySelectorAll(".mp-view").forEach(v => v.hidden = v.dataset.view !== bench.view);
  document.querySelectorAll("[data-mp-tabs] button").forEach(b => b.setAttribute("aria-pressed", String(b.dataset.destination === bench.view)));
  for (const [id, node] of nodes) for (const [e, live] of [[elements.get(id), true], [zoomElements.get(id), false]]) {
    if (!e) continue;
    const d = node.interaction?.destination;
    if (node.role === "readout") {
      const v = Number(bench.settings[node.destination]);
      e.replaceChildren(el("span", null, v.toFixed(node.decimal_digits).padStart(node.integer_digits + node.decimal_digits + 1, " ")), el("small", null, node.unit));
    } else if (node.role === "control" && node.control_positions) {
      const n = node.control_positions.length, at = Math.round(Number(bench.settings[d]) || 0);
      const angle = -node.control_sweep_deg / 2 + (n > 1 ? at * node.control_sweep_deg / (n - 1) : 0);
      e.querySelector(".mp-switch").style.transform = `translate(-50%,-100%) rotate(${angle}deg)`;
    } else if (node.role === "driver") {
      // the cone moves out with its band's envelope (0 .. 1 of full travel)
      const travel = Math.min(1, Math.max(0, Number(bench.settings[node.destination]) || 0));
      e.style.transform = `scale(${1 + 0.06 * travel})`;
    } else if (node.role === "media") {
      const medium = bench.settings[d]; e.querySelector(".mp-medium").textContent = medium?.name ? `▣ ${medium.name}` : "";
    } else if (node.role === "label") {
      const of = nodes.get(node.of); if (!of) continue;
      const value = of.interaction && of.interaction.type !== "patch" ? bench.settings[of.interaction.destination] : null;
      const text = of.control_positions ? `${of.label} · ${of.control_positions[Math.round(Number(value) || 0)]}` : (of.label || "");
      e.replaceChildren(el("span", null, text));
      const control = live && elements.get(of.id);
      if (control && value != null && typeof value !== "object") control.title = `${of.label}: ${fmt(value)}`;
    } else if (node.role === "door") {
      e.classList.toggle("open", Number(bench.settings[node.interaction.destination]) === 0);
    } else if (node.role === "door-handle") {
      e.hidden = Number(bench.settings[node.interaction.destination]) !== 0;
    } else if (node.role === "connector" || node.role === "jack") {
      e.classList.toggle("plugged", bench.cables.some(c => c.from === id || c.to === id));
      e.classList.toggle("patch-pending", bench.pending === id);
      e.classList.toggle("normalled", Boolean(node.closure) && !bench.cables.some(c => c.to === id));
    }
  }
  drawCables();
  const list = $("[data-mp-cables]"); list.replaceChildren();
  for (const c of bench.cables) {
    const li = el("li", null, `${nodes.get(c.from)?.label || c.from} → ${nodes.get(c.to)?.label || c.to}`);
    li.title = `${c.from} → ${c.to}`; list.append(li);
  }
  if (lastInspected) inspect(lastInspected);
}
const centre = node => [(node.box[0] + node.box[2]) / 2, (node.box[1] + node.box[3]) / 2];
function drawCables() {
  for (const view of model.views) for (const svg of document.querySelectorAll(`.mp-view[data-view="${CSS.escape(view.identity)}"] svg`)) {
    svg.replaceChildren();
    for (const c of bench.cables) {
      const a = nodes.get(c.from), b = nodes.get(c.to);
      if (!a || !b) continue;
      if (a.view !== view.identity && b.view !== view.identity) continue;
      if (a.view !== b.view) {
        // the cable leaves this view: it runs from its socket over the case edge it is nearest to
        const here = a.view === view.identity ? a : b, there = here === a ? b : a;
        const [x0, y0] = centre(here), right = x0 > view.width / 2, x1 = right ? view.width + 6 : -6;
        const otherView = model.views.find(v => v.identity === there.view)?.name || "other side";
        const d = `M${x0},${y0} C${x0},${y0 + 60} ${x1},${y0 + 40} ${x1},${y0 - 10}`;
        for (const cls of ["mp-cable", "mp-cable-core"]) {
          const path = document.createElementNS("http://www.w3.org/2000/svg", "path");
          path.setAttribute("d", d); path.setAttribute("class", cls);
          if (cls === "mp-cable-core") path.setAttribute("stroke", c.carries === "ground" ? "#9be27a" : "#ffd24f");
          svg.append(path);
        }
        const tag = document.createElementNS("http://www.w3.org/2000/svg", "text");
        tag.setAttribute("class", "mp-cable-tag"); tag.setAttribute("x", String(right ? view.width - 10 : 10));
        tag.setAttribute("y", String(y0 + 70)); tag.setAttribute("text-anchor", right ? "end" : "start");
        tag.textContent = `${here === a ? "to" : "from"} ${otherView}: ${there.label || there.id.split(".").pop()}`;
        svg.append(tag);
        continue;
      }
      const [x0, y0] = centre(a), [x1, y1] = centre(b);
      // a hanging cable: drops below its lower end by a share of its span
      const sag = 0.18 * Math.hypot(x1 - x0, y1 - y0) + 30, my = Math.max(y0, y1) + sag;
      const d = `M${x0},${y0} C${x0},${my} ${x1},${my} ${x1},${y1}`;
      for (const cls of ["mp-cable", "mp-cable-core"]) {
        const path = document.createElementNS("http://www.w3.org/2000/svg", "path");
        path.setAttribute("d", d); path.setAttribute("class", cls);
        if (cls === "mp-cable-core") path.setAttribute("stroke", c.carries === "ground" ? "#9be27a" : "#ffd24f");
        svg.append(path);
      }
    }
  }
}
let lastInspected = null;
function inspect(id) {
  lastInspected = id;
  const node = nodes.get(id), box = $("[data-mp-inspect]");
  if (!node) return;
  const rows = [["identity", node.id], ["role", node.role]];
  if (node.interaction) rows.push(["interaction", `${node.interaction.type} → ${node.interaction.destination}`]);
  const d = node.interaction?.destination ?? node.destination;
  if (d && d in bench.settings) rows.push(["value", JSON.stringify(bench.settings[d])]);
  for (const k of ["carries", "flow", "connector", "input", "control_step", "control_positions", "kind"]) if (node[k] != null) rows.push([k, JSON.stringify(node[k])]);
  if (node.closure) {
    const from = [...nodes.values()].find(n => n.view === node.view && n.carries === node.closure && n.id.split("/")[0] === node.id.split("/")[0]);
    rows.push(["unplugged", `reads ${from?.label || node.closure}`]);
  }
  const cable = bench.cables.find(c => c.from === id || c.to === id);
  if (cable) rows.push(["cable", `${cable.from} → ${cable.to}`]);
  const dl = el("dl"); rows.forEach(([k, v]) => dl.append(el("dt", null, k), el("dd", null, String(v))));
  box.replaceChildren(el("h2", null, node.label || node.id.split("/").pop()), dl);
}
function status(text) { $("[data-mp-status]").textContent = text; }
// the diagnostic overlay: off until ` (or a click on the bench's title) turns it on; the desktop shell's is the same
function diagnose(text) { $("[data-mp-figures]").textContent = text; }
// every error the page or its workers raise, newest first, kept in the diagnostics (any browser, no developer tools)
const errors = [];
function problem(source, error) {
  const text = String(error?.stack || error?.message || error).split("\n").slice(0, 4).join("\n");
  errors.unshift(`${new Date().toLocaleTimeString()} ${source}: ${text}`); errors.length = Math.min(errors.length, 30);
  const list = $("[data-mp-errors]"); list.replaceChildren(...errors.map(e => Object.assign(document.createElement("li"), {textContent: e})));
  $("[data-mp-errors-box]").hidden = false; $("[data-mp-error-count]").textContent = `(${errors.length})`;
}
addEventListener("error", e => problem("page", e.error || `${e.message} (${e.filename}:${e.lineno})`));
addEventListener("unhandledrejection", e => problem("page", e.reason));
const toggleDiagnostics = () => { const d = $("[data-mp-diagnostics]"); d.hidden = !d.hidden; };
$("[data-mp-title]").addEventListener("click", toggleDiagnostics);
document.addEventListener("keydown", event => { if (event.key === "`") toggleDiagnostics(); });

// ---- the one event host: input mechanics resolve to (interaction, destination)
const root = $("[data-machine-page]");
const target = event => event.target.closest?.("[data-interaction]");
let drag = null;
root.addEventListener("pointerover", event => { const t = target(event) || event.target.closest?.(".mp-node"); if (t?.dataset.identity) inspect(t.dataset.identity); });
root.addEventListener("pointerdown", event => {
  const t = target(event); if (!t || t.dataset.interaction !== "adjust") return;
  if (drag) return;                                  // one drag at a time: its pointer alone moves or ends it
  drag = {id: t.dataset.identity, pointer: event.pointerId, y: event.clientY}; t.setPointerCapture(event.pointerId); event.preventDefault();
});
root.addEventListener("pointermove", event => {
  if (!drag || event.pointerId !== drag.pointer) return;
  const steps = Math.trunc((drag.y - event.clientY) / 6);
  if (steps) { drag.y -= steps * 6; issue(drag.id, "adjust", nodes.get(drag.id).interaction.destination, {delta: steps}); }
});
const release = event => { if (drag && event.pointerId === drag.pointer) { drag = null; zoomOff(); } };
for (const type of ["pointerup", "pointercancel", "lostpointercapture"]) root.addEventListener(type, release);
root.addEventListener("wheel", event => {
  const t = target(event); if (!t || !["adjust", "select"].includes(t.dataset.interaction)) return;
  event.preventDefault();
  issue(t.dataset.identity, t.dataset.interaction, t.dataset.destination, {delta: (event.deltaY < 0 ? 1 : -1) * (event.shiftKey ? 10 : 1)});
}, {passive: false});
// ---- the zoom: while a control is in use (hovered, focused, turned or its pad open), a large live copy of its view
// framed on the control and its label, in the corner away from it. Its picture is the view's photograph (a copy
// blit); the zoom panel's layer is the same projection, painted by present().
const zoom = $("[data-mp-zoom]");
let zoomedId = null, zoomHide = null;
function zoomTo(id) {
  const node = nodes.get(id); if (!node || !node.interaction || node.interaction.type === "show") return;
  clearTimeout(zoomHide); zoomHide = null;
  const view = model.views.find(v => v.identity === node.view);
  // the control and whatever names or shows its state (its label, its switch pointer)
  let [x0, y0, x1, y1] = node.box;
  for (const other of nodes.values()) if (other.of === id && other.view === node.view) {
    x0 = Math.min(x0, other.box[0]); y0 = Math.min(y0, other.box[1]); x1 = Math.max(x1, other.box[2]); y1 = Math.max(y1, other.box[3]);
  }
  zoom.hidden = false;
  zoom.classList.toggle("left", (x0 + x1) / 2 > view.width / 2);
  const W = zoom.clientWidth, H = zoom.clientHeight;
  const rw = Math.max(x1 - x0, 1) * 1.8, rh = Math.max(y1 - y0, 1) * 1.8;   // a margin of the panel around them
  const k = Math.min(W / rw, H / rh), cx = (x0 + x1) / 2, cy = (y0 + y1) / 2;
  for (const frame of zoom.querySelectorAll(".mp-view")) {
    frame.hidden = frame.dataset.view !== view.identity;
    if (frame.hidden) continue;
    Object.assign(frame.style, {width: `${view.width * k}px`, left: `${W / 2 - cx * k}px`, top: `${H / 2 - cy * k}px`});
  }
  zoomedId = id;
}
function zoomOff(wait = 1200) {
  clearTimeout(zoomHide);
  zoomHide = setTimeout(() => { if (!drag && !padFor) { zoom.hidden = true; zoomedId = null; } }, wait);
}
root.addEventListener("pointerover", event => { const t = target(event); if (t) zoomTo(t.dataset.identity); });
root.addEventListener("pointerout", event => { if (target(event)) zoomOff(); });   // the next control's pointerover keeps it
root.addEventListener("focusin", event => { const t = target(event); if (t) zoomTo(t.dataset.identity); });
root.addEventListener("focusout", () => zoomOff());
// ---- the turn pad: a tapped dial gets four buttons over it (fast left,
// left, right, fast right; held, each repeats), where dragging a small dial
// with a finger is unreliable
const pad = el("div", "mp-turn"); pad.hidden = true;
for (const [glyph, delta, label] of [["«", -10, "turn left fast"], ["‹", -1, "turn left"], ["›", 1, "turn right"], ["»", 10, "turn right fast"]]) {
  const b = el("button", null, glyph); b.type = "button"; b.dataset.delta = String(delta); b.setAttribute("aria-label", label);
  pad.append(b);
}
let padFor = null, repeat = null;
const turn = delta => { const t = padFor; if (t) issue(t.dataset.identity, t.dataset.interaction, t.dataset.destination, {delta}); };
const stopRepeat = () => clearTimeout(repeat);
pad.addEventListener("pointerdown", event => {
  const b = event.target.closest("button"); if (!b) return;
  event.preventDefault(); event.stopPropagation();
  try { b.setPointerCapture(event.pointerId); } catch { /* a pointer the browser no longer tracks: no capture, still a press */ }
  const delta = Number(b.dataset.delta); stopRepeat(); turn(delta);
  const again = wait => { repeat = setTimeout(() => { turn(delta); again(90); }, wait); };
  again(400);
});
for (const type of ["pointerup", "pointercancel", "lostpointercapture"]) pad.addEventListener(type, stopRepeat);
pad.addEventListener("click", event => event.stopPropagation());
function showPad(t) {
  zoomTo(t.dataset.identity);
  padFor?.classList.remove("turning");
  padFor = t; t.classList.add("turning"); t.parentElement.append(pad); pad.hidden = false;
  inspect(t.dataset.identity);
  pad.classList.remove("below"); pad.style.marginLeft = "0px";
  pad.style.width = `${4 * parseFloat(t.style.width)}%`; pad.style.height = t.style.height;   // each button the dial's size
  pad.style.left = `${parseFloat(t.style.left) + parseFloat(t.style.width) / 2}%`; pad.style.top = t.style.top;
  // below the dial when above would leave the photograph; never past its sides
  const frame = t.parentElement.getBoundingClientRect();
  if (pad.getBoundingClientRect().top < frame.top) {
    pad.classList.add("below"); pad.style.top = `${parseFloat(t.style.top) + parseFloat(t.style.height)}%`;
  }
  const r = pad.getBoundingClientRect();
  pad.style.marginLeft = `${Math.max(frame.left - r.left, 0) + Math.min(frame.right - r.right, 0)}px`;
}
function hidePad() { padFor?.classList.remove("turning"); padFor = null; pad.hidden = true; stopRepeat(); zoomOff(); }
document.addEventListener("keydown", event => { if (event.key === "Escape") hidePad(); });
root.addEventListener("click", event => {
  const t = target(event);
  if (!t || !["adjust", "select"].includes(t.dataset.interaction)) hidePad();
  if (!t) return;
  const type = t.dataset.interaction, id = t.dataset.identity, destination = t.dataset.destination;
  if (type === "adjust" || type === "select") showPad(t);
  if (type === "show") hidePad();
  if (type === "select") issue(id, type, destination, {cycle: true});
  else if (type === "patch" || type === "show" || type === "door") issue(id, type, destination, {});
  else if (type === "load") pickMedium(id, destination);
});
root.addEventListener("keydown", event => {
  const t = target(event); if (!t) return;
  const type = t.dataset.interaction, delta = {ArrowUp: 1, ArrowRight: 1, ArrowDown: -1, ArrowLeft: -1}[event.key];
  if (delta && (type === "adjust" || type === "select")) { event.preventDefault(); issue(t.dataset.identity, type, t.dataset.destination, {delta: delta * (event.shiftKey ? 10 : 1)}); }
  else if (event.key === "Enter" || event.key === " ") { event.preventDefault(); t.click(); }
});
function pickMedium(id, destination) {
  const input = $("[data-mp-file]"), accepts = nodes.get(id).accepts || ["image"];
  input.accept = accepts.map(kind => `${kind}/*`).join(",");
  input.onchange = () => {
    const file = input.files[0]; if (!file) return;
    page.media.set(destination, file); input.value = "";
    issue(id, "load", destination, {name: file.name, type: file.type, size: file.size});
  };
  input.click();
}
// ---- the page as a runtime sees it (model.runtime: an ES module's attach(page))
const page = {model, bench, nodes, present, status, diagnose, problem, media: new Map(), listeners: []};
present();
if (model.runtime) import(new URL(model.runtime, document.baseURI).href).then(m => m.attach(page)).catch(err => { problem("runtime", err); status(`runtime: ${err.message}`); });
diagnose(`${nodes.size} regions · ${Object.keys(bench.settings).length} settings · ${bench.cables.length} cables`);
"""

__all__ = ["MACHINE_PAGE_SCHEMA", "machine_page_nodes", "project_machine_page"]
