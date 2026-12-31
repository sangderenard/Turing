"""Latest topology published by each signed-in account, for its own graph view."""

import http.client
from html import escape
import json
import math
import re
import sqlite3
import time
from collections import Counter
from contextlib import closing
from pathlib import Path


FEED = "/api/nodus/own-graph"
VIEW = FEED + "/view"
REGISTER = FEED + "/register"
INSTANCES = FEED + "/instances"
MAX_BYTES = 1024 * 1024
MAX_TABLES = 1800
MAX_INSTANCES = 16
LIVE_SECONDS = 120
MIN_INTERVAL = 1.0
_REGISTRATIONS = """CREATE TABLE IF NOT EXISTS graph_instances (
    owner TEXT NOT NULL, instance TEXT NOT NULL, label TEXT NOT NULL,
    seen REAL NOT NULL, published REAL, snapshot TEXT,
    PRIMARY KEY (owner, instance)
)"""


class RegistrationMissing(ValueError):
    """The registration is expired or belongs to another account."""


class RegistrationLimit(ValueError):
    """The account already has the maximum number of active registrations."""


def instance_id(value):
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{32}", value) is None:
        raise ValueError("Invalid registered instance ID")
    return value


def register(path, owner, instance, label):
    instance = instance_id(instance)
    label = _label(label).strip()
    if not label:
        raise ValueError("An instance label is required")
    now = time.time()
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        db.execute(_REGISTRATIONS)
        db.execute("DELETE FROM graph_instances WHERE seen < ?", (now - LIVE_SECONDS,))
        existing = db.execute("SELECT label FROM graph_instances WHERE owner=? AND instance=?",
                              (owner, instance)).fetchone()
        if existing is not None:
            if existing[0] != label:
                raise ValueError("Registration ID already has a different label")
            db.execute("UPDATE graph_instances SET seen=? WHERE owner=? AND instance=?", (now, owner, instance))
            return
        count, = db.execute("SELECT COUNT(*) FROM graph_instances WHERE owner=?", (owner,)).fetchone()
        if count >= MAX_INSTANCES:
            raise RegistrationLimit
        db.execute("INSERT INTO graph_instances (owner, instance, label, seen) VALUES (?, ?, ?, ?)",
                   (owner, instance, label, now))


def instances(path, owner):
    if not path.is_file():
        return []
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
        if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='graph_instances'").fetchone():
            return []
        cutoff = time.time() - LIVE_SECONDS
        rows = db.execute("SELECT instance, label, published>=?, snapshot FROM graph_instances "
                          "WHERE owner=? AND seen>=? ORDER BY seen DESC, instance", (cutoff, owner, cutoff))
        registrations = []
        for key, label, ready, snapshot in rows:
            entry = {"instance": key, "label": label, "ready": bool(ready), "view": f"{VIEW}?instance={key}"}
            if ready and snapshot:
                reading = json.loads(snapshot)
                play = reading.get("play")
                if play:
                    entry["play"] = play
                    if play["shaders"]:
                        entry["graph"] = reading["id"]
                    if play["text"]:
                        entry["join"] = f"{FEED}/play/{key}"
            registrations.append(entry)
        return registrations


def _int(value, minimum=0, maximum=(1 << 53) - 1):
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError("Invalid graph index or counter")
    return value


def _number(value):
    if type(value) not in (int, float) or not 0 <= value <= 1e20 or not math.isfinite(value):
        raise ValueError("Invalid graph measurement")
    return value


def _prediction(body, canvases, wires):
    required = {"sample", "learned", "edges"}
    if not isinstance(body, dict) or not required <= body.keys() or body.keys() - required - {"wires"}:
        raise ValueError("Invalid prediction reading")
    learned = []
    for node in _list(body["learned"], MAX_TABLES):
        if not isinstance(node, list) or len(node) != 2:
            raise ValueError("Invalid learned node address")
        canvas = _int(node[0], 0, len(canvases) - 1)
        learned.append((canvas, _int(node[1], 0, len(canvases[canvas]["tables"]) - 1)))
    known = set(learned)
    if len(known) != len(learned) or not known:
        raise ValueError("Missing or duplicate learned nodes")
    losses = {}
    for item in _list(body["edges"], 16000):
        if not isinstance(item, list) or len(item) != 3:
            raise ValueError("Invalid prediction edge reading")
        canvas = _int(item[0], 0, len(canvases) - 1)
        edges = canvases[canvas]["edges"]
        index = _int(item[1], 0, len(edges) - 1)
        begin, end, *_ = edges[index]
        if (canvas, begin) not in known or (canvas, end) not in known or (canvas, index) in losses:
            raise ValueError("Prediction loss does not identify a unique learned edge")
        losses[canvas, index] = _number(item[2])
    reading = {"sample": _int(body["sample"]), "learned": [list(node) for node in learned],
               "edges": [[canvas, edge, loss] for (canvas, edge), loss in losses.items()]}
    if "wires" in body:
        wire_by_index = {wire[7]: wire for wire in wires}
        wire_losses = {}
        for item in _list(body["wires"], len(wires)):
            if not isinstance(item, list) or len(item) != 2:
                raise ValueError("Invalid prediction wire reading")
            index = _int(item[0])
            wire = wire_by_index.get(index)
            if wire is None or index in wire_losses:
                raise ValueError("Prediction loss does not identify a unique wire")
            a, begin, b, end, *_ = wire
            if (a, begin) not in known or (b, end) not in known:
                raise ValueError("Prediction wire must connect two learned nodes")
            wire_losses[index] = _number(item[1])
        reading["wires"] = [[index, loss] for index, loss in wire_losses.items()]
    return reading


def _label(value):
    if not isinstance(value, str) or len(value) > 512 or any(ord(c) < 32 for c in value):
        raise ValueError("Invalid graph label")
    return value


def _list(value, limit):
    if not isinstance(value, list) or len(value) > limit:
        raise ValueError("Invalid graph list")
    return value


def _meter(value):
    if value is None:
        return None
    fields = _list(value, 32)
    if len(fields) < 20:
        raise ValueError("Incomplete path measurements")
    return [_number(field) for field in fields]


def _graph(body):
    """Project a native reading onto its local topology and numeric measurements."""
    canvases = _list(body.get("canvases"), MAX_TABLES)
    if not canvases or any(not isinstance(c, dict) or _int(c.get("id")) != i for i, c in enumerate(canvases)):
        raise ValueError("Expected the local graph and its root canvas")
    counts = [len(_list(c.get("tables"), MAX_TABLES)) for c in canvases]
    if sum(counts) > MAX_TABLES or not counts[0]:
        raise ValueError("Too many or missing graph tables")
    owned = [False] * len(canvases)
    owned[0] = True
    result = []
    for i, canvas in enumerate(canvases):
        tables = []
        for table in canvas["tables"]:
            if not isinstance(table, dict):
                raise ValueError("Invalid graph table")
            kids = [_int(k, i + 1, len(canvases) - 1) for k in _list(table.get("kids", []), len(canvases))]
            for child in kids:
                if owned[child]:
                    raise ValueError("Canvas has two parents")
                owned[child] = True
            tables.append({"name": _label(table.get("name")), "mode": _int(table.get("mode", -1), -1, 3),
                           "runs": _int(table.get("runs", 0)), "s": _number(table.get("s", 0)),
                           "o": _number(table.get("o", 0)), "measured": table.get("measured") is not False,
                           "rows": [_label(row) for row in _list(table.get("rows", []), 512)], "kids": kids})
            if "capsule" in table:
                capsule = table["capsule"]
                if capsule not in ("dormant", "waking", "running", "failed"):
                    raise ValueError("Invalid console table state")
                tables[-1]["capsule"] = capsule
            for marker in ("supercanvasMember", "paused", "python", "pythonCallout", "gpuWork"):
                if marker in table:
                    if type(table[marker]) is not bool:
                        if marker == "supercanvasMember":
                            raise ValueError("Invalid supercanvas membership")
                        raise ValueError("Invalid runtime marker")
                    if table[marker]:
                        tables[-1][marker] = True
        edges = []
        for edge in _list(canvas.get("edges", []), 16000):
            a, b, ac, bc, *measures = _list(edge, 5)
            edges.append([_int(a, 0, len(tables) - 1), _int(b, 0, len(tables) - 1), _int(ac), _int(bc),
                          _meter(measures[0]) if measures else None])
        result.append({"id": i, "tables": tables, "edges": edges})
    if not all(owned):
        raise ValueError("Graph contains a detached canvas")
    wires = []
    for wire in _list(body.get("wires", []), 16000):
        a, am, b, bm, ac, bc, *rest = _list(wire, 9)
        a, b = _int(a, 0, len(result) - 1), _int(b, 0, len(result) - 1)
        meter, index, plugged = (rest + [None, len(wires), 1][len(rest):])
        wires.append([a, _int(am, 0, counts[a] - 1), b, _int(bm, 0, counts[b] - 1), _int(ac), _int(bc),
                      _meter(meter), _int(index), _int(plugged, 0, 1)])
    graph = {"id": _label(body.get("id", "my-graph")), "label": _label(body.get("label", "My graph")),
             "ticks": _int(body.get("ticks", 0)), "run": _number(body.get("run", 0)), "status": "complete",
             "canvases": result, "wires": wires}
    if "prediction" in body:
        graph["prediction"] = _prediction(body["prediction"], result, wires)
    if "play" in body:
        play = body["play"]
        modes = ("shaders", "text")
        if (not isinstance(play, dict) or set(play) - {*modes, "open_slots", "public_slots", "reserved_slots"} or
                any(type(play.get(mode)) is not bool for mode in modes)):
            raise ValueError("Expected shader and text play capabilities")
        if any(play[mode] for mode in modes):
            graph["play"] = {mode: play[mode] for mode in modes}
            for name in ("open_slots", "public_slots", "reserved_slots"):
                if name not in play:
                    continue
                slots = _int(play[name], 0, 4096)
                graph["play"][name] = slots
    links = _list(body.get("connections", []), counts[0])
    if links:
        graph["connections"] = []
        for link in links:
            if not isinstance(link, dict):
                raise ValueError("Invalid graph connection")
            connection = instance_id(link.get("connection"))
            counters = _list(link.get("counts"), 9)
            if len(counters) != 9:
                raise ValueError("Incomplete graph connection counters")
            graph["connections"].append({"connection": connection, "role": _int(link.get("role"), 1, 2),
                                         "table": _int(link.get("table"), 0, counts[0] - 1),
                                         "counts": [_number(n) for n in counters]})
    copies = _list(body.get("copies", []), MAX_TABLES)
    if copies:
        graph["copies"] = []
        for copy in copies:
            if not isinstance(copy, dict):
                raise ValueError("Invalid clone shell")
            graph["copies"].append({"name": _label(copy.get("name")),
                                    "stage": _int(copy.get("stage", 0), 0, 7),
                                    "rows": _int(copy.get("rows", 0)), "done": _int(copy.get("done", 0)),
                                    "built": _int(copy.get("built", 0)), "child": _int(copy.get("child", 0), 0, 1)})
    return graph


def publish(path, owner, body):
    data = json.dumps(_graph(body), ensure_ascii=True, separators=(",", ":"), allow_nan=False)
    if len(data) > MAX_BYTES:
        raise ValueError("Graph exceeds the snapshot limit")
    now = time.time()
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        db.execute("CREATE TABLE IF NOT EXISTS graphs (owner TEXT PRIMARY KEY, seen REAL, snapshot TEXT)")
        row = db.execute("SELECT seen FROM graphs WHERE owner=?", (owner,)).fetchone()
        if row is not None and now - row[0] < MIN_INTERVAL:
            return False
        db.execute("DELETE FROM graphs WHERE seen < ?", (now - LIVE_SECONDS,))
        db.execute("INSERT OR REPLACE INTO graphs VALUES (?, ?, ?)", (owner, now, data))
    return True


def publish_instance(path, owner, instance, body):
    snapshot = _graph(body)
    now = time.time()
    if not path.is_file():
        raise RegistrationMissing
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        db.execute(_REGISTRATIONS)
        record = db.execute("SELECT label, published FROM graph_instances WHERE owner=? AND instance=? AND seen>=?",
                            (owner, instance, now - LIVE_SECONDS)).fetchone()
        if record is None:
            raise RegistrationMissing
        label, last = record
        if last is not None and now - last < MIN_INTERVAL:
            return False
        snapshot["label"] = label
        data = json.dumps(snapshot, ensure_ascii=True, separators=(",", ":"), allow_nan=False)
        if len(data) > MAX_BYTES:
            raise ValueError("Graph exceeds the snapshot limit")
        db.execute("UPDATE graph_instances SET seen=?, published=?, snapshot=? WHERE owner=? AND instance=?",
                   (now, now, data, owner, instance))
    return True


def reading(path, owner, instance=None):
    if not path.is_file():
        if instance is not None:
            raise RegistrationMissing
        return None
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
        table = "graphs" if instance is None else "graph_instances"
        if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)).fetchone():
            row = None
        elif instance is None:
            row = db.execute("SELECT snapshot FROM graphs WHERE owner=? AND seen >= ?",
                             (owner, time.time() - LIVE_SECONDS)).fetchone()
        else:
            cutoff = time.time() - LIVE_SECONDS
            row = db.execute("SELECT CASE WHEN published>=? THEN snapshot END FROM graph_instances "
                             "WHERE owner=? AND instance=? AND seen>=?", (cutoff, owner, instance, cutoff)).fetchone()
    if row is None and instance is not None:
        raise RegistrationMissing
    return json.loads(row[0]) if row is not None and row[0] is not None else None


_PLAY_CONTROLS = b"""
<div id="registered-play" hidden></div>
<section id="registered-player" hidden>
  <button type="button">Close player</button>
  <iframe title="Marble Studio player" allow="fullscreen" style="width:100%;height:75vh;border:0"></iframe>
</section>
<script>
{
  const menu=document.getElementById('registered-play'), player=document.getElementById('registered-player');
  const frame=player.querySelector('iframe');
  player.querySelector('button').onclick=()=>{frame.removeAttribute('src');player.hidden=true;};
  function open(url){frame.src=url;player.hidden=false;player.scrollIntoView({block:'start'});}
  function button(label,action){
    const control=document.createElement('button');
    control.type='button';control.textContent=label;control.onclick=action;return control;
  }
  const json=async url=>{
    const response=await fetch(url,{cache:'no-store',signal:AbortSignal.timeout(2500)});
    if(!response.ok)throw Error('Play offer unavailable');
    return response.json();
  };
  let prior='';
  async function refresh(){
    try{
      const [{instances},gateway]=await Promise.all([
        json('/api/nodus/own-graph/instances'),
        json('/marble-studio/api/play').catch(()=>null)
      ]);
      const active=instances.filter(entry=>entry.ready&&entry.play);
      const key=JSON.stringify([active,gateway]);
      if(key===prior)return;
      prior=key;menu.replaceChildren();
      for(const entry of active){
        const line=document.createElement('div');
        const count=entry.play.public_slots;
        line.textContent=entry.label+(Number.isInteger(count)?' - '+count+' open '+(count===1?'spot':'spots'):'')+' ';
        const matches=gateway?.graph===entry.graph&&((entry.play.text&&gateway.text)||(entry.play.shaders&&gateway.shaders));
        if(matches&&(gateway.public_rejoin===true||(count>0&&gateway.public_slots>0))){
          line.append(button(gateway.public_rejoin===true?'Rejoin':'Join',()=>open('/marble-studio/#join='+encodeURIComponent(entry.graph))));
        }
        if(matches&&(gateway.reserved_rejoin===true||(entry.play.reserved_slots>0&&gateway.reserved_slots>0))){
          line.append(button(gateway.reserved_rejoin===true?'Rejoin reserved seat':'Join reserved seat',()=>open('/marble-studio/#reserve='+encodeURIComponent(entry.graph))));
        }
        if(!Number.isInteger(count)&&entry.join===('/api/nodus/own-graph/play/'+entry.instance)){
          line.append(button('Play text',()=>open(entry.join)));
        }
        menu.append(line);
      }
      menu.hidden=!active.length;
    }catch(_){prior='';menu.replaceChildren();menu.hidden=true;}
    finally{setTimeout(refresh,3000);}
  }
  refresh();
}
</script>
"""


def viewer(port, instance=None, registrations=(), launch_profiles=(), *, meowdoku_fallback=False):
    """Reuse the native viewer's static shell with its input bound to the owner feed."""
    conn = http.client.HTTPConnection("127.0.0.1", int(port), timeout=3)
    try:
        conn.request("GET", "/graph")
        response = conn.getresponse()
        page = response.read(MAX_BYTES + 1)
        if response.status != 200 or len(page) > MAX_BYTES:
            raise ValueError("Graph viewer is unavailable")
    except http.client.HTTPException as error:
        raise ValueError("Graph viewer is unavailable") from error
    finally:
        conn.close()
    if instance is not None:
        feed = f"{FEED}/{instance_id(instance)}"
    else:
        feed = "/marble-studio/api/graph" if meowdoku_fallback else FEED
    page, replaced = re.subn(rb"const LIVE='api/graph', SHELL='[0-9a-f]+';",
                             b"const LIVE='" + feed.encode() + b"';", page)
    start = page.find(b"\nconst REAL={on:false")
    end = page.rfind(b"</script>")
    if replaced != 1 or not 0 <= start < end:
        raise ValueError("Graph viewer template is incompatible")
    title = b"title:reading.label || 'Meowdoku'" if meowdoku_fallback else b"title:reading.label || 'My graph'"
    page = page[:start].replace(b"title:'All live feeds'", title) + page[end:]
    menu = b""
    if registrations:
        choices = ['<option value="">Default</option>']
        labels = Counter(entry["label"] for entry in registrations)
        for entry in registrations:
            key = instance_id(entry["instance"])
            label = entry["label"]
            if labels[label] > 1:
                label += f" ({key[:8]})"
            play = entry.get("play", {})
            if "open_slots" in play:
                number = play["open_slots"]
                label += f" · {number} open player {'slot' if number == 1 else 'slots'}"
            if play.get("text"):
                label += " · text"
            selected = " selected" if key == instance else ""
            choices.append(f'<option value="{key}"{selected}>{escape(label)}</option>')
        menu = (f'<form action="{VIEW}" method="get"><label>Instance '
                f'<select name="instance">{"".join(choices)}</select></label> '
                f'<button type="submit">Open graph</button></form>').encode()
    if launch_profiles:
        profiles = "".join(
            f'<option value="{escape(profile["instance"], quote=True)}">{escape(profile["label"])}</option>'
            for profile in launch_profiles
        )
        menu += (f'<form id="play-new"><label>Private instance <select name="instance">{profiles}</select></label> '
                 f'<button type="submit">New</button> <output role="status"></output></form>'
                 f'<script>document.getElementById("play-new").onsubmit=async function(event){{'
                 f'event.preventDefault();const button=this.querySelector("button"),output=this.querySelector("output");'
                 f'button.disabled=true;try{{const response=await fetch("{FEED}/play/new",{{method:"POST",'
                 f'headers:{{"Content-Type":"application/json"}},body:JSON.stringify({{instance:this.elements.instance.value}})}});'
                 f'const result=await response.json();if(!response.ok)throw Error(result.error);'
                 f'output.textContent="Launch requested. Refresh the graph after the instance registers.";'
                 f'}}catch(error){{output.textContent=error.message;button.disabled=false;}}}};</script>').encode()
    bar = b'<div id="bar">'
    page = page.replace(bar, _PLAY_CONTROLS + bar + menu, 1)
    overlay = Path(__file__).with_name("web").joinpath("nodus-prediction-view.js").read_bytes()
    return page.replace(b"</body>", b"<script>" + overlay + b"</script></body>", 1)
