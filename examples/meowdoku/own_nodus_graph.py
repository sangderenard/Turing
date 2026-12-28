"""Latest topology published by each signed-in account, for its own graph view."""

import http.client
from html import escape
import json
import math
import re
import sqlite3
import time
from contextlib import closing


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
        rows = db.execute("SELECT instance, label, published>=? FROM graph_instances "
                          "WHERE owner=? AND seen>=? ORDER BY seen DESC, instance", (cutoff, owner, cutoff))
        return [{"instance": key, "label": label, "ready": bool(ready), "view": f"{VIEW}?instance={key}"}
                for key, label, ready in rows]


def _int(value, minimum=0, maximum=(1 << 53) - 1):
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError("Invalid graph index or counter")
    return value


def _number(value):
    if type(value) not in (int, float) or not 0 <= value <= 1e20 or not math.isfinite(value):
        raise ValueError("Invalid graph measurement")
    return value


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


def viewer(port, instance=None, registrations=()):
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
    feed = FEED if instance is None else f"{FEED}/{instance_id(instance)}"
    page, replaced = re.subn(rb"const LIVE='api/graph', SHELL='[0-9a-f]+';",
                             b"const LIVE='" + feed.encode() + b"';", page)
    start = page.find(b"\nconst REAL={on:false")
    end = page.rfind(b"</script>")
    if replaced != 1 or not 0 <= start < end:
        raise ValueError("Graph viewer template is incompatible")
    page = page[:start].replace(b"title:'All live feeds'", b"title:reading.label || 'My graph'") + page[end:]
    if registrations:
        choices = ['<option value="">Default</option>']
        for entry in registrations:
            key = instance_id(entry["instance"])
            label = escape(entry["label"])
            selected = " selected" if key == instance else ""
            choices.append(f'<option value="{key}"{selected}>{label}</option>')
        menu = (f'<form action="{VIEW}" method="get"><label>Instance '
                f'<select name="instance">{"".join(choices)}</select></label> '
                '<button type="submit">Open</button></form>').encode()
        bar = b'<div id="bar">'
        page = page.replace(bar, bar + menu, 1)
    return page
