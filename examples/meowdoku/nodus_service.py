"""Web view and authorized actions for a running Nodus canvas host.

The host (nodus/tools/run_canvas.py, run by deploy/apache_supervisor.py as an instance of kind "nodus") keeps a READ-ONLY console on
loopback: ``HELLO nodus-console/1 <token>`` -> ``OK console <name> read-only``; then the verbs DIGEST, GRAPH, TOOLS, ACTIVITY and META, each answered
``JSON <verb> <n>`` + n bytes of UTF-8 JSON.  A host that predates a verb answers ``REFUSED read-only``: that is NotSupported (HTTP 501).

Where the console is found: the supervisor's own records.  ``service_instances`` (accounts.db) gives state and ``console_port``; the per-run
token file is ``apache_supervisor.console_secret_path(paths, name)`` (imported, not re-derived).  The token is read, used for one HELLO and
dropped: it is never logged, returned, or placed in an exception message. Authorized canvas UI actions use console protocol 2.
An optional loopback Nodus UI server mirrors the same host for full or region PNG views.

``as_generic_graph`` is a SECOND PRODUCER of the generic identity graph (a list of nodes, each with ``identity``, ``kind``, ``name`` and
``dependencies: [{"relationship", "target"}]``), the same shape the AbstractUI world model and its other producers emit (the class-mode and
file-mode producers, abstract_ui_div_map.py world_div_map_graph, abstract_ui_filesystem.py, repo_world_scan.py).  It carries structure only:
nothing about pixels or layout.
"""
from __future__ import annotations

import hashlib
import http.client
import importlib.util
import json
import socket
import sqlite3
import threading
import time
from urllib.parse import quote, urlencode
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROTOCOL = "nodus-console/1"
HOST = "127.0.0.1"
TIMEOUT = 3.0
MAX_REPLY = 32 * 1024 * 1024
NOTE_MAX = 500
VERBS = ("DIGEST", "GRAPH", "TOOLS", "ACTIVITY", "META")


class NodusError(Exception):
    """A service failure with the HTTP status it maps to; the message never contains the token."""

    def __init__(self, message: str, status: int = 500):
        super().__init__(message)
        self.message, self.status = message, status


class NotSupported(NodusError):
    def __init__(self, what: str = "this verb"):
        super().__init__(f"not supported by this host ({what})", 501)


def ui_frame(port: int, region: dict | None = None) -> bytes:
    """Proxy the existing Nodus UI server's frame from loopback, with a size bound."""
    path = "/frame" + ("?" + urlencode(region) if region else "")
    conn = http.client.HTTPConnection("127.0.0.1", int(port), timeout=5)
    try:
        conn.request("GET", path)
        reply = conn.getresponse()
        body = reply.read(16 * 1024 * 1024 + 1)
        if reply.status == 400:
            raise NodusError("invalid UI region", 400)
        if reply.status != 200:
            raise NodusError("the Nodus UI feed is unavailable", 503)
        if len(body) > 16 * 1024 * 1024 or not body.startswith(b"\x89PNG\r\n\x1a\n"):
            raise NodusError("the Nodus UI feed returned an invalid frame", 502)
        return body
    except (OSError, http.client.HTTPException):
        raise NodusError("the Nodus UI feed is unavailable", 503) from None
    finally:
        conn.close()


# The port of the graph page's own row (--serve-graph in deploy/instances.json; Apache sends the page there itself).
GRAPH_PAGE_PORT = 47650
GRAPH_PAGE_INSTANCE = "nodus-messenger"          # the instance that serves it, and looks at the linked ones


def edge_samples(port: int, columns: str = "256", have: str = "") -> tuple[int, bytes, str]:
    """What the cables of the graph on the page carry right now: status, JSON, version (204: nothing newer; 202: starting).

    Asking makes the graph copy packets, which slows it, and shows what they say. The row that answers takes no request a
    front passed on, so this address, behind its sign-in, is the only way to it from outside.
    """
    if not (columns.isdecimal() and 16 <= int(columns) <= 512) or not (have.isdecimal() or not have) or len(have) > 20:
        raise NodusError("16 to 512 columns, and a version", 400)
    conn = http.client.HTTPConnection("127.0.0.1", int(port), timeout=5)
    try:
        conn.request("GET", "/graph-data?" + urlencode({"columns": columns, "have": have}))
        reply = conn.getresponse()
        body = reply.read(64 * 1024 * 1024 + 1)
        if reply.status not in (200, 202, 204) or len(body) > 64 * 1024 * 1024:
            raise NodusError("the graph gives no packets", 503)
        return reply.status, body, reply.getheader("X-Graph-Version") or ""
    except (OSError, http.client.HTTPException):
        raise NodusError("the graph page's instance is not running", 503) from None
    finally:
        conn.close()


def ui_feeds(instance: str, enabled: bool) -> list[dict]:
    if not enabled:
        return []
    base = "/api/nodus/frame?instance=" + quote(instance, safe="")
    return [{"id": "canvas", "name": "Canvas UI", "full": base,
             "region": base + "&x={x}&y={y}&width={width}&height={height}"}]


# ---- console client -------------------------------------------------------------------------------------------------------------
class ConsoleClient:
    """One connection to a host console.  ``with ConsoleClient(host, port, token, timeout) as c: c.json_verb("DIGEST")``."""

    def __init__(self, host: str, port: int, token: str, timeout: float = TIMEOUT, *, actions: bool = False):
        self._host, self._port, self._timeout = host, int(port), float(timeout)
        self._token = str(token)
        self._actions = actions
        self._sock = None
        self._file = None
        self.name = None

    def __repr__(self) -> str:
        return f"ConsoleClient({self._host}:{self._port})"

    def __enter__(self):
        self.open()
        return self

    def __exit__(self, *exc):
        self.close()

    def open(self) -> None:
        try:
            self._sock = socket.create_connection((self._host, self._port), timeout=self._timeout)
            self._sock.settimeout(self._timeout)
            self._file = self._sock.makefile("rb")
            protocol = "nodus-console/2" if self._actions else PROTOCOL
            self._sock.sendall(f"HELLO {protocol} {self._token}\n".encode("utf-8"))
            line = self._line()
        except (OSError, EOFError):
            self.close()
            raise NodusError("the console is unreachable", 503) from None
        if not line.startswith("OK console"):
            self.close()
            raise NodusError("the console refused the connection", 503)
        parts = line.split(" ", 3)
        self.name = parts[2] if len(parts) > 2 else None
        self._token = ""

    def action(self, body: dict, reply_most: int = 4096) -> dict:
        if not self._actions:
            raise NodusError("this console connection is read-only", 403)
        payload = json.dumps(body, separators=(",", ":"), allow_nan=False).encode("utf-8")
        if len(payload) > 4096:
            raise NodusError("canvas action is too large", 400)
        try:
            self._sock.sendall(b"ACTION %d\n" % len(payload) + payload)
            line = self._line()
            if line.startswith("REFUSED"):
                if line == "REFUSED action outcome uncertain":
                    raise NodusError("canvas action outcome uncertain; inspect the graph before retrying", 503)
                raise NotSupported("canvas actions")
            parts = line.split(" ")
            if len(parts) != 3 or parts[:2] != ["JSON", "ACTION"]:
                raise NodusError("the console sent an unexpected action reply", 502)
            size = int(parts[2])
            if not 0 <= size <= reply_most:
                raise NodusError("the console action reply is too large", 502)
            result = json.loads(self._file.read(size))
            if not isinstance(result, dict):
                raise ValueError("action reply must be an object")
            return result
        except (OSError, EOFError):
            raise NodusError("the console is unreachable", 503) from None
        except (ValueError, UnicodeError):
            raise NodusError("the console sent an unexpected action reply", 502) from None

    def close(self) -> None:
        for item in (self._file, self._sock):
            try:
                if item is not None:
                    item.close()
            except OSError:
                pass
        self._file = self._sock = None

    def _line(self) -> str:
        raw = self._file.readline(65536)
        if not raw.endswith(b"\n"):
            raise EOFError("console closed")
        return raw[:-1].decode("utf-8", "replace").rstrip("\r")

    def json_verb(self, verb: str):
        if verb not in VERBS:
            raise ValueError("unknown verb")
        try:
            self._sock.sendall(verb.encode("ascii") + b"\n")
            line = self._line()
            if line.startswith("REFUSED"):
                raise NotSupported(verb.lower())
            parts = line.split(" ")
            if len(parts) != 3 or parts[0] != "JSON" or parts[1] != verb.lower() and parts[1] != verb:
                raise NodusError("the console sent an unexpected reply", 502)
            size = int(parts[2])
            if not 0 <= size <= MAX_REPLY:
                raise NodusError("the console reply is too large", 502)
            data = self._file.read(size)
            if len(data) != size:
                raise EOFError("short reply")
            return json.loads(data.decode("utf-8"))
        except (OSError, EOFError):
            raise NodusError("the console is unreachable", 503) from None
        except ValueError:
            raise NodusError("the console sent an unexpected reply", 502) from None


# ---- locating the running instance -----------------------------------------------------------------------------------------------
_SUPERVISOR = None


def _supervisor():
    """deploy/apache_supervisor.py imported by path (its own helpers, not copies)."""
    global _SUPERVISOR
    if _SUPERVISOR is None:
        spec = importlib.util.spec_from_file_location("meowdoku_deploy_apache_supervisor", HERE / "deploy" / "apache_supervisor.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _SUPERVISOR = module
    return _SUPERVISOR


def _rows(db):
    """The nodus rows of service_instances (SELECT only); a database without the table has none."""
    old = getattr(db, "row_factory", None)
    db.row_factory = sqlite3.Row
    try:
        return [dict(r) for r in db.execute("SELECT name, kind, state, console_port FROM service_instances WHERE kind = 'nodus' ORDER BY name")]
    except sqlite3.Error:
        return []
    finally:
        db.row_factory = old


def instances(db, paths) -> list:
    """[{"name", "state", "console": bool}] for the nodus instances; the token and its path are never included."""
    out = []
    for row in _rows(db):
        out.append({"name": row["name"], "state": row["state"], "console": _console_ready(row, paths)})
    return out


def _console_ready(row, paths) -> bool:
    return row["state"] == "running" and bool(row["console_port"]) and _supervisor().console_secret_path(paths, row["name"]).is_file()


def locate(db, paths, name=None) -> dict:
    """{"name", "host", "port", "token_path"} of the running nodus instance's console, from the supervisor's records."""
    rows = _rows(db)
    if name is None:
        ready = [r for r in rows if _console_ready(r, paths)]
        if len(ready) != 1:
            raise NodusError("name the instance" if ready else "no nodus instance with a console is running", 400 if ready else 503)
        row = ready[0]
    else:
        row = next((r for r in rows if r["name"] == name), None)
        if row is None:
            raise NodusError("no such nodus instance", 404)
        if not _console_ready(row, paths):
            raise NodusError("that instance has no console available", 503)
    return {"name": row["name"], "host": HOST, "port": int(row["console_port"]),
            "token_path": _supervisor().console_secret_path(paths, row["name"])}


def _read_token(path) -> str:
    try:
        return Path(path).read_text(encoding="utf-8").strip()
    except OSError:
        raise NodusError("that instance has no console available", 503) from None


# ---- cache and the four verbs ----------------------------------------------------------------------------------------------------
class Cache:
    """Short per-process cache: digest and activity 1 s per instance; graph and tools 5 s per (instance, revision)."""

    def __init__(self, clock=time.monotonic):
        self._clock, self._lock, self._items = clock, threading.Lock(), {}

    def get(self, key, ttl, fetch):
        with self._lock:
            hit = self._items.get(key)
            if hit is not None and self._clock() - hit[0] < ttl:
                return hit[1]
        value = fetch()
        with self._lock:
            self._items[key] = (self._clock(), value)
            if len(self._items) > 256:
                for k in sorted(self._items, key=lambda k: self._items[k][0])[:128]:
                    del self._items[k]
        return value

    def invalidate_instance(self, name: str) -> None:
        with self._lock:
            for key in [key for key in self._items if len(key) > 1 and key[1] == name]:
                del self._items[key]


CACHE = Cache()


def _fetch(db, paths, name, verb, timeout):
    where = locate(db, paths, name)
    with ConsoleClient(where["host"], where["port"], _read_token(where["token_path"]), timeout) as client:
        return where["name"], client.json_verb(verb)


def _result(name, payload):
    return {**payload, "instance": name} if isinstance(payload, dict) else {"value": payload, "instance": name}


def digest(db, paths, name=None, *, cache=CACHE, timeout=TIMEOUT) -> dict:
    where = locate(db, paths, name)
    key = ("digest", where["name"])
    inst, payload = cache.get(key, 1.0, lambda: _fetch(db, paths, where["name"], "DIGEST", timeout))
    return _result(inst, payload)


def _by_revision(verb, db, paths, name, cache, timeout):
    head = digest(db, paths, name, cache=cache, timeout=timeout)
    inst = head["instance"]
    key = (verb, inst, head.get("revision"))
    got, payload = cache.get(key, 5.0, lambda: _fetch(db, paths, inst, verb, timeout))
    return _result(got, payload)


def graph(db, paths, name=None, *, cache=CACHE, timeout=TIMEOUT) -> dict:
    return _by_revision("GRAPH", db, paths, name, cache, timeout)


def tools(db, paths, name=None, *, cache=CACHE, timeout=TIMEOUT) -> dict:
    return _by_revision("TOOLS", db, paths, name, cache, timeout)


def activity(db, paths, name=None, *, cache=CACHE, timeout=TIMEOUT) -> dict:
    where = locate(db, paths, name)
    inst, payload = cache.get(("activity", where["name"]), 1.0, lambda: _fetch(db, paths, where["name"], "ACTIVITY", timeout))
    return _result(inst, payload)


_JS_SAFE = (1 << 53) - 1


def _wide_ids_as_strings(value):
    """JSON numbers above 2^53 lose digits in a browser: those integers (uint64 ropes and sequences) travel as decimal strings, as does every rope_id."""
    if isinstance(value, dict):
        return {k: str(v) if k == "rope_id" and isinstance(v, int) else _wide_ids_as_strings(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_wide_ids_as_strings(v) for v in value]
    if isinstance(value, int) and not isinstance(value, bool) and abs(value) > _JS_SAFE:
        return str(value)
    return value


def meta(db, paths, name=None, *, cache=CACHE, timeout=TIMEOUT) -> dict:
    """META: every meta group with its members' latest records by name, and every registered link's report. Changes every tick, so 1 s per instance like activity."""
    where = locate(db, paths, name)
    inst, payload = cache.get(("meta", where["name"]), 1.0, lambda: _fetch(db, paths, where["name"], "META", timeout))
    return _result(inst, _wide_ids_as_strings(payload))


def ui_action(db, paths, name, body: dict, *, cache=CACHE, timeout=TIMEOUT) -> dict:
    try:
        size = len(json.dumps(body, allow_nan=False).encode("utf-8")) if isinstance(body, dict) else 0
    except (TypeError, ValueError):
        size = 0
    if not size or size > 4096:
        raise NodusError("canvas action must be a bounded object", 400)
    where = locate(db, paths, name)
    with ConsoleClient(where["host"], where["port"], _read_token(where["token_path"]),
                       timeout, actions=True) as client:
        result = client.action(body)
    if "error" in result:
        raise NodusError(result["error"], 409 if result["error"] == "canvas revision changed" else 400)
    cache.invalidate_instance(where["name"])
    return _result(where["name"], result)


def graph_policy(db, paths, order, *, timeout=TIMEOUT) -> dict:
    """One order about how the instance of the graph page, or one linked to it, fuses and encapsidates itself.

    The words of an order are in Nodus's include/instance_policy.h; none names a file or a program. The answer comes at
    once: for a linked instance it is the order's number, and a later order asks how that stands. Nothing waits.
    """
    if not isinstance(order, str) or not 1 <= len(order.encode("utf-8")) <= 3000 or any(ord(c) < 32 and c != "\n" for c in order):
        raise NodusError("an order is 1 to 3000 bytes of plain lines", 400)
    where = locate(db, paths, GRAPH_PAGE_INSTANCE)
    with ConsoleClient(where["host"], where["port"], _read_token(where["token_path"]), timeout, actions=True) as client:
        result = client.action({"op": "instance_policy", "order": order}, reply_most=2 * 1024 * 1024)
    if "error" in result:
        raise NodusError(str(result["error"]), 400)
    return {"done": result.get("handled") is True, "said": str(result.get("said") or "")}


# ---- the generic identity graph ---------------------------------------------------------------------------------------------------
_SCALAR = (str, int, float, bool)


def _scalars(item, skip=()):
    return {k: v for k, v in item.items() if k not in skip and isinstance(v, _SCALAR)} if isinstance(item, dict) else {}


def _idx(item, position):
    value = item.get("index") if isinstance(item, dict) else None
    return value if isinstance(value, int) and not isinstance(value, bool) else position


def as_generic_graph(graph_json, instance, ui_feeds=()) -> list:
    """The GRAPH reply as a list of identity-graph nodes (second producer of the generic graph; see the module docstring).

    Kinds: canvas, module, row, contact, edge, contract-port.  Identities are ``nodus:<instance>/<canvas>`` plus ``/m<i>``, ``/m<i>/r<j>``,
    ``/m<i>/c<j>``, ``/e<i>``, ``/cp<i>`` from the host's own indices, so they are stable while the structure is.  Relationships reuse the
    world model's ``contained-by`` (every non-canvas node has exactly one); an edge adds ``from-contact`` and ``to-contact``; a contract
    port adds ``bound-to`` its edge when it names one that exists.
    """
    g = graph_json if isinstance(graph_json, dict) else {}
    canvas = str(g.get("canvas") or instance)
    root = f"nodus:{instance}/{canvas}"
    nodes = [{"identity": root, "kind": "canvas", "name": canvas, "dependencies": [],
              "attributes": {"instance": str(instance), **({"revision": g["revision"]} if isinstance(g.get("revision"), _SCALAR) else {})}}]
    have = {root}

    def add(identity, kind, name, deps, attributes=None):
        if identity in have:
            return
        have.add(identity)
        node = {"identity": identity, "kind": kind, "name": str(name), "dependencies": deps}
        if attributes:
            node["attributes"] = attributes
        nodes.append(node)

    def contained(target):
        return [{"relationship": "contained-by", "target": target}]

    if ui_feeds:
        wall = f"{root}/console-wall"
        add(wall, "console-wall", "Inner console wall", contained(root))
        for feed in ui_feeds:
            add(f"{wall}/{feed['id']}", "console", feed["name"], contained(wall),
                {"full": feed["full"], "region": feed["region"]})

    contact_id = {}
    module_by_stable = {}       # graph-definition v1 names a connector by the module's persistent id ...
    contact_by_ordinal = {}     # ... its direction and its ordinal; the host adds each contact's flat index
    for mpos, module in enumerate(g.get("modules") or []):
        if not isinstance(module, dict):
            continue
        mi = _idx(module, mpos)
        mid = f"{root}/m{mi}"
        if isinstance(module.get("stable_id"), int) and module["stable_id"] > 0:
            module_by_stable[module["stable_id"]] = mi
        add(mid, "module", module.get("label") or module.get("name") or f"module {mi}", contained(root),
            _scalars(module, ("index", "name")))
        for rpos, row in enumerate(module.get("rows") or []):
            ri = _idx(row, rpos)
            add(f"{mid}/r{ri}", "row", (row.get("tool") if isinstance(row, dict) else None) or f"row {ri}", contained(mid),
                _scalars(row, ("index",)))
        for cpos, contact in enumerate(module.get("contacts") or []):
            ci = _idx(contact, cpos)
            cid = f"{mid}/c{ci}"
            name = (contact.get("name") if isinstance(contact, dict) else contact) or f"contact {ci}"
            add(cid, "contact", name, contained(mid), _scalars(contact, ("index", "name")))
            contact_id[(mi, ci)] = cid
            if isinstance(contact, dict) and isinstance(contact.get("ordinal"), int) and contact.get("direction") in ("input", "output"):
                contact_by_ordinal[(mi, contact["direction"], contact["ordinal"])] = ci
    modules_present = {k[0] for k in contact_id} | {_idx(m, p) for p, m in enumerate(g.get("modules") or []) if isinstance(m, dict)}

    def end(spec):
        """The contact node an edge end names; a contact the module did not list is declared here under its module."""
        spec = spec if isinstance(spec, dict) else {}
        # The three shapes the host really sends (nodus_graph/console_views.py): native indices when the canvas has
        # no strict definition; a graph-definition v1 connector (persistent module id, direction, ordinal); and the
        # plain {module, contact} pair.
        if isinstance(spec.get("module_index"), int):
            mi, ci = spec["module_index"], spec.get("contact_index")
        elif isinstance(spec.get("module_id"), int):
            mi = module_by_stable.get(spec["module_id"])
            ci = contact_by_ordinal.get((mi, spec.get("direction"), spec.get("ordinal")))
        else:
            mi, ci = spec.get("module"), spec.get("contact")
        if not isinstance(mi, int) or not isinstance(ci, int):
            return None
        if (mi, ci) not in contact_id:
            if mi not in modules_present:
                return None
            cid = f"{root}/m{mi}/c{ci}"
            add(cid, "contact", f"contact {ci}", contained(f"{root}/m{mi}"))
            contact_id[(mi, ci)] = cid
        return contact_id[(mi, ci)]

    edge_id = {}
    for epos, edge in enumerate(g.get("edges") or []):
        if not isinstance(edge, dict):
            continue
        ei = _idx(edge, epos)
        eid = f"{root}/e{ei}"
        deps = contained(root)
        for relationship, keys in (("from-contact", ("source", "from")), ("to-contact", ("target", "to"))):
            target = end(next((edge[key] for key in keys if key in edge), None))
            if target is not None:
                deps.append({"relationship": relationship, "target": target})
        add(eid, "edge", f"edge {ei}", deps, _scalars(edge, ("index",)))
        edge_id[ei] = eid

    for ppos, port in enumerate(g.get("contract_ports") or []):
        if not isinstance(port, dict):
            continue
        pi = ppos
        deps = contained(root)
        if port.get("edge") in edge_id:
            deps.append({"relationship": "bound-to", "target": edge_id[port["edge"]]})
        add(f"{root}/cp{pi}", "contract-port", port.get("prefix") or f"contract port {pi}", deps, _scalars(port, ("prefix",)))
    return nodes


def as_living_map(graph_json, instance, ui_feeds=()) -> dict:
    """The GRAPH reply as the EXISTING ``abstract-ui-div-map-v0`` object the Living Data endpoints accept (/api/living-data/{query,sessions}).

    Same form the Karate Club test builds for an arbitrary graph (tests/test_living_data_cursor.py karate_map): the canvas is the map's own
    identity, every other node is a flat entry of ``regions`` (identity, kind, name), and each relationship is a ``tracks`` record
    ``{source, target, relationship}``.  Targets the LAYOUT layer (the default): it reads regions plus tracks, which is what a graph with no
    world.objects and no physical positions is; the world layer would read object records and implies bodies this canvas does not have.
    Identities are exactly those ``as_generic_graph`` produces (this function derives from its output): canvas, module, row, contract-port.
    Edges and contacts are not nodes here; an edge becomes a walkable ``feeds`` track from the module at its ``from`` end to the module at
    its ``to`` end (a walker standing on the target sees it as an ``incoming feeds`` exit, so direction is the edge's own).  Relationships:
    ``contained-by`` (module/row/port -> its parent, as in the generic graph; the reverse is how a walker goes down), ``feeds``,
    and ``bound-on`` (contract port -> each module at an end of the edge it is bound to).
    """
    nodes = as_generic_graph(graph_json, instance, ui_feeds)
    by_id = {n["identity"]: n for n in nodes}
    root = next(n["identity"] for n in nodes if n["kind"] == "canvas")

    def parent(identity):
        return next((d["target"] for d in by_id[identity]["dependencies"] if d["relationship"] == "contained-by"), None)

    def ends(edge_id):
        """(from module, to module) of a generic-graph edge node, through its contacts' contained-by."""
        found = {d["relationship"]: parent(d["target"]) for d in by_id[edge_id]["dependencies"] if d["relationship"] != "contained-by"}
        return found.get("from-contact"), found.get("to-contact")

    regions, tracks = [], []

    def track(source, target, relationship):
        tracks.append({"source": source, "target": target, "relationship": relationship})

    for n in nodes:
        if n["kind"] not in ("module", "row", "contract-port", "console-wall", "console"):
            continue
        name = n["name"]
        if n["kind"] == "row":
            index = n["identity"].rsplit("/r", 1)[1]
            name = f"row {index}: {name}" if name != f"row {index}" else name
        region = {"identity": n["identity"], "kind": n["kind"], "name": name, "buildings": []}
        if n["kind"] == "console":
            region["view"] = n.get("attributes", {})
        regions.append(region)
        track(n["identity"], parent(n["identity"]), "contained-by")
    for n in nodes:
        if n["kind"] == "edge":
            source, target = ends(n["identity"])
            if source and target:
                track(source, target, "feeds")
        elif n["kind"] == "contract-port":
            for d in n["dependencies"]:
                if d["relationship"] == "bound-to" and by_id[d["target"]]["kind"] == "edge":
                    for module in ends(d["target"]):
                        if module:
                            track(n["identity"], module, "bound-on")
    canvas = by_id[root]
    return {"schema": "abstract-ui-div-map-v0", "identity": root, "kind": "canvas", "name": canvas["name"],
            "regions": regions, "tracks": tracks}


# ---- sharing --------------------------------------------------------------------------------------------------------------------
def summary_line(d) -> str:
    d = d if isinstance(d, dict) else {}
    sha = str(d.get("sha256") or "")[:12] or "none"
    return (f"nodus {d.get('instance')} rev {d.get('revision')} sha {sha} modules {d.get('modules')} rows {d.get('rows')} "
            f"edges {d.get('edges')} tick {d.get('tick')} rate {d.get('rate')}")


def share(db, paths, accounts_db, me: int, instance, to, note, *, cache=CACHE, timeout=TIMEOUT) -> dict:
    """ONE note to a mutual contact through messaging.send (its rules and limits apply): the digest summary line plus the note."""
    from meowdoku import messaging
    if not isinstance(note, str) or len(note) > NOTE_MAX or "\x00" in note:
        raise NodusError(f"note must be text of at most {NOTE_MAX} characters", 400)
    if not isinstance(to, str) or not to.strip():
        raise NodusError("name the contact", 400)
    d = digest(db, paths, instance, cache=cache, timeout=timeout)
    ref = f"nodus:{d['instance']}@{d.get('revision')}:{str(d.get('sha256') or 'none')[:12]}"
    text = note.strip()
    body = (text + "\n\n" if text else "") + summary_line(d)
    conn = messaging.connect(accounts_db)
    try:
        # The handle form the shared messenger API requires of every client: a sender-bound handle for the existing
        # relationship plus an idempotency key, so a retried share is the same message, never a second one.
        picker = messaging.conversations(conn, me)
        handle = next((contact.get("conversation_handle") for contact in picker["contacts"]
                       if contact.get("username") == to.strip()), None)
        if handle is None:
            raise messaging.MessagingError("you cannot message this user", 403)
        key = hashlib.sha256("".join(("nodus-share", str(me), to.strip(), ref, text)).encode()).hexdigest()
        sent = messaging.send(conn, me, None, body, subject={"kind": "topic", "ref": ref}, msg_type="note",
                              conversation_handle=handle, idempotency_key=key)
    except messaging.MessagingError as error:
        raise NodusError(error.message, error.status) from None
    finally:
        conn.close()
    return {"ok": True, "id": sent["id"], "subject": {"kind": "topic", "ref": ref}}
