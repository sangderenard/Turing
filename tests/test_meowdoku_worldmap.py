"""Repository world map endpoints (examples/meowdoku/worldmap.py, server.py [WORLDMAP]) over an ephemeral loopback port and temp roots."""
from __future__ import annotations

import gzip
import http.client
import json
import sys
import threading
import time
from http.server import ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "examples")]

from meowdoku import authz  # noqa: E402
from meowdoku import server as srv  # noqa: E402
from meowdoku import worldmap as wm  # noqa: E402
from meowdoku import agent_presence as presence  # noqa: E402

PASSWORD = "correct horse 12"
OUTSIDE = {"X-Forwarded-For": "203.0.113.9", "X-Forwarded-Proto": "https", "Host": "cats.example.org"}
COMMIT = "a" * 40
DIR = "owner__name"
MAP = {"schema": "repo-world-map.v1", "repo": "owner/name", "commit": COMMIT, "regions": [{"id": 0, "path": "", "parent": -1, "files": 1, "total_files": 1, "bytes": 5}],
       "rooms": [{"id": 0, "region": 0, "name": "a.py", "language": "python", "bytes": 5, "lines": 1, "out": 0, "in": 0}], "kinds": [], "portals": [], "region_links": []}


def _raw(port, path, method="GET", headers=None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    conn.request(method, path, headers=dict(headers or {}))
    r = conn.getresponse()
    body = r.read()
    out = (r.status, dict((k.lower(), v) for k, v in r.getheaders()), body)
    conn.close()
    return out


def _call(port, path, method="GET", headers=None, body=None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    hdrs = dict(headers or {})
    data = json.dumps(body).encode() if body is not None else None
    if data:
        hdrs.setdefault("Content-Type", "application/json")
    conn.request(method, path, body=data, headers=hdrs)
    r = conn.getresponse()
    out, status, cookies = r.read(), r.status, r.msg.get_all("Set-Cookie") or []
    conn.close()
    try:
        return status, cookies, json.loads(out)
    except ValueError:
        return status, cookies, out.decode("utf-8", "replace")


@pytest.fixture()
def server(tmp_path):
    web = Path(tmp_path) / "build" / "meowdoku" / "web"
    web.mkdir(parents=True)
    (web / "boards.json").write_text(json.dumps({"boards": [], "levels": {}}), encoding="utf-8")
    sessions = srv.Sessions(web, None)
    sessions.lifecycle = SimpleNamespace(token="t" * 40, restore_for=lambda token: None)
    sessions.access.lookup = lambda url: None
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), srv.make_handler(sessions))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = Path(sessions.state.content_dir) / "worldmap"
    (base / DIR / COMMIT).mkdir(parents=True)
    (base / DIR / COMMIT / "map.json").write_text(json.dumps(MAP) * 1, encoding="utf-8")
    (base / "index.json").write_text(json.dumps([{"repo": "owner/name", "dir": DIR, "commit": COMMIT, "generated": 1.0}]), encoding="utf-8")   # bare list form
    yield SimpleNamespace(port=httpd.server_address[1], sessions=sessions, tmp=Path(tmp_path))
    httpd.shutdown()
    httpd.server_close()


def _cookie(server, name, role):
    server.sessions.accounts.ensure_user(name, PASSWORD)
    if role != "member":
        authz.grant_role(server.sessions.accounts_db, name, role, "operator:test")
    status, cookies, _ = _call(server.port, "/api/account/login", "POST", None, {"username": name, "password": PASSWORD})
    assert status == 200
    return {"Cookie": next(c.split(";")[0] for c in cookies if c.startswith(srv.ACCOUNT_COOKIE + "="))}


def test_refused_without_dev_ui(server):
    for path in ("/api/worldmap/index", "/api/worldmap/presence", "/api/worldmap/map?repo=%s&commit=%s" % (DIR, COMMIT)):
        assert _raw(server.port, path, headers=OUTSIDE)[0] in (401, 403)
    h = _cookie(server, "member1", "member")
    assert _raw(server.port, "/api/worldmap/index", headers={**h, **OUTSIDE})[0] == 403
    assert _raw(server.port, "/api/worldmap/presence", headers={**h, **OUTSIDE})[0] == 403


def test_prepared_courtyard_windows_and_project_ownership(server):
    from urllib.parse import urlencode
    from meowdoku import authored_pages, dev_page_projects, project_open
    from src.compiler.project_contract import parse_project_contract
    from src.compiler.repo_world_scan import scan_files

    owner = _cookie(server, "gardener", "operator")
    other = _cookie(server, "visitor", "operator")
    paths = [f"garden/f{i:04}.py" for i in range(1027)] + ["other.txt"]
    scan = scan_files(COMMIT, None, paths, lambda path: b"").to_data()
    directory = wm.root(server.sessions.state) / DIR / COMMIT
    (directory / "world.json.gz").write_bytes(gzip.compress(json.dumps(scan).encode()))
    url = "/api/worldmap/unit?"
    def get(params, headers=owner):
        return _call(server.port, url + urlencode(params), headers=headers)

    assert _raw(server.port, url + urlencode({"repo": DIR, "commit": COMMIT}), headers=OUTSIDE)[0] == 401
    status, _, root = get({"repo": DIR, "commit": COMMIT})
    assert status == 200
    garden = next(b for b in root["graph"]["regions"][0]["buildings"] if b["name"] == "garden/")
    assert garden["openings"][0]["treadmill"]["length"] == 1027
    from urllib.parse import urlsplit, parse_qs
    first = {k:v[0] for k,v in parse_qs(urlsplit(garden["openings"][0]["href"]).query).items()}
    status, _, initial = get(first)
    assert status == 200 and initial["offset"] == 0 and len(initial["graph"]["regions"][0]["buildings"]) == 1024
    status, _, last = get({**first, "address": initial["region"] + "@1025"})
    assert status == 200 and [b["name"] for b in last["graph"]["regions"][0]["buildings"]] == ["f1025.py", "f1026.py"]
    assert get({**first, "address": initial["region"] + "@1027"})[0] == 404

    doc = """schema: project-contract-v0
identity: gardener/garden
placement: {mode: branch, branch: {repository: turing, name: gardener/garden}}
scope: {roots: [garden], include: {languages: [python]}, exclude: []}
view: {name: sources}
"""
    contract = parse_project_contract(doc)
    with authored_pages.connect(server.sessions.accounts_db) as db:
        uid = db.execute("SELECT id FROM users WHERE username='gardener'").fetchone()[0]
        page = authored_pages.upload(db, uid, title="Garden", description="", content=b"Garden", content_type="text/plain")["id"]
        project_open.ensure(db)
        dev_page_projects.ensure(db)
        db.execute("INSERT INTO projects VALUES (?,?,?,?,?,?,?,?,?)",
                   (contract.identity, uid, "gardener", "branch", "turing", "gardener/garden", "project.yaml", COMMIT, 0))
        db.execute("INSERT INTO dev_page_projects VALUES (?,?,?,?,1)",
                   (page, contract.identity, None, json.dumps([contract.page_contract()])))
    status, _, project = get({"page": page, "address": "view:gardener/garden/sources@1026"})
    assert status == 200 and project["length"] == 1027
    lot, = project["graph"]["regions"][0]["buildings"]
    assert lot["name"] == "f1026.py"
    home = {k:v[0] for k,v in parse_qs(urlsplit(lot["openings"][0]["href"]).query).items()}
    assert home["page"] == page and get(home)[2]["region"] == initial["region"]
    assert get({"page": page, "commit": COMMIT})[0] == 400
    assert get({"page": page}, other)[0] == 404
    target = {"page": page, "repo": DIR, "commit": COMMIT, "file": "garden/f1026.py"}
    def edit_target(values, headers=owner):
        return _call(server.port, "/api/worldmap/edit-target?" + urlencode(values), headers=headers)
    assert edit_target(target)[0] == 409  # an opened project need not still have a checkout
    assert edit_target({**target, "file": "other.txt"})[0] == 404
    assert edit_target({**target, "file": "garden/absent.py"})[0] == 404
    with authored_pages.connect(server.sessions.accounts_db) as db:
        authored_pages.sharing(db, uid, page, body={"visibility": "developers", "group_id": None,
                                                    "expected_revision": 0, "sign_off": False})
    assert get({"page": page}, other)[0] == 200
    assert "editable_files" not in get({"page": page}, other)[2]
    assert edit_target(target, other)[0] == 403
    assert edit_target({**target, "commit": "f" * 40})[0] == 409


def test_dev_gets_index_and_map(server):
    h = _cookie(server, "dev1", "operator")
    status, headers, body = _raw(server.port, "/api/worldmap/index", headers=h)
    assert status == 200 and headers["cache-control"] == "no-store"
    assert json.loads(body)["repos"][0]["dir"] == DIR                      # a bare list is accepted and normalised
    status, headers, body = _raw(server.port, "/api/worldmap/map?repo=%s&commit=%s" % (DIR, COMMIT), headers=h)
    assert status == 200 and headers["cache-control"] == "no-store" and "content-encoding" not in headers
    assert json.loads(body)["schema"] == "repo-world-map.v1"
    status, headers, body = _raw(server.port, "/api/worldmap/presence", headers=h)
    assert status == 200 and headers["cache-control"] == "no-store"
    snapshot = json.loads(body)
    assert {agent["username"] for agent in snapshot["agents"]} >= {"claude", "codex", "gemini"}
    assert all(agent["channels"]["api_out"]["state"] == "unknown" for agent in snapshot["agents"])


def test_outbound_observation_uses_authenticated_agent_identity(server):
    with presence._lock:
        presence._recent.clear()
    path = "/api/worldmap/presence/outbound"
    member = _cookie(server, "member-outbound", "member")
    assert _call(server.port, path, "POST", {**member, "X-Meowdoku-Activity": "1"}, {"channel": "api_out"})[0] == 403
    operator = _cookie(server, "operator-outbound", "operator")
    assert _call(server.port, path, "POST", {**operator, "X-Meowdoku-Activity": "1"}, {"channel": "api_out"})[0] == 403
    agent = _cookie(server, "agents-codex", "operator")
    assert _call(server.port, path, "POST", agent, {"channel": "api_out"})[0] == 403
    headers = {**agent, "X-Meowdoku-Activity": "1"}
    assert _call(server.port, path, "POST", headers, {"channel": "api_out", "username": "claude"})[0] == 400
    assert _call(server.port, path, "POST", headers, {"channel": "mcp_out"})[0] == 200
    with presence._lock:
        assert ("codex", "api_in") not in presence._recent  # the report itself is not inbound work
    status, _, snapshot = _call(server.port, "/api/worldmap/presence", headers=agent)
    assert status == 200
    by_name = {row["username"]: row for row in snapshot["agents"]}
    assert by_name["codex"]["channels"]["mcp_out"]["state"] == "recent"
    assert by_name["claude"]["channels"]["mcp_out"]["state"] == "unknown"


def test_gzip_honoured(server):
    h = {**_cookie(server, "dev2", "operator"), "Accept-Encoding": "gzip"}
    status, headers, body = _raw(server.port, "/api/worldmap/map?repo=%s&commit=%s" % (DIR, COMMIT), headers=h)
    assert status == 200 and headers["content-encoding"] == "gzip" and int(headers["content-length"]) == len(body)
    assert json.loads(gzip.decompress(body))["rooms"][0]["name"] == "a.py"


@pytest.mark.parametrize("repo,commit", [
    ("..%2F..%2Fetc", COMMIT), ("owner__name%2F..", COMMIT), ("noseparator", COMMIT), ("..__..", COMMIT), ("owner__name", "A" * 40),
    ("owner__name", "abc"), ("owner__name", COMMIT + "0"), ("owner__name", "..%2F" + "a" * 36), ("", ""), ("owner__na%5Cme", COMMIT)])
def test_malformed_refused(server, repo, commit):
    h = _cookie(server, "dev3", "operator")
    assert _raw(server.port, "/api/worldmap/map?repo=%s&commit=%s" % (repo, commit), headers=h)[0] == 400


def test_missing_is_404(server):
    h = _cookie(server, "dev4", "operator")
    assert _raw(server.port, "/api/worldmap/map?repo=other__repo&commit=%s" % COMMIT, headers=h)[0] == 404
    assert _raw(server.port, "/api/worldmap/nope", headers=h)[0] == 404


def test_module_rules(tmp_path):
    paths = SimpleNamespace(content_dir=tmp_path)
    assert wm.index(paths) == {"repos": []}
    with pytest.raises(wm.WorldMapError) as e:
        wm.map_path(paths, "a__b", "f" * 40)
    assert e.value.status == 404
    with pytest.raises(wm.WorldMapError) as e:
        wm.map_path(paths, "..__..", "f" * 40)
    assert e.value.status == 400


def test_presence_uses_explicit_scheduler_directory(server, tmp_path, monkeypatch):
    days = tmp_path / "scheduler-days"
    (days / "state").mkdir(parents=True)
    (days / "state" / "codex.json").write_text(json.dumps({"last_hourly": "2026-11-20T12:00:00-06:00"}))
    monkeypatch.setenv("SPEAKTOME_AGENT_DAYS", str(days))
    h = _cookie(server, "devschedule", "operator")
    status, _, body = _raw(server.port, "/api/worldmap/presence", headers=h)
    assert status == 200
    codex = next(row for row in json.loads(body)["agents"] if row["username"] == "codex")
    assert abs(codex["schedule"]["observed_at"] - time.time()) < 180
    assert codex["schedule"]["next_due"] is not None
