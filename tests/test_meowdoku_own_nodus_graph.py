import sqlite3
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from meowdoku_dispatch_probe import DispatchProbe, server  # noqa: E402
from meowdoku import own_nodus_graph as own  # noqa: E402


def snapshot(name):
    return {"id": name, "label": name, "ticks": 12, "run": 0.2, "wires": [],
            "canvases": [{"id": 0, "tables": [{"name": "Worker", "runs": 3}]}],
            "peers": [{"name": "House", "material": "shared material"}], "kits": [{"name": "remote kit"}]}


def test_signed_in_publisher_gets_only_its_own_snapshot(monkeypatch):
    monkeypatch.setattr(server.authz_mod, "capabilities", lambda principal, policy: frozenset({"view_site"}))
    with DispatchProbe(role="member", username="graph-owner") as probe:
        other = probe.sessions.accounts.signup("other-owner", "fixture-password")
        cookie = server.ACCOUNT_COOKIE + "=" + probe.sessions.accounts.create_session(other["id"])
        other_headers = {"Cookie": cookie}

        assert probe.request("GET", own.FEED, signed_in=False).status in (401, 403)
        assert probe.request("POST", own.FEED, snapshot("anonymous"), signed_in=False).status in (401, 403)
        assert probe.request("POST", own.FEED, snapshot("cross-site"), headers={"Sec-Fetch-Site": "cross-site"}).status == 403
        assert probe.request("POST", own.FEED, snapshot("rack")).json() == {"view": own.VIEW}
        assert probe.request("POST", own.FEED, snapshot("too fast")).status == 429
        assert probe.request("GET", own.FEED + "?owner=graph-owner", signed_in=False,
                             headers=other_headers).status == 202
        assert probe.request("POST", own.FEED, snapshot("other"), signed_in=False, headers=other_headers).status == 202
        assert probe.request("GET", own.FEED, signed_in=False, headers=other_headers).json()["label"] == "other"
        response = probe.request("GET", own.FEED)
        assert response.status == 200 and response.json()["label"] == "rack"
        assert not {"peers", "kits", "copies", "material"} & response.json().keys()
        assert b"shared material" not in response.body
        assert probe.request("GET", "/api/nodus/graph").status == 403
        assert probe.request("GET", "/api/nodus/edge-samples").status == 403
        assert probe.request("POST", own.FEED + "/contract", {}).status == 404
        with sqlite3.connect(probe.sessions.state.sql_dir / "own_nodus_graph.sqlite") as db:
            db.execute("UPDATE graphs SET seen=0 WHERE owner=?", (str(probe.user_id),))
        assert probe.request("GET", own.FEED).status == 202


def test_read_only_view_uses_the_owner_endpoint(monkeypatch):
    class Reply:
        status = 200

        def read(self, _):
            return (b'<!doctype html><div id="bar"></div><script>' b"const LIVE='api/graph', SHELL='abc';"
                    b"let core = true;\nconst REAL={on:false};fetch('/api/nodus/edge-samples');</script>")

    class Connection:
        def __init__(self, address, port, timeout):
            assert address == "127.0.0.1"

        def request(self, method, path):
            assert (method, path) == ("GET", "/graph")

        def getresponse(self):
            return Reply()

        def close(self):
            pass

    with DispatchProbe(role="member", username="graph-viewer") as probe:
        assert probe.request("GET", own.VIEW, signed_in=False).status in (401, 403)
        with monkeypatch.context() as patch:
            patch.setattr(own, "http", SimpleNamespace(client=SimpleNamespace(
                HTTPConnection=Connection, HTTPException=Exception)))
            response = probe.request("GET", own.VIEW)
        assert response.status == 200
        assert b"const LIVE='/api/nodus/own-graph';" in response.body
        assert b"let core = true;" in response.body
        assert b"edge-samples" not in response.body
        instance = "e" * 32
        assert probe.request("POST", own.REGISTER, {"instance": instance, "label": "Walker <proof>"}).status == 201
        with monkeypatch.context() as patch:
            patch.setattr(own, "http", SimpleNamespace(client=SimpleNamespace(
                HTTPConnection=Connection, HTTPException=Exception)))
            view = probe.request("GET", own.VIEW)
        assert f"const LIVE='{own.FEED}/{instance}';".encode() in view.body
        assert b"Walker &lt;proof&gt;" in view.body
        assert b"Walker <proof>" not in view.body


def test_topology_cannot_refer_to_submitted_peers():
    body = snapshot("local")
    body["wires"] = [[0, 0, 1, 0, 3, 1]]
    with pytest.raises(ValueError):
        own._graph(body)


def test_native_empty_child_canvases_are_preserved():
    body = snapshot("local")
    body["canvases"][0]["tables"][0]["kids"] = [1]
    body["canvases"].append({"id": 1, "tables": []})
    assert own._graph(body)["canvases"][1] == {"id": 1, "tables": [], "edges": []}


def test_authenticated_registration_is_per_instance_and_account(monkeypatch):
    monkeypatch.setattr(server.authz_mod, "capabilities", lambda principal, policy: frozenset({"view_site"}))
    with DispatchProbe(role="member", username="registered-owner") as probe:
        other = probe.sessions.accounts.signup("other-registrar", "fixture-password")
        cookie = server.ACCOUNT_COOKIE + "=" + probe.sessions.accounts.create_session(other["id"])
        other_headers = {"Cookie": cookie}
        walker = "a" * 32
        camera = "b" * 32
        def registration(identifier, label):
            return {"instance": identifier, "label": label}
        def feed(identifier):
            return f"{own.FEED}/{identifier}"

        assert probe.request("POST", own.REGISTER, registration(walker, "Walker"), signed_in=False).status in (401, 403)
        assert probe.request("POST", own.REGISTER, registration(walker, "Walker"),
                             headers={"Sec-Fetch-Site": "cross-site"}).status == 403
        assert probe.request("POST", own.REGISTER, registration(walker, "Walker")).status == 201
        assert probe.request("POST", own.REGISTER, registration(walker, "Walker")).status == 201
        assert probe.request("POST", own.REGISTER, registration(walker, "Different")).status == 400
        assert probe.request("POST", own.REGISTER, registration(camera, "Camera")).status == 201
        assert probe.request("GET", feed(walker)).status == 202
        assert probe.request("POST", feed(walker), snapshot("first")).status == 202
        assert probe.request("POST", feed(camera), snapshot("second")).status == 202
        assert probe.request("POST", feed(walker), snapshot("too fast")).status == 429
        assert probe.request("GET", feed(walker)).json()["label"] == "Walker"
        assert probe.request("GET", feed(camera)).json()["label"] == "Camera"
        assert probe.request("GET", own.FEED).status == 202
        entries = probe.request("GET", own.INSTANCES).json()["instances"]
        assert {entry["instance"] for entry in entries} == {walker, camera}
        assert all(entry["ready"] for entry in entries)
        assert probe.request("GET", feed(walker), signed_in=False, headers=other_headers).status == 404
        assert probe.request("POST", feed(walker), snapshot("other"), signed_in=False, headers=other_headers).status == 404
        assert probe.request("GET", own.VIEW + f"?instance={walker}", signed_in=False, headers=other_headers).status == 404
        assert probe.request("GET", own.INSTANCES, signed_in=False, headers=other_headers).json() == {"instances": []}
        assert probe.request("POST", own.REGISTER, registration(walker, "Other"), signed_in=False,
                             headers=other_headers).status == 201
        assert probe.request("POST", feed(walker), snapshot("other"), signed_in=False, headers=other_headers).status == 202
        assert probe.request("GET", feed(walker)).json()["id"] == "first"
        with sqlite3.connect(probe.sessions.state.sql_dir / "own_nodus_graph.sqlite") as db:
            db.execute("UPDATE graph_instances SET seen=0 WHERE owner=? AND instance=?", (str(probe.user_id), walker))
        assert probe.request("GET", feed(walker)).status == 404
        assert probe.request("GET", feed(camera)).status == 200


def test_graph_publisher_session_bearer_requires_https_and_overrides_cookies():
    with DispatchProbe(role="member", username="graph-publisher") as probe:
        token = probe.sessions.accounts.create_session(probe.user_id)
        body = {"instance": "c" * 32, "label": "CLI encoder"}
        headers = {"Authorization": "Bearer " + token}
        assert probe.request("POST", own.REGISTER, body, headers=headers, signed_in=False).status in (401, 403)
        assert probe.request("POST", own.REGISTER, body, headers={"Authorization": "Bearer invalid"},
                             https=True).status in (401, 403)
        registered = probe.request("POST", own.REGISTER, body, headers=headers, signed_in=False, https=True)
        assert registered.status == 201
        feed = registered.json()["feed"]
        assert probe.request("POST", feed, snapshot("encoder"), headers=headers, signed_in=False, https=True).status == 202
        assert probe.request("GET", feed).json()["label"] == "CLI encoder"


def test_registering_again_keeps_only_fresh_readings(tmp_path, monkeypatch):
    clock = [1000.]
    monkeypatch.setattr(own.time, "time", lambda: clock[0])
    db = tmp_path / "registrations.db"
    instance = "d" * 32
    own.register(db, "owner", instance, "Live")
    assert own.publish_instance(db, "owner", instance, snapshot("local"))
    clock[0] += own.LIVE_SECONDS - 1.
    own.register(db, "owner", instance, "Live")
    clock[0] += 2.
    assert own.reading(db, "owner", instance) is None
    assert not own.instances(db, "owner")[0]["ready"]
    assert own.publish_instance(db, "owner", instance, snapshot("local"))


def test_owned_graph_retains_local_clone_shell_without_process_details():
    body = snapshot("local")
    body["copies"] = [{"name": "Layout check", "stage": 5, "rows": 12, "done": 12, "built": 9,
                       "child": 1, "pid": 654, "said": "private command line"}]
    projected = own._graph(body)
    assert projected["copies"] == [{"name": "Layout check", "stage": 5, "rows": 12, "done": 12,
                                    "built": 9, "child": 1}]
    assert own._graph(projected) == projected
    assert "peers" not in projected


def test_graph_controls_require_meowdoku_admin_role(monkeypatch):
    def capabilities(principal, _policy):
        return (frozenset({"view_site", "nodus_edit", "account_manage"}) if principal.role == "admin"
                else frozenset({"view_site", "nodus_edit"}))

    monkeypatch.setattr(server.authz_mod, "capabilities", capabilities)
    monkeypatch.setattr(server.nodus_mod, "ui_action", lambda *_args: {"accepted": True})
    command = {"instance": "layout-test", "action": {"type": "key"}}
    with DispatchProbe(role="member", username="graph-editor") as probe:
        assert probe.request("POST", "/api/nodus/action", command).status == 403
    with DispatchProbe(role="admin", username="graph-admin") as probe:
        assert probe.request("POST", "/api/nodus/action", command).json() == {"accepted": True}
