import io
import json
import sqlite3
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from meowdoku_dispatch_probe import DispatchProbe, server  # noqa: E402
from meowdoku import own_nodus_graph as own  # noqa: E402
from meowdoku import own_nodus_play as play  # noqa: E402
from meowdoku.own_nodus_publish import Publisher  # noqa: E402


def snapshot(name):
    return {"id": name, "label": name, "ticks": 12, "run": 0.2, "wires": [],
            "canvases": [{"id": 0, "tables": [{"name": "Worker", "runs": 3}]}],
            "peers": [{"name": "House", "material": "shared material"}], "kits": [{"name": "remote kit"}]}


def test_local_graph_retains_connected_endpoints():
    data = snapshot("rack")
    endpoint = {"connection": "12" * 16, "role": 2, "table": 0, "counts": [0] * 9}
    data["connections"] = [{**endpoint, "address": "private"}]
    assert own._graph(data)["connections"] == [endpoint]
    data["connections"][0]["table"] = 1
    with pytest.raises(ValueError, match="Invalid graph index"):
        own._graph(data)


def test_account_graph_keeps_native_console_state(tmp_path, monkeypatch):
    monkeypatch.setattr(own, "MIN_INTERVAL", 0)
    path = tmp_path / "graphs.sqlite"
    instance = "43" * 16
    own.register(path, "owner", instance, "MapState")
    data = snapshot("rack")
    table = data["canvases"][0]["tables"][0]
    for state in ("dormant", "waking", "running", "failed"):
        table["capsule"] = state
        data["ticks"] += 1
        assert own.publish_instance(path, "owner", instance, data)
        assert own.reading(path, "owner", instance)["canvases"][0]["tables"][0]["capsule"] == state
    table["capsule"] = "starting"
    with pytest.raises(ValueError, match="Invalid console table state"):
        own._graph(data)


@pytest.mark.parametrize("marker", ["paused", "python", "pythonCallout", "gpuWork"])
def test_runtime_marker_survives_both_publication_passes(marker):
    data = snapshot("probe")
    table = data["canvases"][0]["tables"][0]
    table[marker] = True
    actual = own._graph(own._graph(data))["canvases"][0]["tables"][0]
    assert actual[marker] is True
    assert "supercanvasMember" not in actual
    table[marker] = 1
    with pytest.raises(ValueError, match="Invalid runtime marker"):
        own._graph(data)


def test_supercanvas_layout_survives_publication_without_renaming_ordinary_holders(tmp_path):
    data = snapshot("stack")
    data["canvases"][0]["tables"] = [
        {"name": "Instance 1", "rows": ["nodus.canvas_row"], "kids": [1], "supercanvasMember": True},
        {"name": "Instance 2", "rows": ["nodus.canvas_row"], "kids": [2]},
    ]
    for i in (1, 2):
        data["canvases"].append({"id": i, "tables": [{"name": "ROOT", "rows": [], "kids": []}]})
    database = tmp_path / "instances.sqlite"
    instance = "74" * 16
    own.register(database, "owner", instance, "Stack")
    assert own.publish_instance(database, "owner", instance, own._graph(data))
    published = own.reading(database, "owner", instance)
    marked, ordinary = published["canvases"][0]["tables"]
    assert marked["supercanvasMember"] is True and marked["kids"] == [1]
    assert "supercanvasMember" not in ordinary and ordinary["kids"] == [2]
    data["canvases"][0]["tables"][0]["supercanvasMember"] = "true"
    with pytest.raises(ValueError, match="Invalid supercanvas membership"):
        own._graph(data)


def test_registered_graph_advertises_only_its_available_play_modes(tmp_path):
    path = tmp_path / "graphs.sqlite"
    instance = "43" * 16
    own.register(path, "owner", instance, "Live game")
    assert "play" not in own.instances(path, "owner")[0]
    snapshot_with_text = snapshot("live")
    snapshot_with_text["play"] = {"shaders": False, "text": True}
    assert own.publish_instance(path, "owner", instance, snapshot_with_text)
    assert own.instances(path, "owner")[0]["play"] == {"shaders": False, "text": True}
    assert own.instances(path, "other") == []
    snapshot_with_text["play"]["url"] = "http://127.0.0.1/"
    with pytest.raises(ValueError, match="play capabilities"):
        own._graph(snapshot_with_text)
    snapshot_with_text["play"] = {"shaders": True, "text": False, "open_slots": 0}
    assert own._graph(snapshot_with_text)["play"]["open_slots"] == 0


def test_publisher_only_passes_native_player_slots_for_its_graph(tmp_path, monkeypatch):
    credential = tmp_path / "session"
    credential.write_text("test-session", encoding="utf-8")
    publisher = Publisher("https://studio.example", credential, "Test graph", play_port=8767)
    offer = {"shaders": True, "text": False, "open_slots": 2, "graph": "other"}
    published = []

    def open_local(url, timeout):
        return io.BytesIO(json.dumps(offer if url.endswith("/play") else snapshot("selected")).encode())

    monkeypatch.setattr(publisher, "_opener", SimpleNamespace(open=open_local))
    monkeypatch.setattr(publisher, "_post", lambda _path, body, _expected: published.append(body))
    publisher.publish(47650)
    assert published[-1]["play"] == {"shaders": False, "text": False}
    offer["graph"] = "selected"
    publisher.publish(47650)
    assert published[-1]["play"] == {"shaders": True, "text": False, "open_slots": 2}


def test_text_join_is_bound_to_the_selected_instance_and_claimed_once(tmp_path):
    database = tmp_path / "graphs.sqlite"
    targets = ["31" * 16, "32" * 16]
    for target in targets:
        own.register(database, "owner", target, "True Blank")
        assert own.publish_instance(database, "owner", target, {
            **snapshot("blank"), "play": {"text": True, "shaders": False},
        })
    ticket = play.submit(database, "owner", targets[0], "look")
    assert play.claim(database, "owner", targets[1]) is None
    assert play.claim(database, "owner", targets[0]) == {"ticket": ticket, "command": "look"}
    assert play.claim(database, "owner", targets[0]) is None
    with pytest.raises(play.PlayError, match="in progress"):
        play.submit(database, "owner", targets[0], "look")
    with pytest.raises(play.PlayError, match="no longer assigned"):
        play.finish(database, "owner", targets[1], ticket, {"text": "Reply from another instance"})
    play.finish(database, "owner", targets[0], ticket, {"text": "Native reply"})
    play.finish(database, "owner", targets[0], ticket, {"text": "Native reply"})
    assert play.status(database, "owner", targets[0], ticket) == {"state": "done", "text": "Native reply"}
    with pytest.raises(play.PlayError, match="not found"):
        play.status(database, "other", targets[0], ticket)


def test_play_page_stays_on_meowdoku_with_an_old_shader_offer(tmp_path):
    target = "31" * 16
    state = {"label": "True Blank", "play": {"text": True, "shaders": True, "open_slots": 0},
             "play_page": "https://studio.example/marble-studio/"}
    assert b"Join live player" not in play.page(target, state)
    assert b"Command" in play.page(target, state)
    state["play"] = {"text": False, "shaders": True, "open_slots": 1}
    body = play.page(target, state)
    assert b"studio.example" not in body
    assert b"<form>" not in body
    database = tmp_path / "graphs.sqlite"
    own.register(database, "owner", target, "True Blank")
    assert own.publish_instance(database, "owner", target, {**snapshot("True Blank"), **state})
    entry = own.instances(database, "owner")[0]
    assert "join" not in entry
    assert entry["graph"] == own.reading(database, "owner", target)["id"]
    assert entry["play"]["open_slots"] == 1
    assert "play_page" not in own.reading(database, "owner", target)


def test_join_page_relays_only_to_its_authenticated_publisher(monkeypatch):
    monkeypatch.setattr(server.authz_mod, "capabilities", lambda principal, policy: frozenset({"view_site"}))
    with DispatchProbe(role="member", username="player-owner") as probe:
        instance = "ab" * 16
        base = f"{play.PATH}/{instance}"
        token = probe.sessions.accounts.create_session(probe.user_id)
        host = {"Authorization": "Bearer " + token}
        assert probe.request("POST", own.REGISTER, {"instance": instance, "label": "True Blank"},
                             headers=host, https=True).status == 201
        assert probe.request("POST", f"{own.FEED}/{instance}",
                             {**snapshot("blank"), "play": {"text": True, "shaders": False}},
                             headers=host, https=True).status == 202
        assert probe.request("GET", base).status == 200
        assert probe.request("GET", base, signed_in=False).status in (401, 403)
        turn = probe.request("POST", base + "/turns", {"command": "look"})
        assert turn.status == 202
        ticket = turn.json()["ticket"]
        assert probe.request("POST", base + "/claim", {}).status == 403
        assert probe.request("POST", base + "/claim", {}, headers=host, https=True).json() == {
            "turn": {"ticket": ticket, "command": "look"},
        }
        assert probe.request("POST", base + "/claim", {}, headers=host, https=True).json() == {"turn": None}
        assert probe.request("POST", base + f"/turns/{ticket}/result", {"text": "Native reply"},
                             headers=host, https=True).status == 200
        assert probe.request("GET", base + f"/turns/{ticket}").json() == {"state": "done", "text": "Native reply"}

def test_new_starts_only_a_provisioned_private_instance(monkeypatch, tmp_path):
    import json
    from meowdoku.deploy.apache_supervisor import DDL

    capabilities = {"view_site", "account_manage"}
    monkeypatch.setattr(server.authz_mod, "capabilities", lambda principal, policy: frozenset(capabilities))
    config = tmp_path / "deploy"
    config.mkdir()
    (config / "instances.json").write_text(json.dumps({"instances": [
        {"name": name, "autostart": False, "play_profile": {
            "label": "True Blank", "owner": "someone-else" if name == "other-blank" else "blank-owner",
        }}
        for name in ("my-blank", "other-blank", "active-blank")
    ]}), encoding="utf-8")
    monkeypatch.setattr(server, "HERE", tmp_path)
    with DispatchProbe(role="member", username="blank-owner") as probe:
        with sqlite3.connect(probe.sessions.accounts_db) as db:
            db.executescript(DDL)
            db.executemany("INSERT INTO service_instances (name, kind, account_user_id, state, pid) VALUES (?,?,?,?,?)", [
                ("my-blank", "nodus", probe.user_id + 1, "stopped", None),
                ("other-blank", "nodus", probe.user_id + 1, "stopped", None),
                ("active-blank", "nodus", probe.user_id, "running", 1234),
                ("plain-blank", "nodus", probe.user_id, "stopped", None),
            ])
        for name in ("other-blank", "active-blank", "plain-blank", "*"):
            assert probe.request("POST", play.NEW, {"instance": name}).status == 409
        assert probe.request("POST", play.NEW, {"instance": "my-blank"},
                             headers={"Sec-Fetch-Site": "cross-site"}).status == 403
        capabilities.remove("account_manage")
        assert probe.request("POST", play.NEW, {"instance": "my-blank"}).status == 403
        capabilities.add("account_manage")
        assert probe.request("POST", play.NEW, {"instance": "my-blank"}).status == 202
        assert probe.request("POST", play.NEW, {"instance": "my-blank"}).status == 409
        with sqlite3.connect(probe.sessions.accounts_db) as db:
            rows = db.execute("SELECT instance, action, requested_by FROM instance_requests").fetchall()
        assert rows == [("my-blank", "start", probe.user_id)]


def test_prediction_contains_only_measured_learned_edges(tmp_path):
    body = snapshot("learned clone")
    body["canvases"][0]["tables"] += [{"name": "Second stage"}, {"name": "Reference stage"}]
    body["canvases"][0]["edges"] = [[0, 1, 2, 0], [1, 2, 2, 0]]
    reading = {"sample": 13, "learned": [[0, 0], [0, 1]], "edges": [[0, 0, 0.04]]}
    body["prediction"] = reading
    path = tmp_path / "readings.sqlite"
    instance = "9" * 32
    own.register(path, "owner", instance, "Clone")
    assert own.publish_instance(path, "owner", instance, body)
    assert own.reading(path, "owner", instance)["prediction"] == reading
    for edges in ([[0, 1, 0.05]], [[0, 0, float("nan")]], [[0, 0, 0.1], [0, 0, 0.2]]):
        body["prediction"] = {**reading, "edges": edges}
        with pytest.raises(ValueError):
            own._graph(body)


def test_prediction_uses_cross_canvas_wire_id():
    body = snapshot("learned clone")
    body["canvases"][0]["tables"][0]["kids"] = [1]
    body["canvases"].append({"id": 1, "tables": [{"name": "Child stage"}], "edges": []})
    body["wires"] = [[0, 0, 1, 0, 2, 0, None, 17, 1]]
    reading = {"sample": 19, "learned": [[0, 0], [1, 0]], "edges": [], "wires": [[17, 0.015]]}
    body["prediction"] = reading
    assert own._graph(body)["prediction"] == reading
    for wires in ([[0, 0.015]], [[17, 1], [17, 2]], [[17, float("inf")]]):
        body["prediction"] = {**reading, "wires": wires}
        with pytest.raises(ValueError):
            own._graph(body)
    body["prediction"] = {**reading, "learned": [[0, 0]]}
    with pytest.raises(ValueError):
        own._graph(body)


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
            fallback = probe.request("GET", own.VIEW)
            assert fallback.status == 200
            assert b"const LIVE='/marble-studio/api/graph';" in fallback.body
            assert probe.request("POST", own.FEED, snapshot("owner graph")).status == 202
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
            view = probe.request("GET", f"{own.VIEW}?instance={instance}")
        assert f"const LIVE='{own.FEED}/{instance}';".encode() in view.body
        assert b"Walker &lt;proof&gt;" in view.body
        assert b"Walker <proof>" not in view.body
        assert b'id="registered-player"' in view.body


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
