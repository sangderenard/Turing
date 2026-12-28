import json
import sqlite3
import sys
from pathlib import Path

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
        assert probe.request("POST", own.FEED, snapshot("rack")).json() == {"view": own.SHARED_VIEW}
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


def test_old_view_opens_the_shared_graph():
    with DispatchProbe(role="member", username="graph-viewer") as probe:
        assert probe.request("GET", own.VIEW, signed_in=False).status in (401, 403)
        identifier = "e" * 32
        assert probe.request("POST", own.REGISTER, {"instance": identifier, "label": "Walker"}).status == 201
        response = probe.request("GET", own.VIEW + f"?instance={identifier}")
        assert response.status == 303 and response.headers["Location"] == own.SHARED_VIEW


def test_shared_graph_shows_live_publications_beside_native_peers(monkeypatch):
    native = snapshot("Meowdoku")
    native["peers"] = [{"name": "Oscilloscope", "link": [1, 2]}]
    calls = []

    def reading(_ports, target):
        calls.append(target)
        if "look=" in target:
            return 204, b"", {}
        return 200, json.dumps(native).encode(), {"X-Graph-Version": "1", "X-Graph-Shell": "native"}

    monkeypatch.setattr(own, "native_reading", reading)
    with DispatchProbe(role="member", username="graph-owner") as probe:
        instance = "a" * 32
        registration = probe.request("POST", own.REGISTER, {"instance": instance, "label": "True Blank"})
        assert registration.json()["view"] == own.SHARED_VIEW
        assert probe.request("POST", registration.json()["feed"], snapshot("Local name")).status == 202

        view = probe.request("GET", own.SHARED_FEED + "?every=2")
        assert view.status == 200 and view.headers["Cache-Control"] == "private, no-store"
        assert view.headers["X-Graph-Shell"] == "native"
        native_peer, publication = view.json()["peers"]
        assert native_peer == native["peers"][0]
        assert publication["name"] == "True Blank"
        assert publication["publication"] and publication["link"] == []
        assert publication["canvases"][0]["tables"][0]["name"] == "Worker"
        version = view.headers["X-Graph-Version"]
        assert probe.request("GET", own.SHARED_FEED + "?have=" + version).status == 204
        assert probe.request("GET", own.SHARED_FEED + "?look=all").status == 204
        assert calls == ["/api/graph?every=2", "/api/graph", "/api/graph?look=all"]

        other = probe.sessions.accounts.signup("other-viewer", "fixture-password")
        cookie = server.ACCOUNT_COOKIE + "=" + probe.sessions.accounts.create_session(other["id"])
        assert probe.request("GET", own.SHARED_FEED, signed_in=False,
                             headers={"Cookie": cookie}).json() == native
        assert probe.request("GET", own.SHARED_FEED, signed_in=False).json() == native

        share = {"instance": instance, "label": "True Blank", "shared": True}
        assert probe.request("POST", own.REGISTER, share).status == 201
        visible = probe.request("GET", own.SHARED_FEED, signed_in=False)
        assert [peer["name"] for peer in visible.json()["peers"]] == ["Oscilloscope", "True Blank"]
        assert probe.request("GET", own.SHARED_FEED, signed_in=False,
                             headers={"Cookie": cookie}).json()["peers"] == visible.json()["peers"]

        # A second account may choose its own name even with the same client-generated ID.
        remote = probe.request("POST", own.REGISTER, {"instance": instance, "label": "Remote Bench", "shared": True},
                               signed_in=False, headers={"Cookie": cookie})
        assert remote.status == 201
        assert probe.request("POST", remote.json()["feed"], snapshot("bench"), signed_in=False,
                             headers={"Cookie": cookie}).status == 202
        peers = probe.request("GET", own.SHARED_FEED, signed_in=False).json()["peers"]
        assert {peer["name"] for peer in peers} == {"Oscilloscope", "True Blank", "Remote Bench"}
        assert len({peer.get("publication") for peer in peers}) == 3
        assert probe.request("POST", own.REGISTER, {**share, "shared": False}).status == 201
        assert [peer["name"] for peer in probe.request("GET", own.SHARED_FEED, signed_in=False).json()["peers"]] == [
            "Oscilloscope", "Remote Bench"]

        with sqlite3.connect(probe.sessions.state.sql_dir / "own_nodus_graph.sqlite") as db:
            db.execute("UPDATE graph_instances SET published=0")
        expired = probe.request("GET", own.SHARED_FEED + "?have=" + version)
        assert expired.status == 200 and expired.json()["peers"] == native["peers"]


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


def test_existing_registration_stays_private_until_explicitly_shared(tmp_path):
    path = tmp_path / "registrations.db"
    with sqlite3.connect(path) as db:
        db.execute(own._REGISTRATIONS.replace(", shared INTEGER NOT NULL DEFAULT 0", ""))
    identifier = "f" * 32
    own.register(path, "owner", identifier, "Existing")
    assert own.publish_instance(path, "owner", identifier, snapshot("old"))
    assert not list(own.published_peers(path))
    assert [peer["name"] for peer in own.published_peers(path, "owner")] == ["Existing"]
    own.register(path, "owner", identifier, "Existing", shared=True)
    assert [peer["name"] for peer in own.published_peers(path)] == ["Existing"]
