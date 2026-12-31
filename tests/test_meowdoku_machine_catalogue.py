from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

from meowdoku_dispatch_probe import DispatchProbe  # noqa: E402
from meowdoku import machine_catalogue, permission_groups  # noqa: E402


def test_definition_access_tracks_sql_grants(tmp_path, monkeypatch):
    monkeypatch.setenv("MEOWDOKU_MACHINE_OBJECTS", str(tmp_path))
    graph = {"nodes": [{"identity": "frame"}], "edges": []}
    revision = machine_catalogue.write(tmp_path, "tools", "fixture", "Fixture", graph, group="dev")
    route = machine_catalogue.ROUTE
    definition_path = f"{route}/fixture/{revision}"

    with DispatchProbe(role="member", username="catalogue-player") as probe:
        accounts = probe.sessions.accounts
        admin = accounts.signup("catalogue-admin", "fixture-password")
        assert probe.request("GET", route, signed_in=False).status in (401, 403)
        assert probe.request("GET", route).json() == {"entries": []}
        assert probe.request("GET", definition_path).status == 404
        with accounts.lock, accounts._conn as db:
            db.execute("INSERT INTO account_roles (user_id, role, granted_by, created_at) VALUES (?, 'admin', 'test', 0)",
                       (admin["id"],))
        with accounts.lock, accounts._conn as db:
            permission_groups.set_grant(db, admin["id"], probe.user_id, "dev", True)
        assert probe.request("GET", route).json() == {
            "entries": [{"id": "fixture", "title": "Fixture", "revision": revision}]}
        assert probe.request("GET", definition_path).json()["definition"]["graph"] == graph

        with accounts.lock, accounts._conn as db:
            permission_groups.set_grant(db, admin["id"], probe.user_id, "dev", False)
        assert probe.request("GET", definition_path).status == 404
