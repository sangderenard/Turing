"""Read-only preview accounts cannot mutate relay state."""
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
from meowdoku import relay  # noqa: E402


@pytest.mark.parametrize("route", ("open", "send", "close"))
def test_trial_relay_posts_are_rejected_before_opening_the_database(route, monkeypatch):
    def unexpected_connect(*args, **kwargs):
        raise AssertionError("a preview mutation must not touch relay state")

    monkeypatch.setattr(relay.sqlite3, "connect", unexpected_connect)
    sent = []
    handler = SimpleNamespace(
        path=f"/api/relay/{route}",
        headers={"Content-Type": "application/json"},
        _principal=lambda: SimpleNamespace(user_id=2, username="preview", role="trial"),
        _json=lambda document, status=200: sent.append((status, document)),
    )
    relay.http_route(handler, handler.path, "POST", accounts_db="unused.db", config={})
    assert sent == [(403, {"error": "preview accounts are read-only"})]
