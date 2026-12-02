"""Refresh tokens: issued only to refresh-capable clients, rotated, single use, and never past the grant's fixed end."""
import base64
import hashlib
import io
import json
import sys
import time
import types
import urllib.parse
from email.message import Message
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "examples")]

from meowdoku import authz, oauth_mcp  # noqa: E402

HOME = "https://home.speaktome.dev"
CALLBACK = "https://chatgpt.com/connector_platform_oauth_redirect"
VERIFIER = "v" * 43
CHALLENGE = base64.urlsafe_b64encode(hashlib.sha256(VERIFIER.encode()).digest()).rstrip(b"=").decode()


class Handler:
    def __init__(self, path="/", headers=None, body=b""):
        self.path = path
        self.headers = Message()
        for key, value in (headers or {}).items():
            self.headers[key] = value
        self.headers["Content-Length"] = str(len(body))
        self.rfile = io.BytesIO(body)
        self.wfile = io.BytesIO()
        self.status = None
        self.sent = []
        self._client_ip = "203.0.113.9"
        self.client_address = ("203.0.113.9", 0)

    def send_response(self, status):
        self.status = status

    def send_header(self, key, value):
        self.sent.append((key, value))

    def end_headers(self):
        pass

    def _account(self):
        return None

    def json(self):
        return json.loads(self.wfile.getvalue())


@pytest.fixture
def oauth(tmp_path, monkeypatch):
    server = oauth_mcp.OAuthMCP(types.SimpleNamespace(path=tmp_path / "accounts.db"), tmp_path / "oauth.db", HOME, {},
                                lambda: None, "ca.crt")
    server.db.execute("CREATE TABLE IF NOT EXISTS users (id INTEGER PRIMARY KEY, username TEXT, display_name TEXT)")
    server.db.execute("INSERT INTO users VALUES (7, 'agentbot', 'Agent')")
    server.db.commit()
    monkeypatch.setattr(authz, "role_of", lambda path, user_id: "member")
    return server


def _register(oauth, grants):
    body = json.dumps({"client_name": "ChatGPT", "redirect_uris": [CALLBACK], "grant_types": grants,
                       "response_types": ["code"], "token_endpoint_auth_method": "none"}).encode()
    handler = Handler("/oauth/register", {"Content-Type": "application/json"}, body)
    oauth.register(handler)
    assert handler.status == 201, handler.json()
    return handler.json()


def _code(oauth, client, delegation_id=None):
    code = "code-" + str(time.monotonic_ns())
    oauth.db.execute("INSERT INTO oauth_mcp_codes(code_hash,client_id,user_id,redirect_uri,challenge,expires,delegation_id,resource) "
                     "VALUES(?,?,?,?,?,?,?,?)", (oauth_mcp._digest(code), client, 7, CALLBACK, CHALLENGE,
                                                 time.time() + 300, delegation_id, HOME + "/mcp"))
    oauth.db.commit()
    return code


def _post(oauth, fields):
    handler = Handler("/oauth/token", {"Content-Type": "application/x-www-form-urlencoded"},
                      urllib.parse.urlencode(fields).encode())
    oauth.token(handler)
    return handler.status, handler.json()


def _exchange(oauth, client, code):
    return _post(oauth, {"grant_type": "authorization_code", "client_id": client, "code": code, "redirect_uri": CALLBACK,
                         "resource": HOME + "/mcp", "code_verifier": VERIFIER})


def _refresh(oauth, client, refresh_token, **extra):
    return _post(oauth, {"grant_type": "refresh_token", "client_id": client, "refresh_token": refresh_token, **extra})


def test_registration_records_the_refresh_grant_only_when_asked(oauth):
    assert _register(oauth, ["authorization_code", "refresh_token"])["grant_types"] == ["authorization_code", "refresh_token"]
    assert _register(oauth, ["authorization_code"])["grant_types"] == ["authorization_code"]


def test_only_a_refresh_client_receives_a_refresh_token(oauth):
    plain = _register(oauth, ["authorization_code"])["client_id"]
    status, body = _exchange(oauth, plain, _code(oauth, plain))
    assert status == 200 and "refresh_token" not in body
    capable = _register(oauth, ["authorization_code", "refresh_token"])["client_id"]
    status, body = _exchange(oauth, capable, _code(oauth, capable))
    assert status == 200 and body["refresh_token"] and body["expires_in"] <= oauth_mcp.TOKEN_LIFETIME
    stored = oauth.db.execute("SELECT token_hash FROM oauth_mcp_refresh").fetchone()[0]
    assert stored == oauth_mcp._digest(body["refresh_token"]) and stored != body["refresh_token"]


def test_refresh_rotates_and_a_reused_token_revokes_the_grant(oauth):
    client = _register(oauth, ["authorization_code", "refresh_token"])["client_id"]
    _, first = _exchange(oauth, client, _code(oauth, client))
    status, second = _refresh(oauth, client, first["refresh_token"])
    assert status == 200 and second["refresh_token"] != first["refresh_token"]
    assert oauth.user_for_token(second["access_token"])["id"] == 7
    status, answer = _refresh(oauth, client, first["refresh_token"])
    assert status == 400 and answer == {"error": "invalid_grant"}
    assert _refresh(oauth, client, second["refresh_token"])[0] == 400
    assert oauth.user_for_token(second["access_token"]) is None


def test_refresh_is_bound_to_its_client_and_resource(oauth):
    client = _register(oauth, ["authorization_code", "refresh_token"])["client_id"]
    other = _register(oauth, ["authorization_code", "refresh_token"])["client_id"]
    _, first = _exchange(oauth, client, _code(oauth, client))
    assert _refresh(oauth, other, first["refresh_token"])[0] == 400
    assert _refresh(oauth, client, first["refresh_token"], resource="https://evil.example/mcp")[0] == 400
    assert _refresh(oauth, client, first["refresh_token"], resource=HOME + "/mcp")[0] == 200


def test_refresh_never_passes_the_grant_end(oauth):
    client = _register(oauth, ["authorization_code", "refresh_token"])["client_id"]
    _, first = _exchange(oauth, client, _code(oauth, client))
    end = time.time() + 90
    oauth.db.execute("UPDATE oauth_mcp_grants SET expires=?", (end,))
    oauth.db.execute("UPDATE oauth_mcp_refresh SET expires=?", (end,))
    oauth.db.commit()
    status, second = _refresh(oauth, client, first["refresh_token"])
    assert status == 200 and second["expires_in"] <= 90
    assert oauth.db.execute("SELECT MAX(expires) FROM oauth_mcp_refresh").fetchone()[0] <= end
    oauth.db.execute("UPDATE oauth_mcp_grants SET expires=?", (time.time() - 1,))
    oauth.db.commit()
    assert _refresh(oauth, client, second["refresh_token"])[0] == 400
    assert oauth.user_for_token(second["access_token"]) is None


def _delegation(oauth, client, seconds):
    now = time.time()
    return oauth.db.execute(
        "INSERT INTO oauth_mcp_delegations(nonce,client_id,redirect_uri,resource,challenge,user_id,approved_by,tools_json,approved,expires) "
        "VALUES(?,?,?,?,?,?,?,?,?,?)", ("n-" + str(time.monotonic_ns()), client, CALLBACK, HOME + "/mcp", CHALLENGE, 7, 1,
                                         json.dumps(["whoami"]), now, now + seconds)).lastrowid


def test_a_delegation_lease_caps_the_grant_and_its_revocation_ends_refresh(oauth):
    client = _register(oauth, ["authorization_code", "refresh_token"])["client_id"]
    delegation = _delegation(oauth, client, 120)
    status, first = _exchange(oauth, client, _code(oauth, client, delegation))
    assert status == 200 and first["expires_in"] <= 120
    grant_end = oauth.db.execute("SELECT expires FROM oauth_mcp_grants").fetchone()[0]
    lease_end = oauth.db.execute("SELECT expires FROM oauth_mcp_delegations WHERE id=?", (delegation,)).fetchone()[0]
    assert grant_end == lease_end
    status, second = _refresh(oauth, client, first["refresh_token"])
    assert status == 200 and oauth.user_for_token(second["access_token"])["allowed_tools"] == ["whoami"]
    assert oauth.revoke_inbound(delegation)
    assert _refresh(oauth, client, second["refresh_token"])[0] == 400
    assert oauth.user_for_token(second["access_token"]) is None


def test_a_delegate_that_is_no_longer_a_member_cannot_refresh(oauth, monkeypatch):
    client = _register(oauth, ["authorization_code", "refresh_token"])["client_id"]
    _, first = _exchange(oauth, client, _code(oauth, client, _delegation(oauth, client, 3600)))
    monkeypatch.setattr(authz, "role_of", lambda path, user_id: "admin")
    assert _refresh(oauth, client, first["refresh_token"])[0] == 400


def test_lease_may_exceed_the_access_token_lifetime_up_to_thirty_days(oauth):
    with pytest.raises(ValueError, match="invalid inbound authorization"):
        oauth.approve_inbound("nonce", 7, 1, ["whoami"], oauth_mcp.MAX_DELEGATION_LEASE + 1)
    assert oauth_mcp.MAX_DELEGATION_LEASE > oauth_mcp.TOKEN_LIFETIME


def test_metadata_and_scopes(oauth):
    handler = Handler()
    oauth.metadata(handler, "/.well-known/oauth-authorization-server")
    server = handler.json()
    assert server["grant_types_supported"] == ["authorization_code", "refresh_token"]
    assert "offline_access" in server["scopes_supported"]
    client = _register(oauth, ["authorization_code", "refresh_token"])["client_id"]
    for scope, status in (("mcp offline_access", 200), ("mcp", 200), ("admin", 400)):
        query = urllib.parse.urlencode({"response_type": "code", "client_id": client, "redirect_uri": CALLBACK,
                                        "scope": scope, "code_challenge": CHALLENGE, "code_challenge_method": "S256",
                                        "resource": HOME + "/mcp", "state": "s"})
        handler = Handler("/oauth/authorize?" + query)
        oauth.authorize_get(handler)
        assert handler.status == status, scope
