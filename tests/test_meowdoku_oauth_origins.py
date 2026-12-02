"""One server answers OAuth for a primary origin and a configured alias, each bound to the origin it started with."""
import base64
import hashlib
import io
import json
import sys
import urllib.parse
from email.message import Message
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "examples")]

from meowdoku import oauth_mcp  # noqa: E402

HOME = "https://home.speaktome.dev"
DUCK = "https://stichka.duckdns.org:8766"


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
def oauth(tmp_path):
    return oauth_mcp.OAuthMCP(None, tmp_path / "oauth.db", HOME, {}, lambda: None, "ca.crt", [DUCK])


def _metadata(oauth, path, **headers):
    handler = Handler(headers=headers)
    oauth.metadata(handler, path)
    return handler.json()


def test_metadata_names_the_origin_the_client_used(oauth):
    resource = "/.well-known/oauth-protected-resource/mcp"
    assert _metadata(oauth, resource, Host="stichka.duckdns.org:8766")["resource"] == DUCK + "/mcp"
    assert _metadata(oauth, resource, Host="stichka.duckdns.org:8766",
                     **{"X-Speaktome-Front-Host": "home.speaktome.dev"})["resource"] == HOME + "/mcp"
    server = _metadata(oauth, "/.well-known/oauth-authorization-server", Host="stichka.duckdns.org:8766")
    assert server["issuer"] == DUCK and server["token_endpoint"] == DUCK + "/oauth/token"


def test_unconfigured_names_fall_back_to_the_primary(oauth):
    resource = "/.well-known/oauth-protected-resource/mcp"
    assert _metadata(oauth, resource, Host="evil.example")["resource"] == HOME + "/mcp"
    assert _metadata(oauth, resource, Host="evil.example",
                     **{"X-Speaktome-Front-Host": "evil.example"})["authorization_servers"] == [HOME]


def test_alias_must_be_an_https_origin(tmp_path):
    with pytest.raises(ValueError):
        oauth_mcp.OAuthMCP(None, tmp_path / "x.db", HOME, {}, lambda: None, "ca.crt", ["http://stichka.duckdns.org"])


def _register(oauth):
    client = "client-1"
    oauth.db.execute("INSERT INTO oauth_mcp_clients(client_id,name,redirects,created) VALUES (?, ?, ?, ?)",
                     (client, "Test", json.dumps(["https://chatgpt.com/cb"]), 0))
    oauth.db.commit()
    return client


def _authorize(oauth, client, resource):
    challenge = base64.urlsafe_b64encode(hashlib.sha256(b"v" * 43).digest()).rstrip(b"=").decode()
    query = urllib.parse.urlencode({"response_type": "code", "client_id": client, "redirect_uri": "https://chatgpt.com/cb",
                                    "scope": "mcp", "code_challenge": challenge, "code_challenge_method": "S256",
                                    "resource": resource, "state": "s"})
    handler = Handler("/oauth/authorize?" + query)
    oauth.authorize_get(handler)
    return handler, challenge


@pytest.mark.parametrize("resource,status", [(HOME + "/mcp", 200), (DUCK + "/mcp", 200),
                                             ("https://evil.example/mcp", 400), (HOME + "/other", 400)])
def test_authorize_accepts_only_configured_resources(oauth, resource, status):
    handler, _ = _authorize(oauth, _register(oauth), resource)
    assert handler.status == status


def test_consent_page_may_post_to_its_registered_callback(oauth):
    handler, _ = _authorize(oauth, _register(oauth), HOME + "/mcp")
    csp = dict(handler.sent)["Content-Security-Policy"]
    assert "form-action 'self' https://chatgpt.com;" in csp


def _token(oauth, code, client, resource):
    body = urllib.parse.urlencode({"grant_type": "authorization_code", "client_id": client, "code": code,
                                   "redirect_uri": "https://chatgpt.com/cb", "resource": resource,
                                   "code_verifier": "v" * 43}).encode()
    handler = Handler("/oauth/token", {"Content-Type": "application/x-www-form-urlencoded"}, body)
    oauth.token(handler)
    return handler


@pytest.mark.parametrize("issued,presented,status", [(HOME, HOME, 200), (DUCK, DUCK, 200),
                                                      (HOME, DUCK, 400), (DUCK, HOME, 400)])
def test_code_is_bound_to_the_resource_it_was_issued_for(oauth, issued, presented, status):
    client = _register(oauth)
    code = "code-" + issued[8:12]
    challenge = base64.urlsafe_b64encode(hashlib.sha256(b"v" * 43).digest()).rstrip(b"=").decode()
    oauth.db.execute("INSERT INTO oauth_mcp_codes(code_hash,client_id,user_id,redirect_uri,challenge,expires,delegation_id,resource) "
                     "VALUES(?,?,?,?,?,?,?,?)", (oauth_mcp._digest(code), client, 1, "https://chatgpt.com/cb", challenge,
                                                 1e12, None, issued + "/mcp"))
    oauth.db.commit()
    assert _token(oauth, code, client, presented + "/mcp").status == status
