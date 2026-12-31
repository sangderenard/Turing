"""Real HTTPS requests through the guest catalogue, using an isolated accounts database."""

import hashlib
import http.client
from datetime import datetime, timedelta, timezone
from ipaddress import ip_address
import json
from contextlib import contextmanager
from http.server import ThreadingHTTPServer
from pathlib import Path
import re
import sqlite3
import ssl
import sys
import threading

import pytest
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import rsa

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "examples"), str(ROOT / "tests")]
from meowdoku import play_identity as play, server as srv  # noqa: E402
from test_meowdoku_access import _web  # noqa: E402


@pytest.fixture(scope="module")
def tls(tmp_path_factory):
    root = tmp_path_factory.mktemp("play-tls")
    cert, key = root / "cert.pem", root / "key.pem"
    private = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    name = x509.Name([x509.NameAttribute(x509.NameOID.COMMON_NAME, "localhost")])
    now = datetime.now(timezone.utc)
    signed = (x509.CertificateBuilder().subject_name(name).issuer_name(name).public_key(private.public_key())
              .serial_number(x509.random_serial_number()).not_valid_before(now - timedelta(days=1))
              .not_valid_after(now + timedelta(days=1))
              .add_extension(x509.SubjectAlternativeName([x509.IPAddress(ip_address("127.0.0.1"))]), False)
              .sign(private, hashes.SHA256()))
    cert.write_bytes(signed.public_bytes(serialization.Encoding.PEM))
    key.write_bytes(private.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                          serialization.NoEncryption()))
    server = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    server.load_cert_chain(str(cert), str(key))
    return server, ssl.create_default_context(cafile=str(cert))


@contextmanager
def portal(web, tls):
    sessions = srv.Sessions(web)
    with ThreadingHTTPServer(("127.0.0.1", 0), srv.make_handler(sessions)) as httpd:
        if tls:
            httpd.socket = tls[0].wrap_socket(httpd.socket, server_side=True)
        thread = threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        thread.start()
        host = f"127.0.0.1:{httpd.server_port}"
        conn = (http.client.HTTPSConnection(host, timeout=15, context=tls[1]) if tls
                else http.client.HTTPConnection(host, timeout=15))

        def request(method, cookie=None, *, headers=None, body=None, path=play.PATH):
            extra = dict(headers or {})
            if method == "POST":
                extra.setdefault("Origin", "https://" + host)
            if cookie:
                extra["Cookie"] = cookie
            conn.request(method, path, body, extra)
            response = conn.getresponse()
            data = json.loads(response.read())
            assert response.getheader("Cache-Control") == "no-store"
            return response.status, data, response.getheader("Set-Cookie")

        try:
            request.origin = 'https://' + host
            yield sessions, request
        finally:
            conn.close()
            httpd.shutdown()
            thread.join()
            sessions.accounts._conn.close()
            if sessions.oauth_mcp:
                sessions.oauth_mcp.db.close()


def test_guest_survives_portal_restart_and_is_separate_from_account(tmp_path, tls):
    web = _web(tmp_path)
    with portal(web, tls) as (sessions, request):
        for method in ("GET", "POST"):
            assert srv.shared_catalog.guest_endpoint(method, play.PATH)["guest"]
        assert request("GET")[::2] == (401, None)
        status, guest, header = request("POST")
        assert status == 200 and guest == {"guest": True, "subject": guest["subject"]}
        assert re.fullmatch("[0-9a-f]{32}", guest["subject"])
        cookie, *attributes = header.split("; ")
        assert set(attributes) == {"Path=/", "Secure", "HttpOnly", "SameSite=Lax", f"Max-Age={srv.PLAYER_COOKIE_SECONDS}"}
        name, token = cookie.split("=")
        assert name == "__Host-meowdoku_play" and token not in str(guest)
        assert request("GET", cookie) == request("POST", cookie) == (200, guest, None)
        assert request("GET", cookie, path="/api/account/me")[1]["account"] is None
        assert request("GET")[::2] == (401, None)  # the same HTTP connection, another visitor
        assert request("POST")[1]["subject"] != guest["subject"]
        assert not sessions.tables
        with sqlite3.connect(sessions.accounts_db) as db:
            assert db.execute("SELECT count(*) FROM users").fetchone()[0] == 0
            assert db.execute("SELECT count(*) FROM sessions").fetchone()[0] == 0
            digest, = db.execute("SELECT cookie_hash FROM play_guest_sessions WHERE subject=?",
                                 (guest["subject"],)).fetchone()
            assert digest == hashlib.sha256(token.encode()).digest()
        owner = sessions.accounts.ensure_user("play_owner", "correcthorse1")
        signed = f"{srv.ACCOUNT_COOKIE}={sessions.accounts.create_session(owner)}"
        assert request("GET", signed)[0] == 401
        assert request("GET", signed + "; " + cookie) == (200, guest, None)
        assert request("GET", signed + "; " + cookie, path="/api/account/me")[1]["account"]["id"] == owner
    with portal(web, tls) as (reopened, request):
        assert request("GET", cookie) == (200, guest, None)
        with sqlite3.connect(reopened.accounts_db) as db:
            db.execute("UPDATE play_guest_sessions SET expires_at=0")
        for method in ("GET", "POST"):
            assert request(method, cookie)[::2] == (401, None)


def test_rejects_ambiguous_and_forged_credentials(tmp_path, tls):
    with portal(_web(tmp_path), tls) as (_, request):
        _, guest, header = request("POST")
        cookie = header.split(";", 1)[0]
        for wrong in (cookie + "; " + cookie, play.COOKIE + "=unknown; " + cookie,
                      play.COOKIE + "=" + "0"*43, play.COOKIE + "=" + guest["subject"], play.COOKIE + "="):
            for method in ("GET", "POST"):
                assert request(method, wrong)[::2] == (401, None)
        assert request("POST", body=json.dumps(guest))[::2] == (400, None)
        assert request("POST", path=play.PATH + "?subject=chosen")[::2] == (400, None)
        assert request("GET", headers={"Authorization": "Bearer " + cookie.split("=")[1]})[::2] == (400, None)
        assert request("GET", cookie) == (200, guest, None)


def test_only_same_origin_https_can_issue(tmp_path, tls):
    web = _web(tmp_path)
    with portal(web, tls) as (_, request):
        for headers in ({"Origin": "null"}, {"Origin": "https://elsewhere.invalid"}, {"Origin": ""},
                        {"Sec-Fetch-Site": "cross-site"}, {"Sec-Fetch-Site": "same-site"}):
            assert request("POST", headers=headers)[::2] == (403, None)
        _, _, header = request("POST")
    with portal(web, None) as (_, request):
        assert request("POST")[::2] == (403, None)
        assert request("GET", header.split(";", 1)[0])[::2] == (403, None)


def test_home_front_requires_trusted_proxy_and_exact_public_origin(tmp_path, tls, monkeypatch):
    monkeypatch.setenv("SPEAKTOME_PUBLIC_ORIGIN", "https://home.speaktome.dev")
    monkeypatch.setenv("SPEAKTOME_PUBLIC_ORIGIN_ALIASES", "https://stichka.duckdns.org:8766")
    with portal(_web(tmp_path), tls) as (_, request):
        relay = {"X-Forwarded-For": "203.0.113.9", "X-Forwarded-Proto": "https",
                 "Host": "stichka.duckdns.org:8766", "Origin": "https://home.speaktome.dev",
                 "X-Speaktome-Front-Host": "home.speaktome.dev", "Sec-Fetch-Site": "same-origin"}
        status, guest, header = request("POST", headers=relay)
        assert status == 200 and guest["guest"]
        assert request("POST", header.split(";", 1)[0], headers=relay) == (200, guest, None)
        for extra in ({"Origin": "https://stichka.duckdns.org:8766"}, {"X-Forwarded-For": ""},
                      {"X-Speaktome-Front-Host": "home.speaktome.dev:444"},
                      {"X-Speaktome-Front-Host": "invalid.example", "Origin": "https://invalid.example"}):
            assert request("POST", headers={**relay, **extra})[::2] == (403, None)


def test_preview_stays_a_guest_when_joining_public_play(tmp_path, tls):
    with portal(_web(tmp_path), tls) as (sessions, request):
        preview = sessions.accounts.create_preview()
        trial = f"{srv.ACCOUNT_COOKIE}={sessions.accounts.create_session(preview['id'])}"
        status, guest, header = request("POST", trial)
        assert status == 200 and guest["guest"] is True
        cookie = header.split(";", 1)[0]
        assert request("GET", cookie) == (200, guest, None)
        assert request("GET", cookie, path="/api/account/me")[1]["account"] is None
        assert request("GET", trial + "; " + cookie, path="/api/account/me")[1]["role"] == "trial"
        for method, path in (("POST", play.PATH), ("GET", play.PATH), ("POST", "/api/play/link")):
            entry = srv.shared_catalog.guest_endpoint(method, path)
            assert entry and not entry["tool"] and not entry["account"]

def test_real_gateway_validates_guest_and_account_separately(tmp_path, tls, monkeypatch):
    from email.message import Message
    tools = ROOT.parent / "nodus" / "tools"
    if not (tools / "house_play_identity.py").is_file():
        pytest.skip("The separate Nodus player gateway checkout is absent")
    monkeypatch.syspath_prepend(str(tools))
    from house_play_identity import Portal
    with portal(_web(tmp_path), tls) as (sessions, request):
        authority = Portal(request.origin, context=tls[1])
        owner = sessions.accounts.ensure_user("portal_owner", "correcthorse1")
        signed = f"{srv.ACCOUNT_COOKIE}={sessions.accounts.create_session(owner)}"
        visitor = request("POST")[2].split(";")[0]
        h = Message()
        h["Origin"] = request.origin
        h["Host"] = request.origin.removeprefix("https://")
        assert authority.same_origin(h)
        h["Cookie"] = visitor
        guest = authority.verify(h, False, "one")
        assert guest and not guest.reserved and guest.matches(h)
        assert authority.verify(h, True, "one") is None
        assert authority.verify(h, False, "one").identity == guest.identity
        assert authority.verify(h, False, "two").identity != guest.identity
        h.replace_header("Cookie", signed)
        account = authority.verify(h, True, "one")
        assert account and account.reserved and account.identity != guest.identity
        assert not guest.matches(h)
        h["Cookie"] = signed
        assert authority.verify(h, True, "one") is None
        h.replace_header("Origin", "https://elsewhere.invalid")
        assert not authority.same_origin(h)


def test_two_guest_keys_survive_new_graph_only_with_their_instance_safe(tmp_path, tls, monkeypatch):
    from email.message import Message
    from functools import partial
    import json
    tools = ROOT.parent / "nodus" / "tools"
    engine = ROOT.parent / "engine_toy"
    if not (tools / "house_play_identity.py").is_file() or not (engine / "office_store.py").is_file():
        pytest.skip("Separate Nodus and Safe checkouts required")
    monkeypatch.syspath_prepend(str(tools))
    monkeypatch.syspath_prepend(str(engine))
    from house_play_identity import Portal
    from house_remote import held_player_session, rejoin_offers
    from office_store import player_scope, save_orders
    first, second = tmp_path / "one.json", tmp_path / "two.json"
    first.write_text(json.dumps({"orders": [], "accounts": {"unrelated": 42}}))
    with portal(_web(tmp_path), tls) as (_, request):
        def authority(path):
            return Portal(request.origin, context=tls[1], player_scope=partial(player_scope, path))
        headers = [Message(), Message()]
        for h in headers:
            h["Cookie"] = request("POST")[2].split(";")[0]
        guests = [authority(first).verify(h, False, "served-1") for h in headers]
        assert guests[0].identity != guests[1].identity
        assert not guests[0].matches(headers[1])
        # Full machine: no actor is eligible merely for having a save. Only
        # the guest who already holds this live slot can reconnect to it.
        sid = 2**62 + 173
        seats = {sid: {"identity": guests[0].identity.decode(), "guest": True}}
        owners = {guests[0].identity: (guests[0], sid)}
        assert held_player_session(seats, guests[0].identity, False) == sid
        assert held_player_session(seats, guests[0].identity, True) is None
        assert held_player_session(seats, guests[1].identity, False) is None
        for cache in [owners, {}]:  # existing gateway and a restarted gateway
            def offer(h, native):
                return rejoin_offers(authority(first), h, "served-1", native, cache)
            assert offer(headers[0], seats) == {"public_rejoin": True}
            assert offer(headers[1], seats) == {}
            assert offer(Message(), seats) == {}
            assert offer(headers[0], {}) == {}
            assert offer(headers[0], {sid: {**seats[sid], "guest": False}}) == {}
        assert guests[0].identity == Portal(request.origin, context=tls[1]).verify(headers[0], False, "served-1").identity
        save_orders([{"player": guests[1].identity.decode()}], path=first)
        assert json.loads(first.read_text()) == {"orders": [{"player": guests[1].identity.decode()}],
                                                 "accounts": {"unrelated": 42}, "player_scope": "served-1"}
        for i in (1, 0):
            back = authority(first).verify(headers[i], False, "served-2")
            assert back.graph == "served-2" and back.identity == guests[i].identity
            assert authority(second).verify(headers[i], False, "served-3").identity != back.identity
        second.write_text('{"player_scope":null}')
        assert authority(second).verify(headers[0], False, "served-4") is None
