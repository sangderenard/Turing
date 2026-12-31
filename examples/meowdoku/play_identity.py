"""The portal owns guest player credentials. A guest subject conveys no account rights."""

from contextlib import closing
import hashlib
import re
import secrets
import sqlite3
import time

from meowdoku import schema_version


PATH = "/api/play/identity"
COOKIE = "__Host-meowdoku_play"


def prepare(accounts_db):
    """Use the shared accounts store, with no user, profile, or login session to claim."""
    with closing(sqlite3.connect(accounts_db)) as db, db:
        schema_version.declare(db, "play_identity", 1)
        db.execute("""CREATE TABLE IF NOT EXISTS play_guest_sessions (
            cookie_hash BLOB PRIMARY KEY, subject TEXT NOT NULL UNIQUE, expires_at INTEGER NOT NULL
        )""")
        db.execute("CREATE INDEX IF NOT EXISTS play_guest_expiry ON play_guest_sessions(expires_at)")


def _digest(token):
    return hashlib.sha256(token.encode("ascii")).digest()


def _cookie(headers):
    # SimpleCookie silently keeps the last of two identically named cookies.
    values = []
    for header in headers.get_all("Cookie", []):
        for part in header.split(";"):
            name, _, value = part.strip().partition("=")
            if name.strip() == COOKIE:
                values.append(value)
    if not values:
        return None
    if len(values) != 1 or not re.fullmatch(r"[A-Za-z0-9_-]{43}", values[0]):
        raise ValueError("ambiguous or malformed guest cookie")
    return values[0]


def _subject(token, accounts_db):
    with closing(sqlite3.connect(accounts_db)) as db:
        row = db.execute("SELECT subject FROM play_guest_sessions WHERE cookie_hash=? AND expires_at>?",
                         (_digest(token), time.time())).fetchone()
    return row[0] if row else None


def subject_for_cookie(headers, accounts_db):
    """Play service lookup. Never create credentials as a side effect of authentication."""
    try:
        token = _cookie(headers)
    except ValueError:
        return None
    return _subject(token, accounts_db) if token else None


def same_origin(handler):
    headers = handler.headers
    hosts = headers.get_all("Host", [])
    if not handler._is_secure() or len(hosts) != 1 or not hosts[0]:
        return False
    expected = "https://" + hosts[0].lower()
    fronts = headers.get_all("X-Speaktome-Front-Host", [])
    if fronts:
        expected = handler._play_front_origin()
        # The metadata resolver can fall back to the primary site. Issuance
        # requires an exact origin match, including any non-default port.
        if len(fronts) != 1 or expected != "https://" + fronts[0].lower():
            return False
    return (headers.get_all("Origin", []) == [expected]
            and headers.get_all("Sec-Fetch-Site", ["same-origin"]) == ["same-origin"])


def route(handler, accounts_db, lifetime):
    if not handler._is_secure():
        return handler._json({"error": "HTTPS required"}, 403)
    headers = handler.headers
    issue = handler.command == "POST"
    if issue and not same_origin(handler):
        return handler._json({"error": "same-origin HTTPS request required"}, 403)
    if headers.get_all("Content-Length", ["0"]) != ["0"] or "Transfer-Encoding" in headers:
        handler.close_connection = True
        return handler._json({"error": "guest identity requires an empty request"}, 400)
    if handler.path != PATH or "Authorization" in headers:
        return handler._json({"error": "guest identity accepts only a cookie and an empty request"}, 400)
    try:
        token = _cookie(headers)
    except ValueError:
        return handler._json({"error": "invalid guest cookie"}, 401)
    now = int(time.time())
    try:
        if token is not None:
            subject = _subject(token, accounts_db)
            if subject:
                return handler._json({"guest": True, "subject": subject})
            return handler._json({"error": "unknown or expired guest cookie"}, 401)
        if not issue:
            return handler._json({"error": "guest cookie required"}, 401)
        token, subject = secrets.token_urlsafe(32), secrets.token_hex(16)
        with closing(sqlite3.connect(accounts_db)) as db, db:
            db.execute("DELETE FROM play_guest_sessions WHERE expires_at<=?", (now,))
            db.execute("INSERT INTO play_guest_sessions(cookie_hash, subject, expires_at) VALUES (?, ?, ?)",
                       (_digest(token), subject, now + lifetime))
    except sqlite3.Error:
        return handler._json({"error": "guest identity store unavailable"}, 503)
    handler._set_cookie.append(
        f"{COOKIE}={token}; Path=/; Max-Age={lifetime}; Secure; HttpOnly; SameSite=Lax")
    return handler._json({"guest": True, "subject": subject})
