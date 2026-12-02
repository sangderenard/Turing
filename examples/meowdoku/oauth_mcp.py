"""First-party OAuth 2.1 authorization and protected Streamable HTTP MCP resource.

The public origin is configured, never inferred from an untrusted Host header: SPEAKTOME_PUBLIC_ORIGIN is the primary
and SPEAKTOME_PUBLIC_ORIGIN_ALIASES lists further origins of the same server. A request header may only choose among them.
OAuth credentials live in separate tables from browser session cookies.
"""
from __future__ import annotations

import base64
import hashlib
import html
import json
import os
import re
import secrets
import sqlite3
import threading
import time
import urllib.parse
import urllib.request
from http.cookies import SimpleCookie

CODE_LIFETIME = 300
TOKEN_LIFETIME = 3600
# A grant (one authorization of one client for one account and resource) has a FIXED end, set when the code is exchanged:
# at most REFRESH_LIFETIME for an account's own authorization, and never past an administrator's delegation lease. Access
# tokens (TOKEN_LIFETIME) and rotated refresh tokens are issued inside it and never move it.
REFRESH_LIFETIME = 30 * 86400
# The longest lease an administrator may give an inbound agent delegation; chosen per approval, independent of TOKEN_LIFETIME.
MAX_DELEGATION_LEASE = 30 * 86400
MAX_JSON = 1 << 20
MAX_MCP_SESSIONS = 128
MAX_GUEST_SESSIONS = 96
MCP_SESSION_IDLE = 600.0


def _digest(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _form(handler, limit=4096):
    if (handler.headers.get("Content-Type") or "").split(";", 1)[0].lower() != "application/x-www-form-urlencoded":
        raise ValueError("expected form encoding")
    length = int(handler.headers.get("Content-Length") or 0)
    if not 0 < length <= limit:
        raise ValueError("invalid body length")
    raw = handler.rfile.read(length).decode("utf-8")
    fields = urllib.parse.parse_qs(raw, keep_blank_values=True, strict_parsing=True, max_num_fields=16)
    if any(len(values) != 1 for values in fields.values()):
        raise ValueError("duplicate field")
    return {name: values[0] for name, values in fields.items()}


def _response(handler, status, body=b"", content_type="application/json", headers=()):
    handler.send_response(status)
    handler.send_header("Content-Type", content_type)
    handler.send_header("Content-Length", str(len(body)))
    handler.send_header("Cache-Control", "no-store")
    for key, value in headers:
        handler.send_header(key, value)
    handler.end_headers()
    if body:
        handler.wfile.write(body)


def _json(handler, status, value, headers=()):
    _response(handler, status, json.dumps(value, separators=(",", ":")).encode(), headers=headers)


class OAuthMCP:
    def __init__(self, accounts, db_path, public_origin: str, lift, route_getter, loopback_ca, aliases=()):
        origins = []
        for candidate in (public_origin, *aliases):
            parsed = urllib.parse.urlsplit(candidate)
            if parsed.scheme != "https" or not parsed.netloc or parsed.path or parsed.query or parsed.fragment or parsed.username:
                raise ValueError("SPEAKTOME_PUBLIC_ORIGIN and its aliases must be HTTPS origins")
            origins.append(candidate.rstrip("/").lower())
        # The first origin is primary; the rest are configured aliases of the same server. Only these exact origins are ever
        # advertised or accepted as an OAuth resource; nothing is taken from a request.
        self.origins = tuple(dict.fromkeys(origins))
        self.origin = self.origins[0]
        self.resource = self.origin + "/mcp"
        self.resources = frozenset(o + "/mcp" for o in self.origins)
        self.accounts = accounts
        self.lift = lift
        self.route_getter = route_getter
        self.loopback_ca = str(loopback_ca)
        self.lock = threading.RLock()
        self.db = sqlite3.connect(str(db_path), check_same_thread=False, timeout=10)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS oauth_mcp_clients (
                client_id TEXT PRIMARY KEY, name TEXT NOT NULL, redirects TEXT NOT NULL, created REAL NOT NULL);
            CREATE TABLE IF NOT EXISTS oauth_mcp_codes (
                code_hash TEXT PRIMARY KEY, client_id TEXT NOT NULL, user_id INTEGER NOT NULL,
                redirect_uri TEXT NOT NULL, challenge TEXT NOT NULL, expires REAL NOT NULL);
            CREATE TABLE IF NOT EXISTS oauth_mcp_tokens (
                token_hash TEXT PRIMARY KEY, user_id INTEGER NOT NULL, expires REAL NOT NULL);
            CREATE TABLE IF NOT EXISTS oauth_mcp_pending (
                nonce TEXT PRIMARY KEY, query_json TEXT NOT NULL, cookie_user INTEGER, expires REAL NOT NULL);
            CREATE TABLE IF NOT EXISTS oauth_mcp_delegations (
                id INTEGER PRIMARY KEY, nonce TEXT UNIQUE NOT NULL, client_id TEXT NOT NULL,
                redirect_uri TEXT NOT NULL, resource TEXT NOT NULL, challenge TEXT NOT NULL,
                user_id INTEGER NOT NULL, approved_by INTEGER NOT NULL, tools_json TEXT NOT NULL,
                approved REAL NOT NULL, expires REAL NOT NULL, revoked REAL);
        """)
        for table in ("oauth_mcp_codes", "oauth_mcp_tokens"):
            if "delegation_id" not in {row[1] for row in self.db.execute(f"PRAGMA table_info({table})")}:
                self.db.execute(f"ALTER TABLE {table} ADD COLUMN delegation_id INTEGER")
        if "resource" not in {row[1] for row in self.db.execute("PRAGMA table_info(oauth_mcp_codes)")}:
            self.db.execute("ALTER TABLE oauth_mcp_codes ADD COLUMN resource TEXT")
        # Refresh tokens: a grant row holds the fixed end and the revocation; each refresh token is stored only as its hash and
        # is single use (used is set when it is exchanged; presenting a used one revokes the whole grant).
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS oauth_mcp_grants (
                id INTEGER PRIMARY KEY, client_id TEXT NOT NULL, user_id INTEGER NOT NULL, resource TEXT NOT NULL,
                delegation_id INTEGER, created REAL NOT NULL, expires REAL NOT NULL, revoked REAL);
            CREATE TABLE IF NOT EXISTS oauth_mcp_refresh (
                token_hash TEXT PRIMARY KEY, grant_id INTEGER NOT NULL, expires REAL NOT NULL, used REAL);
        """)
        if "grant_id" not in {row[1] for row in self.db.execute("PRAGMA table_info(oauth_mcp_tokens)")}:
            self.db.execute("ALTER TABLE oauth_mcp_tokens ADD COLUMN grant_id INTEGER")
        if "grant_types" not in {row[1] for row in self.db.execute("PRAGMA table_info(oauth_mcp_clients)")}:
            self.db.execute("ALTER TABLE oauth_mcp_clients ADD COLUMN grant_types TEXT")
        self.db.commit()
        self.servers = {}
        self.register_hits = {}
        self.server_used = {}

    def user_for_token(self, token):
        if not isinstance(token, str) or not 20 <= len(token) <= 256 or not token.isascii():
            return None
        with self.lock:
            row = self.db.execute("SELECT users.id, users.username, users.display_name, oauth_mcp_tokens.expires, "
                                  "oauth_mcp_tokens.delegation_id, d.id, d.expires, d.revoked, d.tools_json, "
                                  "oauth_mcp_tokens.grant_id, g.id, g.expires, g.revoked "
                                  "FROM oauth_mcp_tokens JOIN users ON users.id = oauth_mcp_tokens.user_id "
                                  "LEFT JOIN oauth_mcp_delegations d ON d.id=oauth_mcp_tokens.delegation_id "
                                  "LEFT JOIN oauth_mcp_grants g ON g.id=oauth_mcp_tokens.grant_id "
                                  "WHERE oauth_mcp_tokens.token_hash = ?", (_digest(token),)).fetchone()
        if (not row or row[3] <= time.time() or
            (row[4] is not None and (row[5] != row[4] or row[6] <= time.time() or row[7] is not None)) or
            (row[9] is not None and (row[10] != row[9] or row[11] <= time.time() or row[12] is not None))):
            return None
        if row[4] is not None:
            from meowdoku import authz
            if authz.role_of(self.accounts.path, row[0]) != "member":
                return None
        return {"id": row[0], "username": row[1], "display_name": row[2], "grant_id": row[9],
                "delegation_id": row[4], "allowed_tools": json.loads(row[8]) if row[4] is not None else None}

    def pending_connections(self):
        """Admin display of exact, unexpired OAuth requests; no bearer secret is returned."""
        with self.lock:
            rows = self.db.execute(
                "SELECT p.nonce,p.query_json,p.expires,c.name FROM oauth_mcp_pending p "
                "JOIN oauth_mcp_clients c ON c.client_id=json_extract(p.query_json,'$.client_id') "
                "LEFT JOIN oauth_mcp_delegations d ON d.nonce=p.nonce "
                "WHERE p.expires>? AND d.id IS NULL ORDER BY p.expires", (time.time(),)).fetchall()
        return [{"nonce": row[0], "client_name": row[3], "client_id": json.loads(row[1])["client_id"],
                 "redirect_uri": json.loads(row[1])["redirect_uri"], "resource": json.loads(row[1])["resource"],
                 "challenge_sha256": _digest(json.loads(row[1])["code_challenge"]),
                 "expires": row[2]} for row in rows]

    def approve_inbound(self, nonce, user_id, approved_by, tools, seconds):
        if (not isinstance(nonce, str) or not isinstance(user_id, int) or not isinstance(approved_by, int) or
            type(seconds) is not int or not 60 <= seconds <= MAX_DELEGATION_LEASE or
            not isinstance(tools, list) or not 1 <= len(tools) <= 40 or "whoami" not in tools or
            any(not isinstance(t, str) or not t or len(t) > 64 or not t.replace("_", "").isalnum() for t in tools)):
            raise ValueError("invalid inbound authorization")
        now = time.time()
        with self.lock:
            if not self.db.execute("SELECT 1 FROM inbound_agent_accounts WHERE user_id=?", (user_id,)).fetchone():
                raise ValueError("inbound identity not found")
            from meowdoku import authz
            if authz.role_of(self.accounts.path, user_id) != "member":
                raise ValueError("privileged inbound delegation is not supported")
            row = self.db.execute("SELECT query_json,expires FROM oauth_mcp_pending WHERE nonce=?", (nonce,)).fetchone()
            if row is None or row[1] <= now:
                raise ValueError("pending OAuth request expired")
            q = json.loads(row[0])
            cursor = self.db.execute(
                "INSERT INTO oauth_mcp_delegations(nonce,client_id,redirect_uri,resource,challenge,user_id,approved_by,tools_json,approved,expires) "
                "VALUES(?,?,?,?,?,?,?,?,?,?)",
                (nonce, q["client_id"], q["redirect_uri"], q["resource"], q["code_challenge"],
                 user_id, approved_by, json.dumps(sorted(set(tools))), now, now + seconds))
            self.db.commit()
            return {"id": cursor.lastrowid, "expires": now + seconds}

    def revoke_inbound(self, delegation_id):
        with self.lock:
            cursor = self.db.execute("UPDATE oauth_mcp_delegations SET revoked=? WHERE id=? AND revoked IS NULL",
                                     (time.time(), delegation_id))
            # Every grant made under the delegation ends with it, so no refresh token outlives the revocation.
            self.db.execute("UPDATE oauth_mcp_grants SET revoked=? WHERE delegation_id=? AND revoked IS NULL",
                            (time.time(), delegation_id))
            self.db.commit()
            return cursor.rowcount == 1

    def inbound_sessions(self):
        with self.lock:
            rows = self.db.execute("SELECT d.id,u.username,d.client_id,d.approved_by,d.tools_json,d.approved,d.expires,d.revoked "
                                   "FROM oauth_mcp_delegations d JOIN users u ON u.id=d.user_id ORDER BY d.id DESC LIMIT 100").fetchall()
        return [{"id": r[0], "username": r[1], "client_id": r[2], "approved_by": r[3],
                 "tools": json.loads(r[4]), "approved": r[5], "expires": r[6], "revoked": r[7]} for r in rows]

    def origin_for(self, handler):
        """The configured origin this request was addressed to. A front relay names itself in X-Speaktome-Front-Host, because
        its own Host cannot survive a TLS relay to this server's certificate name; otherwise the Host header is used. (Home
        Apache rewrites X-Forwarded-Host, so that header cannot carry this.) A value that is not a configured origin is
        ignored, so the header can only choose among origins the operator already declared."""
        for name in (handler.headers.get("X-Speaktome-Front-Host"), handler.headers.get("Host")):
            if not name:
                continue
            name = name.strip().lower()
            for origin in self.origins:
                if urllib.parse.urlsplit(origin).netloc == name:
                    return origin
            matches = [o for o in self.origins if urllib.parse.urlsplit(o).hostname == name.rsplit(":", 1)[0]]
            if len(matches) == 1:
                return matches[0]
        return self.origin

    def metadata(self, handler, path):
        origin = self.origin_for(handler)
        if path == "/.well-known/oauth-protected-resource/mcp":
            return _json(handler, 200, {"resource": origin + "/mcp", "authorization_servers": [origin],
                                        "scopes_supported": ["mcp"]})
        if path == "/.well-known/oauth-authorization-server":
            return _json(handler, 200, {"issuer": origin, "authorization_endpoint": origin + "/oauth/authorize",
                                        "token_endpoint": origin + "/oauth/token", "registration_endpoint": origin + "/oauth/register",
                                        "response_types_supported": ["code"],
                                        "grant_types_supported": ["authorization_code", "refresh_token"],
                                        "code_challenge_methods_supported": ["S256"], "token_endpoint_auth_methods_supported": ["none"],
                                        "scopes_supported": ["mcp", "offline_access"], "resource_indicators_supported": True})
        return False

    def challenge(self, handler, error="invalid_token"):
        metadata = self.origin_for(handler) + "/.well-known/oauth-protected-resource/mcp"
        return _json(handler, 401, {"error": error}, [("WWW-Authenticate", f'Bearer resource_metadata="{metadata}", error="{error}"')])

    def register(self, handler):
        try:
            length = int(handler.headers.get("Content-Length") or 0)
            if not 0 < length <= 4096 or (handler.headers.get("Content-Type") or "").split(";", 1)[0] != "application/json":
                raise ValueError("invalid registration body")
            data = json.loads(handler.rfile.read(length))
            name, redirects = data.get("client_name"), data.get("redirect_uris")
            if not isinstance(name, str) or not 1 <= len(name) <= 100 or not isinstance(redirects, list) or not 1 <= len(redirects) <= 8:
                raise ValueError("invalid client metadata")
            # A client registers for authorization_code and, if it asks, refresh_token (ChatGPT registers both). Only a client
            # registered for refresh_token is issued refresh tokens. Anything else is refused.
            grants = data.get("grant_types", ["authorization_code"])
            if (data.get("token_endpoint_auth_method", "none") != "none" or not isinstance(grants, list) or
                "authorization_code" not in grants or not set(grants) <= {"authorization_code", "refresh_token"}):
                raise ValueError("unsupported client metadata")
            for uri in redirects:
                parsed = urllib.parse.urlsplit(uri) if isinstance(uri, str) else None
                if (parsed is None or not parsed.netloc or parsed.fragment or parsed.username or parsed.password or
                    (parsed.scheme != "https" and not (parsed.scheme == "http" and parsed.hostname in ("127.0.0.1", "::1", "localhost")))):
                    raise ValueError("invalid redirect URI")
            peer = getattr(handler, "_client_ip", handler.client_address[0])
            now = time.time()
            with self.lock:
                hits = [t for t in self.register_hits.get(peer, []) if now - t < 3600]
                from meowdoku import rate_limits
                if rate_limits.enabled() and len(hits) >= 10:
                    return _json(handler, 429, {"error": "rate_limited"})
                hits.append(now)
                self.register_hits[peer] = hits
                client_id = secrets.token_urlsafe(24)
                granted = ["authorization_code"] + (["refresh_token"] if "refresh_token" in grants else [])
                self.db.execute("INSERT INTO oauth_mcp_clients(client_id,name,redirects,created,grant_types) VALUES (?, ?, ?, ?, ?)",
                                (client_id, name, json.dumps(redirects), now, json.dumps(granted)))
                self.db.commit()
            return _json(handler, 201, {"client_id": client_id, "client_name": name, "redirect_uris": redirects,
                                        "token_endpoint_auth_method": "none", "grant_types": granted,
                                        "response_types": ["code"]})
        except (ValueError, TypeError, KeyError, json.JSONDecodeError):
            return _json(handler, 400, {"error": "invalid_client_metadata"})

    def authorize_get(self, handler):
        try:
            query = urllib.parse.parse_qs(handler.path.partition("?")[2], keep_blank_values=True, strict_parsing=True, max_num_fields=12)
            if any(len(v) != 1 for v in query.values()):
                raise ValueError()
            q = {k: v[0] for k, v in query.items()}
            client_id, redirect = q["client_id"], q["redirect_uri"]
            with self.lock:
                row = self.db.execute("SELECT name, redirects FROM oauth_mcp_clients WHERE client_id = ?", (client_id,)).fetchone()
            if not row or redirect not in json.loads(row[1]):
                raise ValueError()
            challenge = q.get("code_challenge", "")
            # offline_access may accompany mcp; it grants nothing by itself (refresh follows the client's registration).
            scopes = q.get("scope", "mcp").split()
            if (q.get("response_type") != "code" or q.get("code_challenge_method") != "S256" or
                q.get("resource") not in self.resources or not scopes or not set(scopes) <= {"mcp", "offline_access"} or
                not 43 <= len(challenge) <= 128 or not all(c.isalnum() or c in "-_" for c in challenge) or
                len(q.get("state", "")) > 1024):
                raise ValueError()
            account = handler._account()
            nonce = secrets.token_urlsafe(32)
            with self.lock:
                self.db.execute("DELETE FROM oauth_mcp_pending WHERE expires <= ?", (time.time(),))
                self.db.execute("INSERT INTO oauth_mcp_pending VALUES (?, ?, ?, ?)",
                                (nonce, json.dumps(q), account["id"] if account else None, time.time() + CODE_LIFETIME))
                self.db.commit()
            title = html.escape(row[0])
            # Chrome applies form-action to the redirect that answers the POST, so the registered callback's origin must be named.
            callback = urllib.parse.urlsplit(redirect)
            form_action = "'self'"
            if re.fullmatch(r"[A-Za-z0-9.:\[\]-]+", callback.netloc):
                form_action += f" {callback.scheme}://{callback.netloc}"
            user = html.escape(account["username"]) if account else ""
            credentials = "" if account else '<label>Username <input name="username" autocomplete="username" required></label><label>Password <input name="password" type="password" autocomplete="current-password" required></label>'
            page = (f'<!doctype html><meta charset="utf-8"><title>Connect to SpeakToMe</title>'
                    f'<h1>Connect {title} to SpeakToMe?</h1><p>{"Signed in as " + user if account else "Sign in to connect your own account, or wait for an approved agent identity."}</p>'
                    f'<p>For an agent, have an admin authorize request <code>{nonce}</code> in Operator control, then choose Connect approved agent. '
                    'The agent connection uses only its approved tools until expiry.</p>'
                    f'<form method="post" action="/oauth/authorize">'
                    f'<input type="hidden" name="nonce" value="{nonce}">{credentials}'
                    '<button type="submit" name="decision" value="agent" formnovalidate>Connect approved agent</button>'
                    '<button type="submit" name="decision" value="allow">Connect my own account</button>'
                    '<button type="submit" name="decision" value="deny" formnovalidate>Deny</button></form>').encode()
            return _response(handler, 200, page, "text/html; charset=utf-8",
                             [("Set-Cookie", f"oauth_mcp_nonce={nonce}; Path=/oauth/authorize; Max-Age={CODE_LIFETIME}; HttpOnly; Secure; SameSite=Lax"),
                              ("Content-Security-Policy", f"default-src 'none'; form-action {form_action}; base-uri 'none'"),
                              ("Referrer-Policy", "no-referrer")])
        except (ValueError, KeyError, TypeError):
            return _json(handler, 400, {"error": "invalid_request"})

    def authorize_post(self, handler):
        try:
            form = _form(handler)
            nonce = form["nonce"]
            jar = SimpleCookie(handler.headers.get("Cookie", ""))
            if jar.get("oauth_mcp_nonce") is None or not secrets.compare_digest(jar["oauth_mcp_nonce"].value, nonce):
                raise ValueError()
            with self.lock:
                item = self.db.execute("SELECT query_json, cookie_user, expires FROM oauth_mcp_pending WHERE nonce = ?", (nonce,)).fetchone()
            if item is None or item[2] <= time.time():
                raise ValueError()
            q, cookie_user = json.loads(item[0]), item[1]
            redirect = q["redirect_uri"]
            if form.get("decision") == "deny":
                with self.lock:
                    self.db.execute("DELETE FROM oauth_mcp_pending WHERE nonce=?", (nonce,))
                    self.db.commit()
                return self._redirect(handler, redirect, {"error": "access_denied", "state": q.get("state", "")})
            if form.get("decision") not in ("allow", "agent"):
                raise ValueError()
            delegation_id = None
            if form["decision"] == "agent":
                with self.lock:
                    delegated = self.db.execute(
                        "SELECT id,user_id,client_id,redirect_uri,resource,challenge,expires,revoked "
                        "FROM oauth_mcp_delegations WHERE nonce=?", (nonce,)).fetchone()
                if (delegated is None or delegated[6] <= time.time() or delegated[7] is not None or
                    (delegated[2], delegated[3], delegated[4], delegated[5]) !=
                    (q["client_id"], redirect, q["resource"], q["code_challenge"])):
                    return _json(handler, 403, {"error": "this OAuth request has no active agent approval"})
                delegation_id, user_id = delegated[0], delegated[1]
            else:
                account = handler._account()
                if cookie_user is not None:
                    if account is None or account["id"] != cookie_user:
                        raise ValueError()
                    user_id = account["id"]
                else:
                    # The existing login guard is applied to password submissions, including malformed names.
                    from meowdoku import login_guard, accounts as accounts_mod
                    username = form.get("username", "")
                    db = login_guard.connect(self.accounts.path)
                    try:
                        if login_guard.check(db, handler._client_ip, username):
                            return _json(handler, 429, {"error": "too_many_attempts"})
                        try:
                            user_id = self.accounts.login(username, form.get("password", ""))["id"]
                        except accounts_mod.AccountError:
                            login_guard.record(db, handler._client_ip, username, False)
                            return _json(handler, 401, {"error": "invalid_credentials"})
                        login_guard.record(db, handler._client_ip, username, True)
                    finally:
                        db.close()
            code = secrets.token_urlsafe(32)
            with self.lock:
                if self.db.execute("DELETE FROM oauth_mcp_pending WHERE nonce=? AND expires>?", (nonce, time.time())).rowcount != 1:
                    raise ValueError()
                self.db.execute("INSERT INTO oauth_mcp_codes(code_hash,client_id,user_id,redirect_uri,challenge,expires,delegation_id,resource) "
                                "VALUES(?,?,?,?,?,?,?,?)",
                                (_digest(code), q["client_id"], user_id, redirect, q["code_challenge"], time.time() + CODE_LIFETIME,
                                 delegation_id, q["resource"]))
                self.db.commit()
            return self._redirect(handler, redirect, {"code": code, "state": q.get("state", "")})
        except (ValueError, KeyError, TypeError):
            return _json(handler, 400, {"error": "invalid_request"})

    @staticmethod
    def _redirect(handler, redirect, params):
        parsed = urllib.parse.urlsplit(redirect)
        query = urllib.parse.parse_qsl(parsed.query, keep_blank_values=True) + list(params.items())
        location = urllib.parse.urlunsplit((parsed.scheme, parsed.netloc, parsed.path, urllib.parse.urlencode(query), ""))
        return _response(handler, 302, b"", headers=[("Location", location)])

    def _issue(self, grant_id, user_id, delegation_id, grant_expires, refresh):
        """Insert one access token (and, for a refresh-capable client, one refresh token) inside grant ``grant_id``.

        Neither may outlive the grant's fixed end; the caller commits. Returns the token response body."""
        now = time.time()
        token = secrets.token_urlsafe(32)
        expires = min(now + TOKEN_LIFETIME, grant_expires)
        self.db.execute("INSERT INTO oauth_mcp_tokens(token_hash,user_id,expires,delegation_id,grant_id) VALUES(?,?,?,?,?)",
                        (_digest(token), user_id, expires, delegation_id, grant_id))
        body = {"access_token": token, "token_type": "Bearer", "expires_in": max(1, int(expires - now)), "scope": "mcp"}
        if refresh:
            refresh_token = secrets.token_urlsafe(32)
            self.db.execute("INSERT INTO oauth_mcp_refresh(token_hash,grant_id,expires,used) VALUES(?,?,?,NULL)",
                            (_digest(refresh_token), grant_id, grant_expires))
            body["refresh_token"] = refresh_token
        self.db.execute("DELETE FROM oauth_mcp_codes WHERE expires <= ?", (now,))
        self.db.execute("DELETE FROM oauth_mcp_tokens WHERE expires <= ?", (now,))
        self.db.execute("DELETE FROM oauth_mcp_refresh WHERE expires <= ?", (now,))
        return body

    def _client_refreshes(self, client_id):
        row = self.db.execute("SELECT grant_types FROM oauth_mcp_clients WHERE client_id=?", (client_id,)).fetchone()
        return bool(row and row[0] and "refresh_token" in json.loads(row[0]))

    def refresh(self, form):
        """grant_type=refresh_token: rotate one refresh token inside its grant.

        A refresh token is single use. Presenting one already used (stolen and replayed, or a client retrying after a lost
        answer) revokes the whole grant. The grant's end, account, delegation, resource and tool list are read back from
        the records, never from the request, so a refresh can neither extend the lease nor add capability; a revoked or
        expired delegation, or an inbound identity that is no longer a plain member, ends it."""
        now = time.time()
        presented = form.get("refresh_token")
        if not isinstance(presented, str) or not 20 <= len(presented) <= 256 or not presented.isascii():
            raise ValueError()
        with self.lock:
            row = self.db.execute(
                "SELECT r.grant_id, r.expires, r.used, g.client_id, g.user_id, g.resource, g.delegation_id, g.expires, g.revoked "
                "FROM oauth_mcp_refresh r JOIN oauth_mcp_grants g ON g.id=r.grant_id WHERE r.token_hash=?",
                (_digest(presented),)).fetchone()
            if row is None:
                raise ValueError()
            grant_id, r_expires, used, client_id, user_id, resource, delegation_id, g_expires, g_revoked = row
            if used is not None:
                self.db.execute("UPDATE oauth_mcp_grants SET revoked=? WHERE id=? AND revoked IS NULL", (now, grant_id))
                self.db.execute("DELETE FROM oauth_mcp_tokens WHERE grant_id=?", (grant_id,))
                self.db.execute("DELETE FROM oauth_mcp_refresh WHERE grant_id=?", (grant_id,))
                self.db.commit()
                raise ValueError()
            if (g_revoked is not None or g_expires <= now or r_expires <= now or client_id != form.get("client_id") or
                form.get("resource", resource) != resource):
                raise ValueError()
            if delegation_id is not None:
                d = self.db.execute("SELECT expires, revoked FROM oauth_mcp_delegations WHERE id=?", (delegation_id,)).fetchone()
                if d is None or d[0] <= now or d[1] is not None:
                    raise ValueError()
                from meowdoku import authz
                if authz.role_of(self.accounts.path, user_id) != "member":
                    raise ValueError()
            if self.db.execute("UPDATE oauth_mcp_refresh SET used=? WHERE token_hash=? AND used IS NULL",
                               (now, _digest(presented))).rowcount != 1:
                raise ValueError()
            body = self._issue(grant_id, user_id, delegation_id, g_expires, True)
            self.db.commit()
        return body

    def token(self, handler):
        try:
            form = _form(handler)
            if form.get("grant_type") == "refresh_token":
                return _json(handler, 200, self.refresh(form))
            if form.get("grant_type") != "authorization_code" or form.get("resource") not in self.resources:
                raise ValueError()
            verifier = form["code_verifier"]
            if not 43 <= len(verifier) <= 128 or not verifier.isascii() or not all(c.isalnum() or c in "-._~" for c in verifier):
                raise ValueError()
            challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).rstrip(b"=").decode()
            with self.lock:
                row = self.db.execute("SELECT client_id, user_id, redirect_uri, challenge, expires, delegation_id, resource "
                                      "FROM oauth_mcp_codes WHERE code_hash = ?",
                                      (_digest(form["code"]),)).fetchone()
                # The token request must name the resource the authorization named (a code issued before aliases existed has none).
                if (not row or row[4] <= time.time() or row[0] != form.get("client_id") or row[2] != form.get("redirect_uri") or
                    not secrets.compare_digest(row[3], challenge) or (row[6] or self.resource) != form["resource"]):
                    raise ValueError()
                delegation_expires = None
                if row[5] is not None:
                    d = self.db.execute("SELECT user_id,client_id,redirect_uri,resource,challenge,expires,revoked "
                                        "FROM oauth_mcp_delegations WHERE id=?", (row[5],)).fetchone()
                    if (d is None or d[5] <= time.time() or d[6] is not None or
                        (d[0], d[1], d[2], d[3], d[4]) != (row[1], row[0], row[2], form["resource"], row[3])):
                        raise ValueError()
                    delegation_expires = d[5]
                self.db.execute("DELETE FROM oauth_mcp_codes WHERE code_hash = ?", (_digest(form["code"]),))
                # The grant's end is fixed here and never moves: an account's own authorization lasts REFRESH_LIFETIME, an
                # agent delegation no longer than the lease the administrator approved.
                now = time.time()
                grant_expires = min(now + REFRESH_LIFETIME, delegation_expires) if delegation_expires else now + REFRESH_LIFETIME
                grant_id = self.db.execute(
                    "INSERT INTO oauth_mcp_grants(client_id,user_id,resource,delegation_id,created,expires,revoked) "
                    "VALUES(?,?,?,?,?,?,NULL)", (row[0], row[1], form["resource"], row[5], now, grant_expires)).lastrowid
                body = self._issue(grant_id, row[1], row[5], grant_expires, self._client_refreshes(row[0]))
                self.db.commit()
            return _json(handler, 200, body)
        except (ValueError, KeyError, TypeError):
            return _json(handler, 400, {"error": "invalid_grant"})

    def mcp(self, handler, method, *, guest=False):
        if not handler._is_secure():
            return _json(handler, 403, {"error": "HTTPS required"})
        origin = handler.headers.get("Origin")
        allowed = set(self.origins) | {x.strip() for x in os.environ.get("SPEAKTOME_MCP_ALLOWED_ORIGINS", "").split(",") if x.strip()}
        if origin is not None and origin not in allowed:
            return _json(handler, 403, {"error": "invalid origin"})
        auth = handler.headers.get_all("Authorization", [])
        if guest:
            if auth:
                return _json(handler, 400, {"error": "use /mcp for an OAuth account"})
            identity = "guest"
            # A preview has fixed read-only capabilities; play tier only lets it
            # reach the public REST surface through the loopback hop.
            handler._tier = "play"
        else:
            user = self.user_for_token(auth[0][7:]) if len(auth) == 1 and auth[0].startswith("Bearer ") else None
            if user is None:
                return self.challenge(handler)
            token = auth[0][7:]
            identity = _digest(token)
        version = handler.headers.get("MCP-Protocol-Version")
        if version is not None and version not in ("2025-11-25", "2025-06-18", "2025-03-26"):
            return _json(handler, 400, {"error": "unsupported MCP protocol version"})
        if not guest and handler._origin_tier == "shader":
            from meowdoku import authz
            handler._tier = self.lift.get(authz.role_of(self.accounts.path, user["id"]), "shader")
        if method == "DELETE":
            session_id = handler.headers.get("MCP-Session-Id")
            with self.lock:
                entry = self.servers.get(session_id)
                if entry is None or entry[:3] != (identity, handler._origin, handler._tier):
                    return _json(handler, 404, {"error": "MCP session not found"})
                del self.servers[session_id]
                self.server_used.pop(session_id, None)
            return _response(handler, 204, b"")
        if method == "GET":
            return _response(handler, 405, b"", headers=[("Allow", "POST, DELETE")])
        if "application/json" not in (handler.headers.get("Accept") or "") or "text/event-stream" not in (handler.headers.get("Accept") or ""):
            return _json(handler, 406, {"error": "Accept must include application/json and text/event-stream"})
        if (handler.headers.get("Content-Type") or "").split(";", 1)[0].lower() != "application/json":
            return _json(handler, 415, {"error": "expected application/json"})
        try:
            length = int(handler.headers.get("Content-Length") or 0)
            if not 0 < length <= MAX_JSON:
                raise ValueError()
            message = json.loads(handler.rfile.read(length))
            if (not isinstance(message, dict) or message.get("jsonrpc") != "2.0" or
                isinstance(message.get("id"), (dict, list))):
                raise ValueError()
        except (ValueError, TypeError, json.JSONDecodeError):
            return _json(handler, 400, {"error": "invalid JSON-RPC message"})
        if "method" not in message and "id" in message and ("result" in message or "error" in message):
            return _response(handler, 202, b"")
        if not isinstance(message.get("method"), str):
            return _json(handler, 400, {"error": "invalid JSON-RPC message"})
        session_id = handler.headers.get("MCP-Session-Id")
        if message.get("method") == "initialize":
            if session_id is not None:
                return _json(handler, 400, {"error": "initialize must start a new session"})
            with self.lock:
                now = time.monotonic()
                for expired, used in tuple(self.server_used.items()):
                    if now - used >= MCP_SESSION_IDLE:
                        self.servers.pop(expired, None)
                        del self.server_used[expired]
                if (len(self.servers) >= MAX_MCP_SESSIONS or
                    (guest and sum(entry[0] == "guest" for entry in self.servers.values()) >= MAX_GUEST_SESSIONS)):
                    return _json(handler, 503, {"error": "MCP session capacity reached"}, [("Retry-After", "10")])
                from meowdoku import rest_api
                rest_api._load("speaktome_mcp")
                from speaktome_mcp.api import ApiServer
                from speaktome_mcp.loopback_rest import BearerRest, PreviewRest
                if guest:
                    preview = self.accounts.create_preview()
                    preview_token = self.accounts.create_session(preview["id"])
                    rest = PreviewRest(f"https://127.0.0.1:{handler.server.server_port}", preview_token,
                                       handler._origin, handler._tier, ca_file=self.loopback_ca)
                else:
                    rest = BearerRest(f"https://127.0.0.1:{handler.server.server_port}", token,
                                      handler._origin, handler._tier, ca_file=self.loopback_ca)
                session_id = secrets.token_urlsafe(32)
                entry = (identity, handler._origin, handler._tier, threading.Lock(),
                         ApiServer(rest, allowed_tools=user["allowed_tools"] if not guest else None,
                                   oauth_resource=self.resource if not guest else None))
                self.servers[session_id] = entry
                self.server_used[session_id] = now
        else:
            if session_id is None:
                return _json(handler, 400, {"error": "MCP-Session-Id required"})
            with self.lock:
                entry = self.servers.get(session_id)
                if entry is not None:
                    self.server_used[session_id] = time.monotonic()
            if entry is None or entry[:3] != (identity, handler._origin, handler._tier):
                return _json(handler, 404, {"error": "MCP session not found"})
        _, _, _, lock, server = entry
        with lock:
            answer = server.handle(message)
        if guest and isinstance(answer, dict) and message.get("method") == "initialize" and "result" in answer:
            # A guest preview belongs to this MCP session only: every initialize on
            # /mcp/guest creates a new preview account, and a session idle for
            # MCP_SESSION_IDLE seconds (or a server restart) is dropped, so the
            # client's next initialize is a different account (ticket 8d35eda1).
            answer["result"]["instructions"] += (" This is a preview with no signup or password. Its identity "
                                                    "lasts only as long as this MCP session: a new connection, a "
                                                    f"pause longer than {int(MCP_SESSION_IDLE // 60)} minutes or a "
                                                    "server restart starts a new, empty preview, which cannot read "
                                                    "the earlier one's scratch files. Keep durable work in "
                                                    "newsletter_submit or guest_post_submit (both queued for review). "
                                                    "Use guest_tasks and guest_test_submit; three distinct answers "
                                                    "must be accepted before guest_post_submit queues opinions. "
                                                    "Pending text is private until an operator approves it. "
                                                    "For a durable inbound agent identity, call guest_inbound_status, "
                                                    "wait until eligible, then call guest_inbound_request. That request "
                                                    "grants nothing; connect to /mcp with OAuth for exact admin approval.")
        if answer is None:
            return _response(handler, 202, b"")
        headers = []
        if message.get("method") == "initialize":
            headers.append(("MCP-Session-Id", session_id))
            route = self.route_getter()
            if route:
                from meowdoku import proxy_trust
                headers.append(("Set-Cookie", proxy_trust.route_cookie(route)))
        return _json(handler, 200, answer, headers)
