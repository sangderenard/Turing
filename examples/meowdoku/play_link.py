"""Issue a graph-only Nodus link to the current owner of an admitted player seat.

Only server-side receipts select the listener, prefix and account. The two
WebSockets terminate at Nodus. Neither console credentials nor traffic pass
through the browser-facing API.
"""
from contextlib import closing
import hashlib
import http.client
import json
import re
import sqlite3
import time

from meowdoku import link_tickets, nodus_service, play_identity


PATH = "/api/play/link"
PLAYER_PORT = 8767      # deployment's /marble-studio/ player gateway
GRAPH_PORT = 47650      # deployment's public Meowdoku graph
INSTANCE = "nodus-messenger"


class Refused(Exception):
    def __init__(self, status, reason):
        super().__init__(reason)
        self.status = status


def _request(handler):
    if handler.path != PATH or "Authorization" in handler.headers or not play_identity.same_origin(handler):
        raise Refused(403, "Same-origin HTTPS play required")
    headers = handler.headers
    lengths = headers.get_all("Content-Length", [])
    if (headers.get_content_type() != "application/json" or "Transfer-Encoding" in headers
            or len(lengths) != 1 or not re.fullmatch(r"[1-9][0-9]{0,3}", lengths[0])
            or int(lengths[0]) > 2048):
        raise Refused(400, "Expected a bounded JSON player request")
    try:
        body = json.loads(handler.rfile.read(int(lengths[0])))
    except (ValueError, RecursionError):
        raise Refused(400, "Invalid player request") from None
    if not isinstance(body, dict) or set(body) not in (
            {"graph", "session"}, {"graph", "session", "link_id"}, {"graph", "session", "link_id", "op"}):
        raise Refused(400, "Expected a graph and player session")
    if (not isinstance(body["graph"], str) or not 0 < len(body["graph"]) <= 256
            or not isinstance(body["session"], str) or not re.fullmatch(r"[1-9][0-9]{0,18}", body["session"])
            or ("op" in body and body["op"] != "leave")
            or ("link_id" in body and (not isinstance(body["link_id"], str)
                                      or not re.fullmatch(r"[0-9a-f]{32}", body["link_id"])))):
        raise Refused(400, "Invalid graph, session or link identifier")
    return body


def _read(port, path, cookie=None):
    # No browser-provided destinations, redirects, proxies or forwarded headers.
    with closing(http.client.HTTPConnection("127.0.0.1", port, timeout=3)) as connection:
        connection.request("GET", path, headers={"Cookie": cookie} if cookie else {})
        response = connection.getresponse()
        if response.status in (202, 409):
            raise Refused(409, "The player seat is not ready")
        if response.status == 403:
            raise Refused(403, "This player does not own that seat")
        if response.status != 200:
            raise Refused(503, "The player gateway is unavailable")
        limit = 16 * 1024 * 1024 if port == GRAPH_PORT or path == "/api/play/offers" else 16384
        raw = response.read(limit + 1)
        if len(raw) > limit:
            raise Refused(503, "Oversized player gateway reply")
        value = json.loads(raw)
        if not isinstance(value, dict):
            raise Refused(503, "Invalid player gateway reply")
        return value


def _credentials(handler, sessions):
    # A signed-in visitor can occupy a public seat. Bind each candidate to
    # its own verified cookie and ask the player machine which one owns it.
    if play_identity.subject_for_cookie(handler.headers, sessions.accounts_db):
        yield True, play_identity.COOKIE + "=" + play_identity._cookie(handler.headers)
    principal = handler._principal()
    if principal.user_id and principal.role not in ("trial", "guest"):
        values = [part.strip().partition("=")[2] for header in handler.headers.get_all("Cookie", [])
                  for part in header.split(";") if part.strip().partition("=")[0] == "meowdoku_account"]
        if len(values) == 1 and re.fullmatch(r"[a-zA-Z0-9_-]{43}", values[0]):
            yield False, "meowdoku_account=" + values[0]


def _gateway(graph, cookie=None):
    local = _read(PLAYER_PORT, "/api/play", cookie)
    if local.get("graph") == graph:
        return "", local
    directory = _read(PLAYER_PORT, "/api/play/offers", cookie)
    matches = [entry for entry in directory.get("offers", [])
               if isinstance(entry, dict) and entry.get("graph") == graph]
    if len(matches) != 1 or not isinstance(key := matches[0].get("gateway"), str) or not re.fullmatch(
        r"[a-z0-9][a-z0-9-]{0,63}", key
    ):
        raise Refused(403, "No player gateway serves the requested graph")
    return "/instances/" + key, matches[0]


def _owner(handler, sessions, body):
    for guest, cookie in _credentials(handler, sessions):
        try:
            route, _ = _gateway(body["graph"], cookie)
            seat = _read(PLAYER_PORT, route + "/api/live/seat/" + body["session"], cookie)
        except Refused as error:
            if error.status != 403:
                raise
            continue
        if (seat.get("session") != body["session"] or seat.get("graph") != body["graph"]
                or seat.get("guest") is not guest or type(seat.get("actor_slot")) is not int
                or not 0 <= seat["actor_slot"] < 4096 or not isinstance(seat.get("identity"), str)
                or not re.fullmatch(r"web-live-[a-f0-9]{32}", seat["identity"])):
            raise Refused(403, "The player receipt does not match the requested seat")
        return seat
    raise Refused(403, "An admitted player is required")


def _require_connected(graph):
    _, offer = _gateway(graph)
    if offer.get("portal") is not True:
        raise Refused(409, "The player graph changed")
    root = _read(GRAPH_PORT, "/api/graph")
    if root.get("id") == graph:
        return
    # Match native connection IDs on both ends. Labels are only display text.
    peers = {item.get("connection") for item in root.get("connections", []) if isinstance(item, dict)}
    if not any(isinstance(key, str) and key in peers and re.fullmatch(r"[0-9a-f]{32}", key)
               and int(key, 16) for key in offer.get("connections", [])):
        raise Refused(409, "The player graph is no longer linked to this portal")


def _prepare(seat, body, secrets_dir):
    """Build a restricted console action from the verified seat, never the request's extra fields."""
    leaving = body.get("op") == "leave"
    prefix = "play-" + hashlib.sha256(seat["graph"].encode()).hexdigest()[:32] + "-" + str(seat["actor_slot"])
    # Link accounts are opaque native transport identities. Bind the full
    # admitted player, graph and exact session. No account privilege is derived.
    scope = json.dumps([seat["identity"], seat["graph"], seat["session"]], separators=(",", ":")).encode()
    account = int.from_bytes(hashlib.sha256(scope).digest()[:8], "little") or 1
    renew = "link_id" in body
    tickets = None
    action = {"op": "play_disarm" if leaving else "play_arm", "id": prefix}
    if renew:
        action["link_id"] = body["link_id"]
    if not leaving:
        if renew:
            expires = int(time.time()) + link_tickets.DEFAULT_LIFE
        else:
            key = link_tickets.load_key(secrets_dir)
            tickets = link_tickets.issue(key, prefix, account)
            tickets["account"] = str(account)  # exact uint64 across JSON and JavaScript
            action["link_id"] = tickets["link_id"]
            expires = tickets["expires_at"]
        action.update(account=str(account), key_file=str(secrets_dir / link_tickets.KEY_FILE),
                      expires_at=expires, renew=renew)
    return action, tickets


def _admit(handler, sessions, body):
    seat = _owner(handler, sessions, body)
    if body.get("op") != "leave":
        _require_connected(seat["graph"])
    action, tickets = _prepare(seat, body, sessions.state.secrets_dir)
    with closing(handler._nodus_db()) as db:
        digest = nodus_service.digest(db, sessions.state, INSTANCE)
        action["expected_revision"] = digest["revision"]
        receipt = nodus_service.ui_action(db, sessions.state, INSTANCE, action)
    link = receipt.get("link")
    if (receipt.get("handled") is not True or not isinstance(link, dict)
            or link.get("state") != ("linked" if action.get("renew") else "waiting")
            or type(link.get("listen_port")) is not int or not 0 < link["listen_port"] <= 65535):
        raise Refused(503, "The native player link is unavailable")
    if action["op"] == "play_disarm":
        return {"released": True, "link_id": action["link_id"]}
    if action["renew"]:
        if link.get("account") != int(action["account"]):
            raise Refused(403, "The native player link changed")
        return {"linked": True, "link_id": action["link_id"], "expires_at": action["expires_at"]}
    return {"tickets": tickets}


def route(handler, sessions):
    try:
        result = _admit(handler, sessions, _request(handler))
    except Refused as error:
        handler.close_connection = True
        return handler._json({"error": str(error)}, error.status)
    except (OSError, sqlite3.Error, http.client.HTTPException, ValueError, KeyError, TypeError,
            RecursionError, link_tickets.LinkKeyMissing, nodus_service.NodusError):
        # A missing key, old console, unreachable gateway or uncertain action
        # never discloses a path, a token or an unconfirmed pair.
        return handler._json({"error": "The native browser link is unavailable"}, 503)
    return handler._json(result)
